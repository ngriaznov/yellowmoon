//! The Object Removal node's step on the CPU reference path (`docs/37-object-removal.md` sections 4.5 and 7, OR-07b).
//!
//! The node is a picture step of the colour chain on the Film node's route (`film_pass`): the render makes, before the colour
//! pass, the fill `F` and the weight `w` of the node's pieces over **clusters**, and the chain blends `out = in + m (F - in)` with
//! the key `m = w k` (`ColorChain::run_removal`, [`RasterPlanes::removal`]).
//!
//! * **The pieces** come from the photo's analyses ([`RemovalSet`]): analysis pixels of the photo frame at full resolution. They are
//!   taken in the order `RemovalSet::pieces_for_apply` gives (descending removal id) and carried to the render's pixels through
//!   [`RenderGeo`], the geometry of the render (the crop, the turn, the straighten angle and the lens's bend, and the render's
//!   scale): the maths is `ym_color::removal`'s, unchanged, run in analysis pixels over the node's input sampled there
//!   ([`ym_color::removal::geo`]).
//! * **A cluster** is the pieces whose outputs overlap, in the render's pixels. It is made **whole, once per render** from the node's
//!   input over the box it reads (the prefix chain, as a Face region), kept, and copied by later tiles, so a tile equals the whole
//!   frame bit for bit: its reduction (the rim, the membrane, the grain's statistics) reads whole bands, never a tile's.
//!   `FilmRender::widen` grows what a render asks for to the clusters it meets, to a fixed point.
//! * **A thin piece on the diffusion path** (`Base::Diffuse`) has its base made here, from the node's actual input, by
//!   `ym_removal::heal::thin_fill_over` over the analysis picture of the cluster, and is run as a `Base::Fill` of that content.
//! * **A Fill's content** is made at Input exposure 0 EV from a picture no node has graded, and is moved here to what the node
//!   receives: the render's exposure and the point steps of the nodes before it ([`ym_color::removal::reexpose`]). The device
//!   makes an exposure move alone in its shader; a content that nodes grade is made here and uploaded.
//! * **Show mask** (a plan that ends at the node's key) reads only the weights: the cluster is made with no input and `F` is 0.

use std::any::Any;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use ym_color::mask_raster::Area;
use ym_color::removal::geo::{
    self, Geometry, PieceRun, reduction_reach_px, render_bounds, widen_parts, widen_piece,
};
use ym_color::removal::reexpose::ContentMove;
use ym_color::removal::{Base, ContentGrid, Picture, PieceAnalysis, Window};
use ym_gpu::cpu::sampler::{Kernel, SamplerGrid, canvas_to_oriented};
use ym_gpu::kernels::film_stack::{
    ClusterBuild, ClusterPrep, ClusterSpec, MovedContents, RemovalNode as DeviceRemoval,
};
use ym_gpu::kernels::removal::{ClusterData, KeptCluster, PieceDesc, carry_plane, gather_plane};
use ym_gpu::queue::CancelToken;
use ym_removal::analysis::rim_band_px;
use ym_removal::heal::{self, THIN_DIFFUSION_RADIUS_PX};
use ym_removal::holes::{Frame, ramp_px};

use super::RenderError;
use crate::pipeline::graph::{RemovalAnalysis, RemovalSet};
use crate::settings::RemovalNode;

/// The 1.5 output pixels the edge ramp is at least wide (`docs/37` section 2.4), as a multiple of one render pixel in analysis pixels.
pub(crate) const RAMP_MIN_OUTPUT_PX: f64 = 1.5;

/// The pixels a cluster made: the fill `F` and the weight `w`, four `f32` a pixel (`w` is 0 where the cluster has no weight).
#[derive(Debug)]
pub(crate) struct RemovalPart {
    pub area: Area,
    pub data: Vec<f32>,
}

impl RemovalPart {
    pub(crate) fn at(&self, x: i64, y: i64) -> Option<([f32; 3], f32)> {
        let a = self.area;
        if x < a.x || y < a.y || x >= a.x1() || y >= a.y1() {
            return None;
        }
        let i = ((y - a.y) as usize * a.w + (x - a.x) as usize) * 4;
        let w = self.data[i + 3];
        (w > 0.0).then(|| ([self.data[i], self.data[i + 1], self.data[i + 2]], w))
    }
}

// ---------------------------------------------------------------------------------------------
// The geometry of a render
// ---------------------------------------------------------------------------------------------

/// The map between the pixels of a render (the photo's extent at the render's scale) and the analysis's (the photo frame at full
/// resolution), from the render's [`SamplerGrid`]. Both place a pixel's centre at its integer coordinates.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RenderGeo {
    grid: SamplerGrid,
    /// The analysis frame, in pixels.
    analysis: (f64, f64),
    /// Where the grid's first output pixel is in the render: the final image's first within the extent.
    origin: (f64, f64),
    /// The inverse of the grid's output-to-canvas map.
    from_canvas: [[f64; 3]; 2],
    /// The perspective correction's `H` (canvas to corrected plane), when the grid has one.
    to_corrected: Option<ym_gpu::cpu::sampler::Projective>,
    per_render: f64,
}

fn apply(m: &[[f64; 3]; 2], x: f64, y: f64) -> (f64, f64) {
    (
        m[0][0] * x + m[0][1] * y + m[0][2],
        m[1][0] * x + m[1][1] * y + m[1][2],
    )
}

fn invert(m: &[[f64; 3]; 2]) -> Option<[[f64; 3]; 2]> {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    if !det.is_finite() || det.abs() < 1e-300 {
        return None;
    }
    let (a, b, c, d) = (m[1][1] / det, -m[0][1] / det, -m[1][0] / det, m[0][0] / det);
    Some([
        [a, b, -(a * m[0][2] + b * m[1][2])],
        [c, d, -(c * m[0][2] + d * m[1][2])],
    ])
}

/// A place that is outside every picture: what a render pixel the photo does not cover maps to.
const OUTSIDE: f64 = -1.0e7;

impl RenderGeo {
    /// The geometry of a render whose final image is at `image` in it, `grid` the grid of that image over an analysis frame of
    /// `analysis` pixels. The grid is asked in the image's own pixels, so the same image gives the same numbers whatever the
    /// render holds beside it. `None` for a grid that cannot be inverted or an empty image.
    pub(crate) fn new(grid: SamplerGrid, analysis: (usize, usize), image: Area) -> Option<Self> {
        if analysis.0 == 0 || analysis.1 == 0 || image.is_empty() {
            return None;
        }
        let from_canvas = invert(&grid.to_canvas)?;
        let to_corrected = match &grid.perspective {
            Some(h) => Some(h.inverse()?),
            None => None,
        };
        let mut geo = Self {
            grid,
            analysis: (analysis.0 as f64, analysis.1 as f64),
            origin: (image.x as f64, image.y as f64),
            from_canvas,
            to_corrected,
            per_render: 1.0,
        };
        let (cx, cy) = (
            geo.origin.0 + image.w as f64 * 0.5,
            geo.origin.1 + image.h as f64 * 0.5,
        );
        let a = geo.to_analysis(cx, cy);
        let dx = geo.to_analysis(cx + 1.0, cy);
        let dy = geo.to_analysis(cx, cy + 1.0);
        let step = 0.5 * ((dx.0 - a.0).hypot(dx.1 - a.1) + (dy.0 - a.0).hypot(dy.1 - a.1));
        if !step.is_finite() || step <= 0.0 {
            return None;
        }
        geo.per_render = step;
        Some(geo)
    }

    /// This geometry with [`Geometry::analysis_per_render`] taken at the analysis position `at`: under a
    /// perspective correction the scale changes over the photo (`docs/40` section 2.6). Without one it is
    /// this geometry.
    fn at(mut self, at: (f64, f64)) -> Self {
        if self.to_corrected.is_none() {
            return self;
        }
        // The render steps of one analysis pixel along each axis, inverted to analysis steps of one
        // render pixel. `to_render` is the projective map carried on, so it holds off the frame too.
        let a = self.to_render(at.0, at.1);
        let x = self.to_render(at.0 + 1.0, at.1);
        let y = self.to_render(at.0, at.1 + 1.0);
        let (dx, dy) = ((x.0 - a.0, x.1 - a.1), (y.0 - a.0, y.1 - a.1));
        let det = (dx.0 * dy.1 - dx.1 * dy.0).abs();
        let step = 0.5 * (dy.0.hypot(dy.1) + dx.0.hypot(dx.1)) / det;
        if a.0 > OUTSIDE && x.0 > OUTSIDE && y.0 > OUTSIDE && step.is_finite() && step > 0.0 {
            // A render at 100 % or more with a sampling kernel that averages nothing is not a reduced
            // one where the correction shrinks the photo a little: what the widened filter reaches
            // there is `filter_reach` (`docs/40` section 2.6).
            let (sx, sy) = self.grid.step_lengths();
            let reduces = sx.max(sy) > 1.0 + 1e-9 || matches!(self.grid.kernel(), Kernel::Box(_));
            self.per_render = if reduces { step } else { step.min(1.0) };
        }
        self
    }
}

impl RenderGeo {
    /// How many analysis pixels further than without a correction the sampler's filter reaches at the
    /// analysis position `at`: a widened filter takes `r` times as far as the two pixels of Catmull-Rom
    /// (`docs/40` section 2.6). 0 where the correction does not shrink the photo.
    fn filter_reach(&self, at: (f64, f64)) -> i64 {
        if self.to_corrected.is_none() {
            return 0;
        }
        let (x, y) = self.to_render(at.0, at.1);
        if x <= OUTSIDE || y <= OUTSIDE {
            return 0;
        }
        // The grid counts from the final image's first pixel.
        let r = self
            .grid
            .widening(x - self.origin.0 + 0.5, y - self.origin.1 + 0.5);
        let buffer = self.grid.buffer.0.max(self.grid.buffer.1);
        let scale = self.analysis.0.max(self.analysis.1) / buffer;
        (2.0 * (r[0].max(r[1]) - 1.0) * scale - 1e-6)
            .ceil()
            .max(0.0) as i64
    }
}

/// The middle of a window of the analysis frame.
fn middle(w: Window) -> (f64, f64) {
    (
        (w.x + w.x1() - 1) as f64 * 0.5,
        (w.y + w.y1() - 1) as f64 * 0.5,
    )
}

impl Geometry for RenderGeo {
    fn to_analysis(&self, x: f64, y: f64) -> (f64, f64) {
        // The grid's output positions have a pixel's centre at `i + 0.5`.
        match self
            .grid
            .photo_at(x - self.origin.0 + 0.5, y - self.origin.1 + 0.5)
        {
            Some(f) => (f[0] * self.analysis.0 - 0.5, f[1] * self.analysis.1 - 0.5),
            None => (OUTSIDE, OUTSIDE),
        }
    }

    fn to_render(&self, x: f64, y: f64) -> (f64, f64) {
        let (u, v) = ((x + 0.5) / self.analysis.0, (y + 0.5) / self.analysis.1);
        // The inverse of the user's quarter turns (the camera's orientation is not in the photo frame).
        let c = canvas_to_oriented((4 - self.grid.quarter_turns % 4) % 4, [u, v]);
        let (px, py) = (c[0] * self.grid.canvas.0, c[1] * self.grid.canvas.1);
        let (px, py) = match &self.grid.warp {
            Some(w) => w.photo_to_canvas(self.grid.canvas, px, py),
            None => (px, py),
        };
        // Under a perspective correction the canvas position is taken to the corrected plane first.
        let (px, py) = match &self.to_corrected {
            Some(h) => match h.apply(px, py) {
                Some(p) => p,
                None => return (OUTSIDE, OUTSIDE),
            },
            None => (px, py),
        };
        let (ox, oy) = apply(&self.from_canvas, px, py);
        (ox - 0.5 + self.origin.0, oy - 0.5 + self.origin.1)
    }

    fn analysis_per_render(&self) -> f64 {
        self.per_render
    }
}

// ---------------------------------------------------------------------------------------------
// The work
// ---------------------------------------------------------------------------------------------

/// One piece of the node, as the render holds it.
#[derive(Clone)]
struct PieceRef {
    analysis: Arc<RemovalAnalysis>,
    index: usize,
    edge_px: f64,
    seed: u32,
    /// The piece's `band_px` (the diffusion's margin).
    band_px: f64,
    /// At a reduced render: the piece with its hole widened by the reach of the reduction's filter ([`widen_piece`], OR-07c).
    widened: Option<Arc<PieceAnalysis>>,
    /// The number of a widened part of a piece searched in segments, which may be more than the stored parts.
    part: usize,
    /// The analysis pixels a render pixel spans where this piece's hole is ([`RenderGeo::at`]).
    per_render: f64,
    /// [`RenderGeo::filter_reach`] at the piece.
    filter_reach: i64,
}

impl PieceRef {
    /// How far the hole is widened for this render, in analysis pixels.
    fn reach_px(&self) -> i64 {
        reduction_reach_px(self.per_render).max(self.filter_reach)
    }
}

impl PieceRef {
    fn piece(&self) -> &PieceAnalysis {
        self.widened
            .as_deref()
            .unwrap_or(&self.analysis.pieces[self.index].analysis)
    }

    fn original(&self) -> &PieceAnalysis {
        &self.analysis.pieces[self.index].analysis
    }

    /// The analysis box the piece reads, with a diffusion path's margin.
    fn read_window(&self) -> Window {
        let piece = self.piece();
        let mut w = piece.read_box();
        if matches!(piece.base, Base::Diffuse { .. }) {
            let m = self.band_px.ceil() as i64 + THIN_DIFFUSION_RADIUS_PX as i64 + 6;
            let k = piece.mask.window;
            w = union_window(
                w,
                Window::new(k.x - m, k.y - m, k.w + 2 * m as usize, k.h + 2 * m as usize),
            );
        }
        w
    }
}

fn union_window(a: Window, b: Window) -> Window {
    let (x0, y0) = (a.x.min(b.x), a.y.min(b.y));
    let (x1, y1) = (a.x1().max(b.x1()), a.y1().max(b.y1()));
    Window::new(x0, y0, (x1 - x0) as usize, (y1 - y0) as usize)
}

fn to_area(w: Window) -> Area {
    Area {
        x: w.x,
        y: w.y,
        w: w.w,
        h: w.h,
    }
}

fn to_window(a: Area) -> Window {
    Window::new(a.x, a.y, a.w, a.h)
}

/// The pieces whose outputs overlap, in the render's pixels.
struct Cluster {
    /// The pieces, in the apply order.
    members: Vec<usize>,
    /// Where the cluster has a weight, in the render's pixels, cut to the frame.
    out: Area,
    /// What the cluster reads of the node's input, in the render's pixels, cut to the frame (holds `out`).
    read: Area,
    /// The analysis box the cluster reads (the union of its pieces'), which the input is sampled over.
    analysis: Window,
}

/// One Object Removal node of a render: its pieces carried to the render's pixels and made into clusters.
pub(crate) struct RemovalWork {
    pieces: Vec<PieceRef>,
    clusters: Vec<Cluster>,
    geo: RenderGeo,
    /// A plan that ends at the node's key: the weights alone are made, `F` is 0.
    weights_only: bool,
    /// Grain was added before the node ([`grain_reaches`](crate::pipeline::color::grain_reaches)): the fill's grain is not
    /// bounded by the photo's noise.
    unbounded_grain: bool,
    /// What brings a Fill's content to what the node receives ([`RemovalWork::move_content`]); `None` where it is used as it is.
    content_move: Option<ContentMove>,
    /// The job's token: a cluster given up is not kept.
    cancel: CancelToken,
    done: Mutex<Vec<Option<Arc<RemovalPart>>>>,
}

impl RemovalWork {
    /// The node's work over a render, or `None` when nothing of the node is in it (no analysis yet, or no piece in the frame).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        set: &RemovalSet,
        node: u32,
        settings: &RemovalNode,
        geo: RenderGeo,
        frame: Area,
        weights_only: bool,
        unbounded_grain: bool,
        cancel: &CancelToken,
    ) -> Result<Option<Self>, RenderError> {
        let mut views: Vec<_> = set.node(node).filter(|v| v.analysis.is_some()).collect();
        views.sort_by_key(|v| std::cmp::Reverse(v.id));
        let mut pieces = Vec::new();
        for v in views {
            let Some(analysis) = &v.analysis else {
                continue;
            };
            let Some(row) = settings.removal(v.id) else {
                continue;
            };
            let seed = ym_color::removal::grain::seed_of(
                &v.id.to_le_bytes(),
                row.variant.clamp(0, 99) as u32,
            );
            for (index, p) in analysis.pieces.iter().enumerate() {
                pieces.push(PieceRef {
                    analysis: Arc::clone(analysis),
                    index,
                    edge_px: ramp_px(p.band_px, row.edge),
                    seed,
                    band_px: p.band_px,
                    widened: None,
                    part: 0,
                    per_render: geo.at(middle(p.analysis.mask.window)).analysis_per_render(),
                    filter_reach: geo.filter_reach(middle(p.analysis.mask.window)),
                });
            }
        }
        // A reduced render: each render pixel is the mean of a block of the photo, so the picture the node receives holds the mark
        // blurred past `H`. The hole is widened by the reach of that blur, so the whole of the mark is inside it (OR-07c).
        // So it is where a perspective correction shrinks the photo, whose filter is wider there (PC-14).
        if pieces.iter().any(|p| p.reach_px() > 0) {
            let frame_w = Window::new(0, 0, set.frame_px[0], set.frame_px[1]);
            let radius = rim_band_px(Frame {
                width: set.frame_px[0],
                height: set.frame_px[1],
            });
            let stopped = || cancel.is_cancelled();
            let widened: Vec<PieceRef> = {
                let others =
                    |x: i64, y: i64| pieces.iter().any(|q| q.original().mask.in_filled(x, y));
                let mut widened = Vec::with_capacity(pieces.len());
                // The parts of one piece of a removal follow one another and are widened as one.
                for parts in pieces.chunk_by(|a, b| {
                    Arc::ptr_eq(&a.analysis, &b.analysis)
                        && a.analysis.pieces[a.index].index == b.analysis.pieces[b.index].index
                }) {
                    let first = &parts[0];
                    let reach = first.reach_px();
                    if reach == 0 {
                        widened.extend_from_slice(parts);
                        continue;
                    }
                    let wide_edge = first.edge_px.max(RAMP_MIN_OUTPUT_PX * first.per_render);
                    let band = first.band_px.max(wide_edge);
                    if parts.len() == 1 {
                        let wide = widen_piece(
                            first.original(),
                            reach,
                            band,
                            frame_w,
                            radius,
                            &others,
                            &stopped,
                        )
                        .map_err(|_| RenderError::Cancelled)?;
                        widened.push(PieceRef {
                            widened: wide.map(Arc::new),
                            ..first.clone()
                        });
                        continue;
                    }
                    let originals: Vec<&PieceAnalysis> =
                        parts.iter().map(PieceRef::original).collect();
                    let wide =
                        widen_parts(&originals, reach, band, frame_w, radius, &others, &stopped)
                            .map_err(|_| RenderError::Cancelled)?;
                    match wide {
                        Some(wide) => {
                            widened.extend(wide.into_iter().enumerate().map(|(n, w)| PieceRef {
                                part: n,
                                widened: Some(Arc::new(w)),
                                ..first.clone()
                            }))
                        }
                        None => widened.extend_from_slice(parts),
                    }
                }
                widened
            };
            pieces = widened;
        }
        // Each piece's boxes in the render's pixels.
        struct Boxes {
            out: Area,
            read: Area,
        }
        let boxes: Vec<Option<Boxes>> = pieces
            .iter()
            .map(|p| {
                let m = p.piece().mask.window;
                let out = to_area(render_bounds(m, &geo)).intersect(&frame);
                if out.is_empty() {
                    return None;
                }
                let read = to_area(render_bounds(p.read_window(), &geo)).intersect(&frame);
                Some(Boxes {
                    out,
                    read: super::face_pass::union(read, out),
                })
            })
            .collect();
        // Union-find over the pieces by overlap of their outputs, kept in the apply order.
        let n = pieces.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(parent: &mut [usize], i: usize) -> usize {
            let mut r = i;
            while parent[r] != r {
                r = parent[r];
            }
            let mut c = i;
            while parent[c] != r {
                let next = parent[c];
                parent[c] = r;
                c = next;
            }
            r
        }
        for i in 0..n {
            let Some(a) = &boxes[i] else { continue };
            for (j, b) in boxes.iter().enumerate().skip(i + 1) {
                let Some(b) = b else { continue };
                if !a.out.intersect(&b.out).is_empty() {
                    let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                    if ri != rj {
                        parent[rj.max(ri)] = rj.min(ri);
                    }
                }
            }
        }
        let mut clusters: Vec<Cluster> = Vec::new();
        let mut index_of: Vec<Option<usize>> = vec![None; n];
        for i in 0..n {
            let Some(b) = &boxes[i] else { continue };
            let root = find(&mut parent, i);
            let ci = *index_of[root].get_or_insert_with(|| {
                clusters.push(Cluster {
                    members: Vec::new(),
                    out: Area::default(),
                    read: Area::default(),
                    analysis: pieces[i].read_window(),
                });
                clusters.len() - 1
            });
            let c = &mut clusters[ci];
            c.members.push(i);
            c.out = super::face_pass::union(c.out, b.out);
            c.read = super::face_pass::union(c.read, b.read);
            c.analysis = union_window(c.analysis, pieces[i].read_window());
        }
        if clusters.is_empty() {
            return Ok(None);
        }
        let done = Mutex::new(vec![None; clusters.len()]);
        Ok(Some(Self {
            pieces,
            clusters,
            geo,
            weights_only,
            unbounded_grain,
            content_move: None,
            cancel: cancel.clone(),
            done,
        }))
    }

    /// The clusters whose output meets `made` and that an earlier tile of the same render did not make already.
    pub(crate) fn needed_in(&self, made: &Area) -> Vec<usize> {
        (0..self.clusters.len())
            .filter(|&i| !self.clusters[i].out.intersect(made).is_empty() && self.kept(i).is_none())
            .collect()
    }

    /// The clusters whose output meets `made`.
    pub(crate) fn clusters_in(&self, made: &Area) -> Vec<usize> {
        (0..self.clusters.len())
            .filter(|&i| !self.clusters[i].out.intersect(made).is_empty())
            .collect()
    }

    /// What cluster `ci` reads of the node's input.
    pub(crate) fn read(&self, ci: usize) -> Area {
        self.clusters[ci].read
    }

    /// Whether the node's input is read at all (a Show mask view makes the weights alone).
    pub(crate) fn weights_only(&self) -> bool {
        self.weights_only
    }

    /// What cluster `ci` made before, if anything.
    pub(crate) fn kept(&self, ci: usize) -> Option<Arc<RemovalPart>> {
        self.done
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)[ci]
            .clone()
    }

    /// Cluster `ci` made whole from the node's input `rgb` (LogC4 / AWG4, interleaved `f32`) over [`RemovalWork::read`] (`None` for
    /// the weights alone), and kept.
    ///
    /// # Errors
    /// [`RenderError::Color`] for a picture that does not match its area, [`RenderError::Cancelled`] once the job's token is set.
    pub(crate) fn part(
        &self,
        ci: usize,
        rgb: Option<&[f32]>,
    ) -> Result<Arc<RemovalPart>, RenderError> {
        if let Some(kept) = self.kept(ci) {
            return Ok(kept);
        }
        let c = &self.clusters[ci];
        let read = c.read;
        let render_v = match rgb {
            Some(rgb) => {
                if rgb.len() != read.w * read.h * 3 {
                    return Err(RenderError::Color(
                        "The picture does not match what the removal reads.".to_owned(),
                    ));
                }
                Picture::new(
                    to_window(read),
                    rgb.chunks_exact(3)
                        .map(|p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])
                        .collect(),
                )
                .map_err(|e| RenderError::Color(e.to_string()))?
            }
            None => Picture::from_fn(to_window(read), |_, _| [0.0; 3]),
        };
        let geo = self.geo.at(middle(c.analysis));
        let input = geo::analysis_picture(c.analysis, &render_v, &geo);
        // The pieces' bases of this render: a diffusion path's content made from this input, a Fill's brought to the exposure.
        let unknown = |x: i64, y: i64| {
            c.members
                .iter()
                .any(|&m| self.pieces[m].piece().mask.in_filled(x, y))
        };
        let made: Vec<Option<PieceAnalysis>> = c
            .members
            .iter()
            .map(|&m| {
                let p = &self.pieces[m];
                diffuse_piece(p, &input, &unknown).or_else(|| {
                    let by = self.content_move.as_ref().filter(|_| !self.weights_only)?;
                    p.piece().moved(by)
                })
            })
            .collect();
        let runs: Vec<PieceRun<'_>> = c
            .members
            .iter()
            .zip(&made)
            .map(|(&m, own)| {
                let p = &self.pieces[m];
                PieceRun {
                    piece: own.as_ref().unwrap_or_else(|| p.piece()),
                    edge_px: p.edge_px.max(RAMP_MIN_OUTPUT_PX * p.per_render),
                    seed: p.seed,
                    unbounded_grain: self.unbounded_grain,
                }
            })
            .collect();
        let values =
            geo::render_cluster_unless(&runs, &input, &render_v, &geo, to_window(c.out), &|| {
                self.cancel.is_cancelled()
            })
            .ok_or(RenderError::Cancelled)?;
        let mut data = Vec::with_capacity(c.out.w * c.out.h * 4);
        for v in &values {
            match v {
                Some((f, w)) if *w > 0.0 => {
                    if self.weights_only {
                        data.extend_from_slice(&[0.0, 0.0, 0.0, *w as f32]);
                    } else {
                        data.extend_from_slice(&[f[0] as f32, f[1] as f32, f[2] as f32, *w as f32]);
                    }
                }
                _ => data.extend_from_slice(&[0.0; 4]),
            }
        }
        let part = Arc::new(RemovalPart { area: c.out, data });
        self.done
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)[ci] = Some(Arc::clone(&part));
        Ok(part)
    }
}

impl RemovalWork {
    /// The node as plain data for the device (`ym_gpu::kernels::film_stack`, OR-13): each cluster with its output and read areas and what
    /// makes its static data on the device (the gather and carry planes in `f64` from this render's geometry, the packed analysis), and a
    /// fresh slot for the picture it makes in this render.
    pub(crate) fn device_node(&self) -> DeviceRemoval {
        let content_move = self.content_move.as_ref().filter(|_| !self.weights_only);
        DeviceRemoval {
            clusters: (0..self.clusters.len())
                .map(|ci| {
                    let c = &self.clusters[ci];
                    ClusterSpec {
                        out: c.out,
                        read: c.read,
                        prep: self.prep(ci),
                        moved: content_move
                            .filter(|by| by.grades())
                            .map(|by| self.moved_contents(ci, by.clone())),
                        kept: KeptCluster::new(),
                    }
                })
                .collect(),
            weights_only: self.weights_only,
            reexposure: content_move.and_then(ContentMove::exposure_alone),
        }
    }

    /// Gives the node what brings a Fill's content to what the node receives in this render.
    pub(crate) fn move_content(&mut self, by: Option<ContentMove>) {
        self.content_move = by;
    }

    /// The moved contents of cluster `ci`'s pieces for the device, made when the cluster is: one for each piece in the apply
    /// order, `None` for a piece without a content of the analysis.
    fn moved_contents(&self, ci: usize, by: ContentMove) -> MovedContents {
        let pieces: Vec<PieceRef> = self.clusters[ci]
            .members
            .iter()
            .map(|&m| self.pieces[m].clone())
            .collect();
        MovedContents(Arc::new(move || {
            pieces
                .iter()
                .map(|p| match &p.piece().base {
                    Base::Fill { content, .. } => Some(content.moved(&by).data().to_vec()),
                    _ => None,
                })
                .collect()
        }))
    }

    /// What makes cluster `ci`'s data on the device: the pieces in the apply order, with the ramp floor of the render, the planes
    /// from the render's geometry and, for a piece on the diffusion path, the closure that makes its base from the node's input.
    fn prep(&self, ci: usize) -> ClusterPrep {
        let c = &self.clusters[ci];
        let geo = self.geo.at(middle(c.analysis));
        let per_render = geo.analysis_per_render();
        let pieces: Arc<Vec<PieceRef>> =
            Arc::new(c.members.iter().map(|&m| self.pieces[m].clone()).collect());
        let edges: Vec<f64> = pieces
            .iter()
            .map(|p| p.edge_px.max(RAMP_MIN_OUTPUT_PX * p.per_render))
            .collect();
        let (aw, out, read, weights_only) = (c.analysis, c.out, c.read, self.weights_only);
        let unbounded_grain = self.unbounded_grain;
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        format!("{geo:?}").hash(&mut hasher);
        let mut key = vec![
            hasher.finish() as usize,
            usize::from(weights_only),
            aw.x as usize,
            aw.y as usize,
            aw.w,
            aw.h,
            out.x as usize,
            out.y as usize,
            out.w,
            out.h,
            read.x as usize,
            read.y as usize,
        ];
        let mut keep: Vec<Arc<dyn Any + Send + Sync>> = Vec::new();
        for (p, edge) in pieces.iter().zip(&edges) {
            key.extend([
                Arc::as_ptr(&p.analysis) as usize,
                p.index,
                p.part,
                edge.to_bits() as usize,
                p.seed as usize,
                usize::from(unbounded_grain),
            ]);
            keep.push(Arc::clone(&p.analysis) as Arc<dyn Any + Send + Sync>);
        }
        let build_pieces = Arc::clone(&pieces);
        let build: ClusterBuild = Arc::new(move |ctx| {
            let descs: Vec<PieceDesc<'_>> = build_pieces
                .iter()
                .zip(&edges)
                .map(|(p, &edge_px)| PieceDesc {
                    analysis: p.piece(),
                    edge_px,
                    seed: p.seed,
                    unbounded_grain,
                })
                .collect();
            let gather = if weights_only {
                Vec::new()
            } else {
                gather_plane(aw, (read.x, read.y), &geo)
            };
            let carry = carry_plane(to_window(out), aw, &geo);
            ClusterData::new(ctx, aw, &descs, &gather, &carry, (out.w, out.h))
        });
        let diffuse = pieces
            .iter()
            .any(|p| matches!(p.piece().base, Base::Diffuse { .. }))
            .then(|| {
                let pieces = Arc::clone(&pieces);
                Arc::new(move |index: usize, input: &Picture| -> Option<Vec<f32>> {
                    let unknown =
                        |x: i64, y: i64| pieces.iter().any(|p| p.piece().mask.in_filled(x, y));
                    let own = diffuse_piece(pieces.get(index)?, input, &unknown)?;
                    match own.base {
                        Base::Fill { content, .. } => Some(content.data().to_vec()),
                        _ => None,
                    }
                }) as Arc<ym_gpu::kernels::film_stack::DiffuseBox>
            });
        ClusterPrep {
            key,
            keep,
            build,
            diffuse,
            per_render,
        }
    }
}

/// A piece on the diffusion path with its base made from the node's input over `input` (`docs/37` section 3.4, *Thin marks*): the
/// low band by Telea's fill of the pixels of the cluster's holes, the high band of the source the piece's best offset gives, as the
/// content of a `Base::Fill` that agrees with the input outside `H_d` (so the rim mismatch is 0 and the grain adds what the fill
/// lacks). Any other piece is `None`: it is run as the analysis made it.
fn diffuse_piece(
    p: &PieceRef,
    input: &Picture,
    unknown: &dyn Fn(i64, i64) -> bool,
) -> Option<PieceAnalysis> {
    let piece = p.piece();
    let Base::Diffuse { offsets } = &piece.base else {
        return None;
    };
    let mw = piece.mask.window;
    let cells: Vec<(i64, i64)> = (mw.y..mw.y1())
        .flat_map(|y| (mw.x..mw.x1()).map(move |x| (x, y)))
        .filter(|&(x, y)| piece.mask.in_filled(x, y))
        .collect();
    let first = *cells.first()?;
    let offset = offsets.get(first.0, first.1);
    let win = input.window;
    let planes: [Vec<f32>; 3] = std::array::from_fn(|c| {
        input
            .data()
            .iter()
            .map(|p| p[c] as f32)
            .collect::<Vec<f32>>()
    });
    let picture = heal::Picture {
        window: to_area(win),
        planes: [&planes[0], &planes[1], &planes[2]],
    };
    let frame = to_area(win);
    let fill = heal::thin_fill_over(&picture, frame, &cells, unknown, p.band_px, offset);
    // The content: the fill on `H_d`, the input around it, over the box grown by the read margin.
    let g = ym_color::removal::READ_GROW_PX;
    let cw = Window::new(
        mw.x - g,
        mw.y - g,
        mw.w + 2 * g as usize,
        mw.h + 2 * g as usize,
    );
    let mut data = Vec::with_capacity(cw.len() * 3);
    for y in cw.y..cw.y1() {
        for x in cw.x..cw.x1() {
            let v = if piece.mask.in_filled(x, y) {
                fill.get(x, y).unwrap_or_else(|| input.at_clamped(x, y))
            } else {
                input.at_clamped(x, y)
            };
            data.extend(v.map(|c| c as f32));
        }
    }
    let content = ContentGrid::new(
        [cw.x as f64 - 0.5, cw.y as f64 - 0.5],
        [cw.w as f64, cw.h as f64],
        cw.w,
        cw.h,
        data,
    )
    .ok()?;
    let mut own = piece.clone();
    own.base = Base::Fill {
        content,
        offsets: None,
    };
    Some(own)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::graph::{AnalysedPiece, RemovalStatus, RemovalView};
    use crate::settings::{Removal, RemovalSelect, SpotSelect};
    use std::time::{Duration, Instant};
    use ym_color::removal::double::heal_constant_piece;
    use ym_removal::holes::Resolved;
    use ym_removal::skin::OnSkin;

    /// Three Heal spots of a 61 MP photo close to one another, each copying from where the next one's hole is (so the widened source of
    /// one lands in a neighbour for most reaches), and a render at the size of a node thumbnail (160 px: 59 analysis pixels to a render
    /// pixel, so each hole is widened by up to 91 pixels with a ramp of 89).
    fn thumbnail_work(cancel: &CancelToken) -> Result<Option<RemovalWork>, RenderError> {
        let (w, h) = (9504usize, 6336usize);
        let frame_w = Window::new(0, 0, w, h);
        let spots = [
            ([3000.0, 3000.0], 60.0, [700, 0]),
            ([3400.0, 3000.0], 70.0, [-700, 0]),
            ([3300.0, 3400.0], 50.0, [0, -450]),
        ];
        let mut node = RemovalNode::default();
        let mut views = Vec::new();
        for (i, (centre, radius, offset)) in spots.iter().enumerate() {
            let id = i as u32 + 1;
            let mut row = Removal::new(RemovalSelect::Spot(SpotSelect {
                center: [centre[0] / w as f64, centre[1] / h as f64],
                radius: radius / w as f64,
                grow: 0.0,
            }));
            row.id = id;
            node.removals.push(row);
            let piece =
                heal_constant_piece(frame_w, *centre, *radius, 12.0, *offset, 12.0).expect("piece");
            views.push(RemovalView {
                node: 2,
                id,
                status: RemovalStatus::Ready,
                analysis: Some(Arc::new(RemovalAnalysis {
                    node: 2,
                    id,
                    hole_px: 0,
                    object: false,
                    pieces: vec![AnalysedPiece {
                        index: 0,
                        resolved: Resolved::Heal,
                        thickness: 0.01,
                        band_px: 12.0,
                        skin: OnSkin::No,
                        restricted: false,
                        analysis: piece,
                    }],
                })),
                stale: false,
                hole: None,
            });
        }
        let set = RemovalSet {
            views,
            frame_px: [w, h],
        };
        let scale = w as f64 / 160.0;
        let grid = SamplerGrid::new(
            [[scale, 0.0, 0.0], [0.0, scale, 0.0]],
            (w as f64, h as f64),
            (w as f64, h as f64),
            1,
            0,
            true,
        );
        let render = Area::whole(160, 107);
        let geo = RenderGeo::new(grid, (w, h), render).expect("geometry");
        RemovalWork::build(&set, 2, &node, geo, render, false, false, cancel)
    }

    /// The node thumbnail of three close heals made the foreground worker spin for minutes in the widening of their holes, and the job
    /// could not be stopped (`docs/37` section 15, OR-F2).
    #[test]
    fn the_work_of_three_close_heals_at_the_size_of_a_node_thumbnail_is_made_quickly_and_can_be_stopped()
     {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let t = Instant::now();
            let made = thumbnail_work(&CancelToken::new()).map(|w| w.is_some());
            let stopped = CancelToken::new();
            stopped.cancel();
            let t2 = Instant::now();
            let cancelled = thumbnail_work(&stopped).map(|w| w.is_some());
            let _ = tx.send((made, t.elapsed(), cancelled, t2.elapsed()));
        });
        let (made, took, cancelled, took_cancelled) = rx
            .recv_timeout(Duration::from_secs(60))
            .expect("the work of three heals was not made in a minute");
        eprintln!("work of three heals: {took:?}; stopped: {took_cancelled:?}");
        assert!(matches!(made, Ok(true)), "{made:?}");
        assert!(took < Duration::from_secs(20), "{took:?}");
        assert!(
            matches!(cancelled, Err(RenderError::Cancelled)),
            "{cancelled:?}"
        );
        assert!(
            took_cancelled < Duration::from_secs(2),
            "{took_cancelled:?}"
        );
    }
}
