//! The Film node's passes on the CPU reference path (`docs/24-film.md` sections 2.6, 3.9 and 3.9a, `docs/23`
//! section 5.2).
//!
//! A Film node is not per-pixel: halation and the coupler diffusion spread light, and grain needs the pixel's
//! place. The colour chain therefore runs a Film node as a *step that reads a picture the render made before the
//! colour pass* ([`RasterPlanes::film`]) and blends it by the node's mask and Strength, like a corrector's
//! result. This module makes those pictures.
//!
//! For one area `need` of the photo (a view, or a tile of an export) and every live Film node, in the plan's
//! order:
//!
//! 1. the **input** of the node is the chain with its plan stopped at the node's input and no look
//!    ([`ColorChain::render_logc4_f32`]; the node itself bypassed, so its picture is what it reads), run over
//!    `need` grown by the node's halo and by the halos of the Film nodes after it;
//! 2. [`FilmFrame::run_tile`] makes the node's picture over the area the chain after it needs;
//! 3. the picture is kept as a [`FilmPlane`]; the next node's input already sees it.
//!
//! Everything is in **absolute pixels of the photo's extent** (`docs/algorithms/06` section 5.2: the coordinates
//! of an export of the same size), so a tile equals the same pixels of the whole frame bit for bit: the grain's
//! hash and the halation's frame edge are functions of those coordinates and never of the tile.
//!
//! **The device route (F-08b).** [`FilmRender::device_stack`] hands the same steps, as plain data, to
//! `ym_gpu::kernels::film_stack::FilmStack`: the prefix chain, the node's passes over the photo's extent and its baked
//! tables (named by their identity, so the device keeps them and a change of exposure uploads nothing). The areas are the
//! same ones ([`FilmRender::read_area`], [`FilmRender::total_halo`]), and the pictures are made on the device
//! (`docs/24` section 3.9c). A device error on a frame falls back to the CPU path of this module, as the other kernels do.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use ym_color::blur::{self, BlurKind, BlurParams};
use ym_color::consts::Vec3;
use ym_color::display::{ColorChain, Frame as ColorFrame, Layout, OutputTarget};
use ym_color::mask::{PhotoFrame, RasterPlanes};
use ym_color::mask_raster::{Area, CpuPlanes};
use ym_color::plan::Stop;
use ym_color::schedule::{Schedule, StepKind};
use ym_film::spatial::{FilmFrame, Frame as FilmFrameExtent, Plane, Rect as FilmRect, RunOptions};
use ym_gpu::cpu::Rect;
use ym_gpu::cpu::sampler::{GridPositions, Sampled, SamplerGrid};
use ym_gpu::kernels::blur_stack::{BlurWork as BlurDeviceWork, device_kernel};
use ym_gpu::kernels::film_stack::{FilmNodeSpec, FilmStack, FilmWork, NodeWork};

use super::face_pass::{FacePart, FaceWork, ProtectInput, union};
use super::removal_pass::{RemovalPart, RemovalWork, RenderGeo};
use super::{Job, RenderError};
use crate::film::FilmEngine;
use crate::pipeline::color::color_plan;
use crate::pipeline::color::{blur_params_of, grain_reaches, node_plan};
use crate::pipeline::graph::RemovalSet;
use ym_color::removal::reexpose::{ContentMove, Reexposure};

/// The picture one Film node made over an area, LogC4 / AWG4, interleaved f32; or the pictures a Face Refinement node made over
/// its regions (`face_pass`), in which a pixel the retouch left as it was is `NaN` and reads as no picture.
#[derive(Debug, Clone)]
pub(crate) struct FilmPlane {
    parts: Vec<Arc<FacePart>>,
    /// An Object Removal node's clusters (`removal_pass`): the fill and the weight.
    removal: Vec<Arc<RemovalPart>>,
}

impl FilmPlane {
    fn of_film(area: Area, data: Vec<f32>) -> Self {
        Self {
            parts: vec![Arc::new(FacePart { area, data })],
            removal: Vec::new(),
        }
    }

    fn removal_at(&self, ax: i64, ay: i64) -> Option<([f32; 3], f32)> {
        self.removal.iter().find_map(|part| part.at(ax, ay))
    }

    fn at(&self, ax: i64, ay: i64) -> Option<[f32; 3]> {
        for part in &self.parts {
            let area = part.area;
            if ax < area.x || ay < area.y || ax >= area.x1() || ay >= area.y1() {
                continue;
            }
            let i = ((ay - area.y) as usize * area.w + (ax - area.x) as usize) * 3;
            let v = [part.data[i], part.data[i + 1], part.data[i + 2]];
            // `NaN`: the retouch left this pixel as it was.
            return (!v[0].is_nan()).then_some(v);
        }
        None
    }
}

/// The pictures of the Film nodes of a chain over an area.
#[derive(Debug, Clone, Default)]
pub(crate) struct FilmPlanes {
    nodes: BTreeMap<u32, FilmPlane>,
}

/// What a frame being coloured reads besides its camera RGB: the raster planes (over their own window, in
/// absolute pixels) and the Film pictures, with the absolute place of the frame's pixel (0, 0).
#[derive(Debug, Clone, Default)]
pub(crate) struct OwnedPlanes {
    pub rasters: Option<(CpuPlanes, Area)>,
    pub films: FilmPlanes,
    /// The absolute pixel of the frame's first pixel.
    pub origin: (i64, i64),
}

impl RasterPlanes for OwnedPlanes {
    fn value(&self, plane: usize, x: usize, y: usize) -> f64 {
        self.view().value(plane, x, y)
    }

    fn film(&self, node: u32, x: usize, y: usize) -> Option<[f32; 3]> {
        self.view().film(node, x, y)
    }

    fn removal(&self, node: u32, x: usize, y: usize) -> Option<([f32; 3], f32)> {
        self.view().removal(node, x, y)
    }
}

impl OwnedPlanes {
    fn view(&self) -> ChainPlanes<'_> {
        ChainPlanes {
            rasters: self.rasters.as_ref().map(|(p, a)| (p, *a)),
            films: &self.films,
            origin: self.origin,
        }
    }
}

/// [`OwnedPlanes`] by reference, for the chains the passes run over their own areas.
pub(crate) struct ChainPlanes<'a> {
    rasters: Option<(&'a CpuPlanes, Area)>,
    films: &'a FilmPlanes,
    origin: (i64, i64),
}

impl RasterPlanes for ChainPlanes<'_> {
    fn value(&self, plane: usize, x: usize, y: usize) -> f64 {
        let Some((planes, area)) = self.rasters else {
            return 0.0;
        };
        let (ax, ay) = (self.origin.0 + x as i64, self.origin.1 + y as i64);
        if ax < area.x || ay < area.y || ax >= area.x1() || ay >= area.y1() {
            return 0.0;
        }
        planes.value(plane, (ax - area.x) as usize, (ay - area.y) as usize)
    }

    fn film(&self, node: u32, x: usize, y: usize) -> Option<[f32; 3]> {
        let plane = self.films.nodes.get(&node)?;
        plane.at(self.origin.0 + x as i64, self.origin.1 + y as i64)
    }

    fn removal(&self, node: u32, x: usize, y: usize) -> Option<([f32; 3], f32)> {
        let plane = self.films.nodes.get(&node)?;
        plane.removal_at(self.origin.0 + x as i64, self.origin.1 + y as i64)
    }
}

/// The camera RGB the passes read: a sampled picture, where it is in the photo's extent, and the geometry that
/// places its pixels in the photo (for the mask shapes upstream of a Film node).
pub(crate) struct Cover<'a> {
    pub sampled: &'a Sampled,
    /// The area of the photo's extent the picture covers.
    pub area: Area,
    pub grid: Option<&'a SamplerGrid>,
    /// The grid pixel of the picture's first pixel.
    pub grid_off: (usize, usize),
}

/// What makes a node's picture.
enum StepWork {
    /// A Film node's passes.
    Film(Box<FilmFrame>),
    /// A Face Refinement node's retouch of its regions.
    Face(Box<FaceWork>),
    /// A Blur node (`docs/33` section 6): the oracle of `ym_color::blur` over the picture it reads and its mask.
    Blur(Box<BlurWork>),
    /// An Object Removal node's fill and weights over its clusters (`removal_pass`).
    Removal(Box<RemovalWork>),
}

/// A Blur node's work: what `ym_color::blur` runs and the chain that makes the node's mask `m` (its plan stopped at the node's
/// `m`, as the Show mask view's).
struct BlurWork {
    params: BlurParams,
    mask: Arc<ColorChain>,
}

struct FilmStepRun {
    id: u32,
    work: StepWork,
    halo: usize,
    prefix: Arc<ColorChain>,
    /// The Film nodes whose pictures this one reads: its ancestors in the plan's graph.
    reads: Vec<u32>,
}

/// The Film nodes of one chain, ready to make their pictures over areas of one photo extent.
pub(crate) struct FilmRender {
    frame: Area,
    steps: Vec<FilmStepRun>,
    threads: usize,
}

/// The geometry that carries the Removal analyses (the photo frame at full resolution) to a render with the final image at
/// `image` within its extent: the grid of the final image at that size, counted from the image's first pixel.
/// `None` for a photo with no analysis, or a render whose image is not the photo's (a DNG's upright picture), which the removal
/// does not touch.
fn removal_geo(
    job: &mut Job<'_>,
    set: &RemovalSet,
    image: Area,
) -> Result<Option<RenderGeo>, RenderError> {
    if set.frame_px[0] == 0 || image.is_empty() {
        return Ok(None);
    }
    let plan = job.plan()?;
    let geom = job.geometry()?;
    let (fw, fh) = geom.output_size(plan.out_w, plan.out_h);
    // The same shape as the final image, at whatever scale.
    if (image.w * fh).abs_diff(image.h * fw) > 2 * fw.max(fh) {
        tracing::warn!(
            ?image,
            fw,
            fh,
            "the render's image is not the photo's: the Removal node is left out"
        );
        return Ok(None);
    }
    let grid = geom
        .grid((plan.out_w, plan.out_h), (image.w, image.h))
        .sampler_grid();
    Ok(RenderGeo::new(
        grid,
        (set.frame_px[0], set.frame_px[1]),
        image,
    ))
}

/// The photo frame of a render whose final image is at `image` under a perspective correction, whose scale changes
/// over the photo: `None` without one.
fn corrected_photo(job: &mut Job<'_>, image: Area) -> Result<Option<PhotoFrame>, RenderError> {
    let geom = job.geometry()?;
    if geom.correction.is_none() || image.is_empty() {
        return Ok(None);
    }
    let plan = job.plan()?;
    let grid = geom
        .grid((plan.out_w, plan.out_h), (image.w, image.h))
        .sampler_grid();
    Ok(Some(grid.photo_frame()))
}

/// `params` for a picture made over `frame` that holds the final image at `image`: the Blur's lengths are shares of the
/// long edge and Zoom's centre a fraction of the frame it is given, which is the extent, so both are restated for it. A
/// frame that is the image leaves every number as it is.
fn blur_in_extent(mut params: BlurParams, frame: Area, image: Area) -> BlurParams {
    let long = |a: Area| a.w.max(a.h).max(1) as f64;
    let share = long(image) / long(frame);
    let within = |c: f64, x: i64, photo: usize, all: usize| {
        let all = all.max(1) as f64;
        c * (photo as f64 / all) + x as f64 / all
    };
    match &mut params.kind {
        BlurKind::Soft { radius } | BlurKind::Lens { radius, .. } => *radius *= share,
        BlurKind::Motion { length, .. } => *length *= share,
        BlurKind::Zoom { center, .. } => {
            center[0] = within(center[0], image.x - frame.x, image.w, frame.w);
            center[1] = within(center[1], image.y - frame.y, image.h, frame.h);
        }
    }
    params
}

fn film_error(e: &impl std::fmt::Display) -> RenderError {
    RenderError::Color(e.to_string())
}

fn engine_for(job: &Job<'_>) -> Result<Arc<FilmEngine>, RenderError> {
    let root = match job.options().data_root.clone() {
        Some(r) => r,
        None => crate::data_dir::find_data_dir().map_err(|e| film_error(&e))?,
    };
    FilmEngine::shared(&root).map_err(|e| film_error(&e))
}

fn threads_of(job: &Job<'_>) -> usize {
    match job.options().threads {
        0 => std::thread::available_parallelism().map_or(1, usize::from),
        n => n,
    }
}

impl FilmRender {
    /// The Film nodes of `grade`'s chain over a photo extent `frame` (absolute pixels, normally from `(0, 0)`),
    /// for a render into `target`. The pictures are made over `frame`; `image` is the final image at the render's
    /// scale within it, and every size and place of a node is taken from it. An export's image is its frame. `None` when the chain has no Film node that does anything.
    ///
    /// # Errors
    ///
    /// [`RenderError::Color`] when the film data is missing or damaged.
    pub(crate) fn build(
        job: &mut Job<'_>,
        chain: &ColorChain,
        frame: Area,
        image: Area,
        target: OutputTarget,
    ) -> Result<Option<Self>, RenderError> {
        if !chain.has_films() {
            return Ok(None);
        }
        let _span = ym_gpu::perf::span(ym_gpu::perf::Stage::FilmBuild);
        let settings = &job.src.settings;
        let extent = FilmFrameExtent {
            width: frame.w,
            height: frame.h,
        };
        let photo = FilmFrameExtent {
            width: image.w,
            height: image.h,
        };
        let offset = (
            usize::try_from(image.x - frame.x).unwrap_or(0),
            usize::try_from(image.y - frame.y).unwrap_or(0),
        );
        let mut engine = None;
        let mut steps = Vec::new();
        let film_reads = chain.film_reads();
        // The analyses of the Removal nodes and the geometry that carries them to this render, made once, when a node needs them.
        let mut removals: Option<(RemovalSet, Option<RenderGeo>)> = None;
        for id in chain.film_nodes() {
            let (mut work, halo) = if let Some(node) = settings.nodes.film(id) {
                // A bypassed node and one at Strength 0 pass their input through: nothing to make.
                if node.is_inert() {
                    continue;
                }
                if engine.is_none() {
                    engine = Some(engine_for(job)?);
                }
                let Some(engine) = engine.as_ref() else {
                    continue;
                };
                let film = engine
                    .frame_for(node, target)
                    .map_err(|e| film_error(&e))?
                    .in_photo(photo, offset.0, offset.1);
                let halo = film.halos(extent).total();
                (StepWork::Film(Box::new(film)), halo)
            } else if let Some(node) = settings.nodes.face_refinement(id) {
                // A Face Refinement node: its regions at this frame's scale. It reads nothing beyond them (`widen` grows what a
                // render asks for to the regions it meets), so its reach is 0.
                if node.is_inert() {
                    continue;
                }
                let Some(entry) = job.faces_entry() else {
                    continue;
                };
                let Some(work) = FaceWork::build(
                    &entry,
                    node,
                    frame,
                    image,
                    crate::pipeline::color::protect_row(node),
                    corrected_photo(job, image)?,
                ) else {
                    continue;
                };
                (StepWork::Face(Box::new(work)), 0)
            } else if let Some(node) = settings.nodes.blur(id) {
                // A bypassed node and one whose amount is 0 pass their input through: nothing to make.
                if node.is_inert() {
                    continue;
                }
                let blur = blur_in_extent(blur_params_of(node), frame, image);
                let reach = blur::reach_px(&blur, frame.w, frame.h);
                let mut mask_params = chain.params().clone();
                mask_params.nodes.plan = node_plan(&settings.nodes, Stop::Mask(id))?;
                mask_params.look = None;
                if let Some(step) = mask_params.films.get_mut(&id) {
                    step.bypass = true;
                }
                let mask = Arc::new(ColorChain::new(&mask_params).map_err(|e| film_error(&e))?);
                (
                    StepWork::Blur(Box::new(BlurWork { params: blur, mask })),
                    reach,
                )
            } else if let Some(node) = settings.nodes.removal(id) {
                // A node that does nothing has Strength 0 in the chain and is not here; one with no analysis yet, or none of whose
                // pieces is in the frame, makes no weight: it is the input, with a key of 0.
                if node.bypass {
                    continue;
                }
                if removals.is_none() {
                    let set = if job.is_export() {
                        job.r.removals_export(job.src, job.cancel)?
                    } else {
                        job.r.removals_viewer(job.src)?
                    };
                    let geo = removal_geo(job, &set, image)?;
                    removals = Some((set, geo));
                }
                let Some((set, Some(geo))) = removals.as_ref() else {
                    continue;
                };
                let weights_only = !chain.removal_needs_picture(id);
                // Decided here, not in the analysis, so that a Film node or its grain changes the picture and nothing else.
                let unbounded = grain_reaches(&job.src.settings, id);
                let Some(work) = RemovalWork::build(
                    set,
                    id,
                    node,
                    *geo,
                    frame,
                    weights_only,
                    unbounded,
                    job.cancel,
                )?
                else {
                    continue;
                };
                (StepWork::Removal(Box::new(work)), 0)
            } else {
                continue;
            };
            let mut params = chain.params().clone();
            params.nodes.plan = node_plan(&settings.nodes, Stop::Picture(id))?;
            params.look = None;
            if let Some(step) = params.films.get_mut(&id) {
                step.bypass = true;
            }
            let prefix = Arc::new(ColorChain::new(&params).map_err(|e| film_error(&e))?);
            if let StepWork::Removal(removal) = &mut work {
                // A Fill's content was made at Input exposure 0 EV from a picture no node had graded.
                let color = color_plan(job.src)?;
                let reexposure = Reexposure::new(&color.tone, color.fused.exposure_ev());
                removal.move_content(ContentMove::new(reexposure, &prefix));
            }
            steps.push(FilmStepRun {
                id,
                work,
                halo,
                prefix,
                reads: film_reads.get(&id).cloned().unwrap_or_default(),
            });
        }
        if steps.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self {
            frame,
            steps,
            threads: threads_of(job),
        }))
    }

    /// The reach of a Film node's picture (its halo), or `None` for a node that is not one of this render's.
    pub(crate) fn reach_of(&self, node: u32) -> Option<usize> {
        self.steps.iter().find(|s| s.id == node).map(|s| s.halo)
    }

    /// The scheduler's schedule of the Film nodes alone (`ym_color::schedule`): their made and read areas.
    pub(crate) fn schedule(&self) -> Schedule {
        // Each node reads the pictures of its ancestors in the plan's graph, not every earlier node's.
        let deps = self
            .steps
            .iter()
            .enumerate()
            .map(|(i, s)| {
                (0..i)
                    .filter(|&j| s.reads.contains(&self.steps[j].id))
                    .collect()
            })
            .collect();
        Schedule::new(self.steps.iter().map(|s| match s.work {
            StepWork::Blur(_) => StepKind::Blur.declared(s.halo),
            StepWork::Removal(_) => StepKind::Removal.declared(s.halo),
            StepWork::Film(_) | StepWork::Face(_) => StepKind::Film.declared(s.halo),
        }))
        .with_picture_deps(deps)
    }

    /// The pixels of the photo the Film nodes read beyond the pixels they make: the sum of their halos (a node
    /// after another reads the other's picture over its own halo).
    pub(crate) fn total_halo(&self) -> usize {
        self.schedule().total_reach()
    }

    /// The Film, Face Refinement and Blur nodes as plain data for the device (`ym_gpu::kernels::film_stack`): the prefix chain, and
    /// for a Film node the passes over the photo's extent, the scalars and the tables, for a Face Refinement node its regions
    /// with the CPU's plan of each (`docs/27` S-13), for a Blur node its numbers, its mask chain, its reach and the type's
    /// device kernel (`ym_gpu::kernels::blur_stack::device_kernel`; none while the type's task has not landed, and the device
    /// refuses the node by its type).
    ///
    /// # Errors
    ///
    /// [`RenderError::Mask`] when the face library refuses a region.
    pub(crate) fn device_stack(&self) -> Result<FilmStack, RenderError> {
        let _span = ym_gpu::perf::span(ym_gpu::perf::Stage::FilmBuild);
        let extent = FilmFrameExtent {
            width: self.frame.w,
            height: self.frame.h,
        };
        let mut steps = Vec::with_capacity(self.steps.len());
        // The ids of the nodes the device runs: every node of the render's (an Object Removal node's clusters are made by
        // `ym_gpu::kernels::removal`, OR-13).
        let on_device: Vec<u32> = self.steps.iter().map(|s| s.id).collect();
        for s in &self.steps {
            let work = match &s.work {
                StepWork::Removal(removal) => NodeWork::Removal(Arc::new(removal.device_node())),
                StepWork::Film(film) => NodeWork::Film(Box::new(FilmWork {
                    plan: Arc::new(crate::film::device_plan(film, extent)),
                    scalars: crate::film::device_scalars(film.baked()),
                    tables: crate::film::device_tables(film.baked()),
                })),
                StepWork::Face(face) => NodeWork::Face(Arc::new(face.device_node()?)),
                // A Blur node: the scaffold's passes (`ym_gpu::kernels::blur_stack`) with the type's kernel, which a type
                // whose task has not landed does not have: the device then refuses the node by its type and the CPU makes
                // the frame (`RenderReport::cpu_reason`), as the oracle does here.
                StepWork::Blur(blur) => NodeWork::Blur(Box::new(BlurDeviceWork {
                    params: blur.params,
                    mask: Arc::clone(&blur.mask),
                    reach: s.halo,
                    kernel: device_kernel(&blur.params),
                })),
            };
            steps.push(FilmNodeSpec {
                node: s.id,
                prefix: Arc::clone(&s.prefix),
                work,
                reads: Some(
                    s.reads
                        .iter()
                        .copied()
                        .filter(|id| on_device.contains(id))
                        .collect(),
                ),
            });
        }
        Ok(FilmStack::new(self.frame, steps))
    }

    /// The area a render must ask for to get `need` of the pictures: `need` grown to hold, whole, every face region that the
    /// picture of a Face Refinement node is demanded over, and the reach of the protection plane around it. A render that
    /// makes the pictures of an area (a view, a tile of an export) uses this area where it would use `need`.
    ///
    /// The demand of a node is the area the nodes after it read of its picture: `need` for the last, `need` grown by a Film
    /// node's halo for a node before it (`docs/27` S-11b2: a halo that cut a region left that part unretouched). A region
    /// that joins the area makes a wider demand upstream, so the growth goes on to a fixed point (at most one round per
    /// region); the protection plane's reach is added at the end and widens no demand.
    pub(crate) fn widen(&self, need: Area) -> Area {
        let has_region = self
            .steps
            .iter()
            .any(|s| matches!(s.work, StepWork::Face(_) | StepWork::Removal(_)));
        if !has_region || need.is_empty() {
            return need;
        }
        let schedule = self.schedule();
        let mut core = need;
        let mut joined: Vec<(usize, usize)> = Vec::new();
        let mut joined_clusters: Vec<(usize, usize)> = Vec::new();
        loop {
            let made = schedule.infer(core, &self.frame).made;
            let mut grew = false;
            for (i, s) in self.steps.iter().enumerate() {
                match &s.work {
                    StepWork::Face(face) => {
                        for ri in face.needed_in(&made[i]) {
                            if joined.contains(&(i, ri)) {
                                continue;
                            }
                            joined.push((i, ri));
                            let next = union(core, face.region(ri));
                            grew |= next != core;
                            core = next;
                        }
                    }
                    // A cluster of removal pieces is made whole from what it reads: the render holds that area.
                    StepWork::Removal(work) => {
                        for ci in work.needed_in(&made[i]) {
                            if joined_clusters.contains(&(i, ci)) {
                                continue;
                            }
                            joined_clusters.push((i, ci));
                            let next = union(core, work.read(ci));
                            grew |= next != core;
                            core = next;
                        }
                    }
                    StepWork::Film(_) | StepWork::Blur(_) => {}
                }
            }
            if !grew {
                break;
            }
        }
        joined
            .iter()
            .fold(core, |out, &(i, ri)| match &self.steps[i].work {
                StepWork::Face(face) => union(out, face.region_with_protect(ri)),
                StepWork::Film(_) | StepWork::Blur(_) | StepWork::Removal(_) => out,
            })
    }

    /// The area the first Film node reads for `need`: `need` grown by every halo, cut to the photo's extent.
    pub(crate) fn read_area(&self, need: Area) -> Area {
        self.schedule().infer(self.widen(need), &self.frame).source
    }

    /// The pictures of the Film nodes over `need` (cut to the photo's extent). `rasters` are the raster planes
    /// of the chain over their window; `cover` must hold [`FilmRender::read_area`] of `need`.
    ///
    /// # Errors
    ///
    /// [`RenderError::Cancelled`] and the errors of the chains and of the passes.
    pub(crate) fn planes(
        &self,
        job: &mut Job<'_>,
        need: Area,
        cover: &Cover<'_>,
        rasters: Option<(&CpuPlanes, Area)>,
    ) -> Result<FilmPlanes, RenderError> {
        // What the pixels asked for demand of each node's picture, before the area grows to hold whole regions.
        let demanded = self.schedule().infer(need, &self.frame).made;
        let need = self.widen(need);
        let areas = self.schedule().infer(need, &self.frame);
        let (made, read, want) = (areas.made, areas.read, areas.source);
        if want.is_empty() {
            return Ok(FilmPlanes::default());
        }
        if !cover.area.contains(&want) {
            return Err(RenderError::Color(
                "The picture does not cover what the Film node reads.".to_owned(),
            ));
        }
        let mut done = FilmPlanes::default();
        let extent = FilmFrameExtent {
            width: self.frame.w,
            height: self.frame.h,
        };
        for (i, step) in self.steps.iter().enumerate() {
            job.check()?;
            if let StepWork::Face(face) = &step.work {
                let parts = self.face_parts(
                    job,
                    step,
                    face,
                    (made[i], demanded[i]),
                    cover,
                    rasters,
                    &done,
                )?;
                done.nodes.insert(
                    step.id,
                    FilmPlane {
                        parts,
                        removal: Vec::new(),
                    },
                );
                continue;
            }
            if let StepWork::Blur(work) = &step.work {
                let plane =
                    self.blur_plane(job, step, work, (made[i], read[i]), cover, rasters, &done)?;
                done.nodes.insert(step.id, plane);
                continue;
            }
            if let StepWork::Removal(work) = &step.work {
                let removal = self.removal_parts(
                    job,
                    step,
                    work,
                    (made[i], demanded[i]),
                    cover,
                    rasters,
                    &done,
                )?;
                done.nodes.insert(
                    step.id,
                    FilmPlane {
                        parts: Vec::new(),
                        removal,
                    },
                );
                continue;
            }
            let StepWork::Film(film) = &step.work else {
                continue;
            };
            let a = read[i];
            let (w, h) = (a.w, a.h);
            let (ox, oy) = ((a.x - cover.area.x) as usize, (a.y - cover.area.y) as usize);
            let sub = cover.sampled.img.extract(Rect::new(ox, oy, w, h));
            let positions = cover
                .grid
                .filter(|_| step.prefix.uses_photo_position())
                .map(|g| {
                    (
                        GridPositions::new(g, (cover.grid_off.0 + ox, cover.grid_off.1 + oy)),
                        g.photo_frame(),
                    )
                });
            let view = ChainPlanes {
                rasters,
                films: &done,
                origin: (a.x, a.y),
            };
            let mut frame = ColorFrame::planar(w, h, &sub.data).map_err(|e| film_error(&e))?;
            if let Some((map, photo)) = &positions {
                frame = frame.with_photo(map, *photo);
            }
            let frame = frame.with_rasters(&view);
            let mut logc4 = vec![0.0f32; 3 * w * h];
            step.prefix
                .render_logc4_f32(&frame, Layout::Interleaved, &mut logc4, self.threads)
                .map_err(|e| film_error(&e))?;
            job.check()?;
            let input = Plane {
                rect: FilmRect {
                    x0: a.x as usize,
                    y0: a.y as usize,
                    x1: a.x1() as usize,
                    y1: a.y1() as usize,
                },
                data: logc4,
            };
            let m = made[i];
            let tile = FilmRect {
                x0: m.x as usize,
                y0: m.y as usize,
                x1: m.x1() as usize,
                y1: m.y1() as usize,
            };
            let out = film
                .run_tile(
                    extent,
                    tile,
                    &input,
                    RunOptions {
                        threads: self.threads,
                        poison: false,
                    },
                )
                .map_err(|e| film_error(&e))?;
            done.nodes.insert(step.id, FilmPlane::of_film(m, out.data));
        }
        Ok(done)
    }

    /// A chain over the area `a` of the photo's extent: its LogC4 / AWG4 values (f32, interleaved), from the camera picture
    /// `cover` holds. `done` are the pictures of the nodes made so far, which a chain reads.
    fn chain_over(
        &self,
        job: &Job<'_>,
        chain: &ColorChain,
        a: Area,
        cover: &Cover<'_>,
        rasters: Option<(&CpuPlanes, Area)>,
        done: &FilmPlanes,
    ) -> Result<Vec<f32>, RenderError> {
        let (w, h) = (a.w, a.h);
        let (ox, oy) = ((a.x - cover.area.x) as usize, (a.y - cover.area.y) as usize);
        let sub = cover.sampled.img.extract(Rect::new(ox, oy, w, h));
        let positions = cover.grid.filter(|_| chain.uses_photo_position()).map(|g| {
            (
                GridPositions::new(g, (cover.grid_off.0 + ox, cover.grid_off.1 + oy)),
                g.photo_frame(),
            )
        });
        let view = ChainPlanes {
            rasters,
            films: done,
            origin: (a.x, a.y),
        };
        let mut frame = ColorFrame::planar(w, h, &sub.data).map_err(|e| film_error(&e))?;
        if let Some((map, photo)) = &positions {
            frame = frame.with_photo(map, *photo);
        }
        let frame = frame.with_rasters(&view);
        let mut out = vec![0.0f32; 3 * w * h];
        chain
            .render_logc4_f32(&frame, Layout::Interleaved, &mut out, self.threads)
            .map_err(|e| film_error(&e))?;
        job.check()?;
        Ok(out)
    }

    /// The picture a Blur node makes over `made`, from the picture it reads and its mask over `read` (`made` grown by its
    /// reach, cut to the frame): `ym_color::blur::apply_fast` (the types' fast methods, held to the oracle `apply`) in f64 on bands of the rows of `made`, each read over its own rows
    /// grown by the reach. A pixel's sums are the frame's in-frame taps inside the reach, whatever the band, so the picture is
    /// the same bit for bit for every tile and every thread count (`docs/33` section 3.8). A band whose own pixels all have
    /// `m = 0` is the input.
    #[allow(clippy::too_many_arguments)]
    fn blur_plane(
        &self,
        job: &mut Job<'_>,
        step: &FilmStepRun,
        work: &BlurWork,
        (made, read): (Area, Area),
        cover: &Cover<'_>,
        rasters: Option<(&CpuPlanes, Area)>,
        done: &FilmPlanes,
    ) -> Result<FilmPlane, RenderError> {
        let input = self.chain_over(job, &step.prefix, read, cover, rasters, done)?;
        let mask = self.chain_over(job, &work.mask, read, cover, rasters, done)?;
        let v: Vec<Vec3> = input
            .chunks_exact(3)
            .map(|p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])
            .collect();
        let m: Vec<f64> = mask.chunks_exact(3).map(|p| f64::from(p[0])).collect();
        let reach = step.halo as i64;
        let extent = (self.frame.w, self.frame.h);
        // The rows of `made` in bands, one per thread (at least 8 rows each).
        let bands = self.threads.clamp(1, (made.h / 8).max(1));
        let rows: Vec<(i64, i64)> = (0..bands)
            .map(|b| {
                (
                    made.y + (made.h * b / bands) as i64,
                    made.y + (made.h * (b + 1) / bands) as i64,
                )
            })
            .collect();
        let run = |&(y0, y1): &(i64, i64)| -> Result<Vec<Vec3>, RenderError> {
            let own = |y: i64| (y - read.y) as usize * read.w;
            let (x0c, x1c) = ((made.x - read.x) as usize, (made.x1() - read.x) as usize);
            let all_zero =
                (y0..y1).all(|y| m[own(y) + x0c..own(y) + x1c].iter().all(|&q| q == 0.0));
            if all_zero {
                let mut out = Vec::with_capacity((y1 - y0) as usize * made.w);
                for y in y0..y1 {
                    out.extend_from_slice(&v[own(y) + x0c..own(y) + x1c]);
                }
                return Ok(out);
            }
            // The window: the band grown by the reach, cut to what was read.
            let (wy0, wy1) = ((y0 - reach).max(read.y), (y1 + reach).min(read.y1()));
            let rows = (wy0 - read.y) as usize..(wy1 - read.y) as usize;
            let frame = blur::Frame {
                full_w: extent.0,
                full_h: extent.1,
                x0: read.x as usize,
                y0: wy0 as usize,
            };
            let (lo, hi) = (rows.start * read.w, rows.end * read.w);
            // Only the band's own rows are made (`apply_fast_rows`): the window is read whole, the gather and the blend run over
            // the band, the same bits as the whole window's rows.
            let own_rows = (y0 - wy0) as usize..(y1 - wy0) as usize;
            let window = blur::apply_fast_rows(
                &v[lo..hi],
                &m[lo..hi],
                read.w,
                rows.len(),
                &work.params,
                &frame,
                own_rows,
            )
            .map_err(|e| film_error(&e))?;
            let mut out = Vec::with_capacity((y1 - y0) as usize * made.w);
            for r in 0..(y1 - y0) as usize {
                out.extend_from_slice(&window[r * read.w + x0c..r * read.w + x1c]);
            }
            Ok(out)
        };
        let parts: Vec<Result<Vec<Vec3>, RenderError>> = if rows.len() == 1 {
            vec![run(&rows[0])]
        } else {
            std::thread::scope(|scope| {
                let handles: Vec<_> = rows.iter().map(|b| scope.spawn(|| run(b))).collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(RenderError::Color("A Blur thread stopped.".to_owned()))
                        })
                    })
                    .collect()
            })
        };
        job.check()?;
        let mut data = Vec::with_capacity(3 * made.w * made.h);
        for part in parts {
            for p in part? {
                data.extend(p.map(|c| c as f32));
            }
        }
        Ok(FilmPlane::of_film(made, data))
    }

    /// The clusters of an Object Removal node's pieces that meet `made`: for each, the prefix chain over what it reads (the node's
    /// input), then the fill and the weight ([`RemovalWork::part`]). A cluster an earlier tile of the same render made is not made
    /// again, so a tile equals the whole frame.
    #[allow(clippy::too_many_arguments)]
    fn removal_parts(
        &self,
        job: &mut Job<'_>,
        step: &FilmStepRun,
        work: &RemovalWork,
        (made, demanded): (Area, Area),
        cover: &Cover<'_>,
        rasters: Option<(&CpuPlanes, Area)>,
        done: &FilmPlanes,
    ) -> Result<Vec<Arc<RemovalPart>>, RenderError> {
        let mut parts = Vec::new();
        for ci in work.clusters_in(&made) {
            if let Some(kept) = work.kept(ci) {
                parts.push(kept);
                continue;
            }
            job.check()?;
            let a = work.read(ci);
            if work.weights_only() {
                parts.push(work.part(ci, None)?);
                continue;
            }
            if !cover.area.contains(&a) {
                // `FilmRender::widen` holds whole every cluster the demand meets; this one is met by the margin of the area alone.
                if a.intersect(&demanded).is_empty() {
                    tracing::debug!(
                        ?a,
                        "a removal cluster outside what the render demands is not made"
                    );
                } else {
                    tracing::warn!(
                        ?a,
                        ?demanded,
                        "a removal cluster is cut by the picture the node reads; it is left as it was"
                    );
                }
                continue;
            }
            let logc4 = self.chain_over(job, &step.prefix, a, cover, rasters, done)?;
            parts.push(work.part(ci, Some(&logc4))?);
        }
        Ok(parts)
    }

    /// The pictures of a Face Refinement node's regions that meet `made`: for each, the prefix chain over the region (the
    /// node's input), then the retouch of it (`face_pass`). A region met by an earlier tile of the same export is not made again.
    #[allow(clippy::too_many_arguments)]
    fn face_parts(
        &self,
        job: &mut Job<'_>,
        step: &FilmStepRun,
        face: &FaceWork,
        (made, demanded): (Area, Area),
        cover: &Cover<'_>,
        rasters: Option<(&CpuPlanes, Area)>,
        done: &FilmPlanes,
    ) -> Result<Vec<Arc<FacePart>>, RenderError> {
        let mut parts = Vec::new();
        for ri in face.regions_in(&made) {
            if let Some(kept) = face.kept(ri) {
                parts.push(kept);
                continue;
            }
            job.check()?;
            let a = face.region(ri);
            if !cover.area.contains(&a) {
                // `FilmRender::widen` holds whole every region the pixels demanded of this node meet; this is a region that
                // only the margin of the area meets (the protection plane's reach), whose pixels no output reads.
                if a.intersect(&demanded).is_empty() {
                    tracing::debug!(
                        ?a,
                        "a face region outside what the render demands is not made"
                    );
                } else {
                    // Never expected: `widen` holds whole every region the demand meets.
                    tracing::warn!(
                        ?a,
                        ?demanded,
                        "a face region is cut by the picture the node reads; it is left unretouched"
                    );
                    job.note_face_region_cut();
                }
                continue;
            }
            let prefix_started = Instant::now();
            let (w, h) = (a.w, a.h);
            let (ox, oy) = ((a.x - cover.area.x) as usize, (a.y - cover.area.y) as usize);
            let sub = cover.sampled.img.extract(Rect::new(ox, oy, w, h));
            let positions = cover
                .grid
                .filter(|_| step.prefix.uses_photo_position())
                .map(|g| {
                    (
                        GridPositions::new(g, (cover.grid_off.0 + ox, cover.grid_off.1 + oy)),
                        g.photo_frame(),
                    )
                });
            let view = ChainPlanes {
                rasters,
                films: done,
                origin: (a.x, a.y),
            };
            let mut frame = ColorFrame::planar(w, h, &sub.data).map_err(|e| film_error(&e))?;
            if let Some((map, photo)) = &positions {
                frame = frame.with_photo(map, *photo);
            }
            let frame = frame.with_rasters(&view);
            let mut logc4 = vec![0.0f32; 3 * w * h];
            step.prefix
                .render_logc4_f32(&frame, Layout::Interleaved, &mut logc4, self.threads)
                .map_err(|e| film_error(&e))?;
            job.check()?;
            tracing::debug!(
                w,
                h,
                prefix_ms = prefix_started.elapsed().as_secs_f64() * 1000.0,
                "the prefix chain over a face region"
            );
            let guide = |rgb: [f64; 3]| step.prefix.guide_pixel(rgb);
            let protect = cover.grid.and_then(|grid| {
                face.protect_mask(
                    ri,
                    &ProtectInput {
                        grid,
                        grid_off: cover.grid_off,
                        area: cover.area,
                        planar: &cover.sampled.img.data,
                        outside: cover.sampled.outside.as_deref(),
                        guide: &guide,
                    },
                )
            });
            parts.push(face.part(ri, &logc4, protect.as_ref())?);
        }
        Ok(parts)
    }
}
