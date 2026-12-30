//! The analyses of the Object Removal node in the render graph (`docs/37-object-removal.md` sections 3.2, 3.3, 3.8 and 6.2).
//!
//! A removal's **analysis** answers: for each pixel of the hole, which pixel of the photo does it copy? It is made per removal, from
//! **the Input's picture in the photo frame at full resolution, read as windows** ([`Renderer::removal_window`]: the camera's own lens
//! corrections, the Input's colour at 0 EV, no look, no crop, no turn, no output sharpening, on the CPU reference path of the renderer
//! that has no device, so the picture and the field are the same bytes on every machine). It follows the Relight surface worker and
//! cache (`graph/surface.rs`) in structure:
//!
//! * **The key** ([`RemovalKey`]) names what an analysis was made from: the picture (the file, the raw group's numbers and the Input's
//!   colour with its exposure left out, as the surface's key does), the analyser, the rules' version, the removal's selection, method,
//!   source and variant, and the **holes that meet its window** (the node's other removals and earlier Removal nodes', which are never
//!   a source). **It leaves out** the Input's exposure, every node's trim and grade, Edge, the eye, the look, the crop, turn and lens
//!   sliders, and the other removals that do not meet the window. The key of a removal is a function of the settings alone, so a viewer
//!   asks for it on every frame; the overlap test it uses is conservative (a selection's box grown by the largest search radius its
//!   method can have), which only ever re-analyses more, never less, than the exact windows would.
//! * **The cache** ([`RemovalSlot`]) lives in the photo's graph, in memory, and never touches the disk: the latest analysis of each
//!   removal (by node and id), whatever key it was made under, with the holes the worker built.
//! * **The worker** ([`Renderer::removal_prepare`]) makes the analyses in the background: one worker per photo that waits
//!   [`PREPARE_DEBOUNCE`] (150 ms) after the last change, then analyses the removals whose key has no analysis, node by node in the plan's
//!   order and removal by removal in the order of the ids, on one thread, and tells the listener ([`RemovalPhase`]) with a progress
//!   ([`Renderer::removal_progress`]: "Finding… (n of m)").
//! * **A viewer never waits** ([`Renderer::removals_viewer`]): it takes the analysis the photo has for the key, otherwise the latest one
//!   made under another key (Kelvin moved: the old field is used meanwhile; a selection edited: the old fix is kept **where the old and
//!   the new holes overlap** and the original shows elsewhere, `docs/37` section 2.7) and asks the worker for the right one.
//! * **An export makes its own** ([`Renderer::removals_export`]) when the photo has none of the right key, on the calling thread, and
//!   keeps nothing; a removal that can't be made refuses the export ([`RenderError::Removal`]).
//!
//! **The result does not depend on the list's order** (section 3.8): each removal's analysis reads only the original picture, its own
//! hole and the forbidden set, and the apply reads the pieces **in descending order of the removal's id**
//! ([`RemovalSet::pieces_for_apply`]: each blends over the one before, so the lower id wins where holes overlap).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rayon::prelude::*;
use ym_color::display::OutputTarget;
use ym_color::mask_raster::{Area, Stroke};
use ym_color::removal::photo_noise::PhotoNoise;
use ym_color::removal::{
    Base, CELL_BAND, CELL_HOLE, Picture, PieceAnalysis, RemovalMask, Window, structure,
};
use ym_gpu::cpu::{Rect, RgbImage};
use ym_gpu::queue::CancelToken;
use ym_removal::REMOVAL_RULES_VERSION;
use ym_removal::analysis::{
    FieldError, ForbiddenSet, PictureSource, PieceRequest, analyse_piece, manual_offset_px,
    piece_masks, refine_selection, rim_band_px, search_radius_px, search_window,
};
use ym_removal::holes::{
    AUTO_RING_BUSY_STOPS, Frame, Hole, HoleSettings, LimitState, Method, ObjectSelection, Resolved,
    Selection, SpotSelection, build_hole, check_limits, choose,
};
use ym_removal::ring::ring_spread;

use ym_removal::skin::{NoFaces, OnSkin, SkinField, SkinRestriction, piece_skin};

use super::object::{FeatureKind, PREPARE_DEBOUNCE};
use super::removal_noise::{Degain, measure_photo, ring_area, ring_share};
use super::removal_raw::RawStore;
use super::removal_skin::{FaceView, SkinData, SkinState};
use super::{ComputeDevice, Job, PassGroup, PhotoGraph, Renderer, lock};
use crate::pipeline::RenderError;
use crate::pipeline::color::{PhotoSource, has_removal_node, live_removal_nodes};
use crate::pipeline::geometry::{oriented_pixel_to_sensor, oriented_rect_to_sensor};
use crate::pipeline::removal::{CantBeMade, RemovalAnalyser, RemovalPhase};
use crate::pipeline::surface::surface_source;
use crate::scheduler::MemoryLedger;
use crate::session::PhotoId;
use crate::settings::{
    NO_OBJECT_MODEL_SENTENCE, Removal, RemovalMethod, RemovalSelect, RemovalSource,
};

/// Who hears when the removal worker starts or ends its work for a photo ([`Renderer::set_removal_listener`]).
pub(crate) type RemovalListener = Arc<dyn Fn(PhotoId, RemovalPhase) + Send + Sync>;
/// Hears that a photo's removals were asked for ([`Renderer::set_removal_asked_listener`]). It is called with no lock held, on the
/// thread that asked, so it must not wait for the worker.
pub(crate) type RemovalAskedListener = Arc<dyn Fn(PhotoId) + Send + Sync>;

/// The margin, as a fraction of the long edge, by which a hole is grown before it keeps a source away: the rim band and the patch
/// (`docs/37` section 3.8), with slack for the key's conservative test.
const FORBIDDEN_MARGIN: f64 = 0.004;

/// The number of the next analysis of a removal ([`PieceRequest::pass`]).
static NEXT_PASS: AtomicU64 = AtomicU64::new(1);

/// The largest search radius of a Heal as a fraction of the long edge (the key's conservative window).
const KEY_HEAL_RADIUS: f64 = ym_removal::analysis::HEAL_RADIUS_MAX;
/// The largest search radius of a Fill, or of a manual source, as a fraction of the long edge.
const KEY_FILL_RADIUS: f64 = ym_removal::analysis::FILL_RADIUS;

// ---------------------------------------------------------------------------------------------
// What an analysis is, and what a viewer is given
// ---------------------------------------------------------------------------------------------

/// The analysis of one connected piece of a removal's hole, or of one part of it: a Heal searched in segments has one of these per
/// part, all with the piece's `index`, one after another.
#[derive(Debug, Clone, PartialEq)]
pub struct AnalysedPiece {
    /// The piece's place in the hole's list.
    pub index: usize,
    /// What the piece is done with (the Auto rule's choice, or the removal's method).
    pub resolved: Resolved,
    /// The piece's thickness as a fraction of the long edge.
    pub thickness: f64,
    /// The widest edge ramp in analysis pixels (`Piece::band_px`): Edge 100.
    pub band_px: f64,
    /// What the piece sits on: a face's skin, a face the finder found too small, or neither (`docs/37` section 3.5).
    pub skin: OnSkin,
    /// The piece's source was restricted to the face's skin: it is on skin, and it has a search (a hand-dragged source is the
    /// person's choice and is not restricted).
    pub restricted: bool,
    /// What the apply reads.
    pub analysis: PieceAnalysis,
}

/// What the Method line says of a removal's source on skin (`docs/37` sections 2.3 and 3.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkinNote {
    /// Nothing to say.
    None,
    /// "Copying from skin only.": a Heal piece took its source from the face's skin.
    Skin,
    /// "Face too small to find. Copying from the whole photo.": a piece lies in a face under the size floor.
    SmallFace,
}

/// The analysis of one removal: its pieces (none for a selection that makes no hole).
#[derive(Debug, Clone, PartialEq)]
pub struct RemovalAnalysis {
    /// The node.
    pub node: u32,
    /// The removal's id.
    pub id: u32,
    /// The pixels of the hole `H`.
    pub hole_px: u64,
    /// The removal selects by an Object click (its hole has an outline the page draws, [`RemovalSet::hole_rings`]).
    pub object: bool,
    /// The pieces, in the order of the hole's list.
    pub pieces: Vec<AnalysedPiece>,
}

impl RemovalAnalysis {
    /// What the line under Method adds about the source ([`SkinNote`]): skin when any piece's source was restricted to a face's skin,
    /// else the small-face line when a piece lies in a face too small to find.
    #[must_use]
    pub fn skin_note(&self) -> SkinNote {
        if self.pieces.iter().any(|p| p.restricted) {
            SkinNote::Skin
        } else if self.pieces.iter().any(|p| p.skin == OnSkin::SmallFace) {
            SkinNote::SmallFace
        } else {
            SkinNote::None
        }
    }

    /// The offset the removal's first Heal piece copies from, in **long edges** of the photo frame (`[dx, dy]`, the unit of
    /// `source.offset`, `docs/37` section 6.1), for the source outline the page draws. A piece's field is read at its first hole pixel
    /// in reading order; a piece searched in segments has one offset per segment (`docs/37` section 3.4), and **the first segment's
    /// is the one reported**, since the first piece's first pixel lies in the first segment. `None` for a removal with no Heal piece
    /// (a Fill has no source).
    #[must_use]
    pub fn chosen_offset(&self, frame_px: [usize; 2]) -> Option<[f64; 2]> {
        let long = frame_px[0].max(frame_px[1]) as f64;
        if long <= 0.0 {
            return None;
        }
        self.whole_pieces().find_map(|parts| {
            // The first hole pixel in reading order over the whole piece, whichever part holds it.
            parts
                .iter()
                .filter_map(|p| {
                    let Base::Heal { offsets } = &p.analysis.base else {
                        return None;
                    };
                    let w = p.analysis.mask.window;
                    (w.y..w.y1())
                        .flat_map(|y| (w.x..w.x1()).map(move |x| (x, y)))
                        .find(|&(x, y)| p.analysis.mask.in_hole(x, y))
                        .map(|(x, y)| ((y, x), offsets.get(x, y)))
                })
                .min_by_key(|&(at, _)| at)
                .map(|(_, o)| [f64::from(o[0]) / long, f64::from(o[1]) / long])
        })
    }

    /// The pieces of the hole, each as the run of its parts (one, unless a Heal searched it in segments).
    fn whole_pieces(&self) -> impl Iterator<Item = &[AnalysedPiece]> {
        self.pieces.chunk_by(|a, b| a.index == b.index)
    }

    /// How many of the pieces heal and how many fill: `(heals, fills)`.
    #[must_use]
    pub fn piece_methods(&self) -> (usize, usize) {
        let heals = self
            .whole_pieces()
            .filter(|parts| parts.iter().any(|p| p.resolved == Resolved::Heal))
            .count();
        (heals, self.whole_pieces().count() - heals)
    }

    /// The outline of the hole as rings of photo-frame points (shares of the photo's width and height), every piece's boundary traced
    /// along pixel edges and simplified to at most [`HOLE_RING_POINTS`] points a ring. Empty for a removal that selects by a Spot or a
    /// Brush (their outlines come from their settings).
    #[must_use]
    pub fn hole_rings(&self, frame_px: [usize; 2]) -> Vec<Vec<[f64; 2]>> {
        if !self.object || frame_px[0] == 0 || frame_px[1] == 0 {
            return Vec::new();
        }
        let mut rings = Vec::new();
        for parts in self.whole_pieces() {
            // One outline for a piece, with no line across it where it was cut into parts.
            let masks: Vec<&RemovalMask> = parts.iter().map(|p| &p.analysis.mask).collect();
            match masks.as_slice() {
                [one] => rings.extend(rings_of_mask(one, frame_px)),
                _ => {
                    if let Some(whole) = RemovalMask::union(&masks) {
                        rings.extend(rings_of_mask(&whole, frame_px));
                    }
                }
            }
        }
        rings
    }
}

/// The rings of one mask's hole as photo-frame shares (see [`RemovalAnalysis::hole_rings`]).
fn rings_of_mask(mask: &RemovalMask, frame_px: [usize; 2]) -> Vec<Vec<[f64; 2]>> {
    let (w, h) = (frame_px[0] as f64, frame_px[1] as f64);
    let mut rings = Vec::new();
    for ring in hole_boundaries(mask) {
        let ring = simplify_ring(ring, HOLE_RING_POINTS, frame_px[0].max(frame_px[1]));
        if ring.len() >= 3 {
            rings.push(
                ring.into_iter()
                    .map(|[x, y]| [round5(x as f64 / w), round5(y as f64 / h)])
                    .collect(),
            );
        }
    }
    rings
}

/// The outline of a hole the worker built, before its analysis exists: the same rings the analysis gives (the hole's mask is the one
/// its pieces are made from).
fn hole_rings_of(hole: &Hole, frame_px: [usize; 2]) -> Vec<Vec<[f64; 2]>> {
    let win = hole.mask.window;
    if win.w == 0 || win.h == 0 || frame_px[0] == 0 || frame_px[1] == 0 {
        return Vec::new();
    }
    let mut cells = Vec::with_capacity(win.w * win.h);
    for y in win.y..win.y1() {
        for x in win.x..win.x1() {
            cells.push(if hole.mask.in_hole(x, y) {
                CELL_HOLE
            } else if hole.mask.in_filled(x, y) {
                CELL_BAND
            } else {
                0
            });
        }
    }
    match RemovalMask::from_cells(Window::new(win.x, win.y, win.w, win.h), cells) {
        Ok(mask) => rings_of_mask(&mask, frame_px),
        Err(_) => Vec::new(),
    }
}

/// The most points a hole's outline ring has once simplified ("a few hundred", `docs/37` section 15).
pub const HOLE_RING_POINTS: usize = 300;

fn round5(v: f64) -> f64 {
    (v * 1e5).round() / 1e5
}

/// The boundaries of a mask's hole `H` as closed rings of pixel-corner points, along the pixel edges. Each ring is the outline of a
/// piece of `H` or of a hole inside it; the order is fixed (corners are walked in reading order), so the same mask gives the same
/// rings.
fn hole_boundaries(mask: &RemovalMask) -> Vec<Vec<[i64; 2]>> {
    let w = mask.window;
    // Directed edges with `H` on the right (clockwise on screen): from a corner, the corners it goes to.
    let mut edges: BTreeMap<[i64; 2], Vec<[i64; 2]>> = BTreeMap::new();
    for y in w.y..w.y1() {
        for x in w.x..w.x1() {
            if !mask.in_hole(x, y) {
                continue;
            }
            if !mask.in_hole(x, y - 1) {
                edges.entry([x, y]).or_default().push([x + 1, y]);
            }
            if !mask.in_hole(x + 1, y) {
                edges.entry([x + 1, y]).or_default().push([x + 1, y + 1]);
            }
            if !mask.in_hole(x, y + 1) {
                edges.entry([x + 1, y + 1]).or_default().push([x, y + 1]);
            }
            if !mask.in_hole(x - 1, y) {
                edges.entry([x, y + 1]).or_default().push([x, y]);
            }
        }
    }
    let mut rings = Vec::new();
    while let Some((&start, _)) = edges.iter().next() {
        let mut ring = vec![start];
        let mut at = start;
        while let Some(next) = edges.get_mut(&at).and_then(|v| v.pop()) {
            if edges.get(&at).is_some_and(Vec::is_empty) {
                edges.remove(&at);
            }
            if next == start {
                break;
            }
            ring.push(next);
            at = next;
        }
        edges.retain(|_, v| !v.is_empty());
        rings.push(ring);
    }
    rings
}

/// A closed ring simplified (Douglas and Peucker) with the smallest tolerance, from one pixel up in steps of half again, that leaves at
/// most `max_points`.
fn simplify_ring(ring: Vec<[i64; 2]>, max_points: usize, long_px: usize) -> Vec<[i64; 2]> {
    let n = ring.len();
    if n <= 3 {
        return ring;
    }
    let pts: Vec<[f64; 2]> = ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
    // The point farthest from the first splits the ring into two open runs (ties go to the earlier point).
    let far = (1..n)
        .max_by(|&a, &b| {
            dist_sq(pts[a], pts[0])
                .total_cmp(&dist_sq(pts[b], pts[0]))
                .then(b.cmp(&a))
        })
        .unwrap_or(1);
    let at = |i: usize| pts[i % n];
    let mut eps = 1.0_f64;
    loop {
        let mut keep = vec![false; n];
        keep[0] = true;
        keep[far] = true;
        douglas_peucker(&at, 0, far, eps, &mut keep);
        douglas_peucker(&at, far, n, eps, &mut keep);
        let count = keep.iter().filter(|k| **k).count();
        if count <= max_points || eps > long_px as f64 {
            return ring
                .iter()
                .zip(&keep)
                .filter(|(_, k)| **k)
                .map(|(p, _)| *p)
                .collect();
        }
        eps *= 1.5;
    }
}

fn dist_sq(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

/// Marks the points between `lo` and `hi` (indices taken modulo the ring's length) that stay when the polyline from `at(lo)` to
/// `at(hi)` is simplified to the tolerance `eps`.
fn douglas_peucker(
    at: &dyn Fn(usize) -> [f64; 2],
    lo: usize,
    hi: usize,
    eps: f64,
    keep: &mut [bool],
) {
    let n = keep.len();
    let mut stack = vec![(lo, hi)];
    while let Some((lo, hi)) = stack.pop() {
        if hi <= lo + 1 {
            continue;
        }
        let (a, b) = (at(lo), at(hi));
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len = (dx * dx + dy * dy).sqrt();
        let mut best = (0.0_f64, lo);
        for i in lo + 1..hi {
            let p = at(i);
            let d = if len == 0.0 {
                dist_sq(p, a).sqrt()
            } else {
                ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx).abs() / len
            };
            if d > best.0 {
                best = (d, i);
            }
        }
        if best.0 > eps {
            keep[best.1 % n] = true;
            stack.push((lo, best.1));
            stack.push((best.1, hi));
        }
    }
}

/// Where a removal stands (`docs/37` section 3.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemovalStatus {
    /// Asked for, and the worker has not begun: it waits out the debounce, or its turn.
    Waiting,
    /// The worker is making it ("Finding…").
    Running,
    /// Made, for the key of the settings.
    Ready,
    /// A run for it was stopped (a newer change, or the person left the photo) and nothing runs for it now.
    Cancelled,
    /// It can't be made, with the reason (the row's sentence is [`CantBeMade::row_sentence`]).
    Failed(CantBeMade),
}

/// One removal as a render sees it.
#[derive(Debug, Clone)]
pub struct RemovalView {
    /// The node.
    pub node: u32,
    /// The removal's id.
    pub id: u32,
    /// Where it stands.
    pub status: RemovalStatus,
    /// The analysis to apply: the right one when `status` is [`RemovalStatus::Ready`]; while it is made, the latest made under another
    /// key, cut to where the old and the new holes overlap when the selection changed (`stale`); `None` when there is none, and the
    /// removal is the identity.
    pub analysis: Option<Arc<RemovalAnalysis>>,
    /// The analysis is not of the key the settings have.
    pub stale: bool,
    /// The hole the worker built for an Object removal, before its analysis is made: the page draws its outline as soon as the click is
    /// found ([`RemovalSet::hole_rings`]). `None` for another kind of selection, and while the hole is not built.
    pub hole: Option<Arc<Hole>>,
}

/// The removals of a photo's Removal nodes as a render sees them: node by node in the plan's order, and by id in each.
#[derive(Debug, Clone, Default)]
pub struct RemovalSet {
    /// The views.
    pub views: Vec<RemovalView>,
    /// The photo frame's width and height in pixels (`[0, 0]` for a photo with no Removal node).
    pub frame_px: [usize; 2],
}

impl RemovalSet {
    /// The views of one node.
    pub fn node(&self, node: u32) -> impl Iterator<Item = &RemovalView> {
        self.views.iter().filter(move |v| v.node == node)
    }

    /// The pieces of a node's removals in the order the apply blends them: **descending removal id**, each piece blending over the
    /// output of the one before (`ym_color::removal::render_pieces`), so where two holes overlap the **lower id wins** (`docs/37` section
    /// 3.8), whatever the order of the list.
    #[must_use]
    pub fn pieces_for_apply(&self, node: u32) -> Vec<&PieceAnalysis> {
        let mut views: Vec<&RemovalView> =
            self.node(node).filter(|v| v.analysis.is_some()).collect();
        views.sort_by_key(|v| std::cmp::Reverse(v.id));
        views
            .into_iter()
            .filter_map(|v| v.analysis.as_deref())
            .flat_map(|a| a.pieces.iter().map(|p| &p.analysis))
            .collect()
    }

    /// The analysis of one removal, when it has one (the right one, or the old one a viewer uses meanwhile).
    #[must_use]
    pub fn analysis(&self, node: u32, id: u32) -> Option<&RemovalAnalysis> {
        self.node(node)
            .find(|v| v.id == id)
            .and_then(|v| v.analysis.as_deref())
    }

    /// The offset a removal's first Heal piece copies from, in long edges of the photo frame ([`RemovalAnalysis::chosen_offset`]).
    #[must_use]
    pub fn source_offset(&self, node: u32, id: u32) -> Option<[f64; 2]> {
        self.analysis(node, id)?.chosen_offset(self.frame_px)
    }

    /// The outline of an Object removal's hole as rings of photo-frame points ([`RemovalAnalysis::hole_rings`]); empty for another
    /// kind of removal or one with no analysis.
    #[must_use]
    pub fn hole_rings(&self, node: u32, id: u32) -> Vec<Vec<[f64; 2]>> {
        if let Some(a) = self.analysis(node, id) {
            return a.hole_rings(self.frame_px);
        }
        // No analysis yet (the faces, the Heal or the Fill are still being made): the hole the worker built first.
        self.node(node)
            .find(|v| v.id == id)
            .and_then(|v| v.hole.as_deref())
            .map(|h| hole_rings_of(h, self.frame_px))
            .unwrap_or_default()
    }

    /// The first removal that can't be made (node, id, why), in the plan's order.
    #[must_use]
    pub fn first_failure(&self) -> Option<(u32, u32, &CantBeMade)> {
        self.views.iter().find_map(|v| match &v.status {
            RemovalStatus::Failed(c) => Some((v.node, v.id, c)),
            _ => None,
        })
    }

    /// Whether any removal is still being found.
    #[must_use]
    pub fn finding(&self) -> bool {
        self.views
            .iter()
            .any(|v| matches!(v.status, RemovalStatus::Waiting | RemovalStatus::Running))
    }
}

// ---------------------------------------------------------------------------------------------
// The keys
// ---------------------------------------------------------------------------------------------

/// What a removal's analysis is made from (`docs/37` section 3.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemovalKey {
    /// The whole key: equal keys are equal analyses.
    pub text: String,
    /// The part that is the removal's own: its selection, method, source and variant. When only the rest changed (Kelvin moved, a
    /// neighbour's hole came near) the old analysis still fits the hole and is used as it is.
    own: String,
}

/// A removal the worker will analyse, with its key.
#[derive(Debug, Clone)]
struct Wish {
    node: u32,
    removal: Removal,
    key: RemovalKey,
    /// What the key's skin part says (`removal_skin`).
    skin: SkinState,
}

/// The removals of a photo's live Removal nodes with their keys, and the picture they read.
#[derive(Debug, Clone)]
struct WishSet {
    frame: Frame,
    picture_key: String,
    /// What the keys were made knowing of the faces; the analyses read the skin from it.
    faces: FaceView,
    /// The nodes in the plan's order.
    nodes: Vec<NodeWishes>,
}

#[derive(Debug, Clone)]
struct NodeWishes {
    node: u32,
    /// The live Removal nodes before this one on its chain.
    earlier: Vec<u32>,
    /// By id.
    wishes: Vec<Wish>,
}

impl WishSet {
    fn all(&self) -> impl Iterator<Item = &Wish> {
        self.nodes.iter().flat_map(|n| n.wishes.iter())
    }

    /// Names the set: the keys of its wishes in order.
    fn signature(&self) -> String {
        self.all()
            .map(|w| format!("{}.{}={}", w.node, w.removal.id, w.key.text))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// The pixel box (`[x0, y0, x1, y1]`) a selection can touch, in the photo frame, with Grow.
fn select_extent(select: &RemovalSelect, w: f64, h: f64) -> [f64; 4] {
    let long = w.max(h);
    let grow = |g: f64| g.max(0.0) * 0.01 * long;
    match select {
        RemovalSelect::Spot(s) => {
            let (cx, cy) = (s.center[0] * w, s.center[1] * h);
            let r = s.radius * long + grow(s.grow) + 1.0;
            [cx - r, cy - r, cx + r, cy + r]
        }
        RemovalSelect::Brush(b) => {
            let mut e: Option<[f64; 4]> = None;
            for s in b.strokes.iter().filter(|s| !s.erase) {
                let r = 0.5 * s.size * long + grow(b.grow) + 2.0;
                for p in &s.points {
                    let (px, py) = (p[0] * w, p[1] * h);
                    let e = e.get_or_insert([px - r, py - r, px + r, py + r]);
                    e[0] = e[0].min(px - r);
                    e[1] = e[1].min(py - r);
                    e[2] = e[2].max(px + r);
                    e[3] = e[3].max(py + r);
                }
            }
            e.unwrap_or([0.0, 0.0, w, h])
        }
        RemovalSelect::Object(o) => match o.box_ {
            Some([x0, y0, x1, y1]) => {
                let r = grow(o.grow) + 2.0;
                [
                    x0.min(x1) * w - r,
                    y0.min(y1) * h - r,
                    x0.max(x1) * w + r,
                    y0.max(y1) * h + r,
                ]
            }
            // A click's mask can be anywhere.
            None => [0.0, 0.0, w, h],
        },
    }
}

/// The search radius a removal's window may have, as a fraction of the long edge (conservative: the largest its method can have).
fn radius_bound(removal: &Removal) -> f64 {
    if matches!(removal.source, RemovalSource::Offset(_)) {
        return KEY_FILL_RADIUS;
    }
    match removal.method {
        RemovalMethod::Heal => KEY_HEAL_RADIUS,
        // Auto can fill a piece for what is round it, and only the analysis knows.
        RemovalMethod::Fill | RemovalMethod::Auto => KEY_FILL_RADIUS,
    }
}

fn grown_box(b: [f64; 4], by: f64) -> [f64; 4] {
    [b[0] - by, b[1] - by, b[2] + by, b[3] + by]
}

fn boxes_meet(a: [f64; 4], b: [f64; 4]) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

fn select_text(select: &RemovalSelect) -> String {
    serde_json::to_string(select).unwrap_or_else(|_| format!("{select:?}"))
}

impl Renderer {
    /// The analyser this renderer has: the one in its options, or the built-in one (no method built).
    #[must_use]
    pub fn removal_analyser(&self) -> Arc<RemovalAnalyser> {
        self.options()
            .removal_analyser
            .clone()
            .unwrap_or_else(RemovalAnalyser::built_in)
    }

    /// The Input's picture the analyses read ([`surface_source`]: the photo frame, the Input's colour at 0 EV, the Neutral look, no
    /// crop, turn, lens character or output sharpening): its key (the file, the raw group's numbers and the Input's colour, exposure
    /// left out) and its size at full resolution.
    ///
    /// # Errors
    /// [`RenderError`] for estimates that cannot make a picture.
    fn removal_picture(&self, src: &PhotoSource) -> Result<(String, Frame), RenderError> {
        let stripped = surface_source(src);
        let key = self.object_key(&stripped)?;
        let reference = self.object_reference()?;
        let cancel = CancelToken::new();
        let mut job = Job::new(reference, &stripped, &cancel)?;
        let (w, h) = job.final_size()?;
        Ok((
            key,
            Frame {
                width: w,
                height: h,
            },
        ))
    }

    /// The removals of the photo's live Removal nodes with their keys, as `faces` knows the photo's faces.
    fn removal_wishes(&self, src: &PhotoSource, faces: FaceView) -> Result<WishSet, RenderError> {
        let (picture_key, frame) = self.removal_picture(src)?;
        let analyser = self.removal_analyser();
        let (w, h) = (frame.width as f64, frame.height as f64);
        let long = w.max(h);
        let margin = FORBIDDEN_MARGIN * long;
        let live = live_removal_nodes(&src.settings, ym_color::plan::Stop::Output);
        // Every live removal of every live node, with the box it can touch and the text of its selection.
        struct Other {
            node: u32,
            id: u32,
            extent: [f64; 4],
            text: String,
        }
        let mut others: Vec<Other> = Vec::new();
        for (node, _) in &live {
            if let Some(n) = src.settings.nodes.removal(*node) {
                for r in n.removals.iter().filter(|r| r.is_live()) {
                    others.push(Other {
                        node: *node,
                        id: r.id,
                        extent: grown_box(select_extent(&r.select, w, h), margin),
                        text: select_text(&r.select),
                    });
                }
            }
        }
        let mut nodes = Vec::with_capacity(live.len());
        for (node, earlier) in live {
            let Some(n) = src.settings.nodes.removal(node) else {
                continue;
            };
            let mut wishes: Vec<Wish> = Vec::new();
            for r in n.removals.iter().filter(|r| r.is_live()) {
                let window = grown_box(select_extent(&r.select, w, h), radius_bound(r) * long);
                let mut forbidden: Vec<&str> = others
                    .iter()
                    .filter(|o| (o.node == node && o.id != r.id) || earlier.contains(&o.node))
                    .filter(|o| boxes_meet(o.extent, window))
                    .map(|o| o.text.as_str())
                    .collect();
                forbidden.sort_unstable();
                let own = format!(
                    "{}|{:?}|{:?}|v{}",
                    select_text(&r.select),
                    r.method,
                    r.source,
                    r.variant
                );
                // The faces count only for a removal that can sit on one (`docs/37` section 3.2).
                let (skin_part, skin) = faces.part(select_extent(&r.select, w, h), frame);
                let text = format!(
                    "{picture_key}|r{REMOVAL_RULES_VERSION}|{}|{own}|{}{skin_part}",
                    analyser.id(),
                    forbidden.join(";")
                );
                wishes.push(Wish {
                    node,
                    removal: r.clone(),
                    key: RemovalKey { text, own },
                    skin,
                });
            }
            wishes.sort_by_key(|w| w.removal.id);
            nodes.push(NodeWishes {
                node,
                earlier,
                wishes,
            });
        }
        Ok(WishSet {
            frame,
            picture_key,
            faces,
            nodes,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// The picture, read as windows
// ---------------------------------------------------------------------------------------------

impl Renderer {
    /// The Input's picture over `area` of the photo frame at full resolution (`docs/37` section 3.2), as LogC4 codes, with the Input's
    /// luma over it (the guide of Refine edges): `src` is read by the renderer that has no device, over the window alone
    /// (`Job::lens_region`, one call, nothing cached), through the Input's chain to its LogC4 (C8), at 0 EV. `src` is
    /// [`surface_source`] of the photo.
    ///
    /// **This is the measurement of `docs/37` section 3.2 and OR-06**: the first read of a window needs the raw group over it (the lens
    /// halo included), and `crates/ym-core/tests/removal_window_read.rs` times it on public raws.
    ///
    /// # Errors
    /// [`RenderError::Cancelled`], an area outside the photo, and the errors of the raw group.
    pub fn removal_window(
        &self,
        src: &PhotoSource,
        area: Area,
        cancel: &CancelToken,
    ) -> Result<(Picture, Vec<f64>), RenderError> {
        self.removal_window_in(src, area, cancel, None)
    }

    /// The windows `areas` of the Input's picture read as one pass reads them: the raw group is made by the first and shared by the others,
    /// and everything is let go when this returns. The same pictures as [`Renderer::removal_window`] gives, bit for bit; the count
    /// [`Renderer::removal_group_reads`] says how many groups were made (for the photo's own pass counters see there).
    ///
    /// # Errors
    /// As [`Renderer::removal_window`].
    pub fn removal_windows_shared(
        &self,
        src: &PhotoSource,
        areas: &[Area],
        cancel: &CancelToken,
    ) -> Result<Vec<(Picture, Vec<f64>)>, RenderError> {
        let graph = self.graph(src.id);
        let reader = Reader::once(self, src.clone(), cancel, &graph)?;
        areas
            .iter()
            .map(|a| {
                reader.reads.fetch_add(1, Ordering::Relaxed);
                self.removal_window_in(&reader.src, *a, cancel, Some(&reader))
            })
            .collect()
    }

    /// [`Renderer::removal_window`] as a window of a pass: with a [`Reader`] the raw group is made by the first read and taken by the
    /// others, pixels an earlier window holds are not made again, and the reference renderer keeps the photo until the pass lets go
    /// (`Reader`'s drop); without one the group is made for this read and everything is let go at its end, as before.
    fn removal_window_in(
        &self,
        src: &PhotoSource,
        area: Area,
        cancel: &CancelToken,
        reader: Option<&Reader<'_>>,
    ) -> Result<(Picture, Vec<f64>), RenderError> {
        let pass = reader.map(|r| &r.pass);
        let outside = || RenderError::Image("The region is outside the photo.".to_owned());
        if area.is_empty() || area.x < 0 || area.y < 0 {
            return Err(outside());
        }
        let reference = self.object_reference()?;
        let mut job = Job::for_export(reference, src, cancel);
        if let Some(pass) = pass {
            // A pass keeps the prepared chain in the reference renderer: the next pass of the photo does not prepare it again.
            job = job.keeping_chain();
            job.adopt_pass(pass);
        }
        let rect = Rect::new(area.x as usize, area.y as usize, area.w, area.h);
        // `area` is of the photo as the camera oriented it, and the raw group is read in the sensor's orientation: the window
        // is read there and its pixels are taken below through the same exchange of whole pixels.
        let exif = src.exif_orientation();
        let image = job
            .plan()
            .and_then(|plan| {
                oriented_rect_to_sensor(exif, rect, [plan.out_w, plan.out_h]).ok_or_else(outside)
            })
            .and_then(|at| match reader {
                Some(reader) => reader.raw_region(&mut job, at),
                None => job.lens_region(at, false),
            });
        let grade = job.grade(OutputTarget::Viewport, false);
        let (image, grade) = match (image, grade) {
            (Ok(i), Ok(g)) => (i, g),
            (Err(e), _) | (_, Err(e)) => {
                job.finish(1, ComputeDevice::Cpu, OutputTarget::Viewport);
                if pass.is_none() {
                    reference.forget(src.id);
                }
                return Err(e);
            }
        };
        if let Some(pass) = pass {
            job.share_with_pass(pass);
        }
        let chain = &grade.chain;
        let rows: Vec<(Vec<[f64; 3]>, Vec<f64>)> = (0..area.h)
            .into_par_iter()
            .map(|y| {
                let mut codes = Vec::with_capacity(area.w);
                let mut luma = Vec::with_capacity(area.w);
                for x in 0..area.w {
                    let [sx, sy] =
                        oriented_pixel_to_sensor(exif, [x, y], [image.width, image.height]);
                    let p = image.pixel(sx, sy);
                    let rgb = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
                    let (code, y) = chain.input_pixel(rgb);
                    codes.push(code.0);
                    luma.push(y);
                }
                (codes, luma)
            })
            .collect();
        job.finish(1, ComputeDevice::Cpu, OutputTarget::Viewport);
        if pass.is_none() {
            reference.forget(src.id);
        }
        let mut data = Vec::with_capacity(area.w * area.h);
        let mut guide = Vec::with_capacity(area.w * area.h);
        for (c, l) in rows {
            data.extend(c);
            guide.extend(l);
        }
        let window = Window::new(area.x, area.y, area.w, area.h);
        let picture = Picture::new(window, data).map_err(|e| RenderError::Image(e.to_string()))?;
        Ok((picture, guide))
    }
}

/// The analysis picture as the analysers read it: windows, counted.
///
/// A reader is the length of one pass (OR-07c): its windows share the raw group ([`PassGroup`]), and dropping it frees the group and
/// the reference renderer's copy of the photo.
struct Reader<'a> {
    r: &'a Renderer,
    src: PhotoSource,
    cancel: &'a CancelToken,
    reads: &'a AtomicU64,
    /// The pixels the reads made with the raw chain ([`Renderer::removal_window_pixels`]).
    pixels: &'a AtomicU64,
    /// How many raw groups the reads of passes made (the slot's counter, `Renderer::removal_group_reads`).
    groups: &'a AtomicU64,
    pass: PassGroup,
    /// The raw group's pixels made so far: the photo's ([`Reader::new`]) or this reader's alone ([`Reader::once`]).
    raw: Arc<RawStore>,
    /// What those pixels are made from (`Renderer::object_key` of `src`).
    key: String,
    ledger: Arc<MemoryLedger>,
}

impl<'a> Reader<'a> {
    /// The reader of the worker: `key` names the picture of `src`, and what it makes stays in the photo's store for the next pass.
    fn new(
        r: &'a Renderer,
        src: PhotoSource,
        cancel: &'a CancelToken,
        graph: &'a PhotoGraph,
        key: String,
    ) -> Self {
        let slot = &graph.removal;
        Self {
            r,
            src,
            cancel,
            reads: &slot.window_reads,
            pixels: &slot.window_px,
            groups: &slot.group_reads,
            pass: PassGroup::default(),
            raw: Arc::clone(&slot.raw),
            key,
            ledger: Arc::clone(&graph.ledger),
        }
    }

    /// A reader that keeps nothing past its own life (an export's): it reuses only what it made itself.
    fn once(
        r: &'a Renderer,
        src: PhotoSource,
        cancel: &'a CancelToken,
        graph: &'a PhotoGraph,
    ) -> Result<Self, RenderError> {
        let key = r.object_key(&src)?;
        let mut reader = Self::new(r, src, cancel, graph, key);
        reader.raw = Arc::default();
        Ok(reader)
    }

    /// The raw group over `rect` (the sensor's orientation): what the store holds is taken from it and only the rest is made. A frame whose group is made whole
    /// (another repeat, a linear file) is cached by the reference renderer and a lens's output is not a part of the chain's, so
    /// neither is kept here.
    fn raw_region(&self, job: &mut Job<'_>, rect: Rect) -> Result<RgbImage, RenderError> {
        let plan = job.plan()?;
        if plan.reduced
            || job.lens_ctx()?.is_some()
            || rect.x1() > plan.out_w
            || rect.y1() > plan.out_h
        {
            self.pixels
                .fetch_add((rect.w * rect.h) as u64, Ordering::Relaxed);
            return job.lens_region(rect, false);
        }
        let reads = self.raw.plan(&self.key, rect);
        let mut made = Vec::with_capacity(reads.missing.len());
        for &m in &reads.missing {
            self.pixels.fetch_add((m.w * m.h) as u64, Ordering::Relaxed);
            let image = Arc::new(job.region(m, false)?);
            self.raw
                .keep(&self.key, m, Arc::clone(&image), &self.ledger);
            made.push((m, image));
        }
        Ok(reads.assemble(rect, &made))
    }
}

impl Drop for Reader<'_> {
    fn drop(&mut self) {
        self.groups.fetch_add(self.pass.builds(), Ordering::Relaxed);
        if self.pass.used()
            && let Ok(reference) = self.r.object_reference()
        {
            // The photo's graph stays (its plan, sigma plane and prepared chain, counted in the reference renderer's ledger) until the
            // person leaves the photo or memory is short; only this photo's, so the reference renderer holds one at a time.
            reference.keep_only(self.src.id);
        }
    }
}

impl Reader<'_> {
    fn read(&self, area: Area) -> Result<(Picture, Vec<f64>), FieldError> {
        // Asked before each window: a small one of a prepared chain may be made without asking.
        if self.cancel.is_cancelled() {
            return Err(FieldError::Cancelled);
        }
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.r
            .removal_window_in(&self.src, area, self.cancel, Some(self))
            .map_err(|e| match e {
                RenderError::Cancelled => FieldError::Cancelled,
                other => FieldError::Failed(other.to_string()),
            })
    }
}

impl PictureSource for Reader<'_> {
    fn window(&self, area: Area) -> Result<Picture, FieldError> {
        self.read(area).map(|(p, _)| p)
    }
    fn guide(&self, area: Area) -> Result<Vec<f64>, FieldError> {
        self.read(area).map(|(_, g)| g)
    }
}

// ---------------------------------------------------------------------------------------------
// The slot
// ---------------------------------------------------------------------------------------------

/// What the photo keeps for one removal: the latest analysis (or why there is none) and the key it was made under.
#[derive(Debug)]
struct Entry {
    key: RemovalKey,
    /// `None` for a removal that was not analysed because the node's holes are over the limit.
    outcome: Option<Outcome>,
    /// The node's holes are over the limit (`docs/37` section 6.2). Not part of the key: it depends on the node's other removals, and
    /// is worked out again at every pass.
    limit: Option<CantBeMade>,
}

#[derive(Debug, Clone)]
enum Outcome {
    Ready(Arc<RemovalAnalysis>),
    Failed(CantBeMade),
}

/// One pass of the worker: what is wanted.
struct Wanted {
    set: Arc<WishSet>,
    src: PhotoSource,
    sig: String,
    /// When the wish was made: the worker starts once nobody has changed it for [`PREPARE_DEBOUNCE`].
    at: Instant,
}

struct Running {
    sig: String,
    /// The signature of the set once the faces are known (`Renderer::removal_resolve`): a viewer that asks for the keys it now
    /// computes must not take it for a newer wish.
    resolved_sig: Option<String>,
    stop: CancelToken,
}

/// The photo's noise table and the vignetting gain it was made with, under the picture's key.
type KeptNoise = (String, Arc<(PhotoNoise, Degain)>);

/// The table `cache` holds for `key`, else the one `make` gives, kept there. The lock is not held while `make` runs, and a
/// table that could not be made (an error, a cancel, a panic) leaves the cache as it was: the next pass makes it.
fn kept_noise(
    cache: &Mutex<Option<KeptNoise>>,
    key: &str,
    make: impl FnOnce() -> Result<(PhotoNoise, Degain), FieldError>,
) -> Result<Arc<(PhotoNoise, Degain)>, FieldError> {
    let kept = lock(cache)
        .as_ref()
        .filter(|(k, _)| k == key)
        .map(|(_, made)| Arc::clone(made));
    if let Some(made) = kept {
        return Ok(made);
    }
    let made = Arc::new(make()?);
    *lock(cache) = Some((key.to_owned(), Arc::clone(&made)));
    Ok(made)
}

#[derive(Default)]
struct SlotState {
    entries: BTreeMap<(u32, u32), Arc<Entry>>,
    /// The holes the worker built, by what they were made from. Cut to the holes of the latest pass.
    holes: BTreeMap<String, Arc<Hole>>,
    wanted: Option<Wanted>,
    running: Option<Running>,
    /// The removal the pass is analysing now.
    current: Option<(u32, u32)>,
    /// Removals whose run was stopped and that nothing runs for.
    cancelled: BTreeSet<(u32, u32)>,
    /// The signature of the last pass that ended.
    last_sig: Option<String>,
    worker: bool,
    finding: bool,
    /// `(done, total)` of the pass that runs.
    progress: (usize, usize),
    analyses: u64,
    /// The stop of the noise table the worker makes before there is a removal: the photo being left stops it, a newer wish
    /// does not (its analysis waits for the table).
    warming: Option<CancelToken>,
    workers: u64,
    passes: u64,
    holes_built: u64,
    /// Moves whenever what the viewer draws for the removals can: an entry made, changed or dropped. Part of the keys of the frames,
    /// the display frames and the levels, so a picture made before an analysis was ready is never served after it.
    generation: u64,
    /// The listener has heard [`RemovalPhase::Started`] and not yet [`RemovalPhase::Finished`].
    announced: bool,
}

impl SlotState {
    /// Puts `entry` for `at`, and moves the generation when it is not what the slot held.
    fn put(&mut self, at: (u32, u32), entry: Arc<Entry>) {
        let same = self.entries.get(&at).is_some_and(|e| {
            e.key.text == entry.key.text
                && e.key.own == entry.key.own
                && e.limit.is_some() == entry.limit.is_some()
                && same_outcome(e, &entry)
        });
        if !same {
            self.generation += 1;
        }
        self.entries.insert(at, entry);
    }
}

/// Whether two entries hold the same analysis (the same shared value, or none).
fn same_outcome(a: &Entry, b: &Entry) -> bool {
    match (&a.outcome, &b.outcome) {
        (Some(Outcome::Ready(x)), Some(Outcome::Ready(y))) => Arc::ptr_eq(x, y),
        (Some(Outcome::Failed(_)), Some(Outcome::Failed(_))) => true,
        (None, None) => true,
        _ => false,
    }
}

/// What a photo's graph keeps for its Removal nodes.
#[derive(Default)]
pub(crate) struct RemovalSlot {
    state: Mutex<SlotState>,
    /// How many windows of the picture were read for the photo (by the worker and by exports).
    window_reads: AtomicU64,
    /// How many pixels of the raw group the passes' windows made.
    window_px: AtomicU64,
    /// The raw group's pixels the worker's windows have made, for the next windows (`removal_raw`).
    raw: Arc<RawStore>,
    /// How many analyses exports made (they keep none).
    export_analyses: AtomicU64,
    /// How many raw groups the passes' window reads made (a pass shares one: OR-07c).
    group_reads: AtomicU64,
    /// The analyses the exports in flight hold, one entry for each (OR-07c): the preflight's set, handed to the render of the same
    /// export, and dropped when it ends ([`HeldRemovals`]).
    held: Mutex<Vec<HeldExport>>,
    /// The next token of a held export.
    held_tokens: AtomicU64,
    /// How many noise tables were made for the photo ([`Renderer::removal_noise_tables`]).
    noise_tables: AtomicU64,
    /// The photo's noise by level and the gain of its analysis picture, for the picture the key names: made ahead once the
    /// photo has an Object Removal node, else by the first removal that is analysed (`docs/37` section 4.3).
    photo_noise: Mutex<Option<KeptNoise>>,
}

/// What one export in flight holds: the analyses its preflight made, for the settings it will render.
struct HeldExport {
    token: u64,
    signature: String,
    set: RemovalSet,
}

/// The analyses of an export, held for the length of the export (`docs/37` section 15, OR-07c): the check before the render makes
/// them once and the render takes them from here instead of making them again. Dropping it frees them; nothing is kept after the
/// export, on disk or in memory. See [`Renderer::hold_export_removals`].
#[must_use = "the analyses are held until this is dropped"]
pub struct HeldRemovals {
    graph: Arc<PhotoGraph>,
    token: u64,
}

impl Drop for HeldRemovals {
    fn drop(&mut self) {
        lock(&self.graph.removal.held).retain(|h| h.token != self.token);
    }
}

impl RemovalSlot {
    /// What the removals of the photo have made so far, as a number that moves when the viewer's picture of them can (the keys of the
    /// frames and levels hold it).
    pub(crate) fn generation(&self) -> u64 {
        lock(&self.state).generation
    }

    /// Bytes the analyses hold: the masks, the offsets, the rim and the tone grids.
    pub(crate) fn bytes(&self) -> usize {
        let st = lock(&self.state);
        let analyses: usize = st
            .entries
            .values()
            .filter_map(|e| match &e.outcome {
                Some(Outcome::Ready(a)) => Some(a),
                _ => None,
            })
            .flat_map(|a| a.pieces.iter())
            .map(|p| {
                let w = p.analysis.mask.window;
                // The cells, the distance, the offsets, and the tone grid's weights.
                w.len() * (1 + 4 + 4)
                    + p.analysis.tone.node_count() * p.analysis.tone.rim_count() * 8
            })
            .sum();
        let holes: usize = st
            .holes
            .values()
            .map(|h| h.mask.window.w * h.mask.window.h)
            .sum();
        analyses + holes + self.raw.bytes()
    }

    /// Lets go of the raw group's pixels kept for the windows (the photo's full-resolution intermediates go).
    pub(crate) fn drop_pixels(&self) {
        self.raw.clear();
    }

    /// The person left the photo: nothing is wanted for it, and a run that was started in the background stops.
    pub(crate) fn abandon(&self) {
        self.drop_pixels();
        let mut st = lock(&self.state);
        st.wanted = None;
        if let Some(run) = &st.running {
            run.stop.cancel();
        }
        if let Some(warming) = &st.warming {
            warming.cancel();
        }
    }

    pub(crate) fn working(&self) -> bool {
        lock(&self.state).finding
    }

    pub(crate) fn worker_alive(&self) -> bool {
        lock(&self.state).worker
    }
}

// ---------------------------------------------------------------------------------------------
// Holes
// ---------------------------------------------------------------------------------------------

/// What making a removal's hole came to.
enum HoleMade {
    /// The hole (it may be empty: a selection that selects nothing once Grow has acted).
    Hole(Arc<Hole>),
    /// The hole can't be made.
    Cant(CantBeMade),
    /// The hole needs the picture or the Object model and the caller asked for neither.
    Skipped,
}

fn hole_key(set: &WishSet, wish: &Wish) -> String {
    let needs_picture = match &wish.removal.select {
        RemovalSelect::Object(_) => true,
        RemovalSelect::Brush(b) => b.refine > 0.0,
        RemovalSelect::Spot(_) => false,
    };
    format!(
        "{}x{}|{}|{}",
        set.frame.width,
        set.frame.height,
        select_text(&wish.removal.select),
        if needs_picture { &set.picture_key } else { "" }
    )
}

fn field_failure(e: FieldError) -> Result<CantBeMade, RenderError> {
    match e {
        FieldError::Cancelled => Err(RenderError::Cancelled),
        FieldError::NotBuilt(r) => Ok(CantBeMade::NotBuilt(r)),
        FieldError::NothingToCopy => Ok(CantBeMade::NothingToCopy),
        FieldError::NothingOnFace => Ok(CantBeMade::NothingOnFace),
        FieldError::Failed(s) => Ok(CantBeMade::Failed(s)),
    }
}

fn method_of(m: RemovalMethod) -> Method {
    match m {
        RemovalMethod::Auto => Method::Auto,
        RemovalMethod::Heal => Method::Heal,
        RemovalMethod::Fill => Method::Fill,
    }
}

impl Renderer {
    /// The hole of a removal at the analysis resolution (`docs/37` section 3.1), with Refine edges on the analysis picture's luma first
    /// (section 2.2): the Brush's strokes drawn at this resolution, an Object's mask from the Object worker on the photo's picture
    /// at 0 EV, a Spot's disc. The picture is read lazily: a Spot, and a Brush or an Object with Refine at 0, read none. With
    /// `picture_ok` false a hole that needs the picture or the Object model is [`HoleMade::Skipped`] (the viewer's cheap path for the
    /// old fix of an edited removal).
    fn make_removal_hole(
        &self,
        set: &WishSet,
        wish: &Wish,
        reader: &Reader<'_>,
        picture_ok: bool,
        cancel: &CancelToken,
    ) -> Result<HoleMade, RenderError> {
        let frame = set.frame;
        let finish = |sel: Selection, grow: f64, refine: f64| -> Result<HoleMade, RenderError> {
            let margin = (grow.max(0.0) * 0.01 * frame.long_edge() as f64).ceil() as usize;
            let sel = match refine_selection(&sel, refine, frame, margin, &|a| reader.guide(a)) {
                Ok(s) => s,
                Err(e) => return field_failure(e).map(HoleMade::Cant),
            };
            let settings = HoleSettings {
                grow: grow * 100.0,
                edge: wish.removal.edge,
            };
            Ok(match build_hole(&sel, &settings, frame) {
                Ok(h) => HoleMade::Hole(Arc::new(h)),
                Err(e) => HoleMade::Cant(CantBeMade::Failed(e.to_string())),
            })
        };
        match &wish.removal.select {
            RemovalSelect::Spot(s) => finish(
                Selection::Spot(SpotSelection {
                    center: s.center,
                    radius: s.radius,
                }),
                s.grow,
                0.0,
            ),
            RemovalSelect::Brush(b) => {
                if !picture_ok && b.refine > 0.0 {
                    return Ok(HoleMade::Skipped);
                }
                let strokes = b
                    .strokes
                    .iter()
                    .map(|s| Stroke {
                        size: s.size,
                        hardness: s.hardness,
                        erase: s.erase,
                        points: s.points.clone(),
                    })
                    .collect();
                finish(Selection::Brush(strokes), b.grow, b.refine)
            }
            RemovalSelect::Object(o) => {
                if !picture_ok {
                    return Ok(HoleMade::Skipped);
                }
                // SAM reads the photo as the analysis does (the exposure at 0 EV), so its mask does not move with the Input's exposure.
                let plane = match self.object_plane_of(
                    &reader.src,
                    &o.points,
                    o.box_,
                    FeatureKind::Removal,
                    cancel,
                ) {
                    Ok(Some(p)) => p,
                    Ok(None) => return Ok(HoleMade::Cant(CantBeMade::NothingFound)),
                    Err(RenderError::Mask(m)) if m == NO_OBJECT_MODEL_SENTENCE => {
                        return Ok(HoleMade::Cant(CantBeMade::ObjectModelMissing));
                    }
                    Err(e) => return Err(e),
                };
                finish(
                    Selection::Object(ObjectSelection {
                        mask: (*plane).clone(),
                        box_frac: [0.0, 0.0, 1.0, 1.0],
                    }),
                    o.grow,
                    o.refine,
                )
            }
        }
    }

    /// [`Renderer::make_removal_hole`] through the photo's cache of holes (`store` keeps a new one in it).
    #[allow(clippy::too_many_arguments)] // one call site; the arguments are the pass's own state
    fn removal_hole(
        &self,
        graph: &PhotoGraph,
        set: &WishSet,
        wish: &Wish,
        reader: &Reader<'_>,
        picture_ok: bool,
        store: bool,
        cancel: &CancelToken,
    ) -> Result<HoleMade, RenderError> {
        let key = hole_key(set, wish);
        if let Some(h) = lock(&graph.removal.state).holes.get(&key) {
            return Ok(HoleMade::Hole(Arc::clone(h)));
        }
        cancel_check(cancel)?;
        let made = self.make_removal_hole(set, wish, reader, picture_ok, cancel)?;
        if let (HoleMade::Hole(h), true) = (&made, store) {
            let mut st = lock(&graph.removal.state);
            st.holes.insert(key, Arc::clone(h));
            st.holes_built += 1;
        }
        Ok(made)
    }
}

fn cancel_check(cancel: &CancelToken) -> Result<(), RenderError> {
    if cancel.is_cancelled() {
        Err(RenderError::Cancelled)
    } else {
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// The analysis of a removal
// ---------------------------------------------------------------------------------------------

/// A removal's hole, with where it sits.
struct Held {
    node: u32,
    id: u32,
    hole: HoleMade,
}

impl Renderer {
    /// The analysis of one removal from its hole: each piece's method (the Auto rule, or the removal's), its field from the analyser
    /// (or the manual source), checked against the photo, the forbidden set and its own hole, then the rim and the tone grid.
    #[allow(clippy::too_many_arguments)]
    fn analyse_removal(
        &self,
        analyser: &RemovalAnalyser,
        set: &WishSet,
        wish: &Wish,
        earlier: &[u32],
        held: &[Held],
        skin_field: &dyn SkinField,
        reader: &Reader<'_>,
        noise: &Mutex<Option<KeptNoise>>,
        tables: &AtomicU64,
        cancel: &CancelToken,
    ) -> Result<Outcome, RenderError> {
        let own = held
            .iter()
            .find(|h| h.node == wish.node && h.id == wish.removal.id);
        let hole = match own.map(|h| &h.hole) {
            Some(HoleMade::Hole(h)) => Arc::clone(h),
            Some(HoleMade::Cant(c)) => return Ok(Outcome::Failed(c.clone())),
            _ => {
                return Ok(Outcome::Failed(CantBeMade::Failed(
                    "The hole could not be made.".to_owned(),
                )));
            }
        };
        let frame = set.frame;
        let frame_window = Window::new(0, 0, frame.width, frame.height);
        let masks = match piece_masks(&hole) {
            Ok(m) => m,
            Err(e) => return Ok(Outcome::Failed(CantBeMade::Failed(e.to_string()))),
        };
        // Which pieces sit on a face's skin (`docs/37` section 3.5): the Auto rule heals more of them, and their source is the skin.
        let skins: Vec<OnSkin> = masks.iter().map(|m| piece_skin(m, skin_field)).collect();
        // The busy rule (`docs/37` section 2.3): under Auto, a piece the thickness rule would heal is filled when what is round it
        // is busy, on a face's skin only if it is a line. A source dragged by hand is a Heal's, so such a removal stays one.
        let method = method_of(wish.removal.method);
        let mut busy = vec![false; masks.len()];
        if method == Method::Auto
            && wish.removal.source == RemovalSource::Auto
            && analyser.source().offers(Resolved::Fill)
        {
            let mut others = ForbiddenSet::new();
            for other in held {
                let same = other.node == wish.node && other.id == wish.removal.id;
                if !same
                    && (other.node == wish.node || earlier.contains(&other.node))
                    && let HoleMade::Hole(h) = &other.hole
                    && !h.is_empty()
                {
                    others.add_hole(h, 0);
                }
            }
            for (i, (mask, piece)) in masks.iter().zip(&hole.pieces).enumerate() {
                let on_skin = matches!(skins.get(i), Some(OnSkin::Face(_)));
                if !piece.asks_what_is_round_it(frame, on_skin) {
                    continue;
                }
                cancel_check(cancel)?;
                let excluded = |x: i64, y: i64| {
                    others.contains(x, y)
                        || masks
                            .iter()
                            .enumerate()
                            .any(|(j, m)| j != i && m.in_filled(x, y))
                };
                match ring_spread(reader, mask, piece, frame, &excluded) {
                    Ok(spread) => {
                        tracing::debug!(
                            removal = wish.removal.id,
                            piece = i,
                            spread,
                            "what is round a piece"
                        );
                        busy[i] = spread > AUTO_RING_BUSY_STOPS;
                    }
                    Err(e) => return field_failure(e).map(Outcome::Failed),
                }
            }
        }
        let choices = choose(
            &hole,
            method,
            |p| matches!(skins.get(p.index), Some(OnSkin::Face(_))),
            |p| busy.get(p.index) == Some(&true),
        );
        let manual = match wish.removal.source {
            RemovalSource::Offset(o) => Some(manual_offset_px(o, frame)),
            RemovalSource::Auto => None,
        };
        let margin = (FORBIDDEN_MARGIN * frame.long_edge() as f64).ceil() as usize;
        let pass = NEXT_PASS.fetch_add(1, Ordering::Relaxed);
        let mut pieces = Vec::with_capacity(masks.len());
        for (i, (mask, choice)) in masks.iter().zip(&choices).enumerate() {
            cancel_check(cancel)?;
            let piece = &hole.pieces[i];
            let window = search_window(mask, piece, choice.method, frame);
            let search = Area {
                x: window.x,
                y: window.y,
                w: window.w,
                h: window.h,
            };
            // The holes that meet the window: this node's other removals and the earlier Removal nodes'.
            let mut forbidden = ForbiddenSet::new();
            // The same holes without the margin: what the rim bands leave out (`docs/37` section 4.2).
            let mut other_holes = ForbiddenSet::new();
            for other in held {
                let same = other.node == wish.node && other.id == wish.removal.id;
                if same || !(other.node == wish.node || earlier.contains(&other.node)) {
                    continue;
                }
                if let HoleMade::Hole(h) = &other.hole
                    && !h.is_empty()
                {
                    let w = h.mask.window;
                    if !w
                        .grown(margin, &Area::whole(frame.width, frame.height))
                        .intersect(&search)
                        .is_empty()
                    {
                        forbidden.add_hole(h, margin);
                        other_holes.add_hole(h, 0);
                    }
                }
            }
            // A hand-dragged source is the person's choice: it is not held to the skin (`docs/37` section 3.5).
            let restriction = match (skins[i], manual) {
                (OnSkin::Face(face), None) => {
                    let cap = search_radius_px(piece, choice.method, frame).min(
                        skin_field
                            .faces()
                            .iter()
                            .find(|f| f.index == face)
                            .map_or(0.0, |f| f.width_px),
                    );
                    // The window holds every place a source or its rim band can be: the piece grown by the capped radius, the rim
                    // band, the edge band and a margin for the erosion.
                    let reach = (cap + rim_band_px(frame) + piece.band_px).ceil() as usize + 8;
                    let area = Area {
                        x: mask.window.x,
                        y: mask.window.y,
                        w: mask.window.w,
                        h: mask.window.h,
                    }
                    .grown(reach, &Area::whole(frame.width, frame.height));
                    Some(SkinRestriction::new(skin_field, face, area))
                }
                _ => None,
            };
            let req = PieceRequest {
                removal: wish.removal.id,
                variant: wish.removal.variant.clamp(0, 99) as u32,
                resolved: choice.method,
                heal_path: choice.heal_path,
                piece,
                mask,
                hole: &hole,
                masks: &masks,
                pass,
                frame: frame_window,
                forbidden: &forbidden,
                holes: &other_holes,
                skin: restriction.as_ref(),
                picture: reader,
                cancelled: &|| cancel.is_cancelled(),
            };
            let others_in_hole = |x: i64, y: i64| {
                other_holes.contains(x, y)
                    || masks
                        .iter()
                        .enumerate()
                        .any(|(j, m)| j != i && m.in_filled(x, y))
            };
            // Every part of a segmented Heal gets its own grain bound, from its own rim band, and its own structure pixels.
            let made =
                analyse_piece(analyser.source(), &req, manual, &others_in_hole).and_then(|parts| {
                    let masks: Vec<RemovalMask> = parts.iter().map(|a| a.mask.clone()).collect();
                    parts
                        .into_iter()
                        .enumerate()
                        .map(|(k, a)| {
                            let excluded = |x: i64, y: i64| {
                                others_in_hole(x, y)
                                    || masks
                                        .iter()
                                        .enumerate()
                                        .any(|(j, m)| j != k && m.in_filled(x, y))
                            };
                            self.removal_measured(noise, tables, set, reader, a, &excluded)
                        })
                        .collect::<Result<Vec<_>, _>>()
                });
            match made {
                Ok(parts) => pieces.extend(parts.into_iter().map(|analysis| AnalysedPiece {
                    index: i,
                    resolved: choice.method,
                    thickness: piece.thickness,
                    band_px: piece.band_px,
                    skin: skins[i],
                    // A Heal's search was restricted; a Fill's context is not (`docs/37` section 15, OR-09).
                    restricted: restriction.is_some() && choice.method == Resolved::Heal,
                    analysis,
                })),
                Err(e) => return field_failure(e).map(Outcome::Failed),
            }
        }
        Ok(Outcome::Ready(Arc::new(RemovalAnalysis {
            node: wish.node,
            id: wish.removal.id,
            hole_px: hole.hole_px(),
            object: matches!(wish.removal.select, RemovalSelect::Object(_)),
            pieces,
        })))
    }
}

/// What a pass made for one removal.
struct Made {
    node: u32,
    id: u32,
    outcome: Option<Outcome>,
    limit: Option<CantBeMade>,
}

impl Renderer {
    /// `analysis` with what the photo says about its rim: the share of the rim's noise that the grain may add (`docs/37` section
    /// 4.3, OR-F12) and the pixels round it that are structure and not tone (section 4.2, OR-F15). The photo's noise table is
    /// made the first time and kept in `cache` under the picture's key.
    fn removal_measured(
        &self,
        cache: &Mutex<Option<KeptNoise>>,
        tables: &AtomicU64,
        set: &WishSet,
        reader: &Reader<'_>,
        analysis: PieceAnalysis,
        excluded: &dyn Fn(i64, i64) -> bool,
    ) -> Result<PieceAnalysis, FieldError> {
        let made = self.removal_noise_table(cache, tables, &set.picture_key, reader)?;
        let (noise, degain) = &*made;
        let frame = Window::new(0, 0, set.frame.width, set.frame.height);
        let band = rim_band_px(set.frame);
        // One read for both: the box of the grain's ring and of what the structure test reads, cut to the photo.
        let structure_box = structure::read_box(&analysis, band);
        let mut low = [structure_box.x, structure_box.y];
        let mut high = [structure_box.x1(), structure_box.y1()];
        if let Some(a) = ring_area(set.frame, &analysis.rim_band) {
            low = [low[0].min(a.x), low[1].min(a.y)];
            high = [high[0].max(a.x1()), high[1].max(a.y1())];
        }
        let low = [low[0].max(0), low[1].max(0)];
        let high = [
            high[0].min(set.frame.width as i64),
            high[1].min(set.frame.height as i64),
        ];
        let picture = reader.window(Area {
            x: low[0],
            y: low[1],
            w: (high[0] - low[0]).max(0) as usize,
            h: (high[1] - low[1]).max(0) as usize,
        })?;
        let grain_share = ring_share(&picture, degain, noise, &analysis.rim_band);
        let found = structure::find(&analysis, &picture, frame, band, excluded);
        PieceAnalysis {
            grain_share,
            ..analysis
        }
        .without_structure(found, frame, band, excluded)
        .map_err(|e| FieldError::Failed(e.to_string()))
    }

    /// The photo's noise table of `cache`, made and kept there when it has none for `key`.
    fn removal_noise_table(
        &self,
        cache: &Mutex<Option<KeptNoise>>,
        tables: &AtomicU64,
        key: &str,
        reader: &Reader<'_>,
    ) -> Result<Arc<(PhotoNoise, Degain)>, FieldError> {
        kept_noise(cache, key, || {
            let failed = |e| match e {
                RenderError::Cancelled => FieldError::Cancelled,
                other => FieldError::Failed(other.to_string()),
            };
            let frame = self.removal_picture(&reader.src).map_err(failed)?.1;
            let degain = self
                .removal_degain(&reader.src, reader.cancel, frame)
                .map_err(failed)?;
            let made = (measure_photo(reader, &degain, frame)?, degain);
            tables.fetch_add(1, Ordering::Relaxed);
            Ok(made)
        })
    }

    /// The vignetting gain of the analysis picture of `src` (R3, `docs/03-raw-decoding.md`). A DNG's gain maps are not in it.
    fn removal_degain(
        &self,
        src: &PhotoSource,
        cancel: &CancelToken,
        frame: Frame,
    ) -> Result<Degain, RenderError> {
        let mut job = Job::for_export(self.object_reference()?, src, cancel);
        let plan = job.plan();
        job.finish(1, ComputeDevice::Cpu, OutputTarget::Viewport);
        Ok(Degain::new(plan?.vignette.clone(), frame))
    }

    /// One pass over the photo's wishes (`docs/37` section 3.3): the holes of every removal (the forbidden sets and the limits need
    /// them all), then the analysis of each removal that has none for its key, node by node in the plan's order and by id, on this
    /// thread. With `keep` it is the worker's: each analysis goes into the photo's slot as it is made and the progress is told. Without
    /// it, it is an export's: an analysis the photo has for the right key is taken, the others are made and kept by nobody.
    ///
    /// # Errors
    /// [`RenderError::Cancelled`] when `cancel` says so; the removals' own failures are outcomes, not errors.
    fn removal_pass(
        &self,
        graph: &Arc<PhotoGraph>,
        src: &PhotoSource,
        set: &WishSet,
        keep: bool,
        cancel: &CancelToken,
    ) -> Result<Vec<Made>, RenderError> {
        let analyser = self.removal_analyser();
        let stripped = surface_source(src);
        let slot = &graph.removal;
        // The photo's noise table. An export takes the one the photo has and keeps what it makes for this pass only.
        let export_noise;
        let noise = if keep {
            &slot.photo_noise
        } else {
            export_noise = Mutex::new(lock(&slot.photo_noise).clone());
            &export_noise
        };
        // An export keeps nothing: its windows share pixels among themselves only.
        let mut reader = Reader::new(self, stripped, cancel, graph, set.picture_key.clone());
        if !keep {
            reader.raw = Arc::default();
        }
        // The faces' skin at the analysis resolution, when the set was made knowing the faces and one of them is in the photo.
        let skin_data = set
            .faces
            .entry
            .as_ref()
            .filter(|e| !e.faces.is_empty() || !e.small.is_empty())
            .and_then(|e| SkinData::new(e, set.frame));
        let skin_field: &dyn SkinField = match &skin_data {
            Some(d) => d,
            None => &NoFaces,
        };
        // 1. The holes.
        let mut held: Vec<Held> = Vec::new();
        for n in &set.nodes {
            for w in &n.wishes {
                cancel_check(cancel)?;
                let hole = self.removal_hole(graph, set, w, &reader, true, keep, cancel)?;
                held.push(Held {
                    node: n.node,
                    id: w.removal.id,
                    hole,
                });
            }
        }
        if keep {
            // Keep the holes this pass uses, and no others.
            let live: BTreeSet<String> = set.all().map(|w| hole_key(set, w)).collect();
            lock(&slot.state).holes.retain(|k, _| live.contains(k));
        }
        // 2. The limits of each node (`docs/37` section 6.2).
        let mut limits: BTreeMap<(u32, u32), CantBeMade> = BTreeMap::new();
        for n in &set.nodes {
            let sized: Vec<(u32, u64)> = n
                .wishes
                .iter()
                .filter_map(|w| {
                    held.iter()
                        .find(|h| h.node == n.node && h.id == w.removal.id)
                        .and_then(|h| match &h.hole {
                            HoleMade::Hole(hole) => Some((w.removal.id, hole.hole_px())),
                            _ => None,
                        })
                })
                .collect();
            let px: Vec<u64> = sized.iter().map(|s| s.1).collect();
            for ((id, _), state) in sized.iter().zip(check_limits(&px, set.frame)) {
                if state != LimitState::Within {
                    limits.insert((n.node, *id), CantBeMade::TooBig);
                }
            }
        }
        // 3. The analyses: first those of removals that have none yet, which the person is waiting to see, then those made again
        // (a neighbour's hole came into their window). No analysis reads another, so the order changes no bits.
        let mut order: Vec<_> = set
            .nodes
            .iter()
            .flat_map(|n| n.wishes.iter().map(move |w| (n, w)))
            .enumerate()
            .collect();
        {
            let st = lock(&slot.state);
            order.sort_by_key(|(_, (n, w))| st.entries.contains_key(&(n.node, w.removal.id)));
        }
        let mut out = Vec::new();
        for (place, (n, w)) in order {
            cancel_check(cancel)?;
            let at = (n.node, w.removal.id);
            let limit = limits.get(&at).cloned();
            let kept = lock(&slot.state)
                .entries
                .get(&at)
                .filter(|e| e.key.text == w.key.text && e.outcome.is_some())
                .cloned();
            let mut analysed = false;
            let outcome = if limit.is_some() {
                None
            } else if let Some(e) = kept {
                e.outcome.clone()
            } else {
                if keep {
                    lock(&slot.state).current = Some(at);
                }
                let made = self.analyse_removal(
                    &analyser,
                    set,
                    w,
                    &n.earlier,
                    &held,
                    skin_field,
                    &reader,
                    noise,
                    &slot.noise_tables,
                    cancel,
                )?;
                if keep {
                    let mut st = lock(&slot.state);
                    st.analyses += 1;
                    st.progress.0 += 1;
                    st.cancelled.remove(&at);
                    analysed = true;
                } else {
                    slot.export_analyses.fetch_add(1, Ordering::Relaxed);
                }
                Some(made)
            };
            if keep {
                let mut st = lock(&slot.state);
                st.put(
                    at,
                    Arc::new(Entry {
                        key: w.key.clone(),
                        outcome: outcome.clone(),
                        limit: limit.clone(),
                    }),
                );
            }
            if analysed {
                // Told after the entry is in the slot, with no lock held: the listener reads the slot.
                let (done, total) = lock(&slot.state).progress;
                self.removal_notify(graph.id(), RemovalPhase::Progress { done, total });
            }
            out.push((
                place,
                Made {
                    node: n.node,
                    id: w.removal.id,
                    outcome,
                    limit,
                },
            ));
        }
        out.sort_by_key(|(place, _)| *place);
        let out = out.into_iter().map(|(_, made)| made).collect();
        if keep {
            let mut st = lock(&slot.state);
            st.current = None;
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------------
// The worker
// ---------------------------------------------------------------------------------------------

impl Renderer {
    /// Who hears when the removal worker starts or ends its work for a photo ([`RemovalPhase`]). Replaces the one set before.
    pub fn set_removal_listener(&self, f: RemovalListener) {
        *lock(&self.inner.removal_listener) = Some(f);
    }

    /// Who hears, at once, that the removals of a photo are wanted again. The worker's own words ([`RemovalPhase`]) come only when a
    /// pass begins, which can be minutes later (the photo's noise table is made first); until then whoever shows the removals has to
    /// be told that they are not made. Replaces the one set before.
    pub fn set_removal_asked_listener(&self, f: RemovalAskedListener) {
        *lock(&self.inner.removal_asked_listener) = Some(f);
    }

    fn removal_asked(&self, id: PhotoId) {
        let listener = lock(&self.inner.removal_asked_listener).clone();
        if let Some(f) = listener {
            f(id);
        }
    }

    fn removal_notify(&self, id: PhotoId, phase: RemovalPhase) {
        let listener = lock(&self.inner.removal_listener).clone();
        if let Some(f) = listener {
            f(id, phase);
        }
    }

    /// Whether the worker is finding removals for the photo ("Finding…").
    #[must_use]
    pub fn removal_working(&self, id: PhotoId) -> bool {
        self.existing_graph(id).is_some_and(|g| g.removal.working())
    }

    /// Whether a background worker thread is alive for the photo, including one that only waits out the debounce.
    #[must_use]
    pub fn removal_worker_alive(&self, id: PhotoId) -> bool {
        self.existing_graph(id)
            .is_some_and(|g| g.removal.worker_alive())
    }

    /// `(done, total)` of the analyses the running pass has to make, for the head's "Finding… (2 of 5)"; `None` while nothing is being
    /// found.
    #[must_use]
    pub fn removal_progress(&self, id: PhotoId) -> Option<(usize, usize)> {
        let g = self.existing_graph(id)?;
        let st = lock(&g.removal.state);
        st.finding.then_some(st.progress)
    }

    /// How many analyses the worker made for the photo since its graph was made (one for each removal, and again for each change of
    /// its key): the count of `docs/37` section 9, "Analysis once".
    #[must_use]
    pub fn removal_analyses(&self, id: PhotoId) -> u64 {
        self.existing_graph(id)
            .map_or(0, |g| lock(&g.removal.state).analyses)
    }

    /// How many analyses exports made for the photo (they keep none).
    #[must_use]
    pub fn removal_export_analyses(&self, id: PhotoId) -> u64 {
        self.existing_graph(id)
            .map_or(0, |g| g.removal.export_analyses.load(Ordering::Relaxed))
    }

    /// How many raw groups the passes made for the photo's windows: one a pass where the reads share it, one a window where they do not.
    #[must_use]
    pub fn removal_group_reads(&self, id: PhotoId) -> u64 {
        self.existing_graph(id)
            .map_or(0, |g| g.removal.group_reads.load(Ordering::Relaxed))
    }

    /// How many windows of the Input's picture were read for the photo's removals.
    /// How many windows of the picture were read for the photo.
    #[must_use]
    pub fn removal_window_reads(&self, id: PhotoId) -> u64 {
        self.existing_graph(id)
            .map_or(0, |g| g.removal.window_reads.load(Ordering::Relaxed))
    }

    /// How many times the photo's noise table (`docs/37` section 4.3) was made.
    #[must_use]
    pub fn removal_noise_tables(&self, id: PhotoId) -> u64 {
        self.existing_graph(id)
            .map_or(0, |g| g.removal.noise_tables.load(Ordering::Relaxed))
    }

    /// How many pixels of the Input's picture the passes' windows made with the raw chain (by the worker and by exports). Pixels
    /// a pass or the photo already had are not made again and not counted.
    #[must_use]
    pub fn removal_window_pixels(&self, id: PhotoId) -> u64 {
        self.existing_graph(id)
            .map_or(0, |g| g.removal.window_px.load(Ordering::Relaxed))
    }

    /// How many background workers were started for the photo since its graph was made.
    #[must_use]
    pub fn removal_workers(&self, id: PhotoId) -> u64 {
        self.existing_graph(id)
            .map_or(0, |g| lock(&g.removal.state).workers)
    }

    /// How many holes the worker built for the photo.
    #[must_use]
    pub fn removal_holes_built(&self, id: PhotoId) -> u64 {
        self.existing_graph(id)
            .map_or(0, |g| lock(&g.removal.state).holes_built)
    }

    /// The photo is no longer the one being looked at: the worker stops and drops what it was asked.
    pub(crate) fn removal_leave(&self, id: PhotoId) {
        if let Some(g) = self.existing_graph(id) {
            g.removal.abandon();
        }
        // What the analysis reader kept of the photo goes with it.
        if let Some(Ok(reference)) = self.inner.object_reference.get() {
            reference.forget(id);
        }
    }

    /// Asks for the analyses of the photo's removals in the background (`docs/37` section 3.3). Returns at once. Nothing is done when
    /// every removal has an analysis for its key and the last pass saw these removals, or a worker already wants them; the worker waits
    /// until nobody has changed the wish for 150 ms, so a stream of requests (a drag of Kelvin, a brush stroke) makes one pass.
    pub fn removal_prepare(&self, src: &PhotoSource) {
        let graph = self.graph(src.id);
        let faces = FaceView::latest(self, &graph, src);
        let Ok(set) = self.removal_wishes(src, faces) else {
            return;
        };
        self.removal_prepare_keyed(&graph, src, Arc::new(set));
    }

    /// Asks again for the removals whose analysis failed for a reason of the picture or the model (not for one of the selection):
    /// forgets those failures and asks the worker.
    pub fn removal_retry(&self, src: &PhotoSource) {
        let graph = self.graph(src.id);
        let faces = FaceView::latest(self, &graph, src);
        let Ok(set) = self.removal_wishes(src, faces) else {
            return;
        };
        {
            let mut st = lock(&graph.removal.state);
            let before = st.entries.len();
            st.entries
                .retain(|_, e| !matches!(&e.outcome, Some(Outcome::Failed(CantBeMade::Failed(_)))));
            // Nothing forgotten, nothing to ask again.
            if st.entries.len() != before {
                st.last_sig = None;
                st.generation += 1;
            }
        }
        self.removal_prepare_keyed(&graph, src, Arc::new(set));
    }

    fn removal_prepare_keyed(&self, graph: &Arc<PhotoGraph>, src: &PhotoSource, set: Arc<WishSet>) {
        let sig = set.signature();
        // A photo with a live removal wants its faces (`docs/37` section 3.5): the face worker is the one Face Refinement uses, so a
        // photo with both finds them once. It runs for the picture the faces are made on, not for the removals' keys.
        if let (Some(key), Some(model)) = (set.faces.key.clone(), self.face_model())
            && !set.faces.failed
            && !set
                .faces
                .entry
                .as_ref()
                .is_some_and(|e| e.key.text == key.text)
            && set.nodes.iter().any(|n| !n.wishes.is_empty())
        {
            self.faces_prepare_keyed(graph, &model, src, key);
        }
        let start_worker = {
            let mut st = lock(&graph.removal.state);
            let pending = set
                .all()
                .filter(|w| {
                    !st.entries.get(&(w.node, w.removal.id)).is_some_and(|e| {
                        e.key.text == w.key.text && (e.outcome.is_some() || e.limit.is_some())
                    })
                })
                .count();
            // A node with no removal has the signature of no node at all, and still wants the photo's noise table.
            let table_wanted =
                has_removal_node(&src.settings) && lock(&graph.removal.photo_noise).is_none();
            // Nothing to make, and nothing else under way: a wish or a run for other settings (an edit taken back) is replaced.
            let made = pending == 0
                && !table_wanted
                && st.last_sig.as_deref() == Some(sig.as_str())
                && st.wanted.is_none()
                && st.running.is_none();
            // A run that was stopped (the person left the photo and came back) makes nothing more: it is not under way.
            if made
                || st.wanted.as_ref().is_some_and(|w| w.sig == sig)
                || st.running.as_ref().is_some_and(|r| {
                    !r.stop.is_cancelled()
                        && (r.sig == sig || r.resolved_sig.as_deref() == Some(sig.as_str()))
                })
            {
                return;
            }
            // A newer wish stops the run of an older one.
            if let Some(run) = st.running.as_ref() {
                run.stop.cancel();
            }
            st.wanted = Some(Wanted {
                set,
                src: src.clone(),
                sig,
                at: Instant::now(),
            });
            let start = !std::mem::replace(&mut st.worker, true);
            st.workers += u64::from(start);
            start
        };
        if start_worker {
            self.removal_start_worker(graph);
        }
        self.removal_asked(graph.id());
    }

    fn removal_start_worker(&self, graph: &Arc<PhotoGraph>) {
        let renderer = self.clone();
        let worker_graph = Arc::clone(graph);
        let spawned = std::thread::Builder::new()
            .name("yellowmoon-removal-prepare".to_owned())
            .spawn(move || {
                let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    renderer.removal_worker(&worker_graph);
                }));
                if ended.is_err() {
                    renderer.removal_worker_died(&worker_graph);
                }
            });
        if let Err(e) = spawned {
            tracing::error!(error = %e, "the Removal worker could not start");
            let mut st = lock(&graph.removal.state);
            st.worker = false;
            st.wanted = None;
        }
    }

    /// The wish with the faces known (`docs/37` section 3.5). A removal that has to be analysed and could sit on a face (its selection
    /// meets a face the photo has, or the faces are not known yet) needs them: they are found now, by the face worker's own run
    /// (`removal_faces`, shared with Face Refinement), and the keys are made again knowing them. A wish that needs none is returned
    /// as it is.
    ///
    /// # Errors
    /// [`RenderError::Cancelled`].
    /// The holes of the wanted removals, built before the faces are waited for (`docs/37` section 15): an Object removal's outline is drawn
    /// as soon as its hole is there, and the pass finds the holes in the slot. A hole that can't be made is left to the pass, which says why.
    fn removal_holes_first(
        &self,
        graph: &Arc<PhotoGraph>,
        wanted: &Wanted,
        stop: &CancelToken,
    ) -> Result<(), RenderError> {
        let slot = &graph.removal;
        let reader = Reader::new(
            self,
            surface_source(&wanted.src),
            stop,
            graph,
            wanted.set.picture_key.clone(),
        );
        let mut built = false;
        for w in wanted.set.all() {
            if !matches!(w.removal.select, RemovalSelect::Object(_)) {
                continue;
            }
            cancel_check(stop)?;
            if lock(&slot.state)
                .holes
                .contains_key(&hole_key(&wanted.set, w))
            {
                continue;
            }
            match self.removal_hole(graph, &wanted.set, w, &reader, true, true, stop) {
                Ok(_) => built = true,
                Err(RenderError::Cancelled) => return Err(RenderError::Cancelled),
                // The pass makes it again and fails the removal with the reason.
                Err(_) => {}
            }
        }
        if built {
            let (done, total) = lock(&slot.state).progress;
            self.removal_notify(graph.id(), RemovalPhase::Progress { done, total });
        }
        Ok(())
    }

    fn removal_resolve(
        &self,
        graph: &Arc<PhotoGraph>,
        wanted: &Wanted,
        stop: &CancelToken,
    ) -> Result<Arc<WishSet>, RenderError> {
        let needs = {
            let st = lock(&graph.removal.state);
            wanted.set.all().any(|w| {
                let fresh = st
                    .entries
                    .get(&(w.node, w.removal.id))
                    .is_some_and(|e| e.key.text == w.key.text && e.outcome.is_some());
                !fresh && matches!(w.skin, SkinState::Unknown | SkinState::Meets)
            })
        };
        if !needs {
            return Ok(Arc::clone(&wanted.set));
        }
        let view = self.removal_faces(graph, &wanted.src, true, stop)?;
        if stop.is_cancelled() {
            return Err(RenderError::Cancelled);
        }
        Ok(Arc::new(self.removal_wishes(&wanted.src, view)?))
    }

    /// The background worker of a photo: makes what is wanted, one pass at a time, until nothing is. A wish is taken once it has been
    /// left alone for [`PREPARE_DEBOUNCE`]. The listener hears [`RemovalPhase::Started`] when the first pass that has analyses to make
    /// begins and [`RemovalPhase::Finished`] when the worker ends; a worker whose wishes were all dropped before a pass began (the person
    /// left the photo) ends without a word.
    fn removal_worker(&self, graph: &Arc<PhotoGraph>) {
        let id = graph.id();
        let mut announced = false;
        let mut failed: Option<String> = None;
        loop {
            let wanted = {
                let mut st = lock(&graph.removal.state);
                match &st.wanted {
                    None => {
                        st.worker = false;
                        st.finding = false;
                        break;
                    }
                    Some(w) if w.at.elapsed() < PREPARE_DEBOUNCE => {
                        let wait = PREPARE_DEBOUNCE - w.at.elapsed();
                        drop(st);
                        std::thread::sleep(wait);
                        continue;
                    }
                    Some(_) => st.wanted.take(),
                }
            };
            let Some(wanted) = wanted else { continue };
            if self.is_retired(id) {
                continue;
            }
            let stop = CancelToken::new();
            let count_pending = |st: &SlotState, set: &WishSet| {
                set.all()
                    .filter(|w| {
                        !st.entries
                            .get(&(w.node, w.removal.id))
                            .is_some_and(|e| e.key.text == w.key.text && e.outcome.is_some())
                    })
                    .count()
            };
            let pending = {
                let mut st = lock(&graph.removal.state);
                let pending = count_pending(&st, &wanted.set);
                st.running = Some(Running {
                    sig: wanted.sig.clone(),
                    resolved_sig: None,
                    stop: stop.clone(),
                });
                st.finding = pending > 0;
                st.progress = (0, pending);
                pending
            };
            if pending > 0 && !announced {
                announced = true;
                lock(&graph.removal.state).announced = true;
                self.removal_notify(id, RemovalPhase::Started);
            }
            let started = Instant::now();
            // The faces first, when a removal that has to be analysed can sit on one (`docs/37` section 3.5): the keys are made
            // again knowing them, and the pass is over that set.
            let mut used = Arc::clone(&wanted.set);
            // A panic in a pass (a model, a kernel, a bug) is a failed pass: the worker goes on, the removals say so, and the listener hears the end.
            let pass = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.removal_holes_first(graph, &wanted, &stop)
                    .and_then(|()| self.removal_resolve(graph, &wanted, &stop))
                    .and_then(|set| {
                        {
                            let mut st = lock(&graph.removal.state);
                            let pending = count_pending(&st, &set);
                            if let Some(run) = st.running.as_mut() {
                                run.resolved_sig = Some(set.signature());
                            }
                            st.finding = pending > 0;
                            st.progress = (0, pending);
                        }
                        used = Arc::clone(&set);
                        self.removal_pass(graph, &wanted.src, &set, true, &stop)
                    })
            }));
            let result = pass.unwrap_or_else(|payload| {
                tracing::error!(panic = %panic_text(payload.as_ref()), "a removal pass panicked");
                Err(RenderError::Removal(PASS_PANICKED.to_owned()))
            });
            if pending == 0 && result.is_ok() {
                self.removal_warm_up(graph, &wanted.src, &used.picture_key);
            }
            let mut st = lock(&graph.removal.state);
            st.running = None;
            st.current = None;
            st.passes += 1;
            match result {
                Ok(made) => {
                    st.last_sig = Some(used.signature());
                    failed = made.iter().find_map(|m| match (&m.limit, &m.outcome) {
                        (Some(c), _) | (None, Some(Outcome::Failed(c))) => {
                            Some(c.export_sentence(m.id))
                        }
                        _ => None,
                    });
                    tracing::debug!(
                        ms = started.elapsed().as_secs_f64() * 1000.0,
                        removals = made.len(),
                        "the removals are ready"
                    );
                }
                Err(RenderError::Cancelled) => {
                    // What was wanted and not finished is cancelled until something asks again.
                    for w in used.all() {
                        let at = (w.node, w.removal.id);
                        let fresh = st
                            .entries
                            .get(&at)
                            .is_some_and(|e| e.key.text == w.key.text && e.outcome.is_some());
                        if !fresh {
                            st.cancelled.insert(at);
                        }
                    }
                }
                Err(e) => {
                    tracing::warn!(error = %e, "the removals could not be analysed");
                    failed = Some(e.to_string());
                    // Nothing asks again for these keys until they change.
                    for w in used.all() {
                        let at = (w.node, w.removal.id);
                        let fresh = st
                            .entries
                            .get(&at)
                            .is_some_and(|x| x.key.text == w.key.text && x.outcome.is_some());
                        if !fresh {
                            st.put(
                                at,
                                Arc::new(Entry {
                                    key: w.key.clone(),
                                    outcome: Some(Outcome::Failed(CantBeMade::Failed(
                                        e.to_string(),
                                    ))),
                                    limit: None,
                                }),
                            );
                        }
                    }
                    st.last_sig = Some(used.signature());
                }
            }
        }
        if announced {
            lock(&graph.removal.state).announced = false;
            self.removal_notify(id, RemovalPhase::Finished { failed });
        }
    }

    /// The photo's noise table (`docs/37` section 4.3), made while there is nothing to analyse, so that the first removal does
    /// not wait for it: on a photo with an Object Removal node only, and once (a later change of the picture's key is left to
    /// the analysis that needs it). Its failures are left to that analysis too.
    fn removal_warm_up(&self, graph: &Arc<PhotoGraph>, src: &PhotoSource, picture_key: &str) {
        let slot = &graph.removal;
        if !has_removal_node(&src.settings) || lock(&slot.photo_noise).is_some() {
            return;
        }
        let stop = CancelToken::new();
        {
            let mut st = lock(&slot.state);
            // Left, or something to analyse has come in: that makes the table itself. A photo left since the pass ended has
            // stopped the pass's run, the only token there was to stop.
            let stopped = st.running.as_ref().is_some_and(|r| r.stop.is_cancelled());
            if stopped || self.is_retired(graph.id()) || st.wanted.is_some() {
                return;
            }
            st.warming = Some(stop.clone());
        }
        let reader = Reader::new(
            self,
            surface_source(src),
            &stop,
            graph,
            picture_key.to_owned(),
        );
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.removal_noise_table(&slot.photo_noise, &slot.noise_tables, picture_key, &reader)
        }));
        if let Ok(Err(e)) = &made {
            tracing::debug!(error = %e, "the photo's noise table was not made ahead");
        }
        lock(&slot.state).warming = None;
    }

    /// The worker thread ended by a panic outside a pass (the pass's own are caught): the slot is made ready for the next wish, the
    /// removals that were wanted are failed with a sentence, and the listener hears the end if it heard the start.
    fn removal_worker_died(&self, graph: &Arc<PhotoGraph>) {
        let announced = {
            let mut st = lock(&graph.removal.state);
            st.worker = false;
            st.running = None;
            st.current = None;
            st.finding = false;
            st.wanted = None;
            st.last_sig = None;
            std::mem::take(&mut st.announced)
        };
        if announced {
            self.removal_notify(
                graph.id(),
                RemovalPhase::Finished {
                    failed: Some(PASS_PANICKED.to_owned()),
                },
            );
        }
    }
}

/// What the person is told when a pass stopped unexpectedly.
const PASS_PANICKED: &str = "Finding this removal stopped unexpectedly. Change the removal or open the photo again to try once more.";

/// What a caught panic says, for the log.
fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|m| (*m).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------------------------
// The viewer and the export
// ---------------------------------------------------------------------------------------------

/// `old` cut to where the old and the new holes overlap: the old fix is kept there and the original shows elsewhere (`docs/37`
/// section 2.7). Each piece keeps the pixels that were in its `H` and are in the new `H` (and those of its band that are in the new
/// `H_d`); a piece with no hole left is dropped; the rim and the tone grid are made again for what is left. `None` when nothing is
/// left.
fn clip_to_new_hole(old: &RemovalAnalysis, new: &Hole, frame: Frame) -> Option<RemovalAnalysis> {
    let frame_window = Window::new(0, 0, frame.width, frame.height);
    let band = rim_band_px(frame);
    let mut pieces = Vec::new();
    for parts in old.whole_pieces() {
        // The cut is made on the piece as a whole, then shared out, so that the ramp's distances are to the whole clipped hole.
        let masks: Vec<&RemovalMask> = parts.iter().map(|p| &p.analysis.mask).collect();
        let whole = RemovalMask::union(&masks)?;
        let w = whole.window;
        let mask = RemovalMask::from_fn(w, |x, y| {
            let cell = whole.cell(x, y);
            if cell == CELL_HOLE && new.mask.in_hole(x, y) {
                CELL_HOLE
            } else if cell != 0 && new.mask.in_filled(x, y) {
                CELL_BAND
            } else {
                0
            }
        })
        .ok()?;
        if !(w.y..w.y1()).any(|y| (w.x..w.x1()).any(|x| mask.in_hole(x, y))) {
            continue;
        }
        let split = if parts.len() == 1 {
            vec![(0, mask.clone())]
        } else {
            mask.split_by(|x, y| {
                parts
                    .iter()
                    .position(|p| p.analysis.mask.in_filled(x, y))
                    .unwrap_or(0)
            })
        };
        for (i, own) in split {
            let others = |x: i64, y: i64| mask.in_filled(x, y) && !own.in_filled(x, y);
            let Ok(analysis) = PieceAnalysis::build(
                own.clone(),
                parts[i].analysis.base.clone(),
                frame_window,
                band,
                &others,
            )
            .and_then(|a| {
                a.without_structure(
                    parts[i].analysis.structure.clone(),
                    frame_window,
                    band,
                    &others,
                )
            }) else {
                continue;
            };
            let analysis = PieceAnalysis {
                grain_share: parts[i].analysis.grain_share,
                ..analysis
            };
            pieces.push(AnalysedPiece {
                analysis,
                ..parts[i].clone()
            });
        }
    }
    (!pieces.is_empty()).then(|| RemovalAnalysis {
        node: old.node,
        id: old.id,
        hole_px: new.hole_px(),
        object: old.object,
        pieces,
    })
}

impl Renderer {
    /// The removals of the photo for a **viewer** (`docs/37` section 3.3): it never waits. For each removal it takes the analysis the
    /// photo has for the key, otherwise the latest one made under another key (the old field is used while Kelvin is dragged; for an
    /// edited selection the old fix is cut to where the old and the new holes overlap) and none when there is none, and asks the
    /// worker for the right ones. A removal with no analysis is the identity, its status says why.
    ///
    /// # Errors
    /// [`RenderError`] for estimates that cannot make a picture.
    pub fn removals_viewer(&self, src: &PhotoSource) -> Result<RemovalSet, RenderError> {
        self.removals_seen(src, true)
    }

    /// Where the photo's removals stand, for the app's `removal_state` event: [`Renderer::removals_viewer`] **without asking the worker
    /// for anything** and without the old fixes cut to a new hole (a removal that is being made again has no analysis here, unless
    /// only the picture changed). It reads the photo's slot and nothing else, so the listener can call it when the worker tells it
    /// something, and it can't start a worker by it.
    ///
    /// # Errors
    /// [`RenderError`] for estimates that cannot make a picture.
    pub fn removals_peek(&self, src: &PhotoSource) -> Result<RemovalSet, RenderError> {
        self.removals_seen(src, false)
    }

    /// `ask` is the viewer's: ask the worker for the right analyses, and cut an edited removal's old fix to the new hole.
    fn removals_seen(&self, src: &PhotoSource, ask: bool) -> Result<RemovalSet, RenderError> {
        let graph = self.graph(src.id);
        let faces = FaceView::latest(self, &graph, src);
        let set = Arc::new(self.removal_wishes(src, faces)?);
        if set.nodes.is_empty() {
            return Ok(RemovalSet::default());
        }
        if ask {
            self.removal_prepare_keyed(&graph, src, Arc::clone(&set));
        }
        let stripped = surface_source(src);
        let cancel = CancelToken::new();
        let reader = Reader::new(self, stripped, &cancel, &graph, set.picture_key.clone());
        let mut views = Vec::new();
        for w in set.all() {
            let at = (w.node, w.removal.id);
            let (entry, running, wanted) = {
                let st = lock(&graph.removal.state);
                (
                    st.entries.get(&at).cloned(),
                    st.current == Some(at),
                    st.wanted.is_some() || st.running.is_some(),
                )
            };
            let cancelled = lock(&graph.removal.state).cancelled.contains(&at);
            let waiting = |stale: bool, analysis: Option<Arc<RemovalAnalysis>>| RemovalView {
                node: w.node,
                id: w.removal.id,
                status: if running {
                    RemovalStatus::Running
                } else if cancelled && !wanted {
                    RemovalStatus::Cancelled
                } else {
                    RemovalStatus::Waiting
                },
                analysis,
                stale,
                hole: None,
            };
            let view = match entry {
                None => waiting(false, None),
                Some(e) => {
                    let fresh = e.key.text == w.key.text && e.outcome.is_some();
                    match (&e.limit, &e.outcome) {
                        (Some(c), _) if fresh || e.key.own == w.key.own => RemovalView {
                            node: w.node,
                            id: w.removal.id,
                            status: RemovalStatus::Failed(c.clone()),
                            analysis: None,
                            stale: false,
                            hole: None,
                        },
                        (_, Some(Outcome::Ready(a))) if fresh => RemovalView {
                            node: w.node,
                            id: w.removal.id,
                            status: RemovalStatus::Ready,
                            analysis: Some(Arc::clone(a)),
                            stale: false,
                            hole: None,
                        },
                        (_, Some(Outcome::Failed(c))) if fresh => RemovalView {
                            node: w.node,
                            id: w.removal.id,
                            status: RemovalStatus::Failed(c.clone()),
                            analysis: None,
                            stale: false,
                            hole: None,
                        },
                        (_, Some(Outcome::Ready(old))) => {
                            if e.key.own == w.key.own {
                                // Only the picture or a neighbour changed: the old field fits the same hole.
                                waiting(true, Some(Arc::clone(old)))
                            } else {
                                // The selection changed: the old fix where the old and the new holes overlap.
                                let clipped = if ask {
                                    match self.removal_hole(
                                        &graph, &set, w, &reader, false, true, &cancel,
                                    ) {
                                        Ok(HoleMade::Hole(h)) => {
                                            clip_to_new_hole(old, &h, set.frame)
                                        }
                                        _ => None,
                                    }
                                } else {
                                    None
                                };
                                waiting(true, clipped.map(Arc::new))
                            }
                        }
                        _ => waiting(false, None),
                    }
                }
            };
            let mut view = view;
            if matches!(w.removal.select, RemovalSelect::Object(_)) {
                view.hole = lock(&graph.removal.state)
                    .holes
                    .get(&hole_key(&set, w))
                    .cloned();
            }
            views.push(view);
        }
        Ok(RemovalSet {
            views,
            frame_px: [set.frame.width, set.frame.height],
        })
    }

    /// The removals of the photo for an **export** (`docs/37` sections 3.3 and 6.2): the analyses the photo has for the right keys,
    /// and the others made now, on this thread, on the CPU, and kept by nobody, so the bytes of an export never depend on what a viewer
    /// ran. A removal that can't be made refuses the export.
    ///
    /// # Errors
    /// [`RenderError::Removal`] with the sentence of the first removal that can't be made ("Removal 3 can't be made. Nothing to copy
    /// from here. Mark a smaller area, or delete the removal, and export again."); [`RenderError::Cancelled`]; the errors of the picture.
    pub fn removals_export(
        &self,
        src: &PhotoSource,
        cancel: &CancelToken,
    ) -> Result<RemovalSet, RenderError> {
        self.removals_export_signed(src, cancel).map(|(set, _)| set)
    }

    /// [`Renderer::removals_export`] with the signature of the wishes it was made for (empty when there is no removal).
    fn removals_export_signed(
        &self,
        src: &PhotoSource,
        cancel: &CancelToken,
    ) -> Result<(RemovalSet, String), RenderError> {
        let graph = self.graph(src.id);
        // The faces first, made for this export when the photo has none for its picture and kept by nobody.
        let first = self.removal_wishes(src, FaceView::latest(self, &graph, src))?;
        if first.nodes.is_empty() {
            return Ok((RemovalSet::default(), String::new()));
        }
        let needs = first
            .all()
            .any(|w| matches!(w.skin, SkinState::Unknown | SkinState::Meets));
        let set = if needs {
            let view = self.removal_faces(&graph, src, false, cancel)?;
            self.removal_wishes(src, view)?
        } else {
            first
        };
        // The preflight of the same export has made them: the render takes them (OR-07c).
        let signature = set.signature();
        if let Some(held) = lock(&graph.removal.held)
            .iter()
            .find(|h| h.signature == signature)
        {
            cancel_check(cancel)?;
            return Ok((held.set.clone(), signature));
        }
        let made = self.removal_pass(&graph, src, &set, false, cancel)?;
        let mut views = Vec::with_capacity(made.len());
        for m in made {
            let (status, analysis) = match (&m.limit, m.outcome) {
                (Some(c), _) => (RemovalStatus::Failed(c.clone()), None),
                (None, Some(Outcome::Ready(a))) => (RemovalStatus::Ready, Some(a)),
                (None, Some(Outcome::Failed(c))) => (RemovalStatus::Failed(c), None),
                (None, None) => (RemovalStatus::Waiting, None),
            };
            views.push(RemovalView {
                node: m.node,
                id: m.id,
                status,
                analysis,
                stale: false,
                hole: None,
            });
        }
        let out = RemovalSet {
            views,
            frame_px: [set.frame.width, set.frame.height],
        };
        if let Some((_, id, c)) = out.first_failure() {
            return Err(RenderError::Removal(c.export_sentence(id)));
        }
        Ok((out, signature))
    }

    /// [`Renderer::removals_export`], and the set it makes held until the returned guard is dropped: the render of the same export
    /// (any call of `removals_export` for the same photo, settings and picture while the guard lives) takes this set instead of
    /// analysing again, so an export analyses once. The set is the export's own: a viewer's analyses are never used to make it
    /// (those with the right key are, as before, the same bytes) and nothing outlives the guard.
    ///
    /// # Errors
    /// As [`Renderer::removals_export`].
    pub fn hold_export_removals(
        &self,
        src: &PhotoSource,
        cancel: &CancelToken,
    ) -> Result<HeldRemovals, RenderError> {
        let (set, signature) = self.removals_export_signed(src, cancel)?;
        let graph = self.graph(src.id);
        let token = graph.removal.held_tokens.fetch_add(1, Ordering::Relaxed);
        if !set.views.is_empty() {
            lock(&graph.removal.held).push(HeldExport {
                token,
                signature,
                set,
            });
        }
        Ok(HeldRemovals { graph, token })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A source of one grey that fails or panics at its third window.
    struct Breaks {
        reads: AtomicU64,
        panics: bool,
        armed: bool,
    }

    impl PictureSource for Breaks {
        fn window(&self, area: Area) -> Result<Picture, FieldError> {
            if self.reads.fetch_add(1, Ordering::SeqCst) == 2 && self.armed {
                assert!(!self.panics, "a bug while the table is made");
                return Err(FieldError::Cancelled);
            }
            let w = Window::new(area.x, area.y, area.w, area.h);
            Picture::new(w, vec![[0.3; 3]; w.len()]).map_err(|e| FieldError::Failed(e.to_string()))
        }

        fn guide(&self, area: Area) -> Result<Vec<f64>, FieldError> {
            Ok(vec![0.0; area.w * area.h])
        }
    }

    #[test]
    fn a_panic_or_a_cancel_inside_the_noise_table_leaves_the_next_pass_to_make_it() {
        let frame = Frame {
            width: 2000,
            height: 1500,
        };
        let cache = Mutex::new(None);
        let make = |source: &Breaks| {
            kept_noise(&cache, "photo", || {
                let degain = Degain::new(None, frame);
                Ok((measure_photo(source, &degain, frame)?, degain))
            })
        };
        let source = |panics, armed| Breaks {
            reads: AtomicU64::new(0),
            panics,
            armed,
        };
        let cancelled = make(&source(false, true));
        assert!(matches!(cancelled, Err(FieldError::Cancelled)));
        assert!(lock(&cache).is_none());
        let panicked =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make(&source(true, true))));
        assert!(panicked.is_err());
        assert!(!cache.is_poisoned() && lock(&cache).is_none());
        let whole = source(false, false);
        let made = make(&whole).expect("made");
        assert_eq!(whole.reads.load(Ordering::SeqCst), 36);
        let unused = source(false, true);
        assert!(Arc::ptr_eq(&made, &make(&unused).expect("kept")));
        assert_eq!(unused.reads.load(Ordering::SeqCst), 0);
    }

    /// A hole the worker built has the outline its analysis will have: one ring round a disc, in shares of the photo frame, so the page
    /// can draw an Object removal's outline before the faces, the Heal or the Fill are made.
    #[test]
    fn a_hole_has_an_outline_before_its_analysis_exists() {
        let frame = Frame {
            width: 640,
            height: 420,
        };
        let hole = build_hole(
            &Selection::Spot(SpotSelection {
                center: [0.5, 0.5],
                radius: 0.05,
            }),
            &HoleSettings {
                grow: 0.0,
                edge: 0.0,
            },
            frame,
        )
        .expect("a hole");
        let rings = hole_rings_of(&hole, [640, 420]);
        assert_eq!(rings.len(), 1, "one disc, one ring");
        let (cx, cy) = (0.5 * 640.0, 0.5 * 420.0);
        for p in &rings[0] {
            let d = ((p[0] * 640.0 - cx).powi(2) + (p[1] * 420.0 - cy).powi(2)).sqrt();
            assert!((d - 32.0).abs() < 4.0, "{d} px from the middle");
        }
        assert_eq!(hole_rings_of(&hole, [640, 420]), rings, "deterministic");
        assert!(hole_rings_of(&hole, [0, 0]).is_empty());
    }
}
