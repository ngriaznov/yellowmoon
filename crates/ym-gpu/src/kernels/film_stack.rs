//! The Film nodes of a plan on the device (`docs/24-film.md` section 3.9c, `docs/17-gpu.md` section 11a), and the Face
//! Refinement nodes and the Blur nodes, which the colour kernel runs as Film steps too (`docs/27` S-13, `docs/33` section 6;
//! the Blur node's passes are `kernels::blur_stack`).
//!
//! A Film node is not per pixel, so the colour kernel cannot run it in its loop. The render makes the node's picture
//! **before the colour pass**, from the colour chain stopped at the node's input, and the loop's Film step blends that
//! picture by the node's mask times its Strength (`N_FILM` in `color.wgsl`). This module is that render, on the device:
//! for each live Film node in the plan's order
//!
//! 1. the node's *prefix* chain (the plan stopped at the node's input, no look, the node bypassed:
//!    [`FilmNodeSpec::prefix`]) colours the camera RGB the node reads, over the area the node reads ([`Stop::C10`], LogC4 /
//!    AWG4 f32);
//! 2. [`encode_film_tile`] makes the node's LogC4 over the area the chain after it needs, in absolute pixels of the photo's
//!    extent, so that a tile equals the same pixels of the whole frame bit for bit (`docs/24` section 3.9a);
//! 3. the picture is kept for the next node's prefix chain and for the final colour pass
//!    ([`PreparedChain::with_film`], which copies the part under its window into the first planes of the plan buffer).
//!
//! The areas are the CPU's (`ym-core`'s `film_pass`): `made[i]` is what the nodes after `i` read of it, `read[i]` is
//! `made[i]` grown by the node's halo, and the first node reads `need` grown by every halo, cut to the photo's extent.
//!
//! **Plain data.** `ym-gpu` takes no `ym-film` type: the caller (`ym-core`) converts the baked tables and the plan and
//! hands a [`FilmTables`] that builds the tables on demand. The uploaded tables are kept per device ([`FilmDevice`] in a
//! small LRU, dropped by [`release_tables`](super::color::release_tables)), by a key the caller makes from the identity of
//! its baked tables, so a change of exposure, print exposure or coupler amount (the scalars) uploads nothing.

use std::any::Any;
use std::cell::RefCell;
use std::sync::{Arc, Weak};

use crate::cpu::sampler::SamplerGrid;
use ym_color::display::ColorChain;
use ym_color::mask::PhotoFrame;
use ym_color::mask_raster::{Area, RasterRow, RasterSet};
use ym_color::removal::reexpose::Reexposure;
use ym_color::schedule::{Schedule, StepKind, union_area};

use super::blur_stack::{BlurWork, encode_blur_picture, type_name, window_in};
use super::color::{PreparedChain, Stop};
use super::face::{
    FacePlan, FaceRegion, KeptRegion, Protect, ToneSource, make_region, place_region,
};
use super::film::{
    FRect, FilmColourData, FilmDevice, FilmImage, FilmPlan, FilmScalars, encode_film_tile, halos,
};
use super::mask_raster::{PlaneKey, RasterJob, RasterPlanes, encode_raster_planes_over};
use super::removal::{ClusterData, ClusterIo, DiffuseFn, KeptCluster, make_cluster, place_cluster};
use crate::cpu::Placement;
use crate::cpu::tiling::Rect;
use crate::device::{GpuContext, GpuError};
use crate::image::GpuImage;
use crate::stream::{Counters, PassList};

/// The pictures the Film nodes made, by node.
#[derive(Debug, Default)]
pub struct FilmPictures {
    images: Vec<(u32, Arc<FilmImage>)>,
}

impl FilmPictures {
    /// No picture: nothing of the photo is under the window (the colour pass reads zeros for every Film node, and no pixel
    /// of the window is the photo's).
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// The picture of `node`.
    #[must_use]
    pub fn get(&self, node: u32) -> Option<&Arc<FilmImage>> {
        self.images.iter().find(|(n, _)| *n == node).map(|(_, i)| i)
    }

    /// The number of pictures.
    #[must_use]
    pub fn len(&self) -> usize {
        self.images.len()
    }

    /// Whether there is no picture.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.images.is_empty()
    }
}

/// How the tables of a Film node are found on the device and built when they are not there.
#[derive(Clone)]
pub struct FilmTables {
    /// What names the uploaded tables: the identity of the caller's baked tables (their addresses) and the output. The
    /// scalars are not in it.
    pub key: Vec<usize>,
    /// What keeps `key` true: the baked tables themselves, held by the cache entry so that an address cannot be reused
    /// by other tables while the entry lives.
    pub keep: Vec<Arc<dyn Any + Send + Sync>>,
    /// Builds the plain data on a miss (the 3D tables are large: they are converted only then).
    pub build: Arc<dyn Fn() -> FilmColourData + Send + Sync>,
}

impl std::fmt::Debug for FilmTables {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FilmTables")
            .field("key", &self.key)
            .finish_non_exhaustive()
    }
}

/// What the prefix chains of the Film nodes need to make the planes of their raster mask rows.
#[derive(Debug, Clone, Copy)]
pub struct FilmRasters<'a> {
    /// The photo's extent: the planes' window sums are cut to it.
    pub frame: Area,
    /// What the planes are kept under on the device (a view's frames), or `None` to keep none (an export tile).
    pub key: Option<&'a PlaneKey>,
}

/// A Film node's work: its passes over the photo's extent and its tables.
#[derive(Debug, Clone)]
pub struct FilmWork {
    /// The passes of the node over the photo's extent.
    pub plan: Arc<FilmPlan>,
    /// The scalars of the chain (exposure, print shift, coupler amount, the output's matrix).
    pub scalars: FilmScalars,
    /// The tables.
    pub tables: FilmTables,
}

/// What makes a node's picture.
#[derive(Debug, Clone)]
pub enum NodeWork {
    /// A Film node.
    Film(Box<FilmWork>),
    /// A Face Refinement node: the retouch of the regions around the faces (`kernels::face`).
    Face(Arc<FaceNode>),
    /// A Blur node: the weighted planes, the pyramid, the type's kernel and the blend (`kernels::blur_stack`).
    Blur(Box<BlurWork>),
    /// An Object Removal node: the fill and the weights of its clusters (`kernels::removal`, `docs/37` section 7, OR-13).
    Removal(Arc<RemovalNode>),
}

/// Makes a cluster's static data on the device that needs it (the gather plane, the packed lists).
pub type ClusterBuild = Arc<dyn Fn(&GpuContext) -> Result<ClusterData, GpuError> + Send + Sync>;

/// What makes a cluster's static data on the device: the packed cells, distances, offsets, rim samples, tone weights and the two
/// position planes, made by the caller from the analysis and the render's geometry in `f64` ([`super::removal::gather_plane`],
/// [`super::removal::carry_plane`]) and kept per device under `key` (the identity of the analyses, their settings and the geometry,
/// as the raster planes are, `docs/37` section 4.5).
#[derive(Clone)]
pub struct ClusterPrep {
    /// The key the uploaded data is kept under; two preparations with the same key make the same data.
    pub key: Vec<usize>,
    /// Whatever the key's numbers point into (analyses), held while the data is kept so that an address is never reused under it.
    pub keep: Vec<Arc<dyn Any + Send + Sync>>,
    /// Makes the data (and uploads it).
    pub build: ClusterBuild,
    /// A thin piece on the diffusion path's base made from the node's input: the closure of [`DiffuseFn`] (`None` for a cluster with
    /// no such piece).
    pub diffuse: Option<Arc<DiffuseBox>>,
    /// How many analysis pixels a render pixel spans along a side (`Geometry::analysis_per_render`).
    pub per_render: f64,
}

/// The closure of a [`DiffuseFn`], shareable.
pub type DiffuseBox = dyn Fn(usize, &ym_color::removal::Picture) -> Option<Vec<f32>> + Send + Sync;

impl std::fmt::Debug for ClusterPrep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClusterPrep")
            .field("key", &self.key)
            .field("per_render", &self.per_render)
            .field("diffuse", &self.diffuse.is_some())
            .finish_non_exhaustive()
    }
}

/// A render's Fill contents for one cluster: one entry for each piece in the apply order, `3 * width * height` floats over
/// the window of the piece's content in the analysis, `None` for a piece without one.
#[derive(Clone)]
pub struct MovedContents(pub Arc<dyn Fn() -> Vec<Option<Vec<f32>>> + Send + Sync>);

impl std::fmt::Debug for MovedContents {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MovedContents")
    }
}

/// One cluster of an Object Removal node: the pieces whose outputs overlap, made whole once a render.
#[derive(Debug, Clone)]
pub struct ClusterSpec {
    /// Where the cluster has a weight, in absolute pixels of the photo's extent (its output).
    pub out: Area,
    /// What it reads of the node's input, in the same pixels (holds `out`).
    pub read: Area,
    /// Its static data.
    pub prep: ClusterPrep,
    /// The Fill contents of this render where nodes before the removal grade them, made by the caller when the cluster is
    /// made; `None` where the kept data's content is used (moved by [`RemovalNode::reexposure`], if at all).
    pub moved: Option<MovedContents>,
    /// The picture the cluster made in this render, once a tile has made it: a later tile of the same render copies it. A fresh slot
    /// for each render ([`KeptCluster::new`]).
    pub kept: Arc<KeptCluster>,
}

/// An Object Removal node over a photo's extent: its clusters.
#[derive(Debug, Clone)]
pub struct RemovalNode {
    /// The clusters, in the order the CPU made them.
    pub clusters: Vec<ClusterSpec>,
    /// A plan that ends at the node's key (Show mask): the weights alone are made, from no input, and `F` is 0.
    pub weights_only: bool,
    /// What brings a Fill's content to the render's Input exposure; `None` at 0 EV. It is a uniform of the passes, not part of a
    /// cluster's kept data, so a change of exposure uploads nothing again.
    pub reexposure: Option<Reexposure>,
}

impl RemovalNode {
    /// The clusters whose output meets `made`.
    fn meeting(&self, made: &Area) -> impl Iterator<Item = usize> + '_ {
        let made = *made;
        (0..self.clusters.len()).filter(move |&i| !self.clusters[i].out.intersect(&made).is_empty())
    }
}

/// A node whose picture is made over whole regions of its input: a Face Refinement node's regions, or an Object Removal node's
/// clusters (see [`RegionRef`]).
#[derive(Debug, Clone, Copy)]
pub enum RegionNode<'a> {
    /// A Face Refinement node.
    Face(&'a FaceNode),
    /// An Object Removal node.
    Removal(&'a RemovalNode),
}

impl RegionNode<'_> {
    /// The number of regions.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Face(f) => f.regions.len(),
            Self::Removal(r) => r.clusters.len(),
        }
    }

    /// Whether the node has no region.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The area of region `i` that the node's input is needed over, whole.
    #[must_use]
    pub fn area(&self, i: usize) -> Area {
        match self {
            Self::Face(f) => f.regions[i].area,
            Self::Removal(r) => r.clusters[i].read,
        }
    }

    /// The area region `i` has a picture over.
    #[must_use]
    pub fn out(&self, i: usize) -> Area {
        match self {
            Self::Face(f) => f.regions[i].area,
            Self::Removal(r) => r.clusters[i].out,
        }
    }

    /// Whether a tile of this render made region `i` already (or it needs no input: the weights of a Show mask view).
    fn kept(&self, i: usize) -> bool {
        match self {
            Self::Face(f) => f.regions[i].kept.get().is_some(),
            Self::Removal(r) => r.weights_only || r.clusters[i].kept.get().is_some(),
        }
    }

    /// The regions that meet `made` and that no earlier tile of this render made: the ones a render must hold whole.
    fn needed_in(&self, made: &Area) -> Vec<usize> {
        (0..self.len())
            .filter(|&i| !self.out(i).intersect(made).is_empty() && !self.kept(i))
            .collect()
    }

    /// The protection plane's raster row (a Face Refinement node's).
    fn protect(&self) -> Option<&RasterRow> {
        match self {
            Self::Face(f) => f.protect.as_ref(),
            Self::Removal(_) => None,
        }
    }

    /// The reach of the protection plane's edges around a region, in pixels of the extent.
    fn protect_halo(&self) -> usize {
        match self {
            Self::Face(f) => f.protect_halo,
            Self::Removal(_) => 0,
        }
    }
}

/// One region of a Face Refinement node's picture.
#[derive(Debug, Clone)]
pub struct FaceRegionSpec {
    /// The region, in absolute pixels of the photo's extent.
    pub area: Area,
    /// What the CPU's plan says the faces do there.
    pub plan: Arc<FacePlan>,
    /// How the blemish gain meets the picture's tone there.
    pub tone: Arc<ToneSource>,
    /// The picture the region made in this render, once a tile has made it: a later tile of the same render copies it. A fresh
    /// slot for each render ([`KeptRegion::new`]); a slot is never shared by two renders, whose inputs may differ.
    pub kept: Arc<KeptRegion>,
}

/// A Face Refinement node over a photo's extent: its regions, and the raster row of its protection plane.
#[derive(Debug, Clone)]
pub struct FaceNode {
    /// The regions, in reading order. They do not overlap.
    pub regions: Vec<FaceRegionSpec>,
    /// The protection plane's raster row (a Brush row's strokes with its Grow, Feather and Refine), when something is painted.
    pub protect: Option<RasterRow>,
    /// The reach of the protection plane's edges around a region, in pixels of the extent.
    pub protect_halo: usize,
}

impl FaceNode {
    /// The regions of the node that meet `made` (the area its picture is demanded over).
    fn meeting(&self, made: &Area) -> impl Iterator<Item = usize> + '_ {
        let made = *made;
        (0..self.regions.len()).filter(move |&i| !self.regions[i].area.intersect(&made).is_empty())
    }
}

/// One Film or Face Refinement node of a plan, ready to run on the device.
#[derive(Debug, Clone)]
pub struct FilmNodeSpec {
    /// The node.
    pub node: u32,
    /// The colour chain stopped at the node's input, with no look and the node bypassed.
    pub prefix: Arc<ColorChain>,
    /// What makes the picture.
    pub work: NodeWork,
    /// The Film nodes whose pictures the node reads: its ancestors in the plan's graph (`ColorChain::film_reads`).
    /// `None`: every earlier node of the stack (a line).
    pub reads: Option<Vec<u32>>,
}

impl FilmNodeSpec {
    /// The pixels the node reads beyond the pixels it makes: the sum of a Film node's three halos, a Blur node's reach
    /// (`ym_color::blur::reach_px`); 0 for a Face Refinement node, which reads whole regions (`FilmStack::widen` grows what a
    /// render asks for to hold them).
    #[must_use]
    pub fn halo(&self) -> usize {
        match &self.work {
            NodeWork::Film(film) => halos(&film.plan).iter().sum(),
            NodeWork::Face(_) | NodeWork::Removal(_) => 0,
            NodeWork::Blur(blur) => blur.reach,
        }
    }

    /// The scheduler's kind of the step: a Blur node's, or the Film node's (Face Refinement nodes too).
    fn step_kind(&self) -> StepKind {
        match self.work {
            NodeWork::Blur(_) => StepKind::Blur,
            NodeWork::Removal(_) => StepKind::Removal,
            NodeWork::Film(_) | NodeWork::Face(_) => StepKind::Film,
        }
    }
}

/// The Film nodes of a plan over a photo's extent: what a render needs to make their pictures on the device.
#[derive(Debug, Clone)]
pub struct FilmStack {
    frame: Area,
    steps: Vec<FilmNodeSpec>,
    fast: bool,
}

/// A region of a node that makes its picture over whole regions, as the region pass sees it ([`FilmStack::regions_to_make`]).
///
/// **Generic by design.** The region pass (module notes of [`FilmStack::encode_node_input`]) is written for "a node with a region
/// footprint": a node whose picture over a region needs its input over that whole region at once. Face Refinement is the first
/// such node (`NodeWork::Face`); Object Removal (`docs/37`, OR-13) is the next and plugs in as one more `NodeWork` variant that
/// answers [`FilmStack::region_node`] with its regions, with no change to the pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegionRef {
    /// The index of the node in [`FilmStack::steps`].
    pub node: usize,
    /// The index of the region in the node.
    pub region: usize,
    /// The region, in absolute pixels of the photo's extent.
    pub area: Area,
}

/// What a node's input over one piece of a region came to: its LogC4 / AWG4 picture over the piece, and the piece's protection
/// planes when the node has a protection row.
#[derive(Debug)]
pub struct NodeInput {
    /// The node's input over the piece.
    pub input: GpuImage,
    /// The protection plane over the piece.
    pub protect: Option<RasterPlanes>,
}

/// The input of a region node over a whole region, filled by bands: one resident picture (and its protection planes), 12 to 16
/// bytes a pixel of the region, which [`FilmStack::finish_region`] hands to the node's kernel once.
#[derive(Debug)]
pub struct RegionAssembly {
    area: Area,
    input: GpuImage,
    protect: Option<RasterPlanes>,
    rows_done: usize,
}

impl RegionAssembly {
    /// The rows of the region that have been copied in.
    #[must_use]
    pub fn rows_done(&self) -> usize {
        self.rows_done
    }

    /// Bytes this assembly holds on the device.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.input.buf.class_size() + self.protect.as_ref().map_or(0, RasterPlanes::byte_len)
    }
}

impl FilmStack {
    /// The Film nodes `steps` (in the plan's order) of a photo whose extent is `frame` (absolute pixels).
    #[must_use]
    pub fn new(frame: Area, steps: Vec<FilmNodeSpec>) -> Self {
        Self {
            frame,
            steps,
            fast: false,
        }
    }

    /// The same nodes for a **view**: the prefix chains, the Film passes and the colour pass run the plain f32 arithmetic of
    /// before F-08d (`PreparedChain::fast`, `FilmDevice::fast`). The default is the compensated arithmetic of the export.
    #[must_use]
    pub fn fast(mut self, fast: bool) -> Self {
        self.fast = fast;
        self
    }

    /// Whether the nodes run the plain f32 arithmetic of a view.
    #[must_use]
    pub fn is_fast(&self) -> bool {
        self.fast
    }

    /// The nodes.
    #[must_use]
    pub fn steps(&self) -> &[FilmNodeSpec] {
        &self.steps
    }

    /// The photo's extent.
    #[must_use]
    pub fn frame(&self) -> Area {
        self.frame
    }

    /// The reach of a node's picture (its halo), or `None` for a node this stack does not hold.
    #[must_use]
    pub fn reach_of(&self, node: u32) -> Option<usize> {
        self.steps
            .iter()
            .find(|s| s.node == node)
            .map(FilmNodeSpec::halo)
    }

    /// The scheduler's schedule of `chain` with this stack's nodes as its Film steps (`ym_color::schedule`): the areas of
    /// every spatial step come from it, for the CPU and the device alike.
    #[must_use]
    pub fn schedule_of(
        chain: &ColorChain,
        grid: &SamplerGrid,
        films: Option<&FilmStack>,
    ) -> Schedule {
        chain.schedule(1.0 / grid.photo_frame().pixel, &|id| {
            films.and_then(|f| f.reach_of(id))
        })
    }

    /// The schedule of the Film nodes alone (no mask planes): their made and read areas.
    #[must_use]
    pub fn schedule(&self) -> Schedule {
        let schedule = Schedule::new(self.steps.iter().map(|s| s.step_kind().declared(s.halo())));
        if self.steps.iter().all(|s| s.reads.is_none()) {
            return schedule;
        }
        // Each node reads the pictures of its ancestors only (parallel branches do not read each other's).
        let deps = self
            .steps
            .iter()
            .enumerate()
            .map(|(i, s)| match &s.reads {
                Some(ids) => (0..i)
                    .filter(|&j| ids.contains(&self.steps[j].node))
                    .collect(),
                None => (0..i).collect(),
            })
            .collect();
        schedule.with_picture_deps(deps)
    }

    /// The area a render must ask for to get `need` of the pictures: `need` grown to hold, whole, every face region that the
    /// picture of a Face Refinement node is demanded over, and the reach of the protection plane around it (`docs/27` S-13;
    /// `ym-core`'s `FilmRender::widen` is the same rule on the CPU). The demand of a node is the area the nodes after it read of
    /// its picture, `need` for the last and `need` grown by a Film node's halo for one before it; a region that joins the area
    /// makes a wider demand upstream, so the growth goes on to a fixed point (at most one round per region); the protection
    /// plane's reach is added at the end and widens no demand. `need` itself when the stack has no Face Refinement node.
    #[must_use]
    pub fn widen(&self, need: Area) -> Area {
        if need.is_empty() || !(0..self.steps.len()).any(|i| self.region_node(i).is_some()) {
            return need;
        }
        let schedule = self.schedule();
        let mut core = need;
        let mut joined: Vec<(usize, usize)> = Vec::new();
        loop {
            let made = schedule.infer(core, &self.frame).made;
            let mut grew = false;
            for (i, made_i) in made.iter().enumerate().take(self.steps.len()) {
                let Some(node) = self.region_node(i) else {
                    continue;
                };
                for ri in node.needed_in(made_i) {
                    if joined.contains(&(i, ri)) {
                        continue;
                    }
                    joined.push((i, ri));
                    let next = union_area(core, node.area(ri));
                    grew |= next != core;
                    core = next;
                }
            }
            if !grew {
                break;
            }
        }
        joined
            .iter()
            .fold(core, |out, &(i, ri)| match self.region_node(i) {
                Some(node) => {
                    union_area(out, node.area(ri).grown(node.protect_halo(), &self.frame))
                }
                None => out,
            })
    }

    /// The area the first node reads for `need`: `need` widened (see [`FilmStack::widen`]) and grown by every halo, cut to
    /// the photo's extent.
    #[must_use]
    pub fn read_area(&self, need: Area) -> Area {
        self.schedule().infer(self.widen(need), &self.frame).source
    }

    /// The area of the sampled picture a tile `need` of the photo needs: [`FilmStack::read_area`] for a stack, or the
    /// schedule's own source for a chain with none.
    #[must_use]
    pub fn grown_for(
        schedule: &Schedule,
        films: Option<&FilmStack>,
        frame: &Area,
        need: Area,
    ) -> Area {
        schedule
            .infer(films.map_or(need, |f| f.widen(need)), frame)
            .source
    }

    /// The Face Refinement node (or any region node, see [`RegionRef`]) at `index`.
    #[must_use]
    pub fn region_node(&self, index: usize) -> Option<RegionNode<'_>> {
        match &self.steps.get(index)?.work {
            NodeWork::Face(face) => Some(RegionNode::Face(face)),
            NodeWork::Removal(removal) => Some(RegionNode::Removal(removal)),
            NodeWork::Film(_) | NodeWork::Blur(_) => None,
        }
    }

    /// The stack of the nodes before `node` (what feeds `node`'s input).
    fn before(&self, node: usize) -> FilmStack {
        FilmStack {
            frame: self.frame,
            steps: self.steps[..node].to_vec(),
            fast: self.fast,
        }
    }

    /// The reach of a region node's protection plane that its input is read over: 0 without a protection row.
    fn protect_reach(node: RegionNode<'_>) -> usize {
        if node.protect().is_some() {
            node.protect_halo()
        } else {
            0
        }
    }

    /// Whether the stack has a region no render has made yet (a render with none makes nothing in a region pass).
    #[must_use]
    pub fn has_regions(&self) -> bool {
        (0..self.steps.len()).any(|i| self.region_node(i).is_some_and(|f| !f.is_empty()))
    }

    /// The regions a tile `need` of the photo meets that no pass of this render has made, in the order they must be made:
    /// a region after the regions of the earlier nodes that its own input reads (the picture of a Face Refinement node feeds the
    /// input of the next). A region another pass made is kept (`FaceRegionSpec::kept`) and copied by the tiles that meet it, so
    /// these are the regions a render must make whole before it plans the tile: with them made, [`FilmStack::widen`] has
    /// nothing left to grow for, and no tile is widened to hold a region (`docs/27` S-13).
    #[must_use]
    pub fn regions_to_make(&self, need: Area) -> Vec<RegionRef> {
        let mut out = Vec::new();
        if need.is_empty() {
            return out;
        }
        let made = self.schedule().infer(need, &self.frame).made;
        for (i, made_i) in made.iter().enumerate().take(self.steps.len()) {
            if let Some(node) = self.region_node(i) {
                for ri in node.needed_in(made_i) {
                    self.push_region(i, ri, &mut out);
                }
            }
        }
        out
    }

    fn push_region(&self, node: usize, region: usize, out: &mut Vec<RegionRef>) {
        if out.iter().any(|r| r.node == node && r.region == region) {
            return;
        }
        let Some(face) = self.region_node(node) else {
            return;
        };
        let area = face.area(region);
        if node > 0 {
            let before = self.before(node);
            let demand = area.grown(Self::protect_reach(face), &self.frame);
            let made = before.schedule().infer(demand, &self.frame).made;
            for (j, made_j) in made.iter().enumerate().take(node) {
                if let Some(earlier) = self.region_node(j) {
                    for rj in earlier.needed_in(made_j) {
                        self.push_region(j, rj, out);
                    }
                }
            }
        }
        out.push(RegionRef { node, region, area });
    }

    /// The area of the sampled picture that [`FilmStack::encode_node_input`] needs to make `node`'s input over `piece`: what the
    /// node's prefix chain and the nodes before it read for `piece` (and for its protection row's reach), cut to the extent.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] for a node that is not a region node.
    pub fn region_window(
        &self,
        grid: &SamplerGrid,
        node: usize,
        piece: Area,
    ) -> Result<Area, GpuError> {
        let (Some(step), Some(face)) = (self.steps.get(node), self.region_node(node)) else {
            return Err(GpuError::InvalidInput(format!(
                "film: node {node} of the stack makes no regions"
            )));
        };
        let before = self.before(node);
        let demand = piece.grown(Self::protect_reach(face), &self.frame);
        let chain = FilmStack::schedule_of(&step.prefix, grid, Some(&before))
            .infer(demand, &self.frame)
            .source;
        let films = before.schedule().infer(demand, &self.frame).source;
        Ok(union_area(chain, films))
    }

    /// Bytes of the device that the regions of this stack keep for the whole render (the pictures of [`KeptRegion`], 12 bytes a
    /// pixel of each region), and the most that making one region holds at once on top of that (its input, the working image,
    /// the layer scratch and the picture: 64 bytes a pixel of the largest region, a generous bound). What a render reserves
    /// beside the tile's own working set.
    #[must_use]
    pub fn region_bytes(&self) -> (u64, u64) {
        let (mut kept, mut largest) = (0u64, 0u64);
        for i in 0..self.steps.len() {
            if let Some(node) = self.region_node(i) {
                for ri in 0..node.len() {
                    let (read, out) = (node.area(ri), node.out(ri));
                    let px = (read.w as u64) * (read.h as u64);
                    // A Face region keeps 12 bytes a pixel, a removal cluster its four planes (16) over its output.
                    kept += match node {
                        RegionNode::Face(_) => 12 * px,
                        RegionNode::Removal(_) => 16 * (out.w as u64) * (out.h as u64),
                    };
                    largest = largest.max(px);
                }
            }
        }
        (kept, 64 * largest)
    }

    /// The first part of a **region pass** (the rule of `docs/27` S-13 and `docs/01`, *Regions*): a region node's input over one
    /// band `piece` of a region, from `wide`, the sampled picture over [`FilmStack::region_window`] of the band. The
    /// nodes before it run over the band as they would over a tile (the schedule's own areas, so that the bits are the tile's),
    /// then its prefix chain makes the LogC4 input and, with a protection row, the plane over the band.
    /// [`FilmStack::copy_region_piece`] puts the band in the region's resident picture, and [`FilmStack::finish_region`] makes
    /// the node's picture of the region once, from that picture; no tile is widened to hold the region.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] for a node that is not a region node, a sampled picture that does not cover the window, or a
    /// protection row without the photo frame and the six-plane picture; the pool's and the passes' errors.
    #[allow(clippy::too_many_arguments)] // the render's own pieces: passes, sampled picture, areas, photo frame, rasters
    pub fn encode_node_input(
        &self,
        ctx: &GpuContext,
        passes: &mut PassList<'_>,
        node: usize,
        wide: &GpuImage,
        wide_area: Area,
        piece: Area,
        photo: Option<PhotoFrame>,
        rasters: Option<FilmRasters<'_>>,
    ) -> Result<NodeInput, GpuError> {
        let (Some(step), Some(face)) = (self.steps.get(node), self.region_node(node)) else {
            return Err(GpuError::InvalidInput(format!(
                "film: node {node} of the stack makes no regions"
            )));
        };
        let before = self.before(node);
        let demand = piece.grown(Self::protect_reach(face), &self.frame);
        let pictures = if node == 0 {
            Arc::new(FilmPictures::empty())
        } else {
            before.encode(ctx, passes, wide, wide_area, demand, photo, rasters)?
        };
        let prefix = self.chain_over(
            ctx,
            passes,
            &step.prefix,
            piece,
            &pictures.images,
            (wide, wide_area),
            (photo, rasters),
        )?;
        let input = GpuImage::alloc(
            ctx,
            "face region piece",
            piece.w,
            piece.h,
            wide.planes.min(4),
            Placement::whole(piece.w, piece.h),
        )?;
        prefix.encode_stage(
            passes,
            wide,
            window_in(wide_area, piece),
            Stop::C10,
            &input,
            (0, 0),
        )?;
        let protect = match (face.protect(), photo.filter(|_| wide.planes == 6), rasters) {
            (Some(row), Some(frame), Some(r)) => Some(protect_planes(
                passes, &prefix, step, row, wide, wide_area, piece, frame, r,
            )?),
            (Some(_), ..) => {
                return Err(GpuError::InvalidInput(
                    "film: a protection plane needs the photo frame, the six-plane picture and the raster frame"
                        .to_owned(),
                ));
            }
            (None, ..) => None,
        };
        Ok(NodeInput { input, protect })
    }

    /// The empty assembly of a region's input, `planes` planes of the region's size (what [`FilmStack::encode_node_input`]'s
    /// pieces have), and the protection planes when the node has a row.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] for a node or region that does not exist; the pool's errors.
    pub fn begin_region(
        &self,
        ctx: &GpuContext,
        region: &RegionRef,
        planes: usize,
        protect_planes: Option<usize>,
    ) -> Result<RegionAssembly, GpuError> {
        let area = region.area;
        let input = GpuImage::alloc(
            ctx,
            "face region input",
            area.w,
            area.h,
            planes,
            Placement::whole(area.w, area.h),
        )?;
        let protect = protect_planes
            .map(|n| RasterPlanes::blank(ctx, area.w, area.h, n))
            .transpose()?;
        Ok(RegionAssembly {
            area,
            input,
            protect,
            rows_done: 0,
        })
    }

    /// Records the copy of a band of a region's input into the assembly. Bands come in order, from the region's first row,
    /// each as wide as the region.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] for a band that is not the next rows of the region, or pieces that do not match the assembly.
    pub fn copy_region_piece(
        &self,
        passes: &mut PassList<'_>,
        assembly: &RegionAssembly,
        piece: Area,
        from: NodeInput,
    ) -> Result<(), GpuError> {
        let a = assembly.area;
        if piece.x != a.x
            || piece.w != a.w
            || piece.y != a.y + assembly.rows_done as i64
            || piece.y1() > a.y1()
            || from.input.planes != assembly.input.planes
            || from.input.stride != assembly.input.stride
            || from.protect.is_some() != assembly.protect.is_some()
        {
            return Err(GpuError::InvalidInput(format!(
                "film: the band {piece:?} is not the next rows of the region {a:?}"
            )));
        }
        let (dst, src) = (&assembly.input, &from.input);
        let at = piece.y - a.y;
        let len = (piece.h * dst.stride * 4) as u64;
        for c in 0..dst.planes {
            let to = ((c * dst.plane_len() + at as usize * dst.stride) * 4) as u64;
            let fr = (c * src.plane_len() * 4) as u64;
            passes
                .encoder()
                .copy_buffer_to_buffer(&src.buf, fr, &dst.buf, to, len);
        }
        if let (Some(whole), Some(band)) = (&assembly.protect, &from.protect) {
            whole.copy_rows_in(passes, band, at as usize)?;
        }
        let _ = passes.keep(from.input.buf);
        Ok(())
    }

    /// Notes that the band `piece` has been copied (after its list has been submitted).
    pub fn region_piece_done(assembly: &mut RegionAssembly, piece: Area) {
        assembly.rows_done = (piece.y1() - assembly.area.y) as usize;
    }

    /// Makes the node's picture of the assembled region, once, and keeps it for the tiles (`FaceRegionSpec::kept`): the tiles of
    /// the render copy it and read nothing of the region.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] for a region that is not whole yet or not a region of the stack; the kernel's errors
    /// ([`GpuError::BufferTooLarge`] when the region's layer scratch passes the device's binding).
    pub fn finish_region(
        &self,
        ctx: &GpuContext,
        passes: &mut PassList<'_>,
        region: &RegionRef,
        assembly: &RegionAssembly,
    ) -> Result<(), GpuError> {
        let Some(face) = self.region_node(region.node) else {
            return Err(GpuError::InvalidInput(format!(
                "film: node {} of the stack makes no regions",
                region.node
            )));
        };
        if assembly.rows_done != assembly.area.h {
            return Err(GpuError::InvalidInput(format!(
                "film: {} of the {} rows of the region are made",
                assembly.rows_done, assembly.area.h
            )));
        }
        match face {
            RegionNode::Face(face) => {
                let spec = &face.regions[region.region];
                let protect = match &assembly.protect {
                    Some(planes) => Protect::Raster {
                        planes,
                        plane: 0,
                        origin: (0, 0),
                    },
                    None => Protect::None,
                };
                make_region(
                    ctx,
                    passes,
                    &FaceRegion {
                        plan: &spec.plan,
                        tone: &spec.tone,
                        protect,
                    },
                    &assembly.input,
                    (0, 0),
                    Some(&spec.kept),
                )?;
            }
            RegionNode::Removal(removal) => {
                let spec = &removal.clusters[region.region];
                make_removal_cluster(
                    ctx,
                    passes,
                    spec,
                    Some(&assembly.input),
                    spec.read,
                    removal.weights_only,
                    removal.reexposure,
                )?;
            }
        }
        Ok(())
    }

    /// The pictures of the nodes over `need` (cut to the photo's extent), as passes of `passes`. `wide` is the sampled
    /// picture the first node reads (three, four or six planes; six when the chain's mask shapes need the pixels'
    /// places), `wide_area` the absolute pixels it covers (it must hold [`FilmStack::read_area`] of `need`), and `photo`
    /// the render's photo frame when `wide` has the position planes.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] when `wide` does not cover what the first node reads, when a node's prefix chain has a
    /// raster mask row and `rasters` or `photo` is missing, or for a plan the kernels refuse; the pool's and the
    /// passes' errors.
    ///
    /// The raster rows before a node make their planes over the area the node reads (`read[i]`), from `wide`, which is
    /// grown by the masks' receptive field as well (`rasters.frame` is the photo's extent). A pixel's plane does not
    /// depend on the window it is made in, so these equal the CPU's planes over the widest window.
    #[allow(clippy::too_many_arguments)] // the render's own pieces: areas, picture, photo frame, rasters
    pub fn encode(
        &self,
        ctx: &GpuContext,
        passes: &mut PassList<'_>,
        wide: &GpuImage,
        wide_area: Area,
        need: Area,
        photo: Option<PhotoFrame>,
        rasters: Option<FilmRasters<'_>>,
    ) -> Result<Arc<FilmPictures>, GpuError> {
        let n = self.steps.len();
        let areas = self.schedule().infer(self.widen(need), &self.frame);
        let (made, read) = (areas.made, areas.read);
        let want = areas.source;
        if want.is_empty() {
            return Ok(Arc::new(FilmPictures::empty()));
        }
        if !wide_area.contains(&want) {
            return Err(GpuError::InvalidInput(format!(
                "film: the sampled picture {wide_area:?} does not cover the {want:?} the Film nodes read"
            )));
        }
        crate::perf::note_film(n, want.w, want.h);
        let mut done: Vec<(u32, Arc<FilmImage>)> = Vec::with_capacity(n);
        for (i, step) in self.steps.iter().enumerate() {
            let a = read[i];
            let prefix_span = crate::perf::span(crate::perf::Stage::FilmPrefix);
            let prefix = self.chain_over(
                ctx,
                passes,
                &step.prefix,
                a,
                &done,
                (wide, wide_area),
                (photo, rasters),
            )?;
            // The node's input: LogC4 / AWG4 over the area it reads, in the planes the stage writes (a fourth one is the
            // letterbox mask; the Film kernels read the first three by the image's plane length).
            let input = GpuImage::alloc(
                ctx,
                "film input",
                a.w,
                a.h,
                wide.planes.min(4),
                Placement::whole(a.w, a.h),
            )?;
            let window = Rect::new(
                (a.x - wide_area.x) as usize,
                (a.y - wide_area.y) as usize,
                a.w,
                a.h,
            );
            prefix.encode_stage(passes, wide, window, Stop::C10, &input, (0, 0))?;
            drop(prefix_span);
            let input = FilmImage {
                img: input,
                rect: frect(a),
                shadow: None,
                weight: None,
            };
            let out = match &step.work {
                NodeWork::Film(film) => {
                    let dev = {
                        let _span = crate::perf::span(crate::perf::Stage::FilmTables);
                        device_tables(ctx, &film.tables)?
                            .with_scalars(film.scalars.clone())
                            .fast(self.fast)
                    };
                    let _span = crate::perf::span(crate::perf::Stage::FilmPasses);
                    encode_film_tile(ctx, passes, &dev, &film.plan, &input, frect(made[i]))?
                }
                NodeWork::Face(face) => {
                    let _span = crate::perf::span(crate::perf::Stage::FilmPasses);
                    let protect = match (&face.protect, photo.filter(|_| wide.planes == 6), rasters)
                    {
                        (Some(row), Some(frame), Some(r)) => Some(protect_planes(
                            passes, &prefix, step, row, wide, wide_area, a, frame, r,
                        )?),
                        (Some(_), ..) => {
                            return Err(GpuError::InvalidInput(
                                "film: a protection plane needs the photo frame, the six-plane picture and the raster frame"
                                    .to_owned(),
                            ));
                        }
                        (None, ..) => None,
                    };
                    encode_face_node(ctx, passes, face, &input, made[i], protect.as_ref())?
                }
                NodeWork::Removal(removal) => {
                    let _span = crate::perf::span(crate::perf::Stage::FilmPasses);
                    encode_removal_node(ctx, passes, removal, &input, made[i])?
                }
                NodeWork::Blur(blur) => {
                    let _span = crate::perf::span(crate::perf::Stage::FilmPasses);
                    // The type's refusal comes before any pass is recorded.
                    if blur.kernel.is_none() {
                        return Err(GpuError::InvalidInput(format!(
                            "a {} Blur node is not on the device yet",
                            type_name(&blur.params)
                        )));
                    }
                    // The node's mask `m` over the area it reads, by the plan compiled to the node's `m` (the Show mask view's
                    // chain, its mask in every plane at C10).
                    let mask_chain = self.chain_over(
                        ctx,
                        passes,
                        &blur.mask,
                        a,
                        &done,
                        (wide, wide_area),
                        (photo, rasters),
                    )?;
                    let mask = GpuImage::alloc(
                        ctx,
                        "blur mask",
                        a.w,
                        a.h,
                        wide.planes.min(4),
                        Placement::whole(a.w, a.h),
                    )?;
                    mask_chain.encode_stage(
                        passes,
                        wide,
                        window_in(wide_area, a),
                        Stop::C10,
                        &mask,
                        (0, 0),
                    )?;
                    let pic = encode_blur_picture(
                        ctx,
                        passes,
                        blur,
                        (&input.img, &mask),
                        (a, made[i], self.frame),
                    )?;
                    let _ = passes.keep(mask.buf);
                    pic
                }
            };
            let FilmImage { img, .. } = input;
            let _ = passes.keep(img.buf);
            done.push((step.node, Arc::new(out)));
        }
        Ok(Arc::new(FilmPictures { images: done }))
    }
}

impl FilmStack {
    /// The prepared chain `chain` over the area `a` the node reads: its Film pictures (the earlier nodes' `done`), the photo
    /// frame of the six-plane picture, and the planes of its raster mask rows over `a`. The node's prefix chain and a Blur
    /// node's mask chain are made the same way.
    #[allow(clippy::too_many_arguments)] // the render's own pieces: passes, chain, areas, pictures, photo frame, rasters
    fn chain_over(
        &self,
        ctx: &GpuContext,
        passes: &mut PassList<'_>,
        chain: &Arc<ColorChain>,
        a: Area,
        done: &[(u32, Arc<FilmImage>)],
        (wide, wide_area): (&GpuImage, Area),
        (photo, rasters): (Option<PhotoFrame>, Option<FilmRasters<'_>>),
    ) -> Result<PreparedChain, GpuError> {
        let mut prepared = PreparedChain::new(ctx, chain)?.fast(self.fast);
        if let (6, Some(frame)) = (wide.planes, photo) {
            prepared = prepared.with_photo_frame(frame);
        }
        if !prepared.live_films().is_empty() {
            prepared = prepared.with_film(
                Arc::new(FilmPictures {
                    images: done.to_vec(),
                }),
                (a.x, a.y),
            );
        }
        // The raster rows before the node: planes over the area the node reads.
        let planes = if chain.uses_planes() {
            let (Some(r), Some(frame)) = (rasters, photo.filter(|_| wide.planes == 6)) else {
                return Err(GpuError::InvalidInput(
                    "film: a raster mask row before a Film node needs the photo frame and the six-plane picture"
                        .to_owned(),
                ));
            };
            Some(encode_raster_planes_over(
                passes,
                &prepared,
                chain,
                wide,
                &RasterJob {
                    frame: r.frame,
                    grown: wide_area,
                    window: a,
                    extent: a,
                    photo: frame,
                },
                r.key,
            )?)
        } else {
            None
        };
        if let Some(p) = planes {
            prepared = prepared.with_rasters(p);
        }
        Ok(prepared)
    }
}

/// The raster planes of a Face Refinement node's protection row over the area the node reads, by the same passes as the
/// raster rows of a chain: the row alone in a chain of the node's prefix (`docs/27` S-13).
#[allow(clippy::too_many_arguments)] // the render's own pieces: passes, chains, pictures, areas
fn protect_planes(
    passes: &mut PassList<'_>,
    prefix: &PreparedChain,
    step: &FilmNodeSpec,
    row: &RasterRow,
    wide: &GpuImage,
    wide_area: Area,
    read: Area,
    photo: PhotoFrame,
    rasters: FilmRasters<'_>,
) -> Result<RasterPlanes, GpuError> {
    let mut params = step.prefix.params().clone();
    params.rasters = RasterSet {
        rows: vec![row.clone()],
    };
    let chain = ColorChain::new(&params)
        .map_err(|e| GpuError::InvalidInput(format!("film: the protection row's chain: {e}")))?;
    encode_raster_planes_over(
        passes,
        prefix,
        &chain,
        wide,
        &RasterJob {
            frame: rasters.frame,
            grown: wide_area,
            window: read,
            extent: read,
            photo,
        },
        None,
    )
}

/// The picture of a Face Refinement node over `made`: zeros, and the retouch of every region of the node that `made` meets
/// (`kernels::face`), from the node's input `input` (the prefix chain's LogC4 over the area the node reads). A region that does
/// not lie in what the node read is left out: only the margin of the area meets it, and no pixel reads its picture.
fn encode_face_node(
    ctx: &GpuContext,
    passes: &mut PassList<'_>,
    face: &FaceNode,
    input: &FilmImage,
    made: Area,
    protect: Option<&RasterPlanes>,
) -> Result<FilmImage, GpuError> {
    let read = Area {
        x: i64::from(input.rect.x0),
        y: i64::from(input.rect.y0),
        w: input.rect.width() as usize,
        h: input.rect.height() as usize,
    };
    let out = FilmImage::alloc(ctx, "face picture", frect(made))?;
    passes.encoder().clear_buffer(&out.img.buf, 0, None);
    for ri in face.meeting(&made) {
        let region = &face.regions[ri];
        let r = region.area;
        // A region another tile of this render made is copied; else it is made here and kept for the tiles after.
        let picture = match region.kept.get() {
            Some(picture) => picture,
            None => {
                if !read.contains(&r) {
                    tracing::debug!(
                        ?r,
                        ?read,
                        "a face region outside what the node read is not made"
                    );
                    continue;
                }
                let protect = match protect {
                    Some(planes) => Protect::Raster {
                        planes,
                        plane: 0,
                        origin: ((r.x - read.x) as i32, (r.y - read.y) as i32),
                    },
                    None => Protect::None,
                };
                make_region(
                    ctx,
                    passes,
                    &FaceRegion {
                        plan: &region.plan,
                        tone: &region.tone,
                        protect,
                    },
                    &input.img,
                    ((r.x - read.x) as usize, (r.y - read.y) as usize),
                    Some(&region.kept),
                )?
            }
        };
        place_region(
            ctx,
            passes,
            &picture,
            &out.img,
            (r.x - made.x, r.y - made.y),
        )?;
    }
    Ok(out)
}

/// The cluster's static data on `ctx`'s device, uploaded on a miss.
fn cluster_data(ctx: &GpuContext, prep: &ClusterPrep) -> Result<Arc<ClusterData>, GpuError> {
    let id = Arc::as_ptr(ctx.counters_shared());
    let hit = CLUSTERS.with(|cell| {
        let mut devices = cell.borrow_mut();
        devices.retain(|(owner, _)| owner.strong_count() > 0);
        let list = devices.iter_mut().find(|(owner, _)| owner.as_ptr() == id)?;
        let at = list.1.iter().position(|e| e.key == prep.key)?;
        let entry = list.1.remove(at);
        let data = Arc::clone(&entry.data);
        list.1.push(entry);
        Some(data)
    });
    if let Some(data) = hit {
        return Ok(data);
    }
    let data = Arc::new((prep.build)(ctx)?);
    CLUSTERS.with(|cell| {
        let mut devices = cell.borrow_mut();
        let at = match devices.iter().position(|(owner, _)| owner.as_ptr() == id) {
            Some(at) => at,
            None => {
                devices.push((Arc::downgrade(ctx.counters_shared()), Vec::new()));
                devices.len() - 1
            }
        };
        let list = &mut devices[at].1;
        list.push(ClusterEntry {
            key: prep.key.clone(),
            _keep: prep.keep.clone(),
            data: Arc::clone(&data),
        });
        // Oldest first out, until the rest fit (the newest is always kept).
        while list.len() > 1 && list.iter().map(|e| e.data.bytes()).sum::<u64>() > CLUSTER_BYTES {
            list.remove(0);
        }
    });
    Ok(data)
}

/// The clusters' static data kept per device, in bytes (oldest dropped first).
const CLUSTER_BYTES: u64 = 192 << 20;

struct ClusterEntry {
    key: Vec<usize>,
    _keep: Vec<Arc<dyn Any + Send + Sync>>,
    data: Arc<ClusterData>,
}

thread_local! {
    /// The clusters' data of the devices whose thread this is, the most recently used last.
    static CLUSTERS: RefCell<Vec<(Weak<Counters>, Vec<ClusterEntry>)>> = const { RefCell::new(Vec::new()) };
}

/// Makes one cluster's picture from `input` (planar, whose first pixel is `input_area`'s first), or from nothing for the weights alone,
/// and keeps it for the tiles after.
fn make_removal_cluster(
    ctx: &GpuContext,
    passes: &mut PassList<'_>,
    spec: &ClusterSpec,
    input: Option<&GpuImage>,
    input_area: Area,
    weights_only: bool,
    reexposure: Option<Reexposure>,
) -> Result<Arc<super::removal::ClusterPicture>, GpuError> {
    let data = cluster_data(ctx, &spec.prep)?;
    let read = (
        (spec.read.x - input_area.x) as usize,
        (spec.read.y - input_area.y) as usize,
        spec.read.w,
        spec.read.h,
    );
    let contents = spec.moved.as_ref().map_or_else(Vec::new, |m| (m.0)());
    let io = ClusterIo {
        src: input.filter(|_| !weights_only),
        read,
        out_origin: (
            (spec.out.x - spec.read.x) as i32,
            (spec.out.y - spec.read.y) as i32,
        ),
        per_render: spec.prep.per_render,
        weights_only,
        reexposure,
        contents: &contents,
    };
    let diffuse: Option<&DiffuseFn<'_>> = spec.prep.diffuse.as_deref().map(|d| d as &DiffuseFn<'_>);
    make_cluster(passes, &data, &io, diffuse, Some(&spec.kept))
}

/// The picture of an Object Removal node over `made`: the fill `F` (three planes) and the weight `W` (a plane of its own), zero where the
/// node has none, and the clusters of the node that `made` meets (`kernels::removal`), from the node's input `input` (the prefix
/// chain's LogC4 over the area the node reads). A cluster another tile of this render made is copied; one that is not in what the node
/// read is left out (only the margin of the area meets it, and no pixel reads its picture).
fn encode_removal_node(
    ctx: &GpuContext,
    passes: &mut PassList<'_>,
    node: &RemovalNode,
    input: &FilmImage,
    made: Area,
) -> Result<FilmImage, GpuError> {
    let read = Area {
        x: i64::from(input.rect.x0),
        y: i64::from(input.rect.y0),
        w: input.rect.width() as usize,
        h: input.rect.height() as usize,
    };
    let mut out = FilmImage::alloc(ctx, "removal picture", frect(made))?;
    let weight = GpuImage::alloc(
        ctx,
        "removal weight",
        made.w,
        made.h,
        1,
        Placement::whole(made.w, made.h),
    )?;
    passes.encoder().clear_buffer(&out.img.buf, 0, None);
    passes.encoder().clear_buffer(&weight.buf, 0, None);
    for ci in node.meeting(&made) {
        let spec = &node.clusters[ci];
        let picture = match spec.kept.get() {
            Some(picture) => picture,
            None => {
                if !node.weights_only && !read.contains(&spec.read) {
                    tracing::debug!(?spec.read, ?read, "a removal cluster outside what the node read is not made");
                    continue;
                }
                make_removal_cluster(
                    ctx,
                    passes,
                    spec,
                    Some(&input.img),
                    read,
                    node.weights_only,
                    node.reexposure,
                )?
            }
        };
        let o = spec.out.intersect(&made);
        if o.is_empty() {
            continue;
        }
        place_cluster(
            passes,
            &picture,
            Rect::new(
                (o.x - spec.out.x) as usize,
                (o.y - spec.out.y) as usize,
                o.w,
                o.h,
            ),
            (&out.img, &weight),
            ((o.x - made.x) as usize, (o.y - made.y) as usize),
        )?;
    }
    out.weight = Some(weight);
    Ok(out)
}

fn frect(a: Area) -> FRect {
    FRect {
        x0: a.x as i32,
        y0: a.y as i32,
        x1: a.x1() as i32,
        y1: a.y1() as i32,
    }
}

// ---------------------------------------------------------------------------------------------------------
// The tables on the device
// ---------------------------------------------------------------------------------------------------------

/// How many uploaded sets of tables a device keeps (a set is tens of megabytes at the finest T3b′).
const KEPT: usize = 4;

type Entry = (Vec<usize>, Vec<Arc<dyn Any + Send + Sync>>, FilmDevice);

thread_local! {
    /// The tables of the devices whose thread this is: one list per live device, the most recently used last.
    static DEVICES: RefCell<Vec<(Weak<Counters>, Vec<Entry>)>> = const { RefCell::new(Vec::new()) };
}

/// The device tables for `tables` (uploaded on a miss).
fn device_tables(ctx: &GpuContext, tables: &FilmTables) -> Result<FilmDevice, GpuError> {
    let id = Arc::as_ptr(ctx.counters_shared());
    let hit = DEVICES.with(|cell| {
        let mut devices = cell.borrow_mut();
        devices.retain(|(owner, _)| owner.strong_count() > 0);
        let list = devices.iter_mut().find(|(owner, _)| owner.as_ptr() == id)?;
        let at = list.1.iter().position(|e| e.0 == tables.key)?;
        let entry = list.1.remove(at);
        let dev = entry.2.clone();
        list.1.push(entry);
        Some(dev)
    });
    if let Some(dev) = hit {
        return Ok(dev);
    }
    let data = (tables.build)();
    let dev = FilmDevice::upload(ctx, &data)?;
    DEVICES.with(|cell| {
        let mut devices = cell.borrow_mut();
        let at = match devices.iter().position(|(owner, _)| owner.as_ptr() == id) {
            Some(at) => at,
            None => {
                devices.push((Arc::downgrade(ctx.counters_shared()), Vec::new()));
                devices.len() - 1
            }
        };
        let list = &mut devices[at].1;
        list.push((tables.key.clone(), tables.keep.clone(), dev.clone()));
        while list.len() > KEPT {
            list.remove(0);
        }
    });
    Ok(dev)
}

/// Drops the Film tables of `ctx`'s device (their buffers go back to the pool). Called with the colour kernel's own
/// tables when the pool is out of budget.
pub(super) fn release(ctx: &GpuContext) {
    let id = Arc::as_ptr(ctx.counters_shared());
    DEVICES.with(|cell| {
        cell.borrow_mut()
            .retain(|(owner, _)| owner.as_ptr() != id && owner.strong_count() > 0);
    });
    CLUSTERS.with(|cell| {
        cell.borrow_mut()
            .retain(|(owner, _)| owner.as_ptr() != id && owner.strong_count() > 0);
    });
}

/// How many sets of Film tables `ctx`'s device holds (for tests).
#[must_use]
pub fn tables_held(ctx: &GpuContext) -> usize {
    let id = Arc::as_ptr(ctx.counters_shared());
    DEVICES.with(|cell| {
        cell.borrow()
            .iter()
            .find(|(owner, _)| owner.as_ptr() == id)
            .map_or(0, |(_, l)| l.len())
    })
}
