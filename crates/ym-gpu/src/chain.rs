//! The device chain: stages of the raw-processing chain (`docs/05`) run on the wgpu device, the rest
//! on the CPU stepper, for one tile at a time (`docs/17-gpu.md` section 3).
//!
//! [`GpuChain`] is built from the very `Chain` and `Prepared` the CPU uses, and walks the same
//! stages with the same rectangles ([`TileRun`](crate::cpu::chain::TileRun)), so the settings, the stage choice and the halos are
//! single-sourced. A [`StageRange`] says which stages run on the device; every stage outside it runs
//! on the CPU stepper and the boundary is a host copy. There are two ranges so far:
//!
//! * R6 ([`StageRange::DEMOSAIC`]): the CPU runs R1 to R5b exactly as today and hands the
//!   balanced mosaic over, the device runs the adaptive ratio demosaic (including the R4 undo, the CA
//!   path and the shadow colour matching of the kernel), the planes come back as an [`RgbImage`] and
//!   the CPU continues with R6's bilateral denoise, R7, R8 and R9.
//! * R6 to R8 ([`StageRange::DEMOSAIC_TO_SHARPEN`]): the same hand-off, and the planes stay on
//!   the device through the bilateral denoise, the R7 colour guided filter and detail re-injection
//!   (or, in their place, the single-frame denoise of method A, `kernels::bm_dct`, its
//!   false-colour suppression, `kernels::false_color`, and its coarse colour pass,
//!   `kernels::coarse_chroma`; methods B and C read the whole frame and are refused) and R8 (Richardson-Lucy, or diffraction deconvolution) as
//!   one job with one readback; the CPU runs R9 on what comes back. The noise sigma of the stages is expanded on the device from the
//!   photo's half-resolution plane ([`GpuChain::with_sigma`]), so the 200 MB full-resolution map of the
//!   CPU chain is never built for this range.
//!
//! * R1 to R9 ([`StageRange::RAW_TO_LENS`]): the whole classical chain from the photo's raw
//!   words, resident on the device ([`DeviceRaw`], uploaded once per photo): R1 normalise, R3
//!   vignetting and R4 gains in one pass, R5 highlights with the CPU's chroma offsets, R5b lateral CA
//!   on the mosaic, the demosaic and the stages after it as above, and R9 on the device too, one job
//!   per tile with one readback ([`GpuChain::run_tile_front`]). A demosaic core above
//!   [`MAX_PHYS_AREA`] is cut, and the front of each part is made from its own rectangle (the front is
//!   tile-exact).
//!
//! The reduced fit-view path has its own runner, [`GpuReduced`], which never builds a
//! full-resolution frame on the host.
//!
//! # Where the work runs
//!
//! A tile is stepped on the calling thread (the render thread), which does the CPU stages; only the
//! device work is submitted, as one self-contained [`DeviceWork`] value to a [`DeviceRunner`]. The
//! runner of a [`GpuContext`] runs it at once (tests, tools); the application's runner submits it as
//! one job to the device thread with the render's own cancel token and priority
//! (`Gpu::run_with_token`), so the CPU stages of a tile never occupy the device thread and a viewport
//! frame can run between two tiles of an export.
//!
//! # Splitting a big rectangle
//!
//! The adaptive ratio demosaic needs 48 bytes of scratch per padded pixel in one storage binding, and
//! the design binding is 128 MiB (the size lavapipe reports; `docs/17-gpu.md` section 4). A core
//! whose padded plane ([`adaptive_ratio::padded_pixels`]) is above [`MAX_PHYS_AREA`] is cut in
//! halves along its longer side, recursively, each half computed from its own rectangle with the
//! full halo ([`split_core`]). The rule reads the rectangle only, never the device, so the
//! application and `ym` cut alike. The kernel is tile-exact, so a split changes no bit.

use std::sync::Arc;

use ym_noise::sigma_map::SigmaParams;

use crate::cpu::chain::{Chain, Prepared, RawFrame};
use crate::cpu::coarse_chroma::CoarseChroma;
use crate::cpu::demosaic::Method;
use crate::cpu::demosaic::adaptive_ratio::Params;
use crate::cpu::denoise::BilateralParams;
use crate::cpu::detail::network_sigma_scale;
use crate::cpu::frame_denoise::FrameDenoise;
use crate::cpu::normalize::Levels;
use crate::cpu::sharpen::CaptureSharpen;
use crate::cpu::sharpen::diffraction::{DiffractionPlan, SPEC_LUMA};
use crate::cpu::tiling::{Halo, Rect, Stage};
use crate::cpu::{Mosaic, Placement, RgbImage};
use crate::device::{GpuContext, GpuError};
use crate::image::{GpuImage, RowBands};
use crate::kernels::adaptive_ratio::{self, Balance, PreparedDemosaic};
use crate::kernels::bilateral::{self, SigmaHalf, SigmaInput, SigmaTile};
use crate::kernels::bin::{self, BinParams};
use crate::kernels::bm_dct::{self, encode_frame_denoise};
use crate::kernels::coarse_chroma::{self, encode_coarse_chroma};
use crate::kernels::copy::{encode_copy_rect, encode_crop};
use crate::kernels::detail::{encode_classical_luma, encode_inject_detail};
use crate::kernels::diffraction::{PreparedDiffraction, encode_sharpen};
use crate::kernels::false_color::{self, encode_false_color};
use crate::kernels::guided::encode_guided;
use crate::kernels::highlights::{OffsetReducer, Offsets, encode_highlights};
use crate::kernels::lens::{LensTable, encode_lens};
use crate::kernels::mosaic_ca::{CaTable, encode_mosaic_ca};
use crate::kernels::opcode::{StageGains, StageTable, WarpTable, encode_stage, encode_warp};
use crate::kernels::prep::{DeviceRaw, PrepParams, VignetteTable, encode_prep};
use crate::kernels::richardson_lucy::{RlPlan, encode_richardson_lucy};
use crate::kernels::sigma::encode_sigma_plane;
use crate::queue::CancelToken;
use crate::stream::PassList;

/// The most padded pixels one device rectangle has: 2.5 Mpixel (`docs/17-gpu.md` section 4). The
/// adaptive ratio scratch is 12 planes of 4 bytes with shadow colour matching, 48 bytes per pixel, so
/// 2.5 Mpixel are 120 MB in one binding, under the 128 MiB design binding
/// ([`crate::tiles::DESIGN_BINDING_BYTES`]) of lavapipe. A constant and not a device limit, so that
/// the application and `ym` cut the same way on every machine.
pub const MAX_PHYS_AREA: u64 = 2_500_000;

/// A stage of the raw-processing chain, named as `docs/05` numbers them. The order is the order of
/// processing, so a [`StageRange`] is a slice of this list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RawStage {
    /// R1 normalise.
    Normalize,
    /// R3 vignetting.
    Vignette,
    /// R4 gains.
    Gains,
    /// R5 highlight reconstruction.
    Highlights,
    /// R5b lateral CA on the mosaic.
    MosaicCa,
    /// R6 demosaic.
    Demosaic,
    /// R6 bilateral denoise.
    Denoise,
    /// R7 colour guided filter and detail re-injection.
    Detail,
    /// R8 capture sharpening.
    Sharpen,
    /// R9 distortion resample.
    Lens,
}

impl RawStage {
    /// Every stage, in processing order.
    pub const ALL: [RawStage; 10] = [
        RawStage::Normalize,
        RawStage::Vignette,
        RawStage::Gains,
        RawStage::Highlights,
        RawStage::MosaicCa,
        RawStage::Demosaic,
        RawStage::Denoise,
        RawStage::Detail,
        RawStage::Sharpen,
        RawStage::Lens,
    ];

    /// The stage of `docs/05` a stage of [`Chain::stages`] is.
    #[must_use]
    pub fn of(stage: &Stage<'_>) -> RawStage {
        match stage {
            Stage::Normalize => RawStage::Normalize,
            Stage::Vignette => RawStage::Vignette,
            Stage::Gains => RawStage::Gains,
            Stage::Highlights => RawStage::Highlights,
            Stage::MosaicCa { .. } => RawStage::MosaicCa,
            Stage::Demosaic(_) => RawStage::Demosaic,
            // The single-frame methods take the bilateral's place (and R7's); the device runs method A
            // (`PostStep::FrameDenoise`), methods B and C read the whole frame and stay on the CPU.
            Stage::Denoise { .. } | Stage::FrameDenoise { .. } => RawStage::Denoise,
            // R7's colour guided filter where the luma alternates, after the single-frame denoise.
            // So is the coarse colour pass after it.
            Stage::Detail { .. } | Stage::FalseColor { .. } | Stage::CoarseChroma { .. } => {
                RawStage::Detail
            }
            Stage::Sharpen(_) => RawStage::Sharpen,
            Stage::Lens(_) => RawStage::Lens,
        }
    }

    /// The name used in reports and notes (`R6`, `R5b`, ...).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            RawStage::Normalize => "R1",
            RawStage::Vignette => "R3",
            RawStage::Gains => "R4",
            RawStage::Highlights => "R5",
            RawStage::MosaicCa => "R5b",
            RawStage::Demosaic => "R6",
            RawStage::Denoise => "R6 denoise",
            RawStage::Detail => "R7",
            RawStage::Sharpen => "R8",
            RawStage::Lens => "R9",
        }
    }
}

/// The stages that run on the device, first to last (both included). The test and gating lever
/// (`docs/17-gpu.md` section 3): stages outside the range run on the CPU stepper.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StageRange {
    /// The first stage on the device.
    pub first: RawStage,
    /// The last stage on the device.
    pub last: RawStage,
}

impl StageRange {
    /// R6, the adaptive ratio demosaic: the one range the device runs in this version.
    pub const DEMOSAIC: StageRange = StageRange {
        first: RawStage::Demosaic,
        last: RawStage::Demosaic,
    };

    /// R6 to R8: the adaptive ratio demosaic, the bilateral denoise, R7 and capture sharpening,
    /// one device job with one readback.
    pub const DEMOSAIC_TO_SHARPEN: StageRange = StageRange {
        first: RawStage::Demosaic,
        last: RawStage::Sharpen,
    };

    /// R1 to R9: the whole chain from the resident raw words, R9 included.
    pub const RAW_TO_LENS: StageRange = StageRange {
        first: RawStage::Normalize,
        last: RawStage::Lens,
    };

    /// Whether the stages of this range read the noise sigma on the device only: the denoise, R7 and
    /// R8 are all in it (or none of them is needed), so the chain's full-resolution sigma map is not
    /// read by any CPU stage and need not exist (`GpuChain::with_sigma`).
    #[must_use]
    pub fn covers_sigma_stages(&self) -> bool {
        self.first <= RawStage::Denoise && self.last >= RawStage::Sharpen
    }

    /// Whether `stage` is on the device.
    #[must_use]
    pub fn contains(&self, stage: RawStage) -> bool {
        self.first <= stage && stage <= self.last
    }

    /// `R6` or `R6..R8`, for reports.
    #[must_use]
    pub fn label(&self) -> String {
        if self.first == self.last {
            self.first.name().to_owned()
        } else {
            format!("{}..{}", self.first.name(), self.last.name())
        }
    }
}

/// Splits the core of a demosaic into rectangles the device can take: halves along the longer side,
/// recursively, until the padded plane of each is at most [`MAX_PHYS_AREA`]. A function of `core`
/// alone. The rectangles tile `core` exactly, in raster order of the splits (left or top half first).
#[must_use]
pub fn split_core(core: Rect) -> Vec<Rect> {
    split_core_above(core, MAX_PHYS_AREA)
}

/// [`split_core`] with another limit, for tests that exercise the rule on small frames.
#[must_use]
pub fn split_core_above(core: Rect, max_padded_pixels: u64) -> Vec<Rect> {
    let mut out = Vec::new();
    split_into(core, max_padded_pixels, &mut out);
    out
}

fn split_into(core: Rect, max_padded_pixels: u64, out: &mut Vec<Rect>) {
    if adaptive_ratio::padded_pixels(core) <= max_padded_pixels || (core.w < 2 && core.h < 2) {
        out.push(core);
        return;
    }
    // Cut at an even offset when there is room for one, so that the halves keep the Bayer phase of
    // the parent (the kernel does not need it; the planner of the CPU does the same).
    let half = |len: usize| {
        if len / 2 >= 2 {
            (len / 2) & !1
        } else {
            len / 2
        }
    };
    if core.w >= core.h {
        let a = half(core.w);
        split_into(Rect::new(core.x, core.y, a, core.h), max_padded_pixels, out);
        split_into(
            Rect::new(core.x + a, core.y, core.w - a, core.h),
            max_padded_pixels,
            out,
        );
    } else {
        let a = half(core.h);
        split_into(Rect::new(core.x, core.y, core.w, a), max_padded_pixels, out);
        split_into(
            Rect::new(core.x, core.y + a, core.w, core.h - a),
            max_padded_pixels,
            out,
        );
    }
}

/// The device half of a tile, as plain owned data: a job closure can hold it, move it to the device
/// thread and run it there. Built on the render thread by [`GpuChain::run_tile`].
#[derive(Debug)]
pub enum DeviceWork {
    /// R6: the adaptive ratio demosaic of a host mosaic. Boxed with the other variant: both are
    /// hundreds of bytes (a balanced mosaic's description, or the stage steps and the lens stage),
    /// and an unboxed one would make every value of the enum as large as the largest
    /// (`clippy::large_enum_variant`, whichever of the two is the larger on a given toolchain).
    Demosaic(Box<DemosaicWork>),
    /// R6 to R8: the demosaic and the stages after it, on the device without a readback between
    /// them.
    Raw(Box<RawWork>),
}

impl DeviceWork {
    /// Runs the work on the device behind `ctx`. The token is checked at the start and between the
    /// rectangles of a split; a submitted rectangle cannot be stopped (cancel latency is one job).
    ///
    /// # Errors
    ///
    /// [`GpuError::Cancelled`], and whatever the kernel reports (device errors, a binding that does
    /// not fit, an injected fault of the `fault-injection` feature).
    pub fn run(self, ctx: &GpuContext, cancel: &CancelToken) -> Result<RgbImage, GpuError> {
        self.run_ref(ctx, cancel)
    }

    /// Runs the work and leaves the tile on the device (`docs/17-gpu.md` section 3): the same
    /// stages and the same bits as [`run`](Self::run), without the readback. Only the work that
    /// ends the chain on the device ([`GpuChain::run_tile_device`]) can: the range R6 hands a
    /// mosaic back to the CPU by design.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] for the work of the range R6; as [`run`](Self::run) otherwise.
    pub fn run_resident(
        self,
        ctx: &GpuContext,
        cancel: &CancelToken,
    ) -> Result<GpuImage, GpuError> {
        match self {
            DeviceWork::Raw(w) => w.run_resident(ctx, cancel),
            DeviceWork::Demosaic(_) => Err(GpuError::InvalidInput(
                "the range R6 hands the planes back to the CPU: it has no resident result".into(),
            )),
        }
    }

    /// The same as [`run`](Self::run) for work held by reference (tests that run one piece twice).
    ///
    /// # Errors
    ///
    /// As [`run`](Self::run).
    pub fn run_ref(&self, ctx: &GpuContext, cancel: &CancelToken) -> Result<RgbImage, GpuError> {
        match self {
            DeviceWork::Demosaic(w) => w.run(ctx, cancel),
            DeviceWork::Raw(w) => w.run(ctx, cancel),
        }
    }
}

/// R6 of one tile: the balanced mosaic of the compute rectangle, the part of it to demosaic and the
/// frame constants.
#[derive(Debug)]
pub struct DemosaicWork {
    mosaic: Mosaic,
    core: Rect,
    frame: PreparedDemosaic,
}

impl DemosaicWork {
    /// Checks the samples of `mosaic` (once, on the calling thread: the device thread should not
    /// spend its time on a scan) and wraps the work.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] for a mosaic the kernel refuses (below 2 x 2, a value that is not
    /// finite or beyond the kernel's range) or a core outside it.
    pub fn new(
        mosaic: Mosaic,
        core: Rect,
        frame: PreparedDemosaic,
    ) -> Result<DemosaicWork, GpuError> {
        frame.check_mosaic(&mosaic)?;
        if core.is_empty() || core.x1() > mosaic.width || core.y1() > mosaic.height {
            return Err(GpuError::InvalidInput(format!(
                "the core {core:?} is empty or outside the {} x {} mosaic",
                mosaic.width, mosaic.height
            )));
        }
        Ok(DemosaicWork {
            mosaic,
            core,
            frame,
        })
    }

    /// The part of the mosaic the work demosaics (the rest is context), in the mosaic's coordinates.
    #[must_use]
    pub fn core(&self) -> Rect {
        self.core
    }

    /// The rectangles the work is cut into ([`split_core`] of its core).
    #[must_use]
    pub fn parts(&self) -> Vec<Rect> {
        split_core(self.core)
    }

    /// Runs the work; a device that is out of memory or refuses a buffer is given one more try after
    /// the pool let go of what it holds unused (`docs/17-gpu.md` section 8: "trim the pool, retry
    /// once, then the CPU"; the integrator answers a second failure with the CPU chain).
    fn run(&self, ctx: &GpuContext, cancel: &CancelToken) -> Result<RgbImage, GpuError> {
        let parts = split_core(self.core);
        match self.run_split(ctx, cancel, &parts) {
            Err(GpuError::OutOfBudget { .. } | GpuError::BufferTooLarge { .. }) => {
                ctx.pool().trim();
                self.run_split(ctx, cancel, &parts)
            }
            other => other,
        }
    }

    /// Runs the work cut into `parts`, which must tile the core ([`split_core_above`] gives such a
    /// list).
    fn run_split(
        &self,
        ctx: &GpuContext,
        cancel: &CancelToken,
        parts: &[Rect],
    ) -> Result<RgbImage, GpuError> {
        cancel.check()?;
        ctx.inject_tile_fault()?;
        self.run_parts(ctx, cancel, parts)
    }

    /// [`run_split`](Self::run_split) without the start-of-tile token check and fault hook: for a
    /// caller that has made both for the tile it belongs to (the raw group's tile, which is one
    /// tile for the fault counter whether or not its demosaic core is cut).
    fn run_parts(
        &self,
        ctx: &GpuContext,
        cancel: &CancelToken,
        parts: &[Rect],
    ) -> Result<RgbImage, GpuError> {
        let DemosaicWork {
            mosaic,
            core,
            frame,
        } = self;
        let core = *core;
        if let [only] = parts
            && *only == core
        {
            return adaptive_ratio::demosaic_core(ctx, mosaic, core, frame);
        }
        let whole = Rect::whole(mosaic.width, mosaic.height);
        let halo = Halo::uniform(frame.halo_px());
        let mut out = RgbImage::new(core.w, core.h);
        out.place = mosaic.place.offset(core.x, core.y);
        for part in parts {
            cancel.check()?;
            let sub_rect = part.grow(halo, whole);
            let sub = mosaic.extract(sub_rect);
            let img = adaptive_ratio::demosaic_core(ctx, &sub, part.relative_to(&sub_rect), frame)?;
            out.paste(
                &img,
                Rect::whole(img.width, img.height),
                part.x - core.x,
                part.y - core.y,
            );
        }
        Ok(out)
    }

    /// Runs the work with the core cut at `max_padded_pixels` instead of [`MAX_PHYS_AREA`] (tests).
    ///
    /// # Errors
    ///
    /// As [`DeviceWork::run`].
    pub fn run_with_limit(
        &self,
        ctx: &GpuContext,
        cancel: &CancelToken,
        max_padded_pixels: u64,
    ) -> Result<RgbImage, GpuError> {
        let parts = split_core_above(self.core, max_padded_pixels);
        self.run_split(ctx, cancel, &parts)
    }
}

/// Where the noise sigma of a tile comes from (the device makes the plane the stages read from it, see
/// [`bilateral::encode_sigma`]).
#[derive(Debug)]
pub enum SigmaWork {
    /// One value for the whole tile (the chain's scalar sigma).
    Scalar(f32),
    /// The tile's rectangle of a full-resolution map the host has (`width * height` of the rectangle).
    Plane(Vec<f32>),
    /// The cells of the half-resolution plane that the rectangle reads, expanded on the device.
    Cells(SigmaTile),
}

/// The stages in front of the demosaic that look at neighbours, as the device chain needs to know
/// them to cut a rectangle (`Chain::stages`): R5 (halo 4 px) and R5b (its own halo), both on the
/// mosaic. R1, R3 and R4 are pointwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrontShape {
    /// R5 runs.
    pub highlights: bool,
    /// R5b runs, with this halo (`lens::mosaic_ca_halo_px`).
    pub ca_halo_px: Option<usize>,
    /// The frame.
    pub frame: Rect,
}

/// The rectangles of the raw front for one target: the mosaic that R6 reads (frame coordinates).
/// Walks the stages backwards with the halos of `Stage::input_rect`, so it gives the CPU stepper's
/// rectangles (`TileRun::need`) for the target it is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrontPlan {
    /// The rectangle R1, R3 and R4 make, and R5 reads.
    pub prep: Rect,
    /// R5: the core it writes, relative to `prep`.
    pub highlights: Option<Rect>,
    /// R5b: the rectangle it reads (frame coordinates) and the core it writes, relative to it.
    pub mosaic_ca: Option<(Rect, Rect)>,
    /// The rectangle the front leaves.
    pub target: Rect,
}

impl FrontShape {
    /// The rectangles for `target`.
    #[must_use]
    pub fn plan(&self, target: Rect) -> FrontPlan {
        let mut r = target;
        let mut mosaic_ca = None;
        let mut highlights = None;
        if let Some(h) = self.ca_halo_px {
            let input = r.grow_aligned(Halo::uniform(h), self.frame, 2);
            mosaic_ca = Some((input, r.relative_to(&input)));
            r = input;
        }
        if self.highlights {
            let input = r.grow_aligned(Halo::uniform(4), self.frame, 2);
            highlights = Some(r.relative_to(&input));
            r = input;
        }
        // R1, R3 and R4 are pointwise and read the frame's parity from absolute coordinates, so they
        // run on exactly the rectangle the next stage reads. That rectangle is already aligned to the
        // superpixel grid when R5 or R5b follows; when neither does, `r` is the demosaic's own
        // rectangle, which the CPU stepper aligns (`Stage::input_rect`) but which a part of a cut
        // demosaic core need not be (it starts at any photosite): aligning it here would leave the
        // front a photosite wider than the demosaic reads.
        FrontPlan {
            prep: r,
            highlights,
            mosaic_ca,
            target,
        }
    }
}

/// The raw front of one tile on the device: the resident photo, what R1 to R5b need, and the
/// demosaic after it.
#[derive(Debug)]
pub struct FrontWork {
    raw: Arc<DeviceRaw>,
    prep: PrepParams,
    /// The CPU's R5 chroma offsets (`Prepared::offsets`), rounded to `f32` where they are added.
    offsets: [f32; 3],
    ca: Option<CaTable>,
    /// The value opcodes of a DNG's `OpcodeList2`, run on the balanced mosaic after R4
    /// (`crate::cpu::opcode`).
    list2: Option<(StageTable, StageGains)>,
    shape: FrontShape,
    /// The mosaic R6 reads, in frame coordinates (the CPU stepper's `need[demosaic]`).
    target: Rect,
    /// The part of it R6 demosaics, relative to `target`.
    core: Rect,
    frame: PreparedDemosaic,
}

impl FrontWork {
    /// The pattern at the first photosite of a rectangle of the frame.
    fn cfa_at(&self, x: usize, y: usize) -> crate::cpu::Cfa {
        self.raw.cfa().shifted(x, y)
    }

    /// Records the front for `target` (frame coordinates) and returns the mosaic. Buffers the
    /// recorded passes read stay in `keep` until the list has finished.
    fn encode_front(
        &self,
        passes: &mut PassList<'_>,
        target: Rect,
        keep: &mut Vec<GpuImage>,
    ) -> Result<GpuImage, GpuError> {
        let plan = self.shape.plan(target);
        let out = encode_prep(
            passes,
            &self.raw,
            plan.prep,
            &self.prep,
            plan.highlights.is_some(),
        )?;
        let mut cur = out.mosaic;
        if let Some((table, gains)) = &self.list2 {
            let next = encode_stage(passes, &cur, table, *gains)?;
            keep.push(std::mem::replace(&mut cur, next));
        }
        if let (Some(core), Some(mask)) = (plan.highlights, out.mask.as_ref()) {
            let offsets = Offsets::from_host(passes, self.offsets)?;
            let cfa = self.cfa_at(cur.place.x0, cur.place.y0);
            let next = encode_highlights(passes, &cur, mask, cfa, core, &offsets)?;
            keep.push(std::mem::replace(&mut cur, next));
        }
        if let (Some((_, core)), Some(table)) = (plan.mosaic_ca, self.ca.as_ref()) {
            let cfa = self.cfa_at(cur.place.x0, cur.place.y0);
            let next = encode_mosaic_ca(passes, &cur, cfa, core, table)?;
            keep.push(std::mem::replace(&mut cur, next));
        }
        if (cur.width, cur.height) != (target.w, target.h) {
            return Err(GpuError::InvalidInput(format!(
                "the raw front left {} x {} photosites, the demosaic reads {:?}",
                cur.width, cur.height, target
            )));
        }
        Ok(cur)
    }

    /// The demosaic core cut into `parts` (rectangles relative to `target`), each from the front of
    /// its own rectangle, the planes put together on the host.
    fn run_parts(
        &self,
        ctx: &GpuContext,
        cancel: &CancelToken,
        parts: &[Rect],
    ) -> Result<RgbImage, GpuError> {
        let whole = Rect::whole(self.target.w, self.target.h);
        let halo = Halo::uniform(self.frame.halo_px());
        let mut out = RgbImage::new(self.core.w, self.core.h);
        out.place = crate::cpu::Placement::whole(self.raw.width(), self.raw.height())
            .offset(self.target.x + self.core.x, self.target.y + self.core.y);
        for part in parts {
            cancel.check()?;
            let sub_rect = part.grow(halo, whole);
            let target = Rect::new(
                self.target.x + sub_rect.x,
                self.target.y + sub_rect.y,
                sub_rect.w,
                sub_rect.h,
            );
            let mut keep = Vec::new();
            let mut passes = PassList::new(ctx, "raw front part");
            let mosaic = self.encode_front(&mut passes, target, &mut keep)?;
            let cfa = self.cfa_at(target.x, target.y);
            let img = adaptive_ratio::encode_demosaic(
                &mut passes,
                &mosaic,
                cfa,
                part.relative_to(&sub_rect),
                &self.frame,
            )?;
            let read = img.encode_read(&mut passes)?;
            let done = passes.submit()?.finish()?;
            let data = img.take(&done, read)?;
            drop((keep, mosaic));
            let host = RgbImage {
                width: img.width,
                height: img.height,
                place: img.place,
                data,
            };
            out.paste(
                &host,
                Rect::whole(host.width, host.height),
                part.x - self.core.x,
                part.y - self.core.y,
            );
        }
        Ok(out)
    }
}

impl FrontWork {
    /// [`run_parts`](Self::run_parts) with the planes put together on the device: each part is made
    /// from the front of its own rectangle and copied into the core's image, which stays on the
    /// device (the parts are the same pixels the host assembly pastes).
    fn run_parts_resident(
        &self,
        ctx: &GpuContext,
        cancel: &CancelToken,
        parts: &[Rect],
    ) -> Result<GpuImage, GpuError> {
        let whole = Rect::whole(self.target.w, self.target.h);
        let halo = Halo::uniform(self.frame.halo_px());
        let out = GpuImage::alloc(
            ctx,
            "adaptive ratio rgb",
            self.core.w,
            self.core.h,
            3,
            crate::cpu::Placement::whole(self.raw.width(), self.raw.height())
                .offset(self.target.x + self.core.x, self.target.y + self.core.y),
        )?;
        for part in parts {
            cancel.check()?;
            let sub_rect = part.grow(halo, whole);
            let target = Rect::new(
                self.target.x + sub_rect.x,
                self.target.y + sub_rect.y,
                sub_rect.w,
                sub_rect.h,
            );
            let mut keep = Vec::new();
            let mut passes = PassList::new(ctx, "raw front part");
            let mosaic = self.encode_front(&mut passes, target, &mut keep)?;
            let cfa = self.cfa_at(target.x, target.y);
            let img = adaptive_ratio::encode_demosaic(
                &mut passes,
                &mosaic,
                cfa,
                part.relative_to(&sub_rect),
                &self.frame,
            )?;
            encode_copy_rect(
                &mut passes,
                &img,
                Rect::whole(img.width, img.height),
                &out,
                (part.x - self.core.x, part.y - self.core.y),
            )?;
            passes.submit()?.finish()?;
            drop((keep, mosaic, img));
        }
        Ok(out)
    }
}

/// R9 on the device after the stages: the geometry and the output rectangle.
#[derive(Debug)]
struct LensWork {
    table: LensKernel,
    out: Rect,
}

/// The geometry of R9 as the device runs it: Sony's tables, or a DNG's lens warp.
#[derive(Clone, Debug)]
pub enum LensKernel {
    /// The knot tables of [`LensTable`].
    Table(LensTable),
    /// A warp of a DNG's opcodes ([`WarpTable`]).
    Warp(WarpTable),
}

impl LensKernel {
    /// The size of the picture R9 makes.
    #[must_use]
    pub fn output_size(&self) -> (usize, usize) {
        match self {
            LensKernel::Table(t) => t.output_size(),
            LensKernel::Warp(w) => w.output_size(),
        }
    }

    /// The source rectangle `out` reads.
    #[must_use]
    pub fn source_rect(&self, out: Rect) -> Rect {
        match self {
            LensKernel::Table(t) => t.source_rect(out),
            LensKernel::Warp(w) => w.source_rect(out),
        }
    }

    /// The kernel for `geo`: the warp's when the resample follows a warp, else the tables'.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] for a geometry the kernels refuse (too many knots, a warp mixed
    /// with Sony's tables in R9).
    pub fn of(geo: &crate::cpu::lens::LensGeometry) -> Result<LensKernel, GpuError> {
        if geo.warp_for_device().is_some() {
            Ok(LensKernel::Warp(WarpTable::from_geometry(geo)?))
        } else {
            Ok(LensKernel::Table(LensTable::from_geometry(geo)?))
        }
    }
}

/// What the stages after the demosaic receive.
#[derive(Debug)]
enum RawInput {
    /// The balanced mosaic: the device runs the demosaic first.
    Mosaic(Box<DemosaicWork>),
    /// The demosaiced planes (a mosaic below 2 x 2 photosites was demosaiced on the CPU).
    Image(RgbImage),
    /// The photo's raw words on the device: R1 to R5b run first, then the demosaic.
    Front(Box<FrontWork>),
}

/// The capture-sharpening method of a [`PostStep`].
#[derive(Debug)]
enum SharpenKind {
    /// Richardson-Lucy.
    RichardsonLucy(RlPlan),
    /// Diffraction deconvolution (an active plan only).
    Diffraction(DiffractionPlan),
}

/// One stage after the demosaic, with the rectangle (frame coordinates) it must leave.
#[derive(Debug)]
enum PostStep {
    /// R6 bilateral denoise; with `keep_classical` the luma of its input is kept for R7.
    Denoise {
        out: Rect,
        scale: f32,
        params: BilateralParams,
        keep_classical: bool,
    },
    /// R7: the colour guided filter (`color > 0`) and the detail re-injection (`beta`, when the
    /// denoise kept the classical luma).
    Detail {
        out: Rect,
        color: f32,
        beta: Option<f32>,
    },
    /// R8.
    Sharpen { out: Rect, kind: SharpenKind },
    /// R6's single-frame denoise by method A in place of the bilateral denoise and R7
    /// (`kernels::bm_dct`), with the dispatches it records for its input rectangle.
    FrameDenoise {
        out: Rect,
        fd: FrameDenoise,
        dispatches: usize,
    },
    /// R6's false-colour suppression after method A: R7's colour guided filter at `color` where the luma
    /// alternates (`kernels::false_color`).
    FalseColor { out: Rect, color: f32 },
    /// R6's coarse colour pass after the false-colour suppression: a bilateral filter of the colour of
    /// 4 x 4 cells within the photo's noise (`kernels::coarse_chroma`).
    CoarseChroma { out: Rect, stage: CoarseChroma },
}

impl PostStep {
    fn out(&self) -> Rect {
        match self {
            PostStep::Denoise { out, .. }
            | PostStep::Detail { out, .. }
            | PostStep::Sharpen { out, .. }
            | PostStep::FrameDenoise { out, .. }
            | PostStep::FalseColor { out, .. }
            | PostStep::CoarseChroma { out, .. } => *out,
        }
    }
}

/// R6 to R8 of one tile: the balanced mosaic (or the demosaiced planes), the part of it the stages
/// leave, the frame constants of the demosaic and the stages after it, with the noise sigma they read.
///
/// One job: the device demosaics, denoises, filters the colour, re-injects the detail and sharpens
/// without a readback between the stages, and the planes come back once. Every stage is the CPU
/// stage's kernel with the CPU's own rectangle for it (`TileRun::need`), so the result is the CPU
/// chain's within the tolerances of the kernels.
#[derive(Debug)]
pub struct RawWork {
    input: RawInput,
    /// The frame rectangle of the demosaic's output (the input of the first stage after it).
    start: Rect,
    /// The frame rectangle the last stage leaves (the input of R9, or the output of the tile).
    end: Rect,
    sigma: SigmaWork,
    steps: Vec<PostStep>,
    /// R6b: the value opcodes of a DNG's `OpcodeList3`, run on the demosaiced planes (not on an input
    /// the CPU demosaiced: its stepper ran them).
    r6b: Option<(StageTable, StageGains)>,
    /// R9 on the device after the steps, when the range holds it.
    lens: Option<LensWork>,
}

impl RawWork {
    /// The dispatches the work records at most (informational: the demosaic's up to 14, the sigma
    /// plane, the denoise, the guided filter's 4 and 2 for the injection, method A's `2 + passes`, the
    /// false-colour suppression's 8, the coarse colour pass's 3, Richardson-Lucy's `2 + 4 n`).
    #[must_use]
    pub fn max_dispatches(&self) -> usize {
        let mut n = match &self.input {
            RawInput::Mosaic(_) => 14,
            RawInput::Image(_) => 0,
            // The prep and its bits, the superpixels and the apply pass, the CA pass, the demosaic.
            RawInput::Front(_) => 5 + 14,
        } + 1;
        for step in &self.steps {
            n += match step {
                PostStep::Denoise { keep_classical, .. } => 1 + usize::from(*keep_classical),
                PostStep::Detail { color, beta, .. } => {
                    4 * usize::from(*color > 0.0) + usize::from(beta.is_some())
                }
                PostStep::Sharpen { kind, .. } => match kind {
                    SharpenKind::RichardsonLucy(p) => p.dispatches(),
                    SharpenKind::Diffraction(_) => 11,
                },
                PostStep::FrameDenoise { dispatches, .. } => *dispatches,
                PostStep::FalseColor { .. } => false_color::DISPATCHES,
                PostStep::CoarseChroma { .. } => coarse_chroma::DISPATCHES,
            };
        }
        n
    }

    /// Runs the work; a device that is out of memory or refuses a buffer is given one more try after
    /// the pool let go of what it holds unused (`docs/17-gpu.md` section 9).
    fn run(&self, ctx: &GpuContext, cancel: &CancelToken) -> Result<RgbImage, GpuError> {
        self.run_retrying(ctx, cancel, false)?.into_host()
    }

    /// [`run`](Self::run) without the readback: the tile stays on the device.
    fn run_resident(&self, ctx: &GpuContext, cancel: &CancelToken) -> Result<GpuImage, GpuError> {
        self.run_retrying(ctx, cancel, true)?.into_device()
    }

    fn run_retrying(
        &self,
        ctx: &GpuContext,
        cancel: &CancelToken,
        resident: bool,
    ) -> Result<TileOut, GpuError> {
        match self.run_once(ctx, cancel, MAX_PHYS_AREA, resident) {
            Err(GpuError::OutOfBudget { .. } | GpuError::BufferTooLarge { .. }) => {
                ctx.pool().trim();
                self.run_once(ctx, cancel, MAX_PHYS_AREA, resident)
            }
            other => other,
        }
    }

    /// Runs the work with the demosaic core cut at `max_padded_pixels` instead of [`MAX_PHYS_AREA`]
    /// (tests).
    ///
    /// # Errors
    ///
    /// As [`DeviceWork::run`].
    pub fn run_with_limit(
        &self,
        ctx: &GpuContext,
        cancel: &CancelToken,
        max_padded_pixels: u64,
    ) -> Result<RgbImage, GpuError> {
        self.run_once(ctx, cancel, max_padded_pixels, false)?
            .into_host()
    }

    /// The run that keeps the tile on the device, with the demosaic core cut at `max_padded_pixels`
    /// instead of [`MAX_PHYS_AREA`] (tests).
    ///
    /// # Errors
    ///
    /// As [`DeviceWork::run_resident`].
    pub fn run_resident_with_limit(
        &self,
        ctx: &GpuContext,
        cancel: &CancelToken,
        max_padded_pixels: u64,
    ) -> Result<GpuImage, GpuError> {
        self.run_once(ctx, cancel, max_padded_pixels, true)?
            .into_device()
    }

    /// The rectangles the demosaic is cut into at `max_padded_pixels` (one for a work that starts
    /// from demosaiced planes).
    #[must_use]
    pub fn demosaic_parts(&self, max_padded_pixels: u64) -> usize {
        match &self.input {
            RawInput::Mosaic(d) => split_core_above(d.core, max_padded_pixels).len(),
            RawInput::Front(f) => split_core_above(f.core, max_padded_pixels).len(),
            RawInput::Image(_) => 1,
        }
    }

    fn run_once(
        &self,
        ctx: &GpuContext,
        cancel: &CancelToken,
        max_padded_pixels: u64,
        resident: bool,
    ) -> Result<TileOut, GpuError> {
        cancel.check()?;
        ctx.inject_tile_fault()?;
        // Every buffer the list reads or writes stays alive until it has finished: a buffer that went
        // back to the pool could be handed out again by the next `acquire` of the same list, and the
        // poison fill (a queue write) of that second use runs before the whole submission.
        let mut keep: Vec<GpuImage> = Vec::new();
        // The diffraction plan's taps (a pool buffer) are read by the recorded passes, so the plan lives
        // as long as the images do.
        let mut plans: Vec<PreparedDiffraction> = Vec::new();
        let mut passes;
        let mut cur = match &self.input {
            RawInput::Mosaic(d) => {
                let parts = split_core_above(d.core, max_padded_pixels);
                if let [only] = parts.as_slice()
                    && *only == d.core
                {
                    let m = &d.mosaic;
                    let input = GpuImage::upload(
                        ctx,
                        "adaptive ratio mosaic",
                        m.width,
                        m.height,
                        1,
                        &m.data,
                        m.place,
                    )?;
                    passes = PassList::new(ctx, "raw R6 to R8");
                    let out = adaptive_ratio::encode_demosaic(
                        &mut passes,
                        &input,
                        m.cfa,
                        d.core,
                        &d.frame,
                    )?;
                    keep.push(input);
                    out
                } else {
                    // A core above MAX_PHYS_AREA is cut in rectangles whose planes are put together on
                    // the host and uploaded once more (a corner tile of a strong lens; the stages that
                    // follow need the whole core in one image).
                    let rgb = d.run_parts(ctx, cancel, &parts)?;
                    passes = PassList::new(ctx, "raw R6 to R8");
                    GpuImage::upload_rgb(ctx, "adaptive ratio rgb", &rgb)?
                }
            }
            RawInput::Image(img) => {
                passes = PassList::new(ctx, "raw R6 to R8");
                GpuImage::upload_rgb(ctx, "demosaiced planes", img)?
            }
            RawInput::Front(f) => {
                let parts = split_core_above(f.core, max_padded_pixels);
                if let [only] = parts.as_slice()
                    && *only == f.core
                {
                    passes = PassList::new(ctx, "raw R1 to R9");
                    let mosaic = f.encode_front(&mut passes, f.target, &mut keep)?;
                    let cfa = f.cfa_at(f.target.x, f.target.y);
                    let out = adaptive_ratio::encode_demosaic(
                        &mut passes,
                        &mosaic,
                        cfa,
                        f.core,
                        &f.frame,
                    )?;
                    keep.push(mosaic);
                    out
                } else {
                    // A core above MAX_PHYS_AREA: each rectangle from the front of its own
                    // rectangle, the planes put together on the host (`FrontWork::run_parts`), or
                    // on the device for a tile that stays there.
                    if resident {
                        let rgb = f.run_parts_resident(ctx, cancel, &parts)?;
                        passes = PassList::new(ctx, "raw R1 to R9");
                        rgb
                    } else {
                        let rgb = f.run_parts(ctx, cancel, &parts)?;
                        passes = PassList::new(ctx, "raw R1 to R9");
                        GpuImage::upload_rgb(ctx, "adaptive ratio rgb", &rgb)?
                    }
                }
            }
        };
        let mut cur_rect = self.start;
        if (cur.width, cur.height) != (cur_rect.w, cur_rect.h) {
            return Err(GpuError::InvalidInput(format!(
                "the demosaic left {} x {} pixels, the stages after it expect {:?}",
                cur.width, cur.height, cur_rect
            )));
        }
        if !matches!(self.input, RawInput::Image(_))
            && let Some((table, gains)) = &self.r6b
        {
            let next = encode_stage(&mut passes, &cur, table, *gains)?;
            keep.push(std::mem::replace(&mut cur, next));
        }
        cancel.check()?;
        let sigma_input = match &self.sigma {
            SigmaWork::Scalar(v) => SigmaInput::Scalar(*v),
            SigmaWork::Plane(p) => SigmaInput::Plane(p),
            SigmaWork::Cells(t) => SigmaInput::Tile(t),
        };
        let sigma = bilateral::encode_sigma(&mut passes, &sigma_input, self.start)?;
        // The luma of the image that went into the denoise, for R7's re-injection, with the frame
        // rectangle it covers.
        let mut classical: Option<(GpuImage, Rect)> = None;
        let origin_of = |inner: Rect, outer: Rect| -> Result<(usize, usize), GpuError> {
            if outer.contains(&inner) {
                Ok((inner.x - outer.x, inner.y - outer.y))
            } else {
                Err(GpuError::InvalidInput(format!(
                    "the stage's rectangle {inner:?} is not inside {outer:?}"
                )))
            }
        };
        for step in &self.steps {
            let out = step.out();
            if !cur_rect.contains(&out) {
                return Err(GpuError::InvalidInput(format!(
                    "a stage must leave {out:?}, the image it gets covers {cur_rect:?}"
                )));
            }
            // The part of the current image the stage leaves, and where the image sits in the sigma
            // plane. A stage that is an identity (no iteration, a zero colour strength with nothing to
            // re-inject) is not recorded at all and leaves the image as it was, larger than `out`: the
            // next stage names its core relative to the image it really gets.
            let core = out.relative_to(&cur_rect);
            let sigma_origin = origin_of(cur_rect, self.start)?;
            match step {
                PostStep::Denoise {
                    scale,
                    params,
                    keep_classical,
                    ..
                } => {
                    if *keep_classical {
                        let luma = encode_classical_luma(&mut passes, &cur, core)?;
                        classical = Some((luma, out));
                    }
                    let next = bilateral::encode_bilateral(
                        &mut passes,
                        &cur,
                        core,
                        &sigma,
                        sigma_origin,
                        *scale,
                        params,
                    )?;
                    keep.push(std::mem::replace(&mut cur, next));
                    cur_rect = out;
                }
                PostStep::Detail { color, beta, .. } => {
                    if *color > 0.0 {
                        let next =
                            encode_guided(&mut passes, &cur, core, &sigma, sigma_origin, *color)?;
                        keep.push(std::mem::replace(&mut cur, next));
                        cur_rect = out;
                    }
                    if let Some(beta) = beta {
                        let Some((luma, luma_rect)) = classical.as_ref() else {
                            return Err(GpuError::InvalidInput(
                                "the detail re-injection has no classical luma".into(),
                            ));
                        };
                        let inner = out.relative_to(&cur_rect);
                        let origin = origin_of(cur_rect, *luma_rect)?;
                        let next =
                            encode_inject_detail(&mut passes, &cur, inner, luma, origin, *beta)?;
                        keep.push(std::mem::replace(&mut cur, next));
                        cur_rect = out;
                    }
                }
                PostStep::FrameDenoise { fd, .. } => {
                    // The method reads no sigma: the image it gets is the buffer the CPU stepper gives
                    // `FrameDenoise::apply`, placed in the frame, and it leaves the core.
                    let next = encode_frame_denoise(&mut passes, &cur, core, fd)?;
                    keep.push(std::mem::replace(&mut cur, next));
                    cur_rect = out;
                }
                PostStep::FalseColor { color, .. } => {
                    // The sigma of R7's colour filter (scale 1), read where the stage's input sits.
                    let next =
                        encode_false_color(&mut passes, &cur, core, &sigma, sigma_origin, *color)?;
                    keep.push(std::mem::replace(&mut cur, next));
                    cur_rect = out;
                }
                PostStep::CoarseChroma { stage, .. } => {
                    // The stage reads no sigma: the photo's noise model is in `stage`, and the image it
                    // gets is placed in the frame.
                    let next = encode_coarse_chroma(&mut passes, &cur, core, stage)?;
                    keep.push(std::mem::replace(&mut cur, next));
                    cur_rect = out;
                }
                PostStep::Sharpen { kind, .. } => {
                    let next = match kind {
                        SharpenKind::RichardsonLucy(plan) => encode_richardson_lucy(
                            &mut passes,
                            plan,
                            &cur,
                            core,
                            &sigma,
                            sigma_origin,
                        )?,
                        SharpenKind::Diffraction(plan) => {
                            let prepared = PreparedDiffraction::new(ctx, plan)?;
                            let out = encode_sharpen(&mut passes, &prepared, &cur, core)?;
                            plans.push(prepared);
                            out
                        }
                    };
                    keep.push(std::mem::replace(&mut cur, next));
                    cur_rect = out;
                }
            }
        }
        cancel.check()?;
        if let Some(lens) = &self.lens {
            // R9 on the device: the window of the current image that holds the stage's input
            // rectangle (`end`), resampled to the tile.
            if !cur_rect.contains(&self.end) {
                return Err(GpuError::InvalidInput(format!(
                    "the stages left {cur_rect:?}, the lens stage needs {:?}",
                    self.end
                )));
            }
            let window = self.end.relative_to(&cur_rect);
            let next = match &lens.table {
                LensKernel::Table(t) => encode_lens(&mut passes, &cur, window, t, lens.out)?,
                LensKernel::Warp(w) => encode_warp(&mut passes, &cur, window, w, lens.out)?,
            };
            keep.push(std::mem::replace(&mut cur, next));
            cur_rect = self.end;
        }
        if resident {
            // The tile stays where it is made; stages that were identities leave a larger image
            // than the tile needs, which is cut on the device.
            if self.lens.is_none() && cur_rect != self.end {
                if !cur_rect.contains(&self.end) {
                    return Err(GpuError::InvalidInput(format!(
                        "the stages left {cur_rect:?}, the tile needs {:?}",
                        self.end
                    )));
                }
                let cropped = encode_crop(&mut passes, &cur, self.end.relative_to(&cur_rect))?;
                keep.push(std::mem::replace(&mut cur, cropped));
            }
            // Everything the list reads lives until it has finished; the image it made is the result.
            passes.submit()?.finish()?;
            drop((keep, plans, sigma, classical));
            return Ok(TileOut::Device(cur));
        }
        let read = cur.encode_read(&mut passes)?;
        let done = passes.submit()?.finish()?;
        let data = cur.take(&done, read)?;
        drop((keep, plans, sigma, classical));
        let mut rgb = RgbImage {
            width: cur.width,
            height: cur.height,
            place: cur.place,
            data,
        };
        if self.lens.is_none() && cur_rect != self.end {
            // Stages that were identities leave a larger image than the tile needs: cut it.
            if !cur_rect.contains(&self.end) {
                return Err(GpuError::InvalidInput(format!(
                    "the stages left {cur_rect:?}, the tile needs {:?}",
                    self.end
                )));
            }
            rgb = rgb.extract(self.end.relative_to(&cur_rect));
        }
        Ok(TileOut::Host(rgb))
    }
}

/// What a tile of the device chain is once it is made: read back as a host image, or left on the
/// device.
enum TileOut {
    Host(RgbImage),
    Device(GpuImage),
}

impl TileOut {
    fn into_host(self) -> Result<RgbImage, GpuError> {
        match self {
            TileOut::Host(i) => Ok(i),
            TileOut::Device(_) => Err(GpuError::InvalidInput(
                "a resident tile where a host image was asked for".into(),
            )),
        }
    }

    fn into_device(self) -> Result<GpuImage, GpuError> {
        match self {
            TileOut::Device(i) => Ok(i),
            TileOut::Host(_) => Err(GpuError::InvalidInput(
                "a host image where a resident tile was asked for".into(),
            )),
        }
    }
}

/// Where the device work of a tile runs. The context of a device runs it on the calling thread; the
/// application submits it to the device thread as one job.
pub trait DeviceRunner {
    /// Runs `work` and returns the host image it produces.
    ///
    /// # Errors
    ///
    /// As [`DeviceWork::run`], plus the scheduler's errors for a runner that submits a job.
    fn run_device(&self, work: DeviceWork, cancel: &CancelToken) -> Result<RgbImage, GpuError>;

    /// Runs `work` and leaves the tile it makes on the device ([`DeviceWork::run_resident`]). A
    /// runner that can only read back says so.
    ///
    /// # Errors
    ///
    /// As [`DeviceWork::run_resident`]; [`GpuError::InvalidInput`] from a runner without device
    /// results.
    fn run_device_resident(
        &self,
        _work: DeviceWork,
        _cancel: &CancelToken,
    ) -> Result<GpuImage, GpuError> {
        Err(GpuError::InvalidInput(
            "this runner reads every tile back to the host".into(),
        ))
    }
}

impl DeviceRunner for GpuContext {
    fn run_device(&self, work: DeviceWork, cancel: &CancelToken) -> Result<RgbImage, GpuError> {
        work.run(self, cancel)
    }

    fn run_device_resident(
        &self,
        work: DeviceWork,
        cancel: &CancelToken,
    ) -> Result<GpuImage, GpuError> {
        work.run_resident(self, cancel)
    }
}

/// The classical chain with some stages on the device (see the module notes).
#[derive(Debug)]
pub struct GpuChain<'a> {
    chain: &'a Chain,
    prepared: &'a Prepared,
    range: StageRange,
    sigma: Option<SigmaHalf<'a>>,
}

impl<'a> GpuChain<'a> {
    /// The device chain for `chain` and the whole-frame reductions `prepared` the CPU also uses.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] for a range the device does not run (only [`StageRange::DEMOSAIC`],
    /// [`StageRange::DEMOSAIC_TO_SHARPEN`] and [`StageRange::RAW_TO_LENS`]) or a chain
    /// whose R6 method is not the adaptive ratio demosaic (the other methods run on the CPU only).
    pub fn new(
        chain: &'a Chain,
        prepared: &'a Prepared,
        range: StageRange,
    ) -> Result<GpuChain<'a>, GpuError> {
        if range != StageRange::DEMOSAIC
            && range != StageRange::DEMOSAIC_TO_SHARPEN
            && range != StageRange::RAW_TO_LENS
        {
            return Err(GpuError::InvalidInput(format!(
                "the device chain runs the ranges {}, {} and {}, not {}",
                StageRange::DEMOSAIC.label(),
                StageRange::DEMOSAIC_TO_SHARPEN.label(),
                StageRange::RAW_TO_LENS.label(),
                range.label()
            )));
        }
        if chain.method != Method::AdaptiveRatio {
            return Err(GpuError::InvalidInput(format!(
                "the device runs the adaptive ratio demosaic only, the chain asks for {}",
                chain.method.name()
            )));
        }
        Ok(GpuChain {
            chain,
            prepared,
            range,
            sigma: None,
        })
    }

    /// Gives the device chain the photo's noise sigma as the half-resolution plane and the cell gains
    /// (`ym-core`'s `SigmaPlane` and `gain_plane`), instead of the chain's own full-resolution map
    /// (`Chain::sigma_map`) or scalar. The device expands the cells a tile reads with the rule of the
    /// CPU's `full_sigma_map`, so the chain's map need not exist when every stage that reads the sigma
    /// is on the device ([`StageRange::covers_sigma_stages`]); a range that leaves one on the CPU
    /// needs the map the CPU stepper reads.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] for a half plane of the wrong length, or a range that leaves a stage
    /// that reads the sigma on the CPU while the chain has no sigma map to give it.
    pub fn with_sigma(mut self, sigma: SigmaHalf<'a>) -> Result<GpuChain<'a>, GpuError> {
        sigma.validate()?;
        if !self.range.covers_sigma_stages() && self.chain.sigma_map.is_none() {
            return Err(GpuError::InvalidInput(format!(
                "the range {} leaves stages that read the noise sigma on the CPU, and the chain has no sigma map",
                self.range.label()
            )));
        }
        self.sigma = Some(sigma);
        Ok(self)
    }

    /// The stages on the device.
    #[must_use]
    pub fn range(&self) -> StageRange {
        self.range
    }

    /// Runs the part of the output covered by `out` (output coordinates, as
    /// [`Chain::run_tile`]) and returns exactly that rectangle: the same contract as the CPU chain.
    ///
    /// The CPU stepper runs the stages before the range, the device work goes to `runner`, the CPU
    /// stepper runs the stages after it. `cancel` is checked between the steps; the runner gets it
    /// for the device job.
    ///
    /// # Errors
    ///
    /// [`GpuError::Cancelled`]; [`GpuError::Cpu`] for inputs a CPU stage refuses (the CPU chain
    /// would refuse them too); the runner's errors, which the integrator answers with the CPU chain.
    pub fn run_tile<R: DeviceRunner + ?Sized>(
        &self,
        runner: &R,
        raw: &RawFrame<'_>,
        out: Rect,
        cancel: &CancelToken,
    ) -> Result<RgbImage, GpuError> {
        cancel.check()?;
        if self.range == StageRange::RAW_TO_LENS {
            return Err(GpuError::InvalidInput(
                "the range R1..R9 reads the resident raw words: use run_tile_front".into(),
            ));
        }
        let mut run = self.chain.begin_tile(raw, self.prepared, out)?;
        let first = run
            .stages()
            .iter()
            .position(|s| RawStage::of(s) == RawStage::Demosaic)
            .ok_or_else(|| GpuError::InvalidInput("the chain has no demosaic stage".into()))?;
        run.run_until(first)?;
        cancel.check()?;
        let degenerate = run
            .demosaic_input()
            .is_some_and(|i| i.mosaic.width < 2 || i.mosaic.height < 2);
        if self.range == StageRange::DEMOSAIC_TO_SHARPEN {
            return self.run_raw_group(runner, raw, run, first, degenerate, cancel);
        }
        if degenerate {
            // A mosaic below 2 x 2 photosites is a bilinear demosaic on the CPU (no kernel): the
            // CPU stage is the same stage, and costs nothing.
            run.step()?;
        } else {
            let ca = self.chain.ca_curves();
            let inputs = self.chain.demosaic_inputs(ca.as_ref());
            let frame = PreparedDemosaic::new(Balance::Balanced, &inputs, &Params::default())?;
            let (mosaic, core) = run.take_demosaic_input().ok_or_else(|| {
                GpuError::InvalidInput("the demosaic is not the next stage".into())
            })?;
            let work = DeviceWork::Demosaic(Box::new(DemosaicWork::new(mosaic, core, frame)?));
            let rgb = runner.run_device(work, cancel)?;
            run.supply_demosaic(rgb)?;
        }
        cancel.check()?;
        run.run_to_end()?;
        Ok(run.finish()?)
    }

    /// The range R6 to R8: the demosaic and the stages after it as one device job, then R9 (the lens
    /// resample) on the CPU on what comes back.
    fn run_raw_group<R: DeviceRunner + ?Sized>(
        &self,
        runner: &R,
        raw: &RawFrame<'_>,
        mut run: crate::cpu::chain::TileRun<'_, '_>,
        first: usize,
        degenerate: bool,
        cancel: &CancelToken,
    ) -> Result<RgbImage, GpuError> {
        let chain = self.chain;
        let stages_len = run.stages().len();
        let start = run.need(first + 1);
        let input = if degenerate {
            // The CPU demosaics a mosaic below 2 x 2 photosites (bilinear); the stages after it still
            // run on the device.
            run.step()?;
            let img = run
                .image()
                .ok_or_else(|| GpuError::InvalidInput("the demosaic left no image".into()))?
                .clone();
            RawInput::Image(img)
        } else {
            let ca = chain.ca_curves();
            let inputs = chain.demosaic_inputs(ca.as_ref());
            let frame = PreparedDemosaic::new(Balance::Balanced, &inputs, &Params::default())?;
            let (mosaic, core) = run.take_demosaic_input().ok_or_else(|| {
                GpuError::InvalidInput("the demosaic is not the next stage".into())
            })?;
            RawInput::Mosaic(Box::new(DemosaicWork::new(mosaic, core, frame)?))
        };
        // The stages after the demosaic, up to R9: each with the rectangle the CPU stepper cuts for
        // it (`post_steps`).
        let needs: Vec<Rect> = (0..=stages_len).map(|i| run.need(i)).collect();
        let frame = Rect::whole(raw.width, raw.height);
        let (steps, lens) = self.post_steps(run.stages(), &needs, first, frame)?;
        let end = run.need(lens.unwrap_or(stages_len));
        let sigma = self.sigma_work(raw.width, start, chain)?;
        let work = DeviceWork::Raw(Box::new(RawWork {
            input,
            start,
            end,
            sigma,
            steps,
            r6b: self.r6b_work(),
            lens: None,
        }));
        let rgb = runner.run_device(work, cancel)?;
        cancel.check()?;
        match lens {
            Some(i) => {
                let Stage::Lens(geo) = run.stages()[i] else {
                    return Err(GpuError::InvalidInput("the lens stage moved".into()));
                };
                Ok(crate::cpu::resample::resample_lens(&rgb, geo, run.out())
                    .map_err(|e| GpuError::Cpu(e.to_string()))?)
            }
            None => Ok(rgb),
        }
    }

    /// The stages after the demosaic (index `first`), up to R9: each with the rectangle the CPU
    /// stepper cuts for it (`needs[i + 1]` is the rectangle stage `i` leaves). A stage that does
    /// nothing for these controls is left out; the next one then names its core relative to the image
    /// it really gets (`RawWork::run_once`). Returns the steps and the index of the lens stage.
    fn post_steps(
        &self,
        stages: &[Stage<'_>],
        needs: &[Rect],
        first: usize,
        frame: Rect,
    ) -> Result<(Vec<PostStep>, Option<usize>), GpuError> {
        let chain = self.chain;
        let nr = &chain.noise_reduction;
        let mut steps = Vec::new();
        let mut classical = false;
        let mut lens: Option<usize> = None;
        for i in first + 1..stages.len() {
            let out = needs[i + 1];
            match stages[i] {
                Stage::Denoise { .. } => {
                    let keep_classical = nr.needs_classical();
                    classical = keep_classical;
                    steps.push(PostStep::Denoise {
                        out,
                        scale: network_sigma_scale(nr.luminance, chain.iso),
                        params: chain.denoise.unwrap_or_default(),
                        keep_classical,
                    });
                }
                Stage::Detail { .. } => {
                    let beta = classical.then(|| nr.beta());
                    if nr.color > 0.0 || beta.is_some() {
                        steps.push(PostStep::Detail {
                            out,
                            color: nr.color,
                            beta,
                        });
                    }
                }
                Stage::Sharpen(CaptureSharpen::RichardsonLucy(p)) => {
                    if let Some(plan) = RlPlan::new(&p) {
                        steps.push(PostStep::Sharpen {
                            out,
                            kind: SharpenKind::RichardsonLucy(plan),
                        });
                    }
                }
                Stage::Sharpen(CaptureSharpen::Diffraction(p)) => {
                    // The plan comes from the controls, the gains and the noise model, none of which
                    // depends on the tile; an inactive plan is the identity, as on the CPU.
                    if let Some(plan) =
                        DiffractionPlan::new(&p, chain.gains, &chain.noise_dn(), SPEC_LUMA)
                    {
                        steps.push(PostStep::Sharpen {
                            out,
                            kind: SharpenKind::Diffraction(plan),
                        });
                    }
                }
                Stage::FrameDenoise { halo_px: None } => {
                    return Err(GpuError::InvalidInput(
                        "the single-frame denoise of methods B and C reads the whole frame: the device runs method A only"
                            .into(),
                    ));
                }
                Stage::FrameDenoise { halo_px: Some(_) } => {
                    // The stage is on the list only when the chain has the method (the CPU stepper reads a
                    // missing one as an identity, and so does the device).
                    if let Some(fd) = chain.frame_denoise {
                        let input = needs[i];
                        let place = Placement {
                            x0: input.x,
                            y0: input.y,
                            frame_width: frame.w,
                            frame_height: frame.h,
                        };
                        steps.push(PostStep::FrameDenoise {
                            out,
                            fd,
                            dispatches: bm_dct::dispatches(input.w, input.h, place, &fd),
                        });
                    }
                }
                Stage::FalseColor { .. } => {
                    // The CPU's stage returns its input at Colour 0 (and the chain does not list it then).
                    if nr.color > 0.0 {
                        steps.push(PostStep::FalseColor {
                            out,
                            color: nr.color,
                        });
                    }
                }
                Stage::CoarseChroma { .. } => {
                    // On the list only when the chain resolves the stage (the CPU stepper reads a missing
                    // one as an identity, and so does the device).
                    if let Some(stage) = chain.coarse_chroma() {
                        steps.push(PostStep::CoarseChroma { out, stage });
                    }
                }
                Stage::Lens(_) => {
                    lens = Some(i);
                    break;
                }
                other => {
                    return Err(GpuError::InvalidInput(format!(
                        "the stage {:?} cannot follow the demosaic on the device",
                        RawStage::of(&other)
                    )));
                }
            }
        }
        Ok((steps, lens))
    }

    /// Runs the part of the output covered by `out` (output coordinates, as [`Chain::run_tile`]) of
    /// the whole chain R1 to R9 from the photo's resident raw words, and returns exactly that
    /// rectangle (the range must be [`StageRange::RAW_TO_LENS`]).
    ///
    /// Nothing runs on the CPU: the front (R1, R3, R4 in one pass, R5 with the CPU's chroma offsets of
    /// [`Prepared`], R5b), the demosaic, the denoise, R7, R8 and the lens resample are one device job
    /// with one readback. The rectangles are the CPU stepper's: `needs[i]` is walked backwards from
    /// `out` with `Stage::input_rect` as `Chain::begin_tile` does.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] for another range, a raw frame whose size is not the chain's lens
    /// geometry's, an `out` outside the output, a mosaic below 2 x 2 photosites, or a vignetting
    /// profile the kernel cannot take; [`GpuError::Cancelled`]; the runner's errors, which the
    /// integrator answers with the CPU chain.
    pub fn run_tile_front<R: DeviceRunner + ?Sized>(
        &self,
        runner: &R,
        raw: &Arc<DeviceRaw>,
        out: Rect,
        cancel: &CancelToken,
    ) -> Result<RgbImage, GpuError> {
        cancel.check()?;
        let work = self.front_work(raw, out)?;
        let rgb = runner.run_device(work, cancel)?;
        cancel.check()?;
        Ok(rgb)
    }

    /// [`run_tile_front`](Self::run_tile_front) with the tile left on the device
    /// (`docs/17-gpu.md` section 3, `run_tile_device`): the same job, the same bits, no readback,
    /// so the sampler and the colour chain that follow in a view or an export read it where it is
    /// (`ExportTail::add_tile_device`, the resident group and tile caches of `ym-core`). The image
    /// is the tile's rectangle of the output, `out.w x out.h`, three planes, placed at `out` in the
    /// output frame.
    ///
    /// # Errors
    ///
    /// As [`run_tile_front`](Self::run_tile_front); [`GpuError::InvalidInput`] from a runner that
    /// reads every tile back.
    pub fn run_tile_device<R: DeviceRunner + ?Sized>(
        &self,
        runner: &R,
        raw: &Arc<DeviceRaw>,
        out: Rect,
        cancel: &CancelToken,
    ) -> Result<GpuImage, GpuError> {
        cancel.check()?;
        let work = self.front_work(raw, out)?;
        let tile = runner.run_device_resident(work, cancel)?;
        cancel.check()?;
        Ok(tile)
    }

    /// The device work of one tile of the range R1 to R9 ([`run_tile_front`](Self::run_tile_front)
    /// and [`run_tile_device`](Self::run_tile_device) run it).
    fn front_work(&self, raw: &Arc<DeviceRaw>, out: Rect) -> Result<DeviceWork, GpuError> {
        if self.range != StageRange::RAW_TO_LENS {
            return Err(GpuError::InvalidInput(format!(
                "the front runs the range {}, not {}",
                StageRange::RAW_TO_LENS.label(),
                self.range.label()
            )));
        }
        let chain = self.chain;
        let frame = Rect::whole(raw.width(), raw.height());
        if let Some(l) = &chain.lens
            && (l.frame_width(), l.frame_height()) != (frame.w, frame.h)
        {
            return Err(GpuError::InvalidInput(format!(
                "the lens geometry is for a {} x {} frame, the resident raw frame is {} x {}",
                l.frame_width(),
                l.frame_height(),
                frame.w,
                frame.h
            )));
        }
        let (ow, oh) = chain.output_size(frame.w, frame.h);
        if out.is_empty() || out.x1() > ow || out.y1() > oh {
            return Err(GpuError::InvalidInput(format!(
                "the tile {out:?} is empty or outside the {ow} x {oh} output"
            )));
        }
        let stages = chain.stages();
        let mut needs = vec![out; stages.len() + 1];
        for i in (0..stages.len()).rev() {
            needs[i] = stages[i].input_rect(needs[i + 1], frame);
        }
        let d = stages
            .iter()
            .position(|s| RawStage::of(s) == RawStage::Demosaic)
            .ok_or_else(|| GpuError::InvalidInput("the chain has no demosaic stage".into()))?;
        let target = needs[d];
        if target.w < 2 || target.h < 2 {
            return Err(GpuError::InvalidInput(
                "a mosaic below 2 x 2 photosites is a CPU stage".into(),
            ));
        }
        let shape = FrontShape {
            highlights: stages[..d]
                .iter()
                .any(|s| RawStage::of(s) == RawStage::Highlights),
            ca_halo_px: stages[..d].iter().find_map(|s| match s {
                Stage::MosaicCa { halo_px } => Some(*halo_px),
                _ => None,
            }),
            frame,
        };
        let ca = match (shape.ca_halo_px, chain.mosaic_ca_curves()) {
            (Some(_), Some(curves)) => Some(CaTable::from_curves(&curves)?),
            (Some(_), None) => {
                return Err(GpuError::InvalidInput(
                    "the chain has a mosaic CA stage and no curves for it".into(),
                ));
            }
            _ => None,
        };
        // R3 runs the Sony table only: a profile that carries nothing but a DNG's opcodes has no
        // table of its own, and the opcodes run after R4 (`list2`).
        let vignette = chain
            .vignette
            .as_ref()
            .filter(|p| !p.is_flat())
            .map(VignetteTable::from_profile)
            .transpose()?;
        let list2 = chain
            .vignette
            .as_ref()
            .and_then(|p| p.opcodes())
            .map(|stage| {
                (
                    StageTable::from_stage(stage),
                    StageGains::mosaic(raw.cfa(), chain.gains),
                )
            });
        let off = &self.prepared.offsets.offset;
        let ca_curves = chain.ca_curves();
        let inputs = chain.demosaic_inputs(ca_curves.as_ref());
        let frame_demosaic = PreparedDemosaic::new(Balance::Balanced, &inputs, &Params::default())?;
        let core = needs[d + 1].relative_to(&target);
        let input = RawInput::Front(Box::new(FrontWork {
            raw: Arc::clone(raw),
            prep: PrepParams {
                levels: chain.levels,
                gains: chain.gains,
                apply_gains: true,
                vignette,
            },
            offsets: [off[0] as f32, off[1] as f32, off[2] as f32],
            ca,
            list2,
            shape,
            target,
            core,
            frame: frame_demosaic,
        }));
        let start = needs[d + 1];
        let (steps, lens_at) = self.post_steps(&stages, &needs, d, frame)?;
        let lens = match lens_at {
            Some(i) => {
                let Stage::Lens(geo) = stages[i] else {
                    return Err(GpuError::InvalidInput("the lens stage moved".into()));
                };
                Some(LensWork {
                    table: LensKernel::of(geo)?,
                    out,
                })
            }
            None => None,
        };
        let end = needs[lens_at.unwrap_or(stages.len())];
        let sigma = self.sigma_work(frame.w, start, chain)?;
        Ok(DeviceWork::Raw(Box::new(RawWork {
            input,
            start,
            end,
            sigma,
            steps,
            r6b: self.r6b_work(),
            lens,
        })))
    }

    /// R6b for the device: the value opcodes of `OpcodeList3` and the R4 gains they are scaled by.
    fn r6b_work(&self) -> Option<(StageTable, StageGains)> {
        self.chain
            .vignette
            .as_ref()
            .and_then(|p| p.after_demosaic())
            .map(|stage| {
                (
                    StageTable::from_stage(stage),
                    StageGains::planes(self.chain.gains),
                )
            })
    }

    /// The noise sigma of the tile's first rectangle `start` (frame coordinates), from the half plane
    /// given to [`with_sigma`](Self::with_sigma), else the chain's map, else its scalar.
    fn sigma_work(
        &self,
        frame_width: usize,
        start: Rect,
        chain: &Chain,
    ) -> Result<SigmaWork, GpuError> {
        if let Some(half) = &self.sigma {
            return Ok(SigmaWork::Cells(SigmaTile::cut(half, start)?));
        }
        if let Some(map) = &chain.sigma_map {
            let mut plane = Vec::with_capacity(start.area());
            for y in start.y..start.y1() {
                plane.extend_from_slice(
                    &map[y * frame_width + start.x..y * frame_width + start.x1()],
                );
            }
            return Ok(SigmaWork::Plane(plane));
        }
        Ok(SigmaWork::Scalar(chain.sigma))
    }
}

// ---------------------------------------------------------------------------------------------
// The reduced fit-view path
// ---------------------------------------------------------------------------------------------

/// Photosite rows of one slab of the reduced path (a multiple of 2): the rows of the normalised
/// mosaic that exist at one time, 38 MB at 9500 photosites a row.
pub const REDUCED_SLAB_ROWS: usize = 1024;

/// The denoise of the reduced path: the sigma scale and the filter.
#[derive(Clone, Copy, Debug)]
pub struct ReducedDenoise {
    /// `network_sigma_scale(L, ISO)`; the denoise runs only for a scale above zero.
    pub scale: f32,
    /// The filter's parameters.
    pub params: BilateralParams,
}

/// What the reduced fit-view path needs besides the photo's raw words, as plain data (`ym-core` builds
/// it from the `RawPlan` and the `RawParams`, `docs/17-gpu.md` section 3).
#[derive(Clone, Debug)]
pub struct ReducedParams {
    /// The binning factor: even, 2 to 16 (`RawPlan::effective_scale`).
    pub k: usize,
    /// The R1 levels at the frame's parity.
    pub levels: Levels,
    /// The R4 gains `g0`.
    pub g0: [f32; 3],
    /// Whether R5 runs (`decode.highlight_recovery` and the frame has a clipped photosite).
    pub highlight_recovery: bool,
    /// The vignetting profile, applied at the binned pixels, or `None`.
    pub vignette: Option<VignetteTable>,
    /// The noise model and the gains per CFA position, for the sigma plane.
    pub noise: SigmaParams,
    /// The noise left in the luminance of a bin (`binning_noise_factor(k)`).
    pub noise_factor: f32,
    /// The light denoise, or `None` below a scale of zero.
    pub denoise: Option<ReducedDenoise>,
    /// R9 at `1/k` (`RawPlan::lens_at`), or `None`.
    pub lens: Option<LensKernel>,
    /// The value opcodes of `OpcodeList2`, run on the balanced mosaic after R4, or `None`.
    pub list2: Option<StageTable>,
}

/// What the next [`ReducedRun::step`] does (one job's work each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// The offsets sweep: the slab with this index.
    Offsets(usize),
    /// The fold of the offsets' partials.
    Fold,
    /// The binning: the band whose first row (of the binned picture) is this.
    Bin(usize),
    /// The sigma plane and the sigma of the binned picture (the light denoise only).
    Sigma,
    /// The bilateral denoise of the band whose first row is this.
    Denoise(usize),
    /// R9 for the band of the cropped output whose first row is this.
    Lens(usize),
    /// Everything is made.
    Done,
}

/// The reduced fit-view path on the device: R1 to R9 at `1/k` of the resolution, from the resident raw
/// words, never building a full-resolution frame on the host (`docs/17-gpu.md` section 8). The CPU
/// reference is `ym-core`'s `reduced_bayer`.
///
/// # Bands and steps
///
/// The picture is made, and handed on from stage to stage, as **bands of full-width rows**
/// ([`RowBands`], `REDUCED_SLAB_ROWS / k` rows of the result each): every band is a buffer of its own,
/// so no binding is larger than a band whatever the photo, where one buffer for the picture was 150 MB
/// at `k = 2` of a 50 MP photo and 180 MB at 61 MP, over the 128 MiB design binding
/// (`docs/17-gpu.md` K4). The bands are also the unit of **work**: one call of [`ReducedRun::step`]
/// does one slab of the offsets sweep, one band of the binning, the sigma planes, one band of the
/// denoise or one band of R9 (a few megapixels at the most), so that the caller can submit every
/// step as a job of its own and a viewport frame can run between two of them (K5, `docs/17-gpu.md`
/// section 7). [`GpuReduced::run`] does them one after the other.
///
/// A band is computed from the rows it needs (`RowBands::window`): the bilateral reads two rows of
/// context, R9 the rows of its source rectangle (`LensTable::source_rect`), and both are tile-exact,
/// so the bands equal the picture made in one piece bit for bit.
///
/// With R5 on, a first sweep reduces the global chroma offsets (a fixed-order reduction,
/// [`OffsetReducer`]); the second sweep makes each slab's normalised mosaic, applies R5 and bins it.
#[derive(Debug)]
pub struct GpuReduced;

/// The stepwise run of [`GpuReduced`]: owns what lives between two steps (the reducer, the bands made
/// so far, the sigma of the binned picture). `R` is how the run holds the photo's raw words: a plain
/// reference for [`GpuReduced::run`], an `Arc` for a run that is moved from one job to the next.
#[derive(Debug)]
pub struct ReducedRun<R> {
    raw: R,
    p: ReducedParams,
    bp: BinParams,
    prep: PrepParams,
    /// Rows of a band of the binned picture (and of the cropped output).
    band_rows: usize,
    /// The slabs of the offsets sweep, as photosite rows.
    slabs: Vec<(usize, usize)>,
    reducer: Option<OffsetReducer>,
    offsets: Option<Offsets>,
    phase: Phase,
    /// The size of the binned picture (R9 may crop it to a smaller one).
    binned: (usize, usize),
    /// The bands of the picture the current stage is making.
    making: Vec<GpuImage>,
    /// The picture the next stage reads, and finally the result.
    current: Option<RowBands>,
    /// The sigma of the binned picture.
    sigma: Option<GpuImage>,
    steps: usize,
}

impl GpuReduced {
    /// Runs the path and returns the picture (`out_w x out_h` after R9, three planes) on the device,
    /// as bands of rows.
    ///
    /// # Errors
    ///
    /// [`GpuError::Cancelled`] between steps; [`GpuError::InvalidInput`] for parameters the kernels
    /// refuse (an odd `k`, a frame smaller than one block, a vignetting profile with too many knots);
    /// the pool's errors; shader errors.
    pub fn run(
        ctx: &GpuContext,
        raw: &DeviceRaw,
        p: &ReducedParams,
        cancel: &CancelToken,
    ) -> Result<RowBands, GpuError> {
        Self::run_with_slabs(ctx, raw, p, cancel, REDUCED_SLAB_ROWS)
    }

    /// [`run`](Self::run) with slabs of `slab_rows` photosite rows (tests make them small).
    ///
    /// # Errors
    ///
    /// As [`run`](Self::run).
    pub fn run_with_slabs(
        ctx: &GpuContext,
        raw: &DeviceRaw,
        p: &ReducedParams,
        cancel: &CancelToken,
        slab_rows: usize,
    ) -> Result<RowBands, GpuError> {
        let mut run = Self::start_with_slabs(raw, p.clone(), slab_rows)?;
        while run.step(ctx, cancel)? {}
        run.finish()
    }

    /// Prepares the stepwise run over `raw` with the default slabs ([`REDUCED_SLAB_ROWS`]).
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] for parameters the kernels refuse.
    pub fn start<R: std::borrow::Borrow<DeviceRaw>>(
        raw: R,
        p: ReducedParams,
    ) -> Result<ReducedRun<R>, GpuError> {
        Self::start_with_slabs(raw, p, REDUCED_SLAB_ROWS)
    }

    /// [`start`](Self::start) with slabs of `slab_rows` photosite rows.
    ///
    /// # Errors
    ///
    /// As [`start`](Self::start).
    pub fn start_with_slabs<R: std::borrow::Borrow<DeviceRaw>>(
        raw: R,
        p: ReducedParams,
        slab_rows: usize,
    ) -> Result<ReducedRun<R>, GpuError> {
        let (w, h, cfa) = {
            let r = raw.borrow();
            (r.width(), r.height(), r.cfa())
        };
        let slab_rows = (slab_rows.max(8)) & !1;
        let bp = BinParams {
            k: p.k,
            cfa,
            frame_w: w,
            frame_h: h,
            vignette: p.vignette.clone(),
        };
        bp.check()?;
        let binned = (bp.out_w(), bp.out_h());
        // R1 and R4, no vignetting: the vignetting gain is applied at the binned pixels.
        let prep = PrepParams {
            levels: p.levels,
            gains: p.g0,
            apply_gains: true,
            vignette: None,
        };
        let mut slabs = Vec::new();
        let phase = if p.highlight_recovery && w >= 2 && h >= 2 {
            let rows = h / 2 * 2;
            let mut r0 = 0;
            while r0 < rows {
                slabs.push((r0, (r0 + slab_rows).min(rows)));
                r0 += slab_rows;
            }
            Phase::Offsets(0)
        } else {
            Phase::Bin(0)
        };
        let band_rows = (slab_rows / p.k).max(1);
        Ok(ReducedRun {
            raw,
            p,
            bp,
            prep,
            band_rows,
            slabs,
            reducer: None,
            offsets: None,
            phase,
            binned,
            making: Vec::new(),
            current: None,
            sigma: None,
            steps: 0,
        })
    }
}

impl<R: std::borrow::Borrow<DeviceRaw>> ReducedRun<R> {
    /// Whether every step has been taken ([`finish`](Self::finish) then gives the picture).
    #[must_use]
    pub fn is_done(&self) -> bool {
        self.phase == Phase::Done
    }

    /// Steps taken so far.
    #[must_use]
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// What the next step does, in a word (`offsets`, `fold`, `bin`, `sigma`, `denoise`, `lens`;
    /// `done` when none is left): for logs and for the tests that time the steps.
    #[must_use]
    pub fn next_stage(&self) -> &'static str {
        match self.phase {
            Phase::Offsets(_) => "offsets",
            Phase::Fold => "fold",
            Phase::Bin(_) => "bin",
            Phase::Sigma => "sigma",
            Phase::Denoise(_) => "denoise",
            Phase::Lens(_) => "lens",
            Phase::Done => "done",
        }
    }

    /// Takes the next step: one slab of the offsets sweep, the fold, one band of the binning, the
    /// sigma planes, one band of the denoise or one band of R9, recorded into one submission and
    /// waited for. Returns whether more steps are left. The token is checked before the step.
    ///
    /// # Errors
    ///
    /// [`GpuError::Cancelled`]; the pool's errors; shader errors. After an error the run is of no
    /// further use (drop it: its buffers go back to the pool).
    pub fn step(&mut self, ctx: &GpuContext, cancel: &CancelToken) -> Result<bool, GpuError> {
        cancel.check()?;
        match self.phase {
            Phase::Offsets(i) => self.offsets_slab(ctx, i)?,
            Phase::Fold => self.fold(ctx)?,
            Phase::Bin(r) => self.bin_band(ctx, r)?,
            Phase::Sigma => self.sigma_planes(ctx)?,
            Phase::Denoise(r) => self.denoise_band(ctx, r)?,
            Phase::Lens(r) => self.lens_band(ctx, r)?,
            Phase::Done => return Ok(false),
        }
        self.steps += 1;
        Ok(self.phase != Phase::Done)
    }

    /// The picture, once every step has been taken.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] when steps are left.
    pub fn finish(mut self) -> Result<RowBands, GpuError> {
        match (self.phase, self.current.take()) {
            (Phase::Done, Some(picture)) => Ok(picture),
            _ => Err(GpuError::InvalidInput(
                "the reduced path has steps left".into(),
            )),
        }
    }

    fn raw(&self) -> &DeviceRaw {
        self.raw.borrow()
    }

    /// The next phase after the binning.
    fn after_bin(&self) -> Phase {
        if self.p.denoise.is_some() {
            Phase::Sigma
        } else {
            self.before_lens()
        }
    }

    fn before_lens(&self) -> Phase {
        if self.p.lens.is_some() {
            Phase::Lens(0)
        } else {
            Phase::Done
        }
    }

    /// The bands made by the stage that has just ended become the picture the next one reads.
    fn end_stage(&mut self) -> Result<(), GpuError> {
        self.current = Some(RowBands::new(std::mem::take(&mut self.making))?);
        Ok(())
    }

    /// Runs the `OpcodeList2` value opcodes over `mosaic` (the slab prep made), when there are some.
    /// The image it replaces is kept alive in `keep` until the submission has finished.
    fn encode_list2(
        &self,
        passes: &mut PassList,
        mosaic: &mut GpuImage,
        keep: &mut Vec<GpuImage>,
    ) -> Result<(), GpuError> {
        if let Some(table) = &self.p.list2 {
            let gains = StageGains::mosaic(self.raw().cfa(), self.p.g0);
            let next = encode_stage(passes, mosaic, table, gains)?;
            keep.push(std::mem::replace(mosaic, next));
        }
        Ok(())
    }

    fn offsets_slab(&mut self, ctx: &GpuContext, i: usize) -> Result<(), GpuError> {
        let (w, h) = (self.raw().width(), self.raw().height());
        if self.reducer.is_none() {
            let sw = w / 2;
            let capacity: usize = self
                .slabs
                .iter()
                .map(|&(a, b)| OffsetReducer::partials_for(sw, b - a))
                .sum();
            self.reducer = Some(OffsetReducer::new(ctx, capacity)?);
        }
        let (r0, r1) = self.slabs[i];
        let top = r0.saturating_sub(4) & !1;
        let bottom = (r1 + 4).min(h);
        let rect = Rect::new(0, top, w, bottom - top);
        let cfa = self.raw().cfa().shifted(rect.x, rect.y);
        let mut passes = PassList::new(ctx, "reduced offsets slab");
        let mut out = encode_prep(&mut passes, self.raw.borrow(), rect, &self.prep, true)?;
        let mut keep: Vec<GpuImage> = Vec::new();
        self.encode_list2(&mut passes, &mut out.mosaic, &mut keep)?;
        let Some(mask) = out.mask.as_ref() else {
            return Err(GpuError::InvalidInput("prep made no clip bits".into()));
        };
        let Some(reducer) = self.reducer.as_mut() else {
            return Err(GpuError::InvalidInput("the offsets reducer is gone".into()));
        };
        reducer.encode_slab(&mut passes, &out.mosaic, mask, cfa, (r0 - top, r1 - top))?;
        passes.submit()?.finish()?;
        drop(keep);
        self.phase = if i + 1 < self.slabs.len() {
            Phase::Offsets(i + 1)
        } else {
            Phase::Fold
        };
        Ok(())
    }

    fn fold(&mut self, ctx: &GpuContext) -> Result<(), GpuError> {
        let Some(reducer) = self.reducer.take() else {
            return Err(GpuError::InvalidInput("the offsets reducer is gone".into()));
        };
        let mut passes = PassList::new(ctx, "reduced offsets fold");
        let off = reducer.encode_fold(&mut passes)?;
        passes.submit()?.finish()?;
        self.offsets = Some(off);
        self.phase = Phase::Bin(0);
        Ok(())
    }

    fn bin_band(&mut self, ctx: &GpuContext, r: usize) -> Result<(), GpuError> {
        let (w, h) = (self.raw().width(), self.raw().height());
        let (ow, oh) = self.binned;
        let rows = r..(r + self.band_rows).min(oh);
        let need = bin::slab_rows(self.p.k, &rows, h);
        let cfa_of = |rect: Rect| self.raw().cfa().shifted(rect.x, rect.y);
        let mut passes = PassList::new(ctx, "reduced bin band");
        let mut keep: Vec<GpuImage> = Vec::new();
        let slab = match &self.offsets {
            Some(off) => {
                let top = need.start.saturating_sub(4) & !1;
                let bottom = (need.end + 4).min(h);
                let rect = Rect::new(0, top, w, bottom - top);
                let mut out = encode_prep(&mut passes, self.raw.borrow(), rect, &self.prep, true)?;
                self.encode_list2(&mut passes, &mut out.mosaic, &mut keep)?;
                let Some(mask) = out.mask.as_ref() else {
                    return Err(GpuError::InvalidInput("prep made no clip bits".into()));
                };
                let core = Rect::new(0, need.start - top, w, need.end - need.start);
                let slab =
                    encode_highlights(&mut passes, &out.mosaic, mask, cfa_of(rect), core, off)?;
                keep.push(out.mosaic);
                slab
            }
            None => {
                let rect = Rect::new(0, need.start, w, need.end - need.start);
                let mut mosaic =
                    encode_prep(&mut passes, self.raw.borrow(), rect, &self.prep, false)?.mosaic;
                self.encode_list2(&mut passes, &mut mosaic, &mut keep)?;
                mosaic
            }
        };
        let band = GpuImage::alloc(
            ctx,
            "binned band",
            ow,
            rows.len(),
            3,
            crate::cpu::Placement {
                x0: 0,
                y0: rows.start,
                frame_width: ow,
                frame_height: oh,
            },
        )?;
        bin::encode_bin(
            &mut passes,
            &slab,
            &self.bp,
            rows.clone(),
            &band,
            rows.start,
        )?;
        passes.submit()?.finish()?;
        drop((keep, slab));
        self.making.push(band);
        if rows.end < oh {
            self.phase = Phase::Bin(rows.end);
        } else {
            self.end_stage()?;
            self.phase = self.after_bin();
        }
        Ok(())
    }

    fn sigma_planes(&mut self, ctx: &GpuContext) -> Result<(), GpuError> {
        let mut passes = PassList::new(ctx, "reduced sigma");
        let sigma = encode_sigma_plane(
            &mut passes,
            self.raw.borrow(),
            &self.p.levels,
            &self.p.noise,
        )?;
        let bsigma = bin::encode_bin_sigma(&mut passes, &sigma, &self.bp, self.p.noise_factor)?;
        passes.submit()?.finish()?;
        drop(sigma);
        self.sigma = Some(bsigma);
        self.phase = Phase::Denoise(0);
        Ok(())
    }

    fn denoise_band(&mut self, ctx: &GpuContext, r: usize) -> Result<(), GpuError> {
        let (ow, oh) = self.binned;
        let (Some(dn), Some(cur), Some(sigma)) = (
            self.p.denoise.as_ref(),
            self.current.as_ref(),
            self.sigma.as_ref(),
        ) else {
            return Err(GpuError::InvalidInput(
                "the denoise has no picture or no sigma to read".into(),
            ));
        };
        let rows = r..(r + self.band_rows).min(oh);
        let halo = dn.params.radius_px;
        let wanted = rows.start.saturating_sub(halo)..(rows.end + halo).min(oh);
        let mut passes = PassList::new(ctx, "reduced denoise band");
        let (win, _) = cur.window(&mut passes, wanted)?;
        // The window is a band itself or a copy of rows; either way it says where it sits.
        let first = win.place.y0;
        let core = Rect::new(0, rows.start - first, ow, rows.len());
        let band = bilateral::encode_bilateral(
            &mut passes,
            &win,
            core,
            sigma,
            (0, first),
            dn.scale,
            &dn.params,
        )?;
        passes.submit()?.finish()?;
        drop(win);
        self.making.push(band);
        if rows.end < oh {
            self.phase = Phase::Denoise(rows.end);
        } else {
            self.end_stage()?;
            self.sigma = None;
            self.phase = self.before_lens();
        }
        Ok(())
    }

    fn lens_band(&mut self, ctx: &GpuContext, r: usize) -> Result<(), GpuError> {
        let (Some(table), Some(cur)) = (self.p.lens.as_ref(), self.current.as_ref()) else {
            return Err(GpuError::InvalidInput(
                "the lens stage has no picture or no table".into(),
            ));
        };
        let (cw, ch) = table.output_size();
        let rows = r..(r + self.band_rows).min(ch);
        let out = Rect::new(0, rows.start, cw, rows.len());
        let source = table.source_rect(out);
        let mut passes = PassList::new(ctx, "reduced lens band");
        let (win, off) = cur.window(&mut passes, source.y..source.y1())?;
        let window = Rect::new(source.x, off, source.w, source.h);
        let band = match table {
            LensKernel::Table(t) => encode_lens(&mut passes, &win, window, t, out)?,
            LensKernel::Warp(w) => encode_warp(&mut passes, &win, window, w, out)?,
        };
        passes.submit()?.finish()?;
        drop(win);
        self.making.push(band);
        if rows.end < ch {
            self.phase = Phase::Lens(rows.end);
        } else {
            self.end_stage()?;
            self.phase = Phase::Done;
        }
        Ok(())
    }
}

impl GpuReduced {
    /// [`run`](Self::run) and the picture read back as a host image (the group the renderer caches).
    ///
    /// # Errors
    ///
    /// As [`run`](Self::run), plus the readback's.
    pub fn run_rgb(
        ctx: &GpuContext,
        raw: &DeviceRaw,
        p: &ReducedParams,
        cancel: &CancelToken,
    ) -> Result<RgbImage, GpuError> {
        Self::run(ctx, raw, p, cancel)?.read_rgb(ctx)
    }
}
