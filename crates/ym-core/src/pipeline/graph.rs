//! The render graph: the stage groups of `docs/01` with their caches, keyed by the inputs of each
//! group so that a settings change recomputes only the groups it reaches.
//!
//! A [`Renderer`] holds one [`PhotoGraph`] per photo (the most recently used few, see
//! [`MemoryBudget::max_photos`]). Everything that computes goes through a `Job`, which bundles the
//! renderer, the photo's graph, the settings snapshot ([`PhotoSource`]) and a cancel token, and
//! counts what ran so that [`RenderReport::runs`] can say, for one request, which groups did work.
//!
//! | Cache | Holds | Key |
//! |---|---|---|
//! | `frame` | the area copied out of the readout | the photo |
//! | `plan` | levels, vignetting profile, lens maps and their auto crop; one for the final picture and one for the Before view (the same plan without the vignetting profile) | `lens_corrections`, `chromatic_aberration`, and whether R3 runs |
//! | `sigma` | the half-resolution noise sigma | the noise model and the gains `g0` |
//! | `groups` | the raw group's image at 1/k | [`RawParams`] (all of `decode.*`, whether R3 runs, noise reduction, sharpening, `g0`, noise) and k |
//! | `lens_planes` | the lens's planes and lists of the photo (`docs/21` section 3), kept outside the evictable caches | [`RawParams`], the lens, its data version, the camera, the frame, the axis, `g0`, the focus point; not the three amounts |
//! | `lens_field_groups` | the raw group at 1/k after the lens's field stage only, `Z = L2(L1(X))` | [`RawParams`], the lens, its data versions, Edges, Anamorphic, the camera, the frame, the axis, the f-number, the focus point (`LensPlan::field_key`: not Flares), and k |
//! | `lens_flare_groups` | the flare terms of L3 at 1/k, `f64` planes | [`RawParams`], the lens, its data versions, Flares, Anamorphic, the camera, the frame, the axis, `g0`, the f-number (`LensPlan::flares_key`: not Edges), and k |
//! | `lens_groups` | the raw group at 1/k after the lens (L1 to L3) | [`RawParams`], the lens setting and its inputs, and k |
//! | `full` | the prepared full-resolution chain; one for the final picture and one for the Before view | [`RawParams`] |
//! | `tiles` | 512 px tiles of the full-resolution raw group | [`RawParams`] and the tile |
//! | `lens_field_tiles` | 512 px tiles after the lens's field stage only | as `lens_field_groups`, and the tile |
//! | `lens_flare_tiles` | the flare terms of the 512 px tiles | as `lens_flare_groups`, and the tile |
//! | `lens_tiles` | 512 px tiles of the full-resolution raw group after the lens, made from the raw tiles grown by the lens halo | [`RawParams`], the lens setting and its inputs, and the tile |
//! | `color` | the fused matrix and C7 | [`ColorKey`] |
//! | `grade` | the prepared `ColorChain` | [`GradeKey`] |
//! | `display` | the display-linear frame of a view before output sharpening | everything above plus geometry and the cell, not the sharpening amount |
//! | `frames` | finished viewport frames | everything above plus geometry, the cell and the output sharpening amount |
//!
//! The estimates' version (`PhotoView::estimates_version`) is deliberately not part of any key: the
//! keys hold the numbers the group reads, so a burst median that moves only the exposure recomputes
//! the colour group and leaves the raw group alone.

use crate::dng_route::ProfileColor;
use crate::pipeline::perspective::focal_diagonals;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock, Weak};
use std::time::{Duration, Instant};

use serde::Serialize;
use ym_export::{ColorSpace, DetailStat};
use ym_gpu::chain::StageRange;
use ym_gpu::cpu::demosaic::{DEFAULT_METHOD, Method};
use ym_gpu::cpu::detail::NoiseReduction;
use ym_gpu::cpu::frame_denoise::{DEFAULT_DENOISE, DenoiseMethod};
use ym_gpu::cpu::opcode::OpcodeStage;
use ym_gpu::cpu::sharpen::SharpenParams;
use ym_gpu::cpu::sharpen::diffraction::DiffractionParams;
use ym_gpu::cpu::{Placement, Rect, RgbImage};
use ym_gpu::device::{Gpu, GpuContext, GpuError, GpuInfo};
use ym_gpu::image::{GpuImage, RowBands};
use ym_gpu::kernels::copy::Piece;
use ym_gpu::kernels::prep::DeviceRaw;
use ym_gpu::queue::{CancelToken, JobHandle, JobSpec, Priority};
use ym_lens::{CameraResponse, LensLibrary, LensPlanes, ReshapeReport};
use ym_ml::bokeh_net::BokehNet;
use ym_noise::model::NoiseModel;

use super::color::{
    ColorKey, ColorPlan, GradeKey, GradePlan, GradeRequest, LookProvider, PhotoSource, color_key,
    color_plan, grade_key_to, grade_plan_to, has_background_row, only_row,
};
use super::geometry::Geometry;
use super::raw::{
    Beyond, CaptureMethod, DEVICE_RANGE, FRONT_RANGE, FrameData, FullChain, GpuRoute, RawParams,
    RawParamsKey, RawPlan, SigmaPlane, diffraction_params, generic_demosaic_device_recovered,
    generic_demosaic_recovered, generic_recovery, has_vignetting_profile, mosaic_rgb,
    noise_model_is_usable, planes_image, reduced_bayer, reduced_params, reduced_rgb,
    require_known_layout, require_two_by_two, sigma_plane, usable_noise_model,
};
use super::viewport::{MaskStyle, MaskView};
use super::{FrameZoom, NeuralStatus, RenderError, RenderPath, RenderStats};
use crate::app::gpu::GpuStages;
use crate::scheduler::{ByteLru, JobScheduler, MemoryBudget, MemoryLedger, Reservation};
use crate::session::PhotoId;
use ym_color::display::OutputTarget;
use ym_color::plan::Stop as PlanStop;

use crate::settings::MaskShape;

mod background;
mod depth;
mod faces;
mod lens;
mod lens_device;
mod object;
mod removal;
mod removal_noise;
mod removal_raw;
mod removal_skin;
mod scene;
mod surface;
mod vision;

pub use depth::DepthKey;
/// The most tiles of the full-resolution raw group made at once on the CPU ([`Job::make_cpu_tiles`]). A tile in flight holds
/// about 40 to 50 MB of intermediates (the planes of the chain over the tile and its halo, measured on a 24 MP raw), so this is
/// about 250 MB over a one-tile-at-a-time read whatever the number of cores, and the results of a batch wait in the cache, which
/// would hold them anyway. The bytes do not depend on it.
const MAX_CPU_TILE_BATCH: usize = 6;

#[cfg(test)]
pub(crate) use faces::FoundFace;
pub(crate) use faces::{FaceEntry, PLANS_KEPT, PlanKey, face_source};
pub use faces::{FaceTimings, FacesKey};
pub(crate) use object::plane_text;
pub use removal::{
    AnalysedPiece, HOLE_RING_POINTS, HeldRemovals, RemovalAnalysis, RemovalKey, RemovalSet,
    RemovalStatus, RemovalView, SkinNote,
};
pub use scene::{ReferenceScene, SceneKey};
pub(crate) use surface::SurfaceEntry;
pub use surface::{SurfaceDepth, SurfaceKey};

/// The note of a render whose demosaic method is not the adaptive ratio (the test-only switch of
/// `RenderOptions::demosaic`): the device runs that one only.
const METHOD_NOT_ON_DEVICE_NOTE: &str = "The graphics card runs the adaptive ratio demosaic only, so the CPU ran the one that was asked for.";
const DENOISE_NOT_ON_DEVICE_NOTE: &str =
    "The graphics card does not run this denoise method, so the CPU ran the raw stages.";
/// The note of a render whose lens setting asks for a lens while the lens data could not be loaded
/// ([`RenderOptions::lens`] is `None`): the photo is developed with no lens effect.
const LENS_UNAVAILABLE_NOTE: &str =
    "The lens data could not be loaded, so this photo has no lens effect.";

/// The value opcodes a full-resolution image made before the gains was made with: the stages of lists 2
/// and 3 (list 3 only for a four-plane LinearRaw file, whose projection to three planes comes after
/// both; for a mosaic it is `None`).
type OpcodeKey = (Option<OpcodeStage>, Option<OpcodeStage>);
/// What the cached full image of a mosaic of another repeat or a four-plane file depends on: its
/// value opcodes; the bits of the gains `g0` R5 balances with, when R5 runs (the switch is on and
/// the mosaic has clipped photosites); and the bits of the shot and read noise its demosaic
/// corrects for.
type GenericKey = (OpcodeKey, Option<[u32; 3]>, [u64; 2]);

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// How many photos keep their raw words on the device at a time: the one being looked at and the one
/// before it (`docs/17-gpu.md` section 7). The words of a 50 MP photo are 100 MB; a photo that is not
/// among the two is uploaded again when it is next rendered.
pub const RESIDENT_PHOTOS: usize = 2;

/// The storage binding every device pass is designed for: 128 MiB (`docs/17-gpu.md` section 4, K4), the one Mesa
/// lavapipe has. A cap to give [`RenderOptions::view_band_bytes`] to cut as lavapipe does on any device; views are
/// cut to the opened device's own limits otherwise ([`ViewLimits`]).
pub const VIEW_BAND_BYTES: u64 = 128 << 20;

/// What the device allows a view: the limits its pieces are cut to (`docs/23-nodes.md` section 5.12, *Limits*).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewLimits {
    /// The largest storage binding: `min(max_storage_buffer_binding_size, max_buffer_size)`
    /// ([`ym_gpu::tiles::device_binding_bytes`]).
    pub binding_bytes: u64,
    /// The GPU memory budget of the pool (`GpuInfo::memory_budget_bytes`).
    pub budget_bytes: u64,
}

impl ViewLimits {
    /// A piece's buffers together are at most this part of the memory budget, counted as the piece's wider picture
    /// at 16 bytes a pixel (four f32 planes) times this many: a view with raster masks, Film nodes and the colour
    /// pass holds about 225 bytes a pixel of its wider picture at the peak (the sampled picture of six planes, the
    /// camera RGB, seven raster planes, the Film pictures and passes: measured by `tests/view_cut.rs` on a 24 MP
    /// photo), which is 14 times 16; 24 leaves room for the photo's raw group and the planes the device keeps, so a
    /// 4 GiB budget (the Mac's) allows a picture of 170 MB (about 11 million pixels) and a 2 GiB one 85 MB.
    pub const BUDGET_DIVISOR: u64 = 24;

    /// The limits of an opened device.
    #[must_use]
    pub fn of_device(info: &ym_gpu::device::GpuInfo) -> Self {
        Self {
            binding_bytes: ym_gpu::tiles::device_binding_bytes(&info.limits),
            budget_bytes: info.memory_budget_bytes,
        }
    }

    /// The largest picture of four f32 planes (16 bytes a pixel) one piece of a view may hold: the binding, a share of
    /// the budget ([`Self::BUDGET_DIVISOR`]) and the cap `cap` ([`RenderOptions::view_band_bytes`]).
    #[must_use]
    pub fn picture_bytes(self, cap: u64) -> u64 {
        self.binding_bytes
            .min(self.budget_bytes / Self::BUDGET_DIVISOR)
            .min(cap)
    }
}

/// What [`Renderer::prefetch_raw`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawPrefetch {
    /// The photo's raw words were uploaded.
    Uploaded,
    /// They were on the device already.
    Resident,
    /// Nothing was done: there is no device for the raw front, the file has no mosaic, two photos are
    /// resident already, or the upload failed.
    Skipped,
}

/// Opens a new graphics device when the renderer's is lost: the same adapter policy, memory budget and pipeline cache the
/// first one had (`GpuSlot::reopener`). It may block while the device is created; the error says why none opened.
#[derive(Clone)]
pub struct GpuReopener(pub Arc<dyn Fn() -> Result<Arc<Gpu>, String> + Send + Sync>);

impl std::fmt::Debug for GpuReopener {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GpuReopener")
    }
}

/// Losses of the device within [`REOPEN_WINDOW`] after which the renderer stops reopening it and stays on the CPU.
pub const REOPEN_MAX_LOSSES: usize = 3;
/// The window in which [`REOPEN_MAX_LOSSES`] losses end the reopening; the CPU keeps the photo until it has passed.
pub const REOPEN_WINDOW: Duration = Duration::from_secs(60);
/// How long after a reopen that failed the next one is not tried.
const REOPEN_RETRY_AFTER: Duration = Duration::from_secs(5);

/// The renderer's account of lost devices (the back-off of [`Renderer::reopen_gpu_if_lost`]).
#[derive(Default)]
struct ReopenState {
    /// When devices were lost, within the window.
    losses: VecDeque<Instant>,
    /// The lost device that was counted already (a lost device is counted once, however many requests meet it).
    counted: Option<Weak<Gpu>>,
    /// A reopen failed at this moment.
    failed_at: Option<Instant>,
    /// The back-off has been logged for the current run of losses.
    gave_up_logged: bool,
}

/// What a [`Renderer`] needs to know about the machine and the preferences.
#[derive(Clone)]
pub struct RenderOptions {
    /// Threads of the per-pixel colour pass; 0 means every core. (The raw stages use rayon's
    /// global pool; a test or the CLI sets the thread count by installing a pool.)
    pub threads: usize,
    /// Edge of the tiles the 100 % view is made of, in pixels.
    pub tile_px: usize,
    /// Edge of the tiles a full-resolution render works in, in pixels.
    pub full_tile_px: usize,
    /// Whether an export on the device makes each face region whole **before** the tiles, in bands, into one resident picture
    /// (the region pass, `docs/27` S-13), so that no tile is widened to hold it. `true` unless a test turns it off to render the
    /// same export the way it was made before the pass existed (each tile that meets a region widened to hold it), which gives
    /// the same bits: `export_regions.rs`.
    pub region_pass: bool,
    /// Memory limits.
    pub budget: MemoryBudget,
    /// Whether the learned demosaic can run.
    pub neural: NeuralStatus,
    /// The lens library (`data/lenses`, `docs/21`), loaded once by [`crate::app::Core::open`]. `None`
    /// when the lens data are missing or damaged (and for a renderer made without a core): a lens
    /// setting then renders as no lens, and the render's notes say so.
    pub lens: Option<Arc<LensLibrary>>,
    /// The bokeh map network (`data/models/bokeh`, `docs/21` section 7), loaded once by
    /// [`crate::app::Core::open`] next to the lens library. With it the lens reads the blur already in the photo
    /// from the network's map; without it (`None`: the model is missing or damaged, or the renderer was made
    /// without a core) the classical detector's edge measure does, and the pictures differ only where the two
    /// disagree about the map.
    pub bokeh_model: Option<Arc<BokehNet>>,
    /// SAM 2.1 small (`data/models/sam2`, `docs/23` section 4.4), found by [`crate::app::Core::open`] (it reads nothing until
    /// an Object mask needs it). With it Object is a kind this machine can make and an Object row gets its mask; without it
    /// (`None`: the weights are missing, or the renderer was made without a core) an Object row selects nothing in a view
    /// and fails an export with the `mask` error.
    pub object_model: Option<Arc<crate::pipeline::object::ObjectModel>>,
    /// Depth Anything V2-Small (`data/models/depth`, `docs/23` section 4.8), found by [`crate::app::Core::open`] (it reads
    /// nothing until a Depth mask needs it), or a fake in the tests ([`crate::pipeline::DepthModel::fake`]). With it Depth is
    /// a kind this machine can make and a Depth row gets its mask; without it (`None`: the weights are missing, or the
    /// renderer was made without a core) a Depth row selects nothing in a view and fails an export with the `mask` error.
    pub depth_model: Option<Arc<crate::pipeline::depth::DepthModel>>,
    /// MoGe-2 ViT-S normal, the surface model of the Relight node (`data/models/normal`, `docs/36` section 3.2), found by
    /// [`crate::app::Core::open`] (it reads nothing until a Relight node needs it), or an analytic stand-in in the tests
    /// ([`crate::pipeline::SurfaceEngine::fake`]). With it a Relight node lights the photo; without it (`None`: the weights are
    /// missing, or the renderer was made without a core) the node is the identity in a view and an export is refused with the
    /// `surface_model` error.
    pub surface_model: Option<Arc<crate::pipeline::surface::SurfaceEngine>>,
    /// The method that makes the Object Removal node's analyses (`docs/37` section 3.3): found by [`crate::app::Core::open`], or an
    /// analytic double in the tests ([`crate::pipeline::RemovalAnalyser::fake`]). `None` is the built-in analyser, which builds no
    /// method yet, so a removal that needs a search is "Can't be made" and an export with one is refused.
    pub removal_analyser: Option<Arc<crate::pipeline::removal::RemovalAnalyser>>,
    /// The scene model of Reference Grade: EoMT small and MediaPipe's Selfie Multiclass (`data/models/eomt`, `data/models/mediapipe`,
    /// `docs/34` section 4b), found by [`crate::app::Core::open`] (it reads nothing until a node's element grade needs it), or a
    /// fake in the tests ([`crate::pipeline::SceneModel::fake`]). With it a Reference Grade node's element grades get their masks;
    /// without it (`None`: the weights are missing, or the renderer was made without a core) the element step does nothing in a
    /// view, which says so, and an export fails with the `mask` error.
    pub scene_model: Option<Arc<crate::pipeline::scene::SceneModel>>,
    /// MediaPipe's face finder, face mesh and segmenter (`data/models/mediapipe`, `docs/27` decision 12), found by
    /// [`crate::app::Core::open`] (it reads nothing until a Face Refinement node needs it), or a fake in the tests
    /// ([`crate::pipeline::FaceModel::fake`]). With it a Face Refinement node retouches the faces of the photo; without it
    /// (`None`: the weights are missing, or the renderer was made without a core) the node passes its picture through in a
    /// view and an export fails with the `mask` error.
    pub face_model: Option<Arc<crate::pipeline::faces::FaceModel>>,
    /// The computer's Vision framework for the Subject and People masks (`docs/23` section 4.5) and what its probe said
    /// (`ym-apple`'s `system_vision()`, handed over by the app and `ym`). With it Subject and People are kinds this
    /// computer can make where the probe says yes; without it (`None`: a caller that has none, as the tests, the golden
    /// tool and Linux builds) they are not, and a Subject or People row selects nothing in a view and fails an export
    /// with the `mask` error.
    pub vision: Option<Arc<crate::vision::VisionMasks>>,
    /// The shipped data folder (`data/`), for what a render reads from it at run time: the camera's
    /// spectral curves (`cameras/…`), which the lens projects its colours on (`docs/21` section 6,
    /// "Colour"). [`crate::app::Core::open`] fills it from its data root. `None` (a renderer made
    /// without a core) gives the lens a neutral camera, and the render's notes say so.
    pub data_root: Option<PathBuf>,
    /// The GPU, when there is one: the colour pass of viewport frames and thumbnails runs on it.
    /// It is opened by [`crate::app::gpu::open_gpu`] and nothing else, and it can be given to a
    /// renderer that exists already ([`Renderer::set_gpu`]: `ym` opens the device while photos
    /// decode).
    pub gpu: Option<Arc<Gpu>>,
    /// The stages the device may run (`Auto` runs [`GpuStages::SIGNED_OFF`], `On` and `Require`
    /// run all of them). All of them by default: a renderer given a device and no policy holds
    /// nothing back. The raw chain ([`GpuStages::RAW_CHAIN`], R6 to R8 of full-resolution
    /// tiles: the demosaic, the denoise, R7 and capture sharpening) consults it; the other ranges
    /// consult it one stage at a time, and a stage that is off keeps its host boundary.
    pub gpu_stages: GpuStages,
    /// Whether a device error is a failure of the photo (`GpuPolicy::Require`, `--require-gpu`)
    /// instead of a fall-back to the CPU. Off by default.
    pub gpu_strict: bool,
    /// How to open a new device after the current one is lost ([`GpuReopener`]); `None`: the renderer never reopens
    /// (a test's device, a renderer with no policy behind it). [`crate::app::gpu::GpuSlot::apply_to`] and
    /// [`crate::app::Core::attach_gpu`] set it.
    pub gpu_reopener: Option<GpuReopener>,
    /// A cap, in bytes, on the storage binding one device pass of a view may need: a four-plane f32 frame
    /// takes `16 * width * rows` of it. A view whose frame needs more is cut into pieces that are rendered
    /// one after the other and put together, which gives the same pixels bit for bit (every device stage of
    /// a view is tile-exact). **The limit a view is cut to is the device's** (`min(max_storage_buffer_binding_size,
    /// max_buffer_size)` of the opened device) and a share of its memory budget ([`ViewLimits`]); this field
    /// only lowers it (tests, and a person who wants smaller pieces). [`u64::MAX`] by default: no cap.
    /// [`VIEW_BAND_BYTES`] is the binding every kernel is designed for, the one Mesa lavapipe has.
    pub view_band_bytes: u64,
    /// The device limits a view is cut to instead of the opened device's (tests that cut as a bigger device
    /// would; `None`, the device's own, everywhere else). [`ViewLimits::of_device`].
    pub view_limits: Option<ViewLimits>,
    /// Whether the caches of the raw group (the reduced groups and the tiles of the 100 % view) keep
    /// what the device made where it is, on the device, for the sampler to read (`docs/17-gpu.md`
    /// section 3, `Backing`): no readback after the raw chain and no upload before the sampler. Has an
    /// effect only with a device that runs the sampler ([`GpuStages::SAMPLER`]). Off keeps host
    /// images; the frames are the same either way, bit for bit (the sampler reads the
    /// same samples), and the tests compare the two. On by default.
    pub resident_caches: bool,
    /// Whether the viewer keeps whole-image levels: after a settings change settles, the photo is
    /// rendered once at the zoom on screen, in the background, and kept on the device, so that a pan
    /// at that zoom copies a rectangle out of it and renders nothing ([`frame::level`](super::frame)).
    /// Needs a device that runs the view stages. Off by default (a test that counts the stages of a
    /// request must not see a fill run beside it); [`crate::app::CoreOptions`] turns it on.
    pub levels: bool,
    /// The colour of the letterbox around the photo (the paper colour).
    pub background: [u8; 3],
    /// Longest edge of a thumbnail in pixels (`docs/01`: 240).
    pub thumbnail_px: usize,
    /// The R6 demosaic method of the full-resolution render (the 100 % view and every export). An
    /// internal switch with no settings field and no UI: [`DEFAULT_METHOD`], the adaptive ratio
    /// demosaic (the owner's decision of 2026-10-13, `docs/05` section R6), unless a test or an
    /// evaluation tool sets another (`docs/algorithms/01-adaptive-ratio-demosaic.md` section 10).
    /// The reduced renders (fit view, thumbnails) bin the mosaic and do not demosaic. It is a
    /// property of the renderer, fixed when it is made, so it is not part of the cache keys.
    ///
    /// Builds with the `force-demosaic` feature (tests only, never a shipped build) read the
    /// initial value from the environment variable `YM_FORCE_DEMOSAIC`
    /// ([`forced_demosaic`]); other builds always start at [`DEFAULT_METHOD`].
    pub demosaic: Method,
    /// The R6 denoise of the full-resolution render: [`DEFAULT_DENOISE`], method A of
    /// `docs/algorithms/05` (the owner's decision of 2026-10-20, `docs/05` R6), unless a test or an
    /// evaluation tool sets another. An internal switch like [`demosaic`](Self::demosaic): no settings
    /// field, no UI, not part of the cache keys. The reduced renders keep the bilateral denoise of the
    /// binned image whatever it is.
    pub denoise: DenoiseMethod,
}

/// The method the test-only switch asks for: the value of `YM_FORCE_DEMOSAIC` (a
/// [`Method::name`], such as `adaptive_ratio`), or `None` when the variable is not set.
///
/// Only builds with the `force-demosaic` cargo feature have this switch. The feature is off in
/// every normal build and is switched on only by the dev-dependencies of the test crates that
/// start `ym` as a child process (`crates/ym-cli`) and by `cargo build -p ym-cli --features
/// force-demosaic` for the separately built parity binary. Without it this function is a constant
/// `None` and nothing reads the environment.
///
/// # Panics
///
/// With the feature on, when the variable is set to something that is not a method name: a typo in
/// a test setup must not run the default method unnoticed.
#[cfg(feature = "force-demosaic")]
#[must_use]
pub fn forced_demosaic() -> Option<Method> {
    let value = std::env::var_os("YM_FORCE_DEMOSAIC")?;
    let name = value.to_string_lossy();
    let method = Method::from_name(&name).unwrap_or_else(|| {
        panic!(
            "YM_FORCE_DEMOSAIC={name:?} is not a demosaic method (one of {:?})",
            Method::ALL.map(Method::name)
        )
    });
    Some(method)
}

/// The method the test-only switch asks for. This build has no switch (the `force-demosaic`
/// feature is off): always `None`.
#[cfg(not(feature = "force-demosaic"))]
#[must_use]
pub const fn forced_demosaic() -> Option<Method> {
    None
}

impl std::fmt::Debug for RenderOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RenderOptions")
            .field("threads", &self.threads)
            .field("tile_px", &self.tile_px)
            .field("full_tile_px", &self.full_tile_px)
            .field("budget", &self.budget)
            .field("neural", &self.neural)
            .field("lens", &self.lens.is_some())
            .field("data_root", &self.data_root)
            .field("demosaic", &self.demosaic)
            .field("denoise", &self.denoise)
            .field("gpu", &self.gpu.as_ref().map(|g| g.info().name.clone()))
            .field("gpu_stages", &self.gpu_stages)
            .field("gpu_strict", &self.gpu_strict)
            .field("view_band_bytes", &self.view_band_bytes)
            .field("view_limits", &self.view_limits)
            .field("resident_caches", &self.resident_caches)
            .field("levels", &self.levels)
            .finish_non_exhaustive()
    }
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            threads: 0,
            tile_px: 512,
            full_tile_px: 1024,
            region_pass: true,
            budget: MemoryBudget::detect(),
            neural: NeuralStatus::unavailable(),
            lens: None,
            bokeh_model: None,
            object_model: None,
            depth_model: None,
            surface_model: None,
            removal_analyser: None,
            scene_model: None,
            face_model: None,
            vision: None,
            data_root: None,
            gpu: None,
            gpu_stages: GpuStages::ALL,
            gpu_strict: false,
            gpu_reopener: None,
            view_band_bytes: u64::MAX,
            view_limits: None,
            resident_caches: true,
            levels: false,
            background: [255, 255, 255],
            thumbnail_px: 240,
            demosaic: forced_demosaic().unwrap_or(DEFAULT_METHOD),
            denoise: DEFAULT_DENOISE,
        }
    }
}

/// Where the per-pixel colour stages ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeDevice {
    /// The CPU reference path.
    Cpu,
    /// The wgpu device.
    Gpu,
}

/// Where one range of raw stages ran (`docs/17-gpu.md` section 9: a render can be both, so the report
/// has one value per range, next to the single `device` of the colour pass).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RangeDevice {
    /// The stages (`R1..R9` for the whole chain of the device: [`FRONT_RANGE`], with the raw front
    /// on; `R6..R8` for the raw group behind a CPU front: [`DEVICE_RANGE`]; `R6` is the demosaic
    /// alone).
    pub range: StageRange,
    /// Where they ran for the tiles of this request.
    pub device: ComputeDevice,
}

/// How many times each group did work (for one request, or since the graph was made).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct StageRuns {
    /// The area copied out of the readout.
    pub frame_data: u64,
    /// Raw-group images at a reduced scale (R1, R3 to R9 at 1/k).
    pub raw_groups: u64,
    /// Of those, the ones the device made from the photo's resident raw words (`GpuReduced`).
    pub device_groups: u64,
    /// Times the photo's raw words were put on the device (once per photo while it stays among the
    /// [`RESIDENT_PHOTOS`] most recent ones).
    pub raw_uploads: u64,
    /// Noise sigma planes.
    pub sigma_planes: u64,
    /// Prepared full-resolution chains.
    pub full_chains: u64,
    /// Full-resolution tiles (R1, R3 to R9 over 512 px).
    pub tiles: u64,
    /// Colour plans (C1 to C8).
    pub color_plans: u64,
    /// Grade plans (C9 to C13).
    pub grade_plans: u64,
    /// Per-pixel colour passes over a sampled image.
    pub color_passes: u64,
    /// Output-sharpening passes (the last stage: sharpen the display-linear frame of a view and
    /// encode it).
    pub output_passes: u64,
    /// Display-linear frames served from the display cache (a sharpening pass that did not need to
    /// sample or run the colour chain again).
    pub display_hits: u64,
    /// Finished frames served from the frame cache.
    pub frame_hits: u64,
    /// Viewport frames served as a rectangle copied out of a whole-image level: nothing was
    /// sampled, coloured or sharpened for them ([`frame::level`](super::frame)).
    pub level_hits: u64,
    /// Bands of a whole-image level made (the background fill; each is a view of its own, so its
    /// stages are counted as well).
    pub level_bands: u64,
    /// Viewport frames that were a draft: the picture of a whole-image level of a nearby zoom resampled to this view, shown
    /// at once while the exact frame is rendered (`frame::level`).
    pub level_drafts: u64,
    /// Times the lens's planes and lists were made (`docs/21` section 3): once per photo and
    /// [`RawParams`], lens, camera and focus point, never for a move of an amount.
    pub lens_planes: u64,
    /// Times the photo's blur map was made (`docs/23` section 4.6): the learned model or the classical detector run
    /// on the lens plane, once per photo and [`RawParams`], for the lens's bokeh and the Background mask together.
    pub blur_maps: u64,
    /// Raw-group images at a reduced scale that went through the lens (L1 to L3).
    pub lens_groups: u64,
    /// Times the lens's field stage (`Z = L2(L1(X))`, which Flares does not touch) was made for a
    /// group or a tile: a Flares move reuses the cached one and makes none (`docs/21` section 3).
    pub lens_fields: u64,
    /// Times the lens's flare terms (L3's light, which Edges does not touch) were made for a group or a
    /// tile: an Edges move reuses the cached ones and makes none.
    pub lens_flares: u64,
    /// Full-resolution regions that went through the lens: the 512 px tiles of the 100 % view and
    /// the tiles of an export.
    pub lens_tiles: u64,
}

impl StageRuns {
    /// The number of times the raw stages (R1, R3 to R9) did work: groups, chains and tiles.
    #[must_use]
    pub fn raw_work(&self) -> u64 {
        self.raw_groups + self.full_chains + self.tiles
    }

    fn add(&mut self, other: &StageRuns) {
        self.frame_data += other.frame_data;
        self.raw_groups += other.raw_groups;
        self.device_groups += other.device_groups;
        self.raw_uploads += other.raw_uploads;
        self.sigma_planes += other.sigma_planes;
        self.full_chains += other.full_chains;
        self.tiles += other.tiles;
        self.color_plans += other.color_plans;
        self.grade_plans += other.grade_plans;
        self.color_passes += other.color_passes;
        self.output_passes += other.output_passes;
        self.display_hits += other.display_hits;
        self.frame_hits += other.frame_hits;
        self.level_hits += other.level_hits;
        self.level_bands += other.level_bands;
        self.level_drafts += other.level_drafts;
        self.lens_planes += other.lens_planes;
        self.blur_maps += other.blur_maps;
        self.lens_groups += other.lens_groups;
        self.lens_fields += other.lens_fields;
        self.lens_flares += other.lens_flares;
        self.lens_tiles += other.lens_tiles;
    }

    /// The number of times the lens (L1 to L3) did work: planes, groups, field stages and tiles.
    #[must_use]
    pub fn lens_work(&self) -> u64 {
        self.lens_planes + self.lens_groups + self.lens_fields + self.lens_flares + self.lens_tiles
    }
}

/// Milliseconds the groups spent on one request (zero for a group that was cached).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct StageTimings {
    /// Copying the area out of the readout.
    pub frame_data_ms: f64,
    /// The noise sigma plane.
    pub sigma_ms: f64,
    /// The raw group at a reduced scale (R1, R3 to R9), or the full-resolution tiles.
    pub raw_ms: f64,
    /// The colour and grade plans (C1 to C13 parameters, curves, LUTs).
    pub plans_ms: f64,
    /// Sampling the raw group through the geometry.
    pub sample_ms: f64,
    /// The per-pixel colour pass (CPU or GPU) and the readback.
    pub pass_ms: f64,
    /// The output-sharpening stage and the final encode (zero when the frame has none).
    pub output_ms: f64,
    /// The lens (L1 to L3): the planes, and the passes over a group, a tile or an export region.
    /// The raw stages under it are in `raw_ms`. Zero without a lens.
    pub lens_ms: f64,
}

/// Running totals of a graph's [`StageRuns`].
#[derive(Debug, Default)]
pub struct StageCounters(Mutex<StageRuns>);

impl StageCounters {
    /// The totals so far.
    #[must_use]
    pub fn snapshot(&self) -> StageRuns {
        *lock(&self.0)
    }

    fn add(&self, runs: &StageRuns) {
        lock(&self.0).add(runs);
    }
}

/// What one request did, for the status text and for tests.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderReport {
    /// Milliseconds the request took.
    pub ms: f64,
    /// The demosaic path.
    pub path: RenderPath,
    /// The output colour space.
    pub space: ColorSpace,
    /// Where the colour pass ran.
    pub device: ComputeDevice,
    /// Where the raw stages that can run on the device ran, per range, for the full-resolution
    /// tiles of this request. Empty when the request ran no such tile (a fit view, a thumbnail, a
    /// request served from a cache) or the renderer has no device for them. A request that fell
    /// back to the CPU part-way says [`ComputeDevice::Cpu`] and carries the note.
    pub ranges: Vec<RangeDevice>,
    /// The reduction of the raw group that was used (1 = full resolution).
    pub scale: usize,
    /// What did work for this request.
    pub runs: StageRuns,
    /// How long each group took (`tracing` logs the same numbers at debug level).
    pub timings: StageTimings,
    /// Plain-words notes: why the classical path ran, a look that was replaced by Neutral, lens
    /// tables that were ignored.
    pub notes: Vec<String>,
    /// True when this request asked the device and a device error (a true fault, or a per-frame one: one of our input
    /// checks refused, a buffer did not fit) made the CPU do the work. False for a request that never asked the device
    /// (a frame served from the cache, a frame of paper only, no device, a route that had already ended). The viewport
    /// says "Rendering on the CPU" from it at once, so a state that refuses every frame is seen at the first.
    pub device_refused: bool,
    /// Why the CPU made (part of) this request when the device was asked: the device's own words (an input check, a
    /// buffer that does not fit one binding, an error). `None` when the device made it, or never was asked. Logged in
    /// the `ym::perf` line as `route=cpu(reason)`.
    pub cpu_reason: Option<String>,
    /// The planner found no cut: no division of a view into at most 256 pieces has every buffer of every piece within the
    /// device's bindings (the summed reach of the spatial steps alone fills a binding), so the CPU made the frame and no device
    /// pass was run for it (`docs/23` section 5.12, *Limits*). `false` for any other CPU frame: a size refusal after a cut was
    /// accepted is a miscount of the planner, and a bug.
    pub cut_refused: bool,
    /// The zoom of the frame, for a viewport frame ([`Renderer::viewport_frame`] sets it, also on a
    /// frame served from the cache); `None` for every other request.
    pub zoom: Option<FrameZoom>,
    /// What the lens's bokeh reshaping did for this photo (`docs/21` section 10), once the photo's
    /// planes exist (a frame served from the cache says it too). `None` without a lens.
    pub lens: Option<ReshapeReport>,
}

impl RenderReport {
    /// The `render_stats` event payload.
    #[must_use]
    pub fn stats(&self) -> RenderStats {
        RenderStats {
            ms: self.ms,
            path: self.path,
            space: self.space,
            zoom_percent: self.zoom.map(|z| z.zoom * 100.0),
            fit_percent: self.zoom.map(|z| z.fit_zoom * 100.0),
            lens: self.lens.map(super::LensStats::from),
        }
    }
}

/// A cached raw plan with the lens switches (`lens_corrections`, `chromatic_aberration`) it was made for.
type PlanSlot = ((bool, bool), Arc<RawPlan>);

#[derive(Default)]
struct GraphState {
    /// The fingerprint of the decoded image the caches belong to.
    fingerprint: Option<u64>,
    /// The raw plan, with R3 (index 0, the final picture's) and without it (index 1, the Before view's:
    /// [`RawPlan::without_vignetting`]), each with the lens switches it was made for.
    plan: [Option<PlanSlot>; 2],
    /// The noise sigma plane, with its bytes in the ledger while it is cached.
    sigma: Option<(Vec<u64>, Arc<SigmaPlane>, Option<Reservation>)>,
    /// A mosaic of another repeat demosaiced by method G at full resolution, before the gains (so a
    /// change of gains or of the group's scale does not demosaic again), with its bytes in the ledger.
    generic: Option<(Arc<RgbImage>, Option<Reservation>, GenericKey)>,
    /// The ledger's count of the prepared chain a graph keeps for the analysis reader ([`Job::keeping_chain`]).
    chain_hold: Option<Reservation>,
    groups: Option<ByteLru<(RawParamsKey, usize), Backing>>,
    /// The prepared full-resolution chain, with R3 (index 0) and without it (index 1, the Before view's):
    /// one of each, so that flipping to Before and back prepares neither again, and a settings edit
    /// still replaces the one chain it changes.
    full: [Option<(RawParamsKey, Arc<FullChain>)>; 2],
    /// The photo's raw words on the device (`GpuReduced` and the range R1..R9 read them), uploaded
    /// once per photo; released with the photo's place among the [`RESIDENT_PHOTOS`].
    resident: Option<Arc<DeviceRaw>>,
    tiles: Option<ByteLru<(RawParamsKey, usize, usize), Backing>>,
    color: Option<Arc<ColorPlan>>,
    grade: Option<ByteLru<GradeKey, Arc<GradePlan>>>,
    frames: Option<ByteLru<String, Arc<super::frame::RenderedFrame>>>,
    /// The node thumbnails of the photo, by node (`docs/23` section 5.7): each with the key of the
    /// picture it holds, which names everything the picture depends on up to that node.
    node_thumbnails: BTreeMap<u32, super::thumbs::NodeThumbnailEntry>,
    /// Display-linear frames of views, before output sharpening (`frame::DisplayFrame`).
    display: Option<ByteLru<String, Arc<super::frame::DisplayFrame>>>,
    /// The whole-image levels of the viewer (`frame::level`).
    levels: super::frame::level::LevelStore,
    stats: Option<RenderStats>,
    /// The photo's lens plan, with the text of the inputs it was made from (`lens::LensCtx`).
    lens_ctx: Option<(String, Arc<lens::LensCtx>)>,
    /// The lens's planes and lists. Outside the evictable caches on purpose: every tile and every
    /// scale of the photo shares them, and a cache that tiles can push them out of would make them
    /// again in the middle of a pan (`docs/21` section 3).
    lens_planes: Option<lens::PlanesEntry>,
    /// The photo's blur map, made once for the lens's bokeh and the Background mask (`background::BlurEntry`).
    blur: Option<Arc<background::BlurEntry>>,
    /// Raw groups after the lens, at 1/k: on the host, or on the device when the lens ran there
    /// (`docs/21` section 3, "As built").
    lens_groups: Option<ByteLru<lens::GroupKey, Backing>>,
    /// 512 px tiles of the full-resolution raw group after the lens.
    lens_tiles: Option<ByteLru<lens::TileKey, Backing>>,
    /// The raw groups at 1/k after the field stage only (`Z = L2(L1(X))`, no flares), by the amounts
    /// the stage reads: a Flares move finds its `Z` here and runs L3 alone.
    lens_field_groups: Option<ByteLru<lens::GroupKey, Backing>>,
    /// The 512 px tiles after the field stage only.
    lens_field_tiles: Option<ByteLru<lens::TileKey, Backing>>,
    /// What the device holds of the photo's lens: the spread functions, the flare planes and the scale
    /// data, uploaded once (`lens::LensDevice`).
    lens_device: Option<lens::LensDevice>,
    /// The flare terms of the groups at 1/k (`f64` planes, `F (glow + veil + ghosts + ...)`), by the
    /// amounts they read: an Edges move finds them here.
    lens_flare_groups: Option<ByteLru<lens::GroupKey, Arc<Vec<f64>>>>,
    /// The flare terms of the 512 px tiles.
    lens_flare_tiles: Option<ByteLru<lens::TileKey, Arc<Vec<f64>>>>,
}

impl Drop for PhotoGraph {
    /// The photo left the renderer's kept photos (closed, or the least recently used beyond
    /// `MemoryBudget::max_photos`): the raster planes its views kept on the device go with it.
    fn drop(&mut self) {
        ym_gpu::kernels::mask_raster::forget_planes_of(self.uid);
    }
}

/// The stage caches of one photo.
pub struct PhotoGraph {
    id: PhotoId,
    /// A number no other graph of the process has (an id alone repeats across renderers): what the raster planes
    /// this photo's views keep on the device are kept under (`ym_gpu::kernels::mask_raster::PlaneKey::owner`).
    uid: u64,
    state: Mutex<GraphState>,
    counters: StageCounters,
    budget: MemoryBudget,
    /// The renderer's memory ledger: the raw groups this photo keeps on the host are reserved in it
    /// while they are cached (`docs/26` H-13).
    ledger: Arc<MemoryLedger>,
    /// A device error ended the GPU route of this photo's raw chain: from then on it renders on the
    /// CPU (`docs/17-gpu.md` section 9). The caches may hold tiles of both devices, which differ within
    /// the tolerances of the kernels; an export restarts the photo wholly on the CPU.
    raw_gpu_failed: AtomicBool,
    /// A device error ended the GPU route of this photo's view stages (the sampler, the colour pass,
    /// output sharpening and C13 of frames, thumbnails and look tiles): from then on the CPU makes
    /// its frames, quietly (`docs/17-gpu.md` section 9).
    view_gpu_failed: AtomicBool,
    /// One of our own input checks refused a view on the device and the warning for it is logged (once per photo;
    /// such a refusal makes that frame the CPU's and leaves the route open, `Job::view_gpu_failed`).
    view_input_warned: AtomicBool,
    /// The last viewport frame of this photo was made by the CPU because the device refused or failed it, and no frame since
    /// came from the device ([`Renderer::views_on_cpu`]): the route is open, so [`Renderer::raw_on_cpu`] says no, but the
    /// next frame is expected to be the CPU's too, and the viewport says so from the start of its round.
    view_refused_last: AtomicBool,
    /// A device error ended the GPU route of this photo's lens (L1 to L3 of the groups and tiles):
    /// from then on the CPU runs the lens, with a note (`docs/17-gpu.md` section 9).
    lens_gpu_failed: AtomicBool,
    /// When the photo's raw words were last used on the device, in ticks of the renderer's clock
    /// (the order of the two-photo LRU).
    resident_tick: AtomicU64,
    /// Held while the raw words are uploaded, so that two requests for one photo upload once.
    upload_gate: Mutex<()>,
    /// Held while a viewer makes the photo's blur map, so that a frame and the thumbnails of a photo that ask for it
    /// together run the network once (`background::BlurEntry`).
    blur_gate: Mutex<()>,
    /// The photo's Object features, the planes made from them and the encoder's state (`object::ObjectSlot`).
    object: object::ObjectSlot,
    /// The photo's Subject and People masks and the worker's state (`vision::VisionSlot`).
    vision: vision::VisionSlot,
    /// The photo's depth map and the worker's state (`depth::DepthSlot`).
    depth: depth::DepthSlot,
    /// The photo's surface and the worker's state (`surface::SurfaceSlot`).
    surface: surface::SurfaceSlot,
    /// The photo's removal analyses and the worker's state (`removal::RemovalSlot`).
    removal: removal::RemovalSlot,
    /// The photo's scene and the worker's state (`scene::SceneSlot`).
    scene: scene::SceneSlot,
    /// The photo's faces with their masks and blemish maps, and the worker's state (`faces::FaceSlot`).
    faces: faces::FaceSlot,
    /// Exports that are rendering the photo: while there is one, the raw words stay on the device
    /// whatever else the renderer uploads (an export asks for them at every tile).
    pins: AtomicU32,
}

impl std::fmt::Debug for PhotoGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhotoGraph")
            .field("id", &self.id)
            .field("runs", &self.counters.snapshot())
            .finish_non_exhaustive()
    }
}

impl PhotoGraph {
    /// A viewport frame of the photo was made: `refused` when the CPU made it because the device refused or failed it,
    /// `on_device` when the device made it. A frame from the cache (neither) says nothing new.
    pub(crate) fn note_view_frame(&self, refused: bool, on_device: bool) {
        if refused {
            self.view_refused_last.store(true, Ordering::SeqCst);
        } else if on_device {
            self.view_refused_last.store(false, Ordering::SeqCst);
        }
    }

    fn new(id: PhotoId, budget: MemoryBudget, ledger: Arc<MemoryLedger>) -> Self {
        static NEXT_UID: AtomicU64 = AtomicU64::new(1);
        Self {
            id,
            uid: NEXT_UID.fetch_add(1, Ordering::Relaxed),
            state: Mutex::new(GraphState::default()),
            counters: StageCounters::default(),
            budget,
            ledger,
            raw_gpu_failed: AtomicBool::new(false),
            view_gpu_failed: AtomicBool::new(false),
            view_input_warned: AtomicBool::new(false),
            view_refused_last: AtomicBool::new(false),
            lens_gpu_failed: AtomicBool::new(false),
            resident_tick: AtomicU64::new(0),
            upload_gate: Mutex::new(()),
            blur_gate: Mutex::new(()),
            object: object::ObjectSlot::default(),
            vision: vision::VisionSlot::default(),
            depth: depth::DepthSlot::default(),
            surface: surface::SurfaceSlot::default(),
            removal: removal::RemovalSlot::default(),
            scene: scene::SceneSlot::default(),
            faces: faces::FaceSlot::default(),
            pins: AtomicU32::new(0),
        }
    }

    /// Lets go of the caches that are counted in the ledger: the raw groups and the sigma plane. They
    /// are made again when a request needs them; a request that holds one keeps its own reference.
    fn release_counted(&self) {
        let mut st = lock(&self.state);
        st.groups = None;
        st.sigma = None;
        st.generic = None;
        // The chain kept for the analysis reader is counted too: it goes with its count.
        if st.chain_hold.take().is_some() {
            st.full = [None, None];
        }
    }

    /// The number the photo's kept raster planes are named by.
    pub(crate) fn uid(&self) -> u64 {
        self.uid
    }

    /// The photo's raw words on the device, when they are there.
    fn resident(&self) -> Option<Arc<DeviceRaw>> {
        lock(&self.state).resident.clone()
    }

    /// Lets go of the photo's raw words (a request that is using them keeps its own reference until
    /// it is done).
    fn drop_resident(&self) {
        lock(&self.state).resident = None;
    }

    /// The photo.
    #[must_use]
    pub fn id(&self) -> PhotoId {
        self.id
    }

    /// How many times each group has done work since the graph was made.
    #[must_use]
    pub fn counters(&self) -> StageRuns {
        self.counters.snapshot()
    }

    /// Bytes the caches hold.
    #[must_use]
    pub fn bytes(&self) -> usize {
        let st = lock(&self.state);
        st.sigma.as_ref().map_or(0, |(_, s, _)| s.bytes())
            + st.generic.as_ref().map_or(0, |(i, _, _)| i.data.len() * 4)
            + st.groups.as_ref().map_or(0, ByteLru::used)
            + st.full
                .iter()
                .flatten()
                .map(|(_, f)| f.bytes())
                .sum::<usize>()
            + st.tiles.as_ref().map_or(0, ByteLru::used)
            + st.frames.as_ref().map_or(0, ByteLru::used)
            + st.node_thumbnails
                .values()
                .map(|t| t.png.len() + t.key.len())
                .sum::<usize>()
            + st.display.as_ref().map_or(0, ByteLru::used)
            + st.levels.bytes()
            + st.lens_planes.as_ref().map_or(0, |e| e.planes.bytes())
            + st.blur.as_ref().map_or(0, |e| e.bytes())
            + self.object.bytes()
            + self.vision.bytes()
            + self.depth.bytes()
            + self.surface.bytes()
            + self.removal.bytes()
            + self.scene.bytes()
            + self.faces.bytes()
            + st.lens_groups.as_ref().map_or(0, ByteLru::used)
            + st.lens_tiles.as_ref().map_or(0, ByteLru::used)
            + st.lens_field_groups.as_ref().map_or(0, ByteLru::used)
            + st.lens_field_tiles.as_ref().map_or(0, ByteLru::used)
            + st.lens_flare_groups.as_ref().map_or(0, ByteLru::used)
            + st.lens_flare_tiles.as_ref().map_or(0, ByteLru::used)
    }

    /// Lets go of every finished frame the graph keeps, and the full-resolution intermediates
    /// ([`PhotoGraph::release_full_resolution`]): what a memory warning takes from a photo that is not on screen. The plans,
    /// the node thumbnails, the lens planes and the masks' maps stay.
    fn release_finished_frames(&self) {
        self.release_full_resolution();
        let mut st = lock(&self.state);
        st.frames = None;
        st.display = None;
    }

    /// Drops the full-resolution intermediates (tiles and the prepared chain, and the lens tiles),
    /// keeping the small reduced images and the lens's planes: called when the photo is no longer the
    /// one being looked at.
    pub fn release_full_resolution(&self) {
        let mut st = lock(&self.state);
        // The photo is no longer looked at: its levels (a photo's worth of device memory each) go.
        st.levels.clear();
        st.full = [None, None];
        st.tiles = None;
        st.lens_tiles = None;
        st.lens_field_tiles = None;
        st.lens_flare_tiles = None;
        drop(st);
        self.removal.drop_pixels();
    }

    /// Drops every cache unless it was made for the image with this fingerprint.
    fn adopt(&self, fingerprint: u64) {
        let mut st = lock(&self.state);
        if st.fingerprint != Some(fingerprint) {
            *st = GraphState {
                fingerprint: Some(fingerprint),
                ..GraphState::default()
            };
        }
    }

    /// Runs `f` on the photo's whole-image levels (`frame::level`), under the graph's lock: keep it short.
    pub(crate) fn with_levels<R>(
        &self,
        f: impl FnOnce(&mut super::frame::level::LevelStore) -> R,
    ) -> R {
        f(&mut lock(&self.state).levels)
    }

    /// A finished frame with this key, if one is cached.
    pub(crate) fn cached_frame(&self, key: &str) -> Option<Arc<super::frame::RenderedFrame>> {
        let mut st = lock(&self.state);
        st.frames.as_mut()?.get(&key.to_owned()).cloned()
    }

    /// Keeps a finished frame (on the host, or kept on the device: either way the bytes count).
    pub(crate) fn store_frame(&self, key: String, frame: Arc<super::frame::RenderedFrame>) {
        let bytes = frame.bytes();
        let budget = (self.budget.cpu_bytes / 32) as usize;
        lock(&self.state)
            .frames
            .get_or_insert_with(|| ByteLru::new(budget))
            .insert(key, frame, bytes);
    }

    /// The thumbnail kept for a node, when it was made for this key.
    pub(crate) fn cached_node_thumbnail(
        &self,
        node: u32,
        key: &str,
    ) -> Option<super::thumbs::NodeThumbnailEntry> {
        lock(&self.state)
            .node_thumbnails
            .get(&node)
            .filter(|t| t.key == key)
            .cloned()
    }

    /// Keeps a node's thumbnail, in place of the one it had.
    pub(crate) fn store_node_thumbnail(&self, node: u32, entry: super::thumbs::NodeThumbnailEntry) {
        lock(&self.state).node_thumbnails.insert(node, entry);
    }

    /// Forgets the thumbnails of the nodes that are not in `nodes` (they were deleted).
    pub(crate) fn retain_node_thumbnails(&self, nodes: &[u32]) {
        lock(&self.state)
            .node_thumbnails
            .retain(|node, _| nodes.contains(node));
    }

    /// A display-linear frame (a view before output sharpening) with this key, if one is cached.
    pub(crate) fn cached_display(&self, key: &str) -> Option<Arc<super::frame::DisplayFrame>> {
        let mut st = lock(&self.state);
        st.display.as_mut()?.get(&key.to_owned()).cloned()
    }

    /// Keeps a display-linear frame. Only the newest few are worth keeping (a slider drag asks for
    /// the same one again and again), so the budget is that of the finished frames.
    pub(crate) fn store_display(&self, key: String, frame: Arc<super::frame::DisplayFrame>) {
        let bytes = frame.bytes();
        let budget = (self.budget.cpu_bytes / 32) as usize;
        lock(&self.state)
            .display
            .get_or_insert_with(|| ByteLru::new(budget))
            .insert(key, frame, bytes);
    }

    /// The bytes the reduced groups may take. A cache that keeps its images on the device counts
    /// device bytes, and takes at most an eighth of the device's budget as well (the rest is for the
    /// raw words, the working buffers of a render and the other cache).
    fn group_budget(&self, on_device: bool) -> usize {
        self.cache_budget(on_device)
    }

    /// The bytes the tiles of the 100 % view may take (as [`PhotoGraph::group_budget`]).
    fn tile_budget(&self, on_device: bool) -> usize {
        self.cache_budget(on_device)
    }

    /// The bytes the lens's reduced groups may take. They are host images, one for each amount a
    /// slider has passed through, so the budget is that of the finished frames.
    fn lens_group_budget(&self) -> usize {
        (self.budget.cpu_bytes / 32) as usize
    }

    /// The bytes the lens's 512 px tiles may take: a viewport's worth of them for a few settings.
    fn lens_tile_budget(&self) -> usize {
        (self.budget.cpu_bytes / 12) as usize
    }

    /// The bytes the lens's reduced groups may take for an entry that is `backing`: the host's budget
    /// for a host image, a share of the device's (as the raw groups') for an image on the device.
    fn lens_group_budget_for(&self, backing: &Backing) -> usize {
        match backing {
            Backing::Cpu(_) => self.lens_group_budget(),
            Backing::Gpu(_) => self
                .lens_group_budget()
                .min((self.budget.gpu_bytes / 16) as usize),
        }
    }

    /// As [`PhotoGraph::lens_group_budget_for`], for the lens's 512 px tiles.
    fn lens_tile_budget_for(&self, backing: &Backing) -> usize {
        match backing {
            Backing::Cpu(_) => self.lens_tile_budget(),
            Backing::Gpu(_) => self
                .lens_tile_budget()
                .min((self.budget.gpu_bytes / 8) as usize),
        }
    }

    /// As [`PhotoGraph::lens_group_budget_for`], for the field stage's groups.
    fn lens_field_group_budget_for(&self, backing: &Backing) -> usize {
        match backing {
            Backing::Cpu(_) => self.lens_field_group_budget(),
            Backing::Gpu(_) => self
                .lens_field_group_budget()
                .min((self.budget.gpu_bytes / 16) as usize),
        }
    }

    /// As [`PhotoGraph::lens_group_budget_for`], for the field stage's tiles.
    fn lens_field_tile_budget_for(&self, backing: &Backing) -> usize {
        match backing {
            Backing::Cpu(_) => self.lens_field_tile_budget(),
            Backing::Gpu(_) => self
                .lens_field_tile_budget()
                .min((self.budget.gpu_bytes / 8) as usize),
        }
    }

    /// The bytes the field stage's reduced groups may take (as the lens's groups: one for each
    /// Edges and Anamorphic value a slider has passed through).
    fn lens_field_group_budget(&self) -> usize {
        (self.budget.cpu_bytes / 32) as usize
    }

    /// The bytes the field stage's 512 px tiles may take.
    fn lens_field_tile_budget(&self) -> usize {
        (self.budget.cpu_bytes / 12) as usize
    }

    /// The bytes the flare terms of the reduced groups may take (twice the bytes of a group's image:
    /// the terms are `f64`).
    fn lens_flare_group_budget(&self) -> usize {
        (self.budget.cpu_bytes / 16) as usize
    }

    /// The bytes the flare terms of the 512 px tiles may take.
    fn lens_flare_tile_budget(&self) -> usize {
        (self.budget.cpu_bytes / 6) as usize
    }

    fn cache_budget(&self, on_device: bool) -> usize {
        let host = self.budget.cpu_bytes / 6;
        if on_device {
            host.min(self.budget.gpu_bytes / 8) as usize
        } else {
            host as usize
        }
    }
}

struct Inner {
    /// The photo the user is looking at (for [`Renderer::navigate`]).
    current: Mutex<Option<PhotoId>>,
    looks: Arc<dyn LookProvider>,
    /// The options, replaced as a whole when the GPU or the memory budget is attached later
    /// ([`Renderer::set_gpu`], [`Renderer::set_budget`]); readers take the `Arc`.
    options: RwLock<Arc<RenderOptions>>,
    graphs: Mutex<Vec<(PhotoId, Arc<PhotoGraph>)>>,
    /// The detail statistic of the latest thumbnail of each photo (`thumbs.rs`), for the size
    /// estimate of the Export panel. A few bytes per photo, so unlike the graphs it is not capped.
    thumbnail_details: Mutex<HashMap<PhotoId, DetailStat>>,
    /// Photos with an id up to this one belong to a session that was closed (0: none).
    retired_through: AtomicU32,
    /// Photos taken out of the filmstrip while the session goes on ([`Renderer::retire_photos`]); a photo
    /// put back ([`Renderer::unretire_photos`]) leaves the set.
    removed: Mutex<HashSet<PhotoId>>,
    scheduler: JobScheduler,
    ledger: Arc<MemoryLedger>,
    /// A shader of the raw chain failed to compile on this machine: the device does not run the raw
    /// chain for the rest of the process (`docs/17-gpu.md` section 9, "Shader: that kernel family
    /// is off for the process").
    raw_gpu_disabled: AtomicBool,
    /// The losses of devices so far ([`Renderer::reopen_gpu_if_lost`]); held while a device is reopened, so that
    /// requests that meet the loss together open one device.
    reopen: Mutex<ReopenState>,
    /// How many devices the renderer has been given by a reopen; the native viewport compares it to know that the
    /// device it draws with has been replaced ([`Renderer::gpu_generation`]).
    gpu_generation: AtomicU64,
    /// The clock of the two-photo LRU of resident raw words ([`PhotoGraph::resident_tick`]).
    resident_clock: AtomicU64,
    /// The photo the person looked at before the current one: its raw words are the second to go.
    previous: Mutex<Option<PhotoId>>,
    /// A shader of the view stages failed to compile on this machine: the device does not run them
    /// for the rest of the process.
    view_gpu_disabled: AtomicBool,
    /// Face regions a render left unretouched although pixels it was asked for are in them (`Renderer::face_regions_cut`).
    face_regions_cut: std::sync::atomic::AtomicU64,
    /// A shader of the lens kernels failed to compile on this machine: the device does not run the lens
    /// for the rest of the process.
    lens_gpu_disabled: AtomicBool,
    /// Held while a prefetch of raw words counts the photos that are resident and uploads, so that
    /// two prefetches do not both find room for the last place ([`Renderer::prefetch_raw`]).
    prefetch_gate: Mutex<()>,
    /// A shader of the export tail (the sampler, colour, resize, sharpening and C13 kernels as the
    /// tail runs them, and the DNG's device colour stage) failed to compile on this machine: the
    /// device does not run the tail for the rest of the process (`docs/17-gpu.md` section 9,
    /// "Shader: that kernel family is off for the process"). The photo that met the error was already made
    /// again on the CPU; without the flag every later export would try the same shader and fail the
    /// same way before it fell back.
    tail_gpu_disabled: AtomicBool,
    /// The cameras' spectral curves projected on the lens data (`CameraResponse`), by the profile's
    /// curves file; a camera whose curves cannot be read keeps the reason. Read once per camera.
    lens_cameras: Mutex<HashMap<String, Result<CameraResponse, String>>>,
    /// Who hears when the Object encoder starts or stops working for a photo (`Renderer::set_object_listener`).
    object_listener: Mutex<Option<ObjectListener>>,
    /// The renderer that makes SAM's pictures: no graphics device, so the pictures are the CPU reference path's
    /// (`Renderer::object_reference`).
    object_reference: std::sync::OnceLock<Result<Renderer, RenderError>>,
    /// The renderer that makes a strip photo's snapshot for a reference (`docs/34` section 6.4, `Renderer::reference_snapshot`): no
    /// graphics device, the same looks as this one, so the picture is the CPU reference path's and has the photo's own look.
    snapshot_reference: std::sync::OnceLock<Result<Renderer, RenderError>>,
    /// The latest picture SAM and Vision read, with the hash of its key (`Renderer::object_key`): the Object worker and the
    /// Subject and People worker of a photo with rows of both kinds read the same 1024 px picture, made once
    /// (`Renderer::object_picture`). The lock is held while the picture is made, so the second worker waits for the first
    /// and takes its picture.
    object_picture: Mutex<Vec<(u64, Arc<crate::apple_auto::AdvisorPicture>)>>,
    /// How many of those pictures were made (not taken from the slot).
    object_pictures_made: AtomicU64,
    /// Who hears when the Subject and People worker starts or ends its work for a photo
    /// (`Renderer::set_vision_listener`).
    vision_listener: Mutex<Option<vision::VisionListener>>,
    /// Who hears when the depth worker starts or ends its work for a photo (`Renderer::set_depth_listener`).
    depth_listener: Mutex<Option<depth::DepthListener>>,
    /// Who hears when the surface worker starts or ends its work for a photo (`Renderer::set_surface_listener`).
    surface_listener: Mutex<Option<surface::SurfaceListener>>,
    /// Who hears when the removal worker starts or ends its work for a photo (`Renderer::set_removal_listener`).
    removal_listener: Mutex<Option<removal::RemovalListener>>,
    removal_asked_listener: Mutex<Option<removal::RemovalAskedListener>>,
    /// Who hears when the face worker starts or ends its work for a photo (`Renderer::set_faces_listener`).
    faces_listener: Mutex<Option<faces::FacesListener>>,
    /// Who hears when the scene worker starts or ends its work for a photo (`Renderer::set_scene_listener`).
    scene_listener: Mutex<Option<scene::SceneListener>>,
}

/// Who hears when the Object encoder starts or stops working for a photo ([`Renderer::set_object_listener`]).
pub(crate) type ObjectListener = Arc<dyn Fn(PhotoId, super::object::ObjectPhase) + Send + Sync>;

/// Whether the device runs the raw stages that a stage of [`GpuStages`] lets it run, for one photo:
/// the checks [`Job::raw_device`] makes and [`Renderer::raw_on_cpu`] reports, in one place so that
/// the two cannot drift.
enum RawDevice {
    /// The device runs them.
    On(Arc<Gpu>),
    /// There is no device, or the stage is not on.
    Off,
    /// A device error ended the route, for the photo or for the process.
    Ended,
    /// The device is lost.
    Lost(Arc<Gpu>),
}

impl RawDevice {
    /// The checks, in this order, for the options `opts` and the photo's graph (`None` when the photo
    /// has none yet: no device error can have ended its route then).
    fn of(
        opts: &RenderOptions,
        inner: &Inner,
        graph: Option<&PhotoGraph>,
        stage: GpuStages,
    ) -> Self {
        let Some(gpu) = opts.gpu.clone() else {
            return Self::Off;
        };
        if !opts.gpu_stages.contains(stage) {
            return Self::Off;
        }
        if graph.is_some_and(|g| g.raw_gpu_failed.load(Ordering::SeqCst))
            || inner.raw_gpu_disabled.load(Ordering::SeqCst)
        {
            return Self::Ended;
        }
        if gpu.is_lost() {
            return Self::Lost(gpu);
        }
        Self::On(gpu)
    }
}

/// Whether the device runs the demosaic method of `opts`: it runs the adaptive ratio demosaic only
/// (any other is the test switch of [`RenderOptions::demosaic`]), and the CPU runs the raw chain of a
/// render with another.
fn device_runs_demosaic(opts: &RenderOptions) -> bool {
    opts.demosaic == Method::AdaptiveRatio
}

/// Whether the device chain has a kernel for the R6 denoise of `opts` ([`DenoiseMethod::runs_on_device`]).
fn device_runs_denoise(opts: &RenderOptions) -> bool {
    opts.denoise.runs_on_device()
}

/// The render engine (see the module documentation of [`crate::pipeline`]). Cheap to clone.
#[derive(Clone)]
pub struct Renderer {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for Renderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Renderer")
            .field("options", &self.options())
            .finish_non_exhaustive()
    }
}

impl Renderer {
    /// A renderer that takes its looks from `looks`.
    ///
    /// # Errors
    ///
    /// [`RenderError::Thread`] when the operating system cannot start the render thread.
    pub fn new(looks: Arc<dyn LookProvider>, options: RenderOptions) -> Result<Self, RenderError> {
        let scheduler = JobScheduler::new("yellowmoon-render").map_err(|e| {
            tracing::error!(error = %e, "the render thread could not start");
            RenderError::Thread(e.to_string())
        })?;
        let ledger = MemoryLedger::new(options.budget.cpu_bytes);
        let renderer = Self {
            inner: Arc::new(Inner {
                current: Mutex::new(None),
                looks,
                options: RwLock::new(Arc::new(options)),
                graphs: Mutex::new(Vec::new()),
                thumbnail_details: Mutex::new(HashMap::new()),
                retired_through: AtomicU32::new(0),
                removed: Mutex::new(HashSet::new()),
                scheduler,
                ledger,
                raw_gpu_disabled: AtomicBool::new(false),
                reopen: Mutex::new(ReopenState::default()),
                gpu_generation: AtomicU64::new(0),
                resident_clock: AtomicU64::new(0),
                previous: Mutex::new(None),
                view_gpu_disabled: AtomicBool::new(false),
                face_regions_cut: std::sync::atomic::AtomicU64::new(0),
                lens_gpu_disabled: AtomicBool::new(false),
                prefetch_gate: Mutex::new(()),
                tail_gpu_disabled: AtomicBool::new(false),
                lens_cameras: Mutex::new(HashMap::new()),
                object_listener: Mutex::new(None),
                object_reference: std::sync::OnceLock::new(),
                snapshot_reference: std::sync::OnceLock::new(),
                object_picture: Mutex::new(Vec::new()),
                object_pictures_made: AtomicU64::new(0),
                vision_listener: Mutex::new(None),
                depth_listener: Mutex::new(None),
                surface_listener: Mutex::new(None),
                removal_listener: Mutex::new(None),
                removal_asked_listener: Mutex::new(None),
                faces_listener: Mutex::new(None),
                scene_listener: Mutex::new(None),
            }),
        };
        // The graphs' counted caches are given up when a reservation would otherwise be refused.
        let weak = Arc::downgrade(&renderer.inner);
        renderer
            .inner
            .ledger
            .add_reclaimer(Arc::new(move |what| match weak.upgrade() {
                Some(inner) => {
                    Self::reclaim_caches(&inner, what);
                    true
                }
                None => false,
            }));
        Ok(renderer)
    }

    /// Lets go of the caches the ledger counts (raw groups and sigma planes), of the photos other
    /// than `keep` first when `all` is false: what [`MemoryLedger::reserve_reclaiming`] asks for.
    fn reclaim_caches(inner: &Inner, what: crate::scheduler::Reclaim) {
        let graphs: Vec<(PhotoId, Arc<PhotoGraph>)> = lock(&inner.graphs).clone();
        for (id, g) in graphs {
            if what.all || Some(id) != what.keep {
                g.release_counted();
            }
        }
    }

    /// Lets go of every cache the ledger counts, in every photo's graph (a test's way to check that
    /// what is left in the ledger is only what the caches held, and a trim for the shell).
    pub fn release_caches(&self) {
        Self::reclaim_caches(
            &self.inner,
            crate::scheduler::Reclaim {
                all: true,
                keep: None,
            },
        );
    }

    /// Lets go of what the analysis reader keeps (the prepared chain and the sigma plane of the photo the Object Removal analyses read,
    /// in the renderer that has no device): at a memory warning. Returns how many photos had something. Made again by the next
    /// analysis.
    pub fn release_analysis_caches(&self) -> usize {
        let Some(Ok(reference)) = self.inner.object_reference.get() else {
            return 0;
        };
        let n = lock(&reference.inner.graphs).len();
        reference.forget_all();
        for (_, g) in lock(&self.inner.graphs).iter() {
            g.removal.drop_pixels();
        }
        n
    }

    /// Keeps the graph of `keep` in this renderer and drops every other photo's (the analysis reader's: one photo at a time).
    pub(crate) fn keep_only(&self, keep: PhotoId) {
        lock(&self.inner.graphs).retain(|(p, _)| *p == keep);
    }

    /// Lets go of the finished-frame caches of every photo but `keep` (the photo on screen), the ones a memory warning drops
    /// (`docs/26` P4-5): the rendered frames and the display-linear frames, the prepared full-resolution chain with its tiles,
    /// the whole-image levels and the lens tiles. What the person is looking at keeps all of its caches. The raw groups and
    /// the sigma plane, which the ledger counts, are the reclaimers' ([`MemoryLedger::reclaim`](crate::scheduler::MemoryLedger::reclaim)),
    /// so no cache has two ways of being freed. Returns how many photos were trimmed.
    pub fn release_off_screen_frames(&self, keep: Option<PhotoId>) -> usize {
        let graphs: Vec<Arc<PhotoGraph>> = lock(&self.inner.graphs)
            .iter()
            .filter(|(id, _)| Some(*id) != keep)
            .map(|(_, g)| Arc::clone(g))
            .collect();
        for g in &graphs {
            g.release_finished_frames();
        }
        graphs.len()
    }

    /// What a critical memory level adds on the device: the raw words and the kept raster planes of every photo but `keep`,
    /// then the pool's free buffers. A request that is using a photo's words keeps its own reference. Returns the bytes the
    /// pool gave back (0 without a device).
    pub fn trim_gpu(&self, keep: Option<PhotoId>) -> u64 {
        let graphs: Vec<Arc<PhotoGraph>> = lock(&self.inner.graphs)
            .iter()
            .filter(|(id, _)| Some(*id) != keep)
            .map(|(_, g)| Arc::clone(g))
            .collect();
        for g in graphs.iter().filter(|g| g.pins.load(Ordering::SeqCst) == 0) {
            g.drop_resident();
            ym_gpu::kernels::mask_raster::forget_planes_of(g.uid());
        }
        // The pool lives on the device's thread: the trim is a job of its own, at the lowest priority of the viewer's work, and
        // is waited for for a moment at most (a device busy with an export must not hold the caller).
        let Some(gpu) = self.options().gpu.clone() else {
            return 0;
        };
        let job = gpu.scheduler().submit(
            ym_gpu::queue::JobSpec::new(Priority::Thumbnail),
            |ctx, _| ctx.pool().trim(),
        );
        match job.wait_timeout(Duration::from_secs(2)) {
            Some(Ok(bytes)) => bytes,
            _ => 0,
        }
    }

    /// A renderer with only the Neutral look and default options (tests and tools).
    ///
    /// # Errors
    ///
    /// [`RenderError::Thread`] when the operating system cannot start the render thread.
    pub fn neutral_only() -> Result<Self, RenderError> {
        Self::new(
            Arc::new(super::color::NeutralOnly),
            RenderOptions::default(),
        )
    }

    /// The options in force now: what the renderer was made with, with the GPU and the memory
    /// budget it was given since ([`Renderer::set_gpu`], [`Renderer::set_budget`]). A snapshot: it
    /// does not change under the caller.
    #[must_use]
    pub fn options(&self) -> Arc<RenderOptions> {
        Arc::clone(
            &self
                .inner
                .options
                .read()
                .unwrap_or_else(PoisonError::into_inner),
        )
    }

    /// Replaces the options with a copy changed by `change`.
    fn update_options(&self, change: impl FnOnce(&mut RenderOptions)) {
        let mut options = self
            .inner
            .options
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let mut next = (**options).clone();
        change(&mut next);
        *options = Arc::new(next);
    }

    /// Gives the renderer a GPU (or takes it away with `None`) and the stages it may run. `ym`
    /// opens the device in the background while photos decode and calls this before it queues
    /// the export, so that an export is wholly on the device or wholly on the CPU: it is for the
    /// start of a run, not for the middle of a render: a render that is running reads the options
    /// again at each stage ([`Renderer::options`] is a snapshot of the moment it is called), so one
    /// that straddles the call may see the device from the next stage on.
    pub fn set_gpu(&self, gpu: Option<Arc<Gpu>>, stages: GpuStages) {
        self.update_options(|o| {
            o.gpu = gpu;
            o.gpu_stages = stages;
        });
    }

    /// How many times a lost device has been replaced ([`Renderer::reopen_gpu_if_lost`]). A consumer that holds the
    /// device (the native viewport draws with it) reads the current one from [`Renderer::options`] when this changes.
    #[must_use]
    pub fn gpu_generation(&self) -> u64 {
        self.inner.gpu_generation.load(Ordering::SeqCst)
    }

    /// Sets how a lost device is replaced (`None`: never). For the start of a run, like [`Renderer::set_gpu`].
    pub fn set_gpu_reopener(&self, reopener: Option<GpuReopener>) {
        self.update_options(|o| o.gpu_reopener = reopener);
    }

    /// Replaces the renderer's device when it is lost (or tainted: results of such a device are void) and a
    /// [`GpuReopener`] is set; called when a request starts, so a request never begins on a device it can see is
    /// gone. A new device is opened, and what belonged to the old one is dropped: the photo graphs with their caches of
    /// device images, their resident raw words and their per-photo "the device failed" marks (the old device's
    /// kernels, tables, raster planes and pool go with its last reference). The process-wide marks of a shader that
    /// would not compile stay: a new device compiles the same source. Requests already running keep the options they
    /// began with and finish on the old device or fall back, as before.
    ///
    /// Back-off: a device counts as lost once; after [`REOPEN_MAX_LOSSES`] losses within [`REOPEN_WINDOW`] the
    /// renderer stays on the CPU (the pill and the notes say so as for any lost device) until the window has passed,
    /// and a reopen that failed is not tried again for a few seconds. Logs once per reopen.
    pub fn reopen_gpu_if_lost(&self) {
        let opts = self.options();
        let (Some(old), Some(reopen)) = (opts.gpu.clone(), opts.gpu_reopener.clone()) else {
            return;
        };
        if !old.is_lost() {
            return;
        }
        let mut st = lock(&self.inner.reopen);
        // Another request may have replaced the device while this one waited for the lock.
        if !self
            .options()
            .gpu
            .as_ref()
            .is_some_and(|g| Arc::ptr_eq(g, &old))
        {
            return;
        }
        let now = Instant::now();
        if !st
            .counted
            .as_ref()
            .is_some_and(|w| Weak::ptr_eq(w, &Arc::downgrade(&old)))
        {
            st.losses.push_back(now);
            st.counted = Some(Arc::downgrade(&old));
            tracing::warn!(
                reason = old.lost_reason().unwrap_or_default(),
                "the graphics device was lost"
            );
        }
        while st
            .losses
            .front()
            .is_some_and(|t| now.duration_since(*t) > REOPEN_WINDOW)
        {
            st.losses.pop_front();
        }
        if st.losses.len() >= REOPEN_MAX_LOSSES {
            if !st.gave_up_logged {
                st.gave_up_logged = true;
                tracing::warn!(
                    losses = st.losses.len(),
                    "the graphics device was lost {REOPEN_MAX_LOSSES} times within a minute; the CPU renders until it has been quiet for a minute"
                );
            }
            return;
        }
        if st
            .failed_at
            .is_some_and(|t| now.duration_since(t) < REOPEN_RETRY_AFTER)
        {
            return;
        }
        match (reopen.0)() {
            Ok(new) => {
                st.failed_at = None;
                st.gave_up_logged = false;
                self.update_options(|o| o.gpu = Some(new.clone()));
                // Graphs hold images and kernels' tables on the old device and marks that the old device failed.
                lock(&self.inner.graphs).clear();
                self.inner.gpu_generation.fetch_add(1, Ordering::SeqCst);
                tracing::info!(adapter = %new.info().name, "the graphics device was reopened");
            }
            Err(reason) => {
                st.failed_at = Some(now);
                tracing::warn!(%reason, "the graphics device could not be reopened; the CPU renders");
            }
        }
    }

    /// Makes a device error a failure of the photo (`GpuPolicy::Require`) or a fall-back to the CPU
    /// (every other policy). Like [`set_gpu`](Self::set_gpu) it is for the start of a run.
    pub fn set_gpu_strict(&self, strict: bool) {
        self.update_options(|o| o.gpu_strict = strict);
    }

    /// Cancels the queued GPU jobs of the viewport and tile renders of `left`, the photo the person
    /// moved away from, and sets the token of the one that runs. Without it a queued job keeps the
    /// photo's decoded mosaic alive behind it until it is popped. Thumbnail and export jobs of the
    /// device are untouched (`Scheduler::cancel_navigation`). Returns how many were cancelled.
    pub(crate) fn cancel_gpu_navigation(&self, left: PhotoId) -> usize {
        self.options().gpu.as_ref().map_or(0, |g| {
            g.scheduler().cancel_navigation(Some(u64::from(left.0)))
        })
    }

    /// Changes the memory budget: the ledger of full-resolution renders follows at once, graphs
    /// made from now on get the new figures (a graph keeps the budget it was made with). The
    /// unified-memory rule lowers the CPU budget when the device turns out to share the RAM
    /// ([`MemoryBudget::for_unified_memory`]).
    pub fn set_budget(&self, budget: MemoryBudget) {
        self.inner.ledger.set_budget(budget.cpu_bytes);
        self.update_options(|o| o.budget = budget);
    }

    /// The job scheduler (priorities, navigation).
    #[must_use]
    pub fn scheduler(&self) -> &JobScheduler {
        &self.inner.scheduler
    }

    /// The memory ledger of full-resolution jobs.
    #[must_use]
    pub fn ledger(&self) -> &Arc<MemoryLedger> {
        &self.inner.ledger
    }

    /// Where looks come from.
    #[must_use]
    pub fn looks(&self) -> &Arc<dyn LookProvider> {
        &self.inner.looks
    }

    /// The GPU in use, if any.
    #[must_use]
    pub fn gpu_info(&self) -> Option<GpuInfo> {
        self.options().gpu.as_ref().map(|g| g.info().clone())
    }

    /// Whether a render of the photo runs its raw chain on the CPU: no device, `GpuStages::RAW_CHAIN`
    /// off, a device error ended the route for the photo or for the process, the device is lost, or
    /// the demosaic method is not the one the device runs. The same checks as the route of a render
    /// that starts now (a render already running keeps the options it began with); asking makes no
    /// graph for the photo and changes nothing. The app's viewport says "Rendering on the CPU" from it,
    /// since such a frame, or the full-resolution tiles a zoom needs, can take seconds.
    #[must_use]
    pub fn raw_on_cpu(&self, id: PhotoId) -> bool {
        let opts = self.options();
        let graph = self.existing_graph(id);
        let on_device = matches!(
            RawDevice::of(&opts, &self.inner, graph.as_deref(), GpuStages::RAW_CHAIN),
            RawDevice::On(_)
        );
        // The view stages too: a device error on a view ends the device route of the photo's views
        // (`Job::view_gpu_failed`), and a shader that fails ends it for the process. Those frames are the CPU's.
        let views_on_cpu = graph
            .as_deref()
            .is_some_and(|g| g.view_gpu_failed.load(Ordering::SeqCst))
            || self.inner.view_gpu_disabled.load(Ordering::SeqCst);
        !on_device || !device_runs_demosaic(&opts) || !device_runs_denoise(&opts) || views_on_cpu
    }

    /// Whether the viewport's next frame of the photo is expected to be the CPU's: [`Renderer::raw_on_cpu`], or the last
    /// viewport frame was made by the CPU after the device refused it (a check of ours, a buffer that did not fit: the route
    /// stays open and the device is tried again, but until a frame comes from the device the viewport says "Rendering on
    /// the CPU" from the start of each round, not only after the CPU frame is back). Asking makes no graph and changes
    /// nothing.
    #[must_use]
    pub fn views_on_cpu(&self, id: PhotoId) -> bool {
        self.raw_on_cpu(id)
            || self
                .existing_graph(id)
                .is_some_and(|g| g.view_refused_last.load(Ordering::SeqCst))
    }

    /// Whether the core is making a raster mask of these settings for the first time (`docs/23` section 7.6): the
    /// photo's first blur map for a Background row with the eye on (made by the round that starts now), or the Subject
    /// and People masks or the depth map that the background workers are making for a row with the eye on
    /// (`viewport_busy.finding`).
    /// The app says "Finding…" under the rows meanwhile. Asking makes no graph and changes nothing.
    #[must_use]
    pub fn finding_masks(&self, id: PhotoId, settings: &crate::settings::DevelopSettings) -> bool {
        (has_background_row(settings)
            && self
                .existing_graph(id)
                .is_none_or(|g| lock(&g.state).blur.is_none()))
            || (!crate::pipeline::color::vision_kinds(settings).is_empty()
                && self.vision_working(id))
            || (crate::pipeline::color::has_depth_row(settings) && self.depth_working(id))
            || (crate::pipeline::color::has_face_node(settings) && self.faces_working(id))
            || (crate::pipeline::color::surface_wanted(settings, false) && self.surface_working(id))
            || (crate::pipeline::color::removal_wanted(settings) && self.removal_working(id))
    }

    /// The graph of a photo, made on first use. The least recently used graphs beyond
    /// [`MemoryBudget::max_photos`] are dropped, except the graph of the photo being looked at
    /// ([`Renderer::navigate`]): the thumbnails of a folder that is still developing touch every
    /// photo in turn and would otherwise push the current photo's images out one thumbnail at a
    /// time.
    #[must_use]
    pub fn graph(&self, id: PhotoId) -> Arc<PhotoGraph> {
        let mut graphs = lock(&self.inner.graphs);
        if let Some(i) = graphs.iter().position(|(p, _)| *p == id) {
            let e = graphs.remove(i);
            graphs.push(e);
        } else {
            let g = Arc::new(PhotoGraph::new(
                id,
                self.options().budget,
                Arc::clone(&self.inner.ledger),
            ));
            graphs.push((id, g));
        }
        let max = self.options().budget.max_photos.max(1);
        if graphs.len() > max {
            let current = *lock(&self.inner.current);
            while graphs.len() > max {
                // The oldest graph that is neither the one asked for (the last) nor the current.
                let last = graphs.len() - 1;
                let Some(victim) = graphs[..last].iter().position(|(p, _)| Some(*p) != current)
                else {
                    break;
                };
                graphs.remove(victim);
            }
        }
        Arc::clone(&graphs[graphs.len() - 1].1)
    }

    /// Records the photo being looked at and returns the one it replaced, when that was another.
    pub(crate) fn note_current(&self, photo: PhotoId) -> Option<PhotoId> {
        let old = lock(&self.inner.current).replace(photo);
        if let Some(left) = old.filter(|o| *o != photo) {
            *lock(&self.inner.previous) = Some(left);
        }
        // The photo left and the photo arrived are the two the device keeps raw words for; any other
        // photo's words (a thumbnail's) are let go now.
        for id in old.into_iter().chain([photo]) {
            if let Some(g) = self.existing_graph(id) {
                self.touch_resident(&g);
            }
        }
        self.trim_resident(RESIDENT_PHOTOS);
        old.filter(|o| *o != photo)
    }

    /// Whether `id` is the photo being looked at or the one looked at before it: the two whose raw
    /// words the device keeps whatever else is uploaded.
    fn is_protected(&self, id: PhotoId) -> bool {
        Some(id) == *lock(&self.inner.current) || Some(id) == *lock(&self.inner.previous)
    }

    /// Marks the photo's raw words as the most recently used.
    fn touch_resident(&self, g: &PhotoGraph) {
        let tick = self.inner.resident_clock.fetch_add(1, Ordering::SeqCst) + 1;
        g.resident_tick.store(tick, Ordering::SeqCst);
    }

    /// Lets go of the raw words of every photo but the `keep` most recently used ones. The photo being
    /// looked at ([`Renderer::navigate`]) counts as the most recent, the one before it as the next. The device frees nothing at once
    /// (the buffers go back to its pool, which gives them to the next allocation or trims them under
    /// pressure).
    pub(crate) fn trim_resident(&self, keep: usize) {
        let graphs: Vec<Arc<PhotoGraph>> = lock(&self.inner.graphs)
            .iter()
            .map(|(_, g)| Arc::clone(g))
            .collect();
        let current = *lock(&self.inner.current);
        let previous = *lock(&self.inner.previous);
        let mut held: Vec<(u64, Arc<PhotoGraph>)> = graphs
            .into_iter()
            .filter(|g| g.pins.load(Ordering::SeqCst) == 0 && g.resident().is_some())
            .map(|g| {
                // The photo looked at and the one looked at before it come first, whatever the
                // thumbnails of a folder have touched since.
                let tick = if Some(g.id) == current {
                    u64::MAX
                } else if Some(g.id) == previous {
                    u64::MAX - 1
                } else {
                    g.resident_tick.load(Ordering::SeqCst)
                };
                (tick, g)
            })
            .collect();
        held.sort_by_key(|(tick, _)| std::cmp::Reverse(*tick));
        for (_, g) in held.into_iter().skip(keep) {
            g.drop_resident();
        }
    }

    /// Whether a shader of the export tail failed to compile on this machine, and the device does
    /// not run the tail for the rest of the process (see [`Renderer::export_tail_enabled`]).
    #[must_use]
    pub fn export_tail_disabled(&self) -> bool {
        self.inner.tail_gpu_disabled.load(Ordering::SeqCst)
    }

    /// Switches the export tail off for the process: `error` is a shader failure of one of its
    /// kernels. Any other error is a property of the export (a buffer that does not fit, a device
    /// that was lost), not of the machine, and leaves the tail on.
    pub(crate) fn note_export_tail_error(&self, error: &GpuError) {
        if matches!(error, GpuError::Shader(_)) {
            tracing::warn!(error = %error, "a shader of the export tail failed; the device does not run it again in this process");
            self.inner.tail_gpu_disabled.store(true, Ordering::SeqCst);
        }
    }

    /// Puts the raw words of `src` on the device ahead of the person getting there (the neighbours of
    /// the photo being looked at), as a job of [`Priority::Thumbnail`], so that the first frame of the
    /// photo does not wait for the upload. A prefetch never makes room: it uploads only while fewer
    /// than [`RESIDENT_PHOTOS`] photos have their words on the device, so that the photo being
    /// looked at and the one before it keep theirs and at most two are ever uploaded.
    ///
    /// Best effort: no device, the raw front off, a camera-processed file, a failed upload and a
    /// strict policy's refusal are all [`RawPrefetch::Skipped`] (the frame that needs the words
    /// uploads them itself, and reports any error).
    ///
    /// # Errors
    ///
    /// [`RenderError::Cancelled`] when `cancel` was set or the photo belongs to a closed session;
    /// [`RenderError::Image`] for a mosaic that cannot be cut.
    pub fn prefetch_raw(
        &self,
        src: &PhotoSource,
        cancel: &CancelToken,
    ) -> Result<RawPrefetch, RenderError> {
        let mut job = Job::new(self, src, cancel)?;
        job.gpu_priority = Priority::Thumbnail;
        let Ok(Some(gpu)) = job.raw_device(GpuStages::RAW_FRONT) else {
            return Ok(RawPrefetch::Skipped);
        };
        if job.g.resident().is_some() {
            self.touch_resident(&job.g);
            return Ok(RawPrefetch::Resident);
        }
        let _gate = lock(&self.inner.prefetch_gate);
        if self.resident_photos() >= RESIDENT_PHOTOS {
            return Ok(RawPrefetch::Skipped);
        }
        let frame = job.frame()?;
        if frame.reduced || frame.beyond.is_some() {
            return Ok(RawPrefetch::Skipped);
        }
        let route = job.device_route(gpu);
        match job.resident(&route, &frame) {
            Ok(_) => Ok(RawPrefetch::Uploaded),
            Err(GpuError::Cancelled) => Err(RenderError::Cancelled),
            Err(e) => {
                tracing::debug!(error = %e, "the raw words of a neighbour could not be prefetched");
                Ok(RawPrefetch::Skipped)
            }
        }
    }

    /// Queues [`Renderer::prefetch_raw`] at [`Priority::Thumbnail`]. Moving on to another photo does
    /// not cancel it (the photo it loads is likely the next one).
    #[must_use]
    pub fn spawn_raw_prefetch(
        &self,
        src: PhotoSource,
    ) -> JobHandle<Result<RawPrefetch, RenderError>> {
        let r = self.clone();
        let id = src.id;
        self.scheduler()
            .submit(Priority::Thumbnail, Some(id), move |token| {
                r.prefetch_raw(&src, token)
            })
    }

    /// How many photos have their raw words on the device.
    #[must_use]
    pub fn resident_photos(&self) -> usize {
        lock(&self.inner.graphs)
            .iter()
            .filter(|(_, g)| g.resident().is_some())
            .count()
    }

    /// The graph of a photo if it has one (without making one).
    pub(crate) fn existing_graph(&self, id: PhotoId) -> Option<Arc<PhotoGraph>> {
        lock(&self.inner.graphs)
            .iter()
            .find(|(p, _)| *p == id)
            .map(|(_, g)| Arc::clone(g))
    }

    /// Forgets a photo's caches (it was closed).
    pub fn forget(&self, id: PhotoId) {
        lock(&self.inner.graphs).retain(|(p, _)| *p != id);
        lock(&self.inner.thumbnail_details).remove(&id);
        lock(&self.inner.object_picture).clear();
    }

    /// The slot that keeps the latest picture SAM and Vision read (`Renderer::object_picture`), locked.
    pub(super) fn object_picture_slot(
        &self,
    ) -> std::sync::MutexGuard<'_, Vec<(u64, Arc<crate::apple_auto::AdvisorPicture>)>> {
        lock(&self.inner.object_picture)
    }

    pub(super) fn count_object_picture(&self) {
        self.inner
            .object_pictures_made
            .fetch_add(1, Ordering::Relaxed);
    }

    /// How many pictures for SAM and Vision this renderer has made, not counting the ones taken from the latest (a test's
    /// check that a photo with Object and Subject rows makes its picture once).
    #[must_use]
    pub fn object_pictures_made(&self) -> u64 {
        self.inner.object_pictures_made.load(Ordering::Relaxed)
    }

    /// Forgets everything (the session closed).
    pub fn forget_all(&self) {
        lock(&self.inner.graphs).clear();
        lock(&self.inner.thumbnail_details).clear();
        lock(&self.inner.object_picture).clear();
    }

    /// The detail statistic of the latest thumbnail rendered for a photo
    /// ([`Renderer::thumbnail_png`]: the photo as it is developed now, at most 240 px, in sRGB),
    /// `None` while the photo has no thumbnail (or one too small to measure). The Export panel's
    /// size estimate reads it (`docs/09` Size estimate). A thumbnail of a look tile does not
    /// count: it is the photo through another look.
    #[must_use]
    pub fn thumbnail_detail(&self, id: PhotoId) -> Option<DetailStat> {
        lock(&self.inner.thumbnail_details).get(&id).copied()
    }

    /// Records the statistic of a photo's new thumbnail. A thumbnail too small to measure removes
    /// the old figure, which belongs to a different picture. A photo of a closed session is not
    /// recorded.
    pub(crate) fn note_thumbnail_detail(&self, id: PhotoId, detail: Option<DetailStat>) {
        let mut details = lock(&self.inner.thumbnail_details);
        // Checked under the lock: `retire_through` marks the photos retired and then clears the map
        // under the same lock, so a thumbnail that finishes while the session closes either sees
        // the mark or is cleared after it, and never leaves a figure behind.
        if self.is_retired(id) {
            return;
        }
        match detail {
            Some(d) => {
                details.insert(id, d);
            }
            None => {
                details.remove(&id);
            }
        }
    }

    /// The session closed: forgets every photo's caches, as [`Renderer::forget_all`] does, and
    /// from now on refuses viewport, tile, thumbnail, histogram and readout requests for the
    /// photos up to `last`, the highest id the closed session handed out (ids keep counting across
    /// sessions, so a photo of the next session is above it). A request that was still on its way
    /// when the session closed (a command that had read the photo before the close and queued its
    /// job after the scheduler's cancel) would otherwise run, and make the caches of a photo that
    /// is gone. **Full-resolution renders for exports are not refused**: they hold their own
    /// snapshots and go on after the close (`docs/11`).
    pub fn retire_through(&self, last: PhotoId) {
        self.inner
            .retired_through
            .fetch_max(last.0, Ordering::SeqCst);
        // Every id up to `last` is refused now; the single ones set aside by a removal are included.
        lock(&self.inner.removed).clear();
        self.forget_all();
    }

    /// Photos were taken out of the session while it goes on (Remove from filmstrip): refuses viewport, tile, thumbnail,
    /// histogram and readout requests for them from now on ([`Renderer::is_retired`]), cancels the ones queued or running
    /// (device jobs included), forgets what the renderer cached for them and lets go of the photo being looked at when it is
    /// one of them. A request that was still on its way (a command that read its photo before the removal and queues its
    /// job after the cancel) is refused as cancelled, so nothing is cached for a photo that is gone. **Full-resolution
    /// renders for exports are not touched**: they hold their own snapshots and finish the photos the export was started
    /// with ([`Renderer::retire_through`] does the same for a closed session). [`Renderer::unretire_photos`] undoes it.
    pub fn retire_photos(&self, ids: &[PhotoId]) {
        if ids.is_empty() {
            return;
        }
        lock(&self.inner.removed).extend(ids.iter().copied());
        // Marked first, cancelled after: a request that gets past the cancel meets the mark.
        self.scheduler().cancel_photos(ids);
        if let Some(gpu) = self.options().gpu.clone() {
            let owners: Vec<u64> = ids.iter().map(|id| u64::from(id.0)).collect();
            gpu.scheduler().cancel_owners(&owners);
        }
        for id in ids {
            self.forget(*id);
        }
        for slot in [&self.inner.current, &self.inner.previous] {
            let mut slot = lock(slot);
            if slot.is_some_and(|p| ids.contains(&p)) {
                *slot = None;
            }
        }
    }

    /// Photos put back into the session (Undo of a removal): requests for them are served again.
    pub fn unretire_photos(&self, ids: &[PhotoId]) {
        lock(&self.inner.removed).retain(|id| !ids.contains(id));
    }

    /// Whether a photo belongs to a session that was closed ([`Renderer::retire_through`]) or was taken out of the
    /// filmstrip ([`Renderer::retire_photos`]).
    #[must_use]
    pub fn is_retired(&self, id: PhotoId) -> bool {
        id.0 <= self.inner.retired_through.load(Ordering::SeqCst)
            || lock(&self.inner.removed).contains(&id)
    }

    /// The runs of a photo's graph so far (zero for a photo with no graph).
    #[must_use]
    pub fn counters(&self, id: PhotoId) -> StageRuns {
        lock(&self.inner.graphs)
            .iter()
            .find(|(p, _)| *p == id)
            .map(|(_, g)| g.counters())
            .unwrap_or_default()
    }

    /// Bytes held by all graphs.
    #[must_use]
    pub fn cached_bytes(&self) -> usize {
        lock(&self.inner.graphs)
            .iter()
            .map(|(_, g)| g.bytes())
            .sum()
    }

    /// The `render_stats` of the last frame rendered for a photo.
    #[must_use]
    pub fn last_stats(&self, id: PhotoId) -> Option<RenderStats> {
        let g = lock(&self.inner.graphs)
            .iter()
            .find(|(p, _)| *p == id)
            .map(|(_, g)| Arc::clone(g))?;
        lock(&g.state).stats
    }

    pub(crate) fn note_stats(&self, id: PhotoId, stats: RenderStats) {
        if self.is_retired(id) {
            return;
        }
        let g = self.graph(id);
        lock(&g.state).stats = Some(stats);
    }
}

/// The stages of a viewport frame, a thumbnail or a look tile that can run on the device: the
/// geometry sampler, the colour chain, output sharpening and C13.
pub(crate) const VIEW_STAGES: [GpuStages; 4] = [
    GpuStages::SAMPLER,
    GpuStages::COLOR,
    GpuStages::OUTPUT_SHARPEN,
    GpuStages::ENCODE,
];

/// The device a request runs its view stages on and the stages it may run there
/// ([`Job::view_gpu`]).
#[derive(Clone)]
pub(crate) struct ViewGpu {
    /// The device.
    pub gpu: Arc<Gpu>,
    /// Which view stages it runs: a non-empty subset of [`VIEW_STAGES`].
    pub stages: GpuStages,
}

/// What a cache of the raw group holds for one key (`docs/17-gpu.md` section 3): a host image, or the
/// buffers the device made it in, which stay on the device for the sampler to read.
///
/// An entry is one or the other and never both: a consumer that needs host pixels (the CPU colour
/// pass, a fall-back after a device error) reads the device's back and the entry becomes a host one
/// ([`Job::group`]), so the cache's byte count is the memory the entry takes where it is.
#[derive(Clone)]
pub(crate) enum Backing {
    /// A host image.
    Cpu(Arc<RgbImage>),
    /// Device buffers, in pieces.
    Gpu(Arc<ResidentImage>),
}

impl Backing {
    /// Bytes the entry takes, where it is.
    fn bytes(&self) -> usize {
        match self {
            Self::Cpu(image) => image.data.len() * 4,
            Self::Gpu(resident) => resident.device_bytes(),
        }
    }

    /// Width and height of the image in pixels.
    pub(crate) fn size(&self) -> (usize, usize) {
        match self {
            Self::Cpu(image) => (image.width, image.height),
            Self::Gpu(resident) => (resident.width, resident.height),
        }
    }
}

/// An image of the raw group (three planes of camera RGB) on the device: the bands of a reduced group,
/// or a tile of the full-resolution group.
pub(crate) struct ResidentImage {
    pieces: Vec<Piece>,
    width: usize,
    height: usize,
    /// The device the buffers belong to. A reader on another device (the renderer was given a new one)
    /// reads the host copy instead.
    gpu: Weak<Gpu>,
}

impl ResidentImage {
    /// The bands of a group made on `gpu`.
    fn of_bands(bands: &RowBands, gpu: &Arc<Gpu>) -> Self {
        Self {
            pieces: bands.pieces(),
            width: bands.width,
            height: bands.height,
            gpu: Arc::downgrade(gpu),
        }
    }

    /// An image made of `pieces` (they do not overlap and cover `width x height`) on `gpu`.
    fn of_pieces(pieces: Vec<Piece>, width: usize, height: usize, gpu: &Arc<Gpu>) -> Self {
        Self {
            pieces,
            width,
            height,
            gpu: Arc::downgrade(gpu),
        }
    }

    /// A tile made on `gpu`.
    fn of_tile(image: Arc<GpuImage>, gpu: &Arc<Gpu>) -> Self {
        Self {
            width: image.width,
            height: image.height,
            pieces: vec![Piece { at: (0, 0), image }],
            gpu: Arc::downgrade(gpu),
        }
    }

    /// The buffers, with the place of each in the image.
    pub(crate) fn pieces(&self) -> &[Piece] {
        &self.pieces
    }

    /// Whether the buffers are on this device.
    pub(crate) fn is_on(&self, gpu: &Weak<Gpu>) -> bool {
        Weak::ptr_eq(&self.gpu, gpu)
    }

    fn device_bytes(&self) -> usize {
        self.pieces
            .iter()
            .map(|p| p.image.byte_len() as usize)
            .sum()
    }

    /// Reads the image back (a job on the device thread).
    fn read(&self, ctx: &GpuContext) -> Result<RgbImage, GpuError> {
        let (w, h) = (self.width, self.height);
        let mut out = RgbImage::new(w, h);
        for p in &self.pieces {
            let (pw, ph) = (p.image.width, p.image.height);
            let part = p.image.read(ctx)?;
            for c in 0..3 {
                for y in 0..ph {
                    let dst = c * w * h + (p.at.1 + y) * w + p.at.0;
                    let src = c * pw * ph + y * pw;
                    out.data[dst..dst + pw].copy_from_slice(&part[src..src + pw]);
                }
            }
        }
        Ok(out)
    }
}

/// Where a cached image came from: the key to find it again by, and the way to make it on the host
/// when the device cannot hand it over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PartSource {
    /// The raw group at 1/k.
    Group(usize),
    /// The tile `(tx, ty)` of the full-resolution group.
    Tile(usize, usize),
    /// The raw group at 1/k after the lens (`lens_groups`).
    LensGroup(usize),
    /// The tile `(tx, ty)` of the full-resolution group after the lens (`lens_tiles`).
    LensTile(usize, usize),
}

/// A cached image on the device and its place in the buffer a view samples from.
#[derive(Clone)]
pub(crate) struct ResidentPart {
    pub image: Arc<ResidentImage>,
    /// Column and row of the image's first pixel in the buffer.
    pub at: (usize, usize),
    pub source: PartSource,
}

/// The pixels a view samples from.
#[derive(Clone)]
pub(crate) enum Pixels {
    /// A host image; its pixel (0, 0) is the view's `origin`.
    Host(Arc<RgbImage>),
    /// Images on the device that together cover `rect` (buffer pixels) and may reach beyond it.
    Resident {
        parts: Vec<ResidentPart>,
        rect: Rect,
    },
}

impl Pixels {
    /// The rectangle of the buffer the pixels cover, `origin` being where a host image's first pixel
    /// is (the device's pieces know their own place).
    pub(crate) fn rect(&self, origin: (usize, usize)) -> Rect {
        match self {
            Self::Host(image) => Rect::new(origin.0, origin.1, image.width, image.height),
            Self::Resident { rect, .. } => *rect,
        }
    }
}

/// A tile of the full-resolution raw group: the host's image, or one the device made and left where it
/// is (`docs/17-gpu.md` section 3), for the stages that follow on the device to read.
pub enum TileImage {
    /// Camera RGB on the host.
    Host(RgbImage),
    /// Camera RGB on the device, three planes. The buffers go back to the device's pool when the
    /// last owner lets go.
    Device(Arc<GpuImage>),
}

/// One request: the renderer, the photo's graph, the settings snapshot and the bookkeeping.
pub(crate) struct Job<'a> {
    pub r: &'a Renderer,
    pub g: Arc<PhotoGraph>,
    pub src: &'a PhotoSource,
    pub cancel: &'a CancelToken,
    pub runs: StageRuns,
    pub timings: StageTimings,
    pub notes: Vec<String>,
    /// A device error made the CPU do work of this request ([`RenderReport::device_refused`]).
    device_refused: bool,
    /// The first reason the CPU took over ([`RenderReport::cpu_reason`]).
    cpu_reason: Option<String>,
    /// The planner found no cut ([`RenderReport::cut_refused`]).
    pub(crate) cut_refused: bool,
    /// The view of this request shows something beside the final image, so its grids are cut to it
    /// ([`Grid::cut_to`](super::geometry::Grid::cut_to)). It is set for the whole view, before it is
    /// banded or grown, and stays unset for a view that lies on the final image: the stages of such a
    /// view read what lies around it (the output sharpening at a view's edge).
    pub(crate) cut_to_image: bool,
    started: Instant,
    params: Option<RawParams>,
    /// The decoded area of this request (see [`Job::frame`]).
    frame: Option<Arc<FrameData>>,
    /// A full-resolution chain built for this request only (`keep = false`), so that a render
    /// that works tile by tile prepares it once.
    transient_full: Option<(RawParamsKey, Arc<FullChain>)>,
    /// The chain of this request is kept in the photo's graph (counted in the ledger) though the region is read in one call: the
    /// analysis reader's, so that the next pass does not prepare it again ([`Job::keeping_chain`]).
    keep_chain: bool,
    /// The options of the moment the request began. A render reads them from here and not from
    /// [`Renderer::options`] again, so a device attached while an export runs ([`Renderer::set_gpu`])
    /// cannot put the tiles of one export on two devices.
    opts: Arc<RenderOptions>,
    /// The priority of the device jobs of this request. Every job of one request has the same
    /// priority (an export `Export`, any other request `Viewport` unless the caller says), so that
    /// cancelling a photo's navigation jobs reaches all of the request's queued jobs or none.
    gpu_priority: Priority,
    /// An export restarts the whole photo on the CPU after a device error, instead of finishing the
    /// tiles that are left on the CPU (never a mix of devices in one export, `docs/17-gpu.md` section 9).
    restartable: bool,
    /// This request waits for the detector masks its rows need (Subject, People and Object) and makes them when the photo has
    /// none, as an export does, but changes nothing else: the device is not restarted on the CPU, a failed request is not an error
    /// of the picture, and the priority stays the caller's ([`Job::with_masks_made`]).
    wait_for_masks: bool,
    /// The device error that asked for such a restart ([`Job::take_gpu_restart`]).
    restart: Option<String>,
    /// A restart on the CPU was taken ([`Job::take_gpu_restart`]): this request's picture is the
    /// CPU's, made again after a device error ([`Job::gpu_restarted`]).
    gpu_restarted: bool,
    /// Where the raw stages ran, per range, for the tiles of this request.
    raw_ranges: Vec<RangeDevice>,
    /// Whether R8 capture sharpening runs for this request. Off for the renders of a DNG, which
    /// carries no sharpening ([`Job::without_capture_sharpening`]).
    capture_sharpening: bool,
    /// The photo's raw words could not be put on the device for this request: its tiles run R6..R8
    /// behind the CPU's front ([`DEVICE_RANGE`]) from the first one to the last, never a mix.
    front_failed: bool,
    /// This request pins the photo's raw words on the device while it lives ([`Job::for_export`]).
    pinned: bool,
    /// The photo's lens for this request ([`Job::lens_ctx`]); `Some(None)` is known to be none.
    lens: Option<Option<Arc<lens::LensCtx>>>,
    /// What the lens's planes say about the bokeh, once this request has used or made them.
    lens_report: Option<ReshapeReport>,
    /// The planes an export made for itself from the CPU reference group (`lens::planes`): the
    /// graph's cache is the viewer's, and an export must not depend on what the viewer's device made.
    lens_job_planes: Option<Arc<LensPlanes>>,
    /// The blur map an export made for itself from the CPU reference group (as `lens_job_planes`).
    blur_job: Option<Arc<background::BlurEntry>>,
    /// What the device holds of the lens for an export's request (an export keeps its own, as it keeps its
    /// own planes): `lens::LensDevice`.
    lens_job_device: Option<lens::LensDevice>,
    /// The mask view of a viewport frame ([`Job::with_mask_view`]) and the grade plan that ends at the node's
    /// mask, once the frame has asked for it ([`Job::mask_grade`]).
    mask: Option<(MaskView, Option<Arc<GradePlan>>)>,
    /// Show skin areas (`docs/27` S-11c): the face (1-based) and the analysis it is drawn from, once
    /// [`Job::prepare_mask_view`] has found them. The frame is the photo as it is, with the areas tinted on it.
    face_view: Option<(u32, Arc<faces::FaceEntry>)>,
    /// What this request found out about the photo's Object rows (`object::JobObjects`).
    object: object::JobObjects,
    /// What this request found out about the photo's Subject and People rows (`vision::JobVision`).
    vision: vision::JobVision,
    /// What this request found out about the photo's Depth rows (`depth::JobDepth`).
    depth: depth::JobDepth,
    /// What this request found out about the photo's Relight nodes (`surface::JobSurface`).
    surface: surface::JobSurface,
    /// What this request found out about the photo's Face Refinement nodes (`faces::JobFaces`).
    faces: faces::JobFaces,
}

impl Drop for Job<'_> {
    /// An export lets go of the photo's raw words when it is done (a batch of exports would
    /// otherwise leave the words of two photos on the device behind it), unless another export is
    /// still rendering the photo or the photo is the one being looked at: the person goes on
    /// editing it.
    fn drop(&mut self) {
        let was_export = self.pinned;
        self.unpin();
        if was_export
            && self.g.pins.load(Ordering::SeqCst) == 0
            && *lock(&self.r.inner.current) != Some(self.src.id)
        {
            self.g.drop_resident();
        }
        // An export that rendered a photo no one can look at any more (it was taken out of the filmstrip, or its session
        // was closed) leaves no cache behind: the graph it made is of no use to anything else.
        if was_export && self.g.pins.load(Ordering::SeqCst) == 0 && self.r.is_retired(self.src.id) {
            self.r.forget(self.src.id);
        }
    }
}

/// What the windows of one removal pass share (`docs/37` section 15, OR-07c): the decoded frame and the prepared full-resolution chain
/// of the photo, which every window read otherwise makes again (the raw group: seconds on a 24 MP raw, `docs/37` OR-06). The first
/// read of a pass makes them and the later ones take them; they are freed when the pass ends (the pass's reader drops
/// this). Nothing is kept on disk or between passes, and the peak is what one window read held already, since the reads of a pass
/// follow one another.
#[derive(Default)]
pub(crate) struct PassGroup {
    held: Mutex<Option<PassHeld>>,
    /// How many times a read of the pass had to make the chain.
    builds: AtomicU64,
}

struct PassHeld {
    frame: Option<Arc<FrameData>>,
    full: Option<(RawParamsKey, Arc<FullChain>)>,
}

impl PassGroup {
    /// How many chains the reads of this pass made (1 when the group was shared).
    pub(crate) fn builds(&self) -> u64 {
        self.builds.load(Ordering::Relaxed)
    }

    /// Whether any read of the pass has used it.
    pub(crate) fn used(&self) -> bool {
        lock(&self.held).is_some() || self.builds() > 0
    }
}

impl Job<'_> {
    /// Keeps the chain this request prepares in the photo's graph, for the requests that come after it (the analysis reader's: its
    /// reference renderer keeps the chain, with the sigma plane, until the photo is left or memory is short, [`Renderer::release_analysis_caches`]).
    #[must_use]
    pub(crate) fn keeping_chain(mut self) -> Self {
        self.keep_chain = true;
        self
    }

    /// Counts a chain the graph is going to keep in the ledger (its full-resolution sigma map is made on its first CPU run, 4 bytes a
    /// photosite, and counted from the start). `false` when the budget has no room: the chain is then used and dropped as before.
    fn reserve_chain(&self, full: &FullChain) -> bool {
        let bytes = full.resident_bytes() as u64;
        match self.g.ledger.try_reserve(bytes) {
            Ok(held) => {
                lock(&self.g.state).chain_hold = Some(held);
                true
            }
            Err(_) => false,
        }
    }

    /// Takes the frame and the chain the pass already has.
    pub(crate) fn adopt_pass(&mut self, pass: &PassGroup) {
        if let Some(h) = lock(&pass.held).as_ref() {
            self.frame = h.frame.clone();
            self.transient_full = h.full.clone();
        }
    }

    /// Gives the pass the frame and the chain this request made, and counts the chains it made.
    pub(crate) fn share_with_pass(&self, pass: &PassGroup) {
        pass.builds
            .fetch_add(self.runs.full_chains, Ordering::Relaxed);
        *lock(&pass.held) = Some(PassHeld {
            frame: self.frame.clone(),
            full: self.transient_full.clone(),
        });
    }
}

impl<'a> Job<'a> {
    /// A request for the viewport, a tile, a thumbnail, the histogram or a readout. A photo of a
    /// closed session ([`Renderer::retire_through`]) is refused as cancelled.
    pub fn new(
        r: &'a Renderer,
        src: &'a PhotoSource,
        cancel: &'a CancelToken,
    ) -> Result<Self, RenderError> {
        if r.is_retired(src.id) {
            return Err(RenderError::Cancelled);
        }
        let mut job = Self::for_export(r, src, cancel);
        job.gpu_priority = Priority::Viewport;
        job.restartable = false;
        job.unpin();
        Ok(job)
    }

    /// A request that is not refused for a photo of a closed session: an export, which goes on
    /// with its snapshot.
    pub fn for_export(r: &'a Renderer, src: &'a PhotoSource, cancel: &'a CancelToken) -> Self {
        r.reopen_gpu_if_lost();
        let g = r.graph(src.id);
        g.adopt(src.fingerprint);
        g.pins.fetch_add(1, Ordering::SeqCst);
        Self {
            r,
            g,
            src,
            cancel,
            runs: StageRuns::default(),
            timings: StageTimings::default(),
            notes: Vec::new(),
            device_refused: false,
            cpu_reason: None,
            cut_refused: false,
            cut_to_image: false,
            started: Instant::now(),
            params: None,
            frame: None,
            transient_full: None,
            keep_chain: false,
            opts: r.options(),
            gpu_priority: Priority::Export,
            restartable: true,
            wait_for_masks: false,
            restart: None,
            gpu_restarted: false,
            raw_ranges: Vec::new(),
            capture_sharpening: true,
            front_failed: false,
            pinned: true,
            lens: None,
            lens_report: None,
            lens_job_planes: None,
            blur_job: None,
            lens_job_device: None,
            mask: None,
            face_view: None,
            object: object::JobObjects::default(),
            vision: vision::JobVision::default(),
            depth: depth::JobDepth::default(),
            surface: surface::JobSurface::default(),
            faces: faces::JobFaces::default(),
        }
    }

    /// This request is a viewport frame that shows a node's mask (`docs/23` section 5.8). Nothing else sets
    /// it: an export, the Before view, a thumbnail, a look tile and a pixel readout are never a mask view.
    #[must_use]
    pub fn with_mask_view(mut self, view: Option<MaskView>) -> Self {
        self.mask = view.map(|v| (v, None));
        self
    }

    /// This request makes the Subject, People and Object masks its rows need, and waits for them, when the photo has none for
    /// its picture (cancellable by the request's token). The masks go into the photo's graph, so the viewer and the later
    /// requests reuse them. It is for the pictures the Reference Grade shows a coding agent (`docs/35` decision 94): a mask that is
    /// not there yet would show the agent a black picture, and the picture would depend on timing. The interactive viewer never
    /// sets it and never waits.
    ///
    /// This is not `restartable` on purpose. That flag also restarts a failed device render on the CPU (a grade picture is
    /// allowed to come from either device, `docs/17` D8), makes a failed Vision request an error of the picture (a grade says so
    /// in its material and goes on) and re-makes the Object features for each request (a grade keeps them in the photo's graph).
    #[must_use]
    pub fn with_masks_made(mut self) -> Self {
        self.wait_for_masks = true;
        self
    }

    /// Whether this request waits for detector masks it does not have: an export and a request with
    /// [`Job::with_masks_made`].
    pub(crate) fn makes_masks(&self) -> bool {
        self.restartable || self.wait_for_masks
    }

    /// The mask view of this request, when it has one.
    pub fn mask_view(&self) -> Option<MaskView> {
        self.mask.as_ref().map(|(v, _)| *v)
    }

    /// Show surface map or Show light (RL-17): the Relight node the request shows and which of the two. `None` for every other request.
    pub(crate) fn relight_view(&self) -> Option<(u32, ym_color::display::RelightShow)> {
        use ym_color::display::RelightShow;
        let (view, _) = self.mask.as_ref()?;
        match view.style {
            MaskStyle::SurfaceMap => Some((view.node, RelightShow::SurfaceMap)),
            MaskStyle::Light => Some((view.node, RelightShow::Light)),
            MaskStyle::Overlay | MaskStyle::MaskOnly | MaskStyle::Spots => None,
        }
    }

    /// Show spots (`docs/37` section 2.6): the Object Removal node whose output the request shows, its Threshold slider (0 to 100) and
    /// the plan that ends at the node's picture with no look ([`color::without_look`]); `None` for every other request.
    pub(crate) fn spots_view(&self) -> Option<(u32, u8, Arc<GradePlan>)> {
        let (view, plan) = self.mask.as_ref()?;
        if view.style != MaskStyle::Spots {
            return None;
        }
        let slider = view
            .spots
            .unwrap_or(ym_color::spots::THRESHOLD_DEFAULT)
            .min(ym_color::spots::THRESHOLD_MAX);
        Some((view.node, slider, Arc::clone(plan.as_ref()?)))
    }

    /// The grade plan that ends at the mask view's node (the plan compiled to its mask, which holds the node
    /// and what it needs, live or dead), once [`Job::prepare_mask_view`] has made it.
    pub fn mask_grade(&self) -> Option<Arc<GradePlan>> {
        self.mask.as_ref().and_then(|(_, g)| g.clone())
    }

    /// The grade plan of the mask view's overlay: the plan that ends at the node's mask, when the view is an
    /// Overlay (a Mask only view makes it the frame's own plan instead).
    pub fn overlay_grade(&self) -> Option<Arc<GradePlan>> {
        match self.mask {
            Some((v, Some(ref g))) if v.style == MaskStyle::Overlay => Some(Arc::clone(g)),
            _ => None,
        }
    }

    /// What the mask view adds to the key of a finished frame: the node, the style and the key of the plan that
    /// ends at the node's mask.
    pub fn mask_key(&self) -> Option<String> {
        if let Some((face, entry)) = &self.face_view {
            return Some(format!("skin_areas:{face}:{:016x}", entry.hash));
        }
        let (v, g) = self.mask.as_ref()?;
        // Show spots' Threshold is part of the picture.
        let spots = if v.style == MaskStyle::Spots {
            format!(
                ":t{}",
                v.spots.unwrap_or(ym_color::spots::THRESHOLD_DEFAULT)
            )
        } else {
            String::new()
        };
        Some(format!(
            "mask:{}:{:?}:{:?}:{}:{}{spots}",
            v.node,
            v.style,
            v.row,
            v.depth,
            g.as_ref()
                .map(|g| format!("{:?}", g.key))
                .unwrap_or_default()
        ))
    }

    /// Whether the mask view's plan has a shape that reads the pixels' places in the photo, so that the sampled
    /// picture has to carry them.
    pub fn mask_uses_photo_position(&self) -> bool {
        self.mask
            .as_ref()
            .and_then(|(_, g)| g.as_ref())
            .is_some_and(|g| g.chain.uses_photo_position())
    }

    /// Whether the mask view's plan has a raster row, so that the mask chain makes planes too.
    pub fn mask_uses_rasters(&self) -> bool {
        self.mask
            .as_ref()
            .and_then(|(_, g)| g.as_ref())
            .is_some_and(|g| g.chain.uses_planes())
    }

    /// Makes the grade plan of the mask view, if the request has one. Cached with the photo's other grade
    /// plans.
    ///
    /// # Errors
    ///
    /// The errors of [`Job::grade_to`]; [`RenderError::Color`] when the photo has no such node.
    pub fn prepare_mask_view(&mut self, target: OutputTarget) -> Result<(), RenderError> {
        let Some((view, _)) = self.mask else {
            return Ok(());
        };
        // A node inside a Reference Grade container (`MaskView::inner`, `docs/35` section 3.3): the view reads the photo as the
        // render plans it, the container replaced by its inner nodes, and shows the mask of the inner node at its plan id, which
        // an ordinary node of the same place would have. An inner node the photo no longer has leaves the frame as the photo.
        let flat_src;
        let (src, view) = match view.inner {
            None => (self.src, view),
            Some(inner) => {
                let flat = self.src.settings.inlined().into_owned();
                let Some(plan) = flat.nodes.plan_id(view.node, Some(inner)) else {
                    self.mask = None;
                    return Ok(());
                };
                flat_src = PhotoSource {
                    settings: flat,
                    ..self.src.clone()
                };
                (
                    &flat_src,
                    MaskView {
                        node: plan,
                        inner: None,
                        ..view
                    },
                )
            }
        };
        // Show skin areas: the photo as it is, with a face's areas tinted on it (`Job::face_view`). No plan, no mask chain: the
        // frame is the normal one, and `render_view` tints the finished pixels from the analysis' cached masks.
        if let Some(face) = view.face
            && src.settings.nodes.face_refinement(view.node).is_some()
        {
            self.mask = None;
            self.face_view = self.faces_for_view().map(|e| (face, e));
            return Ok(());
        }
        // Show spots is a view of an Object Removal node; on any other node it is Show mask (Mask only).
        let view =
            if view.style == MaskStyle::Spots && src.settings.nodes.removal(view.node).is_none() {
                MaskView {
                    style: MaskStyle::MaskOnly,
                    spots: None,
                    ..view
                }
            } else {
                view
            };
        // The page names the node it has selected; one the photo no longer has (it was deleted a moment ago, an
        // undo took it away) leaves the frame as the photo, not an error. A node has a mask when it is a corrector, a Film, Face
        // Refinement, Colour Uniform or Blur node (`NodeGraph::masks_of`), not only a corrector (BL-04).
        // An Object Removal node has no mask rows, but its key `w k` is a mask: Show mask shows it (`docs/37` section 2.5).
        if src.settings.nodes.masks_of(view.node).is_none()
            && src.settings.nodes.removal(view.node).is_none()
        {
            self.mask = None;
            return Ok(());
        }
        // Show spots (`docs/37` section 2.6): the picture the Removal node makes, removals applied (a removal whose eye is off is
        // absent from the settings' rows as everywhere; one still being found is the identity), with the plan ending at that picture
        // and no look. `render_view` draws it (`frame::spots_pass`); there is no mask chain.
        if view.style == MaskStyle::Spots {
            let view = MaskView {
                row: None,
                depth: false,
                face: None,
                ..view
            };
            self.mask = Some((view, None));
            let plan = self.grade_to_in(src, target, true, PlanStop::Picture(view.node))?;
            let plan = Arc::new(super::color::without_look(&plan)?);
            self.mask = Some((view, Some(plan)));
            return Ok(());
        }
        // Show surface map and Show light (RL-17) are views of a Relight node; on any other node they are Show mask. A node that is
        // bypassed leaves the photo, and so does a surface that is not made yet (the head says "Finding surfaces…", and the frame
        // is asked again when it is). The plan is the one that ends at the node's mask, which runs the node for the view
        // (`ObjectPlanes::relight_view_of`); Show surface map does not make the light map.
        let view = match (
            view.style.is_relight_view(),
            src.settings.nodes.relight(view.node),
        ) {
            (true, None) => MaskView {
                style: MaskStyle::MaskOnly,
                ..view
            },
            _ => view,
        };
        if view.style.is_relight_view() {
            let bypassed = src
                .settings
                .nodes
                .relight(view.node)
                .is_some_and(|r| r.bypass);
            let view = MaskView {
                row: None,
                depth: false,
                ..view
            };
            self.mask = Some((view, None));
            if bypassed
                || self
                    .surface_for(&src.settings, PlanStop::Mask(view.node))?
                    .is_none()
            {
                self.mask = None;
                return Ok(());
            }
            let plan = self.grade_to_in(src, target, true, PlanStop::Mask(view.node))?;
            self.mask = Some((view, Some(plan)));
            return Ok(());
        }
        // A row view reads the photo as if the node had that row alone (`color::only_row`); a row the node does not have
        // is the node's own view.
        let only = view
            .row
            .and_then(|r| only_row(&src.settings, view.node, r as usize));
        // Show depth (`MaskView::depth`) is the Mask only view of a Depth row whose steps are left out: the settings carry the row
        // alone, plain (the plane of the whole map has no Grow, Feather, Refine edges, Invert or Opacity), and the style is Mask
        // only. On any other row or kind the flag means nothing.
        let depth_row = view.depth
            && view.row.is_some_and(|r| {
                matches!(
                    src.settings
                        .nodes
                        .masks_of(view.node)
                        .and_then(|m| m.items.get(r as usize))
                        .map(|row| &row.shape),
                    Some(MaskShape::Depth(_))
                )
            });
        let (view, only) = if depth_row {
            let plain = only.map(|mut settings| {
                if let Some(row) = settings
                    .nodes
                    .masks_of_mut(view.node)
                    .and_then(|m| m.items.first_mut())
                {
                    row.invert = false;
                    row.opacity = 1.0;
                }
                settings
            });
            (
                MaskView {
                    style: MaskStyle::MaskOnly,
                    ..view
                },
                plain,
            )
        } else {
            (
                MaskView {
                    depth: false,
                    ..view
                },
                only,
            )
        };
        // The plans below are made for this view (Show depth asks the planes for the map as grey, for this node only).
        self.mask = Some((view, None));
        let (view, plan) = match only {
            Some(settings) => {
                let row_src = PhotoSource {
                    settings,
                    ..src.clone()
                };
                (
                    view,
                    self.grade_to_in(&row_src, target, true, PlanStop::Mask(view.node))?,
                )
            }
            None => {
                let view = MaskView {
                    row: None,
                    depth: false,
                    ..view
                };
                (
                    view,
                    self.grade_to_in(src, target, true, PlanStop::Mask(view.node))?,
                )
            }
        };
        self.mask = Some((view, Some(plan)));
        Ok(())
    }

    /// The raw group of this request runs without R8 capture sharpening (neither Richardson-Lucy nor
    /// diffraction deconvolution), on the CPU and on the device alike (both read the chain that is
    /// made from [`Job::params`]). The renders of a DNG use it: `docs/09`, "What a DNG carries".
    /// The demosaic's own shadow step stays on. Call before the first use of [`Job::params`].
    #[must_use]
    pub fn without_capture_sharpening(mut self) -> Self {
        self.capture_sharpening = false;
        self.params = None;
        self.lens = None;
        self
    }

    /// The device jobs of this request run at `priority` (the request's own: `TileNeural` for the
    /// 100 % tiles a viewport prefetches, `Thumbnail` for thumbnails and look tiles).
    #[must_use]
    pub fn with_gpu_priority(mut self, priority: Priority) -> Self {
        self.gpu_priority = priority;
        self
    }

    /// This request runs with `opts` instead of the renderer's options of the moment it began. The
    /// export that falls back to the CPU after a device error uses it with no device, so that the
    /// whole photo is made on the CPU reference path and nothing is left sticky on the photo.
    /// Call before anything reads [`Job::options`].
    #[must_use]
    pub fn with_options(mut self, opts: Arc<RenderOptions>) -> Self {
        self.opts = opts;
        self.lens = None;
        self
    }

    /// The options this request runs with: a snapshot taken when it began.
    pub fn options(&self) -> &RenderOptions {
        &self.opts
    }

    /// Whether this request is an export ([`Job::for_export`], still pinned): it makes the Removal analyses it needs itself
    /// ([`Renderer::removals_export`]) where a view takes the photo's ([`Renderer::removals_viewer`]).
    pub(crate) fn is_export(&self) -> bool {
        self.pinned
    }

    /// Lets go of the pin of [`Job::for_export`] (a request for a view does not pin the photo).
    fn unpin(&mut self) {
        if self.pinned {
            self.g.pins.fetch_sub(1, Ordering::SeqCst);
            self.pinned = false;
        }
    }

    pub fn check(&self) -> Result<(), RenderError> {
        self.cancel.check().map_err(|_| RenderError::Cancelled)
    }

    /// Adds a plain-words note to this request's report, once.
    fn note(&mut self, text: &str) {
        if !self.notes.iter().any(|n| n == text) {
            self.notes.push(text.to_owned());
        }
    }

    /// Adds this request's runs to the graph's totals and builds the report.
    pub fn finish(
        mut self,
        scale: usize,
        device: ComputeDevice,
        target: OutputTarget,
    ) -> RenderReport {
        self.g.counters.add(&self.runs);
        let neural = &self.opts.neural;
        if self.src.settings.input().decode.neural_demosaic
            && !neural.available
            && let Some(reason) = &neural.reason
        {
            let reason = reason.clone();
            self.note(&reason);
        }
        if !self.src.settings.input().lens.is_identity() && self.opts.lens.is_none() {
            self.note(LENS_UNAVAILABLE_NOTE);
        }
        let lens = self.lens_report_for_finish();
        let report = RenderReport {
            ms: self.started.elapsed().as_secs_f64() * 1000.0,
            path: RenderPath::Classical,
            space: color_space_of(target),
            device,
            ranges: std::mem::take(&mut self.raw_ranges),
            scale,
            runs: self.runs,
            timings: self.timings,
            notes: std::mem::take(&mut self.notes),
            device_refused: self.device_refused,
            cpu_reason: self.cpu_reason.take(),
            cut_refused: self.cut_refused,
            zoom: None,
            lens,
        };
        tracing::debug!(
            photo = %self.src.id,
            ms = report.ms,
            scale = report.scale,
            runs = ?report.runs,
            timings = ?report.timings,
            "render"
        );
        report
    }

    /// The controls of R8 diffraction deconvolution for this photo: `Some` when the internal
    /// switch ([`PhotoSource::capture_method`]) asks for it and the photo has an f-number and a
    /// pixel pitch (`docs/algorithms/03-diffraction-deconvolution.md` section 2.2), else `None`
    /// (Richardson-Lucy).
    fn diffraction_params(&self) -> Option<DiffractionParams> {
        if self.src.capture_method != CaptureMethod::Diffraction {
            return None;
        }
        let raw = &self.src.raw;
        diffraction_params(
            &raw.meta,
            self.src.sensor.as_ref(),
            raw.data.width(),
            raw.data.height(),
            raw.is_reduced(),
        )
    }

    /// The numbers the raw group reads from the settings and the estimates.
    pub fn params(&mut self) -> Result<RawParams, RenderError> {
        if let Some(p) = &self.params {
            return Ok(*p);
        }
        let s = &self.src.settings;
        let e = &self.src.estimates;
        let g0 = e
            .initial_gains()
            .map_err(|err| RenderError::Color(err.to_string()))?;
        let nr = match s.input().noise_reduction.manual() {
            Some(m) => *m,
            None => e.noise_reduction,
        };
        let sh = match s.input().sharpen.manual() {
            Some(m) => *m,
            None => e.sharpen,
        };
        let iso = self
            .src
            .raw
            .meta
            .iso
            .filter(|i| *i > 0)
            .map_or(100.0, |i| i as f32);
        // A noise model that cannot be used (a number that is not finite, a negative gain or
        // variance, a variance that overflows) is read as zero noise for the whole raw group, so
        // that the sigma map, the denoise, R8 and the adaptive ratio demosaic all see the same
        // usable model and the photo renders instead of coming out black or being refused
        // (`docs/algorithms/INTEGRATION.md` section 10). The estimator of `ym-noise` never makes
        // such a model; this guards against corrupt data. The log carries no file name.
        if !noise_model_is_usable(&e.noise.model) {
            tracing::warn!("the noise model of the photo is not usable; rendering with zero noise");
        }
        let p = RawParams {
            g0: [g0[0] as f32, g0[1] as f32, g0[2] as f32],
            neural_demosaic: s.input().decode.neural_demosaic,
            highlight_recovery: s.input().decode.highlight_recovery,
            lens_corrections: s.input().decode.lens_corrections,
            chromatic_aberration: s.input().decode.chromatic_aberration,
            // The Before view shows the photo without the lens vignetting correction, as the camera's own
            // picture does (`PhotoSource::for_before_view`); every other render has R3. A photo with no
            // vignetting table to apply (none in the file, the lens switch off, a camera-processed file)
            // is the same with and without R3, so its Before view shares the final picture's raw front
            // and its caches: flipping to Before costs no raw work there.
            vignetting: !(self.src.before_view
                && has_vignetting_profile(&self.src.raw, s.input().decode.lens_corrections)),
            noise_reduction: NoiseReduction {
                luminance: nr.luminance as f32,
                color: nr.color as f32,
                detail: nr.detail as f32,
            },
            sharpen: SharpenParams {
                amount: sh.amount as f32,
                radius_px: sh.radius_px as f32,
            },
            iso,
            noise: usable_noise_model(&e.noise.model),
            diffraction: self.diffraction_params(),
        };
        let p = if self.capture_sharpening {
            p
        } else {
            p.without_capture_sharpening()
        };
        self.params = Some(p);
        Ok(p)
    }

    /// The decode group: the photo's area, cut out of the readout once per request and dropped
    /// with it. It is not cached in the graph: a copy kept per photo would hold a second decoded
    /// mosaic beyond the three the session keeps (`docs/01`: at most three decoded mosaics).
    pub fn frame(&mut self) -> Result<Arc<FrameData>, RenderError> {
        if let Some(f) = &self.frame {
            return Ok(Arc::clone(f));
        }
        let t = Instant::now();
        let color = ProfileColor {
            profile: &self.src.profile,
            white_scale: self.src.estimates.color.white_scale,
        };
        let frame = Arc::new(FrameData::with_color(&self.src.raw, Some(color))?);
        self.runs.frame_data += 1;
        self.timings.frame_data_ms += t.elapsed().as_secs_f64() * 1000.0;
        self.frame = Some(Arc::clone(&frame));
        Ok(frame)
    }

    /// The plan for the lens switches in effect, with R3 or, for the Before view, without it. The
    /// Before view's plan is made from the final picture's when that is cached (the same plan without the
    /// vignetting profile, [`RawPlan::without_vignetting`]: no pass over the pixels), and from the file
    /// otherwise; both ways give the plan [`RawPlan::new`] makes for parameters without R3.
    pub fn plan(&mut self) -> Result<Arc<RawPlan>, RenderError> {
        let params = self.params()?;
        let key = (params.lens_corrections, params.chromatic_aberration);
        let slot = usize::from(!params.vignetting);
        let (cached, with_r3) = {
            let st = lock(&self.g.state);
            let hit = |i: usize| {
                st.plan[i]
                    .as_ref()
                    .filter(|(k, _)| *k == key)
                    .map(|(_, p)| Arc::clone(p))
            };
            (hit(slot), hit(0))
        };
        if let Some(plan) = cached {
            // The notes belong to every request that uses the plan, not only the one that made it.
            for n in &plan.notes {
                self.note(n);
            }
            return Ok(plan);
        }
        let plan = match with_r3 {
            Some(full) if slot == 1 => Arc::new(full.without_vignetting()),
            _ => {
                let frame = self.frame()?;
                Arc::new(RawPlan::new(&self.src.raw, &frame, &params)?)
            }
        };
        for n in &plan.notes {
            self.note(n);
        }
        lock(&self.g.state).plan[slot] = Some((key, Arc::clone(&plan)));
        Ok(plan)
    }

    /// The noise sigma plane (mosaic photos).
    pub fn sigma(&mut self) -> Result<Arc<SigmaPlane>, RenderError> {
        require_two_by_two(&*self.frame()?)?;
        let params = self.params()?;
        let key = params.sigma_key();
        if let Some((k, s, _)) = &lock(&self.g.state).sigma
            && *k == key
        {
            return Ok(Arc::clone(s));
        }
        let frame = self.frame()?;
        let plan = self.plan()?;
        let t = Instant::now();
        let sigma = Arc::new(sigma_plane(&frame, &plan, &params, self.cancel)?);
        self.runs.sigma_planes += 1;
        self.timings.sigma_ms += t.elapsed().as_secs_f64() * 1000.0;
        let held = self.g.ledger.try_reserve(sigma.bytes() as u64).ok();
        lock(&self.g.state).sigma = Some((key, Arc::clone(&sigma), held));
        Ok(sigma)
    }

    /// Whether the caches of the raw group keep their images on the device: there is a device that
    /// runs the sampler, and [`RenderOptions::resident_caches`] is on.
    fn keeps_on_device(&self) -> bool {
        self.opts.resident_caches
            && self.opts.gpu.is_some()
            && self.opts.gpu_stages.contains(GpuStages::SAMPLER)
    }

    /// The raw group at 1/`k` as a host image. Mosaic photos need `k >= 2` (full resolution goes
    /// through [`Job::region`]); camera-processed photos accept any `k`. A group that is on the device
    /// is read back, and the cache keeps the host image from then on.
    pub fn group(&mut self, k: usize) -> Result<Arc<RgbImage>, RenderError> {
        match self.group_backing(k)? {
            Backing::Cpu(image) => Ok(image),
            Backing::Gpu(resident) => self.demote(PartSource::Group(k), &resident),
        }
    }

    /// The raw group at 1/`k` as the cache holds it: on the device when the raw chain made it there
    /// and the caches keep their images there ([`Job::keeps_on_device`]), else a host image.
    pub(crate) fn group_backing(&mut self, k: usize) -> Result<Backing, RenderError> {
        let params = self.params()?;
        let key = (params.key(), k);
        {
            let budget = self.g.group_budget(self.keeps_on_device());
            let mut st = lock(&self.g.state);
            let groups = st
                .groups
                .get_or_insert_with(|| ByteLru::with_ledger(budget, Arc::clone(&self.g.ledger)));
            if let Some(entry) = groups.get(&key) {
                return Ok(entry.clone());
            }
        }
        let frame = self.frame()?;
        let plan = self.plan()?;
        let made = if frame.beyond.is_some() {
            // Another repeat: method G (`docs/38` section 6.4), then the reduced path's stages.
            let full = self.generic_full(&frame, &plan, &params)?;
            let t = Instant::now();
            let img = mosaic_rgb(&full, &plan, &params, k, self.cancel)?;
            self.timings.raw_ms += t.elapsed().as_secs_f64() * 1000.0;
            Backing::Cpu(Arc::new(img))
        } else if frame.reduced {
            let t = Instant::now();
            let img = reduced_rgb(&frame, &plan, &params, k, self.cancel)?;
            self.timings.raw_ms += t.elapsed().as_secs_f64() * 1000.0;
            Backing::Cpu(Arc::new(img))
        } else {
            debug_assert!(k >= 2, "full resolution of a mosaic goes through tiles");
            match self.group_on_device(&frame, &plan, &params, k)? {
                Some(made) => {
                    self.runs.device_groups += 1;
                    made
                }
                None => Backing::Cpu(Arc::new(self.group_on_host(&frame, &plan, &params, k)?)),
            }
        };
        self.runs.raw_groups += 1;
        let (bytes, budget) = (made.bytes(), self.g.group_budget(self.keeps_on_device()));
        // Only the host's part is counted in the ledger: an image on the device is the pool's.
        let host_bytes = match &made {
            Backing::Cpu(_) => bytes,
            Backing::Gpu(_) => 0,
        };
        lock(&self.g.state)
            .groups
            .get_or_insert_with(|| ByteLru::with_ledger(budget, Arc::clone(&self.g.ledger)))
            .insert_counted(key, made.clone(), bytes, host_bytes);
        Ok(made)
    }

    /// A mosaic of another repeat demosaiced by method G at full resolution, or a four-plane LinearRaw
    /// frame projected to three planes, before the gains: the cached image, else the device's (a
    /// mosaic: R1 on the host and the kernel per tile), else the CPU reference's. A four-plane frame has
    /// no kernel: R1, the opcodes and the projection are the host's one pass on both sides, so the
    /// same bits come out with and without a device (`docs/38` section 35). A device error falls
    /// back to the CPU with a note, as for a tile ([`Job::group_gpu_failed`]).
    ///
    /// # Errors
    ///
    /// [`RenderError::NotYet`] for a layout that is neither; [`RenderError::Cancelled`];
    /// a strict policy's [`RenderError::Gpu`]; [`RenderError::Image`] for levels without a range.
    fn generic_full(
        &mut self,
        frame: &Arc<FrameData>,
        plan: &RawPlan,
        params: &RawParams,
    ) -> Result<Arc<RgbImage>, RenderError> {
        require_known_layout(frame)?;
        // The value opcodes of `OpcodeList2` are part of the image (they act before the demosaic), so
        // a plan with other opcodes (the Before view, a lens switch) makes it again. Those of a
        // four-plane file's `OpcodeList3` act on its planes too.
        let planes = matches!(frame.beyond, Some(Beyond::Planes(_)));
        let list2: Option<OpcodeStage> = plan.vignette.as_ref().and_then(|v| v.opcodes().cloned());
        let list3: Option<OpcodeStage> = plan
            .vignette
            .as_ref()
            .and_then(|v| v.after_demosaic().cloned())
            .filter(|_| planes);
        let opcodes: OpcodeKey = (list2, list3);
        // R5 runs on a mosaic before the demosaic; a four-plane file has none (`docs/38` 6.4).
        let recover = params.highlight_recovery && plan.mosaic_clipped;
        // A four-plane file is not demosaiced, so the noise is no part of its image.
        let noise = if planes {
            NoiseModel::new(0.0, 0.0)
        } else {
            params.noise
        };
        let key: GenericKey = (
            opcodes,
            recover.then(|| params.g0.map(f32::to_bits)),
            [noise.a.to_bits(), noise.b.to_bits()],
        );
        if let Some((img, _, k)) = &lock(&self.g.state).generic
            && *k == key
        {
            return Ok(Arc::clone(img));
        }
        let t = Instant::now();
        let recovery = generic_recovery(frame, recover, params.g0, key.0.0.as_ref(), self.cancel)?;
        let mut made = None;
        if !planes && let Some(gpu) = self.raw_device(GpuStages::RAW_FRONT)? {
            let route = self.device_route(gpu);
            let f = Arc::clone(frame);
            let l2 = key.0.0.clone();
            let r = recovery.clone();
            match route.run_job(move |ctx, token| {
                generic_demosaic_device_recovered(ctx, token, &f, l2.as_ref(), r.as_ref(), &noise)
            }) {
                Ok(img) => {
                    self.runs.device_groups += 1;
                    made = Some(img);
                }
                Err(GpuError::Cancelled) => return Err(RenderError::Cancelled),
                Err(e) => self.group_gpu_failed(&e)?,
            }
        }
        let img = match made {
            Some(img) => img,
            None if planes => planes_image(frame, key.0.0.as_ref(), key.0.1.as_ref(), self.cancel)?,
            None => generic_demosaic_recovered(
                frame,
                key.0.0.as_ref(),
                recovery.as_ref(),
                &noise,
                self.cancel,
            )?,
        };
        self.timings.raw_ms += t.elapsed().as_secs_f64() * 1000.0;
        let img = Arc::new(img);
        let held = self.g.ledger.try_reserve((img.data.len() * 4) as u64).ok();
        lock(&self.g.state).generic = Some((Arc::clone(&img), held, key));
        Ok(img)
    }

    /// The raw group of a mosaic photo at 1/`k` on the CPU reference path.
    fn group_on_host(
        &mut self,
        frame: &Arc<FrameData>,
        plan: &RawPlan,
        params: &RawParams,
        k: usize,
    ) -> Result<RgbImage, RenderError> {
        let sigma = self.sigma()?;
        let t = Instant::now();
        let img = reduced_bayer(frame, plan, params, &sigma, k, self.cancel)?;
        self.timings.raw_ms += t.elapsed().as_secs_f64() * 1000.0;
        Ok(img)
    }

    /// The raw group at 1/`k` made on the device from the photo's resident raw words (`GpuReduced`:
    /// R1, R4, R5, the binning, the vignetting gain, the sigma, the light denoise and R9 at 1/k) as a
    /// series of jobs ([`GpuRoute::reduced_resident`]), or `None` when the CPU makes it: there is no
    /// device, the raw front is off ([`GpuStages::RAW_FRONT`]), a device error ended the route, or the
    /// device cannot take the photo's parameters. The sigma plane is made on the device too, so the
    /// host's plane ([`Job::sigma`]) is not built for this group.
    ///
    /// The group is left on the device when the caches keep their images there
    /// ([`Job::keeps_on_device`]), else it is read back.
    ///
    /// A device error falls back to the CPU for this group with a note; one that is not about this
    /// request's size also ends the route for the photo (as for a tile). A strict policy fails the
    /// request.
    fn group_on_device(
        &mut self,
        frame: &Arc<FrameData>,
        plan: &RawPlan,
        params: &RawParams,
        k: usize,
    ) -> Result<Option<Backing>, RenderError> {
        // An export makes full-resolution tiles and never a reduced group.
        if self.restartable {
            return Ok(None);
        }
        let Some(gpu) = self.raw_device(GpuStages::RAW_FRONT)? else {
            return Ok(None);
        };
        let Some(device_params) = reduced_params(frame, plan, params, k)? else {
            return Ok(None);
        };
        let route = GpuRoute {
            gpu: Arc::clone(&gpu),
            range: FRONT_RANGE,
            spec: JobSpec::new(self.gpu_priority).owned_by(u64::from(self.src.id.0)),
            token: self.cancel.clone(),
            resident: None,
        };
        let keep = self.keeps_on_device();
        let t = Instant::now();
        let result = self
            .resident(&route, frame)
            .and_then(|raw| -> Result<Backing, GpuError> {
                if keep {
                    let bands = route.reduced_resident(&raw, device_params)?;
                    Ok(Backing::Gpu(Arc::new(ResidentImage::of_bands(
                        &bands, &gpu,
                    ))))
                } else {
                    route
                        .reduced(&raw, device_params)
                        .map(|i| Backing::Cpu(Arc::new(i)))
                }
            });
        match result {
            Ok(made) => {
                self.timings.raw_ms += t.elapsed().as_secs_f64() * 1000.0;
                Ok(Some(made))
            }
            Err(GpuError::Cancelled) => Err(RenderError::Cancelled),
            Err(e) => {
                self.group_gpu_failed(&e)?;
                Ok(None)
            }
        }
    }

    /// The host image of a cached image that is on the device: read back, and the cache entry made a
    /// host one (an entry is on one side only, [`Backing`]). When the device cannot hand it over (it
    /// is gone, it failed, it is not the one the image is on), the CPU makes the image again, with a
    /// note, and the cache keeps that.
    ///
    /// # Errors
    ///
    /// [`RenderError::Cancelled`]; a strict policy's [`RenderError::Gpu`]; the CPU path's errors.
    fn demote(
        &mut self,
        source: PartSource,
        resident: &Arc<ResidentImage>,
    ) -> Result<Arc<RgbImage>, RenderError> {
        let read = match resident.gpu.upgrade() {
            Some(gpu) if !gpu.is_lost() => {
                let route = self.device_route(gpu);
                let image = Arc::clone(resident);
                match route.run_job(move |ctx, _| image.read(ctx)) {
                    Ok(img) => Some(img),
                    Err(GpuError::Cancelled) => return Err(RenderError::Cancelled),
                    Err(e) => {
                        self.group_gpu_failed(&e)?;
                        None
                    }
                }
            }
            _ => {
                if self.opts.gpu_strict {
                    return Err(RenderError::Gpu(
                        "the graphics card that holds the image is no longer there".to_owned(),
                    ));
                }
                None
            }
        };
        let image = match read {
            Some(img) => Arc::new(img),
            None => Arc::new(self.make_on_host(source)?),
        };
        self.keep_host(source, &image);
        Ok(image)
    }

    /// The pixels as one host image whose pixel (0, 0) is the first of [`Pixels::rect`]: the host
    /// image itself, or the device's images read back ([`Job::demote`]: each cache entry becomes a
    /// host one) and put together.
    ///
    /// # Errors
    ///
    /// As [`Job::demote`].
    pub(crate) fn host_pixels(&mut self, pixels: &Pixels) -> Result<Arc<RgbImage>, RenderError> {
        let (parts, rect) = match pixels {
            Pixels::Host(image) => return Ok(Arc::clone(image)),
            Pixels::Resident { parts, rect } => (parts, *rect),
        };
        let mut hosts = Vec::with_capacity(parts.len());
        for part in parts {
            hosts.push(self.demote(part.source, &part.image)?);
        }
        if let ([part], [host]) = (parts.as_slice(), hosts.as_slice())
            && part.at == (rect.x, rect.y)
            && (host.width, host.height) == (rect.w, rect.h)
        {
            return Ok(Arc::clone(host));
        }
        let mut out = RgbImage::new(rect.w, rect.h);
        for (part, host) in parts.iter().zip(&hosts) {
            let at = Rect::new(part.at.0, part.at.1, host.width, host.height);
            let ov = at.intersect(&rect);
            if ov.is_empty() {
                continue;
            }
            out.paste(
                host,
                Rect::new(ov.x - at.x, ov.y - at.y, ov.w, ov.h),
                ov.x - rect.x,
                ov.y - rect.y,
            );
        }
        Ok(Arc::new(out))
    }

    /// The route for the readback of an image: the request's priority and token.
    fn device_route(&self, gpu: Arc<Gpu>) -> GpuRoute {
        GpuRoute {
            gpu,
            range: FRONT_RANGE,
            spec: JobSpec::new(self.gpu_priority).owned_by(u64::from(self.src.id.0)),
            token: self.cancel.clone(),
            resident: None,
        }
    }

    /// Makes an image of the raw group again on the host (a group on the CPU path, a tile as
    /// [`Job::run_full_tile`] makes it).
    fn make_on_host(&mut self, source: PartSource) -> Result<RgbImage, RenderError> {
        match source {
            PartSource::Group(k) => {
                let params = self.params()?;
                let frame = self.frame()?;
                let plan = self.plan()?;
                self.group_on_host(&frame, &plan, &params, k)
            }
            PartSource::Tile(tx, ty) => {
                let (full, frame, rect) = self.tile_inputs(tx, ty, true)?;
                self.run_full_tile(&full, &frame, rect)
            }
            PartSource::LensGroup(k) => self.lens_make_group_on_host(k),
            PartSource::LensTile(tx, ty) => self.lens_make_tile_on_host(tx, ty),
        }
    }

    /// Puts a host image in the place of the cache entry of `source`.
    fn keep_host(&mut self, source: PartSource, image: &Arc<RgbImage>) {
        let Ok(params) = self.params() else { return };
        let key = params.key();
        let bytes = image.data.len() * 4;
        let mut st = lock(&self.g.state);
        match source {
            PartSource::Group(k) => {
                if let Some(groups) = st.groups.as_mut() {
                    groups.insert((key, k), Backing::Cpu(Arc::clone(image)), bytes);
                }
            }
            PartSource::Tile(tx, ty) => {
                if let Some(tiles) = st.tiles.as_mut() {
                    tiles.insert((key, tx, ty), Backing::Cpu(Arc::clone(image)), bytes);
                }
            }
            PartSource::LensGroup(_) | PartSource::LensTile(_, _) => {
                drop(st);
                self.lens_keep_host(source, image);
            }
        }
    }

    /// A reduced group failed on the device with `error`: the policy of [`Job::run_full_tile`] for a
    /// request that can fall back on its own. A shader that does not compile switches the raw chain
    /// off for the process; a strict policy fails the request; any other policy notes why the CPU
    /// makes this group. An error about the request's size (a buffer that does not fit, a frame the
    /// device refuses) is a property of the request and not of the photo, and the next one tries the
    /// device again.
    fn group_gpu_failed(&mut self, error: &GpuError) -> Result<(), RenderError> {
        let reason = error.to_string();
        self.device_refused = true;
        tracing::warn!(error = %reason, "the device failed on a reduced group; the CPU takes over");
        if matches!(error, GpuError::Shader(_)) {
            self.r.inner.raw_gpu_disabled.store(true, Ordering::SeqCst);
        }
        if self.opts.gpu_strict {
            return Err(RenderError::Gpu(reason));
        }
        if !matches!(
            error,
            GpuError::OutOfBudget { .. }
                | GpuError::BufferTooLarge { .. }
                | GpuError::InvalidInput(_)
        ) {
            self.g.raw_gpu_failed.store(true, Ordering::SeqCst);
        }
        self.note(&format!(
            "The graphics card could not render this frame, so the CPU did: {reason}."
        ));
        Ok(())
    }

    /// The prepared full-resolution chain (mosaic photos).
    pub fn full(&mut self, keep: bool) -> Result<Arc<FullChain>, RenderError> {
        let params = self.params()?;
        let key = params.key();
        let slot = usize::from(!params.vignetting);
        if let Some((k, f)) = &lock(&self.g.state).full[slot]
            && *k == key
        {
            return Ok(Arc::clone(f));
        }
        if let Some((k, f)) = &self.transient_full
            && *k == key
        {
            return Ok(Arc::clone(f));
        }
        let frame = self.frame()?;
        require_two_by_two(&frame)?;
        let plan = self.plan()?;
        let sigma = self.sigma()?;
        let t = Instant::now();
        let full = Arc::new(FullChain::with_method(
            &frame,
            &plan,
            &params,
            &sigma,
            self.opts.demosaic,
            self.opts.denoise,
            self.cancel,
        )?);
        self.runs.full_chains += 1;
        self.timings.raw_ms += t.elapsed().as_secs_f64() * 1000.0;
        if keep || (self.keep_chain && self.reserve_chain(&full)) {
            lock(&self.g.state).full[slot] = Some((key, Arc::clone(&full)));
        } else {
            self.transient_full = Some((key, Arc::clone(&full)));
        }
        Ok(full)
    }

    /// The chain, the decoded area and the rectangle of the tile `(tx, ty)` of the full-resolution
    /// raw group.
    fn tile_inputs(
        &mut self,
        tx: usize,
        ty: usize,
        keep: bool,
    ) -> Result<(Arc<FullChain>, Arc<FrameData>, Rect), RenderError> {
        let plan = self.plan()?;
        let frame = self.frame()?;
        let full = self.full(keep)?;
        let t = self.opts.tile_px.max(64);
        let rect = Rect::new(
            tx * t,
            ty * t,
            t.min(plan.out_w - tx * t),
            t.min(plan.out_h - ty * t),
        );
        Ok((full, frame, rect))
    }

    /// One 512 px tile of the full-resolution raw group as a host image (a tile on the device is read
    /// back, and the cache keeps the host image from then on).
    fn tile(&mut self, tx: usize, ty: usize, keep: bool) -> Result<Arc<RgbImage>, RenderError> {
        match self.tile_backing(tx, ty, keep)? {
            Backing::Cpu(image) => Ok(image),
            Backing::Gpu(resident) => self.demote(PartSource::Tile(tx, ty), &resident),
        }
    }

    /// One 512 px tile of the full-resolution raw group as the cache holds it: left on the device
    /// when the raw chain made it there and the caches keep their images there
    /// ([`Job::keeps_on_device`]), else a host image. A tile that is not kept (`keep` false) is
    /// always a host image.
    fn tile_backing(&mut self, tx: usize, ty: usize, keep: bool) -> Result<Backing, RenderError> {
        let params = self.params()?;
        let key = (params.key(), tx, ty);
        let on_device = self.keeps_on_device();
        if keep {
            let budget = self.g.tile_budget(on_device);
            let mut st = lock(&self.g.state);
            let tiles = st.tiles.get_or_insert_with(|| ByteLru::new(budget));
            if let Some(entry) = tiles.get(&key) {
                return Ok(entry.clone());
            }
        }
        self.check()?;
        let (full, frame, rect) = self.tile_inputs(tx, ty, keep)?;
        let t = Instant::now();
        let made = if keep && on_device {
            match self.run_full_tile_any(&full, &frame, rect, true)? {
                TileImage::Device(image) => {
                    let gpu = self.opts.gpu.clone().ok_or_else(|| {
                        RenderError::Image(
                            "A tile was left on a graphics card that is not attached.".to_owned(),
                        )
                    })?;
                    Backing::Gpu(Arc::new(ResidentImage::of_tile(image, &gpu)))
                }
                TileImage::Host(image) => Backing::Cpu(Arc::new(image)),
            }
        } else {
            Backing::Cpu(Arc::new(self.run_full_tile(&full, &frame, rect)?))
        };
        self.runs.tiles += 1;
        self.timings.raw_ms += t.elapsed().as_secs_f64() * 1000.0;
        if keep {
            let (bytes, budget) = (made.bytes(), self.g.tile_budget(on_device));
            lock(&self.g.state)
                .tiles
                .get_or_insert_with(|| ByteLru::new(budget))
                .insert(key, made.clone(), bytes);
        }
        Ok(made)
    }

    /// Makes the tiles of the 100 % view that cover `rect` and leaves them in the cache where they
    /// are made (on the device when the caches keep their images there), bringing no pixel to the
    /// host: the work ahead of a view ([`Renderer::prepare_tiles`]).
    pub fn warm_tiles(&mut self, rect: Rect) -> Result<(), RenderError> {
        let plan = self.plan()?;
        if rect.is_empty() || rect.x1() > plan.out_w || rect.y1() > plan.out_h {
            return Err(RenderError::Image(
                "The region is outside the photo.".to_owned(),
            ));
        }
        if plan.reduced {
            return self.group_backing(1).map(|_| ());
        }
        let t = self.opts.tile_px.max(64);
        for ty in rect.y / t..=(rect.y1() - 1) / t {
            for tx in rect.x / t..=(rect.x1() - 1) / t {
                self.check()?;
                self.tile_backing(tx, ty, true)?;
            }
        }
        Ok(())
    }

    /// The pixels a view of the 100 % path samples from: the full-resolution raw group over `rect`,
    /// out of the cached tiles. When every tile is on the device they stay there, and the sampler
    /// reads them in place ([`Pixels::Resident`]); else the host assembles the region
    /// ([`Job::region`]).
    pub(crate) fn region_pixels(&mut self, rect: Rect) -> Result<Pixels, RenderError> {
        let plan = self.plan()?;
        if !self.keeps_on_device()
            || plan.reduced
            || rect.is_empty()
            || rect.x1() > plan.out_w
            || rect.y1() > plan.out_h
        {
            return self.region(rect, true).map(|r| Pixels::Host(Arc::new(r)));
        }
        let t = self.opts.tile_px.max(64);
        let mut parts = Vec::new();
        for ty in rect.y / t..=(rect.y1() - 1) / t {
            for tx in rect.x / t..=(rect.x1() - 1) / t {
                self.check()?;
                match self.tile_backing(tx, ty, true)? {
                    Backing::Gpu(image) => parts.push(ResidentPart {
                        image,
                        at: (tx * t, ty * t),
                        source: PartSource::Tile(tx, ty),
                    }),
                    // A tile the CPU made: the host assembles the region (the tiles cached on the
                    // device are read back as they are pasted).
                    Backing::Cpu(_) => {
                        return self.region(rect, true).map(|r| Pixels::Host(Arc::new(r)));
                    }
                }
            }
        }
        Ok(Pixels::Resident { parts, rect })
    }

    /// The full-resolution raw group over `rect` (coordinates of the lens-cropped image), made of
    /// cached tiles when `keep` is set.
    pub fn region(&mut self, rect: Rect, keep: bool) -> Result<RgbImage, RenderError> {
        let plan = self.plan()?;
        if rect.is_empty() || rect.x1() > plan.out_w || rect.y1() > plan.out_h {
            return Err(RenderError::Image(
                "The region is outside the photo.".to_owned(),
            ));
        }
        if plan.reduced {
            let whole = self.group(1)?;
            return Ok(whole.extract(rect));
        }
        if !keep {
            // One call over the whole rectangle: the stage halos are paid once, not per tile.
            self.check()?;
            let frame = self.frame()?;
            let full = self.full(false)?;
            let t = Instant::now();
            let img = self.run_full_tile(&full, &frame, rect)?;
            self.runs.tiles += 1;
            self.timings.raw_ms += t.elapsed().as_secs_f64() * 1000.0;
            return Ok(img);
        }
        let t = self.opts.tile_px.max(64);
        let mut out = RgbImage::new(rect.w, rect.h);
        // The region keeps its place in the frame (an image made of tiles is not the whole frame).
        out.place = Placement {
            x0: rect.x,
            y0: rect.y,
            frame_width: plan.out_w,
            frame_height: plan.out_h,
        };
        let coords: Vec<(usize, usize)> = (rect.y / t..=(rect.y1() - 1) / t)
            .flat_map(|ty| (rect.x / t..=(rect.x1() - 1) / t).map(move |tx| (tx, ty)))
            .collect();
        // Without a device the tiles are made on the CPU, and a tile does not depend on another: a batch of them is made at
        // once (the same bytes as one at a time), then pasted below from the cache in the order of the grid.
        let batch = if self.opts.gpu.is_none() {
            (2 * rayon::current_num_threads().max(1)).min(MAX_CPU_TILE_BATCH)
        } else {
            1
        };
        for chunk in coords.chunks(batch) {
            if batch > 1 {
                self.make_cpu_tiles(chunk)?;
            }
            for &(tx, ty) in chunk {
                self.check()?;
                let tile = self.tile(tx, ty, keep)?;
                let tr = Rect::new(tx * t, ty * t, tile.width, tile.height);
                let ov = tr.intersect(&rect);
                out.paste(
                    &tile,
                    Rect::new(ov.x - tr.x, ov.y - tr.y, ov.w, ov.h),
                    ov.x - rect.x,
                    ov.y - rect.y,
                );
            }
        }
        Ok(out)
    }

    /// Makes the tiles `coords` of the full-resolution raw group that the cache does not hold, on the CPU, side by side, and
    /// keeps them in the cache. A tile is made from the photo's raw frame and the prepared chain alone, so each is the bytes
    /// [`Job::tile`] makes one at a time, whatever the number of threads. Only for a job without a device.
    fn make_cpu_tiles(&mut self, coords: &[(usize, usize)]) -> Result<(), RenderError> {
        let params = self.params()?;
        let key = params.key();
        let missing: Vec<(usize, usize)> = {
            let budget = self.g.tile_budget(false);
            let mut st = lock(&self.g.state);
            let tiles = st.tiles.get_or_insert_with(|| ByteLru::new(budget));
            coords
                .iter()
                .copied()
                .filter(|&(tx, ty)| tiles.get(&(key.clone(), tx, ty)).is_none())
                .collect()
        };
        if missing.len() < 2 {
            return Ok(());
        }
        self.check()?;
        let (full, frame, _) = self.tile_inputs(missing[0].0, missing[0].1, true)?;
        let plan = self.plan()?;
        let t = self.opts.tile_px.max(64);
        use rayon::prelude::*;
        // The chain's CPU copy (with the cell gains and the sigma map) is made on first use, with rayon inside. Made here, on
        // this thread, before any tile asks: a worker that made it while the others waited for it would run one of their tiles
        // while it waited, and every worker would then wait for the chain that the first one is still making.
        let _ = full.cpu_chain();
        let started = Instant::now();
        let made: Vec<Result<RgbImage, RenderError>> = missing
            .par_iter()
            .map(|&(tx, ty)| {
                self.cancel.check().map_err(|_| RenderError::Cancelled)?;
                let rect = Rect::new(
                    tx * t,
                    ty * t,
                    t.min(plan.out_w - tx * t),
                    t.min(plan.out_h - ty * t),
                );
                full.run_tile(&frame, rect)
            })
            .collect();
        self.timings.raw_ms += started.elapsed().as_secs_f64() * 1000.0;
        for (&(tx, ty), image) in missing.iter().zip(made) {
            let made = Backing::Cpu(Arc::new(image?));
            self.runs.tiles += 1;
            let (bytes, budget) = (made.bytes(), self.g.tile_budget(false));
            lock(&self.g.state)
                .tiles
                .get_or_insert_with(|| ByteLru::new(budget))
                .insert((key.clone(), tx, ty), made, bytes);
        }
        Ok(())
    }

    /// The full-resolution raw group over `rect` for an export's colour stage, left on the device when
    /// the raw chain made it there ([`TileImage`]): one call over the whole rectangle (the stage halos
    /// are paid once), nothing cached, no readback and no upload between the raw chain and the sampler
    /// that follows. A tile the CPU made, or the device made behind the CPU's front, comes back as a
    /// host image, as [`Job::region`] gives it.
    pub fn region_resident(&mut self, rect: Rect) -> Result<TileImage, RenderError> {
        let plan = self.plan()?;
        if rect.is_empty() || rect.x1() > plan.out_w || rect.y1() > plan.out_h {
            return Err(RenderError::Image(
                "The region is outside the photo.".to_owned(),
            ));
        }
        if plan.reduced {
            return self.region(rect, false).map(TileImage::Host);
        }
        self.check()?;
        let frame = self.frame()?;
        let full = self.full(false)?;
        let t = Instant::now();
        let img = self.run_full_tile_any(&full, &frame, rect, true)?;
        self.runs.tiles += 1;
        self.timings.raw_ms += t.elapsed().as_secs_f64() * 1000.0;
        Ok(img)
    }

    /// The device for the raw stages of a request and the stage that lets it run them, or `None` when
    /// the CPU runs them: there is no device, `stage` is not on, a device error ended the route for
    /// this photo or for the process, or the device is lost. Reads the options of the request's
    /// snapshot.
    ///
    /// # Errors
    ///
    /// [`RenderError::Gpu`] when the device is lost, or an earlier device error ended the route, and
    /// the policy is strict.
    fn raw_device(&mut self, stage: GpuStages) -> Result<Option<Arc<Gpu>>, RenderError> {
        match RawDevice::of(&self.opts, &self.r.inner, Some(&self.g), stage) {
            RawDevice::On(gpu) => Ok(Some(gpu)),
            RawDevice::Off => Ok(None),
            RawDevice::Ended => {
                // An earlier device error ended the route. A strict policy (`Require`) must not turn
                // that into a quiet CPU render of the next photo: it fails that photo too.
                if self.opts.gpu_strict {
                    return Err(RenderError::Gpu(
                        "an earlier error ended the use of the graphics card, and the strict setting does not let the CPU take over"
                            .to_owned(),
                    ));
                }
                Ok(None)
            }
            RawDevice::Lost(gpu) => {
                let why = gpu
                    .lost_reason()
                    .unwrap_or_else(|| "the device was lost".to_owned());
                if self.opts.gpu_strict {
                    return Err(RenderError::Gpu(why));
                }
                self.note(&format!(
                    "The graphics card stopped working, so the CPU did: {why}."
                ));
                Ok(None)
            }
        }
    }

    /// The route to the device for the raw chain of this request, or `None` when the CPU runs it:
    /// there is no device, the stage is not on ([`GpuStages::RAW_CHAIN`]), a device error ended the
    /// route for this photo or for the process, the device is lost, or the demosaic method is not the
    /// one the device runs (a test switch). Reads the options of the request's snapshot.
    ///
    /// The route runs R1 to R9 ([`FRONT_RANGE`]) when the raw front is on too
    /// ([`GpuStages::RAW_FRONT`]) and the photo's raw words are on the device ([`Job::resident`]
    /// uploads them on first use); when they cannot be put there the route runs R6 to R8
    /// ([`DEVICE_RANGE`]) behind the CPU's front, for the rest of the request.
    ///
    /// # Errors
    ///
    /// [`RenderError::Gpu`] when the device is lost, or an earlier device error ended the route, and
    /// the policy is strict; also when the upload fails under a strict policy.
    fn raw_route(&mut self) -> Result<Option<GpuRoute>, RenderError> {
        let Some(gpu) = self.raw_device(GpuStages::RAW_CHAIN)? else {
            return Ok(None);
        };
        if !device_runs_demosaic(&self.opts) {
            self.note(METHOD_NOT_ON_DEVICE_NOTE);
            return Ok(None);
        }
        if !device_runs_denoise(&self.opts) {
            self.note(DENOISE_NOT_ON_DEVICE_NOTE);
            return Ok(None);
        }
        let mut route = GpuRoute {
            gpu,
            range: DEVICE_RANGE,
            spec: JobSpec::new(self.gpu_priority).owned_by(u64::from(self.src.id.0)),
            token: self.cancel.clone(),
            resident: None,
        };
        if self.opts.gpu_stages.contains(GpuStages::RAW_FRONT) && !self.front_failed {
            let frame = self.frame()?;
            match self.resident(&route, &frame) {
                Ok(raw) => {
                    route.range = FRONT_RANGE;
                    route.resident = Some(raw);
                }
                Err(GpuError::Cancelled) => return Err(RenderError::Cancelled),
                Err(e) => {
                    let reason = e.to_string();
                    tracing::warn!(error = %reason, "the photo's raw words could not be put on the device; the CPU runs the raw front");
                    if self.opts.gpu_strict {
                        return Err(RenderError::Gpu(reason));
                    }
                    if self.restartable
                        && self
                            .raw_ranges
                            .iter()
                            .any(|r| r.range == FRONT_RANGE && r.device == ComputeDevice::Gpu)
                    {
                        // Earlier tiles of this export ran the front on the device: the rest must
                        // not run behind the CPU's front (one file, one device). Start again on
                        // the CPU, as for a device error in a tile: the photo's raw route is off, so
                        // that a render which goes on in this very request (a DNG, an export without
                        // the tail) makes every tile again on the CPU and not on R6..R8 behind the
                        // CPU's front, which is not the CPU reference.
                        self.raw_ranges.clear();
                        self.front_failed = true;
                        self.g.raw_gpu_failed.store(true, Ordering::SeqCst);
                        self.restart = Some(reason.clone());
                        return Err(RenderError::Gpu(reason));
                    }
                    self.front_failed = true;
                }
            }
        }
        Ok(Some(route))
    }

    /// The range this request expects its tiles to run on the device (what a CPU fall-back is
    /// recorded against): the whole chain when the raw front is on, whether or not the photo's words
    /// could be put on the device for this request (the tiles that did run behind the CPU's front say
    /// [`DEVICE_RANGE`] themselves).
    fn expected_range(&self) -> StageRange {
        if self.opts.gpu_stages.contains(GpuStages::RAW_FRONT) {
            FRONT_RANGE
        } else {
            DEVICE_RANGE
        }
    }

    /// The photo's raw words on the device: uploaded on first use as a job of `route`, kept in the
    /// photo's graph, and let go of with the photo's place among the [`RESIDENT_PHOTOS`] most recent
    /// ones (navigation, closing). Two requests for one photo upload once.
    ///
    /// # Errors
    ///
    /// [`GpuError::Cancelled`] when the request's token was set; the upload's errors (a frame that
    /// does not fit the device, the pool's budget).
    fn resident(
        &mut self,
        route: &GpuRoute,
        frame: &Arc<FrameData>,
    ) -> Result<Arc<DeviceRaw>, GpuError> {
        if let Some(raw) = self.g.resident() {
            self.r.touch_resident(&self.g);
            return Ok(raw);
        }
        let g = Arc::clone(&self.g);
        let _gate = lock(&g.upload_gate);
        if let Some(raw) = g.resident() {
            // Another request uploaded while this one waited at the gate.
            self.r.touch_resident(&g);
            return Ok(raw);
        }
        // Room for one more, when this is a photo the person is on: of the photos that already have
        // theirs on the device, the newest stays. (Any other photo is let go of after its upload if the
        // two the person is on are there; nothing is made room for.)
        if self.r.is_protected(self.src.id) {
            self.r.trim_resident(RESIDENT_PHOTOS - 1);
        }
        let raw = route.upload(frame)?;
        {
            let mut st = lock(&g.state);
            if st.fingerprint == Some(self.src.fingerprint) {
                st.resident = Some(Arc::clone(&raw));
            }
        }
        self.r.touch_resident(&g);
        // A photo that is neither the one looked at nor the one before it, uploaded while those two
        // are there (a thumbnail of the folder), serves this request and is let go of at once.
        self.r.trim_resident(RESIDENT_PHOTOS);
        self.runs.raw_uploads += 1;
        Ok(raw)
    }

    /// Notes where the raw range ran, once per device (the report lists each range once).
    fn record_range(&mut self, range: StageRange, device: ComputeDevice) {
        match self.raw_ranges.iter_mut().find(|r| r.range == range) {
            // A request that ran on both says CPU: the report is about the picture, and a mixed
            // request is a fall-back.
            Some(r) if r.device != device => r.device = ComputeDevice::Cpu,
            Some(_) => {}
            None => self.raw_ranges.push(RangeDevice { range, device }),
        }
    }

    /// The device for the view stages of this request, or `None` when the CPU makes the frame:
    /// there is no device, none of the view stages is on ([`VIEW_STAGES`]), a device error ended the
    /// route for this photo or for the process, or the device is lost. Reads the options of the
    /// request's snapshot.
    ///
    /// # Errors
    ///
    /// [`RenderError::Gpu`] when the device is lost, or an earlier device error ended the route, and
    /// the policy is strict.
    pub(crate) fn view_gpu(&mut self) -> Result<Option<ViewGpu>, RenderError> {
        let Some(gpu) = self.opts.gpu.clone() else {
            return Ok(None);
        };
        let stages = VIEW_STAGES
            .into_iter()
            .filter(|s| self.opts.gpu_stages.contains(*s))
            .fold(GpuStages::NONE, GpuStages::union);
        if stages.is_empty() {
            return Ok(None);
        }
        // Show skin areas is tinted on the CPU's pixels.
        if self.face_view.is_some() {
            return Ok(None);
        }
        if self.g.view_gpu_failed.load(Ordering::SeqCst)
            || self.r.inner.view_gpu_disabled.load(Ordering::SeqCst)
        {
            // As for the raw chain: a strict policy must not turn an earlier error into a quiet CPU
            // frame of the next request.
            if self.opts.gpu_strict {
                return Err(RenderError::Gpu(
                    "an earlier error ended the use of the graphics card, and the strict setting does not let the CPU take over"
                        .to_owned(),
                ));
            }
            return Ok(None);
        }
        if gpu.is_lost() {
            let why = gpu
                .lost_reason()
                .unwrap_or_else(|| "the device was lost".to_owned());
            if self.opts.gpu_strict {
                return Err(RenderError::Gpu(why));
            }
            self.note(&format!(
                "The graphics card stopped working, so the CPU did: {why}."
            ));
            return Ok(None);
        }
        Ok(Some(ViewGpu { gpu, stages }))
    }

    /// A view stage failed on the device with `error`. A shader that does not compile switches the
    /// view stages off for the process. A strict policy fails the request; any other policy notes
    /// why the CPU makes this frame, and ends the route for the photo (view caches may then hold
    /// frames of both devices, which differ within the tolerances of the kernels; viewing only,
    /// `docs/17-gpu.md` section 9). An error about the request and not about the device leaves the
    /// route open: a buffer that does not fit (out of budget, too large), and a refusal by one of our
    /// own input checks ([`GpuError::InvalidInput`], raised before any device work, so trying again
    /// costs nothing). The CPU makes this frame and the next one tries the device again; the refusal
    /// is logged as a warning once per photo (later ones at debug level), and every one is noted in
    /// the frame's report.
    ///
    /// # Errors
    ///
    /// [`RenderError::Gpu`] under a strict policy.
    pub(crate) fn view_gpu_failed(&mut self, error: &GpuError) -> Result<(), RenderError> {
        let reason = error.to_string();
        self.device_refused = true;
        self.cpu_reason.get_or_insert_with(|| reason.clone());
        if matches!(error, GpuError::InvalidInput(_)) {
            if self.g.view_input_warned.swap(true, Ordering::SeqCst) {
                tracing::debug!(error = %reason, "a view was refused by an input check; the CPU makes this frame");
            } else {
                tracing::warn!(error = %reason, "a view was refused by an input check; the CPU makes this frame and the device is tried again on the next");
            }
        } else {
            tracing::warn!(error = %reason, "the device failed on a view; the CPU takes over");
        }
        if matches!(error, GpuError::Shader(_)) {
            self.r.inner.view_gpu_disabled.store(true, Ordering::SeqCst);
        }
        // The levels of the photo are what is cheapest to make again: a device that has no room gives them up first.
        if matches!(
            error,
            GpuError::OutOfBudget { .. } | GpuError::BufferTooLarge { .. }
        ) {
            self.g.with_levels(|s| s.clear());
        }
        if self.opts.gpu_strict {
            return Err(RenderError::Gpu(reason));
        }
        if !matches!(
            error,
            GpuError::OutOfBudget { .. }
                | GpuError::BufferTooLarge { .. }
                | GpuError::InvalidInput(_)
        ) {
            self.g.view_gpu_failed.store(true, Ordering::SeqCst);
        }
        self.note(&format!(
            "The graphics card could not render this frame, so the CPU did: {reason}."
        ));
        Ok(())
    }

    /// Runs one tile of the full-resolution chain: the stages the renderer runs on the device go
    /// there (the route above), everything else on the CPU. A device error ends the route for the
    /// photo, never for one tile:
    ///
    /// * strict policy (`Require`): the error fails the render ([`RenderError::Gpu`]);
    /// * an export (`restartable`): the render asks to start again on the CPU
    ///   ([`Job::take_gpu_restart`]), so that one file is wholly device or wholly CPU. It asks the
    ///   same when its first tiles ran on the device and the route went away between two tiles
    ///   (the device was lost, or another request ended the photo's or the process's use of it);
    /// * any other request (a 100 % tile, a viewport region): this tile runs on the CPU, with a note,
    ///   and so does every later request for the photo. The tile cache may then hold tiles of both
    ///   devices, which differ within the tolerances of the kernels (viewing only).
    ///
    /// A cancelled render stays cancelled.
    fn run_full_tile(
        &mut self,
        full: &FullChain,
        frame: &FrameData,
        rect: Rect,
    ) -> Result<RgbImage, RenderError> {
        match self.run_full_tile_any(full, frame, rect, false)? {
            TileImage::Host(image) => Ok(image),
            TileImage::Device(_) => Err(RenderError::Image(
                "A tile was left on the graphics card where the host's was asked for.".to_owned(),
            )),
        }
    }

    /// [`run_full_tile`](Self::run_full_tile) that may leave the tile on the device (`device`): the
    /// range R1..R9 from the photo's resident words ends there ([`FullChain::run_tile_gpu_device`]);
    /// every other way a tile is made (the CPU, the range R6..R8 behind the CPU's front) gives a host
    /// image. The policy is the same: a device error ends the route for the photo, an export asks to
    /// start again on the CPU, a cancelled render stays cancelled.
    fn run_full_tile_any(
        &mut self,
        full: &FullChain,
        frame: &FrameData,
        rect: Rect,
        device: bool,
    ) -> Result<TileImage, RenderError> {
        let expected =
            self.opts.gpu.is_some() && self.opts.gpu_stages.contains(GpuStages::RAW_CHAIN);
        let route = self.raw_route()?;
        if route.is_none()
            && expected
            && self.restartable
            && self
                .raw_ranges
                .iter()
                .any(|r| r.device == ComputeDevice::Gpu)
        {
            // The first tiles of this export ran on the device and the route has gone away since:
            // another request failed on the device (the flags above belong to the photo and to the
            // process, not to this export), or the device was lost between two tiles. The rest of
            // the file must not be made on the CPU: start again on the CPU, as for an error of the
            // device in one of the tiles.
            let reason = "the graphics card was no longer available while the photo was rendering"
                .to_owned();
            self.raw_ranges.clear();
            self.restart = Some(reason.clone());
            return Err(RenderError::Gpu(reason));
        }
        if let Some(route) = route {
            let made = if device && route.range == FRONT_RANGE {
                full.run_tile_gpu_device(rect, &route)
                    .map(|image| TileImage::Device(Arc::new(image)))
            } else {
                full.run_tile_gpu(frame, rect, &route).map(TileImage::Host)
            };
            match made {
                Ok(img) => {
                    self.record_range(route.range, ComputeDevice::Gpu);
                    return Ok(img);
                }
                Err(GpuError::Cancelled) => return Err(RenderError::Cancelled),
                Err(e) => {
                    let reason = e.to_string();
                    tracing::warn!(error = %reason, "the device failed on a tile; the CPU takes over");
                    if matches!(e, GpuError::Shader(_)) {
                        self.r.inner.raw_gpu_disabled.store(true, Ordering::SeqCst);
                    }
                    if self.opts.gpu_strict {
                        return Err(RenderError::Gpu(reason));
                    }
                    self.g.raw_gpu_failed.store(true, Ordering::SeqCst);
                    if self.restartable {
                        self.raw_ranges.clear();
                        self.restart = Some(reason.clone());
                        return Err(RenderError::Gpu(reason));
                    }
                    self.note(&format!(
                        "The graphics card could not render this frame, so the CPU did: {reason}."
                    ));
                }
            }
        }
        if expected {
            self.record_range(self.expected_range(), ComputeDevice::Cpu);
        }
        full.run_tile(frame, rect).map(TileImage::Host)
    }

    /// Whether the last error was a device error that asks the export to start again on the CPU
    /// (see [`Job::run_full_tile`]). Clears the request, drops what the device had made and adds the
    /// note. The photo's route is already off, so the restart runs on the CPU from the first tile.
    pub fn take_gpu_restart(&mut self) -> bool {
        let Some(reason) = self.restart.take() else {
            return false;
        };
        self.raw_ranges.clear();
        self.gpu_restarted = true;
        self.note(&format!(
            "The graphics card could not render this photo, so the CPU did: {reason}."
        ));
        true
    }

    /// Whether this request was made again on the CPU after a device error
    /// ([`Job::take_gpu_restart`] took a restart): the typed form of the note that says so, for an
    /// export that is more than one render ([`FullImage::fell_back_to_cpu`](super::frame::FullImage::fell_back_to_cpu)).
    pub(crate) fn gpu_restarted(&self) -> bool {
        self.gpu_restarted
    }

    /// Whether every tile (or the whole image, for camera-processed photos) that `rect` needs is
    /// cached.
    pub fn tiles_ready(&mut self, rect: Rect) -> Result<bool, RenderError> {
        let plan = self.plan()?;
        let params = self.params()?;
        let key = params.key();
        let st = lock(&self.g.state);
        if plan.reduced {
            return Ok(st.groups.as_ref().is_some_and(|g| g.contains(&(key, 1))));
        }
        let t = self.opts.tile_px.max(64);
        let Some(tiles) = st.tiles.as_ref() else {
            return Ok(false);
        };
        for ty in rect.y / t..=(rect.y1() - 1) / t {
            for tx in rect.x / t..=(rect.x1() - 1) / t {
                if !tiles.contains(&(key.clone(), tx, ty)) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// The colour plan (C1 to C8).
    pub fn color(&mut self) -> Result<Arc<ColorPlan>, RenderError> {
        let key: ColorKey = color_key(self.src);
        if let Some(c) = &lock(&self.g.state).color
            && c.key == key
        {
            return Ok(Arc::clone(c));
        }
        let t = Instant::now();
        let plan = Arc::new(color_plan(self.src)?);
        self.runs.color_plans += 1;
        self.timings.plans_ms += t.elapsed().as_secs_f64() * 1000.0;
        lock(&self.g.state).color = Some(Arc::clone(&plan));
        Ok(plan)
    }

    /// The key [`Job::grade`] gives the plan of an output, without building the chain.
    ///
    /// # Errors
    ///
    /// The errors of [`Job::color`].
    pub fn grade_key(
        &mut self,
        target: OutputTarget,
        dither: bool,
    ) -> Result<GradeKey, RenderError> {
        let color = self.color()?;
        let settings = &self.src.settings;
        let background = self.background_for(settings, PlanStop::Output)?;
        let objects = self.objects_for(settings, PlanStop::Output)?;
        let req = GradeRequest {
            target,
            dither,
            looks: self.r.inner.looks.as_ref(),
            background: background.as_ref(),
            objects: objects.as_ref(),
        };
        Ok(super::color::grade_key(self.src, &color, &req))
    }

    /// The grade plan (C9 to C13) for an output.
    pub fn grade(
        &mut self,
        target: OutputTarget,
        dither: bool,
    ) -> Result<Arc<GradePlan>, RenderError> {
        self.grade_to(target, dither, PlanStop::Output)
    }

    /// [`Job::grade`] for the plan that ends at `stop`: the Output, or a node's mask (the mask view).
    pub fn grade_to(
        &mut self,
        target: OutputTarget,
        dither: bool,
        stop: PlanStop,
    ) -> Result<Arc<GradePlan>, RenderError> {
        self.grade_to_in(self.src, target, dither, stop)
    }

    /// [`Job::grade_to`] for the settings of `src`, which is the request's photo or the photo as the mask view of one
    /// row reads it ([`Job::prepare_mask_view`]).
    fn grade_to_in(
        &mut self,
        src: &PhotoSource,
        target: OutputTarget,
        dither: bool,
        stop: PlanStop,
    ) -> Result<Arc<GradePlan>, RenderError> {
        let color = self.color()?;
        let background = self.background_for(&src.settings, stop)?;
        let objects = self.objects_for(&src.settings, stop)?;
        let req = GradeRequest {
            target,
            dither,
            looks: self.r.inner.looks.as_ref(),
            background: background.as_ref(),
            objects: objects.as_ref(),
        };
        // Build the plan's key without building the chain: the key is part of the plan, so the
        // cheap way to know whether a cached plan matches is to build the key text first.
        let wanted = grade_key_to(src, &color, &req, stop);
        let cached = {
            let mut st = lock(&self.g.state);
            let cache = st.grade.get_or_insert_with(|| ByteLru::new(8));
            cache.get(&wanted).map(Arc::clone)
        };
        if let Some(plan) = cached {
            // A look that was replaced by Neutral says so on every frame, not only the first.
            for w in &plan.warnings {
                self.note(w);
            }
            return Ok(plan);
        }
        let t = Instant::now();
        let plan = Arc::new(grade_plan_to(src, &color, &req, stop)?);
        self.runs.grade_plans += 1;
        self.timings.plans_ms += t.elapsed().as_secs_f64() * 1000.0;
        for w in &plan.warnings {
            self.note(w);
        }
        lock(&self.g.state)
            .grade
            .get_or_insert_with(|| ByteLru::new(8))
            .insert(plan.key.clone(), Arc::clone(&plan), 1);
        Ok(plan)
    }

    /// The geometry of the settings on this file, without the lens's bend: orientation, turns,
    /// straightening, crop and the perspective correction. Enough for the sides of the canvas and the size of the output, and
    /// what the lens's own plan is made from.
    pub fn base_geometry(&self) -> Geometry {
        let geometry = Geometry::new(self.src.exif_orientation(), &self.src.settings);
        let perspective = self.src.settings.input().crop.and_then(|c| c.perspective);
        geometry.with_correction(perspective.map(|p| {
            p.correction(focal_diagonals(
                &self.src.raw.meta,
                self.src.sensor.as_ref(),
            ))
        }))
    }

    /// The geometry of the settings on this file, through the lens's bend (L4, `docs/21` section 4)
    /// when the photo has one: Anamorphic above 0, or Edges above 0 on a lens with distortion.
    ///
    /// The bend and its zoom are made once per photo from the lens plan, on the full-resolution
    /// canvas, so every scale and every tile of the photo shares one map. Without a bend this is
    /// [`Job::base_geometry`], and its `Debug` text (which the frame and display keys carry) names
    /// the bend, so a slider move is a new key.
    ///
    /// # Errors
    ///
    /// The errors of [`Job::lens_ctx`].
    pub fn geometry(&mut self) -> Result<Geometry, RenderError> {
        let base = self.base_geometry();
        let warp = self.lens_ctx()?.and_then(|ctx| ctx.warp);
        Ok(base.with_warp(warp))
    }

    /// The size of the final image at full resolution: the lens-cropped image, turned, straightened
    /// and cropped.
    pub fn final_size(&mut self) -> Result<(usize, usize), RenderError> {
        let plan = self.plan()?;
        Ok(self.base_geometry().output_size(plan.out_w, plan.out_h))
    }
}

/// The colour space a target is encoded in.
pub(crate) fn color_space_of(target: OutputTarget) -> ColorSpace {
    match target {
        OutputTarget::Viewport | OutputTarget::DisplayP3 => ColorSpace::DisplayP3,
        OutputTarget::Srgb => ColorSpace::Srgb,
        OutputTarget::Rec2020 => ColorSpace::Rec2020,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A renderer with no device renders every photo's raw chain on the CPU, whether or not the photo
    /// has a graph or a device error ended its route, and asking makes no graph. (The cases with a
    /// device are in `tests/render_gpu.rs`, which opens one.)
    #[test]
    fn without_a_device_the_raw_chain_is_on_the_cpu_and_asking_changes_nothing() {
        let r = Renderer::neutral_only().expect("the render thread");
        let photo = PhotoId(7);
        assert!(r.raw_on_cpu(photo));
        assert!(r.existing_graph(photo).is_none(), "asking made a graph");
        // The photo has a graph whose route a device error ended, and the process's route is off too.
        r.graph(photo).raw_gpu_failed.store(true, Ordering::SeqCst);
        r.inner.raw_gpu_disabled.store(true, Ordering::SeqCst);
        assert!(r.raw_on_cpu(photo));
        assert!(r.raw_on_cpu(PhotoId(8)));
        // The checks the route makes say the same: no device, the CPU.
        let opts = r.options();
        assert!(matches!(
            RawDevice::of(&opts, &r.inner, None, GpuStages::RAW_CHAIN),
            RawDevice::Off
        ));
        assert!(device_runs_demosaic(&RenderOptions {
            demosaic: Method::AdaptiveRatio,
            ..RenderOptions::default()
        }));
        assert!(!device_runs_demosaic(&RenderOptions {
            demosaic: Method::Menon,
            ..RenderOptions::default()
        }));
    }

    /// A build without the `force-demosaic` feature has no switch: nothing reads the environment
    /// and a renderer made from the default options demosaics with the default method.
    #[cfg(not(feature = "force-demosaic"))]
    #[test]
    fn without_the_test_feature_nothing_can_force_the_method() {
        assert_eq!(forced_demosaic(), None);
        assert_eq!(RenderOptions::default().demosaic, DEFAULT_METHOD);
    }

    /// With the feature on and the variable unset (the normal state of every test run), the
    /// options still start at the default method.
    #[cfg(feature = "force-demosaic")]
    #[test]
    fn the_test_feature_changes_nothing_while_the_variable_is_unset() {
        if std::env::var_os("YM_FORCE_DEMOSAIC").is_none() {
            assert_eq!(forced_demosaic(), None);
            assert_eq!(RenderOptions::default().demosaic, DEFAULT_METHOD);
        }
    }
}
