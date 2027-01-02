//! Frames: geometry-sampled camera RGB, the per-pixel colour pass (CPU or GPU), viewport and fit
//! frames, full-resolution renders and pixel readouts.
//!
//! Every frame is made the same way (`docs/01` section Render graph, "Geometry ... applied when
//! sampling for display and export"):
//!
//! 1. choose the raw group's resolution from the zoom (never upscaled: the image has at least as
//!    many pixels as the viewport shows; 1/4 below 25 % zoom, 1/2 up to 50 %, full above),
//! 2. build the [`Grid`] that maps output pixels to positions in that image
//!    through orientation, straighten and crop,
//! 3. sample the raw group's camera RGB (copy, bicubic, or box-filtered bilinear when shrinking),
//! 4. run the colour chain over the sampled pixels: C1 to C13 on the CPU reference path, or the same
//!    chain as one compute pass when a GPU is attached (the two agree within the parity tolerances
//!    of `ym-gpu`), and
//! 5. paint the letterbox where the grid found no photo.
//!
//! # Output sharpening (the last stage)
//!
//! With `DevelopSettings::output_sharpening` above 0 (the default is 100) a view takes another
//! road between steps 4 and 5 (`docs/01` Render graph, `docs/algorithms/04-output-sharpening.md`):
//! the colour chain stops at C12 and produces display-linear f32 for the view **grown by the
//! stage's receptive field** on every side (`ViewSharpening::halo`, private); that frame is cached
//! (`DisplayFrame`, private, so moving the slider samples and colours nothing again); the stage then
//! sharpens the photo's own pixels in it at the scale `s = (the long edge shown) / (the long
//! edge rendered at full resolution)`, the border is cut off, and C13 (the transfer function and
//! the dither, at the pixel's position in the view) makes the 8-bit frame. The border makes a
//! view at 100 % or a pan of it equal the corresponding part of the whole picture; where the
//! photo itself ends (the letterbox) the stage mirrors at the photo's edge, as it does at the
//! edge of an export. Thumbnails and look tiles take the same road at their own `s`. The Before
//! view, the histogram and pixel readouts do not (they are not the finished picture). A view
//! magnified above 100 % runs the stage on the 100 % picture it magnifies (`s = 1`, the pixels an
//! export holds, over the part of the picture the view covers with a margin) and magnifies the
//! sharpened picture with the same Catmull-Rom filter, so the stage always sees the pixel grid it
//! was made for (`ViewSharpening::frame_geometry`, private).
//!
//! # Raster masks
//!
//! A chain with raster rows (Brush now) makes u16 planes for them before the colour pass
//! (`docs/algorithms/06` section 5): Grow, Feather and Refine edges are spatial, so a pixel depends on
//! the photo around it by the masks' receptive field `H`. A pass therefore makes its planes the way an
//! export tile is made: from the picture the colour pass makes **grown by `H` and cut to the photo's
//! extent** (`RasterRead`, private), sampled again over that wider area (the device sampler, or the CPU's),
//! with the window sums clipped to the extent and not to the view. A zoomed or panned view sees the
//! photo go on past its edge, equals the export of its size within the plane bound, and a band of a cut
//! view makes its planes from the band grown by `H`, so the bands are the view in one piece and stay on
//! the device. The paper around the photo has no plane.
//!
//! Because geometry is applied *before* the pointwise colour chain, a crop or a rotation never
//! re-runs a raw or colour group, and the colour chain only touches the pixels that are shown.
//!
//! # On the device
//!
//! With a GPU and the view stages on (`RenderOptions::gpu_stages`), steps 3 to 5 and the output
//! sharpening are one device job per frame: sampler, C1 to C12, stage and C13 fused, one readback
//! of the RGBA8 frame (`device` module). A member of the stage set that is off keeps its host
//! boundary; a device error makes the whole frame again on the CPU with a note; a view too big for
//! one storage binding is cut into bands with the same pixels (`banded`). The display-linear frame
//! under the stage stays resident on the device, so a move of the Output slider is one small job.
//! A view magnified above 100 % is a device job too: the device sharpens the 100 % picture under the
//! view and the magnification kernel (`ym_gpu::kernels::magnify`, the CPU reference's taps and sums
//! bit for bit, C13 fused) makes the RGBA8 frame; a magnified view whose 100 % picture or RGBA8 frame
//! does not fit one binding is cut into bands of rows like any other view (each band reads the 100 %
//! picture under its rows). Where the device does not run the tail the CPU sharpens and magnifies
//! (`magnify_and_encode`). The CPU stage, where it runs, is cut into strips that each look at the
//! cancel token (`sharpen_photo`).
//!
//! # The device frame
//!
//! The native viewport asks for its frames with [`FrameOutput::Device`]
//! ([`Renderer::viewport_frame_to`]): a frame the device makes is then not read back but handed over
//! as a [`DeviceFrame`] (the pool buffer the kernels wrote), which the viewport draws straight into
//! its surface on the same queue (`docs/17-gpu.md` section 16). The bytes are those of the readback.
//! A frame the CPU makes (no device, a device error, a stage that is off) is a host frame whatever was
//! asked; every other request reads back as before.

mod device;
mod export_tail;
mod face_areas;
mod face_pass;
mod film_pass;
pub mod level;
pub(crate) mod removal_pass;
mod spots_pass;

use std::borrow::Cow;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Weak};

use rayon::prelude::*;
use ym_color::consts::Vec3;
use ym_color::display::{ColorChain, Frame, Layout, OutputTarget, View};
use ym_color::mask::{
    PhotoFrame, PhotoMap, PhotoSpot, PixelAt, RasterPlanes, accent_display_linear,
};
use ym_color::mask_raster::{Area, CpuPlanes, PlaneJob};
use ym_color::uniform;
use ym_gpu::cpu::magnify::{MagnifyMap, magnify_with};
use ym_gpu::cpu::output_sharpen::{OutputSharpen, scale_for_edges};
use ym_gpu::cpu::sampler::{GridPositions, SamplerGrid, photo_positions};
use ym_gpu::cpu::tint::overlay_interleaved;
use ym_gpu::cpu::{Rect, RgbImage};
use ym_gpu::device::{Gpu, GpuError};
use ym_gpu::kernels::copy::Piece;
use ym_gpu::kernels::mask_raster::{PlaneKey, RasterTile, fit_tile, max_binding_bytes};
use ym_gpu::pool::PooledBuffer;
use ym_gpu::queue::{CancelToken, JobSpec, Priority};
use ym_gpu::tail::{TailRoute, colour_device_tile_to_host, colour_tile_to_host};

use self::device::{
    Bounds, CameraSource, DeviceDisplay, DeviceInput, DisplayJob, GatherJob, GrownInput,
    GrownSource, PlainJob, PlaneTile, Rgba8, TailJob, TailWork, Upload, ViewRoute,
};
pub use self::export_tail::{BAND_DEPTH, GpuBands, TailRequest};
use self::film_pass::{Cover, FilmRender, OwnedPlanes};
use super::color::{GradePlan, PhotoSource, color_key};
use super::geometry::{Affine, Geometry, Grid, oriented_to_sensor, sensor_to_oriented};
use super::graph::{
    Backing, ComputeDevice, Job, PartSource, Pixels, RenderReport, Renderer, ResidentPart,
    TileImage,
};
use super::perspective::{GuideLine, LineError, SolvedAngles, focal_diagonals};
use super::schedule::{
    NO_TILES, Shape, Tile, area_bytes, camera_bytes, picture_bytes, sample_tiles, search_cut,
    tiles_of,
};
use super::thumbs::{Tap, signal_source};
use super::viewport::{MapFrom, ViewportState};
use super::{FrameZoom, RenderError};
use crate::settings::{NodeId, NormRect, Orientation};

/// A finished 8-bit frame: RGBA, Display P3 for the viewport, sRGB for thumbnails.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderedFrame {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// `4 * width * height` bytes, row-major. Alpha is 255 everywhere (the letterbox is painted).
    /// Empty when the frame stayed on the device ([`RenderedFrame::on_device`]).
    pub rgba: Vec<u8>,
    /// The frame on the device, for a request that asked for one ([`FrameOutput::Device`]) and
    /// that the device made; [`RenderedFrame::rgba`] is then empty. `None` for every other frame.
    pub on_device: Option<DeviceFrame>,
    /// False when the frame was made from a coarser image than the zoom asks for because the
    /// full-resolution tiles were not ready ([`FrameOptions::coarse_only`]).
    pub sharp: bool,
    /// What the request did.
    pub report: RenderReport,
}

impl RenderedFrame {
    /// The bytes the frame holds, on the host or on the device (what a cache of frames keeps
    /// alive; the device pool's ledger counts the device's).
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.rgba.len()
            + self
                .on_device
                .as_ref()
                .map_or(0, |d| usize::try_from(d.byte_len()).unwrap_or(usize::MAX))
    }

    /// The RGBA8 bytes on the host: [`RenderedFrame::rgba`], or the device frame read back (one
    /// device job; tests, and a viewport that cannot draw the device's buffer).
    ///
    /// # Errors
    ///
    /// The device's error when the frame is on a device that is gone or fails.
    pub fn host_rgba(&self) -> Result<Cow<'_, [u8]>, GpuError> {
        match &self.on_device {
            Some(frame) => frame.read().map(Cow::Owned),
            None => Ok(Cow::Borrowed(&self.rgba)),
        }
    }
}

/// Where a finished frame's bytes go (`docs/17-gpu.md` section 16).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FrameOutput {
    /// Read back into [`RenderedFrame::rgba`]: every consumer but the native viewport.
    #[default]
    Host,
    /// Kept on the device when the device makes the frame ([`RenderedFrame::on_device`]): the
    /// native viewport, which draws it from there. A frame the CPU makes is a host frame anyway.
    Device,
}

/// A finished RGBA8 frame that stayed on the device: the pool buffer the view job's kernels wrote,
/// not read back (`docs/17-gpu.md` section 16). Its bytes are those [`RenderedFrame::rgba`] would
/// hold: `4 * width * height` of them from offset 0, row-major, R, G, B, A per pixel (a
/// little-endian `u32` per pixel with R in the low byte), Display P3 sRGB-encoded for a viewport.
///
/// The buffer is on loan from the device's pool: it counts against the device's memory budget while
/// any clone of the frame lives, and goes back to the pool when the last one is dropped. Work that
/// reads it (a present on the same queue) is submitted before the frame is dropped, and the queue
/// runs it before any later job that is given the same buffer.
#[derive(Clone)]
pub struct DeviceFrame {
    buffer: Arc<PooledBuffer>,
    width: usize,
    height: usize,
    gpu: Weak<Gpu>,
}

impl std::fmt::Debug for DeviceFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceFrame")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("buffer", &*self.buffer)
            .finish_non_exhaustive()
    }
}

impl PartialEq for DeviceFrame {
    /// The same buffer (a frame served again from the cache is the same frame).
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.buffer, &other.buffer)
            && (self.width, self.height) == (other.width, other.height)
    }
}

impl DeviceFrame {
    /// Width in pixels.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// The size of the frame in bytes: `4 * width * height`.
    #[must_use]
    pub fn byte_len(&self) -> u64 {
        4 * self.width as u64 * self.height as u64
    }

    /// The storage buffer that holds the frame: [`DeviceFrame::byte_len`] bytes from offset 0
    /// (the wgpu buffer may be longer, its pool size class). [`PooledBuffer::binding`] binds exactly
    /// the frame's bytes.
    #[must_use]
    pub fn buffer(&self) -> &PooledBuffer {
        &self.buffer
    }

    /// Whether the frame lives on `gpu` (a [`Weak`] of the device handle: two handles are the same
    /// device exactly when they point to the same allocation, which a live `Weak` keeps from being
    /// reused).
    #[must_use]
    pub fn is_on(&self, gpu: &Weak<Gpu>) -> bool {
        Weak::ptr_eq(&self.gpu, gpu)
    }

    /// The device the frame lives on, while it is there.
    #[must_use]
    pub fn device(&self) -> Option<Arc<Gpu>> {
        self.gpu.upgrade()
    }

    /// Whether a request on `gpu` (the renderer's device now) may serve this frame from a cache:
    /// the same device, and not lost.
    fn usable_with(&self, gpu: Option<&Arc<Gpu>>) -> bool {
        gpu.is_some_and(|g| self.is_on(&Arc::downgrade(g)) && !g.is_lost())
    }

    /// Reads the frame back to the host: one job of viewport priority on its device.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shutdown`] when the device is gone, else the job's error.
    pub fn read(&self) -> Result<Vec<u8>, GpuError> {
        let gpu = self.device().ok_or(GpuError::Shutdown)?;
        let buffer = Arc::clone(&self.buffer);
        let bytes = usize::try_from(self.byte_len()).unwrap_or(usize::MAX);
        let mut rgba = gpu.run(JobSpec::new(Priority::Viewport), move |ctx, token| {
            device::read_job(ctx, token, &buffer)
        })?;
        rgba.truncate(bytes);
        Ok(rgba)
    }
}

/// The frame of a viewport state (an alias that names the use).
pub type ViewportFrame = RenderedFrame;
/// The frame of a photo at Fit (an alias that names the use).
pub type FitFrame = RenderedFrame;

/// Options of [`Renderer::viewport_frame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameOptions {
    /// Never compute full-resolution tiles: when the zoom needs them and they are not cached yet,
    /// serve the frame from the reduced image (blurry but immediate) and mark it not sharp. The app
    /// then asks for the tiles at `TileNeural` priority and renders again.
    pub coarse_only: bool,
    /// Do not read or write the frame cache.
    pub no_cache: bool,
}

/// The longest side of a magnifier patch ([`Renderer::perspective_patch`]), pixels.
pub const MAX_PATCH_SIDE_PX: usize = 1024;

/// Display values under a point, 0 to 255 per channel (`sample_pixel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PixelSample {
    /// Red.
    pub r: u8,
    /// Green.
    pub g: u8,
    /// Blue.
    pub b: u8,
}

/// The chroma of the colour under a point (`sample_chroma`): the point of the chroma plane,
/// `(e1·v, e2·v)` of a LogC4 value (`ym_color::warp::chroma_of`), read at the place [`ChromaTap`] names.
/// The Colour warp's plane and the Colour range's centre are the same plane (the axes of C9,
/// `ym_color::grade::E1` and `E2`).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ChromaSample {
    /// Along `e1`, red against cyan.
    pub a: f64,
    /// Along `e2`, green against blue.
    pub b: f64,
    /// The tone: the mean of the three LogC4 codes of the same colour (`ym_color::uniform::tone_of`), so a page can
    /// set a Colour Uniform target without converting a colour (`docs/32` section 3.11).
    pub tone: f64,
}

/// Where in a node [`Renderer::sample_chroma_at`] reads the chroma (`docs/23` section 9).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ChromaTap {
    /// At the input of the node's colour warp, after the node's own trim and grade: the colours the
    /// warp's pins take hold of (Pick colour of the Colour warp).
    #[default]
    WarpInput,
    /// At the node's own input, the picture it reads before its trim and its grade: the colours a
    /// Colour range on the node selects on (Pick colour of a Colour range).
    NodeInput,
}

/// What a full-resolution render produces.
///
/// The first target is the picture of a JPEG, TIFF or PNG: orientation, straighten and crop are
/// baked into the pixels. The other two are the two images a DNG holds (`docs/09`, "Pixels" and
/// `ym_export::dng::DngParams`): the raw pixels stay as the sensor wrote them, the user's turns go
/// into the `Orientation` tag and a crop without a straighten angle into the default crop tags, so
/// that other editors can undo them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FullTarget {
    /// Display-linear RGB in the output's primaries (C1 to C12): what the JPEG, TIFF and PNG
    /// writers resize in linear light and encode. Orientation (the camera's and the user's),
    /// straighten and crop are applied.
    DisplayLinear(OutputTarget),
    /// The DNG's raw pixels: C1 to C11 decoded back to linear AWG4, in the buffer's own
    /// orientation (after the lens stage's auto crop), neither turned nor, without a straighten
    /// angle, cropped: the user's crop is then [`FullImage::window`] for the writer to put in the
    /// default crop tags. With a straighten angle the angle and the crop are baked in (a DNG has no
    /// rotated crop), still unturned, and `window` is `None`. Made without R8 capture sharpening (a
    /// DNG carries none). With a look that includes its own display rendering, the pixels are instead
    /// the scene values that the cine rendering turns into that picture
    /// ([`ym_color::display::ColorChain::apply_dng_pixel`]).
    DngLinearAwg4,
    /// The DNG's preview: the exact render in sRGB (display-linear, Rec.709 primaries) in the
    /// buffer's orientation, cropped and straightened as the user sees it, so it has the size of
    /// [`FullImage::window`] when the raw pixels carry one. Made without R8 capture sharpening, like
    /// the raw pixels, and never with output sharpening.
    DngPreview,
}

impl FullTarget {
    /// Whether this is one of the two images of a DNG, which carries no sharpening: the renders
    /// of both run with R8 capture sharpening off (`docs/09`, "What a DNG carries").
    #[must_use]
    pub fn is_dng(self) -> bool {
        matches!(self, Self::DngLinearAwg4 | Self::DngPreview)
    }
}

/// A request for [`Renderer::render_full`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FullRequest {
    /// What to produce.
    pub target: FullTarget,
}

/// A rectangle of whole pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PixelWindow {
    /// Left edge.
    pub x: usize,
    /// Top edge.
    pub y: usize,
    /// Width.
    pub width: usize,
    /// Height.
    pub height: usize,
}

/// A full-resolution image (see [`FullTarget`] for what is applied), interleaved f32.
#[derive(Debug, Clone, PartialEq)]
pub struct FullImage {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// `3 * width * height` samples, `r, g, b` per pixel, row-major. Pixels outside the straightened
    /// photo are zero.
    pub rgb: Vec<f32>,
    /// What the samples are.
    pub target: FullTarget,
    /// For [`FullTarget::DngLinearAwg4`]: the user's crop in pixels of this image, for the DNG's
    /// default crop tags (`None`: the whole image, or the crop was baked in with a straighten
    /// angle). Always `None` for the other targets.
    pub window: Option<PixelWindow>,
    /// What the render did.
    pub report: RenderReport,
    /// The device failed during this render and the CPU made the picture again (the note in
    /// [`RenderReport::notes`] says why): the picture is the CPU reference's. The typed signal for an
    /// export that is more than one render (a DNG is its raw pixels and its preview), so that the
    /// file is wholly device or wholly CPU (`docs/17-gpu.md` section 9): the render that follows
    /// a fallen-back one runs on the CPU too, and one that fell back after the first went on the
    /// device is made again on the CPU.
    pub fell_back_to_cpu: bool,
    /// The picture's bytes in the memory ledger, for as long as the image (or a clone) lives: the
    /// render's working set is released when it returns, the picture is not (`docs/26` H-13).
    pub held: crate::scheduler::Held,
}

// ---------------------------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------------------------

pub(crate) use ym_gpu::cpu::sampler::Sampled;

/// Samples the `w x h` output pixels at offset `off` of `grid` from `src`, an image whose pixel
/// `(0, 0)` is buffer pixel `origin`: camera RGB through the geometry, with a mask of the pixels
/// that fell outside the photo.
///
/// The arithmetic is `ym-gpu`'s CPU port of the device sampler ([`ym_gpu::cpu::sampler`], the
/// reference of the kernel and the one implementation): a [`Grid`] only hands it the
/// numbers of its position chain ([`Grid::sampler_grid`]). The port is a verbatim move of what this
/// function was, and `tests::the_sampler_of_ym_gpu_is_the_function_this_was` keeps the old code and
/// requires the same bits.
pub(crate) fn sample_to_camera(
    src: &RgbImage,
    origin: (usize, usize),
    grid: &Grid,
    off: (usize, usize),
    w: usize,
    h: usize,
) -> Sampled {
    ym_gpu::cpu::sampler::sample_to_camera(src, origin, &grid.sampler_grid(), off, w, h)
}

/// Where the pixels of a view come from once the raw group is there.
// One of these lives for the length of a frame, and a `Grid` carries the lens's bend now (a few more
// numbers, kept `Copy` on purpose), so the image variant is a little over the lint's size: boxing it
// would only add an allocation per frame.
#[allow(clippy::large_enum_variant)]
enum ViewSource {
    /// Camera RGB: `pixels` is a window of the raw group whose pixel (0, 0) is buffer pixel `origin`
    /// (on the device, the images that cover the rectangle that starts there), sampled through `grid`.
    Image {
        pixels: Pixels,
        origin: (usize, usize),
        grid: Grid,
    },
    /// Nothing of the photo is in view.
    Empty,
}

/// A view ready to be sampled: the raw group's pixels and the geometry that maps the view onto them
/// (steps 1 and 2 of the module documentation). Sampling itself is the next step, on the CPU
/// ([`PreparedView::sample_host`]) or on the device (`frame::device`).
pub(crate) struct PreparedView {
    source: ViewSource,
    /// The reduction of the raw group the pixels come from.
    pub scale: usize,
    /// False when the view was made from a coarser image than its zoom asks for.
    pub sharp: bool,
    width: usize,
    height: usize,
    /// The device's position tables are snapped ([`SamplerGrid::snapped_positions`]): a view of the viewport (a window
    /// or a band of a level) gives a pixel of the picture the same source position whichever window or band is rendered.
    snap_positions: bool,
}

impl PreparedView {
    /// Samples the view on the CPU ([`sample_to_camera`]); the time goes to `sample_ms`. Pixels that
    /// are on the device are read back first ([`Job::host_pixels`]; the read is not sampling time).
    ///
    /// # Errors
    ///
    /// [`RenderError::Cancelled`], and what reading the pixels back or making them on the CPU says.
    fn sample_host(&self, job: &mut Job<'_>) -> Result<Arc<Sampled>, RenderError> {
        let (w, h) = (self.width, self.height);
        let sampled = match &self.source {
            // A view that reads nothing of the photo is all paper whatever is in the buffer: no need
            // to bring a picture back from the device for that.
            ViewSource::Image {
                pixels: Pixels::Resident { .. },
                ..
            } if self.window_rect().is_none() => Sampled {
                img: RgbImage::new(w, h),
                outside: Some(vec![1; w * h]),
            },
            ViewSource::Image {
                pixels,
                origin,
                grid,
            } => {
                let image = job.host_pixels(pixels)?;
                let t = std::time::Instant::now();
                let sampled = sample_to_camera(&image, *origin, grid, (0, 0), w, h);
                job.timings.sample_ms += t.elapsed().as_secs_f64() * 1000.0;
                sampled
            }
            ViewSource::Empty => Sampled {
                img: RgbImage::new(w, h),
                outside: Some(vec![1; w * h]),
            },
        };
        Ok(Arc::new(sampled))
    }

    /// The rectangle the view reads from the buffer, and the rectangle of the pixels it reads it
    /// from; the two are equal when the view reads all of it (no copy then). The read rectangle is
    /// where the pixels sample from, widened by 3 px for the filters (as the 100 % path reads its
    /// region) and cut by the image: sampling from the window gives the same pixels as from the
    /// whole image (the filters never reach beyond it, and where the window is cut by the image's
    /// own edge the clamp is the same). The window is what the device job takes, so a view of part
    /// of a large group (a band of a cut view, a zoomed fit view) takes only that part. No pixel is
    /// copied. `None` when the view reads nothing of the photo (a band of a letterbox that is all
    /// paper): there is nothing to upload, and a window of the whole image would count against the
    /// binding (and go up to the device) for a frame the sampler leaves empty.
    fn window_rect(&self) -> Option<(Rect, Rect)> {
        let ViewSource::Image {
            pixels,
            origin,
            grid,
        } = &self.source
        else {
            return None;
        };
        let whole = pixels.rect(*origin);
        let (x0, y0, x1, y1) = grid.source_bounds(0, 0, self.width, self.height, 3)?;
        let want = Rect::new(x0, y0, x1 - x0, y1 - y0).intersect(&whole);
        Some((if want.is_empty() { whole } else { want }, whole))
    }

    /// The geometry of the view as plain data, when it has pixels: what places a pixel of the view in the photo
    /// frame ([`SamplerGrid::photo_position`]) for the mask shapes of the nodes.
    fn photo_grid(&self) -> Option<SamplerGrid> {
        match &self.source {
            ViewSource::Image { grid, .. } => Some(grid.sampler_grid()),
            ViewSource::Empty => None,
        }
    }

    /// What a device job starts from for this view, and the bounding box of the pixels inside the
    /// photo in the sampled picture. With the sampler on the device the window of the pixels is the
    /// job's input: uploaded as camera RGB when it is on the host, gathered in place when it is on
    /// the device `route` runs on; otherwise (no sampler on the device, or the pixels are on another
    /// device) the CPU samples and the sampled pixels are uploaded.
    ///
    /// With `positions` the pixels' places in the photo come with them (six planes): the sampler writes them,
    /// or the host computes them for the picture it sampled.
    ///
    /// # Errors
    ///
    /// As [`PreparedView::sample_host`].
    fn device_input(
        &self,
        job: &mut Job<'_>,
        route: &ViewRoute,
        positions: bool,
    ) -> Result<(DeviceInput, Option<Bounds>), RenderError> {
        let _span = ym_gpu::perf::span(ym_gpu::perf::Stage::DeviceInput);
        let (w, h) = (self.width, self.height);
        if route.stages.sampler
            && let ViewSource::Image {
                pixels,
                origin,
                grid,
            } = &self.source
            && let Some((want, whole)) = self.window_rect()
        {
            let camera = match pixels {
                Pixels::Host(image) => {
                    let (image, origin) = if want == whole {
                        (Arc::clone(image), *origin)
                    } else {
                        (
                            Arc::new(image.extract(want.relative_to(&whole))),
                            (want.x, want.y),
                        )
                    };
                    Some((CameraSource::Host(image), origin))
                }
                Pixels::Resident { parts, .. }
                    if parts.iter().all(|p| p.image.is_on(&route.gpu_ref())) =>
                {
                    let pieces = parts
                        .iter()
                        .flat_map(|p| {
                            p.image.pieces().iter().map(|q| Piece {
                                at: (p.at.0 + q.at.0, p.at.1 + q.at.1),
                                image: Arc::clone(&q.image),
                            })
                        })
                        .collect();
                    Some((
                        CameraSource::Resident {
                            pieces,
                            window: want,
                        },
                        (want.x, want.y),
                    ))
                }
                Pixels::Resident { .. } => None,
            };
            if let Some((source, origin)) = camera {
                return Ok((
                    DeviceInput::Camera {
                        source,
                        origin,
                        grid: Box::new(
                            grid.sampler_grid()
                                .with_snapped_positions(self.snap_positions),
                        ),
                        width: w,
                        height: h,
                        positions,
                    },
                    self.inside_bounds(),
                ));
            }
        }
        let sampled = self.sample_host(job)?;
        let bounds = inside_bounds(sampled.outside.as_deref(), w, h);
        let planes = positions.then(|| match self.photo_grid() {
            Some(g) => (photo_positions(&g, (0, 0), w, h), g.photo_frame()),
            // Nothing of the photo is in view: every pixel is outside and none is computed.
            None => (vec![0.0; 2 * w * h], PhotoFrame::new(1.0, 1.0, 1.0)),
        });
        Ok((DeviceInput::Sampled(Upload::of(&sampled, planes)), bounds))
    }

    /// The bounding box `(x0, y0, x1, y1)` (exclusive ends) of the pixels of the view that are inside
    /// the photo, found from the geometry alone (no pixel is touched); `None` when none is. It is
    /// what the CPU finds in the mask of a sampled view ([`inside_bounds`]).
    fn inside_bounds(&self) -> Option<Bounds> {
        match &self.source {
            ViewSource::Image { grid, .. } => {
                grid.sampler_grid()
                    .inside_bounds((0, 0), self.width, self.height)
            }
            ViewSource::Empty => None,
        }
    }

    /// Bytes of the camera RGB window an upload of this view would need (3 planes of f32), when the
    /// view has pixels to sample.
    fn source_window_bytes(&self) -> Option<u64> {
        let (want, _) = self.window_rect()?;
        Some(camera_bytes(want.w, want.h))
    }
}

// ---------------------------------------------------------------------------------------------
// The colour pass on the CPU
// ---------------------------------------------------------------------------------------------

/// The pixels a tile's working set is reserved for: the tile and the raw stages' halo around it. Under a
/// perspective correction a tile reads a source rectangle that can be larger than itself (up to 2424 x 2044
/// for a tile of 1024), so the largest one over the picture's tiles counts where it is larger
/// (`docs/40` section 2.6). Without a correction it is `(tile + allowance)^2`.
fn tile_working_px(
    grid: &SamplerGrid,
    (fw, fh): (usize, usize),
    tile: usize,
    allowance: usize,
) -> u64 {
    let square = ((tile + allowance) as u64).pow(2);
    if grid.perspective.is_none() {
        return square;
    }
    let source = |ox: usize, oy: usize| {
        grid.source_bounds(ox, oy, tile.min(fw - ox), tile.min(fh - oy), 3)
            .map_or(0, |(x0, y0, x1, y1)| {
                ((x1 - x0 + allowance) as u64) * ((y1 - y0 + allowance) as u64)
            })
    };
    (0..fh)
        .step_by(tile)
        .flat_map(|oy| (0..fw).step_by(tile).map(move |ox| source(ox, oy)))
        .fold(square, u64::max)
}

/// Paints the paper over the pixels the mask marks as outside the photo.
fn paint_letterbox(rgba: &mut [u8], outside: Option<&[u8]>, background: [u8; 3]) {
    let Some(outside) = outside else { return };
    rgba.par_chunks_mut(4)
        .zip(outside.par_iter())
        .for_each(|(d, &o)| {
            if o != 0 {
                d[0] = background[0];
                d[1] = background[1];
                d[2] = background[2];
                d[3] = 255;
            }
        });
}

/// The positions in the photo of the pixels of a window of `grid` for a chain whose mask shapes read them, and
/// the render's photo frame: what [`Frame::with_photo`] takes. `None` for a chain with no shape or a view with
/// nothing of the photo in it.
struct PhotoPositions<'a> {
    map: GridPositions<'a>,
    frame: PhotoFrame,
}

fn photo_positions_of<'a>(
    chain: &ColorChain,
    grid: Option<&'a SamplerGrid>,
    off: (usize, usize),
) -> Option<PhotoPositions<'a>> {
    let grid = grid.filter(|_| chain.uses_photo_position())?;
    Some(PhotoPositions {
        map: GridPositions::new(grid, off),
        frame: grid.photo_frame(),
    })
}

/// `frame` with the positions in the photo of its pixels, when there are any.
fn with_photo<'a>(frame: Frame<'a>, positions: &'a Option<PhotoPositions<'a>>) -> Frame<'a> {
    match positions {
        Some(p) => frame.with_photo(&p.map, p.frame),
        None => frame,
    }
}

/// The edge of the tiles of an export that has a Film node (`film_pass`), in pixels.
const FILM_TILE_PX: usize = 1536;
/// The tile edge from which an export with a Film node takes [`FILM_TILE_PX`] instead (the default, 1024; a
/// smaller tile was asked for on purpose, as the tests do to cut a frame into many).
const FILM_TILE_FROM_PX: usize = 1024;

/// What the colour pass of a chain reads besides its camera RGB: the raster planes of its mask rows, or, for a
/// chain with a Film node, those and the pictures the Film nodes made (`film_pass`).
pub(crate) enum Planes {
    /// Raster planes over the picture, as ever.
    Raster(CpuPlanes),
    /// Raster planes over their window and the Film nodes' pictures, in absolute pixels.
    Film(OwnedPlanes),
}

impl RasterPlanes for Planes {
    fn value(&self, plane: usize, x: usize, y: usize) -> f64 {
        match self {
            Self::Raster(p) => p.value(plane, x, y),
            Self::Film(p) => p.value(plane, x, y),
        }
    }

    fn film(&self, node: u32, x: usize, y: usize) -> Option<[f32; 3]> {
        match self {
            Self::Raster(_) => None,
            Self::Film(p) => p.film(node, x, y),
        }
    }

    fn removal(&self, node: u32, x: usize, y: usize) -> Option<([f32; 3], f32)> {
        match self {
            Self::Raster(_) => None,
            Self::Film(p) => p.removal(node, x, y),
        }
    }
}

/// `frame` with the planes of its window, when the chain has any.
fn with_rasters<'a>(frame: Frame<'a>, planes: &'a Option<Planes>) -> Frame<'a> {
    match planes {
        Some(p) => frame.with_rasters(p),
        None => frame,
    }
}

/// The raster planes (`docs/algorithms/06` section 5) of a window of a view or an export on the CPU reference
/// path, or `None` for a chain with no raster row or a view with nothing of the photo in it.
///
/// `sampled` is the camera RGB of `grown`, an area of the output (absolute pixels; its first pixel is the pixel
/// `off` of the grid `grid`), `frame` the whole output image the window sums are clipped to, and `window` the
/// part of `grown` the planes are returned for (a tile of an export, or the part of a view that has the photo in
/// it). The guide is the Input's luma of every pixel of `grown` ([`ColorChain::guide_pixel`]), found only when a
/// row refines its edges.
fn cpu_rasters(
    chain: &ColorChain,
    sampled: &Sampled,
    grid: Option<&SamplerGrid>,
    off: (usize, usize),
    areas: (Area, Area, Area),
) -> Option<CpuPlanes> {
    let (frame, grown, window) = areas;
    let grid = grid.filter(|_| chain.uses_planes())?;
    let photo = grid.photo_frame();
    let (w, h) = (sampled.img.width, sampled.img.height);
    let guide: Option<Vec<f64>> = (chain.uses_rasters() && chain.rasters().needs_guide_in(&photo))
        .then(|| {
            let plane = w * h;
            (0..plane)
                .into_par_iter()
                .map(|i| {
                    let d = &sampled.img.data;
                    chain.guide_pixel([
                        f64::from(d[i]),
                        f64::from(d[plane + i]),
                        f64::from(d[2 * plane + i]),
                    ])
                })
                .collect()
        });
    let map = GridPositions::new(grid, off);
    let outside = sampled.outside.as_deref();
    let position = |x: usize, y: usize| {
        if outside.is_some_and(|o| o[y * w + x] != 0) {
            None
        } else {
            Some(map.position(x, y))
        }
    };
    let planes = if chain.uses_rasters() {
        chain.rasters().planes(&PlaneJob {
            photo,
            grown,
            frame,
            window,
            position: &position,
            guide: guide.as_deref(),
        })
    } else {
        CpuPlanes {
            width: window.w,
            height: window.h,
            planes: Vec::new(),
        }
    };
    Some(planes)
}

/// The `w x h` pixels at `(x, y)` of a sampled picture, with their part of the mask of the pixels outside the photo.
fn crop_sampled(s: &Sampled, x: usize, y: usize, w: usize, h: usize) -> Sampled {
    let outside = s.outside.as_ref().map(|o| {
        let width = s.img.width;
        (0..h)
            .flat_map(|j| {
                o[(y + j) * width + x..(y + j) * width + x + w]
                    .iter()
                    .copied()
            })
            .collect::<Vec<u8>>()
    });
    Sampled {
        img: s.img.extract(Rect::new(x, y, w, h)),
        outside,
    }
}

/// The photo's extent in the pixels of a view: the box around every pixel the view's sampler counts as
/// photo (`SamplerGrid::photo_box` of the view's own grid). It is the frame the raster masks' window
/// sums are clipped to and the Film and Blur pictures are made over, so it holds a pixel the photo
/// covers only in part as well. The photo is the final image of `(fw, fh)` pixels that `view_to_final`
/// maps the view onto; `whole_canvas` is set where the view shows beside a frame that is the whole
/// crop canvas, and the photo is then seen beyond it ([`Grid::cut_to`]). It depends on the view's map
/// alone, not on the part of the view asked for.
fn view_frame(
    grid: &SamplerGrid,
    view_to_final: &Affine,
    (fw, fh): (usize, usize),
    whole_canvas: bool,
) -> Area {
    let window = (!whole_canvas)
        .then(|| view_to_final.inverse())
        .flatten()
        .map(|back| {
            let (ax, ay) = back.apply(0.0, 0.0);
            let (bx, by) = back.apply(fw as f64, fh as f64);
            [ax.min(bx), ay.min(by), ax.max(bx), ay.max(by)]
        });
    match (*grid).with_window(window).photo_box() {
        Some((x0, y0, x1, y1)) => Area {
            x: x0,
            y: y0,
            w: (x1 - x0) as usize,
            h: (y1 - y0) as usize,
        },
        None => Area::default(),
    }
}

/// The final image of `(fw, fh)` pixels in the pixels of a view: the box `view_frame` finds for it where the photo
/// covers all of it, and the same box where a perspective correction or a turned photo leaves borders blank.
fn image_box(grid: &SamplerGrid, view_to_final: &Affine, (fw, fh): (usize, usize)) -> Area {
    view_to_final
        .inverse()
        .and_then(|back| {
            let (ax, ay) = back.apply(0.0, 0.0);
            let (bx, by) = back.apply(fw as f64, fh as f64);
            grid.window_box([ax.min(bx), ay.min(by), ax.max(bx), ay.max(by)])
        })
        .map_or_else(Area::default, |(x0, y0, x1, y1)| Area {
            x: x0,
            y: y0,
            w: (x1 - x0) as usize,
            h: (y1 - y0) as usize,
        })
}

/// A power of two no smaller than the largest cell of a coarse grid in the Film, Blur and mask passes.
const CELL_ALIGN_PX: i64 = 128;

/// The extent that holds `all`, starting a whole number of [`CELL_ALIGN_PX`] before the photo's first pixel: the
/// coarse grids of the passes count their cells from the extent's first pixel, and so the photo's cells are where
/// they are in a render of the photo alone. An extent that starts at the photo's first pixel is `all`.
fn extent_around(all: Area, photo: Area) -> Area {
    let lead = |all: i64, photo: i64| (all - photo).rem_euclid(CELL_ALIGN_PX);
    let (dx, dy) = (lead(all.x, photo.x), lead(all.y, photo.y));
    Area {
        x: all.x - dx,
        y: all.y - dy,
        w: all.w + dx as usize,
        h: all.h + dy as usize,
    }
}

/// Where the raster masks of a pass look: the picture the colour pass makes (`read`, the view, or the view grown by
/// the stage's border) is **grown by the masks' receptive field** and cut to the photo's extent, so that a pixel
/// near the edge of the picture sees the photo go on, as it does in an export at the view's scale
/// (`docs/algorithms/06` section 5.2). All the areas are in pixels of the photo's extent (its first pixel is
/// `(0, 0)`), which is the coordinate system of an export of the same size.
#[derive(Clone)]
pub(crate) struct RasterRead {
    /// The view the planes are made from: `read` grown by the receptive field and cut to the photo's extent.
    pub spec: ViewSpec,
    /// The photo's extent: the planes' window sums are clipped to it, and the Film, Face Refinement, Blur and Removal
    /// pictures are made over it.
    pub frame: Area,
    /// The final image within the extent ([`FilmRender::build`]).
    pub image: Area,
    /// The area the sampled picture of `spec` covers.
    pub grown: Area,
    /// The part of `grown` that has planes: the picture the colour pass makes, where the photo is.
    pub window: Area,
    /// The picture the colour pass makes. Its pixels outside `window` are paper and have no plane.
    pub extent: Area,
    /// The view of the picture the colour pass makes, before it is grown: a tile of the planes samples its own grown window
    /// from it.
    pub read: ViewSpec,
    /// Where the photo's extent starts in the view's pixels: the areas above are counted from it.
    pub origin: (i64, i64),
}

/// The raster read of the picture `read` makes for `chains`, or `None` when no chain has a raster row or none
/// of the photo is in the picture.
fn raster_read(
    job: &mut Job<'_>,
    read: &ViewSpec,
    chains: &[&ColorChain],
    grid: Option<&SamplerGrid>,
) -> Result<Option<RasterRead>, RenderError> {
    // The Before view runs no node, so its chain has no spatial step: nothing is read beyond the view and no plane or
    // Film picture is made (`docs/23` section 5.12).
    if read.before {
        return Ok(None);
    }
    let films_any = chains.iter().any(|c| c.has_films());
    let Some(grid) = grid.filter(|_| films_any || chains.iter().any(|c| c.uses_planes())) else {
        return Ok(None);
    };
    let whole_canvas = job.cut_to_image && job.geometry()?.crop == NormRect::FULL;
    let size = job.final_size()?;
    // Two boxes of the view's own grid: the photo (the final image at the view's scale), which every size and place is
    // taken from, and the pixels to be made, which hold the canvas beside it where the view shows that (`whole_canvas`).
    // Under a perspective correction the photo need not cover the final image, and the canvas may show none of a part of
    // it: the image's box is its own, and the extent holds it whole.
    let photo = image_box(grid, &read.view_to_final, size);
    let shown = view_frame(grid, &read.view_to_final, size, whole_canvas);
    let shown = if shown.is_empty() {
        shown
    } else {
        ym_color::schedule::union_area(shown, photo)
    };
    let frame = extent_around(shown, photo);
    // The picture the colour pass makes is read as wide as the scheduler infers for the chain's spatial steps: the masks'
    // receptive field and the Film nodes' halos (`ym_color::schedule`). Each chain has its own Film nodes: the chains of an
    // overlay view are the output's and the shown node's, which are different parts of the graph (the shown node's chain may
    // hold Film nodes the output's has not, or the output's a Face Refinement node the shown node's has not), so a chain's
    // reach is the one of its own nodes and not of the first chain that has any.
    let extent = Area::whole(frame.w, frame.h);
    let image = Area {
        x: photo.x - frame.x,
        y: photo.y - frame.y,
        ..photo
    };
    let mut films: Vec<Option<FilmRender>> = Vec::with_capacity(chains.len());
    for chain in chains {
        films.push(if films_any {
            FilmRender::build(job, chain, extent, image, read.target)?
        } else {
            None
        });
    }
    let picture = Area::whole(read.out_w, read.out_h);
    let window = picture.intersect(&frame);
    if window.is_empty() {
        return Ok(None);
    }
    let photo = grid.photo_frame();
    // The area the picture is asked for, grown to hold, whole, the face regions the pixels of the view demand
    // (`FilmRender::widen`) of every chain. The regions are in the photo's extent (its first pixel is (0, 0)) and `picture`,
    // `window` and `frame` are in the view's pixels, so the window is carried to the extent and the wider area back.
    let in_extent = Area {
        x: window.x - frame.x,
        y: window.y - frame.y,
        ..window
    };
    let asked = films.iter().flatten().fold(picture, |asked, f| {
        let wide = f.widen(in_extent);
        ym_color::schedule::union_area(
            asked,
            Area {
                x: wide.x + frame.x,
                y: wide.y + frame.y,
                ..wide
            },
        )
    });
    let grown = chains
        .iter()
        .zip(&films)
        .map(|(c, film)| {
            c.schedule_in(&photo, &|id| film.as_ref().and_then(|f| f.reach_of(id)))
                .infer(asked, &frame)
                .source
        })
        .fold(Area::default(), ym_color::schedule::union_area);
    let spec = ViewSpec {
        out_w: grown.w,
        out_h: grown.h,
        view_to_final: Affine::scale_translate(1.0, 1.0, grown.x as f64, grown.y as f64)
            .then(&read.view_to_final),
        ..read.clone()
    };
    let in_frame = |a: Area| Area {
        x: a.x - frame.x,
        y: a.y - frame.y,
        ..a
    };
    Ok(Some(RasterRead {
        spec,
        frame: extent,
        image,
        grown: in_frame(grown),
        window: in_frame(window),
        extent: in_frame(picture),
        read: read.clone(),
        origin: (frame.x, frame.y),
    }))
}

/// What a CPU colour pass needs for the raster masks of its chain: where they look, and the device route (the
/// sampler of the wider picture runs on the device when the route has it).
#[derive(Clone, Copy, Default)]
struct RasterCtx<'a> {
    read: Option<&'a RasterRead>,
    route: Option<&'a ViewRoute>,
}

/// The wider picture a device job makes the raster planes of `read` from, as a device input, or the tiles of it when it does
/// not fit one binding and no chain in `chains` has a Film node (the Film nodes read the wider picture whole). The planes
/// are the same bytes either way: a plane does not depend on the window it is made in (`docs/17` D4 and D5).
fn grown_input(
    job: &mut Job<'_>,
    route: &ViewRoute,
    read: Option<&RasterRead>,
    chains: &[&ColorChain],
) -> Result<Option<GrownInput>, RenderError> {
    let Some(read) = read else { return Ok(None) };
    let key = plane_key(job, &read.spec)?;
    let tileable = chains.iter().all(|c| !c.has_films());
    // The wider picture in one piece, unless it cannot fit (its four planes are over the bindings before its camera
    // window is looked at) and the planes can be made in tiles.
    let frame_fits = picture_bytes(read.spec.out_w, read.spec.out_h) <= route.band_bytes;
    let mut whole = None;
    if frame_fits || !tileable {
        let prepared = prepare_view(job, &read.spec)?;
        let (input, _) = prepared.device_input(job, route, true)?;
        if input.fits(route) || !tileable {
            return Ok(Some(GrownInput {
                source: GrownSource::Whole(input),
                read: read.clone(),
                key,
            }));
        }
        whole = Some(input);
    }
    if let Some(tiles) = plane_tiles(job, route, read, chains)? {
        return Ok(Some(GrownInput {
            source: GrownSource::Tiles(tiles),
            read: read.clone(),
            key,
        }));
    }
    // Not even the smallest tile fits: the one piece goes on, to be refused for its size.
    let input = match whole {
        Some(input) => input,
        None => {
            let prepared = prepare_view(job, &read.spec)?;
            prepared.device_input(job, route, true)?.0
        }
    };
    Ok(Some(GrownInput {
        source: GrownSource::Whole(input),
        read: read.clone(),
        key,
    }))
}

/// The raster planes of a view in tiles: the picture the colour pass makes is cut by [`search_cut`] (the fewest, the largest
/// sides halved in turn) into tiles whose wider pictures, each the tile's window grown by the masks' receptive field and cut
/// to the photo's extent as the scheduler infers it, fit the route's bindings. A tile's first column is an even distance
/// from the picture's (two codes share a word). `None` when not even the smallest tile fits (a resource limit of the device:
/// the CPU answers, with its reason).
fn plane_tiles(
    job: &mut Job<'_>,
    route: &ViewRoute,
    rr: &RasterRead,
    chains: &[&ColorChain],
) -> Result<Option<Vec<PlaneTile>>, RenderError> {
    let prepared = prepare_view_with(job, &rr.spec, false)?;
    let Some(grid) = prepared.photo_grid() else {
        return Ok(None);
    };
    let photo = grid.photo_frame();
    let schedules: Vec<_> = chains
        .iter()
        .map(|c| c.schedule_in(&photo, &|_| None))
        .collect();
    let grown_of = |window: Area| {
        schedules
            .iter()
            .map(|s| s.infer(window, &rr.frame).source)
            .fold(Area::default(), ym_color::schedule::union_area)
    };
    // Where to start the rows: what the wider picture of one full-width row allows, from its area. A start only.
    let probe = Area {
        x: rr.extent.x,
        y: rr.extent.y + (rr.extent.h / 2) as i64,
        w: rr.extent.w,
        h: 1,
    }
    .intersect(&rr.window);
    let rows_guess = (!probe.is_empty()).then(|| {
        let grown = grown_of(probe);
        let fit_rows = (route.band_bytes / picture_bytes(grown.w, 1).max(1)) as usize;
        fit_rows.saturating_sub(grown.h.saturating_sub(1)).max(1)
    });
    // The tiles of a shape, each with the extent it writes and the wider picture it reads; `None` when a tile's does not fit.
    // The areas first (they are arithmetic).
    let layout_of = |tiles: &[Tile]| -> Option<Vec<(Area, Area)>> {
        let mut layout: Vec<(Area, Area)> = Vec::new();
        for &(tx, ty, tw, th) in tiles {
            let extent = Area {
                x: rr.extent.x + tx as i64,
                y: rr.extent.y + ty as i64,
                w: tw,
                h: th,
            };
            let window = extent.intersect(&rr.window);
            // A tile with no photo in it has no sampled picture and reads 0 (the planes are cleared first).
            if window.is_empty() {
                continue;
            }
            let grown = grown_of(window);
            if area_bytes(&grown) > route.band_bytes
                || max_binding_bytes(grown.w, grown.h) > route.limits.binding_bytes
            {
                return None;
            }
            layout.push((extent, grown));
        }
        Some(layout)
    };
    let tile_spec = |grown: &Area| ViewSpec {
        out_w: grown.w,
        out_h: grown.h,
        view_to_final: Affine::scale_translate(
            1.0,
            1.0,
            (grown.x + rr.origin.0) as f64,
            (grown.y + rr.origin.1) as f64,
        )
        .then(&rr.read.view_to_final),
        ..rr.read.clone()
    };
    let shape = search_cut(
        rr.extent.w,
        rr.extent.h,
        rows_guess,
        true,
        0,
        &mut |_, tiles| {
            let Some(layout) = layout_of(tiles) else {
                return Ok(None);
            };
            // The camera windows (they prepare a view each).
            let mut pixels = 0u64;
            for (_, grown) in &layout {
                let tile_view = prepare_view(job, &tile_spec(grown))?;
                if tile_view
                    .source_window_bytes()
                    .is_some_and(|b| b > route.source_bytes)
                {
                    return Ok(None);
                }
                pixels += area_bytes(grown) / 16;
            }
            Ok::<Option<u64>, RenderError>(Some(pixels))
        },
    )?;
    let Some(shape) = shape else { return Ok(None) };
    // The chosen shape's tiles, each with the sampled picture of its own.
    let Some(layout) = layout_of(&shape.tiles(rr.extent.w, rr.extent.h)) else {
        return Ok(None);
    };
    let mut made: Vec<PlaneTile> = Vec::new();
    for (extent, grown) in layout {
        let tile_view = prepare_view(job, &tile_spec(&grown))?;
        let (input, _) = tile_view.device_input(job, route, true)?;
        if !input.fits(route) {
            return Ok(None);
        }
        made.push(PlaneTile {
            tile: RasterTile { extent, grown },
            input,
        });
    }
    Ok(Some(made))
}

/// What names the raster planes of a view's rows besides the rows themselves (`ym_gpu::kernels::mask_raster::PlaneKey`,
/// `docs/23` section 5.6): the photo; where every pixel of the wider picture is in the photo (the geometry, the lens,
/// the view's map to the final image, its size and scale); and what the guide of Refine edges is made of (the raw
/// group's parameters and the colour group, the Input's). A node's grade, Opacity, Mode, Invert, eye and Bypass are
/// not in it: they act in the colour pass, after the planes.
fn plane_key(job: &mut Job<'_>, spec: &ViewSpec) -> Result<PlaneKey, RenderError> {
    let params = job.params()?;
    let geometry = job.geometry()?;
    let lens = job.lens_key()?;
    Ok(PlaneKey {
        owner: job.g.uid(),
        place: format!(
            "{geometry:?}|{:?}|{}x{}|{:?}|{}|{}|{lens:?}",
            spec.view_to_final, spec.out_w, spec.out_h, spec.k, spec.before, spec.coarse_only
        ),
        guide: format!("{:?}|{:?}", params.key(), color_key(job.src)),
    })
}

/// A device job whose buffers do not fit one binding goes to the CPU, and says so: the reason is logged (once per change
/// at warn, then at debug), shown as the CPU note, and carried in the frame's report (`RenderReport::cpu_reason`, the
/// `route=cpu(...)` field of the `ym::perf` line). Nothing is quiet: a CPU frame always has a reason
/// (`docs/23` section 5.12, *Limits*).
fn refuse_size(
    job: &mut Job<'_>,
    input: &DeviceInput,
    grown: Option<&GrownInput>,
    route: &ViewRoute,
) -> Result<(), RenderError> {
    let (requested, limit) = input
        .overflow(route)
        .or_else(|| grown.and_then(|g| g.overflow(route)))
        .unwrap_or((0, route.band_bytes));
    job.view_gpu_failed(&GpuError::BufferTooLarge { requested, limit })
}

/// Whether the wider picture of the raster masks (when there is one) fits the route's bindings: the picture of
/// six planes and the f32 scratch of the masks' pass over it.
fn grown_fits(grown: Option<&GrownInput>, route: &ViewRoute) -> bool {
    grown.is_none_or(|g| g.fits(route))
}

/// The Film nodes of `chain` as the device runs them over the wider picture `rr` describes, or `None` for a chain with no
/// live Film node or a view with nothing of the photo in it (`docs/24` section 3.9c).
///
/// # Errors
///
/// [`RenderError::Color`] when the film data is missing or damaged.
fn device_film(
    job: &mut Job<'_>,
    chain: &ColorChain,
    rr: Option<&RasterRead>,
) -> Result<Option<Arc<ym_gpu::kernels::film_stack::FilmStack>>, RenderError> {
    let Some(rr) = rr.filter(|_| chain.has_films()) else {
        return Ok(None);
    };
    FilmRender::build(job, chain, rr.frame, rr.image, rr.spec.target)?
        .map(|film| film.device_stack().map(|stack| Arc::new(stack.fast(true))))
        .transpose()
}

/// The raster planes of a CPU colour pass, over the picture it makes: sampled over the area the masks look at
/// ([`RasterRead`]), made over the part that has the photo, and placed in the picture with 0 around them.
fn cpu_view_rasters(
    job: &mut Job<'_>,
    chain: &ColorChain,
    ctx: RasterCtx<'_>,
) -> Result<Option<CpuPlanes>, RenderError> {
    let Some(rr) = ctx.read.filter(|_| chain.uses_planes()) else {
        return Ok(None);
    };
    let prepared = prepare_view(job, &rr.spec)?;
    let grid = prepared.photo_grid();
    let sampled = sample_routed(job, &prepared, ctx.route)?;
    let planes = {
        let _span = ym_gpu::perf::span(ym_gpu::perf::Stage::CpuRaster);
        cpu_rasters(
            chain,
            &sampled,
            grid.as_ref(),
            (0, 0),
            (rr.frame, rr.grown, rr.window),
        )
    };
    let at = (
        (rr.window.x - rr.extent.x) as usize,
        (rr.window.y - rr.extent.y) as usize,
    );
    Ok(planes.map(|p| p.placed(at, rr.extent.w, rr.extent.h)))
}

/// The planes of a CPU colour pass: the raster planes, and for a chain with a Film node the pictures the Film nodes
/// make over the picture (`film_pass`), from the wider picture `ctx.read` holds.
fn cpu_view_planes(
    job: &mut Job<'_>,
    chain: &ColorChain,
    ctx: RasterCtx<'_>,
) -> Result<Option<Planes>, RenderError> {
    if chain.has_films()
        && let Some(rr) = ctx.read
        && let Some(film) = FilmRender::build(job, chain, rr.frame, rr.image, rr.spec.target)?
    {
        let prepared = prepare_view(job, &rr.spec)?;
        let grid = prepared.photo_grid();
        let sampled = sample_routed(job, &prepared, ctx.route)?;
        let need = rr.window;
        let wide = film.read_area(need);
        let rasters = {
            let _span = ym_gpu::perf::span(ym_gpu::perf::Stage::CpuRaster);
            cpu_rasters(
                chain,
                &sampled,
                grid.as_ref(),
                (0, 0),
                (rr.frame, rr.grown, wide),
            )
        }
        .map(|p| (p, wide));
        let cover = Cover {
            sampled: &sampled,
            area: rr.grown,
            grid: grid.as_ref(),
            grid_off: (0, 0),
        };
        let films = film.planes(job, need, &cover, rasters.as_ref().map(|(p, a)| (p, *a)))?;
        return Ok(Some(Planes::Film(OwnedPlanes {
            rasters,
            films,
            origin: (rr.extent.x, rr.extent.y),
        })));
    }
    Ok(cpu_view_rasters(job, chain, ctx)?.map(Planes::Raster))
}

/// The colour chain C1 to C13 over `sampled` on the CPU reference path: RGBA8 with the letterbox
/// painted (a frame that is not sharpened: amount 0, or the Before view).
fn color_pass_cpu(
    job: &mut Job<'_>,
    sampled: &Sampled,
    grade: &GradePlan,
    photo: Option<&SamplerGrid>,
    before: bool,
    background: [u8; 3],
    ctx: RasterCtx<'_>,
) -> Result<Vec<u8>, RenderError> {
    job.check()?;
    let (w, h) = (sampled.img.width, sampled.img.height);
    let n = w * h;
    let positions = photo_positions_of(&grade.chain, photo, (0, 0));
    let rasters = cpu_view_planes(job, &grade.chain, ctx)?;
    let frame = with_rasters(
        with_photo(
            Frame::planar(w, h, &sampled.img.data)
                .map_err(|e| RenderError::Color(e.to_string()))?,
            &positions,
        ),
        &rasters,
    );
    let mut rgb = vec![0u8; 3 * n];
    let view = if before { View::Before } else { View::Final };
    grade
        .chain
        .render_u8(view, &frame, (0, 0), &mut rgb, job.options().threads)
        .map_err(|e| RenderError::Color(e.to_string()))?;
    let mut rgba = vec![255u8; 4 * n];
    rgba.par_chunks_mut(4)
        .zip(rgb.par_chunks(3))
        .for_each(|(d, s)| {
            d[0] = s[0];
            d[1] = s[1];
            d[2] = s[2];
            d[3] = 255;
        });
    paint_letterbox(&mut rgba, sampled.outside.as_deref(), background);
    Ok(rgba)
}

/// The colour chain C1 to C12 over `sampled` on the CPU reference path: display-linear f32,
/// interleaved, zero outside the photo, and the mask of the pixels outside.
fn display_linear_cpu(
    job: &mut Job<'_>,
    sampled: &Sampled,
    grade: &GradePlan,
    photo: Option<&SamplerGrid>,
    ctx: RasterCtx<'_>,
) -> Result<(Vec<f32>, Option<Vec<u8>>), RenderError> {
    job.check()?;
    let (w, h) = (sampled.img.width, sampled.img.height);
    let positions = photo_positions_of(&grade.chain, photo, (0, 0));
    let rasters = cpu_view_planes(job, &grade.chain, ctx)?;
    let frame = with_rasters(
        with_photo(
            Frame::planar(w, h, &sampled.img.data)
                .map_err(|e| RenderError::Color(e.to_string()))?,
            &positions,
        ),
        &rasters,
    );
    let mut rgb = vec![0.0f32; 3 * w * h];
    grade
        .chain
        .render_display_linear_f32(&frame, Layout::Interleaved, &mut rgb, job.options().threads)
        .map_err(|e| RenderError::Color(e.to_string()))?;
    if let Some(outside) = &sampled.outside {
        rgb.par_chunks_mut(3)
            .zip(outside.par_iter())
            .for_each(|(d, &o)| {
                if o != 0 {
                    d.fill(0.0);
                }
            });
    }
    Ok((rgb, sampled.outside.clone()))
}

/// The mask view's `m` for every pixel of `sampled` on the CPU reference path: the chain compiled to the
/// node's mask (`ColorChain::shows_mask`) run over the sampled camera RGB, one `f32` a pixel, planar order.
fn mask_plane_cpu(
    job: &mut Job<'_>,
    sampled: &Sampled,
    mask_grade: &GradePlan,
    photo: Option<&SamplerGrid>,
    ctx: RasterCtx<'_>,
) -> Result<Vec<f32>, RenderError> {
    job.check()?;
    let (w, h) = (sampled.img.width, sampled.img.height);
    let positions = photo_positions_of(&mask_grade.chain, photo, (0, 0));
    let rasters = cpu_view_planes(job, &mask_grade.chain, ctx)?;
    let frame = with_rasters(
        with_photo(
            Frame::planar(w, h, &sampled.img.data)
                .map_err(|e| RenderError::Color(e.to_string()))?,
            &positions,
        ),
        &rasters,
    );
    // The chain makes `[m, m, m]` for every pixel: the first plane is the mask.
    let mut planes = vec![0.0f32; 3 * w * h];
    mask_grade
        .chain
        .render_encoded_f32(
            View::Final,
            &frame,
            Layout::Planar,
            &mut planes,
            job.options().threads,
        )
        .map_err(|e| RenderError::Color(e.to_string()))?;
    planes.truncate(w * h);
    Ok(planes)
}

// ---------------------------------------------------------------------------------------------
// Output sharpening
// ---------------------------------------------------------------------------------------------

/// The output sharpening in effect for one view: the stage, the scale of the view and the
/// receptive field the view is grown by (see the module documentation).
#[derive(Debug, Clone)]
pub(crate) struct ViewSharpening {
    /// The screen preset at the photo's amount.
    pub stage: OutputSharpen,
    /// `s = long edge shown / long edge rendered`, at most 1.
    pub scale: f32,
    /// The receptive field at that scale, in pixels of the view.
    pub halo: usize,
    /// No stage at all: the road of a sharpened view with nothing to sharpen, which the mask view's overlay
    /// takes when the photo has no output sharpening (the overlay is made on the display-linear frame, after
    /// the stage's place and before C13). The frame is the view itself, with no border and no magnification.
    pub identity: bool,
}

impl ViewSharpening {
    /// The stage that does nothing ([`ViewSharpening::identity`]).
    pub(crate) fn none() -> Self {
        Self {
            stage: OutputSharpen::screen().with_amount_pct(0.0),
            scale: 1.0,
            halo: 0,
            identity: true,
        }
    }

    /// The stage for a view that maps device pixels to the final image with `view_to_final`
    /// (`fw x fh` pixels at full resolution), `None` when it creates no stage: the amount is 0 (or
    /// below 0.1 %), or the view is the Before view.
    pub(crate) fn of_view(
        amount_pct: f64,
        view_to_final: &Affine,
        (fw, fh): (usize, usize),
        before: bool,
    ) -> Result<Option<Self>, RenderError> {
        if before || amount_pct.is_nan() || amount_pct <= 0.0 || fw == 0 || fh == 0 {
            return Ok(None);
        }
        // The long edge of the photo as shown: its full-resolution long edge times the zoom (device
        // pixels per final pixel), measured on the long side (a thumbnail's two sides round
        // differently).
        let long = fw.max(fh);
        let step = if fw >= fh {
            view_to_final.m[0][0]
        } else {
            view_to_final.m[1][1]
        };
        let shown = if step.is_finite() && step > 0.0 {
            ((long as f64 / step).round().max(1.0)) as usize
        } else {
            long
        };
        let scale = scale_for_edges(shown, long);
        let stage = OutputSharpen::screen().with_amount_pct(amount_pct as f32);
        let plan = stage
            .plan(scale)
            .map_err(|e| RenderError::Image(format!("This photo can't be rendered: {e}.")))?;
        if plan.stages().is_empty() {
            return Ok(None);
        }
        Ok(Some(Self {
            stage,
            scale,
            halo: plan.halo_px(),
            identity: false,
        }))
    }

    /// The frame the stage reads for a view of `(w, h)` device pixels that maps to the final image
    /// (`fw x fh` pixels) with `view_to_final`; `None` when nothing of the photo is in view.
    ///
    /// * A view at 100 % or below is read **grown by the halo** on every side: the frame has
    ///   `w + 2 halo` by `h + 2 halo` pixels and the stage's receptive field is real picture.
    /// * A view **magnified above 100 %** shows the picture at 100 % made bigger, so the stage runs
    ///   on the 100 % picture (`s = 1`, the pixels an export holds) over the part of the final image
    ///   the view covers, with a margin of the halo and the 2 px of the magnifying filter, clipped
    ///   to the final image (where the photo ends the stage mirrors, as it does in an export); the
    ///   sharpened picture is magnified to the view afterwards (on the device by the magnification
    ///   kernel, on the CPU by [`magnify_and_encode`]).
    fn frame_geometry(
        &self,
        view_to_final: &Affine,
        (w, h): (usize, usize),
        (fw, fh): (usize, usize),
    ) -> Option<FrameGeometry> {
        if self.identity {
            // The view as it is: the plain road's pixels.
            return Some(FrameGeometry {
                view_to_final: *view_to_final,
                width: w,
                height: h,
                origin: None,
            });
        }
        let step = view_to_final.m[0][0];
        if step.is_finite() && step < 1.0 - 1e-9 {
            let (ax, ay) = view_to_final.apply(0.0, 0.0);
            let (bx, by) = view_to_final.apply(w as f64, h as f64);
            let margin = (2 + self.halo) as f64;
            let x0 = (ax.min(bx) - margin).floor().max(0.0);
            let y0 = (ay.min(by) - margin).floor().max(0.0);
            let x1 = (ax.max(bx) + margin).ceil().min(fw as f64);
            let y1 = (ay.max(by) + margin).ceil().min(fh as f64);
            if x1 <= x0 || y1 <= y0 {
                return None;
            }
            let (x0, y0) = (x0 as usize, y0 as usize);
            return Some(FrameGeometry {
                view_to_final: Affine::scale_translate(1.0, 1.0, x0 as f64, y0 as f64),
                width: x1 as usize - x0,
                height: y1 as usize - y0,
                origin: Some((x0, y0)),
            });
        }
        let h_px = self.halo;
        Some(FrameGeometry {
            view_to_final: Affine::scale_translate(1.0, 1.0, -(h_px as f64), -(h_px as f64))
                .then(view_to_final),
            width: w + 2 * h_px,
            height: h + 2 * h_px,
            origin: None,
        })
    }
}

/// The frame a sharpened view reads ([`ViewSharpening::frame_geometry`]).
#[derive(Debug, Clone)]
struct FrameGeometry {
    /// Pixels of the frame to pixels of the final image at full resolution.
    view_to_final: Affine,
    /// Width of the frame.
    width: usize,
    /// Height of the frame.
    height: usize,
    /// For a magnified view: the pixel of the final image the frame starts at (its pixels are those
    /// of the final image). `None` for the view grown by the halo.
    origin: Option<(usize, usize)>,
}

/// The pixels of a [`DisplayFrame`]: on the host, or resident on the device.
pub(crate) enum DisplayData {
    /// Display-linear f32, interleaved, zero outside the photo, and the mask of the pixels outside
    /// (`None` when every pixel is inside).
    Host {
        rgb: Vec<f32>,
        outside: Option<Vec<u8>>,
    },
    /// Four f32 planes on the device (`frame::device`): the tail of the view runs on them where they
    /// are.
    Device(Arc<DeviceDisplay>),
}

/// A view before output sharpening: display-linear f32 (C1 to C12) over the frame the stage reads
/// ([`ViewSharpening::frame_geometry`]: the view grown by the stage's receptive field, or the
/// 100 % picture under a magnified view). Cached per photo, so that a change of the amount
/// sharpens the same pixels again and nothing else runs. On the device the frame stays on the
/// device ([`DisplayData::Device`]) and a move of the slider runs the tail there.
pub(crate) struct DisplayFrame {
    /// Width of the frame.
    pub width: usize,
    /// Height of the frame.
    pub height: usize,
    /// The pixels.
    pub data: DisplayData,
    /// The reduction of the raw group the pixels came from.
    pub scale: usize,
    /// False when the view was made from a coarser image than its zoom asks for.
    pub sharp: bool,
    /// Where the colour chain ran.
    pub device: ComputeDevice,
}

/// The host pixels of a [`DisplayFrame`], borrowed.
struct HostDisplay<'a> {
    width: usize,
    height: usize,
    /// `3 * width * height` samples, interleaved.
    rgb: &'a [f32],
    outside: Option<&'a [u8]>,
}

impl DisplayFrame {
    /// Bytes the frame holds (on the host, or on the device: either way memory the cache keeps
    /// alive, and the pool's ledger counts the device's).
    pub(crate) fn bytes(&self) -> usize {
        match &self.data {
            DisplayData::Host { rgb, outside } => {
                rgb.len() * 4 + outside.as_ref().map_or(0, Vec::len)
            }
            DisplayData::Device(d) => d.bytes(),
        }
    }

    /// The frame's host pixels, `None` for a resident one.
    fn host(&self) -> Option<HostDisplay<'_>> {
        match &self.data {
            DisplayData::Host { rgb, outside } => Some(HostDisplay {
                width: self.width,
                height: self.height,
                rgb,
                outside: outside.as_deref(),
            }),
            DisplayData::Device(_) => None,
        }
    }

    /// Whether a request that wants its tail on the device `gpu` (`None`: on the CPU) can use this
    /// frame as it is: a resident frame only for the very device it lives on and a tail that runs
    /// there, a host frame only for a tail on the CPU (the other pairs would read the frame back or
    /// upload it, and a frame made again on the right side costs about the same as the colour pass it
    /// replaces).
    fn usable(&self, gpu: Option<&Weak<Gpu>>) -> bool {
        match (&self.data, gpu) {
            (DisplayData::Device(d), Some(device)) => Weak::ptr_eq(&d.gpu, device),
            (DisplayData::Host { .. }, None) => true,
            _ => false,
        }
    }
}

/// The smallest rectangle `(x0, y0, x1, y1)` (exclusive ends) that holds every pixel inside the
/// photo, or `None` when none is.
fn inside_bounds(
    outside: Option<&[u8]>,
    w: usize,
    h: usize,
) -> Option<(usize, usize, usize, usize)> {
    let Some(mask) = outside else {
        return (w > 0 && h > 0).then_some((0, 0, w, h));
    };
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for (y, row) in mask.chunks_exact(w.max(1)).enumerate() {
        let Some(first) = row.iter().position(|&o| o == 0) else {
            continue;
        };
        // `rposition` exists because `first` does.
        let last = row.iter().rposition(|&o| o == 0).unwrap_or(first);
        x0 = x0.min(first);
        x1 = x1.max(last + 1);
        y0 = y0.min(y);
        y1 = y1.max(y + 1);
    }
    (x0 < x1 && y0 < y1).then_some((x0, y0, x1, y1))
}

/// The part of a display-linear frame the stage sharpened: the bounding box of the pixels inside the
/// photo (so the stage mirrors at the photo's edge and never reads the letterbox), at `(x0, y0)` of
/// the frame, `w x h`, interleaved.
struct Sharpened {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    rgb: Vec<f32>,
}

/// Core rows of one strip of the CPU stage (`sharpen_photo`): few enough that a cancel is noticed
/// within a fraction of a second (the stage costs 220 to 450 ms per megapixel on four shared cores,
/// `docs/algorithms/04` section 9; a strip of a retina frame is about 0.75 Mpixel), many enough that
/// the receptive field read above and below (17 to 21 rows) stays a small part of the work.
const CPU_SHARPEN_STRIP_ROWS: usize = 256;

/// The largest `radius_px` of [`Renderer::sample_chroma_square`] (a 31 x 31 square); a larger one is held to it.
const MAX_PICK_RADIUS_PX: usize = 15;

/// The cancel check of the CPU stage: the request's own, callable from the threads the strips run on.
type CancelCheck<'a> = &'a (dyn Fn() -> Result<(), RenderError> + Sync);

/// Runs the stage on the photo's pixels of `display` on the CPU, in strips of rows with the stage's
/// own receptive field of context above and below (the tiling contract of
/// `docs/algorithms/04` section 5.2: the whole-frame result bit for bit, as in the export's
/// `sharpen_output`), calling `check` (the request's cancel check) before every strip, so that a
/// frame that is no longer wanted stops within one strip instead of after seconds. `None` when no
/// pixel is inside the photo.
///
/// The strips run side by side on the rayon pool (the render thread's, never the device thread's):
/// one after the other, a strip of a few hundred rows gives the stage's own bands of 128 rows too
/// little to share among the cores, and the frame took 1.8 times as long as in one piece (measured on
/// a 1764 x 1189 and a 2948 x 1988 frame at the fit scale, four shared cores); side by side it takes
/// 1.02 to 1.17 times as long (the receptive field each strip reads again, and the load of the
/// machine). A cancel stops the strips that have not started; the ones that run finish theirs, one
/// strip each.
fn sharpen_photo(
    check: CancelCheck<'_>,
    display: &HostDisplay<'_>,
    sharpening: &ViewSharpening,
) -> Result<Option<Sharpened>, RenderError> {
    let Some((x0, y0, x1, y1)) = inside_bounds(display.outside, display.width, display.height)
    else {
        return Ok(None);
    };
    let (w, h) = (x1 - x0, y1 - y0);
    let row = 3 * w;
    let halo = sharpening.halo;
    let starts: Vec<usize> = (0..h).step_by(CPU_SHARPEN_STRIP_ROWS).collect();
    let strips: Vec<Vec<f32>> = starts
        .par_iter()
        .map(|&start| -> Result<Vec<f32>, RenderError> {
            check()?;
            let end = (start + CPU_SHARPEN_STRIP_ROWS).min(h);
            let (top, bottom) = (start.saturating_sub(halo), (end + halo).min(h));
            let mut strip = Vec::with_capacity((bottom - top) * row);
            for y in top..bottom {
                let at = ((y0 + y) * display.width + x0) * 3;
                strip.extend_from_slice(&display.rgb[at..at + row]);
            }
            sharpening
                .stage
                .apply_interleaved_in_place(w, bottom - top, &mut strip, sharpening.scale)
                .map_err(|e| RenderError::Image(format!("This photo can't be rendered: {e}.")))?;
            strip.drain(..(start - top) * row);
            strip.truncate((end - start) * row);
            Ok(strip)
        })
        .collect::<Result<_, _>>()?;
    check()?;
    Ok(Some(Sharpened {
        x0,
        y0,
        w,
        h,
        rgb: strips.concat(),
    }))
}

/// C13 and the letterbox: encodes a display-linear `w x h` view to RGBA8 (the dither at the pixel's
/// place in the view, counted from `origin`: (0, 0) for a whole view, `(0, row)` for a band of one)
/// and paints the paper where `letterbox` is 1.
fn encode_view(
    job: &mut Job<'_>,
    view: &[f32],
    (w, h): (usize, usize),
    letterbox: Option<&[u8]>,
    grade: &GradePlan,
    (background, origin): ([u8; 3], (usize, usize)),
) -> Result<Vec<u8>, RenderError> {
    let frame = Frame::interleaved(w, h, view).map_err(|e| RenderError::Color(e.to_string()))?;
    let mut rgb8 = vec![0u8; 3 * w * h];
    grade
        .chain
        .encode_display_linear_u8(&frame, origin, &mut rgb8, job.r.options().threads)
        .map_err(|e| RenderError::Color(e.to_string()))?;
    let mut rgba = vec![255u8; 4 * w * h];
    rgba.par_chunks_mut(4)
        .zip(rgb8.par_chunks(3))
        .for_each(|(d, s)| d[..3].copy_from_slice(s));
    if let Some(mask) = letterbox {
        rgba.par_chunks_mut(4)
            .zip(mask.par_iter())
            .for_each(|(d, &o)| {
                if o != 0 {
                    d[..3].copy_from_slice(&background);
                }
            });
    }
    Ok(rgba)
}

/// The output-sharpening stage and C13 over a display-linear frame of the grown view: sharpens
/// the photo's pixels, cuts the border off and encodes the view to RGBA8 with the letterbox
/// painted.
///
/// With `mask` (the mask view's overlay: one `m` for every pixel of `display`) the sharpened pixels are tinted
/// with the mask accent between the stage and C13 (`docs/23` section 5.8).
fn sharpen_and_encode(
    job: &mut Job<'_>,
    display: &HostDisplay<'_>,
    sharpening: &ViewSharpening,
    grade: &GradePlan,
    mask: Option<&[f32]>,
    (w, h): (usize, usize),
    (background, origin): ([u8; 3], (usize, usize)),
) -> Result<Vec<u8>, RenderError> {
    job.check()?;
    let started = std::time::Instant::now();
    let halo = sharpening.halo;
    let ew = display.width;
    debug_assert_eq!(
        (display.width, display.height),
        (w + 2 * halo, h + 2 * halo)
    );
    // The view's own rows (without the border), unsharpened.
    let mut view = vec![0.0f32; 3 * w * h];
    view.par_chunks_mut(3 * w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            let at = ((y + halo) * ew + halo) * 3;
            row.copy_from_slice(&display.rgb[at..at + 3 * w]);
        });
    let cancel = job.cancel;
    let check = move || cancel.check().map_err(|_| RenderError::Cancelled);
    let sharpened = if sharpening.identity {
        None
    } else {
        sharpen_photo(&check, display, sharpening)?
    };
    if let Some(s) = sharpened {
        // Put the sharpened pixels back where they fall inside the view.
        let (vx0, vx1) = (s.x0.max(halo), (s.x0 + s.w).min(halo + w));
        if vx0 < vx1 {
            view.par_chunks_mut(3 * w.max(1))
                .enumerate()
                .for_each(|(y, row)| {
                    let ey = y + halo;
                    if ey < s.y0 || ey >= s.y0 + s.h {
                        return;
                    }
                    let src = ((ey - s.y0) * s.w + (vx0 - s.x0)) * 3;
                    let dst = (vx0 - halo) * 3;
                    let len = (vx1 - vx0) * 3;
                    row[dst..dst + len].copy_from_slice(&s.rgb[src..src + len]);
                });
        }
    }
    if let Some(m) = mask {
        // The mask over the view's own rows (the display frame is the view grown by the border).
        let mut own = vec![0.0f32; w * h];
        own.par_chunks_mut(w.max(1))
            .enumerate()
            .for_each(|(y, row)| row.copy_from_slice(&m[(y + halo) * ew + halo..][..w]));
        overlay_interleaved(&mut view, &own, accent_display_linear(grade.chain.space()));
    }
    let letterbox = display.outside.map(|outside| {
        let mut mask = vec![0u8; w * h];
        mask.par_chunks_mut(w.max(1))
            .enumerate()
            .for_each(|(y, row)| row.copy_from_slice(&outside[(y + halo) * ew + halo..][..w]));
        mask
    });
    let rgba = encode_view(
        job,
        &view,
        (w, h),
        letterbox.as_deref(),
        grade,
        (background, origin),
    )?;
    job.runs.output_passes += 1;
    job.timings.output_ms += started.elapsed().as_secs_f64() * 1000.0;
    Ok(rgba)
}

/// A view magnified above 100 %: the stage has run on the 100 % picture `display` (the final
/// image's pixels from `origin`, `s = 1`), and that sharpened picture is magnified to the view with
/// the Catmull-Rom filter every magnified view uses, then encoded. Device pixels that fall outside
/// the final image, or on pixels of it that are outside the straightened photo, are the paper. The
/// magnification is the CPU reference of the device's (`ym_gpu::cpu::magnify`, the taps made per
/// pixel from this view's map); the device runs it from the same taps ([`magnify_map`],
/// `frame::device`'s magnified tail).
///
/// With `mask` (the mask view's overlay: one `m` for every pixel of `display`, the 100 % picture) the sharpened
/// 100 % picture is tinted with the mask accent before it is magnified.
#[allow(clippy::too_many_arguments)] // the natural argument list; a struct would only move them
fn magnify_and_encode(
    job: &mut Job<'_>,
    display: &HostDisplay<'_>,
    origin: (usize, usize),
    sharpening: &ViewSharpening,
    grade: &GradePlan,
    mask: Option<&[f32]>,
    spec: &ViewSpec,
    (fw, fh): (usize, usize),
) -> Result<Vec<u8>, RenderError> {
    job.check()?;
    let started = std::time::Instant::now();
    let (nw, nh) = (display.width, display.height);
    let n = nw * nh;
    let (w, h) = (spec.out_w, spec.out_h);
    // The sharpened 100 % picture, as three planes (what the filter reads).
    let mut native = display.rgb.to_vec();
    let cancel = job.cancel;
    let check = move || cancel.check().map_err(|_| RenderError::Cancelled);
    if let Some(s) = sharpen_photo(&check, display, sharpening)? {
        for y in 0..s.h {
            let dst = ((s.y0 + y) * nw + s.x0) * 3;
            native[dst..dst + 3 * s.w].copy_from_slice(&s.rgb[y * s.w * 3..(y + 1) * s.w * 3]);
        }
    }
    if let Some(m) = mask {
        overlay_interleaved(&mut native, m, accent_display_linear(grade.chain.space()));
    }
    let mut planes = RgbImage::new(nw, nh);
    {
        let (r, rest) = planes.data.split_at_mut(n);
        let (g, b) = rest.split_at_mut(n);
        r.par_iter_mut()
            .zip(g.par_iter_mut())
            .zip(b.par_iter_mut())
            .zip(native.par_chunks(3))
            .for_each(|(((r, g), b), p)| {
                *r = p[0];
                *g = p[1];
                *b = p[2];
            });
    }
    drop(native);
    let (view, letterbox) = magnify_with(
        &planes,
        display.outside,
        (w, h),
        (fw, fh),
        origin,
        Some(job.cancel),
        |x, y| spec.view_to_final.apply(x as f64 + 0.5, y as f64 + 0.5),
    )
    .map_err(|e| RenderError::Image(format!("This view can't be magnified: {e}.")))?;
    job.check()?;
    let rgba = encode_view(
        job,
        &view,
        (w, h),
        Some(&letterbox),
        grade,
        (spec.background, spec.dither_origin),
    )?;
    job.runs.output_passes += 1;
    job.timings.output_ms += started.elapsed().as_secs_f64() * 1000.0;
    Ok(rgba)
}

/// The taps of a view magnified above 100 % ([`MagnifyMap`]: one per column and one per row) over
/// the `src` pixels of the final image (`image` at full resolution) from `origin`, the 100 % picture
/// the stage reads ([`ViewSharpening::frame_geometry`]). `None` when the view's map is not a scale and
/// a translation (no viewport makes one: the straightening and the crop are in the sampler's grid):
/// the CPU then magnifies the view. For a map with no cross terms a column's centre is the same at
/// every row, so these taps are the ones [`magnify_and_encode`] makes per pixel, bit for bit.
fn magnify_map(
    spec: &ViewSpec,
    origin: (usize, usize),
    image: (usize, usize),
    src: (usize, usize),
) -> Option<MagnifyMap> {
    let m = &spec.view_to_final.m;
    if m[0][1] != 0.0 || m[1][0] != 0.0 {
        return None;
    }
    let cols: Vec<f64> = (0..spec.out_w)
        .map(|x| spec.view_to_final.apply(x as f64 + 0.5, 0.5).0)
        .collect();
    let rows: Vec<f64> = (0..spec.out_h)
        .map(|y| spec.view_to_final.apply(0.5, y as f64 + 0.5).1)
        .collect();
    MagnifyMap::new(&cols, &rows, image, origin, src).ok()
}

// ---------------------------------------------------------------------------------------------
// The passes of a view
// ---------------------------------------------------------------------------------------------

/// A finished frame and where it came from.
struct Done {
    rgba: Rgba8,
    /// Where the colour chain ran.
    device: ComputeDevice,
    /// The reduction of the raw group.
    scale: usize,
    /// False when the frame was made from a coarser image than its zoom asks for.
    sharp: bool,
    /// The frame is paper only (nothing of the photo is in view): no stage ran, on either device. A
    /// band of a cut view that is nothing but paper is as much the device's as any other band.
    paper: bool,
}

/// What a pass of a view came to.
enum Flow {
    /// The frame.
    Done(Done),
    /// A device error ended the pass (it is noted, and the photo's flags are set,
    /// `Job::view_gpu_failed`): make the whole frame again on the CPU, never a frame of both.
    Cpu,
}

/// Answers the result of a device job: its value; the render's own cancellation; or `None` after a
/// device error, which the request answers on the CPU (a strict policy fails the request instead).
fn attempt<T>(job: &mut Job<'_>, result: Result<T, GpuError>) -> Result<Option<T>, RenderError> {
    match result {
        Ok(v) => Ok(Some(v)),
        Err(GpuError::Cancelled) => Err(RenderError::Cancelled),
        Err(e) => {
            job.view_gpu_failed(&e)?;
            Ok(None)
        }
    }
}

fn millis(since: std::time::Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

/// The sampled pixels of a view: on the device when the sampler is there (the colour pass is on the
/// CPU, or the caller wants the pixels, as the histogram does), else on the CPU. A device error falls
/// back to the CPU sampler for this call, with the usual note.
fn sample_routed(
    job: &mut Job<'_>,
    prepared: &PreparedView,
    route: Option<&ViewRoute>,
) -> Result<Arc<Sampled>, RenderError> {
    if let Some(r) = route.filter(|r| r.stages.sampler)
        && matches!(prepared.source, ViewSource::Image { .. })
    {
        let (input, _) = prepared.device_input(job, r, false)?;
        if input.fits(r) {
            let t = std::time::Instant::now();
            if let Some((w, h, planar)) = attempt(job, r.run(input, device::sample_job))? {
                job.timings.sample_ms += millis(t);
                return Ok(Arc::new(device::sampled_of(w, h, planar)));
            }
        }
    }
    prepared.sample_host(job)
}

/// A frame that is not sharpened (amount 0, or the Before view): the colour chain to C13 in one
/// pass, on the device when it is there.
fn plain_pass(
    job: &mut Job<'_>,
    spec: &ViewSpec,
    grade: &GradePlan,
    route: Option<&ViewRoute>,
) -> Result<Flow, RenderError> {
    job.check()?;
    let prepared = prepare_view(job, spec)?;
    job.check()?;
    let (scale, sharp) = (prepared.scale, prepared.sharp);
    let started = std::time::Instant::now();
    let rr = raster_read(job, spec, &[&grade.chain], prepared.photo_grid().as_ref())?;
    if let Some(r) = route.filter(|r| r.stages.color) {
        let (input, _) = prepared.device_input(job, r, grade.chain.uses_photo_position())?;
        let rasters = grown_input(job, r, rr.as_ref(), &[&grade.chain])?;
        // A frame that does not fit one binding is made on the CPU, quietly (a view cut into bands
        // never gets here: `banded`).
        if input.fits(r) && grown_fits(rasters.as_ref(), r) {
            let film = device_film(job, &grade.chain, rr.as_ref())?;
            let data = PlainJob {
                input,
                chain: Arc::clone(&grade.chain),
                before: spec.before,
                background: spec.background,
                origin: spec.dither_origin,
                output: spec.output,
                rasters,
                film,
            };
            let Some(rgba) = attempt(job, r.run(data, device::plain_job))? else {
                return Ok(Flow::Cpu);
            };
            job.runs.color_passes += 1;
            job.timings.pass_ms += millis(started);
            return Ok(Flow::Done(Done {
                rgba,
                device: ComputeDevice::Gpu,
                scale,
                sharp,
                paper: false,
            }));
        }
        refuse_size(job, &input, rasters.as_ref(), r)?;
    }
    let sampled = sample_routed(job, &prepared, route)?;
    let started = std::time::Instant::now();
    let rgba = color_pass_cpu(
        job,
        &sampled,
        grade,
        prepared.photo_grid().as_ref(),
        spec.before,
        spec.background,
        RasterCtx {
            read: rr.as_ref(),
            route,
        },
    )?;
    job.runs.color_passes += 1;
    job.timings.pass_ms += millis(started);
    Ok(Flow::Done(Done {
        rgba: Rgba8::Host(rgba),
        device: ComputeDevice::Cpu,
        scale,
        sharp,
        paper: false,
    }))
}

/// The window output sharpening works on in the frame a pass makes: the bounding box of the pixels
/// inside the photo ("the stage works on the bounding box of the pixels inside the photo and mirrors at
/// its edge", `docs/01`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StageWindow {
    /// The box of the frame the pass makes (a view in one piece).
    Own,
    /// A box found from the whole view, in the frame of this pass: what a band of a cut view hands
    /// to the stage, so that the stage sees what it sees in the view in one piece. A band's own box
    /// is narrower where the photo's edge is slanted, and a pixel at the edge would then mirror
    /// where the view in one piece sees the black of the empty corner. `None`: nothing of the photo.
    Of(Option<Bounds>),
}

impl StageWindow {
    /// The box to give the stage, `own` being the one found from the pass's own frame.
    fn or(self, own: Option<Bounds>) -> Option<Bounds> {
        match self {
            Self::Own => own,
            Self::Of(b) => b,
        }
    }
}

/// What a display pass made: the display-linear frame (kept, when anything wants it again), the
/// RGBA8 frame when the tail ran in the same job, and where things ran.
struct Built {
    display: Option<DisplayFrame>,
    /// The mask view's `m` for every pixel of a host display (the overlay, on the CPU).
    mask: Option<Vec<f32>>,
    rgba: Option<Rgba8>,
    scale: usize,
    sharp: bool,
    device: ComputeDevice,
}

/// What a display pass does beyond the colour chain.
struct TailPlan<'a> {
    /// The tail of the view (the stage and C13) in the same device job as the frame; `None` reads the
    /// display-linear frame back for the CPU to finish.
    work: Option<&'a TailWork>,
    /// Keep the display-linear frame resident (a tail job can sharpen it again): asked for when the
    /// frame is cached.
    keep: bool,
    /// The window the stage works on.
    window: StageWindow,
    /// The mask view's overlay: the chain compiled to the node's mask, run beside the colour pass.
    mask: Option<&'a GradePlan>,
}

/// The display-linear frame of `read` (the view grown by the stage's receptive field): the sampler
/// (the CPU's, or the device's) and the colour chain C1 to C12, with the tail of the view in the same
/// device job when `plan` says the device runs it. `None` after a device error (answered on the CPU by
/// the caller).
fn build_display(
    job: &mut Job<'_>,
    route: Option<&ViewRoute>,
    prepared: &PreparedView,
    read: &ViewSpec,
    grade: &GradePlan,
    plan: &TailPlan<'_>,
) -> Result<Option<Built>, RenderError> {
    let (scale, sharp) = (prepared.scale, prepared.sharp);
    let started = std::time::Instant::now();
    let mut chains: Vec<&ColorChain> = vec![&grade.chain];
    chains.extend(plan.mask.map(|g| &*g.chain));
    let rr = raster_read(job, read, &chains, prepared.photo_grid().as_ref())?;
    if let Some(r) = route.filter(|r| r.stages.color) {
        let positions = grade.chain.uses_photo_position()
            || plan.mask.is_some_and(|g| g.chain.uses_photo_position());
        let (input, own) = prepared.device_input(job, r, positions)?;
        let bounds = plan.window.or(own);
        let rasters = grown_input(job, r, rr.as_ref(), &chains)?;
        if input.fits(r) && grown_fits(rasters.as_ref(), r) {
            let film = device_film(job, &grade.chain, rr.as_ref())?;
            let mask_film = match plan.mask {
                Some(g) => device_film(job, &g.chain, rr.as_ref())?,
                None => None,
            };
            let data = DisplayJob {
                input,
                bounds,
                chain: Arc::clone(&grade.chain),
                mask: plan.mask.map(|g| Arc::clone(&g.chain)),
                tail: plan.work.cloned(),
                keep: plan.keep && plan.work.is_some(),
                gpu: r.gpu_ref(),
                output: read.output,
                rasters,
                film,
                mask_film,
            };
            let Some(out) = attempt(job, r.run(data, device::display_job))? else {
                return Ok(None);
            };
            job.runs.color_passes += 1;
            if plan.work.is_some() {
                job.runs.output_passes += 1;
            }
            // One job made the frame, and the tail when it was there: its time is the pass's.
            job.timings.pass_ms += millis(started);
            let frame = |data| DisplayFrame {
                width: read.out_w,
                height: read.out_h,
                data,
                scale,
                sharp,
                device: ComputeDevice::Gpu,
            };
            let display = if let Some(resident) = out.resident {
                Some(frame(DisplayData::Device(Arc::new(resident))))
            } else {
                out.planar.map(|(planes, planar)| {
                    let (rgb, outside) =
                        device::interleave_display(read.out_w, read.out_h, planes, &planar);
                    frame(DisplayData::Host { rgb, outside })
                })
            };
            return Ok(Some(Built {
                display,
                mask: out.mask,
                rgba: out.rgba,
                scale,
                sharp,
                device: ComputeDevice::Gpu,
            }));
        }
        refuse_size(job, &input, rasters.as_ref(), r)?;
    }
    let sampled = sample_routed(job, prepared, route)?;
    let started = std::time::Instant::now();
    let ctx = RasterCtx {
        read: rr.as_ref(),
        route,
    };
    let (rgb, outside) =
        display_linear_cpu(job, &sampled, grade, prepared.photo_grid().as_ref(), ctx)?;
    let mask = plan
        .mask
        .map(|g| mask_plane_cpu(job, &sampled, g, prepared.photo_grid().as_ref(), ctx))
        .transpose()?;
    job.runs.color_passes += 1;
    job.timings.pass_ms += millis(started);
    Ok(Some(Built {
        display: Some(DisplayFrame {
            width: read.out_w,
            height: read.out_h,
            data: DisplayData::Host { rgb, outside },
            scale,
            sharp,
            device: ComputeDevice::Cpu,
        }),
        mask,
        rgba: None,
        scale,
        sharp,
        device: ComputeDevice::Cpu,
    }))
}

/// The display-linear frame of `read` made by the device in tiles of `shape` (columns, rows): bands of rows when the
/// columns are the whole width, for a frame that does not fit one storage binding and whose tail the CPU runs (the colour
/// pass alone is on, as under `Auto`; or a chain with a Film node, cut in columns too when one row of its wider picture
/// passes the bindings). The colour chain is pointwise and the Film and raster passes are tile-exact, so a tile is a view of
/// its own and the tiles put together are the frame in one piece, which the CPU stage then works on whole. The mask view's
/// overlay (`mask`) is made beside the colour pass in every tile and put together the same way. `None` after a device error
/// (answered on the CPU by the caller).
fn build_display_in_bands(
    job: &mut Job<'_>,
    route: &ViewRoute,
    read: &ViewSpec,
    grade: &GradePlan,
    mask: Option<&GradePlan>,
    shape: (usize, usize),
) -> Result<Option<Built>, RenderError> {
    let started = std::time::Instant::now();
    let (w, h) = (read.out_w, read.out_h);
    let mut chains: Vec<&ColorChain> = vec![&grade.chain];
    chains.extend(mask.map(|g| &*g.chain));
    let positions =
        grade.chain.uses_photo_position() || mask.is_some_and(|g| g.chain.uses_photo_position());
    let mut rgb: Vec<f32> = vec![0.0; 3 * w * h];
    let mut mask_all: Option<Vec<f32>> = mask.map(|_| vec![0.0; w * h]);
    let mut outside: Option<Vec<u8>> = None;
    let (mut scale, mut sharp) = (1, true);
    for (x, y, tw, th) in tiles_of(w, h, shape.0, shape.1) {
        job.check()?;
        let tile = tile_of(read, x, y, tw, th);
        let prepared = prepare_view(job, &tile)?;
        let (input, _) = prepared.device_input(job, route, positions)?;
        let rr = raster_read(job, &tile, &chains, prepared.photo_grid().as_ref())?;
        let rasters = grown_input(job, route, rr.as_ref(), &chains)?;
        if !(input.fits(route) && grown_fits(rasters.as_ref(), route)) {
            // The cut is made so that every tile fits (`band_split`): one that does not is the
            // frame's buffers not fitting, answered as such.
            refuse_size(job, &input, rasters.as_ref(), route)?;
            return Ok(None);
        }
        let data = DisplayJob {
            input,
            bounds: None,
            chain: Arc::clone(&grade.chain),
            mask: mask.map(|g| Arc::clone(&g.chain)),
            tail: None,
            keep: false,
            gpu: route.gpu_ref(),
            // No tail: the job reads the display-linear frame back for the CPU, and makes no RGBA8.
            output: FrameOutput::Host,
            rasters,
            film: device_film(job, &grade.chain, rr.as_ref())?,
            mask_film: match mask {
                Some(g) => device_film(job, &g.chain, rr.as_ref())?,
                None => None,
            },
        };
        let Some(out) = attempt(job, route.run(data, device::display_job))? else {
            return Ok(None);
        };
        job.runs.color_passes += 1;
        // A job without a tail reads the frame back: the invariant of `display_job`.
        let Some((planes, planar)) = out.planar else {
            return Ok(None);
        };
        let (tile_rgb, tile_outside) = device::interleave_display(tw, th, planes, &planar);
        for row in 0..th {
            let to = 3 * ((y + row) * w + x);
            rgb[to..to + 3 * tw].copy_from_slice(&tile_rgb[3 * row * tw..3 * (row + 1) * tw]);
        }
        if let (Some(all), Some(tile_mask)) = (mask_all.as_mut(), out.mask.as_deref()) {
            for row in 0..th {
                let to = (y + row) * w + x;
                all[to..to + tw].copy_from_slice(&tile_mask[row * tw..(row + 1) * tw]);
            }
        } else if mask.is_some() {
            return Ok(None);
        }
        if let Some(tile_mask) = tile_outside {
            let all = outside.get_or_insert_with(|| vec![0u8; w * h]);
            for row in 0..th {
                let to = (y + row) * w + x;
                all[to..to + tw].copy_from_slice(&tile_mask[row * tw..(row + 1) * tw]);
            }
        }
        (scale, sharp) = (scale.max(prepared.scale), sharp && prepared.sharp);
    }
    job.timings.pass_ms += millis(started);
    Ok(Some(Built {
        display: Some(DisplayFrame {
            width: w,
            height: h,
            data: DisplayData::Host { rgb, outside },
            scale,
            sharp,
            device: ComputeDevice::Gpu,
        }),
        mask: mask_all,
        rgba: None,
        scale,
        sharp,
        device: ComputeDevice::Gpu,
    }))
}

/// A frame without output sharpening made by the device a tile at a time (`Cut::Tiles`): each tile is a view of its own
/// (`plain_pass`) read back as RGBA8 and put in its place in the frame. A tile that the device could not make, or made on
/// the CPU, makes the whole frame on the CPU: never a frame of both.
fn plain_in_tiles(
    job: &mut Job<'_>,
    spec: &ViewSpec,
    grade: &GradePlan,
    route: &ViewRoute,
    shape: (usize, usize),
) -> Result<Flow, RenderError> {
    let (w, h) = (spec.out_w, spec.out_h);
    let mut rgba = vec![0u8; 4 * w * h];
    let (mut scale, mut sharp, mut paper) = (1, true, true);
    for (x, y, tw, th) in tiles_of(w, h, shape.0, shape.1) {
        job.check()?;
        let tile = ViewSpec {
            output: FrameOutput::Host,
            ..tile_of(spec, x, y, tw, th)
        };
        match plain_pass(job, &tile, grade, Some(route))? {
            Flow::Done(done) if done.device == ComputeDevice::Gpu || done.paper => {
                let Rgba8::Host(bytes) = done.rgba else {
                    return Ok(Flow::Cpu);
                };
                for row in 0..th {
                    let to = 4 * ((y + row) * w + x);
                    rgba[to..to + 4 * tw].copy_from_slice(&bytes[4 * row * tw..4 * (row + 1) * tw]);
                }
                if !done.paper {
                    paper = false;
                    scale = scale.max(done.scale);
                    sharp &= done.sharp;
                }
            }
            Flow::Done(_) | Flow::Cpu => return Ok(Flow::Cpu),
        }
    }
    Ok(Flow::Done(Done {
        rgba: Rgba8::Host(rgba),
        device: ComputeDevice::Gpu,
        scale,
        sharp,
        paper,
    }))
}

/// The tail of a view as the device runs it: the stage's inputs and the encode's, and for a view
/// magnified above 100 % the taps of its magnification.
fn tail_work(
    grade: &GradePlan,
    sharpening: &ViewSharpening,
    spec: &ViewSpec,
    magnify: Option<Arc<MagnifyMap>>,
    overlay: bool,
) -> TailWork {
    TailWork {
        sharpen: sharpening.stage.clone(),
        scale: sharpening.scale,
        halo: sharpening.halo,
        view: (spec.out_w, spec.out_h),
        space: grade.chain.space(),
        dither: grade.chain.dither(),
        background: spec.background,
        origin: spec.dither_origin,
        magnify,
        identity: sharpening.identity,
        overlay: overlay.then(|| accent_display_linear(grade.chain.space()).map(|c| c as f32)),
    }
}

/// The taps of a magnified view whose tail the device can run (`None` for a view at 100 % or below,
/// and for a magnified view the device leaves to the CPU): the map is a scale and a translation, the
/// 100 % picture under the view fits one storage binding as four planes, and so does the RGBA8 view
/// (both against the renderer's constant, [`ViewRoute::band_bytes`], so the choice is the same on
/// every machine). A view that does not fit is cut into bands first ([`band_split`]), and this is
/// asked again for each band.
fn device_magnify(
    route: &ViewRoute,
    spec: &ViewSpec,
    geometry: &FrameGeometry,
    image: (usize, usize),
) -> Option<Arc<MagnifyMap>> {
    let origin = geometry.origin?;
    let frame = picture_bytes(geometry.width, geometry.height);
    let view = 4 * spec.out_w as u64 * spec.out_h as u64;
    if frame > route.band_bytes || view > route.band_bytes {
        return None;
    }
    magnify_map(spec, origin, image, (geometry.width, geometry.height)).map(Arc::new)
}

/// The road of a view with output sharpening (see the module documentation): the display-linear
/// frame the stage reads (from the display cache when `spec.cache`, else made), then the stage and
/// C13. On the device that is one job when the frame is made (sampler, colour pass, stage, C13, one
/// readback) and one small job when it is cached (stage and C13), so that a move of the Output slider
/// runs no sampler and no colour pass.
fn sharpened_pass(
    job: &mut Job<'_>,
    spec: &ViewSpec,
    grade: &GradePlan,
    sharpening: &ViewSharpening,
    route: Option<&ViewRoute>,
    window: StageWindow,
) -> Result<Flow, RenderError> {
    let image = job.final_size()?;
    let Some(geometry) =
        sharpening.frame_geometry(&spec.view_to_final, (spec.out_w, spec.out_h), image)
    else {
        // Nothing of the photo is in view: all paper.
        let mut rgba = vec![255u8; 4 * spec.out_w * spec.out_h];
        rgba.par_chunks_mut(4)
            .for_each(|d| d[..3].copy_from_slice(&spec.background));
        return Ok(Flow::Done(Done {
            rgba: Rgba8::Host(rgba),
            device: ComputeDevice::Cpu,
            scale: 1,
            sharp: true,
            paper: true,
        }));
    };
    let read = ViewSpec {
        out_w: geometry.width,
        out_h: geometry.height,
        view_to_final: geometry.view_to_final,
        ..spec.clone()
    };
    // The mask view's overlay: the chain that ends at the node's mask runs beside the colour pass, and the
    // tint is made on the sharpened frame. Its display-linear frame is not kept (it is a diagnostic view; a
    // move of any slider changes the mask or the photo under it anyway).
    let mask_grade = job.overlay_grade();
    let key = (spec.cache && mask_grade.is_none())
        .then(|| display_key(job, &read, grade, sharpening, window))
        .transpose()?;
    // The tail runs on the device when the route has it: over the view grown by the halo, or, for a
    // view magnified above 100 %, over the 100 % picture under it, which the device sharpens and
    // magnifies to the view (`device_magnify`; a magnified view the device cannot take keeps the host
    // road, the stage and the magnification on the CPU).
    let magnify = route
        .filter(|r| r.stages.tail)
        .and_then(|r| device_magnify(r, spec, &geometry, image));
    let tail = route
        .filter(|r| r.stages.tail && (geometry.origin.is_none() || magnify.is_some()))
        .map(|_| tail_work(grade, sharpening, spec, magnify, mask_grade.is_some()));
    let tail_gpu = tail.as_ref().and(route).map(ViewRoute::gpu_ref);
    let cached = key
        .as_ref()
        .and_then(|k| job.g.cached_display(k))
        // A frame made from a coarser image than asked for is not served to a request that wants
        // the tiles (same rule as the finished frames).
        .filter(|d| !(spec.coarse_only && !d.sharp))
        .filter(|d| d.usable(tail_gpu.as_ref()));
    let (scale, sharp, device);
    let mut rgba: Option<Rgba8> = None;
    let mut mask_plane: Option<Vec<f32>> = None;
    let display: Option<Arc<DisplayFrame>>;
    match cached {
        Some(d) => {
            job.runs.display_hits += 1;
            (scale, sharp, device) = (d.scale, d.sharp, d.device);
            display = Some(d);
        }
        None => {
            // A frame the device colours that does not fit one binding is cut by the scheduler's areas (`band_split`):
            // the colour pass is pointwise, the Film and raster passes are tile-exact, so the device makes it in bands
            // of rows, or in tiles when one row of its wider picture passes the bindings, and the CPU gets the whole
            // frame to sharpen. A frame whose tail the device runs was cut by `banded` already, in pieces that fit.
            // The mask view's overlay is cut with the frame: its mask plane is made beside the colour pass in every
            // tile, and tinted by the CPU's tail.
            let cut = match route {
                Some(r) if r.stages.color => {
                    let mut chains: Vec<&ColorChain> = vec![&grade.chain];
                    chains.extend(mask_grade.as_deref().map(|g| &*g.chain));
                    match band_split(job, &read, None, r, &chains)? {
                        Some(cut) => cut,
                        None => return Ok(Flow::Cpu),
                    }
                }
                _ => Shape::Whole,
            };

            let built = match (cut, route) {
                (Shape::Rows(rows), Some(r)) if tail.is_none() || grade.chain.has_films() => {
                    build_display_in_bands(
                        job,
                        r,
                        &read,
                        grade,
                        mask_grade.as_deref(),
                        (read.out_w, rows),
                    )?
                }
                (Shape::Tiles(tw, th), Some(r)) => {
                    build_display_in_bands(job, r, &read, grade, mask_grade.as_deref(), (tw, th))?
                }
                _ => {
                    let prepared = prepare_view(job, &read)?;
                    let plan = TailPlan {
                        work: tail.as_ref(),
                        keep: key.is_some(),
                        window,
                        mask: mask_grade.as_deref(),
                    };
                    build_display(job, route, &prepared, &read, grade, &plan)?
                }
            };
            let Some(built) = built else {
                return Ok(Flow::Cpu);
            };
            (scale, sharp, device) = (built.scale, built.sharp, built.device);
            rgba = built.rgba;
            mask_plane = built.mask;
            display = built.display.map(|d| {
                let d = Arc::new(d);
                if let Some(k) = key {
                    job.g.store_display(k, Arc::clone(&d));
                }
                d
            });
        }
    }
    let rgba = match (rgba, display) {
        (Some(rgba), _) => rgba,
        // Made without the tail (or served from the cache): the tail now, where the frame is.
        (None, Some(display)) => match &display.data {
            DisplayData::Device(d) => {
                let (Some(r), Some(tail)) = (route, tail) else {
                    return Ok(Flow::Cpu);
                };
                let started = std::time::Instant::now();
                let data = TailJob {
                    display: Arc::clone(d),
                    tail,
                    output: spec.output,
                };
                let Some(rgba) = attempt(job, r.run(data, device::tail_job))? else {
                    return Ok(Flow::Cpu);
                };
                job.runs.output_passes += 1;
                job.timings.output_ms += millis(started);
                rgba
            }
            DisplayData::Host { .. } => {
                let Some(host) = display.host() else {
                    return Ok(Flow::Cpu);
                };
                let mask = mask_plane.as_deref();
                Rgba8::Host(match geometry.origin {
                    None => sharpen_and_encode(
                        job,
                        &host,
                        sharpening,
                        grade,
                        mask,
                        (spec.out_w, spec.out_h),
                        (spec.background, spec.dither_origin),
                    )?,
                    Some(origin) => magnify_and_encode(
                        job, &host, origin, sharpening, grade, mask, spec, image,
                    )?,
                })
            }
        },
        // A pass that made neither a frame nor a display has nothing to finish: the CPU road.
        (None, None) => return Ok(Flow::Cpu),
    };
    Ok(Flow::Done(Done {
        rgba,
        device,
        scale,
        sharp,
        paper: false,
    }))
}

/// The view, or the bands it is cut into, made by one pass each.
fn render_pass(
    job: &mut Job<'_>,
    spec: &ViewSpec,
    grade: &GradePlan,
    sharpening: Option<&ViewSharpening>,
    mut route: Option<ViewRoute>,
) -> Result<Done, RenderError> {
    loop {
        let flow = match &route {
            Some(r) => banded(job, spec, grade, sharpening, r)?,
            None => whole(job, spec, grade, sharpening, None, StageWindow::Own)?,
        };
        match flow {
            Flow::Done(done) => return Ok(done),
            // A device error ended the pass: the frame again, on the CPU only.
            Flow::Cpu if route.is_some() => route = None,
            // The CPU road never asks for the CPU road (an invariant of the passes); a request that
            // did would loop, so it is refused instead.
            Flow::Cpu => {
                return Err(RenderError::Image(
                    "This frame can't be rendered: the CPU path gave up.".to_owned(),
                ));
            }
        }
    }
}

/// One pass over `spec` as a whole; `window` is the window the stage works on (a frame without the
/// stage has none).
fn whole(
    job: &mut Job<'_>,
    spec: &ViewSpec,
    grade: &GradePlan,
    sharpening: Option<&ViewSharpening>,
    route: Option<&ViewRoute>,
    window: StageWindow,
) -> Result<Flow, RenderError> {
    match sharpening {
        Some(sh) => sharpened_pass(job, spec, grade, sh, route, window),
        None => plain_pass(job, spec, grade, route),
    }
}

/// The window the stage works on in the frame of the band of a cut view that starts at row `row` of
/// the view and is `rows` rows tall, from `whole`, the box of the frame of the view in one piece
/// (`None`: nothing of the photo is in view). The band's frame is the band grown by `halo` rows
/// above and below, which are rows `row ..< row + rows + 2 * halo` of the view's frame; the box keeps
/// its columns and is cut to those rows.
fn band_window(whole: Option<Bounds>, row: usize, rows: usize, halo: usize) -> Option<Bounds> {
    let (x0, y0, x1, y1) = whole?;
    let (top, bottom) = (y0.max(row), y1.min(row + rows + 2 * halo));
    (top < bottom).then(|| (x0, top - row, x1, bottom - row))
}

/// The window the stage works on in the frame a band of a magnified view reads (the 100 % picture
/// under the band's rows, `band`), from `whole`, the box in the frame of the view in one piece, which
/// starts at pixel `origin` of the final image: the same pixels of the final image, cut to the band's
/// frame. A band's own box would end where its frame ends, and the stage would mirror there; with the
/// whole view's box it mirrors only at the photo's edge, as the view in one piece does, and the rows
/// a band's taps read are at least the stage's receptive field away from the frame's cut
/// (`ViewSharpening::frame_geometry`'s margin), so they are the whole view's sharpened rows.
fn magnified_band_window(
    whole: Option<Bounds>,
    origin: (usize, usize),
    band: Option<&FrameGeometry>,
) -> Option<Bounds> {
    let (x0, y0, x1, y1) = whole?;
    let g = band?;
    let (bx, by) = g.origin?;
    let (left, top) = ((x0 + origin.0).max(bx), (y0 + origin.1).max(by));
    let (right, bottom) = (
        (x1 + origin.0).min(bx + g.width),
        (y1 + origin.1).min(by + g.height),
    );
    (left < right && top < bottom).then(|| (left - bx, top - by, right - bx, bottom - by))
}

/// The bounding box of the pixels inside the photo in the frame the stage reads for the whole of
/// `spec` (the view grown by the stage's receptive field, or the 100 % picture under a magnified
/// view), found from the geometry alone: no tile is assembled and no pixel is sampled. `None` when
/// nothing of the photo is in the frame.
fn whole_window(
    job: &mut Job<'_>,
    spec: &ViewSpec,
    sharpening: &ViewSharpening,
) -> Result<Option<Bounds>, RenderError> {
    let image = job.final_size()?;
    let Some(g) = sharpening.frame_geometry(&spec.view_to_final, (spec.out_w, spec.out_h), image)
    else {
        return Ok(None);
    };
    let read = ViewSpec {
        out_w: g.width,
        out_h: g.height,
        view_to_final: g.view_to_final,
        ..spec.clone()
    };
    Ok(prepare_view_with(job, &read, false)?.inside_bounds())
}

/// The view as one pass, or as one pass per band when the device cannot hold its frame in one
/// binding ([`band_split`]): a band is a view of its own, the pixels are those of the whole view bit
/// for bit (every device stage of a view is tile-exact, and the dither counts its texels from the
/// band's place in the view), and a device error in any band, or a band the device could not take
/// whole (its buffers would not fit, so the CPU made it), makes the whole frame again on the CPU:
/// never a frame of both.
fn banded(
    job: &mut Job<'_>,
    spec: &ViewSpec,
    grade: &GradePlan,
    sharpening: Option<&ViewSharpening>,
    route: &ViewRoute,
) -> Result<Flow, RenderError> {
    // The raster masks of the nodes look at the photo beyond the picture a pass makes by their receptive field: a band
    // is a view of its own, so each band makes its planes from the band grown by it (`raster_read`).
    let overlay = job.overlay_grade();
    let mut chains: Vec<&ColorChain> = vec![&grade.chain];
    chains.extend(overlay.as_deref().map(|g| &*g.chain));
    let rows = match band_split(job, spec, sharpening, route, &chains)? {
        Some(Shape::Rows(rows)) => rows,
        // A view whose wider picture passes the bindings in any rows: a frame without the stage is made a tile at a time;
        // a sharpened one by `sharpened_pass`, which cuts its display-linear frame the same way.
        Some(Shape::Tiles(tw, th)) if sharpening.is_none() => {
            return plain_in_tiles(job, spec, grade, route, (tw, th));
        }
        Some(Shape::Whole | Shape::Tiles(..)) => {
            return whole(job, spec, grade, sharpening, Some(route), StageWindow::Own);
        }
        // Not even the smallest tile fits the device's bindings: the reason is recorded, the CPU makes the frame.
        None => return Ok(Flow::Cpu),
    };
    // The stage works on the bounding box of the photo in the view's frame: every band is given
    // the box of the view in one piece, cut to its rows (a band's own box is narrower where the
    // photo's edge is slanted, and the stage would mirror there instead of seeing the black of the
    // empty corner, as it does in the view in one piece).
    let whole_box = sharpening
        .map(|sh| whole_window(job, spec, sh))
        .transpose()?;
    let halo = sharpening.map_or(0, |s| s.halo);
    // A band of a magnified view reads the 100 % picture under its own rows: its window is the
    // whole view's box moved to where that picture starts (`magnified_band_window`).
    let image = job.final_size()?;
    let frame_of = |v: &ViewSpec| {
        sharpening.and_then(|sh| sh.frame_geometry(&v.view_to_final, (v.out_w, v.out_h), image))
    };
    let whole_origin = frame_of(spec).and_then(|g| g.origin);
    // The bands of a frame that stays on the device are gathered there, into one buffer the device
    // can bind whole; a frame larger than that is read back band by band, as every frame is.
    let frame_bytes = 4 * spec.out_w as u64 * spec.out_h as u64;
    let host_bands;
    let spec = if spec.output == FrameOutput::Device && frame_bytes > route.frame_bytes {
        host_bands = ViewSpec {
            output: FrameOutput::Host,
            ..spec.clone()
        };
        &host_bands
    } else {
        spec
    };
    let mut parts = Vec::new();
    let (mut scale, mut sharp) = (1, true);
    let mut row = 0;
    for band in device::bands_of(spec, rows) {
        job.check()?;
        let window = match (whole_box, whole_origin) {
            (Some(b), Some(origin)) => {
                StageWindow::Of(magnified_band_window(b, origin, frame_of(&band).as_ref()))
            }
            (Some(b), None) => StageWindow::Of(band_window(b, row, band.out_h, halo)),
            (None, _) => StageWindow::Own,
        };
        row += band.out_h;
        match whole(job, &band, grade, sharpening, Some(route), window)? {
            Flow::Done(done) if done.device == ComputeDevice::Gpu || done.paper => {
                parts.push(done.rgba);
                // A band of paper says nothing of the raw group; of the others the coarsest counts,
                // as `sharp` says that one of them was made from less than the zoom asks for.
                if !done.paper {
                    scale = scale.max(done.scale);
                    sharp &= done.sharp;
                }
            }
            Flow::Done(_) | Flow::Cpu => return Ok(Flow::Cpu),
        }
    }
    let rgba = if parts.iter().any(|p| matches!(p, Rgba8::Device(_))) {
        let data = GatherJob {
            parts,
            bytes: frame_bytes,
        };
        let Some(rgba) = attempt(job, route.run(data, device::gather_job))? else {
            return Ok(Flow::Cpu);
        };
        rgba
    } else {
        let mut rgba = Vec::with_capacity(4 * spec.out_w * spec.out_h);
        for part in parts {
            if let Rgba8::Host(bytes) = part {
                rgba.extend_from_slice(&bytes);
            }
        }
        Rgba8::Host(rgba)
    };
    Ok(Flow::Done(Done {
        rgba,
        device: ComputeDevice::Gpu,
        scale,
        sharp,
        paper: false,
    }))
}

/// How a view is cut for the device (`docs/23` section 5.12, *Limits*): the coarsest cut into bands of rows, or into tiles
/// when one row of the wider picture is more than a binding, for which **every binding of every piece fits**, found by
/// [`search_cut`] from the areas the scheduler infers for each candidate piece (`tile_overflow`). `Shape::Whole` is one
/// pass. `None` when not even the smallest tile fits, which is a resource limit (the reach of the spatial steps alone fills
/// a binding): the reason has been recorded (the CPU note, `RenderReport::cpu_reason`) and the CPU makes the frame.
///
/// Only a view the device makes whole, from the sampler to the RGBA8 frame, is cut, and with output sharpening only when
/// the device also runs the stage (the CPU stage takes the whole frame: `build_display_in_bands`). The pieces give the view
/// in one piece: every device stage is tile-exact, the stage's window is the whole view's, the dither counts from the
/// piece's place, and a magnified view's piece reads the 100 % picture under it (`device_magnify`; the tests find the bands
/// identical to the view in one piece).
fn band_split(
    job: &mut Job<'_>,
    spec: &ViewSpec,
    sharpening: Option<&ViewSharpening>,
    route: &ViewRoute,
    chains: &[&ColorChain],
) -> Result<Option<Shape>, RenderError> {
    let stages = route.stages;
    if !(stages.color && (sharpening.is_none() || stages.tail)) {
        return Ok(Some(Shape::Whole));
    }
    let step = spec.view_to_final.m[0][0];
    let magnified = sharpening.is_some() && step.is_finite() && step < 1.0 - 1e-9;
    let image = job.final_size()?;
    let plan = job.plan()?;
    let geometry = job.geometry()?.at_full_resolution();
    // The picture a piece's colour pass makes: the piece, or with output sharpening the piece grown by the stage's
    // receptive field.
    let frame_of = |v: &ViewSpec| {
        let g = sharpening
            .and_then(|sh| sh.frame_geometry(&v.view_to_final, (v.out_w, v.out_h), image))?;
        Some(g)
    };
    // What a piece costs, or the first binding of it that does not fit, as `Err((bytes needed, bytes allowed))`: the pictures its
    // areas make (the colour pass's frame, the wider picture of the Film nodes), the 100 % picture and RGBA8 frame under a
    // magnified piece, and the camera RGB each of them reads. The cost is the pixels the piece processes: its frame and its
    // wider picture (`Shape::cost` adds the fixed cost of a piece).
    let measure =
        |job: &mut Job<'_>, piece: &ViewSpec| -> Result<Result<u64, (u64, u64)>, RenderError> {
            let frame = frame_of(piece);
            if magnified && let Some(g) = &frame {
                let planes = picture_bytes(g.width, g.height);
                let rgba8 = 4 * piece.out_w as u64 * piece.out_h as u64;
                if planes > route.band_bytes {
                    return Ok(Err((planes, route.band_bytes)));
                }
                if rgba8 > route.band_bytes {
                    return Ok(Err((rgba8, route.band_bytes)));
                }
            }
            let read = match frame {
                Some(g) => ViewSpec {
                    out_w: g.width,
                    out_h: g.height,
                    view_to_final: g.view_to_final,
                    ..piece.clone()
                },
                None => piece.clone(),
            };
            let own = picture_bytes(read.out_w, read.out_h);
            if own > route.band_bytes {
                return Ok(Err((own, route.band_bytes)));
            }
            let mut pixels = own / 16;
            // The wider picture of the Film nodes: the piece grown by the reach the scheduler infers. (The raster masks'
            // planes are made in tiles of their own when theirs does not fit: `grown_input`.)
            let wide = raster_grown(job, &read, chains)?;
            if let Some(w) = &wide {
                let need = picture_bytes(w.out_w, w.out_h);
                if need > route.band_bytes {
                    return Ok(Err((need, route.band_bytes)));
                }
                pixels += need / 16;
            }
            // The CPU samples: what goes up is the piece's frame, which the cut already holds.
            if !stages.sampler {
                return Ok(Ok(pixels));
            }
            let mut reads = vec![read];
            reads.extend(wide);
            for read in &reads {
                let bytes = if !plan.reduced && plan.effective_scale(read.k) == 1 {
                    // Full-resolution tiles: the region `prepare_view` would read (a coarse frame reads less, the 1/2 image,
                    // which this bounds too).
                    geometry
                        .grid_from((plan.out_w, plan.out_h), read.view_to_final)
                        .source_bounds(0, 0, read.out_w, read.out_h, 3)
                        .map(|(x0, y0, x1, y1)| camera_bytes(x1 - x0, y1 - y0))
                } else {
                    prepare_view(job, read)?.source_window_bytes()
                };
                if let Some(b) = bytes.filter(|b| *b > route.source_bytes) {
                    return Ok(Err((b, route.source_bytes)));
                }
            }
            Ok(Ok(pixels))
        };
    // Where to start the rows: what the widest picture of one row of the view allows, from its areas. A start only.
    let rows_guess = if magnified {
        None
    } else {
        let probe = tile_of(spec, 0, spec.out_h / 2, spec.out_w, 1);
        let read = match frame_of(&probe) {
            Some(g) => (g.width, g.height),
            None => (probe.out_w, probe.out_h),
        };
        let wide = raster_grown(job, &probe, chains)?.map_or((0, 0), |w| (w.out_w, w.out_h));
        let widest = read.0.max(wide.0);
        let reach_rows = read.1.max(wide.1).saturating_sub(1);
        let fit_rows = (route.band_bytes / picture_bytes(widest, 1).max(1)) as usize;
        Some(fit_rows.saturating_sub(reach_rows).max(1))
    };
    let mut last = None;
    let shape = search_cut(
        spec.out_w,
        spec.out_h,
        rows_guess,
        true,
        // A view with a Film node is cut by cost, bands and tiles: thin bands each read nearly the whole wider picture, and
        // tiles of a sharpened view cost the CPU stage over the display frame (about 150 ms at 2080 x 1387), far less than
        // the work they save. A sharpened view without one is cut in bands (the device's fused tail, and the pixels of the
        // view in one piece bit for bit) before the ladder tries tiles; an unsharpened one tries tiles when no band fits.
        match (sharpening.is_some(), chains.iter().any(|c| c.has_films())) {
            // Tiles of a sharpened view leave the stage to the CPU (the pixels of the view in one piece to a code, not bit
            // for bit, where its bands are bit for bit: `device_bands_of_a_magnified_film_view_equal_the_view_in_one_piece`):
            // a sharpened view is cut in bands when 16 fit, and with a Film node in tiles when they do not.
            (true, true) => 0,
            (true, false) => NO_TILES,
            (false, true) => 100,
            (false, false) => 0,
        },
        &mut |shape, tiles| {
            // A shape is accepted only when every one of its pieces fits: the cut's invariant is for every piece, not for a
            // sample (the escaped buffers of G-12 and of CI run 44869390323, and at 147 % a piece's read area depends on its
            // fractional offset). Of a grid of more than 16 tiles the corners and the middle tiles are measured first
            // (`sample_tiles`), so that a shape that does not fit is rejected after a few pieces; the rest follow only for a
            // shape whose sample fits. The pixels are the sum over every piece.
            let sample: Vec<(usize, usize, usize, usize)> = match shape {
                Shape::Tiles(..) if tiles.len() > 16 => sample_tiles(tiles),
                _ => Vec::new(),
            };
            let mut pixels = 0u64;
            for &(x, y, w, h) in sample
                .iter()
                .chain(tiles.iter().filter(|t| !sample.contains(t)))
            {
                match measure(job, &tile_of(spec, x, y, w, h))? {
                    Ok(px) => pixels += px,
                    Err(over) => {
                        last = Some(over);
                        return Ok(None);
                    }
                }
            }
            Ok::<Option<u64>, RenderError>(Some(pixels))
        },
    )?;
    tracing::debug!(
        view = %format!("{}x{}", spec.out_w, spec.out_h),
        sharpened = sharpening.is_some(),
        magnified,
        band_bytes = route.band_bytes,
        ?shape,
        ?last,
        "the cut of a view"
    );
    if shape.is_none() {
        let (requested, limit) = last.unwrap_or((0, route.band_bytes));
        // The planner's own refusal: no cut of the view fits, and no pass has run for it (`RenderReport::cut_refused`).
        job.cut_refused = true;
        job.view_gpu_failed(&GpuError::BufferTooLarge { requested, limit })?;
    }
    Ok(shape)
}

/// The view `spec` of the tile of `w x h` pixels at `(x, y)` of it: a view of its own, with the dither counted from its
/// place in the view.
fn tile_of(spec: &ViewSpec, x: usize, y: usize, w: usize, h: usize) -> ViewSpec {
    ViewSpec {
        out_w: w,
        out_h: h,
        view_to_final: Affine::scale_translate(1.0, 1.0, x as f64, y as f64)
            .then(&spec.view_to_final),
        dither_origin: (spec.dither_origin.0 + x, spec.dither_origin.1 + y),
        ..spec.clone()
    }
}

/// The wider picture a Film node reads for the picture `read`, as a view of its own, or `None` when no chain has a Film node
/// (the raster planes are made in tiles and need no whole wider picture), none of the photo is in `read`, or nothing is read
/// beyond it. **The same area the render reads** ([`raster_read`]: the scheduler's inference cut to the photo's extent), not an
/// estimate of it: the cut's invariant is that every buffer of every piece fits, and a buffer is sized by this area (G-12:
/// a symmetrical bound of the reach could be smaller than the area, for a view at the photo's edge or with several
/// spatial steps, and a piece judged to fit then did not).
fn raster_grown(
    job: &mut Job<'_>,
    read: &ViewSpec,
    chains: &[&ColorChain],
) -> Result<Option<ViewSpec>, RenderError> {
    // Only a chain with a Film node needs the wider picture whole: the planes of the others are made in tiles when it does
    // not fit (`grown_input`), so it does not decide the cut.
    if read.before || !chains.iter().any(|c| c.has_films()) {
        return Ok(None);
    }
    let prepared = prepare_view_with(job, read, false)?;
    let Some(grid) = prepared.photo_grid() else {
        return Ok(None);
    };
    let Some(rr) = raster_read(job, read, chains, Some(&grid))? else {
        return Ok(None);
    };
    let grown = (rr.spec.out_w, rr.spec.out_h) != (read.out_w, read.out_h);
    Ok(grown.then_some(rr.spec))
}

fn display_key(
    job: &mut Job<'_>,
    grown: &ViewSpec,
    grade: &GradePlan,
    sharpening: &ViewSharpening,
    window: StageWindow,
) -> Result<String, RenderError> {
    let params = job.params()?;
    // The sharpening amount is not part of it: the frame is what the amount is applied to. The
    // halo is (it is what the view was grown by).
    let geometry = job.geometry()?;
    let mut key = format!(
        "display|{:?}|{:?}|{:?}|{:?}|{}x{}|{:?}|{}|{}",
        params.key(),
        grade.key,
        geometry,
        grown.view_to_final,
        grown.out_w,
        grown.out_h,
        grown.k,
        grown.coarse_only,
        sharpening.halo
    );
    // A band of a cut view keeps the box of the whole view with its frame: the same pixels in the
    // frame of another view have another box, and a frame resident with one must not serve the other.
    if let StageWindow::Of(b) = window {
        key.push_str(&format!("|window{b:?}"));
    }
    // The lens moves every pixel the frame holds: a move of one of its sliders is a new frame.
    if let Some(lens) = job.lens_key()? {
        key.push_str(&format!("|{lens}"));
    }
    // What the removals have made: a frame drawn before the fix was ready is not the frame with it.
    if let Some(removals) = job.removal_key() {
        key.push_str(&format!("|{removals}"));
    }
    Ok(key)
}

// ---------------------------------------------------------------------------------------------
// Views
// ---------------------------------------------------------------------------------------------

/// The reduction of the raw group a zoom needs (device pixels per full-resolution image pixel):
/// the image must have at least as many pixels as it is shown with, and is never upscaled.
#[must_use]
pub fn scale_for_zoom(zoom: f64) -> usize {
    if zoom <= 0.25 {
        4
    } else if zoom <= 0.5 {
        2
    } else {
        1
    }
}

/// One view of a photo: an output grid and the map from it to the final image.
#[derive(Debug, Clone)]
pub(crate) struct ViewSpec {
    pub out_w: usize,
    pub out_h: usize,
    /// Output pixels to pixels of the final image at full resolution.
    pub view_to_final: Affine,
    /// The reduction of the raw group wanted (before the plan's limits).
    pub k: usize,
    pub target: OutputTarget,
    pub before: bool,
    pub coarse_only: bool,
    pub cache: bool,
    pub background: [u8; 3],
    /// The queue priority of the device jobs of the view: a thumbnail's must not jump ahead of the
    /// viewport's.
    pub gpu_priority: Priority,
    /// The place of the view's pixel (0, 0) in the picture the dither texels are counted in: (0, 0)
    /// for a whole view, `(0, row)` for a band of one ([`device::bands_of`]), so that a band
    /// dithers as the same rows of the whole view do.
    pub dither_origin: (usize, usize),
    /// Where the finished frame goes: [`FrameOutput::Device`] for the native viewport's frames
    /// only.
    pub output: FrameOutput,
}

impl ViewSpec {
    /// Whether a pixel of the view lies beside the final image, which is `image` pixels large.
    fn shows_beside(&self, (fw, fh): (usize, usize)) -> bool {
        let (ax, ay) = self.view_to_final.apply(0.5, 0.5);
        let (bx, by) = self
            .view_to_final
            .apply(self.out_w as f64 - 0.5, self.out_h as f64 - 0.5);
        ax.min(bx) < 0.0 || ay.min(by) < 0.0 || ax.max(bx) > fw as f64 || ay.max(by) > fh as f64
    }
}

/// The sampled camera RGB of a view and how it was found.
pub(crate) struct SampledView {
    pub sampled: Arc<Sampled>,
    pub scale: usize,
    /// The view's geometry as plain data, when it has pixels: where its pixels are in the photo frame.
    pub grid: Option<SamplerGrid>,
}

impl SampledView {
    /// The place in the photo frame of pixel `(x, y)` of the view.
    pub(crate) fn spot_at(&self, x: usize, y: usize) -> PixelAt<'static> {
        let grid = self.grid.as_ref()?;
        Some(PhotoSpot::new(
            GridPositions::new(grid, (0, 0)).position(x, y),
            grid.photo_frame(),
        ))
    }
}

/// Steps 1 and 2 of the module documentation: the raw group's pixels (the reduced image, or the
/// full-resolution tiles the view reads) and the geometry that maps the view onto them.
pub(crate) fn prepare_view(
    job: &mut Job<'_>,
    spec: &ViewSpec,
) -> Result<PreparedView, RenderError> {
    let _span = ym_gpu::perf::span(ym_gpu::perf::Stage::Prepare);
    prepare_view_with(job, spec, true)
}

/// [`prepare_view`]; with `pixels` false the full-resolution tiles a view reads are not assembled
/// (the view then holds an empty image: it is for its grid and its scale, the bounding box of the
/// photo in it, not for sampling).
fn prepare_view_with(
    job: &mut Job<'_>,
    spec: &ViewSpec,
    pixels: bool,
) -> Result<PreparedView, RenderError> {
    let plan = job.plan()?;
    let geom = job.geometry()?;
    let (w, h) = (spec.out_w, spec.out_h);
    // What lies beside the final image is paper, whatever the canvas holds there ([`Grid::cut_to`]).
    // A view that lies on the final image is left as it is.
    let image = if job.cut_to_image {
        Some(job.final_size()?)
    } else {
        None
    };
    let cut = |grid: Grid| match image {
        Some(image) => grid.cut_to(&spec.view_to_final, image),
        None => grid,
    };
    // A camera-processed file has no mosaic, so any scale works; the limit that keeps a reduced
    // image at least a few pixels across applies to both.
    let mut k = plan.effective_scale(spec.k);
    let mut sharp = true;
    // Full-resolution tiles of a mosaic: only when they are ready or may be computed.
    if !plan.reduced && k == 1 {
        let grid = geom
            .at_full_resolution()
            .grid_from((plan.out_w, plan.out_h), spec.view_to_final);
        if let Some((x0, y0, x1, y1)) = grid.source_bounds(0, 0, w, h, 3) {
            let rect = Rect::new(x0, y0, x1 - x0, y1 - y0);
            if spec.coarse_only && !job.lens_tiles_ready(rect)? {
                k = plan.effective_scale(2).max(2);
                sharp = false;
            } else {
                let region = if pixels {
                    job.lens_region_pixels(rect)?
                } else {
                    Pixels::Host(Arc::new(RgbImage::new(0, 0)))
                };
                return Ok(PreparedView {
                    source: ViewSource::Image {
                        pixels: region,
                        origin: (x0, y0),
                        grid: cut(grid),
                    },
                    scale: 1,
                    sharp,
                    width: w,
                    height: h,
                    snap_positions: spec.target == OutputTarget::Viewport,
                });
            }
        } else {
            // Nothing of the photo is in view.
            return Ok(PreparedView {
                source: ViewSource::Empty,
                scale: 1,
                sharp,
                width: w,
                height: h,
                snap_positions: false,
            });
        }
    }
    let backing = job.lens_group_backing(k)?;
    let (group_w, group_h) = backing.size();
    // A group after the lens is not the raw group: a read-back that has to make it again makes the lens
    // too.
    let source = if job.lens_ctx()?.is_some() {
        PartSource::LensGroup(k)
    } else {
        PartSource::Group(k)
    };
    let pixels = match backing {
        Backing::Cpu(image) => Pixels::Host(image),
        Backing::Gpu(image) => Pixels::Resident {
            parts: vec![ResidentPart {
                image,
                at: (0, 0),
                source,
            }],
            rect: Rect::new(0, 0, group_w, group_h),
        },
    };
    let inv = 1.0 / k as f64;
    let v2f = spec
        .view_to_final
        .then(&Affine::scale_translate(inv, inv, 0.0, 0.0));
    let grid = cut(geom.grid_from((group_w, group_h), v2f));
    Ok(PreparedView {
        source: ViewSource::Image {
            pixels,
            origin: (0, 0),
            grid,
        },
        scale: k,
        sharp,
        width: w,
        height: h,
        snap_positions: spec.target == OutputTarget::Viewport,
    })
}

/// Steps 1 to 3 of the module documentation, on the device when the sampler is there (the
/// histogram's sample: the pixels come back to the host, where the counting stays), else on the CPU.
/// A device error samples on the CPU for this call, with the usual note.
pub(crate) fn sample_view_routed(
    job: &mut Job<'_>,
    spec: &ViewSpec,
) -> Result<SampledView, RenderError> {
    let prepared = prepare_view(job, spec)?;
    let route = job
        .view_gpu()?
        .map(|gpu| ViewRoute::new(job, gpu, spec.gpu_priority));
    let sampled = sample_routed(job, &prepared, route.as_ref())?;
    Ok(SampledView {
        sampled,
        scale: prepared.scale,
        grid: prepared.photo_grid(),
    })
}

/// Steps 1 to 3 of the module documentation for a view of one pixel, the readout under the pointer,
/// which is asked for on every move of the mouse over the photo. Pixels that are on the device (the
/// caches keep the group and the tiles there,
/// [`RenderOptions::resident_caches`](super::graph::RenderOptions::resident_caches)) are sampled
/// there and one pixel comes back: a host read of them would bring the whole group or the tiles back
/// and replace the cache entries with host images ([`Job::host_pixels`]), and the next frame would
/// upload its window again, so the residency would be gone as soon as the pointer moved. Pixels that
/// are on the host are sampled on the host (no device job for a pixel). A device error samples on the
/// CPU for this call, with the usual note.
pub(crate) fn sample_view_in_place(
    job: &mut Job<'_>,
    spec: &ViewSpec,
) -> Result<SampledView, RenderError> {
    let prepared = prepare_view(job, spec)?;
    let on_device = matches!(
        prepared.source,
        ViewSource::Image {
            pixels: Pixels::Resident { .. },
            ..
        }
    );
    let sampled = if on_device {
        let route = job
            .view_gpu()?
            .map(|gpu| ViewRoute::new(job, gpu, spec.gpu_priority));
        sample_routed(job, &prepared, route.as_ref())?
    } else {
        prepared.sample_host(job)?
    };
    Ok(SampledView {
        sampled,
        scale: prepared.scale,
        grid: prepared.photo_grid(),
    })
}

/// A whole view: sample, colour pass, report. Frames of a viewport go through the frame cache.
pub(crate) fn render_view(mut job: Job<'_>, spec: &ViewSpec) -> Result<RenderedFrame, RenderError> {
    // The Before view reads a source made for it (`PhotoSource::for_before_view`: no R3), and nothing
    // else does: the raw front and the colour pass must agree on which picture this is.
    debug_assert_eq!(
        job.src.before_view, spec.before,
        "a Before view is rendered from the source made for it, and only that"
    );
    // The mask view (`docs/23` section 5.8; only a viewport frame has one): Mask only is the chain compiled to
    // the node's mask, unsharpened, as the frame's own plan; Overlay is the photo as it is, with that chain run
    // beside it for the tint, which goes on the sharpened frame (an unsharpened photo takes the sharpened road
    // with a stage that does nothing, so that the tint has the same place on every view).
    job.prepare_mask_view(spec.target)?;
    job.cut_to_image = spec.shows_beside(job.final_size()?);
    // Show spots (`docs/37` section 2.6) draws the node's own picture, high-passed: a frame of its own (`spots_pass`).
    if let Some((_, slider, plan)) = job.spots_view() {
        return spots_pass::render(job, spec, slider, &plan);
    }
    let mask_only = job.mask_view().is_some_and(|v| v.style.is_mask_only());
    let grade = match job.mask_grade().filter(|_| mask_only) {
        Some(mask) => mask,
        None => job.grade(spec.target, true)?,
    };
    let overlay = job.overlay_grade().is_some();
    let sharpening = if mask_only {
        None
    } else {
        let stage = view_sharpening(&mut job, spec)?;
        if overlay {
            Some(stage.unwrap_or_else(ViewSharpening::none))
        } else {
            stage
        }
    };
    let cache_key = spec
        .cache
        .then(|| frame_key(&mut job, spec, &grade, sharpening.as_ref()))
        .transpose()?;
    if let Some(key) = &cache_key
        && let Some(hit) = job.g.cached_frame(key)
        && !(spec.coarse_only && !hit.sharp)
        // A frame kept on the device serves a request on that device only, while it works.
        && hit
            .on_device
            .as_ref()
            .is_none_or(|d| d.usable_with(job.options().gpu.as_ref()))
    {
        job.runs.frame_hits += 1;
        let (scale, device) = (hit.report.scale, hit.report.device);
        let mut frame = (*hit).clone();
        frame.report = job.finish(scale, device, spec.target);
        return Ok(frame);
    }
    // The overlay is made whole on the device (sampler or upload, colour pass, the mask chain, the stage, the
    // tint and C13 in one job) or whole on the CPU; a device whose stages do not cover that leaves it to the CPU.
    // A Film node runs on the device: its pictures are made before the colour pass, in the same job (`film_pass`,
    // `ym_gpu::kernels::film_stack`); a device error on the frame is answered on the CPU as for any other kernel.
    let route = job
        .view_gpu()?
        .map(|gpu| ViewRoute::new(&job, gpu, spec.gpu_priority))
        .filter(|r| !overlay || (r.stages.color && r.stages.tail));
    let gpu = route.as_ref().map(ViewRoute::gpu_ref);
    let done = render_pass(&mut job, spec, &grade, sharpening.as_ref(), route)?;
    let (rgba, on_device) = match (done.rgba, gpu) {
        (Rgba8::Host(rgba), _) => (rgba, None),
        (Rgba8::Device(buffer), Some(gpu)) => (
            Vec::new(),
            Some(DeviceFrame {
                buffer,
                width: spec.out_w,
                height: spec.out_h,
                gpu,
            }),
        ),
        // Only a device job keeps a frame on the device, and a request without a route runs none.
        (Rgba8::Device(_), None) => {
            return Err(RenderError::Image(
                "This frame can't be shown: it was made on a graphics card the request did not use."
                    .to_owned(),
            ));
        }
    };
    // Show skin areas: one face's areas tinted on the finished pixels (`face_areas`).
    let mut rgba = rgba;
    if let Some((number, entry)) = job.face_view().cloned()
        && on_device.is_none()
    {
        let final_px = job.final_size()?;
        face_areas::tint_skin_areas(
            &mut rgba,
            (spec.out_w, spec.out_h),
            &spec.view_to_final,
            final_px,
            &entry,
            number,
        );
    }
    let graph = Arc::clone(&job.g);
    let report = job.finish(done.scale, done.device, spec.target);
    let frame = RenderedFrame {
        width: spec.out_w,
        height: spec.out_h,
        rgba,
        on_device,
        sharp: done.sharp,
        report,
    };
    if let Some(key) = cache_key {
        graph.store_frame(key, Arc::new(frame.clone()));
    }
    Ok(frame)
}

/// The output sharpening of a view, if it has any (see [`ViewSharpening::of_view`]).
fn view_sharpening(
    job: &mut Job<'_>,
    spec: &ViewSpec,
) -> Result<Option<ViewSharpening>, RenderError> {
    let amount = job.src.settings.output().output_sharpening;
    if spec.before || amount.is_nan() || amount <= 0.0 {
        return Ok(None);
    }
    let image = job.final_size()?;
    ViewSharpening::of_view(amount, &spec.view_to_final, image, spec.before)
}

fn frame_key(
    job: &mut Job<'_>,
    spec: &ViewSpec,
    grade: &GradePlan,
    sharpening: Option<&ViewSharpening>,
) -> Result<String, RenderError> {
    let params = job.params()?;
    let geometry = job.geometry()?;
    let mut key = format!(
        "{:?}|{:?}|{:?}|{:?}|{}x{}|{:?}|{}|{}",
        params.key(),
        grade.key,
        geometry,
        spec.view_to_final,
        spec.out_w,
        spec.out_h,
        spec.k,
        spec.before,
        spec.coarse_only
    );
    // The amount belongs to the finished frame, not to the display-linear one under it.
    if sharpening.is_some() {
        key.push_str(&format!(
            "|os{:?}",
            job.src.settings.output().output_sharpening
        ));
    }
    // A frame kept on the device and one read back are the same pixels in different places; each
    // request is served the kind it asked for.
    if spec.output == FrameOutput::Device {
        key.push_str("|device");
    }
    // The mask view shows another picture of the same photo.
    if let Some(mask) = job.mask_key() {
        key.push_str(&format!("|{mask}"));
    }
    // The lens moves every pixel the frame holds: a move of one of its sliders is a new frame.
    if let Some(lens) = job.lens_key()? {
        key.push_str(&format!("|{lens}"));
    }
    // What the removals have made: a frame drawn before the fix was ready is not the frame with it.
    if let Some(removals) = job.removal_key() {
        key.push_str(&format!("|{removals}"));
    }
    Ok(key)
}

// ---------------------------------------------------------------------------------------------
// Public API on the renderer
// ---------------------------------------------------------------------------------------------

impl Renderer {
    /// The size of the final image (after the lens crop, orientation, straighten and crop) at full
    /// resolution: what the viewport's zoom and the export size are measured against.
    ///
    /// # Errors
    ///
    /// [`RenderError`] when the photo's data cannot be prepared.
    pub fn final_size(
        &self,
        src: &PhotoSource,
        cancel: &CancelToken,
    ) -> Result<(usize, usize), RenderError> {
        Job::new(self, src, cancel)?.final_size()
    }

    /// The photo's blur map as a Background row reads it (`docs/23` section 4.6): `P`, the probability that a cell
    /// is out of focus, over the photo frame (the photo as the camera oriented it), made from the raw group's
    /// lens plane by the learned model (the classical detector when the model cannot run) and kept for the photo.
    /// It is the map the lens's Anamorphic uses, made once for both, and it does not move with the lens sliders. For
    /// checks and diagnostics, like [`Renderer::geometry`].
    ///
    /// # Errors
    ///
    /// [`RenderError`] when the photo's data cannot be prepared or the request is cancelled.
    pub fn blur_map(
        &self,
        src: &PhotoSource,
        cancel: &CancelToken,
    ) -> Result<Arc<ym_color::mask_raster::BlurMap>, RenderError> {
        let mut job = Job::new(self, src, cancel)?;
        let map = Arc::clone(&job.blur_entry()?.photo);
        job.finish(1, ComputeDevice::Cpu, OutputTarget::Srgb);
        Ok(map)
    }

    /// The geometry the photo is sampled with: the camera's orientation, the user's turns, the
    /// straighten angle and the crop, through the lens's bend when the photo has one (L4, `docs/21`
    /// section 4; [`Geometry::warp`]). The bend is the one every view and export of the photo uses:
    /// made once on the full-resolution canvas, so a reduced canvas takes the same zoom. For checks and
    /// diagnostics, like [`Renderer::camera_region`].
    ///
    /// # Errors
    ///
    /// [`RenderError`] when the photo's data or its lens cannot be prepared.
    pub fn geometry(
        &self,
        src: &PhotoSource,
        cancel: &CancelToken,
    ) -> Result<Geometry, RenderError> {
        Job::new(self, src, cancel)?.geometry()
    }

    /// The frame of a viewport state: the photo in the cell at the zoom and pan of `state`, in
    /// Display P3, with the letterbox painted (`docs/01` section Native viewport).
    ///
    /// # Errors
    ///
    /// [`RenderError`] for unusable data or a cancelled job.
    pub fn viewport_frame(
        &self,
        src: &PhotoSource,
        state: &ViewportState,
        options: &FrameOptions,
        cancel: &CancelToken,
    ) -> Result<RenderedFrame, RenderError> {
        self.viewport_frame_to(src, state, options, FrameOutput::Host, cancel)
    }

    /// [`Renderer::viewport_frame`] with the place the frame's bytes go: with
    /// [`FrameOutput::Device`] a frame the device makes stays there ([`RenderedFrame::on_device`],
    /// the same bytes the readback gives), for the native viewport to draw straight from the
    /// device's memory (`docs/17-gpu.md` section 16).
    ///
    /// # Errors
    ///
    /// [`RenderError`] for unusable data or a cancelled job.
    pub fn viewport_frame_to(
        &self,
        src: &PhotoSource,
        state: &ViewportState,
        options: &FrameOptions,
        output: FrameOutput,
        cancel: &CancelToken,
    ) -> Result<RenderedFrame, RenderError> {
        let before_src;
        let src = if state.before {
            before_src = src.for_before_view();
            &before_src
        } else {
            src
        };
        // The mask view is a view of the node view: never part of the Before view.
        let mask_view = state.mask_view.filter(|_| !state.before);
        let mut job = Job::new(self, src, cancel)?.with_mask_view(mask_view);
        let image = job.final_size()?;
        let (spec, zoom, geometry) = self.viewport_spec(&job, state, image, options, output);
        let ask = level::ask(&mut job, &spec, geometry, mask_view.is_some())?;
        // The `ym::perf` line of the frame (`crate::perf`); `None`, and nothing measured, unless `YM_PERF` is on.
        let probe = crate::perf::FrameProbe::start(
            self.options().gpu.clone(),
            super::color::uses_rasters(&job.src.settings),
            match mask_view {
                None => "none",
                Some(v) if v.row.is_some() => "row",
                Some(v) if v.style == super::viewport::MaskStyle::Spots => "spots",
                Some(v) if v.style.is_mask_only() => "mask_only",
                Some(_) => "overlay",
            },
            zoom,
        );
        // A level of this zoom that has the window's rows serves it as a rectangle copied out of the strips; else the window is
        // rendered as ever (`frame::level`).
        let served = match &ask {
            Some(ask) => level::crop(&mut job, &spec, ask),
            None => Ok(None),
        };
        // Else, for the first request of a round at a zoom that has no picture of its own yet, the picture of a nearby zoom's level
        // resampled stands in at once, marked not sharp: the shell then asks for the exact frame (`frame.sharp`).
        let (served, drafted) = match served {
            Ok(None) => match level::draft(&mut job, &spec, image, mask_view.is_some()) {
                Ok(Some(draft)) => (Ok(Some(draft)), true),
                Ok(None) => (Ok(None), false),
                Err(e) => (Err(e), false),
            },
            other => (other, false),
        };
        let result = match served {
            Ok(Some((buffer, gpu))) => {
                let report = job.finish(1, ComputeDevice::Gpu, spec.target);
                Ok(RenderedFrame {
                    width: spec.out_w,
                    height: spec.out_h,
                    rgba: Vec::new(),
                    on_device: Some(DeviceFrame {
                        buffer,
                        width: spec.out_w,
                        height: spec.out_h,
                        gpu,
                    }),
                    sharp: !drafted,
                    report,
                })
            }
            Ok(None) => render_view(job, &spec),
            Err(e) => Err(e),
        };
        if let Some(probe) = probe {
            probe.finish(&result);
        }
        let mut frame = result?;
        // A window rendered with no level to serve it: the level is wanted (made in the background once the settings and the
        // zoom have held still).
        if let Some(ask) = ask
            && frame.report.runs.level_hits == 0
            && frame.sharp
            && frame.report.device == ComputeDevice::Gpu
        {
            self.want_level(src, ask);
        }
        // What the next round of the viewport is told at its start (`Renderer::views_on_cpu`): a frame the device refused is
        // the CPU's, and so is the next until the device makes one. A frame from the cache says nothing new.
        if frame.report.runs.frame_hits == 0
            && frame.report.runs.level_hits == 0
            && let Some(graph) = self.existing_graph(src.id)
        {
            graph.note_view_frame(
                frame.report.device_refused,
                frame.report.device == ComputeDevice::Gpu,
            );
        }
        // The zoom belongs to the request, not to the pixels (a cached frame is served for the
        // same view): say what this request asked for.
        frame.report.zoom = Some(FrameZoom {
            zoom,
            fit_zoom: state.fit_zoom(image),
        });
        // The header's status text is the last *viewport* render: a thumbnail, a look tile, a pixel
        // readout or an export of the same photo must not replace it.
        self.note_stats(src.id, frame.report.stats());
        Ok(frame)
    }

    /// The view of a viewport state: the spec of its frame, the zoom, and where the window lies in the level of that zoom
    /// when the zoom has levels ([`level::geometry_of`]). With levels on, the dither of the frame is counted from the
    /// window's place in the level, whether or not the level is made yet, so that the frame looks the same on either road.
    fn viewport_spec(
        &self,
        job: &Job<'_>,
        state: &ViewportState,
        image: (usize, usize),
        options: &FrameOptions,
        output: FrameOutput,
    ) -> (ViewSpec, f64, Option<level::LevelGeometry>) {
        let (dw, dh) = state.device_size();
        let zoom = state.zoom(image);
        let view_to_final = state.view_to_final(image);
        let geometry = job
            .options()
            .levels
            .then(|| level::geometry_of(&view_to_final, zoom, image, (dw, dh), state.is_fit(image)))
            .flatten();
        let spec = ViewSpec {
            out_w: dw,
            out_h: dh,
            view_to_final,
            k: scale_for_zoom(zoom),
            target: OutputTarget::Viewport,
            before: state.before,
            coarse_only: options.coarse_only,
            cache: !options.no_cache,
            background: self.options().background,
            gpu_priority: Priority::Viewport,
            dither_origin: geometry.map_or((0, 0), |g| g.origin),
            output,
        };
        (spec, zoom, geometry)
    }

    /// Makes the whole-image level of the zoom `state` shows, now, on the calling thread (the background fill does the same
    /// band by band after the settings have held still, [`level`]): tests, and a caller that wants a pan to be free at once.
    /// Returns how the level stands: [`level::LevelStatus::Ready`] when it is made, [`level::LevelStatus::None`] when the
    /// state has no level (Fit, above 150 %, a letterbox window, a renderer with `levels` off or no device) or the device
    /// cannot make it.
    ///
    /// # Errors
    ///
    /// [`RenderError`] for unusable data or a cancelled job.
    pub fn fill_level(
        &self,
        src: &PhotoSource,
        state: &ViewportState,
        cancel: &CancelToken,
    ) -> Result<level::LevelStatus, RenderError> {
        self.fill_level_bands(src, state, usize::MAX, cancel)
    }

    /// [`Renderer::fill_level`] for at most `bands` bands of the level: what a part-made level serves, and how a fill
    /// is stopped part-way, for the tests.
    ///
    /// # Errors
    ///
    /// [`RenderError`] for unusable data or a cancelled job.
    pub fn fill_level_bands(
        &self,
        src: &PhotoSource,
        state: &ViewportState,
        bands: usize,
        cancel: &CancelToken,
    ) -> Result<level::LevelStatus, RenderError> {
        let mut job = Job::new(self, src, cancel)?;
        let image = job.final_size()?;
        let options = FrameOptions::default();
        let (spec, zoom, geometry) =
            self.viewport_spec(&job, state, image, &options, FrameOutput::Device);
        let Some(ask) = level::ask(&mut job, &spec, geometry, state.mask_view.is_some())? else {
            return Ok(level::LevelStatus::None);
        };
        drop(job);
        self.fill_level_now(src, &ask, cancel, bands);
        Ok(self.level_status(src, zoom))
    }

    /// How the level of `zoom` (device pixels per image pixel) of a photo stands.
    #[must_use]
    pub fn level_status(&self, src: &PhotoSource, zoom: f64) -> level::LevelStatus {
        self.existing_graph(src.id)
            .map_or(level::LevelStatus::None, |g| {
                g.with_levels(|s| s.status(zoom))
            })
    }

    /// The levels a photo holds: how many (a partly made one counts) and the device bytes of their strips.
    #[must_use]
    pub fn levels_held(&self, id: crate::session::PhotoId) -> (usize, usize) {
        self.existing_graph(id)
            .map_or((0, 0), |g| g.with_levels(|s| (s.len(), s.bytes())))
    }

    /// Computes the full-resolution tiles a viewport state shows, so that the next
    /// [`Renderer::viewport_frame`] is sharp. This is the `TileNeural`-priority job of the preview
    /// strategy; today the tiles are classical.
    ///
    /// # Errors
    ///
    /// [`RenderError`] for unusable data or a cancelled job.
    pub fn prepare_tiles(
        &self,
        src: &PhotoSource,
        state: &ViewportState,
        cancel: &CancelToken,
    ) -> Result<usize, RenderError> {
        let before_src;
        let src = if state.before {
            before_src = src.for_before_view();
            &before_src
        } else {
            src
        };
        let mut job = Job::new(self, src, cancel)?.with_gpu_priority(Priority::TileNeural);
        let plan = job.plan()?;
        let image = job.final_size()?;
        if plan.reduced || scale_for_zoom(state.zoom(image)) != 1 {
            return Ok(0);
        }
        // The tiles the frame will read. With output sharpening the frame is the view grown by the
        // stage's receptive field, or, magnified above 100 %, the part of the 100 % picture it
        // covers with its margin ([`ViewSharpening::frame_geometry`]): the tiles under those are
        // needed too, or the frame would stay coarse for want of tiles that nothing computes.
        let to_final = state.view_to_final(image);
        let (dw, dh) = state.device_size();
        let (to_final, dw, dh) = match ViewSharpening::of_view(
            src.settings.output().output_sharpening,
            &to_final,
            image,
            state.before,
        )? {
            None => (to_final, dw, dh),
            Some(sh) => match sh.frame_geometry(&to_final, (dw, dh), image) {
                Some(g) => (g.view_to_final, g.width, g.height),
                None => return Ok(0),
            },
        };
        let grid = job
            .geometry()?
            .at_full_resolution()
            .grid_from((plan.out_w, plan.out_h), to_final);
        let Some((x0, y0, x1, y1)) = grid.source_bounds(0, 0, dw, dh, 3) else {
            return Ok(0);
        };
        job.lens_warm_tiles(Rect::new(x0, y0, x1 - x0, y1 - y0))?;
        let made = job.runs.tiles + job.runs.lens_tiles;
        job.finish(1, ComputeDevice::Cpu, OutputTarget::Viewport);
        Ok(made as usize)
    }

    /// The camera RGB under a point of the cell (the raw group's output, before C1, sampled at the
    /// scale the viewport uses), the grade plan of the photo and the point's place in the photo frame (for the
    /// mask shapes of the nodes): what [`Renderer::sample_pixel`] and [`Renderer::sample_chroma`] read. `None`
    /// outside the photo (the letterbox).
    fn point_reading(
        &self,
        src: &PhotoSource,
        state: &ViewportState,
        css: (f64, f64),
        before: bool,
        cancel: &CancelToken,
    ) -> Result<Option<(Vec3, Arc<GradePlan>, PixelAt<'static>)>, RenderError> {
        Ok(self
            .point_readings(src, state, css, before, 0, cancel)?
            .and_then(|(mut pixels, grade)| {
                let (rgb, at) = pixels.pop()?;
                Some((rgb, grade, at))
            }))
    }

    /// [`Renderer::point_reading`] over the square of `2 * radius_px + 1` output pixels about the point, at the viewport's
    /// scale (`docs/32` section 3.11): each pixel's camera RGB and place, row by row. `radius_px` 0 is the one pixel
    /// [`Renderer::point_reading`] reads, with the same view. `None` when the point is outside the photo.
    #[allow(clippy::type_complexity)]
    fn point_readings(
        &self,
        src: &PhotoSource,
        state: &ViewportState,
        css: (f64, f64),
        before: bool,
        radius_px: usize,
        cancel: &CancelToken,
    ) -> Result<Option<(Vec<(Vec3, PixelAt<'static>)>, Arc<GradePlan>)>, RenderError> {
        let mut job = Job::new(self, src, cancel)?;
        let image = job.final_size()?;
        let Some((fx, fy)) = state.final_point_at(image, css) else {
            return Ok(None);
        };
        let zoom = state.zoom(image);
        // A view of exactly that square, at the scale the viewport uses; one output pixel is one final pixel for the
        // single-pixel reading (as it always was) and `1 / zoom` of one for a square.
        let side = 2 * radius_px + 1;
        let step = if radius_px == 0 || !(zoom.is_finite() && zoom > 0.0) {
            1.0
        } else {
            1.0 / zoom
        };
        let reach = (radius_px as f64 + 0.5) * step;
        let spec = ViewSpec {
            out_w: side,
            out_h: side,
            view_to_final: Affine::scale_translate(step, step, fx - reach, fy - reach),
            k: scale_for_zoom(zoom),
            target: OutputTarget::Viewport,
            before,
            coarse_only: false,
            cache: false,
            background: self.options().background,
            gpu_priority: Priority::Viewport,
            dither_origin: (0, 0),
            output: FrameOutput::Host,
        };
        let grade = job.grade(OutputTarget::Viewport, false)?;
        job.cut_to_image = spec.shows_beside(job.final_size()?);
        let view = sample_view_in_place(&mut job, &spec)?;
        // A square that reaches past the photo or its frame reads the pixels of it that are on them.
        let outside = view.sampled.outside.as_deref();
        let mut pixels = Vec::with_capacity(side * side);
        for y in 0..side {
            for x in 0..side {
                if outside.is_some_and(|o| o[y * side + x] != 0) {
                    continue;
                }
                let p = view.sampled.img.pixel(x, y);
                pixels.push((
                    [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])],
                    view.spot_at(x, y),
                ));
            }
        }
        job.finish(view.scale, ComputeDevice::Cpu, OutputTarget::Viewport);
        Ok((!pixels.is_empty()).then_some((pixels, grade)))
    }

    /// Display values (0 to 255) under a point of the cell, as the viewport shows them (the Before
    /// view included), without the dither and **before output sharpening** (a readout is of the
    /// colour at a point; the stage needs the neighbourhood of a whole view). `None` outside the
    /// photo (the letterbox).
    ///
    /// # Errors
    ///
    /// [`RenderError`] for unusable data or a cancelled job.
    pub fn sample_pixel(
        &self,
        src: &PhotoSource,
        state: &ViewportState,
        css: (f64, f64),
        cancel: &CancelToken,
    ) -> Result<Option<PixelSample>, RenderError> {
        let before_src;
        let src = if state.before {
            before_src = src.for_before_view();
            &before_src
        } else {
            src
        };
        let Some((rgb, grade, at)) = self.point_reading(src, state, css, state.before, cancel)?
        else {
            return Ok(None);
        };
        let kind = if state.before {
            View::Before
        } else {
            View::Final
        };
        let v = grade.chain.apply_view_pixel_at(kind, rgb, at);
        let q = |c: f64| (c.clamp(0.0, 1.0) * 255.0).round() as u8;
        Ok(Some(PixelSample {
            r: q(v[0]),
            g: q(v[1]),
            b: q(v[2]),
        }))
    }

    /// The camera RGB under a point of the cell that [`Renderer::sample_chroma`] reads (and
    /// [`Renderer::sample_pixel`] outside the Before view): the raw group's output at the point, before
    /// C1. `None` outside the photo. For checks and diagnostics.
    ///
    /// # Errors
    ///
    /// [`RenderError`] for unusable data or a cancelled job.
    pub fn camera_rgb_at(
        &self,
        src: &PhotoSource,
        state: &ViewportState,
        css: (f64, f64),
        cancel: &CancelToken,
    ) -> Result<Option<Vec3>, RenderError> {
        Ok(self
            .point_reading(src, state, css, false, cancel)?
            .map(|(rgb, ..)| rgb))
    }

    /// The camera RGB (the raw group's output, before C1) over `rect` of the auto-cropped image at
    /// full resolution, as an export tile makes it: one call over the rectangle, nothing cached.
    /// With `lens` the photo's lens (L1 to L3, `docs/21`) is applied when it has one; without it,
    /// or without a lens, this is the raw group alone. For checks and diagnostics, like
    /// [`Renderer::camera_rgb_at`], of which this is the region form.
    ///
    /// # Errors
    ///
    /// [`RenderError`] for unusable data, a region outside the photo or a cancelled job.
    pub fn camera_region(
        &self,
        src: &PhotoSource,
        rect: Rect,
        lens: bool,
        cancel: &CancelToken,
    ) -> Result<RgbImage, RenderError> {
        let mut job = Job::for_export(self, src, cancel);
        let image = if lens {
            job.lens_region(rect, false)?
        } else {
            job.region(rect, false)?
        };
        job.finish(1, ComputeDevice::Cpu, OutputTarget::Viewport);
        Ok(image)
    }

    /// The chroma of the colour under a point of the cell at the input of the colour warp: the pixel
    /// [`Renderer::sample_pixel`] reads, through the photo's chain to C9
    /// (`StageTrace::c9_logc4`), projected with `ym_color::warp::chroma_of` (Pick colour on the
    /// Colour warp card, `docs/11`). Always the final picture's colour, also while the Before view is
    /// shown (the pins act on the final picture; Before leaves the warp out). `None` outside the
    /// photo (the letterbox).
    ///
    /// # Errors
    ///
    /// [`RenderError`] for unusable data or a cancelled job.
    pub fn sample_chroma(
        &self,
        src: &PhotoSource,
        state: &ViewportState,
        css: (f64, f64),
        cancel: &CancelToken,
    ) -> Result<Option<ChromaSample>, RenderError> {
        self.sample_chroma_at(src, None, ChromaTap::WarpInput, state, css, cancel)
    }

    /// [`Renderer::sample_chroma`] for the colour at a place in a node (`docs/01`, the `at` and
    /// `tap` arguments); `None` is Main.
    ///
    /// * [`ChromaTap::WarpInput`]: the input of the node's colour warp, after the node's trim and
    ///   grade, or the Input's output for `Input`. The node's own pins act on these colours, so
    ///   Pick colour on a corrector reads them.
    /// * [`ChromaTap::NodeInput`]: the picture the node reads, before its trim and its grade (the
    ///   Input's output for Main and the Input). A Colour range selects on the chroma of exactly
    ///   this (`docs/algorithms/06` section 4), in the same axes, so a centre picked here selects
    ///   the pixel that was clicked.
    ///
    /// See `signal_source` (`pipeline::thumbs`).
    ///
    /// # Errors
    ///
    /// [`RenderError`] for unusable data, a node the photo does not have, the Output, or a
    /// cancelled job.
    pub fn sample_chroma_at(
        &self,
        src: &PhotoSource,
        node: Option<NodeId>,
        tap: ChromaTap,
        state: &ViewportState,
        css: (f64, f64),
        cancel: &CancelToken,
    ) -> Result<Option<ChromaSample>, RenderError> {
        self.sample_chroma_square(src, node, tap, 0, state, css, cancel)
    }

    /// [`Renderer::sample_chroma_at`] over a square: the colour is the **mean of the LogC4 triples** of the `2 * radius_px + 1`
    /// pixels on a side about the point, in the picture the tap reads (output pixels at the viewport's scale), then reduced to
    /// the chroma and the tone (`docs/32` section 3.11). `radius_px` 0 reads one pixel. `None` when the point is outside the photo (a
    /// square that reaches past the edge of the photo or of its frame reads only its pixels that are on them).
    ///
    /// # Errors
    ///
    /// As [`Renderer::sample_chroma_at`].
    #[allow(clippy::too_many_arguments)]
    pub fn sample_chroma_square(
        &self,
        src: &PhotoSource,
        node: Option<NodeId>,
        tap: ChromaTap,
        radius_px: usize,
        state: &ViewportState,
        css: (f64, f64),
        cancel: &CancelToken,
    ) -> Result<Option<ChromaSample>, RenderError> {
        let tap = match tap {
            ChromaTap::WarpInput => Tap::WarpInput,
            ChromaTap::NodeInput => Tap::NodeInput,
        };
        let (src, stage) = signal_source(src, node, tap)?;
        let Some((pixels, grade)) = self.point_readings(
            &src,
            state,
            css,
            false,
            radius_px.min(MAX_PICK_RADIUS_PX),
            cancel,
        )?
        else {
            return Ok(None);
        };
        let mut sum = [0.0f64; 3];
        for (rgb, at) in &pixels {
            let v = stage.of(&grade.chain.trace_at(*rgb, *at)).0;
            for (s, x) in sum.iter_mut().zip(v) {
                *s += x;
            }
        }
        let n = pixels.len() as f64;
        let mean = [sum[0] / n, sum[1] / n, sum[2] / n];
        let [a, b] = uniform::chroma_of(mean);
        Ok(Some(ChromaSample {
            a,
            b,
            tone: uniform::tone_of(mean),
        }))
    }

    /// Where a click in the cell lands in the space `DevelopSettings::white_pick` uses: fractions
    /// of the photo as the camera oriented it, over the image area before the lens crop. `None`
    /// outside the photo.
    ///
    /// # Errors
    ///
    /// [`RenderError`] for unusable data.
    pub fn pick_point_at(
        &self,
        src: &PhotoSource,
        state: &ViewportState,
        css: (f64, f64),
        cancel: &CancelToken,
    ) -> Result<Option<[f64; 2]>, RenderError> {
        let mut job = Job::new(self, src, cancel)?;
        let plan = job.plan()?;
        let image = job.final_size()?;
        let Some((fx, fy)) = state.final_point_at(image, css) else {
            return Ok(None);
        };
        let geom = job.geometry()?;
        let Some(o) = geom.final_to_oriented((plan.out_w, plan.out_h), fx, fy) else {
            return Ok(None);
        };
        // Oriented fractions of the lens-cropped image -> sensor pixel of the corrected image.
        let s = oriented_to_sensor(geom.exif_orientation, o);
        let (bx, by) = (s[0] * plan.out_w as f64, s[1] * plan.out_h as f64);
        let (ax, ay) = match &plan.lens {
            Some(lens) => lens.output_point(1, bx, by),
            None => (bx, by),
        };
        let area = [
            (ax / plan.width as f64).clamp(0.0, 1.0),
            (ay / plan.height as f64).clamp(0.0, 1.0),
        ];
        Ok(Some(sensor_to_oriented(geom.exif_orientation, area)))
    }

    /// Maps points between the photo frame and the cell (`viewport_map_points`, `docs/23` sections 3.6 and 9):
    /// the handles and outlines the page draws over the photo, and the place a drag lands on.
    ///
    /// * [`MapFrom::Photo`]: each point `[x, y]` is in the photo frame (the photo as the camera oriented it,
    ///   after the camera's own lens corrections, before the lens character's bend, the crop, the
    ///   straightening and the turn); the answer is where it is drawn, in CSS pixels from the cell's corner,
    ///   through the user's turn, the lens's bend and its zoom, the straightening, the crop and the view's zoom
    ///   and pan. It may lie outside the cell, and is `None` only for a point that is not a number.
    /// * [`MapFrom::Cell`]: each point is a CSS point of the cell; the answer is its place in the photo frame
    ///   (the same chain the other way), `None` on the paper (outside the picture, or in the empty corner a
    ///   straightening leaves).
    ///
    /// The place is the one the colour pass gives a pixel (`SamplerGrid::photo_at`): a Radial's centre is
    /// drawn where this answers for it.
    ///
    /// # Errors
    ///
    /// [`RenderError`] for unusable data, a lens that cannot be prepared or a cancelled job.
    pub fn map_points(
        &self,
        src: &PhotoSource,
        state: &ViewportState,
        from: MapFrom,
        points: &[[f64; 2]],
        cancel: &CancelToken,
    ) -> Result<Vec<Option<[f64; 2]>>, RenderError> {
        let mut job = Job::new(self, src, cancel)?;
        let plan = job.plan()?;
        let buffer = (plan.out_w, plan.out_h);
        let image = job.final_size()?;
        let geom = job.geometry()?;
        Ok(points
            .iter()
            .map(|&[x, y]| match from {
                MapFrom::Photo => {
                    let at = geom.oriented_to_final(buffer, [x, y])?;
                    state.css_point_at(image, at).map(|(cx, cy)| [cx, cy])
                }
                MapFrom::Cell => {
                    if !(x.is_finite() && y.is_finite()) {
                        return None;
                    }
                    let at = state.final_point_at(image, (x, y))?;
                    geom.final_to_oriented(buffer, at.0, at.1)
                }
            })
            .collect())
    }

    /// The angles that make the lines drawn on a photo upright and level (`docs/40` section 4.1), for the
    /// user's turn `orientation` and the card's Aspect. Reads the photo's lens settings, for the bend, and
    /// never its crop or its correction.
    ///
    /// # Errors
    ///
    /// [`RenderError`] for unusable data, a lens that cannot be prepared or a cancelled job. What the lines
    /// cannot say is the inner [`LineError`].
    pub fn solve_perspective(
        &self,
        src: &PhotoSource,
        lines: &[GuideLine],
        orientation: Orientation,
        aspect: f64,
        cancel: &CancelToken,
    ) -> Result<Result<SolvedAngles, LineError>, RenderError> {
        let mut settings = src.settings.clone();
        settings.input_mut().orientation = orientation;
        settings.input_mut().crop = None;
        let src = src.with_settings(settings);
        let mut job = Job::new(self, &src, cancel)?;
        let plan = job.plan()?;
        let focal = focal_diagonals(&src.raw.meta, src.sensor.as_ref());
        let geometry = job.geometry()?;
        Ok(geometry.solve_lines((plan.out_w, plan.out_h), lines, focal, aspect))
    }

    /// The magnifier's picture (`docs/40` section 4.1): `side x side` pixels at 100 % of the final picture
    /// around the photo point `at` (fractions of the oriented photo, as a line's points), as the open Crop
    /// panel shows the photo: the whole crop canvas with the angle and the correction. Only the part of the
    /// photo under the patch is computed. The point is in the middle; what lies beyond the canvas is paper.
    ///
    /// # Errors
    ///
    /// [`RenderError`] for unusable data, a point that is not a number or a cancelled job.
    pub fn perspective_patch(
        &self,
        src: &PhotoSource,
        at: [f64; 2],
        side: usize,
        cancel: &CancelToken,
    ) -> Result<RenderedFrame, RenderError> {
        let mut settings = src.settings.clone();
        if let Some(crop) = &mut settings.input_mut().crop {
            crop.rect = NormRect::FULL;
        }
        let src = src.with_settings(settings);
        let mut job = Job::new(self, &src, cancel)?;
        let plan = job.plan()?;
        let bad = || RenderError::Image("There is no such point on the photo.".to_owned());
        if !(at[0].is_finite() && at[1].is_finite()) {
            return Err(bad());
        }
        let (x, y) = job
            .geometry()?
            .oriented_to_final((plan.out_w, plan.out_h), at.map(|v| v.clamp(0.0, 1.0)))
            .ok_or_else(bad)?;
        let side = side.clamp(1, MAX_PATCH_SIDE_PX);
        let half = side as f64 * 0.5;
        let spec = ViewSpec {
            out_w: side,
            out_h: side,
            view_to_final: Affine::scale_translate(
                1.0,
                1.0,
                (x - half).round(),
                (y - half).round(),
            ),
            k: scale_for_zoom(1.0),
            target: OutputTarget::Viewport,
            before: false,
            coarse_only: false,
            cache: false,
            background: self.options().background,
            gpu_priority: Priority::Viewport,
            dither_origin: (0, 0),
            output: FrameOutput::Host,
        };
        render_view(job, &spec)
    }

    /// Renders the photo at full resolution (`docs/01` "Export: full resolution"), tile by tile: the
    /// raw group runs on one tile of the lens-cropped image at a time, is sampled through the
    /// geometry and goes through the colour chain, so only one tile of intermediates is alive.
    ///
    /// The reservation in the memory ledger is the output image plus the working set of one tile;
    /// a photo that does not fit the budget is refused with [`RenderError::Memory`].
    ///
    /// Called directly this runs flat out on the calling thread; [`Renderer::spawn_full`] runs the
    /// same render on the export worker, which gives way to viewport frames between tiles.
    ///
    /// # Errors
    ///
    /// [`RenderError::Memory`], [`RenderError::Cancelled`] and the errors of the stages.
    pub fn render_full(
        &self,
        src: &PhotoSource,
        request: &FullRequest,
        cancel: &CancelToken,
    ) -> Result<FullImage, RenderError> {
        self.render_full_with(src, request, cancel, false, None)
    }

    /// [`Renderer::render_full`], optionally waiting for the foreground (viewport frames, tile
    /// passes, thumbnails) to be idle before it starts and before every tile, and reporting the
    /// fraction of tiles done (0 to 1) after each one.
    ///
    /// The colour stage of a DNG's renders runs on the device when [`GpuStages::EXPORT_TAIL`] is on
    /// (the frame itself stays on the host: the DNG's white point is found in it). A device error
    /// there makes the whole render again with no device at all, with a note, as for every export;
    /// a strict policy fails the render instead.
    pub(crate) fn render_full_with(
        &self,
        src: &PhotoSource,
        request: &FullRequest,
        cancel: &CancelToken,
        yield_to_foreground: bool,
        progress: Option<&(dyn Fn(f32) + Sync)>,
    ) -> Result<FullImage, RenderError> {
        // Monotone across the two attempts.
        let best = AtomicU32::new(0);
        let mono = |f: f32| {
            if f > f32::from_bits(best.load(Ordering::Relaxed)) {
                best.store(f.to_bits(), Ordering::Relaxed);
                if let Some(p) = progress {
                    p(f);
                }
            }
        };
        match self.render_full_on(
            src,
            request,
            cancel,
            yield_to_foreground,
            Some(&mono),
            false,
        )? {
            Attempt::Done(image) => Ok(*image),
            Attempt::DeviceFailed(reason) => {
                let attempt = self.render_full_on(
                    src,
                    request,
                    cancel,
                    yield_to_foreground,
                    Some(&mono),
                    true,
                )?;
                let Attempt::Done(mut image) = attempt else {
                    return Err(RenderError::Gpu(reason));
                };
                image.report.notes.insert(
                    0,
                    format!(
                        "The graphics card could not render this photo, so the CPU did: {reason}."
                    ),
                );
                image.fell_back_to_cpu = true;
                Ok(*image)
            }
        }
    }

    /// One attempt of [`Renderer::render_full_with`]. With `cpu_reference` the attempt runs with no
    /// device at all (the options of the renderer without its device and stages).
    fn render_full_on(
        &self,
        src: &PhotoSource,
        request: &FullRequest,
        cancel: &CancelToken,
        yield_to_foreground: bool,
        progress: Option<&(dyn Fn(f32) + Sync)>,
        cpu_reference: bool,
    ) -> Result<Attempt, RenderError> {
        let gate = || -> Result<(), RenderError> {
            if yield_to_foreground {
                self.scheduler()
                    .wait_for_foreground(cancel)
                    .map_err(|_| RenderError::Cancelled)?;
            }
            Ok(())
        };
        gate()?;
        let mut job = Job::for_export(self, src, cancel);
        if cpu_reference {
            job = job.with_options(self.cpu_reference_options());
        }
        if request.target.is_dng() {
            // A DNG carries no sharpening (docs/09): its pixels and its preview are made without R8.
            job = job.without_capture_sharpening();
        }
        let plan = job.plan()?;
        // Which geometry the target asks for (see [`FullTarget`]).
        let baked = job.geometry()?.at_full_resolution();
        let (geom, window) = match request.target {
            FullTarget::DisplayLinear(_) => (baked, None),
            FullTarget::DngLinearAwg4 if baked.is_unrotated() && baked.correction.is_none() => {
                let (x, y, width, height) = baked
                    .upright(plan.out_w, plan.out_h, true)
                    .crop_window(plan.out_w, plan.out_h);
                let whole = (x, y, width, height) == (0, 0, plan.out_w, plan.out_h);
                (
                    baked.upright(plan.out_w, plan.out_h, false),
                    (!whole).then_some(PixelWindow {
                        x,
                        y,
                        width,
                        height,
                    }),
                )
            }
            FullTarget::DngLinearAwg4 | FullTarget::DngPreview => {
                (baked.upright(plan.out_w, plan.out_h, true), None)
            }
        };
        let (fw, fh) = geom.output_size(plan.out_w, plan.out_h);
        // The options of this render are the ones of the moment it began (a device attached while
        // an export runs cannot move half of it onto another device).
        let tile = job.options().full_tile_px.max(64);
        // The raw stages' halo, and the lens's (`docs/21` section 3: the raw region of a tile is grown by
        // it; 0 without a lens), and the lens's bend: a tile's source rectangle is the box of its bent
        // edge, a fraction of the tile larger (the shrink at the sides is at most 1.25: a quarter).
        let bend = if baked.warp.is_some() {
            tile / 4 + 8
        } else {
            0
        };
        // The Film nodes of the chain read the photo wider than the pixels they make (`film_pass`).
        let grade_for_film = job.grade(
            match request.target {
                FullTarget::DisplayLinear(t) => t,
                FullTarget::DngLinearAwg4 | FullTarget::DngPreview => OutputTarget::Srgb,
            },
            false,
        )?;
        let film_extent = {
            let (fw, fh) = geom.output_size(plan.out_w, plan.out_h);
            Area::whole(fw, fh)
        };
        let film_render = FilmRender::build(
            &mut job,
            &grade_for_film.chain,
            film_extent,
            film_extent,
            match request.target {
                FullTarget::DisplayLinear(t) => t,
                FullTarget::DngLinearAwg4 | FullTarget::DngPreview => OutputTarget::Srgb,
            },
        )?;
        let film_halo = film_render.as_ref().map_or(0, FilmRender::total_halo);
        let halo_allowance = 160usize + job.lens_halo()? + bend + film_halo;
        let per_px = 12u64 * 12; // twelve f32 planes of working set per tile pixel, a generous bound
        let tiles_grid = geom.grid((plan.out_w, plan.out_h), (fw, fh)).sampler_grid();
        let working = tile_working_px(&tiles_grid, (fw, fh), tile, halo_allowance) * per_px;
        let frame_extra = job.frame()?.extra_bytes() as u64;
        let sigma_map = if plan.reduced {
            0
        } else {
            (plan.width * plan.height * 4) as u64
        };
        let output = (fw * fh * 12) as u64;
        let mut reservation = self
            .ledger()
            .reserve_reclaiming(output + working + frame_extra + sigma_map, Some(src.id))
            .map_err(|_| RenderError::Memory)?;
        // The DNG's pixels and preview are made for sRGB, the display its fitted profile emulates: a
        // chain whose display rendering is not ours (a look with its own) inverts it from sRGB for the
        // pixels.
        let target_out = match request.target {
            FullTarget::DisplayLinear(t) => t,
            FullTarget::DngLinearAwg4 | FullTarget::DngPreview => OutputTarget::Srgb,
        };
        let grade = job.grade(target_out, false)?;
        let grid = geom.grid((plan.out_w, plan.out_h), (fw, fh));
        // The raster masks of the nodes are made over each tile grown by their receptive field (`docs/algorithms/06`
        // section 5.2) and cut: a tile is sampled, guided and coloured over `grown` and its pixels are the window.
        let frame_area = Area::whole(fw, fh);
        // The scheduler's schedule of the chain (`ym_color::schedule`): the masks' planes and the Film nodes.
        let schedule = grade
            .chain
            .schedule_in(&grid.sampler_grid().photo_frame(), &|id| {
                film_render.as_ref().and_then(|f| f.reach_of(id))
            });
        // The colour stage of a DNG's renders runs on the device when the export tail is on; the
        // frame stays on the host. A device error there, or in the raw chain, makes the whole render
        // again on the CPU: one file is wholly device or wholly CPU, never a mix of tiles.
        let mut device_colour = if request.target.is_dng() {
            export_tail::dng_colour_gpu(&mut job)?
        } else {
            None
        };
        // Tiles equal the whole frame, so a tile may be any size: one whose grown window would pass the design
        // binding is made smaller (`docs/17-gpu.md` section 4). The Film nodes read their halos beyond the masks'.
        let tile = fit_tile(&schedule, (fw, fh), tile);
        // A tile of a Film node is read that much wider on every side, so a small tile spends most of its work on
        // the halo: the CPU's tiles are larger (tiles equal the whole frame, so the size is free). The device's are
        // held to the design binding above, which a larger tile would pass.
        let tile = if film_render.is_some() && tile >= FILM_TILE_FROM_PX && device_colour.is_none()
        {
            tile.max(FILM_TILE_PX)
        } else {
            tile
        };
        let mut rgb = vec![0.0f32; fw * fh * 3];
        let threads = job.options().threads;
        let strict = job.options().gpu_strict;
        let tiles_total = (fw.div_ceil(tile) * fh.div_ceil(tile)).max(1);
        let colour_on_device = device_colour.is_some();
        // The Film nodes as the device runs them (the same steps as the CPU's `film_render`).
        let film_stack = film_render
            .as_ref()
            .map(|f| f.device_stack().map(Arc::new))
            .transpose()?;
        let spec = JobSpec::new(Priority::Export).owned_by(u64::from(src.id.0));
        let mut best_fraction = 0.0f32;
        'render: loop {
            let mut tiles_done = 0usize;
            let mut oy = 0;
            while oy < fh {
                let th = tile.min(fh - oy);
                let mut ox = 0;
                while ox < fw {
                    job.check()?;
                    gate()?;
                    let tw = tile.min(fw - ox);
                    let tile_area = Area {
                        x: ox as i64,
                        y: oy as i64,
                        w: tw,
                        h: th,
                    };
                    // The tile, grown to hold the face regions it meets (`FilmRender::widen`).
                    let asked = film_render
                        .as_ref()
                        .map_or(tile_area, |f| f.widen(tile_area));
                    let grown = schedule.infer(asked, &frame_area).source;
                    let (gx, gy) = (grown.x as usize, grown.y as usize);
                    if grid.source_bounds(ox, oy, tw, th, 3).is_some()
                        && let Some((x0, y0, x1, y1)) =
                            grid.source_bounds(gx, gy, grown.w, grown.h, 3)
                    {
                        let rect = Rect::new(x0, y0, x1 - x0, y1 - y0);
                        // With the colour stage on the device the raw chain's tile may stay there
                        // (`Job::region_resident`); with the CPU colouring it the host's is wanted.
                        let region = if device_colour.is_some() {
                            job.lens_region_resident(rect)
                        } else {
                            job.lens_region(rect, false).map(TileImage::Host)
                        };
                        let region = match region {
                            Ok(region) => region,
                            Err(RenderError::Gpu(_)) if job.take_gpu_restart() => {
                                rgb.fill(0.0);
                                // The raw chain's route is gone for this photo; its colour stage
                                // follows it to the CPU.
                                device_colour = None;
                                continue 'render;
                            }
                            Err(e) => return Err(e),
                        };
                        let out = if let Some(gpu) = &device_colour {
                            let route = TailRoute::new(gpu, spec, cancel.clone());
                            let (grid_s, stop) =
                                (grid.sampler_grid(), export_tail::host_stop(request.target));
                            let colour = match region {
                                TileImage::Device(image) => colour_device_tile_to_host(
                                    &route,
                                    image,
                                    (x0, y0),
                                    grid_s,
                                    (fw, fh),
                                    (ox, oy),
                                    tw,
                                    th,
                                    Arc::clone(&grade.chain),
                                    film_stack.clone(),
                                    stop,
                                ),
                                TileImage::Host(image) => colour_tile_to_host(
                                    &route,
                                    export_tail::shared(image),
                                    (x0, y0),
                                    grid_s,
                                    (fw, fh),
                                    (ox, oy),
                                    tw,
                                    th,
                                    Arc::clone(&grade.chain),
                                    film_stack.clone(),
                                    stop,
                                ),
                            };
                            match colour {
                                Ok(out) => out,
                                Err(GpuError::Cancelled) => return Err(RenderError::Cancelled),
                                Err(e) => {
                                    let reason = e.to_string();
                                    tracing::warn!(error = %reason, "the device failed on a tile; the CPU takes over");
                                    self.note_export_tail_error(&e);
                                    if strict {
                                        return Err(RenderError::Gpu(reason));
                                    }
                                    return Ok(Attempt::DeviceFailed(reason));
                                }
                            }
                        } else {
                            // Only the colour stage on the device asks for a tile that stays there.
                            let TileImage::Host(region) = region else {
                                return Err(RenderError::Image(
                                    "A tile was left on the graphics card for the CPU's colour stage."
                                        .to_owned(),
                                ));
                            };
                            let sampled_grown = sample_to_camera(
                                &region,
                                (x0, y0),
                                &grid,
                                (gx, gy),
                                grown.w,
                                grown.h,
                            );
                            let sampler_grid = grid.sampler_grid();
                            // The raster planes of the tile, from the picture over the grown area; with a Film
                            // node, over the wider area its first node reads, and its nodes' pictures.
                            let rasters = match &film_render {
                                Some(film) => {
                                    let wide = film.read_area(tile_area);
                                    let planes = cpu_rasters(
                                        &grade.chain,
                                        &sampled_grown,
                                        Some(&sampler_grid),
                                        (gx, gy),
                                        (frame_area, grown, wide),
                                    )
                                    .map(|p| (p, wide));
                                    let cover = Cover {
                                        sampled: &sampled_grown,
                                        area: grown,
                                        grid: Some(&sampler_grid),
                                        grid_off: (gx, gy),
                                    };
                                    let films = film.planes(
                                        &mut job,
                                        tile_area,
                                        &cover,
                                        planes.as_ref().map(|(p, a)| (p, *a)),
                                    )?;
                                    Some(Planes::Film(OwnedPlanes {
                                        rasters: planes,
                                        films,
                                        origin: (ox as i64, oy as i64),
                                    }))
                                }
                                None => cpu_rasters(
                                    &grade.chain,
                                    &sampled_grown,
                                    Some(&sampler_grid),
                                    (gx, gy),
                                    (frame_area, grown, tile_area),
                                )
                                .map(Planes::Raster),
                            };
                            // The tile's own pixels of the sampled picture.
                            let sampled = if grown == tile_area {
                                sampled_grown
                            } else {
                                crop_sampled(&sampled_grown, ox - gx, oy - gy, tw, th)
                            };
                            // The mask shapes of the nodes are placed in the photo frame: this tile's
                            // pixels are the grid's from (ox, oy).
                            let positions =
                                photo_positions_of(&grade.chain, Some(&sampler_grid), (ox, oy));
                            let frame = with_rasters(
                                with_photo(
                                    Frame::planar(tw, th, &sampled.img.data)
                                        .map_err(|e| RenderError::Color(e.to_string()))?,
                                    &positions,
                                ),
                                &rasters,
                            );
                            let mut out = vec![0.0f32; 3 * tw * th];
                            match request.target {
                                FullTarget::DisplayLinear(_) | FullTarget::DngPreview => grade
                                    .chain
                                    .render_display_linear_f32(
                                        &frame,
                                        Layout::Interleaved,
                                        &mut out,
                                        threads,
                                    )
                                    .map_err(|e| RenderError::Color(e.to_string()))?,
                                FullTarget::DngLinearAwg4 => grade
                                    .chain
                                    .render_dng_linear_awg4_f32(
                                        &frame,
                                        Layout::Interleaved,
                                        &mut out,
                                        threads,
                                    )
                                    .map_err(|e| RenderError::Color(e.to_string()))?,
                            }
                            if let Some(outside) = &sampled.outside {
                                for (i, &o) in outside.iter().enumerate() {
                                    if o != 0 {
                                        out[3 * i..3 * i + 3].fill(0.0);
                                    }
                                }
                            }
                            out
                        };
                        for y in 0..th {
                            let d = ((oy + y) * fw + ox) * 3;
                            rgb[d..d + 3 * tw].copy_from_slice(&out[y * tw * 3..(y + 1) * tw * 3]);
                        }
                    }
                    tiles_done += 1;
                    if let Some(report) = progress {
                        // Monotone also across a restart on the CPU.
                        let fraction = tiles_done as f32 / tiles_total as f32;
                        if fraction > best_fraction {
                            best_fraction = fraction;
                            report(fraction);
                        }
                    }
                    ox += tw;
                }
                oy += th;
            }
            break;
        }
        let device = if colour_on_device && device_colour.is_some() {
            ComputeDevice::Gpu
        } else {
            ComputeDevice::Cpu
        };
        let fell_back_to_cpu = job.gpu_restarted();
        let report = job.finish(1, device, target_out);
        // The working set goes with the render; the picture stays counted while the caller holds it.
        let held = crate::scheduler::Held::new(reservation.split_off(output));
        Ok(Attempt::Done(Box::new(FullImage {
            width: fw,
            height: fh,
            rgb,
            target: request.target,
            window,
            report,
            fell_back_to_cpu,
            held,
        })))
    }
}

/// How one attempt of a full-resolution render ended.
enum Attempt {
    /// The picture.
    Done(Box<FullImage>),
    /// The device failed in a stage the attempt had put on it (and the policy is not strict): the
    /// render is made again with no device, and says why.
    DeviceFailed(String),
}

/// `ColorChain` is referenced in doc links above.
#[allow(dead_code)]
fn _link(_: &ColorChain) {}

#[cfg(test)]
mod sharpening_tests {
    use super::*;

    fn to_final(step: f64, tx: f64, ty: f64) -> Affine {
        Affine::scale_translate(step, step, tx, ty)
    }

    fn of(amount: f64, step: f64, image: (usize, usize), before: bool) -> Option<ViewSharpening> {
        ViewSharpening::of_view(amount, &to_final(step, 0.0, 0.0), image, before).expect("a plan")
    }

    #[test]
    fn the_scale_is_the_long_edge_shown_over_the_long_edge_rendered() {
        // 6000 x 4000 shown 3 final pixels to a device pixel: 2000 px on the long edge.
        let sh = of(100.0, 3.0, (6000, 4000), false).expect("a stage");
        assert_eq!(sh.scale, scale_for_edges(2000, 6000));
        // The same for a portrait photo (the long side is the vertical one).
        let sh = of(100.0, 3.0, (4000, 6000), false).expect("a stage");
        assert_eq!(sh.scale, scale_for_edges(2000, 6000));
        // 100 % and every magnification sharpen the picture an export holds: s = 1.
        for step in [1.0, 0.999, 0.5, 0.125] {
            let sh = of(100.0, step, (6000, 4000), false).expect("a stage");
            assert_eq!(sh.scale, 1.0, "step {step}");
        }
        // At s = 1 the border is the stage's own receptive field, never more than its bound.
        let sh = of(100.0, 1.0, (6000, 4000), false).expect("a stage");
        let plan = OutputSharpen::screen().plan(1.0).expect("plan");
        assert_eq!(sh.halo, plan.halo_px());
        assert!(sh.halo <= OutputSharpen::screen().max_halo_px());
        // A smaller picture needs a smaller border.
        let small = of(100.0, 6.0, (6000, 4000), false).expect("a stage");
        assert!(small.halo < sh.halo, "{} against {}", small.halo, sh.halo);
    }

    #[test]
    fn no_amount_the_before_view_and_a_collapsed_stage_make_no_stage() {
        assert!(of(0.0, 1.0, (600, 400), false).is_none());
        // Below a tenth of a percent the stage has no amount (spec 04: A < 0.001).
        assert!(of(0.05, 1.0, (600, 400), false).is_none());
        assert!(of(f64::NAN, 1.0, (600, 400), false).is_none());
        assert!(of(-3.0, 1.0, (600, 400), false).is_none());
        assert!(of(100.0, 1.0, (600, 400), true).is_none());
        assert!(of(100.0, 1.0, (0, 0), false).is_none());
        // A step that is not a number falls back to the full size, not to a panic.
        assert_eq!(
            of(100.0, f64::NAN, (600, 400), false)
                .expect("a stage")
                .scale,
            1.0
        );
        // The smallest thumbnails still plan: a 1 px long edge of a 6000 px photo.
        assert!(of(200.0, 6000.0, (6000, 4000), false).is_some());
    }

    #[test]
    fn a_view_at_100_percent_or_below_is_grown_by_the_halo_on_every_side() {
        let image = (6000, 4000);
        let map = to_final(2.0, 300.0, 200.0);
        let sh = ViewSharpening::of_view(100.0, &map, image, false)
            .expect("plan")
            .expect("a stage");
        let g = sh.frame_geometry(&map, (200, 100), image).expect("a frame");
        let halo = sh.halo;
        assert_eq!((g.width, g.height), (200 + 2 * halo, 100 + 2 * halo));
        assert!(g.origin.is_none());
        // The frame's pixel (halo, halo) is the view's pixel (0, 0): the same place in the picture.
        let h = halo as f64;
        assert_eq!(g.view_to_final.apply(h, h), map.apply(0.0, 0.0));
        assert_eq!(
            g.view_to_final.apply(h + 200.0, h + 100.0),
            map.apply(200.0, 100.0)
        );
        // Exactly 100 % is this road too.
        let map = to_final(1.0, 10.0, 20.0);
        let sh = ViewSharpening::of_view(100.0, &map, image, false)
            .expect("plan")
            .expect("a stage");
        let g = sh.frame_geometry(&map, (64, 48), image).expect("a frame");
        assert!(g.origin.is_none());
        assert_eq!((g.width, g.height), (64 + 2 * sh.halo, 48 + 2 * sh.halo));
    }

    #[test]
    fn a_magnified_view_reads_the_100_percent_picture_it_covers_with_a_margin() {
        let image = (800, 600);
        // 200 %: a 200 x 100 view covers 100 x 50 pixels of the picture from (300, 200).
        let map = to_final(0.5, 300.0, 200.0);
        let sh = ViewSharpening::of_view(100.0, &map, image, false)
            .expect("plan")
            .expect("a stage");
        let g = sh.frame_geometry(&map, (200, 100), image).expect("a frame");
        let (x0, y0) = g.origin.expect("the 100 % picture");
        let margin = 2 + sh.halo;
        // The frame is the picture's own pixels from its origin.
        assert_eq!(
            g.view_to_final,
            Affine::scale_translate(1.0, 1.0, x0 as f64, y0 as f64)
        );
        assert!(x0 + margin <= 300 && y0 + margin <= 200, "({x0}, {y0})");
        assert!(x0 + g.width >= 400 + margin && y0 + g.height >= 250 + margin);
        // Inside the picture.
        assert!(x0 + g.width <= image.0 && y0 + g.height <= image.1);
        // Over the edge: clipped to the picture, where the stage mirrors as it does in an export.
        let map = to_final(0.5, -50.0, -25.0);
        let g = sh.frame_geometry(&map, (200, 100), image).expect("a frame");
        assert_eq!(g.origin, Some((0, 0)));
        assert_eq!((g.width, g.height), (50 + margin, 25 + margin));
        let map = to_final(0.5, 700.0, 560.0);
        let g = sh.frame_geometry(&map, (200, 100), image).expect("a frame");
        let (x0, y0) = g.origin.expect("origin");
        assert_eq!((x0 + g.width, y0 + g.height), image);
        // Nothing of the photo in view: no frame at all.
        assert!(
            sh.frame_geometry(&to_final(0.5, 5000.0, 5000.0), (200, 100), image)
                .is_none()
        );
        assert!(
            sh.frame_geometry(&to_final(0.5, -5000.0, 0.0), (200, 100), image)
                .is_none()
        );
    }

    /// A display-linear picture of `w x h` with edges and texture everywhere, and a border of paper
    /// (the mask) `border` pixels wide on the left and right and `border` rows on the top and bottom.
    fn picture_with_paper(w: usize, h: usize, border: usize) -> (Vec<f32>, Vec<u8>) {
        let mut rgb = vec![0.0f32; 3 * w * h];
        let mut mask = vec![0u8; w * h];
        let mut state = 0x2545_f491_4f6c_dd1du64;
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if x < border || y < border || x >= w - border || y >= h - border {
                    mask[i] = 1;
                    continue;
                }
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let noise = ((state >> 40) as f32) / 16_777_216.0;
                let edge = if (x / 23 + y / 17) % 2 == 0 { 0.8 } else { 0.1 };
                for c in 0..3 {
                    rgb[3 * i + c] = edge * (0.6 + 0.2 * c as f32) + 0.05 * noise;
                }
            }
        }
        (rgb, mask)
    }

    fn sharpening_at(step: f64, image: (usize, usize)) -> ViewSharpening {
        ViewSharpening::of_view(100.0, &to_final(step, 0.0, 0.0), image, false)
            .expect("plan")
            .expect("a stage")
    }

    #[test]
    fn the_cpu_stage_in_strips_is_the_stage_on_the_whole_frame_bit_for_bit() {
        // Frames shorter than a strip, as tall as one, a little taller, and three strips; two
        // receptive fields (full size and shrunk); with paper round the photo, so that the box is
        // not the frame.
        for (w, h) in [
            (64usize, 5usize),
            (90, 255),
            (90, 256),
            (90, 300),
            (130, 700),
        ] {
            for (step, border) in [(1.0, 0usize), (3.0, 2)] {
                let (rgb, mask) = picture_with_paper(w, h, border);
                let outside = (border > 0).then_some(mask.as_slice());
                let host = HostDisplay {
                    width: w,
                    height: h,
                    rgb: &rgb,
                    outside,
                };
                let sh = sharpening_at(step, (6000, 4000));
                let strips = sharpen_photo(&|| Ok(()), &host, &sh)
                    .expect("strips")
                    .expect("a photo");
                // The same stage over the box in one call.
                let (x0, y0, x1, y1) = inside_bounds(outside, w, h).expect("a box");
                let (bw, bh) = (x1 - x0, y1 - y0);
                let mut whole = Vec::with_capacity(3 * bw * bh);
                for y in y0..y1 {
                    whole.extend_from_slice(&rgb[(y * w + x0) * 3..(y * w + x1) * 3]);
                }
                sh.stage
                    .apply_interleaved_in_place(bw, bh, &mut whole, sh.scale)
                    .expect("whole");
                assert_eq!((strips.x0, strips.y0, strips.w, strips.h), (x0, y0, bw, bh));
                assert!(
                    strips.rgb == whole,
                    "{w} x {h} at step {step}: strips differ from the whole frame"
                );
            }
        }
    }

    #[test]
    fn the_cpu_stage_looks_at_the_cancel_check_before_every_strip() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (w, h) = (80usize, 700usize);
        let (rgb, _) = picture_with_paper(w, h, 0);
        let host = HostDisplay {
            width: w,
            height: h,
            rgb: &rgb,
            outside: None,
        };
        let sh = sharpening_at(1.0, (6000, 4000));
        let strips = 700usize.div_ceil(CPU_SHARPEN_STRIP_ROWS);
        let calls = AtomicUsize::new(0);
        // Never cancelled: one look per strip (700 rows in strips of 256: three) and one at the end.
        let _ = sharpen_photo(
            &|| {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
            &host,
            &sh,
        )
        .expect("strips");
        assert_eq!(calls.load(Ordering::SeqCst), strips + 1);
        // Cancelled before the stage starts: no strip is computed, the stage says so.
        let computed = AtomicUsize::new(0);
        let result = sharpen_photo(
            &|| {
                computed.fetch_add(1, Ordering::SeqCst);
                Err(RenderError::Cancelled)
            },
            &host,
            &sh,
        );
        assert!(matches!(result, Err(RenderError::Cancelled)));
        assert!(computed.load(Ordering::SeqCst) <= strips);
        // Cancelled after the first strip has looked: the stage stops with the cancel.
        calls.store(0, Ordering::SeqCst);
        let result = sharpen_photo(
            &|| {
                if calls.fetch_add(1, Ordering::SeqCst) >= 1 {
                    Err(RenderError::Cancelled)
                } else {
                    Ok(())
                }
            },
            &host,
            &sh,
        );
        assert!(matches!(result, Err(RenderError::Cancelled)));
    }

    #[test]
    fn a_band_gets_the_box_of_the_whole_view_cut_to_its_rows() {
        // The view's frame has the box columns 10 to 70 and rows 5 to 95; the halo is 4 rows, so a
        // band of 20 view rows at row `r` has the frame rows `r ..< r + 28` of the view's frame.
        let whole = Some((10, 5, 70, 95));
        // The first band: the box starts inside its frame, at row 5.
        assert_eq!(band_window(whole, 0, 20, 4), Some((10, 5, 70, 28)));
        // One in the middle: the frame is inside the box.
        assert_eq!(band_window(whole, 40, 20, 4), Some((10, 0, 70, 28)));
        // The last: the box ends inside its frame, at row 95 of the view's frame.
        assert_eq!(band_window(whole, 80, 20, 4), Some((10, 0, 70, 15)));
        // A frame the box does not touch has no window (and nothing underflows).
        assert_eq!(band_window(Some((0, 50, 8, 60)), 0, 10, 2), None);
        assert_eq!(band_window(Some((0, 5, 8, 10)), 80, 10, 2), None);
        assert_eq!(band_window(None, 0, 10, 2), None);
        // The window the pass is given: its own box, or the one handed down.
        let own = Some((1, 2, 3, 4));
        assert_eq!(StageWindow::Own.or(own), own);
        assert_eq!(StageWindow::Of(None).or(own), None);
        assert_eq!(StageWindow::Of(whole).or(own), whole);
    }

    #[test]
    fn the_bounding_box_of_the_photo_ignores_the_paper() {
        // No mask: the whole frame.
        assert_eq!(inside_bounds(None, 5, 4), Some((0, 0, 5, 4)));
        assert_eq!(inside_bounds(None, 0, 4), None);
        // Paper (1) all round a 2 x 2 photo.
        #[rustfmt::skip]
        let mask = [
            1, 1, 1, 1, 1,
            1, 0, 0, 1, 1,
            1, 0, 0, 1, 1,
            1, 1, 1, 1, 1,
        ];
        assert_eq!(inside_bounds(Some(&mask), 5, 4), Some((1, 1, 3, 3)));
        // A tilted photo: the box holds its corners (the empty corners of the box are in it).
        #[rustfmt::skip]
        let tilted = [
            1, 1, 0, 1,
            1, 0, 0, 0,
            0, 0, 0, 1,
            1, 0, 1, 1,
        ];
        assert_eq!(inside_bounds(Some(&tilted), 4, 4), Some((0, 0, 4, 4)));
        // Nothing of the photo in view.
        assert_eq!(inside_bounds(Some(&[1; 12]), 4, 3), None);
    }
}

/// The sampler as it was before it moved into `ym-gpu` (`ym_gpu::cpu::sampler`), kept verbatim as
/// the reference of the bit-equality test below.
#[cfg(test)]
mod reference_sampler {
    use rayon::prelude::*;
    use ym_gpu::cpu::RgbImage;
    use ym_gpu::cpu::resample::sample_catmull_rom;
    use ym_gpu::cpu::sampler::Sampled;

    use crate::pipeline::geometry::Grid;

    /// The sampling kernel the grid asks for.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Kernel {
        /// Read the pixel the grid points at.
        Copy,
        /// Catmull-Rom bicubic.
        Bicubic,
        /// Bilinear averaged over `n x n` sub-samples per output pixel (shrinking).
        Box(usize),
    }

    fn kernel_for(grid: &Grid) -> Kernel {
        if grid.is_pixel_copy() {
            return Kernel::Copy;
        }
        let (sx, sy) = grid.step_lengths();
        let ratio = sx.max(sy);
        if ratio <= 1.25 {
            Kernel::Bicubic
        } else {
            Kernel::Box((ratio - 0.25).ceil().clamp(2.0, 4.0) as usize)
        }
    }

    #[inline]
    fn bilinear(plane: &[f32], w: usize, h: usize, sx: f64, sy: f64) -> f32 {
        let (ux, uy) = (
            (sx - 0.5).clamp(0.0, w as f64 - 1.0),
            (sy - 0.5).clamp(0.0, h as f64 - 1.0),
        );
        let (x0, y0) = (ux.floor() as usize, uy.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        let (fx, fy) = ((ux - x0 as f64) as f32, (uy - y0 as f64) as f32);
        let a = plane[y0 * w + x0] * (1.0 - fx) + plane[y0 * w + x1] * fx;
        let b = plane[y1 * w + x0] * (1.0 - fx) + plane[y1 * w + x1] * fx;
        a * (1.0 - fy) + b * fy
    }

    /// Samples the `w x h` output pixels at offset `off` of `grid` from `src`, an image whose pixel
    /// `(0, 0)` is buffer pixel `origin`.
    pub(super) fn reference_sample_to_camera(
        src: &RgbImage,
        origin: (usize, usize),
        grid: &Grid,
        off: (usize, usize),
        w: usize,
        h: usize,
    ) -> Sampled {
        let kernel = kernel_for(grid);
        let mut img = RgbImage::new(w, h);
        let mut outside = vec![0u8; w * h];
        let n = w * h;
        let (rp, rest) = img.data.split_at_mut(n);
        let (gp, bp) = rest.split_at_mut(n);
        let (sw, sh) = (src.width, src.height);
        let planes = [src.plane(0), src.plane(1), src.plane(2)];
        let (ox, oy) = (origin.0 as f64, origin.1 as f64);
        (
            rp.par_chunks_mut(w.max(1)),
            gp.par_chunks_mut(w.max(1)),
            bp.par_chunks_mut(w.max(1)),
            outside.par_chunks_mut(w.max(1)),
        )
            .into_par_iter()
            .enumerate()
            .for_each(|(y, (r, g, b, out))| {
                let rows = [r, g, b];
                for x in 0..w {
                    let (gx, gy) = (off.0 + x, off.1 + y);
                    match kernel {
                        Kernel::Copy | Kernel::Bicubic => {
                            let Some((sx, sy)) = grid.source(gx, gy) else {
                                out[x] = 1;
                                continue;
                            };
                            let (px, py) = (sx - ox, sy - oy);
                            for c in 0..3 {
                                rows[c][x] = if kernel == Kernel::Copy {
                                    let ix =
                                        (px.floor() as isize).clamp(0, sw as isize - 1) as usize;
                                    let iy =
                                        (py.floor() as isize).clamp(0, sh as isize - 1) as usize;
                                    planes[c][iy * sw + ix]
                                } else {
                                    sample_catmull_rom(planes[c], sw, sh, px, py)
                                };
                            }
                        }
                        Kernel::Box(taps) => {
                            let mut acc = [0.0f32; 3];
                            let mut count = 0u32;
                            for j in 0..taps {
                                for i in 0..taps {
                                    let (fx, fy) = (
                                        gx as f64 + (i as f64 + 0.5) / taps as f64,
                                        gy as f64 + (j as f64 + 0.5) / taps as f64,
                                    );
                                    if let Some((sx, sy)) = grid.source_at(fx, fy) {
                                        for c in 0..3 {
                                            acc[c] += bilinear(planes[c], sw, sh, sx - ox, sy - oy);
                                        }
                                        count += 1;
                                    }
                                }
                            }
                            if count == 0 {
                                out[x] = 1;
                            } else {
                                for c in 0..3 {
                                    rows[c][x] = acc[c] / count as f32;
                                }
                            }
                        }
                    }
                }
            });
        let any_outside = outside.iter().any(|&v| v != 0);
        Sampled {
            img,
            outside: any_outside.then_some(outside),
        }
    }
}

#[cfg(test)]
mod sampler_tests {
    use super::reference_sampler::reference_sample_to_camera;
    use super::*;
    use crate::pipeline::geometry::Geometry;
    use crate::settings::{Crop, CropAspect, DevelopSettings, NormRect, Orientation};

    /// A picture with structure at every scale (so that every filter tap matters) and a different
    /// value in every plane.
    fn picture(w: usize, h: usize) -> RgbImage {
        let mut img = RgbImage::new(w, h);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for y in 0..h {
            for x in 0..w {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let noise = ((state >> 40) as f32) / 16_777_216.0;
                let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
                img.set_pixel(
                    x,
                    y,
                    [
                        fx * 0.7 + noise * 0.3,
                        fy * 0.6 + noise * 0.4 + ((x / 7 + y / 5) % 2) as f32 * 0.25,
                        (fx * fy).sqrt() + noise * 0.2,
                    ],
                );
            }
        }
        img
    }

    #[test]
    fn the_sampler_of_ym_gpu_is_the_function_this_was() {
        // Every orientation and quarter turn, three straighten angles (0 is the exact grid: a copy;
        // the others rotate), and output sizes that shrink (the box), magnify (Catmull-Rom) and
        // match: both of the grid's kernels and the copy, over windows of the output with an
        // offset, as the tiles of an export are.
        let (bw, bh) = (96usize, 64usize);
        let img = picture(bw, bh);
        let mut cases = 0;
        for exif in 1..=8u16 {
            for turns in 0..4u8 {
                for angle in [0.0, 4.0, -17.5] {
                    let settings = {
                        let mut s = DevelopSettings::default();
                        s.input_mut().orientation = match turns {
                            0 => Orientation::Deg0,
                            1 => Orientation::Deg90,
                            2 => Orientation::Deg180,
                            _ => Orientation::Deg270,
                        };
                        s.input_mut().crop = Some(Crop {
                            rect: NormRect {
                                x: 0.04,
                                y: 0.07,
                                width: 0.9,
                                height: 0.8,
                            },
                            angle_deg: angle,
                            aspect: CropAspect::Free,
                            auto: false,
                            perspective: None,
                        });
                        s
                    };
                    let g = Geometry::new(exif, &settings);
                    let own = g.at_full_resolution().output_size(bw, bh);
                    for out in [own, (own.0 / 3 + 1, own.1 / 3 + 1), (own.0 * 2, own.1 * 2)] {
                        let grid = g.grid((bw, bh), out);
                        let off = (out.0 / 5, out.1 / 7);
                        let (w, h) = (out.0 - off.0, out.1 - off.1);
                        let a = reference_sample_to_camera(&img, (0, 0), &grid, off, w, h);
                        let b = sample_to_camera(&img, (0, 0), &grid, off, w, h);
                        assert!(
                            a.img.data == b.img.data && a.outside == b.outside,
                            "exif {exif} turns {turns} angle {angle} out {out:?}"
                        );
                        cases += 1;
                    }
                }
            }
        }
        assert_eq!(cases, 8 * 4 * 3 * 3);
        // The pixel-exact grid of the 100 % view, sampling a window of the buffer.
        let g = Geometry::camera_only(1).at_full_resolution();
        let grid = g.grid((bw, bh), (bw, bh));
        let window = img.extract(Rect::new(10, 6, 40, 30));
        let a = reference_sample_to_camera(&window, (10, 6), &grid, (12, 9), 30, 20);
        let b = sample_to_camera(&window, (10, 6), &grid, (12, 9), 30, 20);
        assert!(a.img.data == b.img.data && a.outside == b.outside);
    }
}

#[cfg(test)]
mod tile_reservation_tests {
    use super::tile_working_px;
    use crate::pipeline::geometry::Geometry;
    use crate::pipeline::perspective::Correction;
    use crate::settings::DevelopSettings;

    /// The reservation of a 6000 x 4000 export in tiles of 1024: without a correction the tile and
    /// its halo, as before; with one, the largest source rectangle a tile reads.
    #[test]
    fn a_corrected_tile_reserves_its_source_rectangle() {
        let (size, tile, allowance) = ((6000, 4000), 1024, 160);
        let plain = Geometry::new(1, &DevelopSettings::default());
        let grid = |g: &Geometry| g.grid(g.output_size(size.0, size.1), size).sampler_grid();
        let today = ((tile + allowance) as u64).pow(2);
        assert_eq!(tile_working_px(&grid(&plain), size, tile, allowance), today);
        let corrected =
            plain.with_correction(Some(Correction::new(25.0, 15.0, 100.0, 0.0, 24.0 / 36.0)));
        let (g, out) = (grid(&corrected), corrected.output_size(size.0, size.1));
        let full = corrected.grid(out, size).sampler_grid();
        let reserved = tile_working_px(&full, out, tile, allowance);
        println!(
            "tile reservation, vertical 25 horizontal 15: {reserved} px against {today} ({:.2} x)",
            reserved as f64 / today as f64
        );
        assert!(reserved > today);
        assert!(g.perspective.is_some());
    }
}
