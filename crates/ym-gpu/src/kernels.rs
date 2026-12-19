//! Pipeline creation and dispatch for the WGSL kernels in `src/shaders/` (`docs/05-raw-processing.md`,
//! `docs/02-colour-pipeline.md`).
//!
//! * [`spike`]: the M0-07 chain, R1 normalise and R4 gains, bilinear demosaic, a fixed 3x3 matrix and
//!   the sRGB transfer, tiled with halos, GPU against the CPU reference within 1e-3.
//! * [`adaptive_ratio`]: the adaptive ratio demosaic (R6's classical method: green with the
//!   noise-regularised ratio, green refinement with the optional CA weighting, chroma, shadow
//!   sharpening and shadow colour matching), eleven pipelines of `adaptive_ratio.wgsl`, f32 planes in
//!   every storage mode, GPU against `cpu::demosaic::adaptive_ratio`.
//! * [`bm_dct`]: R6's single-frame denoise by method A (block matching and 3D DCT hard
//!   thresholding, `docs/algorithms/05`): a prep pass, one dispatch per pass of A.5 in the CPU's
//!   order and an output pass, GPU against `cpu::frame_denoise::FrameDenoise::apply`.
//! * [`false_color`]: R6's false-colour suppression after method A, R7's colour guided filter where the
//!   luma alternates (the guided filter's four passes and a gate of four), GPU against
//!   `cpu::false_color::suppress`.
//! * [`coarse_chroma`]: R6's coarse colour pass after the false-colour suppression, a bilateral filter
//!   of the colour of 4 x 4 cells within the photo's noise (three passes), GPU against
//!   `cpu::coarse_chroma::CoarseChroma::apply`.
//! * [`cfa_demosaic`]: method G, the generic linear demosaic of a mosaic of any repeat
//!   (`docs/38` section 6.4), one thread per photosite over a phase-indexed table of taps, GPU against
//!   `cpu::cfa_demosaic::cfa_demosaic`.
//! * [`color`]: the whole per-pixel colour chain C1 to C13 as one compute pass (fused matrix, C7
//!   highlight range and toe, C8 LogC4, C9 grade, C10 CDL and tetrahedral LUT, C11 curves, C12 the cine rendering,
//!   C13 encode and dither), mirroring `ym_color::display::ColorChain` stage
//!   by stage.
//! * [`diffraction`]: the R8 diffraction deconvolution (nine passes of `diffraction.wgsl`,
//!   f32 planes in every storage mode, the planner stays on the CPU), GPU against
//!   `cpu::sharpen::diffraction`.
//! * [`film`]: the Film node's passes P1 to P5 (colour in, the Gaussians, develop with the coupler step, grain, colour out
//!   with the per-pixel return of the cine rendering's inverse), GPU against `ym-film`'s CPU code.
//! * [`log_guided`]: the log-guided fast demosaic (all-float form, four dispatches), GPU
//!   against `cpu::demosaic::log_guided::demosaic_float`.
//! * [`output_sharpen`]: the output sharpening stage (luma unsharp mask with three threshold
//!   methods and the halo limiter), eight passes of `output_sharpen.wgsl`, f32 planes in every
//!   storage mode, GPU against `cpu::output_sharpen`.
//!
//! WGSL sources are generated at start-up: the storage mode of the device decides how f16 image data
//! is declared and accessed ([`StorageMode`]), and the constants (LogC, gamut matrices, grade
//! constants, table offsets) are written from `ym_color::consts` so no number is typed twice.
//! [`shader_source`] returns the final text for offline validation.
//!
//! # Kernels registered ahead of their implementation
//!
//! The device foundation registers a [`KernelId`] for every kernel family still to be written, each
//! with a stub WGSL module ([`KernelId::is_placeholder`]) and an empty Rust module below, so the
//! ids, the warm-up sets ([`KernelSet`]) and the offline checks (`tests/shaders_naga.rs`) exist
//! before the kernels do. The task that writes a kernel fills its module, replaces the stub in
//! `shader.rs` with its own `.wgsl` and removes the id from [`KernelId::placeholder_owner`].

pub mod adaptive_ratio;
pub mod bilateral;
pub mod bin;
pub mod blur_lens;
pub mod blur_motion;
pub mod blur_soft;
pub mod blur_stack;
pub mod blur_zoom;
pub mod bm_dct;
pub mod cfa_demosaic;
pub mod coarse_chroma;
pub mod color;
pub mod copy;
pub mod detail;
pub mod diffraction;
pub mod encode;
pub mod face;
pub mod false_color;
pub mod film;
pub mod film_stack;
pub mod grid;
pub mod guided;
pub mod highlights;
pub mod lens;
pub mod lens_field;
pub mod lens_flare;
pub mod lens_light;
pub mod lens_reshape;
pub mod level_draft;
pub mod log_guided;
pub mod magnify;
pub mod mask_raster;
pub mod mosaic_ca;
pub mod opcode;
pub mod output_sharpen;
pub mod prep;
pub mod raw;
pub mod reduce;
pub mod relight;
pub mod removal;
pub mod resize;
pub mod richardson_lucy;
pub mod sampler;
pub mod sigma;
pub mod spike;
pub mod spots;
pub mod tint;

mod shader;
pub(crate) mod util;

use std::cell::RefCell;
use std::collections::HashMap;

use crate::device::{GpuContext, GpuError, StorageMode};

pub use shader::{KernelId, KernelSet, Tune, shader_source, shader_source_with};
pub use util::PixelData;

/// Compiled compute pipelines, created on first use. Owned by the device thread.
pub struct Kernels {
    mode: StorageMode,
    /// Keyed by the kernel and by its tuning variant ([`KernelId::variant`]): `None` for the shipped
    /// constants, the generated constants block for any other.
    pipelines: RefCell<HashMap<(KernelId, Option<String>), wgpu::ComputePipeline>>,
}

impl std::fmt::Debug for Kernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Kernels")
            .field("mode", &self.mode)
            .field("compiled", &self.pipelines.borrow().len())
            .finish()
    }
}

impl Kernels {
    /// Kernels for a device using `mode`.
    pub(crate) fn new(mode: StorageMode) -> Self {
        Self {
            mode,
            pipelines: RefCell::new(HashMap::new()),
        }
    }

    /// The pipeline of `id` with the shipped constants, compiling it the first time.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shader`] with the validation message when the shader does not compile.
    pub fn pipeline(
        &self,
        ctx: &GpuContext,
        id: KernelId,
    ) -> Result<wgpu::ComputePipeline, GpuError> {
        self.pipeline_tuned(ctx, id, Tune::Shipped)
    }

    /// The pipeline of `id` built with the constants of `tune`, compiling it the first time. A
    /// pipeline is cached under the kernel and the constants block it was built from, so asking for
    /// other constants compiles another pipeline and never returns one made for different ones.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shader`] with the validation message when the shader does not compile.
    pub fn pipeline_tuned(
        &self,
        ctx: &GpuContext,
        id: KernelId,
        tune: Tune<'_>,
    ) -> Result<wgpu::ComputePipeline, GpuError> {
        let key = (id, id.variant(tune));
        if let Some(p) = self.pipelines.borrow().get(&key) {
            return Ok(p.clone());
        }
        ctx.fault().on_pipeline(id.name())?;
        let started = std::time::Instant::now();
        let source = shader_source_with(self.mode, id, tune);
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(id.name()),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(id.name()),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: ctx.pipeline_cache(),
            });
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(GpuError::Shader(format!("{}: {err}", id.name())));
        }
        ctx.counters_shared()
            .count_pipeline(started.elapsed().as_micros() as u64);
        self.pipelines.borrow_mut().insert(key, pipeline.clone());
        Ok(pipeline)
    }
}
