//! Method G on the device (`docs/38-dng-input.md` section 6.4, task DN-09): the generic linear
//! demosaic of a mosaic of any repeat, one thread per output photosite.
//!
//! The CPU reference is [`crate::cpu::cfa_demosaic::cfa_demosaic`]: the same table of taps
//! ([`FilterBank::taps`], `f32`, `[phase][bank][tap][out]`), the same window order, the same fold of an
//! index that leaves the frame ([`crate::cpu::cfa_demosaic::fold_index`]) and the same steps after
//! the sum. The samples are balanced and companded, and the direction shares computed, on the host for both.
//! The CPU accumulates in
//! `f64` and the device in `f32`, so the two agree to the rounding of 169 products: the parity test
//! (`tests/gpu_cfa_demosaic.rs`) states the bound, 2e-5 absolute on a unit-range mosaic.

use bytemuck::{Pod, Zeroable};

use super::shader::KernelId;
use super::util::{GROUP, storage_buffer};
use crate::cpu::cfa_demosaic::{
    CURVE_OFFSET, FilterBank, NOISE_DAMPING, companded, direction_weights, noise_terms,
};
use crate::cpu::phases::PhaseMosaic;
use crate::cpu::tiling::Rect;
use crate::cpu::{Placement, RgbImage};
use crate::device::{GpuContext, GpuError};
use crate::image::GpuImage;
use crate::pool::PooledBuffer;
use crate::stream::PassList;
use ym_noise::model::NoiseModel;

/// The uniform block of `cfa_demosaic.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CfaU {
    /// The mosaic's row stride, width, height and the window radius.
    src: [u32; 4],
    /// The mosaic's first column and row in the frame, the frame's width and height.
    frame: [u32; 4],
    /// The output rectangle in the mosaic's pixels.
    core: [u32; 4],
    /// The repeat's rows and columns, the output's row stride and plane length.
    rep: [u32; 4],
    /// The gain of each plane.
    gains: [f32; 4],
    /// The shot and read noise, the curve's offset and the damping of the correction.
    noise: [f32; 4],
    /// The three output planes from the mosaic's.
    projection: [[f32; 4]; 3],
    /// 1 when the samples are balanced and companded (and are to be undone), else 0; the number of
    /// filter sets.
    mode: [u32; 4],
}

/// The tables of a [`FilterBank`] on the device. Made once per photo and shared by its tiles.
#[derive(Debug)]
pub struct DeviceTaps {
    taps: PooledBuffer,
    grams: PooledBuffer,
    bank: FilterBank,
}

impl DeviceTaps {
    /// Uploads the tables of `bank`.
    ///
    /// # Errors
    ///
    /// The pool's errors.
    pub fn upload(ctx: &GpuContext, bank: &FilterBank) -> Result<Self, GpuError> {
        // The bilinear bank has no sums and its kernel reads none; a binding cannot be empty.
        let none = [0.0f32; 4];
        let grams = match bank.grams() {
            [] => &none[..],
            grams => grams,
        };
        Ok(Self {
            taps: storage_buffer(ctx, "cfa taps", bytemuck::cast_slice(bank.taps()))?,
            grams: storage_buffer(ctx, "cfa grams", bytemuck::cast_slice(grams))?,
            bank: bank.clone(),
        })
    }
}

/// Records method G over `core` of `mosaic`, an image of one plane that sits at `place` in its frame
/// (the frame's phases are the repeat's, seen from the frame's first photosite) and holds the
/// samples already balanced and companded. `shares` holds the direction shares of `core`'s
/// photosites and `noise` is the noise of the samples before the companding. Returns the three output
/// planes of `core`, placed at `place` offset by the core's corner.
fn encode_cfa_demosaic(
    passes: &mut PassList<'_>,
    mosaic: &GpuImage,
    taps: &DeviceTaps,
    shares: &PooledBuffer,
    noise: &NoiseModel,
    core: Rect,
) -> Result<GpuImage, GpuError> {
    if mosaic.planes != 1 {
        return Err(GpuError::InvalidInput(format!(
            "cfa demosaic: a mosaic has one plane, got {}",
            mosaic.planes
        )));
    }
    if core.is_empty() || core.x1() > mosaic.width || core.y1() > mosaic.height {
        return Err(GpuError::InvalidInput(format!(
            "cfa demosaic: the core {core:?} is empty or outside the {} x {} mosaic",
            mosaic.width, mosaic.height
        )));
    }
    let place = mosaic.place;
    let ctx = passes.context();
    let out = GpuImage::alloc(
        ctx,
        "cfa demosaic",
        core.w,
        core.h,
        3,
        place.offset(core.x, core.y),
    )?;
    let bank = &taps.bank;
    let (a, b) = noise_terms(noise);
    let balance = bank.balance();
    let u = CfaU {
        src: [
            mosaic.stride as u32,
            mosaic.width as u32,
            mosaic.height as u32,
            bank.radius() as u32,
        ],
        frame: [
            place.x0 as u32,
            place.y0 as u32,
            place.frame_width as u32,
            place.frame_height as u32,
        ],
        core: [core.x as u32, core.y as u32, core.w as u32, core.h as u32],
        rep: [
            bank.map().rows() as u32,
            bank.map().cols() as u32,
            out.stride as u32,
            out.plane_len() as u32,
        ],
        gains: balance.map_or([1.0; 4], |v| v.gains),
        noise: [
            a as f32,
            b as f32,
            CURVE_OFFSET as f32,
            NOISE_DAMPING as f32,
        ],
        projection: balance.map_or([[0.0; 4]; 3], |v| v.projection),
        mode: [u32::from(balance.is_some()), bank.banks() as u32, 0, 0],
    };
    let ub = passes.uniform("cfa demosaic uniform", &u)?;
    passes.dispatch(
        KernelId::CfaDemosaic,
        "cfa demosaic",
        &[
            (0, ub.binding()),
            (1, mosaic.buf.binding()),
            (2, taps.taps.binding()),
            (3, out.buf.binding()),
            (4, taps.grams.binding()),
            (5, shares.binding()),
        ],
        (
            (core.w as u32).div_ceil(GROUP),
            (core.h as u32).div_ceil(GROUP),
            1,
        ),
    )?;
    Ok(out)
}

/// Uploads a normalised mosaic, runs method G over `core` and reads the result back: the device
/// twin of [`crate::cpu::cfa_demosaic::cfa_demosaic`].
///
/// # Errors
///
/// [`GpuError::InvalidInput`] for a mosaic or a core that does not fit the taps, and the errors of
/// the upload, the dispatch and the readback.
pub fn run_cfa_demosaic(
    ctx: &GpuContext,
    mosaic: &PhaseMosaic,
    taps: &DeviceTaps,
    noise: &NoiseModel,
    core: Rect,
) -> Result<RgbImage, GpuError> {
    if mosaic.map != *taps.bank.map() {
        return Err(GpuError::InvalidInput(
            "cfa demosaic: the filters were made for another mosaic".to_owned(),
        ));
    }
    if core.is_empty() || core.x1() > mosaic.width || core.y1() > mosaic.height {
        return Err(GpuError::InvalidInput(format!(
            "cfa demosaic: the core {core:?} is empty or outside the {} x {} mosaic",
            mosaic.width, mosaic.height
        )));
    }
    let samples = companded(mosaic, &taps.bank);
    let shares = direction_weights(mosaic, &samples, &taps.bank, core)
        .map_err(|e| GpuError::InvalidInput(e.to_string()))?;
    let shares = storage_buffer(ctx, "cfa shares", bytemuck::cast_slice(&shares))?;
    let image = GpuImage::upload(
        ctx,
        "cfa mosaic",
        mosaic.width,
        mosaic.height,
        1,
        &samples,
        mosaic.place,
    )?;
    let mut passes = PassList::new(ctx, "cfa demosaic");
    let out = encode_cfa_demosaic(&mut passes, &image, taps, &shares, noise, core)?;
    passes.submit()?.finish()?;
    out.read_rgb(ctx)
}

/// The placement a mosaic tile has: its corner in the frame, and the frame's size.
#[must_use]
pub fn tile_place(frame_width: usize, frame_height: usize, x0: usize, y0: usize) -> Placement {
    Placement {
        x0,
        y0,
        frame_width,
        frame_height,
    }
}

/// The WGSL of the kernel.
pub(super) fn body() -> String {
    let mut s = String::from(include_str!("../shaders/cfa_demosaic.wgsl"));
    s.push_str(&format!(
        "\n@compute @workgroup_size({GROUP}, {GROUP}, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{ cfa_main(gid); }}\n"
    ));
    s
}

#[cfg(test)]
mod tests {
    use std::mem::{offset_of, size_of};

    use super::*;
    use crate::kernels::prep::tests::uniform_layout;

    #[test]
    fn the_uniform_block_has_the_layout_of_its_rust_struct() {
        let (fields, span) = uniform_layout(KernelId::CfaDemosaic, "pu");
        let want = [
            ("src", offset_of!(CfaU, src)),
            ("frame", offset_of!(CfaU, frame)),
            ("core", offset_of!(CfaU, core)),
            ("rep", offset_of!(CfaU, rep)),
            ("gains", offset_of!(CfaU, gains)),
            ("noise", offset_of!(CfaU, noise)),
            ("projection", offset_of!(CfaU, projection)),
            ("mode", offset_of!(CfaU, mode)),
        ];
        assert_eq!(fields.len(), want.len());
        for ((name, offset), (want_name, want_offset)) in fields.iter().zip(want) {
            assert_eq!(name, want_name);
            assert_eq!(*offset as usize, want_offset, "offset of {name}");
        }
        assert_eq!(span as usize, size_of::<CfaU>());
    }
}
