//! Method G on the device (`docs/38-dng-input.md` section 6.4, task DN-09): the generic linear
//! demosaic of a mosaic of any repeat, one thread per output photosite.
//!
//! The CPU reference is [`crate::cpu::cfa_demosaic::cfa_demosaic`]: the same table of taps
//! ([`FilterBank::taps`], `f32`, `[phase][out][tap]`), the same window order, the same fold of an
//! index that leaves the frame ([`crate::cpu::cfa_demosaic::fold_index`]). The CPU accumulates in
//! `f64` and the device in `f32`, so the two agree to the rounding of 169 products: the parity test
//! (`tests/gpu_cfa_demosaic.rs`) states the bound, 2e-5 absolute on a unit-range mosaic.

use bytemuck::{Pod, Zeroable};

use super::shader::KernelId;
use super::util::{GROUP, storage_buffer};
use crate::cpu::cfa_demosaic::FilterBank;
use crate::cpu::phases::PhaseMosaic;
use crate::cpu::tiling::Rect;
use crate::cpu::{Placement, RgbImage};
use crate::device::{GpuContext, GpuError};
use crate::image::GpuImage;
use crate::pool::PooledBuffer;
use crate::stream::PassList;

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
}

/// The taps of a [`FilterBank`] on the device. Made once per photo and shared by its tiles.
#[derive(Debug)]
pub struct DeviceTaps {
    buf: PooledBuffer,
    radius: usize,
    rows: usize,
    cols: usize,
}

impl DeviceTaps {
    /// Uploads the table of `bank`.
    ///
    /// # Errors
    ///
    /// The pool's errors.
    pub fn upload(ctx: &GpuContext, bank: &FilterBank) -> Result<Self, GpuError> {
        Ok(Self {
            buf: storage_buffer(ctx, "cfa taps", bytemuck::cast_slice(bank.taps()))?,
            radius: bank.radius(),
            rows: bank.map().rows(),
            cols: bank.map().cols(),
        })
    }
}

/// Records method G over `core` of `mosaic`, an image of one plane that sits at `place` in its frame
/// (the frame's phases are the repeat's, seen from the frame's first photosite). Returns the three
/// output planes of `core`, placed at `place` offset by the core's corner.
///
/// # Errors
///
/// [`GpuError::InvalidInput`] for a mosaic of more than one plane, a core outside it or a frame the
/// kernel's 32-bit indices cannot hold; the pool's and the shader's errors.
pub fn encode_cfa_demosaic(
    passes: &mut PassList<'_>,
    mosaic: &GpuImage,
    taps: &DeviceTaps,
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
    let u = CfaU {
        src: [
            mosaic.stride as u32,
            mosaic.width as u32,
            mosaic.height as u32,
            taps.radius as u32,
        ],
        frame: [
            place.x0 as u32,
            place.y0 as u32,
            place.frame_width as u32,
            place.frame_height as u32,
        ],
        core: [core.x as u32, core.y as u32, core.w as u32, core.h as u32],
        rep: [
            taps.rows as u32,
            taps.cols as u32,
            out.stride as u32,
            out.plane_len() as u32,
        ],
    };
    let ub = passes.uniform("cfa demosaic uniform", &u)?;
    passes.dispatch(
        KernelId::CfaDemosaic,
        "cfa demosaic",
        &[
            (0, ub.binding()),
            (1, mosaic.buf.binding()),
            (2, taps.buf.binding()),
            (3, out.buf.binding()),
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
/// As [`encode_cfa_demosaic`], plus the readback's errors.
pub fn run_cfa_demosaic(
    ctx: &GpuContext,
    mosaic: &PhaseMosaic,
    taps: &DeviceTaps,
    core: Rect,
) -> Result<RgbImage, GpuError> {
    let image = GpuImage::upload(
        ctx,
        "cfa mosaic",
        mosaic.width,
        mosaic.height,
        1,
        &mosaic.data,
        mosaic.place,
    )?;
    let mut passes = PassList::new(ctx, "cfa demosaic");
    let out = encode_cfa_demosaic(&mut passes, &image, taps, core)?;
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
        ];
        assert_eq!(fields.len(), want.len());
        for ((name, offset), (want_name, want_offset)) in fields.iter().zip(want) {
            assert_eq!(name, want_name);
            assert_eq!(*offset as usize, want_offset, "offset of {name}");
        }
        assert_eq!(span as usize, size_of::<CfaU>());
    }
}
