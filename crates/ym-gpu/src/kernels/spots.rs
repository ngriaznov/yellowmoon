//! Show spots on the device (`docs/37-object-removal.md` section 2.6): the local contrast of a LogC4 picture's luma as grey
//! RGBA8. The CPU reference is [`ym_color::spots::shown_plane`]; the kernel does the same arithmetic in `f32`, so the two differ
//! by rounding only (`tests/gpu_spots.rs` states the bound).
//!
//! The picture is three planes of LogC4 RGB (a fourth, the letterbox flag, when the photo does not fill it): the colour pass
//! stopped at the node's picture ([`super::color::Stop::C10`] with no look). Three dispatches of one kernel: the luma and the
//! weights, the rows of the Gaussian, the columns and the grey. The scratch is four planes of the frame. Nothing is read back
//! here; the caller reads the RGBA8 words of the core.

use bytemuck::{Pod, Zeroable};
use ym_color::spots::{Core, kernel};

use super::shader::KernelId;
use super::util::{GROUP, STORAGE_IN};
use crate::device::{GpuContext, GpuError};
use crate::image::GpuImage;
use crate::pool::PooledBuffer;
use crate::stream::{PassList, upload_bytes};

/// The uniform block of `spots.wgsl` (`SpotsU`), 80 bytes.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SpotsU {
    /// The picture: row stride, plane length, width, height.
    img: [u32; 4],
    /// The shown pixels: column, row, width, height.
    core: [u32; 4],
    /// The rows the vertical pass reads: first, end, 0, 0.
    rows: [u32; 4],
    /// The op, the kernel's radius, whether the picture has the letterbox plane, the paper's RGBA8 word.
    misc: [u32; 4],
    /// The Threshold in codes.
    fl: [f32; 4],
}

/// The paper's RGBA8 word.
fn paper_word(bg: [u8; 3]) -> u32 {
    u32::from(bg[0]) | (u32::from(bg[1]) << 8) | (u32::from(bg[2]) << 16) | 0xff00_0000
}

/// The largest storage binding (bytes) a spots pass over a frame of `width x height` pixels needs: the picture's four planes
/// or the scratch's four, which have the same size.
#[must_use]
pub fn max_binding_bytes(width: usize, height: usize) -> u64 {
    GpuImage::buffer_bytes(width, height, 4).max(4 * (width * height) as u64 * 4)
}

/// Records Show spots over `picture` (LogC4 RGB, and the letterbox flag in plane 3 when it has four planes) for the pixels of
/// `core`, as one RGBA8 word each (`core.w * core.h` words, row-major) into `dst`, the paper's colour `background` where the pixel is
/// outside the photo. `sigma_px` is the Gaussian's `sigma` and `t_codes` the Threshold, both as [`ym_color::spots`] defines them.
/// The picture must reach [`ym_color::spots::radius_px`] beyond the core where the photo goes on.
///
/// # Errors
///
/// [`GpuError::InvalidInput`] when the core is empty or outside the picture, the picture has fewer than three planes or `dst` is
/// too small; the pool's errors for the scratch.
#[allow(clippy::too_many_arguments)] // the natural argument list; a struct would only move them
pub fn encode_spots(
    ctx: &GpuContext,
    passes: &mut PassList<'_>,
    picture: &GpuImage,
    core: Core,
    sigma_px: f64,
    t_codes: f64,
    background: [u8; 3],
    dst: &PooledBuffer,
) -> Result<(), GpuError> {
    let (w, h) = (picture.width, picture.height);
    if picture.planes < 3 {
        return Err(GpuError::InvalidInput(format!(
            "Show spots reads three planes, the picture has {}",
            picture.planes
        )));
    }
    if core.w == 0 || core.h == 0 || core.x + core.w > w || core.y + core.h > h {
        return Err(GpuError::InvalidInput(format!(
            "the core {core:?} is empty or outside the {w} x {h} picture"
        )));
    }
    let words = (core.w * core.h) as u64 * 4;
    if dst.size() < words {
        return Err(GpuError::InvalidInput(format!(
            "the output holds {} bytes, the core needs {words}",
            dst.size()
        )));
    }
    let weights = kernel(sigma_px);
    let radius = weights.len() - 1;
    let g32: Vec<f32> = weights.iter().map(|&g| g as f32).collect();
    let g_bytes: &[u8] = bytemuck::cast_slice(&g32);
    let g_buf = ctx
        .pool()
        .acquire("spots kernel", g_bytes.len() as u64, STORAGE_IN)?;
    upload_bytes(ctx, &g_buf, 0, g_bytes)?;
    let g_buf = passes.keep(g_buf);
    let scratch = passes.scratch("spots scratch", 4 * (w * h) as u64 * 4)?;
    let rows = (
        core.y.saturating_sub(radius),
        (core.y + core.h + radius).min(h),
    );
    let mut u = SpotsU {
        img: [
            picture.stride as u32,
            picture.plane_len() as u32,
            w as u32,
            h as u32,
        ],
        core: [core.x as u32, core.y as u32, core.w as u32, core.h as u32],
        rows: [rows.0 as u32, rows.1 as u32, 0, 0],
        misc: [
            0,
            radius as u32,
            u32::from(picture.planes >= 4),
            paper_word(background),
        ],
        fl: [t_codes as f32, 0.0, 0.0, 0.0],
    };
    let groups = |a: usize, b: usize| ((a as u32).div_ceil(GROUP), (b as u32).div_ceil(GROUP), 1);
    for (op, label, size) in [
        (0u32, "spots luma", (w, h)),
        (1, "spots rows", (core.w, rows.1 - rows.0)),
        (2, "spots columns", (core.w, core.h)),
    ] {
        u.misc[0] = op;
        let ub = passes.uniform("spots uniform", &u)?;
        passes.dispatch(
            KernelId::Spots,
            label,
            &[
                (0, ub.binding()),
                (1, picture.buf.binding()),
                (2, scratch.binding()),
                (3, g_buf.binding()),
                (4, dst.binding()),
            ],
            groups(size.0, size.1),
        )?;
    }
    Ok(())
}

/// The WGSL of the spots kernel.
pub(super) fn body() -> String {
    let mut s = String::from(include_str!("../shaders/spots.wgsl"));
    s.push_str(&format!(
        "\n@compute @workgroup_size({GROUP}, {GROUP}, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{ spots_main(gid); }}\n"
    ));
    s
}

#[cfg(test)]
mod tests {
    use std::mem::{offset_of, size_of};

    use naga::valid::{Capabilities, ValidationFlags, Validator};

    use super::*;
    use crate::device::StorageMode;
    use crate::kernels::shader_source;

    #[test]
    fn the_uniform_block_has_the_layout_of_the_wgsl_struct() {
        let source = shader_source(StorageMode::F32, KernelId::Spots);
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .expect("valid");
        let var = module
            .global_variables
            .iter()
            .map(|(_, v)| v)
            .find(|v| v.name.as_deref() == Some("su"))
            .expect("the uniform su");
        let naga::TypeInner::Struct { members, span } = &module.types[var.ty].inner else {
            panic!("su is not a struct");
        };
        let fields = [
            ("img", offset_of!(SpotsU, img)),
            ("core", offset_of!(SpotsU, core)),
            ("rows", offset_of!(SpotsU, rows)),
            ("misc", offset_of!(SpotsU, misc)),
            ("fl", offset_of!(SpotsU, fl)),
        ];
        assert_eq!(members.len(), fields.len());
        for (member, (name, offset)) in members.iter().zip(fields) {
            assert_eq!(member.name.as_deref(), Some(name));
            assert_eq!(member.offset as usize, offset, "offset of {name}");
        }
        assert_eq!(*span as usize, size_of::<SpotsU>());
        assert_eq!(size_of::<SpotsU>(), 80);
    }
}
