//! The pixel grid of R9 as the lens and warp kernels read it (`docs/38-dng-input.md` section 31):
//! `DefaultScale` and the staggered layouts of a DNG. The WGSL is `shaders/grid.wgsl`; the CPU
//! reference is [`crate::cpu::grid`] and [`crate::cpu::resample::resample_lens`].

use bytemuck::{Pod, Zeroable};

use crate::cpu::lens::LensGeometry;
use crate::cpu::tiling::Rect;
use crate::device::GpuError;
use crate::image::GpuImage;

/// The `GridU` block of `grid.wgsl`, one per lens or warp uniform. All zero (the default) is the
/// plain resample every other file takes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct GridU {
    /// Denominator and numerator of `DefaultScale`, horizontally then vertically.
    pub scale: [i32; 4],
    /// The tile's first output column and row (absolute); the crop's origin.
    pub first: [i32; 4],
    /// The source image's origin in the frame; `2 * crop + 1 - frame size` per axis.
    pub src0: [i32; 4],
    /// Parity of the source's first column and row, the form (0 rows first, 1 columns first) and the
    /// flags (bit 0 the grid is on, bit 1 the layout is staggered).
    pub par: [i32; 4],
    /// The offsets of the odd rows (x, y) and of the odd columns (x, y).
    pub sh: [f32; 4],
    /// The mean offset of a binned frame, subtracted from the source position.
    pub mean: [f32; 4],
}

impl GridU {
    /// The block for the part `out` of the cropped output of `geo`, read from `src`; all zero when
    /// the geometry has no grid.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] for an output so large that its position would overflow the
    /// kernel's 32-bit integers.
    pub fn of(geo: &LensGeometry, src: &GpuImage, out: Rect) -> Result<GridU, GpuError> {
        let Some(g) = geo.grid() else {
            return Ok(GridU::default());
        };
        let crop = geo.crop();
        let (ow, oh) = geo.output_size();
        let big = |n: usize, den: u32| (2 * n as u64 + 1) * u64::from(den) >= 1 << 31;
        if big(ow, g.scale[0].den) || big(oh, g.scale[1].den) {
            return Err(GpuError::InvalidInput(format!(
                "grid: a {ow} x {oh} output at this scale is too large for the kernel"
            )));
        }
        let par = [
            ((i32::from(g.origin[0]) + src.place.x0 as i32) & 1),
            ((i32::from(g.origin[1]) + src.place.y0 as i32) & 1),
        ];
        let s = &g.shifts;
        let staggered = g.is_staggered();
        let mean = g.mean_shift();
        Ok(GridU {
            scale: [
                g.scale[0].den as i32,
                g.scale[0].num as i32,
                g.scale[1].den as i32,
                g.scale[1].num as i32,
            ],
            first: [out.x as i32, out.y as i32, crop.x as i32, crop.y as i32],
            src0: [
                src.place.x0 as i32,
                src.place.y0 as i32,
                2 * crop.x as i32 + 1 - geo.frame_width() as i32,
                2 * crop.y as i32 + 1 - geo.frame_height() as i32,
            ],
            par: [
                par[0],
                par[1],
                i32::from(s.col_dy != 0.0),
                1 | if staggered { 2 } else { 0 },
            ],
            sh: if staggered {
                [s.row_dx, s.row_dy, s.col_dx, s.col_dy]
            } else {
                [0.0; 4]
            },
            mean: [mean[0] as f32, mean[1] as f32, 0.0, 0.0],
        })
    }
}

/// The shared WGSL of the grid.
pub(super) const WGSL: &str = include_str!("../shaders/grid.wgsl");
