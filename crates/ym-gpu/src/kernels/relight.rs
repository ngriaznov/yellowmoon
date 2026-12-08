//! The Relight node's light map on the device (`docs/36-relight.md` sections 4.2, 4.5 and 7, `docs/17-gpu.md`): the kernel
//! `relight.wgsl`, one entry point whose light type is chosen by a uniform, writing the f32 plane `L` (0 to 1) of a node into the
//! colour pass's plan buffer.
//!
//! **Where it sits.** The colour kernel has no binding to spare (8 storage buffers and 1 uniform, the design limit), so the light map
//! is made by a pass of its own before the colour pass and put in the plan buffer (`pbuf`, binding 8 of `color.wgsl`), in the planes
//! after the Film nodes' pictures; the colour step reads it there, multiplies by the node's mask `m` and blends with the key
//! `kappa = m L` ([`super::color`]). The pass reads the surface planes the raster pass left (`nx`, `ny` and the sky as u16 codes in
//! the planes the colour kernel binds at 7); it needs no decode and no encode of the picture and reads no pixel of it.
//!
//! **Types.** Directional is built (RL-08): `L = max(0, (N . Lv + w) / (1 + w))` with `w` Softness / 100, times `1 - sky`. Fill (RL-27)
//! is the same expression with `w = 1 + 2a` (`a` the Spread), times `1 - o + o v` with its visibility plane `v` (RL-22: a raster row,
//! `LightPass::vis`) when Occlusion `o` is above 0. Point and Spot are the branches RL-09 and RL-10 fill: [`LightKernel::of`] gives the name of a type with no branch yet and the
//! colour chain refuses a plan with such a node ([`super::color::ChainTables::prepare`]), so the device never draws a light the CPU
//! would draw another way.
//!
//! **CPU twin.** [`crate::cpu::relight::light_plane`] makes the same plane from the same u16 codes in f64 with the oracle
//! ([`ym_color::relight::LightMap::at`]); `tests/gpu_relight.rs` holds the kernel to it within 1e-5 and the picture after the
//! node to the corrector's own 2e-4 in LogC4.

use bytemuck::{Pod, Zeroable};
use ym_color::relight::{KernelLight, LightMap};

use super::mask_raster::RasterPlanes;
use super::shader::KernelId;
use super::util::{GROUP, STORAGE_OUT};
use crate::device::{GpuContext, GpuError};
use crate::pool::PooledBuffer;
use crate::stream::PassList;

/// The kernel's light type codes (`K_*` in `relight.wgsl`).
const K_DIRECTIONAL: u32 = 0;
const K_FILL: u32 = 3;

/// "No plane" in the uniform (the colour kernel's `NODE_NONE`).
const NO_PLANE: u32 = u32::MAX;

/// The uniform block of `relight.wgsl` (`RelightU`), 80 bytes.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RelightU {
    /// x: window width, y: window height, z: the plane of the plan buffer that takes `L`, w: the light type.
    dims: [u32; 4],
    /// The raster planes as `ChainU::rst` of the colour kernel: x: words in a plane, y: the first row of this dispatch, z: the row
    /// stride in elements, w: the number of planes.
    rst: [u32; 4],
    /// The planes of `nx`, `ny`, `rho` and the sky.
    rows: [u32; 4],
    /// x: the raster plane of the visibility `v` ([`NO_PLANE`]: none; Fill reads it), y: Fill's Occlusion as f32 bits, z, w: 0.
    vis: [u32; 4],
    /// Directional: the unit vector to the light and the wrap `w`.
    lv: [f32; 4],
}

/// A light the kernel has a branch for, with its numbers narrowed to f32.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightKernel {
    kind: u32,
    lv: [f32; 3],
    w: f32,
    /// Fill's Occlusion as a fraction (0 for the other types).
    o: f32,
}

impl LightKernel {
    /// The kernel's form of `map`.
    ///
    /// # Errors
    ///
    /// The type's name (`"Point"`, `"Spot"`) when the kernel has no branch for it yet.
    pub fn of(map: &LightMap) -> Result<Self, &'static str> {
        match map.kernel_light()? {
            KernelLight::Directional { lv, w } => Ok(Self {
                kind: K_DIRECTIONAL,
                lv: lv.map(|v| v as f32),
                w: w as f32,
                o: 0.0,
            }),
            KernelLight::Fill { lv, w, o } => Ok(Self {
                kind: K_FILL,
                lv: lv.map(|v| v as f32),
                w: w as f32,
                o: o as f32,
            }),
        }
    }
}

/// The planes of the surface among a window's raster planes: the indices of the raster rows `nx`, `ny`, `rho` and the sky.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceRows {
    /// The `nx` plane.
    pub nx: u32,
    /// The `ny` plane.
    pub ny: u32,
    /// The `rho` plane.
    pub rho: u32,
    /// The sky plane.
    pub sky: u32,
}

/// One light-map pass over a window: where its raster planes are and what it writes.
#[derive(Clone, Copy)]
pub(crate) struct LightPass<'a> {
    /// The raster planes' buffer (any buffer when `rst[3]` is 0: no plane is read then).
    pub rasters: &'a PooledBuffer,
    /// The raster planes' numbers as the colour kernel's `rst`.
    pub rst: [u32; 4],
    /// The surface planes among them.
    pub rows: SurfaceRows,
    /// The light.
    pub light: LightKernel,
    /// The window's width and height in pixels.
    pub window: (usize, usize),
    /// The plane of the plan buffer that takes `L`.
    pub plane: u32,
    /// The raster row of Fill's visibility `v` (a Fill with Occlusion above 0), when the chain has one.
    pub vis: Option<u32>,
}

/// Records the pass: `L` of every pixel of the window into plane `plane` of `dst`, a plan buffer whose planes are `window.0 *
/// window.1` samples long.
///
/// # Errors
///
/// Shader errors and the pool's.
pub(crate) fn encode_light_plane(
    passes: &mut PassList<'_>,
    pass: &LightPass<'_>,
    dst: &PooledBuffer,
) -> Result<(), GpuError> {
    let (w, h) = pass.window;
    let u = RelightU {
        dims: [w as u32, h as u32, pass.plane, pass.light.kind],
        rst: pass.rst,
        rows: [pass.rows.nx, pass.rows.ny, pass.rows.rho, pass.rows.sky],
        vis: [pass.vis.unwrap_or(NO_PLANE), pass.light.o.to_bits(), 0, 0],
        lv: [
            pass.light.lv[0],
            pass.light.lv[1],
            pass.light.lv[2],
            pass.light.w,
        ],
    };
    let ub = passes.uniform("relight uniform", &u)?;
    passes.dispatch(
        KernelId::Relight,
        "relight light map",
        &[
            (0, ub.binding()),
            (1, pass.rasters.binding()),
            (2, dst.binding()),
        ],
        ((w as u32).div_ceil(GROUP), (h as u32).div_ceil(GROUP), 1),
    )
}

/// Makes the light map `L` of the whole window of `planes` and reads it back, row-major, one f32 a pixel. The thin wrapper the tests
/// use; the colour pass makes the plane itself.
///
/// # Errors
///
/// [`GpuError::InvalidInput`] for an empty window or rows that are not among the planes; shader, pool and readback errors.
pub fn light_plane_host(
    ctx: &GpuContext,
    planes: &RasterPlanes,
    rows: SurfaceRows,
    light: &LightKernel,
) -> Result<Vec<f32>, GpuError> {
    light_plane_host_vis(ctx, planes, rows, None, light)
}

/// [`light_plane_host`] for a Fill with Occlusion: `vis` is the raster row of `v` among `planes`.
///
/// # Errors
///
/// As [`light_plane_host`].
pub fn light_plane_host_vis(
    ctx: &GpuContext,
    planes: &RasterPlanes,
    rows: SurfaceRows,
    vis: Option<u32>,
    light: &LightKernel,
) -> Result<Vec<f32>, GpuError> {
    let (w, h) = (planes.width, planes.height);
    if w == 0 || h == 0 {
        return Err(GpuError::InvalidInput(
            "a light map of an empty window".to_owned(),
        ));
    }
    let n = w * h;
    let mut passes = PassList::new(ctx, "relight light map");
    passes.hold(std::sync::Arc::clone(planes.buffer()));
    let out = passes.keep(
        ctx.pool()
            .acquire("light plane", (n as u64 * 4).max(4), STORAGE_OUT)?,
    );
    let pass = LightPass {
        rasters: planes.buffer(),
        rst: [
            planes.plane_words() as u32,
            planes.first_row() as u32,
            planes.stride as u32,
            planes.planes as u32,
        ],
        rows,
        light: *light,
        window: (w, h),
        plane: 0,
        vis,
    };
    encode_light_plane(&mut passes, &pass, &out)?;
    let read = passes.read(&out, 0, n as u64 * 4)?;
    let done = passes.submit()?.finish()?;
    Ok(done
        .read(read)
        .chunks_exact(4)
        .take(n)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// The WGSL of the light-map kernel.
pub(super) fn body() -> String {
    let mut s = String::from(include_str!("../shaders/relight.wgsl"));
    s.push_str(&format!(
        "\n@compute @workgroup_size({GROUP}, {GROUP}, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{ relight_main(gid); }}\n"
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
        let (fields, span) = uniform_layout(KernelId::Relight, "RL");
        let want = [
            ("dims", offset_of!(RelightU, dims)),
            ("rst", offset_of!(RelightU, rst)),
            ("rows", offset_of!(RelightU, rows)),
            ("vis", offset_of!(RelightU, vis)),
            ("lv", offset_of!(RelightU, lv)),
        ];
        assert_eq!(fields.len(), want.len());
        for ((name, offset), (want_name, want_offset)) in fields.iter().zip(want) {
            assert_eq!(name, want_name);
            assert_eq!(*offset as usize, want_offset, "offset of {name}");
        }
        assert_eq!(span as usize, size_of::<RelightU>());
        assert_eq!(size_of::<RelightU>(), 80);
    }
}
