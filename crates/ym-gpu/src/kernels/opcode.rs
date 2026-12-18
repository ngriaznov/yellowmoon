//! The device kernels of a DNG's opcodes (`docs/38-dng-input.md` section 8.1, task DN-10): the vignetting
//! opcodes of R3's stage (`GainMap`, `FixVignetteRadial`) and the lens warps of R9.
//!
//! The CPU references are [`crate::cpu::opcode::OpcodeStage`] and
//! [`crate::cpu::resample::resample_lens`] over a geometry from
//! [`LensGeometry::from_warp`](crate::cpu::lens::LensGeometry::from_warp). The kernels are checked
//! against them in `tests/gpu_opcode.rs` (the stated bound is 2e-5 of white; the warp's displacement
//! is formed in `f32` from the factors minus one, a few 1e-5 of a pixel from the `f64` one). The raw
//! chain does not use them yet: a photo with opcode stages runs on the CPU (`RawPlan::has_opcode_stages`).

use bytemuck::{Pod, Zeroable};

use super::shader::KernelId;
use super::util::GROUP;
use crate::cpu::lens::LensGeometry;
use crate::cpu::opcode::{GainMapOp, OpcodeStage, ValueOp};
use crate::cpu::tiling::Rect;
use crate::cpu::warp::WarpKind;
use crate::cpu::{Placement, RgbImage};
use crate::device::{GpuContext, GpuError};
use crate::image::GpuImage;
use crate::stream::PassList;

/// The most gains a `GainMap` can hold on the device (`points_v * points_h * map_planes`).
pub const MAX_MAP_GAINS: usize = 768;

// ---------------------------------------------------------------------------------------------
// The gain field of R3
// ---------------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GainU {
    zero: [u32; 4],
    dim: [u32; 4],
    org: [i32; 4],
    space: [f32; 4],
    vig: [f32; 4],
    vig2: [f32; 4],
    map: [u32; 4],
    mapf: [f32; 4],
    area: [[u32; 4]; 2],
    flags: [u32; 4],
    gains: [[f32; 4]; 192],
}

/// A stage of `GainMap` and `FixVignetteRadial` as the shader reads it.
#[derive(Clone, Debug)]
pub struct GainTable {
    space: [usize; 2],
    offset: [usize; 2],
    map: Option<GainMapOp>,
    vignette: Option<([f64; 5], [f64; 2])>,
}

impl GainTable {
    /// The table of `stage`.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] for a stage with any other opcode, more than one of either, or a
    /// map of more than [`MAX_MAP_GAINS`] gains.
    pub fn from_stage(stage: &OpcodeStage) -> Result<GainTable, GpuError> {
        let mut map = None;
        let mut vignette = None;
        for op in stage.ops() {
            match op {
                ValueOp::GainMap(m) if map.is_none() => {
                    if m.points_v * m.points_h * m.map_planes > MAX_MAP_GAINS
                        || m.gains.len() < m.points_v * m.points_h * m.map_planes
                    {
                        return Err(GpuError::InvalidInput(format!(
                            "opcode gain: a map of {} x {} x {} gains is not usable",
                            m.points_v, m.points_h, m.map_planes
                        )));
                    }
                    map = Some(m.clone());
                }
                ValueOp::FixVignetteRadial { k, centre } if vignette.is_none() => {
                    vignette = Some((*k, *centre));
                }
                other => {
                    return Err(GpuError::InvalidInput(format!(
                        "opcode gain: the kernel takes one GainMap and one FixVignetteRadial, not {other:?}"
                    )));
                }
            }
        }
        Ok(GainTable {
            space: stage.space(),
            offset: stage.offset(),
            map,
            vignette,
        })
    }
}

/// Records the multiplication of `src` by the gain field of `table`, in a new image of the same
/// size and placement. The planes of `src` are the opcodes' planes (1 for a mosaic, 3 for colour).
///
/// # Errors
///
/// The pool's errors; shader errors.
pub fn encode_gain(
    passes: &mut PassList<'_>,
    src: &GpuImage,
    table: &GainTable,
) -> Result<GpuImage, GpuError> {
    let ctx = passes.context();
    let dst = GpuImage::alloc(
        ctx,
        "opcode gain",
        src.width,
        src.height,
        src.planes,
        src.place,
    )?;
    let mut u = GainU::zeroed();
    u.dim = [
        src.width as u32,
        src.height as u32,
        src.stride as u32,
        src.plane_len() as u32,
    ];
    u.org = [
        (src.place.x0 + table.offset[0]) as i32,
        (src.place.y0 + table.offset[1]) as i32,
        src.planes as i32,
        0,
    ];
    u.space = [table.space[0] as f32, table.space[1] as f32, 0.0, 0.0];
    if let Some((k, centre)) = &table.vignette {
        let (w, h) = (table.space[0] as f64, table.space[1] as f64);
        let (cx, cy) = (centre[0] * w, centre[1] * h);
        let far = |c: f64, n: f64| c.max(n - c);
        let md = far(cx, w).hypot(far(cy, h));
        u.vig = [k[0] as f32, k[1] as f32, k[2] as f32, k[3] as f32];
        u.vig2 = [k[4] as f32, cx as f32, cy as f32, (1.0 / (md * md)) as f32];
        u.flags[0] = 1;
    }
    if let Some(m) = &table.map {
        u.map = [m.points_v as u32, m.points_h as u32, m.map_planes as u32, 1];
        u.mapf = [
            m.spacing_v as f32,
            m.spacing_h as f32,
            m.origin_v as f32,
            m.origin_h as f32,
        ];
        let a = &m.area;
        u.area = [
            [a.top, a.left, a.bottom, a.right],
            [a.plane, a.planes, a.row_pitch.max(1), a.col_pitch.max(1)],
        ];
        for (i, g) in m.gains.iter().take(MAX_MAP_GAINS).enumerate() {
            u.gains[i / 4][i % 4] = *g;
        }
    }
    let ub = passes.uniform("opcode gain uniform", &u)?;
    passes.dispatch(
        KernelId::OpcodeGain,
        "opcode gain",
        &[
            (0, ub.binding()),
            (1, src.buf.binding()),
            (2, dst.buf.binding()),
        ],
        (
            (src.width as u32).div_ceil(GROUP),
            (src.height as u32).div_ceil(GROUP),
            1,
        ),
    )?;
    Ok(dst)
}

/// The gain field on the host: uploads a planar image (`planes` of `width * height`, placed at
/// `place`), multiplies it and reads it back. The counterpart of
/// [`OpcodeStage::apply_rgb`] (3 planes, gains 1) and [`OpcodeStage::apply_mosaic`] (1 plane).
///
/// # Errors
///
/// As [`GainTable::from_stage`] and [`encode_gain`], plus the readback's.
pub fn gain(ctx: &GpuContext, src: &RgbImage, stage: &OpcodeStage) -> Result<RgbImage, GpuError> {
    let table = GainTable::from_stage(stage)?;
    let input = GpuImage::upload_rgb(ctx, "opcode gain source", src)?;
    let mut passes = PassList::new(ctx, "opcode gain");
    let img = encode_gain(&mut passes, &input, &table)?;
    let read = img.encode_read(&mut passes)?;
    let done = passes.submit()?.finish()?;
    let data = img.take(&done, read)?;
    Ok(RgbImage {
        width: img.width,
        height: img.height,
        place: img.place,
        data,
    })
}

/// The WGSL of the gain kernel.
pub(super) fn gain_body() -> String {
    let mut s = String::new();
    s.push_str(include_str!("../shaders/front_opaque.wgsl"));
    s.push_str(include_str!("../shaders/opcode_gain.wgsl"));
    s.push_str(&format!(
        "\n@compute @workgroup_size({GROUP}, {GROUP}, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{ gain_main(gid); }}\n"
    ));
    s
}

// ---------------------------------------------------------------------------------------------
// The warp of R9
// ---------------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WarpU {
    zero: [u32; 4],
    src: [u32; 4],
    out: [i32; 4],
    dst: [u32; 4],
    mode: [u32; 4],
    geo: [f32; 4],
    grid: [f32; 4],
    par: [[f32; 4]; 15],
}

/// A lens warp geometry as the shader reads it.
#[derive(Clone, Debug)]
pub struct WarpTable {
    frame_w: usize,
    frame_h: usize,
    crop: Rect,
    geometry: LensGeometry,
}

impl WarpTable {
    /// The table of `geo`.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] for a geometry that is not a pure warp (Sony tables, or a Sony
    /// table beside the warp).
    pub fn from_geometry(geo: &LensGeometry) -> Result<WarpTable, GpuError> {
        if geo.warp_for_device().is_none() {
            return Err(GpuError::InvalidInput(
                "warp: the geometry is not a pure lens warp".into(),
            ));
        }
        Ok(WarpTable {
            frame_w: geo.frame_width(),
            frame_h: geo.frame_height(),
            crop: geo.crop(),
            geometry: geo.clone(),
        })
    }

    /// The size of the cropped output.
    #[must_use]
    pub fn output_size(&self) -> (usize, usize) {
        (self.crop.w, self.crop.h)
    }

    /// The window of the source that holds every source position of `out`
    /// (`LensGeometry::source_rect`).
    #[must_use]
    pub fn source_rect(&self, out: Rect) -> Rect {
        self.geometry.source_rect(out)
    }
}

/// Records R9 for the rectangle `out` of the cropped output of `table`: as
/// [`encode_lens`](super::lens::encode_lens), for a warp.
///
/// # Errors
///
/// [`GpuError::InvalidInput`] for a source that is not three planes or whose frame is not the
/// geometry's, an empty window or output, or an output outside the cropped image; the pool's
/// errors; shader errors.
pub fn encode_warp(
    passes: &mut PassList<'_>,
    src: &GpuImage,
    window: Rect,
    table: &WarpTable,
    out: Rect,
) -> Result<GpuImage, GpuError> {
    let ctx = passes.context();
    if src.planes != 3 {
        return Err(GpuError::InvalidInput(format!(
            "warp: the source has {} planes, not 3",
            src.planes
        )));
    }
    if (src.place.frame_width, src.place.frame_height) != (table.frame_w, table.frame_h) {
        return Err(GpuError::InvalidInput(format!(
            "warp: the source frame is {} x {}, the geometry's {} x {}",
            src.place.frame_width, src.place.frame_height, table.frame_w, table.frame_h
        )));
    }
    if window.is_empty() || window.x1() > src.width || window.y1() > src.height {
        return Err(GpuError::InvalidInput(format!(
            "warp: the window {window:?} is empty or outside the {} x {} source",
            src.width, src.height
        )));
    }
    let (cw, ch) = table.output_size();
    if out.is_empty() || out.x1() > cw || out.y1() > ch {
        return Err(GpuError::InvalidInput(format!(
            "warp: the output {out:?} is empty or outside the {cw} x {ch} cropped image"
        )));
    }
    let Some((model, planes)) = table.geometry.warp_for_device() else {
        return Err(GpuError::InvalidInput("warp: no warp".into()));
    };
    let dst = GpuImage::alloc(
        ctx,
        "warp rgb",
        out.w,
        out.h,
        3,
        Placement {
            x0: out.x,
            y0: out.y,
            frame_width: cw,
            frame_height: ch,
        },
    )?;
    let mut u = WarpU::zeroed();
    let ox = src.place.x0 as i64 + window.x as i64;
    let oy = src.place.y0 as i64 + window.y as i64;
    u.src = [
        src.width as u32,
        src.height as u32,
        src.stride as u32,
        src.plane_len() as u32,
    ];
    u.out = [
        (table.crop.x as i64 + out.x as i64 - ox + window.x as i64) as i32,
        (table.crop.y as i64 + out.y as i64 - oy + window.y as i64) as i32,
        out.w as i32,
        out.h as i32,
    ];
    u.dst = [dst.stride as u32, dst.plane_len() as u32, 0, 0];
    let scale = model.scale();
    let space = model.space();
    let centre = model.centre();
    let (cx, cy) = (centre[0] * space[0], centre[1] * space[1]);
    let first = ((table.crop.x + out.x) as f64, (table.crop.y + out.y) as f64);
    let offset = model.offset();
    let md = model.max_dist();
    // The position of grid pixel `i` in the list's image is `i * scale + c`, with
    // `c = 0.5 scale - 0.5 + offset`; from the centre, `c - centre`.
    u.geo = [
        (0.5 * scale - 0.5 + offset[0] - cx) as f32,
        (0.5 * scale - 0.5 + offset[1] - cy) as f32,
        (1.0 / md) as f32,
        md as f32,
    ];
    u.grid = [
        scale as f32,
        (1.0 / scale) as f32,
        first.0 as f32,
        first.1 as f32,
    ];
    let mut flat = [[0.0f32; 20]; 3];
    match model.kind() {
        WarpKind::Rectilinear {
            planes: ps,
            reciprocal,
        } => {
            u.mode = [0, u32::from(*reciprocal), 0, 0];
            for (c, &p) in planes.iter().enumerate() {
                let q = &ps[p.min(ps.len() - 1)];
                for (i, k) in q.radial.iter().enumerate() {
                    flat[c][i] = *k as f32;
                }
                flat[c][0] = (q.radial[0] - 1.0) as f32;
                flat[c][16] = q.tangential[0] as f32;
                flat[c][17] = q.tangential[1] as f32;
                flat[c][18] = q.valid_range[0] as f32;
                flat[c][19] = q.valid_range[1] as f32;
            }
        }
        WarpKind::Fisheye { planes: ps } => {
            u.mode = [1, 0, 0, 0];
            for (c, &p) in planes.iter().enumerate() {
                let k = ps[p.min(ps.len() - 1)];
                for (i, v) in k.iter().enumerate() {
                    flat[c][i] = *v as f32;
                }
                flat[c][0] = (k[0] - 1.0) as f32;
            }
        }
    }
    for (c, f) in flat.iter().enumerate() {
        for v in 0..5 {
            u.par[c * 5 + v].copy_from_slice(&f[v * 4..v * 4 + 4]);
        }
    }
    let ub = passes.uniform("warp uniform", &u)?;
    passes.dispatch(
        KernelId::Warp,
        "warp r9",
        &[
            (0, ub.binding()),
            (1, src.buf.binding()),
            (2, dst.buf.binding()),
        ],
        (
            (out.w as u32).div_ceil(GROUP),
            (out.h as u32).div_ceil(GROUP),
            1,
        ),
    )?;
    Ok(dst)
}

/// R9 for a warp on the host: uploads `src`, resamples the rectangle `out` of the cropped output of
/// `geo` and reads it back. The device counterpart of [`crate::cpu::resample::resample_lens`] for a
/// geometry from `LensGeometry::from_warp`.
///
/// # Errors
///
/// As [`encode_warp`], plus the readback's.
pub fn warp(
    ctx: &GpuContext,
    src: &RgbImage,
    geo: &LensGeometry,
    out: Rect,
) -> Result<RgbImage, GpuError> {
    let table = WarpTable::from_geometry(geo)?;
    let input = GpuImage::upload_rgb(ctx, "warp source", src)?;
    let mut passes = PassList::new(ctx, "warp");
    let img = encode_warp(
        &mut passes,
        &input,
        Rect::whole(src.width, src.height),
        &table,
        out,
    )?;
    let read = img.encode_read(&mut passes)?;
    let done = passes.submit()?.finish()?;
    let data = img.take(&done, read)?;
    Ok(RgbImage {
        width: img.width,
        height: img.height,
        place: img.place,
        data,
    })
}

/// The WGSL of the warp kernel.
pub(super) fn warp_body() -> String {
    let mut s = String::new();
    s.push_str(include_str!("../shaders/front_opaque.wgsl"));
    s.push_str(include_str!("../shaders/warp.wgsl"));
    s.push_str(&format!(
        "\n@compute @workgroup_size({GROUP}, {GROUP}, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{ warp_main(gid); }}\n"
    ));
    s
}

#[cfg(test)]
mod tests {
    use std::mem::{offset_of, size_of};

    use super::*;
    use crate::kernels::prep::tests::uniform_layout;

    #[test]
    fn the_gain_uniform_block_has_the_layout_of_its_rust_struct() {
        let (fields, span) = uniform_layout(KernelId::OpcodeGain, "pu");
        let want = [
            ("zero", offset_of!(GainU, zero)),
            ("dim", offset_of!(GainU, dim)),
            ("org", offset_of!(GainU, org)),
            ("space", offset_of!(GainU, space)),
            ("vig", offset_of!(GainU, vig)),
            ("vig2", offset_of!(GainU, vig2)),
            ("map", offset_of!(GainU, map)),
            ("mapf", offset_of!(GainU, mapf)),
            ("area", offset_of!(GainU, area)),
            ("flags", offset_of!(GainU, flags)),
            ("gains", offset_of!(GainU, gains)),
        ];
        assert_eq!(fields.len(), want.len());
        for ((name, offset), (want_name, want_offset)) in fields.iter().zip(want) {
            assert_eq!(name, want_name);
            assert_eq!(*offset as usize, want_offset, "offset of {name}");
        }
        assert_eq!(span as usize, size_of::<GainU>());
    }

    #[test]
    fn the_warp_uniform_block_has_the_layout_of_its_rust_struct() {
        let (fields, span) = uniform_layout(KernelId::Warp, "pu");
        let want = [
            ("zero", offset_of!(WarpU, zero)),
            ("src", offset_of!(WarpU, src)),
            ("out", offset_of!(WarpU, out)),
            ("dst", offset_of!(WarpU, dst)),
            ("mode", offset_of!(WarpU, mode)),
            ("geo", offset_of!(WarpU, geo)),
            ("grid", offset_of!(WarpU, grid)),
            ("par", offset_of!(WarpU, par)),
        ];
        assert_eq!(fields.len(), want.len());
        for ((name, offset), (want_name, want_offset)) in fields.iter().zip(want) {
            assert_eq!(name, want_name);
            assert_eq!(*offset as usize, want_offset, "offset of {name}");
        }
        assert_eq!(span as usize, size_of::<WarpU>());
    }
}
