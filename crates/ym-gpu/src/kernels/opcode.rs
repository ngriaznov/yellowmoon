//! The device kernels of a DNG's opcodes (`docs/38-dng-input.md` section 8.1, task DN-10): the value
//! opcodes (lists 2 and 3, `GainMap` and `FixVignetteRadial` among them) and the lens warps of R9.
//!
//! The CPU references are [`crate::cpu::opcode::OpcodeStage`] and
//! [`crate::cpu::resample::resample_lens`] over a geometry from
//! [`LensGeometry::from_warp`](crate::cpu::lens::LensGeometry::from_warp). The kernels are checked
//! against them in `tests/gpu_opcode.rs` (the stated bound is 2e-5 of white; the warp's displacement
//! is formed in `f32` from the factors minus one, a few 1e-5 of a pixel from the `f64` one). The raw
//! chain runs them (`crate::chain`: the list-2 stage after R4, R6b after the demosaic, R9).

use bytemuck::{Pod, Zeroable};

use super::grid::GridU;
use super::shader::KernelId;
use super::util::GROUP;
use crate::cpu::lens::LensGeometry;
use crate::cpu::opcode::{OpcodeStage, ValueOp};
use crate::cpu::tiling::Rect;
use crate::cpu::warp::WarpKind;
use crate::cpu::{Placement, RgbImage};
use crate::device::{GpuContext, GpuError};
use crate::image::GpuImage;
use crate::stream::PassList;

// ---------------------------------------------------------------------------------------------
// The value opcodes
// ---------------------------------------------------------------------------------------------

/// Words of one opcode in the buffer the shader reads.
const OP_WORDS: usize = 21;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StageU {
    zero: [u32; 4],
    dim: [u32; 4],
    org: [i32; 4],
    frame: [u32; 4],
    space: [f32; 4],
    gp: [f32; 4],
    ip: [f32; 4],
}

/// How the values are scaled around the opcodes: by the R4 gains of their colour
/// ([`OpcodeStage::apply_mosaic`], [`OpcodeStage::apply_rgb`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StageGains {
    /// A balanced mosaic: the gain of each photosite is the one of its colour in the frame's
    /// pattern (`position[(y & 1) * 2 + (x & 1)]`, frame coordinates).
    Mosaic([f32; 4]),
    /// The demosaiced planes: one gain per plane.
    Planes([f32; 3]),
    /// No gain (the opcodes see the values as they are).
    None,
}

impl StageGains {
    /// The gains of a mosaic whose frame pattern is `cfa` at the frame's origin.
    #[must_use]
    pub fn mosaic(cfa: crate::cpu::Cfa, g0: [f32; 3]) -> StageGains {
        let mut g = [1.0f32; 4];
        for (i, v) in g.iter_mut().enumerate() {
            let gain = g0[cfa.color_at(i & 1, i >> 1).plane()];
            *v = if gain > 0.0 { gain } else { 1.0 };
        }
        StageGains::Mosaic(g)
    }

    /// The gains of the three planes.
    #[must_use]
    pub fn planes(g0: [f32; 3]) -> StageGains {
        StageGains::Planes(g0.map(|g| if g > 0.0 { g } else { 1.0 }))
    }
}

/// A stage of value opcodes as the shader reads it: the opcodes in order, and the image they act on.
#[derive(Clone, Debug)]
pub struct StageTable {
    words: Vec<u32>,
    ops: usize,
    space: [usize; 2],
    offset: [usize; 2],
    delta_unit: f32,
}

fn bits(v: f32) -> u32 {
    v.to_bits()
}

impl StageTable {
    /// The table of `stage`: every opcode of the CPU's list, in order.
    #[must_use]
    pub fn from_stage(stage: &OpcodeStage) -> StageTable {
        let mut words: Vec<u32> = Vec::new();
        let mut headers: Vec<[u32; OP_WORDS]> = Vec::new();
        let mut data: Vec<u32> = Vec::new();
        let area_words = |a: &crate::cpu::opcode::OpArea| {
            [
                a.top,
                a.left,
                a.bottom,
                a.right,
                a.plane,
                a.planes,
                a.row_pitch.max(1),
                a.col_pitch.max(1),
            ]
        };
        for op in stage.ops() {
            let mut h = [0u32; OP_WORDS];
            let mut put_data = |vals: &mut dyn Iterator<Item = u32>, h: &mut [u32; OP_WORDS]| {
                h[9] = data.len() as u32;
                let before = data.len();
                data.extend(vals);
                h[10] = (data.len() - before) as u32;
            };
            match op {
                ValueOp::DeltaPerRow(a, d)
                | ValueOp::DeltaPerColumn(a, d)
                | ValueOp::ScalePerRow(a, d)
                | ValueOp::ScalePerColumn(a, d) => {
                    h[0] = match op {
                        ValueOp::DeltaPerRow(..) => 0,
                        ValueOp::DeltaPerColumn(..) => 1,
                        ValueOp::ScalePerRow(..) => 2,
                        _ => 3,
                    };
                    h[1..9].copy_from_slice(&area_words(a));
                    put_data(&mut d.iter().map(|v| bits(*v)), &mut h);
                }
                ValueOp::MapTable(a, t) => {
                    h[0] = 4;
                    h[1..9].copy_from_slice(&area_words(a));
                    put_data(&mut t.iter().map(|v| u32::from(*v)), &mut h);
                }
                ValueOp::MapPolynomial(a, c) => {
                    h[0] = 5;
                    h[1..9].copy_from_slice(&area_words(a));
                    put_data(&mut c.iter().map(|v| bits(*v as f32)), &mut h);
                }
                ValueOp::GainMap(m) => {
                    h[0] = 6;
                    h[1..9].copy_from_slice(&area_words(&m.area));
                    put_data(&mut m.gains.iter().map(|v| bits(*v)), &mut h);
                    h[11] = m.points_v as u32;
                    h[12] = m.points_h as u32;
                    h[13] = m.map_planes.max(1) as u32;
                    h[14] = bits(m.spacing_v as f32);
                    h[15] = bits(m.spacing_h as f32);
                    h[16] = bits(m.origin_v as f32);
                    h[17] = bits(m.origin_h as f32);
                    // A map with a zero spacing is read as one point on that axis, as the CPU does.
                    h[19] = if m.spacing_v > 0.0 {
                        m.points_v as u32
                    } else {
                        1
                    };
                    h[20] = if m.spacing_h > 0.0 {
                        m.points_h as u32
                    } else {
                        1
                    };
                }
                ValueOp::FixVignetteRadial { k, centre } => {
                    h[0] = 7;
                    let (w, hh) = (stage.space()[0] as f64, stage.space()[1] as f64);
                    let (cx, cy) = (centre[0] * w, centre[1] * hh);
                    let far = |c: f64, n: f64| c.max(n - c);
                    let md = far(cx, w).hypot(far(cy, hh));
                    for (i, v) in k.iter().enumerate() {
                        h[11 + i] = bits(*v as f32);
                    }
                    h[16] = bits(cx as f32);
                    h[17] = bits(cy as f32);
                    h[18] = bits((1.0 / (md * md)) as f32);
                }
            }
            headers.push(h);
        }
        let header_words = headers.len() * OP_WORDS;
        for mut h in headers {
            if h[0] <= 6 {
                h[9] += header_words as u32;
            }
            words.extend_from_slice(&h);
        }
        words.extend(data);
        StageTable {
            ops: stage.ops().len(),
            words,
            space: stage.space(),
            offset: stage.offset(),
            delta_unit: stage.delta_unit(),
        }
    }

    /// Whether the table has no opcode.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ops == 0
    }
}

/// Uploads the words of `table` (a storage buffer kept alive by `passes`).
fn upload_words(
    passes: &mut PassList<'_>,
    table: &StageTable,
) -> Result<std::sync::Arc<crate::pool::PooledBuffer>, GpuError> {
    let ctx = passes.context();
    let bytes: &[u8] = bytemuck::cast_slice(&table.words);
    let buf = ctx.pool().acquire(
        "opcode words",
        (bytes.len() as u64).max(16),
        crate::image::IMAGE_USAGE,
    )?;
    if !bytes.is_empty() {
        crate::stream::upload_bytes(ctx, &buf, 0, bytes)?;
    }
    Ok(passes.keep(buf))
}

/// Records the opcodes of `table` on `src` (1 plane for a mosaic, 3 for colour), in a new image of
/// the same size and placement. The image must lie in the frame of the list's image: the opcodes
/// read each pixel's position from the image's placement.
///
/// # Errors
///
/// [`GpuError::InvalidInput`] for an image with other than 1 or 3 planes; the pool's errors; shader
/// errors.
pub fn encode_stage(
    passes: &mut PassList<'_>,
    src: &GpuImage,
    table: &StageTable,
    gains: StageGains,
) -> Result<GpuImage, GpuError> {
    if src.planes != 1 && src.planes != 3 {
        return Err(GpuError::InvalidInput(format!(
            "opcode stage: the source has {} planes, not 1 or 3",
            src.planes
        )));
    }
    let ctx = passes.context();
    let dst = GpuImage::alloc(
        ctx,
        "opcode stage",
        src.width,
        src.height,
        src.planes,
        src.place,
    )?;
    let words = upload_words(passes, table)?;
    let mut u = StageU::zeroed();
    u.dim = [
        src.width as u32,
        src.height as u32,
        src.stride as u32,
        src.plane_len() as u32,
    ];
    let (wrap, gp) = match gains {
        StageGains::None => (0, [1.0; 4]),
        StageGains::Mosaic(g) => (1, g),
        StageGains::Planes(g) => (2, [g[0], g[1], g[2], 1.0]),
    };
    u.org = [
        (src.place.x0 + table.offset[0]) as i32,
        (src.place.y0 + table.offset[1]) as i32,
        src.planes as i32,
        wrap,
    ];
    u.frame = [
        src.place.x0 as u32,
        src.place.y0 as u32,
        table.ops as u32,
        0,
    ];
    u.space = [
        table.space[0] as f32,
        table.space[1] as f32,
        table.delta_unit,
        0.0,
    ];
    u.gp = gp;
    u.ip = gp.map(|g| 1.0 / g);
    let ub = passes.uniform("opcode stage uniform", &u)?;
    passes.dispatch(
        KernelId::OpcodeStage,
        "opcode stage",
        &[
            (0, ub.binding()),
            (1, src.buf.binding()),
            (2, dst.buf.binding()),
            (3, words.binding()),
        ],
        (
            (src.width as u32).div_ceil(GROUP),
            (src.height as u32).div_ceil(GROUP),
            1,
        ),
    )?;
    Ok(dst)
}

/// The opcodes on the host: uploads a planar image (`planes` of `width * height`, placed at
/// `place`), runs them and reads it back. The counterpart of [`OpcodeStage::apply_rgb`] (3 planes)
/// and [`OpcodeStage::apply_mosaic`] (1 plane); `gains` as for the CPU's `g0`.
///
/// # Errors
///
/// As [`encode_stage`], plus the readback's.
pub fn stage(
    ctx: &GpuContext,
    src: &RgbImage,
    stage: &OpcodeStage,
    gains: StageGains,
) -> Result<RgbImage, GpuError> {
    let table = StageTable::from_stage(stage);
    let input = GpuImage::upload_rgb(ctx, "opcode stage source", src)?;
    let mut passes = PassList::new(ctx, "opcode stage");
    let img = encode_stage(&mut passes, &input, &table, gains)?;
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

/// The WGSL of the opcode stage kernel.
pub(super) fn stage_body() -> String {
    let mut s = String::new();
    s.push_str(include_str!("../shaders/front_opaque.wgsl"));
    s.push_str(include_str!("../shaders/opcode_stage.wgsl"));
    s.push_str(&format!(
        "\n@compute @workgroup_size({GROUP}, {GROUP}, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{ stage_main(gid); }}\n"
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
    /// `DefaultScale` and the staggered layout of a DNG (zero for every other file).
    g: GridU,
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
        self.geometry.output_size()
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
    let grid = GridU::of(&table.geometry, src, out)?;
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
    u.g = grid;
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
    s.push_str(super::grid::WGSL);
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
    fn the_stage_uniform_block_has_the_layout_of_its_rust_struct() {
        let (fields, span) = uniform_layout(KernelId::OpcodeStage, "pu");
        let want = [
            ("zero", offset_of!(StageU, zero)),
            ("dim", offset_of!(StageU, dim)),
            ("org", offset_of!(StageU, org)),
            ("frame", offset_of!(StageU, frame)),
            ("space", offset_of!(StageU, space)),
            ("gp", offset_of!(StageU, gp)),
            ("ip", offset_of!(StageU, ip)),
        ];
        assert_eq!(fields.len(), want.len());
        for ((name, offset), (want_name, want_offset)) in fields.iter().zip(want) {
            assert_eq!(name, want_name);
            assert_eq!(*offset as usize, want_offset, "offset of {name}");
        }
        assert_eq!(span as usize, size_of::<StageU>());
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
            ("g", offset_of!(WarpU, g)),
        ];
        assert_eq!(fields.len(), want.len());
        for ((name, offset), (want_name, want_offset)) in fields.iter().zip(want) {
            assert_eq!(name, want_name);
            assert_eq!(*offset as usize, want_offset, "offset of {name}");
        }
        assert_eq!(span as usize, size_of::<WarpU>());
    }
}
