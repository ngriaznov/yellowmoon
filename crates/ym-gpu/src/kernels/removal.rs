//! The Object Removal node on the device (`docs/37-object-removal.md` sections 4.5 and 7, `docs/17-gpu.md`, OR-13): the kernel
//! `removal.wgsl`, its host side and the CPU twin the tests hold it to.
//!
//! **What runs where.** The CPU reference ([`ym_color::removal`] with [`ym_color::removal::geo`]) is not a gather in render pixels:
//! it samples the node's input into the *analysis* pixels the pieces were made in, runs the maths there, and carries the output
//! and the weight back to the render's pixels. The device does the same, in the same order, in f32:
//!
//! 1. **RESAMPLE**: the node's input (a [`GpuImage`], render pixels) into the analysis picture `I` of the cluster's window. The
//!    **gather plane** (the render place of each analysis pixel) is made on the CPU in f64, snapped as the reference snaps it, and
//!    uploaded as an f32 pair relative to the read area's corner ([`gather_plane`]); the kernel reads it, so a pixel at a whole place
//!    is the input pixel itself, bit for bit, and the plane is the same for every render at the same geometry (it is kept with the
//!    rest of the cluster's static data, [`ClusterData`]).
//! 2. **The reduction pass**, per piece in the apply order: the rim mismatch `delta_k` (a fixed-order sum over the rim sample's
//!    band), the membrane `N(u)` on the tone grid, and the grain (`ym_color::removal::noise`): the sums of the 5 x 5 high-pass of
//!    each block of the rim band and of the base (one thread a block), then one workgroup that places the ramp over the blocks'
//!    energies, adds up their covariances in a fixed order and takes the root of the difference. Which blocks there are comes
//!    from the geometry and is uploaded; nothing is read back.
//! 3. **FILL**: per pixel of the piece's box the weight `w`, the base (the gather of `I` at `p + o`, or the content grid of a
//!    Fill), `delta` (the tone grid's bilinear), the grain from the integer hash and the blend `O = O + w (f - O)`; the composed
//!    weight `W = w + W' - W' w` goes in a plane of its own.
//! 4. **CARRY**: `O` and `W` back to the render's pixels (a bilinear read, or the mean of `n x n` taps where a render pixel spans
//!    several analysis pixels) and `F = V + (O - I) / W` where `W` is below 1. The **carry plane** (the analysis place of each render
//!    pixel, an f32 pair relative to the window's corner) is made on the CPU in f64 as the gather plane is ([`carry_plane`]).
//!
//! A thin piece on the diffusion path (`Base::Diffuse`) has its base made on the CPU from the node's actual input, as the reference
//! does: the cluster's analysis picture is read back once (`PassList::read_now`), the caller's closure makes the content grid
//! ([`DiffuseFn`]) and it is uploaded into the piece's scratch before its FILL. That is one submission and one wait for a cluster
//! that has such a piece, and none for any other.
//!
//! A Fill's content is in the kept data as it was made, at 0 EV and ungraded. An exposure move alone is made in the shader
//! ([`ClusterIo::reexposure`]). Where nodes before the removal grade the content, the caller makes the moved contents on the CPU
//! with the chain's own code ([`ClusterIo::contents`]); they are uploaded after the scratch and read as a diffusion's are.
//!
//! **The twin and the bounds.** The reduction's sums are f32 with the order fixed (blocks of 32 in the rim, a 256-lane tree in the
//! statistics); `tests/gpu_removal.rs` holds every pass to the reference and states the measured error of each. The grain's integer
//! sum `S` (`ym_color::removal::grain::uniform_sum`) is the same integers on the device; `z` is one f32 scale of it.
//!
//! **Bindings.** One uniform and six storage buffers (the colour kernel is not touched): see the header of the shader.

use std::collections::BTreeMap;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use ym_color::removal::geo::Geometry;
use ym_color::removal::noise;
use ym_color::removal::reexpose::Reexposure;
use ym_color::removal::{Base, C_MAX_CODES, Picture, PieceAnalysis, READ_GROW_PX, Window};

use super::shader::KernelId;
use super::util::{GROUP, STORAGE_OUT, storage_buffer};
use crate::cpu::Placement;
use crate::device::{GpuContext, GpuError};
use crate::image::GpuImage;
use crate::pool::PooledBuffer;
use crate::stream::{PassList, upload_bytes};

const OP_RESAMPLE: u32 = 0;
const OP_RIM: u32 = 1;
const OP_MEMBRANE: u32 = 2;
const OP_NOISE_BLOCKS: u32 = 3;
const OP_NOISE_COV: u32 = 4;
const OP_FILL: u32 = 6;
const OP_CARRY: u32 = 7;
const OP_NOISE: u32 = 8;
const OP_PLACE: u32 = 9;
const OP_RIM_CAP: u32 = 10;

const BASE_HEAL: i32 = 0;
const BASE_FILL: i32 = 1;
const BASE_FILL_DYN: i32 = 2;

/// Threads along a linear dispatch's workgroup (`RM_GROUP` in the shader).
const LINEAR: usize = 256;

/// The uniform block of `removal.wgsl` (`RU`), 288 bytes.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RemovalU {
    /// x: the op.
    op: [u32; 4],
    /// The integer slots (see the shader's header).
    i: [[i32; 4]; 12],
    /// The float slots.
    f: [[f32; 4]; 5],
}

impl RemovalU {
    fn new(op: u32) -> Self {
        let mut u = Self::zeroed();
        u.op[0] = op;
        u
    }
}

/// The slots `f[2]` to `f[4]` of the move of a content to the render's exposure (`Reexposure`): zeros for none.
fn exposure_slots(to: Option<&Reexposure>) -> [[f32; 4]; 3] {
    let Some(to) = to else {
        return [[0.0; 4]; 3];
    };
    let range = |r: &ym_color::tone::HighlightRange| {
        [r.knee_stops, r.clip_stops, r.expansion_stops, r.cap_stops].map(|v| v as f32)
    };
    [
        [
            to.stops as f32,
            to.gate.from() as f32,
            to.gate.inv_span() as f32,
            0.0,
        ],
        range(&to.from),
        range(&to.to),
    ]
}

/// The reach of the snapping of a place that is a whole number on paper (`ym_color::removal::geo`'s own).
fn snap(v: f64) -> f64 {
    let r = v.round();
    if (v - r).abs() < 1e-6 { r } else { v }
}

/// The **gather plane**: for each pixel of the analysis window `aw` (reading order), the place in the render's picture it reads, in
/// pixels relative to `read_origin` (the corner of the read area), snapped as the reference snaps it. Made in f64, stored as f32: a
/// whole place is exact, and any place is within half an f32 step of a value below the read area's size.
#[must_use]
pub fn gather_plane(aw: Window, read_origin: (i64, i64), geo: &dyn Geometry) -> Vec<[f32; 2]> {
    let mut out = Vec::with_capacity(aw.len());
    for y in aw.y..aw.y1() {
        for x in aw.x..aw.x1() {
            let (rx, ry) = geo.to_render(x as f64, y as f64);
            out.push([
                (snap(rx) - read_origin.0 as f64) as f32,
                (snap(ry) - read_origin.1 as f64) as f32,
            ]);
        }
    }
    out
}

/// The **carry plane**: for each pixel of the render area `out` (reading order), the analysis place it covers, relative to the corner
/// of the analysis window `aw`, snapped as the reference snaps it.
#[must_use]
pub fn carry_plane(out: Window, aw: Window, geo: &dyn Geometry) -> Vec<[f32; 2]> {
    let mut v = Vec::with_capacity(out.len());
    for y in out.y..out.y1() {
        for x in out.x..out.x1() {
            let (qx, qy) = geo.to_analysis(x as f64, y as f64);
            v.push([
                (snap(qx) - aw.x as f64) as f32,
                (snap(qy) - aw.y as f64) as f32,
            ]);
        }
    }
    v
}

/// One piece of a cluster as the kernel takes it.
#[derive(Debug, Clone, Copy)]
pub struct PieceDesc<'a> {
    /// The piece as the analysis made it.
    pub analysis: &'a PieceAnalysis,
    /// The edge ramp's width in analysis pixels, the 1.5 output pixel floor applied (`PieceRun::edge_px`).
    pub edge_px: f64,
    /// The removal's noise seed.
    pub seed: u32,
    /// `Render::unbounded_grain`.
    pub unbounded_grain: bool,
}

/// What a diffusion path's closure makes of the cluster's analysis picture: the content grid's cells (`3 * w * h` floats, reading
/// order, over the window [`diffuse_window`] gives) of piece `index`, or `None` where the reference would run the piece as a Heal.
pub type DiffuseFn<'a> = dyn Fn(usize, &Picture) -> Option<Vec<f32>> + 'a;

/// The box of the content a diffusion path's closure makes for `piece`: the mask's box grown by the read margin.
#[must_use]
pub fn diffuse_window(piece: &PieceAnalysis) -> Window {
    let m = piece.mask.window;
    let g = READ_GROW_PX;
    Window::new(m.x - g, m.y - g, m.w + 2 * g as usize, m.h + 2 * g as usize)
}

/// The floats of one block's record (`NB_FLOATS` of the shader).
const BLOCK_FLOATS: usize = 14;

/// The blocks of the noise measure that hold `pixels` (given in reading order), in reading order of the blocks: per block its
/// first pixel and a bit per pixel, four words. Returns where they start and how many there are. Only the geometry is in them.
fn push_blocks(ints: &mut Vec<u8>, pixels: impl Iterator<Item = (i64, i64)>) -> (u32, u32) {
    let mut blocks: BTreeMap<(i64, i64), u64> = BTreeMap::new();
    for (x, y) in pixels {
        let bit = y.rem_euclid(noise::BLOCK) * noise::BLOCK + x.rem_euclid(noise::BLOCK);
        *blocks
            .entry((y.div_euclid(noise::BLOCK), x.div_euclid(noise::BLOCK)))
            .or_default() |= 1u64 << bit;
    }
    let start = (ints.len() / 4) as u32;
    let count = blocks.len() as u32;
    for ((by, bx), bits) in blocks {
        for word in [
            (bx * noise::BLOCK) as u32,
            (by * noise::BLOCK) as u32,
            bits as u32,
            (bits >> 32) as u32,
        ] {
            push_u32(ints, word);
        }
    }
    (start, count)
}

/// A content grid's place in the lists: the offset in `rm_flts`, its origin and step, and its size.
type ContentAt = (u32, [f64; 2], [f64; 2], u32, u32);

/// Where a piece's static data is and how big its scratch is.
#[derive(Debug, Clone)]
struct PieceLay {
    mask: Window,
    diffuse: bool,
    edge_px: f32,
    /// [`PieceAnalysis::grain_share`].
    grain_share: f32,
    seed: u32,
    // rm_ints
    cells_at: u32,
    offs: Option<(u32, Window)>,
    rim_n: u32,
    rim_at: u32,
    bands_at: u32,
    /// The blocks of the noise measure, `(first word in `rm_ints`, their number)`: the rim band's, then the base's.
    blocks: [(u32, u32); 2],
    // rm_flts
    dist_at: u32,
    nodes: (u32, u32),
    weights_at: u32,
    content: Option<ContentAt>,
    // rm_out
    delta_at: u32,
    raw_at: u32,
    grid_at: u32,
    grain_at: u32,
    keep_at: u32,
    record_at: u32,
    dyn_at: u32,
    dyn_window: Window,
}

/// The static data of a cluster: its pieces' cells, distances, offsets, rim samples, bands and tone weights, the gather and the carry
/// plane, uploaded once and kept for as long as the geometry and the analysis do not change.
#[derive(Debug)]
pub struct ClusterData {
    aw: Window,
    out: (usize, usize),
    ints: PooledBuffer,
    flts: PooledBuffer,
    gather_at: u32,
    carry_at: u32,
    pieces: Vec<PieceLay>,
    scratch_floats: usize,
}

fn push_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn push_f32(v: &mut Vec<u8>, x: f32) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn at(bytes: &[u8]) -> u32 {
    (bytes.len() / 4) as u32
}

impl ClusterData {
    /// Packs and uploads the static data of a cluster.
    ///
    /// `gather` is [`gather_plane`] over `aw` (empty for a cluster with no input: weights alone), `carry` is [`carry_plane`] over an
    /// output area of `out` pixels.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] for an empty window or a plane that does not match its area, a piece whose rim samples and tone
    /// weights disagree, or data that does not fit a 32-bit index; the pool's errors.
    pub fn new(
        ctx: &GpuContext,
        aw: Window,
        pieces: &[PieceDesc<'_>],
        gather: &[[f32; 2]],
        carry: &[[f32; 2]],
        out: (usize, usize),
    ) -> Result<Self, GpuError> {
        if aw.is_empty() || out.0 == 0 || out.1 == 0 {
            return Err(GpuError::InvalidInput(
                "a removal cluster over an empty window".to_owned(),
            ));
        }
        if !(gather.is_empty() || gather.len() == aw.len()) || carry.len() != out.0 * out.1 {
            return Err(GpuError::InvalidInput(
                "the gather or the carry plane does not match its area".to_owned(),
            ));
        }
        let mut ints: Vec<u8> = Vec::new();
        let mut flts: Vec<u8> = Vec::new();
        let gather_at = at(&flts);
        for p in gather {
            push_f32(&mut flts, p[0]);
            push_f32(&mut flts, p[1]);
        }
        let carry_at = at(&flts);
        for p in carry {
            push_f32(&mut flts, p[0]);
            push_f32(&mut flts, p[1]);
        }
        let mut lays = Vec::with_capacity(pieces.len());
        let mut scratch = 4 * aw.len();
        for d in pieces {
            let a = d.analysis;
            let mask = a.mask.window;
            if a.rim.len() != a.tone.rim_count() {
                return Err(GpuError::InvalidInput(format!(
                    "a piece with {} rim samples and {} tone weights a node",
                    a.rim.len(),
                    a.tone.rim_count()
                )));
            }
            // The cells, four to a word.
            let cells_at = at(&ints);
            for chunk in a.mask.cells().chunks(4) {
                let mut w = 0u32;
                for (i, &c) in chunk.iter().enumerate() {
                    w |= u32::from(c) << (8 * i);
                }
                push_u32(&mut ints, w);
            }
            let dist_at = at(&flts);
            for &x in a.mask.distances() {
                push_f32(&mut flts, x);
            }
            // The offsets: two i16 in a word.
            let offs = a.offsets().map(|f| {
                let o = at(&ints);
                for v in f.values() {
                    push_u32(
                        &mut ints,
                        u32::from(v[0] as u16) | (u32::from(v[1] as u16) << 16),
                    );
                }
                (o, f.window)
            });
            // The rim samples, then their bands, then the union of the bands.
            let rim_at = at(&ints);
            let mut start = 0u32;
            for s in &a.rim {
                let o = a.offsets().map_or([0, 0], |f| f.get(s.pos[0], s.pos[1]));
                push_u32(&mut ints, s.pos[0] as i32 as u32);
                push_u32(&mut ints, s.pos[1] as i32 as u32);
                push_u32(&mut ints, start);
                push_u32(&mut ints, s.band.len() as u32);
                push_u32(&mut ints, i32::from(o[0]) as u32);
                push_u32(&mut ints, i32::from(o[1]) as u32);
                start += s.band.len() as u32;
            }
            let bands_at = at(&ints);
            for s in &a.rim {
                for p in &s.band {
                    push_u32(&mut ints, p[0] as u32);
                    push_u32(&mut ints, p[1] as u32);
                }
            }
            // The blocks of the noise measure: the rim band's pixels, then those of `H_d` for the base.
            let rim_blocks = push_blocks(
                &mut ints,
                a.rim_band
                    .iter()
                    .map(|p| (i64::from(p[0]), i64::from(p[1]))),
            );
            let w = a.mask.window;
            let base_blocks = push_blocks(
                &mut ints,
                (w.y..w.y1())
                    .flat_map(|y| (w.x..w.x1()).map(move |x| (x, y)))
                    .filter(|&(x, y)| a.mask.in_filled(x, y)),
            );
            let blocks = [rim_blocks, base_blocks];
            // The tone weights, narrowed to f32.
            let (nx, ny) = (a.tone.nx(), a.tone.ny());
            let weights_at = at(&flts);
            for j in 0..ny {
                for i in 0..nx {
                    for &l in a.tone.weights_at(i, j) {
                        push_f32(&mut flts, l as f32);
                    }
                }
            }
            let diffuse = matches!(a.base, Base::Diffuse { .. });
            let content = match &a.base {
                Base::Fill { content, .. } => {
                    let c = at(&flts);
                    for &x in content.data() {
                        push_f32(&mut flts, x);
                    }
                    Some((
                        c,
                        content.origin,
                        content.extent,
                        content.width as u32,
                        content.height as u32,
                    ))
                }
                _ => None,
            };
            // The scratch.
            let k = a.rim.len();
            let delta_at = scratch;
            scratch += 3 * k.max(1);
            let raw_at = scratch;
            scratch += 4 * k.max(1);
            let grid_at = scratch;
            scratch += 3 * nx * ny;
            let grain_at = scratch;
            scratch += 9;
            let keep_at = scratch;
            scratch += 6;
            let record_at = scratch;
            scratch += BLOCK_FLOATS * blocks[0].1.max(blocks[1].1).max(1) as usize;
            let dyn_window = diffuse_window(a);
            let dyn_at = scratch;
            if diffuse {
                scratch += 3 * dyn_window.len();
            }
            lays.push(PieceLay {
                mask,
                diffuse,
                edge_px: d.edge_px as f32,
                grain_share: if d.unbounded_grain {
                    1.0
                } else {
                    a.grain_share as f32
                },
                seed: d.seed,
                cells_at,
                offs,
                rim_n: k as u32,
                rim_at,
                bands_at,
                blocks,
                dist_at,
                nodes: (nx as u32, ny as u32),
                weights_at,
                content,
                delta_at: delta_at as u32,
                raw_at: raw_at as u32,
                grid_at: grid_at as u32,
                grain_at: grain_at as u32,
                keep_at: keep_at as u32,
                record_at: record_at as u32,
                dyn_at: dyn_at as u32,
                dyn_window,
            });
        }
        if ints.len() / 4 >= u32::MAX as usize / 2
            || flts.len() / 4 >= u32::MAX as usize / 2
            || scratch >= u32::MAX as usize / 2
        {
            return Err(GpuError::InvalidInput(
                "a removal cluster does not fit a 32-bit index".to_owned(),
            ));
        }
        Ok(Self {
            aw,
            out,
            ints: storage_buffer(ctx, "removal ints", &ints)?,
            flts: storage_buffer(ctx, "removal floats", &flts)?,
            gather_at,
            carry_at,
            pieces: lays,
            scratch_floats: scratch,
        })
    }

    /// The analysis window the cluster works over.
    #[must_use]
    pub fn window(&self) -> Window {
        self.aw
    }

    /// Bytes the static buffers hold.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.ints.size() + self.flts.size()
    }

    /// Bytes of the largest buffer a run of the cluster binds (to compare with the device's storage binding).
    #[must_use]
    pub fn max_binding_bytes(&self, with_input: bool) -> u64 {
        let planes = 4 * self.aw.len() as u64 * 4;
        let scratch = self.scratch_floats as u64 * 4;
        let res = GpuImage::buffer_bytes(self.out.0, self.out.1, 4);
        let _ = with_input;
        planes
            .max(scratch)
            .max(res)
            .max(self.ints.size())
            .max(self.flts.size())
    }
}

/// What a run of a cluster reads of the world and how it is read.
#[derive(Debug, Clone, Copy)]
pub struct ClusterIo<'a> {
    /// The node's input (planar f32, three planes), or `None` for a cluster that makes its weights alone.
    pub src: Option<&'a GpuImage>,
    /// The read area inside `src`: first column, first row, width, height.
    pub read: (usize, usize, usize, usize),
    /// The output area's first pixel inside the read area (the area it is cut from may start before it).
    pub out_origin: (i32, i32),
    /// How many analysis pixels a render pixel spans along a side (`Geometry::analysis_per_render`).
    pub per_render: f64,
    /// A plan that ends at the node's key: `W` alone, `F` is 0.
    pub weights_only: bool,
    /// What brings a Fill's content to the render's Input exposure (`ym_color::removal::reexpose`); `None` at 0 EV.
    pub reexposure: Option<Reexposure>,
    /// The Fill contents of this render where nodes grade them, one for each piece in the apply order; a piece with none
    /// (and every piece of an empty list) reads the content of the cluster's kept data.
    pub contents: &'a [Option<Vec<f32>>],
}

/// A cluster's picture over its output area: `F` (three planes) and `W` (a fourth), 0 where the cluster has no weight. Planar f32 like
/// a [`GpuImage`], held by an [`Arc`] so that a render's tiles can copy from it after the list that made it has gone.
#[derive(Debug)]
pub struct ClusterPicture {
    /// The buffer.
    pub buf: Arc<PooledBuffer>,
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Samples a row of a plane.
    pub stride: usize,
    /// Samples a plane.
    pub plane_len: usize,
}

impl ClusterPicture {
    /// Bytes of the buffer's content.
    #[must_use]
    pub fn byte_len(&self) -> u64 {
        4 * self.plane_len as u64 * 4
    }

    /// The four planes dense, from the bytes of a readback of [`ClusterPicture::byte_len`] bytes.
    #[must_use]
    pub fn unpack(&self, bytes: &[u8]) -> Vec<f32> {
        let all: &[f32] = &bytemuck::pod_collect_to_vec::<u8, f32>(bytes);
        let mut out = Vec::with_capacity(4 * self.width * self.height);
        for c in 0..4 {
            for y in 0..self.height {
                let at = c * self.plane_len + y * self.stride;
                out.extend_from_slice(&all[at..at + self.width]);
            }
        }
        out
    }
}

/// The picture a render's first tile of a cluster made, kept for the tiles after it (the way a Face Refinement region's is,
/// [`super::face::KeptRegion`]): a cluster is made whole, once a render, and a tile copies the part it needs. A fresh slot for each
/// render; a slot is never shared by two renders, whose inputs may differ.
#[derive(Debug, Default)]
pub struct KeptCluster {
    picture: std::sync::Mutex<Option<Arc<ClusterPicture>>>,
}

impl KeptCluster {
    /// An empty slot.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// The picture a list that was submitted made, if any.
    #[must_use]
    pub fn get(&self) -> Option<Arc<ClusterPicture>> {
        self.picture
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn keep(&self, picture: Arc<ClusterPicture>) {
        *self
            .picture
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(picture);
    }
}

/// What a run leaves: the cluster's picture over the render's pixels and the buffers of the passes, for the tests.
#[derive(Debug)]
pub struct ClusterRun {
    /// `F` and `W` over the output area.
    pub res: Arc<ClusterPicture>,
    /// The output `O` (three planes of the window), the composed weight (a fourth) and the scratch.
    pub work: Arc<PooledBuffer>,
    /// The analysis picture `I` (three planes of the window).
    pub pic: Arc<PooledBuffer>,
}

/// The buffers every pass of a cluster binds, but the uniform.
struct Binds<'a> {
    src: &'a PooledBuffer,
    pic: &'a PooledBuffer,
    work: &'a PooledBuffer,
    data: &'a ClusterData,
    res: &'a PooledBuffer,
}

impl<'a> Binds<'a> {
    fn entries<'b>(&'b self, ub: &'b PooledBuffer) -> [(u32, wgpu::BindingResource<'b>); 7] {
        [
            (0, ub.binding()),
            (1, self.src.binding()),
            (2, self.pic.binding()),
            (3, self.work.binding()),
            (4, self.data.ints.binding()),
            (5, self.data.flts.binding()),
            (6, self.res.binding()),
        ]
    }
}

fn ru_window(u: &mut RemovalU, aw: Window) {
    u.i[0] = [aw.x as i32, aw.y as i32, aw.w as i32, aw.h as i32];
}

fn groups_2d(w: usize, h: usize) -> (u32, u32, u32) {
    ((w as u32).div_ceil(GROUP), (h as u32).div_ceil(GROUP), 1)
}

/// Records the passes of a cluster. `diffuse` makes the content of a piece on the diffusion path (see [`DiffuseFn`]); without it such
/// a piece is run as a Heal, as the reference does for a piece whose fill cannot be made.
///
/// # Errors
///
/// [`GpuError::InvalidInput`] for an input that is not three planes or a read area outside it; shader, pool and readback errors.
pub fn encode_cluster(
    passes: &mut PassList<'_>,
    data: &ClusterData,
    io: &ClusterIo<'_>,
    diffuse: Option<&DiffuseFn<'_>>,
) -> Result<ClusterRun, GpuError> {
    let ctx = passes.context();
    let aw = data.aw;
    let plane = aw.len();
    let (ow, oh) = data.out;
    if let Some(src) = io.src {
        let (x0, y0, w, h) = io.read;
        if src.planes != 3 && src.planes != 4 && src.planes != 6 {
            return Err(GpuError::InvalidInput(format!(
                "the removal's input has {} planes",
                src.planes
            )));
        }
        if w == 0 || h == 0 || x0 + w > src.width || y0 + h > src.height {
            return Err(GpuError::InvalidInput(format!(
                "the removal reads {w} x {h} at ({x0}, {y0}) of a {} x {} input",
                src.width, src.height
            )));
        }
    }
    let dummy = if io.src.is_none() {
        Some(passes.keep(storage_buffer(ctx, "removal no input", &[0u8; 16])?))
    } else {
        None
    };
    let (src_buf, src_stride, src_plane): (&PooledBuffer, i32, i32) = match (io.src, &dummy) {
        (Some(s), _) => (&s.buf, s.stride as i32, s.plane_len() as i32),
        (None, Some(d)) => (d, 0, 0),
        (None, None) => {
            return Err(GpuError::InvalidInput(
                "the removal has neither an input nor its stand-in".to_owned(),
            ));
        }
    };
    let (rx0, ry0, rw, rh) = if io.src.is_some() {
        io.read
    } else {
        (0, 0, 1, 1)
    };
    let pic = passes.keep(ctx.pool().acquire(
        "removal picture",
        (3 * plane as u64 * 4).max(4),
        STORAGE_OUT,
    )?);
    // The render's own contents go after the scratch.
    let moved_floats: usize = io.contents.iter().flatten().map(Vec::len).sum();
    let mut moved_at = data.scratch_floats;
    let work = passes.keep(ctx.pool().acquire(
        "removal work",
        ((data.scratch_floats + moved_floats) as u64 * 4).max(4),
        STORAGE_OUT.union(wgpu::BufferUsages::COPY_DST),
    )?);
    let res = GpuImage::alloc(ctx, "removal result", ow, oh, 4, Placement::whole(ow, oh))?;
    let binds = Binds {
        src: src_buf,
        pic: &pic,
        work: &work,
        data,
        res: &res.buf,
    };
    // RESAMPLE
    let mut u = RemovalU::new(OP_RESAMPLE);
    ru_window(&mut u, aw);
    u.i[2] = [rw as i32, rh as i32, rx0 as i32, ry0 as i32];
    u.i[3] = [
        src_stride,
        src_plane,
        data.gather_at as i32,
        i32::from(io.src.is_none()),
    ];
    let ub = passes.uniform("removal resample", &u)?;
    passes.dispatch(
        KernelId::Removal,
        "removal resample",
        &binds.entries(&ub),
        groups_2d(aw.w, aw.h),
    )?;
    // The pieces, in the apply order.
    let mut picture: Option<Picture> = None;
    for (index, p) in data.pieces.iter().enumerate() {
        let mut base = match &p.content {
            Some(_) => BASE_FILL,
            None => BASE_HEAL,
        };
        let mut content = p.content;
        let mut content_at = content.map_or(0, |c| c.0 as i32);
        if let Some(c) = content
            && let Some(Some(cells)) = io.contents.get(index)
        {
            if cells.len() != 3 * c.3 as usize * c.4 as usize {
                return Err(GpuError::InvalidInput(format!(
                    "a moved content of {} floats for a {} x {} grid",
                    cells.len(),
                    c.3,
                    c.4
                )));
            }
            upload_bytes(ctx, &work, moved_at as u64 * 4, bytemuck::cast_slice(cells))?;
            base = BASE_FILL_DYN;
            content_at = moved_at as i32;
            moved_at += cells.len();
        }
        if p.diffuse
            && let Some(make) = diffuse
            && io.src.is_some()
            && !io.weights_only
        {
            if picture.is_none() {
                let bytes = passes.read_now(&pic, 0, 3 * plane as u64 * 4)?;
                let f: &[f32] = bytemuck::cast_slice(&bytes);
                let cells: Vec<[f64; 3]> = (0..plane)
                    .map(|i| {
                        [
                            f64::from(f[i]),
                            f64::from(f[i + plane]),
                            f64::from(f[i + 2 * plane]),
                        ]
                    })
                    .collect();
                picture = Picture::new(aw, cells).ok();
            }
            if let Some(pic_cpu) = &picture
                && let Some(cells) = make(index, pic_cpu)
                && cells.len() == 3 * p.dyn_window.len()
            {
                upload_bytes(
                    ctx,
                    &work,
                    u64::from(p.dyn_at) * 4,
                    bytemuck::cast_slice(&cells),
                )?;
                base = BASE_FILL_DYN;
                content_at = p.dyn_at as i32;
                content = Some((
                    0,
                    [p.dyn_window.x as f64 - 0.5, p.dyn_window.y as f64 - 0.5],
                    [p.dyn_window.w as f64, p.dyn_window.h as f64],
                    p.dyn_window.w as u32,
                    p.dyn_window.h as u32,
                ));
            }
        }
        let mut u = RemovalU::new(OP_FILL);
        ru_window(&mut u, aw);
        u.i[1] = [
            p.delta_at as i32,
            p.grid_at as i32,
            p.grain_at as i32,
            p.raw_at as i32,
        ];
        u.i[2] = [
            p.mask.x as i32,
            p.mask.y as i32,
            p.mask.w as i32,
            p.mask.h as i32,
        ];
        u.i[3] = [p.cells_at as i32, p.dist_at as i32, base, 0];
        let (offs_at, offs_win) = p.offs.unwrap_or((0, Window::new(0, 0, 0, 0)));
        u.i[4] = [
            offs_at as i32,
            offs_win.x as i32,
            offs_win.y as i32,
            offs_win.w as i32,
        ];
        u.i[5] = [
            offs_win.h as i32,
            p.rim_n as i32,
            p.rim_at as i32,
            p.bands_at as i32,
        ];
        let (c_origin, c_extent, cw, ch) =
            content.map_or(([0.0; 2], [1.0; 2], 0, 0), |c| (c.1, c.2, c.3, c.4));
        u.i[6] = [content_at, cw as i32, ch as i32, 0];
        u.i[7] = [p.nodes.0 as i32, p.nodes.1 as i32, p.weights_at as i32, 0];
        u.i[8] = [0, 0, p.record_at as i32, p.keep_at as i32];
        u.i[9] = [p.seed as i32, 0, i32::from(io.weights_only), 0];
        u.f[0] = [p.edge_px, C_MAX_CODES as f32, p.grain_share, 0.0];
        u.f[2..].copy_from_slice(&exposure_slots(io.reexposure.as_ref()));
        u.f[1] = [
            c_origin[0] as f32,
            c_origin[1] as f32,
            c_extent[0] as f32,
            c_extent[1] as f32,
        ];
        if !io.weights_only {
            // RIM
            let mut r = u;
            r.op[0] = OP_RIM;
            let n = (p.rim_n as usize).div_ceil(LINEAR).max(1) as u32;
            r.i[11] = [n as i32, 0, 0, 0];
            let ub = passes.uniform("removal rim", &r)?;
            passes.dispatch(
                KernelId::Removal,
                "removal rim",
                &binds.entries(&ub),
                (n, 1, 1),
            )?;
            // The cap and the samples without a band.
            let mut c = r;
            c.op[0] = OP_RIM_CAP;
            let ub = passes.uniform("removal rim cap", &c)?;
            passes.dispatch(
                KernelId::Removal,
                "removal rim cap",
                &binds.entries(&ub),
                (n, 1, 1),
            )?;
            // MEMBRANE
            let mut m = u;
            m.op[0] = OP_MEMBRANE;
            let nodes = (p.nodes.0 * p.nodes.1) as usize;
            let n = nodes.div_ceil(LINEAR).max(1) as u32;
            m.i[11] = [n as i32, 0, 0, 0];
            let ub = passes.uniform("removal membrane", &m)?;
            passes.dispatch(
                KernelId::Removal,
                "removal membrane",
                &binds.entries(&ub),
                (n, 1, 1),
            )?;
            // The noise: the rim band (list 0), then the base (list 1), each its blocks' sums and then one workgroup's
            // choice among them.
            for (list, &(at, n)) in p.blocks.iter().enumerate() {
                let mut s = u;
                s.i[8][0] = at as i32;
                s.i[8][1] = n as i32;
                s.i[9][1] = list as i32;
                let groups = (n as usize).div_ceil(LINEAR).max(1) as u32;
                for (op, label, groups) in [
                    (OP_NOISE_BLOCKS, "removal noise blocks", groups),
                    (OP_NOISE_COV, "removal noise covariance", 1),
                ] {
                    s.op[0] = op;
                    s.i[11] = [groups as i32, 0, 0, 0];
                    let ub = passes.uniform(label, &s)?;
                    passes.dispatch(
                        KernelId::Removal,
                        label,
                        &binds.entries(&ub),
                        (groups, 1, 1),
                    )?;
                }
            }
        }
        u.op[0] = OP_FILL;
        let ub = passes.uniform("removal fill", &u)?;
        passes.dispatch(
            KernelId::Removal,
            "removal fill",
            &binds.entries(&ub),
            groups_2d(p.mask.w, p.mask.h),
        )?;
    }
    // CARRY
    let mut u = RemovalU::new(OP_CARRY);
    ru_window(&mut u, aw);
    u.i[2] = [ow as i32, oh as i32, 0, 0];
    let r = io.per_render;
    let taps = if r > 1.0 + 1e-9 {
        (r.ceil() as i32).clamp(1, 8)
    } else {
        0
    };
    u.i[3] = [
        res.stride as i32,
        res.plane_len() as i32,
        data.carry_at as i32,
        taps,
    ];
    u.i[4] = [rw as i32, rh as i32, rx0 as i32, ry0 as i32];
    u.i[9] = [0, 0, i32::from(io.weights_only), 0];
    u.i[10] = [src_stride, src_plane, io.out_origin.0, io.out_origin.1];
    u.f[0] = [r as f32, 0.0, 0.0, 0.0];
    let ub = passes.uniform("removal carry", &u)?;
    passes.dispatch(
        KernelId::Removal,
        "removal carry",
        &binds.entries(&ub),
        groups_2d(ow, oh),
    )?;
    let GpuImage {
        buf,
        width,
        height,
        stride,
        ..
    } = res;
    let res = Arc::new(ClusterPicture {
        buf: passes.keep(buf),
        width,
        height,
        stride,
        plane_len: stride * height,
    });
    Ok(ClusterRun { res, work, pic })
}

/// Makes a cluster's picture and, when `kept` is given, keeps it there once the list has been submitted.
///
/// # Errors
///
/// As [`encode_cluster`].
pub fn make_cluster(
    passes: &mut PassList<'_>,
    data: &ClusterData,
    io: &ClusterIo<'_>,
    diffuse: Option<&DiffuseFn<'_>>,
    kept: Option<&Arc<KeptCluster>>,
) -> Result<Arc<ClusterPicture>, GpuError> {
    let run = encode_cluster(passes, data, io, diffuse)?;
    if let Some(kept) = kept {
        let (kept, picture) = (Arc::clone(kept), Arc::clone(&run.res));
        passes.on_submit(move || kept.keep(picture));
    }
    Ok(run.res)
}

/// Copies the rectangle `rect` of a cluster's picture into a tile's picture of the node, with the rectangle's first pixel at `at`:
/// `F` into `picture` (three planes) and `W` into `weight` (one plane). A pixel with no weight is not written (the tile's picture
/// is zero there).
///
/// # Errors
///
/// [`GpuError::InvalidInput`] for a rectangle outside the cluster's picture or the destination, or a destination of the wrong planes;
/// the pool's and the passes' errors.
pub fn place_cluster(
    passes: &mut PassList<'_>,
    cluster: &Arc<ClusterPicture>,
    rect: crate::cpu::tiling::Rect,
    (picture, weight): (&GpuImage, &GpuImage),
    at: (usize, usize),
) -> Result<(), GpuError> {
    if rect.is_empty()
        || rect.x1() > cluster.width
        || rect.y1() > cluster.height
        || picture.planes != 3
        || weight.planes != 1
        || at.0 + rect.w > picture.width
        || at.1 + rect.h > picture.height
        || at.0 + rect.w > weight.width
        || at.1 + rect.h > weight.height
    {
        return Err(GpuError::InvalidInput(format!(
            "removal: the rectangle {rect:?} at {at:?} does not fit the {} x {} cluster and the {} x {} picture",
            cluster.width, cluster.height, picture.width, picture.height
        )));
    }
    let ctx = passes.context();
    let stand_in = passes.keep(storage_buffer(ctx, "removal stand-in", &[0u8; 16])?);
    passes.hold(Arc::clone(&cluster.buf));
    let mut u = RemovalU::new(OP_PLACE);
    u.i[2] = [rect.x as i32, rect.y as i32, rect.w as i32, rect.h as i32];
    u.i[3] = [cluster.stride as i32, cluster.plane_len as i32, 0, 0];
    u.i[4] = [
        picture.stride as i32,
        picture.plane_len() as i32,
        at.0 as i32,
        at.1 as i32,
    ];
    u.i[5] = [weight.stride as i32, 0, at.0 as i32, at.1 as i32];
    let ub = passes.uniform("removal place", &u)?;
    passes.dispatch(
        KernelId::Removal,
        "removal place",
        &[
            (0, ub.binding()),
            (1, stand_in.binding()),
            (2, weight.buf.binding()),
            (3, picture.buf.binding()),
            (4, stand_in.binding()),
            (5, stand_in.binding()),
            (6, cluster.buf.binding()),
        ],
        groups_2d(rect.w, rect.h),
    )
}

/// What the tests read back of a run.
#[derive(Debug, Clone)]
pub struct HostRun {
    /// `F` and `W` planar over the output area (`4 * w * h`).
    pub res: Vec<f32>,
    /// The output `O` (three planes) and the composed weight (a fourth) over the window.
    pub o: Vec<f32>,
    /// The analysis picture `I` (three planes).
    pub pic: Vec<f32>,
    /// Per piece: `delta_k`, the grid and the grain.
    pub pieces: Vec<HostPiece>,
}

/// The reduction of one piece as the device left it.
#[derive(Debug, Clone)]
pub struct HostPiece {
    /// `delta_k` per rim sample.
    pub delta_k: Vec<[f32; 3]>,
    /// The membrane on the tone grid's nodes.
    pub grid: Vec<[f32; 3]>,
    /// The grain's matrix (`Reduction::grain`), row by row.
    pub grain: [[f32; 3]; 3],
}

/// Makes the cluster and reads everything back: the wrapper the tests use.
///
/// # Errors
///
/// As [`encode_cluster`], and the readback's.
pub fn cluster_host(
    ctx: &GpuContext,
    data: &ClusterData,
    io: &ClusterIo<'_>,
    diffuse: Option<&DiffuseFn<'_>>,
) -> Result<HostRun, GpuError> {
    let mut passes = PassList::new(ctx, "removal cluster");
    let run = encode_cluster(&mut passes, data, io, diffuse)?;
    let plane = data.aw.len();
    let res = passes.read(&run.res.buf, 0, run.res.byte_len())?;
    let work = passes.read(&run.work, 0, data.scratch_floats as u64 * 4)?;
    let pic = passes.read(&run.pic, 0, 3 * plane as u64 * 4)?;
    let done = passes.submit()?.finish()?;
    let res_v = run.res.unpack(done.read(res));
    let work_v: Vec<f32> = bytemuck::pod_collect_to_vec(done.read(work));
    let pic_v: Vec<f32> = bytemuck::pod_collect_to_vec(done.read(pic));
    let pieces = data
        .pieces
        .iter()
        .map(|p| {
            let triple = |i: usize| [work_v[i], work_v[i + 1], work_v[i + 2]];
            HostPiece {
                delta_k: (0..p.rim_n as usize)
                    .map(|k| triple(p.delta_at as usize + 3 * k))
                    .collect(),
                grid: (0..(p.nodes.0 * p.nodes.1) as usize)
                    .map(|k| triple(p.grid_at as usize + 3 * k))
                    .collect(),
                grain: std::array::from_fn(|row| triple(p.grain_at as usize + 3 * row)),
            }
        })
        .collect();
    Ok(HostRun {
        res: res_v,
        o: work_v[..4 * plane].to_vec(),
        pic: pic_v,
        pieces,
    })
}

/// The grain's integer sum and unit noise at a grid of places, as the device makes them: per place and channel `(S, z)`.
///
/// # Errors
///
/// Shader, pool and readback errors; [`GpuError::InvalidInput`] for an empty grid.
pub fn noise_host(
    ctx: &GpuContext,
    seed: u32,
    x0: i32,
    y0: i32,
    w: usize,
    h: usize,
) -> Result<Vec<[f32; 2]>, GpuError> {
    if w == 0 || h == 0 {
        return Err(GpuError::InvalidInput("a grid of no places".to_owned()));
    }
    let mut passes = PassList::new(ctx, "removal noise");
    // A buffer bound twice in one dispatch, once to be written, would be an exclusive usage: every binding has its own stand-in.
    let n = (w * h * 3 * 2) as u64 * 4;
    let res = passes.keep(ctx.pool().acquire("removal noise", n.max(4), STORAGE_OUT)?);
    let read = passes.keep(storage_buffer(ctx, "removal dummy", &[0u8; 16])?);
    let pic = passes.keep(
        ctx.pool()
            .acquire("removal dummy picture", 16, STORAGE_OUT)?,
    );
    let work = passes.keep(ctx.pool().acquire("removal dummy work", 16, STORAGE_OUT)?);
    let mut u = RemovalU::new(OP_NOISE);
    u.i[9] = [seed as i32, 0, 0, 0];
    u.i[10] = [x0, y0, w as i32, h as i32];
    let ub = passes.uniform("removal noise", &u)?;
    passes.dispatch(
        KernelId::Removal,
        "removal noise",
        &[
            (0, ub.binding()),
            (1, read.binding()),
            (2, pic.binding()),
            (3, work.binding()),
            (4, read.binding()),
            (5, read.binding()),
            (6, res.binding()),
        ],
        groups_2d(w, h),
    )?;
    let read = passes.read(&res, 0, n)?;
    let done = passes.submit()?.finish()?;
    let f: Vec<f32> = bytemuck::pod_collect_to_vec(done.read(read));
    Ok(f.chunks_exact(2).map(|c| [c[0], c[1]]).collect())
}

/// The kernel's WGSL: the shader and its entry point.
pub(super) fn body() -> String {
    let mut s = String::from(include_str!("../shaders/gate.wgsl"));
    s.push_str(include_str!("../shaders/removal.wgsl"));
    s.push_str(&format!(
        "\n@compute @workgroup_size({GROUP}, {GROUP}, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>, \
         @builtin(local_invocation_index) li: u32, \
         @builtin(workgroup_id) wg: vec3<u32>) {{ removal_main(gid, li, wg); }}\n"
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
        let (fields, span) = uniform_layout(KernelId::Removal, "RM");
        let want = [
            ("op", offset_of!(RemovalU, op)),
            ("i", offset_of!(RemovalU, i)),
            ("f", offset_of!(RemovalU, f)),
        ];
        assert_eq!(fields.len(), want.len());
        for ((name, offset), (want_name, want_offset)) in fields.iter().zip(want) {
            assert_eq!(name, want_name);
            assert_eq!(*offset as usize, want_offset, "offset of {name}");
        }
        assert_eq!(span as usize, size_of::<RemovalU>());
        assert_eq!(size_of::<RemovalU>(), 288);
    }

    #[test]
    fn the_workgroup_is_a_whole_number_of_linear_threads() {
        assert_eq!((GROUP * GROUP) as usize, LINEAR);
    }

    #[test]
    fn the_base_codes_are_the_shaders() {
        let s = include_str!("../shaders/removal.wgsl");
        for (name, v) in [
            ("BASE_HEAL", BASE_HEAL),
            ("BASE_FILL", BASE_FILL),
            ("BASE_FILL_DYN", BASE_FILL_DYN),
        ] {
            assert!(s.contains(&format!("const {name}: u32 = {v}u;")), "{name}");
        }
    }
}
