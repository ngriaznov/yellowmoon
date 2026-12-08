//! The DINOv2 ViT-S/14 encoder of MoGe-2: the same network as the Depth Anything encoder (`crate::depth`, a 384-wide token, six
//! heads of 64, 12 blocks with LayerScale, an MLP of 1536 with the exact GELU, a 37 x 37 position grid with a class token, no
//! register tokens), run with this module's kernels, and read from the names of MoGe's checkpoint
//! (`encoder.backbone.blocks.N.attn.qkv.weight` and so on).
//!
//! Where the two runtimes differ: the depth encoder runs the unfused chain that gives the same bits on every instruction set
//! (`sam2/kernels.rs`); this one runs fused multiply-adds, which are exact and so give one set of bits on every machine
//! too, at twice the speed, with a vectorised `exp` in the softmax. The position embedding's resize, the layer norms and the
//! LayerScale step are the depth module's. MoGe taps blocks 5 and 11 (not 2, 5, 8 and 11), each through the final norm and a
//! 1 x 1 projection, and sums the two.

use rayon::prelude::*;

use super::kernels::{HeadKv, Layout, attend, gemm, gemm_par};
use crate::depth::ops::{add_layer_scaled, resize_bicubic_scaled};
use crate::model::{MlError, Result};
use crate::sam2::Weights;
use crate::sam2::kernels::{Act, Packed, Residual, layer_norm, layer_norm_par};

/// The width of a token.
pub(crate) const EMBED_DIM: usize = 384;
const BLOCKS: usize = 12;
const HEADS: usize = 6;
const MLP_DIM: usize = 4 * EMBED_DIM;
/// The side of a patch in pixels.
pub(crate) const PATCH_PX: usize = 14;
/// The trained position grid is 37 x 37.
const POS_GRID: usize = 37;
const LN_EPS: f64 = 1e-6;
/// DINOv2's `interpolate_offset`.
const INTERPOLATE_OFFSET: f64 = 0.1;
/// The blocks whose output is tapped.
const TAPS: [usize; 2] = [5, 11];

#[derive(Debug)]
struct Norm(Vec<f32>, Vec<f32>);

impl Norm {
    fn load(w: &mut Weights, prefix: &str) -> Result<Self> {
        Ok(Self(
            w.take(&format!("{prefix}.weight"), &[EMBED_DIM])?,
            w.take(&format!("{prefix}.bias"), &[EMBED_DIM])?,
        ))
    }
}

/// One transformer block: `x = x + ls1 * attn(norm1(x))`, then `x = x + ls2 * mlp(norm2(x))`.
#[derive(Debug)]
struct Block {
    norm1: Norm,
    qkv: Packed,
    proj: Packed,
    ls1: Vec<f32>,
    norm2: Norm,
    fc1: Packed,
    fc2: Packed,
    ls2: Vec<f32>,
}

impl Block {
    fn load(w: &mut Weights, index: usize) -> Result<Self> {
        let p = format!("encoder.backbone.blocks.{index}");
        Ok(Self {
            norm1: Norm::load(w, &format!("{p}.norm1"))?,
            qkv: w.linear(&format!("{p}.attn.qkv"), 3 * EMBED_DIM, EMBED_DIM)?,
            proj: w.linear(&format!("{p}.attn.proj"), EMBED_DIM, EMBED_DIM)?,
            ls1: w.take(&format!("{p}.ls1.gamma"), &[EMBED_DIM])?,
            norm2: Norm::load(w, &format!("{p}.norm2"))?,
            fc1: w.linear(&format!("{p}.mlp.fc1"), MLP_DIM, EMBED_DIM)?,
            fc2: w.linear(&format!("{p}.mlp.fc2"), EMBED_DIM, MLP_DIM)?,
            ls2: w.take(&format!("{p}.ls2.gamma"), &[EMBED_DIM])?,
        })
    }

    /// `x` holds `n` tokens; the block updates it in place.
    fn forward(&self, x: &mut [f32], n: usize) {
        let c = EMBED_DIM;
        let mut n1 = vec![0.0f32; n * c];
        layer_norm_par(x, c, &self.norm1.0, &self.norm1.1, LN_EPS, &mut n1);
        let att = self.attention(&n1, n);
        drop(n1);
        let mut branch = vec![0.0f32; n * c];
        gemm_par(&att, n, &self.proj, Act::None, None, &mut branch);
        drop(att);
        add_layer_scaled(x, &branch, &self.ls1);
        drop(branch);
        const ROWS: usize = 48;
        x.par_chunks_mut(ROWS * c).for_each_init(
            || (Vec::new(), Vec::new(), Vec::new()),
            |(norm, hidden, branch), chunk| {
                let rows = chunk.len() / c;
                norm.resize(rows * c, 0.0);
                layer_norm(chunk, c, &self.norm2.0, &self.norm2.1, LN_EPS, norm);
                hidden.resize(rows * MLP_DIM, 0.0);
                gemm(
                    norm,
                    &Layout::plain(c, c),
                    rows,
                    &self.fc1,
                    Act::Gelu,
                    None,
                    hidden,
                    MLP_DIM,
                );
                branch.resize(rows * c, 0.0);
                gemm(
                    hidden,
                    &Layout::plain(MLP_DIM, MLP_DIM),
                    rows,
                    &self.fc2,
                    Act::None,
                    None,
                    branch,
                    c,
                );
                for (xr, br) in chunk.chunks_exact_mut(c).zip(branch.chunks_exact(c)) {
                    for ((xv, &bv), &g) in xr.iter_mut().zip(br).zip(&self.ls2) {
                        *xv += bv * g;
                    }
                }
            },
        );
    }

    /// Global multi-head attention over the `n` tokens (`qkv` is laid out `[token][3][head][64]`).
    fn attention(&self, n1: &[f32], n: usize) -> Vec<f32> {
        let (c, heads) = (EMBED_DIM, HEADS);
        let hd = c / heads;
        // 64 ** -0.5 = 0.125, a power of two: scaling the scores gives the numbers of scaling the queries.
        let scale = 1.0 / (hd as f32).sqrt();
        let mut qkv = vec![0.0f32; n * 3 * c];
        gemm_par(n1, n, &self.qkv, Act::None, None, &mut qkv);
        let kvs: Vec<HeadKv> = (0..heads)
            .into_par_iter()
            .map(|head| {
                HeadKv::pack(
                    &qkv[c + head * hd..],
                    3 * c,
                    &qkv[2 * c + head * hd..],
                    3 * c,
                    n,
                    hd,
                )
            })
            .collect();
        const QUERIES_PER_TASK: usize = 48;
        let mut att = vec![0.0f32; n * c];
        att.par_chunks_mut(QUERIES_PER_TASK * c)
            .enumerate()
            .for_each_init(Vec::new, |scores, (i, chunk)| {
                let q0 = i * QUERIES_PER_TASK;
                let nq = chunk.len() / c;
                for (head, kv) in kvs.iter().enumerate() {
                    attend(
                        &qkv[q0 * 3 * c + head * hd..],
                        3 * c,
                        nq,
                        kv,
                        scale,
                        scores,
                        &mut chunk[head * hd..],
                        c,
                    );
                }
            });
        att
    }
}

/// What a traced run of the encoder keeps (for the parity tests).
#[derive(Debug, Default)]
pub struct EncoderTrace {
    /// The tokens after the patch embedding, the class token and the position embedding, `[1 + N][384]`.
    pub embedded: Vec<f32>,
    /// The final norm of the two tapped blocks without the class token, `[N][384]` each.
    pub taps: Vec<Vec<f32>>,
    /// The class token of the last tap after the final norm, `[384]`.
    pub class_token: Vec<f32>,
}

/// The encoder's weights.
#[derive(Debug)]
pub(crate) struct Encoder {
    patch: Packed,
    cls: Vec<f32>,
    /// `[1 + 37 * 37][384]`.
    pos: Vec<f32>,
    blocks: Vec<Block>,
    norm: Norm,
    projections: Vec<Packed>,
}

impl Encoder {
    pub(crate) fn load(w: &mut Weights) -> Result<Self> {
        let p = "encoder.backbone";
        let k = PATCH_PX * PATCH_PX * 3;
        let conv = w.take(
            &format!("{p}.patch_embed.proj.weight"),
            &[EMBED_DIM, 3, PATCH_PX, PATCH_PX],
        )?;
        let mut kn = vec![0.0f32; k * EMBED_DIM];
        for o in 0..EMBED_DIM {
            for c in 0..3 {
                for ky in 0..PATCH_PX {
                    for kx in 0..PATCH_PX {
                        kn[((ky * PATCH_PX + kx) * 3 + c) * EMBED_DIM + o] =
                            conv[((o * 3 + c) * PATCH_PX + ky) * PATCH_PX + kx];
                    }
                }
            }
        }
        let bias = w.take(&format!("{p}.patch_embed.proj.bias"), &[EMBED_DIM])?;
        let patch = Packed::from_kn(&kn, k, EMBED_DIM, Some(&bias));
        let cls = w.take(&format!("{p}.cls_token"), &[1, 1, EMBED_DIM])?;
        let pos = w.take(
            &format!("{p}.pos_embed"),
            &[1, 1 + POS_GRID * POS_GRID, EMBED_DIM],
        )?;
        let blocks = (0..BLOCKS)
            .map(|i| Block::load(w, i))
            .collect::<Result<Vec<_>>>()?;
        let norm = Norm::load(w, &format!("{p}.norm"))?;
        let projections = (0..TAPS.len())
            .map(|i| {
                w.conv1x1(
                    &format!("encoder.output_projections.{i}"),
                    EMBED_DIM,
                    EMBED_DIM,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            patch,
            cls,
            pos,
            blocks,
            norm,
            projections,
        })
    }

    /// The position embedding of a `ph` x `pw` grid, `[ph * pw][384]`: the trained grid itself for 37 x 37, else bicubic with
    /// DINOv2's scale factor `(n + 0.1) / 37` (`interpolate_pos_encoding`).
    fn position_embedding(&self, ph: usize, pw: usize) -> Result<Vec<f32>> {
        let grid = &self.pos[EMBED_DIM..];
        if ph == POS_GRID && pw == POS_GRID {
            return Ok(grid.to_vec());
        }
        let scale = |patches: usize| (patches as f64 + INTERPOLATE_OFFSET) / POS_GRID as f64;
        let (out, oh, ow) = resize_bicubic_scaled(grid, POS_GRID, EMBED_DIM, scale(ph), scale(pw));
        if (oh, ow) != (ph, pw) {
            return Err(MlError::Shape(format!(
                "the position embedding resizes to {oh} x {ow}, {ph} x {pw} expected"
            )));
        }
        Ok(out)
    }

    /// Runs the encoder on the normalised `[14 ph][14 pw][3]` picture and returns the features, `[ph * pw][384]`: the two
    /// taps through their projections, summed.
    pub(crate) fn forward(
        &self,
        input: &[f32],
        ph: usize,
        pw: usize,
        cancel: &dyn Fn() -> bool,
        mut trace: Option<&mut EncoderTrace>,
    ) -> Result<Vec<f32>> {
        let c = EMBED_DIM;
        let width = pw * PATCH_PX;
        let n = ph * pw;
        let pos = self.position_embedding(ph, pw)?;
        let mut x = vec![0.0f32; (1 + n) * c];
        for ((d, &t), &p) in x[..c].iter_mut().zip(&self.cls).zip(&self.pos[..c]) {
            *d = t + p;
        }
        const K: usize = PATCH_PX * PATCH_PX * 3;
        x[c..]
            .par_chunks_mut(pw * c)
            .enumerate()
            .for_each_init(Vec::new, |cols, (py, row)| {
                cols.clear();
                cols.resize(pw * K, 0.0);
                for px in 0..pw {
                    for ky in 0..PATCH_PX {
                        let src = &input[((py * PATCH_PX + ky) * width + px * PATCH_PX) * 3..]
                            [..PATCH_PX * 3];
                        cols[px * K + ky * PATCH_PX * 3..][..PATCH_PX * 3].copy_from_slice(src);
                    }
                }
                let res = Residual {
                    data: &pos[py * pw * c..(py + 1) * pw * c],
                    ld: c,
                };
                gemm(
                    cols,
                    &Layout::plain(K, K),
                    pw,
                    &self.patch,
                    Act::None,
                    Some(res),
                    row,
                    c,
                );
            });
        if let Some(t) = trace.as_deref_mut() {
            t.embedded = x.clone();
        }
        let mut features = vec![0.0f32; n * c];
        let mut tap = 0;
        for (i, block) in self.blocks.iter().enumerate() {
            if cancel() {
                return Err(MlError::Cancelled);
            }
            block.forward(&mut x, 1 + n);
            if TAPS.contains(&i) {
                let mut normed = vec![0.0f32; (1 + n) * c];
                layer_norm_par(&x, c, &self.norm.0, &self.norm.1, LN_EPS, &mut normed);
                if let Some(t) = trace.as_deref_mut() {
                    t.taps.push(normed[c..].to_vec());
                    t.class_token = normed[..c].to_vec();
                }
                let mut projected = vec![0.0f32; n * c];
                gemm_par(
                    &normed[c..],
                    n,
                    &self.projections[tap],
                    Act::None,
                    None,
                    &mut projected,
                );
                if tap == 0 {
                    features = projected;
                } else {
                    for (f, p) in features.iter_mut().zip(&projected) {
                        *f += *p;
                    }
                }
                tap += 1;
            }
        }
        Ok(features)
    }
}
