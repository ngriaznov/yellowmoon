//! The neck and the heads of MoGe-2: five-level convolutional stacks (`ConvStack` of `moge/model/modules.py`).
//!
//! Level `k` is `2^k` times the token grid with 384, 256, 128, 64 and 32 channels. A stack goes up the levels: at each
//! `x = x + input_block_k(feature_k)`, then the level's residual blocks (levels 1 to 3: `x + conv(relu(conv(relu(x))))`, the
//! two norms of the authors' block being identities in this checkpoint), and `x` is resampled to the next level by a 2 x 2
//! transposed convolution and a 3 x 3 convolution (or, to the last level, a bilinear 2x upsampling and a 3 x 3 convolution).
//! The neck takes the encoder's features and the view-plane UV of each level; each head takes the neck's five outputs and
//! gives its last level through a 1 x 1 convolution.

use rayon::prelude::*;

use super::conv::{Conv1, Conv3, Map, TConv2, upsampled_window};
use super::kernels::{Layout, gemm};
use crate::model::{MlError, Result};
use crate::sam2::Weights;
use crate::sam2::kernels::{Act, Packed, Residual};

/// The channels of the five levels.
pub(crate) const LEVEL_CHANNELS: [usize; 5] = [384, 256, 128, 64, 32];
/// The residual blocks of each level.
const LEVEL_RES_BLOCKS: [usize; 5] = [0, 1, 1, 1, 0];

/// `x + conv2(relu(conv1(relu(x))))`.
#[derive(Debug)]
struct ResBlock {
    c1: Conv3,
    c2: Conv3,
}

impl ResBlock {
    fn load(t: &mut Weights, prefix: &str, c: usize) -> Result<Self> {
        Ok(Self {
            c1: Conv3::load(t, &format!("{prefix}.layers.2"), c, c)?,
            c2: Conv3::load(t, &format!("{prefix}.layers.5"), c, c)?,
        })
    }

    fn forward(&self, x: &Map) -> Map {
        let r = x.relu();
        let t = self.c1.forward(&r, Act::Relu, None);
        drop(r);
        self.c2.forward(&t, Act::None, Some(x))
    }
}

/// The step from level `k` to level `k + 1`.
#[derive(Debug)]
enum Resampler {
    /// A 2 x 2 transposed convolution and a 3 x 3 convolution of the new channels.
    Transposed { up: TConv2, conv: Conv3 },
    /// A bilinear 2x upsampling and a 3 x 3 convolution (the last step).
    Bilinear { conv: Conv3 },
}

impl Resampler {
    fn load(t: &mut Weights, prefix: &str, level: usize) -> Result<Self> {
        let (a, b) = (LEVEL_CHANNELS[level], LEVEL_CHANNELS[level + 1]);
        let p = format!("{prefix}.resamplers.{level}");
        if level < 3 {
            Ok(Self::Transposed {
                up: TConv2::load(t, &format!("{p}.0"), a, b)?,
                conv: Conv3::load(t, &format!("{p}.1"), b, b)?,
            })
        } else {
            Ok(Self::Bilinear {
                conv: Conv3::load(t, &format!("{p}.1"), b, a)?,
            })
        }
    }

    /// The resampled map (its rows after `post`, its border made). `post(y, row)` changes each row of the new level in place
    /// (the level's skip input is added there).
    fn forward(&self, x: &Map, post: &(dyn Fn(usize, &mut [f32]) + Sync)) -> Map {
        match self {
            Self::Transposed { up, conv } => {
                let mut big = up.forward(x);
                big.replicate_borders();
                let cout = conv.cout();
                let mut out = Map::zeros(big.h, big.w, cout);
                let (rl_in, rl_out) = (big.row_len(), out.row_len());
                out.data[rl_out..(big.h + 1) * rl_out]
                    .par_chunks_mut(rl_out)
                    .enumerate()
                    .for_each(|(y, row)| {
                        let dst = &mut row[cout..cout + big.w * cout];
                        conv.row(
                            &big.data[y * rl_in..],
                            big.w + 2,
                            big.w,
                            Act::None,
                            None,
                            dst,
                        );
                        post(y, dst);
                    });
                out.replicate_borders();
                out
            }
            Self::Bilinear { conv } => {
                let (oh, ow, cout) = (2 * x.h, 2 * x.w, conv.cout());
                let mut out = Map::zeros(oh, ow, cout);
                let rl_out = out.row_len();
                out.data[rl_out..(oh + 1) * rl_out]
                    .par_chunks_mut(rl_out)
                    .enumerate()
                    .for_each_init(
                        || (Vec::new(), Vec::new()),
                        |(window, tmp), (y, row)| {
                            upsampled_window(x, y, window, tmp);
                            let dst = &mut row[cout..cout + ow * cout];
                            conv.row(window, ow + 2, ow, Act::None, None, dst);
                            post(y, dst);
                        },
                    );
                out.replicate_borders();
                out
            }
        }
    }
}

/// The residual blocks of a level.
fn run_blocks(blocks: &[ResBlock], mut x: Map) -> Map {
    for b in blocks {
        x = b.forward(&x);
    }
    x
}

fn load_blocks(t: &mut Weights, prefix: &str, level: usize) -> Result<Vec<ResBlock>> {
    (0..LEVEL_RES_BLOCKS[level])
        .map(|b| {
            ResBlock::load(
                t,
                &format!("{prefix}.res_blocks.{level}.{b}"),
                LEVEL_CHANNELS[level],
            )
        })
        .collect()
}

/// The view-plane UV of one axis of a level (`normalized_view_plane_uv`): `n` values from `-span (n - 1) / n` to
/// `span (n - 1) / n`, as `torch.linspace` makes them in `f32` (the first half from the start, the rest back from the end).
pub(crate) fn linspace_uv(n: usize, span: f32) -> Vec<f32> {
    let extent = span * (n as f32 - 1.0) / n as f32;
    let (start, end) = (-extent, extent);
    if n == 1 {
        return vec![start];
    }
    let step = (end - start) / (n as f32 - 1.0);
    let half = n / 2;
    (0..n)
        .map(|i| {
            if i < half {
                start + step * i as f32
            } else {
                end - step * (n - i - 1) as f32
            }
        })
        .collect()
}

/// The spans of the UV for an aspect ratio `width / height`: `(span_x, span_y)`.
pub(crate) fn uv_spans(aspect: f64) -> (f32, f32) {
    let d = (1.0 + aspect * aspect).sqrt();
    ((aspect / d) as f32, (1.0 / d) as f32)
}

/// The neck: the encoder's features and the UV go up four levels.
#[derive(Debug)]
pub(crate) struct Neck {
    /// `386 -> 384`: the features and the two UV channels.
    input0: Packed,
    /// `2 -> channels` of levels 1 to 4 as `[2][channels]` weights and the bias.
    uv_in: Vec<(Vec<f32>, Vec<f32>)>,
    resamplers: Vec<Resampler>,
    blocks: Vec<Vec<ResBlock>>,
}

impl Neck {
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn load(t: &mut Weights) -> Result<Self> {
        let w0 = t.take("neck.input_blocks.0.weight", &[384, 386, 1, 1])?;
        let b0 = t.take("neck.input_blocks.0.bias", &[384])?;
        let mut uv_in = Vec::new();
        for level in 1..5 {
            let ch = LEVEL_CHANNELS[level];
            let w = t.take(&format!("neck.input_blocks.{level}.weight"), &[ch, 2, 1, 1])?;
            let b = t.take(&format!("neck.input_blocks.{level}.bias"), &[ch])?;
            // [channel][2] to [2][channel].
            let mut wt = vec![0.0f32; 2 * ch];
            for o in 0..ch {
                wt[o] = w[o * 2];
                wt[ch + o] = w[o * 2 + 1];
            }
            uv_in.push((wt, b));
        }
        Ok(Self {
            input0: Packed::from_nk(&w0, 384, 386, Some(&b0)),
            uv_in,
            resamplers: (0..4)
                .map(|l| Resampler::load(t, "neck", l))
                .collect::<Result<_>>()?,
            blocks: (0..5)
                .map(|l| load_blocks(t, "neck", l))
                .collect::<Result<_>>()?,
        })
    }

    /// The neck's five outputs for the encoder's `features` (`[bh * bw][384]`) of a `bh` x `bw` token grid and a picture of
    /// the given aspect ratio.
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn forward(
        &self,
        features: &[f32],
        bh: usize,
        bw: usize,
        aspect: f64,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<Map>> {
        let (sx, sy) = uv_spans(aspect);
        let uv = |level: usize| (linspace_uv(bw << level, sx), linspace_uv(bh << level, sy));
        // Level 0: the features and the UV, one product per token.
        let (us, vs) = uv(0);
        let mut x = Map::zeros(bh, bw, 384);
        {
            let rl = x.row_len();
            x.data[rl..(bh + 1) * rl]
                .par_chunks_mut(rl)
                .enumerate()
                .for_each_init(Vec::new, |input, (y, row)| {
                    input.resize(bw * 386, 0.0);
                    for px in 0..bw {
                        let dst = &mut input[px * 386..(px + 1) * 386];
                        dst[..384].copy_from_slice(&features[(y * bw + px) * 384..][..384]);
                        dst[384] = us[px];
                        dst[385] = vs[y];
                    }
                    gemm(
                        input,
                        &Layout::plain(386, 386),
                        bw,
                        &self.input0,
                        Act::None,
                        None,
                        &mut row[384..384 + bw * 384],
                        384,
                    );
                });
        }
        let mut outs: Vec<Map> = Vec::with_capacity(5);
        x.replicate_borders();
        outs.push(x);
        for level in 1..5 {
            if cancel() {
                return Err(MlError::Cancelled);
            }
            let ch = LEVEL_CHANNELS[level];
            let (us, vs) = uv(level);
            let (wt, bias) = &self.uv_in[level - 1];
            let post = |y: usize, row: &mut [f32]| {
                let vy = vs[y];
                for (px, pixel) in row.chunks_exact_mut(ch).enumerate() {
                    let ux = us[px];
                    for (((v, &b), &wu), &wv) in
                        pixel.iter_mut().zip(bias).zip(&wt[..ch]).zip(&wt[ch..])
                    {
                        // `input_block(uv)` is `bias + u * w_u + v * w_v`, added to the resampled map.
                        *v += b + ux * wu + vy * wv;
                    }
                }
            };
            let prev = outs.last().expect("level 0 is in");
            let x = self.resamplers[level - 1].forward(prev, &post);
            outs.push(run_blocks(&self.blocks[level], x));
        }
        Ok(outs)
    }
}

/// One head: a stack over the neck's outputs ending in a 1 x 1 convolution of the last level.
#[derive(Debug)]
pub(crate) struct Head {
    inputs: Vec<Conv1>,
    resamplers: Vec<Resampler>,
    blocks: Vec<Vec<ResBlock>>,
    output: Packed,
    /// The channels of the output.
    pub(crate) channels: usize,
}

impl Head {
    pub(crate) fn load(t: &mut Weights, name: &str, channels: usize) -> Result<Self> {
        Ok(Self {
            inputs: (0..5)
                .map(|l| {
                    Conv1::load(
                        t,
                        &format!("{name}.input_blocks.{l}"),
                        LEVEL_CHANNELS[l],
                        LEVEL_CHANNELS[l],
                    )
                })
                .collect::<Result<_>>()?,
            resamplers: (0..4)
                .map(|l| Resampler::load(t, name, l))
                .collect::<Result<_>>()?,
            blocks: (0..5)
                .map(|l| load_blocks(t, name, l))
                .collect::<Result<_>>()?,
            output: t.conv1x1(&format!("{name}.output_blocks.4"), channels, 32)?,
            channels,
        })
    }

    /// The head's output on the last level: `[16 bh][16 bw][channels]`.
    pub(crate) fn forward(&self, neck: &[Map], cancel: &dyn Fn() -> bool) -> Result<Vec<f32>> {
        // Level 0: `input_block_0(neck_0)`, no residual block.
        let mut x = self.inputs[0].forward(&neck[0], Act::None, None);
        x.replicate_borders();
        for level in 0..3 {
            if cancel() {
                return Err(MlError::Cancelled);
            }
            let skip = &self.inputs[level + 1];
            let feature = &neck[level + 1];
            let ch = LEVEL_CHANNELS[level + 1];
            let post = |y: usize, row: &mut [f32]| {
                add_skip(skip, feature, y, ch, row);
            };
            let next = self.resamplers[level].forward(&x, &post);
            x = run_blocks(&self.blocks[level + 1], next);
        }
        if cancel() {
            return Err(MlError::Cancelled);
        }
        // The last step, fused with the skip and the output convolution: only the three (or one) channels are kept.
        let Resampler::Bilinear { conv } = &self.resamplers[3] else {
            return Err(MlError::Unsupported(
                "the last resampler is not bilinear".into(),
            ));
        };
        let (oh, ow, c32) = (2 * x.h, 2 * x.w, conv.cout());
        let oc = self.channels;
        let mut out = vec![0.0f32; oh * ow * oc];
        let skip = &self.inputs[4];
        out.par_chunks_mut(ow * oc).enumerate().for_each_init(
            || (Vec::new(), Vec::new(), vec![0.0f32; ow * c32]),
            |(window, tmp, row), (y, dst)| {
                upsampled_window(&x, y, window, tmp);
                conv.row(window, ow + 2, ow, Act::None, None, row);
                add_skip(skip, &neck[4], y, c32, row);
                gemm(
                    row,
                    &Layout::plain(c32, c32),
                    ow,
                    &self.output,
                    Act::None,
                    None,
                    dst,
                    oc,
                );
            },
        );
        Ok(out)
    }
}

/// `row += conv1x1(feature row y)`.
fn add_skip(skip: &Conv1, feature: &Map, y: usize, ch: usize, row: &mut [f32]) {
    let w = feature.w;
    let mut tmp = vec![0.0f32; w * ch];
    gemm(
        feature.row(y),
        &Layout::plain(ch, ch),
        w,
        &skip.w,
        Act::None,
        Some(Residual { data: row, ld: ch }),
        &mut tmp,
        ch,
    );
    row.copy_from_slice(&tmp);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linspace_matches_torch_at_the_ends_and_is_symmetric() {
        let v = linspace_uv(8, 0.8);
        assert_eq!(v.len(), 8);
        let extent = 0.8 * 7.0 / 8.0;
        assert!((v[0] + extent).abs() < 1e-7 && (v[7] - extent).abs() < 1e-7);
        for i in 0..8 {
            assert!((v[i] + v[7 - i]).abs() < 1e-6, "{i}");
        }
        assert_eq!(linspace_uv(1, 0.5), vec![0.0]);
    }

    #[test]
    fn the_spans_are_the_half_extents_over_the_diagonal() {
        let (sx, sy) = uv_spans(2.0);
        assert!((f64::from(sx) - 2.0 / 5f64.sqrt()).abs() < 1e-7);
        assert!((f64::from(sy) - 1.0 / 5f64.sqrt()).abs() < 1e-7);
    }
}
