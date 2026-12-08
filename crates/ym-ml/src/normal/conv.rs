//! Maps and the convolutions of the neck and the heads: 1 x 1, 3 x 3 with replicate padding, the 2 x 2 transposed convolution and
//! the bilinear 2x upsampling that feeds the last 3 x 3 convolution.
//!
//! A [`Map`] is `[h + 2][w + 2][c]`: the picture and a border of one pixel that repeats the edge (`padding_mode='replicate'`),
//! so that a 3 x 3 convolution is three contiguous runs per output pixel ([`Layout::conv3`]) with no gathering. Every convolution
//! is an implicit product: no matrix of patches is built.

use rayon::prelude::*;

use super::kernels::{Layout, gemm};
use crate::model::Result;
use crate::sam2::Weights;
use crate::sam2::kernels::{Act, Packed, Residual};

/// A feature map with a one-pixel replicated border: `[h + 2][w + 2][c]`.
#[derive(Debug, Clone)]
pub(crate) struct Map {
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub data: Vec<f32>,
}

impl Map {
    pub(crate) fn zeros(h: usize, w: usize, c: usize) -> Self {
        Self {
            h,
            w,
            c,
            data: vec![0.0; (h + 2) * (w + 2) * c],
        }
    }

    /// The distance between two rows of the buffer.
    pub(crate) fn row_len(&self) -> usize {
        (self.w + 2) * self.c
    }

    /// Row `y` of the picture (`w * c` values).
    pub(crate) fn row(&self, y: usize) -> &[f32] {
        &self.data[(y + 1) * self.row_len() + self.c..][..self.w * self.c]
    }

    /// Repeats the edge into the border (columns first, then whole rows, so the corners are the corner pixels).
    pub(crate) fn replicate_borders(&mut self) {
        let (h, w, c) = (self.h, self.w, self.c);
        let rl = self.row_len();
        self.data[rl..(h + 1) * rl]
            .par_chunks_mut(rl)
            .for_each(|row| {
                row.copy_within(c..2 * c, 0);
                row.copy_within(w * c..(w + 1) * c, (w + 1) * c);
            });
        self.data.copy_within(rl..2 * rl, 0);
        self.data.copy_within(h * rl..(h + 1) * rl, (h + 1) * rl);
    }

    /// `max(x, 0)` of the whole buffer (the border included, which stays a replica).
    pub(crate) fn relu(&self) -> Self {
        let mut out = self.clone();
        out.data.par_chunks_mut(1 << 14).for_each(|chunk| {
            for v in chunk {
                *v = if *v > 0.0 { *v } else { 0.0 };
            }
        });
        out
    }

    /// A map from `[h][w][c]` values (the border is replicated).
    #[cfg(test)]
    pub(crate) fn from_plain(h: usize, w: usize, c: usize, plain: &[f32]) -> Self {
        let mut m = Self::zeros(h, w, c);
        let rl = m.row_len();
        for y in 0..h {
            m.data[(y + 1) * rl + c..][..w * c].copy_from_slice(&plain[y * w * c..][..w * c]);
        }
        m.replicate_borders();
        m
    }

    /// The picture as `[h][w][c]` values.
    pub(crate) fn to_plain(&self) -> Vec<f32> {
        (0..self.h)
            .flat_map(|y| self.row(y).iter().copied())
            .collect()
    }
}

/// A 1 x 1 convolution (a product per pixel).
#[derive(Debug)]
pub(crate) struct Conv1 {
    pub w: Packed,
}

impl Conv1 {
    pub(crate) fn load(t: &mut Weights, prefix: &str, cout: usize, cin: usize) -> Result<Self> {
        Ok(Self {
            w: t.conv1x1(prefix, cout, cin)?,
        })
    }

    /// `out = conv(x) + res` row by row into a new map (its border is not made).
    pub(crate) fn forward(&self, x: &Map, act: Act, res: Option<&Map>) -> Map {
        let mut out = Map::zeros(x.h, x.w, self.w.n);
        let rl = out.row_len();
        let (w, cout, cin) = (x.w, self.w.n, x.c);
        out.data[rl..(x.h + 1) * rl]
            .par_chunks_mut(rl)
            .enumerate()
            .for_each(|(y, row)| {
                let res = res.map(|r| Residual {
                    data: r.row(y),
                    ld: cout,
                });
                gemm(
                    x.row(y),
                    &Layout::plain(cin, cin),
                    w,
                    &self.w,
                    act,
                    res,
                    &mut row[cout..cout + w * cout],
                    cout,
                );
            });
        out
    }
}

/// A 3 x 3 convolution with replicate padding, `[cout][cin][3][3]`, as a product over the nine taps in the order
/// `(ky, kx, channel)` of each output pixel.
#[derive(Debug)]
pub(crate) struct Conv3 {
    pub w: Packed,
    pub cin: usize,
}

impl Conv3 {
    pub(crate) fn load(t: &mut Weights, prefix: &str, cout: usize, cin: usize) -> Result<Self> {
        let weight = t.take(&format!("{prefix}.weight"), &[cout, cin, 3, 3])?;
        let bias = t.take(&format!("{prefix}.bias"), &[cout])?;
        Ok(Self::from_oihw(&weight, cout, cin, &bias))
    }

    pub(crate) fn from_oihw(weight: &[f32], cout: usize, cin: usize, bias: &[f32]) -> Self {
        let mut kn = vec![0.0f32; 9 * cin * cout];
        for o in 0..cout {
            for c in 0..cin {
                for ky in 0..3 {
                    for kx in 0..3 {
                        kn[((ky * 3 + kx) * cin + c) * cout + o] =
                            weight[((o * cin + c) * 3 + ky) * 3 + kx];
                    }
                }
            }
        }
        Self {
            w: Packed::from_kn(&kn, 9 * cin, cout, Some(bias)),
            cin,
        }
    }

    pub(crate) fn cout(&self) -> usize {
        self.w.n
    }

    /// One output row of `w` pixels from the three padded input rows that start `window` (rows of `padded_w` pixels).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn row(
        &self,
        window: &[f32],
        padded_w: usize,
        w: usize,
        act: Act,
        res: Option<&[f32]>,
        out: &mut [f32],
    ) {
        let cout = self.cout();
        let res = res.map(|data| Residual { data, ld: cout });
        gemm(
            window,
            &Layout::conv3(self.cin, padded_w),
            w,
            &self.w,
            act,
            res,
            out,
            cout,
        );
    }

    /// The convolution of a padded map into a new map of the same size (its border is made).
    pub(crate) fn forward(&self, x: &Map, act: Act, res: Option<&Map>) -> Map {
        debug_assert_eq!(x.c, self.cin);
        let cout = self.cout();
        let mut out = Map::zeros(x.h, x.w, cout);
        let (rl_in, rl_out) = (x.row_len(), out.row_len());
        out.data[rl_out..(x.h + 1) * rl_out]
            .par_chunks_mut(rl_out)
            .enumerate()
            .for_each(|(y, row)| {
                self.row(
                    &x.data[y * rl_in..],
                    x.w + 2,
                    x.w,
                    act,
                    res.map(|r| r.row(y)),
                    &mut row[cout..cout + x.w * cout],
                );
            });
        out.replicate_borders();
        out
    }
}

/// `ConvTranspose2d(a, b, 2, stride=2)`: every input pixel makes a 2 x 2 block of the output, a product of `a` inputs and
/// `4 b` outputs ordered `(dy, dx, channel)`.
#[derive(Debug)]
pub(crate) struct TConv2 {
    w: Packed,
    cout: usize,
}

impl TConv2 {
    pub(crate) fn load(t: &mut Weights, prefix: &str, cin: usize, cout: usize) -> Result<Self> {
        let weight = t.take(&format!("{prefix}.weight"), &[cin, cout, 2, 2])?;
        let bias = t.take(&format!("{prefix}.bias"), &[cout])?;
        let mut kn = vec![0.0f32; cin * 4 * cout];
        for i in 0..cin {
            for o in 0..cout {
                for dy in 0..2 {
                    for dx in 0..2 {
                        kn[i * 4 * cout + (dy * 2 + dx) * cout + o] =
                            weight[((i * cout + o) * 2 + dy) * 2 + dx];
                    }
                }
            }
        }
        let bias4: Vec<f32> = (0..4).flat_map(|_| bias.iter().copied()).collect();
        Ok(Self {
            w: Packed::from_kn(&kn, cin, 4 * cout, Some(&bias4)),
            cout,
        })
    }

    /// The transposed convolution of a map: a map of twice the size (its border is not made).
    pub(crate) fn forward(&self, x: &Map) -> Map {
        let (h, w, b) = (x.h, x.w, self.cout);
        let mut out = Map::zeros(2 * h, 2 * w, b);
        let rl = out.row_len();
        out.data[rl..(2 * h + 1) * rl]
            .par_chunks_mut(2 * rl)
            .enumerate()
            .for_each_init(Vec::new, |scratch, (y, rows)| {
                scratch.resize(w * 4 * b, 0.0);
                gemm(
                    x.row(y),
                    &Layout::plain(x.c, x.c),
                    w,
                    &self.w,
                    Act::None,
                    None,
                    scratch,
                    4 * b,
                );
                let (top, bottom) = rows.split_at_mut(rl);
                for px in 0..w {
                    let src = &scratch[px * 4 * b..(px + 1) * 4 * b];
                    top[b + 2 * px * b..][..2 * b].copy_from_slice(&src[..2 * b]);
                    bottom[b + 2 * px * b..][..2 * b].copy_from_slice(&src[2 * b..]);
                }
            });
        out
    }
}

/// For one axis of a 2x bilinear upsampling (`align_corners=False`): the two source indices and the weight of the second.
pub(crate) fn upsample2_axis(n_in: usize, o: usize) -> (usize, usize, f32) {
    let src = ((o as f32 + 0.5) * 0.5 - 0.5).max(0.0);
    let i0 = (src as usize).min(n_in - 1);
    let i1 = if i0 + 1 < n_in { i0 + 1 } else { i0 };
    (i0, i1, src - i0 as f32)
}

/// The three padded rows (`2 w + 2` pixels each) of the 2x bilinear upsampling of `x` around output row `oy`, into `scratch`:
/// the input of a 3 x 3 convolution of the upsampled map at that row, without making the upsampled map.
pub(crate) fn upsampled_window(x: &Map, oy: usize, scratch: &mut Vec<f32>, tmp: &mut Vec<f32>) {
    let (w, c) = (x.w, x.c);
    let (ow, oh) = (2 * w, 2 * x.h);
    let prow = (ow + 2) * c;
    scratch.resize(3 * prow, 0.0);
    tmp.resize(w * c, 0.0);
    for j in 0..3 {
        let uy = (oy + j).saturating_sub(1).min(oh - 1);
        let (y0, y1, ly) = upsample2_axis(x.h, uy);
        let (r0, r1) = (x.row(y0), x.row(y1));
        for ((t, &a), &b) in tmp.iter_mut().zip(r0).zip(r1) {
            *t = (1.0 - ly) * a + ly * b;
        }
        let dst = &mut scratch[j * prow..(j + 1) * prow];
        for ux in 0..ow {
            let (x0, x1, lx) = upsample2_axis(w, ux);
            let d = &mut dst[(ux + 1) * c..(ux + 2) * c];
            let (a, b) = (&tmp[x0 * c..(x0 + 1) * c], &tmp[x1 * c..(x1 + 1) * c]);
            for ((d, &a), &b) in d.iter_mut().zip(a).zip(b) {
                *d = (1.0 - lx) * a + lx * b;
            }
        }
        dst.copy_within(c..2 * c, 0);
        dst.copy_within(ow * c..(ow + 1) * c, (ow + 1) * c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / (1u64 << 24) as f32 * 2.0 - 1.0
        }

        fn vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.next()).collect()
        }
    }

    fn clamp(v: isize, n: usize) -> usize {
        v.clamp(0, n as isize - 1) as usize
    }

    /// The definition in `f64`: a 3 x 3 convolution with replicate padding.
    fn naive_conv3(
        x: &[f32],
        h: usize,
        w: usize,
        cin: usize,
        wt: &[f32],
        bias: &[f32],
    ) -> Vec<f64> {
        let cout = bias.len();
        let mut out = vec![0.0f64; h * w * cout];
        for y in 0..h {
            for xx in 0..w {
                for o in 0..cout {
                    let mut acc = f64::from(bias[o]);
                    for c in 0..cin {
                        for ky in 0..3 {
                            for kx in 0..3 {
                                let iy = clamp(y as isize + ky as isize - 1, h);
                                let ix = clamp(xx as isize + kx as isize - 1, w);
                                acc += f64::from(x[(iy * w + ix) * cin + c])
                                    * f64::from(wt[((o * cin + c) * 3 + ky) * 3 + kx]);
                            }
                        }
                    }
                    out[(y * w + xx) * cout + o] = acc;
                }
            }
        }
        out
    }

    #[test]
    fn the_3x3_convolution_with_replicate_padding_is_the_definition() {
        let mut rng = Lcg(5);
        for &(h, w, cin, cout) in &[(1, 1, 3, 5), (5, 7, 8, 20), (9, 13, 16, 33)] {
            let x = rng.vec(h * w * cin);
            let wt = rng.vec(cout * cin * 9);
            let bias = rng.vec(cout);
            let conv = Conv3::from_oihw(&wt, cout, cin, &bias);
            let map = Map::from_plain(h, w, cin, &x);
            let got = conv.forward(&map, Act::None, None).to_plain();
            let want = naive_conv3(&x, h, w, cin, &wt, &bias);
            for (g, w) in got.iter().zip(&want) {
                assert!((f64::from(*g) - w).abs() < 1e-4, "{h}x{w} {g} {w}");
            }
        }
    }

    #[test]
    fn upsampling_then_convolving_equals_the_fused_window() {
        let mut rng = Lcg(8);
        let (h, w, cin, cout) = (4, 5, 6, 7);
        let x = rng.vec(h * w * cin);
        let wt = rng.vec(cout * cin * 9);
        let bias = rng.vec(cout);
        let conv = Conv3::from_oihw(&wt, cout, cin, &bias);
        let map = Map::from_plain(h, w, cin, &x);
        // The upsampled map by the definition of PyTorch's bilinear (scale factor 2, align_corners=False).
        let (oh, ow) = (2 * h, 2 * w);
        let mut up = vec![0.0f32; oh * ow * cin];
        for y in 0..oh {
            let (y0, y1, ly) = upsample2_axis(h, y);
            for xx in 0..ow {
                let (x0, x1, lx) = upsample2_axis(w, xx);
                for c in 0..cin {
                    let at = |yy: usize, xx: usize| x[(yy * w + xx) * cin + c];
                    let top = (1.0 - lx) * at(y0, x0) + lx * at(y0, x1);
                    let bot = (1.0 - lx) * at(y1, x0) + lx * at(y1, x1);
                    up[(y * ow + xx) * cin + c] = (1.0 - ly) * top + ly * bot;
                }
            }
        }
        let want = naive_conv3(&up, oh, ow, cin, &wt, &bias);
        let (mut scratch, mut tmp) = (Vec::new(), Vec::new());
        for y in 0..oh {
            upsampled_window(&map, y, &mut scratch, &mut tmp);
            let mut row = vec![0.0; ow * cout];
            conv.row(&scratch, ow + 2, ow, Act::None, None, &mut row);
            for (i, g) in row.iter().enumerate() {
                assert!(
                    (f64::from(*g) - want[y * ow * cout + i]).abs() < 1e-4,
                    "row {y} value {i}"
                );
            }
        }
        // PyTorch's weights: the first output sample copies the first input, the second is 3/4 of it and 1/4 of the next.
        assert_eq!(upsample2_axis(5, 0), (0, 1, 0.0));
        assert_eq!(upsample2_axis(5, 1), (0, 1, 0.25));
        assert_eq!(upsample2_axis(5, 2), (0, 1, 0.75));
        assert_eq!(upsample2_axis(5, 9), (4, 4, 0.25));
    }

    #[test]
    fn the_transposed_convolution_is_the_definition() {
        let mut rng = Lcg(12);
        let (h, w, a, b) = (3, 4, 5, 6);
        let x = rng.vec(h * w * a);
        let wt = rng.vec(a * b * 4);
        let bias = rng.vec(b);
        let mut t = Weights::from_tensors(
            [
                ("t.weight".to_owned(), (vec![a, b, 2, 2], wt.clone())),
                ("t.bias".to_owned(), (vec![b], bias.clone())),
            ]
            .into_iter()
            .collect(),
        );
        let tc = TConv2::load(&mut t, "t", a, b).expect("loads");
        let got = tc.forward(&Map::from_plain(h, w, a, &x)).to_plain();
        for y in 0..2 * h {
            for xx in 0..2 * w {
                for o in 0..b {
                    let (iy, ix, dy, dx) = (y / 2, xx / 2, y % 2, xx % 2);
                    let mut want = f64::from(bias[o]);
                    for i in 0..a {
                        want += f64::from(x[(iy * w + ix) * a + i])
                            * f64::from(wt[((i * b + o) * 2 + dy) * 2 + dx]);
                    }
                    let g = got[(y * 2 * w + xx) * b + o];
                    assert!((f64::from(g) - want).abs() < 1e-5, "{y} {xx} {o}");
                }
            }
        }
    }
}
