//! Maps and the convolutions of Big-LaMa: strided `k x k` convolutions of a reflect-padded map, the 3 x 3 transposed
//! convolution of stride 2, and the elementwise passes.
//!
//! A [`Map`] is `[h][w][c]`, channels contiguous. A convolution reads a padded copy of its input ([`Map::reflect_padded`]);
//! its output row `y` is one product per row of pixels ([`gemm`]) whose inputs are `k` runs of `k * cin` values of the padded
//! map, so no matrix of patches is built. Every output value is one fused multiply-add chain in a fixed order (the bias, then
//! the taps in `(row, column, channel)` order): the bits do not depend on the number of threads (each output row is one
//! task) or on the instruction set (a fused multiply-add is correctly rounded everywhere).

use rayon::prelude::*;

use crate::model::Result;
use crate::normal::kernels::{Layout, gemm, gemm_par};
use crate::sam2::Weights;
use crate::sam2::kernels::{Act, Packed, Residual};

/// A feature map `[h][w][c]`.
#[derive(Debug, Clone)]
pub(crate) struct Map {
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub data: Vec<f32>,
}

/// The source index of a reflected one: `-1 -> 1`, `n -> n - 2` (the border pixel is not repeated).
fn reflect(i: isize, n: usize) -> usize {
    let n = n as isize;
    let r = if i < 0 {
        -i
    } else if i >= n {
        2 * (n - 1) - i
    } else {
        i
    };
    // Callers pad by less than the size, so one reflection lands inside.
    r.clamp(0, n - 1) as usize
}

impl Map {
    pub(crate) fn zeros(h: usize, w: usize, c: usize) -> Self {
        Self {
            h,
            w,
            c,
            data: vec![0.0; h * w * c],
        }
    }

    /// The map with `p` pixels of reflection on every side: `[h + 2p][w + 2p][c]` values.
    pub(crate) fn reflect_padded(&self, p: usize) -> Vec<f32> {
        debug_assert!(p < self.h && p < self.w);
        let (pw, c) = (self.w + 2 * p, self.c);
        let ph = self.h + 2 * p;
        let mut out = vec![0.0f32; ph * pw * c];
        out.par_chunks_mut(pw * c)
            .enumerate()
            .for_each(|(py, row)| {
                let src = &self.data[reflect(py as isize - p as isize, self.h) * self.w * c..]
                    [..self.w * c];
                row[p * c..(p + self.w) * c].copy_from_slice(src);
                for i in 0..p {
                    // Left pad pixel i reads source column p - i, right pad pixel reads w - 2 - i.
                    let l = reflect(i as isize - p as isize, self.w);
                    let r = reflect((self.w + i) as isize, self.w);
                    row.copy_within((p + l) * c..(p + l + 1) * c, i * c);
                    row.copy_within((p + r) * c..(p + r + 1) * c, (p + self.w + i) * c);
                }
            });
        out
    }

    /// The channels `from..to` of every pixel as a map of their own.
    pub(crate) fn channels(&self, from: usize, to: usize) -> Map {
        const PIXELS: usize = 256;
        let n = to - from;
        let mut out = Map::zeros(self.h, self.w, n);
        out.data
            .par_chunks_mut(PIXELS * n)
            .enumerate()
            .for_each(|(i, chunk)| {
                for (j, dst) in chunk.chunks_exact_mut(n).enumerate() {
                    let px = i * PIXELS + j;
                    dst.copy_from_slice(&self.data[px * self.c + from..px * self.c + to]);
                }
            });
        out
    }

    /// The concatenation of the channels of `a` and `b` (same size) into `[h][w][a.c + b.c]`.
    pub(crate) fn concat(a: &Map, b: &Map) -> Map {
        debug_assert!(a.h == b.h && a.w == b.w);
        let (ca, cb) = (a.c, b.c);
        let mut out = Map::zeros(a.h, a.w, ca + cb);
        out.data
            .par_chunks_mut((ca + cb) * a.w)
            .enumerate()
            .for_each(|(y, row)| {
                for x in 0..a.w {
                    let px = y * a.w + x;
                    row[x * (ca + cb)..x * (ca + cb) + ca]
                        .copy_from_slice(&a.data[px * ca..(px + 1) * ca]);
                    row[x * (ca + cb) + ca..(x + 1) * (ca + cb)]
                        .copy_from_slice(&b.data[px * cb..(px + 1) * cb]);
                }
            });
        out
    }
}

/// `max(x, 0)` of every value, in place.
pub(crate) fn relu_in_place(data: &mut [f32]) {
    data.par_chunks_mut(1 << 15).for_each(|chunk| {
        for v in chunk {
            *v = if *v > 0.0 { *v } else { 0.0 };
        }
    });
}

/// `x[i] += y[i]` over all values (the residual of a block: one addition per value, in `f32`).
pub(crate) fn add_in_place(x: &mut [f32], y: &[f32]) {
    debug_assert_eq!(x.len(), y.len());
    x.par_chunks_mut(1 << 15)
        .zip(y.par_chunks(1 << 15))
        .for_each(|(x, y)| {
            for (a, &b) in x.iter_mut().zip(y) {
                *a += b;
            }
        });
}

/// `x[i] = base[i] + max(x[i], 0)`: a block's residual added to a unit's activated output.
pub(crate) fn relu_then_add_in_place(x: &mut [f32], base: &[f32]) {
    debug_assert_eq!(x.len(), base.len());
    x.par_chunks_mut(1 << 15)
        .zip(base.par_chunks(1 << 15))
        .for_each(|(x, base)| {
            for (a, &b) in x.iter_mut().zip(base) {
                *a = b + if *a > 0.0 { *a } else { 0.0 };
            }
        });
}

/// A `k x k` convolution of a padded map with a stride, weights `[cout][cin][k][k]` packed as a product over the taps in the
/// order `(ky, kx, channel)`.
#[derive(Debug)]
pub(crate) struct Conv {
    w: Packed,
    k: usize,
    stride: usize,
    cin: usize,
}

impl Conv {
    /// Packs `weight` (`[cout][cin][k][k]`) and `bias` (`cout` values) of tensors `{prefix}.weight` and `{prefix}.bias`.
    pub(crate) fn load(
        t: &mut Weights,
        prefix: &str,
        cout: usize,
        cin: usize,
        k: usize,
        stride: usize,
    ) -> Result<Self> {
        let weight = t.take(&format!("{prefix}.weight"), &[cout, cin, k, k])?;
        let bias = t.take(&format!("{prefix}.bias"), &[cout])?;
        Ok(Self::from_oihw(
            &[(&weight, cin)],
            cout,
            k,
            stride,
            Some(&bias),
        ))
    }

    /// A convolution whose input channels are several tensors one after the other: `parts` is `(weight, cin)` with each
    /// `weight` `[cout][cin][k][k]`, and the input map carries their channels in that order.
    pub(crate) fn from_oihw(
        parts: &[(&[f32], usize)],
        cout: usize,
        k: usize,
        stride: usize,
        bias: Option<&[f32]>,
    ) -> Self {
        let cin: usize = parts.iter().map(|p| p.1).sum();
        let mut kn = vec![0.0f32; k * k * cin * cout];
        let mut offset = 0;
        for &(weight, pc) in parts {
            for o in 0..cout {
                for c in 0..pc {
                    for ky in 0..k {
                        for kx in 0..k {
                            kn[((ky * k + kx) * cin + offset + c) * cout + o] =
                                weight[((o * pc + c) * k + ky) * k + kx];
                        }
                    }
                }
            }
            offset += pc;
        }
        Self {
            w: Packed::from_kn(&kn, k * k * cin, cout, bias),
            k,
            stride,
            cin,
        }
    }

    /// The number of output channels.
    pub(crate) fn cout(&self) -> usize {
        self.w.n
    }

    /// `act(conv(padded)) + res` for `padded` (`[ph][pw][cin]`) and an optional residual of the output's size. The output is
    /// `((ph - k) / stride + 1)` rows and `((pw - k) / stride + 1)` columns.
    pub(crate) fn forward(
        &self,
        padded: &[f32],
        ph: usize,
        pw: usize,
        act: Act,
        res: Option<&[f32]>,
    ) -> Map {
        debug_assert_eq!(padded.len(), ph * pw * self.cin);
        let (oh, ow) = (
            (ph - self.k) / self.stride + 1,
            (pw - self.k) / self.stride + 1,
        );
        let cout = self.cout();
        let mut out = Map::zeros(oh, ow, cout);
        let lay = Layout {
            ld: self.stride * self.cin,
            runs: self.k,
            run_stride: pw * self.cin,
            run_len: self.k * self.cin,
        };
        out.data
            .par_chunks_mut(ow * cout)
            .enumerate()
            .for_each(|(y, row)| {
                let window = &padded[y * self.stride * pw * self.cin..];
                let res = res.map(|r| Residual {
                    data: &r[y * ow * cout..(y + 1) * ow * cout],
                    ld: cout,
                });
                gemm(window, &lay, ow, &self.w, act, res, row, cout);
            });
        out
    }
}

/// A 1 x 1 convolution: a product per pixel.
#[derive(Debug)]
pub(crate) struct Conv1 {
    w: Packed,
}

impl Conv1 {
    /// `{prefix}.weight` `[cout][cin][1][1]` with `{prefix}.bias` when `bias` is true.
    pub(crate) fn load(
        t: &mut Weights,
        prefix: &str,
        cout: usize,
        cin: usize,
        bias: bool,
    ) -> Result<Self> {
        let weight = t.take(&format!("{prefix}.weight"), &[cout, cin, 1, 1])?;
        let bias = if bias {
            Some(t.take(&format!("{prefix}.bias"), &[cout])?)
        } else {
            None
        };
        Ok(Self {
            w: Packed::from_nk(&weight, cout, cin, bias.as_deref()),
        })
    }

    /// `act(conv(x)) + res` over `m` rows of `cin` values into `m` rows of `cout` values.
    pub(crate) fn forward(&self, x: &[f32], m: usize, act: Act, res: Option<&[f32]>) -> Vec<f32> {
        let n = self.w.n;
        let mut out = vec![0.0f32; m * n];
        let res = res.map(|data| Residual { data, ld: n });
        gemm_par(x, m, &self.w, act, res, &mut out);
        out
    }
}

/// `ConvTranspose2d(cin, cout, 3, stride=2, padding=1, output_padding=1)`: a map of twice the size.
///
/// Output pixel `(2y + dy, 2x + dx)` collects the taps `o = 2 i - 1 + k` of the inputs `i` that reach it: one tap for
/// `(0, 0)`, two for `(0, 1)` and `(1, 0)`, four for `(1, 1)`. The four phases are four products over the input pixels
/// `(y, x)`, `(y, x + 1)`, `(y + 1, x)` and `(y + 1, x + 1)` (zero beyond the right and bottom edges, which is where the
/// output padding is), each with only the taps it needs.
#[derive(Debug)]
pub(crate) struct TConv {
    phases: [Packed; 4],
    cin: usize,
    cout: usize,
}

impl TConv {
    /// Tensors `{prefix}.weight` `[cin][cout][3][3]` and `{prefix}.bias` `[cout]`.
    pub(crate) fn load(t: &mut Weights, prefix: &str, cin: usize, cout: usize) -> Result<Self> {
        let weight = t.take(&format!("{prefix}.weight"), &[cin, cout, 3, 3])?;
        let bias = t.take(&format!("{prefix}.bias"), &[cout])?;
        // The taps of each phase in the order the product reads its inputs: (input pixel, kernel row, kernel column).
        let taps: [&[(usize, usize)]; 4] = [
            &[(1, 1)],
            &[(1, 2), (1, 0)],
            &[(2, 1), (0, 1)],
            &[(2, 2), (2, 0), (0, 2), (0, 0)],
        ];
        let pack = |taps: &[(usize, usize)]| {
            let mut kn = vec![0.0f32; taps.len() * cin * cout];
            for (t, &(ky, kx)) in taps.iter().enumerate() {
                for i in 0..cin {
                    for o in 0..cout {
                        kn[(t * cin + i) * cout + o] = weight[((i * cout + o) * 3 + ky) * 3 + kx];
                    }
                }
            }
            Packed::from_kn(&kn, taps.len() * cin, cout, Some(&bias))
        };
        Ok(Self {
            phases: [pack(taps[0]), pack(taps[1]), pack(taps[2]), pack(taps[3])],
            cin,
            cout,
        })
    }

    /// The transposed convolution of `x` followed by `act`: `[2h][2w][cout]`.
    pub(crate) fn forward(&self, x: &Map, act: Act) -> Map {
        debug_assert_eq!(x.c, self.cin);
        let (h, w, cin, cout) = (x.h, x.w, self.cin, self.cout);
        // The input with one more zero column on the right and one more zero row at the bottom.
        let pw = w + 1;
        let mut padded = vec![0.0f32; (h + 1) * pw * cin];
        padded
            .par_chunks_mut(pw * cin)
            .take(h)
            .enumerate()
            .for_each(|(y, row)| row[..w * cin].copy_from_slice(&x.data[y * w * cin..][..w * cin]));
        let lays = [
            Layout {
                ld: cin,
                runs: 1,
                run_stride: 0,
                run_len: cin,
            },
            Layout {
                ld: cin,
                runs: 1,
                run_stride: 0,
                run_len: 2 * cin,
            },
            Layout {
                ld: cin,
                runs: 2,
                run_stride: pw * cin,
                run_len: cin,
            },
            Layout {
                ld: cin,
                runs: 2,
                run_stride: pw * cin,
                run_len: 2 * cin,
            },
        ];
        let mut out = Map::zeros(2 * h, 2 * w, cout);
        let row_len = 2 * w * cout;
        out.data
            .par_chunks_mut(2 * row_len)
            .enumerate()
            .for_each(|(y, rows)| {
                let window = &padded[y * pw * cin..];
                for (phase, lay) in lays.iter().enumerate() {
                    let (dy, dx) = (phase / 2, phase % 2);
                    gemm(
                        window,
                        lay,
                        w,
                        &self.phases[phase],
                        act,
                        None,
                        &mut rows[dy * row_len + dx * cout..],
                        2 * cout,
                    );
                }
            });
        out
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

    fn weights(entries: Vec<(&str, Vec<usize>, Vec<f32>)>) -> Weights {
        Weights::from_tensors(
            entries
                .into_iter()
                .map(|(n, s, d)| (n.to_owned(), (s, d)))
                .collect(),
        )
    }

    #[test]
    fn reflection_does_not_repeat_the_border_pixel() {
        assert_eq!(reflect(-1, 5), 1);
        assert_eq!(reflect(-3, 5), 3);
        assert_eq!(reflect(5, 5), 3);
        assert_eq!(reflect(7, 5), 1);
        assert_eq!(reflect(2, 5), 2);
        let mut m = Map::zeros(3, 4, 1);
        for (i, v) in m.data.iter_mut().enumerate() {
            *v = i as f32;
        }
        let p = m.reflect_padded(1);
        // Row -1 is row 1; column -1 is column 1; the corner is the source pixel (1, 1).
        assert_eq!(&p[..6], &[5.0, 4.0, 5.0, 6.0, 7.0, 6.0]);
        assert_eq!(&p[6..12], &[1.0, 0.0, 1.0, 2.0, 3.0, 2.0]);
        assert_eq!(&p[24..30], &[5.0, 4.0, 5.0, 6.0, 7.0, 6.0]);
    }

    /// The definition in `f64`: a `k x k` convolution of the reflect-padded map with a stride.
    #[allow(clippy::too_many_arguments)]
    fn naive_conv(
        x: &Map,
        wt: &[f32],
        bias: &[f32],
        cout: usize,
        k: usize,
        stride: usize,
        pad: usize,
    ) -> Vec<f64> {
        let p = x.reflect_padded(pad);
        let (ph, pw) = (x.h + 2 * pad, x.w + 2 * pad);
        let (oh, ow) = ((ph - k) / stride + 1, (pw - k) / stride + 1);
        let mut out = vec![0.0f64; oh * ow * cout];
        for y in 0..oh {
            for xx in 0..ow {
                for o in 0..cout {
                    let mut acc = f64::from(bias[o]);
                    for c in 0..x.c {
                        for ky in 0..k {
                            for kx in 0..k {
                                acc += f64::from(
                                    p[((y * stride + ky) * pw + xx * stride + kx) * x.c + c],
                                ) * f64::from(wt[((o * x.c + c) * k + ky) * k + kx]);
                            }
                        }
                    }
                    out[(y * ow + xx) * cout + o] = acc;
                }
            }
        }
        out
    }

    #[test]
    fn the_strided_convolution_is_the_definition() {
        let mut rng = Lcg(3);
        for &(h, w, cin, cout, k, stride, pad) in &[
            (8, 8, 4, 20, 7, 1, 3),
            (9, 11, 5, 17, 3, 2, 1),
            (8, 8, 16, 33, 3, 1, 1),
        ] {
            let x = Map {
                h,
                w,
                c: cin,
                data: rng.vec(h * w * cin),
            };
            let wt = rng.vec(cout * cin * k * k);
            let bias = rng.vec(cout);
            let mut t = weights(vec![
                ("c.weight", vec![cout, cin, k, k], wt.clone()),
                ("c.bias", vec![cout], bias.clone()),
            ]);
            let conv = Conv::load(&mut t, "c", cout, cin, k, stride).expect("loads");
            let padded = x.reflect_padded(pad);
            let got = conv.forward(&padded, h + 2 * pad, w + 2 * pad, Act::None, None);
            let want = naive_conv(&x, &wt, &bias, cout, k, stride, pad);
            assert_eq!(got.data.len(), want.len());
            for (g, w) in got.data.iter().zip(&want) {
                assert!((f64::from(*g) - w).abs() < 1e-4, "{h}x{w} k{k} s{stride}");
            }
        }
    }

    #[test]
    fn a_convolution_over_two_weight_blocks_is_one_over_the_concatenated_channels() {
        let mut rng = Lcg(9);
        let (h, w, ca, cb, cout) = (6, 7, 3, 5, 9);
        let a = Map {
            h,
            w,
            c: ca,
            data: rng.vec(h * w * ca),
        };
        let b = Map {
            h,
            w,
            c: cb,
            data: rng.vec(h * w * cb),
        };
        let (wa, wb) = (rng.vec(cout * ca * 9), rng.vec(cout * cb * 9));
        let conv = Conv::from_oihw(&[(&wa, ca), (&wb, cb)], cout, 3, 1, None);
        let x = Map::concat(&a, &b);
        let got = conv.forward(&x.reflect_padded(1), h + 2, w + 2, Act::None, None);
        let (ya, yb) = (
            naive_conv(&a, &wa, &vec![0.0; cout], cout, 3, 1, 1),
            naive_conv(&b, &wb, &vec![0.0; cout], cout, 3, 1, 1),
        );
        for i in 0..got.data.len() {
            assert!((f64::from(got.data[i]) - ya[i] - yb[i]).abs() < 1e-4, "{i}");
        }
        let back = x.channels(ca, ca + cb);
        assert_eq!(back.data, b.data);
    }

    #[test]
    fn the_transposed_convolution_is_the_definition() {
        let mut rng = Lcg(12);
        for &(h, w, cin, cout) in &[(1, 1, 3, 4), (3, 4, 5, 6), (5, 5, 16, 20)] {
            let x = Map {
                h,
                w,
                c: cin,
                data: rng.vec(h * w * cin),
            };
            let wt = rng.vec(cin * cout * 9);
            let bias = rng.vec(cout);
            let mut t = weights(vec![
                ("t.weight", vec![cin, cout, 3, 3], wt.clone()),
                ("t.bias", vec![cout], bias.clone()),
            ]);
            let tc = TConv::load(&mut t, "t", cin, cout).expect("loads");
            let got = tc.forward(&x, Act::None);
            assert_eq!((got.h, got.w), (2 * h, 2 * w));
            // PyTorch's definition: scatter every input pixel through the kernel at o = 2 i - 1 + k, keep o in 0..2n.
            let mut want = vec![0.0f64; 4 * h * w * cout];
            for p in 0..4 * h * w {
                for o in 0..cout {
                    want[p * cout + o] = f64::from(bias[o]);
                }
            }
            for iy in 0..h {
                for ix in 0..w {
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let (oy, ox) = (2 * iy as isize - 1 + ky, 2 * ix as isize - 1 + kx);
                            if oy < 0 || ox < 0 || oy >= 2 * h as isize || ox >= 2 * w as isize {
                                continue;
                            }
                            for o in 0..cout {
                                for i in 0..cin {
                                    want[((oy as usize) * 2 * w + ox as usize) * cout + o] +=
                                        f64::from(x.data[(iy * w + ix) * cin + i])
                                            * f64::from(
                                                wt[((i * cout + o) * 3 + ky as usize) * 3
                                                    + kx as usize],
                                            );
                                }
                            }
                        }
                    }
                }
            }
            for (i, (g, w)) in got.data.iter().zip(&want).enumerate() {
                assert!(
                    (f64::from(*g) - w).abs() < 1e-4,
                    "{h}x{w} value {i}: {g} {w}"
                );
            }
        }
    }

    #[test]
    fn the_elementwise_passes() {
        let mut x = vec![-1.0f32, 2.0, -3.0, 4.0];
        relu_in_place(&mut x);
        assert_eq!(x, [0.0, 2.0, 0.0, 4.0]);
        add_in_place(&mut x, &[1.0, 1.0, 1.0, 1.0]);
        assert_eq!(x, [1.0, 3.0, 1.0, 5.0]);
        let mut y = vec![-1.0f32, 2.0];
        relu_then_add_in_place(&mut y, &[10.0, 10.0]);
        assert_eq!(y, [10.0, 12.0]);
    }
}
