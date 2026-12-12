//! `rfft2` and `irfft2` over square power-of-two maps, in `f64`, on the radix-2 transform of `ym-color`
//! ([`ym_color::illum::fft::Fft2`]), with the conventions of PyTorch's `torch.fft.rfftn(norm="ortho")` and
//! `torch.fft.irfftn(s=(n, n), norm="ortho")` that the Fourier units of Big-LaMa use.
//!
//! The forward transform of a real `n x n` map keeps the `n / 2 + 1` non-negative horizontal frequencies. The inverse
//! takes such a half spectrum back to a real map with the semantics of a complex-to-real transform: the vertical
//! transform is a full complex one, and the horizontal one reads the bins `0` and `n / 2` through their real part only
//! (a half spectrum that is not Hermitian there is not an error; PyTorch drops the imaginary part and so do we). Both
//! directions scale by `1 / n` (the square root of `n * n`).
//!
//! Every channel is transformed on its own, in a fixed order, so the bits do not depend on how the channels are
//! shared between threads.

use ym_color::illum::fft::Fft2;

/// The transforms of one map size.
#[derive(Debug, Clone)]
pub(crate) struct Spectral {
    n: usize,
    fft: Fft2,
}

impl Spectral {
    /// Tables for `n x n` maps; `n` must be a power of two of at least 2 (checked by the caller).
    pub(crate) fn new(n: usize) -> Self {
        Self {
            n,
            fft: Fft2::new(n),
        }
    }

    /// The side of the maps.
    pub(crate) fn n(&self) -> usize {
        self.n
    }

    /// The number of horizontal frequencies a real map keeps, `n / 2 + 1`.
    pub(crate) fn half(&self) -> usize {
        self.n / 2 + 1
    }

    /// `rfft2` with `norm="ortho"` of the real map `x` (`n * n` values, row-major), into `re` and `im`
    /// (`n * half` values each, row-major over `(ky, kx)`). `scratch` is two buffers of `n * n` values.
    pub(crate) fn forward(
        &self,
        x: &[f64],
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut (Vec<f64>, Vec<f64>),
    ) {
        let (n, half) = (self.n, self.half());
        debug_assert_eq!(x.len(), n * n);
        debug_assert!(re.len() == n * half && im.len() == n * half);
        let (a, b) = scratch;
        a.clear();
        a.extend_from_slice(x);
        b.clear();
        b.resize(n * n, 0.0);
        self.fft.forward(a, b);
        let scale = 1.0 / n as f64;
        for ky in 0..n {
            for kx in 0..half {
                re[ky * half + kx] = a[ky * n + kx] * scale;
                im[ky * half + kx] = b[ky * n + kx] * scale;
            }
        }
    }

    /// `irfft2` with `norm="ortho"` and output size `n x n` of the half spectrum `re`, `im` (`n * half` values each) into `out`
    /// (`n * n` values). `scratch` is two buffers of `n * n` values.
    ///
    /// The half spectrum is completed to a full one by `G[ky][n - kx] = conj(F[(n - ky) % n][kx])` and put through the
    /// complex inverse; the real part of the result is the complex-to-real transform of the half spectrum (the imaginary
    /// part is what the bins `0` and `n / 2` carry beyond a Hermitian spectrum, which PyTorch drops).
    pub(crate) fn inverse(
        &self,
        re: &[f64],
        im: &[f64],
        out: &mut [f64],
        scratch: &mut (Vec<f64>, Vec<f64>),
    ) {
        let (n, half) = (self.n, self.half());
        debug_assert!(re.len() == n * half && im.len() == n * half);
        debug_assert_eq!(out.len(), n * n);
        let (a, b) = scratch;
        a.clear();
        a.resize(n * n, 0.0);
        b.clear();
        b.resize(n * n, 0.0);
        for ky in 0..n {
            let mirror = (n - ky) % n;
            for kx in 0..half {
                a[ky * n + kx] = re[ky * half + kx];
                b[ky * n + kx] = im[ky * half + kx];
            }
            // Bins n/2 + 1 .. n - 1 are the conjugates of bins n/2 - 1 .. 1 of the mirrored row.
            for kx in half..n {
                a[ky * n + kx] = re[mirror * half + (n - kx)];
                b[ky * n + kx] = -im[mirror * half + (n - kx)];
            }
        }
        self.fft.inverse(a, b);
        // `inverse` divides by n * n; ortho divides by n.
        let scale = n as f64;
        for (o, &v) in out.iter_mut().zip(a.iter()) {
            *o = v * scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
            })
            .collect()
    }

    /// The definition: `X[ky][kx] = (1 / n) sum_{y, x} x[y][x] e^{-2 pi i (ky y + kx x) / n}`.
    fn naive(n: usize, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let half = n / 2 + 1;
        let (mut re, mut im) = (vec![0.0; n * half], vec![0.0; n * half]);
        for ky in 0..n {
            for kx in 0..half {
                let (mut sr, mut si) = (0.0, 0.0);
                for y in 0..n {
                    for xx in 0..n {
                        let ang = -2.0
                            * std::f64::consts::PI
                            * ((ky * y + kx * xx) % n) as f64
                            / n as f64;
                        sr += x[y * n + xx] * ang.cos();
                        si += x[y * n + xx] * ang.sin();
                    }
                }
                re[ky * half + kx] = sr / n as f64;
                im[ky * half + kx] = si / n as f64;
            }
        }
        (re, im)
    }

    #[test]
    fn the_forward_transform_is_the_orthonormal_definition_and_the_inverse_undoes_it() {
        for n in [2usize, 4, 8, 16] {
            let half = n / 2 + 1;
            let x = pseudo(n * n, 7 + n as u64);
            let sp = Spectral::new(n);
            let mut scratch = (Vec::new(), Vec::new());
            let (mut re, mut im) = (vec![0.0; n * half], vec![0.0; n * half]);
            sp.forward(&x, &mut re, &mut im, &mut scratch);
            let (wr, wi) = naive(n, &x);
            for i in 0..n * half {
                assert!((re[i] - wr[i]).abs() < 1e-12, "n={n} re[{i}]");
                assert!((im[i] - wi[i]).abs() < 1e-12, "n={n} im[{i}]");
            }
            let mut back = vec![0.0; n * n];
            sp.inverse(&re, &im, &mut back, &mut scratch);
            for i in 0..n * n {
                assert!((back[i] - x[i]).abs() < 1e-12, "n={n} round trip [{i}]");
            }
        }
    }

    /// `irfft2` of an arbitrary half spectrum, by the definition of a complex-to-real transform: the vertical inverse
    /// transform is complex, then each row is inverted with the imaginary parts of bins 0 and n/2 dropped.
    fn naive_inverse(n: usize, re: &[f64], im: &[f64]) -> Vec<f64> {
        let half = n / 2 + 1;
        let tau = 2.0 * std::f64::consts::PI;
        // H[y][kx] = sum_ky F[ky][kx] e^{+2 pi i ky y / n}
        let mut hr = vec![0.0; n * half];
        let mut hi = vec![0.0; n * half];
        for y in 0..n {
            for kx in 0..half {
                let (mut sr, mut si) = (0.0, 0.0);
                for ky in 0..n {
                    let ang = tau * ((ky * y) % n) as f64 / n as f64;
                    let (c, s) = (ang.cos(), ang.sin());
                    sr += re[ky * half + kx] * c - im[ky * half + kx] * s;
                    si += re[ky * half + kx] * s + im[ky * half + kx] * c;
                }
                hr[y * half + kx] = sr;
                hi[y * half + kx] = si;
            }
        }
        let mut out = vec![0.0; n * n];
        for y in 0..n {
            for x in 0..n {
                let mut acc = hr[y * half];
                if n >= 2 {
                    acc += hr[y * half + n / 2] * if x % 2 == 0 { 1.0 } else { -1.0 };
                }
                for kx in 1..n / 2 {
                    let ang = tau * ((kx * x) % n) as f64 / n as f64;
                    acc += 2.0 * (hr[y * half + kx] * ang.cos() - hi[y * half + kx] * ang.sin());
                }
                out[y * n + x] = acc / n as f64;
            }
        }
        out
    }

    #[test]
    fn the_inverse_of_a_spectrum_that_is_not_hermitian_drops_the_imaginary_edge_bins() {
        for n in [2usize, 4, 8, 16] {
            let half = n / 2 + 1;
            let re = pseudo(n * half, 31 + n as u64);
            let im = pseudo(n * half, 77 + n as u64);
            let sp = Spectral::new(n);
            let mut scratch = (Vec::new(), Vec::new());
            let mut got = vec![0.0; n * n];
            sp.inverse(&re, &im, &mut got, &mut scratch);
            let want = naive_inverse(n, &re, &im);
            for i in 0..n * n {
                assert!((got[i] - want[i]).abs() < 1e-12, "n={n} [{i}]");
            }
        }
    }
}
