//! The picture-side maths of MoGe-2: the antialiased bilinear resize into the network, the plain bilinear resize out of it,
//! the token grid, and the least-squares solve of the focal length and the depth shift.

use rayon::prelude::*;

use super::decoder::{linspace_uv, uv_spans};

/// The token grid of a picture and a token count: `(base_h, base_w)` = `round(sqrt(tokens / aspect))` and
/// `round(sqrt(tokens * aspect))`, halves to even as Python's `round` (`MoGeModel.forward`).
pub fn token_grid(width: usize, height: usize, tokens: usize) -> (usize, usize) {
    let aspect = width as f64 / height as f64;
    let t = tokens as f64;
    (
        (t / aspect).sqrt().round_ties_even() as usize,
        (t * aspect).sqrt().round_ties_even() as usize,
    )
}

/// One axis of PyTorch's antialiased bilinear resize (`F.interpolate(..., 'bilinear', antialias=True)`): for each output
/// index the first source index and the weights (a triangle filter that widens by the scale when shrinking, normalised).
fn aa_axis(n_in: usize, n_out: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = n_in as f64 / n_out as f64;
    let support = if scale >= 1.0 { scale } else { 1.0 };
    let inv = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    (0..n_out)
        .map(|o| {
            let center = scale * (o as f64 + 0.5);
            let min = ((center - support + 0.5) as i64).max(0) as usize;
            let max = ((center + support + 0.5) as i64).min(n_in as i64) as usize;
            let mut w: Vec<f64> = (min..max)
                .map(|j| {
                    let x = ((j as f64 - center + 0.5) * inv).abs();
                    if x < 1.0 { 1.0 - x } else { 0.0 }
                })
                .collect();
            let total: f64 = w.iter().sum();
            for v in &mut w {
                *v /= total;
            }
            (min, w.into_iter().map(|v| v as f32).collect())
        })
        .collect()
}

/// Resizes `[sh][sw][3]` to `[dh][dw][3]` as `F.interpolate(mode='bilinear', align_corners=False, antialias=True)` does: the
/// width and then the height, in `f32`.
pub fn resize_antialiased(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let (ax, ay) = (aa_axis(sw, dw), aa_axis(sh, dh));
    // Width first: `[sh][dw][3]`.
    let mut mid = vec![0.0f32; sh * dw * 3];
    mid.par_chunks_mut(dw * 3).enumerate().for_each(|(y, row)| {
        let line = &src[y * sw * 3..(y + 1) * sw * 3];
        for (x, dst) in row.chunks_exact_mut(3).enumerate() {
            let (min, w) = &ax[x];
            let mut acc = [0.0f32; 3];
            for (j, &wt) in w.iter().enumerate() {
                for ch in 0..3 {
                    acc[ch] += wt * line[(min + j) * 3 + ch];
                }
            }
            dst.copy_from_slice(&acc);
        }
    });
    let mut out = vec![0.0f32; dh * dw * 3];
    out.par_chunks_mut(dw * 3).enumerate().for_each(|(y, row)| {
        let (min, w) = &ay[y];
        for (x, dst) in row.chunks_exact_mut(3).enumerate() {
            let mut acc = [0.0f32; 3];
            for (j, &wt) in w.iter().enumerate() {
                for ch in 0..3 {
                    acc[ch] += wt * mid[((min + j) * dw + x) * 3 + ch];
                }
            }
            dst.copy_from_slice(&acc);
        }
    });
    out
}

/// The ImageNet mean of MoGe's `image_mean` buffer, as the checkpoint states it before the weights file stores it in f16.
pub const IMAGE_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
/// The ImageNet standard deviation of MoGe's `image_std` buffer (see [`IMAGE_MEAN`]).
pub const IMAGE_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// The network input of a picture (`[h][w][3]`, 0 to 1): resized to `[14 bh][14 bw]` with antialiasing, then
/// `(x - mean) / std`. The runtime passes the two buffers of the weights file (stored in f16, as the oracle's code reads
/// them); [`IMAGE_MEAN`] and [`IMAGE_STD`] are the values they round from.
pub fn prepare(
    rgb: &[f32],
    width: usize,
    height: usize,
    bh: usize,
    bw: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let mut out = resize_antialiased(rgb, width, height, bw * 14, bh * 14);
    out.par_chunks_mut(3 * 1024).for_each(|chunk| {
        for px in chunk.chunks_exact_mut(3) {
            for ch in 0..3 {
                px[ch] = (px[ch] - mean[ch]) / std[ch];
            }
        }
    });
    out
}

/// A plain bilinear resize (`align_corners=False`, no antialiasing, PyTorch's source index) of `[sh][sw][c]` to
/// `[dh][dw][c]`.
pub fn resize_bilinear(
    src: &[f32],
    sw: usize,
    sh: usize,
    c: usize,
    dw: usize,
    dh: usize,
) -> Vec<f32> {
    let axis = |n_in: usize, n_out: usize| -> Vec<(usize, usize, f32)> {
        let scale = n_in as f32 / n_out as f32;
        (0..n_out)
            .map(|o| {
                let s = (scale * (o as f32 + 0.5) - 0.5).max(0.0);
                let i0 = (s as usize).min(n_in - 1);
                let i1 = if i0 + 1 < n_in { i0 + 1 } else { i0 };
                (i0, i1, s - i0 as f32)
            })
            .collect()
    };
    let (ax, ay) = (axis(sw, dw), axis(sh, dh));
    let mut out = vec![0.0f32; dh * dw * c];
    out.par_chunks_mut(dw * c).enumerate().for_each(|(y, row)| {
        let (y0, y1, ly) = ay[y];
        for (x, dst) in row.chunks_exact_mut(c).enumerate() {
            let (x0, x1, lx) = ax[x];
            for (ch, d) in dst.iter_mut().enumerate() {
                let at = |yy: usize, xx: usize| src[(yy * sw + xx) * c + ch];
                let top = (1.0 - lx) * at(y0, x0) + lx * at(y0, x1);
                let bottom = (1.0 - lx) * at(y1, x0) + lx * at(y1, x1);
                *d = (1.0 - ly) * top + ly * bottom;
            }
        }
    });
    out
}

/// The least-squares fit of the focal length and the depth shift of an affine point map (`solve_optimal_focal_shift`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FocalShift {
    /// The focal length relative to half the image diagonal.
    pub focal: f64,
    /// The shift added to the points' z.
    pub shift: f64,
    /// Whether the solver ended by one of its convergence tests (not by running out of evaluations).
    pub converged: bool,
}

/// The pixels the solve reads: the picture's points and mask sampled to 64 x 64 by nearest neighbour (`recover_focal_shift`),
/// with the view-plane UV of the same pixels. Returns `(uv, xy, z)` of the pixels the mask keeps.
pub fn solve_samples(
    points: &[[f32; 3]],
    mask: &[bool],
    width: usize,
    height: usize,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>, Vec<f64>) {
    const SIDE: usize = 64;
    let (sx, sy) = uv_spans(width as f64 / height as f64);
    let (us, vs) = (linspace_uv(width, sx), linspace_uv(height, sy));
    let pick = |n_in: usize, d: usize| -> usize {
        let scale = n_in as f32 / SIDE as f32;
        ((d as f32 * scale).floor() as usize).min(n_in - 1)
    };
    let (mut uv, mut xy, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for dy in 0..SIDE {
        let y = pick(height, dy);
        for dx in 0..SIDE {
            let x = pick(width, dx);
            let i = y * width + x;
            if mask[i] {
                let p = points[i];
                uv.push([f64::from(us[x]), f64::from(vs[y])]);
                xy.push([f64::from(p[0]), f64::from(p[1])]);
                z.push(f64::from(p[2]));
            }
        }
    }
    (uv, xy, z)
}

/// The residuals `focal * xy / (z + shift) - uv` of the best focal for that shift, and that focal.
fn residuals(uv: &[[f64; 2]], xy: &[[f64; 2]], z: &[f64], shift: f64) -> (Vec<f64>, f64) {
    let (mut num, mut den) = (0.0, 0.0);
    for ((u, p), &zz) in uv.iter().zip(xy).zip(z) {
        let d = zz + shift;
        let q = [p[0] / d, p[1] / d];
        num += q[0] * u[0] + q[1] * u[1];
        den += q[0] * q[0] + q[1] * q[1];
    }
    let f = num / den;
    let mut r = Vec::with_capacity(2 * uv.len());
    for ((u, p), &zz) in uv.iter().zip(xy).zip(z) {
        let d = zz + shift;
        r.push(f * (p[0] / d) - u[0]);
        r.push(f * (p[1] / d) - u[1]);
    }
    (r, f)
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Solves `min |focal * xy / (z + shift) - uv|` over the shift (the focal being the least-squares one for each shift), from a
/// shift of 0: one Levenberg-Marquardt variable as MINPACK's `lmdif` runs it for `scipy.optimize.least_squares(...,
/// method='lm', ftol=1e-3)` (a forward-difference Jacobian, a trust region started at 100 times the size of the start, the
/// same acceptance and radius rules, the same three stopping tests, at most 100 evaluations), so that the answer is the
/// authors' to their loose tolerance and not a tighter one. With fewer than two samples the answer is the authors' default
/// (focal 1, shift 0).
pub fn solve_focal_shift(uv: &[[f64; 2]], xy: &[[f64; 2]], z: &[f64]) -> FocalShift {
    const FTOL: f64 = 1e-3;
    const XTOL: f64 = 1e-8;
    const GTOL: f64 = 1e-8;
    const MAX_EVALS: usize = 100;
    const EPS: f64 = 1.490_116_119_384_765_6e-8;
    if uv.len() < 2 {
        return FocalShift {
            focal: 1.0,
            shift: 0.0,
            converged: true,
        };
    }
    let eval = |s: f64| residuals(uv, xy, z, s).0;
    let mut evals = 0usize;
    let mut x = 0.0f64;
    let mut f0 = eval(x);
    evals += 1;
    let mut fnorm = norm(&f0);
    let mut delta = 0.0f64;
    let mut diag = 0.0f64;
    let mut par = 0.0f64;
    let mut converged = false;
    let mut first = true;
    'outer: loop {
        // The Jacobian by forward difference.
        let h = if x == 0.0 { EPS } else { EPS * x.abs() };
        let f1 = eval(x + h);
        evals += 1;
        let jac: Vec<f64> = f1.iter().zip(&f0).map(|(a, b)| (a - b) / h).collect();
        let jnorm = norm(&jac);
        if jnorm == 0.0 || fnorm == 0.0 {
            converged = true;
            break;
        }
        // The gradient test (`gtol`): the cosine of the angle between the residual and the Jacobian's column.
        let jtf: f64 = jac.iter().zip(&f0).map(|(a, b)| a * b).sum();
        if jtf.abs() / (jnorm * fnorm) <= GTOL {
            converged = true;
            break;
        }
        // Scaling by the column norm (mode 1): the largest seen.
        diag = diag.max(jnorm);
        if first {
            let xnorm = (diag * x).abs();
            delta = if xnorm == 0.0 { 100.0 } else { 100.0 * xnorm };
            first = false;
        }
        loop {
            // The Gauss-Newton step, cut to the trust region when it is longer than 1.1 of it.
            let gn = -jtf / (jnorm * jnorm);
            let (p, par_now) = if (diag * gn).abs() <= 1.1 * delta {
                (gn, 0.0)
            } else {
                let p = gn.signum() * delta / diag;
                let par_now = ((jtf.abs() * diag / delta) - jnorm * jnorm) / (diag * diag);
                (p, par_now.max(0.0))
            };
            par = par_now;
            let pnorm = (diag * p).abs();
            let xt = x + p;
            let ft = eval(xt);
            evals += 1;
            let fnorm1 = norm(&ft);
            let actred = if 0.1 * fnorm1 < fnorm {
                1.0 - (fnorm1 / fnorm).powi(2)
            } else {
                -1.0
            };
            let temp1 = jnorm * p.abs() / fnorm;
            let temp2 = par.sqrt() * pnorm / fnorm;
            let prered = temp1 * temp1 + 2.0 * temp2 * temp2;
            let dirder = -(temp1 * temp1 + temp2 * temp2);
            let ratio = if prered != 0.0 { actred / prered } else { 0.0 };
            if ratio <= 0.25 {
                let mut temp = if actred >= 0.0 {
                    0.5
                } else {
                    0.5 * dirder / (dirder + 0.5 * actred)
                };
                if 0.1 * fnorm1 >= fnorm || temp < 0.1 {
                    temp = 0.1;
                }
                delta = temp * delta.min(pnorm / 0.1);
                par /= temp;
            } else if par == 0.0 || ratio >= 0.75 {
                delta = pnorm / 0.5;
                par *= 0.5;
            }
            if ratio >= 1e-4 {
                x = xt;
                f0 = ft;
                fnorm = fnorm1;
            }
            let xnorm = (diag * x).abs();
            if actred.abs() <= FTOL && prered <= FTOL && 0.5 * ratio <= 1.0 {
                converged = true;
                break 'outer;
            }
            if delta <= XTOL * xnorm {
                converged = true;
                break 'outer;
            }
            if evals >= MAX_EVALS {
                break 'outer;
            }
            if ratio >= 1e-4 {
                break;
            }
        }
    }
    let _ = par;
    let (_, focal) = residuals(uv, xy, z, x);
    FocalShift {
        focal,
        shift: x,
        converged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_token_grid_follows_python_round() {
        assert_eq!(token_grid(512, 512, 3600), (60, 60));
        assert_eq!(token_grid(512, 341, 3600), (49, 74));
        // 1200 tokens of a 3:2 picture: sqrt(800) = 28.28, sqrt(1800) = 42.43.
        assert_eq!(token_grid(300, 200, 1200), (28, 42));
        assert_eq!(token_grid(100, 100, 1), (1, 1));
    }

    #[test]
    fn an_identity_resize_changes_nothing_and_a_halving_averages() {
        let src: Vec<f32> = (0..6 * 4 * 3).map(|i| (i % 17) as f32 / 17.0).collect();
        let same = resize_antialiased(&src, 6, 4, 6, 4);
        for (a, b) in same.iter().zip(&src) {
            assert!((a - b).abs() < 1e-6);
        }
        // Halving a constant picture gives the constant.
        let flat = vec![0.37f32; 8 * 8 * 3];
        for v in resize_antialiased(&flat, 8, 8, 4, 4) {
            assert!((v - 0.37).abs() < 1e-6);
        }
        // Shrinking by two: the first output's triangle (support 2, centre 1) takes samples 0 to 2 with weights 0.75, 0.75 and
        // 0.25, renormalised by 1.75: 0.75 / 1.75 of the middle sample.
        let line: Vec<f32> = [0.0f32, 1.0, 0.0, 1.0]
            .iter()
            .flat_map(|&v| [v; 3])
            .collect();
        let half = resize_antialiased(&line, 4, 1, 2, 1);
        assert!((half[0] - 0.75 / 1.75).abs() < 1e-6, "{half:?}");
        // Upsizing is plain bilinear.
        let up = resize_antialiased(&[0.0, 0.0, 0.0, 1.0, 1.0, 1.0], 2, 1, 4, 1);
        assert!(
            (up[3] - 0.25).abs() < 1e-6 && (up[6] - 0.75).abs() < 1e-6,
            "{up:?}"
        );
    }

    #[test]
    fn the_plain_resize_is_pytorchs() {
        // 2 -> 4 with align_corners false: sources -0.25 (held at 0), 0.25, 0.75, 1.25 (held at the last pair).
        let src = [0.0f32, 1.0];
        let up = resize_bilinear(&src, 2, 1, 1, 4, 1);
        let want = [0.0, 0.25, 0.75, 1.0];
        for (a, b) in up.iter().zip(want) {
            assert!((a - b).abs() < 1e-6, "{up:?}");
        }
    }

    #[test]
    fn the_solve_recovers_a_known_focal_and_shift() {
        // Points of a plane z = 3 + 0.4 x seen by a camera of focal f (relative to half the diagonal), written as an affine map
        // with a shift of -1.2 in z.
        let (f_true, shift_true) = (1.3f64, -1.2f64);
        let (mut uv, mut xy, mut z) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..24 {
            for j in 0..24 {
                let (u, v) = (-0.45 + 0.9 * i as f64 / 23.0, -0.3 + 0.6 * j as f64 / 23.0);
                let depth = 3.0 + 1.5 * u + 0.8 * v;
                // x = u * depth / f, y = v * depth / f; z stored without the shift.
                uv.push([u, v]);
                xy.push([u * depth / f_true, v * depth / f_true]);
                z.push(depth - shift_true);
            }
        }
        let s = solve_focal_shift(&uv, &xy, &z);
        assert!((s.shift - shift_true).abs() < 2e-3, "{s:?}");
        assert!((s.focal - f_true).abs() < 2e-3 * f_true, "{s:?}");
        assert!(s.converged);
        // Fewer than two samples: the authors' defaults.
        let d = solve_focal_shift(&[], &[], &[]);
        assert_eq!((d.focal, d.shift), (1.0, 0.0));
    }
}
