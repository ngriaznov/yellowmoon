//! Telea's Fast Marching inpainting (`docs/37` section 3.4, "Thin marks").
//!
//! Our own implementation from the paper: A. Telea, "An Image Inpainting Technique Based on the Fast Marching
//! Method", Journal of Graphics Tools 9(1), 2004. No code of OpenCV or of any other project was read or copied.
//!
//! The unknown pixels are filled in the order of their arrival time `T` from the boundary (the eikonal equation
//! `|grad T| = 1`, solved with a min-heap). When a pixel joins the narrow band it takes the weighted mean, over the
//! known pixels `q` within the radius `eps`, of the first-order estimates `I(q) + grad I(q) . (p - q)`, with the
//! paper's weight `w = dir * dst * lev`:
//!
//! * `dir = |(p - q) . N| / |p - q|`, `N = grad T(p)`: pixels along the direction in which the boundary advances
//!   count more;
//! * `dst = 1 / |p - q|^2` (`d0 = 1`): near pixels count more;
//! * `lev = 1 / (1 + |T(p) - T(q)|)` (`T0 = 1`): pixels at the same distance from the boundary count more.
//!
//! **Where `grad I(q)` is read** (our change to the paper, OR-F13): from a smoothed picture, a Gaussian of sigma
//! [`GRADIENT_SIGMA_PX`] normalised over the pixels that were known at the start. Read pixel to pixel, the slopes of
//! noise are carried into the hole and leave light and dark dots; smoothed, they average out and a ramp of the
//! picture stays. The average next to the hole leans away from it, so the gradient there is a little short: a linear
//! picture is continued closely, not exactly, and on a steep ramp under a wide hole a faint crease can be left. The
//! estimate starts from the pixel `I(q)` itself, which is not smoothed.
//!
//! There is no random part; the heap breaks ties by the pixel's index, and the smoothed picture is made before the
//! march from the known pixels alone, so the result is a function of the inputs.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::holes::nearest_sq;

const KNOWN: u8 = 0;
const BAND: u8 = 1;
const INSIDE: u8 = 2;
const FAR: f64 = 1e6;

/// The default radius `eps` of the ball of known pixels, in pixels (the paper's 3 to 5).
pub const DEFAULT_RADIUS_PX: f64 = 5.0;

/// The sigma, in pixels, of the Gaussian that smooths the picture the gradient is read from.
pub const GRADIENT_SIGMA_PX: f64 = 2.0;

struct Marching<'a> {
    w: usize,
    h: usize,
    px: &'a mut [[f64; 3]],
    flag: Vec<u8>,
    /// Arrival time from the boundary into the unknown region (0 on known pixels).
    arrival: Vec<f64>,
    /// `T` as the inpainting reads it: continuous across the boundary, negative outside.
    signed: Vec<f64>,
    radius: f64,
    /// The gradient of the smoothed known picture at every pixel, per channel `[d/dx, d/dy]`.
    gradient: Vec<[[f64; 2]; 3]>,
}

impl Marching<'_> {
    /// The arrival time at `i` from the known and finished pixels round it (the eikonal update).
    fn solve(&self, i: usize) -> f64 {
        let (x, y) = (i % self.w, i / self.w);
        let known = |nx: i64, ny: i64| -> f64 {
            if nx < 0 || ny < 0 || nx >= self.w as i64 || ny >= self.h as i64 {
                return f64::INFINITY;
            }
            let n = ny as usize * self.w + nx as usize;
            if self.flag[n] == KNOWN {
                self.arrival[n]
            } else {
                f64::INFINITY
            }
        };
        let (x, y) = (x as i64, y as i64);
        let a = known(x - 1, y).min(known(x + 1, y));
        let b = known(x, y - 1).min(known(x, y + 1));
        match (a.is_finite(), b.is_finite()) {
            (true, true) => {
                if (a - b).abs() < 1.0 {
                    0.5 * (a + b + (2.0 - (a - b) * (a - b)).sqrt())
                } else {
                    a.min(b) + 1.0
                }
            }
            (true, false) => a + 1.0,
            (false, true) => b + 1.0,
            (false, false) => FAR,
        }
    }

    /// The gradient of `signed` at `i` over the pixels that are not `INSIDE` (central where both sides are, else one
    /// sided, else 0).
    fn grad_t(&self, i: usize) -> [f64; 2] {
        let (x, y) = ((i % self.w) as i64, (i / self.w) as i64);
        let at = |nx: i64, ny: i64| -> Option<f64> {
            if nx < 0 || ny < 0 || nx >= self.w as i64 || ny >= self.h as i64 {
                return None;
            }
            let n = ny as usize * self.w + nx as usize;
            (self.flag[n] != INSIDE).then(|| self.signed[n])
        };
        let c = self.signed[i];
        let d = |lo: Option<f64>, hi: Option<f64>| match (lo, hi) {
            (Some(l), Some(h)) => 0.5 * (h - l),
            (None, Some(h)) => h - c,
            (Some(l), None) => c - l,
            (None, None) => 0.0,
        };
        [d(at(x - 1, y), at(x + 1, y)), d(at(x, y - 1), at(x, y + 1))]
    }

    /// Fills the pixel `i` from the known pixels within the radius (the paper's equation).
    fn inpaint(&mut self, i: usize) {
        let (x, y) = ((i % self.w) as i64, (i / self.w) as i64);
        let n = self.grad_t(i);
        let tp = self.signed[i];
        let r = self.radius.ceil() as i64;
        let r2 = self.radius * self.radius;
        let mut sum_w = 0.0;
        let mut acc = [0.0f64; 3];
        for dy in -r..=r {
            for dx in -r..=r {
                let d2 = (dx * dx + dy * dy) as f64;
                if (dx == 0 && dy == 0) || d2 > r2 {
                    continue;
                }
                let (qx, qy) = (x + dx, y + dy);
                if qx < 0 || qy < 0 || qx >= self.w as i64 || qy >= self.h as i64 {
                    continue;
                }
                let q = qy as usize * self.w + qx as usize;
                if self.flag[q] != KNOWN {
                    continue;
                }
                // r = p - q
                let (rx, ry) = (-dx as f64, -dy as f64);
                let dist = d2.sqrt();
                let dir = ((rx * n[0] + ry * n[1]) / dist).abs().max(1e-6);
                let dst = 1.0 / d2;
                let lev = 1.0 / (1.0 + (tp - self.signed[q]).abs());
                let wgt = dir * dst * lev;
                let g = self.gradient[q];
                for ch in 0..3 {
                    acc[ch] += wgt * (self.px[q][ch] + g[ch][0] * rx + g[ch][1] * ry);
                }
                sum_w += wgt;
            }
        }
        if sum_w > 0.0 {
            for (v, a) in self.px[i].iter_mut().zip(acc) {
                *v = a / sum_w;
            }
        }
    }
}

/// The gradient at every pixel of the picture smoothed by a Gaussian of [`GRADIENT_SIGMA_PX`] that is normalised over
/// the known pixels: central differences where the smoothed picture has both neighbors (it has a value wherever a known
/// pixel is within three sigma), else one sided, else 0.
fn smoothed_gradient(w: usize, h: usize, px: &[[f64; 3]], unknown: &[bool]) -> Vec<[[f64; 2]; 3]> {
    let reach = (3.0 * GRADIENT_SIGMA_PX).ceil() as usize;
    let kernel: Vec<f64> = (0..=reach)
        .map(|d| (-((d * d) as f64) / (2.0 * GRADIENT_SIGMA_PX * GRADIENT_SIGMA_PX)).exp())
        .collect();
    // The sum of the weighted known pixels and of their weights, along the rows and then down the columns.
    let mut rows = vec![[0.0f64; 4]; w * h];
    for y in 0..h {
        for x in 0..w {
            let sum = &mut rows[y * w + x];
            for xx in x.saturating_sub(reach)..(x + reach + 1).min(w) {
                if !unknown[y * w + xx] {
                    let g = kernel[x.abs_diff(xx)];
                    for (s, v) in sum.iter_mut().zip(px[y * w + xx]) {
                        *s += g * v;
                    }
                    sum[3] += g;
                }
            }
        }
    }
    let mut smooth: Vec<Option<[f64; 3]>> = vec![None; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0.0f64; 4];
            for yy in y.saturating_sub(reach)..(y + reach + 1).min(h) {
                let g = kernel[y.abs_diff(yy)];
                for (s, v) in sum.iter_mut().zip(rows[yy * w + x]) {
                    *s += g * v;
                }
            }
            smooth[y * w + x] =
                (sum[3] > 0.0).then(|| [sum[0] / sum[3], sum[1] / sum[3], sum[2] / sum[3]]);
        }
    }
    let difference =
        |lo: Option<[f64; 3]>, at: [f64; 3], hi: Option<[f64; 3]>, c: usize| match (lo, hi) {
            (Some(l), Some(r)) => 0.5 * (r[c] - l[c]),
            (None, Some(r)) => r[c] - at[c],
            (Some(l), None) => at[c] - l[c],
            (None, None) => 0.0,
        };
    (0..w * h)
        .map(|i| {
            let Some(at) = smooth[i] else {
                return [[0.0; 2]; 3];
            };
            let (x, y) = (i % w, i / w);
            let left = (x > 0).then(|| smooth[i - 1]).flatten();
            let right = (x + 1 < w).then(|| smooth[i + 1]).flatten();
            let up = (y > 0).then(|| smooth[i - w]).flatten();
            let down = (y + 1 < h).then(|| smooth[i + w]).flatten();
            std::array::from_fn(|c| [difference(left, at, right, c), difference(up, at, down, c)])
        })
        .collect()
}

/// Fills the `unknown` pixels of the `w x h` picture `px` (three channels) in place with Telea's Fast Marching
/// method, reading known pixels within `radius_px` (see [`DEFAULT_RADIUS_PX`]). The known pixels are not changed;
/// unknown pixels with no known pixel anywhere (a picture that is all unknown) are left as they were.
///
/// # Panics
/// Never, for slices of `w * h` pixels; a shorter slice is a programming error.
pub fn telea_fill(w: usize, h: usize, px: &mut [[f64; 3]], unknown: &[bool], radius_px: f64) {
    assert_eq!(px.len(), w * h);
    assert_eq!(unknown.len(), w * h);
    if !unknown.iter().any(|&u| u) || unknown.iter().all(|&u| u) {
        return;
    }
    let dist_sq = nearest_sq(unknown, w, h);
    let mut m = Marching {
        w,
        h,
        px,
        flag: unknown
            .iter()
            .map(|&u| if u { INSIDE } else { KNOWN })
            .collect(),
        arrival: unknown.iter().map(|&u| if u { FAR } else { 0.0 }).collect(),
        // Known: 0.5 - distance to the nearest unknown centre (-0.5 beside the boundary); unknown: set when reached.
        signed: unknown
            .iter()
            .zip(&dist_sq)
            .map(|(&u, &d)| if u { 0.0 } else { 0.5 - d.sqrt() })
            .collect(),
        radius: radius_px.max(1.0),
        gradient: Vec::new(),
    };
    m.gradient = smoothed_gradient(w, h, m.px, unknown);
    // Heap keys are the arrival time's bits (non-negative floats order like their bits) and the index.
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();

    let neighbours = |i: usize, w: usize, h: usize| -> [Option<usize>; 4] {
        let (x, y) = (i % w, i / w);
        [
            (x > 0).then(|| i - 1),
            (x + 1 < w).then(|| i + 1),
            (y > 0).then(|| i - w),
            (y + 1 < h).then(|| i + w),
        ]
    };

    // The first band: unknown pixels beside a known one. Each is filled from the original known pixels only, so the
    // order of this loop does not matter.
    let mut first: Vec<usize> = Vec::new();
    for i in 0..w * h {
        if m.flag[i] == INSIDE
            && neighbours(i, w, h)
                .iter()
                .flatten()
                .any(|&n| m.flag[n] == KNOWN)
        {
            first.push(i);
        }
    }
    for &i in &first {
        m.arrival[i] = m.solve(i);
        m.signed[i] = m.arrival[i] - 0.5;
        m.flag[i] = BAND;
    }
    // `inpaint` reads only KNOWN pixels, which this loop does not change, so its order is free.
    for &i in &first {
        m.inpaint(i);
    }
    for &i in &first {
        heap.push(Reverse((m.arrival[i].to_bits(), i)));
    }

    while let Some(Reverse((bits, i))) = heap.pop() {
        if m.flag[i] == KNOWN || bits != m.arrival[i].to_bits() {
            continue;
        }
        m.flag[i] = KNOWN;
        for n in neighbours(i, w, h).into_iter().flatten() {
            if m.flag[n] == KNOWN {
                continue;
            }
            let t = m.solve(n);
            if t < m.arrival[n] {
                m.arrival[n] = t;
                m.signed[n] = t - 0.5;
            }
            if m.flag[n] == INSIDE {
                m.flag[n] = BAND;
                m.inpaint(n);
            }
            heap.push(Reverse((m.arrival[n].to_bits(), n)));
        }
    }
}
