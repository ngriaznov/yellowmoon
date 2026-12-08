//! The visibility plane `v` of Fill's occlusion on the CPU reference (`docs/36-relight.md` section 4.7): how much of the sky hemisphere
//! each surface point sees, from a GTAO-style horizon search (Jimenez et al., "Practical Realtime Strategies for Accurate Indirect
//! Occlusion", 2016: the closed-form cosine-weighted integral of one slice from its two horizon angles; written here from the paper's
//! formulas).
//!
//! * **The pattern is fixed.** 12 slices (every 15 degrees over the half-circle), each searched on both sides, 8 steps a side at
//!   `((j + 1/2) / 8)^2` of the search radius: 192 reads a pixel. No random numbers, no per-pixel rotation, no blur, no temporal
//!   accumulation; the loop order is slice, side, step, and every pixel is computed from its own neighbourhood alone, so the plane is
//!   the same bits for any number of threads.
//! * **The surface** is the planes' places `P = rho (a, b, -f~)` and normals `N` ([`crate::relight_surface`]); a read on the sky, on an
//!   invalid pixel or outside the frame is open (no occluder). `rho` is read between pixels by bilinear interpolation (a plane stays a
//!   plane) unless the four pixels are a silhouette (a depth jump over a quarter of the radius), where the nearest pixel is read; a read that
//!   touches a sky pixel is open.
//! * **The radius.** `R = Radius / 100 * 0.4` long edges at the median distance; in the picture it is `R / rho` long edges, held to at
//!   most [`MAX_SCREEN_RADIUS`]. A sample farther than `R` from the point (in 3-D) is faded out by `1 - (r / R)^2`.
//! * **What it depends on:** the surface and the Radius, and nothing else (not the light, Spread, Occlusion, masks, grade or the render's
//!   size). It is made on the surface grid, once per photo and Radius, and goes through the raster pass as a fourth plane.
//!
//! The 12 slices are a finite pattern, so a plane square to the camera sees a few thousandths less than 1 (see the tests).

use crate::mask_raster::quantise;
use crate::relight_surface::{PlaneView, decode_rho, normal_of};

/// Slice directions over the half-circle.
pub const SLICES: usize = 12;

/// Steps on each side of a slice.
pub const STEPS: usize = 8;

/// The longest the search is in the picture, in long edges.
pub const MAX_SCREEN_RADIUS: f64 = 0.12;

/// A Fill's Radius control (0 to 100) in long edges at the median distance: `Radius / 100 * 0.4`.
#[must_use]
pub fn search_radius(radius: f64) -> f64 {
    radius / 100.0 * 0.4
}

/// The visibility plane on a grid: `v` in 0 to 1 per pixel, row-major (1 where nothing blocks the sky and on the sky itself).
#[derive(Debug, Clone, PartialEq)]
pub struct Visibility {
    /// Grid width in pixels.
    pub width: usize,
    /// Grid height in pixels.
    pub height: usize,
    /// `v`, row-major, in f64.
    pub v: Vec<f64>,
}

impl Visibility {
    /// The plane as the raster pass reads it: `quantise(v)`, 65535 for a pixel that sees all the sky.
    #[must_use]
    pub fn codes(&self) -> Vec<u16> {
        self.v.iter().map(|&v| quantise(v)).collect()
    }
}

/// What the search reads: `rho` decoded (NaN where the pixel is the sky), the focal length and where pixels are.
struct Field<'a> {
    w: usize,
    h: usize,
    rho: Vec<f64>,
    f: f64,
    a0: f64,
    b0: f64,
    step: f64,
    /// A depth jump (in `rho`) across one pixel that is a silhouette and not a slope: a quarter of the radius, over `f~`.
    jump: f64,
    view: &'a PlaneView<'a>,
}

impl Field<'_> {
    /// `rho` at a point between pixels (bilinear), `NaN` when any of the four pixels is the sky or the point is outside the frame.
    fn rho_at(&self, x: f64, y: f64) -> f64 {
        if !(x >= 0.0 && y >= 0.0 && x <= (self.w - 1) as f64 && y <= (self.h - 1) as f64) {
            return f64::NAN;
        }
        // x and y are not negative here, so truncation is the floor (and is one instruction where `floor` is a library call).
        let (x0, y0) = (x as usize, y as usize);
        let (fx, fy) = (x - x0 as f64, y - y0 as f64);
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let row0 = y0 * self.w;
        let row1 = y1 * self.w;
        let (t00, t10, t01, t11) = (
            self.rho[row0 + x0],
            self.rho[row0 + x1],
            self.rho[row1 + x0],
            self.rho[row1 + x1],
        );
        // A NaN in any tap makes the sum NaN: that is the sky.
        if (t00 + t10 + t01 + t11).is_nan() {
            return f64::NAN;
        }
        let lo = t00.min(t10).min(t01.min(t11));
        let hi = t00.max(t10).max(t01.max(t11));
        if hi - lo > self.jump {
            // A silhouette: the nearest pixel's depth, not a blend of two surfaces (which would put a point in the air between them).
            return match (fx < 0.5, fy < 0.5) {
                (true, true) => t00,
                (false, true) => t10,
                (true, false) => t01,
                (false, false) => t11,
            };
        }
        let top = t00 * (1.0 - fx) + t10 * fx;
        let bottom = t01 * (1.0 - fx) + t11 * fx;
        top * (1.0 - fy) + bottom * fy
    }
}

/// One pixel's `v`.
fn pixel(f: &Field<'_>, x: usize, y: usize, big_r: f64, dirs: &[(f64, f64)], steps: usize) -> f64 {
    let i = y * f.w + x;
    let rho_p = f.rho[i];
    if rho_p.is_nan() {
        return 1.0;
    }
    let (a, b) = (f.a0 + x as f64 * f.step, f.b0 + y as f64 * f.step);
    let p = [rho_p * a, rho_p * b, -rho_p * f.f];
    let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    // Toward the camera.
    let om = [-p[0] / len, -p[1] / len, -p[2] / len];
    let n = normal_of(f.view.nx[i], f.view.ny[i]);
    let screen_px = (big_r / rho_p).min(MAX_SCREEN_RADIUS) / f.step;
    let r2 = big_r * big_r;
    let mut sum = 0.0;
    for &(dx, dy) in dirs {
        // The slice's plane holds the view vector and the screen direction `(dx, dy)`: `ortho` is that direction made square to the view.
        let d3 = [dx, dy, 0.0];
        let dw = d3[0] * om[0] + d3[1] * om[1];
        let ortho = [d3[0] - dw * om[0], d3[1] - dw * om[1], -dw * om[2]];
        let axis = {
            let c = [
                ortho[1] * om[2] - ortho[2] * om[1],
                ortho[2] * om[0] - ortho[0] * om[2],
                ortho[0] * om[1] - ortho[1] * om[0],
            ];
            let l = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt().max(1e-12);
            [c[0] / l, c[1] / l, c[2] / l]
        };
        let na = n[0] * axis[0] + n[1] * axis[1] + n[2] * axis[2];
        let pn = [
            n[0] - axis[0] * na,
            n[1] - axis[1] * na,
            n[2] - axis[2] * na,
        ];
        let plen = (pn[0] * pn[0] + pn[1] * pn[1] + pn[2] * pn[2]).sqrt();
        if plen < 1e-12 {
            continue;
        }
        let sgn = if ortho[0] * pn[0] + ortho[1] * pn[1] + ortho[2] * pn[2] >= 0.0 {
            1.0
        } else {
            -1.0
        };
        let cos_n = ((pn[0] * om[0] + pn[1] * om[1] + pn[2] * om[2]) / plen).clamp(0.0, 1.0);
        let sin_n = sgn * (1.0 - cos_n * cos_n).max(0.0).sqrt();
        // The tangent plane's own horizon on each side: nothing is lower than it.
        let low = [-sin_n, sin_n];
        let mut best = low;
        for (side, sign) in [1.0, -1.0].into_iter().enumerate() {
            let lo = low[side];
            for j in 0..steps {
                if screen_px <= 1.0 {
                    break; // the Radius is inside one pixel: below what the planes resolve
                }
                // From one pixel out: nearer than that the codes' own steps read as a slope.
                let u = (j as f64 + 0.5) / steps as f64;
                let t = (1.0 + u * u * (screen_px - 1.0)) * sign;
                let rho_s = f.rho_at(x as f64 + dx * t, y as f64 + dy * t);
                if rho_s.is_nan() {
                    continue;
                }
                let (sa, sb) = (
                    f.a0 + (x as f64 + dx * t) * f.step,
                    f.b0 + (y as f64 + dy * t) * f.step,
                );
                let dv = [rho_s * sa - p[0], rho_s * sb - p[1], -rho_s * f.f - p[2]];
                let d2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2];
                if d2 >= r2 || d2 < 1e-24 {
                    continue;
                }
                let c = (dv[0] * om[0] + dv[1] * om[1] + dv[2] * om[2]) / d2.sqrt();
                // A sample farther from the point counts for less: blended toward the tangent horizon.
                let c = lo + (c - lo) * (1.0 - d2 / r2);
                if c > best[side] {
                    best[side] = c;
                }
            }
        }
        // The horizon angles: positive side `h2 = acos(c+)`, negative side `h1 = -acos(c-)`. Both lie inside the normal's half-circle
        // because the search starts at the tangent horizon, so the paper's clamp is a no-op and is not applied.
        let (c2, c1) = (best[0].clamp(-1.0, 1.0), best[1].clamp(-1.0, 1.0));
        let (h2, h1) = (c2.acos(), -c1.acos());
        // cos(2h - n) = cos 2h cos n + sin 2h sin n, with cos 2h = 2c^2 - 1 and sin 2h = +-2 c sqrt(1 - c^2).
        let (cn, sn) = (cos_n, sin_n);
        let s2 = (1.0 - c2 * c2).max(0.0).sqrt();
        let s1 = (1.0 - c1 * c1).max(0.0).sqrt();
        let cos_2h2_n = (2.0 * c2 * c2 - 1.0) * cn + 2.0 * c2 * s2 * sn;
        let cos_2h1_n = (2.0 * c1 * c1 - 1.0) * cn - 2.0 * c1 * s1 * sn;
        let arc =
            0.25 * (-cos_2h1_n + cn + 2.0 * h1 * sn) + 0.25 * (-cos_2h2_n + cn + 2.0 * h2 * sn);
        sum += plen * arc;
    }
    (sum / dirs.len() as f64).clamp(0.0, 1.0)
}

/// The visibility plane of a surface on its grid for a Radius (0 to 100), on `threads` threads.
///
/// The plane is the same bits for any thread count: rows are cut into fixed contiguous chunks, each pixel is made from its own
/// neighbourhood in a fixed loop order, and nothing is summed across pixels. A Radius of 0 gives 1 everywhere.
#[must_use]
pub fn visibility(view: &PlaneView<'_>, radius: f64, threads: usize) -> Visibility {
    visibility_pattern(view, radius, threads, SLICES, STEPS)
}

/// [`visibility`] with another pattern (`slices` directions over the half-circle, `steps` a side): the test hook that measures how far
/// the fixed 12 x 8 pattern is from the integral it estimates. The product always uses [`SLICES`] and [`STEPS`].
#[must_use]
pub fn visibility_pattern(
    view: &PlaneView<'_>,
    radius: f64,
    threads: usize,
    slices: usize,
    steps: usize,
) -> Visibility {
    let (w, h) = (view.width, view.height);
    let big_r = search_radius(radius);
    let mut v = vec![1.0; w * h];
    if w == 0 || h == 0 || big_r.is_nan() || big_r <= 0.0 {
        return Visibility {
            width: w,
            height: h,
            v,
        };
    }
    let rho: Vec<f64> = (0..w * h)
        .map(|i| {
            if view.sky_at(i) > 0.5 {
                f64::NAN
            } else {
                decode_rho(view.rho[i])
            }
        })
        .collect();
    let field = Field {
        w,
        h,
        rho,
        f: view.f_tilde,
        a0: view.frame.a0,
        b0: view.frame.b0,
        step: view.frame.step,
        jump: 0.25 * big_r / view.f_tilde,
        view,
    };
    let dirs: Vec<(f64, f64)> = (0..slices)
        .map(|k| {
            let phi = std::f64::consts::PI * (k as f64 + 0.5) / slices as f64;
            (phi.cos(), phi.sin())
        })
        .collect();
    let rows_per = h.div_ceil(threads.max(1));
    let work = |first_row: usize, chunk: &mut [f64]| {
        for (r, row) in chunk.chunks_mut(w).enumerate() {
            for (x, o) in row.iter_mut().enumerate() {
                *o = pixel(&field, x, first_row + r, big_r, &dirs, steps);
            }
        }
    };
    if threads <= 1 {
        work(0, &mut v);
    } else {
        std::thread::scope(|s| {
            for (c, chunk) in v.chunks_mut(rows_per * w).enumerate() {
                let work = &work;
                s.spawn(move || work(c * rows_per, chunk));
            }
        });
    }
    Visibility {
        width: w,
        height: h,
        v,
    }
}
