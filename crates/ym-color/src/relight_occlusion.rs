//! The visibility plane `v` of Fill's occlusion on the CPU reference (`docs/36-relight.md` section 4.7): how much of the sky hemisphere
//! each surface point sees, from a GTAO-style horizon search (Jimenez et al., "Practical Realtime Strategies for Accurate Indirect
//! Occlusion", 2016: the closed-form cosine-weighted integral of one slice from its two horizon angles; written here from the paper's
//! formulas).
//!
//! * **The pattern is fixed.** 12 slices (every 15 degrees over the half-circle), each searched on both sides, 8 steps a side at
//!   `((j + 1/2) / 8)^2` of the search radius: 192 reads a pixel. No random numbers, no per-pixel rotation, no blur, no temporal
//!   accumulation; the loop order is slice, side, step, and every pixel is computed from its own neighbourhood alone, so the plane is
//!   the same bits for any number of threads. Rows are made in the order slice, side, step, then along the row, so the reads of a step are
//!   neighbours in memory; the horizon arithmetic is branch-free and runs on 4-wide lanes where the CPU has AVX2 (no fused multiply-add: the
//!   same bits as the scalar path).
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
    /// `rho` with one more column and row (the edge pixel repeated), so a bilinear read never needs a clamp: `stride` is `w + 1`.
    rho: Vec<f64>,
    stride: usize,
    /// Per cell (a pixel and its right and lower neighbours): [`SMOOTH`], [`OPEN`] (a tap is the sky) or [`SILHOUETTE`].
    kind: Vec<u8>,
    f: f64,
    a0: f64,
    b0: f64,
    step: f64,
    /// A depth jump (in `rho`) across one pixel that is a silhouette and not a slope: a quarter of the radius, over `f~`.
    jump: f64,
    view: &'a PlaneView<'a>,
}

/// A cell whose four taps are one surface: read bilinearly.
const SMOOTH: u8 = 0;
/// A cell with a sky tap: open.
const OPEN: u8 = 1;
/// A cell whose taps jump over a quarter of the radius: the nearest tap is read.
const SILHOUETTE: u8 = 2;

impl Field<'_> {
    /// `rho` of pixel `(x, y)`.
    fn rho_px(&self, x: usize, y: usize) -> f64 {
        self.rho[y * self.stride + x]
    }

    /// The kind of every cell, decided once a grid and Radius from the same tests a read would make (a NaN tap is the sky; the spread
    /// of the four taps against the jump), so a read does only the interpolation.
    fn classify(&mut self) {
        let (w, h, st) = (self.w, self.h, self.stride);
        let mut kind = vec![SMOOTH; st * (h + 1)];
        for y in 0..h {
            for x in 0..w {
                let i = y * st + x;
                let (t00, t10, t01, t11) = (
                    self.rho[i],
                    self.rho[i + 1],
                    self.rho[i + st],
                    self.rho[i + st + 1],
                );
                // A NaN in any tap makes the sum NaN: that is the sky.
                kind[i] = if (t00 + t10 + t01 + t11).is_nan() {
                    OPEN
                } else {
                    let lo = t00.min(t10).min(t01.min(t11));
                    let hi = t00.max(t10).max(t01.max(t11));
                    if hi - lo > self.jump {
                        SILHOUETTE
                    } else {
                        SMOOTH
                    }
                };
            }
        }
        self.kind = kind;
    }

    /// `rho` at a point between pixels (bilinear), `NaN` when any of the four pixels is the sky or the point is outside the frame.
    #[inline(always)]
    fn rho_at(&self, x: f64, y: f64) -> f64 {
        if !(x >= 0.0 && y >= 0.0 && x <= (self.w - 1) as f64 && y <= (self.h - 1) as f64) {
            return f64::NAN;
        }
        // x and y are not negative here, so truncation is the floor (and is one instruction where `floor` is a library call).
        let (x0, y0) = (x as usize, y as usize);
        let (fx, fy) = (x - x0 as f64, y - y0 as f64);
        let i = y0 * self.stride + x0;
        let kind = self.kind[i];
        if kind == OPEN {
            return f64::NAN;
        }
        let (t00, t10, t01, t11) = (
            self.rho[i],
            self.rho[i + 1],
            self.rho[i + self.stride],
            self.rho[i + self.stride + 1],
        );
        if kind == SILHOUETTE {
            // A silhouette: the nearest pixel's depth, not a blend of two surfaces (which would put a point in the air between them).
            return match (fx < 0.5, fy < 0.5) {
                (true, true) => t00,
                (false, true) => t10,
                (true, false) => t01,
                (false, false) => t11,
            };
        }
        let (gx, gy) = (1.0 - fx, 1.0 - fy);
        let top = t00 * gx + t10 * fx;
        let bottom = t01 * gx + t11 * fx;
        top * gy + bottom * fy
    }
}

/// Scratch for one row of pixels: everything that depends on the pixel alone (made once a row, not once a slice) and the per-slice
/// state. Rows are independent of each other, so the plane is the same bits for any split of rows over threads.
struct Row {
    ok: Vec<bool>,
    p: Vec<[f64; 3]>,
    om: Vec<[f64; 3]>,
    n: Vec<[f64; 3]>,
    /// The search's reach on the picture in pixels, minus one (the first read is one pixel out).
    reach: Vec<f64>,
    sum: Vec<f64>,
    plen: Vec<f64>,
    cos_n: Vec<f64>,
    sin_n: Vec<f64>,
    best: [Vec<f64>; 2],
    /// `p` and `om` by component, for the lane-friendly pass.
    pk: [Vec<f64>; 3],
    omk: [Vec<f64>; 3],
    /// The reads of a step: `rho` there (NaN when there is none) and where.
    rs: Vec<f64>,
    sa: Vec<f64>,
    sb: Vec<f64>,
}

impl Row {
    fn new(w: usize) -> Self {
        Self {
            ok: vec![false; w],
            p: vec![[0.0; 3]; w],
            om: vec![[0.0; 3]; w],
            n: vec![[0.0; 3]; w],
            reach: vec![0.0; w],
            sum: vec![0.0; w],
            plen: vec![0.0; w],
            cos_n: vec![0.0; w],
            sin_n: vec![0.0; w],
            best: [vec![0.0; w], vec![0.0; w]],
            pk: [vec![0.0; w], vec![0.0; w], vec![0.0; w]],
            omk: [vec![0.0; w], vec![0.0; w], vec![0.0; w]],
            rs: vec![0.0; w],
            sa: vec![0.0; w],
            sb: vec![0.0; w],
        }
    }
}

/// Whether the 256-bit lanes may be used (tests turn it off to compare the two paths). Only x86_64 has a wide path.
#[cfg(target_arch = "x86_64")]
static WIDE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// [`horizon_body`] compiled for AVX2 lanes. AVX2 here has no fused multiply-add (`fma` is not enabled), so every add, multiply, divide
/// and square root is the same IEEE operation as the scalar path's and the bits are the same.
///
/// # Safety
/// The CPU must support AVX2 (the caller checks).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn horizon_avx2(best: &mut [f64], r: &Reads<'_>, k: (f64, f64, f64, f64)) {
    horizon_body(best, r, k);
}

/// One step's horizon, on the widest lanes the CPU has.
fn horizon(best: &mut [f64], r: Reads<'_>, k: (f64, f64, f64, f64)) {
    #[cfg(target_arch = "x86_64")]
    if WIDE.load(std::sync::atomic::Ordering::Relaxed) && is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was just detected.
        unsafe { horizon_avx2(best, &r, k) };
        return;
    }
    horizon_body(best, &r, k);
}

/// The reads of one step, by component.
struct Reads<'a> {
    rs: &'a [f64],
    sa: &'a [f64],
    sb: &'a [f64],
    p: [&'a [f64]; 3],
    om: [&'a [f64]; 3],
    sin_n: &'a [f64],
}

/// Raises each pixel's horizon with one step's reads. A read that is NaN (the sky, outside the frame) makes everything after it NaN
/// and fails `valid`, so it changes nothing; there is no branch on the data, so the loop is the same arithmetic in every lane.
#[inline(always)]
fn horizon_body(
    best: &mut [f64],
    r: &Reads<'_>,
    (focal, lo_sign, r2, inv_r2): (f64, f64, f64, f64),
) {
    let n = best.len();
    let (rs, sa, sb, sin_n) = (&r.rs[..n], &r.sa[..n], &r.sb[..n], &r.sin_n[..n]);
    let (p0, p1, p2) = (&r.p[0][..n], &r.p[1][..n], &r.p[2][..n]);
    let (o0, o1, o2) = (&r.om[0][..n], &r.om[1][..n], &r.om[2][..n]);
    for x in 0..n {
        let rho_s = rs[x];
        let dv0 = rho_s * sa[x] - p0[x];
        let dv1 = rho_s * sb[x] - p1[x];
        let dv2 = -rho_s * focal - p2[x];
        let d2 = dv0 * dv0 + dv1 * dv1 + dv2 * dv2;
        let valid = d2 < r2 && d2 >= 1e-24;
        let lo = lo_sign * sin_n[x];
        // A sample farther from the point counts for less: blended toward the tangent horizon (`fade` is 1 at the point, 0 at R).
        let fade = 1.0 - d2 * inv_r2;
        let c = (dv0 * o0[x] + dv1 * o1[x] + dv2 * o2[x]) / d2.sqrt();
        let c = lo + (c - lo) * fade;
        best[x] = best[x].max(if valid { c } else { f64::NEG_INFINITY });
    }
}

/// One row of `v`. The loop order is slice, side, step, then the pixels of the row, so the reads of one step are a short run of
/// neighbours in memory; each pixel's own value is a function of its neighbourhood alone and of nothing else in the row.
fn row_of(
    f: &Field<'_>,
    y: usize,
    big_r: f64,
    dirs: &[(f64, f64)],
    steps: usize,
    s: &mut Row,
    out: &mut [f64],
) {
    let w = f.w;
    let r2 = big_r * big_r;
    for x in 0..w {
        let i = y * w + x;
        let rho_p = f.rho_px(x, y);
        s.sum[x] = 0.0;
        s.ok[x] = false;
        if rho_p.is_nan() {
            continue;
        }
        let (a, b) = (f.a0 + x as f64 * f.step, f.b0 + y as f64 * f.step);
        let p = [rho_p * a, rho_p * b, -rho_p * f.f];
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        s.p[x] = p;
        s.pk[0][x] = p[0];
        s.pk[1][x] = p[1];
        s.pk[2][x] = p[2];
        // Toward the camera.
        s.om[x] = [-p[0] / len, -p[1] / len, -p[2] / len];
        s.omk[0][x] = s.om[x][0];
        s.omk[1][x] = s.om[x][1];
        s.omk[2][x] = s.om[x][2];
        s.n[x] = normal_of(f.view.nx[i], f.view.ny[i]);
        let screen_px = (big_r / rho_p).min(MAX_SCREEN_RADIUS) / f.step;
        // The Radius inside one pixel is below what the planes resolve: no reads.
        s.ok[x] = screen_px > 1.0;
        s.reach[x] = screen_px - 1.0;
    }
    for &(dx, dy) in dirs {
        for x in 0..w {
            s.plen[x] = 0.0;
            if f.rho_px(x, y).is_nan() {
                continue;
            }
            let (om, n) = (s.om[x], s.n[x]);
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
            s.plen[x] = plen;
            s.cos_n[x] = cos_n;
            s.sin_n[x] = sin_n;
            // The tangent plane's own horizon on each side: nothing is lower than it.
            s.best[0][x] = -sin_n;
            s.best[1][x] = sin_n;
        }
        let inv_r2 = 1.0 / r2;
        for (side, sign) in [1.0_f64, -1.0].into_iter().enumerate() {
            let lo_sign = if side == 0 { -1.0 } else { 1.0 };
            for j in 0..steps {
                // From one pixel out: nearer than that the codes' own steps read as a slope.
                let u = (j as f64 + 0.5) / steps as f64;
                let u2 = u * u;
                // Pass 1, the reads: where each pixel looks and what is there (NaN: the sky, outside the frame, or no reach).
                for x in 0..w {
                    if !(s.ok[x] && s.plen[x] > 0.0) {
                        s.rs[x] = f64::NAN;
                        s.sa[x] = 0.0;
                        s.sb[x] = 0.0;
                        continue;
                    }
                    let t = (1.0 + u2 * s.reach[x]) * sign;
                    let (sx, sy) = (x as f64 + dx * t, y as f64 + dy * t);
                    s.rs[x] = f.rho_at(sx, sy);
                    s.sa[x] = f.a0 + sx * f.step;
                    s.sb[x] = f.b0 + sy * f.step;
                }
                // Pass 2, the horizon: the same arithmetic for every pixel with no branch on the data, over plain slices.
                horizon(
                    &mut s.best[side][..w],
                    Reads {
                        rs: &s.rs[..w],
                        sa: &s.sa[..w],
                        sb: &s.sb[..w],
                        p: [&s.pk[0][..w], &s.pk[1][..w], &s.pk[2][..w]],
                        om: [&s.omk[0][..w], &s.omk[1][..w], &s.omk[2][..w]],
                        sin_n: &s.sin_n[..w],
                    },
                    (f.f, lo_sign, r2, inv_r2),
                );
            }
        }
        for x in 0..w {
            let plen = s.plen[x];
            if plen <= 0.0 {
                continue;
            }
            // The horizon angles: positive side `h2 = acos(c+)`, negative side `h1 = -acos(c-)`. Both lie inside the normal's half-circle
            // because the search starts at the tangent horizon, so the paper's clamp is a no-op and is not applied.
            let (c2, c1) = (s.best[0][x].clamp(-1.0, 1.0), s.best[1][x].clamp(-1.0, 1.0));
            let (h2, h1) = (c2.acos(), -c1.acos());
            // cos(2h - n) = cos 2h cos n + sin 2h sin n, with cos 2h = 2c^2 - 1 and sin 2h = +-2 c sqrt(1 - c^2).
            let (cn, sn) = (s.cos_n[x], s.sin_n[x]);
            let s2 = (1.0 - c2 * c2).max(0.0).sqrt();
            let s1 = (1.0 - c1 * c1).max(0.0).sqrt();
            let cos_2h2_n = (2.0 * c2 * c2 - 1.0) * cn + 2.0 * c2 * s2 * sn;
            let cos_2h1_n = (2.0 * c1 * c1 - 1.0) * cn - 2.0 * c1 * s1 * sn;
            let arc =
                0.25 * (-cos_2h1_n + cn + 2.0 * h1 * sn) + 0.25 * (-cos_2h2_n + cn + 2.0 * h2 * sn);
            s.sum[x] += plen * arc;
        }
    }
    for (x, o) in out.iter_mut().enumerate().take(w) {
        *o = if f.rho_px(x, y).is_nan() {
            1.0
        } else {
            (s.sum[x] / dirs.len() as f64).clamp(0.0, 1.0)
        };
    }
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
    let stride = w + 1;
    let mut rho = vec![f64::NAN; stride * (h + 1)];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            rho[y * stride + x] = if view.sky_at(i) > 0.5 {
                f64::NAN
            } else {
                decode_rho(view.rho[i])
            };
        }
        rho[y * stride + w] = rho[y * stride + w - 1];
    }
    let (last, prev) = (h * stride, (h - 1) * stride);
    rho.copy_within(prev..prev + stride, last);
    let mut field = Field {
        w,
        h,
        rho,
        stride,
        kind: Vec::new(),
        f: view.f_tilde,
        a0: view.frame.a0,
        b0: view.frame.b0,
        step: view.frame.step,
        jump: 0.25 * big_r / view.f_tilde,
        view,
    };
    field.classify();
    let dirs: Vec<(f64, f64)> = (0..slices)
        .map(|k| {
            let phi = std::f64::consts::PI * (k as f64 + 0.5) / slices as f64;
            (phi.cos(), phi.sin())
        })
        .collect();
    // Rows go to threads in small fixed chunks taken in turn; a pixel's value never depends on which thread made it or on its chunk.
    const CHUNK_ROWS: usize = 4;
    let queue = std::sync::Mutex::new(v.chunks_mut(CHUNK_ROWS * w).enumerate());
    let work = || {
        let mut scratch = Row::new(w);
        loop {
            let next = queue
                .lock()
                .map(|mut q| q.next())
                .unwrap_or_else(|e| e.into_inner().next());
            let Some((c, chunk)) = next else { break };
            for (r, row) in chunk.chunks_mut(w).enumerate() {
                row_of(
                    &field,
                    c * CHUNK_ROWS + r,
                    big_r,
                    &dirs,
                    steps,
                    &mut scratch,
                    row,
                );
            }
        }
    };
    if threads <= 1 {
        work();
    } else {
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(work);
            }
        });
    }
    Visibility {
        width: w,
        height: h,
        v,
    }
}

// The module's one test compares the wide path with the plain loop, so it exists only where the wide path does.
#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::relight_scene::{AnalyticScene, FakeSurface};
    use crate::relight_surface::SurfacePlanes;
    use std::sync::atomic::Ordering;

    /// The wide lanes and the plain loop make the same bits (no fused multiply-add, the same IEEE operations).
    #[test]
    fn wide_lanes_and_scalar_lanes_agree_to_the_bit() {
        let out = FakeSurface::new(AnalyticScene::Head, 160, 3.7).output(160, 107);
        let planes = SurfacePlanes::from_model(&out, None, 1).expect("planes");
        let view = planes.view();
        WIDE.store(true, Ordering::Relaxed);
        let wide = visibility(&view, 40.0, 2);
        WIDE.store(false, Ordering::Relaxed);
        let plain = visibility(&view, 40.0, 2);
        WIDE.store(true, Ordering::Relaxed);
        assert_eq!(wide, plain);
    }
}
