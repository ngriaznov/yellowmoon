//! Method G: the generic linear demosaic for every mosaic that is not Bayer (`docs/38-dng-input.md`
//! section 6.4, task DN-09).
//!
//! For a periodic filter array with phase `phi(x, y)` the mosaic is `m(x) = u_p(x) + n(x)` where `p`
//! is the plane the phase holds. Method G reconstructs the output planes as
//!
//! ```text
//! out_o(x) = sum_k  w[phi(x), o, k] * m(x + k)        k over a (2R + 1) x (2R + 1) window
//! ```
//!
//! with one filter per phase and output plane. The filters are the linear minimum mean square error
//! estimate under a prior, **computed at file open from the file's own colour matrices**
//! ([`FilterBank::synthesize`]), in `f64`, by a Cholesky factorisation in one fixed order.
//!
//! # The prior
//!
//! The planes are linear in the scene: `u_p = sum_c G[p][c] z_c` where `z` are three decorrelated
//! components of the colour (a luminance and two chrominances) and `G` is the response of plane `p`
//! to each, made by the caller from the file's `XYZtoCamera` ([`Responses`]). Each component is a
//! stationary field with the covariance
//!
//! ```text
//! cov_c(d) = s_c^2 * (exp(-|d| / l_c) + dc)
//! ```
//!
//! `s_L = 1`, `s_C1 = s_C2 = chroma_ratio`, `l_L` and `l_C` the correlation lengths of the luminance
//! and the chrominance in photosites; `dc` is a large constant that makes the filters pass a flat
//! colour exactly (the sum of the taps of each plane is the identity, to the precision of the
//! ridge). The observations carry white noise of variance `noise * mean(var(u_p))`. The few numbers
//! are fitted once, offline, on public full-colour images (`training/cfa_prior/`); they are
//! [`Prior::FITTED`].
//!
//! The output is three planes: `out = P * u` for a 3 by `N` projection `P` (the identity for a mosaic
//! of three planes; for four planes a fixed matrix made from the file's matrices, section 5.11 of the
//! spec as built, `docs/38` section 30). The filters of `out` are `P` times the filters of `u`.
//!
//! # The device twin
//!
//! The kernel `shaders/cfa_demosaic.wgsl` runs the same sum over the same table of taps
//! ([`FilterBank::taps`], `f32`, `[phase][out][tap]`), taps in row-major order of the window; the
//! CPU accumulates in `f64`. A window that leaves the frame is folded back with
//! [`fold_index`], which keeps the phase of the index, so the same filter applies at the border.

// The loops index several small tables by one counter, in the order the device kernel sums.
#![allow(clippy::needless_range_loop)]

use rayon::prelude::*;

use super::phases::{MAX_PLANES, PhaseMap, PhaseMosaic};
use super::tiling::Rect;
use super::{CpuError, Placement, RgbImage};

/// The largest window radius: a 13 by 13 window.
pub const MAX_RADIUS: usize = 6;

/// The white the opponent components of the prior are measured against (D65): the white the fit used.
pub const PRIOR_WHITE: [f64; 3] = [0.95047, 1.0, 1.08883];

/// The window radius the pipeline uses: 5, an 11 by 11 window. Radius 6 (13 by 13) measured the same on
/// Kodak and McMaster for every pattern (within 0.1 dB, `docs/38` section 30) and costs a fifth more.
pub const DEFAULT_RADIUS: usize = 5;

/// The fitted numbers of the prior (`training/cfa_prior/fit.py`, `docs/38` section 30).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prior {
    /// `s_C / s_L`: the standard deviation of each chrominance component against the luminance's.
    pub chroma_ratio: f64,
    /// Correlation length of the luminance, in photosites.
    pub luma_len: f64,
    /// Correlation length of the chrominance, in photosites.
    pub chroma_len: f64,
    /// Variance of the observation noise, relative to the mean variance of a plane.
    pub noise: f64,
    /// The constant added to every correlation (relative variance of the mean level).
    pub dc: f64,
}

impl Prior {
    /// The numbers fitted offline; see `docs/38` section 30 for the fit and its data.
    pub const FITTED: Prior = Prior {
        chroma_ratio: 0.2169,
        luma_len: 40.0,
        chroma_len: 40.0,
        noise: 1e-4,
        dc: 1e3,
    };
}

/// The response of each plane of a mosaic to the three decorrelated components of the colour: row
/// `p` holds `G[p][0..3]`, `N` rows for `N` planes.
#[derive(Clone, Debug, PartialEq)]
pub struct Responses(pub Vec<[f64; 3]>);

/// The responses of planes to the three decorrelated components, from the planes' response to XYZ
/// (`XYZtoCamera`, `N` rows of 3) and the XYZ of the white the colours are referred to. The
/// components are the luminance `L = Y` and the two chrominances `X / Xw - Y` and `Z / Zw - Y`, so
/// a grey `(Xw, 1, Zw) * L` has no chrominance.
#[must_use]
pub fn opponent_responses(xyz_to_camera: &[[f64; 3]], white: [f64; 3]) -> Responses {
    Responses(
        xyz_to_camera
            .iter()
            .map(|a| {
                [
                    a[0] * white[0] + a[1] + a[2] * white[2],
                    a[0] * white[0],
                    a[2] * white[2],
                ]
            })
            .collect(),
    )
}

/// The filters of a mosaic: for every phase and every output plane the taps of a window.
#[derive(Clone, Debug, PartialEq)]
pub struct FilterBank {
    radius: usize,
    map: PhaseMap,
    /// `[phase][out][tap]`, `taps_per_filter` taps per filter, window row-major.
    taps: Vec<f32>,
}

/// The window side of radius `r`.
const fn side(radius: usize) -> usize {
    2 * radius + 1
}

/// Maps the index `i` of a window tap into `0..n`, mirroring about the edge sample and then moving
/// to the nearest index of the same phase (`i mod period`): the colour that the tap reads is the
/// colour the filter was made for. The same function runs in `cfa_demosaic.wgsl`.
///
/// For `n < 2 * period` there is no room to keep the phase and the plain mirror is returned.
#[inline(always)]
pub fn fold_index(i: isize, n: usize, period: usize) -> usize {
    if i >= 0 && (i as usize) < n {
        return i as usize;
    }
    fold_slow(i, n, period)
}

#[cold]
#[inline(never)]
fn fold_slow(i: isize, n: usize, period: usize) -> usize {
    let j = super::mirror(i, n);
    if period <= 1 || n < 2 * period {
        return j;
    }
    let p = period as isize;
    let r = (i - j as isize).rem_euclid(p);
    if r == 0 {
        return j;
    }
    let up = j as isize + r;
    if (up as usize) < n {
        up as usize
    } else {
        (up - p) as usize
    }
}

impl FilterBank {
    /// The window radius `R`: the window is `2R + 1` taps on a side.
    #[must_use]
    pub fn radius(&self) -> usize {
        self.radius
    }

    /// The mosaic the bank was made for.
    #[must_use]
    pub fn map(&self) -> &PhaseMap {
        &self.map
    }

    /// Taps of one filter: `(2R + 1)^2`.
    #[must_use]
    pub fn taps_per_filter(&self) -> usize {
        side(self.radius) * side(self.radius)
    }

    /// The whole table, `[phase][out][tap]`.
    #[must_use]
    pub fn taps(&self) -> &[f32] {
        &self.taps
    }

    /// The taps of `phase` and output plane `out`.
    #[must_use]
    pub fn filter(&self, phase: usize, out: usize) -> &[f32] {
        let n = self.taps_per_filter();
        let at = (phase * 3 + out) * n;
        &self.taps[at..at + n]
    }

    /// How far outside a core a tile's buffer must reach for [`cfa_demosaic`] to read only what it
    /// holds: the radius, plus the shift of a folded index at the frame's edge.
    #[must_use]
    pub fn halo(&self) -> usize {
        self.radius + self.map.rows().max(self.map.cols())
    }

    /// Makes the filters of `map` for the planes of `responses`, projected on three outputs by
    /// `projection` (`3 x N`, row `o` the weights of the planes in output `o`).
    ///
    /// # Errors
    ///
    /// [`CpuError::Mismatch`] for a radius of 0 or above [`MAX_RADIUS`], responses that do not match
    /// the mosaic's planes, numbers that are not finite, or a system that is not positive definite.
    pub fn synthesize(
        map: &PhaseMap,
        responses: &Responses,
        projection: &[[f64; MAX_PLANES]; 3],
        radius: usize,
        prior: &Prior,
    ) -> Result<Self, CpuError> {
        let bad = |what: &str| CpuError::Mismatch(format!("filter synthesis: {what}"));
        if radius == 0 || radius > MAX_RADIUS {
            return Err(bad("the radius is 1 to 6"));
        }
        let n_planes = map.planes();
        if responses.0.len() != n_planes {
            return Err(bad("one response row per plane"));
        }
        let all_finite = responses.0.iter().flatten().all(|v| v.is_finite())
            && projection.iter().flatten().all(|v| v.is_finite())
            && [
                prior.chroma_ratio,
                prior.luma_len,
                prior.chroma_len,
                prior.noise,
                prior.dc,
            ]
            .iter()
            .all(|v| v.is_finite() && *v > 0.0);
        if !all_finite {
            return Err(bad("a number is not finite or not positive"));
        }
        let (rows, cols) = (map.rows(), map.cols());
        let s = side(radius);
        let n = s * s;
        let variance = [1.0, prior.chroma_ratio.powi(2), prior.chroma_ratio.powi(2)];
        let lengths = [prior.luma_len, prior.chroma_len, prior.chroma_len];
        // Covariance of component c at distance d.
        let component = |c: usize, d: f64| variance[c] * ((-d / lengths[c]).exp() + prior.dc);
        // Covariance of plane p at one site and plane q at another, `d` apart.
        let cov = |p: usize, q: usize, d: f64| -> f64 {
            let (gp, gq) = (&responses.0[p], &responses.0[q]);
            (0..3).map(|c| gp[c] * gq[c] * component(c, d)).sum()
        };
        let mean_var: f64 = responses
            .0
            .iter()
            .map(|g| (0..3).map(|c| g[c] * g[c] * variance[c]).sum::<f64>())
            .sum::<f64>()
            / n_planes as f64;
        let noise = prior.noise * mean_var;
        let mut taps = vec![0.0f32; rows * cols * 3 * n];
        let r = radius as isize;
        for py in 0..rows {
            for px in 0..cols {
                let phase = py * cols + px;
                // The plane read at window position `t`.
                let plane_at = |t: usize| -> usize {
                    let (kx, ky) = ((t % s) as isize - r, (t / s) as isize - r);
                    let x = (px as isize + kx).rem_euclid(cols as isize) as usize;
                    let y = (py as isize + ky).rem_euclid(rows as isize) as usize;
                    usize::from(map.plane_table()[y * cols + x])
                };
                let planes_of: Vec<usize> = (0..n).map(plane_at).collect();
                let pos: Vec<(f64, f64)> = (0..n)
                    .map(|t| {
                        (
                            (t % s) as f64 - radius as f64,
                            (t / s) as f64 - radius as f64,
                        )
                    })
                    .collect();
                // The normal equations: C w = b for the three outputs.
                let mut c_mat = vec![0.0f64; n * n];
                for i in 0..n {
                    for j in 0..=i {
                        let d = (pos[i].0 - pos[j].0).hypot(pos[i].1 - pos[j].1);
                        let v =
                            cov(planes_of[i], planes_of[j], d) + if i == j { noise } else { 0.0 };
                        c_mat[i * n + j] = v;
                        c_mat[j * n + i] = v;
                    }
                }
                let mut b = vec![0.0f64; 3 * n];
                for o in 0..3 {
                    for i in 0..n {
                        let d = pos[i].0.hypot(pos[i].1);
                        b[o * n + i] = (0..n_planes)
                            .map(|q| projection[o][q] * cov(q, planes_of[i], d))
                            .sum();
                    }
                }
                cholesky_solve(&mut c_mat, n, &mut b, 3)
                    .map_err(|()| bad("not positive definite"))?;
                for o in 0..3 {
                    let at = (phase * 3 + o) * n;
                    for i in 0..n {
                        taps[at + i] = b[o * n + i] as f32;
                    }
                }
            }
        }
        if !taps.iter().all(|v| v.is_finite()) {
            return Err(bad("a tap is not finite"));
        }
        Ok(Self {
            radius,
            map: map.clone(),
            taps,
        })
    }

    /// The bilinear interpolation of the same mosaic as a bank, for the evaluation's baseline: each
    /// output plane at a photosite is the sample itself where the photosite holds it, else the mean
    /// of the nearest samples of that plane within the smallest square window that has one for every
    /// phase and plane, weighted by a tent. For a Bayer mosaic that is the textbook bilinear.
    ///
    /// # Errors
    ///
    /// [`CpuError::Mismatch`] when no window up to [`MAX_RADIUS`] holds every plane at every phase.
    pub fn bilinear(map: &PhaseMap, projection: &[[f64; MAX_PLANES]; 3]) -> Result<Self, CpuError> {
        let (rows, cols, planes) = (map.rows(), map.cols(), map.planes());
        let plane_at = |px: usize, py: usize, kx: isize, ky: isize| -> usize {
            let x = (px as isize + kx).rem_euclid(cols as isize) as usize;
            let y = (py as isize + ky).rem_euclid(rows as isize) as usize;
            usize::from(map.plane_table()[y * cols + x])
        };
        let radius = (1..=MAX_RADIUS)
            .find(|&r| {
                let r = r as isize;
                (0..rows).all(|py| {
                    (0..cols).all(|px| {
                        (0..planes).all(|q| {
                            (-r..=r).any(|ky| (-r..=r).any(|kx| plane_at(px, py, kx, ky) == q))
                        })
                    })
                })
            })
            .ok_or_else(|| CpuError::Mismatch("no window holds every plane".to_owned()))?;
        let s = side(radius);
        let n = s * s;
        let r = radius as isize;
        let mut taps = vec![0.0f32; rows * cols * 3 * n];
        for py in 0..rows {
            for px in 0..cols {
                let phase = py * cols + px;
                // Weights per plane: the sample itself, or a tent over the plane's samples.
                let mut per_plane = vec![vec![0.0f64; n]; planes];
                for (q, w) in per_plane.iter_mut().enumerate() {
                    if plane_at(px, py, 0, 0) == q {
                        w[radius * s + radius] = 1.0;
                        continue;
                    }
                    let mut sum = 0.0;
                    for ky in -r..=r {
                        for kx in -r..=r {
                            if plane_at(px, py, kx, ky) == q {
                                let t = (r + 1 - kx.abs()) as f64 * (r + 1 - ky.abs()) as f64;
                                w[(ky + r) as usize * s + (kx + r) as usize] = t;
                                sum += t;
                            }
                        }
                    }
                    for v in w.iter_mut() {
                        *v /= sum;
                    }
                }
                for o in 0..3 {
                    let at = (phase * 3 + o) * n;
                    for (i, tap) in taps[at..at + n].iter_mut().enumerate() {
                        let v: f64 = (0..planes)
                            .map(|q| projection[o][q] * per_plane[q][i])
                            .sum();
                        *tap = v as f32;
                    }
                }
            }
        }
        Ok(Self {
            radius,
            map: map.clone(),
            taps,
        })
    }
}

/// Solves `A X = B` in place for the symmetric positive definite `A` (`n` by `n`, row-major, only
/// the lower triangle is read) and `m` right-hand sides stored one after the other in `b`
/// (`m * n` values). One fixed order: the factor by rows, then forward and back substitution.
fn cholesky_solve(a: &mut [f64], n: usize, b: &mut [f64], m: usize) -> Result<(), ()> {
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                if !(sum.is_finite() && sum > 0.0) {
                    return Err(());
                }
                a[i * n + i] = sum.sqrt();
            } else {
                a[i * n + j] = sum / a[j * n + j];
            }
        }
    }
    for rhs in 0..m {
        let x = &mut b[rhs * n..(rhs + 1) * n];
        for i in 0..n {
            let mut sum = x[i];
            for k in 0..i {
                sum -= a[i * n + k] * x[k];
            }
            x[i] = sum / a[i * n + i];
        }
        for i in (0..n).rev() {
            let mut sum = x[i];
            for k in i + 1..n {
                sum -= a[k * n + i] * x[k];
            }
            x[i] = sum / a[i * n + i];
        }
    }
    Ok(())
}

/// Method G on the part `core` of a normalised mosaic: the three output planes over `core`, as an
/// image placed at `mosaic.place` offset by the core's corner. The buffer must hold every sample
/// the windows read (core grown by [`FilterBank::halo`], clamped to the frame).
///
/// The sum runs over the taps in row-major order and accumulates in `f64`.
///
/// # Errors
///
/// [`CpuError::Mismatch`] when the bank was made for another mosaic or a window reads outside the
/// buffer, [`CpuError::RectOutside`] for a core that does not lie in the buffer.
pub fn cfa_demosaic(
    mosaic: &PhaseMosaic,
    bank: &FilterBank,
    core: Rect,
) -> Result<RgbImage, CpuError> {
    if mosaic.map != *bank.map() {
        return Err(CpuError::Mismatch(
            "the filters were made for another mosaic".to_owned(),
        ));
    }
    if !Rect::whole(mosaic.width, mosaic.height).contains(&core) {
        return Err(CpuError::RectOutside {
            rect: core,
            width: mosaic.width,
            height: mosaic.height,
        });
    }
    let place = mosaic.place;
    let (rows, cols) = (mosaic.map.rows(), mosaic.map.cols());
    let radius = bank.radius;
    let s = side(radius);
    let n = s * s;
    let (fw, fh) = (place.frame_width, place.frame_height);
    let mut out = RgbImage {
        width: core.w,
        height: core.h,
        place: place.offset(core.x, core.y),
        data: vec![0.0; 3 * core.w * core.h],
    };
    if core.is_empty() {
        return Ok(out);
    }
    let plane_len = core.w * core.h;
    let rows_out: Vec<Result<Vec<f32>, CpuError>> = (0..core.h)
        .into_par_iter()
        .map(|cy| {
            let y = core.y + cy;
            let fy = place.y0 + y;
            let mut row = vec![0.0f32; 3 * core.w];
            let mut ys = [0usize; side(MAX_RADIUS)];
            let mut xs = [0usize; side(MAX_RADIUS)];
            let outside = || {
                CpuError::Mismatch(
                    "a window reads outside the buffer: the tile's halo is too small".to_owned(),
                )
            };
            for ty in 0..s {
                let f = fold_index(fy as isize + ty as isize - radius as isize, fh, rows);
                ys[ty] = f
                    .checked_sub(place.y0)
                    .filter(|v| *v < mosaic.height)
                    .ok_or_else(outside)?;
            }
            for cx in 0..core.w {
                let x = core.x + cx;
                let fx = place.x0 + x;
                for tx in 0..s {
                    let f = fold_index(fx as isize + tx as isize - radius as isize, fw, cols);
                    xs[tx] = f
                        .checked_sub(place.x0)
                        .filter(|v| *v < mosaic.width)
                        .ok_or_else(outside)?;
                }
                let phase = mosaic.map.phase(fx, fy);
                let base = phase * 3 * n;
                let (w0, w1, w2) = (
                    &bank.taps[base..base + n],
                    &bank.taps[base + n..base + 2 * n],
                    &bank.taps[base + 2 * n..base + 3 * n],
                );
                let mut acc = [0.0f64; 3];
                let mut t = 0;
                for &yy in &ys[..s] {
                    let line = &mosaic.data[yy * mosaic.width..(yy + 1) * mosaic.width];
                    for &xx in &xs[..s] {
                        let v = f64::from(line[xx]);
                        acc[0] += f64::from(w0[t]) * v;
                        acc[1] += f64::from(w1[t]) * v;
                        acc[2] += f64::from(w2[t]) * v;
                        t += 1;
                    }
                }
                row[cx] = acc[0] as f32;
                row[core.w + cx] = acc[1] as f32;
                row[2 * core.w + cx] = acc[2] as f32;
            }
            Ok(row)
        })
        .collect();
    for (cy, row) in rows_out.into_iter().enumerate() {
        let row = row?;
        for c in 0..3 {
            let at = c * plane_len + cy * core.w;
            out.data[at..at + core.w].copy_from_slice(&row[c * core.w..(c + 1) * core.w]);
        }
    }
    Ok(out)
}

/// The projection that leaves three planes as they are.
#[must_use]
pub const fn identity_projection() -> [[f64; MAX_PLANES]; 3] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]
}

/// Samples `image` through a mosaic: the sample at each photosite is the plane the phase holds, with
/// `mix` giving each plane as weights of the image's three channels (the evaluation's way to make a
/// mosaic from a full-colour picture). The result is normalised (`0..1`) with the phase table `map`.
#[must_use]
pub fn mosaic_from_image(image: &RgbImage, map: &PhaseMap, mix: &[[f32; 3]]) -> PhaseMosaic {
    let (w, h) = (image.width, image.height);
    let mut data = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let m = &mix[map.plane_at(x, y)];
            let px = image.pixel(x, y);
            data[y * w + x] = m[0] * px[0] + m[1] * px[1] + m[2] * px[2];
        }
    }
    PhaseMosaic {
        width: w,
        height: h,
        place: Placement::whole(w, h),
        map: map.clone(),
        data,
    }
}

/// The patterns of the evaluation (gate G13) and of the tests: X-Trans, Quad Bayer at full
/// resolution, RGBE, CYGM and Bayer, each with the mix of the image's red, green and blue that every
/// plane records. The pictures are taken to be linear Rec. 709, so the planes' response to XYZ
/// follows from the mix.
pub mod eval {
    use super::{FilterBank, MAX_PLANES, Prior, Responses, opponent_responses};
    use crate::cpu::CpuError;
    use crate::cpu::phases::PhaseMap;

    /// The XYZ to linear Rec. 709 matrix.
    pub const RGB_FROM_XYZ: [[f64; 3]; 3] = [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ];
    /// The white of Rec. 709 (D65).
    pub const WHITE: [f64; 3] = [0.95047, 1.0, 1.08883];

    /// A pattern of the evaluation.
    #[derive(Clone, Debug)]
    pub struct Pattern {
        /// The name used in reports.
        pub name: &'static str,
        /// The repeat's rows.
        pub rows: usize,
        /// The repeat's columns.
        pub cols: usize,
        /// The plane of each phase, row by row.
        pub plane_of: Vec<u8>,
        /// What each plane records, as weights of the picture's red, green and blue.
        pub mix: Vec<[f32; 3]>,
    }

    const R: [f32; 3] = [1.0, 0.0, 0.0];
    const G: [f32; 3] = [0.0, 1.0, 0.0];
    const B: [f32; 3] = [0.0, 0.0, 1.0];

    /// Bayer (RGGB), X-Trans, Quad Bayer, RGBE and CYGM, in that order.
    #[must_use]
    pub fn patterns() -> Vec<Pattern> {
        // Fujifilm X-Trans (6 by 6).
        let xtrans: Vec<u8> = ["GBGGRG", "RGRBGB", "GBGGRG", "GRGGBG", "BGBRGR", "GRGGBG"]
            .iter()
            .flat_map(|row| {
                row.bytes().map(|c| match c {
                    b'R' => 0,
                    b'G' => 1,
                    _ => 2,
                })
            })
            .collect();
        // Quad Bayer: a Bayer arrangement of 2 by 2 blocks (4 by 4).
        let quad: Vec<u8> = (0..16)
            .map(|i| [[0u8, 1], [1, 2]][(i / 4) / 2][(i % 4) / 2])
            .collect();
        vec![
            Pattern {
                name: "bayer",
                rows: 2,
                cols: 2,
                plane_of: vec![0, 1, 1, 2],
                mix: vec![R, G, B],
            },
            Pattern {
                name: "xtrans",
                rows: 6,
                cols: 6,
                plane_of: xtrans,
                mix: vec![R, G, B],
            },
            Pattern {
                name: "quad",
                rows: 4,
                cols: 4,
                plane_of: quad,
                mix: vec![R, G, B],
            },
            Pattern {
                // R G / B E, the emerald a fixed mix of green and blue.
                name: "rgbe",
                rows: 2,
                cols: 2,
                plane_of: vec![0, 1, 2, 3],
                mix: vec![R, G, B, [0.05, 0.55, 0.40]],
            },
            Pattern {
                // C Y / G M.
                name: "cygm",
                rows: 2,
                cols: 2,
                plane_of: vec![0, 1, 2, 3],
                mix: vec![[0.0, 0.5, 0.5], [0.5, 0.5, 0.0], G, [0.5, 0.0, 0.5]],
            },
        ]
    }

    impl Pattern {
        /// The mosaic's phase table.
        ///
        /// # Panics
        ///
        /// Never: the patterns are valid.
        #[must_use]
        pub fn map(&self) -> PhaseMap {
            PhaseMap::new(self.rows, self.cols, self.mix.len(), self.plane_of.clone())
                .expect("a valid evaluation pattern")
        }

        /// The planes' response to XYZ: the mix times Rec. 709 from XYZ.
        #[must_use]
        pub fn xyz_to_camera(&self) -> Vec<[f64; 3]> {
            self.mix
                .iter()
                .map(|m| {
                    std::array::from_fn(|j| {
                        (0..3)
                            .map(|c| f64::from(m[c]) * RGB_FROM_XYZ[c][j])
                            .sum::<f64>()
                    })
                })
                .collect()
        }

        /// The responses to the decorrelated components.
        #[must_use]
        pub fn responses(&self) -> Responses {
            opponent_responses(&self.xyz_to_camera(), WHITE)
        }

        /// The projection back to the picture's red, green and blue: the pseudo-inverse of the mix
        /// `(A^T A)^-1 A^T`.
        #[must_use]
        pub fn projection(&self) -> [[f64; MAX_PLANES]; 3] {
            let a: Vec<[f64; 3]> = self.mix.iter().map(|m| m.map(f64::from)).collect();
            let mut ata = [[0.0; 3]; 3];
            for row in &a {
                for i in 0..3 {
                    for j in 0..3 {
                        ata[i][j] += row[i] * row[j];
                    }
                }
            }
            let cof = |m: &[[f64; 3]; 3], r: usize, c: usize| {
                let (r0, r1) = ((r + 1) % 3, (r + 2) % 3);
                let (c0, c1) = ((c + 1) % 3, (c + 2) % 3);
                m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]
            };
            let det = ata[0][0] * cof(&ata, 0, 0)
                + ata[0][1] * cof(&ata, 0, 1)
                + ata[0][2] * cof(&ata, 0, 2);
            let mut out = [[0.0f64; MAX_PLANES]; 3];
            for o in 0..3 {
                for (p, row) in a.iter().enumerate() {
                    out[o][p] = (0..3).map(|c| cof(&ata, c, o) / det * row[c]).sum();
                }
            }
            out
        }

        /// The filters of method G for this pattern.
        ///
        /// # Errors
        ///
        /// As [`FilterBank::synthesize`].
        pub fn bank(&self, radius: usize, prior: &Prior) -> Result<FilterBank, CpuError> {
            FilterBank::synthesize(
                &self.map(),
                &self.responses(),
                &self.projection(),
                radius,
                prior,
            )
        }

        /// The bilinear baseline for this pattern.
        ///
        /// # Errors
        ///
        /// As [`FilterBank::bilinear`].
        pub fn bilinear(&self) -> Result<FilterBank, CpuError> {
            FilterBank::bilinear(&self.map(), &self.projection())
        }
    }
}
