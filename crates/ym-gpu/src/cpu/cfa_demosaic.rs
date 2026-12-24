//! Method G: the generic demosaic for every mosaic that is not Bayer (`docs/38-dng-input.md`
//! section 6.4, tasks DN-09 and DN-16).
//!
//! For a periodic filter array with phase `phi(x, y)` the mosaic is `m(x) = u_p(x) + n(x)` where `p`
//! is the plane the phase holds. Method G reconstructs the planes with filters for every phase and
//! plane, linear sums over a `(2R + 1) x (2R + 1)` window.
//!
//! # The domain the filters run in (DN-16)
//!
//! The filters have negative taps. On linear light one bright photosite rings into its neighbours,
//! which leaves dots along high-contrast edges. They therefore run on a balanced and companded
//! mosaic, and the steps are undone afterwards:
//!
//! 1. every sample is multiplied by the gain of its plane, so that the as-shot neutral is equal in
//!    all planes and a grey edge is one signal;
//! 2. it is companded with [`compand`], a square root that is linear below black;
//! 3. filters reconstruct **every plane of the mosaic** (three or four): five sets of them, one for
//!    no direction and one for structure along each of four directions, blended at every photosite
//!    by the gradients measured there ([`direction_weights`](self#directions));
//! 4. [`expand`] undoes the curve, a second-order term returns the mean the curve took from noisy
//!    samples ([`NOISE_DAMPING`]), and the gains are taken out;
//! 5. the planes are projected on the three the chain carries. The projection runs in linear
//!    light, so a flat colour of a four-colour mosaic stays exact.
//!
//! ```text
//! w(x)     = sum_b  share_b(x) * W[b, phi(x)]
//! u_q(x)   = expand( sum_k w(x)[q, k] * compand(g * m(x + k)) )
//! out(x)   = P * ( (u + correction(u)) / g )
//! ```
//!
//! The filters are the linear minimum mean square error estimate under a prior, **computed at file
//! open from the file's own colour matrices** ([`FilterBank::synthesize`]), in `f64`, by a Cholesky
//! factorisation in one fixed order.
//!
//! # Directions
//!
//! A single linear filter cannot reconstruct a thin line or a hard edge: the sampled photosites come
//! out sharp and the others soft, which reads as beads. For each of the horizontal, the vertical and
//! the two diagonal directions there is a set of filters for structure that runs that way (a prior
//! long along the direction and short across it, and less certain that the colours move together,
//! which lateral chromatic aberration breaks). At every photosite the mean absolute difference of
//! same-plane samples is taken along each direction and smoothed over a small Gaussian window; the
//! direction with the smallest gradient gets the most weight, and where all four agree the filters
//! of no direction take over. This is generic: it asks only which photosites share a plane.
//!
//! # The prior
//!
//! The balanced planes are `u_p = sum_c G[p][c] z_c` where `z` are three decorrelated components of
//! the colour (a luminance and two chrominances) and `G` is the response of plane `p` to each, made
//! by the caller from the file's `XYZtoCamera` ([`Responses`]) and divided by the plane's response
//! to the luminance. Each component is a stationary field with the covariance
//! `cov_c(d) = s_c^2 * exp(-|d| / l_c)`, `s_L = 1`, `s_C1 = s_C2 = chroma_ratio`. Every plane also has
//! a mean level of its own with a very large variance `dc`, so the filters pass a flat value of any
//! plane exactly (companding breaks the linear dependence of four planes, so the levels cannot be
//! tied to the three components). The observations carry white noise of variance
//! `noise * mean(var(u_p))`. The few numbers are fitted once, offline, on public full-colour images
//! (`training/cfa_prior/`); they are [`Prior::FITTED`].
//!
//! # The device twin
//!
//! The kernel `shaders/cfa_demosaic.wgsl` runs the same sums over the same companded samples and the
//! same tables, in `f32`; the CPU accumulates in `f64`. A window that leaves the frame is folded back
//! with [`fold_index`], which keeps the phase of the index, so the same filter applies at the border.

// The loops index several small tables by one counter, in the order the device kernel sums.
#![allow(clippy::needless_range_loop)]

use rayon::prelude::*;
use ym_noise::model::NoiseModel;

use super::phases::{MAX_PLANES, PhaseMap, PhaseMosaic};
use super::tiling::Rect;
use super::{CpuError, Placement, RgbImage};

/// The largest window radius: a 13 by 13 window.
pub const MAX_RADIUS: usize = 6;

/// The taps of the largest window.
const MAX_TAPS: usize = (2 * MAX_RADIUS + 1) * (2 * MAX_RADIUS + 1);

/// The white the opponent components of the prior are measured against (D65): the white the fit used.
pub const PRIOR_WHITE: [f64; 3] = [0.95047, 1.0, 1.08883];

/// The window radius the pipeline uses: 5, an 11 by 11 window. Radius 6 (13 by 13) measured the same on
/// Kodak and McMaster for every pattern (within 0.1 dB, `docs/38` section 30) and costs a fifth more.
pub const DEFAULT_RADIUS: usize = 5;

/// The offset of the companding curve [`compand`]: the level, in balanced linear units, below which
/// the square root turns nearly linear. Smaller removes a little more ringing; larger keeps the
/// mean of deep noisy shadows better (`docs/38` section 6.4, as built).
pub const CURVE_OFFSET: f64 = 0.004;

/// Damps the noise correction where the level is within a noise deviation of black, where the
/// second-order term would overshoot. Chosen by the bias test on flat noisy patches.
pub const NOISE_DAMPING: f64 = 2.0;

/// The largest gain that balances a plane: a neutral beyond it is not a camera's.
const MAX_GAIN: f64 = 16.0;

/// The curve the filters run behind: `sqrt(v + c) - sqrt(c)` for `v >= 0` with `c` =
/// [`CURVE_OFFSET`], and the tangent at black below it. Increasing and continuous with its slope, so
/// noise below black survives without a fold.
#[inline]
#[must_use]
pub fn compand(v: f64) -> f64 {
    let root = CURVE_OFFSET.sqrt();
    if v >= 0.0 {
        // The same value as the difference of roots, without its cancellation near black.
        v / ((v + CURVE_OFFSET).sqrt() + root)
    } else {
        v / (2.0 * root)
    }
}

/// The inverse of [`compand`].
#[inline]
#[must_use]
pub fn expand(y: f64) -> f64 {
    let twice_root = 2.0 * CURVE_OFFSET.sqrt();
    if y >= 0.0 {
        y * (y + twice_root)
    } else {
        y * twice_root
    }
}

/// The directions the filters are made for, as steps `(dx, dy)`.
const DIRECTIONS: [(f64, f64); 4] = [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, -1.0)];

/// The farthest same-plane photosite a gradient reads.
const GRADIENT_REACH: isize = 3;

/// The radius and the deviation, in photosites, of the Gaussian the gradients are smoothed with.
const SMOOTH_RADIUS: usize = 4;
const SMOOTH_SIGMA: f64 = 1.5;

/// How far from a photosite the direction weights read.
const DIRECTION_REACH: usize = SMOOTH_RADIUS + GRADIENT_REACH as usize;

/// The floor added to a gradient, in companded units.
const GRADIENT_FLOOR: f32 = 1e-3;

/// The number of filter sets of a directional bank: no direction, then [`DIRECTIONS`].
const BANKS: usize = 1 + DIRECTIONS.len();

/// The unordered pairs of filter sets, `(a, b)` with `a <= b`, in the order of
/// [`FilterBank::grams`].
const SET_PAIRS: usize = BANKS * (BANKS + 1) / 2;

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
    /// Correlation length along the direction of a directional filter set, in photosites.
    pub edge_along: f64,
    /// Correlation length across it.
    pub edge_across: f64,
    /// `chroma_ratio` of the directional filter sets.
    pub edge_chroma_ratio: f64,
}

impl Prior {
    /// The numbers fitted offline; see `docs/38` section 30 for the fit and its data.
    pub const FITTED: Prior = Prior {
        chroma_ratio: 0.2169,
        luma_len: 40.0,
        chroma_len: 40.0,
        noise: 1e-4,
        dc: 1e3,
        edge_along: 16.0,
        edge_across: 1.5,
        edge_chroma_ratio: 0.4,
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
    /// Filter sets per phase: [`BANKS`], or 1 for the bilinear bank.
    banks: usize,
    /// `[phase][bank][tap][out]`, [`MAX_PLANES`] outputs (the unused ones zero), window row-major.
    taps: Vec<f32>,
    /// `[phase][set pair][plane][out]`: for two sets, the sum over the photosites of a plane of the
    /// products of their taps (twice it for two different sets), so that the squares of a blended
    /// filter cost [`SET_PAIRS`] terms instead of one per tap. Empty for the bilinear bank.
    grams: Vec<f32>,
    /// What [`synthesize`](Self::synthesize) adds around the filters. `None` for the bilinear bank,
    /// whose taps run on the linear samples and give the three output planes themselves.
    balance: Option<Balance>,
}

/// The steps around the filters of method G.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Balance {
    /// The gain of each plane (1 for a plane the mosaic does not have).
    pub(crate) gains: [f32; MAX_PLANES],
    /// `3 x N`: the planes the chain carries from the mosaic's planes.
    pub(crate) projection: [[f32; MAX_PLANES]; 3],
    /// For every phase the same-plane pairs its gradients are taken over.
    pairs: Vec<Vec<Pair>>,
    /// The directions that have a pair at every phase; the others get no weight.
    usable: [bool; 4],
}

/// One neighbour of the same plane, and its part in the gradient of each direction.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pair {
    dx: isize,
    dy: isize,
    weight: [f32; 4],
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

    /// Filter sets per phase: 5 (no direction and four directions), or 1 for the bilinear bank.
    #[must_use]
    pub fn banks(&self) -> usize {
        self.banks
    }

    /// The whole table, `[phase][bank][tap][out]`, [`MAX_PLANES`] outputs per tap.
    #[must_use]
    pub fn taps(&self) -> &[f32] {
        &self.taps
    }

    /// `[phase][set pair][plane][out]`, the sums of products of taps.
    pub(crate) fn grams(&self) -> &[f32] {
        &self.grams
    }

    pub(crate) fn balance(&self) -> Option<&Balance> {
        self.balance.as_ref()
    }

    /// How far outside a core a tile's buffer must reach for [`cfa_demosaic`] to read only what it
    /// holds: the radius, plus the shift of a folded index at the frame's edge.
    #[must_use]
    pub fn halo(&self) -> usize {
        let reach = if self.balance.is_some() {
            self.radius.max(DIRECTION_REACH)
        } else {
            self.radius
        };
        reach + self.map.rows().max(self.map.cols())
    }

    /// Makes the filters of `map` for the planes of `responses`: `neutral` is the value each plane
    /// records of a neutral under the photo's light (empty: all planes equal), `projection` the
    /// three planes made from the mosaic's (`3 x N`, row `o` the weights of the planes in output `o`).
    ///
    /// # Errors
    ///
    /// [`CpuError::Mismatch`] for a radius of 0 or above [`MAX_RADIUS`], responses or a neutral that
    /// do not match the mosaic's planes, numbers that are not finite, or a system that is not
    /// positive definite.
    pub fn synthesize(
        map: &PhaseMap,
        responses: &Responses,
        neutral: &[f64],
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
        if !neutral.is_empty() && neutral.len() != n_planes {
            return Err(bad("one neutral value per plane"));
        }
        let all_finite = responses.0.iter().flatten().all(|v| v.is_finite())
            && projection.iter().flatten().all(|v| v.is_finite())
            && neutral.iter().all(|v| v.is_finite() && *v > 0.0)
            && [
                prior.chroma_ratio,
                prior.luma_len,
                prior.chroma_len,
                prior.noise,
                prior.dc,
                prior.edge_along,
                prior.edge_across,
                prior.edge_chroma_ratio,
            ]
            .iter()
            .all(|v| v.is_finite() && *v > 0.0);
        if !all_finite {
            return Err(bad("a number is not finite or not positive"));
        }
        let top = neutral.iter().copied().fold(0.0, f64::max);
        let mut gains = [1.0f64; MAX_PLANES];
        for (g, v) in gains.iter_mut().zip(neutral) {
            *g = (top / v).clamp(1.0, MAX_GAIN);
        }
        // The balanced planes: a grey of luminance 1 reads 1 in every plane.
        let balanced: Vec<[f64; 3]> = responses
            .0
            .iter()
            .map(|g| if g[0] > 1e-6 { g.map(|v| v / g[0]) } else { *g })
            .collect();
        let (rows, cols) = (map.rows(), map.cols());
        let s = side(radius);
        let n = s * s;
        let r = radius as isize;
        let pos: Vec<(f64, f64)> = (0..n)
            .map(|t| {
                (
                    (t % s) as f64 - radius as f64,
                    (t / s) as f64 - radius as f64,
                )
            })
            .collect();
        let tap_planes: Vec<u32> = (0..rows * cols * n)
            .map(|i| {
                let (phase, t) = (i / n, i % n);
                let x = ((phase % cols) as isize + (t % s) as isize - r).rem_euclid(cols as isize);
                let y = ((phase / cols) as isize + (t / s) as isize - r).rem_euclid(rows as isize);
                u32::from(map.plane_table()[y as usize * cols + x as usize])
            })
            .collect();
        let mut taps = vec![0.0f32; rows * cols * BANKS * n * MAX_PLANES];
        for bank in 0..BANKS {
            let direction = bank.checked_sub(1).map(|d| DIRECTIONS[d]);
            let chroma = if direction.is_some() {
                prior.edge_chroma_ratio
            } else {
                prior.chroma_ratio
            };
            let variance = [1.0, chroma.powi(2), chroma.powi(2)];
            let lengths = [prior.luma_len, prior.chroma_len, prior.chroma_len];
            let mean_var: f64 = balanced
                .iter()
                .map(|g| (0..3).map(|c| g[c] * g[c] * variance[c]).sum::<f64>())
                .sum::<f64>()
                / n_planes as f64;
            // Correlation of component `c` between photosites `(dx, dy)` apart.
            let correlation = |c: usize, dx: f64, dy: f64| match direction {
                None => (-dx.hypot(dy) / lengths[c]).exp(),
                Some((ux, uy)) => {
                    let norm = ux.hypot(uy);
                    let along = (dx * ux + dy * uy) / norm;
                    let across = (dy * ux - dx * uy) / norm;
                    (-(along / prior.edge_along).hypot(across / prior.edge_across)).exp()
                }
            };
            // Covariance of plane p at one site and plane q at another.
            let cov = |p: usize, q: usize, dx: f64, dy: f64| -> f64 {
                let (gp, gq) = (&balanced[p], &balanced[q]);
                let level = if p == q { prior.dc * mean_var } else { 0.0 };
                level
                    + (0..3)
                        .map(|c| gp[c] * gq[c] * variance[c] * correlation(c, dx, dy))
                        .sum::<f64>()
            };
            let noise = prior.noise * mean_var;
            for (phase, planes_of) in tap_planes.chunks_exact(n).enumerate() {
                // The normal equations: C w = b, one right-hand side per plane.
                let mut c_mat = vec![0.0f64; n * n];
                for i in 0..n {
                    for j in 0..=i {
                        let (p, q) = (planes_of[i] as usize, planes_of[j] as usize);
                        let v = cov(p, q, pos[i].0 - pos[j].0, pos[i].1 - pos[j].1)
                            + if i == j { noise } else { 0.0 };
                        c_mat[i * n + j] = v;
                        c_mat[j * n + i] = v;
                    }
                }
                let mut b: Vec<f64> = (0..n_planes)
                    .flat_map(|o| {
                        pos.iter()
                            .zip(planes_of)
                            .map(move |(&(x, y), &q)| cov(o, q as usize, x, y))
                    })
                    .collect();
                cholesky_solve(&mut c_mat, n, &mut b, n_planes)
                    .map_err(|()| bad("not positive definite"))?;
                let at = (phase * BANKS + bank) * n * MAX_PLANES;
                for (o, w) in b.chunks_exact(n).enumerate() {
                    for (t, &v) in w.iter().enumerate() {
                        taps[at + t * MAX_PLANES + o] = v as f32;
                    }
                }
            }
        }
        if !taps.iter().all(|v| v.is_finite()) {
            return Err(bad("a tap is not finite"));
        }
        let grams = grams(&taps, &tap_planes, n);
        let (pairs, usable) = gradient_pairs(map);
        Ok(Self {
            radius,
            map: map.clone(),
            banks: BANKS,
            taps,
            grams,
            balance: Some(Balance {
                gains: gains.map(|v| v as f32),
                projection: projection.map(|row| row.map(|v| v as f32)),
                pairs,
                usable,
            }),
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
        let mut taps = vec![0.0f32; rows * cols * n * MAX_PLANES];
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
                for (i, tap) in taps[phase * n * MAX_PLANES..][..n * MAX_PLANES]
                    .chunks_exact_mut(MAX_PLANES)
                    .enumerate()
                {
                    for (v, row) in tap.iter_mut().zip(projection) {
                        *v = (0..planes).map(|q| row[q] * per_plane[q][i]).sum::<f64>() as f32;
                    }
                }
            }
        }
        Ok(Self {
            radius,
            map: map.clone(),
            banks: 1,
            taps,
            grams: Vec::new(),
            balance: None,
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

/// [`FilterBank::grams`] of the `taps` of a directional bank whose phases each have `n` taps.
fn grams(taps: &[f32], tap_planes: &[u32], n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(tap_planes.len() / n * SET_PAIRS * MAX_PLANES * MAX_PLANES);
    for (sets, planes) in taps
        .chunks_exact(BANKS * n * MAX_PLANES)
        .zip(tap_planes.chunks_exact(n))
    {
        for a in 0..BANKS {
            for b in a..BANKS {
                let mut sums = [[0.0f64; MAX_PLANES]; MAX_PLANES];
                let first = sets[a * n * MAX_PLANES..][..n * MAX_PLANES].chunks_exact(MAX_PLANES);
                let second = sets[b * n * MAX_PLANES..][..n * MAX_PLANES].chunks_exact(MAX_PLANES);
                for ((x, y), &plane) in first.zip(second).zip(planes) {
                    for ((sum, &x), &y) in sums[plane as usize].iter_mut().zip(x).zip(y) {
                        *sum += f64::from(x) * f64::from(y);
                    }
                }
                let times = if a == b { 1.0 } else { 2.0 };
                out.extend(sums.iter().flatten().map(|&v| (times * v) as f32));
            }
        }
    }
    out
}

/// For every phase the neighbours of its plane within [`GRADIENT_REACH`], each with its part in the
/// gradient of each direction (by its angle and its distance, normalised to sum 1 per direction),
/// and the directions every phase has a neighbour for.
fn gradient_pairs(map: &PhaseMap) -> (Vec<Vec<Pair>>, [bool; 4]) {
    let (rows, cols) = (map.rows() as isize, map.cols() as isize);
    let plane = |x: isize, y: isize| {
        map.plane_table()[(y.rem_euclid(rows) * cols + x.rem_euclid(cols)) as usize]
    };
    let mut usable = [true; 4];
    let pairs = (0..rows)
        .flat_map(|py| (0..cols).map(move |px| (px, py)))
        .map(|(px, py)| {
            let mut pairs = Vec::new();
            let mut total = [0.0f64; 4];
            for dy in -GRADIENT_REACH..=GRADIENT_REACH {
                for dx in -GRADIENT_REACH..=GRADIENT_REACH {
                    let far = dx * dx + dy * dy > GRADIENT_REACH * GRADIENT_REACH;
                    if (dx, dy) == (0, 0) || far || plane(px + dx, py + dy) != plane(px, py) {
                        continue;
                    }
                    let (x, y) = (dx as f64, dy as f64);
                    // The full weight along the direction, none from 45 degrees off it.
                    let weight = DIRECTIONS.map(|(ux, uy)| {
                        let off = (x * uy - y * ux).abs().atan2((x * ux + y * uy).abs());
                        (1.0 - off / std::f64::consts::FRAC_PI_4).max(0.0) / x.hypot(y)
                    });
                    // Rounding leaves a trace at exactly 45 degrees: no part of the direction.
                    let weight = weight.map(|w| if w > 1e-9 { w } else { 0.0 });
                    if weight.iter().any(|w| *w > 0.0) {
                        total.iter_mut().zip(weight).for_each(|(t, w)| *t += w);
                        pairs.push((dx, dy, weight));
                    }
                }
            }
            usable
                .iter_mut()
                .zip(total)
                .for_each(|(u, t)| *u &= t > 0.0);
            pairs
                .into_iter()
                .map(|(dx, dy, weight)| Pair {
                    dx,
                    dy,
                    // Divided by the sum of the weights, not of the hit counts: a mean difference
                    // per photosite of distance.
                    weight: std::array::from_fn(|d| (weight[d] / total[d].max(1e-12)) as f32),
                })
                .collect()
        })
        .collect();
    (pairs, usable)
}

/// The samples the filters read: `mosaic` multiplied by the gain of each plane and companded
/// ([`compand`]), or as it is for a bank without a balance. The device takes this buffer, so both
/// sides start from the same numbers.
pub(crate) fn companded(mosaic: &PhaseMosaic, bank: &FilterBank) -> Vec<f32> {
    let Some(balance) = bank.balance() else {
        return mosaic.data.clone();
    };
    let width = mosaic.width.max(1);
    let mut out = vec![0.0f32; mosaic.data.len()];
    out.par_chunks_mut(width)
        .zip(mosaic.data.par_chunks(width))
        .enumerate()
        .for_each(|(y, (row, src))| {
            for (x, (o, &v)) in row.iter_mut().zip(src).enumerate() {
                let gain = balance.gains[mosaic.plane_at(x, y)];
                *o = compand(f64::from(gain) * f64::from(v)) as f32;
            }
        });
    out
}

/// The buffer index of every frame position from `start - reach` to `start + len + reach`, folded
/// into the frame of `n` with the phase kept.
fn folded(
    start: usize,
    len: usize,
    reach: usize,
    (n, period): (usize, usize),
    (origin, held): (usize, usize),
) -> Result<Vec<usize>, CpuError> {
    (0..len + 2 * reach)
        .map(|i| {
            fold_index(start as isize + i as isize - reach as isize, n, period)
                .checked_sub(origin)
                .filter(|v| *v < held)
                .ok_or_else(|| {
                    CpuError::Mismatch(
                        "a window reads outside the buffer: the tile's halo is too small"
                            .to_owned(),
                    )
                })
        })
        .collect()
}

/// The share of each direction's filters at every photosite of `core`, row by row (the filters of no
/// direction take what is left of 1). Computed once, on the host, from the companded `samples`, and
/// read by both the CPU reference and the device. All zero for a bank of one set.
///
/// # Errors
///
/// [`CpuError::Mismatch`] when a gradient reads outside the buffer.
pub(crate) fn direction_weights(
    mosaic: &PhaseMosaic,
    samples: &[f32],
    bank: &FilterBank,
    core: Rect,
) -> Result<Vec<[f32; 4]>, CpuError> {
    let Some(balance) = bank.balance() else {
        return Ok(vec![[0.0; 4]; core.area()]);
    };
    let place = mosaic.place;
    let across = (place.frame_width, mosaic.map.cols());
    let down = (place.frame_height, mosaic.map.rows());
    // The photosites the gradients are taken at: the core and the Gaussian's reach around it,
    // folded at the frame's edges.
    let xs = folded(
        place.x0 + core.x,
        core.w,
        SMOOTH_RADIUS,
        across,
        (place.x0, mosaic.width),
    )?;
    let ys = folded(
        place.y0 + core.y,
        core.h,
        SMOOTH_RADIUS,
        down,
        (place.y0, mosaic.height),
    )?;
    // Where the neighbours within the gradients' reach of each position lie, along one axis.
    let neighbours =
        |positions: &[usize], (n, period): (usize, usize), origin: usize, held: usize| {
            positions
                .iter()
                .map(|&at| {
                    let mut near = [0usize; 2 * GRADIENT_REACH as usize + 1];
                    for (d, v) in (-GRADIENT_REACH..).zip(&mut near) {
                        *v = fold_index((origin + at) as isize + d, n, period)
                            .checked_sub(origin)
                            .filter(|v| *v < held)
                            .ok_or_else(|| {
                                CpuError::Mismatch("a gradient reads outside the buffer".to_owned())
                            })?;
                    }
                    Ok(near)
                })
                .collect::<Result<Vec<_>, CpuError>>()
        };
    let x_near = neighbours(&xs, across, place.x0, mosaic.width)?;
    let y_near = neighbours(&ys, down, place.y0, mosaic.height)?;
    let width = xs.len();
    let mut raw = vec![[0.0f32; 4]; width * ys.len()];
    raw.par_chunks_mut(width.max(1))
        .zip(ys.par_iter().zip(&y_near))
        .for_each(|(row, (&y, y_near))| {
            for ((g, &x), x_near) in row.iter_mut().zip(&xs).zip(&x_near) {
                let here = samples[y * mosaic.width + x];
                let phase = mosaic.map.phase(place.x0 + x, place.y0 + y);
                for pair in &balance.pairs[phase] {
                    let xx = x_near[(pair.dx + GRADIENT_REACH) as usize];
                    let yy = y_near[(pair.dy + GRADIENT_REACH) as usize];
                    let difference = (samples[yy * mosaic.width + xx] - here).abs();
                    for (g, w) in g.iter_mut().zip(pair.weight) {
                        *g += w * difference;
                    }
                }
            }
        });
    let mut kernel: [f32; 2 * SMOOTH_RADIUS + 1] = std::array::from_fn(|i| {
        let d = i as f64 - SMOOTH_RADIUS as f64;
        (-d * d / (2.0 * SMOOTH_SIGMA * SMOOTH_SIGMA)).exp() as f32
    });
    let sum: f32 = kernel.iter().sum();
    kernel.iter_mut().for_each(|k| *k /= sum);
    let smooth = |values: &mut dyn Iterator<Item = [f32; 4]>| {
        let mut out = [0.0f32; 4];
        for (v, k) in values.zip(kernel) {
            for (o, v) in out.iter_mut().zip(v) {
                *o += k * v;
            }
        }
        out
    };
    // Along the rows, then down the columns.
    let rows: Vec<[f32; 4]> = raw
        .par_chunks(width.max(1))
        .flat_map_iter(|row| {
            row.windows(kernel.len())
                .map(|w| smooth(&mut w.iter().copied()))
        })
        .collect();
    let mut out = vec![[0.0f32; 4]; core.area()];
    out.par_chunks_mut(core.w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            for (x, o) in row.iter_mut().enumerate() {
                let g = smooth(&mut (0..kernel.len()).map(|k| rows[(y + k) * core.w + x]));
                *o = shares(g, balance.usable);
            }
        });
    Ok(out)
}

/// The shares of the directions from their smoothed gradients `g`: the eighth power of how close
/// each comes to the smallest, and a flat part, the square of the smallest over the largest, left to
/// the filters of no direction.
fn shares(g: [f32; 4], usable: [bool; 4]) -> [f32; 4] {
    let used = || g.iter().zip(usable).filter_map(|(&g, u)| u.then_some(g));
    let low = used().fold(f32::INFINITY, f32::min) + GRADIENT_FLOOR;
    let high = used().fold(0.0, f32::max) + GRADIENT_FLOOR;
    let mut share: [f32; 4] = std::array::from_fn(|d| {
        if usable[d] {
            let near = low / (g[d] + GRADIENT_FLOOR);
            let square = near * near;
            (square * square) * (square * square)
        } else {
            0.0
        }
    });
    let total: f32 = share.iter().sum();
    if total > 0.0 {
        let flat = (low / high) * (low / high);
        let scale = (1.0 - flat).max(0.0) / total;
        share.iter_mut().for_each(|s| *s *= scale);
    }
    share
}

/// The squares of the taps of the filter blended in the shares `part` at `phase`: `[q][o]`, output
/// `o` over the photosites of plane `q`.
fn squares(grams: &[f32], phase: usize, part: [f32; BANKS]) -> [[f64; MAX_PLANES]; MAX_PLANES] {
    let per_phase = SET_PAIRS * MAX_PLANES * MAX_PLANES;
    let shares = (0..BANKS)
        .flat_map(|a| (a..BANKS).map(move |b| (a, b)))
        .map(|(a, b)| f64::from(part[a]) * f64::from(part[b]));
    let mut out = [[0.0f64; MAX_PLANES]; MAX_PLANES];
    for (pair, share) in grams[phase * per_phase..][..per_phase]
        .chunks_exact(MAX_PLANES * MAX_PLANES)
        .zip(shares)
    {
        for (o, v) in out.iter_mut().flatten().zip(pair) {
            *o += share * f64::from(*v);
        }
    }
    out
}

/// The planes the chain carries at one photosite, from the filtered companded planes `acc` and the
/// squares of the taps that made them (`squares[q][o]`: output `o`, over the photosites of plane
/// `q`): the curve undone, the noise bias returned, the gains taken out, the projection.
fn finish(
    acc: [f64; MAX_PLANES],
    squares: &[[f64; MAX_PLANES]; MAX_PLANES],
    balance: &Balance,
    noise: (f64, f64),
) -> [f64; 3] {
    let (a, b) = noise;
    let mut u = acc.map(expand);
    // The variance of the companded samples of each plane at the level found here: that of the
    // balanced sample `g v` is `g^2 (a v + b)`, and the curve's slope squared is `1 / (4 (x + c))`.
    let variance: [f64; MAX_PLANES] = std::array::from_fn(|q| {
        let g = f64::from(balance.gains[q]);
        let x = u[q].max(0.0);
        let linear = g * a * x + g * g * b;
        let d = x + CURVE_OFFSET;
        linear / (4.0 * d + NOISE_DAMPING * linear / d)
    });
    // The mean of output `o` loses to the curve the variance of each plane's samples, less what the
    // average over them keeps.
    for (o, v) in u.iter_mut().enumerate() {
        let lost: f64 = (0..MAX_PLANES)
            .map(|q| (f64::from(u8::from(o == q)) - squares[q][o]) * variance[q])
            .sum();
        *v = (*v + lost) / f64::from(balance.gains[o]);
    }
    balance
        .projection
        .map(|row| (0..MAX_PLANES).map(|q| f64::from(row[q]) * u[q]).sum())
}

/// The shot and read noise the correction uses: a model that is not finite or negative is no noise.
pub(crate) fn noise_terms(noise: &NoiseModel) -> (f64, f64) {
    let usable = |v: f64| if v.is_finite() { v.max(0.0) } else { 0.0 };
    (usable(noise.a), usable(noise.b))
}

/// Method G on the part `core` of a normalised mosaic: the three output planes over `core`, as an
/// image placed at `mosaic.place` offset by the core's corner. The buffer must hold every sample
/// the windows read (core grown by [`FilterBank::halo`], clamped to the frame). `noise` is the
/// noise of the normalised samples, for the mean the curve takes from noisy ones (a zero model
/// corrects nothing).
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
    noise: &NoiseModel,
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
    let samples = companded(mosaic, bank);
    let shares = direction_weights(mosaic, &samples, bank, core)?;
    let noise = noise_terms(noise);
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
                let share = shares[cy * core.w + cx];
                let mut part = [0.0f32; BANKS];
                part[0] = 1.0 - share.iter().sum::<f32>();
                part[1..].copy_from_slice(&share);
                let mut window = [0.0f64; MAX_TAPS];
                let lines = ys[..s]
                    .iter()
                    .map(|&yy| &samples[yy * mosaic.width..][..mosaic.width]);
                for (held, line) in window[..n].chunks_exact_mut(s).zip(lines) {
                    for (v, &xx) in held.iter_mut().zip(&xs[..s]) {
                        *v = f64::from(line[xx]);
                    }
                }
                // Each set's sum, then the sums in their shares.
                let mut acc = [0.0f64; MAX_PLANES];
                let sets = &bank.taps[phase * bank.banks * n * MAX_PLANES..];
                for (set, part) in sets.chunks_exact(n * MAX_PLANES).zip(part).take(bank.banks) {
                    let mut sum = [0.0f64; MAX_PLANES];
                    for (tap, &v) in set.chunks_exact(MAX_PLANES).zip(&window[..n]) {
                        for (a, &w) in sum.iter_mut().zip(tap) {
                            *a += f64::from(w) * v;
                        }
                    }
                    for (a, sum) in acc.iter_mut().zip(sum) {
                        *a += f64::from(part) * sum;
                    }
                }
                let rgb = match bank.balance() {
                    Some(balance) => {
                        finish(acc, &squares(bank.grams(), phase, part), balance, noise)
                    }
                    None => [acc[0], acc[1], acc[2]],
                };
                for (c, v) in rgb.into_iter().enumerate() {
                    row[c * core.w + cx] = v as f32;
                }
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

        /// What each plane records of a white of the picture.
        #[must_use]
        pub fn neutral(&self) -> Vec<f64> {
            self.mix
                .iter()
                .map(|m| m.iter().map(|&v| f64::from(v)).sum())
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
                &self.neutral(),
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
