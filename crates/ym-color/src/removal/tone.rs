//! The rim samples, the tone grid and the mean-value membrane of Object Removal (`docs/37` sections 3.1 and 4.2).
//!
//! **The rim.** The outline of a piece's `H_d` is traced (Moore neighbour tracing, 8-connected, clockwise on the screen) and
//! `K = clamp(ceil(perimeter / 16 px), 8, 128)` samples are taken at equal steps along it. Each sample owns its **band**: the pixels
//! within `b_r` of it that are outside `H_d`, inside the photo and not in another hole, and, for a Heal, whose source `x + o_k` is
//! in the photo and in no hole. A sample whose band is empty takes its mismatch from its neighbours along the rim
//! ([`super::reduce`]).
//!
//! **The membrane.** `N(u) = sum_k lambda_k(u) delta_k` with the mean-value coordinates of Floater (2003) over the polygon of the rim
//! samples, on a coarse grid; the weights are made once per analysis ([`ToneGrid::build`]) in `f64`, and per render the membrane is a
//! small matrix product ([`ToneGrid::membrane`]). `delta(p)` is the bilinear interpolation of the grid ([`ToneGrid::interp`]).
//! A node outside the polygon uses the same formula (signed angles, Hormann and Floater 2006): weights may be negative there, but they
//! sum to 1 and reproduce linear functions, so the membrane is exact for a linear mismatch in every cell.

use super::{RemovalError, RemovalMask, Window};

/// The fewest rim samples of a piece.
pub const RIM_MIN: usize = 8;
/// The most rim samples of a piece.
pub const RIM_MAX: usize = 128;
/// The grid's fewest nodes on a side.
pub const GRID_MIN: usize = 4;
/// The grid's most nodes on a side.
pub const GRID_MAX: usize = 64;
/// The rim's spacing in pixels (`K = perimeter / 16`).
pub const RIM_SPACING_PX: f64 = 16.0;
/// The grid's spacing in pixels (a side is `box / 4`).
pub const GRID_SPACING_PX: f64 = 4.0;

/// The number of rim samples for an outline of `perimeter_px` pixels: `clamp(ceil(perimeter / 16), 8, 128)`.
#[must_use]
pub fn rim_count(perimeter_px: usize) -> usize {
    ((perimeter_px as f64 / RIM_SPACING_PX).ceil() as usize).clamp(RIM_MIN, RIM_MAX)
}

/// The grid's nodes along a box of `box_px` pixels: `clamp(ceil(box / 4), 4, 64)`.
#[must_use]
pub fn grid_side(box_px: usize) -> usize {
    ((box_px as f64 / GRID_SPACING_PX).ceil() as usize).clamp(GRID_MIN, GRID_MAX)
}

/// One rim sample: its place (a pixel on the outline of `H_d`) and its band.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RimSample {
    /// The sample's pixel.
    pub pos: [i64; 2],
    /// The band's pixels, in reading order.
    pub band: Vec<[i32; 2]>,
}

/// The outline of `H_d`: the pixels of its outer boundary in order, 8-connected, closed (the last is next to the first). Tracing
/// starts at the first pixel in reading order. A 1-pixel-wide piece passes some pixels twice. Empty for an empty mask.
#[must_use]
pub fn trace_outline(mask: &RemovalMask) -> Vec<[i64; 2]> {
    const D: [[i64; 2]; 8] = [
        [-1, 0],
        [-1, -1],
        [0, -1],
        [1, -1],
        [1, 0],
        [1, 1],
        [0, 1],
        [-1, 1],
    ];
    let w = mask.window;
    let mut start = None;
    'find: for y in w.y..w.y1() {
        for x in w.x..w.x1() {
            if mask.in_filled(x, y) {
                start = Some([x, y]);
                break 'find;
            }
        }
    }
    let Some(s) = start else { return Vec::new() };
    let mut path = vec![s];
    let mut c = s;
    // The pixel west of the first in reading order is outside: the backtrack starts there.
    let mut bdir = 0usize;
    let mut first_next: Option<[i64; 2]> = None;
    let cap = mask.filled_px() * 8 + 16;
    for _ in 0..cap {
        let mut found = None;
        for i in 1..=8 {
            let d = (bdir + i) % 8;
            let n = [c[0] + D[d][0], c[1] + D[d][1]];
            if mask.in_filled(n[0], n[1]) {
                found = Some((d, n));
                break;
            }
        }
        let Some((d, n)) = found else { break };
        match first_next {
            None => first_next = Some(n),
            Some(f) => {
                if c == s && n == f {
                    break;
                }
            }
        }
        let prev = D[(d + 7) % 8];
        let backtrack = [c[0] + prev[0], c[1] + prev[1]];
        let diff = [backtrack[0] - n[0], backtrack[1] - n[1]];
        bdir = D.iter().position(|e| *e == diff).unwrap_or(0);
        path.push(n);
        c = n;
    }
    if path.len() > 1 && path.last() == Some(&s) {
        path.pop();
    }
    path
}

/// What [`build_rim_and_grid`] makes: the samples, the union of their bands and the grid.
pub(super) type RimAndGrid = (Vec<RimSample>, Vec<[i32; 2]>, ToneGrid);

/// TRIAL F6: the reach of the narrow band, in analysis pixels.
const TRIAL_BAND_PX: f64 = 2.5;

/// TRIAL F6: `H_d` cut back to where the default ramp (Edge 30) ends. The band's width is taken as the farthest pixel of
/// `H_d` from `H`.
fn shrink_to_ramp(mask: &RemovalMask) -> Result<RemovalMask, RemovalError> {
    let band = mask
        .cells()
        .iter()
        .zip(mask.distances())
        .filter(|(c, _)| **c != 0)
        .map(|(_, d)| f64::from(*d))
        .fold(0.0, f64::max);
    let ramp = (0.3 * band).max(1.5);
    let cells = mask
        .cells()
        .iter()
        .zip(mask.distances())
        .map(|(c, d)| if f64::from(*d) <= ramp { *c } else { 0 })
        .collect();
    RemovalMask::from_cells(mask.window, cells)
}

/// The rim samples of a piece with their bands, the union of the bands (reading order) and the tone grid with its weights.
///
/// `excluded` says which pixels are in another hole; `copies(pos, x, y)` whether the sample at `pos` may compare the band pixel
/// `(x, y)` with its source (a source in a hole or outside the photo does not count). The union holds the pixels whatever their
/// source: the grain's rim statistics read the picture there, not the source.
///
/// # Errors
/// [`RemovalError::EmptyPiece`] if the mask has no pixel.
pub(super) fn build_rim_and_grid(
    mask: &RemovalMask,
    frame: Window,
    band_radius_px: f64,
    excluded: &dyn Fn(i64, i64) -> bool,
    copies: &dyn Fn([i64; 2], i64, i64) -> bool,
) -> Result<RimAndGrid, RemovalError> {
    // TRIAL F6 (never merged): the rim lies where the default ramp ends instead of outside H_d, and its band is narrow.
    let shrunk = std::env::var_os("YM_TRIAL_F6")
        .map(|_| shrink_to_ramp(mask))
        .transpose()?;
    let (mask, band_radius_px) = match &shrunk {
        Some(m) => (m, TRIAL_BAND_PX),
        None => (mask, band_radius_px),
    };
    let outline = trace_outline(mask);
    if outline.is_empty() {
        return Err(RemovalError::EmptyPiece);
    }
    let p = outline.len();
    let k = rim_count(p).min(p);
    let reach = band_radius_px.max(0.0);
    let r2 = reach * reach;
    let ri = reach.ceil() as i64;
    let mut rim = Vec::with_capacity(k);
    let mut union: Vec<[i32; 2]> = Vec::new();
    for i in 0..k {
        let pos = outline[i * p / k];
        let mut band = Vec::new();
        for y in (pos[1] - ri)..=(pos[1] + ri) {
            for x in (pos[0] - ri)..=(pos[0] + ri) {
                let (dx, dy) = ((x - pos[0]) as f64, (y - pos[1]) as f64);
                if dx * dx + dy * dy > r2
                    || !frame.contains(x, y)
                    || mask.in_filled(x, y)
                    || excluded(x, y)
                {
                    continue;
                }
                band.push([x as i32, y as i32]);
            }
        }
        union.extend_from_slice(&band);
        band.retain(|q| copies(pos, i64::from(q[0]), i64::from(q[1])));
        rim.push(RimSample { pos, band });
    }
    union.sort_unstable_by_key(|q| (q[1], q[0]));
    union.dedup();
    let poly: Vec<[f64; 2]> = rim
        .iter()
        .map(|s| [s.pos[0] as f64, s.pos[1] as f64])
        .collect();
    let tone = ToneGrid::build(mask.window, &poly);
    Ok((rim, union, tone))
}

/// The coarse grid over a piece's box with the mean-value weights of every node over the rim samples (`docs/37` section 3.1: at most
/// 64 by 64 by 128 weights, stored here in `f64`).
#[derive(Debug, Clone, PartialEq)]
pub struct ToneGrid {
    /// The piece's box; the nodes span its pixel centres, first to last, evenly.
    pub window: Window,
    nx: usize,
    ny: usize,
    k: usize,
    weights: Vec<f64>,
}

impl ToneGrid {
    /// Builds the grid over `window` and the weights of each node over the polygon of rim positions `poly`.
    #[must_use]
    pub fn build(window: Window, poly: &[[f64; 2]]) -> Self {
        let nx = grid_side(window.w);
        let ny = grid_side(window.h);
        let k = poly.len();
        let mut grid = Self {
            window,
            nx,
            ny,
            k,
            weights: Vec::new(),
        };
        let mut weights = Vec::with_capacity(nx * ny * k);
        for j in 0..ny {
            for i in 0..nx {
                weights.extend(membrane_weights(grid.node(i, j), poly));
            }
        }
        grid.weights = weights;
        grid
    }

    /// Nodes across.
    #[must_use]
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Nodes down.
    #[must_use]
    pub fn ny(&self) -> usize {
        self.ny
    }

    /// Rim samples (weights per node).
    #[must_use]
    pub fn rim_count(&self) -> usize {
        self.k
    }

    /// The number of nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nx * self.ny
    }

    /// The place of node `(i, j)` in pixels.
    #[must_use]
    pub fn node(&self, i: usize, j: usize) -> [f64; 2] {
        let span = |n: usize, len: usize, o: i64, idx: usize| {
            if len <= 1 || n <= 1 {
                o as f64
            } else {
                o as f64 + idx as f64 * (len - 1) as f64 / (n - 1) as f64
            }
        };
        [
            span(self.nx, self.window.w, self.window.x, i),
            span(self.ny, self.window.h, self.window.y, j),
        ]
    }

    /// The weights of node `(i, j)` over the rim samples.
    #[must_use]
    pub fn weights_at(&self, i: usize, j: usize) -> &[f64] {
        let o = (j * self.nx + i) * self.k;
        &self.weights[o..o + self.k]
    }

    /// `N(u)` at every node: `sum_k lambda_k delta_k` in the order of `k`, per channel (reading order of the nodes).
    #[must_use]
    pub fn membrane(&self, delta_k: &[[f64; 3]]) -> Vec<[f64; 3]> {
        let mut out = Vec::with_capacity(self.node_count());
        for j in 0..self.ny {
            for i in 0..self.nx {
                let lam = self.weights_at(i, j);
                let mut acc = [0.0; 3];
                for (l, d) in lam.iter().zip(delta_k) {
                    for c in 0..3 {
                        acc[c] += l * d[c];
                    }
                }
                out.push(acc);
            }
        }
        out
    }

    /// `delta(p)`: the bilinear interpolation of the grid values at a place (clamped to the box).
    #[must_use]
    pub fn interp(&self, values: &[[f64; 3]], x: f64, y: f64) -> [f64; 3] {
        let axis = |n: usize, len: usize, o: i64, p: f64| -> (usize, f64) {
            if len <= 1 || n <= 1 {
                return (0, 0.0);
            }
            let t = ((p - o as f64) / (len - 1) as f64 * (n - 1) as f64).clamp(0.0, (n - 1) as f64);
            let i0 = (t.floor() as usize).min(n - 2);
            (i0, t - i0 as f64)
        };
        let (i0, tx) = axis(self.nx, self.window.w, self.window.x, x);
        let (j0, ty) = axis(self.ny, self.window.h, self.window.y, y);
        let i1 = (i0 + 1).min(self.nx - 1);
        let j1 = (j0 + 1).min(self.ny - 1);
        let at = |i: usize, j: usize| values[j * self.nx + i];
        let (a, b, c, d) = (at(i0, j0), at(i1, j0), at(i0, j1), at(i1, j1));
        let mut out = [0.0; 3];
        for ch in 0..3 {
            let top = a[ch] * (1.0 - tx) + b[ch] * tx;
            let bottom = c[ch] * (1.0 - tx) + d[ch] * tx;
            out[ch] = top * (1.0 - ty) + bottom * ty;
        }
        out
    }
}

/// The weights of a node: the mean-value coordinates for arbitrary planar polygons (Hormann and Floater 2006) everywhere, inside the
/// polygon or out. Outside they may be negative, but they sum to 1 and reproduce linear functions; there is no special rule for a node
/// outside the piece. See [`mean_value_weights`] for the degenerate cases.
#[must_use]
pub fn membrane_weights(u: [f64; 2], poly: &[[f64; 2]]) -> Vec<f64> {
    mean_value_weights(u, poly)
}

fn nearest_one_hot(u: [f64; 2], poly: &[[f64; 2]]) -> Vec<f64> {
    let mut best = 0;
    let mut best_d = f64::INFINITY;
    for (k, p) in poly.iter().enumerate() {
        let d = (p[0] - u[0]).powi(2) + (p[1] - u[1]).powi(2);
        if d < best_d {
            best_d = d;
            best = k;
        }
    }
    let mut w = vec![0.0; poly.len()];
    w[best] = 1.0;
    w
}

/// Even-odd point in polygon.
#[must_use]
pub fn point_in_polygon(u: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n.wrapping_sub(1);
    for i in 0..n {
        let (a, b) = (poly[i], poly[j]);
        if (a[1] > u[1]) != (b[1] > u[1])
            && u[0] < (b[0] - a[0]) * (u[1] - a[1]) / (b[1] - a[1]) + a[0]
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// The mean-value coordinates of Floater (2003) of `u` over the closed polygon `poly`: `lambda_k = omega_k / sum omega`,
/// `omega_k = (tan(alpha_{k-1} / 2) + tan(alpha_k / 2)) / |r_k - u|`, `alpha_k` the angle at `u` between `r_k` and `r_{k+1}`.
///
/// With signed angles this is the generalisation of Hormann and Floater (2006): it holds for any simple planar polygon and any `u`
/// off the polygon, inside or outside, convex or not. The weights sum to 1 and reproduce linear functions (`sum lambda_k r_k = u`);
/// they are positive inside a convex polygon and may be negative elsewhere. At a vertex the weight is 1 for it; on an edge (to 1e-10
/// relative) they interpolate its two ends. The sum of the `omega` can vanish on a curve outside a non-convex polygon; there (and for
/// fewer than three vertices) the weights fall back to the nearest vertex, so nothing is ever NaN or infinite.
#[must_use]
pub fn mean_value_weights(u: [f64; 2], poly: &[[f64; 2]]) -> Vec<f64> {
    let n = poly.len();
    if n < 3 {
        return nearest_one_hot(u, poly);
    }
    let d: Vec<[f64; 2]> = poly.iter().map(|p| [p[0] - u[0], p[1] - u[1]]).collect();
    let r: Vec<f64> = d.iter().map(|e| e[0].hypot(e[1])).collect();
    const EPS: f64 = 1e-12;
    if let Some(k) = r.iter().position(|&e| e < EPS) {
        let mut w = vec![0.0; n];
        w[k] = 1.0;
        return w;
    }
    let mut tan_half = vec![0.0; n];
    for k in 0..n {
        let m = (k + 1) % n;
        let cross = d[k][0] * d[m][1] - d[k][1] * d[m][0];
        let dot = d[k][0] * d[m][0] + d[k][1] * d[m][1];
        let rr = r[k] * r[m];
        if cross.abs() <= 1e-10 * rr && dot < 0.0 {
            // On the edge between k and m.
            let t = r[k] / (r[k] + r[m]);
            let mut w = vec![0.0; n];
            w[k] = 1.0 - t;
            w[m] = t;
            return w;
        }
        let den = rr + dot;
        if den == 0.0 {
            return nearest_one_hot(u, poly);
        }
        tan_half[k] = cross / den;
    }
    let mut omega = vec![0.0; n];
    let mut sum = 0.0;
    for k in 0..n {
        let prev = (k + n - 1) % n;
        omega[k] = (tan_half[prev] + tan_half[k]) / r[k];
        sum += omega[k];
    }
    let scale: f64 = omega.iter().map(|w| w.abs()).sum();
    if !sum.is_finite() || !scale.is_finite() || sum.abs() <= 1e-12 * scale {
        return nearest_one_hot(u, poly);
    }
    for w in &mut omega {
        *w /= sum;
    }
    omega
}
