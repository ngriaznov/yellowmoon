//! The geometry sampler (`docs/17-gpu.md` section 11): camera RGB sampled through a grid that maps
//! the pixels of a view or an export to positions in a pixel buffer, through the camera's EXIF
//! orientation, the user's quarter turns, the straighten angle and the crop. This is the CPU
//! reference of `shaders/sampler.wgsl` and the implementation `ym-core` calls (a port of its
//! `pipeline::frame::sample_to_camera`, with its `Grid` reduced to plain data, [`SamplerGrid`]).
//!
//! # The model
//!
//! Positions are continuous: pixel `i` covers `[i, i + 1)` and has its centre at `i + 0.5`. An
//! output pixel `(x, y)` samples the buffer at [`SamplerGrid::source`]: the output position goes
//! through the affine `to_canvas` (crop and straighten), is divided by the canvas size, turned by the
//! user's quarter turns and by the EXIF orientation (a signed permutation of the fractions) and
//! scaled to the buffer. A position outside the canvas (beyond a tolerance of 1e-6 px) is *outside
//! the photo*: the pixel is zero and marked in the mask.
//!
//! # The lens's bend (L4, `docs/21` section 4)
//!
//! A grid may carry a [`SamplerWarp`]: the anamorphic bend, the lens's distortion and the zoom. It
//! sits between the canvas position and the division by the canvas size: the canvas position is
//! replaced by the photo position it reads, `F^-1(c / z)` in half-diagonal units about the canvas
//! centre ([`SamplerWarp::canvas_to_photo`], three Newton steps in `f64`). The inside test is on the
//! canvas position, before the warp; the position it gives is clamped to the buffer as before. A grid
//! with a warp is never a pixel copy, and its kernel is chosen by the largest shrink over the canvas
//! ([`SamplerGrid::kernel`]). Three kernels:
//!
//! * [`Kernel::Copy`]: the pixel the grid points at (an exact grid: no straighten angle, one buffer
//!   pixel per output pixel, centres on centres);
//! * [`Kernel::Bicubic`]: Catmull-Rom, for rotation and magnification and shrinking by up to 1.25;
//! * [`Kernel::Box`]`(n)`: bilinear averaged over `n x n` sub-samples per output pixel, for shrinking
//!   by more than 1.25 (`n` from 2 to 4). A sub-sample outside the photo does not count; a pixel with
//!   none is outside.
//!
//! The arithmetic is `f64` for positions and `f32` for samples, as in `ym-core`.
//!
//! # Perspective correction (`docs/40-perspective.md` section 2.4)
//!
//! A grid may carry a [`Projective`] map, `H^-1`: then `to_canvas` takes an output position to the plane of
//! the *corrected* photo, and [`Projective`] takes that to the canvas, before the inside test, the bend, the
//! turns and the camera's orientation. A position whose third coordinate is not positive is outside. Such a
//! grid is never a pixel copy. Its kernel is the one of the zoom, as without a correction, and where the
//! correction shrinks the photo the filter is widened by the local amount along each buffer axis
//! ([`SamplerGrid::widening`], `docs/40` section 2.6). The
//! device kernel does not read its positions through the affine map ([`SamplerGrid::affine_to_buffer`] says
//! nothing about a correction) but through the map about one point of each block of output pixels
//! ([`SamplerGrid::perspective_blocks`], [`crate::kernels::sampler`]).
//!
//! # The photo frame (`docs/23-nodes.md` section 3.6)
//!
//! The mask shapes of the nodes are placed in the **photo frame**: the photo as the camera oriented it, after
//! the lens corrections, before the lens's bend, the crop, the straightening and the user's turn. The
//! position of an output pixel in it is the oriented fraction the chain above passes through between the
//! turn and the camera's orientation: [`SamplerGrid::photo_at`] (the same chain as
//! [`SamplerGrid::source_at`] up to [`canvas_to_oriented`], clamped to the photo). The pixel's position is
//! that of its centre; a pixel the box kernel averages gets the mean of the positions of the sub-samples
//! that fell inside the photo ([`SamplerGrid::photo_position`]). [`GridPositions`] gives them to the
//! colour chain's CPU frames ([`ym_color::mask::PhotoMap`]) and the device kernel writes the same two
//! planes ([`photo_positions`] is the CPU twin that fills them for a pixel buffer the host sampled).
//! [`SamplerGrid::photo_frame`] is the render's [`PhotoFrame`]: the photo's aspect and the size of one
//! output pixel in units of its long edge.
//!
//! # For the device kernel
//!
//! [`SamplerGrid::affine_to_buffer`] collapses the position chain, without the warp, into one `f64`
//! affine map from the output position to the buffer position (the dihedral part is a signed
//! permutation, so the composition is affine), and [`SamplerGrid::inside_rows`] gives, per output row
//! and sub-sample, the exact interval of pixels the CPU predicate accepts. The kernel evaluates
//! positions in `f32` relative to the window it reads (the positions are small displacements, never
//! absolute coordinates of order 1e4: D4 of `docs/17-gpu.md`) and takes the inside test from those
//! intervals, so its mask equals the CPU's bit for bit. With a warp the kernel adds the warp's
//! displacement to that exact position ([`SamplerGrid::warp_frame`] gives it the linear part of the
//! dihedral map and the canvas centre).

use rayon::prelude::*;
use ym_color::mask::{LocalScale, PhotoFrame, PhotoMap};

use super::RgbImage;
use super::resample::sample_catmull_rom;

/// Largest straighten angle that counts as "none" (degrees).
const ANGLE_EPS_DEG: f64 = 1e-9;

/// The tolerance of the inside test, in canvas pixels: it keeps the edge pixels of an exact grid inside.
const INSIDE_TOL: f64 = 1e-6;

/// A user's clockwise quarter turn count and the camera's EXIF orientation, on fractions of the
/// photo: a point of the canvas to the same spot of the oriented photo.
#[must_use]
pub fn canvas_to_oriented(quarter_turns: u8, [u, v]: [f64; 2]) -> [f64; 2] {
    match quarter_turns % 4 {
        1 => [v, 1.0 - u],
        2 => [1.0 - u, 1.0 - v],
        3 => [1.0 - v, u],
        _ => [u, v],
    }
}

/// A point of the photo as the camera oriented it to the same spot on the sensor (both as fractions).
/// Orientations: 1 upright, 2 mirrored, 3 turned 180 degrees, 4 flipped, 5 transposed, 6 rotated 90
/// degrees clockwise to display, 7 transversed, 8 rotated 90 degrees counter-clockwise. A value
/// outside 1 to 8 is treated as 1.
#[must_use]
pub fn oriented_to_sensor(exif_orientation: u16, [u, v]: [f64; 2]) -> [f64; 2] {
    match exif_orientation {
        2 => [1.0 - u, v],
        3 => [1.0 - u, 1.0 - v],
        4 => [u, 1.0 - v],
        5 => [v, u],
        6 => [v, 1.0 - u],
        7 => [1.0 - v, 1.0 - u],
        8 => [1.0 - v, u],
        _ => [u, v],
    }
}

/// The largest side, in output pixels, of the blocks a corrected grid's map is given to the device in
/// ([`SamplerGrid::perspective_block_px`] halves it while the grid shrinks the photo). Blocks are counted in
/// absolute output coordinates.
pub const PERSPECTIVE_BLOCK_PX: usize = 32;

/// The widest the filter of a corrected grid gets, as a multiple of the filter without a correction
/// ([`SamplerGrid::widening`]). The limits of `docs/40` section 2.5 keep the local shrink under 2.3; this bounds
/// the loops.
pub const WIDEN_MAX: f64 = 3.0;

/// The smallest side of a block.
const PERSPECTIVE_BLOCK_MIN_PX: usize = 4;

/// The buffer pixels a block's side may span before it is halved: a displacement from the block's point is then
/// some tens of pixels, whose `f32` rounding is about 1e-5 px.
const PERSPECTIVE_BLOCK_SPAN_PX: f64 = 48.0;

/// The map from output positions to buffer positions of a corrected grid (without the lens's bend), written
/// about one point `u0` of a block of output pixels. A projective map about any of its points is again one:
///
/// ```text
/// p(u0 + d) = p0 + J d / (1 + g . d)
/// ```
///
/// exactly, so a kernel that has `p0` split into an integer and a fraction adds a displacement of a few tens of
/// pixels in `f32` and no number of order 1e4 ever rounds (D4 of `docs/17-gpu.md`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerspectiveBlock {
    /// `u0` less the block's first output position, a multiple of 1/8 (exact in an `f32`).
    pub centre: [f64; 2],
    /// `p0`, the buffer position of `u0`.
    pub at: [f64; 2],
    /// `J`, the map's derivative at `u0`, row-major.
    pub jacobian: [[f64; 2]; 2],
    /// `g`: the third coordinate at `u0 + d` over that at `u0` is `1 + g . d`.
    pub gradient: [f64; 2],
}

/// Rounds a coordinate that is within 1e-9 of an integer or half integer, so exact grids stay exact
/// through the floating point maps.
#[inline]
fn snap(v: f64) -> f64 {
    let r = (v * 2.0).round() / 2.0;
    if (v - r).abs() < 1e-9 { r } else { v }
}

/// The sampling kernel a grid asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// Read the pixel the grid points at.
    Copy,
    /// Catmull-Rom bicubic.
    Bicubic,
    /// Bilinear averaged over `n x n` sub-samples per output pixel (shrinking).
    Box(usize),
}

impl Kernel {
    /// Sub-samples per axis: 1 for the point kernels, `n` for the box.
    #[must_use]
    pub fn taps(self) -> usize {
        match self {
            Kernel::Box(n) => n,
            _ => 1,
        }
    }
}

/// An affine map `(x, y) -> (a x + b y + c, d x + e y + f)`, row-major `[[a, b, c], [d, e, f]]`.
pub type Affine2 = [[f64; 3]; 2];

fn apply(m: &Affine2, x: f64, y: f64) -> (f64, f64) {
    (
        m[0][0] * x + m[0][1] * y + m[0][2],
        m[1][0] * x + m[1][1] * y + m[1][2],
    )
}

/// A 3 x 3 projective map of the plane: `(x, y) -> (X / W, Y / W)` with `(X, Y, W) = m (x, y, 1)`. The
/// sign of `W` matters: a point with `W <= 0` is behind the camera and has no image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Projective {
    /// Row-major.
    pub m: [[f64; 3]; 3],
}

impl Projective {
    /// The identity map.
    pub const IDENTITY: Projective = Projective {
        m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };

    /// `(X, Y, W)`.
    #[inline]
    #[must_use]
    pub fn homogeneous(&self, x: f64, y: f64) -> [f64; 3] {
        self.m.map(|r| r[0] * x + r[1] * y + r[2])
    }

    /// The image of a point, or `None` when its third coordinate is not positive (or not a number).
    #[inline]
    #[must_use]
    pub fn apply(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let [px, py, w] = self.homogeneous(x, y);
        (w > 0.0).then(|| (px / w, py / w))
    }

    /// The map that applies `self` first and then `then`.
    #[must_use]
    pub fn then(&self, then: &Projective) -> Projective {
        let m = std::array::from_fn(|r| {
            std::array::from_fn(|c| (0..3).map(|k| then.m[r][k] * self.m[k][c]).sum())
        });
        Projective { m }
    }

    /// The matrix inverse, or `None` for a singular map. As a true inverse (not one up to a factor) it keeps
    /// the sign of the third coordinate: a point with `W > 0` comes back with `W > 0`.
    #[must_use]
    pub fn inverse(&self) -> Option<Projective> {
        let [[a, b, c], [d, e, f], [g, h, i]] = self.m;
        let adj = [
            [e * i - f * h, c * h - b * i, b * f - c * e],
            [f * g - d * i, a * i - c * g, c * d - a * f],
            [d * h - e * g, b * g - a * h, a * e - b * d],
        ];
        let det = a * adj[0][0] + b * adj[1][0] + c * adj[2][0];
        if !det.is_finite() || det.abs() < 1e-300 {
            return None;
        }
        Some(Projective {
            m: adj.map(|r| r.map(|v| v / det)),
        })
    }

    /// The derivative of the map at `(x, y)` applied to the step `(vx, vy)`, or `None` where `W <= 0`.
    #[must_use]
    pub fn step(&self, (x, y): (f64, f64), (vx, vy): (f64, f64)) -> Option<(f64, f64)> {
        let [px, py, w] = self.homogeneous(x, y);
        if w.is_nan() || w <= 0.0 {
            return None;
        }
        let d = self.m.map(|r| r[0] * vx + r[1] * vy);
        Some(((d[0] - px / w * d[2]) / w, (d[1] - py / w * d[2]) / w))
    }

    /// Whether every entry is finite.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.m.iter().flatten().all(|v| v.is_finite())
    }
}

impl From<Affine2> for Projective {
    fn from(a: Affine2) -> Self {
        Projective {
            m: [a[0], a[1], [0.0, 0.0, 1.0]],
        }
    }
}

/// The blocks of a corrected grid ([`SamplerGrid::perspective_blocks`]).
#[derive(Clone, Debug)]
pub struct PerspectiveBlocks<'a> {
    grid: &'a SamplerGrid,
    side: f64,
    to_buffer: Projective,
    off_photo: Option<OffPhoto>,
}

/// What a block whose centre is off the photo needs.
#[derive(Clone, Debug)]
struct OffPhoto {
    /// The corrected photo's outline in the corrected plane.
    outline: Vec<(f64, f64)>,
    /// Its bounds: left, top, right, bottom.
    bounds: [f64; 4],
    /// From the corrected plane back to the output.
    to_output: Affine2,
}

impl PerspectiveBlocks<'_> {
    /// The map about one point of block `(bx, by)`: the output positions `[bx, bx + 1) x [by, by + 1)` times
    /// the side. The point is the block's centre where that is on the photo, else a point of the block that
    /// is, so that the third coordinate there is that of the photo and never near 0. `None` for a block with
    /// no position on the photo.
    ///
    /// A function of the grid and the block alone, never of a window: a tile and the whole frame get the same
    /// numbers (D5).
    #[must_use]
    pub fn block(&self, bx: usize, by: usize) -> Option<PerspectiveBlock> {
        let (grid, side) = (self.grid, self.side);
        let origin = (bx as f64 * side, by as f64 * side);
        let mid = (origin.0 + 0.5 * side, origin.1 + 0.5 * side);
        let (cw, ch) = grid.canvas;
        let on_canvas = |(x, y): (f64, f64)| (0.0..=cw).contains(&x) && (0.0..=ch).contains(&y);
        let at = if grid.canvas_of(mid.0, mid.1).is_some_and(on_canvas) {
            mid
        } else {
            // The part of the block inside the corrected photo's outline, both convex in the corrected
            // plane; the mean of its corners lies in it.
            let off = self.off_photo.as_ref()?;
            let (x1, y1) = (origin.0 + side, origin.1 + side);
            let block = [
                (origin.0, origin.1),
                (x1, origin.1),
                (x1, y1),
                (origin.0, y1),
            ]
            .map(|(x, y)| apply(&grid.to_canvas, x, y));
            // Most such blocks lie wholly beside the outline's bounds.
            let [left, top, right, bottom] = off.bounds;
            if block.iter().all(|p| p.0 < left)
                || block.iter().all(|p| p.0 > right)
                || block.iter().all(|p| p.1 < top)
                || block.iter().all(|p| p.1 > bottom)
            {
                return None;
            }
            let part = clip_polygon(block.to_vec(), &off.outline);
            if part.is_empty() {
                return None;
            }
            let n = part.len() as f64;
            let (px, py) = part
                .iter()
                .fold((0.0, 0.0), |a, p| (a.0 + p.0 / n, a.1 + p.1 / n));
            apply(&off.to_output, px, py)
        };
        let eighth = |v: f64| (v * 8.0).round() / 8.0;
        let centre = [eighth(at.0 - origin.0), eighth(at.1 - origin.1)];
        let m = self.to_buffer.m;
        let [x, y, w] = self
            .to_buffer
            .homogeneous(origin.0 + centre[0], origin.1 + centre[1]);
        if w.is_nan() || w <= 0.0 {
            return None;
        }
        let p = [x / w, y / w];
        Some(PerspectiveBlock {
            centre,
            at: p,
            jacobian: std::array::from_fn(|r| {
                std::array::from_fn(|c| (m[r][c] - p[r] * m[2][c]) / w)
            }),
            gradient: [m[2][0] / w, m[2][1] / w],
        })
    }
}

/// The part of a convex polygon on the inner side of every edge of the convex polygon `clip`
/// (Sutherland-Hodgman); either orientation of `clip`.
fn clip_polygon(mut poly: Vec<(f64, f64)>, clip: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let n = clip.len();
    let area: f64 = (0..n)
        .map(|k| {
            let (a, b) = (clip[k], clip[(k + 1) % n]);
            a.0 * b.1 - b.0 * a.1
        })
        .sum();
    let sign = if area < 0.0 { -1.0 } else { 1.0 };
    for k in 0..n {
        let (a, b) = (clip[k], clip[(k + 1) % n]);
        let side = |p: (f64, f64)| sign * ((b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0));
        let mut out = Vec::with_capacity(poly.len() + 1);
        for i in 0..poly.len() {
            let (p, q) = (poly[i], poly[(i + 1) % poly.len()]);
            let (sp, sq) = (side(p), side(q));
            if sp >= 0.0 {
                out.push(p);
            }
            if (sp > 0.0 && sq < 0.0) || (sp < 0.0 && sq > 0.0) {
                let t = sp / (sp - sq);
                out.push((p.0 + t * (q.0 - p.0), p.1 + t * (q.1 - p.1)));
            }
        }
        poly = out;
        if poly.is_empty() {
            break;
        }
    }
    poly
}

/// The inverse of an affine map, or `None` for a singular one.
fn invert(m: &Affine2) -> Option<Affine2> {
    let [[a, b, c], [d, e, f]] = *m;
    let det = a * e - b * d;
    if !det.is_finite() || det.abs() < 1e-300 {
        return None;
    }
    let (ia, ib, id, ie) = (e / det, -b / det, -d / det, a / det);
    Some([[ia, ib, -(ia * c + ib * f)], [id, ie, -(id * c + ie * f)]])
}

/// The part `[t0, t1]` of the segment `a + t (b - a)`, `t` in `[0, 1]`, that lies in the box
/// `lo..=hi`, or `None` when none does (Liang-Barsky).
fn clip_segment(
    a: (f64, f64),
    b: (f64, f64),
    lo: (f64, f64),
    hi: (f64, f64),
) -> Option<(f64, f64)> {
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for (start, step, lo, hi) in [(a.0, b.0 - a.0, lo.0, hi.0), (a.1, b.1 - a.1, lo.1, hi.1)] {
        if step.abs() < 1e-12 {
            if start < lo || start > hi {
                return None;
            }
        } else {
            let (u, v) = ((lo - start) / step, (hi - start) / step);
            t0 = t0.max(u.min(v));
            t1 = t1.min(u.max(v));
        }
    }
    (t0 <= t1).then_some((t0, t1))
}

/// The lens's bend as the sampler reads it (L4, `docs/21` section 4): the anamorphic attachment's
/// bend (ten constants), the lens's own radial distortion and the zoom that keeps the corners filled.
/// A few numbers of plain data, `Copy`, so it can sit in a grid and in a cache key.
///
/// The map `F` takes a photo position to a canvas position, in half-diagonal units about the canvas
/// centre with `x` along the anamorphic axis (the canvas's horizontal, or its vertical when
/// [`SamplerWarp::axis_y`] is set):
///
/// ```text
/// r' = r (1 + d1 r^2 + d2 r^4)        (x1, y1) = (x, y) r'/r
/// x2 = x1 (1 + a1 x1^2 + a2 y1^2 + a3 x1^4 + a4 x1^2 y1^2 + a5 y1^4)
/// y2 = y1 (1 + b1 x1^2 + b2 y1^2 + b3 x1^4 + b4 x1^2 y1^2 + b5 y1^4)
/// ```
///
/// and the canvas is `z F(p)`. Sampling needs the inverse: a canvas position `c` reads the photo at
/// `F^-1(c / z)`, found by [`SamplerWarp::steps`] Newton steps from `c / z` with the 2 x 2 Jacobian, in
/// `f64`. The operations are those of `ym_lens::LensWarp` (`+ - * /` and one `sqrt`, in the same
/// order), so the two give the same bits; `ym-core` builds this from a `LensWarp` and a test holds
/// them equal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerWarp {
    /// `a1 .. a5` (already times `q - 1`): the terms of `x2` for `x^2, y^2, x^4, x^2 y^2, y^4`.
    pub bend_x: [f64; 5],
    /// `b1 .. b5` (already times `q - 1`): the terms of `y2` for `x^2, y^2, x^4, x^2 y^2, y^4`.
    pub bend_y: [f64; 5],
    /// `e k1`: the distortion's `r^2` coefficient, already scaled by Edges.
    pub d1: f64,
    /// `e k2`: the distortion's `r^4` coefficient, already scaled by Edges.
    pub d2: f64,
    /// The zoom `z`, 1 or more.
    pub zoom: f64,
    /// Newton steps of the inverse (`ym_lens::consts::NEWTON_STEPS`).
    pub steps: u8,
    /// The anamorphic axis is the canvas's `y` axis, not its `x`: the geometry of a DNG, whose canvas
    /// is the sensor buffer, has it when the picture's horizontal is the buffer's vertical.
    pub axis_y: bool,
}

/// `G` of one axis for the ten constants' half: `c[0] x^2 + c[1] y^2 + c[2] x^4 + c[3] x^2 y^2 + c[4] y^4`,
/// from `xx = x^2` and `yy = y^2` (the same expression as `ym_lens`'s, operation by operation).
fn bend_poly(c: &[f64; 5], xx: f64, yy: f64) -> f64 {
    xx * (c[0] + c[2] * xx + c[3] * yy) + yy * (c[1] + c[4] * yy)
}

/// `(dG/dx) / x`: `2 (c0 + 2 c2 x^2 + c3 y^2)`.
fn bend_poly_dx_over_x(c: &[f64; 5], xx: f64, yy: f64) -> f64 {
    2.0 * (c[0] + 2.0 * c[2] * xx + c[3] * yy)
}

/// `(dG/dy) / y`: `2 (c1 + c3 x^2 + 2 c4 y^2)`.
fn bend_poly_dy_over_y(c: &[f64; 5], xx: f64, yy: f64) -> f64 {
    2.0 * (c[1] + c[3] * xx + 2.0 * c[4] * yy)
}

impl SamplerWarp {
    /// A warp along the canvas's horizontal.
    #[must_use]
    pub fn new(bend_x: [f64; 5], bend_y: [f64; 5], d1: f64, d2: f64, zoom: f64, steps: u8) -> Self {
        Self {
            bend_x,
            bend_y,
            d1,
            d2,
            zoom,
            steps,
            axis_y: false,
        }
    }

    /// The same map for a canvas turned a quarter turn or transposed: the roles of `x` and `y`
    /// swap. (The map is odd in `x` and in `y`, so mirrors and half turns need no change.)
    #[must_use]
    pub fn transposed(mut self) -> Self {
        self.axis_y = !self.axis_y;
        self
    }

    /// True when the map is the identity: the ten bend constants and the distortion are all 0.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.bend_x.iter().all(|&c| c == 0.0)
            && self.bend_y.iter().all(|&c| c == 0.0)
            && self.d1 == 0.0
            && self.d2 == 0.0
    }

    /// The half-diagonal of a canvas: the unit of the map.
    #[must_use]
    pub fn half_diagonal(canvas: (f64, f64)) -> f64 {
        0.5 * (canvas.0 * canvas.0 + canvas.1 * canvas.1).sqrt()
    }

    /// `F(x, y)` in the axis frame (`x` along the axis).
    fn forward(&self, x: f64, y: f64) -> (f64, f64) {
        let r2 = x * x + y * y;
        let g = 1.0 + self.d1 * r2 + self.d2 * r2 * r2;
        let (x1, y1) = (x * g, y * g);
        let (xx, yy) = (x1 * x1, y1 * y1);
        let gx = bend_poly(&self.bend_x, xx, yy);
        let gy = bend_poly(&self.bend_y, xx, yy);
        (x1 * (1.0 + gx), y1 * (1.0 + gy))
    }

    /// `F` and its Jacobian `[[dX/dx, dX/dy], [dY/dx, dY/dy]]`.
    fn forward_jacobian(&self, x: f64, y: f64) -> ((f64, f64), [[f64; 2]; 2]) {
        let r2 = x * x + y * y;
        let g = 1.0 + self.d1 * r2 + self.d2 * r2 * r2;
        // dg/d(r^2).
        let gp = self.d1 + 2.0 * self.d2 * r2;
        let (x1, y1) = (x * g, y * g);
        // Jacobian of (x1, y1) with respect to (x, y).
        let a = g + 2.0 * x * x * gp;
        let b = 2.0 * x * y * gp;
        let d = g + 2.0 * y * y * gp;
        // Second stage: X = x1 (1 + Gx), Y = y1 (1 + Gy), at (x1, y1).
        let (xx, yy) = (x1 * x1, y1 * y1);
        let gx = bend_poly(&self.bend_x, xx, yy);
        let gy = bend_poly(&self.bend_y, xx, yy);
        let fx = x1 * (1.0 + gx);
        let fy = y1 * (1.0 + gy);
        let j00 = 1.0 + gx + xx * bend_poly_dx_over_x(&self.bend_x, xx, yy);
        let j01 = x1 * y1 * bend_poly_dy_over_y(&self.bend_x, xx, yy);
        let j10 = y1 * x1 * bend_poly_dx_over_x(&self.bend_y, xx, yy);
        let j11 = 1.0 + gy + yy * bend_poly_dy_over_y(&self.bend_y, xx, yy);
        let j = [
            [j00 * a + j01 * b, j00 * b + j01 * d],
            [j10 * a + j11 * b, j10 * b + j11 * d],
        ];
        ((fx, fy), j)
    }

    /// `F^-1(tx, ty)` by Newton steps from `(tx, ty)`.
    fn inverse(&self, tx: f64, ty: f64) -> (f64, f64) {
        let (mut x, mut y) = (tx, ty);
        for _ in 0..self.steps {
            let ((fx, fy), j) = self.forward_jacobian(x, y);
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            if det == 0.0 || !det.is_finite() {
                break;
            }
            let (rx, ry) = (fx - tx, fy - ty);
            x -= (j[1][1] * rx - j[0][1] * ry) / det;
            y -= (-j[1][0] * rx + j[0][0] * ry) / det;
        }
        (x, y)
    }

    /// The photo position a canvas position reads: `F^-1(c / z)`, in the pixels of a canvas of size
    /// `canvas` (continuous positions, pixel `i` covering `[i, i + 1)`). The photo has the canvas's
    /// size (the same frame, before straightening).
    #[must_use]
    pub fn canvas_to_photo(&self, canvas: (f64, f64), x: f64, y: f64) -> (f64, f64) {
        if self.is_identity() {
            return (x, y);
        }
        let (cx, cy, h) = (0.5 * canvas.0, 0.5 * canvas.1, Self::half_diagonal(canvas));
        let (nx, ny) = ((x - cx) / h / self.zoom, (y - cy) / h / self.zoom);
        let (px, py) = if self.axis_y {
            let (py, px) = self.inverse(ny, nx);
            (px, py)
        } else {
            self.inverse(nx, ny)
        };
        (cx + px * h, cy + py * h)
    }

    /// The canvas position of a photo position: the forward map `z F(p)`.
    #[must_use]
    pub fn photo_to_canvas(&self, canvas: (f64, f64), x: f64, y: f64) -> (f64, f64) {
        if self.is_identity() {
            return (x, y);
        }
        let (cx, cy, h) = (0.5 * canvas.0, 0.5 * canvas.1, Self::half_diagonal(canvas));
        let (nx, ny) = ((x - cx) / h, (y - cy) / h);
        let (fx, fy) = if self.axis_y {
            let (fy, fx) = self.forward(ny, nx);
            (fx, fy)
        } else {
            self.forward(nx, ny)
        };
        (cx + fx * self.zoom * h, cy + fy * self.zoom * h)
    }

    /// The largest local shrink of the map over a canvas: how many photo pixels one pixel of a
    /// step `v` on the canvas spans, at the worst point of the canvas, for each step in `steps`
    /// (canvas pixels, e.g. the columns of an output-to-canvas map), the largest of them.
    ///
    /// The local scale at the canvas position `c` is `|J^-1 v| / z`, `J` the Jacobian of `F` at the
    /// photo position `c` reads. The canvas is sampled on a lattice of `(SHRINK_LATTICE + 1)^2`
    /// points that holds its corners and edges, where the bend stretches most; the rule is a pure
    /// function of the warp, the canvas and the steps, so the CPU and the device (which ask the same
    /// grid) choose the same kernel. The identity has a shrink of `|v|`.
    #[must_use]
    pub fn max_shrink(&self, canvas: (f64, f64), steps: &[(f64, f64)]) -> f64 {
        if self.is_identity() {
            return steps.iter().map(|&(x, y)| x.hypot(y)).fold(0.0, f64::max);
        }
        let mut worst: f64 = 0.0;
        let (cx, cy, h) = (0.5 * canvas.0, 0.5 * canvas.1, Self::half_diagonal(canvas));
        for j in 0..=SHRINK_LATTICE {
            for i in 0..=SHRINK_LATTICE {
                let x = canvas.0 * i as f64 / SHRINK_LATTICE as f64;
                let y = canvas.1 * j as f64 / SHRINK_LATTICE as f64;
                let (nx, ny) = ((x - cx) / h / self.zoom, (y - cy) / h / self.zoom);
                // The axis frame: swap the canvas's axes in, work, swap out (lengths do not change).
                let (ax, ay) = if self.axis_y { (ny, nx) } else { (nx, ny) };
                let (px, py) = self.inverse(ax, ay);
                let (_, jac) = self.forward_jacobian(px, py);
                let det = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
                if det == 0.0 || !det.is_finite() {
                    continue;
                }
                for &(vx, vy) in steps {
                    let (ux, uy) = if self.axis_y { (vy, vx) } else { (vx, vy) };
                    // J^-1 u = adj(J) u / det.
                    let sx = (jac[1][1] * ux - jac[0][1] * uy) / det;
                    let sy = (-jac[1][0] * ux + jac[0][0] * uy) / det;
                    worst = worst.max(sx.hypot(sy) / self.zoom);
                }
            }
        }
        worst
    }
}

impl SamplerWarp {
    /// How many photo pixels the canvas step `v` spans at the canvas position `c`: `|J^-1 v| / z`, or `None`
    /// where the map is singular. The same arithmetic as one lattice point of [`SamplerWarp::max_shrink`].
    fn local_shrink(&self, canvas: (f64, f64), c: (f64, f64), v: (f64, f64)) -> Option<f64> {
        let (cx, cy, h) = (0.5 * canvas.0, 0.5 * canvas.1, Self::half_diagonal(canvas));
        let (nx, ny) = ((c.0 - cx) / h / self.zoom, (c.1 - cy) / h / self.zoom);
        let (ax, ay) = if self.axis_y { (ny, nx) } else { (nx, ny) };
        let (px, py) = self.inverse(ax, ay);
        let (_, jac) = self.forward_jacobian(px, py);
        let det = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
        if det == 0.0 || !det.is_finite() {
            return None;
        }
        let (ux, uy) = if self.axis_y { (v.1, v.0) } else { v };
        let sx = (jac[1][1] * ux - jac[0][1] * uy) / det;
        let sy = (-jac[1][0] * ux + jac[0][0] * uy) / det;
        Some(sx.hypot(sy) / self.zoom)
    }
}

/// Intervals of the lattice [`SamplerWarp::max_shrink`] looks at the canvas on, per axis.
const SHRINK_LATTICE: usize = 8;

/// Samples along each side of a region when [`SamplerGrid::source_bounds`] follows its edge through the
/// warp (`docs/21` section 4, L4).
const BOUNDS_EDGE_SAMPLES: usize = 64;

/// What the bounds of a region add to the caller's margin when a warp bends its edge: the curve between
/// two samples can leave their box by a fraction of a pixel (`docs/21` section 4, L4: "plus the
/// filter's support and 2 px").
const BOUNDS_WARP_EXTRA_PX: f64 = 2.0;

/// The dihedral part of the position chain in the form the device kernel adds a warp's displacement
/// with ([`SamplerGrid::warp_frame`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WarpFrame {
    /// The linear part of the map from canvas pixels to buffer pixels: a buffer displacement is
    /// `linear * canvas displacement`. For a canvas the size of the buffer (sides swapped by the turns) it is a
    /// signed permutation.
    pub linear: [[f64; 2]; 2],
    /// Its inverse.
    pub inverse: [[f64; 2]; 2],
    /// The buffer position of the canvas centre.
    pub centre: (f64, f64),
}

/// Maps output pixels to positions in a pixel buffer: what `ym-core`'s `Grid` holds, as plain data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerGrid {
    /// Output position to canvas pixels (crop and straighten applied). With a
    /// [`perspective`](SamplerGrid::perspective) map: to the plane of the corrected photo, which that map takes
    /// to canvas pixels ([`SamplerGrid::projective_to_canvas`] is the two in one).
    pub to_canvas: Affine2,
    /// The canvas size in pixels (the buffer's, sides swapped by a quarter turn).
    pub canvas: (f64, f64),
    /// The buffer size in pixels.
    pub buffer: (f64, f64),
    /// The camera's EXIF orientation, 1 to 8.
    pub exif_orientation: u16,
    /// The user's clockwise quarter turns.
    pub quarter_turns: u8,
    /// Whether the straighten angle is zero.
    pub unrotated: bool,
    /// The lens's bend between the canvas position and the buffer (L4); `None` for the identity.
    pub warp: Option<SamplerWarp>,
    /// The perspective correction's `H^-1`, from the corrected plane to canvas pixels, applied after
    /// `to_canvas` and before the inside test; `None` for no correction.
    pub perspective: Option<Projective>,
    /// The device's position tables put each source coordinate of an axis-aligned grid into one table entry, rounded to
    /// a multiple of 2^-24 px ([`SNAPPED_POSITION_STEP`]), instead of splitting it between a column's and a row's
    /// entry; see `ym_gpu::kernels::sampler`. A view that must give the same position to the same pixel whatever
    /// window or band it is rendered as (the viewport and the levels) asks for it; exports and the CPU never do.
    pub snapped_positions: bool,
    /// The part of the output that may show the photo, `[x0, y0, x1, y1]` in output coordinates: what a view
    /// of a cropped photo sets to its final image ([`SamplerGrid::with_window`]). An output position beyond
    /// it is outside, whatever the canvas holds there. `None` for no such limit.
    pub window: Option<[f64; 4]>,
}

/// The step the device's snapped position tables round a coordinate to: 2^-24 px, a number of bits an `f32`
/// fraction holds exactly.
pub const SNAPPED_POSITION_STEP: f64 = 1.0 / 16_777_216.0;

impl SamplerGrid {
    /// A grid from its parts (the fields of `ym-core`'s `Grid`).
    #[must_use]
    pub fn new(
        to_canvas: Affine2,
        canvas: (f64, f64),
        buffer: (f64, f64),
        exif_orientation: u16,
        quarter_turns: u8,
        unrotated: bool,
    ) -> Self {
        Self {
            to_canvas,
            canvas,
            buffer,
            exif_orientation,
            quarter_turns,
            unrotated,
            warp: None,
            perspective: None,
            snapped_positions: false,
            window: None,
        }
    }

    /// The same grid with nothing shown beyond the window of the output ([`SamplerGrid::window`]).
    #[must_use]
    pub fn with_window(mut self, window: Option<[f64; 4]>) -> Self {
        self.window = window;
        self
    }

    /// The same grid with the device's position tables snapped ([`SamplerGrid::snapped_positions`]).
    #[must_use]
    pub fn with_snapped_positions(mut self, snapped: bool) -> Self {
        self.snapped_positions = snapped;
        self
    }

    /// The same grid through the lens's bend. The identity warp is no warp (`None`), so a grid
    /// without a bend keeps its bytes and its kernels.
    #[must_use]
    pub fn with_warp(mut self, warp: Option<SamplerWarp>) -> Self {
        self.warp = warp.filter(|w| !w.is_identity());
        self
    }

    /// The same grid under a perspective correction ([`SamplerGrid::perspective`]).
    #[must_use]
    pub fn with_perspective(mut self, perspective: Option<Projective>) -> Self {
        self.perspective = perspective;
        self
    }

    /// The whole map from an output position to the canvas: `H^-1` after `to_canvas`.
    #[must_use]
    pub fn projective_to_canvas(&self) -> Projective {
        let a = Projective::from(self.to_canvas);
        self.perspective.map_or(a, |h| a.then(&h))
    }

    /// The whole map, without the lens's bend, the clamp or the snap, from an output position to the buffer:
    /// [`SamplerGrid::projective_to_canvas`] and then the dihedral part of the chain.
    #[must_use]
    pub fn projective_to_buffer(&self) -> Projective {
        let c = self.canvas_to_buffer(0.0, 0.0);
        let ex = self.canvas_to_buffer(1.0, 0.0);
        let ey = self.canvas_to_buffer(0.0, 1.0);
        let near_int = |v: f64| {
            let r = v.round();
            if (v - r).abs() < 1e-9 { r } else { v }
        };
        let turn = Projective::from([
            [near_int(ex.0 - c.0), near_int(ey.0 - c.0), c.0],
            [near_int(ex.1 - c.1), near_int(ey.1 - c.1), c.1],
        ]);
        self.projective_to_canvas().then(&turn)
    }

    /// The side of this corrected grid's blocks: [`PERSPECTIVE_BLOCK_PX`], halved (to 4 at the least) while it
    /// spans more than 48 buffer pixels at the largest shrink of the grid. A power of two, and a function of the
    /// grid alone, never of a window (D5). 32 for a view at 100 % and above and for an export.
    #[must_use]
    pub fn perspective_block_px(&self) -> usize {
        let shrink = self.perspective_shrink();
        let mut side = PERSPECTIVE_BLOCK_PX;
        while side > PERSPECTIVE_BLOCK_MIN_PX && shrink * side as f64 > PERSPECTIVE_BLOCK_SPAN_PX {
            side /= 2;
        }
        side
    }

    /// The maps of this corrected grid's blocks of `side` output pixels
    /// ([`SamplerGrid::perspective_block_px`]), with what all blocks share worked out once. `None` without a
    /// correction.
    #[must_use]
    pub fn perspective_blocks(&self, side: usize) -> Option<PerspectiveBlocks<'_>> {
        let h = self.perspective.as_ref()?;
        let (cw, ch) = self.canvas;
        let off_photo = h.inverse().and_then(|forward| {
            let t = INSIDE_TOL;
            let outline: Vec<(f64, f64)> = [(-t, -t), (cw + t, -t), (cw + t, ch + t), (-t, ch + t)]
                .into_iter()
                .filter_map(|(x, y)| forward.apply(x, y))
                .collect();
            let bounds = outline
                .iter()
                .fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, &(x, y)| {
                    [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)]
                });
            (outline.len() == 4).then_some(OffPhoto {
                outline,
                bounds,
                to_output: invert(&self.to_canvas)?,
            })
        });
        Some(PerspectiveBlocks {
            grid: self,
            side: side as f64,
            to_buffer: self.projective_to_buffer(),
            off_photo,
        })
    }

    /// The canvas position of an output position, on or off the canvas; `None` behind the camera.
    #[inline]
    #[must_use]
    pub fn canvas_of(&self, ox: f64, oy: f64) -> Option<(f64, f64)> {
        let (px, py) = apply(&self.to_canvas, ox, oy);
        match &self.perspective {
            Some(h) => h.apply(px, py),
            None => Some((px, py)),
        }
    }

    /// The inverse of [`SamplerGrid::canvas_of`]: the output position of a canvas position, or `None` for a
    /// map that cannot be inverted or a position with no image.
    #[must_use]
    pub fn output_of_canvas(&self, px: f64, py: f64) -> Option<(f64, f64)> {
        let (px, py) = match &self.perspective {
            Some(h) => h.inverse()?.apply(px, py)?,
            None => (px, py),
        };
        let inv = invert(&self.to_canvas)?;
        Some(apply(&inv, px, py))
    }

    /// Whether the straighten angle counts as zero (`angle_deg` in degrees).
    #[must_use]
    pub fn is_unrotated_angle(angle_deg: f64) -> bool {
        angle_deg.abs() < ANGLE_EPS_DEG
    }

    /// The buffer position (continuous, pixel `i` centred at `i + 0.5`) that output pixel `(x, y)`
    /// samples, or `None` when it falls outside the photo.
    #[inline]
    #[must_use]
    pub fn source(&self, x: usize, y: usize) -> Option<(f64, f64)> {
        self.source_at(x as f64 + 0.5, y as f64 + 0.5)
    }

    /// The canvas position of an output position (crop and straighten applied), or `None` when it
    /// falls outside the canvas or the [window](SamplerGrid::window) by more than a tolerance of 1e-6 px:
    /// the inside test. It is made
    /// before the warp, on the position the output has on the canvas, so the lens's bend never
    /// changes which pixels are inside.
    #[inline]
    #[must_use]
    pub fn canvas_position(&self, ox: f64, oy: f64) -> Option<(f64, f64)> {
        if let Some([x0, y0, x1, y1]) = self.window
            && (ox < x0 - INSIDE_TOL
                || oy < y0 - INSIDE_TOL
                || ox > x1 + INSIDE_TOL
                || oy > y1 + INSIDE_TOL)
        {
            return None;
        }
        let (px, py) = self.canvas_of(ox, oy)?;
        if px < -INSIDE_TOL
            || py < -INSIDE_TOL
            || px > self.canvas.0 + INSIDE_TOL
            || py > self.canvas.1 + INSIDE_TOL
        {
            return None;
        }
        Some((px, py))
    }

    /// As [`SamplerGrid::source`] for a continuous output position.
    #[inline]
    #[must_use]
    pub fn source_at(&self, ox: f64, oy: f64) -> Option<(f64, f64)> {
        let (px, py) = self.canvas_position(ox, oy)?;
        // The lens's bend: the photo position this canvas position reads.
        let (px, py) = match &self.warp {
            Some(w) => w.canvas_to_photo(self.canvas, px, py),
            None => (px, py),
        };
        let (u, v) = (px / self.canvas.0, py / self.canvas.1);
        let o = canvas_to_oriented(self.quarter_turns, [u, v]);
        let s = oriented_to_sensor(self.exif_orientation, o);
        Some((
            snap(s[0].clamp(0.0, 1.0) * self.buffer.0),
            snap(s[1].clamp(0.0, 1.0) * self.buffer.1),
        ))
    }

    /// The position in the photo frame of a continuous output position, or `None` outside the canvas
    /// (the inside test of [`SamplerGrid::source_at`]): the oriented fractions `(x, y)` of the photo, held
    /// to [0, 1] as the buffer position is. The camera's orientation does not enter: the photo frame is
    /// the oriented photo.
    #[inline]
    #[must_use]
    pub fn photo_at(&self, ox: f64, oy: f64) -> Option<[f64; 2]> {
        let (px, py) = self.canvas_position(ox, oy)?;
        let (px, py) = match &self.warp {
            Some(w) => w.canvas_to_photo(self.canvas, px, py),
            None => (px, py),
        };
        let o = canvas_to_oriented(self.quarter_turns, [px / self.canvas.0, py / self.canvas.1]);
        Some([o[0].clamp(0.0, 1.0), o[1].clamp(0.0, 1.0)])
    }

    /// The position in the photo frame of output pixel `(x, y)`: that of its centre, or for a pixel the box
    /// kernel averages (`taps` sub-samples a side, [`Kernel::taps`]) the mean of the positions of the
    /// sub-samples inside the photo. A pixel with no sub-sample inside is outside the photo and has no
    /// pixel to colour: it gets the clamped position of its centre as if the canvas went on.
    #[must_use]
    pub fn photo_position(&self, x: usize, y: usize, taps: usize) -> [f64; 2] {
        let (x, y) = (x as f64, y as f64);
        if taps > 1 {
            let n = taps as f64;
            let mut sum = [0.0, 0.0];
            let mut count = 0u32;
            for j in 0..taps {
                for i in 0..taps {
                    let at = self.photo_at(x + (i as f64 + 0.5) / n, y + (j as f64 + 0.5) / n);
                    if let Some(p) = at {
                        sum[0] += p[0];
                        sum[1] += p[1];
                        count += 1;
                    }
                }
            }
            if count > 0 {
                let c = f64::from(count);
                return [sum[0] / c, sum[1] / c];
            }
        }
        self.photo_at(x + 0.5, y + 0.5).unwrap_or([0.0, 0.0])
    }

    /// The camera's orientation undone on fractions: `oriented = m * sensor + t` (row-major `m`, a signed
    /// permutation, so every entry is 0 or +-1 and exact). The device kernel turns the buffer position it
    /// samples into the photo-frame position with it.
    #[must_use]
    pub fn sensor_to_oriented_map(&self) -> ([[f64; 2]; 2], [f64; 2]) {
        let e = self.exif_orientation;
        let s0 = oriented_to_sensor(e, [0.0, 0.0]);
        let sx = oriented_to_sensor(e, [1.0, 0.0]);
        let sy = oriented_to_sensor(e, [0.0, 1.0]);
        // sensor = a * oriented + s0, a signed permutation: its inverse is its transpose.
        let m = [
            [sx[0] - s0[0], sx[1] - s0[1]],
            [sy[0] - s0[0], sy[1] - s0[1]],
        ];
        let t = [
            -(m[0][0] * s0[0] + m[0][1] * s0[1]),
            -(m[1][0] * s0[0] + m[1][1] * s0[1]),
        ];
        (m, t)
    }

    /// The render's [`PhotoFrame`], with a correction's local scale ([`PhotoFrame::u_px_at`]): the oriented photo's aspect (the canvas, its sides swapped by the user's
    /// quarter turns) and one output pixel in units of its long edge (a step of the output along either axis
    /// is `step_lengths` buffer pixels, the canvas having the buffer's pixel size). The lens's zoom is not
    /// part of the render's scale here: it moves the pixel by a few percent at most.
    #[must_use]
    pub fn photo_frame(&self) -> PhotoFrame {
        let (cw, ch) = self.canvas;
        let (w, h) = if self.quarter_turns % 2 == 1 {
            (ch, cw)
        } else {
            (cw, ch)
        };
        let (sx, sy) = self.step_lengths();
        let mut frame = PhotoFrame::new(w, h, 0.5 * (sx + sy));
        frame.scale = self.local_scale();
        frame
    }

    /// The map from the photo to the corrected plane and the plane's length of an output pixel.
    fn local_scale(&self) -> Option<LocalScale> {
        let forward = self.perspective?.inverse()?;
        // Photo fractions to canvas pixels: the quarter turns undone, affine.
        let canvas = |p: [f64; 2]| {
            let c = canvas_to_oriented((4 - self.quarter_turns % 4) % 4, p);
            [c[0] * self.canvas.0, c[1] * self.canvas.1]
        };
        let (o, x, y) = (canvas([0.0, 0.0]), canvas([1.0, 0.0]), canvas([0.0, 1.0]));
        let turn = Projective::from([
            [x[0] - o[0], y[0] - o[0], o[0]],
            [x[1] - o[1], y[1] - o[1], o[1]],
        ]);
        let m = &self.to_canvas;
        let plane_per_pixel = (m[0][0] * m[1][1] - m[0][1] * m[1][0]).abs().sqrt();
        Some(LocalScale {
            to_plane: turn.then(&forward).m,
            plane_per_pixel,
        })
    }

    /// How far one step along the output's x axis and one along its y axis move in the buffer, in
    /// buffer pixels. The canvas has the buffer's pixel size (it only swaps the sides), so these are
    /// the lengths of the columns of the output-to-canvas map, the same everywhere.
    #[must_use]
    pub fn step_lengths(&self) -> (f64, f64) {
        let m = &self.to_canvas;
        (m[0][0].hypot(m[1][0]), m[0][1].hypot(m[1][1]))
    }

    /// Whether the grid is an exact pixel copy: no rotation, one buffer pixel per output pixel and
    /// the output's pixel centres on the buffer's (it may still turn or mirror the image).
    #[must_use]
    pub fn is_pixel_copy(&self) -> bool {
        if !self.unrotated || self.warp.is_some() || self.perspective.is_some() {
            return false;
        }
        let (sx, sy) = self.step_lengths();
        let one = |v: f64| (v - 1.0).abs() < 1e-9;
        let (px, py) = apply(&self.to_canvas, 0.5, 0.5);
        let aligned = |v: f64| (v - 0.5 - (v - 0.5).round()).abs() < 1e-9;
        one(sx) && one(sy) && aligned(px) && aligned(py)
    }

    /// The kernel the grid asks for: a copy for an exact grid, Catmull-Rom up to a shrink of 1.25,
    /// the box filter beyond.
    ///
    /// A grid with a warp is never a copy. Its shrink is the largest over the canvas of the local
    /// scale of the output's two steps through the warp ([`SamplerWarp::max_shrink`]): one number for
    /// the grid, the same for a tile and the whole frame, for the CPU and the device. At full
    /// resolution the attachment's bend is far below 1.25, so exports and 100 % views stay on
    /// Catmull-Rom.
    ///
    /// A perspective correction does not enter: a corrected grid takes the kernel of the same grid
    /// without it (never a copy), and widens that filter where it shrinks the photo
    /// ([`SamplerGrid::widening`], `docs/40` section 2.6).
    #[must_use]
    pub fn kernel(&self) -> Kernel {
        if self.is_pixel_copy() {
            return Kernel::Copy;
        }
        // The zoom alone, a correction or not: what the correction shrinks, the filter is widened for
        // ([`SamplerGrid::widening`]).
        let ratio = match &self.warp {
            Some(w) => {
                let m = &self.to_canvas;
                w.max_shrink(self.canvas, &[(m[0][0], m[1][0]), (m[0][1], m[1][1])])
            }
            None => {
                let (sx, sy) = self.step_lengths();
                sx.max(sy)
            }
        };
        if ratio <= 1.25 {
            Kernel::Bicubic
        } else {
            Kernel::Box((ratio - 0.25).ceil().clamp(2.0, 4.0) as usize)
        }
    }

    /// The zoom the widening is relative to: the longer of the output's two steps, in buffer pixels.
    #[must_use]
    pub fn filter_zoom(&self) -> f64 {
        let (sx, sy) = self.step_lengths();
        sx.max(sy)
    }

    /// How much wider than without a correction the filter is at output position `(ox, oy)`, for each buffer
    /// axis: the length of that row of the Jacobian of the map from output to buffer positions (without the
    /// lens's bend) over the zoom, from 1 to [`WIDEN_MAX`] (`docs/40` section 2.6). `[1, 1]` without a
    /// correction.
    #[must_use]
    pub fn widening(&self, ox: f64, oy: f64) -> [f64; 2] {
        match &self.perspective {
            Some(_) => widening_of(&self.projective_to_buffer(), self.filter_zoom(), ox, oy),
            None => [1.0; 2],
        }
    }

    /// The buffer pixels the filter of a corrected grid reads beyond what it reads without the correction,
    /// anywhere in the output rectangle `a..b`: 0 without a correction.
    fn widened_reach(&self, a: (f64, f64), b: (f64, f64)) -> f64 {
        if self.perspective.is_none() {
            return 0.0;
        }
        let r = self.widening_bound(a, b);
        let r = r[0].max(r[1]);
        // Catmull-Rom reaches 2 pixels, the box's tent 1.
        let support = match self.kernel() {
            Kernel::Box(_) => 1.0,
            _ => 2.0,
        };
        (support * r).ceil() - support
    }

    /// An upper bound of [`SamplerGrid::widening`] over the pixels of the output rectangle `a..b` that have
    /// some of the photo. The Jacobian of `p = (a . u) / w(u)` is `L(u) / w^2` with `L` linear in `u`, and `w`
    /// is linear too, so over the convex part of the rectangle near the photo `|L|` is largest and `w` smallest
    /// at a corner.
    #[must_use]
    pub fn widening_bound(&self, a: (f64, f64), b: (f64, f64)) -> [f64; 2] {
        let none = [1.0; 2];
        let Some(h) = &self.perspective else {
            return none;
        };
        let (Some(forward), Some(to_output)) = (h.inverse(), invert(&self.to_canvas)) else {
            return [WIDEN_MAX; 2];
        };
        // The photo's outline grown by two output pixels: a pixel's centre may lie just off the photo.
        let t = 2.0 * self.filter_zoom();
        let (cw, ch) = self.canvas;
        let outline: Vec<(f64, f64)> = [(-t, -t), (cw + t, -t), (cw + t, ch + t), (-t, ch + t)]
            .into_iter()
            .filter_map(|(x, y)| forward.apply(x, y))
            .collect();
        if outline.len() < 4 {
            return [WIDEN_MAX; 2];
        }
        let rect = [(a.0, a.1), (b.0, a.1), (b.0, b.1), (a.0, b.1)]
            .map(|(x, y)| apply(&self.to_canvas, x, y));
        let corners: Vec<(f64, f64)> = clip_polygon(rect.to_vec(), &outline)
            .into_iter()
            .map(|(x, y)| apply(&to_output, x, y))
            .collect();
        if corners.is_empty() {
            return none;
        }
        let p = self.projective_to_buffer();
        let mut smallest_w = f64::INFINITY;
        let mut largest = [0.0f64; 2];
        for (x, y) in corners {
            let [px, py, w] = p.homogeneous(x, y);
            if w.is_nan() || w <= 0.0 {
                return [WIDEN_MAX; 2];
            }
            smallest_w = smallest_w.min(w);
            for (r, num) in [px, py].into_iter().enumerate() {
                let m = p.m;
                let lx = m[r][0] * w - num * m[2][0];
                let ly = m[r][1] * w - num * m[2][1];
                largest[r] = largest[r].max(lx.hypot(ly));
            }
        }
        let z = self.filter_zoom();
        largest.map(|l| (l / (smallest_w * smallest_w) / z).clamp(1.0, WIDEN_MAX))
    }

    /// The largest local shrink of a grid under a perspective correction: how many photo pixels one output
    /// pixel spans along either output axis, over a lattice of the canvas that holds its corners and edges
    /// (a pure function of the grid's maps, so every tile of a picture chooses the same kernel).
    fn perspective_shrink(&self) -> f64 {
        let Some(h) = &self.perspective else {
            return 1.0;
        };
        let Some(forward) = h.inverse() else {
            return 1.0;
        };
        let m = &self.to_canvas;
        let mut worst: f64 = 0.0;
        for j in 0..=SHRINK_LATTICE {
            for i in 0..=SHRINK_LATTICE {
                let c = (
                    self.canvas.0 * i as f64 / SHRINK_LATTICE as f64,
                    self.canvas.1 * j as f64 / SHRINK_LATTICE as f64,
                );
                let Some(p) = forward.apply(c.0, c.1) else {
                    continue;
                };
                for v in [(m[0][0], m[1][0]), (m[0][1], m[1][1])] {
                    let Some(u) = h.step(p, v) else {
                        continue;
                    };
                    let shrink = match &self.warp {
                        Some(w) => w.local_shrink(self.canvas, c, u),
                        None => Some(u.0.hypot(u.1)),
                    };
                    worst = worst.max(shrink.unwrap_or(0.0));
                }
            }
        }
        worst
    }

    /// The position chain without the inside test, the warp, the clamp or the snap: output position
    /// to buffer position, exactly the arithmetic of [`SamplerGrid::source_at`] otherwise.
    fn raw_at(&self, ox: f64, oy: f64) -> (f64, f64) {
        let (px, py) = apply(&self.to_canvas, ox, oy);
        self.canvas_to_buffer(px, py)
    }

    /// The dihedral part of the chain: a canvas position (pixels) to the buffer position, with no
    /// warp, clamp or snap.
    fn canvas_to_buffer(&self, px: f64, py: f64) -> (f64, f64) {
        let (u, v) = (px / self.canvas.0, py / self.canvas.1);
        let o = canvas_to_oriented(self.quarter_turns, [u, v]);
        let s = oriented_to_sensor(self.exif_orientation, o);
        (s[0] * self.buffer.0, s[1] * self.buffer.1)
    }

    /// The dihedral part of the chain as the device kernel adds a warp's displacement with: a
    /// displacement on the canvas, in canvas pixels, moves the buffer position by `linear` times it.
    /// The entries come from evaluations in `f64` and are snapped to integers within 1e-9 (a canvas
    /// the buffer's size is a signed permutation, so they are 0 and +-1 exactly).
    #[must_use]
    pub fn warp_frame(&self) -> WarpFrame {
        let (cx, cy) = (0.5 * self.canvas.0, 0.5 * self.canvas.1);
        let c = self.canvas_to_buffer(cx, cy);
        let ex = self.canvas_to_buffer(cx + 1.0, cy);
        let ey = self.canvas_to_buffer(cx, cy + 1.0);
        let near_int = |v: f64| {
            let r = v.round();
            if (v - r).abs() < 1e-9 { r } else { v }
        };
        let linear = [
            [near_int(ex.0 - c.0), near_int(ey.0 - c.0)],
            [near_int(ex.1 - c.1), near_int(ey.1 - c.1)],
        ];
        let det = linear[0][0] * linear[1][1] - linear[0][1] * linear[1][0];
        let inv = |v: f64| near_int(v / det);
        let inverse = [
            [inv(linear[1][1]), inv(-linear[0][1])],
            [inv(-linear[1][0]), inv(linear[0][0])],
        ];
        WarpFrame {
            linear,
            inverse,
            centre: (snap(c.0), snap(c.1)),
        }
    }

    /// The smallest rectangle of the buffer (integer pixels, `x0 <= x < x1`) that holds every
    /// position the output rectangle `[ox, ox + ow) x [oy, oy + oh)` samples, widened by `margin`
    /// pixels and clipped to the buffer. `None` when the whole rectangle lies outside the photo. Under a
    /// perspective correction the margin grows by what the widened filter reads there
    /// ([`SamplerGrid::widening`]), so a margin that holds the filter without a correction holds it with one.
    ///
    /// Without a warp the map is affine and the four corners say it all. With one the rectangle's
    /// image is bent, so the part of its edge that lies on the canvas and the part of the canvas's
    /// edge that lies in the rectangle (the boundary of what the rectangle samples, each clipped
    /// exactly) are followed through the warp at 65 points a side, the result clamped to the buffer
    /// as the sampler does, and the box is widened by 2 px more (the curve between two samples).
    /// The map is a diffeomorphism of the canvas, so the box of the boundary is the box of the
    /// region.
    #[must_use]
    pub fn source_bounds(
        &self,
        ox: usize,
        oy: usize,
        ow: usize,
        oh: usize,
        margin: usize,
    ) -> Option<(usize, usize, usize, usize)> {
        let (rx0, ry0) = (ox as f64, oy as f64);
        let (rx1, ry1) = ((ox + ow) as f64, (oy + oh) as f64);
        let mut lo = (f64::INFINITY, f64::INFINITY);
        let mut hi = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut any = false;
        let mut extra = 0.0;
        match &self.warp {
            _ if self.perspective.is_some() => {
                if self.warp.is_some() {
                    extra = BOUNDS_WARP_EXTRA_PX;
                }
                self.corrected_bounds((rx0, ry0), (rx1, ry1), &mut |bx, by| {
                    lo = (lo.0.min(bx), lo.1.min(by));
                    hi = (hi.0.max(bx), hi.1.max(by));
                    any = true;
                });
            }
            None => {
                for (cx, cy) in [(rx0, ry0), (rx1, ry0), (rx0, ry1), (rx1, ry1)] {
                    // The unclamped canvas position: the corners of a rotated rectangle may lie
                    // outside the canvas while the rectangle still overlaps it.
                    let (bx, by) = self.raw_at(cx, cy);
                    lo = (lo.0.min(bx), lo.1.min(by));
                    hi = (hi.0.max(bx), hi.1.max(by));
                    any = true;
                }
            }
            Some(w) => {
                extra = BOUNDS_WARP_EXTRA_PX;
                let (cw, ch) = self.canvas;
                let mut take = |px: f64, py: f64| {
                    let (px, py) = (px.clamp(0.0, cw), py.clamp(0.0, ch));
                    let (qx, qy) = w.canvas_to_photo(self.canvas, px, py);
                    let (bx, by) = self.canvas_to_buffer(qx, qy);
                    let (bx, by) = (bx.clamp(0.0, self.buffer.0), by.clamp(0.0, self.buffer.1));
                    lo = (lo.0.min(bx), lo.1.min(by));
                    hi = (hi.0.max(bx), hi.1.max(by));
                    any = true;
                };
                let n = BOUNDS_EDGE_SAMPLES;
                // (a) The rectangle's edges, where they are on the canvas.
                let corners = [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)];
                for k in 0..4 {
                    let (a, b) = (
                        apply(&self.to_canvas, corners[k].0, corners[k].1),
                        apply(
                            &self.to_canvas,
                            corners[(k + 1) % 4].0,
                            corners[(k + 1) % 4].1,
                        ),
                    );
                    let tol = INSIDE_TOL;
                    if let Some((t0, t1)) = clip_segment(a, b, (-tol, -tol), (cw + tol, ch + tol)) {
                        for i in 0..=n {
                            let t = t0 + (t1 - t0) * i as f64 / n as f64;
                            take(a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1));
                        }
                    }
                }
                // (b) The canvas's edges, where they are in the rectangle.
                if let Some(inv) = invert(&self.to_canvas) {
                    let cc = [(0.0, 0.0), (cw, 0.0), (cw, ch), (0.0, ch)];
                    for k in 0..4 {
                        let (a, b) = (cc[k], cc[(k + 1) % 4]);
                        let (pa, pb) = (apply(&inv, a.0, a.1), apply(&inv, b.0, b.1));
                        if let Some((t0, t1)) = clip_segment(pa, pb, (rx0, ry0), (rx1, ry1)) {
                            for i in 0..=n {
                                let t = t0 + (t1 - t0) * i as f64 / n as f64;
                                take(a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1));
                            }
                        }
                    }
                }
            }
        }
        if !any {
            return None;
        }
        let m = margin as f64 + extra + self.widened_reach((rx0, ry0), (rx1, ry1));
        let x0 = (lo.0 - m).floor().max(0.0);
        let y0 = (lo.1 - m).floor().max(0.0);
        let x1 = (hi.0 + m).ceil().min(self.buffer.0);
        let y1 = (hi.1 + m).ceil().min(self.buffer.1);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        Some((x0 as usize, y0 as usize, x1 as usize, y1 as usize))
    }

    /// The buffer positions that bound what the output rectangle `a..b` samples under a perspective
    /// correction. The rectangle is cut to the corrected photo's outline in the corrected plane (both are
    /// convex, and a projective map keeps lines straight, so without a bend the corners of the cut polygon
    /// say it all); with a bend its edges are followed at 65 points each.
    fn corrected_bounds(&self, a: (f64, f64), b: (f64, f64), take: &mut impl FnMut(f64, f64)) {
        let Some(h) = &self.perspective else {
            return;
        };
        let Some(forward) = h.inverse() else {
            return;
        };
        let (cw, ch) = self.canvas;
        let t = INSIDE_TOL;
        let outline: Vec<(f64, f64)> = [(-t, -t), (cw + t, -t), (cw + t, ch + t), (-t, ch + t)]
            .into_iter()
            .filter_map(|(x, y)| forward.apply(x, y))
            .collect();
        if outline.len() < 4 {
            return;
        }
        let rect = [(a.0, a.1), (b.0, a.1), (b.0, b.1), (a.0, b.1)]
            .map(|(x, y)| apply(&self.to_canvas, x, y));
        let poly = clip_polygon(rect.to_vec(), &outline);
        let samples = if self.warp.is_some() {
            BOUNDS_EDGE_SAMPLES
        } else {
            1
        };
        for k in 0..poly.len() {
            let (p, q) = (poly[k], poly[(k + 1) % poly.len()]);
            for i in 0..samples {
                let s = i as f64 / samples as f64;
                let Some((x, y)) = h.apply(p.0 + s * (q.0 - p.0), p.1 + s * (q.1 - p.1)) else {
                    continue;
                };
                let (x, y) = (x.clamp(0.0, cw), y.clamp(0.0, ch));
                let (x, y) = match &self.warp {
                    Some(w) => w.canvas_to_photo(self.canvas, x, y),
                    None => (x, y),
                };
                let (bx, by) = self.canvas_to_buffer(x, y);
                take(bx.clamp(0.0, self.buffer.0), by.clamp(0.0, self.buffer.1));
            }
        }
    }

    /// The whole chain, without the warp (and without a perspective correction, which is not affine: a grid
    /// that has one must not be read through this map), as one affine map from the output position to the buffer
    /// position (before the clamp to the buffer): `buffer = a x + b y + c, d x + e y + f`. A warp
    /// adds a displacement to this position ([`SamplerGrid::warp_frame`]). The dihedral part is a signed
    /// permutation, so the composition is affine; the coefficients come from three evaluations in
    /// `f64`, and the ones that must be exact on an exact grid are snapped (entries within 1e-9 of an
    /// integer, offsets within 1e-9 of a half integer).
    #[must_use]
    pub fn affine_to_buffer(&self) -> Affine2 {
        let (x0, y0) = self.raw_at(0.0, 0.0);
        let (x1, y1) = self.raw_at(1.0, 0.0);
        let (x2, y2) = self.raw_at(0.0, 1.0);
        let near_int = |v: f64| {
            let r = v.round();
            if (v - r).abs() < 1e-9 { r } else { v }
        };
        [
            [near_int(x1 - x0), near_int(x2 - x0), snap(x0)],
            [near_int(y1 - y0), near_int(y2 - y0), snap(y0)],
        ]
    }

    /// For every output row `y` of the window `[off.0, off.0 + w) x [off.1, off.1 + h)`, and for every
    /// sub-sample `(j, i)` of an `n x n` box (`n` = 1 for the point kernels, whose single sub-sample
    /// is the pixel centre), the inclusive interval of window columns `x` for which
    /// [`SamplerGrid::source_at`] accepts the sub-sample position
    /// `(off.0 + x + (i + 0.5) / n, off.1 + y + (j + 0.5) / n)`. An empty interval is `(1, 0)`.
    /// Row-major: entry `(y * n + j) * n + i`. The intervals are the CPU predicate's own, found
    /// algebraically and then corrected against [`SamplerGrid::source_at`], so a kernel that tests
    /// `lo <= x <= hi` classifies exactly as the CPU does.
    #[must_use]
    pub fn inside_rows(&self, off: (usize, usize), w: usize, h: usize, n: usize) -> Vec<[i32; 2]> {
        let n = n.max(1);
        let mut out = vec![[1, 0]; h * n * n];
        // Serial on purpose: a row is a handful of divisions (microseconds for a whole tile), and the
        // device thread that calls this must not wait for the rayon pool, whose workers may be
        // waiting for the device.
        for (y, cells) in out.chunks_mut(n * n).enumerate() {
            for j in 0..n {
                let oy = (off.1 + y) as f64 + (j as f64 + 0.5) / n as f64;
                for i in 0..n {
                    let fx = (i as f64 + 0.5) / n as f64;
                    cells[j * n + i] = self.row_interval(off.0, w, oy, fx);
                }
            }
        }
        out
    }

    /// The columns of a window starting at output column `off_x` whose sub-sample at offset `fx` is
    /// inside, on the row at output position `oy`.
    fn row_interval(&self, off_x: usize, w: usize, oy: f64, fx: f64) -> [i32; 2] {
        let ox = |x: i64| off_x as f64 + x as f64 + fx;
        let inside = |x: i64| self.canvas_position(ox(x), oy).is_some();
        let last = w as i64 - 1;
        let x0 = off_x as f64 + fx;
        let Some((mut lo, mut hi)) = self.row_limits(x0, oy) else {
            return [1, 0];
        };
        if let Some([left, top, right, bottom]) = self.window {
            if oy < top - INSIDE_TOL || oy > bottom + INSIDE_TOL {
                return [1, 0];
            }
            lo = lo.max(left - INSIDE_TOL - x0);
            hi = hi.min(right + INSIDE_TOL - x0);
            if lo > hi {
                return [1, 0];
            }
        }
        let clampi = |v: f64| v.clamp(-1.0e9, 1.0e9);
        let mut xl = clampi(lo.ceil()) as i64;
        let mut xh = clampi(hi.floor()) as i64;
        xl = xl.clamp(-1, last + 1);
        xh = xh.clamp(-1, last + 1);
        // Correct against the predicate itself: it is the truth.
        while xl > 0 && inside(xl - 1) {
            xl -= 1;
        }
        while xl <= last && !inside(xl) && xl <= xh + 1 {
            xl += 1;
        }
        while xh < last && inside(xh + 1) {
            xh += 1;
        }
        while xh >= 0 && !inside(xh) && xh >= xl - 1 {
            xh -= 1;
        }
        let (xl, xh) = (xl.max(0), xh.min(last));
        if xl > xh || !inside(xl) {
            [1, 0]
        } else {
            [xl as i32, xh as i32]
        }
    }

    /// The box `(x0, y0, x1, y1)` (exclusive ends) of every output pixel this grid counts as photo,
    /// wherever in the output plane it is: also left of, above or beyond the view the grid was made
    /// for. `None` when it counts none, when the map cannot be inverted, or when a corner of the canvas
    /// has no place in the output plane. It is
    /// [`SamplerGrid::inside_bounds`] itself, asked about a range moved to hold the whole canvas, so
    /// a pixel counts exactly when the sampler would count it.
    #[must_use]
    pub fn photo_box(&self) -> Option<(i64, i64, i64, i64)> {
        let [[a, b, c], [d, e, f]] = self.to_canvas;
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for (px, py) in [
            (0.0, 0.0),
            (self.canvas.0, 0.0),
            (0.0, self.canvas.1),
            (self.canvas.0, self.canvas.1),
        ] {
            // Back through the correction too: the map from the output is not affine under one. Its
            // limits keep every corner of the canvas in front of the camera (`docs/40-perspective.md`
            // section 2.5), so the photo's place in the output plane is the hull of the four.
            let (x, y) = self.output_of_canvas(px, py)?;
            for (k, v) in [x, y].into_iter().enumerate() {
                lo[k] = lo[k].min(v);
                hi[k] = hi[k].max(v);
            }
        }
        if let Some([x0, y0, x1, y1]) = self.window {
            lo = [lo[0].max(x0), lo[1].max(y0)];
            hi = [hi[0].min(x1), hi[1].min(y1)];
        }
        if !(lo[0] <= hi[0] && lo[1] <= hi[1]) {
            return None;
        }
        // The range asked: a pixel more on each side than the corners span.
        let (ox, oy) = (lo[0].floor() as i64 - 1, lo[1].floor() as i64 - 1);
        let w = usize::try_from(hi[0].ceil() as i64 + 1 - ox).ok()?;
        let h = usize::try_from(hi[1].ceil() as i64 + 1 - oy).ok()?;
        // The same map counted from that range's first pixel.
        let mut moved = *self;
        let (tx, ty) = (ox as f64, oy as f64);
        moved.to_canvas[0][2] = a * tx + b * ty + c;
        moved.to_canvas[1][2] = d * tx + e * ty + f;
        moved.window = self
            .window
            .map(|[x0, y0, x1, y1]| [x0 - tx, y0 - ty, x1 - tx, y1 - ty]);
        let (x0, y0, x1, y1) = moved.inside_bounds((0, 0), w, h)?;
        Some((
            ox + x0 as i64,
            oy + y0 as i64,
            ox + x1 as i64,
            oy + y1 as i64,
        ))
    }

    /// The box `(x0, y0, x1, y1)` (exclusive ends) of every output pixel with a sub-sample inside `window`
    /// (`left, top, right, bottom`, as [`SamplerGrid::window`]), whether the photo is there or not: what
    /// [`SamplerGrid::photo_box`] answers for a grid with this window whose photo covers it. `None` for an empty
    /// window.
    #[must_use]
    pub fn window_box(&self, [left, top, right, bottom]: [f64; 4]) -> Option<(i64, i64, i64, i64)> {
        let n = self.kernel().taps() as f64;
        // The first and last sub-sample offsets within a pixel.
        let (first, last) = (0.5 / n, (n - 0.5) / n);
        let from = |lo: f64| (lo - INSIDE_TOL - last).ceil();
        let to = |hi: f64| (hi + INSIDE_TOL - first).floor() + 1.0;
        let (x0, y0, x1, y1) = (from(left), from(top), to(right), to(bottom));
        (x0.is_finite() && y0.is_finite() && x1 > x0 && y1 > y0)
            .then_some((x0 as i64, y0 as i64, x1 as i64, y1 as i64))
    }

    /// The real interval of the column `x` for which the output position `(x0 + x, oy)` is inside, from the
    /// linear constraints on its canvas position (homogeneous under a perspective correction: `W > 0`,
    /// `X >= -tol W` and so on, all linear in `x`); `None` when it is empty.
    fn row_limits(&self, x0: f64, oy: f64) -> Option<(f64, f64)> {
        let mut lo = f64::NEG_INFINITY;
        let mut hi = f64::INFINITY;
        if self.perspective.is_some() {
            let m = self.projective_to_canvas().m;
            let row = |r: usize| (m[r][0], m[r][0] * x0 + m[r][1] * oy + m[r][2]);
            let ((ax, bx), (ay, by), (aw, bw)) = (row(0), row(1), row(2));
            // Each constraint is `a x + b >= 0`.
            for (a, b) in [
                (aw, bw),
                (ax + INSIDE_TOL * aw, bx + INSIDE_TOL * bw),
                (
                    (self.canvas.0 + INSIDE_TOL) * aw - ax,
                    (self.canvas.0 + INSIDE_TOL) * bw - bx,
                ),
                (ay + INSIDE_TOL * aw, by + INSIDE_TOL * bw),
                (
                    (self.canvas.1 + INSIDE_TOL) * aw - ay,
                    (self.canvas.1 + INSIDE_TOL) * bw - by,
                ),
            ] {
                if a > 1e-15 {
                    lo = lo.max(-b / a);
                } else if a < -1e-15 {
                    hi = hi.min(-b / a);
                } else if b < 0.0 {
                    return None;
                }
            }
            return (lo <= hi).then_some((lo, hi));
        }
        let m = &self.to_canvas;
        for (a, b, c, size) in [
            (m[0][0], m[0][1], m[0][2], self.canvas.0),
            (m[1][0], m[1][1], m[1][2], self.canvas.1),
        ] {
            // a (x0 + x) + b oy + c in [-tol, size + tol]
            let base = a * x0 + b * oy + c;
            if a.abs() < 1e-12 {
                if base < -INSIDE_TOL || base > size + INSIDE_TOL {
                    return None;
                }
                continue;
            }
            let (t0, t1) = ((-INSIDE_TOL - base) / a, (size + INSIDE_TOL - base) / a);
            lo = lo.max(t0.min(t1));
            hi = hi.min(t0.max(t1));
        }
        (lo <= hi).then_some((lo, hi))
    }

    /// The bounding box `(x0, y0, x1, y1)` (exclusive ends) of the pixels of the window
    /// `[off.0, off.0 + w) x [off.1, off.1 + h)` that have a position inside the photo
    /// ([`Sampled::outside`] is 0 there), or `None` when there is none. Found row by row from the
    /// exact intervals, without touching a pixel: the rectangle a device frame hands to the output
    /// sharpening ("the stage works on the bounding box of the pixels inside the photo").
    #[must_use]
    pub fn inside_bounds(
        &self,
        off: (usize, usize),
        w: usize,
        h: usize,
    ) -> Option<(usize, usize, usize, usize)> {
        let n = self.kernel().taps();
        let rows = self.inside_rows(off, w, h, n);
        let mut b: Option<(usize, usize, usize, usize)> = None;
        for y in 0..h {
            let cells = &rows[y * n * n..(y + 1) * n * n];
            // A pixel is inside when any of its sub-samples is: the union of the intervals (their
            // hull, since the sub-samples are within one pixel of each other).
            let mut lo = i32::MAX;
            let mut hi = i32::MIN;
            for c in cells.iter().filter(|c| c[0] <= c[1]) {
                lo = lo.min(c[0]);
                hi = hi.max(c[1]);
            }
            if lo > hi {
                continue;
            }
            let (lo, hi) = (lo as usize, hi as usize);
            b = Some(match b {
                None => (lo, y, hi + 1, y + 1),
                Some((x0, y0, x1, _)) => (x0.min(lo), y0, x1.max(hi + 1), y + 1),
            });
        }
        b
    }
}

/// The photo-frame positions of the pixels of a window of a grid, for the CPU colour chain: pixel `(x, y)` of
/// the window is output pixel `(off.0 + x, off.1 + y)` of the grid.
#[derive(Debug, Clone, Copy)]
pub struct GridPositions<'a> {
    grid: &'a SamplerGrid,
    off: (usize, usize),
    taps: usize,
}

impl<'a> GridPositions<'a> {
    /// The positions of the window of `grid` that starts at `off`.
    #[must_use]
    pub fn new(grid: &'a SamplerGrid, off: (usize, usize)) -> Self {
        Self {
            grid,
            off,
            taps: grid.kernel().taps(),
        }
    }
}

impl PhotoMap for GridPositions<'_> {
    fn position(&self, x: usize, y: usize) -> [f64; 2] {
        self.grid
            .photo_position(self.off.0 + x, self.off.1 + y, self.taps)
    }
}

/// The photo-frame positions of the `w x h` pixels at offset `off` of `grid` as two dense planes (x, then
/// y), narrowed to `f32`: the planes the device sampler writes, for a picture the host sampled and uploads.
#[must_use]
pub fn photo_positions(grid: &SamplerGrid, off: (usize, usize), w: usize, h: usize) -> Vec<f32> {
    let map = GridPositions::new(grid, off);
    let mut out = vec![0.0f32; 2 * w * h];
    let (xs, ys) = out.split_at_mut(w * h);
    xs.par_chunks_mut(w.max(1))
        .zip(ys.par_chunks_mut(w.max(1)))
        .enumerate()
        .for_each(|(y, (xr, yr))| {
            for x in 0..w {
                let p = map.position(x, y);
                xr[x] = p[0] as f32;
                yr[x] = p[1] as f32;
            }
        });
    out
}

/// Camera RGB sampled through a grid, with a mask of the pixels that fell outside the photo.
#[derive(Debug, Clone, PartialEq)]
pub struct Sampled {
    /// The sampled pixels (zero outside the photo).
    pub img: RgbImage,
    /// 1 where the pixel is outside the photo; `None` when every pixel is inside.
    pub outside: Option<Vec<u8>>,
}

/// [`SamplerGrid::widening`] from the grid's map to the buffer and its zoom.
fn widening_of(p: &Projective, zoom: f64, ox: f64, oy: f64) -> [f64; 2] {
    let [x, y, w] = p.homogeneous(ox, oy);
    if w.is_nan() || w <= 0.0 {
        return [1.0; 2];
    }
    let m = p.m;
    let (px, py) = (x / w, y / w);
    std::array::from_fn(|r| {
        let at = if r == 0 { px } else { py };
        let jx = (m[r][0] - at * m[2][0]) / w;
        let jy = (m[r][1] - at * m[2][1]) / w;
        (jx.hypot(jy) / zoom).clamp(1.0, WIDEN_MAX)
    })
}

/// Catmull-Rom's kernel at distance `d`, the function [`catmull_rom_weights`] samples at four places.
#[inline]
fn catmull_rom_kernel(d: f32) -> f32 {
    let d = d.abs();
    if d < 1.0 {
        (1.5 * d - 2.5) * d * d + 1.0
    } else if d < 2.0 {
        ((-0.5 * d + 2.5) * d - 4.0) * d + 2.0
    } else {
        0.0
    }
}

/// The most taps an axis of a widened filter takes.
const WIDE_TAPS: usize = 4 * WIDEN_MAX as usize + 1;

/// One axis of a filter widened by `r`: the first pixel and the normalised weights of the pixels whose
/// centres are within `support * r` of position `s`. Catmull-Rom has support 2, the tent 1.
fn wide_axis(s: f64, r: f32, support: f32) -> (isize, [f32; WIDE_TAPS], usize) {
    let u = s - 0.5;
    let floor = u.floor();
    let t = (u - floor) as f32;
    let reach = support * r;
    let first = (t - reach).floor() as isize + 1;
    let last = (t + reach).ceil() as isize - 1;
    let count = ((last - first + 1).max(1) as usize).min(WIDE_TAPS);
    let mut weights = [0.0f32; WIDE_TAPS];
    let mut sum = 0.0f32;
    for (k, w) in weights.iter_mut().enumerate().take(count) {
        let d = ((first + k as isize) as f32 - t) / r;
        *w = if support > 1.5 {
            catmull_rom_kernel(d)
        } else {
            (1.0 - d.abs()).max(0.0)
        };
        sum += *w;
    }
    for w in &mut weights[..count] {
        *w /= sum;
    }
    (floor as isize + first, weights, count)
}

/// The separable filter of `support` widened by `r` at `(sx, sy)` of a plane; edge pixels are replicated.
fn sample_widened(
    plane: &[f32],
    w: usize,
    h: usize,
    (sx, sy): (f64, f64),
    r: [f32; 2],
    support: f32,
) -> f32 {
    let (x0, wx, nx) = wide_axis(sx, r[0], support);
    let (y0, wy, ny) = wide_axis(sy, r[1], support);
    let clamp = |i: isize, n: usize| i.clamp(0, n as isize - 1) as usize;
    let mut acc = 0.0f32;
    for (j, &wyj) in wy.iter().enumerate().take(ny) {
        let row = &plane[clamp(y0 + j as isize, h) * w..][..w];
        let mut sum = 0.0f32;
        for (i, &wxi) in wx.iter().enumerate().take(nx) {
            sum += wxi * row[clamp(x0 + i as isize, w)];
        }
        acc += wyj * sum;
    }
    acc
}

#[inline]
fn bilinear(plane: &[f32], w: usize, h: usize, sx: f64, sy: f64) -> f32 {
    let (ux, uy) = (
        (sx - 0.5).clamp(0.0, w as f64 - 1.0),
        (sy - 0.5).clamp(0.0, h as f64 - 1.0),
    );
    let (x0, y0) = (ux.floor() as usize, uy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = ((ux - x0 as f64) as f32, (uy - y0 as f64) as f32);
    let a = plane[y0 * w + x0] * (1.0 - fx) + plane[y0 * w + x1] * fx;
    let b = plane[y1 * w + x0] * (1.0 - fx) + plane[y1 * w + x1] * fx;
    a * (1.0 - fy) + b * fy
}

/// Samples the `w x h` output pixels at offset `off` of `grid` from `src`, an image whose pixel
/// `(0, 0)` is buffer pixel `origin`.
#[must_use]
pub fn sample_to_camera(
    src: &RgbImage,
    origin: (usize, usize),
    grid: &SamplerGrid,
    off: (usize, usize),
    w: usize,
    h: usize,
) -> Sampled {
    let kernel = grid.kernel();
    let mut img = RgbImage::new(w, h);
    let mut outside = vec![0u8; w * h];
    let n = w * h;
    let (rp, rest) = img.data.split_at_mut(n);
    let (gp, bp) = rest.split_at_mut(n);
    let (sw, sh) = (src.width, src.height);
    let planes = [src.plane(0), src.plane(1), src.plane(2)];
    let (ox, oy) = (origin.0 as f64, origin.1 as f64);
    // Under a correction: the map and the zoom the widening of each pixel comes from.
    let widen = grid
        .perspective
        .map(|_| (grid.projective_to_buffer(), grid.filter_zoom()));
    (
        rp.par_chunks_mut(w.max(1)),
        gp.par_chunks_mut(w.max(1)),
        bp.par_chunks_mut(w.max(1)),
        outside.par_chunks_mut(w.max(1)),
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(y, (r, g, b, out))| {
            let rows = [r, g, b];
            for x in 0..w {
                let (gx, gy) = (off.0 + x, off.1 + y);
                // The widening of this pixel, once, at its centre; `None` is the filter as it is.
                let wide = widen.and_then(|(p, zoom)| {
                    let r = widening_of(&p, zoom, gx as f64 + 0.5, gy as f64 + 0.5);
                    let r = r.map(|r| r as f32);
                    (r[0] > 1.0 || r[1] > 1.0).then_some(r)
                });
                match kernel {
                    Kernel::Copy | Kernel::Bicubic => {
                        let Some((sx, sy)) = grid.source(gx, gy) else {
                            out[x] = 1;
                            continue;
                        };
                        let (px, py) = (sx - ox, sy - oy);
                        for c in 0..3 {
                            rows[c][x] = if kernel == Kernel::Copy {
                                let ix = (px.floor() as isize).clamp(0, sw as isize - 1) as usize;
                                let iy = (py.floor() as isize).clamp(0, sh as isize - 1) as usize;
                                planes[c][iy * sw + ix]
                            } else {
                                match wide {
                                    Some(r) => sample_widened(planes[c], sw, sh, (px, py), r, 2.0),
                                    None => sample_catmull_rom(planes[c], sw, sh, px, py),
                                }
                            };
                        }
                    }
                    Kernel::Box(taps) => {
                        let mut acc = [0.0f32; 3];
                        let mut count = 0u32;
                        for j in 0..taps {
                            for i in 0..taps {
                                let (fx, fy) = (
                                    gx as f64 + (i as f64 + 0.5) / taps as f64,
                                    gy as f64 + (j as f64 + 0.5) / taps as f64,
                                );
                                if let Some((sx, sy)) = grid.source_at(fx, fy) {
                                    for c in 0..3 {
                                        let at = (sx - ox, sy - oy);
                                        acc[c] += match wide {
                                            Some(r) => {
                                                sample_widened(planes[c], sw, sh, at, r, 1.0)
                                            }
                                            None => bilinear(planes[c], sw, sh, at.0, at.1),
                                        };
                                    }
                                    count += 1;
                                }
                            }
                        }
                        if count == 0 {
                            out[x] = 1;
                        } else {
                            for c in 0..3 {
                                rows[c][x] = acc[c] / count as f32;
                            }
                        }
                    }
                }
            }
        });
    let any_outside = outside.iter().any(|&v| v != 0);
    Sampled {
        img,
        outside: any_outside.then_some(outside),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grid for an `ow x oh` output of a `bw x bh` buffer with the given orientation and turns, no
    /// straightening, one buffer pixel per output pixel (the canvas is the buffer, sides swapped by
    /// the turns).
    fn exact_grid(bw: usize, bh: usize, exif: u16, turns: u8) -> (SamplerGrid, usize, usize) {
        let swaps = ((5..=8).contains(&exif)) != (turns % 2 == 1);
        let (cw, ch) = if swaps { (bh, bw) } else { (bw, bh) };
        let grid = SamplerGrid::new(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            (cw as f64, ch as f64),
            (bw as f64, bh as f64),
            exif,
            turns,
            true,
        );
        (grid, cw, ch)
    }

    /// [`SamplerGrid::photo_box`] is the box around the pixels the predicate itself counts, asked one
    /// sub-sample at a time, and it moves with a map moved by whole pixels (the bands of a view): also
    /// where the photo's edge falls on a pixel's centre or a sub-sample, at small zooms, straightened,
    /// and with a window.
    #[test]
    fn the_photo_box_is_the_box_of_the_pixels_the_sampler_counts() {
        let mut seed = 0x2026_1031_u64;
        let mut next = move |n: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        let canvas = (600.0, 400.0);
        let mut taps = [false; 5];
        let mut corrected_taps = [false; 5];
        for case in 0..520 {
            // The last 120 cases are under a perspective correction.
            let corrected = case >= 400;
            // Canvas pixels to one output pixel; some are zooms whose sub-samples and centres land
            // on the canvas edge.
            let scale = match case % 4 {
                // Fewer of the small scales under a correction: the search below is wider there.
                _ if corrected && case % 12 != 0 => 2.0 + next(600) as f64 / 100.0,
                0 if !corrected => [4.0 / 3.0, 8.0 / 3.0, 4.0, 8.0, 1.0, 0.5][next(6) as usize],
                1 => 4.0 + next(2000) as f64 / 100.0,
                _ if corrected => 1.0,
                _ => 0.6 + next(600) as f64 / 100.0,
            };
            // Where the canvas's corner lies in the output, in pixels: eighths, or any fraction.
            let mut at = || {
                let whole = next(120) as f64 - 60.0;
                whole
                    + if case % 3 == 0 {
                        next(1000) as f64 / 1000.0
                    } else {
                        next(8) as f64 / 8.0
                    }
            };
            let (tx, ty) = (at(), at());
            let angle: f64 = if case % 5 == 0 {
                (next(1000) as f64 / 100.0 - 5.0).to_radians()
            } else {
                0.0
            };
            let (sin, cos) = angle.sin_cos();
            let (a, b) = (scale * cos, -scale * sin);
            let (d, e) = (scale * sin, scale * cos);
            let grid = SamplerGrid::new(
                [[a, b, -(a * tx + b * ty)], [d, e, -(d * tx + e * ty)]],
                canvas,
                canvas,
                1,
                0,
                angle == 0.0,
            )
            .with_window((case % 7 == 0).then(|| {
                let (x, y) = (tx + 20.0 / scale, ty + 30.0 / scale);
                [x, y, x + 400.0 / scale, y + 100.0 / scale]
            }));
            // A keystone about the canvas's centre, from the corrected plane to the canvas.
            let keystone = corrected.then(|| {
                let mut part = || (next(1601) as f64 - 800.0) / 1e6;
                let (gx, gy) = (part(), part());
                let (cx, cy) = (canvas.0 / 2.0, canvas.1 / 2.0);
                let shift = |x, y| Projective::from([[1.0, 0.0, x], [0.0, 1.0, y]]);
                let tilt = Projective {
                    m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [gx, gy, 1.0]],
                };
                shift(-cx, -cy).then(&tilt).then(&shift(cx, cy))
            });
            let grid = grid.with_perspective(keystone);
            let n = grid.kernel().taps();
            taps[n] = true;
            corrected_taps[n] |= corrected;
            let reach = (if corrected { 1800.0 } else { 900.0 } / scale) as i64 + 80;
            let mut want: Option<(i64, i64, i64, i64)> = None;
            for y in -reach..reach {
                for x in -reach..reach {
                    let inside = (0..n * n).any(|k| {
                        let at = |v: i64, j: usize| v as f64 + (j as f64 + 0.5) / n as f64;
                        grid.canvas_position(at(x, k % n), at(y, k / n)).is_some()
                    });
                    if inside {
                        let w = want.get_or_insert((x, y, x + 1, y + 1));
                        *w = (w.0.min(x), w.1.min(y), w.2.max(x + 1), w.3.max(y + 1));
                    }
                }
            }
            assert_eq!(grid.photo_box(), want, "case {case}: {grid:?}");
            // The window's own box is the same rule without the photo, and holds the photo's.
            if let Some([left, top, right, bottom]) = grid.window {
                let any = |lo: f64, hi: f64, v: i64| {
                    (0..n).any(|j| {
                        let at = v as f64 + (j as f64 + 0.5) / n as f64;
                        at >= lo - INSIDE_TOL && at <= hi + INSIDE_TOL
                    })
                };
                let span = |lo: f64, hi: f64| {
                    let mut v =
                        (lo.floor() as i64 - 2..hi.ceil() as i64 + 2).filter(|&v| any(lo, hi, v));
                    v.next()
                        .map(|first| (first, v.next_back().unwrap_or(first) + 1))
                };
                let window = span(left, right)
                    .zip(span(top, bottom))
                    .map(|((x0, x1), (y0, y1))| (x0, y0, x1, y1));
                assert_eq!(
                    grid.window_box([left, top, right, bottom]),
                    window,
                    "case {case}"
                );
                if let (Some(w), Some(p)) = (window, want) {
                    assert!(
                        w.0 <= p.0 && w.1 <= p.1 && w.2 >= p.2 && w.3 >= p.3,
                        "case {case}"
                    );
                }
            }
            // The same map seen from another first pixel.
            let (ox, oy) = (next(300) as i64 - 150, next(300) as i64 - 150);
            let mut moved = grid;
            moved.to_canvas[0][2] += a * ox as f64 + b * oy as f64;
            moved.to_canvas[1][2] += d * ox as f64 + e * oy as f64;
            moved.window = grid.window.map(|[x0, y0, x1, y1]| {
                let (ox, oy) = (ox as f64, oy as f64);
                [x0 - ox, y0 - oy, x1 - ox, y1 - oy]
            });
            let want = want.map(|w| (w.0 - ox, w.1 - oy, w.2 - ox, w.3 - oy));
            assert_eq!(moved.photo_box(), want, "case {case} moved: {grid:?}");
        }
        assert_eq!(taps, [false, true, true, true, true], "every sample count");
        assert_eq!(
            corrected_taps,
            [false, true, true, true, true],
            "every sample count under a correction"
        );
    }

    /// Independent forward maps of the 8 EXIF orientations on a `w x h` buffer: the pixel of the
    /// oriented image that buffer pixel `(x, y)` lands on (the same table `ym-core`'s geometry tests
    /// use).
    fn forward(exif: u16, x: usize, y: usize, w: usize, h: usize) -> (usize, usize) {
        match exif {
            2 => (w - 1 - x, y),
            3 => (w - 1 - x, h - 1 - y),
            4 => (x, h - 1 - y),
            5 => (y, x),
            6 => (h - 1 - y, x),
            7 => (h - 1 - y, w - 1 - x),
            8 => (y, w - 1 - x),
            _ => (x, y),
        }
    }

    #[test]
    fn an_exact_grid_is_a_copy_for_all_orientations_and_turns() {
        let (bw, bh) = (7usize, 4usize);
        let mut img = RgbImage::new(bw, bh);
        for y in 0..bh {
            for x in 0..bw {
                img.set_pixel(x, y, [x as f32, y as f32, (x * 10 + y) as f32]);
            }
        }
        for exif in 1..=8u16 {
            for turns in 0..4u8 {
                let (grid, cw, ch) = exact_grid(bw, bh, exif, turns);
                assert_eq!(grid.kernel(), Kernel::Copy, "exif {exif} turns {turns}");
                let s = sample_to_camera(&img, (0, 0), &grid, (0, 0), cw, ch);
                assert!(s.outside.is_none());
                // Every buffer pixel lands where the independent forward maps say.
                for y in 0..bh {
                    for x in 0..bw {
                        let (mut ox, mut oy) = forward(exif, x, y, bw, bh);
                        let (mut w, mut h) = if (5..=8).contains(&exif) {
                            (bh, bw)
                        } else {
                            (bw, bh)
                        };
                        for _ in 0..turns {
                            // One more clockwise quarter turn: (x, y) -> (h - 1 - y, x).
                            (ox, oy) = (h - 1 - oy, ox);
                            (w, h) = (h, w);
                        }
                        assert_eq!((w, h), (cw, ch));
                        assert_eq!(
                            s.img.pixel(ox, oy),
                            img.pixel(x, y),
                            "exif {exif} turns {turns} pixel ({x}, {y})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_collapsed_affine_reproduces_the_position_chain() {
        // Rotated and scaled grids on every orientation: the affine equals `source_at` up to the
        // clamp and the snap.
        let (bw, bh) = (640.0, 480.0);
        for exif in 1..=8u16 {
            for turns in 0..4u8 {
                let swaps = ((5..=8).contains(&exif)) != (turns % 2 == 1);
                let (cw, ch) = if swaps { (bh, bw) } else { (bw, bh) };
                let (s, c) = 0.2f64.sin_cos();
                let grid = SamplerGrid::new(
                    [
                        [0.7 * c, -0.7 * s, 33.3 + cw * 0.1],
                        [0.7 * s, 0.7 * c, 21.7 + ch * 0.1],
                    ],
                    (cw, ch),
                    (bw, bh),
                    exif,
                    turns,
                    false,
                );
                let m = grid.affine_to_buffer();
                for (ox, oy) in [(0.5, 0.5), (100.25, 40.75), (399.5, 299.5), (17.0, 311.0)] {
                    let Some((bx, by)) = grid.source_at(ox, oy) else {
                        continue;
                    };
                    let (ax, ay) = apply(&m, ox, oy);
                    assert!((ax.clamp(0.0, bw) - bx).abs() < 5e-9, "x {ax} vs {bx}");
                    assert!((ay.clamp(0.0, bh) - by).abs() < 5e-9, "y {ay} vs {by}");
                }
            }
        }
    }

    #[test]
    fn the_inside_rows_are_the_predicates_own() {
        // Compare the intervals with a brute-force scan of the predicate, on rotated and cropped
        // grids, for the point kernels and for box sub-samples.
        let (bw, bh) = (200.0, 150.0);
        for (angle, scale, n) in [(0.0, 1.0, 1), (0.3, 0.8, 1), (-0.7, 1.9, 2), (1.2, 2.6, 3)] {
            let (s, c) = f64::sin_cos(angle);
            let grid = SamplerGrid::new(
                [
                    [scale * c, -scale * s, -40.0],
                    [scale * s, scale * c, -25.5],
                ],
                (bw, bh),
                (bw, bh),
                1,
                0,
                SamplerGrid::is_unrotated_angle(angle),
            );
            let (off, w, h) = ((3usize, 5usize), 160usize, 120usize);
            let rows = grid.inside_rows(off, w, h, n);
            for y in 0..h {
                for j in 0..n {
                    for i in 0..n {
                        let iv = rows[(y * n + j) * n + i];
                        for x in 0..w {
                            let inside = grid
                                .source_at(
                                    (off.0 + x) as f64 + (i as f64 + 0.5) / n as f64,
                                    (off.1 + y) as f64 + (j as f64 + 0.5) / n as f64,
                                )
                                .is_some();
                            let claimed = iv[0] <= x as i32 && x as i32 <= iv[1];
                            assert_eq!(
                                inside, claimed,
                                "angle {angle} scale {scale} row {y} sub ({j}, {i}) x {x}: {iv:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_inside_bounds_are_the_masks() {
        let (bw, bh) = (120.0, 90.0);
        let (s, c) = f64::sin_cos(0.35);
        let grid = SamplerGrid::new(
            [[c, -s, -30.0], [s, c, -10.0]],
            (bw, bh),
            (bw, bh),
            1,
            0,
            false,
        );
        let src = RgbImage::new(120, 90);
        let (w, h) = (150usize, 130usize);
        let sampled = sample_to_camera(&src, (0, 0), &grid, (0, 0), w, h);
        let mask = sampled.outside.expect("a rotated grid has empty corners");
        let mut want: Option<(usize, usize, usize, usize)> = None;
        for y in 0..h {
            for x in 0..w {
                if mask[y * w + x] == 0 {
                    want = Some(match want {
                        None => (x, y, x + 1, y + 1),
                        Some((x0, y0, x1, y1)) => {
                            (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1))
                        }
                    });
                }
            }
        }
        assert_eq!(grid.inside_bounds((0, 0), w, h), want);
    }

    // -----------------------------------------------------------------------------------------
    // The lens's bend (L4)
    // -----------------------------------------------------------------------------------------

    /// The attachment's shipped constants (data version 5, per unit of `q - 1`).
    const SHIPPED_X: [f64; 5] = [-0.0402, -0.0494, 0.0069, 0.0128, 0.0329];
    const SHIPPED_Y: [f64; 5] = [-0.1157, -0.0196, 0.0294, 0.0297, -0.0529];

    /// The attachment's shipped constants at `q - 1 = extra`, with the zoom fitted on `canvas` as
    /// `ym_lens` does it (200 samples a side of the edge, 1 px margin).
    fn fitted(extra: f64, d1: f64, d2: f64, canvas: (f64, f64)) -> SamplerWarp {
        let mut w = SamplerWarp::new(
            SHIPPED_X.map(|c| c * extra),
            SHIPPED_Y.map(|c| c * extra),
            d1,
            d2,
            1.0,
            3,
        );
        let inside = |w: &SamplerWarp| {
            (0..=200).all(|i| {
                let t = f64::from(i) / 200.0;
                [
                    (t * canvas.0, 0.0),
                    (t * canvas.0, canvas.1),
                    (0.0, t * canvas.1),
                    (canvas.0, t * canvas.1),
                ]
                .into_iter()
                .all(|(x, y)| {
                    let (px, py) = w.canvas_to_photo(canvas, x, y);
                    px >= 1.0 && px <= canvas.0 - 1.0 && py >= 1.0 && py <= canvas.1 - 1.0
                })
            })
        };
        if inside(&w) {
            return w;
        }
        let (mut lo, mut hi) = (1.0f64, 1.0f64);
        while hi < 4.0 {
            hi += 0.0625;
            w.zoom = hi;
            if inside(&w) {
                break;
            }
            lo = hi;
        }
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            w.zoom = mid;
            if inside(&w) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        w.zoom = hi;
        w
    }

    #[test]
    fn the_warp_inverts_its_forward_map_on_both_axes() {
        for canvas in [(6000.0, 4000.0), (4000.0, 6000.0), (211.0, 157.0)] {
            for warp in [
                fitted(1.0, 0.0, 0.0, canvas),
                fitted(1.0, -0.04, 0.01, canvas),
                fitted(0.0, 0.05, -0.02, canvas).transposed(),
                fitted(0.5, 0.0, 0.0, canvas).transposed(),
            ] {
                for fx in [0.0, 0.07, 0.5, 0.93, 1.0] {
                    for fy in [0.0, 0.31, 0.5, 1.0] {
                        let (x, y) = (fx * canvas.0, fy * canvas.1);
                        // A photo position that maps inside the canvas: the forward map and back.
                        let (cx, cy) = warp.photo_to_canvas(canvas, x, y);
                        let (px, py) = warp.canvas_to_photo(canvas, cx, cy);
                        assert!(
                            (px - x).abs() < 1e-9 * canvas.0 && (py - y).abs() < 1e-9 * canvas.0,
                            "{canvas:?} ({x}, {y}) -> ({px}, {py})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_map_is_odd_in_each_axis_bit_for_bit() {
        // No decentre, shear or twist term: a mirrored position reads the mirrored photo position, forward
        // and inverse, in the normalised frame (the sampler needs nothing for the mirrors and the half turns
        // of the orientations).
        let canvas = (600.0, 400.0);
        for warp in [
            fitted(1.0, 0.0, 0.0, canvas),
            fitted(0.4, -0.04, 0.01, canvas),
        ] {
            for (tx, ty) in [(0.31, 0.12), (0.8, 0.55), (0.02, 0.4), (0.7, 0.01)] {
                let (x, y) = warp.inverse(tx, ty);
                let (fx, fy) = warp.forward(tx, ty);
                for (sx, sy) in [(-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
                    let (mx, my) = warp.inverse(sx * tx, sy * ty);
                    assert_eq!(
                        (mx.to_bits(), my.to_bits()),
                        ((sx * x).to_bits(), (sy * y).to_bits())
                    );
                    let (mx, my) = warp.forward(sx * tx, sy * ty);
                    assert_eq!(
                        (mx.to_bits(), my.to_bits()),
                        ((sx * fx).to_bits(), (sy * fy).to_bits())
                    );
                }
            }
        }
    }

    #[test]
    fn a_transposed_warp_is_the_warp_of_the_transposed_canvas() {
        // The DNG's geometry: the canvas is the buffer, the picture's horizontal is the buffer's
        // vertical. Swapping x and y of the canvas and of the point swaps the answer.
        let (w, h) = (300.0, 200.0);
        let warp = fitted(1.0, -0.03, 0.01, (w, h));
        let turned = warp.transposed();
        for (x, y) in [(10.0, 20.0), (150.0, 100.0), (290.0, 199.0), (1.0, 150.0)] {
            let (px, py) = warp.canvas_to_photo((w, h), x, y);
            let (qy, qx) = turned.canvas_to_photo((h, w), y, x);
            assert_eq!((px, py), (qx, qy));
        }
    }

    #[test]
    fn the_identity_warp_is_no_warp_and_changes_no_bits() {
        let (bw, bh) = (211.0, 157.0);
        let (s, c) = 0.2f64.sin_cos();
        let plain = SamplerGrid::new(
            [[0.9 * c, -0.9 * s, 3.5], [0.9 * s, 0.9 * c, 4.25]],
            (bw, bh),
            (bw, bh),
            6,
            1,
            false,
        );
        let same = plain.with_warp(Some(SamplerWarp::new([0.0; 5], [0.0; 5], 0.0, 0.0, 1.0, 3)));
        assert_eq!(same, plain);
        assert_eq!(same.warp, None);
    }

    #[test]
    fn a_warp_leaves_the_inside_test_alone() {
        // The inside test is on the canvas position, before the warp: the intervals and the bounds of
        // the mask are those of the grid without it.
        let (bw, bh) = (200.0, 150.0);
        for (angle, scale, n) in [(0.0, 1.0, 1), (0.3, 0.8, 1), (-0.7, 1.9, 2)] {
            let (s, c) = f64::sin_cos(angle);
            let plain = SamplerGrid::new(
                [
                    [scale * c, -scale * s, -40.0],
                    [scale * s, scale * c, -25.5],
                ],
                (bw, bh),
                (bw, bh),
                1,
                0,
                SamplerGrid::is_unrotated_angle(angle),
            );
            let bent = plain.with_warp(Some(fitted(1.0, -0.03, 0.0, (bw, bh))));
            assert!(bent.warp.is_some());
            assert_eq!(
                bent.inside_rows((3, 5), 160, 120, n),
                plain.inside_rows((3, 5), 160, 120, n)
            );
            assert_eq!(
                bent.inside_bounds((0, 0), 170, 130),
                plain.inside_bounds((0, 0), 170, 130)
            );
            // And the predicate itself.
            for (ox, oy) in [(0.5, 0.5), (60.5, 40.5), (150.5, 120.5), (199.5, 10.5)] {
                assert_eq!(
                    bent.source_at(ox, oy).is_some(),
                    plain.source_at(ox, oy).is_some()
                );
            }
        }
    }

    #[test]
    fn a_warped_position_is_the_inverse_map_of_the_canvas_position_clamped_to_the_buffer() {
        let (bw, bh) = (300.0, 200.0);
        let warp = fitted(1.0, -0.03, 0.0, (bw, bh));
        let grid = SamplerGrid::new(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            (bw, bh),
            (bw, bh),
            1,
            0,
            true,
        )
        .with_warp(Some(warp));
        for (ox, oy) in [(0.5, 0.5), (100.5, 50.5), (299.5, 199.5), (150.0, 100.0)] {
            let (px, py) = warp.canvas_to_photo((bw, bh), ox, oy);
            let (sx, sy) = grid.source_at(ox, oy).expect("inside");
            assert!((sx - px.clamp(0.0, bw)).abs() < 1e-9 && (sy - py.clamp(0.0, bh)).abs() < 1e-9);
        }
        // The canvas centre is a fixed point; the corners read inside the photo.
        let (cx, cy) = grid.source_at(150.0, 100.0).expect("inside");
        assert!((cx - 150.0).abs() < 1e-9 && (cy - 100.0).abs() < 1e-9);
        for (ox, oy) in [(0.0, 0.0), (bw, 0.0), (0.0, bh), (bw, bh)] {
            let (sx, sy) = grid.source_at(ox, oy).expect("inside");
            assert!(
                sx > 0.5 && sx < bw - 0.5 && sy > 0.5 && sy < bh - 0.5,
                "{sx}, {sy}"
            );
        }
        // A zoom that is too small reads beyond the photo, and the position is clamped to it.
        let loose = SamplerWarp { zoom: 1.0, ..warp };
        let grid = grid.with_warp(Some(loose));
        let (sx, sy) = grid.source_at(0.0, 0.0).expect("inside");
        assert!((0.0..=bw).contains(&sx) && (0.0..=bh).contains(&sy));
        let (px, _) = loose.canvas_to_photo((bw, bh), 0.0, 0.0);
        assert!(
            px < 0.0 && sx == 0.0,
            "the corner reads beyond the photo: {px}"
        );
    }

    #[test]
    fn a_warped_grid_is_never_a_copy_and_its_kernel_follows_the_worst_shrink() {
        let (bw, bh) = (600.0, 400.0);
        let canvas = (bw, bh);
        let plain = SamplerGrid::new(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            canvas,
            canvas,
            1,
            0,
            true,
        );
        assert_eq!(plain.kernel(), Kernel::Copy);
        // The shipped attachment at full strength: the worst shrink is the sides' and corners' (about
        // 1.02: the sides are drawn in by 2.5 % and the zoom takes most of it back), so a 1:1 grid is
        // Catmull-Rom, not a copy and not a box.
        let bent = plain.with_warp(Some(fitted(1.0, 0.0, 0.0, canvas)));
        assert!(!bent.is_pixel_copy());
        assert_eq!(bent.kernel(), Kernel::Bicubic);
        let worst = bent
            .warp
            .expect("a warp")
            .max_shrink(canvas, &[(1.0, 0.0), (0.0, 1.0)]);
        assert!(worst > 1.01 && worst < 1.05, "worst shrink {worst}");
        // The same grid shrunk by 1.24: alone that is Catmull-Rom (1.24 <= 1.25), but the worst places
        // shrink 1.24 x 1.018 through the bend, so the whole grid is a box.
        let shrunk = SamplerGrid::new(
            [[1.24, 0.0, 0.0], [0.0, 1.24, 0.0]],
            canvas,
            canvas,
            1,
            0,
            true,
        );
        assert_eq!(
            shrunk.kernel(),
            Kernel::Bicubic,
            "1.24 alone is Catmull-Rom"
        );
        let both = shrunk.with_warp(Some(fitted(1.0, 0.0, 0.0, canvas)));
        assert!(
            matches!(both.kernel(), Kernel::Box(2)),
            "{:?}",
            both.kernel()
        );
        // Distortion alone: a pincushion's edge shrinks the other way round, and the worst shrink is
        // still the largest local scale.
        let pin = plain.with_warp(Some(fitted(0.0, 0.05, -0.02, canvas)));
        assert!(matches!(pin.kernel(), Kernel::Bicubic | Kernel::Box(_)));
    }

    #[test]
    fn the_lattice_finds_the_worst_shrink_of_a_fine_scan() {
        // The rule takes the maximum over a 9 x 9 lattice that holds the corners and edges. A scan of
        // 61 x 41 points of the canvas must not find more than 1e-3 above it.
        let canvas = (600.0, 400.0);
        for warp in [
            fitted(1.0, 0.0, 0.0, canvas),
            fitted(1.0, -0.05, 0.02, canvas),
            fitted(0.0, 0.05, -0.02, canvas),
            fitted(1.0, 0.04, 0.0, canvas).transposed(),
        ] {
            let steps = [(1.0, 0.0), (0.0, 1.0)];
            let lattice = warp.max_shrink(canvas, &steps);
            let (cx, cy, h) = (300.0, 200.0, SamplerWarp::half_diagonal(canvas));
            let mut fine = 0.0f64;
            for j in 0..=40 {
                for i in 0..=60 {
                    let (x, y) = (f64::from(i) * 10.0, f64::from(j) * 10.0);
                    let (nx, ny) = ((x - cx) / h / warp.zoom, (y - cy) / h / warp.zoom);
                    let (ax, ay) = if warp.axis_y { (ny, nx) } else { (nx, ny) };
                    let (px, py) = warp.inverse(ax, ay);
                    let (_, jac) = warp.forward_jacobian(px, py);
                    let det = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
                    for (vx, vy) in steps {
                        let (ux, uy) = if warp.axis_y { (vy, vx) } else { (vx, vy) };
                        let sx = (jac[1][1] * ux - jac[0][1] * uy) / det;
                        let sy = (-jac[1][0] * ux + jac[0][0] * uy) / det;
                        fine = fine.max(sx.hypot(sy) / warp.zoom);
                    }
                }
            }
            assert!(
                fine <= lattice + 1e-3,
                "lattice {lattice} below a fine scan {fine}"
            );
        }
    }

    #[test]
    fn the_dihedral_part_is_a_signed_permutation_for_every_orientation_and_turn() {
        let (bw, bh) = (640.0, 480.0);
        for exif in 1..=8u16 {
            for turns in 0..4u8 {
                let swaps = ((5..=8).contains(&exif)) != (turns % 2 == 1);
                let canvas = if swaps { (bh, bw) } else { (bw, bh) };
                let grid = SamplerGrid::new(
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    canvas,
                    (bw, bh),
                    exif,
                    turns,
                    true,
                );
                let f = grid.warp_frame();
                for row in f.linear.iter().chain(&f.inverse) {
                    for &v in row {
                        assert!(
                            v == 0.0 || v == 1.0 || v == -1.0,
                            "exif {exif} turns {turns}: {f:?}"
                        );
                    }
                }
                assert_eq!(f.centre, (bw / 2.0, bh / 2.0));
                // linear * inverse = identity.
                let l = f.linear;
                let i = f.inverse;
                assert_eq!(l[0][0] * i[0][0] + l[0][1] * i[1][0], 1.0);
                assert_eq!(l[1][0] * i[0][1] + l[1][1] * i[1][1], 1.0);
                assert_eq!(l[0][0] * i[0][1] + l[0][1] * i[1][1], 0.0);
            }
        }
    }

    #[test]
    fn the_source_bounds_without_a_warp_are_the_four_corners() {
        // The old code of `ym-core`'s `Grid::source_bounds`, as the reference.
        let (bw, bh) = (400.0, 300.0);
        let (s, c) = 0.3f64.sin_cos();
        for (exif, turns) in [(1u16, 0u8), (6, 1), (3, 2), (8, 3)] {
            let swaps = ((5..=8).contains(&exif)) != (turns % 2 == 1);
            let canvas = if swaps { (bh, bw) } else { (bw, bh) };
            let grid = SamplerGrid::new(
                [[1.3 * c, -1.3 * s, 20.0], [1.3 * s, 1.3 * c, -15.0]],
                canvas,
                (bw, bh),
                exif,
                turns,
                false,
            );
            let (ox, oy, ow, oh, margin) = (10usize, 20usize, 90usize, 70usize, 3usize);
            let corners = [
                (ox as f64, oy as f64),
                ((ox + ow) as f64, oy as f64),
                (ox as f64, (oy + oh) as f64),
                ((ox + ow) as f64, (oy + oh) as f64),
            ];
            let mut lo = (f64::INFINITY, f64::INFINITY);
            let mut hi = (f64::NEG_INFINITY, f64::NEG_INFINITY);
            for (cx, cy) in corners {
                let (px, py) = apply(&grid.to_canvas, cx, cy);
                let (u, v) = (px / canvas.0, py / canvas.1);
                let o = canvas_to_oriented(turns, [u, v]);
                let sn = oriented_to_sensor(exif, o);
                let (bx, by) = (sn[0] * bw, sn[1] * bh);
                lo = (lo.0.min(bx), lo.1.min(by));
                hi = (hi.0.max(bx), hi.1.max(by));
            }
            let m = margin as f64;
            let want = (
                (lo.0 - m).floor().max(0.0) as usize,
                (lo.1 - m).floor().max(0.0) as usize,
                (hi.0 + m).ceil().min(bw) as usize,
                (hi.1 + m).ceil().min(bh) as usize,
            );
            assert_eq!(grid.source_bounds(ox, oy, ow, oh, margin), Some(want));
        }
    }

    #[test]
    fn the_source_bounds_through_a_warp_hold_every_position_the_rectangle_samples() {
        // Brute force: every output pixel of the rectangle that is inside the photo reads a position;
        // with Catmull-Rom's 2 px (a margin of 3 includes them) the bounds hold all of them, for
        // rotated, cropped and magnified grids and a rectangle that pokes out of the canvas.
        let (bw, bh) = (360.0, 240.0);
        let mut worst_slack = 0.0f64;
        for (exif, turns) in [(1u16, 0u8), (6, 1), (3, 2), (5, 3)] {
            let swaps = ((5..=8).contains(&exif)) != (turns % 2 == 1);
            let canvas = if swaps { (bh, bw) } else { (bw, bh) };
            for (angle, scale, t) in [
                (0.0, 1.0, (0.0, 0.0)),
                (4.0, 1.0, (10.0, -6.0)),
                (-17.0, 1.4, (-30.0, 20.0)),
                (0.0, 0.5, (40.0, 30.0)),
            ] {
                let (s, c) = (-f64::to_radians(angle)).sin_cos();
                let (cx, cy) = (canvas.0 * 0.5, canvas.1 * 0.5);
                let to_canvas = [
                    [c * scale, -s * scale, c * (t.0 - cx) - s * (t.1 - cy) + cx],
                    [s * scale, c * scale, s * (t.0 - cx) + c * (t.1 - cy) + cy],
                ];
                for extra in [1.0, 0.4] {
                    let grid = SamplerGrid::new(to_canvas, canvas, (bw, bh), exif, turns, false)
                        .with_warp(Some(fitted(extra, -0.03, 0.01, canvas)));
                    for (ox, oy, ow, oh) in [
                        (0usize, 0usize, 400usize, 300usize),
                        (30, 20, 100, 80),
                        (250, 150, 120, 90),
                        (0, 100, 64, 64),
                    ] {
                        let mut lo = (f64::INFINITY, f64::INFINITY);
                        let mut hi = (f64::NEG_INFINITY, f64::NEG_INFINITY);
                        let mut any = false;
                        for y in oy..oy + oh {
                            for x in ox..ox + ow {
                                if let Some((sx, sy)) = grid.source(x, y) {
                                    lo = (lo.0.min(sx), lo.1.min(sy));
                                    hi = (hi.0.max(sx), hi.1.max(sy));
                                    any = true;
                                }
                            }
                        }
                        let got = grid.source_bounds(ox, oy, ow, oh, 3);
                        if !any {
                            continue;
                        }
                        let (x0, y0, x1, y1) = got.expect("the rectangle samples the photo");
                        // The positions of pixel centres plus 2 px of filter, inside the bounds.
                        assert!(
                            (x0 as f64) <= (lo.0 - 2.0).max(0.0)
                                && (y0 as f64) <= (lo.1 - 2.0).max(0.0)
                                && (x1 as f64) >= (hi.0 + 2.0).min(bw)
                                && (y1 as f64) >= (hi.1 + 2.0).min(bh),
                            "exif {exif} turns {turns} angle {angle} scale {scale} rect {:?}: bounds {:?} vs positions {lo:?} {hi:?}",
                            (ox, oy, ow, oh),
                            (x0, y0, x1, y1)
                        );
                        // And they are tight: within 6 px of the positions' box (3 margin + 2 extra
                        // + the pixel rounding).
                        let slack = [
                            lo.0 - x0 as f64,
                            lo.1 - y0 as f64,
                            x1 as f64 - hi.0,
                            y1 as f64 - hi.1,
                        ]
                        .into_iter()
                        .fold(0.0f64, f64::max);
                        worst_slack = worst_slack.max(slack);
                    }
                }
            }
        }
        assert!(
            worst_slack < 8.0,
            "the bounds are loose by {worst_slack} px"
        );
    }

    /// A camera turned by `v`, `h` (degrees) seen through a focal length of `f` canvas diagonals: the map
    /// from the corrected plane to the canvas, `W` = 1 at the centre. `None` when a corner's third coordinate is
    /// outside what `docs/40` section 2.5 allows.
    fn turned_camera(canvas: (f64, f64), f: f64, v: f64, h: f64) -> Option<Projective> {
        let f = f * canvas.0.hypot(canvas.1);
        let (sv, cv) = v.to_radians().sin_cos();
        let (sh, ch) = h.to_radians().sin_cos();
        let r = Projective {
            m: [
                [ch, sv * sh, cv * sh],
                [0.0, cv, -sv],
                [-sh, sv * ch, cv * ch],
            ],
        };
        let k = |sx: f64, x: f64, y: f64| Projective {
            m: [[sx, 0.0, x], [0.0, sx, y], [0.0, 0.0, 1.0]],
        };
        let (cx, cy) = (0.5 * canvas.0, 0.5 * canvas.1);
        let out = k(1.0 / f, -cx / f, -cy / f).then(&r).then(&k(f, cx, cy));
        let w = out.homogeneous(cx, cy)[2];
        let out = Projective {
            m: out.m.map(|row| row.map(|x| x / w)),
        };
        let forward = out.inverse()?;
        [
            (0.0, 0.0),
            (canvas.0, 0.0),
            (0.0, canvas.1),
            (canvas.0, canvas.1),
        ]
        .into_iter()
        .all(|(x, y)| {
            let w = forward.homogeneous(x, y)[2];
            (0.5..=2.0).contains(&w)
        })
        .then_some(out)
    }

    /// What `shaders/sampler_blocks.wgsl` computes, operation by operation in `f32`: the position of the
    /// sub-sample `(i, j)` of `taps` of output pixel `(x, y)`.
    fn block_position(
        b: &PerspectiveBlock,
        side: usize,
        x: usize,
        y: usize,
        i: usize,
        j: usize,
        taps: usize,
    ) -> (f64, f64) {
        let local = [(x % side) as f32, (y % side) as f32];
        let sub = [
            (i as f32 + 0.5) / taps as f32,
            (j as f32 + 0.5) / taps as f32,
        ];
        let d = [
            (local[0] - b.centre[0] as f32) + sub[0],
            (local[1] - b.centre[1] as f32) + sub[1],
        ];
        let g = b.gradient.map(|v| v as f32);
        let m = b.jacobian.map(|r| r.map(|v| v as f32));
        let w = 1.0 + (g[0] * d[0] + g[1] * d[1]);
        let mut out = [0.0f64; 2];
        for a in 0..2 {
            let q = (m[a][0] * d[0] + m[a][1] * d[1]) / w;
            let int = b.at[a].floor();
            let moved = (b.at[a] - int) as f32 + q;
            let fl = moved.floor();
            out[a] = int + f64::from(fl) + f64::from(moved - fl);
        }
        (out[0], out[1])
    }

    /// The position a corrected grid's block form gives, in `f32` as the kernel adds it, against the `f64` chain:
    /// random corrections to 30 degrees both ways, focal lengths of 14 to 200 mm, Straighten to 45, all
    /// orientations and turns, buffers to 200 MP and zooms from 0.02 to 4.
    #[test]
    fn the_blocks_give_the_position_the_chain_gives() {
        let mut state = 0x5eed_u64;
        let mut unit = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut between = move |lo: f64, hi: f64| lo + (hi - lo) * unit();
        // The worst error in buffer pixels for a shrink up to 4 (the box's most sub-samples), and the
        // worst of the error over the shrink for the rest.
        let (mut worst_px, mut worst_rel) = (0.0f64, 0.0f64);
        let mut checked = 0u64;
        let mut cases = 0;
        while cases < 600 {
            let (bw, bh) = [(6000, 4000), (9504, 6336), (17_000, 11_800), (600, 400)][cases % 4];
            let (exif, turns) = (1 + (cases % 8) as u16, (cases / 8 % 4) as u8);
            let swaps = ((5..=8).contains(&exif)) != (turns % 2 == 1);
            let canvas = if swaps {
                (bh as f64, bw as f64)
            } else {
                (bw as f64, bh as f64)
            };
            let Some(h) = turned_camera(
                canvas,
                between(0.33, 4.6),
                between(-30.0, 30.0),
                between(-30.0, 30.0),
            ) else {
                continue;
            };
            cases += 1;
            let zoom = 0.02 * 200.0f64.powf(between(0.0, 1.0));
            let s = 1.0 / zoom;
            let (sin, cos) = between(-45.0, 45.0).to_radians().sin_cos();
            // The window of a view: somewhere over the canvas, or past its edge.
            let (w, hh) = (97usize, 65usize);
            let centre = (between(-0.1, 1.1) * canvas.0, between(-0.1, 1.1) * canvas.1);
            let off = (
                (between(0.0, 1.0) * canvas.0 * zoom) as usize,
                (between(0.0, 1.0) * canvas.1 * zoom) as usize,
            );
            let mid = ((off.0 + w / 2) as f64, (off.1 + hh / 2) as f64);
            let to_canvas = [
                [
                    cos * s,
                    -sin * s,
                    centre.0 - (cos * mid.0 - sin * mid.1) * s,
                ],
                [sin * s, cos * s, centre.1 - (sin * mid.0 + cos * mid.1) * s],
            ];
            let grid = SamplerGrid::new(
                to_canvas,
                canvas,
                (bw as f64, bh as f64),
                exif,
                turns,
                false,
            )
            .with_perspective(Some(h));
            let exact = grid.projective_to_buffer();
            let taps = grid.kernel().taps();
            let side = grid.perspective_block_px();
            let blocks = grid.perspective_blocks(side).expect("corrected");
            for y in off.1..off.1 + hh {
                for x in off.0..off.0 + w {
                    for j in 0..taps {
                        for i in 0..taps {
                            let ox = x as f64 + (i as f64 + 0.5) / taps as f64;
                            let oy = y as f64 + (j as f64 + 0.5) / taps as f64;
                            if grid.canvas_position(ox, oy).is_none() {
                                continue;
                            }
                            let block = blocks
                                .block(x / side, y / side)
                                .expect("a block with a position on the photo");
                            let got = block_position(&block, side, x, y, i, j, taps);
                            let want = exact.apply(ox, oy).expect("on the photo");
                            let e = (got.0 - want.0).abs().max((got.1 - want.1).abs());
                            if s <= 4.0 {
                                worst_px = worst_px.max(e);
                            }
                            worst_rel = worst_rel.max(e / s.max(1.0));
                            checked += 1;
                        }
                    }
                }
            }
        }
        println!(
            "block positions against f64: {checked} positions, worst {worst_px:.3e} px up to a shrink of 4, \
             {worst_rel:.3e} of an output pixel at any zoom"
        );
        assert!(checked > 1_000_000, "{checked}");
        assert!(worst_px < POSITION_BOUND_PX, "{worst_px:e}");
        assert!(worst_rel < POSITION_BOUND_PX, "{worst_rel:e}");
    }

    /// The first measured maximum was 4.964e-6 px up to a shrink of 4 (4.3e-6 of an output pixel at any
    /// zoom): the rounding of `J` and `g` to `f32` and of a displacement of some tens of pixels. The bound is
    /// twice it and is never loosened.
    const POSITION_BOUND_PX: f64 = 1e-5;

    // The filter under a correction (PC-14, `docs/40` section 2.6).

    const PHOTO: (usize, usize) = (1200, 800);

    /// A focal length of `mm` (35 mm equivalent) in canvas diagonals of a 3:2 photo.
    fn focal(mm: f64) -> f64 {
        mm / 36.0f64.hypot(24.0)
    }

    /// A grid of [`PHOTO`] at `zoom` buffer pixels an output pixel, turned by `straighten` degrees about the
    /// canvas's middle, under `h`.
    fn zoomed(zoom: f64, straighten: f64, h: Option<Projective>) -> SamplerGrid {
        let (cw, ch) = (PHOTO.0 as f64, PHOTO.1 as f64);
        let (sin, cos) = straighten.to_radians().sin_cos();
        let mid = (0.5 * cw / zoom, 0.5 * ch / zoom);
        let to_canvas = [
            [
                cos * zoom,
                -sin * zoom,
                0.5 * cw - (cos * mid.0 - sin * mid.1) * zoom,
            ],
            [
                sin * zoom,
                cos * zoom,
                0.5 * ch - (sin * mid.0 + cos * mid.1) * zoom,
            ],
        ];
        SamplerGrid::new(to_canvas, (cw, ch), (cw, ch), 1, 0, straighten == 0.0).with_perspective(h)
    }

    /// A grating along the buffer's x (first plane) and y (second) at `f` cycles a pixel.
    fn grating(f: f64) -> RgbImage {
        let (w, h) = PHOTO;
        let mut img = RgbImage::new(w, h);
        let wave = |v: usize| 0.5 + 0.5 * (std::f64::consts::TAU * f * v as f64 + 0.7).cos() as f32;
        for y in 0..h {
            for x in 0..w {
                img.set_pixel(x, y, [wave(x), wave(y), 0.0]);
            }
        }
        img
    }

    /// The amplitude of each grating in the window of `w x h` output pixels whose middle shows the canvas
    /// point `at` (fractions), averaged over 16 shifts of a sixteenth of a pixel that take every phase along
    /// each axis: interpolation at one phase
    /// moves the contrast by itself, under a straighten angle as much as under a correction.
    fn amplitudes(
        img: &RgbImage,
        grid: &SamplerGrid,
        at: (f64, f64),
        (w, h): (usize, usize),
    ) -> [f64; 2] {
        let (x, y) = grid
            .output_of_canvas(at.0 * grid.canvas.0, at.1 * grid.canvas.1)
            .expect("on the plane");
        let off = (
            (x - 0.5 * w as f64).max(0.0) as usize,
            (y - 0.5 * h as f64).max(0.0) as usize,
        );
        let mut sum = [0.0f64; 2];
        for k in 0..16u32 {
            // As a step of the plane the map starts from, which is about the buffer's.
            let (dx, dy) = (f64::from(k) / 16.0, f64::from(5 * k % 16) / 16.0);
            let mut moved = *grid;
            moved.to_canvas[0][2] += dx;
            moved.to_canvas[1][2] += dy;
            let s = sample_to_camera(img, (0, 0), &moved, off, w, h);
            for (c, sum) in sum.iter_mut().enumerate() {
                let v = s.img.plane(c);
                let mean = v.iter().map(|&v| f64::from(v)).sum::<f64>() / v.len() as f64;
                let var = v
                    .iter()
                    .map(|&v| (f64::from(v) - mean).powi(2))
                    .sum::<f64>()
                    / v.len() as f64;
                *sum += 2.0 * var;
            }
        }
        sum.map(|v| (v / 16.0).sqrt())
    }

    /// No step of the slider changes the fine detail: gratings at a quarter of a cycle a pixel, looked at
    /// in the stretched, the middle and the shrunken part at angles a tenth of a degree apart.
    #[test]
    fn no_step_of_a_slider_takes_detail_away() {
        let img = grating(0.25);
        let canvas = (PHOTO.0 as f64, PHOTO.1 as f64);
        for (mm, upright) in [(24.0, true), (16.0, true), (24.0, false)] {
            let mut last: Option<[[f64; 2]; 3]> = None;
            let mut worst = (0.0f64, 0.0f64);
            for k in 0..=300 {
                let a = f64::from(k) * 0.1;
                let (v, h) = if upright { (a, 0.0) } else { (0.0, a) };
                let Some(m) = turned_camera(canvas, focal(mm), v, h) else {
                    break;
                };
                let grid = zoomed(1.0, 0.0, Some(m));
                let now = [0.2, 0.5, 0.8].map(|f| {
                    let at = if upright { (0.5, f) } else { (f, 0.5) };
                    amplitudes(&img, &grid, at, (64, 64))
                });
                if let Some(last) = last {
                    for (p, q) in last.iter().flatten().zip(now.iter().flatten()) {
                        let step = (q - p).abs() / p;
                        if step > worst.0 {
                            worst = (step, a);
                        }
                    }
                }
                last = Some(now);
            }
            eprintln!(
                "{mm} mm, upright {upright}: the largest step {:.4} at {:.1} degrees",
                worst.0, worst.1
            );
            assert!(worst.0 < 0.015, "{mm} mm, upright {upright}: {worst:?}");
        }
    }

    /// A correction of a hundredth of a degree looks like Straighten alone, also at the zoom where the
    /// kernel changes.
    #[test]
    fn a_hundredth_of_a_degree_looks_like_straighten_alone() {
        let canvas = (PHOTO.0 as f64, PHOTO.1 as f64);
        let m = turned_camera(canvas, focal(24.0), 0.01, 0.0).expect("within the limits");
        for zoom in [1.0, 1.25, 2.0, 3.3] {
            for straighten in [0.0, 3.0] {
                let plain = zoomed(zoom, straighten, None);
                let turned = zoomed(zoom, straighten, Some(m));
                for f in [0.1, 0.2, 0.3] {
                    let img = grating(f / zoom);
                    let window = (64, 64);
                    // An exact grid is a pixel copy, which a correction never is.
                    if plain.kernel() == Kernel::Copy {
                        assert_eq!(turned.kernel(), Kernel::Bicubic);
                        continue;
                    }
                    assert_eq!(turned.kernel(), plain.kernel(), "{zoom} {straighten}");
                    let a = amplitudes(&img, &plain, (0.5, 0.5), window);
                    let b = amplitudes(&img, &turned, (0.5, 0.5), window);
                    for c in 0..2 {
                        assert!(
                            (a[c] - b[c]).abs() < 0.005 * a[c] + 1e-4,
                            "zoom {zoom}, {straighten} degrees, {f}: {a:?} {b:?}"
                        );
                    }
                }
            }
        }
    }

    /// At the shrunken edge no false pattern is stronger than the ones the filter without a correction
    /// gives when it shrinks the whole photo by as much.
    #[test]
    fn the_shrunken_edge_shows_no_stronger_false_pattern_than_a_zoom_out() {
        let canvas = (PHOTO.0 as f64, PHOTO.1 as f64);
        let at = (0.03, 0.5);
        // The buffer pixels an output pixel spans along x at the place looked at.
        let shrink = |g: &SamplerGrid| {
            let (x, y) = g
                .output_of_canvas(at.0 * canvas.0, at.1 * canvas.1)
                .expect("on the plane");
            let p = g.projective_to_buffer();
            let a = p.apply(x - 0.5, y).expect("in front");
            let b = p.apply(x + 0.5, y).expect("in front");
            (b.0 - a.0).abs()
        };
        for target in [1.25, 1.5, 2.0] {
            // The horizontal angle, of either sign, that shrinks the left edge by the target.
            let grid = [1.0, -1.0]
                .into_iter()
                .find_map(|sign| {
                    let (mut lo, mut hi) = (0.0, 30.0);
                    let make = |a: f64| {
                        turned_camera(canvas, focal(8.0), 0.0, sign * a)
                            .map(|m| zoomed(1.0, 0.0, Some(m)))
                    };
                    for _ in 0..40 {
                        let mid = 0.5 * (lo + hi);
                        match make(mid) {
                            Some(g) if shrink(&g) < target => lo = mid,
                            _ => hi = mid,
                        }
                    }
                    make(lo).filter(|g| (shrink(g) - target).abs() < 0.01)
                })
                .unwrap_or_else(|| panic!("no angle shrinks by {target}"));
            let uniform = zoomed(target, 0.0, None);
            let mut worst = [0.0f64; 2];
            for k in 0..=20 {
                // Above the output's Nyquist frequency: nothing of it should be left.
                let f = 0.5 / target + (0.5 - 0.5 / target) * f64::from(k) / 20.0;
                if f * target < 0.52 {
                    continue;
                }
                let img = grating(f);
                let window = (12, 96);
                worst[0] = worst[0].max(amplitudes(&img, &grid, at, window)[0]);
                worst[1] = worst[1].max(amplitudes(&img, &uniform, (0.5, 0.5), window)[0]);
            }
            eprintln!(
                "shrink {target}: false pattern {:.3} at the corrected edge, {:.3} zoomed out",
                worst[0], worst[1]
            );
            assert!(worst[0] <= worst[1] * 1.02, "{target}: {worst:?}");
        }
    }

    /// A tile's source window holds every pixel the widened filter reads: the rest of the buffer is not a
    /// number, and none of it arrives in the picture.
    #[test]
    fn a_window_holds_every_pixel_the_widened_filter_reads() {
        let mut state = 0x40_14u64;
        let mut between = move |a: f64, b: f64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            a + (b - a) * ((state >> 11) as f64 / (1u64 << 53) as f64)
        };
        let canvas = (PHOTO.0 as f64, PHOTO.1 as f64);
        let (w, h) = (24usize, 16usize);
        let (mut windows, mut widest) = (0, 1.0f64);
        while windows < 1500 {
            let Some(m) = turned_camera(
                canvas,
                between(0.19, 2.0),
                between(-30.0, 30.0),
                between(-30.0, 30.0),
            ) else {
                continue;
            };
            let zoom = [1.0, 1.25, 2.0, 4.0][windows % 4];
            let straighten = if windows % 3 == 0 {
                0.0
            } else {
                between(-45.0, 45.0)
            };
            let grid = zoomed(zoom, straighten, Some(m));
            let (ow, oh) = (PHOTO.0 as f64 / zoom, PHOTO.1 as f64 / zoom);
            let off = (
                between(0.0, ow - w as f64).max(0.0) as usize,
                between(0.0, oh - h as f64).max(0.0) as usize,
            );
            let Some((x0, y0, x1, y1)) = grid.source_bounds(off.0, off.1, w, h, 3) else {
                continue;
            };
            windows += 1;
            let mut img = RgbImage::new(PHOTO.0, PHOTO.1);
            for y in 0..PHOTO.1 {
                for x in 0..PHOTO.0 {
                    let v = if (x0..x1).contains(&x) && (y0..y1).contains(&y) {
                        0.5
                    } else {
                        f32::NAN
                    };
                    img.set_pixel(x, y, [v; 3]);
                }
            }
            let got = sample_to_camera(&img, (0, 0), &grid, off, w, h);
            assert!(
                got.img.data.iter().all(|v| !v.is_nan()),
                "window {windows}: zoom {zoom}, straighten {straighten}, at {off:?}"
            );
            let r = grid.widening(off.0 as f64 + 12.0, off.1 as f64 + 8.0);
            widest = widest.max(r[0].max(r[1]));
        }
        // The windows did reach filters well over the unwidened one.
        assert!(widest > 1.4, "{widest}");
    }
}
