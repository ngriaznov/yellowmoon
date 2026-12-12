//! The apply through the render's geometry (`docs/37-object-removal.md` section 4.5, OR-07b).
//!
//! The analysis is made in **analysis pixels**: the photo frame at full resolution, no crop, no turn, no lens character. A render
//! (a viewer at a reduced scale, an export through the crop, the turn and the lens's bend) has its own pixels. This module carries
//! the maths of [`super`] across, in three steps that never change the maths themselves:
//!
//! 1. [`analysis_picture`] samples the node's input, which is in **render** pixels, into an analysis-pixel picture over the box the
//!    pieces read ([`super::PieceAnalysis::read_box`]);
//! 2. [`render_cluster`] runs [`super::reduce`] and [`super::render_piece`] (the oracle, unchanged) over that picture, piece by piece
//!    in the order given, and keeps the composed weight `W = 1 - prod(1 - w)` and the output;
//! 3. the output and `W` are carried back to the render's pixels: **one analysis pixel per render pixel at integer places is a plain
//!    copy**; a render pixel that covers several analysis pixels (a reduced viewer) takes the mean of an `n` by `n` set of taps over
//!    its footprint (`n = ceil(r)`, at most 8); anything else (a turn by an angle, a magnification) reads bilinearly.
//!
//! The result for a render pixel is the pair `(F, W)` the chain blends with the node's key `k`: `out = v + W k (F - v)`
//! ([`super::blend`]). **With the identity geometry ([`Unit`]) `F` is the oracle's output bit for bit where `W` is 1** and `W` is the
//! oracle's weight everywhere, so the scale-1 maths and its tests are the render's.
//!
//! Decisions (`docs/37` section 15, "OR-07b"): a source pixel outside the render's picture repeats the picture's edge (the crop's
//! edge: a source that is cropped away is not read); the key `k` is applied once, by the chain, to the composed weight; two pieces
//! that overlap compose in the order given, and are carried back as one `(F, W)` pair.

use super::{
    Base, CELL_BAND, CELL_HOLE, OffsetField, Picture, PieceAnalysis, RemovalMask, Render, Window,
    reduce, render_piece,
};

/// The map between the render's pixels and the analysis's: both place a pixel's centre at its integer coordinates.
pub trait Geometry: Sync {
    /// The analysis place of the render's place `(x, y)`.
    fn to_analysis(&self, x: f64, y: f64) -> (f64, f64);
    /// The render's place of the analysis place `(x, y)`; the inverse of [`Geometry::to_analysis`] over the photo.
    fn to_render(&self, x: f64, y: f64) -> (f64, f64);
    /// How many analysis pixels one render pixel spans along a side: 1 for an export at full size, 4 for a view at a quarter.
    fn analysis_per_render(&self) -> f64;
}

/// The identity: the render's pixels are the analysis's.
#[derive(Debug, Clone, Copy, Default)]
pub struct Unit;

impl Geometry for Unit {
    fn to_analysis(&self, x: f64, y: f64) -> (f64, f64) {
        (x, y)
    }
    fn to_render(&self, x: f64, y: f64) -> (f64, f64) {
        (x, y)
    }
    fn analysis_per_render(&self) -> f64 {
        1.0
    }
}

/// A coordinate within a millionth of a pixel of a whole number is that number (so a map that is a pixel copy on paper is one in
/// `f64`, whatever its last digits are).
fn snap(v: f64) -> f64 {
    let r = v.round();
    if (v - r).abs() < 1e-6 { r } else { v }
}

/// The node's input as an analysis-pixel picture over `window`: each analysis pixel reads the render's picture at its place, bilinearly
/// (**exactly the pixel at a whole place**), the picture's edge repeating.
#[must_use]
pub fn analysis_picture(window: Window, render: &Picture, geo: &dyn Geometry) -> Picture {
    Picture::from_fn(window, |x, y| {
        let (rx, ry) = geo.to_render(x as f64, y as f64);
        render.sample(snap(rx), snap(ry))
    })
}

/// The render pixels that an analysis box covers, grown by 2: the box of the pixels a cluster's output can be in. The edges are
/// followed (17 places a side), so a lens's bend is held.
#[must_use]
pub fn render_bounds(window: Window, geo: &dyn Geometry) -> Window {
    let (x0, y0) = (window.x as f64, window.y as f64);
    let (x1, y1) = ((window.x1() - 1) as f64, (window.y1() - 1) as f64);
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    let n = 16;
    for i in 0..=n {
        let t = f64::from(i) / f64::from(n);
        let (x, y) = (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t);
        for (px, py) in [(x, y0), (x, y1), (x0, y), (x1, y)] {
            let (rx, ry) = geo.to_render(px, py);
            lo = [lo[0].min(rx), lo[1].min(ry)];
            hi = [hi[0].max(rx), hi[1].max(ry)];
        }
    }
    let g = 2;
    let (ax, ay) = (lo[0].floor() as i64 - g, lo[1].floor() as i64 - g);
    let (bx, by) = (hi[0].ceil() as i64 + g, hi[1].ceil() as i64 + g);
    Window::new(
        ax,
        ay,
        (bx - ax + 1).max(1) as usize,
        (by - ay + 1).max(1) as usize,
    )
}

/// How far a reduced render's hole is widened, in analysis pixels, for `r` analysis pixels per render pixel (`docs/37` section 15,
/// OR-07c): the reach of the reduction that made the render's picture. A render pixel is the mean of an `r` by `r` block of the
/// photo, so every block that touches `H` holds some of the mark (up to `r` from `H`), and the analysis picture reads that blur
/// bilinearly (up to `r` more from the middle of the block, half a block on, so `1.5 r`); one pixel more covers the resampling.
#[must_use]
pub fn reduction_reach_px(r: f64) -> i64 {
    if r > 1.0 + 1e-9 {
        (1.5 * r).ceil() as i64 + 1
    } else {
        0
    }
}

/// `piece` with its hole widened by `reach_px` analysis pixels (the reach of a reduced render's filter, [`reduction_reach_px`]), so that
/// a render pixel that holds any of the mark is inside the hole, not in the ramp.
///
/// The widened `H` is the pixels within `reach_px` of `H`; the band beyond it is `band_px` wide, so the ramp lies outside as before.
/// The base is the piece's own: a Heal's and a Fill's offsets repeat the nearest pixel's, a Fill's content is the same grid (sampled
/// with its edge repeating). The rim samples and the tone grid are made again for the new outline. Clipped to `frame`.
///
/// The reach is cut down one pixel at a time until no source of the widened hole falls inside it, in `frame`'s outside or in a place
/// `excluded` names; `None` when no reach above 0 is allowed (the piece is then run as it is).
#[must_use]
pub fn widen_piece(
    piece: &PieceAnalysis,
    reach_px: i64,
    band_px: f64,
    frame: Window,
    band_radius_px: f64,
    excluded: &dyn Fn(i64, i64) -> bool,
) -> Option<PieceAnalysis> {
    (1..=reach_px)
        .rev()
        .find_map(|reach| try_widen(piece, reach, band_px, frame, band_radius_px, excluded))
}

fn try_widen(
    piece: &PieceAnalysis,
    reach: i64,
    band_px: f64,
    frame: Window,
    band_radius_px: f64,
    excluded: &dyn Fn(i64, i64) -> bool,
) -> Option<PieceAnalysis> {
    let band = band_px.max(0.0).ceil();
    let g = reach + band as i64 + 1;
    let old = piece.mask.window;
    // The distance to the original `H`, over the box grown by what the widened mask can reach.
    let (x0, y0) = ((old.x - g).max(frame.x), (old.y - g).max(frame.y));
    let (x1, y1) = (
        (old.x1() + g).min(frame.x1()),
        (old.y1() + g).min(frame.y1()),
    );
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let big = Window::new(x0, y0, (x1 - x0) as usize, (y1 - y0) as usize);
    let holes =
        RemovalMask::from_fn(big, |x, y| u8::from(piece.mask.in_hole(x, y)) * CELL_HOLE).ok()?;
    let reach_f = reach as f64;
    let cell_at = |x: i64, y: i64| -> u8 {
        let d = holes
            .window
            .index(x, y)
            .map_or(f64::INFINITY, |i| f64::from(holes.dist[i]));
        if d <= reach_f {
            CELL_HOLE
        } else if d <= reach_f + band {
            CELL_BAND
        } else {
            0
        }
    };
    // The box of what is set.
    let (mut bx0, mut by0, mut bx1, mut by1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
    for y in big.y..big.y1() {
        for x in big.x..big.x1() {
            if cell_at(x, y) != 0 {
                bx0 = bx0.min(x);
                by0 = by0.min(y);
                bx1 = bx1.max(x + 1);
                by1 = by1.max(y + 1);
            }
        }
    }
    if bx1 <= bx0 {
        return None;
    }
    let window = Window::new(bx0, by0, (bx1 - bx0) as usize, (by1 - by0) as usize);
    let mask = RemovalMask::from_fn(window, cell_at).ok()?;
    // A pixel of the old `H_d` keeps its offset; a new one takes the offset of the nearest pixel of the old `H_d` (the first found, in
    // growing squares, the closest of a square by distance and then reading order).
    let reach_box = reach + band as i64 + 1;
    let nearest = |o: &OffsetField, x: i64, y: i64| {
        if piece.mask.in_filled(x, y) {
            return o.get(x, y);
        }
        for d in 1..=reach_box {
            let mut best: Option<(i64, i64, i64)> = None;
            for yy in y - d..=y + d {
                let edge = yy == y - d || yy == y + d;
                let step = if edge { 1 } else { 2 * d };
                let mut xx = x - d;
                while xx <= x + d {
                    if piece.mask.in_filled(xx, yy) {
                        let q = (xx - x).pow(2) + (yy - y).pow(2);
                        if best.is_none_or(|b| q < b.0) {
                            best = Some((q, xx, yy));
                        }
                    }
                    xx += step;
                }
            }
            if let Some((_, xx, yy)) = best {
                return o.get(xx, yy);
            }
        }
        [0, 0]
    };
    let extend = |o: &OffsetField| OffsetField::from_fn(window, |x, y| nearest(o, x, y));
    let base = match &piece.base {
        Base::Heal { offsets } => Base::Heal {
            offsets: extend(offsets),
        },
        Base::Diffuse { offsets } => Base::Diffuse {
            offsets: extend(offsets),
        },
        Base::Fill { content, offsets } => Base::Fill {
            content: content.clone(),
            offsets: offsets.as_ref().map(extend),
        },
    };
    if let Some(offsets) = match &base {
        Base::Heal { offsets } | Base::Diffuse { offsets } => Some(offsets),
        Base::Fill { offsets, .. } => offsets.as_ref(),
    } {
        for y in window.y..window.y1() {
            for x in window.x..window.x1() {
                if !mask.in_filled(x, y) {
                    continue;
                }
                let o = offsets.get(x, y);
                let (sx, sy) = (x + i64::from(o[0]), y + i64::from(o[1]));
                if !frame.contains(sx, sy) || mask.in_filled(sx, sy) || excluded(sx, sy) {
                    return None;
                }
            }
        }
    }
    PieceAnalysis::build(mask, base, frame, band_radius_px, excluded).ok()
}

/// One piece of a cluster with what its removal gives the maths.
#[derive(Debug, Clone, Copy)]
pub struct PieceRun<'a> {
    /// The piece, its base already made (a diffusion path's [`super::Base::Fill`]).
    pub piece: &'a PieceAnalysis,
    /// The width of the edge ramp in analysis pixels (`Piece::edge_px` of OR-05 with the 1.5 output pixel floor).
    pub edge_px: f64,
    /// The removal's noise seed.
    pub seed: u32,
}

/// What a cluster makes for one render pixel: the fill `F` and the weight `W` (above 0).
pub type FillWeight = ([f64; 3], f64);

/// The analysis-space result of a cluster: the output with every piece applied, and the composed weight.
struct Made<'a> {
    input: &'a Picture,
    out: Picture,
    w: Vec<f64>,
}

impl Made<'_> {
    fn weight_at(&self, x: i64, y: i64) -> f64 {
        self.input.window.index(x, y).map_or(0.0, |i| self.w[i])
    }

    /// `(W, O, V)` at an analysis place by bilinear reads (the pixel itself at a whole place).
    fn bilinear(&self, x: f64, y: f64) -> (f64, [f64; 3], [f64; 3]) {
        let fx = x.floor();
        let fy = y.floor();
        let (tx, ty) = (x - fx, y - fy);
        let (ix, iy) = (fx as i64, fy as i64);
        let o = self.out.sample(x, y);
        let v = self.input.sample(x, y);
        let lerp = |a: f64, b: f64, t: f64| if t == 0.0 { a } else { a * (1.0 - t) + b * t };
        let w00 = self.weight_at(ix, iy);
        let w = if tx == 0.0 && ty == 0.0 {
            w00
        } else {
            let w10 = self.weight_at(ix + 1, iy);
            let w01 = self.weight_at(ix, iy + 1);
            let w11 = self.weight_at(ix + 1, iy + 1);
            lerp(lerp(w00, w10, tx), lerp(w01, w11, tx), ty)
        };
        (w, o, v)
    }

    /// `(W, O, V)` as the mean over `n` by `n` taps across the footprint of a render pixel whose centre is the analysis place `(x, y)`
    /// and whose side is `r` analysis pixels.
    fn footprint(&self, x: f64, y: f64, r: f64, n: usize) -> (f64, [f64; 3], [f64; 3]) {
        let (mut w, mut o, mut v) = (0.0, [0.0; 3], [0.0; 3]);
        for j in 0..n {
            for i in 0..n {
                let tx = x + ((i as f64 + 0.5) / n as f64 - 0.5) * r;
                let ty = y + ((j as f64 + 0.5) / n as f64 - 0.5) * r;
                let (px, py) = (tx.round() as i64, ty.round() as i64);
                w += self.weight_at(px, py);
                let oo = self.out.at_clamped(px, py);
                let vv = self.input.at_clamped(px, py);
                for c in 0..3 {
                    o[c] += oo[c];
                    v[c] += vv[c];
                }
            }
        }
        let k = (n * n) as f64;
        (
            w / k,
            [o[0] / k, o[1] / k, o[2] / k],
            [v[0] / k, v[1] / k, v[2] / k],
        )
    }
}

/// Runs a cluster of pieces, in the order given (each blends over the one before: the apply order of
/// `RemovalSet::pieces_for_apply`), and carries the result over `render_box`, in reading order.
///
/// `input` is [`analysis_picture`] over a box that holds every piece's [`PieceAnalysis::read_box`]; `render_v` is the node's input in
/// render pixels (it gives `F` its footing where the weight is below 1, and must cover `render_box`). A render pixel with no weight
/// is `None`: it is the input, exactly.
#[must_use]
pub fn render_cluster(
    runs: &[PieceRun<'_>],
    input: &Picture,
    render_v: &Picture,
    geo: &dyn Geometry,
    render_box: Window,
) -> Vec<Option<FillWeight>> {
    let mut made = Made {
        input,
        out: input.clone(),
        w: vec![0.0; input.window.len()],
    };
    for run in runs {
        let ctx = Render {
            v: input,
            texture: None,
            key: None,
            edge_px: run.edge_px,
            seed: run.seed,
        };
        let red = reduce(run.piece, &ctx);
        render_piece(run.piece, &red, &ctx, &mut made.out);
        let win = run.piece.mask.window;
        for y in win.y..win.y1() {
            for x in win.x..win.x1() {
                let w = run.piece.mask.weight(x, y, run.edge_px);
                if w > 0.0
                    && let Some(i) = input.window.index(x, y)
                {
                    made.w[i] = made.w[i] + w - made.w[i] * w;
                }
            }
        }
    }
    let r = geo.analysis_per_render();
    let taps = (r.ceil() as usize).clamp(1, 8);
    let mut out = Vec::with_capacity(render_box.len());
    for y in render_box.y..render_box.y1() {
        for x in render_box.x..render_box.x1() {
            let (qx, qy) = geo.to_analysis(x as f64, y as f64);
            let (qx, qy) = (snap(qx), snap(qy));
            let (w, o, v_est) = if r > 1.0 + 1e-9 {
                made.footprint(qx, qy, r, taps)
            } else {
                made.bilinear(qx, qy)
            };
            if w.is_nan() || w <= 0.0 {
                out.push(None);
                continue;
            }
            let f = if w >= 1.0 - 1e-9 {
                o
            } else if w > 1e-9 {
                let v = render_v.at_clamped(x, y);
                [
                    v[0] + (o[0] - v_est[0]) / w,
                    v[1] + (o[1] - v_est[1]) / w,
                    v[2] + (o[2] - v_est[2]) / w,
                ]
            } else {
                out.push(None);
                continue;
            };
            out.push(f.iter().all(|e| e.is_finite()).then_some((f, w.min(1.0))));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A quarter-size view: one render pixel spans four analysis pixels.
    struct Quarter;
    impl Geometry for Quarter {
        fn to_analysis(&self, x: f64, y: f64) -> (f64, f64) {
            (x * 4.0 + 1.5, y * 4.0 + 1.5)
        }
        fn to_render(&self, x: f64, y: f64) -> (f64, f64) {
            ((x - 1.5) / 4.0, (y - 1.5) / 4.0)
        }
        fn analysis_per_render(&self) -> f64 {
            4.0
        }
    }

    fn ramp(window: Window) -> Picture {
        Picture::from_fn(window, |x, y| [x as f64, y as f64, (x + 2 * y) as f64])
    }

    #[test]
    fn the_unit_geometry_samples_the_pictures_own_pixels() {
        let render = ramp(Window::new(0, 0, 40, 30));
        let window = Window::new(5, 6, 12, 9);
        let a = analysis_picture(window, &render, &Unit);
        for y in window.y..window.y1() {
            for x in window.x..window.x1() {
                assert_eq!(
                    a.sample(x as f64, y as f64),
                    render.sample(x as f64, y as f64)
                );
            }
        }
        // The box a cluster's output can be in is the box grown by 2.
        assert_eq!(render_bounds(window, &Unit), Window::new(3, 4, 16, 13));
    }

    #[test]
    fn a_reduced_geometry_reads_the_render_at_the_places_it_maps_to_and_bounds_do_not_grow() {
        let render = ramp(Window::new(0, 0, 20, 20));
        let window = Window::new(9, 9, 8, 8);
        let a = analysis_picture(window, &render, &Quarter);
        // Analysis pixel (9, 9) is render place (1.875, 1.875): between four render pixels of a linear ramp.
        let v = a.sample(9.0, 9.0);
        assert!(
            (v[0] - 1.875).abs() < 1e-9 && (v[1] - 1.875).abs() < 1e-9,
            "{v:?}"
        );
        let bounds = render_bounds(window, &Quarter);
        assert!(bounds.w <= window.w && bounds.h <= window.h, "{bounds:?}");
        // The whole analysis box is inside it.
        for (x, y) in [(9.0, 9.0), (16.0, 16.0), (9.0, 16.0)] {
            let (rx, ry) = Quarter.to_render(x, y);
            assert!(rx >= bounds.x as f64 && rx <= bounds.x1() as f64, "{rx}");
            assert!(ry >= bounds.y as f64 && ry <= bounds.y1() as f64, "{ry}");
        }
    }

    #[test]
    fn a_widened_piece_grows_its_hole_by_the_reach_keeps_its_offsets_and_never_copies_from_itself()
    {
        use crate::removal::double::heal_constant_piece;
        let frame = Window::new(0, 0, 400, 400);
        let piece =
            heal_constant_piece(frame, [100.0, 100.0], 3.0, 3.0, [30, 0], 3.0).expect("piece");
        let none = |_: i64, _: i64| false;
        let wide = widen_piece(&piece, 4, 3.0, frame, 3.0, &none).expect("widened");
        // `H` reaches 4 more, the band 3 beyond it.
        assert!(wide.mask.in_hole(107, 100) && !wide.mask.in_hole(108, 100));
        assert!(wide.mask.in_filled(110, 100) && !wide.mask.in_filled(111, 100));
        for y in wide.mask.window.y..wide.mask.window.y1() {
            for x in wide.mask.window.x..wide.mask.window.x1() {
                if wide.mask.in_filled(x, y) {
                    assert_eq!(wide.offsets().expect("offsets").get(x, y), [30, 0]);
                }
            }
        }
        // A reach whose hole would meet its own source is cut until it does not: the source is 30 pixels away.
        let cut = widen_piece(&piece, 40, 3.0, frame, 3.0, &none).expect("cut");
        let o = cut.offsets().expect("offsets");
        for y in cut.mask.window.y..cut.mask.window.y1() {
            for x in cut.mask.window.x..cut.mask.window.x1() {
                if cut.mask.in_filled(x, y) {
                    let s = (x + i64::from(o.get(x, y)[0]), y + i64::from(o.get(x, y)[1]));
                    assert!(!cut.mask.in_filled(s.0, s.1), "{x},{y} copies from {s:?}");
                }
            }
        }
        assert!(cut.mask.window.w < 60, "{:?}", cut.mask.window);
        // At a render that is not reduced there is no reach.
        assert_eq!(reduction_reach_px(1.0), 0);
        assert_eq!(reduction_reach_px(2.0), 4);
        assert_eq!(reduction_reach_px(4.0), 7);
        // Where every source is forbidden nothing can be widened.
        assert!(widen_piece(&piece, 4, 3.0, frame, 3.0, &|_, _| true).is_none());
    }

    #[test]
    fn a_place_within_a_millionth_of_a_whole_pixel_is_that_pixel() {
        assert_eq!(snap(3.000_000_4), 3.0);
        assert_eq!(snap(2.999_999_7), 3.0);
        assert!((snap(3.01) - 3.01).abs() < 1e-12);
    }
}
