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

use super::{Picture, PieceAnalysis, Render, Window, reduce, render_piece};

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
    fn a_place_within_a_millionth_of_a_whole_pixel_is_that_pixel() {
        assert_eq!(snap(3.000_000_4), 3.0);
        assert_eq!(snap(2.999_999_7), 3.0);
        assert!((snap(3.01) - 3.01).abs() < 1e-12);
    }
}
