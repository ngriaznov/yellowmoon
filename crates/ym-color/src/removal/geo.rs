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
/// `excluded` names; `None` when no reach above 0 is allowed (the piece is then run as it is). The largest allowed reach is found by
/// halving: a smaller reach has fewer pixels to fill, from the same sources, so what a reach allows, every smaller one allows. The
/// piece is the same as the one the cut-down loop made. `cancelled` is asked once a row.
///
/// # Errors
/// [`WidenCancelled`] when `cancelled` says so.
pub fn widen_piece(
    piece: &PieceAnalysis,
    reach_px: i64,
    band_px: f64,
    frame: Window,
    band_radius_px: f64,
    excluded: &dyn Fn(i64, i64) -> bool,
    cancelled: &dyn Fn() -> bool,
) -> Result<Option<PieceAnalysis>, WidenCancelled> {
    if reach_px < 1 {
        return Ok(None);
    }
    let Some(w) = Widener::new(
        &piece.mask,
        &piece.base,
        reach_px,
        band_px,
        frame,
        band_radius_px,
        cancelled,
    )?
    .map(|w| w.keeping(&piece.structure)) else {
        return Ok(None);
    };
    w.largest(reach_px, excluded, cancelled, |reach| {
        let made = w.make(reach, excluded, cancelled)?;
        // The grain's bound is the stored piece's (`docs/37` section 4.3).
        Ok(made.map(|a| PieceAnalysis {
            grain_share: piece.grain_share,
            ..a
        }))
    })
}

/// [`widen_piece`] for the parts of one piece that was searched in segments ([`RemovalMask::split_by`]; each a Heal). The **whole**
/// hole is widened as one, by the largest reach the whole allows, and each pixel goes to the part of the nearest pixel of the whole
/// `H_d`: the widened parts partition the widened hole, so a reduced view has no gap and no overlap at a cut. A part's rim leaves out
/// the other parts. `None` when no reach is allowed (the parts are then run as they are). The answer may hold more parts than were
/// given, when a part's widened share falls apart.
///
/// # Errors
/// [`WidenCancelled`] when `cancelled` says so.
pub fn widen_parts(
    parts: &[&PieceAnalysis],
    reach_px: i64,
    band_px: f64,
    frame: Window,
    band_radius_px: f64,
    excluded: &dyn Fn(i64, i64) -> bool,
    cancelled: &dyn Fn() -> bool,
) -> Result<Option<Vec<PieceAnalysis>>, WidenCancelled> {
    if reach_px < 1 {
        return Ok(None);
    }
    let masks: Vec<&RemovalMask> = parts.iter().map(|p| &p.mask).collect();
    let Some(mask) = RemovalMask::union(&masks) else {
        return Ok(None);
    };
    let owner = |x: i64, y: i64| parts.iter().position(|p| p.mask.in_filled(x, y));
    let offsets = OffsetField::from_fn(mask.window, |x, y| {
        owner(x, y)
            .and_then(|i| parts[i].offsets())
            .map_or([0, 0], |o| o.get(x, y))
    });
    let base = Base::Heal { offsets };
    let mut structure: Vec<[i32; 2]> = parts.iter().flat_map(|p| p.structure.clone()).collect();
    structure.sort_unstable_by_key(|q| (q[1], q[0]));
    structure.dedup();
    let Some(w) = Widener::new(
        &mask,
        &base,
        reach_px,
        band_px,
        frame,
        band_radius_px,
        cancelled,
    )?
    .map(|w| w.keeping(&structure)) else {
        return Ok(None);
    };
    let reach_box = |reach: i64| reach + w.band_px + 1;
    w.largest(reach_px, excluded, cancelled, |reach| {
        let Some((wide, base)) = w.widened(reach, excluded, cancelled)? else {
            return Ok(None);
        };
        let Some(all) = base_offsets(&base) else {
            return Ok(None);
        };
        let split = wide.split_by(|x, y| {
            w.nearest_px(reach_box(reach), x, y)
                .and_then(|(xx, yy)| owner(xx, yy))
                .unwrap_or(0)
        });
        let mut made = Vec::with_capacity(split.len());
        for (from, part) in split {
            if cancelled() {
                return Err(WidenCancelled);
            }
            let own = OffsetField::from_fn(part.window, |x, y| all.get(x, y));
            let others =
                |x: i64, y: i64| excluded(x, y) || (wide.in_filled(x, y) && !part.in_filled(x, y));
            let Ok(analysis) = PieceAnalysis::build(
                part.clone(),
                Base::Heal { offsets: own },
                frame,
                band_radius_px,
                &others,
            )
            .and_then(|a| a.without_structure(structure.clone(), frame, band_radius_px, &others)) else {
                return Ok(None);
            };
            // The grain's bound is that of the part this share of the widened hole belongs to.
            made.push(PieceAnalysis {
                grain_share: parts[from].grain_share,
                ..analysis
            });
        }
        Ok(Some(made))
    })
}

/// [`widen_piece`] was stopped by its `cancelled` check before it had an answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WidenCancelled;

/// The nearest pixel of `H_d` found for a pixel: `None` when there is none within reach.
type Nearest = Option<(i64, i64)>;

/// What the reaches of one [`widen_piece`] share: the distance to the hole over the largest box, and for each pixel the offset of the
/// nearest pixel of the piece's own `H_d` (made when it is first asked for).
struct Widener<'a> {
    /// The hole that is widened, and what it copies.
    mask: &'a RemovalMask,
    base: &'a Base,
    frame: Window,
    band: f64,
    band_px: i64,
    band_radius_px: f64,
    /// The structure pixels of the piece that is widened; its widened forms leave them out too.
    structure: &'a [[i32; 2]],
    /// The distance of each pixel of `grid` to the nearest pixel of `H`.
    holes: RemovalMask,
    /// The box the chessboard distance and the offsets are kept over: the largest widened box and the piece's own.
    grid: Window,
    /// The chessboard distance of each pixel of `grid` to the piece's `H_d` (a large number when there is none).
    ring: Vec<i32>,
    /// The nearest pixel of `H_d` of each pixel of `grid`, once it was asked for.
    nearest: std::cell::RefCell<Vec<Option<Nearest>>>,
    /// The offset every pixel of the piece's `H_d` has, when it is one.
    uniform: Option<[i16; 2]>,
}

impl<'a> Widener<'a> {
    /// What `make` gives at the largest reach, `reach_px` or less, that is allowed and that it can make.
    fn largest<T>(
        &self,
        reach_px: i64,
        excluded: &dyn Fn(i64, i64) -> bool,
        cancelled: &dyn Fn() -> bool,
        make: impl Fn(i64) -> Result<Option<T>, WidenCancelled>,
    ) -> Result<Option<T>, WidenCancelled> {
        // Whether a reach is allowed does not depend on how the reaches below it fare: a smaller reach has fewer pixels to fill, from
        // the same sources (`Widener::source_of` does not depend on the reach), and those sources are the nearer to being outside the
        // smaller hole. So the largest allowed reach is found by halving, and the pieces are made only from there down, as the search
        // that tried every reach in turn would have, until one is made.
        if !self.allowed(1, excluded, cancelled)? {
            return Ok(None);
        }
        let (mut lo, mut hi) = (1, reach_px);
        while lo < hi {
            let mid = (lo + hi + 1) / 2;
            if self.allowed(mid, excluded, cancelled)? {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        for reach in (1..=lo).rev() {
            if cancelled() {
                return Err(WidenCancelled);
            }
            if let Some(made) = make(reach)? {
                return Ok(Some(made));
            }
        }
        Ok(None)
    }

    /// The pieces this makes leave `structure` out of their rim bands.
    fn keeping(mut self, structure: &'a [[i32; 2]]) -> Self {
        self.structure = structure;
        self
    }

    fn new(
        mask: &'a RemovalMask,
        base: &'a Base,
        reach_px: i64,
        band_px: f64,
        frame: Window,
        band_radius_px: f64,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<Self>, WidenCancelled> {
        let band = band_px.max(0.0).ceil();
        let big = Self::big_box(mask, reach_px, band, frame);
        let Some(big) = big else { return Ok(None) };
        let holes = RemovalMask::from_fn(big, |x, y| u8::from(mask.in_hole(x, y)) * CELL_HOLE).ok();
        let Some(holes) = holes else { return Ok(None) };
        let old = mask.window;
        let (x0, y0) = (big.x.min(old.x), big.y.min(old.y));
        let (x1, y1) = (big.x1().max(old.x1()), big.y1().max(old.y1()));
        let grid = Window::new(x0, y0, (x1 - x0) as usize, (y1 - y0) as usize);
        // The chessboard distance to `H_d`, exactly, by two passes over the box.
        let far = i32::MAX / 2;
        let (w, h) = (grid.w, grid.h);
        let mut ring = vec![far; grid.len()];
        for y in 0..h {
            for x in 0..w {
                if mask.in_filled(grid.x + x as i64, grid.y + y as i64) {
                    ring[y * w + x] = 0;
                }
            }
        }
        for y in 0..h {
            if cancelled() {
                return Err(WidenCancelled);
            }
            for x in 0..w {
                let mut d = ring[y * w + x];
                if y > 0 {
                    d = d.min(ring[(y - 1) * w + x] + 1);
                    if x > 0 {
                        d = d.min(ring[(y - 1) * w + x - 1] + 1);
                    }
                    if x + 1 < w {
                        d = d.min(ring[(y - 1) * w + x + 1] + 1);
                    }
                }
                if x > 0 {
                    d = d.min(ring[y * w + x - 1] + 1);
                }
                ring[y * w + x] = d;
            }
        }
        for y in (0..h).rev() {
            if cancelled() {
                return Err(WidenCancelled);
            }
            for x in (0..w).rev() {
                let mut d = ring[y * w + x];
                if y + 1 < h {
                    d = d.min(ring[(y + 1) * w + x] + 1);
                    if x > 0 {
                        d = d.min(ring[(y + 1) * w + x - 1] + 1);
                    }
                    if x + 1 < w {
                        d = d.min(ring[(y + 1) * w + x + 1] + 1);
                    }
                }
                if x + 1 < w {
                    d = d.min(ring[y * w + x + 1] + 1);
                }
                ring[y * w + x] = d;
            }
        }
        let uniform = base_offsets(base).and_then(|o| {
            let mut found: Option<[i16; 2]> = None;
            for y in old.y..old.y1() {
                for x in old.x..old.x1() {
                    if !mask.in_filled(x, y) {
                        continue;
                    }
                    let v = o.get(x, y);
                    match found {
                        None => found = Some(v),
                        Some(f) if f != v => return None,
                        Some(_) => {}
                    }
                }
            }
            found
        });
        let len = grid.len();
        Ok(Some(Self {
            mask,
            base,
            frame,
            band,
            band_px: band as i64,
            band_radius_px,
            structure: &[],
            holes,
            grid,
            ring,
            nearest: std::cell::RefCell::new(vec![None; len]),
            uniform,
        }))
    }

    /// The box the widened mask can be in for `reach`, cut to the frame; `None` when nothing of it is in the frame.
    fn big_box(mask: &RemovalMask, reach: i64, band: f64, frame: Window) -> Option<Window> {
        let g = reach + band as i64 + 1;
        let old = mask.window;
        let (x0, y0) = ((old.x - g).max(frame.x), (old.y - g).max(frame.y));
        let (x1, y1) = (
            (old.x1() + g).min(frame.x1()),
            (old.y1() + g).min(frame.y1()),
        );
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        Some(Window::new(x0, y0, (x1 - x0) as usize, (y1 - y0) as usize))
    }

    /// The cell of the pixel in the mask widened by `reach`.
    fn cell_at(&self, reach: i64, x: i64, y: i64) -> u8 {
        let d = self
            .holes
            .window
            .index(x, y)
            .map_or(f64::INFINITY, |i| f64::from(self.holes.distances()[i]));
        if d <= reach as f64 {
            CELL_HOLE
        } else if d <= reach as f64 + self.band {
            CELL_BAND
        } else {
            0
        }
    }

    /// The pixel of the piece's `H_d` that a pixel of the widened hole goes with: itself when it is in `H_d`, else the nearest one, the
    /// first found in growing squares, the closest of a square by distance and then reading order; `None` when there is none within
    /// `reach_box`. Only the square at the pixel's chessboard distance is searched (the squares inside it hold no pixel of `H_d`).
    fn nearest_px(&self, reach_box: i64, x: i64, y: i64) -> Option<(i64, i64)> {
        let gi = self.grid.index(x, y)?;
        let d = i64::from(self.ring[gi]);
        if d == 0 {
            return Some((x, y));
        }
        if d > reach_box {
            return None;
        }
        if let Some(found) = self.nearest.borrow()[gi] {
            return found;
        }
        let w = self.mask.window;
        let mut best: Option<(i64, i64, i64)> = None;
        let (ya, yb) = ((y - d).max(w.y), (y + d).min(w.y1() - 1));
        for yy in ya..=yb {
            let edge = yy == y - d || yy == y + d;
            let mut look = |xx: i64| {
                if self.mask.in_filled(xx, yy) {
                    let q = (xx - x).pow(2) + (yy - y).pow(2);
                    if best.is_none_or(|b| q < b.0) {
                        best = Some((q, xx, yy));
                    }
                }
            };
            if edge {
                for xx in (x - d).max(w.x)..=(x + d).min(w.x1() - 1) {
                    look(xx);
                }
            } else {
                for xx in [x - d, x + d] {
                    look(xx);
                }
            }
        }
        let found = best.map(|(_, xx, yy)| (xx, yy));
        self.nearest.borrow_mut()[gi] = Some(found);
        found
    }

    /// The offset a pixel of the widened hole takes: that of [`Widener::nearest_px`], `[0, 0]` when there is none.
    fn source_of(&self, offsets: &OffsetField, reach_box: i64, x: i64, y: i64) -> [i16; 2] {
        // One offset on all of `H_d` needs no search (the pixels it is asked for are within `reach_box`).
        if let Some(u) = self.uniform
            && self
                .grid
                .index(x, y)
                .is_some_and(|i| i64::from(self.ring[i]) <= reach_box && self.ring[i] != 0)
        {
            return u;
        }
        self.nearest_px(reach_box, x, y)
            .map_or([0, 0], |(xx, yy)| offsets.get(xx, yy))
    }

    /// Whether every pixel of the hole widened by `reach` has a source that is in the frame, is not in a place `excluded` names and is
    /// not in the widened hole itself.
    fn allowed(
        &self,
        reach: i64,
        excluded: &dyn Fn(i64, i64) -> bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<bool, WidenCancelled> {
        let Some(offsets) = base_offsets(self.base) else {
            return Ok(true);
        };
        let Some(big) = Self::big_box(self.mask, reach, self.band, self.frame) else {
            return Ok(false);
        };
        let reach_box = reach + self.band_px + 1;
        for y in big.y..big.y1() {
            if cancelled() {
                return Err(WidenCancelled);
            }
            for x in big.x..big.x1() {
                if self.cell_at(reach, x, y) == 0 {
                    continue;
                }
                let o = self.source_of(offsets, reach_box, x, y);
                let (sx, sy) = (x + i64::from(o[0]), y + i64::from(o[1]));
                if !self.frame.contains(sx, sy)
                    || self.cell_at(reach, sx, sy) != 0
                    || excluded(sx, sy)
                {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// The piece with its hole widened by `reach`, `None` when the pieces of the widened mask cannot be made.
    fn make(
        &self,
        reach: i64,
        excluded: &dyn Fn(i64, i64) -> bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<PieceAnalysis>, WidenCancelled> {
        Ok(match self.widened(reach, excluded, cancelled)? {
            Some((mask, base)) => {
                PieceAnalysis::build(mask, base, self.frame, self.band_radius_px, excluded)
                    .and_then(|a| {
                        a.without_structure(
                            self.structure.to_vec(),
                            self.frame,
                            self.band_radius_px,
                            excluded,
                        )
                    })
                    .ok()
            }
            None => None,
        })
    }

    /// The mask and the base widened by `reach`, `None` when there is no such mask or a source of it is not allowed.
    fn widened(
        &self,
        reach: i64,
        excluded: &dyn Fn(i64, i64) -> bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<(RemovalMask, Base)>, WidenCancelled> {
        let Some(big) = Self::big_box(self.mask, reach, self.band, self.frame) else {
            return Ok(None);
        };
        // The box of what is set.
        let (mut bx0, mut by0, mut bx1, mut by1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
        for y in big.y..big.y1() {
            if cancelled() {
                return Err(WidenCancelled);
            }
            for x in big.x..big.x1() {
                if self.cell_at(reach, x, y) != 0 {
                    bx0 = bx0.min(x);
                    by0 = by0.min(y);
                    bx1 = bx1.max(x + 1);
                    by1 = by1.max(y + 1);
                }
            }
        }
        if bx1 <= bx0 {
            return Ok(None);
        }
        let window = Window::new(bx0, by0, (bx1 - bx0) as usize, (by1 - by0) as usize);
        let Ok(mask) = RemovalMask::from_fn(window, |x, y| self.cell_at(reach, x, y)) else {
            return Ok(None);
        };
        let reach_box = reach + self.band_px + 1;
        let stopped = std::cell::Cell::new(false);
        let extend = |o: &OffsetField| {
            OffsetField::from_fn(window, |x, y| {
                if x == window.x && cancelled() {
                    stopped.set(true);
                }
                if stopped.get() {
                    [0, 0]
                } else if self.mask.in_filled(x, y) {
                    o.get(x, y)
                } else {
                    self.source_of(o, reach_box, x, y)
                }
            })
        };
        let base = match self.base {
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
        if stopped.get() || cancelled() {
            return Err(WidenCancelled);
        }
        // `allowed` held for this reach, but the check is the original's and costs one pass over the mask.
        if let Some(offsets) = base_offsets(&base) {
            for y in window.y..window.y1() {
                for x in window.x..window.x1() {
                    if !mask.in_filled(x, y) {
                        continue;
                    }
                    let o = offsets.get(x, y);
                    let (sx, sy) = (x + i64::from(o[0]), y + i64::from(o[1]));
                    if !self.frame.contains(sx, sy) || mask.in_filled(sx, sy) || excluded(sx, sy) {
                        return Ok(None);
                    }
                }
            }
        }
        Ok(Some((mask, base)))
    }
}

fn base_offsets(base: &Base) -> Option<&OffsetField> {
    match base {
        Base::Heal { offsets } | Base::Diffuse { offsets } => Some(offsets),
        Base::Fill { offsets, .. } => offsets.as_ref(),
    }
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
    /// [`Render::unbounded_grain`].
    pub unbounded_grain: bool,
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
    // A check that never says stop always gives the values.
    render_cluster_unless(runs, input, render_v, geo, render_box, &|| false).unwrap_or_default()
}

/// [`render_cluster`] that gives up: `cancelled` is asked before and after the reduction and the apply of each piece, and
/// once a row of the render, and `None` is the answer once it says so.
#[must_use]
pub fn render_cluster_unless(
    runs: &[PieceRun<'_>],
    input: &Picture,
    render_v: &Picture,
    geo: &dyn Geometry,
    render_box: Window,
    cancelled: &dyn Fn() -> bool,
) -> Option<Vec<Option<FillWeight>>> {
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
            unbounded_grain: run.unbounded_grain,
        };
        if cancelled() {
            return None;
        }
        let red = reduce(run.piece, &ctx);
        if cancelled() {
            return None;
        }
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
        if cancelled() {
            return None;
        }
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
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// The search as it was before OR-F2: every reach from the largest down is tried in full. The oracle of the exactness tests.
    fn widen_piece_reference(
        piece: &PieceAnalysis,
        reach_px: i64,
        band_px: f64,
        frame: Window,
        band_radius_px: f64,
        excluded: &dyn Fn(i64, i64) -> bool,
    ) -> Option<PieceAnalysis> {
        (1..=reach_px).rev().find_map(|reach| {
            try_widen_reference(piece, reach, band_px, frame, band_radius_px, excluded)
        })
    }

    fn try_widen_reference(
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
            RemovalMask::from_fn(big, |x, y| u8::from(piece.mask.in_hole(x, y)) * CELL_HOLE)
                .ok()?;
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
        let built = PieceAnalysis::build(mask, base, frame, band_radius_px, excluded).ok();
        built.map(|a| PieceAnalysis {
            grain_share: piece.grain_share,
            ..a
        })
    }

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
        let wide = widen_piece(&piece, 4, 3.0, frame, 3.0, &none, &|| false)
            .expect("not stopped")
            .expect("widened");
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
        let cut = widen_piece(&piece, 40, 3.0, frame, 3.0, &none, &|| false)
            .expect("not stopped")
            .expect("cut");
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
        assert_eq!(
            widen_piece(&piece, 4, 3.0, frame, 3.0, &|_, _| true, &|| false).map(|o| o.is_none()),
            Ok(true)
        );
    }

    /// A small deterministic generator for the cases below.
    struct Cases(u64);
    impl Cases {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn upto(&mut self, n: u64) -> i64 {
            (self.next() % n) as i64
        }
        fn between(&mut self, a: i64, b: i64) -> i64 {
            a + self.upto((b - a + 1) as u64)
        }
    }

    /// A piece of one of the four bases, one or two discs, with offsets that are one value or vary, anywhere in a small frame (its edges
    /// included).
    fn generated_piece(c: &mut Cases, frame: Window) -> PieceAnalysis {
        use crate::removal::double::disc_mask;
        let band = c.between(1, 6) as f64;
        let discs = c.between(1, 2);
        let mut parts = Vec::new();
        for _ in 0..discs {
            let r = c.between(2, 12) as f64;
            let cx = c.between(0, frame.w as i64 - 1) as f64;
            let cy = c.between(0, frame.h as i64 - 1) as f64;
            parts.push((cx, cy, r));
        }
        if discs == 2 {
            // The second disc touches the first, so the piece stays one.
            let (x, y, r) = parts[0];
            let (_, _, r2) = parts[1];
            parts[1] = (x + r * 0.8, y + r2 * 0.5, r2);
        }
        let lo = |v: fn(&(f64, f64, f64)) -> f64| {
            parts
                .iter()
                .map(|p| v(p) - p.2 - band)
                .fold(f64::INFINITY, f64::min)
        };
        let hi = |v: fn(&(f64, f64, f64)) -> f64| {
            parts
                .iter()
                .map(|p| v(p) + p.2 + band)
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let (x0, y0) = (
            (lo(|p| p.0).floor() as i64 - 1).max(frame.x),
            (lo(|p| p.1).floor() as i64 - 1).max(frame.y),
        );
        let (x1, y1) = (
            (hi(|p| p.0).ceil() as i64 + 1).min(frame.x1() - 1),
            (hi(|p| p.1).ceil() as i64 + 1).min(frame.y1() - 1),
        );
        let window = Window::new(x0, y0, (x1 - x0 + 1) as usize, (y1 - y0 + 1) as usize);
        let masks: Vec<_> = parts
            .iter()
            .map(|&(x, y, r)| disc_mask(window, [x, y], r, band).expect("mask"))
            .collect();
        let mask = RemovalMask::from_fn(window, |x, y| {
            masks.iter().map(|m| m.cell(x, y)).max().unwrap_or(0)
        })
        .expect("mask");
        let (bx, by) = (c.between(-60, 60) as i16, c.between(-40, 40) as i16);
        let varies = c.upto(2) == 1;
        let offsets = OffsetField::from_fn(window, |x, y| {
            if varies {
                [
                    bx + ((x * 7 + y * 3) % 5) as i16 - 2,
                    by + ((x + y * 5) % 3) as i16,
                ]
            } else {
                [bx, by]
            }
        });
        let base = match c.upto(4) {
            0 => Base::Heal { offsets },
            1 => Base::Diffuse { offsets },
            2 => Base::Fill {
                content: crate::removal::ContentGrid::new(
                    [0.0, 0.0],
                    [4.0, 4.0],
                    4,
                    4,
                    vec![0.1; 48],
                )
                .expect("content"),
                offsets: Some(offsets),
            },
            _ => Base::Fill {
                content: crate::removal::ContentGrid::new(
                    [0.0, 0.0],
                    [4.0, 4.0],
                    4,
                    4,
                    vec![0.2; 48],
                )
                .expect("content"),
                offsets: None,
            },
        };
        PieceAnalysis::build(mask, base, frame, 3.0, &|_, _| false).expect("piece")
    }

    /// The search that stops at the largest allowed reach gives what the search that tried every reach gave, to the last cell of the
    /// mask, the offsets, the rim and the tone grid.
    #[test]
    fn the_widening_is_the_one_that_tried_every_reach() {
        let frame = Window::new(0, 0, 150, 110);
        let mut c = Cases(0x9E37_79B9_7F4A_7C15);
        let (mut widened, mut refused, mut cut) = (0, 0, 0);
        for case in 0..220 {
            let piece = generated_piece(&mut c, frame);
            let reach = c.between(1, 26);
            let band = c.between(0, 12) as f64 / 2.0 + if c.upto(3) == 0 { 8.0 } else { 0.0 };
            // Where the neighbours' holes are: a disc near the piece, scattered pixels, everything or nothing.
            let kind = c.upto(5);
            let (nx, ny, nr) = (c.between(0, 149), c.between(0, 109), c.between(4, 30));
            let salt = c.next();
            let excluded = move |x: i64, y: i64| match kind {
                0 => false,
                1 => (x - nx).pow(2) + (y - ny).pow(2) <= nr * nr,
                2 => {
                    let h = (x as u64)
                        .wrapping_mul(31)
                        .wrapping_add(y as u64)
                        .wrapping_mul(salt | 1);
                    (h >> 7).is_multiple_of(97)
                }
                3 => x > nx,
                _ => true,
            };
            let old = widen_piece_reference(&piece, reach, band, frame, 3.0, &excluded);
            let new = widen_piece(&piece, reach, band, frame, 3.0, &excluded, &|| false)
                .expect("not stopped");
            assert!(
                old == new,
                "case {case}: reach {reach}, band {band}, excluded kind {kind}: the widened pieces differ"
            );
            match &new {
                None => refused += 1,
                Some(w) => {
                    widened += 1;
                    let (o, n) = (piece.mask.window, w.mask.window);
                    if n.w < o.w + 2 * reach as usize {
                        cut += 1;
                    }
                }
            }
        }
        assert!(
            widened >= 40 && refused >= 15 && cut >= 10,
            "{widened} widened, {refused} refused, {cut} cut"
        );
    }

    /// A long slanting line in parts: at the reaches of the reduced views (1/2, 1/4, a thumbnail) the widened parts cover what the
    /// unsplit line widened by the same reach covers, each pixel once, so no gap or line is left at a cut.
    #[test]
    fn widened_parts_partition_the_widened_line() {
        let frame = Window::new(0, 0, 900, 900);
        let window = Window::new(100, 500, 600, 140);
        let inside = |x: i64, y: i64| {
            let along = x - 110;
            (0..580).contains(&along) && (y - 510 - along / 6).abs() <= 2
        };
        let mask = RemovalMask::from_fn(window, |x, y| {
            if inside(x, y) {
                CELL_HOLE
            } else if (-3..=3).any(|d| inside(x, y + d) || inside(x + d, y)) {
                CELL_BAND
            } else {
                0
            }
        })
        .expect("mask");
        // Three parts with different sources, all above the line and clear of it.
        let offset = |part: usize| [[0i16, -300], [7, -340], [-9, -320]][part];
        let split = mask.split_by(|x, _| ((x - 100) / 200).clamp(0, 2) as usize);
        let parts: Vec<PieceAnalysis> = split
            .iter()
            .map(|(k, own)| {
                let offsets = OffsetField::constant(own.window, offset(*k));
                PieceAnalysis::build(own.clone(), Base::Heal { offsets }, frame, 6.0, &|x, y| {
                    mask.in_filled(x, y) && !own.in_filled(x, y)
                })
                .expect("part")
            })
            .collect();
        let whole = PieceAnalysis::build(
            mask.clone(),
            Base::Heal {
                offsets: OffsetField::constant(window, offset(0)),
            },
            frame,
            6.0,
            &|_, _| false,
        )
        .expect("whole");
        let parts: Vec<PieceAnalysis> = parts
            .into_iter()
            .enumerate()
            .map(|(i, p)| PieceAnalysis {
                grain_share: 0.25 * (i + 1) as f64,
                ..p
            })
            .collect();
        let originals: Vec<&PieceAnalysis> = parts.iter().collect();
        // The reaches and ramps of renders 2, 4 and 40 analysis pixels to a pixel.
        for r in [2.0, 4.0, 40.0f64] {
            let reach = reduction_reach_px(r);
            let band = 1.5 * r;
            let excluded = |x: i64, y: i64| mask.in_filled(x, y);
            let one = widen_piece(&whole, reach, band, frame, 6.0, &excluded, &|| false)
                .expect("not stopped")
                .expect("widened");
            let wide = widen_parts(&originals, reach, band, frame, 6.0, &excluded, &|| false)
                .expect("not stopped")
                .expect("widened");
            assert!(wide.len() >= 3);
            // Each widened part has the share of the part it grew from: the one that holds its middle columns.
            for w in &wide {
                let held = parts
                    .iter()
                    .max_by_key(|p| {
                        let m = w.mask.window;
                        (m.y..m.y1())
                            .flat_map(|y| (m.x..m.x1()).map(move |x| (x, y)))
                            .filter(|&(x, y)| w.mask.in_filled(x, y) && p.mask.in_filled(x, y))
                            .count()
                    })
                    .expect("a part");
                assert_eq!(w.grain_share, held.grain_share, "r {r}");
            }
            let w = one.mask.window;
            for y in w.y - 2..w.y1() + 2 {
                for x in w.x - 2..w.x1() + 2 {
                    let holders: Vec<&PieceAnalysis> =
                        wide.iter().filter(|p| p.mask.in_filled(x, y)).collect();
                    assert_eq!(
                        holders.len(),
                        usize::from(one.mask.in_filled(x, y)),
                        "r {r}: ({x}, {y})"
                    );
                    if let Some(p) = holders.first() {
                        assert_eq!(p.mask.cell(x, y), one.mask.cell(x, y), "r {r}: ({x}, {y})");
                        assert_eq!(
                            p.mask.weight(x, y, band).to_bits(),
                            one.mask.weight(x, y, band).to_bits(),
                            "r {r}: ({x}, {y})"
                        );
                    }
                }
            }
        }
    }

    /// The node thumbnails are drawn 160 pixels across, so a 61 MP photo has 59 analysis pixels to a render pixel: every hole is widened by
    /// up to `reduction_reach_px(59)` = 90 pixels with a ramp of 89. A heal copies from a place a neighbour's heal covers for any
    /// reach above 3, so the search used to build the whole widened field for each reach from the largest down (a
    /// growing-square search for every pixel of it), 86 times, and nothing could stop it: the foreground worker spent minutes in one
    /// thumbnail.
    fn thumbnail_case() -> (
        PieceAnalysis,
        Window,
        i64,
        f64,
        impl Fn(i64, i64) -> bool + Copy,
    ) {
        thumbnail_case_of(Window::new(0, 0, 9504, 6336), 59.4, 4556)
    }

    /// A photo of `frame`'s size drawn `per_render` analysis pixels to a render pixel, with a neighbour's hole at `neighbour_x`.
    fn thumbnail_case_of(
        frame: Window,
        per_render: f64,
        neighbour_x: i64,
    ) -> (
        PieceAnalysis,
        Window,
        i64,
        f64,
        impl Fn(i64, i64) -> bool + Copy,
    ) {
        use crate::removal::double::heal_constant_piece;
        let reach = reduction_reach_px(per_render);
        let band = 1.5 * per_render;
        let piece = heal_constant_piece(frame, [4000.0, 3000.0], 60.0, 12.0, [400, 0], 12.0)
            .expect("piece");
        // The neighbour's heal sits just outside the source of the hole as it is.
        let neighbour = move |x: i64, y: i64| (x - neighbour_x).pow(2) + (y - 3000).pow(2) <= 9;
        (piece, frame, reach, band, neighbour)
    }

    #[test]
    fn widening_at_a_thumbnail_scale_next_to_other_heals_is_quick_and_can_be_stopped() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::{Duration, Instant};
        let (piece, frame, reach, band, neighbour) = thumbnail_case();
        let run = move |refused: bool, stop: Option<Arc<AtomicBool>>| {
            let (tx, rx) = std::sync::mpsc::channel();
            let piece = piece.clone();
            std::thread::spawn(move || {
                let t = Instant::now();
                let cancelled = || stop.as_ref().is_some_and(|s| s.load(Ordering::SeqCst));
                let r = widen_piece(
                    &piece,
                    reach,
                    band,
                    frame,
                    12.0,
                    &move |x, y| refused || neighbour(x, y),
                    &cancelled,
                );
                let _ = tx.send((t.elapsed(), r.map(|o| o.map(|w| w.mask.window))));
            });
            rx.recv_timeout(Duration::from_secs(120))
                .expect("the widening did not end in two minutes")
        };
        let (took, widened) = run(false, None);
        eprintln!("a neighbour near the source: {took:?} {widened:?}");
        let window = widened.expect("not stopped").expect("widened");
        // The largest reach whose sources stay clear of the neighbour is a few pixels (the hole is 60 wide, the ramp 90): far less than
        // the 90 that was asked.
        assert!(
            (2 * (60 + 90)..2 * (60 + 90 + 12)).contains(&window.w),
            "{window:?}"
        );
        assert!(took < Duration::from_secs(10), "a widening took {took:?}");
        let (took, widened) = run(true, None);
        eprintln!("every source refused: {took:?} {widened:?}");
        assert_eq!(
            widened,
            Ok(None),
            "no source is allowed, so nothing is widened"
        );
        assert!(
            took < Duration::from_secs(10),
            "every source refused took {took:?}"
        );
        let (_, widened) = run(false, Some(Arc::new(AtomicBool::new(true))));
        assert_eq!(widened, Err(WidenCancelled), "a stop ends the search");
    }

    /// The same cases through the search as it was and through the one that replaced it: how long each took (a measurement, not a check;
    /// the old search takes minutes at 61 MP).
    #[test]
    #[ignore = "a measurement of the search before OR-F2"]
    fn the_search_before_took_this_long() {
        use std::time::{Duration, Instant};
        let cases = [
            (
                "24 MP",
                Window::new(0, 0, 6000, 4000),
                6000.0 / 160.0,
                4400 + 126,
            ),
            ("61 MP", Window::new(0, 0, 9504, 6336), 9504.0 / 160.0, 4556),
        ];
        for (name, frame, per_render, nx) in cases {
            let (piece, frame, reach, band, neighbour) = thumbnail_case_of(frame, per_render, nx);
            let t = Instant::now();
            let new = widen_piece(&piece, reach, band, frame, 12.0, &neighbour, &|| false);
            eprintln!(
                "{name}, reach {reach}, ramp {band:.0}: now {:?} {:?}",
                t.elapsed(),
                new.map(|w| w.map(|w| w.mask.window))
            );
            if std::env::var("YM_OLD_SEARCH").as_deref() != Ok("1") {
                continue;
            }
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let t = Instant::now();
                let r = widen_piece_reference(&piece, reach, band, frame, 12.0, &neighbour);
                let _ = tx.send((t.elapsed(), r.map(|w| w.mask.window)));
            });
            match rx.recv_timeout(Duration::from_secs(1800)) {
                Ok((took, window)) => eprintln!("{name}: before {took:?} {window:?}"),
                Err(_) => eprintln!("{name}: before over half an hour"),
            }
        }
    }

    #[test]
    fn a_cluster_given_up_at_any_check_answers_nothing_and_one_carried_through_the_same_values() {
        use crate::removal::double::heal_constant_piece;
        use std::cell::Cell;
        let frame = Window::new(0, 0, 200, 160);
        let piece =
            heal_constant_piece(frame, [90.0, 80.0], 9.0, 4.0, [40, 0], 4.0).expect("piece");
        let data = (0..frame.len())
            .map(|i| {
                [
                    0.3 + (i % 7) as f64 * 0.01,
                    0.35,
                    0.4 + (i % 5) as f64 * 0.01,
                ]
            })
            .collect();
        let input = Picture::new(frame, data).expect("picture");
        let runs = [PieceRun {
            piece: &piece,
            edge_px: 3.0,
            seed: 1,
            unbounded_grain: false,
        }];
        let out = Window::new(70, 60, 40, 40);
        let whole = render_cluster(&runs, &input, &input, &Unit, out);
        let asked = Cell::new(0usize);
        let counted = render_cluster_unless(&runs, &input, &input, &Unit, out, &|| {
            asked.set(asked.get() + 1);
            false
        });
        assert_eq!(counted.as_ref(), Some(&whole));
        // Before and after the reduction, and once a row.
        assert_eq!(asked.get(), 2 + out.h);
        for stop_at in [1, 2, 3, asked.get()] {
            let calls = Cell::new(0usize);
            let got = render_cluster_unless(&runs, &input, &input, &Unit, out, &|| {
                calls.set(calls.get() + 1);
                calls.get() >= stop_at
            });
            assert_eq!(got, None, "stopped at check {stop_at}");
            assert_eq!(calls.get(), stop_at, "nothing goes on after the stop");
        }
    }

    #[test]
    fn a_place_within_a_millionth_of_a_whole_pixel_is_that_pixel() {
        assert_eq!(snap(3.000_000_4), 3.0);
        assert_eq!(snap(2.999_999_7), 3.0);
        assert!((snap(3.01) - 3.01).abs() < 1e-12);
    }
}
