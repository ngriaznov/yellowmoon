//! The holes of a removal and the Auto rule (task OR-05; `docs/37` sections 2.2 to 2.4, 3.1, 3.2 and 6.2).
//!
//! # What it makes
//!
//! From a [`Selection`] (a Brush's strokes, an Object mask, a Spot) and the [`HoleSettings`] (Grow and Edge) on
//! a photo frame of `width x height` pixels (**the analysis resolution**: the photo at full resolution, section
//! 3.2), [`build_hole`] makes a [`Hole`]:
//!
//! 1. the selection's raster **at that resolution**: a Brush is drawn from its vectors on the analysis grid (not
//!    enlarged from the 2048 px plane of an ordinary Brush row), an Object mask is resampled from its own
//!    raster over its box, a Spot is a disc;
//! 2. **Grow** by `grow / 100 * GROW_MAX * L` pixels (`L` the long edge; `GROW_MAX` is the mask Grow's 1 %);
//! 3. **the threshold [`HOLE_THRESHOLD`]** (0.5) gives `H`, and **islands are filled solid** (a background
//!    region that does not touch the photo's edge or the window's);
//! 4. **the pieces**: the connected pieces of `H` (8-connected), each with its thickness `t`, its length and its
//!    **edge band** `b = min(0.005, 0.5 t) L`; `H_d` is the union of the pieces grown by their bands.
//!
//! [`choose`] then gives the method of each piece (the Auto rule of section 2.3, or a forced Heal or Fill) and
//! [`check_limits`] the states of the hole limits (section 6.2).
//!
//! # The measures (`docs/37` section 15)
//!
//! * **Pixels.** The pixel `(x, y)` has its centre at `(x + 0.5, y + 0.5)` and the photo frame is
//!   `[0, width] x [0, height]`, as the Brush's raster has it.
//! * **Thickness `t`.** `t = 2 m - 1` pixels, where `m` is the largest, over the pixels of the piece, of the
//!   exact Euclidean distance (between pixel centres) from the pixel to the nearest pixel that is not in the
//!   piece: twice the radius of the largest inscribed circle, less the half pixel that lies between the last
//!   pixel inside and the first outside. A band of odd width `w` pixels has `t = w` exactly; an even band is one
//!   pixel under; a pixel disc is up to about two pixels under its diameter. So **`t` is within two pixels of
//!   the shape's true thickness**, which is `2 / L` of the long edge (at 24 MP and over, 0.0003 `L`), and it is
//!   the same number at every scale to that. The photo's edge is **not** an outside: a hole cut by the edge of the
//!   photo is as thick as it would be if the photo went on. The distance is exact (Felzenszwalb and Huttenlocher's
//!   squared transform on integers in `f64`), so it does not depend on a threshold or an order. `t / L` is the
//!   scale-stable number the rule reads.
//! * **Length.** `max(t, area / t)` pixels: the area over the thickness, which is the length of a band or a
//!   wire along its path, and is never under the thickness (a blob has length `t`).
//! * **Grow** is Euclidean: a pixel joins the hole when a hole pixel centre is within the radius, and (for a
//!   negative Grow) stays only when no outside pixel centre is within it. It is isotropic and takes a real
//!   radius, so it has no rounding to whole pixels and gives the same shape at every scale (the mask's Grow is a
//!   square window of whole pixels; the removal's is not).
//! * **A hard Brush's hole is its stroke shrunk by between half a pixel and one and a half**: a stamp's weight is
//!   0.5 half a pixel inside its radius, and the stamps are `0.15 D` apart along the path, so the stroke's edge
//!   ripples by up to a pixel (`ym_color::mask_raster::draw_strokes`). A stroke of diameter `D` pixels has
//!   `t` between `D - 3` and `D - 1`. A Spot's hole is the pixels whose centres are within the radius.
//!
//! The Auto rule and every constant are named below, with the section of `docs/37` they come from. They are
//! *starting* values; OR-08 and OR-19 check them, and a change moves `REMOVAL_RULES_VERSION`.

use ym_color::mask_raster::{
    Area, GROW_MAX, PLANE_ONE, SHRINK_BOX_FROM, SHRINK_BOX_MAX, SourcePlane, Stroke, draw_strokes,
    resample_at,
};

// ---------------------------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------------------------

/// The hole is where the selection is at least this (`docs/37` section 2.2).
pub const HOLE_THRESHOLD: f64 = 0.5;
/// **Thin**: a piece of thickness up to this fraction of the long edge is healed, whatever its length (section 2.3
/// rule 1: dust, hairs, wires, scratches).
pub const AUTO_THIN_MAX: f64 = 0.004;
/// **Small**: a piece up to this fraction is healed, in short pieces along its length (rule 2).
pub const AUTO_SMALL_MAX: f64 = 0.010;
/// **On skin**: a piece mostly inside the skin mask and up to this fraction is healed, from skin (rule 3).
pub const AUTO_SKIN_MAX: f64 = 0.020;
/// **A line**: a thin or small piece at least this many times as long as it is thick (wires, scratches, hairs). On a face's skin
/// only a line is filled for what is round it; any other piece there is healed (section 2.3 rule 0).
pub const AUTO_LINE_MIN_RATIO: f64 = 5.0;
/// A piece that would be healed and whose surround is busier than this, in stops ([`crate::ring::ring_spread`]), is filled (section 2.3).
pub const AUTO_RING_BUSY_STOPS: f64 = 0.1;
/// A heal of a piece thinner than this fraction uses the diffusion path (section 2.3 rule 1, section 3.4).
pub const HEAL_DIFFUSION_BELOW: f64 = 0.0015;
/// The edge band is at most this fraction of the long edge (section 2.4: `b = min(0.005, 0.5 t) L`).
pub const EDGE_BAND_MAX: f64 = 0.005;
/// The edge band is at most this fraction of the piece's thickness (section 2.4).
pub const EDGE_BAND_OF_THICKNESS: f64 = 0.5;
/// The edge ramp is never narrower than this many **output** pixels (section 2.4). The analysis keeps `H_d` at least this wide at its
/// own resolution ([`Piece::band_px`] is at least this), and the renderer widens the ramp to this many pixels of its own scale
/// ([`ramp_px`]).
pub const EDGE_MIN_OUTPUT_PX: f64 = 1.5;
/// One removal's hole is at most this fraction of the photo's area (section 6.2, *starting*).
pub const HOLE_MAX_FRACTION: f64 = 0.08;
/// All the holes of a node together are at most this fraction of the photo's area (section 6.2, *starting*).
pub const NODE_MAX_FRACTION: f64 = 0.25;
/// The range of Grow (section 2.4); a value out of it is held to it.
pub const GROW_RANGE: f64 = 100.0;
/// The range of Edge (section 2.4); a value out of it is held to it.
pub const EDGE_RANGE: f64 = 100.0;
/// A new Object removal's Grow (section 2.2: 0.2 % of the long edge).
pub const OBJECT_GROW_DEFAULT: f64 = 20.0;
/// A new Brush or Spot removal's Grow (section 2.4).
pub const BRUSH_SPOT_GROW_DEFAULT: f64 = 0.0;
/// A new removal's Edge (section 2.4).
pub const EDGE_DEFAULT: f64 = 30.0;
/// The Removal Brush's starting size, a fraction of the long edge (section 2.2: Small, a heal).
pub const REMOVAL_BRUSH_START_SIZE: f64 = 0.008;
/// A click without a drag makes a Spot of this radius, a fraction of the long edge (section 2.2).
pub const SPOT_START_RADIUS: f64 = 0.004;
/// The sentence of a removal whose hole is over a limit (section 6.2; the state `too_big`).
pub const TOO_BIG_SENTENCE: &str =
    "This area is too big to remove. Mark a smaller part, or remove it in pieces.";

/// Squared distances that are "none" (no feature pixel in the grid): finite, so the arithmetic never meets a
/// NaN, and far above any real squared distance.
const NONE_SQ: f64 = 1e20;

// ---------------------------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------------------------

/// The photo frame at the analysis resolution, in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
}

impl Frame {
    /// The long edge `L` in pixels.
    #[must_use]
    pub fn long_edge(&self) -> usize {
        self.width.max(self.height)
    }

    /// The photo's area in pixels.
    #[must_use]
    pub fn area_px(&self) -> u64 {
        self.width as u64 * self.height as u64
    }

    fn area(&self) -> Area {
        Area::whole(self.width, self.height)
    }
}

/// A Spot: a circle placed on the photo (`docs/37` section 2.2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpotSelection {
    /// The centre as fractions of the photo's width and height.
    pub center: [f64; 2],
    /// The radius as a fraction of the long edge.
    pub radius: f64,
}

/// An Object: the mask SAM found, over its box.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectSelection {
    /// The mask: codes over 65535 on its own grid, which covers exactly `box_frac`.
    pub mask: SourcePlane,
    /// The mask's box in the photo frame: `[x0, y0, x1, y1]`, fractions of the width and height. Outside it the
    /// selection is 0.
    pub box_frac: [f64; 4],
}

/// What the person marked.
#[derive(Debug, Clone, PartialEq)]
pub enum Selection {
    /// A Brush's strokes, drawn at the analysis resolution from their vectors.
    Brush(Vec<Stroke>),
    /// An Object mask, resampled to the analysis resolution.
    Object(ObjectSelection),
    /// A Spot.
    Spot(SpotSelection),
}

/// The removal's Grow and Edge (`docs/37` section 2.4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoleSettings {
    /// Grow, -100 to 100: +-1 % of the long edge at the ends.
    pub grow: f64,
    /// Edge, 0 to 100.
    pub edge: f64,
}

impl Default for HoleSettings {
    fn default() -> Self {
        Self {
            grow: BRUSH_SPOT_GROW_DEFAULT,
            edge: EDGE_DEFAULT,
        }
    }
}

/// Why a hole could not be made.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum HoleError {
    /// The photo frame has no pixel.
    #[error("The photo has no pixels.")]
    EmptyFrame,
    /// A number of the selection or the settings is not finite.
    #[error("The value of {0} is not a finite number.")]
    NotFinite(&'static str),
    /// The Object mask's grid does not match its codes, or it has no pixel.
    #[error("The object's mask is not a picture of its stated size.")]
    BadObjectMask,
}

// ---------------------------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------------------------

/// One connected piece of the hole `H`.
#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    /// The piece's place in the list (the order of the first pixel in reading order).
    pub index: usize,
    /// The piece's box (of `H`, not of its band), in photo-frame pixels.
    pub bbox: Area,
    /// The pixels of the piece.
    pub area_px: u64,
    /// The thickness `t` in pixels (see the module's measures).
    pub thickness_px: f64,
    /// `t` as a fraction of the long edge: the number the Auto rule reads.
    pub thickness: f64,
    /// The length in pixels: `max(t, area / t)`.
    pub length_px: f64,
    /// The length as a fraction of the long edge.
    pub length: f64,
    /// The edge band `b = min(0.005, 0.5 t) L` in pixels: how far `H_d` reaches past the piece.
    pub band_px: f64,
}

impl Piece {
    /// The width of the edge ramp at analysis resolution, in pixels (section 2.4): see [`ramp_px`].
    #[must_use]
    pub fn edge_px(&self, edge: f64) -> f64 {
        ramp_px(self.band_px, edge)
    }

    /// Whether the Auto rule looks at what is round this piece, and fills it where that is busy (section 2.3 rule 0): a piece the
    /// thickness rule would heal that [`Piece::fits_a_fill`], and on a face's skin only a line ([`AUTO_LINE_MIN_RATIO`], thin or
    /// small). For any other piece the answer cannot change, so the ring is not measured.
    #[must_use]
    pub fn asks_what_is_round_it(&self, frame: Frame, on_skin: bool) -> bool {
        let is_line = self.thickness <= AUTO_SMALL_MAX
            && self.length_px >= AUTO_LINE_MIN_RATIO * self.thickness_px;
        rule_of(self.thickness, on_skin) != Rule::Large
            && (!on_skin || is_line)
            && self.fits_a_fill(frame)
    }

    /// Whether one crop of the Fill can hold this piece. The Fill's
    /// crop is a square no longer than the photo's short side (`docs/37` section 3.6); past it the fill would only repeat the
    /// crop's edge.
    #[must_use]
    pub fn fits_a_fill(&self, frame: Frame) -> bool {
        let box_side = self.bbox.w.max(self.bbox.h) as f64 + 2.0 * self.band_px.ceil();
        box_side <= frame.width.min(frame.height) as f64
    }
}

/// The width of the edge ramp at the analysis resolution, in pixels, for a piece whose band is `band_px` (section 2.4): `Edge / 100`
/// of the band, **at least [`EDGE_MIN_OUTPUT_PX`]** (the band itself is at least that wide, so the ramp lies inside `H_d`).
#[must_use]
pub fn ramp_px(band_px: f64, edge: f64) -> f64 {
    let e = if edge.is_finite() { edge } else { 0.0 };
    (e.clamp(0.0, EDGE_RANGE) / EDGE_RANGE * band_px).max(EDGE_MIN_OUTPUT_PX.min(band_px))
}

/// `H` and `H_d` over their box: one byte a pixel (`docs/37` section 3.1: "one mask over the hole's box, 8 bits").
#[derive(Debug, Clone, PartialEq)]
pub struct HoleMask {
    /// The box of `H_d` in photo-frame pixels (empty when there is no hole).
    pub window: Area,
    cells: Vec<u8>,
}

const CELL_BAND: u8 = 1;
const CELL_HOLE: u8 = 2;

impl HoleMask {
    fn cell(&self, x: i64, y: i64) -> u8 {
        if x < self.window.x || y < self.window.y || x >= self.window.x1() || y >= self.window.y1()
        {
            return 0;
        }
        self.cells[(y - self.window.y) as usize * self.window.w + (x - self.window.x) as usize]
    }

    /// Whether the pixel is in the hole `H`.
    #[must_use]
    pub fn in_hole(&self, x: i64, y: i64) -> bool {
        self.cell(x, y) == CELL_HOLE
    }

    /// Whether the pixel is in the filled area `H_d` (the hole or its band).
    #[must_use]
    pub fn in_filled(&self, x: i64, y: i64) -> bool {
        self.cell(x, y) != 0
    }

    /// The pixels of `H`.
    #[must_use]
    pub fn hole_px(&self) -> u64 {
        self.cells.iter().filter(|&&c| c == CELL_HOLE).count() as u64
    }

    /// The pixels of `H_d`.
    #[must_use]
    pub fn filled_px(&self) -> u64 {
        self.cells.iter().filter(|&&c| c != 0).count() as u64
    }
}

/// The hole of one removal.
#[derive(Debug, Clone, PartialEq)]
pub struct Hole {
    /// The frame it was made on.
    pub frame: Frame,
    /// `H` and `H_d`.
    pub mask: HoleMask,
    /// The pieces of `H`, in reading order of their first pixel.
    pub pieces: Vec<Piece>,
}

impl Hole {
    /// Whether the selection made no hole.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// The pixels of `H` (what the limits of section 6.2 count).
    #[must_use]
    pub fn hole_px(&self) -> u64 {
        self.pieces.iter().map(|p| p.area_px).sum()
    }
}

// ---------------------------------------------------------------------------------------------
// The distance transform
// ---------------------------------------------------------------------------------------------

/// The squared Euclidean distance from every pixel of a `w x h` grid to the nearest pixel with `feature` set
/// ([`NONE_SQ`] or more where there is none). Exact: integers in `f64`.
pub(crate) fn nearest_sq(feature: &[bool], w: usize, h: usize) -> Vec<f64> {
    debug_assert_eq!(feature.len(), w * h);
    let mut d: Vec<f64> = feature
        .iter()
        .map(|&f| if f { 0.0 } else { NONE_SQ })
        .collect();
    let n = w.max(h);
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f64; n + 1];
    let mut line = vec![0.0f64; n];
    let mut out = vec![0.0f64; n];
    for y in 0..h {
        line[..w].copy_from_slice(&d[y * w..(y + 1) * w]);
        parabolas(&line[..w], &mut out[..w], &mut v, &mut z);
        d[y * w..(y + 1) * w].copy_from_slice(&out[..w]);
    }
    for x in 0..w {
        for y in 0..h {
            line[y] = d[y * w + x];
        }
        parabolas(&line[..h], &mut out[..h], &mut v, &mut z);
        for y in 0..h {
            d[y * w + x] = out[y];
        }
    }
    d
}

/// The lower envelope of the parabolas `(q - i)^2 + f[i]`, evaluated at the integers (one pass of the transform).
fn parabolas(f: &[f64], out: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        let s = loop {
            let p = v[k];
            let s = ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * (q - p) as f64);
            if s <= z[k] && k > 0 {
                k -= 1;
            } else {
                break s;
            }
        };
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    k = 0;
    for (q, o) in out.iter_mut().enumerate().take(n) {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let dq = q as f64 - v[k] as f64;
        *o = dq * dq + f[v[k]];
    }
}

/// `mask` grown by `r >= 0` pixels: the pixels with a set pixel centre within `r`.
pub(crate) fn dilate(mask: &[bool], w: usize, h: usize, r: f64) -> Vec<bool> {
    if r <= 0.0 {
        return mask.to_vec();
    }
    let r2 = r * r;
    nearest_sq(mask, w, h).iter().map(|&d| d <= r2).collect()
}

/// `mask` eroded by `r >= 0` pixels: the set pixels with no unset pixel centre within `r`. The grid's own edge is
/// not an unset pixel (the caller keeps a margin of unset pixels where the grid does not reach the photo's edge).
pub(crate) fn erode(mask: &[bool], w: usize, h: usize, r: f64) -> Vec<bool> {
    if r <= 0.0 {
        return mask.to_vec();
    }
    let r2 = r * r;
    let outside: Vec<bool> = mask.iter().map(|&m| !m).collect();
    nearest_sq(&outside, w, h)
        .iter()
        .zip(mask)
        .map(|(&d, &m)| m && d > r2)
        .collect()
}

/// Fills the islands of `mask`: the unset pixels not connected (4-connected) to an unset pixel on the grid's edge
/// become set.
fn fill_islands(mask: &mut [bool], w: usize, h: usize) {
    let mut open = vec![false; w * h];
    let mut stack: Vec<usize> = Vec::new();
    let seed = |i: usize, open: &mut Vec<bool>, stack: &mut Vec<usize>| {
        if !mask[i] && !open[i] {
            open[i] = true;
            stack.push(i);
        }
    };
    for x in 0..w {
        seed(x, &mut open, &mut stack);
        seed((h - 1) * w + x, &mut open, &mut stack);
    }
    for y in 0..h {
        seed(y * w, &mut open, &mut stack);
        seed(y * w + w - 1, &mut open, &mut stack);
    }
    while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        if x > 0 {
            seed(i - 1, &mut open, &mut stack);
        }
        if x + 1 < w {
            seed(i + 1, &mut open, &mut stack);
        }
        if y > 0 {
            seed(i - w, &mut open, &mut stack);
        }
        if y + 1 < h {
            seed(i + w, &mut open, &mut stack);
        }
    }
    for (m, o) in mask.iter_mut().zip(&open) {
        if !*m && !*o {
            *m = true;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The selection's raster
// ---------------------------------------------------------------------------------------------

fn finite(v: f64, what: &'static str) -> Result<f64, HoleError> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(HoleError::NotFinite(what))
    }
}

fn unit(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}

/// The box of pixels `[x0, x1] x [y0, y1]` (floats in pixels) grown by `margin` and cut to the frame.
fn pixel_box(x0: f64, y0: f64, x1: f64, y1: f64, margin: i64, frame: Frame) -> Area {
    let ax = x0.floor() as i64 - margin;
    let ay = y0.floor() as i64 - margin;
    let bx = x1.ceil() as i64 + margin;
    let by = y1.ceil() as i64 + margin;
    Area {
        x: ax,
        y: ay,
        w: (bx - ax).max(0) as usize,
        h: (by - ay).max(0) as usize,
    }
    .intersect(&frame.area())
}

/// The selection as `at least 0.5` over a window of the frame (with a margin of at least `margin` pixels round what
/// it selects, cut to the frame), as a window and its cells; `None` when it selects nothing.
fn selection_cells(
    sel: &Selection,
    frame: Frame,
    margin: i64,
) -> Result<Option<(Area, Vec<bool>)>, HoleError> {
    let (w, h) = (frame.width as f64, frame.height as f64);
    let long = frame.long_edge();
    match sel {
        Selection::Spot(s) => {
            let cx = unit(finite(s.center[0], "the spot's centre")?) * w;
            let cy = unit(finite(s.center[1], "the spot's centre")?) * h;
            let r = unit(finite(s.radius, "the spot's radius")?) * long as f64;
            if r <= 0.0 {
                return Ok(None);
            }
            let win = pixel_box(cx - r, cy - r, cx + r, cy + r, margin, frame);
            let mut cells = vec![false; win.w * win.h];
            for y in 0..win.h {
                let dy = (win.y + y as i64) as f64 + 0.5 - cy;
                for x in 0..win.w {
                    let dx = (win.x + x as i64) as f64 + 0.5 - cx;
                    cells[y * win.w + x] = dx * dx + dy * dy <= r * r;
                }
            }
            Ok(Some((win, cells)))
        }
        Selection::Brush(strokes) => {
            let mut bounds: Option<[f64; 4]> = None;
            for s in strokes {
                finite(s.size, "the brush's size")?;
                finite(s.hardness, "the brush's hardness")?;
                for p in &s.points {
                    finite(p[0], "a stroke's point")?;
                    finite(p[1], "a stroke's point")?;
                }
                if s.erase {
                    continue;
                }
                let r = (0.5 * unit(s.size) * long as f64).max(0.5) + 1.0;
                for p in &s.points {
                    let (px, py) = (unit(p[0]) * w, unit(p[1]) * h);
                    let b = bounds.get_or_insert([px - r, py - r, px + r, py + r]);
                    b[0] = b[0].min(px - r);
                    b[1] = b[1].min(py - r);
                    b[2] = b[2].max(px + r);
                    b[3] = b[3].max(py + r);
                }
            }
            let Some(b) = bounds else {
                return Ok(None);
            };
            let win = pixel_box(b[0], b[1], b[2], b[3], margin, frame);
            if win.is_empty() {
                return Ok(None);
            }
            let codes = draw_strokes(strokes, frame.width, frame.height, long, &win);
            let cells = codes
                .iter()
                .map(|&c| f64::from(c) / PLANE_ONE >= HOLE_THRESHOLD)
                .collect();
            Ok(Some((win, cells)))
        }
        Selection::Object(o) => {
            let m = &o.mask;
            if m.width == 0 || m.height == 0 || m.data.len() != m.width * m.height {
                return Err(HoleError::BadObjectMask);
            }
            for v in o.box_frac {
                finite(v, "the object's box")?;
            }
            let (bx0, bx1) = (
                unit(o.box_frac[0].min(o.box_frac[2])),
                unit(o.box_frac[0].max(o.box_frac[2])),
            );
            let (by0, by1) = (
                unit(o.box_frac[1].min(o.box_frac[3])),
                unit(o.box_frac[1].max(o.box_frac[3])),
            );
            if bx1 <= bx0 || by1 <= by0 {
                return Ok(None);
            }
            let (bw, bh) = ((bx1 - bx0) * w, (by1 - by0) * h);
            let win = pixel_box(bx0 * w, by0 * h, bx1 * w, by1 * h, margin, frame);
            if win.is_empty() {
                return Ok(None);
            }
            // The mask's pixels per analysis pixel along each axis: more than one averages (as the masks'
            // resample does), one or less is a bilinear sample.
            let shrink = (m.width as f64 / bw).max(m.height as f64 / bh);
            let taps = if shrink.is_nan() || shrink <= SHRINK_BOX_FROM {
                1
            } else {
                (shrink.ceil() as usize).clamp(2, SHRINK_BOX_MAX)
            };
            let mut cells = vec![false; win.w * win.h];
            for y in 0..win.h {
                let fy = ((win.y + y as i64) as f64 + 0.5) / h;
                if fy < by0 || fy > by1 {
                    continue;
                }
                for x in 0..win.w {
                    let fx = ((win.x + x as i64) as f64 + 0.5) / w;
                    if fx < bx0 || fx > bx1 {
                        continue;
                    }
                    let pos = [(fx - bx0) / (bx1 - bx0), (fy - by0) / (by1 - by0)];
                    cells[y * win.w + x] = resample_at(m, pos, taps, shrink) >= HOLE_THRESHOLD;
                }
            }
            Ok(Some((win, cells)))
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The hole
// ---------------------------------------------------------------------------------------------

/// The thickness of the piece whose pixels are `piece` over `grid` (a grid cut to the photo, with a ring of
/// pixels round the piece's box wherever the photo has one): `2 m - 1` for the largest distance `m` to a pixel
/// outside the piece, or the frame's diagonal when there is none.
fn thickness_px(piece: &[bool], w: usize, h: usize, frame: Frame) -> f64 {
    let outside: Vec<bool> = piece.iter().map(|&p| !p).collect();
    let d = nearest_sq(&outside, w, h);
    let m2 = piece
        .iter()
        .zip(&d)
        .filter(|(p, _)| **p)
        .map(|(_, &d)| d)
        .fold(0.0f64, f64::max);
    if m2 >= NONE_SQ * 0.5 {
        (frame.width as f64).hypot(frame.height as f64)
    } else {
        2.0 * m2.sqrt() - 1.0
    }
}

/// Makes the hole of a selection on a frame at the analysis resolution (see the module). A selection that
/// selects nothing (no stroke, a radius of 0, a hole that Grow takes away) gives an empty hole.
///
/// # Errors
///
/// [`HoleError`] for an empty frame, a number that is not finite or a mask that is not a picture.
pub fn build_hole(
    selection: &Selection,
    settings: &HoleSettings,
    frame: Frame,
) -> Result<Hole, HoleError> {
    if frame.width == 0 || frame.height == 0 {
        return Err(HoleError::EmptyFrame);
    }
    let grow = finite(settings.grow, "Grow")?.clamp(-GROW_RANGE, GROW_RANGE);
    finite(settings.edge, "Edge")?;
    let long = frame.long_edge() as f64;
    let grow_px = grow / GROW_RANGE * GROW_MAX * long;
    let margin = grow_px.max(0.0).ceil() as i64 + 2;
    let empty = || Hole {
        frame,
        mask: HoleMask {
            window: Area::default(),
            cells: Vec::new(),
        },
        pieces: Vec::new(),
    };
    let Some((win, mut cells)) = selection_cells(selection, frame, margin)? else {
        return Ok(empty());
    };
    let (ww, wh) = (win.w, win.h);
    if grow_px > 0.0 {
        cells = dilate(&cells, ww, wh, grow_px);
    } else if grow_px < 0.0 {
        cells = erode(&cells, ww, wh, -grow_px);
    }
    fill_islands(&mut cells, ww, wh);

    // The pieces: 8-connected, labelled in reading order of their first pixel.
    let mut label = vec![u32::MAX; ww * wh];
    let mut found: Vec<(Area, u64)> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..ww * wh {
        if !cells[start] || label[start] != u32::MAX {
            continue;
        }
        let id = found.len() as u32;
        label[start] = id;
        stack.push(start);
        let (mut x0, mut y0, mut x1, mut y1) = (ww, wh, 0usize, 0usize);
        let mut count = 0u64;
        while let Some(i) = stack.pop() {
            let (x, y) = (i % ww, i / ww);
            count += 1;
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                    if nx < 0 || ny < 0 || nx >= ww as i64 || ny >= wh as i64 {
                        continue;
                    }
                    let j = ny as usize * ww + nx as usize;
                    if cells[j] && label[j] == u32::MAX {
                        label[j] = id;
                        stack.push(j);
                    }
                }
            }
        }
        found.push((
            Area {
                x: win.x + x0 as i64,
                y: win.y + y0 as i64,
                w: x1 - x0 + 1,
                h: y1 - y0 + 1,
            },
            count,
        ));
    }
    if found.is_empty() {
        return Ok(empty());
    }

    // Thickness, length and band of each piece, and its filled area.
    let whole = frame.area();
    let mut pieces = Vec::with_capacity(found.len());
    let mut grown: Vec<(Area, Vec<bool>)> = Vec::with_capacity(found.len());
    for (index, (bbox, count)) in found.iter().enumerate() {
        let id = index as u32;
        let paint = |grid: &Area| {
            let mut m = vec![false; grid.w * grid.h];
            for y in bbox.y..bbox.y1() {
                for x in bbox.x..bbox.x1() {
                    let i = (y - win.y) as usize * ww + (x - win.x) as usize;
                    if label[i] == id {
                        m[(y - grid.y) as usize * grid.w + (x - grid.x) as usize] = true;
                    }
                }
            }
            m
        };
        let g1 = bbox.grown(1, &whole);
        let t_px = thickness_px(&paint(&g1), g1.w, g1.h, frame).max(1.0);
        // `H_d` is at least the ramp's minimum wide (section 2.4: "at least 1.5 output pixels, outside the hole"): a piece thinner than 3
        // pixels has a band of `0.5 t` under that, so the band is widened here, where only the analysis can (OR-07, OR-05 note 10).
        let band_px =
            ((EDGE_BAND_MAX * long).min(EDGE_BAND_OF_THICKNESS * t_px)).max(EDGE_MIN_OUTPUT_PX);
        let g2 = bbox.grown(band_px.ceil() as usize + 1, &whole);
        let band = dilate(&paint(&g2), g2.w, g2.h, band_px);
        let length_px = t_px.max(*count as f64 / t_px);
        pieces.push(Piece {
            index,
            bbox: *bbox,
            area_px: *count,
            thickness_px: t_px,
            thickness: t_px / long,
            length_px,
            length: length_px / long,
            band_px,
        });
        grown.push((g2, band));
    }

    // H_d over the union of the pieces' grown boxes: the bands (1), then H over them (2).
    let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
    for (g, _) in &grown {
        x0 = x0.min(g.x);
        y0 = y0.min(g.y);
        x1 = x1.max(g.x1());
        y1 = y1.max(g.y1());
    }
    let window = Area {
        x: x0,
        y: y0,
        w: (x1 - x0) as usize,
        h: (y1 - y0) as usize,
    };
    let mut out = vec![0u8; window.w * window.h];
    for (g, band) in &grown {
        for y in 0..g.h {
            for x in 0..g.w {
                if band[y * g.w + x] {
                    let ox = (g.x - window.x) as usize + x;
                    let oy = (g.y - window.y) as usize + y;
                    out[oy * window.w + ox] = CELL_BAND;
                }
            }
        }
    }
    for y in 0..wh {
        for x in 0..ww {
            if cells[y * ww + x] {
                // Every pixel of H is in a piece's box, which `window` holds.
                let ox = (win.x + x as i64 - window.x) as usize;
                let oy = (win.y + y as i64 - window.y) as usize;
                out[oy * window.w + ox] = CELL_HOLE;
            }
        }
    }
    Ok(Hole {
        frame,
        mask: HoleMask { window, cells: out },
        pieces,
    })
}

// ---------------------------------------------------------------------------------------------
// The Auto rule
// ---------------------------------------------------------------------------------------------

/// The Method control (`docs/37` section 2.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Method {
    /// The rule below chooses for each piece.
    #[default]
    Auto,
    /// Every piece is healed.
    Heal,
    /// Every piece is filled.
    Fill,
}

/// What a piece is done with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolved {
    /// Healed: texture copied from a nearby patch (section 3.4).
    Heal,
    /// Filled: content built from the rest of the photo (section 3.6).
    Fill,
}

/// Which line of the Auto rule a piece falls under (section 2.3), by its thickness alone (whatever the Method).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    /// `t <= AUTO_THIN_MAX L`.
    Thin,
    /// `t <= AUTO_SMALL_MAX L`.
    Small,
    /// On skin and `t <= AUTO_SKIN_MAX L`.
    SkinSmall,
    /// Anything bigger.
    Large,
}

/// How a heal of a piece is made (section 3.4), by its thickness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HealPath {
    /// `t < HEAL_DIFFUSION_BELOW L`: the diffusion path.
    Diffusion,
    /// `t <= AUTO_THIN_MAX L`: one patch for the piece.
    Patch,
    /// Thicker: in short segments along its length.
    Segments,
}

/// The method of one piece.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Choice {
    /// The piece's index.
    pub piece: usize,
    /// Heal or Fill.
    pub method: Resolved,
    /// The line of the rule the piece's thickness (and skin) falls under.
    pub rule: Rule,
    /// How a heal is made (also given for a Fill, where it says how the piece would be healed).
    pub heal_path: HealPath,
    /// The piece is on skin: the source is skin only (section 3.5).
    pub on_skin: bool,
}

/// The rule's line for a piece of thickness `thickness` (a fraction of the long edge).
#[must_use]
pub fn rule_of(thickness: f64, on_skin: bool) -> Rule {
    if thickness <= AUTO_THIN_MAX {
        Rule::Thin
    } else if thickness <= AUTO_SMALL_MAX {
        Rule::Small
    } else if on_skin && thickness <= AUTO_SKIN_MAX {
        Rule::SkinSmall
    } else {
        Rule::Large
    }
}

/// How a heal of a piece of thickness `thickness` (a fraction of the long edge) is made.
#[must_use]
pub fn heal_path_of(thickness: f64) -> HealPath {
    if thickness < HEAL_DIFFUSION_BELOW {
        HealPath::Diffusion
    } else if thickness <= AUTO_THIN_MAX {
        HealPath::Patch
    } else {
        HealPath::Segments
    }
}

/// The method of every piece of `hole` under `method`: Auto applies the rule to each piece (on its thickness at the
/// analysis resolution and `on_skin`, which OR-09 answers); Heal and Fill force it.
///
/// `busy_round` is asked under Auto, and only for a piece that [`Piece::asks_what_is_round_it`]: whether
/// the picture round it is busy ([`crate::ring::ring_spread`] over [`AUTO_RING_BUSY_STOPS`]). A busy piece is filled;
/// [`Choice::rule`] still names the line of the thickness rule.
pub fn choose(
    hole: &Hole,
    method: Method,
    on_skin: impl Fn(&Piece) -> bool,
    busy_round: impl Fn(&Piece) -> bool,
) -> Vec<Choice> {
    hole.pieces
        .iter()
        .map(|p| {
            let skin = on_skin(p);
            let rule = rule_of(p.thickness, skin);
            let resolved = match method {
                Method::Heal => Resolved::Heal,
                Method::Fill => Resolved::Fill,
                Method::Auto => match rule {
                    Rule::Large => Resolved::Fill,
                    _ if p.asks_what_is_round_it(hole.frame, skin) && busy_round(p) => {
                        Resolved::Fill
                    }
                    Rule::Thin | Rule::Small | Rule::SkinSmall => Resolved::Heal,
                },
            };
            Choice {
                piece: p.index,
                method: resolved,
                rule,
                heal_path: heal_path_of(p.thickness),
                on_skin: skin,
            }
        })
        .collect()
}

/// What a removal's pieces add up to, for its row and the line under Method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Summary {
    /// No piece.
    None,
    /// Every piece is healed.
    Heal,
    /// Every piece is filled.
    Fill,
    /// Some of each.
    Both,
}

/// The summary of a set of choices.
#[must_use]
pub fn summarise(choices: &[Choice]) -> Summary {
    let heal = choices.iter().any(|c| c.method == Resolved::Heal);
    let fill = choices.iter().any(|c| c.method == Resolved::Fill);
    match (heal, fill) {
        (false, false) => Summary::None,
        (true, false) => Summary::Heal,
        (false, true) => Summary::Fill,
        (true, true) => Summary::Both,
    }
}

impl Summary {
    /// The line under Method when it is Auto (section 2.3); `None` when there is no piece.
    #[must_use]
    pub fn auto_line(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Heal => Some("Auto: healing"),
            Self::Fill => Some("Auto: filling"),
            Self::Both => Some("Auto: healing and filling"),
        }
    }

    /// The method a row shows (section 2.1); `None` when there is no piece.
    #[must_use]
    pub fn row_label(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Heal => Some("Heal"),
            Self::Fill => Some("Fill"),
            Self::Both => Some("Heal and fill"),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The limits
// ---------------------------------------------------------------------------------------------

/// Where a removal stands against the hole limits (section 6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitState {
    /// Within both limits.
    Within,
    /// This hole is over [`HOLE_MAX_FRACTION`] of the photo.
    HoleTooBig,
    /// The node's holes together are over [`NODE_MAX_FRACTION`]. Every removal of the node has this state, so that
    /// the answer does not depend on the order of the list.
    NodeTooBig,
}

impl LimitState {
    /// Whether the removal is `too_big` and says [`TOO_BIG_SENTENCE`].
    #[must_use]
    pub fn is_too_big(self) -> bool {
        self != Self::Within
    }
}

/// The states of the removals of one node, given the pixels of each one's hole `H` (a removal whose eye is off is
/// left out by the caller). A hole over 8 % of the photo is `HoleTooBig` on its own account; if the holes together
/// are over 25 % every one is `NodeTooBig` (the order of the list never matters); a hole that is too big on its
/// own keeps that state. Areas are summed as they are, so two removals over the same pixels count twice.
#[must_use]
pub fn check_limits(hole_px: &[u64], frame: Frame) -> Vec<LimitState> {
    let area = frame.area_px() as f64;
    let total: u64 = hole_px.iter().sum();
    let node_over = total as f64 > NODE_MAX_FRACTION * area;
    hole_px
        .iter()
        .map(|&a| {
            if a as f64 > HOLE_MAX_FRACTION * area {
                LimitState::HoleTooBig
            } else if node_over {
                LimitState::NodeTooBig
            } else {
                LimitState::Within
            }
        })
        .collect()
}
