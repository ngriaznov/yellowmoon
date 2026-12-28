//! Heal: where a hole's pixels are copied from (task OR-08; `docs/37` sections 3.4, 3.5, 3.7 and 3.8).
//!
//! # What it makes
//!
//! For each piece of a [`Hole`] (OR-05) [`HealContext::heal_piece`] finds **one rigid offset** `o = (dx, dy)` in
//! analysis pixels: each pixel `p` of the piece's filled area `H_d` takes the pixel `p + o`. A piece longer than
//! [`SEGMENT_MAX`] `L` along its main axis is cut into segments of at most that length, each with its own offset
//! (the tone membrane of `ym_color::removal` runs over the whole piece, so the segments meet at one tone). The
//! result keeps the **best [`STORED_CANDIDATES`] (8) offsets of every segment with their scores**, so Refresh (the
//! removal's `variant`, which picks the `variant`-th, wrapping) costs nothing; [`PieceHeal::offset_field`] gives the
//! `ym_color::removal::OffsetField` (two `i16` per pixel) the apply reads.
//!
//! # The search (section 3.4)
//!
//! A pyramid of box-filtered pictures (factor 2; the piece is under [`PYRAMID_PIECE_PX`] thick at the top and there
//! are at least [`PYRAMID_MIN_LEVELS`] levels). At the coarsest level **every** offset within the search radius
//! `R_h = clamp(8 t, 0.02, 0.12) L` is scored; at each finer level the best [`KEEP_PER_LEVEL`] offsets (at least
//! [`MIN_SEPARATION_PX`] apart) are refined by **every** offset within +-[`REFINE_PX`]. There is no random number,
//! no PatchMatch random search and no copying of neighbours' offsets inside a level (section 3.7): the offsets
//! scored are a function of the picture alone. The scores of the offsets are independent, are computed in a fixed
//! order in `f64` and are gathered by position (rayon's indexed collect), so the result has the same bits on any
//! number of threads.
//!
//! **The score** is made on the **rim band** `B` (the pixels outside every filled area within `b_r = max(3 px,
//! 0.003 L)` of the segment, and not in a forbidden place) and is the sum of
//!
//! * `rim`: the mean squared difference between the band and the band `o` away, **after removing each side's mean per
//!   channel**, over the band's own variance (so it is 0 for a perfect match and about 2 for an unrelated noise
//!   pattern, whatever the contrast);
//! * `W_TEXTURE (ln(E_t / E_s))^2`: the texture term, `E` the high-pass energy (`v - box5(v)`) of each side's band;
//! * `W_TONE` times, per channel, the square of the mean tone difference beyond 1.5 stops over half a stop;
//! * `W_DIST (|o| / R_h)^2`: a small preference for near sources, which also settles the periods of a periodic
//!   texture (the nearest period wins, and a tie goes to the smaller `(dy, dx)` in raster order).
//!
//! **The inside of the source** (OR-F16) then multiplies that sum by `1 + min(W_INSIDE * excess, INSIDE_MOST)`. The rim
//! says nothing about what a copy brings into the hole, so a source that holds a streak or a spot could win. The hole
//! is cut into 8 sectors round its middle. Each sector is *expected* to hold the variance of the calmer part of the
//! rim band, or more where structure shows on the band on both sides of it (a line that runs through). `excess` is the
//! share-weighted mean of `ln^2` of how far each sector of the source, about the **source's own** band mean, is over
//! [`INSIDE_ALLOWANCE`] times that. Holding less costs nothing. It can raise a mismatch by half at most, so it chooses
//! between sources whose rims match comparably. `rim` itself does not change. It applies only at pyramid levels where
//! the segment has at least 1024 cells: fewer give no meaningful variance per sector.
//!
//! **The constraints** (sections 3.4 item 4 and 3.8): every pixel of the segment's `H_d` and of its band, shifted by
//! `o`, lies inside the photo and inside the picture given, **outside every filled area of the hole** (the pieces' own
//! and the other pieces', so no source is inside any hole, and the band's sources are not either, which is the
//! rim-band-wide dilation of section 3.8), outside the `forbidden` mask (the holes of other removals), and, when an
//! `allowed` mask is given (on skin, OR-09), inside it eroded by [`SKIN_ERODE_PX`] pixels. At the coarse levels a
//! cell is a valid source only when all its fine pixels are, so a coarse offset that passes passes at full
//! resolution. **A source may lie outside the visible crop**: the picture is the photo's analysis picture.
//!
//! # The thin class and the diffusion path
//!
//! A piece under `0.0015 L` ([`HealPath::Diffusion`]) may be filled by **Telea's Fast Marching inpainting**
//! ([`telea::telea_fill`], our own implementation from the paper) plus the source's high band. The diffusion is
//! computed **at apply time from the picture the node actually receives** (grading changes the picture), so this
//! module gives it as a pure function over a picture window, [`HealContext::thin_fill`], which the apply can call;
//! the analysis stores only the choice ([`ThinChoice`]) and the offset whose high band is added. The choice is the
//! quality of the best copy: when a source matches the rim's *structure* (`rim` at most [`THIN_COPY_MAX_RIM`]) the
//! copy is used, and otherwise the diffusion (an unrelated noise pattern scores about 2, so a mark across a sky or a
//! gradient, where no source shares the rim's structure, is diffused and takes only the source's high band).
//!
//! # The picture
//!
//! [`Picture`] holds three planes of LogC4 codes as `f32` (what the analysis picture is stored as) over a window of
//! the photo frame; the scoring reads them as `f64`. [`HealContext::required_window`] says which window a piece needs.
//!
//! The grain rule of section 3.4 (no grain where the source and the target are alike; a seeded term where tone
//! matching moves a copy into a different noise level) is the apply's (`ym_color::removal::grain`, section 4.3); the
//! offsets here are what it reads.

pub mod telea;

use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use ym_color::mask_raster::Area;
use ym_color::removal::{OffsetField, Window};

use crate::holes::{HealPath, Hole, dilate, erode, heal_path_of};

// ---------------------------------------------------------------------------------------------
// Constants (docs/37 section 3.4; all *starting* values except where the spec fixes them)
// ---------------------------------------------------------------------------------------------

/// The search radius `R_h = clamp(8 t, SEARCH_RADIUS_MIN, SEARCH_RADIUS_MAX) L`: the factor of `t`.
pub const SEARCH_RADIUS_PER_T: f64 = 8.0;
/// The factor of one step of a widened search.
pub const RADIUS_STEP: f64 = 1.5;
/// The least search radius, a fraction of the long edge.
pub const SEARCH_RADIUS_MIN: f64 = 0.02;
/// The greatest search radius, a fraction of the long edge.
pub const SEARCH_RADIUS_MAX: f64 = 0.12;
/// The longest segment of a long piece, a fraction of the long edge.
pub const SEGMENT_MAX: f64 = 0.10;
/// The pyramid goes up until the piece is under this thick, in pixels.
pub const PYRAMID_PIECE_PX: f64 = 12.0;
/// The fewest levels of the pyramid.
pub const PYRAMID_MIN_LEVELS: usize = 3;
/// The most levels of the pyramid.
pub const PYRAMID_MAX_LEVELS: usize = 8;
/// `M`: the offsets refined at each finer level.
pub const KEEP_PER_LEVEL: usize = 32;
/// The refinement window: every offset within this many pixels of the coarser level's answer (in the finer pixels).
pub const REFINE_PX: i64 = 2;
/// Offsets kept at a level are at least this far apart (Chebyshev, in that level's pixels).
pub const MIN_SEPARATION_PX: i64 = 4;
/// The offsets stored for Refresh.
pub const STORED_CANDIDATES: usize = 8;
/// The rim band's least reach `b_r`, in pixels.
pub const RIM_BAND_MIN_PX: f64 = 3.0;
/// The rim band's reach as a fraction of the long edge.
pub const RIM_BAND_FRACTION: f64 = 0.003;
/// How far the skin mask is eroded for the source, in analysis pixels (section 3.5).
pub const SKIN_ERODE_PX: f64 = 3.0;
/// Weight of the texture term.
pub const W_TEXTURE: f64 = 0.25;
/// Weight of the tone term.
pub const W_TONE: f64 = 1.0;
/// Weight of the distance term.
pub const W_DIST: f64 = 0.02;
/// The mean tone difference beyond which the tone term starts: 1.5 stops, in LogC4 codes (one stop is 0.0648).
pub const TONE_FREE_CODES: f64 = 1.5 * 0.0648;
/// The scale of the tone term's excess: half a stop, in codes.
pub const TONE_SCALE_CODES: f64 = 0.5 * 0.0648;
/// The variance floor of the rim and texture terms, in codes squared (a noise floor, about 0.001 codes).
pub const VARIANCE_FLOOR: f64 = 1e-6;
/// The thin class uses the copy when the best source's `rim` score is at most this (the diffusion above it).
pub const THIN_COPY_MAX_RIM: f64 = 1.0;
/// Weight of the inside term: the score is multiplied by `1 + min(W_INSIDE * excess, INSIDE_MOST)`, so that a variance
/// of `e^0.25` times what the marked place leads one to expect already raises the mismatch by a quarter.
pub const W_INSIDE: f64 = 4.0;
/// The most the inside adds: the mismatch grows by at most this share, so a source whose rim matches much worse (an
/// unrelated thing) never wins on a quiet inside.
pub const INSIDE_MOST: f64 = 0.5;
/// The ratio up to which the inside of a source costs nothing over what the marked place leads one to expect.
pub const INSIDE_ALLOWANCE: f64 = 1.3;
/// The fewest cells of a segment (at the level searched) whose inside is judged: a variance over fewer says little.
const INSIDE_MIN_CELLS: usize = 1024;
/// The share of the band's quietest values whose mean is its quiet level: a few bright or dark pixels that only touch
/// the band do not set what is expected inside.
const QUIET_SHARE: f64 = 0.75;
/// The most pixels of a segment whose expected level is read from the lines through them (a lattice over larger ones).
const THROUGH_SAMPLES: usize = 4096;
/// The partial sums of [`sums_of`].
const LANES: usize = 8;
/// The padding of the high-pass filter: a box of `2 * HP_RADIUS + 1` pixels.
const HP_RADIUS: i64 = 2;
/// The ball of known pixels of the diffusion, in pixels.
pub const THIN_DIFFUSION_RADIUS_PX: f64 = telea::DEFAULT_RADIUS_PX;

// ---------------------------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------------------------

/// The analysis picture over a window of the photo frame: three planes of LogC4 codes, row-major.
#[derive(Debug, Clone, Copy)]
pub struct Picture<'a> {
    /// The window of the photo frame the planes cover (inside the frame).
    pub window: Area,
    /// Red, green and blue, each `window.w * window.h` values.
    pub planes: [&'a [f32]; 3],
}

impl Picture<'_> {
    fn valid(&self) -> bool {
        let n = self.window.w * self.window.h;
        n > 0 && self.planes.iter().all(|p| p.len() == n)
    }

    fn at(&self, x: i64, y: i64) -> Option<[f64; 3]> {
        let w = &self.window;
        if x < w.x || y < w.y || x >= w.x1() || y >= w.y1() {
            return None;
        }
        let i = (y - w.y) as usize * w.w + (x - w.x) as usize;
        Some([
            f64::from(self.planes[0][i]),
            f64::from(self.planes[1][i]),
            f64::from(self.planes[2][i]),
        ])
    }
}

/// A set of pixels of the photo frame over a window (outside the window: not in the set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mask {
    window: Area,
    bits: Vec<bool>,
}

impl Mask {
    /// The mask over `window` whose pixel `(x, y)` is `f(x, y)`.
    pub fn from_fn(window: Area, f: impl Fn(i64, i64) -> bool) -> Self {
        let mut bits = Vec::with_capacity(window.w * window.h);
        for y in window.y..window.y1() {
            for x in window.x..window.x1() {
                bits.push(f(x, y));
            }
        }
        Self { window, bits }
    }

    /// The mask of the filled area `H_d` of another removal's hole (the usual `forbidden` set).
    #[must_use]
    pub fn from_filled(hole: &Hole) -> Self {
        Self::from_fn(hole.mask.window, |x, y| hole.mask.in_filled(x, y))
    }

    /// Whether the pixel is in the set.
    #[must_use]
    pub fn get(&self, x: i64, y: i64) -> bool {
        let w = &self.window;
        if x < w.x || y < w.y || x >= w.x1() || y >= w.y1() {
            return false;
        }
        self.bits[(y - w.y) as usize * w.w + (x - w.x) as usize]
    }
}

/// What the person (or the caller) chose for a heal.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HealOptions {
    /// The removal's `variant` (`docs/37` section 6.1): 0 is the best candidate, Refresh adds 1 (wrapping).
    pub variant: u32,
    /// A dragged source: the stored offset replaces the choice and **no search runs**.
    pub manual: Option<[i16; 2]>,
    /// A cap of the search radius in pixels (on skin: the face's width, section 3.5 item 4).
    pub max_radius_px: Option<f64>,
    /// The last rung of the ladder of a search that found nothing (section 3.4): the radius is grown this many times by
    /// [`RADIUS_STEP`], up to the largest radius. 0 is the piece's own radius.
    pub widen: u32,
}

/// Why a heal could not be made.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HealError {
    /// The picture's planes do not match its window, or it has no pixel.
    #[error("The picture given to the heal is not a picture of its stated size.")]
    BadPicture,
    /// The piece is not in the hole.
    #[error("The hole has no piece {0}.")]
    NoSuchPiece(usize),
    /// The hole's mask and its piece list disagree.
    #[error("The hole's pieces do not match its mask.")]
    InconsistentHole,
    /// No pixel round the piece can be compared.
    #[error("Nothing round the mark can be compared. Mark a smaller area.")]
    NoRim,
    /// No place can be copied from.
    #[error("Nothing to copy from here. Mark a smaller area.")]
    NoSource,
    /// The search was cancelled.
    #[error("The search was cancelled.")]
    Cancelled,
}

// ---------------------------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------------------------

/// One stored candidate: an offset and its score (lower is better).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// `(dx, dy)` in analysis pixels: the pixel `p` is copied from `p + offset`.
    pub offset: [i16; 2],
    /// The whole score at full resolution.
    pub score: f64,
    /// The rim term alone (0 for a perfect match of the band, about 2 for an unrelated noise pattern).
    pub rim: f64,
}

/// The heal of one segment of a piece.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentHeal {
    /// The segment's place in the piece (0 for a piece in one segment).
    pub index: usize,
    /// The pixels of `H_d` the segment covers.
    pub area_px: u64,
    /// The search radius used, in pixels.
    pub radius_px: f64,
    /// The best [`STORED_CANDIDATES`] offsets, sorted by `(score, dy, dx)`. Empty when the offset is manual.
    pub candidates: Vec<Candidate>,
    /// The offset the apply uses.
    pub chosen: [i16; 2],
    /// Where `chosen` is in `candidates` (`variant` wrapped); 0 for a manual offset.
    pub rank: usize,
    /// The offset was dragged by the person (no search ran).
    pub manual: bool,
    /// Whether `chosen` meets the constraints (always true for a searched one; a dragged one is checked).
    pub valid: bool,
}

/// What the thin class does with a piece.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinPath {
    /// A source matches the rim's structure: the copy of section 3.4.
    Copy,
    /// No source does: Telea's diffusion plus the source's high band ([`HealContext::thin_fill`]).
    Diffusion,
}

/// The choice of the thin class for a piece under `0.0015 L`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThinChoice {
    /// The path.
    pub path: ThinPath,
    /// The worst (over the segments) `rim` of the segment's best candidate that the choice read.
    pub rim: f64,
}

/// The heal of one piece.
#[derive(Debug, Clone, PartialEq)]
pub struct PieceHeal {
    /// The piece's index in the hole.
    pub piece: usize,
    /// The box of the piece's `H_d` (the pixels the offsets cover).
    pub footprint: Area,
    /// How the heal is made, by the piece's thickness.
    pub path: HealPath,
    /// The choice of the thin class (for [`HealPath::Diffusion`] only).
    pub thin: Option<ThinChoice>,
    /// The segments (one for a piece of at most [`SEGMENT_MAX`] `L`).
    pub segments: Vec<SegmentHeal>,
    segment_of: Vec<u16>,
}

impl PieceHeal {
    /// The segment of a pixel of the piece's `H_d`, if it is one.
    #[must_use]
    pub fn segment_at(&self, x: i64, y: i64) -> Option<usize> {
        let f = &self.footprint;
        if x < f.x || y < f.y || x >= f.x1() || y >= f.y1() {
            return None;
        }
        let s = self.segment_of[(y - f.y) as usize * f.w + (x - f.x) as usize];
        (s != u16::MAX).then_some(s as usize)
    }

    /// The offset at a pixel of the piece's `H_d` (`None` outside it).
    #[must_use]
    pub fn offset_at(&self, x: i64, y: i64) -> Option<[i16; 2]> {
        self.segment_at(x, y).map(|s| self.segments[s].chosen)
    }

    /// The field the apply reads (`ym_color::removal::Base::Heal`), over the box of `H_d`: the segment's offset on
    /// every pixel of `H_d`, `[0, 0]` elsewhere in the box.
    #[must_use]
    pub fn offset_field(&self) -> OffsetField {
        let f = self.footprint;
        OffsetField::from_fn(Window::new(f.x, f.y, f.w, f.h), |x, y| {
            self.offset_at(x, y).unwrap_or([0, 0])
        })
    }
}

// ---------------------------------------------------------------------------------------------
// The context: a hole, its labels and the sets
// ---------------------------------------------------------------------------------------------

/// A hole made ready for heals: the pieces' pixels labelled, with the forbidden and allowed sets.
pub struct HealContext<'a> {
    hole: &'a Hole,
    forbidden: Option<&'a Mask>,
    allowed: Option<&'a Mask>,
    holes: Option<&'a Mask>,
    cancelled: Option<&'a (dyn Fn() -> bool + Sync)>,
    labels: Vec<u32>,
}

impl std::fmt::Debug for HealContext<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HealContext")
            .field("hole", &self.hole)
            .finish_non_exhaustive()
    }
}

const NO_LABEL: u32 = u32::MAX;

impl<'a> HealContext<'a> {
    /// Labels the pieces of `hole` (8-connected, in reading order, as OR-05 numbers them).
    ///
    /// `forbidden` is the filled areas of the node's other removals (and of earlier Removal nodes); sources are never
    /// there. `allowed`, when given (a hole on skin), is the only place a source may be (section 3.5).
    ///
    /// # Errors
    /// [`HealError::InconsistentHole`] when the mask's connected pieces are not the hole's piece list.
    pub fn new(
        hole: &'a Hole,
        forbidden: Option<&'a Mask>,
        allowed: Option<&'a Mask>,
    ) -> Result<Self, HealError> {
        let win = hole.mask.window;
        let mut labels = vec![NO_LABEL; win.w * win.h];
        let mut count = 0u32;
        let mut stack: Vec<(i64, i64)> = Vec::new();
        for y in win.y..win.y1() {
            for x in win.x..win.x1() {
                let i = (y - win.y) as usize * win.w + (x - win.x) as usize;
                if !hole.mask.in_hole(x, y) || labels[i] != NO_LABEL {
                    continue;
                }
                labels[i] = count;
                stack.push((x, y));
                while let Some((cx, cy)) = stack.pop() {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let (nx, ny) = (cx + dx, cy + dy);
                            if !hole.mask.in_hole(nx, ny) {
                                continue;
                            }
                            let j = (ny - win.y) as usize * win.w + (nx - win.x) as usize;
                            if labels[j] == NO_LABEL {
                                labels[j] = count;
                                stack.push((nx, ny));
                            }
                        }
                    }
                }
                count += 1;
            }
        }
        if count as usize != hole.pieces.len() {
            return Err(HealError::InconsistentHole);
        }
        Ok(Self {
            hole,
            forbidden,
            allowed,
            holes: None,
            cancelled: None,
            labels,
        })
    }

    /// The other holes **themselves**, without the margin `forbidden` has round them: what the comparison band leaves out when
    /// the band with the margin finds nothing (section 3.4, the ladder). The margin bounds where a source may lie only.
    #[must_use]
    pub fn with_holes(mut self, holes: Option<&'a Mask>) -> Self {
        self.holes = holes;
        self
    }

    /// Asked between the steps of a search.
    #[must_use]
    pub fn with_cancel(mut self, cancelled: &'a (dyn Fn() -> bool + Sync)) -> Self {
        self.cancelled = Some(cancelled);
        self
    }

    fn label_at(&self, x: i64, y: i64) -> u32 {
        let win = &self.hole.mask.window;
        if x < win.x || y < win.y || x >= win.x1() || y >= win.y1() {
            return NO_LABEL;
        }
        self.labels[(y - win.y) as usize * win.w + (x - win.x) as usize]
    }

    /// The search radius of a piece in pixels (before a cap).
    fn radius_px(&self, k: usize) -> f64 {
        let p = &self.hole.pieces[k];
        let l = self.hole.frame.long_edge() as f64;
        (SEARCH_RADIUS_PER_T * p.thickness).clamp(SEARCH_RADIUS_MIN, SEARCH_RADIUS_MAX) * l
    }

    /// The search radius of a piece in pixels with the caller's cap, without and with its widening.
    fn radii_px(&self, k: usize, opts: &HealOptions) -> (f64, f64) {
        let cap = opts.max_radius_px.unwrap_or(f64::INFINITY);
        let own = self.radius_px(k).min(cap);
        let most = (SEARCH_RADIUS_MAX * self.hole.frame.long_edge() as f64).min(cap);
        let steps = i32::try_from(opts.widen).unwrap_or(i32::MAX);
        let widened = (own * RADIUS_STEP.powi(steps)).min(most).max(own);
        (own.max(1.0), widened.max(1.0))
    }

    /// Whether a search of piece `k` with these options may still be widened.
    ///
    /// # Errors
    /// [`HealError::NoSuchPiece`].
    pub fn can_widen(&self, k: usize, opts: &HealOptions) -> Result<bool, HealError> {
        self.hole.pieces.get(k).ok_or(HealError::NoSuchPiece(k))?;
        let next = HealOptions {
            widen: opts.widen.saturating_add(1),
            ..*opts
        };
        Ok(self.radii_px(k, &next).1 > self.radii_px(k, opts).1)
    }

    fn rim_reach_px(&self) -> f64 {
        (RIM_BAND_FRACTION * self.hole.frame.long_edge() as f64).max(RIM_BAND_MIN_PX)
    }

    /// The window of the photo frame that [`Self::heal_piece`] needs for piece `k`: its box, grown by the search
    /// radius, the rim band, the edge band and a margin for the high-pass filter, cut to the photo.
    ///
    /// # Errors
    /// [`HealError::NoSuchPiece`].
    pub fn required_window(&self, k: usize, opts: &HealOptions) -> Result<Area, HealError> {
        let p = self.hole.pieces.get(k).ok_or(HealError::NoSuchPiece(k))?;
        let r = self.radii_px(k, opts).1;
        let halo = (r + self.rim_reach_px() + p.band_px).ceil() as usize + 2 + HP_RADIUS as usize;
        let frame = self.hole.frame;
        Ok(p.bbox.grown(halo, &Area::whole(frame.width, frame.height)))
    }

    /// The pixels of piece `k`'s `H_d`: `H` grown by the piece's own band, inside the hole's filled area, in reading
    /// order.
    fn footprint_cells(&self, k: usize) -> Vec<(i64, i64)> {
        let p = &self.hole.pieces[k];
        let frame = Area::whole(self.hole.frame.width, self.hole.frame.height);
        let g = p.bbox.grown(p.band_px.ceil() as usize + 1, &frame);
        let mut seed = vec![false; g.w * g.h];
        for y in g.y..g.y1() {
            for x in g.x..g.x1() {
                seed[(y - g.y) as usize * g.w + (x - g.x) as usize] =
                    self.label_at(x, y) == k as u32;
            }
        }
        let grown = dilate(&seed, g.w, g.h, p.band_px);
        let mut out = Vec::new();
        for y in g.y..g.y1() {
            for x in g.x..g.x1() {
                if grown[(y - g.y) as usize * g.w + (x - g.x) as usize]
                    && self.hole.mask.in_filled(x, y)
                {
                    out.push((x, y));
                }
            }
        }
        out
    }

    /// The pixels of piece `k` cut into segments along the main axis: the segment of each footprint cell.
    fn segment_ids(&self, k: usize, cells: &[(i64, i64)]) -> Vec<usize> {
        let l = self.hole.frame.long_edge() as f64;
        let hole_cells: Vec<(f64, f64)> = {
            let p = &self.hole.pieces[k];
            let mut v = Vec::new();
            for y in p.bbox.y..p.bbox.y1() {
                for x in p.bbox.x..p.bbox.x1() {
                    if self.label_at(x, y) == k as u32 {
                        v.push((x as f64, y as f64));
                    }
                }
            }
            v
        };
        let n = hole_cells.len() as f64;
        let (mx, my) = hole_cells
            .iter()
            .fold((0.0, 0.0), |a, c| (a.0 + c.0, a.1 + c.1));
        let (mx, my) = (mx / n, my / n);
        let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
        for &(x, y) in &hole_cells {
            let (dx, dy) = (x - mx, y - my);
            sxx += dx * dx;
            syy += dy * dy;
            sxy += dx * dy;
        }
        let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
        let (c, s) = (theta.cos(), theta.sin());
        let proj = |x: f64, y: f64| (x - mx) * c + (y - my) * s;
        let (lo, hi) = hole_cells
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |a, &(x, y)| {
                let t = proj(x, y);
                (a.0.min(t), a.1.max(t))
            });
        let extent = hi - lo + 1.0;
        let count = (extent / (SEGMENT_MAX * l)).ceil().max(1.0) as usize;
        if count <= 1 {
            return vec![0; cells.len()];
        }
        let step = extent / count as f64;
        cells
            .iter()
            .map(|&(x, y)| {
                let t = proj(x as f64, y as f64) - lo + 0.5;
                ((t / step).floor().max(0.0) as usize).min(count - 1)
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------------------------
// The pyramid
// ---------------------------------------------------------------------------------------------

/// One level of the pyramid over the padded, aligned grid.
struct Level {
    w: usize,
    h: usize,
    planes: [Vec<f32>; 3],
    /// The high-pass energy, summed over the channels.
    hp: Vec<f32>,
    /// A cell all of whose pixels may be copied from.
    src_ok: Vec<bool>,
    /// The number of cells left of each cell in its row that may not (`w + 1` a row): what a run of sources is checked with.
    no_src: Vec<u32>,
    /// A cell all of whose pixels may be compared (the rim band's cells): inside, not filled, not forbidden.
    tok: Vec<bool>,
}

fn box_mean_clamped(src: &[f32], w: usize, h: usize) -> Vec<f64> {
    let r = HP_RADIUS;
    let mut tmp = vec![0.0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0;
            for d in -r..=r {
                let xx = (x as i64 + d).clamp(0, w as i64 - 1) as usize;
                s += f64::from(src[y * w + xx]);
            }
            tmp[y * w + x] = s;
        }
    }
    let mut out = vec![0.0f64; w * h];
    let norm = ((2 * r + 1) * (2 * r + 1)) as f64;
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0;
            for d in -r..=r {
                let yy = (y as i64 + d).clamp(0, h as i64 - 1) as usize;
                s += tmp[yy * w + x];
            }
            out[y * w + x] = s / norm;
        }
    }
    out
}

fn hp_energy(planes: &[Vec<f32>; 3], w: usize, h: usize) -> Vec<f32> {
    let mut e = vec![0.0f64; w * h];
    for p in planes {
        let m = box_mean_clamped(p, w, h);
        for i in 0..w * h {
            let d = f64::from(p[i]) - m[i];
            e[i] += d * d;
        }
    }
    e.into_iter().map(|v| v as f32).collect()
}

/// [`Level::no_src`].
fn refused_before(src_ok: &[bool], w: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(src_ok.len() / w.max(1) * (w + 1));
    for row in src_ok.chunks_exact(w.max(1)) {
        let mut n = 0u32;
        out.push(0);
        for &ok in row {
            n += u32::from(!ok);
            out.push(n);
        }
    }
    out
}

/// The sum of the values and of their squares, in [`LANES`] partial sums added in a fixed order: the same bits on any
/// processor and thread count, and the compiler can take the lanes side by side.
fn sums_of(values: &[f32]) -> (f64, f64) {
    let (mut sum, mut squares) = ([0.0f64; LANES], [0.0f64; LANES]);
    let (chunks, rest) = values.as_chunks::<LANES>();
    for chunk in chunks {
        for i in 0..LANES {
            let v = f64::from(chunk[i]);
            sum[i] += v;
            squares[i] += v * v;
        }
    }
    for (i, &v) in rest.iter().enumerate() {
        let v = f64::from(v);
        sum[i] += v;
        squares[i] += v * v;
    }
    (sum.iter().sum(), squares.iter().sum())
}

/// The cells as runs along their rows, `(y, first x, one past the last)`.
fn runs_of(cells: &[(i32, i32)]) -> Vec<(i32, i32, i32)> {
    let mut sorted: Vec<(i32, i32)> = cells.iter().map(|&(x, y)| (y, x)).collect();
    sorted.sort_unstable();
    sorted.dedup();
    let mut out: Vec<(i32, i32, i32)> = Vec::new();
    for (y, x) in sorted {
        match out.last_mut() {
            Some((ry, _, end)) if *ry == y && *end == x => *end += 1,
            _ => out.push((y, x, x + 1)),
        }
    }
    out
}

fn coarsen(level: &Level) -> Level {
    let (w, h) = (level.w / 2, level.h / 2);
    let mut planes = [
        vec![0.0f32; w * h],
        vec![0.0f32; w * h],
        vec![0.0f32; w * h],
    ];
    let mut src_ok = vec![false; w * h];
    let mut tok = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let kids = [
                (2 * y) * level.w + 2 * x,
                (2 * y) * level.w + 2 * x + 1,
                (2 * y + 1) * level.w + 2 * x,
                (2 * y + 1) * level.w + 2 * x + 1,
            ];
            for (plane, src) in planes.iter_mut().zip(&level.planes) {
                let s: f64 = kids.iter().map(|&k| f64::from(src[k])).sum();
                plane[y * w + x] = (s / 4.0) as f32;
            }
            src_ok[y * w + x] = kids.iter().all(|&k| level.src_ok[k]);
            tok[y * w + x] = kids.iter().all(|&k| level.tok[k]);
        }
    }
    let hp = hp_energy(&planes, w, h);
    Level {
        w,
        h,
        planes,
        hp,
        no_src: refused_before(&src_ok, w),
        src_ok,
        tok,
    }
}

/// The aligned, padded grid of level 0: its corner in the photo frame and its size (multiples of `2^(levels-1)`).
#[derive(Clone, Copy)]
struct Grid {
    ox: i64,
    oy: i64,
    w: usize,
    h: usize,
}

fn grid_of(win: &Area, levels: usize) -> Grid {
    let s = 1i64 << (levels - 1);
    let ox = win.x.div_euclid(s) * s;
    let oy = win.y.div_euclid(s) * s;
    let w = ((win.x1() - ox + s - 1).div_euclid(s) * s) as usize;
    let h = ((win.y1() - oy + s - 1).div_euclid(s) * s) as usize;
    Grid { ox, oy, w, h }
}

// ---------------------------------------------------------------------------------------------
// The score
// ---------------------------------------------------------------------------------------------

struct BandStats {
    values: Vec<[f64; 3]>,
    mean: [f64; 3],
    var: [f64; 3],
    var_sum: f64,
    hp: f64,
}

// ---------------------------------------------------------------------------------------------
// The inside of a source
// ---------------------------------------------------------------------------------------------

/// Eight directions, 22.5 degrees apart, over half a turn (written out, so that no platform's `cos` is asked).
const DIRECTIONS: [(f64, f64); 8] = {
    const A: f64 = 0.923_879_532_511_286_7;
    const B: f64 = 0.382_683_432_365_089_8;
    const C: f64 = std::f64::consts::FRAC_1_SQRT_2;
    [
        (1.0, 0.0),
        (A, B),
        (C, C),
        (B, A),
        (0.0, 1.0),
        (-B, A),
        (-C, C),
        (-A, B),
    ]
};

/// One of the eight sectors of a segment round its middle, and what its inside may hold.
struct Sector {
    /// The segment's cells in the sector, as runs ([`runs_of`]).
    runs: Vec<(i32, i32, i32)>,
    /// The sector's share of the segment's cells.
    share: f64,
    cells: f64,
    /// The variance that is free inside it: [`INSIDE_ALLOWANCE`] times what the marked place leads one to expect.
    free: f64,
}

/// The octant of `(x, y)`, in exact integers.
fn octant(x: i64, y: i64) -> usize {
    let steep = usize::from(y.abs() > x.abs());
    4 * usize::from(y < 0) + 2 * usize::from(x < 0) + steep
}

/// What the marked place's band leads one to expect inside (section 3.4, step 3). Each pixel of the band has its
/// squared distance from the band's mean colour. The **quiet level** is the mean of the lower [`QUIET_SHARE`] of
/// these. A pixel inside may be busier where a straight line through it is busy in the band **at both ends** (an edge
/// or a wire going through the mark); what only touches the band on one side is not expected inside.
fn expected_inside(
    foot: &[(i32, i32)],
    band: &[(i32, i32)],
    values: &[[f64; 3]],
    mean: &[f64; 3],
    reach: f64,
) -> Vec<Sector> {
    let spread: Vec<f64> = values
        .iter()
        .map(|v| (0..3).map(|c| (v[c] - mean[c]) * (v[c] - mean[c])).sum())
        .collect();
    let quiet = {
        let mut sorted = spread.clone();
        sorted.sort_unstable_by(f64::total_cmp);
        let n = ((sorted.len().saturating_sub(1)) as f64 * QUIET_SHARE) as usize + 1;
        sorted.iter().take(n).sum::<f64>() / n as f64
    };

    // A grid over the footprint and the band.
    let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for &(x, y) in foot.iter().chain(band) {
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    let (w, h) = ((x1 - x0 + 1).max(0), (y1 - y0 + 1).max(0));
    let at = |x: i32, y: i32| -> Option<usize> {
        (x >= x0 && y >= y0 && x - x0 < w && y - y0 < h)
            .then(|| (y - y0) as usize * w as usize + (x - x0) as usize)
    };
    let mut inside = vec![false; w as usize * h as usize];
    for &(x, y) in foot {
        if let Some(i) = at(x, y) {
            inside[i] = true;
        }
    }
    let mut ring = vec![None; w as usize * h as usize];
    for (&(x, y), &d) in band.iter().zip(&spread) {
        if let Some(i) = at(x, y) {
            ring[i] = Some(d);
        }
    }

    // The mean of the band over `depth` steps past the segment, along one half line from a cell.
    let depth = reach.ceil() as usize + 1;
    let limit = (w + h) as usize + depth;
    let end = |x: i32, y: i32, (dx, dy): (f64, f64)| -> f64 {
        let (mut sum, mut seen, mut left, mut out) = (0.0f64, 0u32, depth, false);
        for step in 1..=limit {
            let t = step as f64;
            let cell = at(
                (f64::from(x) + t * dx).round() as i32,
                (f64::from(y) + t * dy).round() as i32,
            );
            out |= cell.is_none_or(|i| !inside[i]);
            if !out {
                continue;
            }
            if let Some(d) = cell.and_then(|i| ring[i]) {
                sum += d;
                seen += 1;
            }
            left -= 1;
            if left == 0 {
                break;
            }
        }
        sum / f64::from(seen.max(1))
    };

    let n = foot.len() as i64;
    let (sx, sy) = foot.iter().fold((0i64, 0i64), |a, &(x, y)| {
        (a.0 + i64::from(x), a.1 + i64::from(y))
    });
    let stride = ((foot.len() as f64 / THROUGH_SAMPLES as f64).sqrt().ceil() as i32).max(1);
    let mut cells: [Vec<(i32, i32)>; 8] = Default::default();
    let mut level = [0.0f64; 8];
    let mut sampled = [0u32; 8];
    for &(x, y) in foot {
        let k = octant(n * i64::from(x) - sx, n * i64::from(y) - sy);
        cells[k].push((x, y));
        if x % stride == 0 && y % stride == 0 {
            let through = DIRECTIONS.iter().fold(0.0f64, |best, &(dx, dy)| {
                best.max(end(x, y, (dx, dy)).min(end(x, y, (-dx, -dy))))
            });
            level[k] += through.max(quiet);
            sampled[k] += 1;
        }
    }
    cells
        .iter()
        .zip(level.iter().zip(&sampled))
        .filter(|(c, _)| !c.is_empty())
        .map(|(c, (&sum, &m))| Sector {
            runs: runs_of(c),
            share: c.len() as f64 / foot.len() as f64,
            cells: c.len() as f64,
            free: INSIDE_ALLOWANCE * (if m == 0 { quiet } else { sum / f64::from(m) })
                + VARIANCE_FLOOR,
        })
        .collect()
}

struct Scorer<'a> {
    level: &'a Level,
    /// The cells that must be valid sources, the segment's `H_d` and its band, as runs ([`runs_of`]).
    src: Vec<(i32, i32, i32)>,
    band: Vec<(i32, i32)>,
    stats: BandStats,
    /// The segment's `H_d` by sectors, with what each may hold.
    inside: Vec<Sector>,
    /// The size of a level pixel in level-0 pixels.
    scale: f64,
    radius: f64,
}

#[derive(Clone, Copy)]
struct Scored {
    score: f64,
    rim: f64,
}

impl<'a> Scorer<'a> {
    fn new(
        level: &'a Level,
        footprint: Vec<(i32, i32)>,
        band: Vec<(i32, i32)>,
        scale: f64,
        reach: f64,
        radius: f64,
    ) -> Option<Self> {
        if band.is_empty() {
            return None;
        }
        let n = band.len() as f64;
        let values: Vec<[f64; 3]> = band
            .iter()
            .map(|&(x, y)| {
                let i = y as usize * level.w + x as usize;
                [
                    f64::from(level.planes[0][i]),
                    f64::from(level.planes[1][i]),
                    f64::from(level.planes[2][i]),
                ]
            })
            .collect();
        let mut mean = [0.0; 3];
        for v in &values {
            for c in 0..3 {
                mean[c] += v[c];
            }
        }
        for m in &mut mean {
            *m /= n;
        }
        let mut var = [0.0; 3];
        for v in &values {
            for c in 0..3 {
                var[c] += (v[c] - mean[c]) * (v[c] - mean[c]);
            }
        }
        for v in &mut var {
            *v /= n;
        }
        let hp = band
            .iter()
            .map(|&(x, y)| f64::from(level.hp[y as usize * level.w + x as usize]))
            .sum::<f64>()
            / n;
        let var_sum = var.iter().sum();
        let inside = if footprint.len() >= INSIDE_MIN_CELLS {
            expected_inside(&footprint, &band, &values, &mean, reach)
        } else {
            Vec::new()
        };
        let mut src = footprint;
        src.extend(band.iter().copied());
        let src = runs_of(&src);
        Some(Self {
            level,
            src,
            band,
            stats: BandStats {
                values,
                mean,
                var,
                var_sum,
                hp,
            },
            inside,
            scale,
            radius,
        })
    }

    /// The score of the offset `(dx, dy)` in this level's pixels, or `None` if it breaks a constraint.
    fn eval(&self, dx: i64, dy: i64) -> Option<Scored> {
        let lv = self.level;
        let (w, h) = (lv.w as i64, lv.h as i64);
        // Run by run, not cell by cell: a search that finds nothing looks at millions of offsets.
        for &(y, x0, x1) in &self.src {
            let (from, to, ny) = (i64::from(x0) + dx, i64::from(x1) + dx, i64::from(y) + dy);
            if from < 0 || ny < 0 || to > w || ny >= h {
                return None;
            }
            let row = (ny * (w + 1)) as usize;
            if lv.no_src[row + to as usize] != lv.no_src[row + from as usize] {
                return None;
            }
        }
        let n = self.band.len() as f64;
        let mut sum_s = [0.0f64; 3];
        let mut sum_ss = [0.0f64; 3];
        let mut sum_as = [0.0f64; 3];
        let mut sum_hp = 0.0f64;
        for (&(x, y), a) in self.band.iter().zip(&self.stats.values) {
            let i = ((i64::from(y) + dy) * w + i64::from(x) + dx) as usize;
            for c in 0..3 {
                let s = f64::from(lv.planes[c][i]);
                sum_s[c] += s;
                sum_ss[c] += s * s;
                sum_as[c] += a[c] * s;
            }
            sum_hp += f64::from(lv.hp[i]);
        }
        let mut msd = 0.0;
        let mut tone = 0.0;
        let mean_s = sum_s.map(|s| s / n);
        for c in 0..3 {
            let ms = mean_s[c];
            let var_s = (sum_ss[c] / n - ms * ms).max(0.0);
            let cov = sum_as[c] / n - self.stats.mean[c] * ms;
            msd += (self.stats.var[c] + var_s - 2.0 * cov).max(0.0);
            let excess =
                ((self.stats.mean[c] - ms).abs() - TONE_FREE_CODES).max(0.0) / TONE_SCALE_CODES;
            tone += excess * excess;
        }
        let rim = msd / (self.stats.var_sum + VARIANCE_FLOOR);
        let e_s = sum_hp / n;
        let tex = ((self.stats.hp + VARIANCE_FLOOR) / (e_s + VARIANCE_FLOOR)).ln();
        let dist = ((dx * dx + dy * dy) as f64).sqrt() * self.scale / self.radius;
        let outside = rim + W_TEXTURE * tex * tex + W_TONE * tone + W_DIST * dist * dist;
        let held = (W_INSIDE * self.excess_inside(dx, dy, &mean_s)).min(INSIDE_MOST);
        let score = outside * (1.0 + held);
        score.is_finite().then_some(Scored { score, rim })
    }

    /// How much more the inside of the source at `(dx, dy)` holds than the marked place leads one to expect: over the
    /// sectors, the squared logarithm of how far the variance about **the source's own band** is above what is free
    /// (0 where it is not; less never counts). `mean_s` is the source band's mean.
    fn excess_inside(&self, dx: i64, dy: i64, mean_s: &[f64; 3]) -> f64 {
        let lv = self.level;
        let row = lv.w as i64;
        let square: f64 = mean_s.iter().map(|m| m * m).sum();
        let mut excess = 0.0;
        for sector in &self.inside {
            // The sums of red, green and blue and of their squares added up, run by run in a fixed order.
            let mut s = [0.0f64; 4];
            for &(y, x0, x1) in &sector.runs {
                let at = (i64::from(y) + dy) * row + dx;
                let span = (at + i64::from(x0)) as usize..(at + i64::from(x1)) as usize;
                for (c, plane) in lv.planes.iter().enumerate() {
                    let (sum, squares) = sums_of(&plane[span.clone()]);
                    s[c] += sum;
                    s[3] += squares;
                }
            }
            let cross: f64 = (0..3).map(|c| mean_s[c] * s[c]).sum();
            let variance = (s[3] - 2.0 * cross) / sector.cells + square;
            if variance > sector.free {
                let over = (variance / sector.free).ln();
                excess += sector.share * over * over;
            }
        }
        excess
    }
}

fn order(a: &(i64, i64, Scored), b: &(i64, i64, Scored)) -> std::cmp::Ordering {
    a.2.score
        .total_cmp(&b.2.score)
        .then(a.1.cmp(&b.1))
        .then(a.0.cmp(&b.0))
}

/// The best `keep` of the scored offsets, in the order of the scores (ties by `(dy, dx)`), at least
/// [`MIN_SEPARATION_PX`] apart.
fn select(mut scored: Vec<(i64, i64, Scored)>, keep: usize) -> Vec<(i64, i64, Scored)> {
    scored.sort_by(order);
    let mut out: Vec<(i64, i64, Scored)> = Vec::with_capacity(keep);
    for s in scored {
        if out.iter().all(|k| {
            (k.0 - s.0).abs() >= MIN_SEPARATION_PX || (k.1 - s.1).abs() >= MIN_SEPARATION_PX
        }) {
            out.push(s);
            if out.len() == keep {
                break;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// The heal of a piece
// ---------------------------------------------------------------------------------------------

fn levels_for(thickness_px: f64, win: &Area) -> usize {
    let mut n = PYRAMID_MIN_LEVELS;
    let mut t = thickness_px / (1u64 << (PYRAMID_MIN_LEVELS - 1)) as f64;
    while t >= PYRAMID_PIECE_PX && n < PYRAMID_MAX_LEVELS {
        n += 1;
        t /= 2.0;
    }
    // Keep the top level at least 8 pixels across.
    let small = win.w.min(win.h).max(1);
    while n > 1 && (small >> (n - 1)) < 8 {
        n -= 1;
    }
    n
}

impl HealContext<'_> {
    /// Finds the offsets of piece `k` from `picture`.
    ///
    /// `picture` must cover [`Self::required_window`] to find every source the radius allows; a smaller picture
    /// limits the sources to what it covers (and a picture that does not cover the piece's rim has no rim to
    /// compare: [`HealError::NoRim`]).
    ///
    /// # Errors
    /// [`HealError::BadPicture`], [`HealError::NoSuchPiece`], [`HealError::NoRim`] when the band has no usable
    /// pixel, [`HealError::NoSource`] when no offset meets the constraints. A manual offset never searches and
    /// cannot fail for these reasons (an unusable one is reported in [`SegmentHeal::valid`]).
    pub fn heal_piece(
        &self,
        k: usize,
        picture: &Picture<'_>,
        opts: &HealOptions,
    ) -> Result<PieceHeal, HealError> {
        if !picture.valid() {
            return Err(HealError::BadPicture);
        }
        let piece = self.hole.pieces.get(k).ok_or(HealError::NoSuchPiece(k))?;
        let frame = Area::whole(self.hole.frame.width, self.hole.frame.height);
        let cells = self.footprint_cells(k);
        let seg_of_cell = self.segment_ids(k, &cells);
        let n_seg = seg_of_cell.iter().copied().max().map_or(1, |m| m + 1);
        let (own_radius, radius) = self.radii_px(k, opts);
        let reach = self.rim_reach_px();
        let levels = levels_for(piece.thickness_px, &picture.window);
        let grid = grid_of(&picture.window, levels);
        let (src_ok0, tok0) = self.masks(&grid, picture, &frame);
        let pyramid = build_pyramid(self.level0(&grid, picture, src_ok0, tok0), levels);
        // The same with a comparison band that leaves out the holes themselves, made if the ladder gets there.
        let mut bare: Option<Vec<Level>> = None;

        // The footprint's box and the per-pixel segment table.
        let foot = bbox_of(&cells);
        let mut segment_of = vec![u16::MAX; foot.w * foot.h];
        for (&(x, y), &s) in cells.iter().zip(&seg_of_cell) {
            segment_of[(y - foot.y) as usize * foot.w + (x - foot.x) as usize] = s as u16;
        }

        let mut segments = Vec::with_capacity(n_seg);
        for s in 0..n_seg {
            let seg_cells: Vec<(i64, i64)> = cells
                .iter()
                .zip(&seg_of_cell)
                .filter(|&(_, &id)| id == s)
                .map(|(&c, _)| c)
                .collect();
            let local: Vec<(i32, i32)> = seg_cells
                .iter()
                .map(|&(x, y)| ((x - grid.ox) as i32, (y - grid.oy) as i32))
                .collect();
            let mut seg = SegmentHeal {
                index: s,
                area_px: seg_cells.len() as u64,
                radius_px: radius,
                candidates: Vec::new(),
                chosen: [0, 0],
                rank: 0,
                manual: false,
                valid: true,
            };
            if let Some(o) = opts.manual {
                seg.chosen = o;
                seg.manual = true;
                seg.valid = manual_valid(&pyramid[0], &local, reach, o);
            } else {
                let search = Search {
                    foot0: &local,
                    reach0: reach,
                    radius_px: radius,
                    norm_px: own_radius,
                    cancelled: self.cancelled,
                };
                // The ladder of section 3.4: each rung only where all before it found nothing, so a heal that has a
                // source at the first keeps it.
                let cands = match search.at_the_top(&pyramid) {
                    Err(HealError::NoRim | HealError::NoSource) => {
                        search.at_lower_levels(&pyramid).or_else(|e| {
                            if self.holes.is_none() || e == HealError::Cancelled {
                                return Err(e);
                            }
                            let bare = bare.get_or_insert_with(|| {
                                let tok = self.bare_tok(&grid, picture, &frame);
                                build_pyramid(
                                    self.level0(&grid, picture, pyramid[0].src_ok.clone(), tok),
                                    levels,
                                )
                            });
                            search
                                .at_the_top(bare)
                                .or_else(|_| search.at_lower_levels(bare))
                        })
                    }
                    found => found,
                }?;
                seg.rank = opts.variant as usize % cands.len();
                seg.chosen = cands[seg.rank].offset;
                seg.candidates = cands;
            }
            segments.push(seg);
        }

        let path = heal_path_of(piece.thickness);
        let thin = (path == HealPath::Diffusion).then(|| {
            let rim = segments
                .iter()
                .filter_map(|s| s.candidates.first().map(|c| c.rim))
                .fold(f64::NEG_INFINITY, f64::max);
            let copy = segments.iter().any(|s| s.manual) || rim <= THIN_COPY_MAX_RIM;
            ThinChoice {
                path: if copy {
                    ThinPath::Copy
                } else {
                    ThinPath::Diffusion
                },
                rim: if rim.is_finite() { rim } else { 0.0 },
            }
        });
        Ok(PieceHeal {
            piece: k,
            footprint: foot,
            path,
            thin,
            segments,
            segment_of,
        })
    }

    /// The level-0 masks over the padded grid: where a source may be and where the band may be.
    fn masks(&self, g: &Grid, pic: &Picture<'_>, frame: &Area) -> (Vec<bool>, Vec<bool>) {
        let allowed = self.allowed.map(|m| {
            // Erode with a one-pixel margin of "not allowed" so the grid's edge is not special.
            let (mw, mh) = (g.w + 2, g.h + 2);
            let mut bits = vec![false; mw * mh];
            for y in 0..g.h {
                for x in 0..g.w {
                    bits[(y + 1) * mw + x + 1] = m.get(g.ox + x as i64, g.oy + y as i64);
                }
            }
            let er = erode(&bits, mw, mh, SKIN_ERODE_PX);
            (er, mw)
        });
        let mut src_ok = vec![false; g.w * g.h];
        let mut tok = vec![false; g.w * g.h];
        for y in 0..g.h {
            for x in 0..g.w {
                let (ax, ay) = (g.ox + x as i64, g.oy + y as i64);
                let inside = pic.window.contains(&Area {
                    x: ax,
                    y: ay,
                    w: 1,
                    h: 1,
                }) && frame.contains(&Area {
                    x: ax,
                    y: ay,
                    w: 1,
                    h: 1,
                });
                if !inside {
                    continue;
                }
                let blocked = self.hole.mask.in_filled(ax, ay)
                    || self.forbidden.is_some_and(|m| m.get(ax, ay));
                if blocked {
                    continue;
                }
                let i = y * g.w + x;
                tok[i] = true;
                src_ok[i] = allowed
                    .as_ref()
                    .is_none_or(|(er, mw)| er[(y + 1) * mw + x + 1]);
            }
        }
        (src_ok, tok)
    }

    /// The level-0 cells a band may hold when it leaves out the holes themselves and no margin round them.
    fn bare_tok(&self, g: &Grid, pic: &Picture<'_>, frame: &Area) -> Vec<bool> {
        let mut tok = vec![false; g.w * g.h];
        for y in 0..g.h {
            for x in 0..g.w {
                let (ax, ay) = (g.ox + x as i64, g.oy + y as i64);
                let one = Area {
                    x: ax,
                    y: ay,
                    w: 1,
                    h: 1,
                };
                tok[y * g.w + x] = pic.window.contains(&one)
                    && frame.contains(&one)
                    && !self.hole.mask.in_filled(ax, ay)
                    && !self.holes.is_some_and(|m| m.get(ax, ay));
            }
        }
        tok
    }

    fn level0(&self, g: &Grid, pic: &Picture<'_>, src_ok: Vec<bool>, tok: Vec<bool>) -> Level {
        let w = &pic.window;
        let mut planes = [
            vec![0.0f32; g.w * g.h],
            vec![0.0f32; g.w * g.h],
            vec![0.0f32; g.w * g.h],
        ];
        for y in 0..g.h {
            let sy = (g.oy + y as i64).clamp(w.y, w.y1() - 1);
            for x in 0..g.w {
                let sx = (g.ox + x as i64).clamp(w.x, w.x1() - 1);
                let si = (sy - w.y) as usize * w.w + (sx - w.x) as usize;
                for (plane, src) in planes.iter_mut().zip(&pic.planes) {
                    plane[y * g.w + x] = src[si];
                }
            }
        }
        let hp = hp_energy(&planes, g.w, g.h);
        Level {
            w: g.w,
            h: g.h,
            planes,
            hp,
            no_src: refused_before(&src_ok, g.w),
            src_ok,
            tok,
        }
    }
}

fn bbox_of(cells: &[(i64, i64)]) -> Area {
    let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
    for &(x, y) in cells {
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    if cells.is_empty() {
        return Area::whole(0, 0);
    }
    Area {
        x: x0,
        y: y0,
        w: (x1 - x0 + 1) as usize,
        h: (y1 - y0 + 1) as usize,
    }
}

/// The band of a footprint at one level: the cells within `reach` of it that may be compared (not in it).
fn band_cells(level: &Level, foot: &[(i32, i32)], reach: f64) -> Vec<(i32, i32)> {
    let pad = reach.ceil() as i64 + 1;
    let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
    for &(x, y) in foot {
        x0 = x0.min(i64::from(x));
        y0 = y0.min(i64::from(y));
        x1 = x1.max(i64::from(x));
        y1 = y1.max(i64::from(y));
    }
    let (x0, y0) = ((x0 - pad).max(0), (y0 - pad).max(0));
    let (x1, y1) = (
        (x1 + pad).min(level.w as i64 - 1),
        (y1 + pad).min(level.h as i64 - 1),
    );
    let (bw, bh) = ((x1 - x0 + 1) as usize, (y1 - y0 + 1) as usize);
    let mut seed = vec![false; bw * bh];
    for &(x, y) in foot {
        seed[(i64::from(y) - y0) as usize * bw + (i64::from(x) - x0) as usize] = true;
    }
    let grown = dilate(&seed, bw, bh, reach);
    let mut out = Vec::new();
    for by in 0..bh {
        for bx in 0..bw {
            if grown[by * bw + bx] && !seed[by * bw + bx] {
                let (x, y) = (x0 as usize + bx, y0 as usize + by);
                if level.tok[y * level.w + x] {
                    out.push((x as i32, y as i32));
                }
            }
        }
    }
    out
}

/// The footprint at level `l` from the footprint at level 0: the cells holding any of its pixels, in reading order.
fn coarse_footprint(foot0: &[(i32, i32)], l: usize) -> Vec<(i32, i32)> {
    let mut v: Vec<(i32, i32)> = foot0.iter().map(|&(x, y)| (x >> l, y >> l)).collect();
    v.sort_by_key(|&(x, y)| (y, x));
    v.dedup();
    v
}

fn manual_valid(base: &Level, foot0: &[(i32, i32)], reach: f64, o: [i16; 2]) -> bool {
    let band = band_cells(base, foot0, reach);
    let (w, h) = (base.w as i64, base.h as i64);
    foot0.iter().chain(band.iter()).all(|&(x, y)| {
        let (nx, ny) = (
            i64::from(x) + i64::from(o[0]),
            i64::from(y) + i64::from(o[1]),
        );
        nx >= 0 && ny >= 0 && nx < w && ny < h && base.src_ok[(ny * w + nx) as usize]
    })
}

fn build_pyramid(base: Level, levels: usize) -> Vec<Level> {
    let mut pyramid = vec![base];
    for _ in 1..levels {
        let next = coarsen(pyramid.last().expect("the pyramid has a level 0")); // invariant: just pushed
        pyramid.push(next);
    }
    pyramid
}

/// What one segment's search looks for, over whichever pyramid and from whichever level.
struct Search<'a> {
    foot0: &'a [(i32, i32)],
    reach0: f64,
    /// How far offsets reach.
    radius_px: f64,
    /// The radius the distance term is measured against: the piece's own, however far the search reaches.
    norm_px: f64,
    cancelled: Option<&'a (dyn Fn() -> bool + Sync)>,
}

impl Search<'_> {
    fn at_the_top(&self, pyramid: &[Level]) -> Result<Vec<Candidate>, HealError> {
        search_segment(pyramid, self)
    }

    /// A coarse cell may be copied from only if all four below may, so a narrow place to copy from vanishes level by level.
    /// This starts one level lower, then the next, down to level 0, and stops at the first that finds anything.
    fn at_lower_levels(&self, pyramid: &[Level]) -> Result<Vec<Candidate>, HealError> {
        let mut last = HealError::NoSource;
        for levels in (1..pyramid.len()).rev() {
            match search_segment(&pyramid[..levels], self) {
                Err(e @ (HealError::NoRim | HealError::NoSource)) => last = e,
                found => return found,
            }
        }
        Err(last)
    }
}

fn search_segment(pyramid: &[Level], search: &Search<'_>) -> Result<Vec<Candidate>, HealError> {
    let Search {
        foot0,
        reach0,
        radius_px,
        norm_px,
        cancelled,
    } = *search;
    let top = pyramid.len() - 1;
    let mut kept: Vec<(i64, i64, Scored)> = Vec::new();
    for l in (0..=top).rev() {
        if cancelled.is_some_and(|c| c()) {
            return Err(HealError::Cancelled);
        }
        let scale = (1u64 << l) as f64;
        let foot = coarse_footprint(foot0, l);
        let reach = (reach0 / scale).max(1.0);
        let band = band_cells(&pyramid[l], &foot, reach);
        let scorer =
            Scorer::new(&pyramid[l], foot, band, scale, reach, norm_px).ok_or(HealError::NoRim)?;
        let offsets: Vec<(i64, i64)> = if l == top {
            let r = radius_px / scale;
            let ri = r.ceil() as i64;
            let mut v = Vec::new();
            for dy in -ri..=ri {
                for dx in -ri..=ri {
                    if ((dx * dx + dy * dy) as f64) <= r * r && (dx, dy) != (0, 0) {
                        v.push((dx, dy));
                    }
                }
            }
            v
        } else {
            let mut v = Vec::with_capacity(kept.len() * 25);
            for &(kx, ky, _) in &kept {
                for dy in -REFINE_PX..=REFINE_PX {
                    for dx in -REFINE_PX..=REFINE_PX {
                        v.push((2 * kx + dx, 2 * ky + dy));
                    }
                }
            }
            v.sort_by_key(|&(dx, dy)| (dy, dx));
            v.dedup();
            v
        };
        // A cancel is asked about once a row; from then on every offset is skipped and the level is thrown away.
        let stop = AtomicBool::new(false);
        let scored: Vec<(i64, i64, Scored)> = offsets
            .par_iter()
            .filter_map(|&(dx, dy)| {
                if dx == 0 && cancelled.is_some_and(|c| c()) {
                    stop.store(true, Ordering::Relaxed);
                }
                if stop.load(Ordering::Relaxed) {
                    return None;
                }
                scorer.eval(dx, dy).map(|s| (dx, dy, s))
            })
            .collect();
        if cancelled.is_some_and(|c| c()) {
            return Err(HealError::Cancelled);
        }
        let keep = if l == 0 {
            STORED_CANDIDATES
        } else {
            KEEP_PER_LEVEL
        };
        kept = select(scored, keep);
        if kept.is_empty() {
            return Err(HealError::NoSource);
        }
    }
    let to_i16 = |v: i64| i16::try_from(v).map_err(|_| HealError::NoSource);
    kept.into_iter()
        .map(|(dx, dy, s)| {
            Ok(Candidate {
                offset: [to_i16(dx)?, to_i16(dy)?],
                score: s.score,
                rim: s.rim,
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// The diffusion path
// ---------------------------------------------------------------------------------------------

/// The base of a thin piece by diffusion: Telea's fill of `H_d`'s low band plus the source's high band, over a box.
#[derive(Debug, Clone, PartialEq)]
pub struct ThinFill {
    /// The box the values cover.
    pub window: Area,
    /// Red, green and blue codes for each pixel of the box (only the pixels of the piece's `H_d` are meant to be used).
    pub rgb: Vec<[f64; 3]>,
}

impl ThinFill {
    /// The value at a pixel (`None` outside the box).
    #[must_use]
    pub fn get(&self, x: i64, y: i64) -> Option<[f64; 3]> {
        let w = &self.window;
        if x < w.x || y < w.y || x >= w.x1() || y >= w.y1() {
            return None;
        }
        Some(self.rgb[(y - w.y) as usize * w.w + (x - w.x) as usize])
    }
}

impl HealContext<'_> {
    /// The diffusion fill of piece `k` over `picture` (the picture the node actually receives, so a change of grade
    /// changes it; **a pure function the apply can call**): every filled area of the hole is unknown, Telea's method
    /// fills it from the rim, and the high band of the source at `offset` (the pixel minus its 5 x 5 box mean) is added
    /// at every pixel of the piece's `H_d`. A source pixel outside the picture adds nothing.
    ///
    /// # Errors
    /// [`HealError::BadPicture`], [`HealError::NoSuchPiece`].
    pub fn thin_fill(
        &self,
        k: usize,
        picture: &Picture<'_>,
        offset: [i16; 2],
    ) -> Result<ThinFill, HealError> {
        if !picture.valid() {
            return Err(HealError::BadPicture);
        }
        let piece = self.hole.pieces.get(k).ok_or(HealError::NoSuchPiece(k))?;
        let cells = self.footprint_cells(k);
        Ok(thin_fill_over(
            picture,
            Area::whole(self.hole.frame.width, self.hole.frame.height),
            &cells,
            &|x, y| self.hole.mask.in_filled(x, y),
            piece.band_px,
            offset,
        ))
    }
}

/// [`HealContext::thin_fill`] without a hole: the diffusion fill of the pixels `cells` (the piece's `H_d`, in reading order)
/// over `picture`, with `unknown` saying which pixels are not known (every filled area of the removal), `band_px` the piece's band
/// (the margin of the window) and `frame` the photo's extent. This is what the render calls at apply time with the pieces it holds
/// (`ym_color::removal::PieceAnalysis` has no [`Hole`]).
#[must_use]
pub fn thin_fill_over(
    picture: &Picture<'_>,
    frame: Area,
    cells: &[(i64, i64)],
    unknown_at: &dyn Fn(i64, i64) -> bool,
    band_px: f64,
    offset: [i16; 2],
) -> ThinFill {
    let foot = bbox_of(cells);
    let halo = band_px.ceil() as usize + THIN_DIFFUSION_RADIUS_PX as usize + 3;
    let win = foot.grown(halo, &frame).intersect(&picture.window);
    let mut px = vec![[0.0f64; 3]; win.w * win.h];
    let mut unknown = vec![false; win.w * win.h];
    for y in win.y..win.y1() {
        for x in win.x..win.x1() {
            let i = (y - win.y) as usize * win.w + (x - win.x) as usize;
            px[i] = picture.at(x, y).unwrap_or([0.0; 3]);
            unknown[i] = unknown_at(x, y);
        }
    }
    telea::telea_fill(win.w, win.h, &mut px, &unknown, THIN_DIFFUSION_RADIUS_PX);
    let (dx, dy) = (i64::from(offset[0]), i64::from(offset[1]));
    let high = |x: i64, y: i64| -> [f64; 3] {
        let Some(c) = picture.at(x, y) else {
            return [0.0; 3];
        };
        let mut m = [0.0; 3];
        for yy in -HP_RADIUS..=HP_RADIUS {
            for xx in -HP_RADIUS..=HP_RADIUS {
                let w = &picture.window;
                let v = picture
                    .at(
                        (x + xx).clamp(w.x, w.x1() - 1),
                        (y + yy).clamp(w.y, w.y1() - 1),
                    )
                    .unwrap_or(c);
                for ch in 0..3 {
                    m[ch] += v[ch];
                }
            }
        }
        let n = ((2 * HP_RADIUS + 1) * (2 * HP_RADIUS + 1)) as f64;
        [c[0] - m[0] / n, c[1] - m[1] / n, c[2] - m[2] / n]
    };
    for &(x, y) in cells {
        if !win.contains(&Area { x, y, w: 1, h: 1 }) {
            continue;
        }
        let i = (y - win.y) as usize * win.w + (x - win.x) as usize;
        let h = high(x + dx, y + dy);
        for ch in 0..3 {
            px[i][ch] += h[ch];
        }
    }
    ThinFill {
        window: win,
        rgb: px,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A disc of radius 20 with a band of 6 round it, the band's colour `v(x, y)`; the free variance, over the sectors.
    fn free_inside(v: impl Fn(i32, i32) -> f64) -> Vec<f64> {
        let (mut foot, mut band) = (Vec::new(), Vec::new());
        for y in 0..60 {
            for x in 0..60 {
                let d2 = (x - 30) * (x - 30) + (y - 30) * (y - 30);
                if d2 <= 400 {
                    foot.push((x, y));
                } else if d2 <= 676 {
                    band.push((x, y));
                }
            }
        }
        let values: Vec<[f64; 3]> = band.iter().map(|&(x, y)| [v(x, y); 3]).collect();
        let n = values.len() as f64;
        let mean = [values.iter().map(|v| v[0]).sum::<f64>() / n; 3];
        expected_inside(&foot, &band, &values, &mean, 6.0)
            .iter()
            .map(|s| s.free)
            .collect()
    }

    /// A line through the mark is busy in the band at both ends and is expected inside; a bright edge that only
    /// touches one side of the band is not.
    #[test]
    fn a_line_through_is_expected_inside_and_a_rail_at_one_side_is_not() {
        let through = free_inside(|_, y| f64::from(u8::from((y - 30).abs() <= 2)));
        let rail = free_inside(|_, y| f64::from(u8::from(y >= 53)));
        assert_eq!((through.len(), rail.len()), (8, 8));
        // Every sector of this disc touches the line; those it lies in hold most of it.
        let most = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
        let least = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
        // The rail's side of the band moves the band's mean a little; nothing of the rail itself is expected inside.
        assert!(most(&rail) < 0.03, "{rail:?}");
        assert!(least(&through) > 2.0 * most(&rail), "{through:?} {rail:?}");
        assert!(most(&through) > 20.0 * most(&rail), "{through:?} {rail:?}");
    }

    #[test]
    fn the_octants_go_round() {
        let got: Vec<usize> = [
            (2, 1),
            (1, 2),
            (-1, 2),
            (-2, 1),
            (-2, -1),
            (-1, -2),
            (1, -2),
            (2, -1),
        ]
        .iter()
        .map(|&(x, y)| octant(x, y))
        .collect();
        let mut sorted = got.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, [0, 1, 2, 3, 4, 5, 6, 7], "{got:?}");
    }
}
