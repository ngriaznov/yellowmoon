//! The measured tables of the Reference Grade by a coding agent (`docs/35` sections 6.3 and 6.4): what the agent reads to
//! see how far a render is from the reference, and whether it has repainted an element flat.
//!
//! This is the proof of concept's `gaps.py` (`research/rg-agent/tools/`) and `palette.py --near` in Rust, on the display
//! CIELAB of two sRGB pictures, in `f64`, with no I/O:
//!
//! - the **gap table**: frame L\* p10, p50 and p90; the colour by tone rank (the darkest 30 %, the middle 40 % and the
//!   brightest 30 % of each picture's pixels); and every paired element's median L\*, hue and chroma, render against reference;
//! - the **shading table**: every element against the before picture, on its spread (L\* p90 minus p10) and, for a palette
//!   element, its own lightness. A flat-filled garment keeps its median and loses its folds; only the spread sees that.
//!
//! Tolerances: L\* 5, hue 10 degrees (judged only where both chromas are above 8), chroma 5 (judged where either is above 8).
//! Palette elements (a garment that takes another object's colour) are not judged on L\* against the reference. A flag is a
//! gap; a shading flag counts like a gap.
//!
//! [`check`] makes a [`GradeCheck`]; [`GradeCheck::summary`] is the count for the Rounds tab ("14 of 16 rows in tolerance; no flags");
//! [`GradeCheck::gap_text`] and [`GradeCheck::shading_text`] are the two tables as the agent reads them.

mod pairing;
mod text;

pub use pairing::{Element, ElementClass, pair_elements, region_element};

use crate::consts::{REC709, Vec3, linalg};
use crate::deltae::{d65_white_xyz, xyz_to_lab};
use crate::encode::srgb_decode;

/// The L\* tolerance of a gap.
pub const TOL_L: f64 = 5.0;
/// The hue tolerance of a gap, in degrees.
pub const TOL_HUE_DEG: f64 = 10.0;
/// The chroma tolerance of a gap.
pub const TOL_CHROMA: f64 = 5.0;
/// Below this chroma a colour is near grey: its hue means nothing and a chroma gap is not judged.
pub const CHROMA_MIN: f64 = 8.0;
/// A selection with fewer pixels has no statistics.
pub const STATS_MIN_PX: usize = 20;
/// A row with fewer pixels on either side is shown but not judged.
pub const ROW_MIN_PX: usize = 150;
/// *Flattened*: the element's spread ratio is below this times min(frame ratio, 1).
pub const SHADE_LOW: f64 = 0.6;
/// *Harsher*: the element's spread ratio is above this times max(frame ratio, 1).
pub const SHADE_HIGH: f64 = 1.7;
/// An element whose before spread is under this has no shading to lose.
pub const SHADE_MIN_SPREAD: f64 = 4.0;
/// *Repainted*: a palette element's own lightness moved this many L\* beyond the frame's own move.
pub const SHADE_REPAINT: f64 = 8.0;
/// The shading of an element with fewer pixels is not judged.
pub const SHADE_MIN_PX: usize = 150;
/// The darkest part of a picture that has a place in [`PaletteRow`] is a share of at least this.
const PALETTE_MIN_SHARE: f64 = 0.003;
/// A palette entry used by [`nearest_palette`] is a share of at least this.
const NEAR_MIN_SHARE: f64 = 0.01;
/// [`nearest_palette`] takes a colour no further than this from the element's hue, in degrees.
const NEAR_MAX_HUE_DEG: f64 = 70.0;

/// Why a picture or a region could not be measured.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum GradeCheckError {
    /// The buffer of a picture is not `width * height * 3` bytes.
    #[error("A picture of {width} by {height} pixels needs {expected} bytes, but it holds {len}.")]
    BadPicture {
        /// Width in pixels.
        width: usize,
        /// Height in pixels.
        height: usize,
        /// Bytes needed.
        expected: usize,
        /// Bytes given.
        len: usize,
    },
    /// The buffer of a mask is not `width * height` bytes.
    #[error("A mask of {width} by {height} pixels needs {expected} bytes, but it holds {len}.")]
    BadMask {
        /// Width in pixels.
        width: usize,
        /// Height in pixels.
        height: usize,
        /// Bytes needed.
        expected: usize,
        /// Bytes given.
        len: usize,
    },
    /// Two pictures that are compared differ in size.
    #[error(
        "The {which} is {width} by {height} pixels but the render is {render_width} by {render_height}."
    )]
    SizeMismatch {
        /// Which picture ("before picture" or a mask).
        which: &'static str,
        /// Its width.
        width: usize,
        /// Its height.
        height: usize,
        /// The render's width.
        render_width: usize,
        /// The render's height.
        render_height: usize,
    },
}

// ---------------------------------------------------------------------------------------------------------------------
// Pictures and areas
// ---------------------------------------------------------------------------------------------------------------------

/// A picture in display CIELAB (D65 white), made from sRGB 8-bit codes.
#[derive(Debug, Clone)]
pub struct LabPicture {
    width: usize,
    height: usize,
    l: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    chroma: Vec<f64>,
}

impl LabPicture {
    /// The CIELAB of `rgb`, `width * height` pixels of three sRGB 8-bit codes.
    ///
    /// # Errors
    /// [`GradeCheckError::BadPicture`] when the buffer has the wrong length.
    pub fn from_srgb8(width: usize, height: usize, rgb: &[u8]) -> Result<Self, GradeCheckError> {
        let expected = width * height * 3;
        if rgb.len() != expected {
            return Err(GradeCheckError::BadPicture {
                width,
                height,
                expected,
                len: rgb.len(),
            });
        }
        let lut: Vec<f64> = (0..=255u32)
            .map(|c| srgb_decode(f64::from(c) / 255.0))
            .collect();
        let m = REC709.rgb_to_xyz();
        let white = d65_white_xyz();
        let n = width * height;
        let (mut l, mut a, mut b, mut chroma) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for px in rgb.chunks_exact(3) {
            let lin: Vec3 = [
                lut[usize::from(px[0])],
                lut[usize::from(px[1])],
                lut[usize::from(px[2])],
            ];
            let lab = xyz_to_lab(linalg::mul_vec(&m, lin), white);
            l.push(lab[0]);
            a.push(lab[1]);
            b.push(lab[2]);
            chroma.push(lab[1].hypot(lab[2]));
        }
        Ok(Self {
            width,
            height,
            l,
            a,
            b,
            chroma,
        })
    }

    /// Width in pixels.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// The number of pixels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.l.len()
    }

    /// Whether the picture has no pixels.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.l.is_empty()
    }
}

/// An element's mask at the picture's size: 0 to 255 per pixel, counted where it is 128 or more (above one half).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElementMask {
    width: usize,
    height: usize,
    weights: Vec<u8>,
}

impl ElementMask {
    /// A mask from its 8-bit weights, row by row.
    ///
    /// # Errors
    /// [`GradeCheckError::BadMask`] when the buffer has the wrong length.
    pub fn new(width: usize, height: usize, weights: Vec<u8>) -> Result<Self, GradeCheckError> {
        let expected = width * height;
        if weights.len() != expected {
            return Err(GradeCheckError::BadMask {
                width,
                height,
                expected,
                len: weights.len(),
            });
        }
        Ok(Self {
            width,
            height,
            weights,
        })
    }

    /// Width in pixels.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// The weights, row by row.
    #[must_use]
    pub fn weights(&self) -> &[u8] {
        &self.weights
    }

    /// The number of counted pixels.
    #[must_use]
    pub fn counted(&self) -> usize {
        self.weights.iter().filter(|&&w| w >= 128).count()
    }
}

/// Where in a picture a side of a region looks.
#[derive(Debug, Clone, PartialEq)]
pub enum Area {
    /// The whole frame (narrowed by the side's tone band and hue family).
    Frame,
    /// An element's mask.
    Mask(ElementMask),
    /// Boxes `[x0, y0, x1, y1]` in fractions of the width and height, joined.
    Boxes(Vec<[f64; 4]>),
}

/// A tone band on L\*.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToneBand {
    /// L\* under 30.
    Shadows,
    /// L\* 30 to under 65.
    Midtones,
    /// L\* 65 and above.
    Highlights,
}

impl ToneBand {
    /// The three bands, dark to bright.
    pub const ALL: [Self; 3] = [Self::Shadows, Self::Midtones, Self::Highlights];

    /// The band of an L\* value.
    #[must_use]
    pub fn of(l: f64) -> Self {
        if l < 30.0 {
            Self::Shadows
        } else if l < 65.0 {
            Self::Midtones
        } else {
            Self::Highlights
        }
    }

    /// The plain name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Shadows => "shadows",
            Self::Midtones => "midtones",
            Self::Highlights => "highlights",
        }
    }

    fn rank(self) -> i32 {
        match self {
            Self::Shadows => 0,
            Self::Midtones => 1,
            Self::Highlights => 2,
        }
    }

    fn holds(self, l: f64) -> bool {
        Self::of(l) == self
    }
}

/// A display hue family (CIELAB hue angle of the display picture) or grey (chroma under 8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HueFamily {
    /// 345 to 25 degrees.
    Red,
    /// 25 to 65.
    Orange,
    /// 65 to 100.
    Yellow,
    /// 100 to 170.
    Green,
    /// 170 to 215.
    Cyan,
    /// 215 to 280.
    Blue,
    /// 280 to 320.
    Purple,
    /// 320 to 345.
    Magenta,
    /// Chroma under 8: no hue.
    Grey,
}

impl HueFamily {
    /// The eight coloured families in hue order.
    pub const COLOURED: [Self; 8] = [
        Self::Red,
        Self::Orange,
        Self::Yellow,
        Self::Green,
        Self::Cyan,
        Self::Blue,
        Self::Purple,
        Self::Magenta,
    ];

    /// The plain name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Red => "red",
            Self::Orange => "orange",
            Self::Yellow => "yellow",
            Self::Green => "green",
            Self::Cyan => "cyan",
            Self::Blue => "blue",
            Self::Purple => "purple",
            Self::Magenta => "magenta",
            Self::Grey => "grey",
        }
    }

    /// The family of a display hue angle in degrees (0 to 360).
    #[must_use]
    pub fn of_hue(h: f64) -> Self {
        for f in Self::COLOURED {
            if f.holds_hue(h) {
                return f;
            }
        }
        Self::Red
    }

    fn range(self) -> (f64, f64) {
        match self {
            Self::Red => (345.0, 25.0),
            Self::Orange => (25.0, 65.0),
            Self::Yellow => (65.0, 100.0),
            Self::Green => (100.0, 170.0),
            Self::Cyan => (170.0, 215.0),
            Self::Blue => (215.0, 280.0),
            Self::Purple => (280.0, 320.0),
            Self::Magenta | Self::Grey => (320.0, 345.0),
        }
    }

    fn holds_hue(self, h: f64) -> bool {
        let (lo, hi) = self.range();
        if lo < hi {
            h >= lo && h < hi
        } else {
            h >= lo || h < hi
        }
    }

    fn holds(self, a: f64, b: f64, chroma: f64) -> bool {
        match self {
            Self::Grey => chroma < CHROMA_MIN,
            _ => chroma >= CHROMA_MIN && self.holds_hue(hue_of(a, b)),
        }
    }
}

/// One side of a region: an area of a picture, narrowed by a tone band and a hue family.
#[derive(Debug, Clone, PartialEq)]
pub struct Side {
    /// Where to look.
    pub area: Area,
    /// Keep only pixels in this band.
    pub tone: Option<ToneBand>,
    /// Keep only pixels in this family (chroma at least 8, or the grey ones).
    pub hue: Option<HueFamily>,
}

impl Side {
    /// The whole frame.
    #[must_use]
    pub fn frame() -> Self {
        Self {
            area: Area::Frame,
            tone: None,
            hue: None,
        }
    }

    /// An element's mask.
    #[must_use]
    pub fn mask(mask: ElementMask) -> Self {
        Self {
            area: Area::Mask(mask),
            tone: None,
            hue: None,
        }
    }

    /// One box `[x0, y0, x1, y1]` in fractions of the width and height.
    #[must_use]
    pub fn boxed(b: [f64; 4]) -> Self {
        Self {
            area: Area::Boxes(vec![b]),
            tone: None,
            hue: None,
        }
    }

    /// The same side narrowed to a tone band and a hue family: the reference's colour in that band and family.
    #[must_use]
    pub fn narrowed(mut self, tone: Option<ToneBand>, hue: Option<HueFamily>) -> Self {
        self.tone = tone;
        self.hue = hue;
        self
    }

    pub(crate) fn select(
        &self,
        pic: &LabPicture,
        which: &'static str,
        render: (usize, usize),
    ) -> Result<Vec<bool>, GradeCheckError> {
        let (w, h) = (pic.width, pic.height);
        let mut sel = match &self.area {
            Area::Frame => vec![true; w * h],
            Area::Mask(m) => {
                if (m.width, m.height) != (w, h) {
                    return Err(GradeCheckError::SizeMismatch {
                        which,
                        width: m.width,
                        height: m.height,
                        render_width: render.0,
                        render_height: render.1,
                    });
                }
                m.weights.iter().map(|&v| v >= 128).collect()
            }
            Area::Boxes(boxes) => {
                let mut s = vec![false; w * h];
                for &[x0, y0, x1, y1] in boxes {
                    // The proof of concept truncates fractions of the frame to pixel indices.
                    let (xa, xb) = (frac_index(x0, w), frac_index(x1, w));
                    let (ya, yb) = (frac_index(y0, h), frac_index(y1, h));
                    for y in ya..yb {
                        s[y * w + xa.min(xb)..y * w + xb].fill(true);
                    }
                }
                s
            }
        };
        if self.tone.is_some() || self.hue.is_some() {
            for (i, s) in sel.iter_mut().enumerate() {
                if !*s {
                    continue;
                }
                if let Some(t) = self.tone
                    && !t.holds(pic.l[i])
                {
                    *s = false;
                    continue;
                }
                if let Some(f) = self.hue
                    && !f.holds(pic.a[i], pic.b[i], pic.chroma[i])
                {
                    *s = false;
                }
            }
        }
        Ok(sel)
    }
}

fn frac_index(f: f64, n: usize) -> usize {
    let v = (f * n as f64).trunc();
    if v.is_nan() || v <= 0.0 {
        0
    } else {
        (v as usize).min(n)
    }
}

/// How an element's colour is judged against the reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pair {
    /// The same kind of thing on both sides (sky to sky, skin to skin): L\*, hue and chroma are judged.
    Same,
    /// The reference's counterpart is a different object whose palette the element takes: L\* against the reference is
    /// shown but not judged, and the element's own lightness change is judged instead (shading table).
    Palette,
}

/// One element or region to compare.
#[derive(Debug, Clone, PartialEq)]
pub struct RegionSpec {
    /// The element's name in the tables.
    pub name: String,
    /// How it is paired.
    pub pair: Pair,
    /// Where it is in the render (and the before picture: the same pixels).
    pub render: Side,
    /// Where its counterpart is in the reference.
    pub reference: Side,
}

// ---------------------------------------------------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------------------------------------------------

/// The CIELAB statistics of a selection of pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stats {
    /// Pixels in the selection.
    pub n: usize,
    /// Their share of the frame.
    pub share: f64,
    /// L\* percentile 10.
    pub l10: f64,
    /// L\* median.
    pub l50: f64,
    /// L\* percentile 90.
    pub l90: f64,
    /// Mean a\*.
    pub a: f64,
    /// Mean b\*.
    pub b: f64,
    /// The hue of the mean colour, degrees 0 to 360.
    pub hue: f64,
    /// The mean per-pixel chroma.
    pub chroma: f64,
}

/// The hue angle of an (a\*, b\*) pair in degrees, 0 to 360.
#[must_use]
pub fn hue_of(a: f64, b: f64) -> f64 {
    b.atan2(a).to_degrees().rem_euclid(360.0)
}

/// The signed circular difference `h1 - h2` in degrees, in (-180, 180].
#[must_use]
pub fn hue_diff(h1: f64, h2: f64) -> f64 {
    let d = (h1 - h2 + 180.0).rem_euclid(360.0) - 180.0;
    if d == -180.0 { 180.0 } else { d }
}

/// Percentile `q` (0 to 100) of sorted values by linear interpolation (numpy's default).
fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    let pos = q / 100.0 * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

fn sorted_l(pic: &LabPicture, sel: &[bool]) -> Vec<f64> {
    let mut v: Vec<f64> = pic
        .l
        .iter()
        .zip(sel)
        .filter(|(_, s)| **s)
        .map(|(l, _)| *l)
        .collect();
    v.sort_by(f64::total_cmp);
    v
}

/// The statistics of the selected pixels; `None` under 20 pixels.
pub(crate) fn select_stats(pic: &LabPicture, sel: &[bool]) -> Option<Stats> {
    stats(pic, sel)
}

fn stats(pic: &LabPicture, sel: &[bool]) -> Option<Stats> {
    let n = sel.iter().filter(|s| **s).count();
    if n < STATS_MIN_PX {
        return None;
    }
    let l = sorted_l(pic, sel);
    let (mut sa, mut sb, mut sc) = (0.0, 0.0, 0.0);
    for (i, _) in sel.iter().enumerate().filter(|(_, s)| **s) {
        sa += pic.a[i];
        sb += pic.b[i];
        sc += pic.chroma[i];
    }
    let nf = n as f64;
    let (a, b) = (sa / nf, sb / nf);
    Some(Stats {
        n,
        share: nf / sel.len() as f64,
        l10: percentile_sorted(&l, 10.0),
        l50: percentile_sorted(&l, 50.0),
        l90: percentile_sorted(&l, 90.0),
        a,
        b,
        hue: hue_of(a, b),
        chroma: sc / nf,
    })
}

// ---------------------------------------------------------------------------------------------------------------------
// The palette of a picture and the nearest entry (palette.py)
// ---------------------------------------------------------------------------------------------------------------------

/// One entry of a picture's palette: a tone band and a hue family with at least 0.3 % of the frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaletteRow {
    /// The tone band.
    pub band: ToneBand,
    /// The hue family, or grey.
    pub family: HueFamily,
    /// Its statistics.
    pub stats: Stats,
}

/// The colours of a picture by tone band and hue family (`palette.py`).
#[must_use]
pub fn palette(pic: &LabPicture) -> Vec<PaletteRow> {
    let mut rows = Vec::new();
    for band in ToneBand::ALL {
        for family in HueFamily::COLOURED.into_iter().chain([HueFamily::Grey]) {
            let sel = Side::frame().narrowed(Some(band), Some(family)).select(
                pic,
                "picture",
                (pic.width, pic.height),
            );
            let Ok(sel) = sel else { continue };
            if let Some(stats) = stats(pic, &sel)
                && stats.share >= PALETTE_MIN_SHARE
            {
                rows.push(PaletteRow {
                    band,
                    family,
                    stats,
                });
            }
        }
    }
    rows
}

/// What [`nearest_palette`] found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Nearest {
    /// A colour of the reference to move the element toward.
    Colour(PaletteRow),
    /// The reference is grey at that lightness; bring the element down to this chroma.
    Grey(PaletteRow),
}

impl Nearest {
    /// The side of the reference to compare an element with: the reference frame in that band and family.
    #[must_use]
    pub fn side(&self) -> Side {
        let r = match self {
            Self::Colour(r) | Self::Grey(r) => r,
        };
        Side::frame().narrowed(Some(r.band), Some(r.family))
    }
}

/// The reference's palette entry nearest to an element of display hue `hue` (degrees) and lightness `l` (L\*): the same or the
/// nearest tone band, then the family nearest in hue that has at least 1 % of the frame; grey when there is none within 70 degrees
/// (`palette.py --near`). `None` when the reference has neither.
#[must_use]
pub fn nearest_palette(rows: &[PaletteRow], hue: f64, l: f64) -> Option<Nearest> {
    let want = ToneBand::of(l).rank();
    let cand: Vec<(i32, f64, &PaletteRow)> = rows
        .iter()
        .filter(|r| r.family != HueFamily::Grey && r.stats.share >= NEAR_MIN_SHARE)
        .map(|r| ((r.band.rank() - want).abs(), (r.stats.l50 - l).abs(), r))
        .collect();
    let best = cand.iter().map(|c| c.0).min().and_then(|mind| {
        cand.iter().filter(|c| c.0 == mind).min_by(|x, y| {
            let kx = hue_diff(x.2.stats.hue, hue).abs() + 0.2 * x.1;
            let ky = hue_diff(y.2.stats.hue, hue).abs() + 0.2 * y.1;
            kx.total_cmp(&ky)
        })
    });
    if let Some(b) = best
        && hue_diff(b.2.stats.hue, hue).abs() <= NEAR_MAX_HUE_DEG
    {
        return Some(Nearest::Colour(*b.2));
    }
    rows.iter()
        .filter(|r| r.family == HueFamily::Grey)
        .min_by_key(|r| (r.band.rank() - want).abs())
        .map(|r| Nearest::Grey(*r))
}

// ---------------------------------------------------------------------------------------------------------------------
// The tables
// ---------------------------------------------------------------------------------------------------------------------

/// What a gap row is out of tolerance on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GapFlag {
    /// L\* median gap (render minus reference).
    Lightness(f64),
    /// Hue gap in degrees (render minus reference).
    Hue(f64),
    /// Chroma gap (render minus reference).
    Chroma(f64),
}

/// The state of a gap row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowState {
    /// Compared.
    Judged,
    /// Fewer than 150 pixels on a side: shown, not judged.
    TooFew,
    /// A side has fewer than 20 pixels. Counts as a gap.
    Empty {
        /// True when it is the render's side that is empty (else the reference's).
        render: bool,
    },
}

/// The numbers of one side of a gap row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SideNumbers {
    /// Pixels.
    pub n: usize,
    /// Share of the frame.
    pub share: f64,
    /// Median L\*.
    pub l50: f64,
    /// Hue of the mean colour, degrees.
    pub hue: f64,
    /// Mean per-pixel chroma.
    pub chroma: f64,
}

impl From<&Stats> for SideNumbers {
    fn from(s: &Stats) -> Self {
        Self {
            n: s.n,
            share: s.share,
            l50: s.l50,
            hue: s.hue,
            chroma: s.chroma,
        }
    }
}

/// One row of the colour or region tables.
#[derive(Debug, Clone, PartialEq)]
pub struct GapRow {
    /// The row's name.
    pub name: String,
    /// A note (the shares of the frame; "palette").
    pub note: String,
    /// The render's numbers, when it has pixels.
    pub render: Option<SideNumbers>,
    /// The reference's numbers, when it has pixels.
    pub reference: Option<SideNumbers>,
    /// What happened to the row.
    pub state: RowState,
    /// Render minus reference, L\*. Zero when not both sides have numbers.
    pub d_l: f64,
    /// Hue gap in degrees, where both chromas are above 8.
    pub d_hue: Option<f64>,
    /// Render minus reference, chroma.
    pub d_chroma: f64,
    /// True when L\* is not judged (a palette element).
    pub palette: bool,
    /// What is out of tolerance.
    pub flags: Vec<GapFlag>,
}

impl GapRow {
    /// Whether the row counts as a gap: a flag, or an empty side.
    #[must_use]
    pub fn is_gap(&self) -> bool {
        !self.flags.is_empty() || matches!(self.state, RowState::Empty { .. })
    }

    /// Whether the row was judged at all (not "too few pixels").
    #[must_use]
    pub fn is_judged(&self) -> bool {
        self.state != RowState::TooFew
    }
}

/// The frame's L\* percentiles against the reference's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameRow {
    /// The render's p10, p50 and p90.
    pub render: [f64; 3],
    /// The reference's.
    pub reference: [f64; 3],
    /// The percentiles out of tolerance, as `(10 | 50 | 90, render minus reference)`.
    pub flags: [Option<f64>; 3],
}

impl FrameRow {
    /// Render minus reference at p10, p50 and p90.
    #[must_use]
    pub fn delta(&self) -> [f64; 3] {
        [0, 1, 2].map(|i| self.render[i] - self.reference[i])
    }

    /// How many percentiles are out of tolerance.
    #[must_use]
    pub fn flag_count(&self) -> usize {
        self.flags.iter().flatten().count()
    }
}

/// What a shading row is flagged for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadeFlag {
    /// The element lost its shading: its spread ratio is below 0.6 times min(frame ratio, 1).
    Flattened,
    /// The element got harsher: its spread ratio is above 1.7 times max(frame ratio, 1).
    Harsher,
    /// A palette element's own lightness moved more than 8 L\* beyond the frame's.
    Repainted,
}

impl ShadeFlag {
    /// The plain word.
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            Self::Flattened => "flattened",
            Self::Harsher => "harsher",
            Self::Repainted => "repainted",
        }
    }
}

/// An element's own lightness move beside the frame's (a palette element).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OwnMove {
    /// The element's median L\* change, render minus before.
    pub element: f64,
    /// The frame's.
    pub frame: f64,
    /// The first minus the second.
    pub diff: f64,
}

/// One row of the shading table.
#[derive(Debug, Clone, PartialEq)]
pub struct ShadeRow {
    /// The element's name.
    pub name: String,
    /// False when the element has too few pixels to judge.
    pub judged: bool,
    /// The spread (L\* p90 minus p10) in the before picture and in the render.
    pub spread: Option<[f64; 2]>,
    /// The spread ratio render over before, and its limits `(low, high)`; `None` when the before spread is under 4 L\*.
    pub ratio: Option<(f64, f64, f64)>,
    /// True when the shading test was skipped because the element is flat in the before picture.
    pub flat_skip: bool,
    /// The own-lightness move of a palette element.
    pub own: Option<OwnMove>,
    /// The flags.
    pub flags: Vec<ShadeFlag>,
}

/// The shading table: the whole frame's move and a row per element.
#[derive(Debug, Clone, PartialEq)]
pub struct ShadingTable {
    /// The frame's spread, before and render.
    pub frame_spread: [f64; 2],
    /// The frame's spread ratio, render over before.
    pub frame_ratio: f64,
    /// The frame's median L\* change.
    pub frame_move: f64,
    /// The rows.
    pub rows: Vec<ShadeRow>,
}

/// The count of a check, for the Rounds tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckSummary {
    /// Gap rows judged (the frame, the three tone ranks and the elements).
    pub rows: usize,
    /// Of those, the rows in tolerance.
    pub in_tolerance: usize,
    /// Shading flags (flattened, harsher, repainted).
    pub shading_flags: usize,
    /// Every gap: the flags of the gap rows, an empty side, and the shading flags (what "done" has to give reasons for).
    pub gaps: usize,
}

impl CheckSummary {
    /// The line of the Rounds tab: "14 of 16 rows in tolerance; no flags".
    #[must_use]
    pub fn line(&self) -> String {
        let flags = match self.shading_flags {
            0 => "no flags".to_owned(),
            1 => "1 flag".to_owned(),
            n => format!("{n} flags"),
        };
        format!(
            "{} of {} rows in tolerance; {flags}",
            self.in_tolerance, self.rows
        )
    }
}

/// The two tables of a render.
#[derive(Debug, Clone, PartialEq)]
pub struct GradeCheck {
    /// The render's size.
    pub size: (usize, usize),
    /// The reference's size.
    pub reference_size: (usize, usize),
    /// The frame's L\* percentiles.
    pub frame: FrameRow,
    /// Colour by tone rank (counted).
    pub ranks: Vec<GapRow>,
    /// Colour by absolute tone band (information, not counted).
    pub bands: Vec<GapRow>,
    /// The elements.
    pub regions: Vec<GapRow>,
    /// The shading table; `None` without a before picture or without elements.
    pub shading: Option<ShadingTable>,
}

impl GradeCheck {
    /// The count of the check.
    #[must_use]
    pub fn summary(&self) -> CheckSummary {
        let gap_rows: Vec<&GapRow> = self
            .ranks
            .iter()
            .chain(&self.regions)
            .filter(|r| r.is_judged())
            .collect();
        let rows = 1 + gap_rows.len();
        let bad = usize::from(self.frame.flag_count() > 0)
            + gap_rows.iter().filter(|r| r.is_gap()).count();
        let gap_flags: usize = self.frame.flag_count()
            + self
                .ranks
                .iter()
                .chain(&self.regions)
                .map(|r| {
                    if r.is_judged() {
                        r.flags.len().max(usize::from(r.is_gap()))
                    } else {
                        0
                    }
                })
                .sum::<usize>();
        let shading_flags = self
            .shading
            .as_ref()
            .map_or(0, |s| s.rows.iter().map(|r| r.flags.len()).sum());
        CheckSummary {
            rows,
            in_tolerance: rows - bad,
            shading_flags,
            gaps: gap_flags + shading_flags,
        }
    }

    /// The gap table as the agent reads it.
    #[must_use]
    pub fn gap_text(&self) -> String {
        text::gap_text(self)
    }

    /// The shading table as the agent reads it (an empty string without a shading table).
    #[must_use]
    pub fn shading_text(&self) -> String {
        text::shading_text(self)
    }
}

/// The inputs of [`check`].
#[derive(Debug, Clone, Copy)]
pub struct CheckInput<'a> {
    /// The render (or, for round 0, the before picture).
    pub render: &'a LabPicture,
    /// The reference.
    pub reference: &'a LabPicture,
    /// The before picture, the same size as the render; `None` leaves out the shading table.
    pub before: Option<&'a LabPicture>,
    /// The elements to compare.
    pub regions: &'a [RegionSpec],
}

fn gap_row(name: &str, sr: Option<Stats>, sf: Option<Stats>, note: &str, palette: bool) -> GapRow {
    let blank = |state| GapRow {
        name: name.to_owned(),
        note: note.to_owned(),
        render: sr.as_ref().map(SideNumbers::from),
        reference: sf.as_ref().map(SideNumbers::from),
        state,
        d_l: 0.0,
        d_hue: None,
        d_chroma: 0.0,
        palette,
        flags: Vec::new(),
    };
    let (Some(r), Some(f)) = (sr, sf) else {
        return blank(RowState::Empty {
            render: sr.is_none(),
        });
    };
    let d_l = r.l50 - f.l50;
    let d_chroma = r.chroma - f.chroma;
    let both = r.chroma > CHROMA_MIN && f.chroma > CHROMA_MIN;
    let d_hue = both.then(|| hue_diff(r.hue, f.hue));
    let mut row = blank(if r.n.min(f.n) < ROW_MIN_PX {
        RowState::TooFew
    } else {
        RowState::Judged
    });
    if row.state == RowState::Judged {
        row.d_l = d_l;
        row.d_hue = d_hue;
        row.d_chroma = d_chroma;
        if d_l.abs() > TOL_L && !palette {
            row.flags.push(GapFlag::Lightness(d_l));
        }
        if let Some(dh) = d_hue
            && dh.abs() > TOL_HUE_DEG
        {
            row.flags.push(GapFlag::Hue(dh));
        }
        if r.chroma.max(f.chroma) > CHROMA_MIN && d_chroma.abs() > TOL_CHROMA {
            row.flags.push(GapFlag::Chroma(d_chroma));
        }
    }
    row
}

fn rank_sel(sorted: &[f64], pic: &LabPicture, lo: f64, hi: f64) -> Vec<bool> {
    let (a, b) = (percentile_sorted(sorted, lo), percentile_sorted(sorted, hi));
    pic.l.iter().map(|&l| l >= a && l <= b).collect()
}

/// The 5 by 5 spread of a selection: L\* p90 minus p10 and the median, `None` under 150 pixels.
struct Shade {
    spread: f64,
    p50: f64,
}

fn shade(pic: &LabPicture, sel: &[bool]) -> Option<Shade> {
    if sel.iter().filter(|s| **s).count() < SHADE_MIN_PX {
        return None;
    }
    let l = sorted_l(pic, sel);
    Some(Shade {
        spread: percentile_sorted(&l, 90.0) - percentile_sorted(&l, 10.0),
        p50: percentile_sorted(&l, 50.0),
    })
}

fn ratio(a: f64, b: f64) -> f64 {
    if b > 1e-6 { a / b } else { f64::INFINITY }
}

/// Makes the gap table and, with a before picture, the shading table.
///
/// # Errors
/// [`GradeCheckError::SizeMismatch`] when the before picture or a render-side mask is not the render's size, or a reference-side
/// mask is not the reference's.
pub fn check(input: &CheckInput<'_>) -> Result<GradeCheck, GradeCheckError> {
    let (r, f) = (input.render, input.reference);
    let rsize = (r.width, r.height);
    if let Some(b) = input.before
        && (b.width, b.height) != rsize
    {
        return Err(GradeCheckError::SizeMismatch {
            which: "before picture",
            width: b.width,
            height: b.height,
            render_width: r.width,
            render_height: r.height,
        });
    }
    let all_r = vec![true; r.len()];
    let all_f = vec![true; f.len()];
    // The frame.
    let (fr, ff) = (stats(r, &all_r), stats(f, &all_f));
    let (fr, ff) = match (fr, ff) {
        (Some(a), Some(b)) => (a, b),
        _ => {
            // An empty picture: nothing to measure.
            let z = Stats {
                n: 0,
                share: 0.0,
                l10: 0.0,
                l50: 0.0,
                l90: 0.0,
                a: 0.0,
                b: 0.0,
                hue: 0.0,
                chroma: 0.0,
            };
            (z, z)
        }
    };
    let render = [fr.l10, fr.l50, fr.l90];
    let reference = [ff.l10, ff.l50, ff.l90];
    let mut flags = [None; 3];
    for i in 0..3 {
        let d = render[i] - reference[i];
        if d.abs() > TOL_L {
            flags[i] = Some(d);
        }
    }
    let frame = FrameRow {
        render,
        reference,
        flags,
    };
    // Colour by tone rank.
    let (sr_l, sf_l) = (sorted_l(r, &all_r), sorted_l(f, &all_f));
    let mut ranks = Vec::new();
    if !sr_l.is_empty() && !sf_l.is_empty() {
        for (name, lo, hi) in [
            ("shadows (darkest 30%)", 0.0, 30.0),
            ("midtones (middle 40%)", 30.0, 70.0),
            ("highlights (brightest 30%)", 70.0, 100.0),
        ] {
            let (a, b) = (
                stats(r, &rank_sel(&sr_l, r, lo, hi)),
                stats(f, &rank_sel(&sf_l, f, lo, hi)),
            );
            ranks.push(gap_row(name, a, b, "", false));
        }
    }
    // Colour by absolute band, for information.
    let mut bands = Vec::new();
    for band in ToneBand::ALL {
        let side = Side::frame().narrowed(Some(band), None);
        let (a, b) = (
            stats(r, &side.select(r, "render", rsize)?),
            stats(f, &side.select(f, "reference", rsize)?),
        );
        let note = match (&a, &b) {
            (Some(a), Some(b)) => {
                format!("share {:.0}% / {:.0}%", 100.0 * a.share, 100.0 * b.share)
            }
            _ => String::new(),
        };
        bands.push(gap_row(band.name(), a, b, &note, false));
    }
    // The elements.
    let mut regions = Vec::new();
    let mut picked: Vec<(&RegionSpec, Vec<bool>)> = Vec::new();
    for spec in input.regions {
        let sel_r = spec.render.select(r, "render mask", rsize)?;
        let sel_f = spec
            .reference
            .select(f, "reference mask", (f.width, f.height))?;
        let (a, b) = (stats(r, &sel_r), stats(f, &sel_f));
        let pal = spec.pair == Pair::Palette;
        let mut note = match (&a, &b) {
            (Some(a), Some(b)) => {
                format!("{:.0}% / {:.0}% of frame", 100.0 * a.share, 100.0 * b.share)
            }
            _ => String::new(),
        };
        if pal {
            note = if note.is_empty() {
                "palette".to_owned()
            } else {
                format!("{note} palette")
            };
        }
        regions.push(gap_row(&spec.name, a, b, &note, pal));
        picked.push((spec, sel_r));
    }
    // The shading.
    let shading = match input.before {
        Some(before) if !picked.is_empty() => Some(shading_table(r, before, &picked)),
        _ => None,
    };
    Ok(GradeCheck {
        size: rsize,
        reference_size: (f.width, f.height),
        frame,
        ranks,
        bands,
        regions,
        shading,
    })
}

fn shading_table(
    r: &LabPicture,
    before: &LabPicture,
    picked: &[(&RegionSpec, Vec<bool>)],
) -> ShadingTable {
    let all = vec![true; r.len()];
    let (fr, fa) = (shade(r, &all), shade(before, &all));
    let (frame_spread, frame_ratio, frame_move) = match (fr, fa) {
        (Some(a), Some(b)) => (
            [b.spread, a.spread],
            ratio(a.spread, b.spread),
            a.p50 - b.p50,
        ),
        _ => ([0.0; 2], 1.0, 0.0),
    };
    let mut rows = Vec::new();
    for (spec, sel) in picked {
        let (sr, sa) = (shade(r, sel), shade(before, sel));
        let (Some(sr), Some(sa)) = (sr, sa) else {
            rows.push(ShadeRow {
                name: spec.name.clone(),
                judged: false,
                spread: None,
                ratio: None,
                flat_skip: false,
                own: None,
                flags: Vec::new(),
            });
            continue;
        };
        let mut flags = Vec::new();
        let flat_skip = sa.spread < SHADE_MIN_SPREAD;
        let mut ratio_out = None;
        if !flat_skip {
            let rs = ratio(sr.spread, sa.spread);
            let (lo, hi) = (
                SHADE_LOW * frame_ratio.min(1.0),
                SHADE_HIGH * frame_ratio.max(1.0),
            );
            ratio_out = Some((rs, lo, hi));
            if rs < lo {
                flags.push(ShadeFlag::Flattened);
            }
            if rs > hi {
                flags.push(ShadeFlag::Harsher);
            }
        }
        let mut own = None;
        if spec.pair == Pair::Palette {
            let element = sr.p50 - sa.p50;
            let diff = element - frame_move;
            own = Some(OwnMove {
                element,
                frame: frame_move,
                diff,
            });
            if diff.abs() > SHADE_REPAINT {
                flags.push(ShadeFlag::Repainted);
            }
        }
        rows.push(ShadeRow {
            name: spec.name.clone(),
            judged: true,
            spread: Some([sa.spread, sr.spread]),
            ratio: ratio_out,
            flat_skip,
            own,
            flags,
        });
    }
    ShadingTable {
        frame_spread,
        frame_ratio,
        frame_move,
        rows,
    }
}
