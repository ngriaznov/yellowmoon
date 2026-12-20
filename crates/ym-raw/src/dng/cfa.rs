//! The strict reader of the colour filter array of a DNG: [`CfaLayout`] (`docs/38-dng-input.md`
//! sections 6.1 to 6.3 and 6.6).
//!
//! A DNG describes its mosaic with `CFARepeatPatternDim` (rows, columns of the repeat),
//! `CFAPattern` (a colour code for each pixel of the repeat, row by row: 0 red, 1 green, 2 blue,
//! 3 cyan, 4 magenta, 5 yellow, 6 white), `CFAPlaneColor` (the colour of each plane, in plane
//! order; default 0, 1, 2; it maps the codes of the pattern to plane numbers, as the DNG
//! specification says, and the DNG SDK matches them the same way) and `CFALayout` (1 rectangular, 2 to 9 staggered). [`CfaLayout::parse`] reads them and
//! refuses what is missing or inconsistent. **There is no fallback to RGGB**: a mosaic that cannot
//! be read is damage, because every colour in the picture depends on it. (The ARW path keeps its
//! own fallback in `metadata.rs`; it is not reachable for a DNG.)
//!
//! The pattern is defined from the top-left pixel of the raw image as stored. After cropping to the
//! `ActiveArea` the phase moves with the corner: [`CfaLayout::shifted`].

use serde::{Deserialize, Serialize};

use super::refusal::{damaged, refuse};
use crate::error::{DngRefusal, RawError};
use crate::layout::{CfaColor, CfaPattern};

/// The largest repeat accepted, in each direction (`docs/38` section 6.2).
pub const MAX_REPEAT: u64 = 16;
/// The most colour planes a DNG may have (the specification's own ceiling).
pub const MAX_PLANES: u64 = 4;

/// The colour of one plane of a DNG (`CFAPlaneColor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlaneColor {
    /// Red (code 0).
    Red,
    /// Green (code 1).
    Green,
    /// Blue (code 2).
    Blue,
    /// Cyan (code 3).
    Cyan,
    /// Magenta (code 4).
    Magenta,
    /// Yellow (code 5).
    Yellow,
    /// White, no filter (code 6).
    White,
    /// A single grey plane (a monochrome file with no colour code of its own).
    Gray,
    /// A plane whose colour the file does not state: the planes of a four-plane LinearRaw file with no
    /// `CFAPlaneColor` (Adobe DNG Converter writes none). Their colour is in the file's `ColorMatrix` rows,
    /// which is all a LinearRaw file needs; a mosaic never has it.
    Unstated,
}

impl PlaneColor {
    /// The colour for a `CFAPlaneColor` code, or `None` above 6.
    pub fn from_code(code: u64) -> Option<Self> {
        Some(match code {
            0 => Self::Red,
            1 => Self::Green,
            2 => Self::Blue,
            3 => Self::Cyan,
            4 => Self::Magenta,
            5 => Self::Yellow,
            6 => Self::White,
            _ => return None,
        })
    }

    /// The `CFAPlaneColor` code (7 for [`PlaneColor::Gray`], which no file stores, and 255 for
    /// [`PlaneColor::Unstated`], the DNG SDK's own value for a plane with no colour).
    pub fn code(self) -> u8 {
        match self {
            Self::Red => 0,
            Self::Green => 1,
            Self::Blue => 2,
            Self::Cyan => 3,
            Self::Magenta => 4,
            Self::Yellow => 5,
            Self::White => 6,
            Self::Gray => 7,
            Self::Unstated => 255,
        }
    }

    fn cfa_color(self) -> Option<CfaColor> {
        match self {
            Self::Red => Some(CfaColor::Red),
            Self::Green => Some(CfaColor::Green),
            Self::Blue => Some(CfaColor::Blue),
            _ => None,
        }
    }
}

/// `CFALayout`: how the rows and columns of the mosaic sit on the sensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Stagger {
    /// 1: rectangular, every row and column on the grid.
    Rectangular,
    /// 2: staggered A, even columns shifted down by half a pixel.
    A,
    /// 3: staggered B, even columns shifted up by half a pixel.
    B,
    /// 4: staggered C, even rows shifted right by half a pixel.
    C,
    /// 5: staggered D, even rows shifted left by half a pixel.
    D,
    /// 6: staggered E (DNG 1.3), the diagonal Super CCD layout.
    E,
    /// 7: staggered F.
    F,
    /// 8: staggered G.
    G,
    /// 9: staggered H.
    H,
}

impl Stagger {
    /// The layout for a `CFALayout` code, or `None` outside 1 to 9.
    pub fn from_code(code: u64) -> Option<Self> {
        Some(match code {
            1 => Self::Rectangular,
            2 => Self::A,
            3 => Self::B,
            4 => Self::C,
            5 => Self::D,
            6 => Self::E,
            7 => Self::F,
            8 => Self::G,
            9 => Self::H,
            _ => return None,
        })
    }

    /// The `CFALayout` code.
    pub fn code(self) -> u8 {
        match self {
            Self::Rectangular => 1,
            Self::A => 2,
            Self::B => 3,
            Self::C => 4,
            Self::D => 5,
            Self::E => 6,
            Self::F => 7,
            Self::G => 8,
            Self::H => 9,
        }
    }

    /// True for the layouts whose rows or columns are shifted by half a pixel.
    pub fn is_staggered(self) -> bool {
        self != Self::Rectangular
    }
}

/// The colour filter array of a mosaic DNG, read strictly from its tags.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CfaLayout {
    /// Rows of the repeat (1 to 16).
    pub rows: u8,
    /// Columns of the repeat (1 to 16).
    pub cols: u8,
    /// The plane of each pixel of the repeat, row by row: `rows * cols` indices below `planes`.
    pub plane_of: Vec<u8>,
    /// The number of colour planes (1 to 4).
    pub planes: u8,
    /// The colour of each plane: `planes` entries.
    pub plane_colors: Vec<PlaneColor>,
    /// Rectangular or staggered.
    pub stagger: Stagger,
}

impl CfaLayout {
    /// Reads the layout from the values of `CFARepeatPatternDim`, `CFAPattern`, `CFAPlaneColor`
    /// and `CFALayout` (each `None` when the tag is absent).
    ///
    /// `pattern` holds colour codes; each is looked up in `plane_color` to give the pixel's plane
    /// (so a pattern of 1, 4, 5, 3 with plane colours 1, 4, 3, 5 is the planes 0, 1, 3, 2).
    ///
    /// Refusals: a missing or malformed repeat or pattern, a colour the plane colours do not list,
    /// a plane no pixel uses, or an unknown colour or layout code is [`DngRefusal::Damaged`]; more than four
    /// planes is [`DngRefusal::TooManyPlanes`]; a repeat above 16 by 16 is
    /// [`DngRefusal::PatternTooLarge`].
    pub fn parse(
        repeat_dim: Option<&[u64]>,
        pattern: Option<&[u64]>,
        plane_color: Option<&[u64]>,
        layout: Option<&[u64]>,
    ) -> Result<Self, RawError> {
        let dim = repeat_dim.ok_or_else(|| damaged("the colour filter repeat is missing"))?;
        let [rows, cols] = dim else {
            return Err(damaged("the colour filter repeat does not have two values"));
        };
        let (rows, cols) = (*rows, *cols);
        if rows == 0 || cols == 0 {
            return Err(damaged("the colour filter repeat is empty"));
        }
        let colors: Vec<u64> = plane_color.map_or_else(|| vec![0, 1, 2], <[u64]>::to_vec);
        if colors.is_empty() {
            return Err(damaged("the plane colours are empty"));
        }
        if colors.len() as u64 > MAX_PLANES {
            return Err(refuse(DngRefusal::TooManyPlanes));
        }
        if rows > MAX_REPEAT || cols > MAX_REPEAT {
            return Err(refuse(DngRefusal::PatternTooLarge));
        }
        let pattern = pattern.ok_or_else(|| damaged("the colour filter pattern is missing"))?;
        if pattern.len() as u64 != rows * cols {
            return Err(damaged(format!(
                "the colour filter pattern has {} values for a {rows} by {cols} repeat",
                pattern.len()
            )));
        }
        let planes = colors.len() as u8;
        let mut plane_colors = Vec::with_capacity(colors.len());
        for code in &colors {
            plane_colors.push(
                PlaneColor::from_code(*code).ok_or_else(|| {
                    damaged(format!("the plane colour code {code} is not defined"))
                })?,
            );
        }
        let mut plane_of = Vec::with_capacity(pattern.len());
        let mut used = [false; MAX_PLANES as usize];
        for code in pattern {
            // The pattern holds colour codes; the plane is the position of the code in `CFAPlaneColor`.
            let Some(index) = colors.iter().position(|c| c == code) else {
                return Err(damaged(format!(
                    "the colour filter pattern has colour {code}, which the plane colours do not list"
                )));
            };
            used[index] = true;
            plane_of.push(index as u8);
        }
        if used.iter().take(usize::from(planes)).any(|u| !u) {
            return Err(damaged("a colour plane does not appear in the pattern"));
        }
        let stagger = match layout {
            None => Stagger::Rectangular,
            Some([code, ..]) => Stagger::from_code(*code)
                .ok_or_else(|| damaged(format!("the CFALayout code {code} is not defined")))?,
            Some([]) => return Err(damaged("CFALayout is empty")),
        };
        Ok(Self {
            rows: rows as u8,
            cols: cols as u8,
            plane_of,
            planes,
            plane_colors,
            stagger,
        })
    }

    /// The phase of pixel `(x, y)`: the index into [`CfaLayout::plane_of`] of the repeat cell the
    /// pixel sits in, `(y mod rows) * cols + (x mod cols)`. For a 2 by 2 pattern it is
    /// `2 * (y & 1) + (x & 1)`.
    pub fn phase(&self, x: u32, y: u32) -> usize {
        (y as usize % usize::from(self.rows)) * usize::from(self.cols)
            + (x as usize % usize::from(self.cols))
    }

    /// The plane of pixel `(x, y)`.
    pub fn plane_at(&self, x: u32, y: u32) -> u8 {
        self.plane_of[self.phase(x, y)]
    }

    /// The colour of pixel `(x, y)`.
    pub fn color_at(&self, x: u32, y: u32) -> PlaneColor {
        self.plane_colors[usize::from(self.plane_at(x, y))]
    }

    /// The same mosaic seen from a corner moved to `(left, top)` of the stored image: the phase
    /// moves with the corner, by the offset modulo the repeat. This is what an `ActiveArea` whose
    /// top-left is not at the origin does to the pattern.
    pub fn shifted(&self, left: u32, top: u32) -> Self {
        let (rows, cols) = (usize::from(self.rows), usize::from(self.cols));
        let mut plane_of = Vec::with_capacity(self.plane_of.len());
        for y in 0..rows {
            for x in 0..cols {
                let source = ((y + top as usize) % rows) * cols + ((x + left as usize) % cols);
                plane_of.push(self.plane_of[source]);
            }
        }
        Self {
            plane_of,
            ..self.clone()
        }
    }

    /// The mosaic a file states, moved to the stored image's own corner: the file anchors its pattern at the
    /// top-left corner `(left, top)` of the `ActiveArea` (as the DNG SDK reads it), so the pixel at the stored
    /// origin has the plane of the pattern's cell `(-left, -top)` modulo the repeat. The inverse of
    /// [`CfaLayout::shifted`] by the same corner.
    pub fn from_active_corner(&self, left: u32, top: u32) -> Self {
        let (rows, cols) = (u32::from(self.rows), u32::from(self.cols));
        self.shifted((cols - left % cols) % cols, (rows - top % rows) % rows)
    }

    /// True when the layout has one plane (a monochrome mosaic).
    pub fn is_monochrome(&self) -> bool {
        self.planes == 1
    }

    /// The pattern as the ARW path's four-entry type, for a 2 by 2 rectangular mosaic of the three
    /// colours red, green and blue with green twice. `None` for everything else (RYYB, four
    /// colours, X-Trans, Quad Bayer, staggered): those are not the Bayer path.
    pub fn bayer_2x2(&self) -> Option<CfaPattern> {
        if self.rows != 2 || self.cols != 2 || self.stagger.is_staggered() || self.planes != 3 {
            return None;
        }
        let mut colors = [CfaColor::Red; 4];
        for (slot, plane) in colors.iter_mut().zip(&self.plane_of) {
            *slot = self.plane_colors[usize::from(*plane)].cfa_color()?;
        }
        CfaPattern::from_tiff_codes(colors.map(CfaColor::tiff_code))
    }

    /// How a 2 by 2 three-plane mosaic with one plane twice reads as a Bayer mosaic
    /// (`docs/38` section 6.2). `None` for every other layout.
    ///
    /// The doubled plane takes the green role; of the other two planes the lower index takes the red
    /// role and the higher the blue role. For a mosaic of red, green (twice) and blue the roles are
    /// the colours themselves and [`BayerRoles::relabelled`] is false; for RYYB, CMMY-like and other
    /// plane colours the pattern is the same shape with the file's planes in the roles, and
    /// [`BayerRoles::planes`] says which plane of the file is in each role, so that the colour
    /// matrices (one column per plane) can be put in the same order.
    pub fn bayer_roles(&self) -> Option<BayerRoles> {
        if self.rows != 2 || self.cols != 2 || self.stagger.is_staggered() || self.planes != 3 {
            return None;
        }
        let mut count = [0u8; 3];
        for plane in &self.plane_of {
            count[usize::from(*plane)] += 1;
        }
        let green = count.iter().position(|c| *c == 2)?;
        let mut others = (0..3).filter(|p| *p != green);
        let (red, blue) = (others.next()?, others.next()?);
        let relabelled = self.bayer_2x2().is_none();
        let (red, green, blue) = if relabelled {
            (red, green, blue)
        } else {
            // The colours are the roles: find them (a file may list its planes in any order).
            let plane_of_color = |c: PlaneColor| self.plane_colors.iter().position(|p| *p == c);
            (
                plane_of_color(PlaneColor::Red)?,
                plane_of_color(PlaneColor::Green)?,
                plane_of_color(PlaneColor::Blue)?,
            )
        };
        let role = |plane: u8| {
            let plane = usize::from(plane);
            if plane == red {
                CfaColor::Red
            } else if plane == blue {
                CfaColor::Blue
            } else {
                CfaColor::Green
            }
        };
        let mut colors = [CfaColor::Red; 4];
        for (slot, plane) in colors.iter_mut().zip(&self.plane_of) {
            *slot = role(*plane);
        }
        Some(BayerRoles {
            pattern: CfaPattern(colors),
            planes: [red as u8, green as u8, blue as u8],
            relabelled,
        })
    }

    /// The edge `m` (2 or more) of the same-colour blocks of a block mosaic (Quad Bayer `m = 2`,
    /// Nona `m = 3`, Hexadeca `m = 4`): the largest `m` that divides both sides of the repeat such
    /// that every `m` by `m` block holds one plane. `None` for a layout that is not a block mosaic,
    /// for a monochrome mosaic and for a staggered one. Detected from the pattern, never from the
    /// make.
    pub fn block_factor(&self) -> Option<u8> {
        if self.planes < 2 || self.stagger.is_staggered() {
            return None;
        }
        let (rows, cols) = (usize::from(self.rows), usize::from(self.cols));
        let at = |x: usize, y: usize| self.plane_of[y * cols + x];
        (2..=rows.min(cols)).rev().find_map(|m| {
            if rows % m != 0 || cols % m != 0 {
                return None;
            }
            let uniform =
                (0..rows).all(|y| (0..cols).all(|x| at(x, y) == at(x - x % m, y - y % m)));
            uniform.then_some(m as u8)
        })
    }

    /// The same mosaic with the smallest repeat that reproduces it: a plain RGGB written as a 4 by 4
    /// repeat becomes 2 by 2. The phase of every pixel is unchanged (the shorter repeat divides the
    /// longer one), so levels and tiles are unaffected.
    pub fn reduced(&self) -> Self {
        let (rows, cols) = (usize::from(self.rows), usize::from(self.cols));
        let at = |x: usize, y: usize| self.plane_of[y * cols + x];
        let period_rows = (1..=rows)
            .filter(|r| rows % r == 0)
            .find(|r| (0..rows).all(|y| (0..cols).all(|x| at(x, y) == at(x, y % r))))
            .unwrap_or(rows);
        let period_cols = (1..=cols)
            .filter(|c| cols % c == 0)
            .find(|c| (0..rows).all(|y| (0..cols).all(|x| at(x, y) == at(x % c, y))))
            .unwrap_or(cols);
        if period_rows == rows && period_cols == cols {
            return self.clone();
        }
        let mut plane_of = Vec::with_capacity(period_rows * period_cols);
        for y in 0..period_rows {
            for x in 0..period_cols {
                plane_of.push(at(x, y));
            }
        }
        Self {
            rows: period_rows as u8,
            cols: period_cols as u8,
            plane_of,
            ..self.clone()
        }
    }

    /// The mosaic after each `m` by `m` block is averaged into one photosite: the repeat is `m`
    /// times smaller on each side and the plane of a photosite is the plane of its block. `m` must
    /// divide both sides of the repeat (`m` of [`CfaLayout::block_factor`]); otherwise the layout is
    /// returned unchanged.
    pub fn binned(&self, m: u8) -> Self {
        let (rows, cols) = (usize::from(self.rows), usize::from(self.cols));
        let m = usize::from(m);
        if m < 2 || rows % m != 0 || cols % m != 0 {
            return self.clone();
        }
        let (nr, nc) = (rows / m, cols / m);
        let mut plane_of = Vec::with_capacity(nr * nc);
        for y in 0..nr {
            for x in 0..nc {
                plane_of.push(self.plane_of[y * m * cols + x * m]);
            }
        }
        Self {
            rows: nr as u8,
            cols: nc as u8,
            plane_of,
            ..self.clone()
        }
    }
}

/// A 2 by 2 three-plane mosaic read as a Bayer mosaic ([`CfaLayout::bayer_roles`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BayerRoles {
    /// The mosaic with a role (red, green or blue) at each of the four positions.
    pub pattern: CfaPattern,
    /// The plane of the file in the red, green and blue role.
    pub planes: [u8; 3],
    /// True when the planes are not red, green (twice) and blue: RYYB and the like.
    pub relabelled: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(dim: &[u64], pattern: &[u64]) -> Result<CfaLayout, RawError> {
        CfaLayout::parse(Some(dim), Some(pattern), None, None)
    }

    fn refusal(result: Result<CfaLayout, RawError>) -> DngRefusal {
        match result {
            Err(RawError::Dng(refusal)) => refusal,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn the_four_bayer_orders_are_read_from_the_tags() {
        for (pattern, expected) in [
            ([0, 1, 1, 2], CfaPattern::RGGB),
            ([2, 1, 1, 0], CfaPattern::BGGR),
            ([1, 0, 2, 1], CfaPattern::GRBG),
            ([1, 2, 0, 1], CfaPattern::GBRG),
        ] {
            let layout = parse(&[2, 2], &pattern).expect("layout");
            assert_eq!(layout.bayer_2x2(), Some(expected));
            assert_eq!((layout.planes, layout.stagger), (3, Stagger::Rectangular));
        }
    }

    #[test]
    fn x_trans_is_a_six_by_six_three_plane_layout_and_not_bayer() {
        #[rustfmt::skip]
        let xtrans = [
            1, 2, 1, 1, 0, 1,
            0, 1, 0, 2, 1, 2,
            1, 2, 1, 1, 0, 1,
            1, 0, 1, 1, 2, 1,
            2, 1, 2, 0, 1, 0,
            1, 0, 1, 1, 2, 1,
        ];
        let layout = parse(&[6, 6], &xtrans).expect("x-trans");
        assert_eq!((layout.rows, layout.cols, layout.planes), (6, 6, 3));
        assert_eq!(layout.bayer_2x2(), None);
        assert_eq!(layout.phase(7, 8), 2 * 6 + 1);
        assert_eq!(layout.color_at(0, 0), PlaneColor::Green);
        assert_eq!(layout.color_at(4, 0), PlaneColor::Red);
    }

    #[test]
    fn four_colour_and_quad_layouts_are_read() {
        // RGBE: red, green / blue, emerald (cyan).
        let layout = CfaLayout::parse(
            Some(&[2, 2]),
            Some(&[0, 1, 2, 3]),
            Some(&[0, 1, 2, 3]),
            None,
        )
        .expect("rgbe");
        assert_eq!(layout.planes, 4);
        assert_eq!(layout.plane_colors[3], PlaneColor::Cyan);
        assert_eq!(layout.bayer_2x2(), None);
        // Quad Bayer: 4 by 4 with 2 by 2 blocks.
        #[rustfmt::skip]
        let quad = [
            0, 0, 1, 1,
            0, 0, 1, 1,
            1, 1, 2, 2,
            1, 1, 2, 2,
        ];
        let layout = parse(&[4, 4], &quad).expect("quad");
        assert_eq!((layout.rows, layout.cols), (4, 4));
        assert_eq!(layout.bayer_2x2(), None);
    }

    #[test]
    fn ryyb_has_three_planes_but_is_not_the_rgb_bayer_type() {
        let layout = CfaLayout::parse(Some(&[2, 2]), Some(&[0, 5, 5, 2]), Some(&[0, 5, 2]), None)
            .expect("ryyb");
        assert_eq!(layout.plane_colors[1], PlaneColor::Yellow);
        assert_eq!(layout.plane_of, vec![0, 1, 1, 2]);
        assert_eq!(layout.bayer_2x2(), None);
    }

    #[test]
    fn the_pattern_holds_colour_codes_that_plane_colour_maps_to_planes() {
        // A converter's CYGM file: the pattern is green, magenta, yellow, cyan (1, 4, 5, 3) and the planes are
        // listed green, magenta, cyan, yellow (1, 4, 3, 5): the pixels' planes are 0, 1, 3, 2.
        let layout = CfaLayout::parse(
            Some(&[2, 2]),
            Some(&[1, 4, 5, 3]),
            Some(&[1, 4, 3, 5]),
            None,
        )
        .expect("cygm");
        assert_eq!(layout.plane_of, vec![0, 1, 3, 2]);
        assert_eq!(layout.color_at(0, 0), PlaneColor::Green);
        assert_eq!(layout.color_at(1, 0), PlaneColor::Magenta);
        assert_eq!(layout.color_at(0, 1), PlaneColor::Yellow);
        assert_eq!(layout.color_at(1, 1), PlaneColor::Cyan);
        // A pattern colour that the plane colours do not list is damage.
        let bad = CfaLayout::parse(
            Some(&[2, 2]),
            Some(&[1, 4, 5, 6]),
            Some(&[1, 4, 3, 5]),
            None,
        );
        assert!(matches!(refusal(bad), DngRefusal::Damaged { .. }));
    }

    #[test]
    fn a_pattern_anchored_at_the_active_corner_moves_to_the_stored_origin() {
        // RGGB from an active corner at an odd column: the stored origin is one column before the pattern's first
        // pixel, so it is green, then red (GRBG... row 0 reads G R, row 1 reads B G).
        let layout = parse(&[2, 2], &[0, 1, 1, 2]).expect("rggb");
        assert_eq!(
            layout.from_active_corner(1, 0).bayer_2x2(),
            Some(CfaPattern::GRBG)
        );
        assert_eq!(
            layout.from_active_corner(0, 1).bayer_2x2(),
            Some(CfaPattern::GBRG)
        );
        assert_eq!(
            layout.from_active_corner(1, 1).bayer_2x2(),
            Some(CfaPattern::BGGR)
        );
        assert_eq!(layout.from_active_corner(2, 4), layout);
        // Seen from the corner again, it is the file's pattern.
        for (l, t) in [(1u32, 0u32), (3, 5), (5, 2)] {
            assert_eq!(layout.from_active_corner(l, t).shifted(l, t), layout);
        }
    }

    #[test]
    fn staggered_layout_codes_are_read() {
        let layout =
            CfaLayout::parse(Some(&[2, 2]), Some(&[0, 1, 1, 2]), None, Some(&[6])).expect("e");
        assert_eq!(layout.stagger, Stagger::E);
        assert!(layout.stagger.is_staggered());
        assert_eq!(layout.bayer_2x2(), None);
    }

    #[test]
    fn a_monochrome_mosaic_has_one_plane() {
        let layout = CfaLayout::parse(Some(&[1, 1]), Some(&[1]), Some(&[1]), None).expect("mono");
        assert!(layout.is_monochrome());
        assert_eq!(layout.bayer_2x2(), None);
    }

    #[test]
    fn a_missing_or_malformed_pattern_is_damage_never_rggb() {
        for result in [
            CfaLayout::parse(None, Some(&[0, 1, 1, 2]), None, None),
            CfaLayout::parse(Some(&[2, 2]), None, None, None),
            CfaLayout::parse(Some(&[2]), Some(&[0, 1, 1, 2]), None, None),
            CfaLayout::parse(Some(&[2, 2, 2]), Some(&[0, 1, 1, 2]), None, None),
            CfaLayout::parse(Some(&[0, 2]), Some(&[]), None, None),
            // The pattern has three values for a 2 by 2 repeat.
            parse(&[2, 2], &[0, 1, 2]),
            // A plane index outside the planes.
            parse(&[2, 2], &[0, 1, 1, 3]),
            // A plane that no pixel uses.
            parse(&[2, 2], &[0, 1, 1, 1]),
            // A colour code that is not defined.
            CfaLayout::parse(Some(&[2, 2]), Some(&[0, 1, 1, 2]), Some(&[0, 1, 9]), None),
            // An empty list of plane colours.
            CfaLayout::parse(Some(&[2, 2]), Some(&[0, 1, 1, 2]), Some(&[]), None),
            // A layout code that is not defined.
            CfaLayout::parse(Some(&[2, 2]), Some(&[0, 1, 1, 2]), None, Some(&[12])),
        ] {
            assert!(
                matches!(refusal(result), DngRefusal::Damaged { .. }),
                "must be damage"
            );
        }
    }

    #[test]
    fn five_planes_and_a_big_repeat_have_their_own_refusals() {
        let result = CfaLayout::parse(
            Some(&[2, 3]),
            Some(&[0, 1, 2, 3, 4, 0]),
            Some(&[0, 1, 2, 3, 4]),
            None,
        );
        assert_eq!(refusal(result), DngRefusal::TooManyPlanes);
        let big = vec![0u64; 17 * 17];
        let result = CfaLayout::parse(Some(&[17, 17]), Some(&big), Some(&[1]), None);
        assert_eq!(refusal(result), DngRefusal::PatternTooLarge);
        // 16 by 16 is the ceiling and is read.
        let ok = vec![1u64; 16 * 16];
        assert!(CfaLayout::parse(Some(&[16, 16]), Some(&ok), Some(&[1]), None).is_ok());
    }

    #[test]
    fn the_phase_moves_with_the_corner_of_the_active_area() {
        let layout = parse(&[2, 2], &[0, 1, 1, 2]).expect("rggb");
        // An odd left edge: the first pixel of the area is green, then red.
        let shifted = layout.shifted(1, 0);
        assert_eq!(shifted.bayer_2x2(), Some(CfaPattern::GRBG));
        assert_eq!(layout.shifted(0, 1).bayer_2x2(), Some(CfaPattern::GBRG));
        assert_eq!(layout.shifted(1, 1).bayer_2x2(), Some(CfaPattern::BGGR));
        assert_eq!(layout.shifted(2, 4), layout);
        // The shifted pattern agrees with the original at the shifted coordinates.
        for y in 0..4u32 {
            for x in 0..4u32 {
                assert_eq!(
                    shifted.color_at(x, y),
                    layout.color_at(x + 1, y),
                    "at {x}, {y}"
                );
            }
        }
        // A 6 by 6 pattern shifts by the offset modulo the repeat.
        let six: Vec<u64> = (0..36).map(|i| (i % 3) as u64).collect();
        let layout = parse(&[6, 6], &six).expect("six");
        assert_eq!(layout.shifted(6, 12), layout);
        let moved = layout.shifted(7, 3);
        for y in 0..12u32 {
            for x in 0..12u32 {
                assert_eq!(moved.plane_at(x, y), layout.plane_at(x + 7, y + 3));
            }
        }
    }

    #[test]
    fn plane_color_codes_round_trip() {
        for code in 0..=6u64 {
            assert_eq!(
                u64::from(PlaneColor::from_code(code).expect("defined").code()),
                code
            );
        }
        assert_eq!(PlaneColor::from_code(7), None);
        for code in 1..=9u64 {
            assert_eq!(
                u64::from(Stagger::from_code(code).expect("defined").code()),
                code
            );
        }
        assert_eq!(Stagger::from_code(0), None);
    }
}
