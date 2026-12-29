//! R1 for a mosaic of any repeat: the phase table, levels per phase, the clip mask and tiling by
//! the repeat period (`docs/38-dng-input.md` sections 6.3 and 6.4, task DN-08).
//!
//! The 2 by 2 stages of this crate index a photosite by `2 * (y & 1) + (x & 1)`. A DNG can have any
//! repeat up to 16 by 16 (X-Trans 6 by 6, Quad Bayer 4 by 4, a four-colour 2 by 2 mosaic), so these
//! types index it by the **phase** `(y mod rows) * cols + (x mod cols)` of the frame's own repeat.
//! For a 2 by 2 repeat that is the same number, and [`normalize_phases`] gives the bits of
//! [`super::normalize::normalize`] for the same levels (a test checks it for the four Bayer orders).
//!
//! Both tables start at the frame's first photosite (the image area's corner, seen through the
//! pattern's anchor at the readout origin); a tile says where it sits with its [`Placement`], as
//! in `normalize_tile`. A tile whose origin is a multiple of the repeat has the frame's phases from
//! its own corner, which is what a demosaic window over the tile wants
//! ([`PhaseMap::aligned_tile`]).
//!
//! The demosaic that reads these (method G, `DN-09`) is not here. The noise estimator's reader of
//! the same tables is `ym_noise::estimate::U16Phases`, read by the estimator as a
//! `ym_noise::estimate::CompactPhases`.

use rayon::prelude::*;

use super::normalize::{CLIP_FRACTION, NEGATIVE_FLOOR, QSTEP_MARGIN, RawSample};
use super::tiling::Rect;
use super::{ClipMask, CpuError, Placement};

/// The most colour planes a mosaic has.
pub const MAX_PLANES: usize = 4;

/// The repeat of a mosaic: the plane of every phase.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhaseMap {
    rows: usize,
    cols: usize,
    planes: usize,
    plane_of: Vec<u8>,
}

impl PhaseMap {
    /// A mosaic of `rows` by `cols` phases, `plane_of` row by row, with `planes` colour planes.
    ///
    /// # Errors
    ///
    /// [`CpuError::Mismatch`] for an empty repeat, a table of the wrong length, no plane or more
    /// than [`MAX_PLANES`], or a phase that names a plane that does not exist.
    pub fn new(
        rows: usize,
        cols: usize,
        planes: usize,
        plane_of: Vec<u8>,
    ) -> Result<Self, CpuError> {
        if rows == 0 || cols == 0 || plane_of.len() != rows * cols {
            return Err(CpuError::Mismatch(format!(
                "a {rows} by {cols} repeat needs {} phases, got {}",
                rows * cols,
                plane_of.len()
            )));
        }
        if planes == 0 || planes > MAX_PLANES {
            return Err(CpuError::Mismatch(format!(
                "{planes} colour planes (1 to {MAX_PLANES} are possible)"
            )));
        }
        if plane_of.iter().any(|p| usize::from(*p) >= planes) {
            return Err(CpuError::Mismatch(
                "a phase names a plane that does not exist".to_owned(),
            ));
        }
        Ok(Self {
            rows,
            cols,
            planes,
            plane_of,
        })
    }

    /// The 2 by 2 mosaic of a Bayer pattern given as the plane (0 red, 1 green, 2 blue) at each
    /// raster position.
    pub fn bayer(planes_in_raster_order: [u8; 4]) -> Self {
        Self {
            rows: 2,
            cols: 2,
            planes: 3,
            plane_of: planes_in_raster_order.to_vec(),
        }
    }

    /// Rows of the repeat.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Columns of the repeat.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Number of colour planes.
    pub fn planes(&self) -> usize {
        self.planes
    }

    /// The plane of every phase, row by row.
    pub fn plane_table(&self) -> &[u8] {
        &self.plane_of
    }

    /// The phase of frame pixel `(x, y)`: `(y mod rows) * cols + (x mod cols)`.
    #[inline(always)]
    pub fn phase(&self, x: usize, y: usize) -> usize {
        (y % self.rows) * self.cols + (x % self.cols)
    }

    /// The plane of frame pixel `(x, y)`.
    #[inline(always)]
    pub fn plane_at(&self, x: usize, y: usize) -> usize {
        usize::from(self.plane_of[self.phase(x, y)])
    }

    /// The same mosaic seen from frame pixel `(x0, y0)`: what a tile that starts there reads as
    /// its own pattern.
    pub fn shifted(&self, x0: usize, y0: usize) -> Self {
        let mut plane_of = Vec::with_capacity(self.plane_of.len());
        for y in 0..self.rows {
            for x in 0..self.cols {
                plane_of.push(self.plane_of[self.phase(x + x0, y + y0)]);
            }
        }
        Self {
            plane_of,
            ..self.clone()
        }
    }

    /// The smallest rectangle that contains `core` and starts and ends on a multiple of the repeat
    /// (clamped to the frame): a tile of it has the frame's phases from its own first photosite, and
    /// whole repeats, which is what a demosaic over a tile needs. The result of a stage over it
    /// has the same values as over the frame (the stages are tile-consistent).
    pub fn aligned_tile(&self, core: Rect, frame_width: usize, frame_height: usize) -> Rect {
        let x0 = core.x - core.x % self.cols;
        let y0 = core.y - core.y % self.rows;
        let x1 = core.x1().next_multiple_of(self.cols).min(frame_width);
        let y1 = core.y1().next_multiple_of(self.rows).min(frame_height);
        Rect::new(x0, y0, x1 - x0, y1 - y0)
    }
}

/// Black and white levels per phase: the black level of every phase of a repeat of its own (any
/// size, for example the least common multiple of the mosaic's and the file's black level repeat)
/// and the white level of every plane.
#[derive(Clone, Debug, PartialEq)]
pub struct PhaseLevels {
    rows: usize,
    cols: usize,
    black: Vec<f32>,
    white: Vec<f32>,
}

impl PhaseLevels {
    /// Levels of a `rows` by `cols` repeat: `black` row by row, `white` per plane.
    ///
    /// # Errors
    ///
    /// [`CpuError::Mismatch`] for an empty repeat or a table of the wrong length.
    pub fn new(
        rows: usize,
        cols: usize,
        black: Vec<f32>,
        white: Vec<f32>,
    ) -> Result<Self, CpuError> {
        if rows == 0 || cols == 0 || black.len() != rows * cols || white.is_empty() {
            return Err(CpuError::Mismatch(format!(
                "levels of a {rows} by {cols} repeat need {} black levels and at least one white \
                 level, got {} and {}",
                rows * cols,
                black.len(),
                white.len()
            )));
        }
        Ok(Self {
            rows,
            cols,
            black,
            white,
        })
    }

    /// One black and one white level for every phase and plane of a mosaic.
    pub fn uniform(black: f32, white: f32, planes: usize) -> Self {
        Self {
            rows: 1,
            cols: 1,
            black: vec![black],
            white: vec![white; planes.max(1)],
        }
    }

    /// The black level of frame pixel `(x, y)`.
    #[inline(always)]
    pub fn black_at(&self, x: usize, y: usize) -> f32 {
        self.black[(y % self.rows) * self.cols + (x % self.cols)]
    }

    /// The white level of `plane` (the first value when the file gave one for all planes).
    #[inline(always)]
    pub fn white_of(&self, plane: usize) -> f32 {
        self.white.get(plane).copied().unwrap_or(self.white[0])
    }

    /// Checks `black < white` for every phase and the plane it holds, and that all are finite.
    ///
    /// # Errors
    ///
    /// [`CpuError::Mismatch`] naming the phase.
    pub fn validate(&self, map: &PhaseMap) -> Result<(), CpuError> {
        // Every combination of a black phase and a plane the mosaic puts there: the levels'
        // repeat and the mosaic's meet over their least common multiple.
        let rows = lcm(self.rows, map.rows);
        let cols = lcm(self.cols, map.cols);
        for y in 0..rows {
            for x in 0..cols {
                let (b, w) = (self.black_at(x, y), self.white_of(map.plane_at(x, y)));
                if !(b.is_finite() && w.is_finite() && b < w) {
                    return Err(CpuError::Mismatch(format!(
                        "phase ({x}, {y}): black {b} must be below white {w}"
                    )));
                }
            }
        }
        Ok(())
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn lcm(a: usize, b: usize) -> usize {
    a / gcd(a, b) * b
}

/// A normalised mosaic of any repeat: R1 output, `data` in the 0 to 1 range, with the phase table
/// it was made under.
#[derive(Clone, Debug, PartialEq)]
pub struct PhaseMosaic {
    /// Width in photosites.
    pub width: usize,
    /// Height in photosites.
    pub height: usize,
    /// Where this buffer sits in the frame.
    pub place: Placement,
    /// The mosaic of the frame (not shifted by the tile's origin: use [`Placement`]).
    pub map: PhaseMap,
    /// Normalised samples, row-major.
    pub data: Vec<f32>,
}

impl PhaseMosaic {
    /// The plane of the photosite at buffer position `(x, y)`.
    #[inline(always)]
    pub fn plane_at(&self, x: usize, y: usize) -> usize {
        self.map.plane_at(self.place.x0 + x, self.place.y0 + y)
    }

    /// The value at buffer position `(x, y)`.
    pub fn get(&self, x: usize, y: usize) -> Option<f32> {
        (x < self.width && y < self.height).then(|| self.data[y * self.width + x])
    }
}

/// Normalises a whole-frame raw plane of any repeat. See [`normalize_phases_tile`].
///
/// # Errors
///
/// As [`normalize_phases_tile`].
pub fn normalize_phases<T: RawSample>(
    raw: &[T],
    width: usize,
    height: usize,
    map: &PhaseMap,
    levels: &PhaseLevels,
    qstep: Option<&[f32]>,
) -> Result<(PhaseMosaic, ClipMask), CpuError> {
    normalize_phases_tile(
        raw,
        width,
        height,
        Placement::whole(width, height),
        map,
        levels,
        qstep,
    )
}

/// R1 (`docs/05` R1) for a raw plane that is the part of the frame described by `place`, with
/// the mosaic `map` and the `levels` of the **frame**: `x = (raw - black) / (white - black)` per
/// phase, floored at [`NEGATIVE_FLOOR`], and the clip mask (`raw >= white - 4 qstep` where there is
/// a quantisation step, `x >= 0.995` where there is not). The same expressions as
/// [`super::normalize::normalize_tile`], so a 2 by 2 mosaic gives its bits.
///
/// # Errors
///
/// [`CpuError::BadLength`] for a buffer that does not match its size, [`CpuError::Mismatch`] for
/// levels without a range.
pub fn normalize_phases_tile<T: RawSample>(
    raw: &[T],
    width: usize,
    height: usize,
    place: Placement,
    map: &PhaseMap,
    levels: &PhaseLevels,
    qstep: Option<&[f32]>,
) -> Result<(PhaseMosaic, ClipMask), CpuError> {
    levels.validate(map)?;
    if raw.len() != width * height {
        return Err(CpuError::BadLength {
            got: raw.len(),
            expected: width * height,
            width,
            height,
        });
    }
    if let Some(q) = qstep
        && q.len() != raw.len()
    {
        return Err(CpuError::BadLength {
            got: q.len(),
            expected: raw.len(),
            width,
            height,
        });
    }
    let mut out = PhaseMosaic {
        width,
        height,
        place,
        map: map.clone(),
        data: vec![0.0; width * height],
    };
    let mut mask = ClipMask::new(width, height);
    out.data
        .par_chunks_mut(width.max(1))
        .zip(mask.data.par_chunks_mut(width.max(1)))
        .enumerate()
        .for_each(|(y, (orow, mrow))| {
            let rrow = &raw[y * width..(y + 1) * width];
            let qrow = qstep.map(|q| &q[y * width..(y + 1) * width]);
            let fy = place.y0 + y;
            for x in 0..width {
                let fx = place.x0 + x;
                let black = levels.black_at(fx, fy);
                let white = levels.white_of(map.plane_at(fx, fy));
                let inv = 1.0 / (white - black);
                let v = rrow[x].to_f32();
                let n = (v - black) * inv;
                orow[x] = n.max(NEGATIVE_FLOOR);
                let clipped = match qrow {
                    Some(q) => v >= white - QSTEP_MARGIN * q[x],
                    None => n >= CLIP_FRACTION,
                };
                mrow[x] = u8::from(clipped);
            }
        });
    Ok((out, mask))
}

/// Whether R1 would flag any photosite as clipped: the answer of [`normalize_phases`]'s mask
/// without making it.
pub fn has_clipped<T: RawSample>(
    raw: &[T],
    width: usize,
    height: usize,
    map: &PhaseMap,
    levels: &PhaseLevels,
    qstep: Option<&[f32]>,
) -> bool {
    if width == 0 || raw.len() != width * height {
        return false;
    }
    (0..height).into_par_iter().any(|y| {
        let row = &raw[y * width..(y + 1) * width];
        let qrow = qstep.map(|q| &q[y * width..(y + 1) * width]);
        row.iter().enumerate().any(|(x, &r)| {
            let black = levels.black_at(x, y);
            let white = levels.white_of(map.plane_at(x, y));
            let v = r.to_f32();
            match qrow {
                Some(q) => v >= white - QSTEP_MARGIN * q[x],
                None => (v - black) * (1.0 / (white - black)) >= CLIP_FRACTION,
            }
        })
    })
}

/// Where the bins of [`clip_plateau`]'s histogram start, as a part of the range black to white.
/// Low enough for the 2 % under the lowest window the search looks at.
const PLATEAU_BASE: f32 = 0.82;
/// The width of a bin.
const PLATEAU_BIN: f32 = 0.0005;
/// The bins: up to 1.1 of the range; samples above that are counted in the last.
const PLATEAU_BINS: usize = 560;
/// No plateau is looked for under this part of the range: the first bin a window may hold,
/// `(0.85 - PLATEAU_BASE) / PLATEAU_BIN`.
const PLATEAU_FIRST: usize = 60;
/// The window that has to hold the plateau: 4 bins, 0.2 % of the range.
const PLATEAU_WINDOW: usize = 4;
/// What the window is compared with: the 40 bins (2 %) under it.
const PLATEAU_SHOULDER: usize = 40;
/// The fewest photosites that make a plateau.
const PLATEAU_MIN: u64 = 64;

/// The level at which the photosites of a mosaic pile up below the white level, as a part of the
/// range black to white: the clip level of a sensor that saturates under the white level its file
/// states, read from the samples (DN-19, `docs/38` section 38).
///
/// It is the highest window of 0.2 % of the range, from 0.85 of it up, that holds at least 64
/// photosites, at least twice as many as the 2 % under it, and at least 16 times as many as lie
/// above it. All planes are counted together, each against its own levels. A lit surface that is
/// not clipped has noise, so its counts fall towards its top and never pass the second test.
/// `None` without such a window. The counts are whole numbers, so the answer is the same on any
/// number of threads.
pub fn clip_plateau<T: RawSample>(
    raw: &[T],
    width: usize,
    height: usize,
    map: &PhaseMap,
    levels: &PhaseLevels,
) -> Option<f32> {
    if width == 0 || raw.len() != width * height {
        return None;
    }
    let empty = || [0u64; PLATEAU_BINS];
    let count = raw
        .par_chunks(width)
        .enumerate()
        .fold(empty, |mut count, (y, row)| {
            for (x, r) in row.iter().enumerate() {
                let black = levels.black_at(x, y);
                let v = (r.to_f32() - black) / (levels.white_of(map.plane_at(x, y)) - black);
                if v >= PLATEAU_BASE {
                    let bin = ((v - PLATEAU_BASE) / PLATEAU_BIN) as usize;
                    count[bin.min(PLATEAU_BINS - 1)] += 1;
                }
            }
            count
        })
        .reduce(empty, |mut a, b| {
            a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
            a
        });
    let mut above = 0u64;
    for top in (PLATEAU_FIRST + PLATEAU_WINDOW - 1..PLATEAU_BINS).rev() {
        let low = top + 1 - PLATEAU_WINDOW;
        let held: u64 = count[low..=top].iter().sum();
        let shoulder: u64 = count[low.saturating_sub(PLATEAU_SHOULDER)..low]
            .iter()
            .sum();
        if count[top] > 0 && held >= PLATEAU_MIN && held >= 2 * shoulder && 16 * above <= held {
            return Some(PLATEAU_BASE + top as f32 * PLATEAU_BIN);
        }
        above += count[top];
    }
    None
}

#[cfg(test)]
mod tests {
    use super::super::normalize::{Levels, normalize, normalize_tile};
    use super::super::{Cfa, CfaColor};
    use super::*;

    fn raw(w: usize, h: usize, seed: usize) -> Vec<u16> {
        (0..w * h)
            .map(|i| ((i * 7919 + seed * 104_729) % 16_000) as u16 + 40)
            .collect()
    }

    fn plane_codes(cfa: Cfa) -> [u8; 4] {
        std::array::from_fn(|p| match cfa.color_at(p & 1, p >> 1) {
            CfaColor::Red => 0,
            CfaColor::Green => 1,
            CfaColor::Blue => 2,
        })
    }

    #[test]
    fn a_two_by_two_mosaic_gives_the_bits_of_the_bayer_r1_for_all_four_orders() {
        let (w, h) = (23, 17);
        let data = raw(w, h, 1);
        let q: Vec<f32> = (0..w * h).map(|i| (i % 5) as f32).collect();
        for cfa in Cfa::ALL {
            let black = [10.0, 20.5, 30.0, 40.25];
            let white = [15_000.0, 15_100.0, 15_200.0, 15_300.0];
            let lv = Levels { black, white };
            let map = PhaseMap::bayer(plane_codes(cfa));
            // The same four numbers, indexed by phase for black and by plane for white: the
            // Bayer levels are per position, so the black table is per phase and the white of a
            // plane is the position's, which is only possible when both greens agree.
            let white_of_plane = [white[0], white[1], white[3]];
            let lv_white = Levels::uniform(0.0, 1.0);
            let _ = lv_white;
            let lv2 = Levels {
                black,
                white: std::array::from_fn(|p| white_of_plane[usize::from(plane_codes(cfa)[p])]),
            };
            let levels = PhaseLevels::new(2, 2, black.to_vec(), white_of_plane.to_vec()).unwrap();
            for qstep in [None, Some(q.as_slice())] {
                let (want, want_mask) = normalize(&data, w, h, cfa, &lv2, qstep).unwrap();
                let (got, got_mask) = normalize_phases(&data, w, h, &map, &levels, qstep).unwrap();
                assert_eq!(got.data, want.data, "{cfa:?}");
                assert_eq!(got_mask, want_mask, "{cfa:?}");
                assert!(
                    has_clipped(&data, w, h, &map, &levels, qstep) == (want_mask.data.contains(&1))
                );
            }
            let _ = lv;
        }
    }

    /// X-Trans.
    #[rustfmt::skip]
    const XTRANS: [u8; 36] = [
        1, 2, 1, 1, 0, 1,
        0, 1, 0, 2, 1, 2,
        1, 2, 1, 1, 0, 1,
        1, 0, 1, 1, 2, 1,
        2, 1, 2, 0, 1, 0,
        1, 0, 1, 1, 2, 1,
    ];

    fn xtrans() -> (PhaseMap, PhaseLevels) {
        let map = PhaseMap::new(6, 6, 3, XTRANS.to_vec()).unwrap();
        let black: Vec<f32> = (0..36).map(|i| 100.0 + i as f32).collect();
        let levels = PhaseLevels::new(6, 6, black, vec![10_000.0, 10_100.0, 10_200.0]).unwrap();
        (map, levels)
    }

    #[test]
    fn every_pixel_of_an_x_trans_frame_is_normalised_with_its_own_phase() {
        let (map, levels) = xtrans();
        let (w, h) = (25, 19);
        let data = raw(w, h, 2);
        let (m, mask) = normalize_phases(&data, w, h, &map, &levels, None).unwrap();
        for y in 0..h {
            for x in 0..w {
                let plane = usize::from(XTRANS[(y % 6) * 6 + x % 6]);
                assert_eq!(m.plane_at(x, y), plane);
                let black = 100.0 + ((y % 6) * 6 + x % 6) as f32;
                let white = [10_000.0, 10_100.0, 10_200.0][plane];
                let want = ((f32::from(data[y * w + x]) - black) * (1.0 / (white - black)))
                    .max(NEGATIVE_FLOOR);
                assert_eq!(m.data[y * w + x], want, "({x}, {y})");
                assert_eq!(
                    mask.data[y * w + x] != 0,
                    want >= CLIP_FRACTION,
                    "mask ({x}, {y})"
                );
            }
        }
    }

    #[test]
    fn a_tile_has_the_frames_values_and_an_aligned_tile_has_the_frames_phases_from_its_corner() {
        let (map, levels) = xtrans();
        let (w, h) = (31, 29);
        let data = raw(w, h, 3);
        let (whole, wmask) = normalize_phases(&data, w, h, &map, &levels, None).unwrap();
        // A tile at an arbitrary origin.
        let (x0, y0, tw, th) = (7usize, 11usize, 13usize, 9usize);
        let tile: Vec<u16> = (y0..y0 + th)
            .flat_map(|y| (x0..x0 + tw).map(move |x| (x, y)))
            .map(|(x, y)| data[y * w + x])
            .collect();
        let place = Placement::whole(w, h).offset(x0, y0);
        let (t, tmask) = normalize_phases_tile(&tile, tw, th, place, &map, &levels, None).unwrap();
        for y in 0..th {
            for x in 0..tw {
                assert_eq!(t.get(x, y), whole.get(x + x0, y + y0));
                assert_eq!(tmask.data[y * tw + x], wmask.data[(y + y0) * w + x + x0]);
            }
        }
        // The aligned tile around a core starts and ends on the repeat (clamped to the frame).
        let core = Rect::new(7, 11, 13, 9);
        let aligned = map.aligned_tile(core, w, h);
        assert_eq!(aligned, Rect::new(6, 6, 18, 18));
        assert_eq!((aligned.x % 6, aligned.y % 6), (0, 0));
        assert!(aligned.x <= core.x && aligned.x1() >= core.x1());
        assert!(aligned.y <= core.y && aligned.y1() >= core.y1());
        // Its phases, seen from its own corner, are the frame's.
        for y in 0..aligned.h {
            for x in 0..aligned.w {
                assert_eq!(
                    map.plane_at(x, y),
                    map.plane_at(x + aligned.x, y + aligned.y)
                );
            }
        }
        // At the frame's edge the tile is clamped to the frame.
        let edge = map.aligned_tile(Rect::new(24, 24, 7, 5), w, h);
        assert_eq!((edge.x1(), edge.y1()), (w, h));
        // The 2 by 2 tile function agrees with the shifted pattern of the tile.
        let shifted = map.shifted(x0, y0);
        for y in 0..6 {
            for x in 0..6 {
                assert_eq!(shifted.plane_at(x, y), map.plane_at(x + x0, y + y0));
            }
        }
        let _ = normalize_tile::<u16>;
    }

    #[test]
    fn levels_without_a_range_and_bad_buffers_are_refused() {
        let (map, _) = xtrans();
        let data = raw(12, 12, 4);
        let bad = PhaseLevels::new(1, 1, vec![500.0], vec![400.0, 10_000.0, 10_000.0]).unwrap();
        assert!(normalize_phases(&data, 12, 12, &map, &bad, None).is_err());
        let nan = PhaseLevels::new(1, 1, vec![f32::NAN], vec![1000.0]).unwrap();
        assert!(normalize_phases(&data, 12, 12, &map, &nan, None).is_err());
        let ok = PhaseLevels::uniform(0.0, 1000.0, 3);
        assert!(normalize_phases(&data[..100], 12, 12, &map, &ok, None).is_err());
        assert!(normalize_phases(&data, 12, 12, &map, &ok, Some(&[0.0; 3])).is_err());
        assert!(PhaseMap::new(0, 2, 3, vec![]).is_err());
        assert!(PhaseMap::new(2, 2, 3, vec![0, 1, 1]).is_err());
        assert!(PhaseMap::new(2, 2, 2, vec![0, 1, 1, 2]).is_err());
        assert!(PhaseMap::new(2, 2, 5, vec![0, 1, 1, 2]).is_err());
        assert!(PhaseLevels::new(2, 2, vec![0.0; 3], vec![1.0]).is_err());
    }

    #[test]
    fn the_clip_plateau_is_a_pile_at_the_top_and_nothing_else() {
        let map = PhaseMap::bayer([0, 1, 1, 2]);
        let levels = PhaseLevels::uniform(100.0, 10_100.0, 3);
        // 200 by 100: a ramp up to 0.8, then `tail` samples set by `at`.
        let with = |at: &[(u16, usize)]| {
            let mut data: Vec<u16> = (0..20_000).map(|i| 100 + (i % 8000) as u16).collect();
            let mut next = 0;
            for &(code, n) in at {
                data[next..next + n].fill(code);
                next += n;
            }
            clip_plateau(&data, 200, 100, &map, &levels)
        };
        let near = |got: Option<f32>, want: f32| got.is_some_and(|g| (g - want).abs() < 0.001);
        assert_eq!(with(&[]), None);
        for code in [9_800u16, 9_100, 8_700] {
            let want = f32::from(code - 100) / 10_000.0;
            assert!(near(with(&[(code, 500)]), want), "{code}");
            // A few photosites stuck above it do not hide it.
            assert!(near(with(&[(10_100, 20), (code, 500)]), want), "{code}");
        }
        // Too few, under 0.85, or with more than a sixteenth of them above.
        assert_eq!(with(&[(9_800, 63)]), None);
        assert_eq!(with(&[(8_500, 500)]), None);
        assert_eq!(with(&[(10_100, 60), (9_800, 500)]), None);
        // The highest pile is the one.
        assert!(near(with(&[(10_100, 2000), (9_800, 500)]), 1.0));
        assert_eq!(clip_plateau(&[0u16; 3], 2, 2, &map, &levels), None);
    }
}
