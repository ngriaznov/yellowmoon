//! Where the estimator reads its pixels from.
//!
//! The estimator touches about 2 MP of a 50 MP frame, so it asks for rectangles instead of a whole
//! normalised plane. [`U16Mosaic`] applies R1 (`docs/05-raw-processing.md`) to only those
//! rectangles, which keeps estimation off the 50 MP normalisation pass.

use super::EstimateError;

/// Lowest value R1 keeps.
const NEGATIVE_CLAMP: f32 = -0.05;

/// A 2-D plane of normalised values that can be read by rectangle.
///
/// Rectangles handed to [`PlaneSource::read_rect`] always start at an even `x0` and `y0`, so the
/// CFA phase of the origin is preserved.
pub trait PlaneSource: Sync {
    /// Width in photosites.
    fn width(&self) -> usize;
    /// Height in photosites.
    fn height(&self) -> usize;
    /// Fills `out` (`w * h` values, row-major) with the rectangle at `(x0, y0)`.
    fn read_rect(&self, x0: usize, y0: usize, w: usize, h: usize, out: &mut [f32]);
}

/// Checks that a buffer of `len` values holds `height` rows of `width` values that are `stride`
/// apart. The size arithmetic is checked: dimensions that come from a file header must not be able
/// to overflow it (a wrapped product would let a short buffer through and fail later on a read).
fn check_len(len: usize, width: usize, height: usize, stride: usize) -> Result<(), EstimateError> {
    let needed = stride
        .checked_mul(height.saturating_sub(1))
        .and_then(|rows| rows.checked_add(width));
    match needed {
        Some(needed) if width > 0 && height > 0 && stride >= width && len >= needed => Ok(()),
        _ => Err(EstimateError::BadInput(format!(
            "buffer of {len} values does not hold {width} x {height} (stride {stride})"
        ))),
    }
}

/// A normalised `f32` mosaic (R1 already applied), for tests and for callers that normalised early.
pub struct F32Plane<'a> {
    data: &'a [f32],
    width: usize,
    height: usize,
    stride: usize,
}

impl<'a> F32Plane<'a> {
    /// Wraps a tightly packed plane.
    ///
    /// # Errors
    ///
    /// Returns [`EstimateError::BadInput`] when the slice is too short.
    pub fn new(data: &'a [f32], width: usize, height: usize) -> Result<Self, EstimateError> {
        Self::with_stride(data, width, height, width)
    }

    /// Wraps a plane whose rows are `stride` values apart.
    ///
    /// # Errors
    ///
    /// Returns [`EstimateError::BadInput`] when the slice is too short.
    pub fn with_stride(
        data: &'a [f32],
        width: usize,
        height: usize,
        stride: usize,
    ) -> Result<Self, EstimateError> {
        check_len(data.len(), width, height, stride)?;
        Ok(Self {
            data,
            width,
            height,
            stride,
        })
    }
}

impl PlaneSource for F32Plane<'_> {
    fn width(&self) -> usize {
        self.width
    }
    fn height(&self) -> usize {
        self.height
    }
    fn read_rect(&self, x0: usize, y0: usize, w: usize, h: usize, out: &mut [f32]) {
        for r in 0..h {
            let src = (y0 + r) * self.stride + x0;
            out[r * w..(r + 1) * w].copy_from_slice(&self.data[src..src + w]);
        }
    }
}

/// A raw sample the estimator can normalise: the decoder's `u16` codes, or the `f32` values of a DNG
/// with floating-point or wide-integer samples (`docs/38` section 32).
pub trait RawSample: Copy + Sync {
    /// The sample as `f32` (exact for `u16`).
    fn to_f32(self) -> f32;
}

impl RawSample for u16 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
}

impl RawSample for f32 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
}

/// A raw `u16` mosaic normalised on the fly: `(raw - black[p]) / (white[p] - black[p])` per CFA
/// position `p = 2 * (y & 1) + (x & 1)`, floored at -0.05 (R1).
pub type U16Mosaic<'a> = RawMosaic<'a, u16>;

/// A raw `f32` mosaic normalised on the fly, as [`U16Mosaic`] (a DNG with floating-point samples).
pub type F32Mosaic<'a> = RawMosaic<'a, f32>;

/// A raw mosaic of samples of type `T` normalised on the fly ([`U16Mosaic`], [`F32Mosaic`]).
pub struct RawMosaic<'a, T: RawSample> {
    data: &'a [T],
    width: usize,
    height: usize,
    stride: usize,
    black: [f32; 4],
    scale: [f32; 4],
}

impl<'a, T: RawSample> RawMosaic<'a, T> {
    /// Wraps a tightly packed mosaic with the per-position black and white levels.
    ///
    /// # Errors
    ///
    /// Returns [`EstimateError::BadInput`] when the slice is too short or a level pair has
    /// `white <= black`.
    pub fn new(
        data: &'a [T],
        width: usize,
        height: usize,
        black: [f32; 4],
        white: [f32; 4],
    ) -> Result<Self, EstimateError> {
        Self::with_stride(data, width, height, width, black, white)
    }

    /// Like [`U16Mosaic::new`] for rows that are `stride` values apart.
    ///
    /// # Errors
    ///
    /// Returns [`EstimateError::BadInput`] when the slice is too short or a level pair has
    /// `white <= black`.
    pub fn with_stride(
        data: &'a [T],
        width: usize,
        height: usize,
        stride: usize,
        black: [f32; 4],
        white: [f32; 4],
    ) -> Result<Self, EstimateError> {
        check_len(data.len(), width, height, stride)?;
        let mut scale = [0.0; 4];
        for p in 0..4 {
            if white[p].partial_cmp(&black[p]) != Some(std::cmp::Ordering::Greater) {
                return Err(EstimateError::BadInput(format!(
                    "white level {} is not above black level {} at CFA position {p}",
                    white[p], black[p]
                )));
            }
            scale[p] = 1.0 / (white[p] - black[p]);
        }
        Ok(Self {
            data,
            width,
            height,
            stride,
            black,
            scale,
        })
    }
}

impl<T: RawSample> PlaneSource for RawMosaic<'_, T> {
    fn width(&self) -> usize {
        self.width
    }
    fn height(&self) -> usize {
        self.height
    }
    fn read_rect(&self, x0: usize, y0: usize, w: usize, h: usize, out: &mut [f32]) {
        for r in 0..h {
            let src = &self.data[(y0 + r) * self.stride + x0..][..w];
            let dst = &mut out[r * w..(r + 1) * w];
            let py = ((y0 + r) & 1) << 1;
            for (c, (o, &raw)) in dst.iter_mut().zip(src).enumerate() {
                let p = py | ((x0 + c) & 1);
                *o = ((raw.to_f32() - self.black[p]) * self.scale[p]).max(NEGATIVE_CLAMP);
            }
        }
    }
}

/// A raw `u16` mosaic of **any repeat** normalised on the fly, per phase of the repeat
/// (`docs/38-dng-input.md` section 6.4): `(raw - black[phase]) / (white[plane] - black[phase])`,
/// floored at -0.05, the same R1 as [`U16Mosaic`] with the phase `(y mod rows) * cols + (x mod cols)`
/// in place of `2 * (y & 1) + (x & 1)`. For a mosaic that is not 2 by 2 the estimator fits on the
/// block means of each plane ([`U16Phases::plane_block_means`]).
///
/// The pattern and the levels start at the first pixel of the buffer.
pub type U16Phases<'a> = RawPhases<'a, u16>;

/// A raw `f32` mosaic of any repeat, as [`U16Phases`].
pub type F32Phases<'a> = RawPhases<'a, f32>;

/// A raw mosaic of any repeat of samples of type `T` ([`U16Phases`], [`F32Phases`]).
pub struct RawPhases<'a, T: RawSample> {
    data: &'a [T],
    width: usize,
    height: usize,
    stride: usize,
    rows: usize,
    cols: usize,
    plane_of: Vec<u8>,
    black_rows: usize,
    black_cols: usize,
    black: Vec<f32>,
    white: Vec<f32>,
}

impl<'a, T: RawSample> RawPhases<'a, T> {
    /// Wraps a mosaic whose rows are `stride` values apart. `plane_of` is the plane of each phase
    /// of a `rows` by `cols` repeat, row by row; `black` is the black level of each phase of a
    /// `black_rows` by `black_cols` repeat; `white` is the white level of each plane.
    ///
    /// # Errors
    ///
    /// [`EstimateError::BadInput`] when the buffer is too short, a table has the wrong length, a
    /// phase names a plane without a white level, or a black and white pair has no range.
    #[allow(clippy::too_many_arguments)]
    pub fn with_stride(
        data: &'a [T],
        width: usize,
        height: usize,
        stride: usize,
        (rows, cols): (usize, usize),
        plane_of: &[u8],
        (black_rows, black_cols): (usize, usize),
        black: &[f32],
        white: &[f32],
    ) -> Result<Self, EstimateError> {
        check_len(data.len(), width, height, stride)?;
        let bad = |what: &str| Err(EstimateError::BadInput(what.to_owned()));
        if rows == 0 || cols == 0 || plane_of.len() != rows.saturating_mul(cols) {
            return bad("the mosaic's phase table does not match its repeat");
        }
        if black_rows == 0
            || black_cols == 0
            || black.len() != black_rows.saturating_mul(black_cols)
        {
            return bad("the black levels do not match their repeat");
        }
        if plane_of.iter().any(|p| usize::from(*p) >= white.len()) {
            return bad("a phase names a plane without a white level");
        }
        // Every pairing of a black phase and a plane has a range (the repeats meet over their
        // least common multiple).
        for y in 0..black_rows * rows {
            for x in 0..black_cols * cols {
                let b = black[(y % black_rows) * black_cols + x % black_cols];
                let w = white[usize::from(plane_of[(y % rows) * cols + x % cols])];
                if w.partial_cmp(&b) != Some(std::cmp::Ordering::Greater) {
                    return bad("a white level is not above its black level");
                }
            }
        }
        Ok(Self {
            data,
            width,
            height,
            stride,
            rows,
            cols,
            plane_of: plane_of.to_vec(),
            black_rows,
            black_cols,
            black: black.to_vec(),
            white: white.to_vec(),
        })
    }

    /// The plane of the photosite at `(x, y)`.
    pub fn plane_at(&self, x: usize, y: usize) -> usize {
        usize::from(self.plane_of[(y % self.rows) * self.cols + x % self.cols])
    }

    fn value(&self, x: usize, y: usize) -> f32 {
        let raw = self.data[y * self.stride + x].to_f32();
        let black = self.black[(y % self.black_rows) * self.black_cols + x % self.black_cols];
        let white = self.white[self.plane_at(x, y)];
        ((raw - black) * (1.0 / (white - black))).max(NEGATIVE_CLAMP)
    }

    /// The mean of each `P` by `P` block of the photosites of `plane`, `P` the larger side of the
    /// repeat, as `(width / P, height / P, values)` (whole blocks only), row-major. A block holds
    /// the same photosites of the plane wherever it sits, so these planes are the mosaic read at
    /// `1/P` resolution, one plane at a time. A plane with no photosite in a block is `NaN`. The sums
    /// are `f64`, in a fixed order.
    pub fn plane_block_means(&self, plane: usize) -> (usize, usize, Vec<f32>) {
        let p = self.rows.max(self.cols);
        let (bw, bh) = (self.width / p, self.height / p);
        let mut out = vec![f32::NAN; bw * bh];
        for by in 0..bh {
            for bx in 0..bw {
                let (mut sum, mut n) = (0.0f64, 0u32);
                for y in by * p..(by + 1) * p {
                    for x in bx * p..(bx + 1) * p {
                        if self.plane_at(x, y) == plane {
                            sum += f64::from(self.value(x, y));
                            n += 1;
                        }
                    }
                }
                if n > 0 {
                    out[by * bw + bx] = (sum / f64::from(n)) as f32;
                }
            }
        }
        (bw, bh, out)
    }
}

impl<'a, T: RawSample> RawPhases<'a, T> {
    /// The mosaic as the estimator can fit it: see [`CompactPhases`].
    pub fn compact(self) -> CompactPhases<'a, T> {
        CompactPhases::new(self)
    }
}

/// A mosaic of any repeat read as a **2 by 2 mosaic of single colours**, which is what the estimator
/// takes: it splits its tiles into four planes by the parity of the position, and on a repeat that
/// is not 2 by 2 such a plane mixes colours, whose differences it then takes for noise (read noise
/// came out 3.6 times too high on X-Trans).
///
/// Every **cell** of the mosaic, the smallest `m` by `m` block of the grid that holds every plane
/// (3 for X-Trans and Quad Bayer, 2 for a four-colour mosaic), gives the four values of one 2 by 2
/// quad: each is one photosite of the cell, unaveraged, so its noise is the noise of a photosite
/// and the fitted model needs no scaling. Three planes are taken as first, second, second, third
/// (R, G, G, B), four as one each. The two places of the doubled plane take its first and last
/// photosite in the cell. A 2 by 2 mosaic in that order is read as it is.
pub struct CompactPhases<'a, T: RawSample> {
    mosaic: RawPhases<'a, T>,
    cell: usize,
    /// The `(dx, dy)` of the four places inside a cell, for every cell of `rows` by `cols` cells
    /// (the offsets repeat with the mosaic).
    sites: Vec<[(usize, usize); 4]>,
}

impl<'a, T: RawSample> CompactPhases<'a, T> {
    fn new(mosaic: RawPhases<'a, T>) -> Self {
        let (rows, cols) = (mosaic.rows, mosaic.cols);
        let held = |m: usize, x0: usize, y0: usize| {
            let mut planes = 0u64;
            for y in y0..y0 + m {
                for x in x0..x0 + m {
                    planes |= 1 << (mosaic.plane_at(x, y) % 64);
                }
            }
            planes
        };
        let largest = rows.max(cols);
        let all = held(largest, 0, 0)
            | mosaic
                .plane_of
                .iter()
                .fold(0, |a, p| a | 1 << (u32::from(*p) % 64));
        let cell = (1..largest)
            .find(|&m| (0..rows).all(|y| (0..cols).all(|x| held(m, x * m, y * m) == all)))
            .unwrap_or(largest);
        let present: Vec<usize> = (0..64).filter(|p| all & (1 << p) != 0).collect();
        let roles: [usize; 4] = match present.len() {
            1 => [0; 4],
            2 => [0, 1, 1, 0],
            3 => [0, 1, 1, 2],
            _ => [0, 1, 2, 3],
        };
        let sites = (0..rows)
            .flat_map(|cy| (0..cols).map(move |cx| (cx * cell, cy * cell)))
            .map(|(x0, y0)| {
                std::array::from_fn(|place| {
                    let plane = present.get(roles[place]).copied().unwrap_or(0);
                    let own: Vec<(usize, usize)> = (0..cell)
                        .flat_map(|dy| (0..cell).map(move |dx| (dx, dy)))
                        .filter(|&(dx, dy)| mosaic.plane_at(x0 + dx, y0 + dy) == plane)
                        .collect();
                    let uses = roles.iter().filter(|&&r| r == roles[place]).count();
                    let before = roles[..place]
                        .iter()
                        .filter(|&&r| r == roles[place])
                        .count();
                    let at = before * own.len().saturating_sub(1) / (uses - 1).max(1);
                    own.get(at).copied().unwrap_or((0, 0))
                })
            })
            .collect();
        Self {
            mosaic,
            cell,
            sites,
        }
    }
}

impl<T: RawSample> PlaneSource for CompactPhases<'_, T> {
    fn width(&self) -> usize {
        2 * (self.mosaic.width / self.cell)
    }
    fn height(&self) -> usize {
        2 * (self.mosaic.height / self.cell)
    }
    fn read_rect(&self, x0: usize, y0: usize, w: usize, h: usize, out: &mut [f32]) {
        let (rows, cols) = (self.mosaic.rows, self.mosaic.cols);
        for (y, row) in (y0..y0 + h).zip(out.chunks_mut(w.max(1))) {
            let cy = y / 2;
            for (x, o) in (x0..).zip(row) {
                let cx = x / 2;
                let (dx, dy) = self.sites[(cy % rows) * cols + cx % cols][(y & 1) * 2 + (x & 1)];
                *o = self.mosaic.value(cx * self.cell + dx, cy * self.cell + dy);
            }
        }
    }
}

impl<T: RawSample> PlaneSource for RawPhases<'_, T> {
    fn width(&self) -> usize {
        self.width
    }
    fn height(&self) -> usize {
        self.height
    }
    fn read_rect(&self, x0: usize, y0: usize, w: usize, h: usize, out: &mut [f32]) {
        for r in 0..h {
            for c in 0..w {
                out[r * w + c] = self.value(x0 + c, y0 + r);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u16_mosaic_applies_r1_per_position() {
        let (w, h) = (4, 4);
        let data: Vec<u16> = (0..16).map(|i| 100 + i as u16 * 10).collect();
        let black = [100.0, 110.0, 120.0, 130.0];
        let white = [200.0, 210.0, 220.0, 230.0];
        let m = U16Mosaic::new(&data, w, h, black, white).unwrap();
        let mut out = vec![0.0; 16];
        m.read_rect(0, 0, 4, 4, &mut out);
        for y in 0..4usize {
            for x in 0..4usize {
                let p = ((y & 1) << 1) | (x & 1);
                let raw = f32::from(data[y * 4 + x]);
                let want = ((raw - black[p]) / (white[p] - black[p])).max(-0.05);
                assert!((out[y * 4 + x] - want).abs() < 1e-6, "({x},{y})");
            }
        }
        // A sub-rectangle at an even origin sees the same values.
        let mut sub = vec![0.0; 4];
        m.read_rect(2, 2, 2, 2, &mut sub);
        assert_eq!(sub, vec![out[10], out[11], out[14], out[15]]);
    }

    #[test]
    fn negative_values_are_floored() {
        let data = vec![0u16; 4];
        let m = U16Mosaic::new(&data, 2, 2, [1000.0; 4], [2000.0; 4]).unwrap();
        let mut out = vec![0.0; 4];
        m.read_rect(0, 0, 2, 2, &mut out);
        assert!(out.iter().all(|&v| v == -0.05));
    }

    #[test]
    fn bad_buffers_and_levels_are_rejected() {
        assert!(F32Plane::new(&[0.0; 3], 2, 2).is_err());
        assert!(U16Mosaic::new(&[0; 4], 2, 2, [10.0; 4], [10.0; 4]).is_err());
        assert!(U16Mosaic::new(&[0; 4], 2, 2, [0.0; 4], [f32::NAN; 4]).is_err());
    }

    #[test]
    fn dimensions_that_overflow_the_size_arithmetic_are_rejected_not_wrapped() {
        // Found by fuzzing the constructors with header-sized garbage: `stride * (height - 1)`
        // overflowed (a panic in debug builds, a wrapped, too-small product in release builds).
        let big = usize::MAX / 2 + 3;
        let words = [0u16; 16];
        let floats = [0.0f32; 16];
        assert!(U16Mosaic::with_stride(&words, 4, big, 4, [0.0; 4], [1.0; 4]).is_err());
        assert!(U16Mosaic::with_stride(&words, 4, 4, usize::MAX - 1, [0.0; 4], [1.0; 4]).is_err());
        assert!(F32Plane::with_stride(&floats, 4, big, 4).is_err());
        assert!(F32Plane::with_stride(&floats, 4, 4, usize::MAX - 1).is_err());
        assert!(F32Plane::with_stride(&floats, usize::MAX, 1, usize::MAX).is_err());
        // Zero sizes and a stride below the width are still rejected; exact fits are accepted.
        assert!(F32Plane::new(&floats, 0, 4).is_err());
        assert!(F32Plane::new(&floats, 4, 0).is_err());
        assert!(F32Plane::with_stride(&floats, 4, 4, 3).is_err());
        assert!(F32Plane::new(&floats, 4, 4).is_ok());
        assert!(F32Plane::with_stride(&floats[..14], 4, 4, 4).is_err());
        assert!(F32Plane::with_stride(&floats[..14], 2, 4, 4).is_ok());
    }

    #[test]
    fn f32_plane_reads_rectangles_with_a_stride() {
        let data: Vec<f32> = (0..30).map(|i| i as f32).collect();
        let p = F32Plane::with_stride(&data, 4, 3, 10).unwrap();
        let mut out = vec![0.0; 4];
        p.read_rect(2, 1, 2, 2, &mut out);
        assert_eq!(out, vec![12.0, 13.0, 22.0, 23.0]);
    }

    #[test]
    fn u16_phases_with_a_two_by_two_repeat_equal_the_bayer_reader() {
        let (w, h) = (6, 4);
        let data: Vec<u16> = (0..w * h).map(|i| 100 + i as u16 * 10).collect();
        let black = [100.0, 110.0, 120.0, 130.0];
        let white = [2000.0, 2100.0, 2200.0, 2300.0];
        let bayer = U16Mosaic::new(&data, w, h, black, white).unwrap();
        // Four planes, one per position, so that the white level is per position as well.
        let phases = U16Phases::with_stride(
            &data,
            w,
            h,
            w,
            (2, 2),
            &[0, 1, 2, 3],
            (2, 2),
            &black,
            &white,
        )
        .unwrap();
        let (mut a, mut b) = (vec![0.0; w * h], vec![0.0; w * h]);
        bayer.read_rect(0, 0, w, h, &mut a);
        phases.read_rect(0, 0, w, h, &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn u16_phases_read_an_x_trans_mosaic_and_give_block_means_per_plane() {
        #[rustfmt::skip]
        let xtrans: [u8; 36] = [
            1, 2, 1, 1, 0, 1,
            0, 1, 0, 2, 1, 2,
            1, 2, 1, 1, 0, 1,
            1, 0, 1, 1, 2, 1,
            2, 1, 2, 0, 1, 0,
            1, 0, 1, 1, 2, 1,
        ];
        let (w, h) = (13, 12);
        let data: Vec<u16> = (0..w * h).map(|i| 200 + (i * 31 % 700) as u16).collect();
        let m = U16Phases::with_stride(
            &data,
            w,
            h,
            w,
            (6, 6),
            &xtrans,
            (1, 1),
            &[200.0],
            &[1000.0, 1100.0, 1200.0],
        )
        .unwrap();
        for y in 0..h {
            for x in 0..w {
                assert_eq!(m.plane_at(x, y), usize::from(xtrans[(y % 6) * 6 + x % 6]));
            }
        }
        for plane in 0..3 {
            let (bw, bh, means) = m.plane_block_means(plane);
            assert_eq!((bw, bh), (2, 2));
            let mut rect = vec![0.0; 36];
            for by in 0..bh {
                for bx in 0..bw {
                    m.read_rect(bx * 6, by * 6, 6, 6, &mut rect);
                    let (mut sum, mut n) = (0.0f64, 0);
                    for (i, v) in rect.iter().enumerate() {
                        if usize::from(xtrans[i]) == plane {
                            sum += f64::from(*v);
                            n += 1;
                        }
                    }
                    assert_eq!(means[by * bw + bx], (sum / f64::from(n)) as f32);
                }
            }
        }
    }

    #[test]
    fn compact_phases_give_every_place_one_colour_and_leave_rggb_as_it_is() {
        #[rustfmt::skip]
        let xtrans: [u8; 36] = [
            1, 2, 1, 1, 0, 1,
            0, 1, 0, 2, 1, 2,
            1, 2, 1, 1, 0, 1,
            1, 0, 1, 1, 2, 1,
            2, 1, 2, 0, 1, 0,
            1, 0, 1, 1, 2, 1,
        ];
        let (w, h) = (19, 13);
        // The sample is the plane, so a place that reads another colour shows.
        let data: Vec<f32> = (0..w * h)
            .map(|i| f32::from(xtrans[((i / w) % 6) * 6 + (i % w) % 6]))
            .collect();
        let m = F32Phases::with_stride(&data, w, h, w, (6, 6), &xtrans, (1, 1), &[0.0], &[4.0; 3])
            .unwrap()
            .compact();
        assert_eq!((m.width(), m.height()), (12, 8));
        let mut out = vec![0.0; 96];
        m.read_rect(0, 0, 12, 8, &mut out);
        for (i, v) in out.iter().enumerate() {
            let want = [0.0, 0.25, 0.25, 0.5][((i / 12) & 1) * 2 + (i & 1)];
            assert_eq!(*v, want, "{i}");
        }
        let rggb: Vec<u16> = (0..8 * 6).map(|i| 100 + i * 7).collect();
        let bayer = U16Phases::with_stride(
            &rggb,
            8,
            6,
            8,
            (2, 2),
            &[0, 1, 1, 2],
            (1, 1),
            &[100.0],
            &[1000.0; 3],
        )
        .unwrap();
        let (mut a, mut b) = (vec![0.0; 48], vec![0.0; 48]);
        bayer.read_rect(0, 0, 8, 6, &mut a);
        bayer.compact().read_rect(0, 0, 8, 6, &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn u16_phases_refuse_bad_tables_and_levels() {
        let data = vec![0u16; 16];
        let ok = |plane_of: &[u8], black: &[f32], white: &[f32]| {
            U16Phases::with_stride(&data, 4, 4, 4, (2, 2), plane_of, (1, 1), black, white).is_ok()
        };
        assert!(ok(&[0, 1, 1, 2], &[0.0], &[10.0, 10.0, 10.0]));
        assert!(!ok(&[0, 1, 1], &[0.0], &[10.0, 10.0, 10.0]));
        assert!(!ok(&[0, 1, 1, 3], &[0.0], &[10.0, 10.0, 10.0]));
        assert!(!ok(&[0, 1, 1, 2], &[], &[10.0, 10.0, 10.0]));
        assert!(!ok(&[0, 1, 1, 2], &[10.0], &[10.0, 10.0, 10.0]));
        assert!(!ok(&[0, 1, 1, 2], &[0.0], &[10.0, f32::NAN, 10.0]));
    }
}
