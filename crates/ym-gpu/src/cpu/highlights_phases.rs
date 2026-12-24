//! R5 highlight reconstruction for a mosaic of any repeat and any number of planes (DN-17,
//! `docs/38-dng-input.md` section 6.4): the opposed-channel method of [`super::highlights`], driven by
//! the phase table.
//!
//! Where R5 works on 2 by 2 superpixels, this works on **cells**: the smallest square of side `m`
//! such that every `m` by `m` block of the grid (anchored at the frame's first photosite) holds every
//! plane of the mosaic ([`cell_size`]): 2 for Bayer, RGBE and CYGM, 3 for X-Trans and for a Quad
//! Bayer mosaic at full resolution. A cell has one value per plane (the mean of that plane's
//! photosites, clipped ones included) and one clipped flag per plane (any of them clipped). From there
//! on the steps are R5's: the opposed estimate over the 3 by 3 cells around (the cube-root mean of the
//! unclipped other planes), one global chroma offset per plane from the unclipped cells that border
//! clipped ones, `max(original, estimate + offset)`, and a cell whose photosites are all clipped is
//! raised to its largest, a neutral. On a Bayer mosaic with unit gains it gives the bits of R5.
//!
//! **Balance.** R5 works on a mosaic that R4 has balanced. These mosaics are balanced after the
//! demosaic, so this module takes the gain of every plane, works in balanced values and writes
//! `value / gain` back. A photosite it does not raise keeps its bits.
//!
//! Full cells only are counted. A photosite in the remainder at the right or bottom edge (a frame side
//! that `m` does not divide) takes the estimate of the last full cell, so a blown edge is rebuilt too.
//!
//! The grid is anchored at frame `(0, 0)`, so a buffer must start on a multiple of the cell; for a
//! tile to equal the frame it holds two more cells on every side than the rows and columns that are
//! read from it. Everything is deterministic on any thread count.

use rayon::prelude::*;

use super::phases::{MAX_PLANES, PhaseMap, PhaseMosaic};
use super::{ClipMask, CpuError, split_range};

/// Fixed band height (in cell rows) of the reduction, as in R5.
const BAND_ROWS: usize = 64;

/// The side of a cell of `map`: the smallest `m` for which every `m` by `m` block of the grid holds
/// every plane that the mosaic has.
pub fn cell_size(map: &PhaseMap) -> usize {
    let (rows, cols) = (map.rows(), map.cols());
    let present = map
        .plane_table()
        .iter()
        .fold(0u8, |a, &p| a | (1 << (p & 7)));
    let largest = rows.max(cols);
    (1..largest)
        .find(|&m| {
            // Every block start modulo the repeat that a multiple of `m` can take.
            (0..rows).all(|by| {
                (0..cols).all(|bx| {
                    let (y0, x0) = (by * m, bx * m);
                    let mut held = 0u8;
                    for y in y0..y0 + m {
                        for x in x0..x0 + m {
                            held |= 1 << (map.plane_at(x, y) & 7);
                        }
                    }
                    held == present
                })
            })
        })
        .unwrap_or(largest)
}

/// Running sums for the global chroma correction, mergeable across bands.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhaseOffsetAccumulator {
    /// Sum of `x_c - y_c` per plane over the reference cells.
    pub sum: [f64; MAX_PLANES],
    /// Number of reference cells per plane.
    pub count: [u64; MAX_PLANES],
}

impl PhaseOffsetAccumulator {
    /// Adds another accumulator (merged in a fixed order for reproducible sums).
    pub fn merge(&mut self, other: &Self) {
        for c in 0..MAX_PLANES {
            self.sum[c] += other.sum[c];
            self.count[c] += other.count[c];
        }
    }

    /// The offset of every plane; 0 for a plane without reference cells.
    pub fn offsets(&self) -> [f64; MAX_PLANES] {
        std::array::from_fn(|c| {
            if self.count[c] > 0 {
                self.sum[c] / self.count[c] as f64
            } else {
                0.0
            }
        })
    }
}

/// The cell image of a buffer.
struct Cells {
    m: usize,
    sw: usize,
    sh: usize,
    planes: usize,
    /// `planes` values per cell, balanced.
    value: Vec<f32>,
    cbrt: Vec<f32>,
    /// Bit `c` set when plane `c` of the cell has a clipped photosite (or no photosite).
    clipped: Vec<u8>,
    /// Bit `c` set when plane `c` of the cell has a clipped photosite.
    own: Vec<u8>,
    /// `own` over the 3 by 3 cells around.
    near: Vec<u8>,
    /// The largest balanced value of a cell whose photosites are all clipped, else -infinity.
    floor: Vec<f32>,
}

impl Cells {
    fn build(
        mosaic: &PhaseMosaic,
        mask: &ClipMask,
        gains: &[f32; MAX_PLANES],
    ) -> Result<Cells, CpuError> {
        if (mosaic.width, mosaic.height) != (mask.width, mask.height) {
            return Err(CpuError::Mismatch(format!(
                "mosaic {}x{} and clip mask {}x{} differ",
                mosaic.width, mosaic.height, mask.width, mask.height
            )));
        }
        let m = cell_size(&mosaic.map);
        if !mosaic.place.x0.is_multiple_of(m) || !mosaic.place.y0.is_multiple_of(m) {
            return Err(CpuError::Mismatch(format!(
                "highlight reconstruction needs a tile on the {m} px grid, got origin ({}, {})",
                mosaic.place.x0, mosaic.place.y0
            )));
        }
        let (sw, sh) = (mosaic.width / m, mosaic.height / m);
        let n = sw * sh;
        let planes = mosaic.map.planes();
        let mut value = vec![0.0f32; planes * n];
        let mut clipped = vec![0u8; n];
        let mut own = vec![0u8; n];
        let mut floor = vec![f32::NEG_INFINITY; n];
        value
            .par_chunks_mut((planes * sw).max(1))
            .zip(clipped.par_chunks_mut(sw.max(1)))
            .zip(own.par_chunks_mut(sw.max(1)))
            .zip(floor.par_chunks_mut(sw.max(1)))
            .enumerate()
            .for_each(|(j, (((value, clipped), own), floor))| {
                for i in 0..sw {
                    let mut sum = [0.0f32; MAX_PLANES];
                    let mut cnt = [0u32; MAX_PLANES];
                    let mut clip = 0u8;
                    let mut all = true;
                    let mut top = f32::NEG_INFINITY;
                    for y in j * m..(j + 1) * m {
                        for x in i * m..(i + 1) * m {
                            let c = mosaic.plane_at(x, y);
                            let v = mosaic.data[y * mosaic.width + x] * gains[c];
                            sum[c] += v;
                            cnt[c] += 1;
                            top = top.max(v);
                            if mask.data[y * mosaic.width + x] != 0 {
                                clip |= 1 << c;
                            } else {
                                all = false;
                            }
                        }
                    }
                    let mut absent = 0u8;
                    for c in 0..planes {
                        if cnt[c] == 0 {
                            absent |= 1 << c;
                        } else {
                            value[i * planes + c] = sum[c] / cnt[c] as f32;
                        }
                    }
                    own[i] = clip;
                    clipped[i] = clip | absent;
                    if all {
                        floor[i] = top;
                    }
                }
            });
        let cbrt: Vec<f32> = value.par_iter().map(|v| v.cbrt()).collect();
        // 3 by 3 dilation of `own`, separably.
        let mut tmp = vec![0u8; n];
        tmp.par_chunks_mut(sw.max(1))
            .enumerate()
            .for_each(|(j, row)| {
                for (i, r) in row.iter_mut().enumerate() {
                    let lo = i.saturating_sub(1);
                    let hi = (i + 1).min(sw - 1);
                    *r = (lo..=hi).fold(0, |a, k| a | own[j * sw + k]);
                }
            });
        let mut near = vec![0u8; n];
        near.par_chunks_mut(sw.max(1))
            .enumerate()
            .for_each(|(j, row)| {
                let lo = j.saturating_sub(1);
                let hi = (j + 1).min(sh - 1);
                for (i, r) in row.iter_mut().enumerate() {
                    *r = (lo..=hi).fold(0, |a, k| a | tmp[k * sw + i]);
                }
            });
        Ok(Cells {
            m,
            sw,
            sh,
            planes,
            value,
            cbrt,
            clipped,
            own,
            near,
            floor,
        })
    }

    /// Opposed estimate for plane `c` at cell `(i, j)`; `None` without usable neighbours.
    #[inline]
    fn opposed(&self, i: usize, j: usize, c: usize) -> Option<f32> {
        let (i0, i1) = (i.saturating_sub(1), (i + 1).min(self.sw - 1));
        let (j0, j1) = (j.saturating_sub(1), (j + 1).min(self.sh - 1));
        let mut sum = 0.0f32;
        let mut cnt = 0u32;
        for jj in j0..=j1 {
            for ii in i0..=i1 {
                let idx = jj * self.sw + ii;
                for k in 0..self.planes {
                    if k != c && self.clipped[idx] & (1 << k) == 0 {
                        sum += self.cbrt[idx * self.planes + k];
                        cnt += 1;
                    }
                }
            }
        }
        (cnt > 0).then(|| {
            let mean = sum / cnt as f32;
            mean * mean * mean
        })
    }
}

/// The chroma sums over the full cells whose first row lies in the buffer rows `rows`. Cells outside
/// them still feed the neighbourhoods.
///
/// # Errors
///
/// [`CpuError::Mismatch`] for a buffer off the cell grid or a mask of another size.
pub fn accumulate(
    mosaic: &PhaseMosaic,
    mask: &ClipMask,
    gains: &[f32; MAX_PLANES],
    rows: std::ops::Range<usize>,
) -> Result<PhaseOffsetAccumulator, CpuError> {
    let cells = Cells::build(mosaic, mask, gains)?;
    let mut total = PhaseOffsetAccumulator::default();
    if cells.sw == 0 || cells.sh == 0 {
        return Ok(total);
    }
    let j_lo = rows.start.div_ceil(cells.m);
    let j_hi = rows.end.div_ceil(cells.m).min(cells.sh);
    let count = j_hi.saturating_sub(j_lo);
    let bands = split_range(count, count.div_ceil(BAND_ROWS));
    let parts: Vec<PhaseOffsetAccumulator> = bands
        .par_iter()
        .map(|band| {
            let mut acc = PhaseOffsetAccumulator::default();
            for j in (j_lo + band.start)..(j_lo + band.end) {
                for i in 0..cells.sw {
                    let idx = j * cells.sw + i;
                    if cells.own[idx] != 0 || cells.near[idx] == 0 {
                        continue;
                    }
                    for c in 0..cells.planes {
                        if cells.near[idx] & (1 << c) == 0 || cells.clipped[idx] & (1 << c) != 0 {
                            continue;
                        }
                        if let Some(y) = cells.opposed(i, j, c) {
                            acc.sum[c] +=
                                f64::from(cells.value[idx * cells.planes + c]) - f64::from(y);
                            acc.count[c] += 1;
                        }
                    }
                }
            }
            acc
        })
        .collect();
    for p in &parts {
        total.merge(p);
    }
    Ok(total)
}

/// Rebuilds every clipped photosite of `mosaic` with the chroma `offsets`.
///
/// # Errors
///
/// As [`accumulate`].
pub fn apply(
    mosaic: &mut PhaseMosaic,
    mask: &ClipMask,
    gains: &[f32; MAX_PLANES],
    offsets: &[f64; MAX_PLANES],
) -> Result<(), CpuError> {
    let cells = Cells::build(mosaic, mask, gains)?;
    if cells.sw == 0 || cells.sh == 0 {
        return Ok(());
    }
    let (width, place, map) = (mosaic.width, mosaic.place, mosaic.map.clone());
    mosaic
        .data
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, row)| {
            let j = (y / cells.m).min(cells.sh - 1);
            let flags = &mask.data[y * width..(y + 1) * width];
            let mut last = usize::MAX;
            let mut estimate = [None::<f32>; MAX_PLANES];
            for (x, v) in row.iter_mut().enumerate() {
                if flags[x] == 0 {
                    continue;
                }
                let i = (x / cells.m).min(cells.sw - 1);
                if i != last {
                    last = i;
                    for (c, e) in estimate.iter_mut().enumerate().take(cells.planes) {
                        *e = cells.opposed(i, j, c).map(|y| y + offsets[c] as f32);
                    }
                }
                let c = map.plane_at(place.x0 + x, place.y0 + y);
                let balanced = *v * gains[c];
                let mut raised = balanced;
                if let Some(e) = estimate[c] {
                    raised = raised.max(e);
                }
                raised = raised.max(cells.floor[j * cells.sw + i]);
                if raised > balanced {
                    *v = raised / gains[c];
                }
            }
        });
    Ok(())
}

/// Both steps over one buffer (a whole frame).
///
/// # Errors
///
/// As [`accumulate`].
pub fn reconstruct(
    mosaic: &mut PhaseMosaic,
    mask: &ClipMask,
    gains: &[f32; MAX_PLANES],
) -> Result<PhaseOffsetAccumulator, CpuError> {
    let acc = accumulate(mosaic, mask, gains, 0..mosaic.height)?;
    apply(mosaic, mask, gains, &acc.offsets())?;
    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::super::{Cfa, Mosaic, Placement, highlights};
    use super::*;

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

    #[test]
    fn the_cell_is_the_smallest_that_holds_every_plane() {
        let size = |r, c, p, t: &[u8]| cell_size(&PhaseMap::new(r, c, p, t.to_vec()).unwrap());
        assert_eq!(size(2, 2, 3, &[0, 1, 1, 2]), 2);
        assert_eq!(size(2, 2, 4, &[0, 1, 2, 3]), 2);
        assert_eq!(size(6, 6, 3, &XTRANS), 3);
        let quad = [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 2, 2, 1, 1, 2, 2];
        assert_eq!(size(4, 4, 3, &quad), 3);
    }

    /// A blown object on a textured ground, one plane after the other clipping.
    fn scene(w: usize, h: usize, cfa: Cfa, gains: [f32; 3]) -> (Mosaic, ClipMask) {
        let mut m = Mosaic::new(w, h, cfa);
        let mut mask = ClipMask::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let d = ((x as f32 - 30.0).hypot(y as f32 - 22.0) / 20.0).min(2.0);
                let level = 2.2 - d + 0.02 * ((x * 7 + y * 13) % 11) as f32;
                let c = cfa.color_at(x, y).plane();
                let raw = level * [0.9, 1.0, 0.6][c] / gains[c];
                mask.data[y * w + x] = u8::from(raw >= 0.995);
                m.data[y * w + x] = raw.min(1.0);
            }
        }
        (m, mask)
    }

    #[test]
    fn a_bayer_mosaic_gives_the_bits_of_r5_for_all_four_orders() {
        for cfa in Cfa::ALL {
            let (w, h) = (64, 48);
            let gains = [2.1f32, 1.0, 1.7];
            let (raw, mask) = scene(w, h, cfa, gains);
            // R5 sees the balanced mosaic.
            let mut want = raw.clone();
            for y in 0..h {
                for x in 0..w {
                    want.data[y * w + x] *= gains[cfa.color_at(x, y).plane()];
                }
            }
            let balanced = want.data.clone();
            let off = highlights::reconstruct(&mut want, &mask).unwrap();
            assert!(off.count.iter().any(|&n| n > 0));
            assert!(want.data != balanced);
            let codes = std::array::from_fn(|p| cfa.color_at(p & 1, p >> 1).plane() as u8);
            let mut got = PhaseMosaic {
                width: w,
                height: h,
                place: Placement::whole(w, h),
                map: PhaseMap::bayer(codes),
                data: balanced.clone(),
            };
            let acc = reconstruct(&mut got, &mask, &[1.0; 4]).unwrap();
            assert_eq!(acc.offsets()[..3], off.offset, "{cfa:?}");
            assert_eq!(got.data, want.data, "{cfa:?}");
            // With the gains inside the module the raw mosaic ends within one rounding of R5.
            let mut own = PhaseMosaic {
                data: raw.data.clone(),
                ..got.clone()
            };
            reconstruct(&mut own, &mask, &[gains[0], gains[1], gains[2], 1.0]).unwrap();
            for y in 0..h {
                for x in 0..w {
                    let g = gains[cfa.color_at(x, y).plane()];
                    let (a, b) = (own.data[y * w + x] * g, want.data[y * w + x]);
                    assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "{a} {b}");
                }
            }
        }
    }

    #[test]
    fn an_unclipped_mosaic_is_untouched_and_the_grid_is_checked() {
        let map = PhaseMap::new(6, 6, 3, XTRANS.to_vec()).unwrap();
        let data: Vec<f32> = (0..900).map(|i| (i % 37) as f32 / 40.0).collect();
        let mut m = PhaseMosaic {
            width: 30,
            height: 30,
            place: Placement::whole(30, 30),
            map,
            data: data.clone(),
        };
        let mask = ClipMask::new(30, 30);
        let acc = reconstruct(&mut m, &mask, &[1.9, 1.0, 1.6, 1.0]).unwrap();
        assert_eq!(acc.count, [0; 4]);
        assert_eq!(m.data, data);
        m.place = Placement::whole(60, 60).offset(1, 0);
        assert!(reconstruct(&mut m, &mask, &[1.0; 4]).is_err());
    }
}
