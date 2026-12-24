//! R5 highlight reconstruction for a mosaic of any repeat and any number of planes (DN-17,
//! `docs/38-dng-input.md` section 38): the opposed-channel idea of [`super::highlights`], taken
//! around **each photosite** and driven by the phase table.
//!
//! The window of a photosite is the smallest square centred on it that holds every plane of the
//! mosaic at every phase of the repeat ([`reach`]): 3 by 3 for Bayer, X-Trans, four colours and
//! a Quad Bayer mosaic at full resolution. A clipped photosite of plane `c` gets:
//!
//! * the **opposed estimate**: per other plane the tent-weighted mean of the cube roots of its
//!   unclipped photosites in the window, the planes averaged alike, cubed; plus the plane's global
//!   chroma offset, taken the same way over the unclipped photosites that have a clipped one of
//!   their own plane in the window;
//! * the **floor**: when clipped photosites of *every* plane lie in the window, the light there is
//!   at least the brightest of their balanced values;
//! * and keeps the largest of its own value, the estimate and the floor.
//!
//! One window per photosite, not one estimate per cell of the grid: a ramp stays a ramp, and a dark
//! photosite beside a blown one does not switch the floor off.
//!
//! **Balance.** R5 works on a mosaic that R4 has balanced. These mosaics are balanced after the
//! demosaic, so this module takes the gain of every plane, works in balanced values and writes
//! `value / gain` back. A photosite it does not raise keeps its bits.
//!
//! A buffer may start anywhere; for a tile to equal the frame it holds [`reach`] more photosites on
//! every side than are read from it. Everything is deterministic on any thread count.

use rayon::prelude::*;

use super::phases::{MAX_PLANES, PhaseMap, PhaseMosaic};
use super::{ClipMask, CpuError, split_range};

/// Fixed band height (in photosite rows) of the reduction.
const BAND_ROWS: usize = 128;

/// The radius of the window: the smallest at which the window of every phase of `map` holds every
/// plane that the mosaic has.
pub fn reach(map: &PhaseMap) -> usize {
    let (rows, cols) = (map.rows(), map.cols());
    let all = map.plane_table().iter().fold(0u16, |a, &p| a | (1 << p));
    let largest = rows.max(cols);
    (1..largest)
        .find(|&r| {
            (0..rows * cols).all(|phase| {
                // A window that starts `r` before the phase, shifted by whole repeats into the grid.
                let x0 = phase % cols + cols * r - r;
                let y0 = phase / cols + rows * r - r;
                let held = (y0..=y0 + 2 * r)
                    .flat_map(|y| (x0..=x0 + 2 * r).map(move |x| (x, y)))
                    .fold(0u16, |a, (x, y)| a | (1 << map.plane_at(x, y)));
                held == all
            })
        })
        .unwrap_or(largest)
}

/// Running sums for the global chroma correction, mergeable across bands.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhaseOffsetAccumulator {
    /// Sum of `x_c - y_c` per plane over the reference photosites.
    pub sum: [f64; MAX_PLANES],
    /// Number of reference photosites per plane.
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

    /// The offset of every plane; 0 for a plane without reference photosites.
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

/// One photosite of a window: where it is from the centre, and its weight.
#[derive(Clone, Copy, Debug)]
struct Tap {
    dx: isize,
    dy: isize,
    w: f32,
}

/// The window of every phase of the repeat: per plane, its photosites with their weights.
struct Windows {
    cols: usize,
    rows: usize,
    taps: Vec<[Vec<Tap>; MAX_PLANES]>,
}

impl Windows {
    fn new(map: &PhaseMap, radius: usize) -> Windows {
        let (rows, cols) = (map.rows(), map.cols());
        let r = radius as isize;
        let taps = (0..rows * cols)
            .map(|phase| {
                // A phase well inside the grid, so that no coordinate is negative.
                let x0 = (phase % cols + cols * radius) as isize;
                let y0 = (phase / cols + rows * radius) as isize;
                std::array::from_fn(|k| {
                    let at: Vec<(isize, isize)> = (-r..=r)
                        .flat_map(|dy| (-r..=r).map(move |dx| (dx, dy)))
                        .filter(|&(dx, dy)| {
                            map.plane_at((x0 + dx) as usize, (y0 + dy) as usize) == k
                        })
                        .collect();
                    // A tent: full weight at the centre, falling off along both axes.
                    let tent = |d: isize| (radius + 1 - d.unsigned_abs()) as f32;
                    at.iter()
                        .map(|&(dx, dy)| Tap {
                            dx,
                            dy,
                            w: tent(dx) * tent(dy),
                        })
                        .collect()
                })
            })
            .collect();
        Windows { cols, rows, taps }
    }
}

/// For every photosite, bit `c` set when a clipped photosite of plane `c` lies within `radius`.
fn dilate(bits: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    let mut rows = vec![0u8; w * h];
    rows.par_chunks_mut(w)
        .zip(bits.par_chunks(w))
        .for_each(|(out, row)| {
            for (x, o) in out.iter_mut().enumerate() {
                *o = row[x.saturating_sub(radius)..(x + radius + 1).min(w)]
                    .iter()
                    .fold(0, |a, &b| a | b);
            }
        });
    let mut out = vec![0u8; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
        for row in rows[y.saturating_sub(radius) * w..(y + radius + 1).min(h) * w].chunks_exact(w) {
            out.iter_mut().zip(row).for_each(|(o, v)| *o |= v);
        }
    });
    out
}

/// A buffer prepared for the estimate.
struct Field<'a> {
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    planes: usize,
    map: &'a PhaseMap,
    mask: &'a [u8],
    /// Balanced values and their cube roots.
    value: Vec<f32>,
    root: Vec<f32>,
    windows: Windows,
    radius: usize,
    near: Vec<u8>,
}

impl<'a> Field<'a> {
    fn build(
        mosaic: &'a PhaseMosaic,
        mask: &'a ClipMask,
        gains: &[f32; MAX_PLANES],
    ) -> Result<Option<Field<'a>>, CpuError> {
        if (mosaic.width, mosaic.height) != (mask.width, mask.height) {
            return Err(CpuError::Mismatch(format!(
                "mosaic {}x{} and clip mask {}x{} differ",
                mosaic.width, mosaic.height, mask.width, mask.height
            )));
        }
        let (w, h) = (mosaic.width, mosaic.height);
        if w == 0 || h == 0 {
            return Ok(None);
        }
        let (x0, y0) = (mosaic.place.x0, mosaic.place.y0);
        let map = &mosaic.map;
        let mut value = vec![0.0f32; w * h];
        let mut bits = vec![0u8; w * h];
        value
            .par_chunks_mut(w)
            .zip(bits.par_chunks_mut(w))
            .enumerate()
            .for_each(|(y, (value, bits))| {
                for (x, (v, b)) in value.iter_mut().zip(bits).enumerate() {
                    let c = map.plane_at(x0 + x, y0 + y);
                    *v = mosaic.data[y * w + x] * gains[c];
                    if mask.data[y * w + x] != 0 {
                        *b = 1 << c;
                    }
                }
            });
        let root = value.par_iter().map(|v| v.cbrt()).collect();
        let radius = reach(map);
        let near = dilate(&bits, w, h, radius);
        Ok(Some(Field {
            w,
            h,
            x0,
            y0,
            planes: map.planes(),
            map,
            mask: &mask.data,
            value,
            root,
            windows: Windows::new(map, radius),
            radius,
            near,
        }))
    }

    /// The opposed estimate of plane `c` at `(x, y)`: the mean over the other planes of the cube
    /// root of their unclipped photosites around, cubed. `None` without any.
    fn opposed(&self, x: usize, y: usize, c: usize) -> Option<f32> {
        let w = &self.windows;
        let taps = &w.taps[(self.y0 + y) % w.rows * w.cols + (self.x0 + x) % w.cols];
        let mut sum = 0.0f32;
        let mut count = 0u32;
        for (k, plane) in taps.iter().enumerate().take(self.planes) {
            if k == c {
                continue;
            }
            let (mut s, mut n) = (0.0f32, 0.0f32);
            for t in plane {
                let (xx, yy) = (x as isize + t.dx, y as isize + t.dy);
                if xx < 0 || yy < 0 || xx >= self.w as isize || yy >= self.h as isize {
                    continue;
                }
                let i = yy as usize * self.w + xx as usize;
                if self.mask[i] == 0 {
                    s += t.w * self.root[i];
                    n += t.w;
                }
            }
            if n > 1e-6 {
                sum += s / n;
                count += 1;
            }
        }
        (count > 0).then(|| {
            let mean = sum / count as f32;
            mean * mean * mean
        })
    }

    /// The brightest clip bound around `(x, y)` when clipped photosites of every plane are there.
    fn floor(&self, x: usize, y: usize) -> Option<f32> {
        let all = (1u16 << self.planes) - 1;
        if u16::from(self.near[y * self.w + x]) != all {
            return None;
        }
        let r = self.radius;
        let mut top = f32::NEG_INFINITY;
        for yy in y.saturating_sub(r)..(y + r + 1).min(self.h) {
            for xx in x.saturating_sub(r)..(x + r + 1).min(self.w) {
                let i = yy * self.w + xx;
                if self.mask[i] != 0 {
                    top = top.max(self.value[i]);
                }
            }
        }
        Some(top)
    }
}

/// The chroma sums over the photosites of the buffer rows `rows`: every unclipped one with a
/// clipped photosite of its own plane around. Rows outside them still feed the windows.
///
/// # Errors
///
/// [`CpuError::Mismatch`] for a mask of another size.
pub fn accumulate(
    mosaic: &PhaseMosaic,
    mask: &ClipMask,
    gains: &[f32; MAX_PLANES],
    rows: std::ops::Range<usize>,
) -> Result<PhaseOffsetAccumulator, CpuError> {
    let mut total = PhaseOffsetAccumulator::default();
    let Some(field) = Field::build(mosaic, mask, gains)? else {
        return Ok(total);
    };
    let (lo, hi) = (rows.start, rows.end.min(field.h));
    let count = hi.saturating_sub(lo);
    let bands = split_range(count, count.div_ceil(BAND_ROWS));
    let parts: Vec<PhaseOffsetAccumulator> = bands
        .par_iter()
        .map(|band| {
            let mut acc = PhaseOffsetAccumulator::default();
            for y in lo + band.start..lo + band.end {
                for x in 0..field.w {
                    let i = y * field.w + x;
                    if field.mask[i] != 0 || field.near[i] == 0 {
                        continue;
                    }
                    let c = field.map.plane_at(field.x0 + x, field.y0 + y);
                    if field.near[i] & (1 << c) == 0 {
                        continue;
                    }
                    if let Some(e) = field.opposed(x, y, c) {
                        acc.sum[c] += f64::from(field.value[i]) - f64::from(e);
                        acc.count[c] += 1;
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
    let width = mosaic.width;
    let raised: Vec<(usize, f32)> = {
        let Some(field) = Field::build(mosaic, mask, gains)? else {
            return Ok(());
        };
        (0..field.h)
            .into_par_iter()
            .flat_map_iter(|y| {
                let field = &field;
                (0..field.w).filter_map(move |x| {
                    let i = y * field.w + x;
                    if field.mask[i] == 0 {
                        return None;
                    }
                    let c = field.map.plane_at(field.x0 + x, field.y0 + y);
                    let balanced = field.value[i];
                    let mut to = balanced;
                    if let Some(e) = field.opposed(x, y, c) {
                        to = to.max(e + offsets[c] as f32);
                    }
                    if let Some(f) = field.floor(x, y) {
                        to = to.max(f);
                    }
                    (to > balanced).then(|| (y * width + x, to / gains[c]))
                })
            })
            .collect()
    };
    for (i, v) in raised {
        mosaic.data[i] = v;
    }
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
    fn the_window_is_the_smallest_that_holds_every_plane_at_every_phase() {
        let radius = |r, c, p, t: &[u8]| reach(&PhaseMap::new(r, c, p, t.to_vec()).unwrap());
        assert_eq!(radius(2, 2, 3, &[0, 1, 1, 2]), 1);
        assert_eq!(radius(2, 2, 4, &[0, 1, 2, 3]), 1);
        assert_eq!(radius(6, 6, 3, &XTRANS), 1);
        let quad = [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 2, 2, 1, 1, 2, 2];
        assert_eq!(radius(4, 4, 3, &quad), 1);
    }

    /// The opposed idea on a Bayer pattern, centred on the photosite instead of R5's superpixel.
    #[test]
    fn a_bayer_mosaic_stays_within_a_bound_of_r5_for_all_four_orders() {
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
            reconstruct(&mut got, &mask, &[1.0; 4]).unwrap();
            let (mut worst, mut sum, mut n) = (0.0f32, 0.0f32, 0);
            for (i, (&a, &b)) in got.data.iter().zip(&want.data).enumerate() {
                if mask.data[i] != 0 {
                    worst = worst.max((a - b).abs());
                    sum += (a - b).abs();
                    n += 1;
                } else {
                    assert_eq!(a, b, "an unclipped photosite");
                }
            }
            println!("{cfa:?}: worst {worst}, mean {}", sum / n as f32);
            assert!(worst < 0.12 && sum / (n as f32) < 0.025, "{cfa:?} {worst}");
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
    }
}
