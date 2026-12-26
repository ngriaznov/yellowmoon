//! The camera's own development parameters: tag 0xC000 of the tag block (`docs/39` section 3.2, task
//! RF-10). A converter's DNG carries the tag block but not the CFA directory with the public lens
//! tables, and this block holds a finer copy of them. Read from public CC0 files only.
//!
//! Two shapes of block hold tables, told apart by the length:
//!
//! | Length | Vignetting | CA red, blue | Distortion |
//! |---|---|---|---|
//! | 21952, 21984 | 21178 | 21246, 21302 | 21376 |
//! | the same, `u16` at 21236 is 0x0100 | 21180 | 21244, 21300 | 21380 |
//! | 58648 | 21186 | 39722, 39778 | none |
//!
//! Vignetting is 28 gains (`u16`, 2048 is 1), CA 28 factors minus one per colour (`i16` over 65536),
//! distortion 31 factors (`i32`, 65536 is 1), all little-endian. Sample `i` is at `r = sqrt(i / 24)`, `r`
//! the radius of the public tables. A table of zeros says that the camera states no correction of that
//! kind.
//!
//! The 4096 byte block (X-A3, X-A5, X-A7, X-A10, X-T100, X-T200, XF10) holds another form: at 2248,
//! 19 `u16` (32768 is 1), each the corrected radius over the raw radius at raw radius `(i - 1) / 16`,
//! the camera's framing included. So sample 1 is the centre's magnification `a`, the camera's zoom
//! is `1 / a`, and the distortion is `a / sample - 1`. Its CA tables are not read.
//!
//! Every other length holds no tables that are known.

use super::probe::RafLensTables;

/// Radial samples of vignetting and of each CA colour.
const SHORT: usize = 28;
/// Radial samples of distortion.
const LONG: usize = 31;
/// The sample at `r = 1`; sample `i` is at `r = sqrt(i / 24)`.
const UNIT_SAMPLE: f64 = 24.0;

/// The generation byte of the first blocks whose public tables have knots at `sqrt(k / 8)` (the X-H1's).
const FIRST_SQUARE_KNOT_GENERATION: u8 = 0x5d;
/// The sensor's half-diagonal in 0.01 mm, the unit the files write the knot radii in: GFX and the rest.
const HALF_DIAGONAL_GFX: i32 = 2735;
const HALF_DIAGONAL_APS_C: i32 = 1420;

/// The gain of a sample that corrects nothing.
const UNIT_GAIN: u16 = 2048;
/// The gains read: the light they stand for is within the 5 to 200 % of the public tables' reader.
const GAINS: std::ops::RangeInclusive<u16> = 1024..=40_960;
/// The largest CA factor minus one, over 65536 (0.02, the public tables' limit).
const MAX_CA: u16 = 1310;
/// The factors of distortion read: 38 % either way.
const FACTORS: std::ops::RangeInclusive<i32> = 40_632..=90_440;

/// The length of the block with one radial table.
const RADIAL_BLOCK: usize = 4096;
/// Where its table is, and its samples.
const RADIAL_AT: usize = 2248;
const RADIAL: usize = 19;
/// The sample at `r = 0` and the samples per unit radius.
const CENTRE: usize = 1;
const PER_UNIT: f64 = 16.0;
/// The samples read: 40 % down, 50 % up.
const RATIOS: std::ops::RangeInclusive<u16> = 19_661..=49_152;

/// Where the tables are in a block.
struct Places {
    vignetting: usize,
    red: usize,
    blue: usize,
    distortion: Option<usize>,
}

/// The tables of a block, as stored and checked.
struct Fine {
    vignetting: [u16; SHORT],
    ca: [[i16; SHORT]; 2],
    /// `None` where the block's shape has no place for it, which is not the same as 31 zeros.
    distortion: Option<[i32; LONG]>,
}

/// What [`CameraBlock::lens_tables`] needs from outside the block.
pub(crate) struct Frame {
    /// The model is a GFX: the sensor format, which fixes the unit of the knot radii.
    pub(crate) gfx: bool,
    /// Half the diagonal of the image, used when the block does not state the sensor's whole image.
    pub(crate) half_diagonal: f64,
}

/// A block of tag 0xC000.
#[derive(Clone, Copy)]
pub(crate) struct CameraBlock<'a>(pub(crate) &'a [u8]);

impl CameraBlock<'_> {
    fn array<const N: usize>(self, at: usize) -> Option<[u8; N]> {
        self.0.get(at..)?.first_chunk().copied()
    }

    fn u16(self, at: usize) -> Option<u16> {
        self.array(at).map(u16::from_le_bytes)
    }

    fn numbers<T: Copy + Default, const W: usize, const N: usize>(
        self,
        at: usize,
        of: fn([u8; W]) -> T,
    ) -> Option<[T; N]> {
        let mut out = [T::default(); N];
        for (i, value) in out.iter_mut().enumerate() {
            *value = of(self.array(at + i * W)?);
        }
        Some(out)
    }

    fn places(self) -> Option<Places> {
        let at = |vignetting, red, distortion| Places {
            vignetting,
            red,
            blue: red + 2 * SHORT,
            distortion: Some(distortion),
        };
        match self.0.len() {
            // Byte 2 is the generation of the camera; no real block of this length writes 0.
            21_952 | 21_984 if self.0[2] != 0 => Some(if self.u16(21_236)? == 0x0100 {
                at(21_180, 21_244, 21_380)
            } else {
                at(21_178, 21_246, 21_376)
            }),
            // The record of the CA starts with two bytes of 1.
            58_648 if self.u16(39_718)? == 0x0101 => Some(Places {
                vignetting: 21_186,
                red: 39_722,
                blue: 39_778,
                distortion: None,
            }),
            _ => None,
        }
    }

    /// The tables, or `None` when the block has none or a number in them is not one a lens table has.
    fn fine(self) -> Option<Fine> {
        let places = self.places()?;
        let fine = Fine {
            vignetting: self.numbers(places.vignetting, u16::from_le_bytes)?,
            ca: [
                self.numbers(places.red, i16::from_le_bytes)?,
                self.numbers(places.blue, i16::from_le_bytes)?,
            ],
            distortion: match places.distortion {
                Some(at) => Some(self.numbers(at, i32::from_le_bytes)?),
                None => None,
            },
        };
        let gains = fine.vignetting == [0; SHORT]
            || (fine.vignetting[0] == UNIT_GAIN
                && fine.vignetting.iter().all(|g| GAINS.contains(g)));
        let ca = fine.ca.iter().flatten().all(|v| v.unsigned_abs() <= MAX_CA);
        let distortion = fine.distortion.is_none_or(|d| {
            d == [0; LONG] || (d[0] == 65_536 && d.iter().all(|f| FACTORS.contains(f)))
        });
        (gains && ca && distortion).then_some(fine)
    }

    /// The radial table of the 4096 byte block, checked.
    fn radial(self) -> Option<[u16; RADIAL]> {
        let marked = self.0.len() == RADIAL_BLOCK
            && self.u16(RADIAL_AT - 4)? == 2048
            && self.u16(RADIAL_AT + 2 * RADIAL)? == 0
            && self.u16(RADIAL_AT + 2 * RADIAL + 2)? == 2048;
        if !marked {
            return None;
        }
        let table: [u16; RADIAL] = self.numbers(RADIAL_AT, u16::from_le_bytes)?;
        // The corrected radius must rise with the raw radius, or the picture folds over.
        let mut before = -1.0;
        let sound = table.iter().all(|v| RATIOS.contains(v))
            && table.iter().enumerate().skip(CENTRE).all(|(i, &v)| {
                let corrected = (i - CENTRE) as f64 / PER_UNIT * f64::from(v);
                let rises = corrected > before;
                before = corrected;
                rises
            });
        sound.then_some(table)
    }

    /// The camera's zoom as a rational, from the 4096 byte block.
    pub(crate) fn stated_zoom(self) -> Option<[i32; 2]> {
        self.radial().map(|t| [32_768, i32::from(t[CENTRE])])
    }

    /// The distortion of the 4096 byte block in percent at the raw radii `0, 0.1, .. 1`.
    pub(crate) fn radial_distortion(self) -> Option<[f64; 11]> {
        let table = self.radial()?.map(f64::from);
        let mut percent = [0.0; 11];
        for (k, value) in percent.iter_mut().enumerate() {
            let at = k as f64 / 10.0 * PER_UNIT + CENTRE as f64;
            let below = (at.floor() as usize).min(RADIAL - 2);
            let ratio = table[below] + (table[below + 1] - table[below]) * (at - below as f64);
            *value = (table[CENTRE] / ratio - 1.0) * 100.0;
        }
        Some(percent)
    }

    /// Whether the block has the length and marks of one with sampled tables, sound or not.
    pub(crate) fn has_sampled_shape(self) -> bool {
        self.places().is_some()
    }

    /// Whether the block has sampled tables that pass the checks.
    pub(crate) fn has_sampled_tables(self) -> bool {
        self.fine().is_some()
    }

    /// Whether the block has tables but no place for a distortion table, so that the file's own warp is
    /// the only statement of it.
    pub(crate) fn lacks_distortion(self) -> bool {
        self.fine().is_some_and(|f| f.distortion.is_none())
    }

    /// The half-diagonal of the sensor's whole image, which the section-marked blocks state at bytes 20
    /// and 24.
    fn sensor_half_diagonal(self) -> Option<f64> {
        if self.array::<4>(4)? != *b"WRTS" {
            return None;
        }
        let side = |at| {
            self.array(at)
                .map(u32::from_le_bytes)
                .filter(|v| (1..=20_000).contains(v))
        };
        Some(f64::from(side(20)?).hypot(f64::from(side(24)?)) / 2.0)
    }

    /// The tables in the form of tags 0xF00B, 0xF00F and 0xF010 of a RAF.
    ///
    /// For a body whose public tables have knots at `sqrt(k / 8)` every third sample is a public knot and
    /// the numbers are the public ones exactly. For an older body, with knots at `0, 0.1, .. 1`, the
    /// samples are read at those radii, linear in `r^2`: near the centre the public table has more knots
    /// than the block has samples, so this is close and not exact. `warp_distortion` is the distortion in
    /// percent at those eleven radii, for a block without a distortion table.
    ///
    /// `None` when the block has no tables or does not pass the checks.
    pub(crate) fn lens_tables(
        self,
        frame: &Frame,
        warp_distortion: Option<[f64; 11]>,
    ) -> Option<RafLensTables> {
        let fine = self.fine()?;
        let square = self.0.len() < 58_648
            && (frame.gfx
                || self
                    .0
                    .get(2)
                    .is_some_and(|&g| g >= FIRST_SQUARE_KNOT_GENERATION));
        let half_diagonal = self.sensor_half_diagonal().unwrap_or(frame.half_diagonal);
        Some(if square {
            let unit = if frame.gfx {
                HALF_DIAGONAL_GFX
            } else {
                HALF_DIAGONAL_APS_C
            };
            square_knots(&fine, half_diagonal, unit)
        } else {
            linear_knots(&fine, half_diagonal, warp_distortion)
        })
    }

    /// The camera's black level, where the block states it: the one run of exactly eight equal words
    /// (of 16 or of 32 bits) within [`BLACK_WINDOW`] of `near`, the black the file states. `None` when
    /// there is no such run or more than one.
    pub(crate) fn black(self, near: u32) -> Option<u32> {
        let words16 = self.0.as_chunks::<2>().0;
        let words32 = self.0.as_chunks::<4>().0;
        let mut found = None;
        let runs = words16
            .chunk_by(|a, b| a == b)
            .map(|run| (run.len(), u32::from(u16::from_le_bytes(run[0]))))
            .chain(
                words32
                    .chunk_by(|a, b| a == b)
                    .map(|run| (run.len(), u32::from_le_bytes(run[0]))),
            );
        for (length, value) in runs {
            if length == 8 && value > 0 && value.abs_diff(near) <= BLACK_WINDOW {
                if found.is_some() {
                    return None;
                }
                found = Some(value);
            }
        }
        found
    }
}

/// How far the camera's black may lie from the file's, in codes, either way: twice the largest
/// difference seen between a converter's `BlackLevel` and the RAF's (4).
const BLACK_WINDOW: u32 = 8;

/// The public form of a body whose knots are at `sqrt(k / 8)`, `k` from 1 to 9: sample `3 k`.
fn square_knots(fine: &Fine, half_diagonal: f64, unit: i32) -> RafLensTables {
    const KNOTS: usize = 9;
    let first = [half_diagonal as i32, KNOTS as i32];
    let knot = |k: usize| 3 * (k + 1);
    let radii = (0..KNOTS).map(|k| {
        let radius = f64::from(unit) * ((k + 1) as f64 / 8.0).sqrt();
        [radius.round() as i32, unit]
    });
    let at_knots = |of: &dyn Fn(usize) -> [i32; 2]| -> Vec<[i32; 2]> {
        (0..KNOTS).map(|k| of(knot(k))).collect()
    };
    // The camera's own rounding: the percent is `(factor - 1) * 100 / 0.95`, cut towards zero.
    let distortion = at_knots(&|i| {
        let factor = fine.distortion.map_or(0, |d| d[i]);
        let percent = if factor == 0 {
            0
        } else {
            (i64::from(factor) - 65_536) * 10_000 / 95
        };
        [percent as i32, 65_536]
    });
    let vignetting = at_knots(&|i| {
        let gain = match fine.vignetting[i] {
            0 => UNIT_GAIN,
            gain => gain,
        };
        let light = i64::from(UNIT_GAIN) * 2048 * 100 / i64::from(gain);
        [light as i32, 2048]
    });
    let red = at_knots(&|i| [i32::from(fine.ca[0][i]), 65_536]);
    let blue = at_knots(&|i| [i32::from(fine.ca[1][i]), 65_536]);
    let table = |values: Vec<[i32; 2]>| {
        [first]
            .into_iter()
            .chain(radii.clone())
            .chain(values)
            .collect::<Vec<_>>()
    };
    // A table that corrects nothing is left out: the camera states no correction of that kind.
    let flat = |values: &[[i32; 2]], unit: i32| values.iter().all(|v| v[0] == unit);
    let distortion = (!flat(&distortion, 0)).then(|| table(distortion));
    let chromatic_aberration = (!flat(&red, 0) || !flat(&blue, 0)).then(|| {
        let mut ca = table(red);
        ca.extend(blue);
        ca.push(first);
        ca
    });
    let vignetting = (!flat(&vignetting, 100 * 2048)).then(|| table(vignetting));
    RafLensTables {
        distortion,
        chromatic_aberration,
        vignetting,
        zoom: None,
    }
}

/// The value of `samples` at radius `r`, linear in `r^2` between the samples.
fn sample(samples: &[f64], r: f64) -> f64 {
    let at = r * r * UNIT_SAMPLE;
    let below = (at.floor() as usize).min(samples.len() - 2);
    let (from, to) = (samples[below], samples[below + 1]);
    from + (to - from) * (at - below as f64)
}

/// The public form of an older body: knots at `0, 0.1, .. 1` (CA from 0.1).
fn linear_knots(
    fine: &Fine,
    half_diagonal: f64,
    warp_distortion: Option<[f64; 11]>,
) -> RafLensTables {
    let first = [half_diagonal as i32, 11];
    let factors = fine
        .distortion
        .filter(|d| d[0] != 0)
        .map(|d| d.map(f64::from));
    let gains = (fine.vignetting[0] != 0).then(|| fine.vignetting.map(f64::from));
    let ca = fine.ca.map(|c| c.map(f64::from));
    let radius = |k: usize| k as f64 / 10.0;
    let knots = |from: usize| (from..=10).map(move |k| [k as i32, 10]);

    let percent = |k: usize| match &factors {
        Some(f) => (sample(f, radius(k)) / 65_536.0 - 1.0) / 0.0095,
        None => warp_distortion.map_or(0.0, |d| d[k]),
    };
    let light = |k: usize| {
        gains.as_ref().map_or(100.0, |g| {
            100.0 * f64::from(UNIT_GAIN) / sample(g, radius(k))
        })
    };
    // A table that corrects nothing is left out, as above.
    let distortion: Vec<[i32; 2]> = (0..=10)
        .map(|k| [(percent(k) * 1000.0).round() as i32, 1000])
        .collect();
    let vignetting: Vec<[i32; 2]> = (0..=10)
        .map(|k| [(light(k) * 100.0).floor() as i32, 100])
        .collect();
    let colour = |c: &[f64; SHORT]| -> Vec<[i32; 2]> {
        (1..=10)
            .map(|k| {
                [
                    (sample(c, radius(k)) / 65_536.0 * 1e6).round() as i32,
                    1_000_000,
                ]
            })
            .collect()
    };
    let (red, blue) = (colour(&ca[0]), colour(&ca[1]));
    let flat = |values: &[[i32; 2]], unit: i32| values.iter().all(|v| v[0] == unit);
    let table = |from: usize, values: Vec<[i32; 2]>| {
        [first]
            .into_iter()
            .chain(knots(from))
            .chain(values)
            .collect::<Vec<_>>()
    };
    let chromatic_aberration = (!flat(&red, 0) || !flat(&blue, 0)).then(|| {
        let mut both = table(1, red);
        both.extend(blue);
        both
    });
    RafLensTables {
        distortion: (!flat(&distortion, 0)).then(|| table(0, distortion)),
        chromatic_aberration,
        vignetting: (!flat(&vignetting, 100 * 100)).then(|| table(0, vignetting)),
        zoom: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::Rect;
    use crate::raf::FujiLensCorrection;
    use crate::testgen::raf::{CameraBlockSpec, radial_block, radial_samples};

    const SENSOR: (u32, u32) = (6240, 4160);
    const CROP: Rect = Rect {
        x: 0,
        y: 0,
        width: 6240,
        height: 4160,
    };

    fn frame(gfx: bool) -> Frame {
        Frame {
            gfx,
            half_diagonal: f64::from(CROP.width).hypot(f64::from(CROP.height)) / 2.0,
        }
    }

    fn tables(bytes: &[u8]) -> Option<RafLensTables> {
        CameraBlock(bytes).lens_tables(&frame(false), None)
    }

    #[test]
    fn every_third_sample_is_a_public_knot() {
        for shifted in [false, true] {
            let mut spec = CameraBlockSpec::typical(SENSOR);
            spec.shifted = shifted;
            spec.distortion[3] = 66_159;
            spec.distortion[27] = 64_913;
            spec.vignetting[3] = 4096;
            spec.vignetting[27] = 3000;
            spec.red[27] = -40;
            let got = tables(&spec.build()).expect("tables");
            let d = got.distortion.expect("distortion");
            assert_eq!(d.len(), 19);
            // Half of the diagonal over nine knots, then the radii of the APS-C sensor.
            assert_eq!(d[0], [3749, 9]);
            assert_eq!(d[1], [502, 1420]);
            assert_eq!(d[9], [1506, 1420]);
            // (66159 - 65536) * 10000 / 95 = 65578.9 and (64913 - 65536) * 10000 / 95 the same, cut.
            assert_eq!(d[10], [65_578, 65_536]);
            assert_eq!(d[18], [-65_578, 65_536]);
            let v = got.vignetting.expect("vignetting");
            assert_eq!(v[10], [102_400, 2048]);
            assert_eq!(v[18], [139_810, 2048]);
            let ca = got.chromatic_aberration.expect("CA");
            assert_eq!(ca.len(), 29);
            assert_eq!(ca[18], [-40, 65_536]);
            assert_eq!(ca[28], ca[0]);
        }
    }

    #[test]
    fn the_radii_of_a_gfx_and_of_an_older_body_are_their_own() {
        let spec = CameraBlockSpec::typical(SENSOR);
        let gfx = CameraBlock(&spec.build())
            .lens_tables(&frame(true), None)
            .expect("tables");
        assert_eq!(gfx.distortion.expect("distortion")[9], [2901, 2735]);
        let mut old = spec.clone();
        old.generation = 0x5c;
        let got = tables(&old.build()).expect("tables");
        let d = got.distortion.clone().expect("distortion");
        assert_eq!((d.len(), d[1], d[11]), (23, [0, 10], [10, 10]));
        // The sample at r = 1 is the 25th.
        let percent = (f64::from(old.distortion[24]) / 65_536.0 - 1.0) / 0.0095;
        assert_eq!(d[22], [(percent * 1000.0).round() as i32, 1000]);
        assert_eq!(got.chromatic_aberration.as_ref().map(Vec::len), Some(31));
        let read = FujiLensCorrection::read(&got, SENSOR.0, CROP).expect("accepted");
        assert!(read.distortion.is_some() && read.vignetting.is_some());
        assert!(read.chromatic_aberration.is_some());
    }

    #[test]
    fn a_table_of_zeros_states_no_correction_of_its_kind_only() {
        for generation in [0x55, 0x60] {
            let full = CameraBlockSpec {
                generation,
                ..CameraBlockSpec::typical(SENSOR)
            };
            let none = |change: &dyn Fn(&mut CameraBlockSpec)| {
                let mut spec = full.clone();
                change(&mut spec);
                let t = tables(&spec.build()).expect("tables");
                [
                    t.distortion.is_some(),
                    t.chromatic_aberration.is_some(),
                    t.vignetting.is_some(),
                ]
            };
            assert_eq!(none(&|_| {}), [true; 3]);
            assert_eq!(none(&|s| s.distortion = [0; 31]), [false, true, true]);
            assert_eq!(
                none(&|s| (s.red, s.blue) = ([0; 28], [0; 28])),
                [true, false, true]
            );
            assert_eq!(none(&|s| s.vignetting = [0; 28]), [true, true, false]);
        }
    }

    #[test]
    fn a_block_that_does_not_pass_the_checks_has_no_tables() {
        let good = CameraBlockSpec::typical(SENSOR);
        assert!(tables(&good.build()).is_some());
        let bad: [&dyn Fn(&mut CameraBlockSpec); 7] = [
            &|s| s.generation = 0,
            &|s| s.vignetting[0] = 2000,
            &|s| s.vignetting[20] = 100,
            &|s| s.red[5] = 3000,
            &|s| s.blue[27] = i16::MIN,
            &|s| s.distortion[0] = 60_000,
            &|s| s.distortion[30] = 1 << 30,
        ];
        for (i, change) in bad.iter().enumerate() {
            let mut spec = good.clone();
            change(&mut spec);
            assert!(tables(&spec.build()).is_none(), "change {i}");
        }
        // Every other length, among them each cut of a whole block.
        let whole = good.build();
        for length in (0..whole.len()).step_by(97).chain([4096, 24_176, 58_648]) {
            let mut bytes = whole.clone();
            bytes.resize(length, 0);
            assert!(tables(&bytes).is_none(), "length {length}");
        }
    }

    #[test]
    fn the_radial_block_states_the_zoom_and_the_distortion() {
        for (percent, centre) in [(-9.61, 1.0), (4.9, 1.0 / 0.953), (1.02, 1.0103), (0.0, 1.0)] {
            let bytes = radial_block(radial_samples(percent, centre));
            let block = CameraBlock(&bytes);
            assert!(!block.has_sampled_shape() && !block.has_sampled_tables());
            let [n, d] = block.stated_zoom().expect("a zoom");
            assert!((f64::from(n) / f64::from(d) - 1.0 / centre).abs() < 1e-4);
            let got = block.radial_distortion().expect("distortion");
            assert_eq!(got[0], 0.0);
            for (k, value) in got.iter().enumerate() {
                let r = k as f64 / 10.0;
                // The samples are steps of 1/16: linear between them.
                assert!((value - percent * r * r).abs() < 0.03, "r {r}: {value}");
            }
        }
    }

    #[test]
    fn a_damaged_or_cut_radial_block_states_nothing() {
        let good = radial_block(radial_samples(-9.61, 1.0));
        let states = |bytes: &[u8]| {
            let block = CameraBlock(bytes);
            block.stated_zoom().is_some() || block.radial_distortion().is_some()
        };
        assert!(states(&good));
        // Each mark, a sample out of range, and a table that folds the picture over.
        for (at, value) in [
            (2244, 0_u16),
            (2286, 1),
            (2288, 0),
            (2248, 100),
            (2250, 65_535),
            (2270, 20_000),
        ] {
            let mut bytes = good.clone();
            bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
            assert!(!states(&bytes), "{at}: {value}");
        }
        for length in (0..good.len()).chain([4097, 8192]) {
            let mut bytes = good.clone();
            bytes.resize(length, 0);
            assert!(!states(&bytes), "length {length}");
        }
    }

    #[test]
    fn no_bytes_of_any_kind_panic() {
        for length in [0, 1, 3, 4096, 21_952, 21_984, 58_648] {
            for byte in [0x00, 0x01, 0x80, 0xff] {
                let mut bytes = vec![byte; length];
                if let Some(mark) = bytes.get_mut(39_718..39_720) {
                    mark.fill(1);
                }
                let block = CameraBlock(&bytes);
                let _ = block.lens_tables(&frame(true), Some([f64::NAN; 11]));
                let _ = block.black(u32::MAX);
                let _ = (block.stated_zoom(), block.radial_distortion());
                let _ = block.black(u32::from(byte));
            }
        }
    }

    #[test]
    fn black_is_the_one_run_of_eight_equal_words_near_the_files() {
        let run = |block: &mut [u8], at: usize, value: u16, words: usize| {
            for i in 0..words {
                block[at + 2 * i..at + 2 * i + 2].copy_from_slice(&value.to_le_bytes());
            }
        };
        let black = |changes: &[(usize, u16, usize)], near| {
            let mut bytes = vec![0u8; 21_984];
            for &(at, value, words) in changes {
                run(&mut bytes, at, value, words);
            }
            CameraBlock(&bytes).black(near)
        };
        assert_eq!(black(&[(100, 1020, 8)], 1024), Some(1020));
        assert_eq!(black(&[(100, 1028, 8)], 1024), Some(1028));
        // Longer and shorter runs, a value too far off, and two candidates.
        assert_eq!(black(&[(100, 1020, 10)], 1024), None);
        assert_eq!(black(&[(100, 1020, 7)], 1024), None);
        assert_eq!(black(&[(100, 1015, 8)], 1024), None);
        assert_eq!(black(&[(100, 1020, 8), (300, 1022, 8)], 1024), None);
        assert_eq!(black(&[(100, 1020, 8), (300, 1020, 8)], 1024), None);
        // Words of 32 bits.
        let wide: Vec<(usize, u16, usize)> = (0..8).map(|i| (200 + 4 * i, 1020, 1)).collect();
        assert_eq!(black(&wide, 1024), Some(1020));
        assert_eq!(black(&[], 4), None);
    }
}
