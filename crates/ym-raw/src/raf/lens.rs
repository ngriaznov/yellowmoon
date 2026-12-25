//! The lens-correction tables of a RAF, read into typed radial tables (`docs/39-fuji-raf.md`
//! section 4, task RF-07).
//!
//! The three tags are lists of signed rationals:
//!
//! | Tag | Layout (`c`, then knot radii, then values) | Values |
//! |---|---|---|
//! | 0xF00B distortion | `c`, `x[n]`, `d[n]`; `n` = 11, 9 or 8 | percent |
//! | 0xF00F lateral CA | `c`, `x[m]`, `red[m]`, `blue[m]`, and `c` again when `m` = 9 | fraction |
//! | 0xF010 vignetting | `c`, `x[n]`, `v[n]` | percent of the light at the centre |
//!
//! `m` is 10 where `n` is 11 (the knot at 0 is left out) and `n` otherwise. Radii are those of the
//! **raw** image, `1` at the half-diagonal of the sensor's image. With 11 knots they are
//! `0, 0.1, ..., 1`; with 9 or 8 they are `sqrt(k / 8)` for `k` from 1, and the value at the centre
//! (no distortion, full light) is implied. `c` is the half-diagonal in pixels divided by the number
//! of knots; see [`FujiLensCorrection::read`] for its use.
//!
//! What each value means, at raw radius `r`:
//!
//! * distortion: the raw position of a point is its corrected position times `1 + d(r) / 100`;
//! * CA: red (blue) shows at `1 + red(r)` (`1 + blue(r)`) times the radius at which green shows;
//! * vignetting: the gain that corrects a photosite is `100 / v(r)`.
//!
//! Between the knots the value is linear in `r` (11 knots) or in `r^2` (9 and 8 knots); beyond the
//! last knot and, for CA, inside the first it is held.
//!
//! A table that is missing, has another length, has other knot radii, is not finite, is outside the
//! limits below, folds the image over or corrects nothing gives no correction of its kind. It is
//! never an error for the photo.

use serde::{Deserialize, Serialize};

use super::probe::RafLensTables;
use crate::layout::Rect;

/// The largest distortion accepted, percent (the strongest table surveyed has 16.4 %).
const MAX_DISTORTION_PERCENT: f64 = 40.0;
/// The largest CA factor minus one accepted (the largest surveyed is 0.0021).
const MAX_CA: f64 = 0.02;
/// The range of the vignetting values accepted, percent.
const VIGNETTING_PERCENT: (f64, f64) = (5.0, 200.0);
/// The stated zooms that are believed (the surveyed ones are 0.95 to 1.0).
const STATED_ZOOMS: (f64, f64) = (0.6, 1.6);
/// How far a stored knot radius may be from its nominal value (files round to four digits).
const KNOT_TOLERANCE: f64 = 2e-3;
/// A crop at least this share of the readout's width is the sensor's whole image.
const WHOLE_WIDTH: f64 = 0.9;
/// The steps of the bisection that inverts the distortion.
const BISECTIONS: u32 = 52;

/// A factor given at knot radii, linear between them in the radius or in its square, and held
/// beyond the first and the last knot.
///
/// The radius is `1` at the half-diagonal of the image the table was read for (the RAF's crop), as
/// in `ym_gpu::cpu::lens`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RadialTable {
    radii: Vec<f64>,
    values: Vec<f64>,
    linear_in_square: bool,
}

impl RadialTable {
    /// The knot radii, rising.
    #[must_use]
    pub fn radii(&self) -> &[f64] {
        &self.radii
    }

    /// The factors at the knots.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// True when the value is linear in the square of the radius between the knots.
    #[must_use]
    pub fn linear_in_square(&self) -> bool {
        self.linear_in_square
    }

    /// The factor at radius `r`; a NaN gives the first value.
    #[must_use]
    pub fn eval(&self, r: f64) -> f64 {
        let after = self.radii.partition_point(|&x| x <= r);
        let at = |i: usize| self.values.get(i).copied().unwrap_or(1.0);
        if after == 0 {
            return at(0);
        }
        if after >= self.radii.len() {
            return at(self.radii.len() - 1);
        }
        let (mut x0, mut x1, mut x) = (self.radii[after - 1], self.radii[after], r);
        if self.linear_in_square {
            (x0, x1, x) = (x0 * x0, x1 * x1, x * x);
        }
        at(after - 1) + (at(after) - at(after - 1)) * ((x - x0) / (x1 - x0))
    }
}

/// The corrections a RAF's tables describe. Each part is `None` when its table gives none.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FujiLensCorrection {
    /// `1 + d(r) / 100` at raw radius `r`.
    pub distortion: Option<RadialTable>,
    /// Red and blue against green: `1 + red(r)` and `1 + blue(r)` at raw radius `r`.
    pub chromatic_aberration: Option<[RadialTable; 2]>,
    /// The share of the centre's light at raw radius `r` (the correction divides by it).
    pub vignetting: Option<RadialTable>,
    /// The zoom the camera states for the corrected picture; without it the renderer takes the
    /// largest that stays inside the raw. Only beside a distortion table.
    #[serde(default)]
    pub zoom: Option<f64>,
}

impl FujiLensCorrection {
    /// Reads the tables of a file whose readout is `width` pixels wide and whose image is `crop`.
    /// `None` when no table gives a correction.
    ///
    /// The radii of the tables are those of the sensor's whole image. The crop is that image
    /// when its half-diagonal is the one the file states (`c` times the number of knots), or when
    /// it is nearly as wide as the readout (the 26 MP bodies of the X-Processor 5 state the 40 MP
    /// value). Otherwise it is a crop mode of the sensor, and the radii are scaled from the stated
    /// half-diagonal to the crop's. A stated value the readout cannot hold corrects nothing. Only
    /// 3:2 and 4:3 images are corrected: no file with another shape was seen.
    #[must_use]
    pub fn read(tables: &RafLensTables, width: u32, crop: Rect) -> Option<Self> {
        let (cw, ch) = (crop.width as f64, crop.height as f64);
        let shape = ch / cw;
        let known = [2.0 / 3.0, 3.0 / 4.0]
            .iter()
            .any(|s| (shape / s - 1.0).abs() < 0.02);
        if !known {
            return None;
        }
        let half_diagonal = cw.hypot(ch) / 2.0;
        let distortion = Stored::radial(tables.distortion.as_deref());
        let ca = Stored::chromatic(tables.chromatic_aberration.as_deref());
        let vignetting = Stored::radial(tables.vignetting.as_deref());
        // The full image's half-diagonal as the file states it.
        let (c, knots) = [&distortion, &vignetting, &ca]
            .into_iter()
            .find_map(|s| s.as_ref().map(|s| (s.first, s.knots.len())))?;
        let stated = c * knots as f64;
        let largest = f64::from(width) * 1.0_f64.hypot(shape) / 2.0;
        // How much of the full image's half-diagonal the crop's half-diagonal is.
        let share = if (stated / half_diagonal - 1.0).abs() < 0.005
            || cw >= WHOLE_WIDTH * f64::from(width)
        {
            1.0
        } else if stated > half_diagonal && stated <= 1.01 * largest {
            half_diagonal / stated
        } else {
            return None;
        };
        let mut out = Self {
            distortion: distortion.and_then(|s| s.distortion(share)),
            chromatic_aberration: ca.and_then(|s| s.chromatic_tables(share)),
            vignetting: vignetting.and_then(|s| s.vignetting(share)),
            zoom: None,
        };
        if out.distortion.is_some() {
            out.zoom = tables
                .zoom
                .and_then(|[n, d]| (d > 0).then(|| f64::from(n) / f64::from(d)))
                .filter(|z| (STATED_ZOOMS.0..=STATED_ZOOMS.1).contains(z));
        }
        (out != Self::default()).then_some(out)
    }

    /// The radius of the raw image at which the corrected image's radius `r` is found (the inverse
    /// of `r = raw / factor(raw)`); `r` itself without a distortion table.
    #[must_use]
    pub fn raw_radius(&self, r: f64) -> f64 {
        let Some(table) = &self.distortion else {
            return r;
        };
        // The factor lies within the limits, so the raw radius lies between these two.
        let slack = MAX_DISTORTION_PERCENT / 100.0;
        let (mut low, mut high) = (r * (1.0 - slack), r * (1.0 + slack));
        for _ in 0..BISECTIONS {
            let middle = 0.5 * (low + high);
            if middle / table.eval(middle) < r {
                low = middle;
            } else {
                high = middle;
            }
        }
        0.5 * (low + high)
    }

    /// The distortion factor `F` in the convention of `ym_gpu::cpu::lens::LensGeometry`: the
    /// output pixel at radius `r` is taken from the source at radius `r * F(r)`.
    #[must_use]
    pub fn source_factor(&self, r: f64) -> f64 {
        self.distortion
            .as_ref()
            .map_or(1.0, |t| t.eval(self.raw_radius(r)))
    }

    /// [`source_factor`](Self::source_factor) as a table over the output radius, for a resampler
    /// that reads knots ([`over_output`](Self::over_output) of the distortion).
    #[must_use]
    pub fn source_table(&self) -> Option<RadialTable> {
        self.distortion.as_ref().map(|d| self.over_output(d))
    }

    /// `table`, a function of the raw radius, as a table over the output (corrected) radius: the
    /// knots of the distortion at the radii they have in the corrected image, and one more
    /// between each pair. At the file's knots it is exact; between them it is within 0.12 px of
    /// the f64 evaluation on every distortion table surveyed (102 MP included). Without
    /// distortion the two radii are one, and this is `table`.
    #[must_use]
    pub fn over_output(&self, table: &RadialTable) -> RadialTable {
        let Some(distortion) = &self.distortion else {
            return table.clone();
        };
        let square = distortion.linear_in_square;
        let corrected: Vec<f64> = distortion
            .radii
            .iter()
            .map(|&r| r / distortion.eval(r))
            .collect();
        let mut radii = Vec::with_capacity(2 * corrected.len());
        for (i, &r) in corrected.iter().enumerate() {
            if let Some(&before) = i.checked_sub(1).and_then(|j| corrected.get(j)) {
                radii.push(if square {
                    (0.5 * (before * before + r * r)).sqrt()
                } else {
                    0.5 * (before + r)
                });
            }
            radii.push(r);
        }
        let values = radii
            .iter()
            .map(|&r| table.eval(self.raw_radius(r)))
            .collect();
        RadialTable {
            radii,
            values,
            linear_in_square: square,
        }
    }
}

/// One stored table, checked: the leading number, the knot radii and the value blocks.
struct Stored {
    first: f64,
    knots: Vec<f64>,
    values: Vec<Vec<f64>>,
}

impl Stored {
    /// The numbers of a tag, or `None` when one is not finite.
    fn numbers(tag: Option<&[[i32; 2]]>) -> Option<Vec<f64>> {
        tag?.iter()
            .map(|&[n, d]| (d != 0).then(|| f64::from(n) / f64::from(d)))
            .collect()
    }

    /// `c`, `n` knots and `blocks` blocks of `n` values from the front of `v`.
    fn split(v: &[f64], n: usize, blocks: usize) -> Option<Self> {
        let (&first, rest) = v.split_first()?;
        let (knots, rest) = rest.split_at_checked(n)?;
        let nominal = |i: usize| match n {
            11 | 10 => (i + 11 - n) as f64 / 10.0,
            _ => ((i + 1) as f64 / 8.0).sqrt(),
        };
        let known = knots
            .iter()
            .enumerate()
            .all(|(i, &x)| (x - nominal(i)).abs() <= KNOT_TOLERANCE);
        let values: Vec<Vec<f64>> = rest
            .chunks_exact(n)
            .take(blocks)
            .map(<[f64]>::to_vec)
            .collect();
        (first > 0.0 && known && values.len() == blocks).then(|| Self {
            first,
            knots: knots.to_vec(),
            values,
        })
    }

    /// Distortion or vignetting.
    fn radial(tag: Option<&[[i32; 2]]>) -> Option<Self> {
        let v = Self::numbers(tag)?;
        let n = match v.len() {
            23 => 11,
            19 => 9,
            17 => 8,
            _ => return None,
        };
        Self::split(&v, n, 1)
    }

    fn chromatic(tag: Option<&[[i32; 2]]>) -> Option<Self> {
        let v = Self::numbers(tag)?;
        let n = match v.len() {
            31 => 10,
            29 => 9,
            25 => 8,
            _ => return None,
        };
        Self::split(&v, n, 2)
    }

    /// The table of `factors` at the knots, with the radii as shares of the crop's half-diagonal.
    /// `centre` is the factor at radius 0 when the file has no knot there.
    fn table(&self, factors: Vec<f64>, centre: Option<f64>, share: f64) -> RadialTable {
        // Nine and eight knots are even steps of the squared radius.
        let linear_in_square = self.knots.first().is_some_and(|&x| x > 0.2);
        let mut radii: Vec<f64> = self.knots.iter().map(|x| x / share).collect();
        let mut values = factors;
        if let Some(centre) = centre.filter(|_| radii.first().is_some_and(|&x| x > 0.0)) {
            radii.insert(0, 0.0);
            values.insert(0, centre);
        }
        RadialTable {
            radii,
            values,
            linear_in_square,
        }
    }

    fn distortion(self, share: f64) -> Option<RadialTable> {
        let d = self.values.first()?;
        if d.iter().any(|x| x.abs() > MAX_DISTORTION_PERCENT) || d.iter().all(|&x| x == 0.0) {
            return None;
        }
        let factors = d.iter().map(|x| 1.0 + x / 100.0).collect();
        let table = self.table(factors, Some(1.0), share);
        unfolded(&table).then_some(table)
    }

    fn vignetting(self, share: f64) -> Option<RadialTable> {
        let v = self.values.first()?;
        let (low, high) = VIGNETTING_PERCENT;
        if v.iter().any(|x| !(low..=high).contains(x)) || v.iter().all(|&x| x == 100.0) {
            return None;
        }
        let shares = v.iter().map(|x| x / 100.0).collect();
        Some(self.table(shares, Some(1.0), share))
    }

    fn chromatic_tables(self, share: f64) -> Option<[RadialTable; 2]> {
        let [red, blue] = self.values.as_slice() else {
            return None;
        };
        let all = || red.iter().chain(blue);
        if all().any(|x| x.abs() > MAX_CA) || all().all(|&x| x == 0.0) {
            return None;
        }
        let factors = |v: &[f64]| v.iter().map(|x| 1.0 + x).collect();
        Some([
            self.table(factors(red), None, share),
            self.table(factors(blue), None, share),
        ])
    }
}

/// Whether `raw / factor(raw)`, the corrected radius, rises with the raw radius out to beyond the
/// corner: a table that folds the image over is damaged.
fn unfolded(table: &RadialTable) -> bool {
    let end = table.radii.last().copied().unwrap_or(1.0).max(1.0) * 1.5;
    let steps = 600;
    let mut before = 0.0;
    (1..=steps).all(|i| {
        let r = end * f64::from(i) / f64::from(steps);
        let corrected = r / table.eval(r);
        let rises = corrected > before;
        before = corrected;
        rises
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: u32 = 6384;
    const CROP: Rect = Rect {
        x: 6,
        y: 13,
        width: 6240,
        height: 4160,
    };

    fn rationals(v: &[f64]) -> Vec<[i32; 2]> {
        v.iter()
            .map(|&x| [(x * 32768.0).round() as i32, 32768])
            .collect()
    }

    fn knots(n: usize) -> Vec<f64> {
        match n {
            11 => (0..11).map(|i| f64::from(i) / 10.0).collect(),
            10 => (1..=10).map(|i| f64::from(i) / 10.0).collect(),
            _ => (1..=n as u32)
                .map(|k| (f64::from(k) / 8.0).sqrt())
                .collect(),
        }
    }

    /// The three tags of a layout with `n` distortion knots.
    fn tables(
        n: usize,
        c: f64,
        d: impl Fn(f64) -> f64,
        ca: (f64, f64),
        v: impl Fn(f64) -> f64,
    ) -> RafLensTables {
        let block = |x: &[f64], f: &dyn Fn(f64) -> f64| {
            let mut out = vec![c];
            out.extend_from_slice(x);
            out.extend(x.iter().map(|&r| f(r)));
            out
        };
        let x = knots(n);
        let m = if n == 11 { 10 } else { n };
        let mut chroma = block(&knots(m), &|_| ca.0);
        chroma.extend(std::iter::repeat_n(ca.1, m));
        if n == 9 {
            chroma.push(c);
        }
        RafLensTables {
            distortion: Some(rationals(&block(&x, &d))),
            chromatic_aberration: Some(rationals(&chroma)),
            vignetting: Some(rationals(&block(&x, &v))),
            zoom: None,
        }
    }

    fn barrel(n: usize) -> RafLensTables {
        tables(
            n,
            416.6,
            |r| -8.0 * r * r,
            (-0.001, 0.0015),
            |r| 100.0 - 30.0 * r * r,
        )
    }

    fn close(a: f64, b: f64, bound: f64) {
        assert!((a - b).abs() <= bound, "{a} != {b}");
    }

    #[test]
    fn all_three_layouts_read_and_evaluate() {
        for (n, square) in [(11, false), (9, true), (8, true)] {
            let lens = FujiLensCorrection::read(&barrel(n), WIDTH, CROP).expect("a correction");
            let d = lens.distortion.as_ref().expect("distortion");
            let [red, blue] = lens.chromatic_aberration.as_ref().expect("CA");
            let v = lens.vignetting.as_ref().expect("vignetting");
            assert_eq!(d.linear_in_square(), square);
            assert_eq!(d.radii().len(), if n == 11 { 11 } else { n + 1 });
            for (&r, &f) in d.radii().iter().zip(d.values()) {
                close(f, 1.0 - 0.08 * r * r, 1e-4);
                close(v.eval(r), 1.0 - 0.30 * r * r, 1e-4);
            }
            // A quadratic is linear in the squared radius, so those layouts give it everywhere.
            if square {
                for i in 0..=100 {
                    let r = f64::from(i) / 100.0;
                    close(d.eval(r), 1.0 - 0.08 * r * r, 1e-4);
                    close(v.eval(r), 1.0 - 0.30 * r * r, 1e-4);
                }
            } else {
                close(d.eval(0.05), 1.0 - 0.0008 / 2.0, 1e-4);
            }
            close(red.eval(0.0), 0.999, 1e-4);
            close(blue.eval(2.0), 1.0015, 1e-4);
        }
    }

    #[test]
    fn the_source_factor_inverts_the_raw_radius_in_f64() {
        let lens = FujiLensCorrection::read(&barrel(9), WIDTH, CROP).expect("a correction");
        let d = lens.distortion.as_ref().expect("distortion");
        let mut before = 0.0;
        for i in 0..=1200 {
            let out = f64::from(i) / 1000.0;
            let raw = lens.raw_radius(out);
            close(raw / d.eval(raw), out, 1e-12);
            close(out * lens.source_factor(out), raw, 1e-12);
            // Monotonic: a larger output radius is a larger source radius.
            assert!(i == 0 || raw > before, "folds at {out}");
            before = raw;
        }
        // Inside the first knot the closed form is r_s = r (1 - 0.08 r_s^2).
        let r = 0.3_f64;
        let exact = ((1.0 + 4.0 * 0.08 * r * r).sqrt() - 1.0) / (2.0 * 0.08 * r);
        close(lens.raw_radius(r), exact, 1e-4);
    }

    #[test]
    fn the_output_table_follows_the_f64_evaluation() {
        for n in [11, 9, 8] {
            let lens = FujiLensCorrection::read(&barrel(n), WIDTH, CROP).expect("a correction");
            let table = lens.source_table().expect("distortion");
            assert!(
                table.radii().len() <= 32,
                "more knots than the device holds"
            );
            assert!(table.radii().is_sorted_by(|a, b| a < b));
            for i in 0..=1000 {
                let r = f64::from(i) / 1000.0;
                close(table.eval(r), lens.source_factor(r), 2e-4);
            }
        }
    }

    #[test]
    fn tables_that_correct_nothing_are_none() {
        for n in [11, 9, 8] {
            let zero = tables(n, 416.6, |_| 0.0, (0.0, 0.0), |_| 100.0);
            assert_eq!(FujiLensCorrection::read(&zero, WIDTH, CROP), None);
        }
        let only_light = tables(9, 416.6, |_| 0.0, (0.0, 0.0), |r| 100.0 - 10.0 * r);
        let lens = FujiLensCorrection::read(&only_light, WIDTH, CROP).expect("vignetting");
        assert!(lens.distortion.is_none() && lens.chromatic_aberration.is_none());
        assert_eq!(lens.source_factor(0.8), 1.0);
        assert_eq!(lens.raw_radius(0.8), 0.8);
    }

    #[test]
    fn a_damaged_table_drops_its_own_kind_only() {
        let good = barrel(9);
        let read = |t: &RafLensTables| FujiLensCorrection::read(t, WIDTH, CROP).expect("some");
        let damage = |edit: &dyn Fn(&mut Vec<[i32; 2]>)| {
            let mut t = good.clone();
            edit(t.distortion.as_mut().expect("tag"));
            let lens = read(&t);
            assert!(lens.vignetting.is_some() && lens.chromatic_aberration.is_some());
            lens.distortion
        };
        // Not finite, cut short, one value too many, a wrong knot, a wild value, a fold.
        assert_eq!(damage(&|t| t[12] = [1, 0]), None);
        assert_eq!(damage(&|t| t.truncate(18)), None);
        assert_eq!(damage(&|t| t.push([0, 1])), None);
        assert_eq!(damage(&|t| t[3] = [1, 3]), None);
        assert_eq!(damage(&|t| t[12] = [-90, 1]), None);
        assert_eq!(damage(&|t| t[17] = [39, 1]), None);
        assert_eq!(damage(&|t| t[0] = [0, 1]), None);
        let mut t = good.clone();
        t.vignetting.as_mut().expect("tag")[12] = [1, 1];
        t.chromatic_aberration.as_mut().expect("tag")[11] = [1, 1];
        let lens = read(&t);
        assert!(lens.distortion.is_some());
        assert!(lens.vignetting.is_none() && lens.chromatic_aberration.is_none());
        assert_eq!(
            FujiLensCorrection::read(&RafLensTables::default(), WIDTH, CROP),
            None
        );
    }

    #[test]
    fn arbitrary_tags_never_panic() {
        for len in 0..70usize {
            for seed in [0i32, 1, -1, i32::MAX, i32::MIN, 3] {
                let tag: Vec<[i32; 2]> = (0..len)
                    .map(|i| [seed.wrapping_mul(i as i32), seed.wrapping_add(i as i32 % 3)])
                    .collect();
                let t = RafLensTables {
                    distortion: Some(tag.clone()),
                    chromatic_aberration: Some(tag.clone()),
                    vignetting: Some(tag),
                    zoom: None,
                };
                let _ = FujiLensCorrection::read(&t, WIDTH, CROP);
                let _ = FujiLensCorrection::read(&t, u32::MAX, CROP);
            }
        }
    }

    #[test]
    fn a_crop_mode_scales_the_radii_to_the_crop() {
        // A 40 MP readout in its 1.25x mode: 9 * 515.9 is the half-diagonal of 7728 x 5152.
        let crop = Rect {
            width: 6000,
            height: 4000,
            ..CROP
        };
        let t = tables(9, 515.9, |r| -8.0 * r * r, (0.001, 0.001), |_| 90.0);
        let lens = FujiLensCorrection::read(&t, 7872, crop).expect("a correction");
        let share = 6000_f64.hypot(4000.0) / 2.0 / (9.0 * 515.9);
        let d = lens.distortion.as_ref().expect("distortion");
        close(d.radii()[8], 1.0 / share, 1e-4);
        close(d.eval(1.0), 1.0 - 0.08 * share * share, 1e-4);
        // The same numbers in a readout that cannot hold that image correct nothing.
        let small = Rect {
            width: 4992,
            height: 3328,
            ..CROP
        };
        assert_eq!(FujiLensCorrection::read(&t, 6336, small), None);
        // The GFX 50S stores an image narrower than nine tenths of its readout, and states it.
        let gfx = Rect {
            width: 8256,
            height: 6192,
            ..CROP
        };
        let t = tables(8, 645.0, |r| -3.0 * r * r, (0.001, 0.001), |_| 90.0);
        let lens = FujiLensCorrection::read(&t, 9216, gfx).expect("a correction");
        assert_eq!(
            lens.distortion.expect("distortion").radii().last(),
            Some(&1.0)
        );
        // Another shape of image corrects nothing.
        let wide = Rect {
            height: 3510,
            ..CROP
        };
        assert_eq!(FujiLensCorrection::read(&barrel(9), WIDTH, wide), None);
    }
}
