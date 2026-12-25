//! The lens tables of real RAFs against the pixels of the same files (`docs/39-fuji-raf.md`
//! section 4, RF-07), when the files are there (`YM_RAF_DIR`, or `testdata/raf/`; without any, the
//! tests say so and pass).
//!
//! * Distortion: patches of the camera's own JPEG, which the camera has corrected, are found in the
//!   green of the raw mosaic. The raw positions are fitted by a zoom and a centre, with the table
//!   and without it.
//! * Lateral CA: the radial shift of red (blue) against green in the raw. Where a table is large,
//!   the share of it that the raw shows must lie in [`CA_BAND`]: a table read with the wrong
//!   sign, unit, colour or size leaves the band. Over all files, sampling red (blue) where the
//!   table says must also shrink the shifts.
//!
//! The estimators are small and coarse (block matching on a plain interpolation of the mosaic), so
//! the bounds are loose; the figures are printed (`--nocapture`).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use ym_raw::decode::decode;
use ym_raw::raf::{FujiLensCorrection, RafInfo};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

fn files() -> Vec<PathBuf> {
    let dir = std::env::var_os("YM_RAF_DIR").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/raf"),
        PathBuf::from,
    );
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| {
            path.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("raf"))
        })
        .collect();
    files.sort();
    files
}

struct Image {
    width: usize,
    height: usize,
    data: Vec<f32>,
}

impl Image {
    fn at(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }

    /// Bilinear, at continuous position (pixel `i` has its centre at `i + 0.5`), edges held.
    fn sample(&self, x: f64, y: f64) -> f32 {
        let fx = (x - 0.5).clamp(0.0, (self.width - 1) as f64);
        let fy = (y - 0.5).clamp(0.0, (self.height - 1) as f64);
        let (ix, iy) = (
            (fx as usize).min(self.width - 2),
            (fy as usize).min(self.height - 2),
        );
        let (tx, ty) = ((fx - ix as f64) as f32, (fy - iy as f64) as f32);
        let top = self.at(ix, iy) * (1.0 - tx) + self.at(ix + 1, iy) * tx;
        let bottom = self.at(ix, iy + 1) * (1.0 - tx) + self.at(ix + 1, iy + 1) * tx;
        top * (1.0 - ty) + bottom * ty
    }
}

/// One colour of the crop, the others filled from a 5 by 5 weighted mean; square root of the
/// levels, so that noise is about even.
fn plane(info: &RafInfo, data: &[u16], colour: u8) -> Image {
    let crop = info.crop;
    let (w, h) = (crop.width as usize, crop.height as usize);
    let black = info.black.iter().sum::<u32>() as f32 / info.black.len() as f32;
    // The mosaic repeats every six photosites (Bayer's two divide six).
    let own: [[bool; 6]; 6] = std::array::from_fn(|y| {
        std::array::from_fn(|x| {
            info.mosaic
                .color_at(x + crop.x as usize, y + crop.y as usize) as u8
                == colour
        })
    });
    let value = |x: usize, y: usize| {
        let (rx, ry) = (x + crop.x as usize, y + crop.y as usize);
        own[y % 6][x % 6].then(|| {
            (f32::from(data[ry * info.width as usize + rx]) - black)
                .max(0.0)
                .sqrt()
        })
    };
    let mut out = vec![0.0; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, to) in row.iter_mut().enumerate() {
            let (mut sum, mut weight) = (0.0, 0.0);
            for yy in y.saturating_sub(2)..(y + 3).min(h) {
                for xx in x.saturating_sub(2)..(x + 3).min(w) {
                    if let Some(v) = value(xx, yy) {
                        let near = (3 - xx.abs_diff(x)) * (3 - yy.abs_diff(y));
                        let k = (near * near) as f32;
                        sum += k * v;
                        weight += k;
                    }
                }
            }
            *to = if weight > 0.0 { sum / weight } else { 0.0 };
        }
    });
    Image {
        width: w,
        height: h,
        data: out,
    }
}

/// Subtracts the local mean (a box of `2 r + 1`), through a table of running sums.
fn high_pass(values: &[f32], width: usize, r: usize) -> Vec<f32> {
    let height = values.len() / width;
    let row = width + 1;
    let mut sums = vec![0.0f64; row * (height + 1)];
    for y in 0..height {
        let mut running = 0.0;
        for x in 0..width {
            running += f64::from(values[y * width + x]);
            sums[(y + 1) * row + x + 1] = sums[y * row + x + 1] + running;
        }
    }
    (0..values.len())
        .map(|i| {
            let (x, y) = (i % width, i / width);
            let (x0, x1) = (x.saturating_sub(r), (x + r + 1).min(width));
            let (y0, y1) = (y.saturating_sub(r), (y + r + 1).min(height));
            let sum = sums[y1 * row + x1] - sums[y0 * row + x1] - sums[y1 * row + x0]
                + sums[y0 * row + x0];
            values[i] - (sum / ((x1 - x0) * (y1 - y0)) as f64) as f32
        })
        .collect()
}

fn correlation(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len() as f32;
    let (ma, mb) = (a.iter().sum::<f32>() / n, b.iter().sum::<f32>() / n);
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        ab += (x - ma) * (y - mb);
        aa += (x - ma) * (x - ma);
        bb += (y - mb) * (y - mb);
    }
    ab / (aa * bb).sqrt().max(1e-12)
}

/// The offset of a parabola's peak through three samples.
fn peak(a: f32, b: f32, c: f32) -> f64 {
    let d = a - 2.0 * b + c;
    if d < 0.0 {
        f64::from(0.5 * (a - c) / d)
    } else {
        0.0
    }
}

fn contrast(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

/// The radial shift of `other` against `green` in pixels, positive outwards, of each patch from
/// 0.45 to 0.95 of the half-diagonal that can be judged, as `(radius, shift)`; `factor(r)` moves
/// the sampling of `other` outwards.
fn ca_shifts(green: &Image, other: &Image, factor: impl Fn(f64) -> f64 + Sync) -> Vec<(f64, f64)> {
    const P: usize = 48;
    const REACH: i32 = 12;
    const STEP: f64 = 0.5;
    let (cx, cy) = (green.width as f64 / 2.0, green.height as f64 / 2.0);
    let half = cx.hypot(cy);
    let patches: Vec<(usize, usize)> = (16..green.height - P - 16)
        .step_by(P * 5)
        .flat_map(|gy| {
            (16..green.width - P - 16)
                .step_by(P * 5)
                .map(move |gx| (gx, gy))
        })
        .collect();
    patches
        .par_iter()
        .filter_map(|&(gx, gy)| {
            let (px, py) = (
                gx as f64 + P as f64 / 2.0 - cx,
                gy as f64 + P as f64 / 2.0 - cy,
            );
            let rr = px.hypot(py);
            if !(0.45..0.95).contains(&(rr / half)) {
                return None;
            }
            let (ux, uy) = (px / rr, py / rr);
            let patch = |image: &Image, shift: f64, scale: bool| {
                let values: Vec<f32> = (0..P * P)
                    .map(|i| {
                        let dx = (gx + i % P) as f64 + 0.5 - cx;
                        let dy = (gy + i / P) as f64 + 0.5 - cy;
                        let k = if scale {
                            factor(dx.hypot(dy) / half)
                        } else {
                            1.0
                        };
                        image.sample(cx + dx * k + shift * ux, cy + dy * k + shift * uy)
                    })
                    .collect();
                high_pass(&values, P, 4)
            };
            let reference = patch(green, 0.0, false);
            // Only patches with an edge across the radius say anything about a radial shift.
            let radial: f32 = (P + 1..P * P - P - 1)
                .map(|i| {
                    let gx = reference[i + 1] - reference[i - 1];
                    let gy = reference[i + P] - reference[i - P];
                    let d = gx * ux as f32 + gy * uy as f32;
                    d * d
                })
                .sum();
            if contrast(&reference) < 0.3 || radial < 100.0 {
                return None;
            }
            let score = |k: i32| correlation(&reference, &patch(other, f64::from(k) * STEP, true));
            // Whole pixels first, then the two half steps beside the best.
            let (coarse, _) = (-REACH..=REACH)
                .step_by(2)
                .map(|k| (k, score(k)))
                .max_by(|a, b| a.1.total_cmp(&b.1))?;
            let around: Vec<f32> = (coarse - 2..=coarse + 2).map(score).collect();
            let (best, &value) = around[1..4]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))?;
            (value > 0.6 && coarse.abs() < REACH).then(|| {
                let sub = peak(around[best], value, around[best + 2]);
                (
                    rr / half,
                    (f64::from(coarse + best as i32 - 1) + sub) * STEP,
                )
            })
        })
        .collect()
}

/// The median size of the shifts.
fn median_size(shifts: &[(f64, f64)]) -> f64 {
    median(shifts.iter().map(|(_, s)| s.abs()).collect())
}

/// The share of a CA table that the raw shows where the table is 2 px or more at 0.7 of the
/// radius: 1 is the table as read, -1 its opposite. Correct readings of the pinned files give
/// 0.28 to 0.95 (`docs/39` section 4.2). A wrong sign gives the negative of that, percent taken
/// for a fraction a hundred times less or more, red swapped for blue a negative share on the
/// X-T3, a table half the size up to 1.9, one twice the size down to 0.14. A radius scale that is
/// wrong by two stays inside: this cannot tell it.
const CA_BAND: (f64, f64) = (0.2, 1.4);

/// The share of the table `factor` that the unmoved `shifts` show: the median, over patches
/// where the table says 1 px or more, of measured over predicted shift. Sampling at that share of
/// the table leaves no signed shift in the median patch. `half` is the half-diagonal in pixels.
/// `None` with fewer than 20 such patches.
fn ca_share(shifts: &[(f64, f64)], factor: impl Fn(f64) -> f64, half: f64) -> Option<f64> {
    let shares: Vec<f64> = shifts
        .iter()
        .filter_map(|&(r, shift)| {
            let predicted = (factor(r) - 1.0) * r * half;
            (predicted.abs() >= 1.0).then(|| shift / predicted)
        })
        .collect();
    (shares.len() >= 20).then(|| median(shares))
}

/// The camera's JPEG as its green channel.
fn jpeg_green(path: &std::path::Path, info: &RafInfo) -> Image {
    let bytes = std::fs::read(path).expect("read");
    let start = info.jpeg.offset as usize;
    let jpeg = &bytes[start..start + info.jpeg.length as usize];
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(jpeg), options);
    let rgb = decoder.decode().expect("the camera's JPEG");
    let (width, height) = decoder.dimensions().expect("dimensions");
    Image {
        width,
        height,
        data: rgb
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| f32::from(p[1]))
            .collect(),
    }
}

/// `b = s a + c` for point pairs, trimmed twice; returns the median length of what is left over.
fn zoom_fit(pairs: &[([f64; 2], [f64; 2])]) -> (f64, [f64; 2], f64) {
    let mut keep: Vec<usize> = (0..pairs.len()).collect();
    let (mut s, mut c, mut left) = (1.0, [0.0; 2], f64::NAN);
    for _ in 0..4 {
        let n = keep.len() as f64;
        let mean = |f: &dyn Fn(usize) -> f64| keep.iter().map(|&i| f(i)).sum::<f64>() / n;
        let ma = [mean(&|i| pairs[i].0[0]), mean(&|i| pairs[i].0[1])];
        let mb = [mean(&|i| pairs[i].1[0]), mean(&|i| pairs[i].1[1])];
        let (mut ab, mut aa) = (0.0, 0.0);
        for &i in &keep {
            for k in 0..2 {
                ab += (pairs[i].0[k] - ma[k]) * (pairs[i].1[k] - mb[k]);
                aa += (pairs[i].0[k] - ma[k]).powi(2);
            }
        }
        s = ab / aa;
        c = [mb[0] - s * ma[0], mb[1] - s * ma[1]];
        let error: Vec<f64> = pairs
            .iter()
            .map(|(a, b)| (s * a[0] + c[0] - b[0]).hypot(s * a[1] + c[1] - b[1]))
            .collect();
        left = median(error.clone());
        keep = (0..pairs.len())
            .filter(|&i| error[i] <= (3.0 * left).max(1.0))
            .collect();
    }
    (s, c, left)
}

const P: usize = 48;
const REACH: usize = 7;

/// The JPEG against the green of the raw, through the distortion table.
struct Matcher<'a> {
    green: &'a Image,
    jpeg: &'a Image,
    lens: &'a FujiLensCorrection,
}

impl Matcher<'_> {
    /// JPEG pixel `(x, y)` as an offset from the centre in raw pixels, with the table or without.
    fn ideal(&self, x: f64, y: f64, table: bool) -> [f64; 2] {
        let (w, h) = (self.green.width as f64, self.green.height as f64);
        let pitch = w / self.jpeg.width as f64;
        let dx = (x - self.jpeg.width as f64 / 2.0) * pitch;
        let dy = (y - self.jpeg.height as f64 / 2.0) * pitch;
        let f = if table {
            self.lens.source_factor(dx.hypot(dy) / (w.hypot(h) / 2.0))
        } else {
            1.0
        };
        [dx * f, dy * f]
    }

    /// Where the JPEG patch at `(x0, y0)` lies in the raw, near the place that `zoom` and
    /// `centre` predict: its correlation, and the point pair for [`zoom_fit`].
    #[allow(clippy::type_complexity)]
    fn find(
        &self,
        x0: usize,
        y0: usize,
        zoom: f64,
        centre: [f64; 2],
    ) -> Option<(f32, ([f64; 2], [f64; 2]))> {
        let values: Vec<f32> = (0..P * P)
            .map(|k| self.jpeg.at(x0 + k % P, y0 + k / P))
            .collect();
        let reference = high_pass(&values, P, 6);
        if contrast(&reference) < 20.0 {
            return None;
        }
        let (w, h) = (self.green.width as f64, self.green.height as f64);
        // Four taps across a JPEG pixel.
        let q = w / self.jpeg.width as f64 / 4.0;
        // The raw, resampled onto the JPEG's pixels around the predicted place.
        let side = P + 2 * REACH;
        let warped: Vec<f32> = (0..side * side)
            .map(|k| {
                let x = (x0 + k % side) as f64 - REACH as f64 + 0.5;
                let y = (y0 + k / side) as f64 - REACH as f64 + 0.5;
                let p = self.ideal(x, y, true);
                let rx = w / 2.0 + zoom * p[0] + centre[0];
                let ry = h / 2.0 + zoom * p[1] + centre[1];
                [(-q, -q), (q, -q), (-q, q), (q, q)]
                    .iter()
                    .map(|(a, b)| self.green.sample(rx + a, ry + b))
                    .sum::<f32>()
                    / 4.0
            })
            .collect();
        let warped = high_pass(&warped, side, 6);
        let search = 2 * REACH + 1;
        let score: Vec<f32> = (0..search * search)
            .map(|k| {
                let (u, v) = (k % search, k / search);
                let cut: Vec<f32> = (0..P * P)
                    .map(|m| warped[(v + m / P) * side + u + m % P])
                    .collect();
                correlation(&reference, &cut)
            })
            .collect();
        let (best, &value) = score.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
        let (u, v) = (best % search, best / search);
        if u == 0 || v == 0 || u + 1 == search || v + 1 == search {
            return None;
        }
        let du = u as f64 - REACH as f64 + peak(score[best - 1], value, score[best + 1]);
        let dv = v as f64 - REACH as f64 + peak(score[best - search], value, score[best + search]);
        let (x, y) = (x0 as f64 + P as f64 / 2.0, y0 as f64 + P as f64 / 2.0);
        let p = self.ideal(x + du, y + dv, true);
        let found = [zoom * p[0] + centre[0], zoom * p[1] + centre[1]];
        Some((value, (self.ideal(x, y, true), found)))
    }

    /// The corner of patch `(i, j)` of a `columns` by `rows` grid over the JPEG.
    fn corner(&self, i: usize, j: usize, columns: usize, rows: usize) -> (usize, usize) {
        let step = |size: usize, n: usize| (size - P - 2 * REACH - 2) / (n - 1);
        (
            REACH + 1 + i * step(self.jpeg.width, columns),
            REACH + 1 + j * step(self.jpeg.height, rows),
        )
    }

    /// The camera's zoom, roughly: the one at which a few patches correlate best.
    fn coarse_zoom(&self) -> f64 {
        let score = |zoom: f64| -> f32 {
            (0..15)
                .filter_map(|k| {
                    let (x0, y0) = self.corner(k % 5, k / 5, 5, 3);
                    self.find(x0, y0, zoom, [0.0; 2])
                })
                .map(|(value, _)| (value - 0.3).max(0.0))
                .sum()
        };
        let scores: Vec<(f64, f32)> = (0..=24)
            .into_par_iter()
            .map(|i| 0.94 + 0.005 * f64::from(i))
            .map(|zoom| (zoom, score(zoom)))
            .collect();
        scores
            .into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(1.0, |best| best.0)
    }

    /// Median distance, in raw pixels, between where JPEG patches are found and the best
    /// zoom-and-centre model with the table's distortion, the same without it, and the number of
    /// patches.
    fn residual(&self) -> (f64, f64, usize) {
        let (mut zoom, mut centre) = (self.coarse_zoom(), [0.0; 2]);
        let mut pairs = Vec::new();
        let mut points = Vec::new();
        for _ in 0..2 {
            pairs.clear();
            points.clear();
            let found: Vec<_> = (0..13 * 9)
                .into_par_iter()
                .filter_map(|k| {
                    let (x0, y0) = self.corner(k % 13, k / 13, 13, 9);
                    let (value, pair) = self.find(x0, y0, zoom, centre)?;
                    let at = (x0 as f64 + P as f64 / 2.0, y0 as f64 + P as f64 / 2.0);
                    (value >= 0.55).then_some((pair, at))
                })
                .collect();
            for (pair, at) in found {
                pairs.push(pair);
                points.push(at);
            }
            if pairs.len() >= 10 {
                let (s, c, _) = zoom_fit(&pairs);
                (zoom, centre) = (s, c);
            }
        }
        let (_, _, with) = zoom_fit(&pairs);
        let plain: Vec<_> = pairs
            .iter()
            .zip(&points)
            .map(|(&(_, found), &(x, y))| (self.ideal(x, y, false), found))
            .collect();
        let (_, _, without) = zoom_fit(&plain);
        (with, without, pairs.len())
    }
}

/// What one file says: its lines, its failures and its CA sums.
#[derive(Default)]
struct Report {
    text: String,
    failures: Vec<String>,
    before: f64,
    after: f64,
}

fn check(path: &Path) -> Report {
    let mut report = Report::default();
    let name = path
        .file_name()
        .expect("name")
        .to_string_lossy()
        .into_owned();
    let image = decode(path).unwrap_or_else(|e| panic!("{name}: {e}"));
    let info = image.meta.raf.as_deref().expect("a RAF");
    let Some(lens) = info.lens_correction() else {
        let _ = writeln!(report.text, "{name}: no correction");
        return report;
    };
    let data = &image.data.as_u16().expect("u16").data;
    let green = plane(info, data, 1);
    let half = (f64::from(info.crop.width)).hypot(f64::from(info.crop.height)) / 2.0;

    if lens.distortion.is_some() {
        let jpeg = jpeg_green(path, info);
        let matcher = Matcher {
            green: &green,
            jpeg: &jpeg,
            lens: &lens,
        };
        let (with, without, n) = matcher.residual();
        let amplitude = (0..=20)
            .map(|i| (lens.source_factor(f64::from(i) / 20.0) - 1.0).abs())
            .fold(0.0, f64::max);
        let _ = writeln!(
            report.text,
            "{name}: distortion {:.1} % at most, {n} patches, median left {with:.2} px with, {without:.2} px without",
            100.0 * amplitude
        );
        // A table of one per cent or more moves the corner by tens of pixels. Small-sensor
        // files with soft patches find too few or poor matches to be judged.
        let pixel = f64::from(info.crop.width) / jpeg.width as f64;
        if amplitude > 0.01 && n >= 40 && !(with < 0.35 * without && with < 2.0 * pixel) {
            report
                .failures
                .push(format!("{name}: distortion {with:.2} against {without:.2}"));
        }
    }

    if let Some(tables) = &lens.chromatic_aberration {
        for (colour, table, label) in [(0, &tables[0], "red"), (2, &tables[1], "blue")] {
            let other = plane(info, data, colour);
            // The table is at green's raw radius: exactly where the mosaic correction reads it.
            let unmoved = ca_shifts(&green, &other, |_| 1.0);
            let before = median_size(&unmoved);
            let after = median_size(&ca_shifts(&green, &other, |r| table.eval(r)));
            let predicted = (table.eval(0.7) - 1.0).abs() * 0.7 * half;
            let _ = writeln!(
                report.text,
                "{name}: CA {label}, table {predicted:.2} px at 0.7: median shift {before:.2} px before, {after:.2} px after"
            );
            if before.is_finite() && after.is_finite() {
                report.before += before;
                report.after += after;
            }
            // Where the table is large, each file must show its direction and about its size.
            if predicted >= 2.0
                && let Some(share) = ca_share(&unmoved, |r| table.eval(r), half)
            {
                let _ = writeln!(
                    report.text,
                    "{name}: CA {label}, the raw shows {share:.2} of the table"
                );
                if !(CA_BAND.0..=CA_BAND.1).contains(&share) {
                    report
                        .failures
                        .push(format!("{name}: CA {label} shows {share:.2} of its table"));
                }
            }
        }
    }

    report
}

/// A green plane of smooth noise and a red one with the same features at `factor` times their
/// radius.
fn synthetic_planes(factor: f64) -> (Image, Image) {
    const WIDTH: usize = 2400;
    const HEIGHT: usize = 1600;
    const CELL: f64 = 6.0;
    let knot = |x: u64, y: u64| {
        let h = (x.wrapping_mul(0x9E37_79B9) ^ y.wrapping_mul(0x85EB_CA6B))
            .wrapping_mul(0x2545_F491_4F6C_DD1D);
        (h >> 56) as f64 / 8.0
    };
    let noise = |x: f64, y: f64| {
        let (x, y) = (x / CELL, y / CELL);
        let (ix, iy) = (x as u64, y as u64);
        let (tx, ty) = (x.fract(), y.fract());
        let top = knot(ix, iy) * (1.0 - tx) + knot(ix + 1, iy) * tx;
        let bottom = knot(ix, iy + 1) * (1.0 - tx) + knot(ix + 1, iy + 1) * tx;
        (top * (1.0 - ty) + bottom * ty) as f32
    };
    let plane = |scale: f64| {
        let (cx, cy) = (WIDTH as f64 / 2.0, HEIGHT as f64 / 2.0);
        let data = (0..WIDTH * HEIGHT)
            .map(|i| {
                let dx = (i % WIDTH) as f64 + 0.5 - cx;
                let dy = (i / WIDTH) as f64 + 0.5 - cy;
                noise(cx + dx / scale, cy + dy / scale)
            })
            .collect();
        Image {
            width: WIDTH,
            height: HEIGHT,
            data,
        }
    };
    (plane(1.0), plane(factor))
}

#[test]
fn a_wrong_ca_table_leaves_the_band() {
    const CA: f64 = 0.0025;
    let half = 1200.0_f64.hypot(800.0);
    let (green, red) = synthetic_planes(1.0 + CA);
    let shifts = ca_shifts(&green, &red, |_| 1.0);
    let share = |ca: f64| ca_share(&shifts, |_| 1.0 + ca, half).expect("enough patches");
    let inside = |ca: f64| (CA_BAND.0..=CA_BAND.1).contains(&share(ca));
    assert!((share(CA) - 1.0).abs() < 0.1, "{}", share(CA));
    assert!(inside(CA));
    // The opposite sign, half the size, eight times the size, percent taken for a fraction.
    for wrong in [-CA, 0.5 * CA, 8.0 * CA, 100.0 * CA] {
        assert!(!inside(wrong), "{wrong}: {}", share(wrong));
    }
    // A table too small to reach 1 px anywhere is not judged.
    assert_eq!(ca_share(&shifts, |_| 1.0 + CA / 100.0, half), None);
}

#[test]
fn the_tables_of_real_files_agree_with_their_pixels() {
    let files = files();
    if files.is_empty() {
        eprintln!("skipped: no RAF files (set YM_RAF_DIR)");
        return;
    }
    let mut failures = Vec::new();
    let (mut before_sum, mut after_sum) = (0.0, 0.0);
    // As many files at once as there are cores, and no more than three: a 102 MP file takes more
    // than 1 GB. The reports come in the order of the files.
    for batch in files.chunks(rayon::current_num_threads().min(3)) {
        let reports: Vec<Report> = batch.par_iter().map(|path| check(path)).collect();
        for report in reports {
            eprint!("{}", report.text);
            failures.extend(report.failures);
            before_sum += report.before;
            after_sum += report.after;
        }
    }
    eprintln!(
        "CA, summed over files and colours: {before_sum:.1} px before, {after_sum:.1} px after"
    );
    if after_sum > 0.65 * before_sum {
        failures.push(format!(
            "CA over all files: {after_sum:.1} against {before_sum:.1}"
        ));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
