//! Real, openly licensed DNG files that showed the DN-15a reader rules (`docs/38` section 36). The files are never
//! committed: the tests read their folders from the environment and skip when a folder or file is missing.
//!
//! - `YM_DNG_OPEN_DIR`: a folder holding `danyelle-north-vancouver-20200815-9376-hdr.dng` (a darktable 3.2.1 HDR merge,
//!   X-Trans, 32-bit floats in the other byte order, `WhiteLevel` the bits of 1.0), at the top or one folder down.
//! - `YM_DNG_CONVERTED_DIR`: the converter's folders `default`, `uncompressed`, `oldcompat` and `linear`, each with
//!   `s3pro.dng`, `s5pro.dng` and `f550.dng` (Fujifilm Super CCD SR and EXR, two samples per pixel).

use std::path::{Path, PathBuf};
use ym_raw::dng;

fn env_dir(name: &str) -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os(name)?);
    dir.is_dir().then_some(dir)
}

fn find(dir: &Path, name: &str) -> Option<PathBuf> {
    let direct = dir.join(name);
    if direct.is_file() {
        return Some(direct);
    }
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .find_map(|d| find(&d, name))
}

#[test]
fn the_hdr_merge_with_floats_in_the_other_byte_order_reads_as_a_daylight_scene() {
    let Some(dir) = env_dir("YM_DNG_OPEN_DIR") else {
        eprintln!("skipped: YM_DNG_OPEN_DIR is not set");
        return;
    };
    let Some(path) = find(&dir, "danyelle-north-vancouver-20200815-9376-hdr.dng") else {
        eprintln!("skipped: the X-Pro2 HDR file is not in {}", dir.display());
        return;
    };
    let image = dng::decode(&path).expect("the HDR merge decodes");
    let info = &image.info;
    assert!(
        info.float_order_swapped,
        "the floats are in the other byte order"
    );
    assert!(
        info.white_from_float_bits,
        "the integer white is the bits of a float"
    );
    assert_eq!(info.levels.white, vec![1.0; info.levels.white.len()]);
    let samples = image.data.as_f32().expect("f32 samples");
    assert!(samples.iter().all(|v| v.is_finite()));
    let (mut lo, mut hi, mut sum) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f64);
    for v in samples {
        lo = lo.min(*v);
        hi = hi.max(*v);
        sum += f64::from(*v);
    }
    let mean = sum / samples.len() as f64;
    eprintln!(
        "X-Pro2 HDR: samples {lo} to {hi}, mean {mean:.5}, white {:?}",
        info.levels.white
    );
    assert!(
        lo >= -0.5 && hi <= 64.0,
        "the samples are linear light near 0 to 1"
    );
    assert!(
        mean > 0.005 && mean < 0.9,
        "a daylight scene, not black: mean {mean}"
    );
}

#[test]
fn super_ccd_files_open_from_their_first_sample_in_every_converter_set() {
    let Some(dir) = env_dir("YM_DNG_CONVERTED_DIR") else {
        eprintln!("skipped: YM_DNG_CONVERTED_DIR is not set");
        return;
    };
    let mut seen = 0;
    for set in ["default", "uncompressed", "oldcompat"] {
        for name in ["s3pro", "s5pro", "f550"] {
            let path = dir.join(set).join(format!("{name}.dng"));
            if !path.is_file() {
                eprintln!("skipped: {}", path.display());
                continue;
            }
            let image = dng::decode(&path).unwrap_or_else(|e| panic!("{}: {e:?}", path.display()));
            let info = &image.info;
            assert_eq!(info.samples_per_pixel, 2, "{}", path.display());
            assert_eq!(info.used_samples(), 1);
            let data = image.data.as_u16().expect("16-bit samples");
            assert_eq!(
                data.len() as u64,
                u64::from(info.width) * u64::from(info.height)
            );
            let max = u32::from(*data.iter().max().expect("samples"));
            eprintln!(
                "{set}/{name}: {}x{} cfa {:?} black {:?} white {:?} max sample {max}",
                info.width,
                info.height,
                info.layout.cfa().map(|c| (c.rows, c.cols, c.planes)),
                info.levels.black,
                info.levels.white
            );
            // Samples may reach above the stated white level (the F550EXR's reach 4094 over a white of 3900).
            assert!(max > 0, "{}", path.display());
            seen += 1;
        }
    }
    eprintln!("{seen} Super CCD files read");
}

// ---------------------------------------------------------------------------------------------
// Sample 0 against Adobe's own LinearRaw rendering of the same raw (`docs/38` section 36.6)
// ---------------------------------------------------------------------------------------------

/// A grid of `n` by `n` block means over `w` by `h` values given by `at(x, y)` (a value is skipped when `None`).
fn block_means(w: usize, h: usize, n: usize, at: &dyn Fn(usize, usize) -> Option<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(n * n);
    for by in 0..n {
        for bx in 0..n {
            let (x0, x1) = (bx * w / n, (bx + 1) * w / n);
            let (y0, y1) = (by * h / n, (by + 1) * h / n);
            let (mut sum, mut count) = (0.0, 0usize);
            for y in y0..y1 {
                for x in x0..x1 {
                    if let Some(v) = at(x, y) {
                        sum += v;
                        count += 1;
                    }
                }
            }
            out.push(if count == 0 {
                f64::NAN
            } else {
                sum / count as f64
            });
        }
    }
    out
}

/// Both samples of every pixel of a two-sample mosaic: the reader returns sample 0 only for a mosaic, so the layout is
/// swapped for a two-plane one for this read.
fn both_samples(path: &Path) -> (dng::DngInfo, Vec<u16>) {
    let mut info = dng::probe(path).expect("probe");
    let n = info.samples_per_pixel as u8;
    info.layout = dng::RawLayout::Linear {
        planes: n,
        plane_colors: vec![dng::PlaneColor::Gray; usize::from(n)],
    };
    let src = ym_raw::tiff::FileSource::open(path).expect("open");
    let pixels = dng::decode_pixels(&src, &info).expect("decode");
    (info, pixels.as_u16().expect("16-bit").to_vec())
}

/// Below the knee of the main photodiode, Adobe's LinearRaw is the first sample times one gain (its own, close to
/// minus the file's `BaselineExposure`), with no other relation: the log-log slope of 16 by 16 block means of each
/// colour is 1 and the residual after the gain is a fraction of a percent. The comparison is made only on blocks in
/// which no pixel of sample 0 is above 20 % of white: above that level (S5 Pro from about 30 %, S3 Pro from about
/// 60 %) Adobe takes the highlight from sample 1 scaled by the ratio of the two photodiodes, which is a non-linear
/// merge in the highlights only (about 3 to 4 % of blocks) and which reading sample 0 alone does not reproduce.
#[test]
fn sample_zero_is_linear_against_adobes_linearraw_below_the_knee() {
    let Some(dir) = env_dir("YM_DNG_CONVERTED_DIR") else {
        eprintln!("skipped: YM_DNG_CONVERTED_DIR is not set");
        return;
    };
    // (name, slope window, largest p95 residual): the S3 and S5 are close to exact; the F550EXR's linear file is
    // twice the size and demosaiced by Adobe, which shows at the edges of the colour planes.
    for (name, slope_window, p95_max) in [
        ("s3pro", 0.01, 0.01),
        ("s5pro", 0.01, 0.01),
        ("f550", 0.06, 0.15),
    ] {
        let (default, linear) = (
            dir.join("default").join(format!("{name}.dng")),
            dir.join("linear").join(format!("{name}.dng")),
        );
        if !default.is_file() || !linear.is_file() {
            eprintln!("skipped: {name}");
            continue;
        }
        let (info, both) = both_samples(&default);
        let cfa = dng::probe(&default)
            .expect("probe")
            .layout
            .cfa()
            .cloned()
            .unwrap_or_else(|| panic!("{name}: a mosaic"));
        let (w, h) = (info.width as usize, info.height as usize);
        let (black, white) = (
            f64::from(info.levels.black[0]),
            f64::from(info.levels.white[0]),
        );
        let norm =
            |x: usize, y: usize| (f64::from(both[(y * w + x) * 2]) - black) / (white - black);
        let lin = dng::decode(&linear).expect("linear file");
        let (lw, lh) = (lin.info.width as usize, lin.info.height as usize);
        let lin_data = lin.data.as_u16().expect("16-bit");
        let block_max = block_means(w, h, 16, &|x, y| Some(norm(x, y)))
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let (bx, by) = (i % 16, i / 16);
                let mut m = 0.0f64;
                for y in by * h / 16..(by + 1) * h / 16 {
                    for x in bx * w / 16..(bx + 1) * w / 16 {
                        m = m.max(norm(x, y));
                    }
                }
                m
            })
            .collect::<Vec<_>>();
        for plane in 0..3u8 {
            let ours = block_means(w, h, 16, &|x, y| {
                let p = cfa.plane_of[(y % usize::from(cfa.rows)) * usize::from(cfa.cols)
                    + x % usize::from(cfa.cols)];
                (p == plane).then(|| norm(x, y))
            });
            let theirs = block_means(lw, lh, 16, &|x, y| {
                Some(f64::from(lin_data[(y * lw + x) * 3 + usize::from(plane)]) / 65_535.0)
            });
            let ok: Vec<usize> = (0..256)
                .filter(|&i| block_max[i] < 0.2 && ours[i] > 0.002 && theirs[i] > 1e-4)
                .collect();
            assert!(
                ok.len() >= 12,
                "{name} plane {plane}: only {} blocks below the knee",
                ok.len()
            );
            // Least-squares slope of ln(theirs) on ln(ours), and the residual after the median gain.
            let (xs, ys): (Vec<f64>, Vec<f64>) =
                ok.iter().map(|&i| (ours[i].ln(), theirs[i].ln())).unzip();
            let n = xs.len() as f64;
            let (mx, my) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
            let slope = xs
                .iter()
                .zip(&ys)
                .map(|(x, y)| (x - mx) * (y - my))
                .sum::<f64>()
                / xs.iter().map(|x| (x - mx) * (x - mx)).sum::<f64>();
            let mut ratios: Vec<f64> = ok.iter().map(|&i| theirs[i] / ours[i]).collect();
            ratios.sort_by(f64::total_cmp);
            let gain = ratios[ratios.len() / 2];
            let mut resid: Vec<f64> = ok
                .iter()
                .map(|&i| (ours[i] * gain - theirs[i]).abs() / theirs[i])
                .collect();
            resid.sort_by(f64::total_cmp);
            let p95 = resid[(resid.len() * 95 / 100).min(resid.len() - 1)];
            eprintln!(
                "{name} plane {plane}: {} blocks, slope {slope:.3}, gain {:.2} EV, residual median {:.4} p95 {p95:.4}",
                ok.len(),
                gain.log2(),
                resid[resid.len() / 2]
            );
            assert!(
                (slope - 1.0).abs() <= slope_window,
                "{name} plane {plane}: slope {slope}"
            );
            assert!(p95 <= p95_max, "{name} plane {plane}: p95 residual {p95}");
        }
    }
}
