//! Gates G13 and G17 of `docs/38-dng-input.md` (tasks DN-09 and DN-16), noise free, on Kodak and
//! McMaster mosaicked to X-Trans, RGBE, CYGM, Quad Bayer (full resolution) and Bayer. G13: method G
//! against bilinear interpolation, and on Bayer against the adaptive ratio demosaic. G17: method G on
//! the pictures in **linear light**, as the app runs it, scored after sRGB encoding (PSNR, mean and
//! 99th percentile CIEDE2000); the X-Trans line is the gate, against LibRaw's 3-pass demosaic of the
//! same mosaics.
//!
//! ```text
//! cargo run -p ym-gpu --release --example cfa_gate
//! ```
//!
//! Environment (for the fit and for exploring the prior): `CFA_PRIOR=chroma,luma_len,chroma_len,noise,dc,edge_along,edge_across,edge_chroma`
//! replaces `Prior::FITTED`, `CFA_RADIUS` the window radius, `CFA_LINEAR=1` converts the pictures from
//! sRGB to linear light before they are mosaicked, `CFA_SET=kodak|mcmaster` takes one set,
//! `CFA_PATTERNS=bayer,xtrans,...` a subset. The sets are read from `testdata/demosaic` (override with
//! `YM_TESTDATA`); fetch them with `tools/fetch/demosaic-sets.sh`. The pictures are evaluation data and
//! are never committed. PSNR: border of 10 px excluded, peak 1, as `tests/cpu_demosaic.rs`.

use std::path::{Path, PathBuf};

use ym_gpu::cpu::cfa_demosaic::eval::patterns;
use ym_gpu::cpu::cfa_demosaic::{Prior, cfa_demosaic, mosaic_from_image};
use ym_gpu::cpu::demosaic::{self, DemosaicInputs, Method};
use ym_gpu::cpu::metrics::{delta_e_2000, lab_from_xyz, psnr};
use ym_gpu::cpu::tiling::Rect;
use ym_gpu::cpu::{Cfa, Mosaic, NoiseDn, RgbImage};
use ym_noise::model::NoiseModel;

/// sRGB (display) to linear light.
fn linearise(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn load_png(path: &Path) -> RgbImage {
    let file = std::fs::File::open(path).expect("open png");
    let decoder = png::Decoder::new(std::io::BufReader::new(file));
    let mut reader = decoder.read_info().expect("png info");
    let mut buf = vec![0; reader.output_buffer_size().expect("png size")];
    let info = reader.next_frame(&mut buf).expect("png frame");
    let channels = info.color_type.samples();
    let linear = std::env::var_os("CFA_LINEAR").is_some();
    let rgb: Vec<f32> = buf[..info.width as usize * info.height as usize * channels]
        .chunks(channels)
        .flat_map(|p| {
            if channels >= 3 {
                [p[0], p[1], p[2]]
            } else {
                [p[0], p[0], p[0]]
            }
        })
        .map(|v| {
            let v = f32::from(v) / 255.0;
            if linear { linearise(v) } else { v }
        })
        .collect();
    RgbImage::from_interleaved(info.width as usize, info.height as usize, &rgb).expect("image")
}

fn load_tiff(path: &Path) -> RgbImage {
    let file = std::fs::File::open(path).expect("open tiff");
    let mut decoder =
        tiff::decoder::Decoder::new(std::io::BufReader::new(file)).expect("tiff decoder");
    let (w, h) = decoder.dimensions().expect("tiff dims");
    let data = match decoder.read_image().expect("tiff data") {
        tiff::decoder::DecodingResult::U8(v) => v,
        other => panic!("unexpected tiff sample type {other:?}"),
    };
    let linear = std::env::var_os("CFA_LINEAR").is_some();
    let rgb: Vec<f32> = data
        .iter()
        .map(|&v| {
            let v = f32::from(v) / 255.0;
            if linear { linearise(v) } else { v }
        })
        .collect();
    RgbImage::from_interleaved(w as usize, h as usize, &rgb).expect("image")
}

/// G17's bounds on X-Trans: LibRaw's 3-pass demosaic of the same 42 mosaics (`docs/38`, G17):
/// PSNR at least this, mean and 99th percentile CIEDE2000 at most these.
const G17_PSNR_DB: f64 = 32.87;
const G17_MEAN_DE00: f64 = 2.36;
const G17_P99_DE00: f64 = 12.7;

/// Linear light to sRGB (display), clipped to `0..1`.
fn encode(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Linear Rec. 709 to CIE L*a*b*.
fn lab(rgb: [f32; 3]) -> [f64; 3] {
    let [r, g, b] = rgb.map(|v| f64::from(v.clamp(0.0, 1.0)));
    lab_from_xyz([
        0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b,
        0.212_672_9 * r + 0.715_152_2 * g + 0.072_175_0 * b,
        0.019_333_9 * r + 0.119_192_0 * g + 0.950_304_1 * b,
    ])
}

/// PSNR after sRGB encoding, and the mean and 99th percentile CIEDE2000, inside a border of 10.
fn score_linear(out: &RgbImage, truth: &RgbImage) -> [f64; 3] {
    let encoded = |img: &RgbImage| {
        let mut e = img.clone();
        e.data.iter_mut().for_each(|v| *v = encode(*v));
        e
    };
    let mut differences: Vec<f64> = (10..out.height.saturating_sub(10))
        .flat_map(|y| (10..out.width.saturating_sub(10)).map(move |x| (x, y)))
        .map(|(x, y)| delta_e_2000(lab(out.pixel(x, y)), lab(truth.pixel(x, y))))
        .collect();
    let n = differences.len().max(1);
    let mean = differences.iter().sum::<f64>() / n as f64;
    differences.sort_by(f64::total_cmp);
    let p99 = differences.get((n * 99) / 100).copied().unwrap_or(0.0);
    [psnr(&encoded(out), &encoded(truth), 10, 1.0), mean, p99]
}

/// Gate G17 over `images` (stored sRGB values): prints one line per pattern, returns whether the
/// X-Trans line meets the bounds.
fn gate_g17(images: &[(String, RgbImage)], radius: usize, prior: &Prior) -> bool {
    let linear: Vec<RgbImage> = images
        .iter()
        .map(|(_, img)| {
            let mut l = img.clone();
            l.data.iter_mut().for_each(|v| *v = linearise(*v));
            l
        })
        .collect();
    println!(
        "\nG17: linear light, scored after sRGB encoding ({} images)",
        linear.len()
    );
    println!(
        "{:<8} {:>9} {:>9} {:>9}",
        "pattern", "PSNR", "dE00", "dE00 p99"
    );
    let mut pass = true;
    for pat in patterns() {
        let map = pat.map();
        let bank = pat.bank(radius, prior).expect("bank");
        let mut sum = [0.0f64; 3];
        for truth in &linear {
            let m = mosaic_from_image(truth, &map, &pat.mix);
            let core = Rect::whole(m.width, m.height);
            let out = cfa_demosaic(&m, &bank, &NoiseModel::new(0.0, 0.0), core).expect("method G");
            for (s, v) in sum.iter_mut().zip(score_linear(&out, truth)) {
                *s += v;
            }
        }
        let [db, mean, p99] = sum.map(|s| s / linear.len() as f64);
        println!("{:<8} {db:9.2} {mean:9.2} {p99:9.2}", pat.name);
        if pat.name == "xtrans" {
            pass = db >= G17_PSNR_DB && mean <= G17_MEAN_DE00 && p99 <= G17_P99_DE00;
            println!(
                "G17 (X-Trans: PSNR >= {G17_PSNR_DB}, dE00 <= {G17_MEAN_DE00}, p99 <= {G17_P99_DE00}): {}",
                if pass { "pass" } else { "FAIL" }
            );
        }
    }
    pass
}

fn main() {
    let root = std::env::var_os("YM_TESTDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata"))
        .join("demosaic");
    let mut prior = Prior::FITTED;
    if let Ok(s) = std::env::var("CFA_PRIOR") {
        let v: Vec<f64> = s
            .split(',')
            .map(|x| x.trim().parse().expect("number"))
            .collect();
        prior = Prior {
            chroma_ratio: v[0],
            luma_len: v[1],
            chroma_len: v[2],
            noise: v[3],
            dc: v.get(4).copied().unwrap_or(prior.dc),
            edge_along: v.get(5).copied().unwrap_or(prior.edge_along),
            edge_across: v.get(6).copied().unwrap_or(prior.edge_across),
            edge_chroma_ratio: v.get(7).copied().unwrap_or(prior.edge_chroma_ratio),
        };
    }
    let radius: usize = std::env::var("CFA_RADIUS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let only: Option<Vec<String>> = std::env::var("CFA_PATTERNS")
        .ok()
        .map(|s| s.split(',').map(str::to_owned).collect());
    let sets: Vec<&str> = match std::env::var("CFA_SET").ok().as_deref() {
        Some("kodak") => vec!["kodak"],
        Some("mcmaster") => vec!["mcmaster"],
        _ => vec!["kodak", "mcmaster"],
    };
    let mut images = Vec::new();
    for set in &sets {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(root.join(set))
            .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
            .unwrap_or_default();
        paths.sort();
        for p in paths {
            match p.extension().and_then(|e| e.to_str()) {
                Some("png") => images.push(((*set).to_owned(), load_png(&p))),
                Some("tif" | "tiff") => images.push(((*set).to_owned(), load_tiff(&p))),
                _ => {}
            }
        }
    }
    if images.is_empty() {
        println!(
            "no images in {} (run tools/fetch/demosaic-sets.sh)",
            root.display()
        );
        return;
    }
    println!(
        "prior {prior:?}, radius {radius}, {} images ({})",
        images.len(),
        if std::env::var_os("CFA_LINEAR").is_some() {
            "linear light"
        } else {
            "as stored"
        }
    );
    println!(
        "{:<8} {:<9} {:>9} {:>9} {:>9} {:>9}",
        "pattern", "set", "method G", "bilinear", "gap", "adaptive"
    );
    for pat in patterns() {
        if only
            .as_ref()
            .is_some_and(|o| !o.iter().any(|n| n == pat.name))
        {
            continue;
        }
        let map = pat.map();
        let bank = pat.bank(radius, &prior).expect("bank");
        let bilinear = pat.bilinear().expect("bilinear");
        for set in &sets {
            let (mut g, mut b, mut ar, mut n) = (0.0, 0.0, 0.0, 0.0);
            for (name, truth) in images.iter().filter(|(s, _)| s == set) {
                let _ = name;
                let m = mosaic_from_image(truth, &map, &pat.mix);
                let core = Rect::whole(m.width, m.height);
                let og =
                    cfa_demosaic(&m, &bank, &NoiseModel::new(0.0, 0.0), core).expect("method G");
                let ob = cfa_demosaic(&m, &bilinear, &NoiseModel::new(0.0, 0.0), core)
                    .expect("bilinear");
                g += psnr(&og, truth, 10, 1.0);
                b += psnr(&ob, truth, 10, 1.0);
                if pat.name == "bayer" {
                    let bm = Mosaic::from_data(m.width, m.height, Cfa::RGGB, m.data.clone())
                        .expect("bayer mosaic");
                    let inputs = DemosaicInputs {
                        gains: [1.0; 3],
                        noise: NoiseDn::from_model(&NoiseModel {
                            a: 2e-5,
                            b: 1e-8,
                            delta: [0.0; 4],
                            sigma_row: 0.0,
                            q: 1.0 / 65535.0,
                        }),
                        ca: None,
                    };
                    let oa = demosaic::demosaic_with(&bm, Method::AdaptiveRatio, &inputs);
                    ar += psnr(&oa, truth, 10, 1.0);
                }
                n += 1.0;
            }
            let adaptive = if pat.name == "bayer" {
                format!("{:9.2}", ar / n)
            } else {
                format!("{:>9}", "-")
            };
            println!(
                "{:<8} {:<9} {:9.2} {:9.2} {:+9.2} {}",
                pat.name,
                set,
                g / n,
                b / n,
                (g - b) / n,
                adaptive
            );
        }
    }
    if std::env::var_os("CFA_LINEAR").is_none()
        && only.is_none()
        && !gate_g17(&images, radius, &prior)
    {
        std::process::exit(1);
    }
}
