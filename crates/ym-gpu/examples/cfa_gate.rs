//! Gate G13 of `docs/38-dng-input.md` (task DN-09): method G against bilinear interpolation on
//! Kodak and McMaster mosaicked to X-Trans, RGBE, CYGM and Quad Bayer (full resolution), noise
//! free; and on Bayer against the adaptive ratio demosaic.
//!
//! ```text
//! cargo run -p ym-gpu --release --example cfa_gate
//! ```
//!
//! Environment (for the fit and for exploring the prior): `CFA_PRIOR=chroma,luma_len,chroma_len,noise,dc`
//! replaces `Prior::FITTED`, `CFA_RADIUS` the window radius, `CFA_LINEAR=1` converts the pictures from
//! sRGB to linear light before they are mosaicked, `CFA_SET=kodak|mcmaster` takes one set,
//! `CFA_PATTERNS=bayer,xtrans,...` a subset. The sets are read from `testdata/demosaic` (override with
//! `YM_TESTDATA`); fetch them with `tools/fetch/demosaic-sets.sh`. The pictures are evaluation data and
//! are never committed. PSNR: border of 10 px excluded, peak 1, as `tests/cpu_demosaic.rs`.

use std::path::{Path, PathBuf};

use ym_gpu::cpu::cfa_demosaic::eval::patterns;
use ym_gpu::cpu::cfa_demosaic::{Prior, cfa_demosaic, mosaic_from_image};
use ym_gpu::cpu::demosaic::{self, DemosaicInputs, Method};
use ym_gpu::cpu::metrics::psnr;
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
                let og = cfa_demosaic(&m, &bank, core).expect("method G");
                let ob = cfa_demosaic(&m, &bilinear, core).expect("bilinear");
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
}
