//! The CA placement measurement of DN-10 (`docs/38-dng-input.md` section 8.1 and section 25): where
//! should the lateral CA of a `WarpRectilinear` run, in R9 after the demosaic (what the DNG
//! specification says) or on the mosaic in R5b with `K_c = f_c / f_green` (what the render does for
//! Sony's tables)?
//!
//! The files are the converter DNGs of `testdata/dng-converter` (made from the Sony ARWs of
//! `testdata/dng-converter-arw`; never committed). Each is rendered whole by the chain of the plan with
//! the adaptive ratio demosaic, with the warp's CA on the mosaic (`on mosaic`), in R9 (`in R9`) and not
//! at all (`distortion only`), and the displacement of red and blue against green is measured on the
//! output patch by patch (`lateral_ca_residual`, the estimator of `ca_green_eval`). The ARW of the
//! same photo through Sony's tables is the reference.
//!
//! ```text
//! cargo test -p ym-core --lib dng_ca_placement -- --ignored --nocapture
//! ```

use std::path::{Path, PathBuf};

use ym_gpu::cpu::metrics::{CaResidual, CaResidualOptions, lateral_ca_residual};

use super::*;

fn options() -> CaResidualOptions {
    CaResidualOptions {
        patch_px: 48,
        stride_px: 48,
        ..CaResidualOptions::default()
    }
}

fn params_for(raw: &RawImage, chromatic_aberration: bool) -> RawParams {
    let wb = raw.wb_as_shot.unwrap_or([1.0; 4]);
    RawParams {
        g0: [wb[0] / wb[1], 1.0, wb[2] / wb[1]],
        neural_demosaic: false,
        highlight_recovery: false,
        lens_corrections: true,
        chromatic_aberration,
        vignetting: true,
        noise_reduction: NoiseReduction {
            luminance: 0.0,
            color: 0.0,
            detail: 0.0,
        },
        sharpen: SharpenParams {
            amount: 0.0,
            radius_px: 0.8,
        },
        iso: 100.0,
        noise: NoiseModel {
            a: 2.0e-5,
            b: 1.0e-8,
            delta: [0.0; 4],
            sigma_row: 0.0,
            q: 1.0 / 65535.0,
        },
        diffraction: None,
    }
}

fn chain_of(raw: &Arc<RawImage>, params: &RawParams) -> (FrameData, RawPlan, FullChain) {
    let frame = FrameData::new(raw).expect("frame");
    let plan = RawPlan::new(raw, &frame, params).expect("plan");
    let sigma = SigmaPlane {
        width: frame.width / 2,
        height: frame.height / 2,
        data: vec![0.01; (frame.width / 2) * (frame.height / 2)],
    };
    let full = FullChain::with_method(
        &frame,
        &plan,
        params,
        &sigma,
        Method::AdaptiveRatio,
        DEFAULT_DENOISE,
        &CancelToken::new(),
    )
    .expect("full chain");
    (frame, plan, full)
}

fn band_text(r: &CaResidual) -> String {
    r.bands
        .iter()
        .map(|b| format!("{:.2}/{:.2}", b.red_rms_px, b.blue_rms_px))
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
#[ignore = "local evaluation on testdata/dng-converter, which is never committed: cargo test -p ym-core --lib dng_ca_placement -- --ignored --nocapture"]
fn dng_ca_placement() {
    let repo: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    println!(
        "| file | source | patches | red rms px | blue rms px | bands (red/blue rms px, by radius) |"
    );
    println!("|---|---|---|---|---|---|");
    for name in ["a6000", "rx100m7", "a7m3_unc"] {
        let dng = repo.join(format!("testdata/dng-converter/default/{name}.dng"));
        let arw = repo.join(format!("testdata/dng-converter-arw/{name}.ARW"));
        let Ok(raw) = ym_raw::decode::decode(&dng) else {
            eprintln!("{name}: no converter file; skipped");
            continue;
        };
        let raw = Arc::new(raw);
        let params = params_for(&raw, true);
        let (frame, plan, full) = chain_of(&raw, &params);
        let Some(source) = plan.warp.clone() else {
            println!("| {name} | the file has no warp | | | | |");
            continue;
        };
        let Some(geo) = plan.lens.clone() else {
            continue;
        };
        let (ow, oh) = geo.output_size();
        let crop = geo.crop();
        let (fw, fh) = (frame.width, frame.height);
        let hd = 0.5 * (fw as f64).hypot(fh as f64);
        let centre = (
            fw as f64 / 2.0 - crop.x as f64,
            fh as f64 / 2.0 - crop.y as f64,
        );
        let whole = Rect::whole(ow, oh);
        let opts = options();
        let run = |geometry: LensGeometry| -> CaResidual {
            let mut chain = full.cpu_chain().clone();
            chain.lens = Some(geometry);
            let img = chain
                .run_tile(&frame.as_raw_frame(), &full.prepared, whole)
                .expect("render");
            lateral_ca_residual(&img, centre, hd, &opts)
        };
        let from_warp = |ca: bool| {
            LensGeometry::from_warp(
                fw,
                fh,
                source.model.clone(),
                source.distortion,
                ca,
                &plan.tags,
                plan.switches,
            )
            .expect("geometry")
            .with_crop(crop)
        };
        let on_mosaic = {
            let r = full.run_tile(&frame, whole).expect("render");
            lateral_ca_residual(&r, centre, hd, &opts)
        };
        let in_r9 = run(from_warp(true));
        let none = run(from_warp(false));
        for (label, r) in [
            ("warp CA on the mosaic (R5b)", &on_mosaic),
            ("warp CA in R9", &in_r9),
            ("warp, distortion only", &none),
        ] {
            println!(
                "| {name} dng | {label} | {} | {:.3} | {:.3} | {} |",
                r.patches,
                r.red_rms_px,
                r.blue_rms_px,
                band_text(r)
            );
        }
        // The same photo through Sony's tables.
        if let Ok(arw_raw) = ym_raw::decode::decode(&arw) {
            let arw_raw = Arc::new(arw_raw);
            let (aframe, aplan, afull) = chain_of(&arw_raw, &params_for(&arw_raw, true));
            if let Some(ageo) = aplan.lens.clone() {
                let (aw, ah) = ageo.output_size();
                let acrop = ageo.crop();
                let acentre = (
                    aframe.width as f64 / 2.0 - acrop.x as f64,
                    aframe.height as f64 / 2.0 - acrop.y as f64,
                );
                let r = afull
                    .run_tile(&aframe, Rect::whole(aw, ah))
                    .expect("render");
                let m = lateral_ca_residual(&r, acentre, hd, &opts);
                println!(
                    "| {name} arw | Sony's tables on the mosaic (R5b) | {} | {:.3} | {:.3} | {} |",
                    m.patches,
                    m.red_rms_px,
                    m.blue_rms_px,
                    band_text(&m)
                );
            }
        }
    }
}

/// How far the converter's warp moves green against Sony's distortion table, on the same photo
/// (the G2 render difference of `docs/38` section 28): along a ray at 30 degrees from the centre,
/// the source offset of each (pixels of the DNG's frame).
#[test]
#[ignore = "local evaluation on testdata/dng-converter, which is never committed: cargo test -p ym-core --lib warp_against_sony_table -- --ignored --nocapture"]
fn warp_against_sony_table() {
    let repo: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    println!(
        "| file | r (share of the half diagonal) | warp offset px | Sony table offset px | difference px |"
    );
    println!("|---|---|---|---|---|");
    for name in [
        "a1_lossless",
        "a6000",
        "a7m3_unc",
        "a7m4_lossless",
        "rx100m7",
    ] {
        let dng = repo.join(format!("testdata/dng-converter/default/{name}.dng"));
        let arw = repo.join(format!("testdata/dng-converter-arw/{name}.ARW"));
        let (Ok(raw), Ok(arw_raw)) = (ym_raw::decode::decode(&dng), ym_raw::decode::decode(&arw))
        else {
            continue;
        };
        let (raw, arw_raw) = (Arc::new(raw), Arc::new(arw_raw));
        let params = params_for(&raw, true);
        let frame = FrameData::new(&raw).expect("frame");
        let plan = RawPlan::new(&raw, &frame, &params).expect("plan");
        let aframe = FrameData::new(&arw_raw).expect("frame");
        let aplan = RawPlan::new(&arw_raw, &aframe, &params_for(&arw_raw, true)).expect("plan");
        let (Some(g), Some(a)) = (plan.lens.clone(), aplan.lens.clone()) else {
            println!("| {name} | no geometry on one side | | | |");
            continue;
        };
        println!(
            "{name}: warp {} distortion {} lens tags {}",
            g.warp().is_some(),
            plan.warp.as_ref().is_some_and(|w| w.distortion),
            raw.lens.is_some()
        );
        let hd = 0.5 * (frame.width as f64).hypot(frame.height as f64);
        let (cx, cy) = (frame.width as f64 / 2.0, frame.height as f64 / 2.0);
        let (ahd, acx, acy) = (
            0.5 * (aframe.width as f64).hypot(aframe.height as f64),
            aframe.width as f64 / 2.0,
            aframe.height as f64 / 2.0,
        );
        let angle = 30f64.to_radians();
        for share in [0.25, 0.5, 0.75, 0.95] {
            let off = |geo: &LensGeometry, cx: f64, cy: f64, hd: f64| {
                let (px, py) = (cx + share * hd * angle.cos(), cy + share * hd * angle.sin());
                let (sx, sy) = geo.source_position(1, px, py);
                (sx - px).hypot(sy - py) * (sx - cx).signum() * 0.0
                    + (sx - px) * angle.cos()
                    + (sy - py) * angle.sin()
            };
            let (w, s) = (off(&g, cx, cy, hd), off(&a, acx, acy, ahd));
            println!("| {name} | {share} | {w:.2} | {s:.2} | {:.2} |", w - s);
        }
    }
}
