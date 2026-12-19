//! The staggered-layout part of G16 (`docs/38-dng-input.md` section 31, task DN-11) against the DNG
//! SDK's own renderer (`dng_validate`, a test oracle only, `tools/dng/build_dng_validate.sh`): a
//! synthetic file of a smooth grey scene, stored at its photosites' physical positions, is given
//! to the SDK, and the SDK's interpolated stage (`-3`) is compared with the scene.
//!
//! What was measured: stage 3 reads `CFALayout` 6 to 9 separably and literally, as
//! `ym_gpu::cpu::grid::Shifts::of_layout` does. It never applies `DefaultScale`: for layouts 2 to 5
//! it doubles the shifted axis whatever the scale, and layouts 1 and 6 to 9 stay at the stored
//! size. Only the final render (`-16 -tif`) applies `DefaultScale`, and its size is ours. The
//! numbers are printed (`--nocapture`). Without `dng_validate` (`$DNG_VALIDATE` or
//! `testdata/dng_sdk/dng_validate`) the test says so and passes, unless `YM_REQUIRE_EXTERNAL_TOOLS`
//! is set.
mod common;

use std::path::{Path, PathBuf};

use common::tiffmini::Tiff;
use ym_core::auto::meta_image_size;
use ym_gpu::cpu::grid::Shifts;
use ym_raw::decode::{DecodeOptions, decode_bytes};
use ym_raw::testgen::dng::{DngBuilder, DngCfa};

const W: usize = 128;
const H: usize = 96;

/// The SDK's own doubling of the shifted axis at stage 3: `CFALayout` 2 to 5 only, as (width, height).
fn stage3_size(layout: u8) -> (usize, usize) {
    match layout {
        2 | 3 => (W, 2 * H),
        4 | 5 => (2 * W, H),
        _ => (W, H),
    }
}

fn dng_validate() -> Option<PathBuf> {
    let from_env = std::env::var_os("DNG_VALIDATE").map(PathBuf::from);
    let default = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/dng_sdk/dng_validate");
    let found = from_env.into_iter().chain([default]).find(|p| p.is_file());
    if found.is_none() {
        assert!(
            std::env::var_os("YM_REQUIRE_EXTERNAL_TOOLS").is_none(),
            "dng_validate is required (YM_REQUIRE_EXTERNAL_TOOLS) and not found"
        );
        eprintln!("dng_validate not found: the SDK comparison is skipped");
    }
    found
}

fn scene(x: f64, y: f64) -> f64 {
    0.4 + 0.15 * (std::f64::consts::TAU * x / 90.0).sin() * (std::f64::consts::TAU * y / 70.0).cos()
}

/// A DNG of the scene stored at the physical positions given by `shifts` (the stored pixel
/// `(c, r)` sits at `(c + 0.5 + dx, r + 0.5 + dy)`, in stored pixels, times `scale`), declared as
/// `CFALayout` `layout` with `DefaultScale` `scale`. `Shifts::NONE` stores it rectangular.
fn staggered_file(layout: u8, scale: [f64; 2], shifts: Shifts) -> Vec<u8> {
    let mut v = Vec::with_capacity(W * H);
    for r in 0..H {
        for c in 0..W {
            let (oc, or) = (c & 1 == 1, r & 1 == 1);
            let mut dx = if or { f64::from(shifts.row_dx) } else { 0.0 };
            let mut dy = if oc { f64::from(shifts.col_dy) } else { 0.0 };
            dy += if or { f64::from(shifts.row_dy) } else { 0.0 };
            dx += if oc { f64::from(shifts.col_dx) } else { 0.0 };
            let (x, y) = (
                scale[0] * (c as f64 + 0.5 + dx),
                scale[1] * (r as f64 + 0.5 + dy),
            );
            v.push((scene(x, y) * 65_535.0).round());
        }
    }
    let mut b = DngBuilder::cfa(
        W as u32,
        H as u32,
        DngCfa::bayer("RGGB").with_layout(layout),
    )
    .samples(v);
    b.default_scale = Some(scale);
    b.build()
}

/// Runs `dng_validate` with `args` on `bytes`; returns the output's tif and the tool's text, or the
/// text when it refused the file.
fn run_sdk(binary: &Path, args: &[&str], bytes: &[u8]) -> Result<Vec<u8>, String> {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let file = dir.path().join("s.dng");
    std::fs::write(&file, bytes).expect("write");
    let base = dir.path().join("out");
    let out = std::process::Command::new(binary)
        .args(args)
        .arg(&base)
        .arg(&file)
        .output()
        .expect("run dng_validate");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    if !out.status.success() {
        return Err(text);
    }
    std::fs::read(base.with_extension("tif")).map_err(|e| format!("no tif: {e}\n{text}"))
}

/// The SDK's stage 3 of `bytes`: width, height, samples per pixel, samples.
fn stage3(binary: &Path, bytes: &[u8]) -> Result<(usize, usize, usize, Vec<u16>), String> {
    let tif = run_sdk(binary, &["-3"], bytes)?;
    let tiff = Tiff::new(&tif).expect("a tiff");
    Ok(tiff.uncompressed_u16(tiff.ifd0()))
}

/// Worst and mean error of the green plane against the scene, 8 pixels in from every edge.
fn scene_error(w: usize, h: usize, spp: usize, samples: &[u16]) -> (f64, f64) {
    let (mut worst, mut sum, mut n) = (0.0f64, 0.0f64, 0.0f64);
    for y in 8..h.saturating_sub(8) {
        for x in 8..w.saturating_sub(8) {
            let got = f64::from(samples[(y * w + x) * spp + 1]) / 65_535.0;
            let e = (got - scene(x as f64 + 0.5, y as f64 + 0.5)).abs();
            worst = worst.max(e);
            sum += e;
            n += 1.0;
        }
    }
    (worst, sum / n.max(1.0))
}

#[test]
fn the_sdk_renders_the_scene_of_a_staggered_file() {
    let Some(binary) = dng_validate() else { return };
    println!(
        "layout, scale: the SDK's stage 3 size and its error against the scene (units of white):"
    );
    for (layout, scale) in [
        (1u8, [1.0, 1.0]),
        (2, [1.0, 2.0]),
        (3, [1.0, 2.0]),
        (4, [2.0, 1.0]),
        (5, [2.0, 1.0]),
    ] {
        let shifts = Shifts::of_layout(layout).expect("a layout");
        let file = staggered_file(layout, scale, shifts);
        let (w, h, spp, samples) = match stage3(&binary, &file) {
            Ok(r) => r,
            Err(text) => {
                println!("layout {layout}: dng_validate refused it:\n{text}");
                continue;
            }
        };
        assert_eq!(
            (w, h),
            stage3_size(layout),
            "layout {layout}: the SDK's stage 3 doubles the shifted axis of layouts 2 to 5 and \
             never applies DefaultScale"
        );
        let (worst, mean) = scene_error(w, h, spp, &samples);
        println!(
            "layout {layout}, scale {} x {}: {w} x {h} ({spp} samples); worst {worst:.2e} mean {mean:.2e}",
            scale[0], scale[1]
        );
    }
}

/// Layouts 6 to 9 at scale 1: the SDK's stage 3 reads them as `Shifts::of_layout` does. Measured
/// worst errors against the scene: 7.0e-4 (mean 1.9e-4) with our reading on each of 6, 7, 8 and 9;
/// 5.6e-3 with the file stored rectangular, about 8 times more.
#[test]
fn the_sdk_reads_layouts_6_to_9_as_we_do() {
    let Some(binary) = dng_validate() else { return };
    for layout in 6u8..=9 {
        let mut worsts = [0.0f64; 2];
        for (i, (name, shifts)) in [
            ("our reading", Shifts::of_layout(layout).expect("a layout")),
            ("unshifted storage", Shifts::NONE),
        ]
        .into_iter()
        .enumerate()
        {
            let file = staggered_file(layout, [1.0, 1.0], shifts);
            let (w, h, spp, samples) =
                stage3(&binary, &file).expect("the SDK reads layouts 6 to 9");
            assert_eq!(
                (w, h),
                (W, H),
                "layout {layout}: stage 3 keeps the stored size"
            );
            let (worst, mean) = scene_error(w, h, spp, &samples);
            println!("layout {layout}, {name}: worst {worst:.2e} mean {mean:.2e}");
            worsts[i] = worst;
        }
        assert!(
            worsts[0] < worsts[1] / 3.0,
            "layout {layout}: our reading {:e} is not a third of the unshifted {:e}",
            worsts[0],
            worsts[1]
        );
    }
}

/// The SDK's final render (`-16 -tif`) applies `DefaultScale`; its size equals ours.
#[test]
fn the_sdk_final_render_has_our_size() {
    let Some(binary) = dng_validate() else { return };
    for (layout, scale) in [
        (1u8, [1.0, 1.0]),
        (2, [1.0, 2.0]),
        (3, [1.0, 2.0]),
        (4, [2.0, 1.0]),
        (5, [2.0, 1.0]),
        (6, [1.0, 1.0]),
        (7, [1.0, 1.0]),
        (8, [1.0, 1.0]),
        (9, [1.0, 1.0]),
        (2, [1.0, 1.0]),
        (6, [2.0, 2.0]),
        (9, [2.0, 1.0]),
    ] {
        let file = staggered_file(layout, scale, Shifts::NONE);
        let tif = run_sdk(&binary, &["-16", "-tif"], &file).expect("the SDK renders the file");
        let tiff = Tiff::new(&tif).expect("a tiff");
        let ifd = tiff.ifd0();
        let sdk = (
            tiff.uint(ifd, 256).expect("width") as usize,
            tiff.uint(ifd, 257).expect("height") as usize,
        );
        let raw = decode_bytes(&file, &DecodeOptions::default()).expect("decodes");
        let ours = meta_image_size(&raw.meta);
        println!(
            "final render, layout {layout}, scale {} x {}: SDK {} x {}, ours {} x {}",
            scale[0], scale[1], sdk.0, sdk.1, ours.0, ours.1
        );
        assert_eq!(
            sdk, ours,
            "layout {layout}, scale {scale:?}: the final size"
        );
    }
}
