//! The staggered-layout part of G16 (`docs/38-dng-input.md` section 31, task DN-11) against the DNG
//! SDK's own renderer (`dng_validate`, a test oracle only, `tools/dng/build_dng_validate.sh`): a
//! synthetic file of a smooth grey scene, stored at its photosites' physical positions, is given
//! to the SDK, and the SDK's interpolated stage (`-3`) is compared with the scene.
//!
//! Only the sizes are asserted; the numbers are printed (`--nocapture`), because the SDK's reading
//! of the layouts (it resamples the two honeycomb layouts 2 and 3 only, as far as the output
//! shows) is its own. Without `dng_validate` (`$DNG_VALIDATE` or `testdata/dng_sdk/dng_validate`)
//! the test says so and passes, unless `YM_REQUIRE_EXTERNAL_TOOLS` is set.
mod common;

use std::path::{Path, PathBuf};

use common::tiffmini::Tiff;
use ym_raw::testgen::dng::{DngBuilder, DngCfa};

const W: usize = 128;
const H: usize = 96;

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

/// The shift of the stored pixel `(c, r)`, in stored pixels (the specification's words).
fn shift(layout: u8, c: usize, r: usize) -> (f64, f64) {
    let (oc, or) = (c & 1 == 1, r & 1 == 1);
    match layout {
        2 if oc => (0.0, 0.5),
        3 if oc => (0.0, -0.5),
        4 if or => (0.5, 0.0),
        5 if or => (-0.5, 0.0),
        _ => (0.0, 0.0),
    }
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
        let mut v = Vec::with_capacity(W * H);
        for r in 0..H {
            for c in 0..W {
                let (dx, dy) = shift(layout, c, r);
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
        let dir = tempfile::tempdir().expect("a temporary directory");
        let file = dir.path().join("s.dng");
        std::fs::write(&file, b.build()).expect("write");
        let base = dir.path().join("stage");
        let out = std::process::Command::new(&binary)
            .arg("-3")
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
            println!("layout {layout}: dng_validate refused it:\n{text}");
            continue;
        }
        let tif = std::fs::read(base.with_extension("tif")).expect("the stage's tif");
        let tiff = Tiff::new(&tif).expect("a tiff");
        let (w, h, spp, samples) = tiff.uncompressed_u16(tiff.ifd0());
        assert_eq!(
            (w, h),
            (
                (W as f64 * scale[0]) as usize,
                (H as f64 * scale[1]) as usize
            ),
            "layout {layout}: the SDK applies DefaultScale"
        );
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
        println!(
            "layout {layout}, scale {} x {}: {w} x {h} ({spp} samples); worst {worst:.2e} mean {:.2e}",
            scale[0],
            scale[1],
            sum / n.max(1.0)
        );
    }
}
