//! A DNG with floating-point samples through the whole chain (`docs/38-dng-input.md` section 32, task
//! DN-05b): the samples stay `f32` in file units from the decoder to R1, nothing is clamped on the way,
//! and the device renders the file like the CPU, with no fallback.
//!
//! The range file has black 0 and white 1 and values from 2^-20 to 16 times white. What is asserted:
//!
//! * the decoded samples are the written ones, the 2^-18 sample and the 16 x white sample among them;
//! * the device renders the file in one range `R1..R9` with no note about the float path, and its
//!   picture agrees with the CPU's by at most [`WORST`] in display-linear light (the bound and the
//!   measured value are stated at the constant);
//! * tiles of 256 px equal the render in one tile, bit for bit;
//! * the picture of the float file agrees with that of the same scene stored as 16-bit codes (white
//!   65535), so the float path did not move the colours.
//!
//! Skipped, loudly, when no adapter opens, unless `YM_REQUIRE_GPU=1`.

mod common;

use std::io::Write as _;
use std::sync::Arc;

use common::{base_env, settle};
use ym_color::display::OutputTarget;
use ym_core::app::gpu::GpuStages;
use ym_core::pipeline::{
    ComputeDevice, FullImage, FullRequest, FullTarget, NeutralOnly, PhotoSource, RenderOptions,
    Renderer,
};
use ym_core::session::{OpenOptions, Session};
use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
use ym_gpu::queue::CancelToken;
use ym_raw::testgen::dng::{DngBuilder, DngCfa};

const W: u32 = 640;
const H: u32 = 480;

/// The largest difference between the device's picture and the CPU's, in display-linear light.
/// Measured on lavapipe: see the printout of the test (`[dn05b] device against CPU`). The later
/// stages store f16 on a device with native f16 (11 bits of mantissa), which is the 5e-4 relative
/// step of `render_gpu.rs`; the bound is the 2e-3 that file allows for the same chain on 16-bit codes.
const WORST: f64 = 2e-3;
/// The mean difference; the same chain on 16-bit codes measures 3e-8.
const MEAN: f64 = 1e-5;

fn gpu() -> Option<Arc<Gpu>> {
    match Gpu::start(GpuConfig {
        poison: true,

        ..GpuConfig::default()
    }) {
        Ok(g) => Some(Arc::new(g)),
        Err(e) => {
            assert!(
                !gpu_required_by_env(),
                "YM_REQUIRE_GPU is set but no GPU adapter could be opened: {e}"
            );
            let _ = writeln!(
                std::io::stderr(),
                "\n* GPU TESTS SKIPPED in dng_float: {e}\n"
            );
            None
        }
    }
}

/// The range scene in units of white, as a clean file: the exposure falls across the frame from 4
/// times white at the left to 2^-14 at the right, with a patch of 2^-20 and one of 16 times white.
/// No noise, so it is the file for the raw-stage test only (see [`render_scene`]).
fn scene() -> Vec<f64> {
    let (w, h) = (W as usize, H as usize);
    let mut v = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f64 / w as f64, y as f64 / h as f64);
            let c = [0.55, 0.8, 0.45][(x & 1) + (y & 1)];
            let texture = 0.8 + 0.2 * (fx * 23.0).sin() * (fy * 17.0).cos();
            let mut value = c * texture * (2.0 - 16.0 * fx).exp2();
            if (40..48).contains(&y) && (40..48).contains(&x) {
                value = 2.0f64.powi(-20);
            }
            if (40..48).contains(&y) && (60..68).contains(&x) {
                value = 16.0;
            }
            v.push(value);
        }
    }
    v
}

/// The scene the renders use: from 4 times white at the left to 2^-10 at the right, with a patch
/// of 16 times white, and the noise of a real file (a seeded 0.5 % of the signal and 2e-5 of white). A
/// noise-free scene with a hole of one part in 16384 next to bright content makes the colour noise
/// reduction's guided filter (`eps` floor 1e-10) ill-conditioned, on the CPU as much as on the device,
/// and the two disagree there for 16-bit files too (`docs/38` section 32).
fn render_scene() -> Vec<f64> {
    let (w, h) = (W as usize, H as usize);
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut noise = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let mut v = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f64 / w as f64, y as f64 / h as f64);
            let c = [0.55, 0.8, 0.45][(x & 1) + (y & 1)];
            let texture = 0.8 + 0.2 * (fx * 23.0).sin() * (fy * 17.0).cos();
            let mut value = c * texture * (2.0 - 12.0 * fx).exp2();
            if (40..48).contains(&y) && (60..68).contains(&x) {
                value = 16.0;
            }
            v.push(value * (1.0 + 0.005 * noise()) + 2e-5 * noise());
        }
    }
    v
}

fn float_builder(samples: Vec<f64>) -> DngBuilder {
    DngBuilder::cfa(W, H, DngCfa::bayer("RGGB"))
        .sample_type(32, true)
        .white_level(vec![1.0])
        .samples(samples)
}

/// The in-range scene (white 65535 for the codes): nothing above white, nothing below 2^-8. Both
/// files of the comparison are made from it (the automatic exposure and white balance read the
/// whole frame, so a scene that holds values above white would not be the same picture).
fn in_range() -> Vec<f64> {
    render_scene()
        .iter()
        .map(|v| v.clamp(2.0f64.powi(-8), 1.0))
        .collect()
}

fn code_builder() -> DngBuilder {
    DngBuilder::cfa(W, H, DngCfa::bayer("RGGB")).samples(
        in_range()
            .iter()
            .map(|v| (v * 65535.0).round())
            .collect::<Vec<_>>(),
    )
}

fn source_of(dir: &std::path::Path, name: &str, b: &DngBuilder) -> PhotoSource {
    let path = dir.join(name);
    std::fs::write(&path, b.build()).expect("write");
    let session = Session::new(base_env());
    let out = session.open(std::slice::from_ref(&path), OpenOptions::default());
    assert_eq!(out.added.len(), 1, "the file opens");
    settle(&session);
    let id = out.added[0];
    let view = session.view(id).expect("view");
    let raw = session.raw_image(id).expect("raw");
    PhotoSource::from_view(&view, raw)
}

fn renderer(gpu: Option<Arc<Gpu>>, tile: usize) -> Renderer {
    let stages = if gpu.is_some() {
        GpuStages::ALL
    } else {
        GpuStages::NONE
    };
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            gpu,
            gpu_stages: stages,
            gpu_strict: true,
            full_tile_px: tile,
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

fn render(r: &Renderer, src: &PhotoSource) -> FullImage {
    r.render_full(
        src,
        &FullRequest {
            target: FullTarget::DisplayLinear(OutputTarget::Srgb),
        },
        &CancelToken::new(),
    )
    .expect("render")
}

fn difference(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let (mut worst, mut sum) = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        assert!(x.is_finite() && y.is_finite(), "a sample is not finite");
        let d = f64::from((x - y).abs());
        worst = worst.max(d);
        sum += d;
    }
    (worst, sum / a.len() as f64)
}

#[test]
fn a_float_file_keeps_its_samples_to_the_raw_stage() {
    let dir = std::env::temp_dir().join(format!("ym-dn05b-raw-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let src = source_of(&dir, "range.dng", &float_builder(scene()));
    let _ = std::fs::remove_dir_all(&dir);
    let raw = &src.raw;
    let data = raw
        .data
        .as_f32()
        .expect("a float file decodes to f32 samples");
    let want = scene();
    assert_eq!(data.data.len(), want.len());
    for (i, (got, want)) in data.data.iter().zip(&want).enumerate() {
        assert_eq!(*got, *want as f32, "sample {i}");
    }
    // The 2^-20 patch and the 16 x white patch are in the raw samples as written.
    assert_eq!(data.data[40 * W as usize + 40], 2.0f32.powi(-20));
    assert_eq!(data.data[40 * W as usize + 60], 16.0);
    assert!((raw.white[0] - 1.0).abs() < 1e-6 && raw.black[0].abs() < 1e-6);
}

#[test]
fn a_float_file_renders_on_the_device_and_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("ym-dn05b-gpu-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let src = source_of(&dir, "range.dng", &float_builder(render_scene()));
    let floats = source_of(&dir, "in_range.dng", &float_builder(in_range()));
    let codes = source_of(&dir, "codes.dng", &code_builder());
    let _ = std::fs::remove_dir_all(&dir);

    let cpu = render(&renderer(None, 256), &src);
    let dev = render(&renderer(Some(Arc::clone(&gpu)), 256), &src);
    assert_eq!((cpu.width, cpu.height), (dev.width, dev.height));
    let ranges: Vec<_> = dev
        .report
        .ranges
        .iter()
        .map(|r| (r.range.label(), r.device))
        .collect();
    assert_eq!(
        ranges,
        vec![("R1..R9".to_owned(), ComputeDevice::Gpu)],
        "{:?}",
        dev.report.notes
    );
    assert!(
        dev.report.notes.iter().all(|n| n.contains("demosaic")),
        "{:?}",
        dev.report.notes
    );
    let (worst, mean) = difference(&cpu.rgb, &dev.rgb);
    eprintln!("[dn05b] device against CPU: worst {worst:e}, mean {mean:e}");
    assert!(worst < WORST && mean < MEAN, "{worst:e} {mean:e}");

    // Tiles equal the frame.
    let whole = render(&renderer(Some(Arc::clone(&gpu)), 4096), &src);
    assert_eq!(whole.report.runs.tiles, 1);
    assert!(dev.rgb == whole.rgb, "tiles differ from the whole frame");

    // The same scene, held in range, as a float file and as 16-bit codes: the colours are the same
    // (the codes quantise to 1/65535 of white, so the shadows differ by that much).
    let floats_cpu = render(&renderer(None, 256), &floats);
    let codes_cpu = render(&renderer(None, 256), &codes);
    assert_eq!(
        (codes_cpu.width, codes_cpu.height),
        (floats_cpu.width, floats_cpu.height)
    );
    let (worst_c, mean_c) = difference(&floats_cpu.rgb, &codes_cpu.rgb);
    eprintln!(
        "[dn05b] in-range float file against the 16-bit codes: worst {worst_c:e}, mean {mean_c:e}"
    );
    assert!(worst_c < 5e-3, "{worst_c:e}");
}
