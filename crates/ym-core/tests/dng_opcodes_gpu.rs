//! A DNG with opcodes on the device (`docs/38-dng-input.md` section 28, task DN-10, G16): the raw
//! chain runs lists 1 to 3, `GainMap`, `FixVignetteRadial` and a lens warp with lateral CA on the
//! graphics card like it runs any other photo, with no CPU fallback and no note, and the picture
//! agrees with the CPU's.
//!
//! What is asserted (a 700 x 520 mosaic, tiles of 256 px):
//!
//! * the render reports one device range `R1..R9` on the device and no note about the opcodes;
//! * the device picture and the CPU picture differ by at most [`WORST`] in display-linear light and
//!   by at most [`MEAN`] on average (the bounds are stated below with their reasons);
//! * a render in tiles of 256 px and the render in one tile of the whole frame are bit-identical (the
//!   tiles of the chain are exact, every stage reads its context from the frame's coordinates).
//!
//! Skipped, loudly, when no adapter opens, unless `YM_REQUIRE_GPU=1`.

mod common;

use std::io::Write as _;
use std::sync::Arc;

use common::{base_env, settle};
use ym_color::display::OutputTarget;
use ym_core::app::gpu::GpuStages;
use ym_core::pipeline::{
    ComputeDevice, FrameOptions, FullImage, FullRequest, FullTarget, NeutralOnly, PhotoSource,
    RenderOptions, Renderer, ViewportRect, ViewportState,
};
use ym_core::session::{OpenOptions, Session};
use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
use ym_gpu::queue::CancelToken;
use ym_raw::testgen::dng::{AreaSpec, DngBuilder, DngCfa, Opcode};

const W: u32 = 700;
const H: u32 = 520;

/// The largest difference between the device's picture and the CPU's, in display-linear light
/// (measured on lavapipe: 4.4e-4 worst, 3.2e-7 mean, with every opcode kind on).
///
/// The kernels of the opcode stages agree with their CPU references to 2e-5 of white
/// (`tests/gpu_opcode.rs`); what follows them (the demosaic's tie flips, the colour stages) moves a
/// few samples by a few 1e-4 (`render_gpu.rs` allows 2e-3 for the same chain with no opcodes). The
/// bound is that one, because the opcodes add their own 2e-5 and nothing else.
const WORST: f64 = 2e-3;
/// The mean difference: the chain with no opcodes measures 3e-8; the warp's resample on the device
/// is f32 against the CPU's f64 positions (a few 1e-5 of a pixel), so the bound is 1e-5.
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
                "\n* GPU TESTS SKIPPED in dng_opcodes_gpu: {e}\n"
            );
            None
        }
    }
}

/// A smooth scene in codes (black 0, white 65535), the mosaic of a gently lit wall.
fn samples() -> Vec<f64> {
    let (w, h) = (W as usize, H as usize);
    let mut v = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f64 / w as f64, y as f64 / h as f64);
            let c = [0.55, 0.8, 0.45][(x & 1) + (y & 1)];
            let lum = 0.22 + 0.18 * (fx * 5.0).sin() * (fy * 3.0).cos() + 0.12 * fx;
            v.push((lum * c * 65535.0).clamp(0.0, 65000.0).round());
        }
    }
    v
}

fn builder() -> DngBuilder {
    let whole = AreaSpec::whole(W, H, 1);
    let k = |a: f64| [a, 0.02, 0.004, 0.0, 0.0, 0.0];
    DngBuilder::cfa(W, H, DngCfa::bayer("RGGB"))
        .samples(samples())
        // List 1: before the linearisation, a per-column offset.
        .opcodes(
            1,
            vec![Opcode::DeltaPerColumn {
                area: whole,
                deltas: (0..W).map(|i| 0.001 * ((i % 4) as f32 - 1.5)).collect(),
            }],
        )
        // List 2: a gain map and the radial vignette fix.
        .opcodes(
            2,
            vec![
                Opcode::GainMap {
                    area: whole,
                    points: [3, 4],
                    spacing: [0.5, 1.0 / 3.0],
                    origin: [0.0, 0.0],
                    map_planes: 1,
                    gains: (0..12).map(|i| 0.9 + 0.02 * (i % 7) as f32).collect(),
                },
                Opcode::FixVignetteRadial {
                    k: [0.2, -0.05, 0.02, 0.0, 0.0],
                    center: [0.5, 0.5],
                },
            ],
        )
        // List 3: a warp with a lateral CA (red and blue planes differ from green) and a scale
        // per row after the demosaic.
        .opcodes(
            3,
            vec![
                Opcode::ScalePerRow {
                    area: AreaSpec::whole(W, H, 3),
                    scales: (0..H).map(|i| 0.98 + 0.004 * (i % 6) as f32).collect(),
                },
                Opcode::FixVignetteRadial {
                    k: [0.05, 0.0, 0.0, 0.0, 0.0],
                    center: [0.5, 0.5],
                },
                Opcode::WarpRectilinear {
                    planes: vec![k(1.0006), k(1.0), k(0.9994)],
                    center: [0.5, 0.5],
                },
            ],
        )
}

fn source(dir: &std::path::Path) -> PhotoSource {
    source_of(dir, &builder())
}

fn source_of(dir: &std::path::Path, b: &DngBuilder) -> PhotoSource {
    let path = dir.join("opcodes.dng");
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
fn a_dng_with_opcodes_renders_on_the_device_and_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("ym-dn10-gpu-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let src = source(&dir);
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
    // The one note a render of these tests carries is the missing demosaic model's; none says the
    // processor ran something for the graphics card, or that a correction is not applied.
    assert!(
        dev.report.notes.iter().all(|n| n.contains("demosaic")),
        "{:?}",
        dev.report.notes
    );
    assert!(dev.report.runs.tiles >= 6, "{}", dev.report.runs.tiles);
    let (worst, mean) = difference(&cpu.rgb, &dev.rgb);
    eprintln!("[dn10] device against CPU: worst {worst:e}, mean {mean:e}");
    assert!(worst < WORST && mean < MEAN, "{worst:e} {mean:e}");

    // Tiles equal the frame: one tile as large as the picture.
    let whole = render(&renderer(Some(Arc::clone(&gpu)), 4096), &src);
    assert_eq!(whole.report.runs.tiles, 1);
    let (tw, tm) = difference(&dev.rgb, &whole.rgb);
    eprintln!("[dn10] tiles against the whole frame: worst {tw:e}, mean {tm:e}");
    assert!(dev.rgb == whole.rgb, "worst {tw:e}");

    // The fit view (the reduced path): the device makes it from the resident raw words with the
    // list 2 opcodes, the list 3 vignetting and the warp, like the CPU's `reduced_bayer`. The other
    // list 3 operations are left out of both (see `docs/38` section 28).
    let (cpu_r, dev_r) = (renderer(None, 256), renderer(Some(Arc::clone(&gpu)), 256));
    let st = ViewportState::new(ViewportRect::cell(300.0, 220.0, 1.0));
    let cancel = CancelToken::new();
    let a = cpu_r
        .viewport_frame(&src, &st, &FrameOptions::default(), &cancel)
        .expect("cpu fit");
    let b = dev_r
        .viewport_frame(&src, &st, &FrameOptions::default(), &cancel)
        .expect("device fit");
    assert!(a.report.scale > 1, "the fit view is a reduced one");
    assert_eq!(b.report.device, ComputeDevice::Gpu, "{:?}", b.report.notes);
    assert_eq!((a.width, a.height), (b.width, b.height));
    let (mut worst, mut sum) = (0u8, 0u64);
    for (x, y) in a.rgba.iter().zip(&b.rgba) {
        let d = x.abs_diff(*y);
        worst = worst.max(d);
        sum += u64::from(d);
    }
    let mean = sum as f64 / a.rgba.len() as f64;
    eprintln!("[dn10] fit view, device against CPU: worst {worst} codes, mean {mean:e}");
    // As `render_gpu.rs` allows for the same view of a photo with no opcodes.
    assert!(worst <= 2 && mean < 0.25, "{worst} {mean}");
}

/// A 6 by 6 X-Trans mosaic (method G's path, no 2 by 2 stages) with a list 2 `GainMap` and a list 3
/// warp whose red and blue planes differ from green, with and without the opcodes.
fn xtrans(opcodes: bool) -> DngBuilder {
    let (w, h) = (600u32, 504u32);
    let mut v = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (f64::from(x) / f64::from(w), f64::from(y) / f64::from(h));
            let lum = 0.25 + 0.15 * (fx * 4.0).sin() * (fy * 3.0).cos() + 0.1 * fx;
            v.push((lum * 0.7 * 65535.0).round());
        }
    }
    let b = DngBuilder::cfa(w, h, DngCfa::xtrans()).samples(v);
    if !opcodes {
        return b;
    }
    let k = |a: f64| [a, 0.02, 0.004, 0.0, 0.0, 0.0];
    b.opcodes(
        2,
        vec![Opcode::GainMap {
            area: AreaSpec::whole(w, h, 1),
            points: [3, 4],
            spacing: [0.5, 1.0 / 3.0],
            origin: [0.0, 0.0],
            map_planes: 1,
            gains: (0..12).map(|i| 0.8 + 0.03 * (i % 7) as f32).collect(),
        }],
    )
    .opcodes(
        3,
        vec![Opcode::WarpRectilinear {
            planes: vec![k(1.0008), k(1.0), k(0.9992)],
            center: [0.5, 0.5],
        }],
    )
}

#[test]
fn opcodes_apply_on_an_x_trans_mosaic_and_the_device_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("ym-dn10-xt-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let (with, without) = (
        source_of(&dir, &xtrans(true)),
        source_of(&dir, &xtrans(false)),
    );
    let _ = std::fs::remove_dir_all(&dir);

    let cpu = render(&renderer(None, 256), &with);
    let dev = render(&renderer(Some(Arc::clone(&gpu)), 256), &with);
    let plain = render(&renderer(None, 256), &without);
    assert_eq!((cpu.width, cpu.height), (dev.width, dev.height));
    // The warp changes the size (the auto crop) and the gain map the values: the opcodes are not
    // dropped.
    assert!(
        (cpu.width, cpu.height) != (plain.width, plain.height)
            || difference(&cpu.rgb, &plain.rgb).0 > 1e-2,
        "the opcodes did not change the render"
    );
    let avg = |v: &[f32]| v.iter().map(|&x| f64::from(x)).sum::<f64>() / v.len() as f64;
    // The map's gains average 0.9: the picture is darker than the plain one by about a tenth.
    eprintln!(
        "[dn10] x-trans: mean plain {} with opcodes {}; sizes {}x{} / {}x{}",
        avg(&plain.rgb),
        avg(&cpu.rgb),
        plain.width,
        plain.height,
        cpu.width,
        cpu.height
    );
    assert!(avg(&cpu.rgb) < 0.97 * avg(&plain.rgb));
    assert!(
        dev.report.runs.device_groups >= 1,
        "method G ran on the device"
    );
    let (worst, mean) = difference(&cpu.rgb, &dev.rgb);
    eprintln!("[dn10] x-trans: device against CPU: worst {worst:e}, mean {mean:e}");
    // Method G's device kernel against its CPU reference is the only difference (the opcodes and the
    // warp run on the host in both): measured 5.1e-7 worst and 4.9e-8 mean; the bound is the 2e-5 of
    // the opcode kernels' gate (G16).
    assert!(worst < 2e-5 && mean < 1e-6, "{worst:e} {mean:e}");
}
