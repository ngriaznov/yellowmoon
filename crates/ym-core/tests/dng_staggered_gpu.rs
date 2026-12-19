//! Staggered layouts and `DefaultScale` on the device (`docs/38-dng-input.md` section 31, task
//! DN-11, G16): the whole chain, with R9 resampling to the scaled and shifted grid, runs on the
//! graphics card with no CPU fallback and no note, agrees with the CPU, and a render in tiles of
//! 256 px is bit-identical to the render in one tile. The fit view (k > 1) is checked the same way.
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
use ym_raw::testgen::dng::{DngBuilder, DngCfa};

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
                "\n* GPU TESTS SKIPPED in dng_staggered_gpu: {e}\n"
            );
            None
        }
    }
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

const W: u32 = 640;
const H: u32 = 480;

/// A smooth mosaic in codes (black 0, white 65535).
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

fn file(layout: u8, scale: [f64; 2], orientation: Option<u16>) -> DngBuilder {
    let mut b = DngBuilder::cfa(W, H, DngCfa::bayer("RGGB").with_layout(layout)).samples(samples());
    b.default_scale = Some(scale);
    b.orientation = orientation;
    b
}

#[test]
fn staggered_and_scaled_files_render_on_the_device_like_on_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("ym-dn11-gpu-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    // A honeycomb with its usual scale, a rotated one with a plain non-square scale, and a
    // rectangular file with a scale alone.
    let cases = [
        ("layout 2, 1 x 2", 2u8, [1.0, 2.0], None),
        ("layout 4, 2 x 1, rotated", 4, [2.0, 1.0], Some(6u16)),
        ("layout 7, 1 x 1", 7, [1.0, 1.0], None),
        ("layout 1, 3/2 x 5/7, rotated", 1, [1.5, 5.0 / 7.0], Some(8)),
    ];
    for (name, layout, scale, orientation) in cases {
        let src = source_of(&dir, "s.dng", &file(layout, scale, orientation));
        let cpu = render(&renderer(None, 256), &src);
        let dev = render(&renderer(Some(Arc::clone(&gpu)), 256), &src);
        assert_eq!((cpu.width, cpu.height), (dev.width, dev.height), "{name}");
        let swap = matches!(orientation, Some(5..=8));
        let (sx, sy) = (scale[0], scale[1]);
        let (ew, eh) = (
            (f64::from(W) * sx).round() as u32,
            (f64::from(H) * sy).round() as u32,
        );
        let (ew, eh) = if swap { (eh, ew) } else { (ew, eh) };
        let (ew, eh) = (ew as usize, eh as usize);
        // The auto crop may trim the frame; only the shape of the scaled array is asserted.
        assert!(
            cpu.width <= ew && cpu.height <= eh && cpu.width * 10 >= ew * 8,
            "{name}: {}x{} against {ew}x{eh}",
            cpu.width,
            cpu.height
        );
        // Method G (any layout but the 2 by 2 Bayer's own) runs as one device group with R9.
        let on_device = dev.report.runs.device_groups >= 1
            || dev
                .report
                .ranges
                .iter()
                .any(|r| r.device == ComputeDevice::Gpu);
        assert!(
            on_device,
            "{name}: nothing ran on the device: {:?}",
            dev.report.notes
        );
        assert!(
            dev.report.notes.iter().all(|n| n.contains("demosaic")),
            "{name}: {:?}",
            dev.report.notes
        );
        let (worst, mean) = difference(&cpu.rgb, &dev.rgb);
        eprintln!(
            "[dn11] {name}: {}x{}, device against CPU worst {worst:e} mean {mean:e}",
            cpu.width, cpu.height
        );
        assert!(worst < 2e-3 && mean < 1e-5, "{name}: {worst:e} {mean:e}");

        let whole = render(&renderer(Some(Arc::clone(&gpu)), 4096), &src);
        assert!(dev.rgb == whole.rgb, "{name}: tiles differ from the frame");

        // The fit view (the frame is the cell's; the picture inside it has the scaled shape, see
        // dng_staggered.rs for the sizes): the device against the CPU.
        let st = ViewportState::new(ViewportRect::cell(300.0, 220.0, 1.0));
        let cancel = CancelToken::new();
        let a = renderer(None, 256)
            .viewport_frame(&src, &st, &FrameOptions::default(), &cancel)
            .expect("cpu fit");
        let b = renderer(Some(Arc::clone(&gpu)), 256)
            .viewport_frame(&src, &st, &FrameOptions::default(), &cancel)
            .expect("device fit");
        assert_eq!((a.width, a.height), (b.width, b.height), "{name}: fit size");
        let (mut w8, mut sum) = (0u8, 0u64);
        for (x, y) in a.rgba.iter().zip(&b.rgba) {
            let d = x.abs_diff(*y);
            w8 = w8.max(d);
            sum += u64::from(d);
        }
        let m8 = sum as f64 / a.rgba.len() as f64;
        eprintln!(
            "[dn11] {name}: fit view {}x{} (k {}), worst {w8} codes mean {m8:e}",
            a.width, a.height, a.report.scale
        );
        assert!(w8 <= 2 && m8 < 0.25, "{name}: {w8} {m8}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
