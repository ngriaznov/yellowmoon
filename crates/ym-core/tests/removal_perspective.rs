//! A healed mark where a perspective correction shrinks the photo leaves no trace (`docs/40-perspective.md`
//! section 2.6, PC-14): the sampler's filter is widened there, so the mark reaches further into its
//! surroundings, and the hole is widened by as much.
//!
//! The analyses come from a fake field, so no weights are needed. The device's part needs `WGPU_BACKEND=vulkan`
//! and Mesa lavapipe; `YM_REQUIRE_GPU=1` makes their absence a failure.

// Test arithmetic on small synthetic pictures.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use serde_json::json;
use ym_color::display::OutputTarget;
use ym_core::pipeline::geometry::Geometry;
use ym_core::pipeline::perspective::{Correction, focal_diagonals};
use ym_core::pipeline::{
    FrameOptions, FullRequest, FullTarget, MapFrom, NeutralOnly, PhotoSource, RemovalAnalyser,
    RenderOptions, Renderer, ViewportMode, ViewportRect, ViewportState,
};
use ym_core::settings::{Crop, CropAspect, DevelopSettings, NormRect, Perspective};
use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
use ym_gpu::queue::CancelToken;
use ym_removal::analysis::TestField;

const MODEL: &str = "ILCE-7RM4";
const SIZE: (u32, u32) = (1200, 800);
/// Where the mark is, fractions of the photo: near a corner, which a correction shrinks.
const AT: [f64; 2] = [0.08, 0.1];
/// The spot's radius as a fraction of the long edge, and the mark's in pixels: the mark nearly fills the spot, so that a filter which
/// reaches further than the hole allows for shows it.
const SPOT: f64 = 0.02;
const MARK_PX: f64 = SPOT * SIZE.0 as f64 - 2.5;
const CAMERA_SCALE: f64 = 1.007_94;

/// A flat grey photo, with or without a black mark at [`AT`].
fn photo(marked: bool) -> Developed {
    let mut scene = Scene::new(
        SIZE.0,
        SIZE.1,
        light("sony-ilce-7rm4", 5000.0),
        Layout::Uniform,
        0.5,
    );
    scene.seed = 9;
    let mut mosaic = scene.mosaic();
    if marked {
        // The render shows the mosaic larger about its middle by the camera's own scale, so the mark is painted
        // that much nearer the middle to come out at [`AT`].
        let (w, h) = (f64::from(SIZE.0), f64::from(SIZE.1));
        let (cx, cy) = (
            w * (0.5 + (AT[0] - 0.5) / CAMERA_SCALE),
            h * (0.5 + (AT[1] - 0.5) / CAMERA_SCALE),
        );
        for y in 0..SIZE.1 {
            for x in 0..SIZE.0 {
                if (f64::from(x) + 0.5 - cx).hypot(f64::from(y) + 0.5 - cy) < MARK_PX {
                    let i = (y * SIZE.0 + x) as usize;
                    mosaic[i] = 512 + (mosaic[i] - 512.min(mosaic[i])) / 8;
                }
            }
        }
    }
    let dir = tempfile::tempdir().expect("temp dir");
    // A wide lens, whose upright correction shrinks the far edge by a lot.
    scene
        .builder(MODEL)
        .focal_length(90, 10)
        .write_to(&dir.path().join("DSC00001.ARW"), &mosaic)
        .expect("write the synthetic ARW");
    Developed::open(dir)
}

/// One heal on the mark, the tightest edge, no output sharpening (its overshoot would add to the trace);
/// with the crop canvas whole.
fn healed(d: &Developed, perspective: Option<Perspective>) -> PhotoSource {
    let removal = json!({ "id": 2, "kind": "removal", "pos": [2, 0.0], "removals": [
        { "id": 1, "method": "heal", "edge": 0,
          "select": { "kind": "spot", "center": AT, "radius": SPOT } } ] });
    let port = |from: serde_json::Value, to: serde_json::Value| json!({ "from": { "node": from, "port": "picture" }, "to": { "node": to, "port": "picture" } });
    let document = json!({ "nodes": {
        "items": [{ "id": 1 }, removal], "links": [port(json!("input"), json!(1)), port(json!(1), json!(2)), port(json!(2), json!("output"))] } });
    let mut s = serde_json::from_value::<DevelopSettings>(document)
        .expect("a document")
        .validated()
        .expect("a valid graph")
        .0;
    *s.input_mut() = d.source().settings.input().clone();
    s.input_mut().crop = Some(Crop {
        rect: NormRect::FULL,
        angle_deg: 0.0,
        aspect: CropAspect::Free,
        auto: false,
        perspective,
    });
    s.output_mut().output_sharpening = 0.0;
    d.source().with_settings(s)
}

fn renderer(gpu: Option<Arc<Gpu>>) -> Renderer {
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            removal_analyser: Some(RemovalAnalyser::fake(Arc::new(TestField::constant([
                0, 120,
            ])))),
            data_root: Some(data_root()),
            gpu,
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

/// Waits for the worker to make the removal.
fn settle(r: &Renderer, src: &PhotoSource) {
    let _ = r.removals_viewer(src).expect("views");
    let end = Instant::now() + Duration::from_secs(60);
    while r.removal_worker_alive(src.id) {
        assert!(Instant::now() < end, "the removal worker");
        std::thread::sleep(Duration::from_millis(10));
    }
    let set = r.removals_viewer(src).expect("views");
    assert!(
        set.views.iter().all(|v| v.analysis.is_some() && !v.stale),
        "the removal is ready"
    );
}

/// The correction that widens the filter by `target` at the mark, and that widening.
fn correction_for(d: &Developed, target: f64) -> (Perspective, f64) {
    let src = d.source();
    let focal = focal_diagonals(&src.raw.meta, src.sensor.as_ref());
    let widening = |p: &Perspective| {
        let mut g = Geometry::camera_only(1);
        g = g.with_correction(Some(Correction::new(
            p.vertical_deg,
            p.horizontal_deg,
            p.amount,
            p.aspect,
            focal,
        )));
        let size = (SIZE.0 as usize, SIZE.1 as usize);
        let grid = g.grid(size, g.output_size(size.0, size.1)).sampler_grid();
        let canvas = (AT[0] * grid.canvas.0, AT[1] * grid.canvas.1);
        let (x, y) = grid.output_of_canvas(canvas.0, canvas.1).expect("a place");
        let r = grid.widening(x, y);
        r[0].max(r[1])
    };
    let mut best: Option<(Perspective, f64)> = None;
    for (aspect, horizontal) in [
        (0.0, 0.0),
        (0.0, 30.0),
        (0.0, -30.0),
        (100.0, -30.0),
        (-100.0, -30.0),
        (100.0, 30.0),
        (-100.0, 30.0),
    ] {
        for sign in [1.0, -1.0] {
            for k in 0..=600 {
                let p = Perspective {
                    vertical_deg: sign * f64::from(k) * 0.05,
                    horizontal_deg: horizontal,
                    amount: 110.0,
                    aspect,
                    lines: Vec::new().into(),
                };
                let r = widening(&p);
                if best.is_none_or(|(_, b)| (r - target).abs() < (b - target).abs()) {
                    best = Some((p, r));
                }
            }
        }
    }
    best.expect("a correction")
}

/// The largest difference of the 3 x 3 means of two pictures within `reach` of `at`, 8-bit codes.
fn trace(a: &[f64], b: &[f64], width: usize, at: (f64, f64), reach: f64) -> f64 {
    let height = a.len() / width;
    let mut worst = 0.0f64;
    let (x0, y0) = ((at.0 - reach) as usize, (at.1 - reach) as usize);
    for y in y0.max(1)..((at.1 + reach) as usize).min(height - 1) {
        for x in x0.max(1)..((at.0 + reach) as usize).min(width - 1) {
            let mut sum = 0.0;
            for j in y - 1..=y + 1 {
                for i in x - 1..=x + 1 {
                    sum += a[j * width + i] - b[j * width + i];
                }
            }
            worst = worst.max((sum / 9.0).abs());
        }
    }
    worst
}

/// The green of an export and of a 100 % view that has the mark in its middle, and the mark's place in each.
fn pictures(r: &Renderer, src: &PhotoSource) -> [(Vec<f64>, usize, (f64, f64)); 2] {
    let cancel = CancelToken::new();
    let full = r
        .render_full(
            src,
            &FullRequest {
                target: FullTarget::DisplayLinear(OutputTarget::Srgb),
            },
            &cancel,
        )
        .expect("render");
    let code = |v: f32| f64::from(v.max(0.0)).powf(1.0 / 2.2) * 255.0;
    let export: Vec<f64> = full.rgb.chunks(3).map(|p| code(p[1])).collect();
    let whole = ViewportState::new(ViewportRect::cell(
        full.width as f64,
        full.height as f64,
        1.0,
    ));
    let there = r
        .map_points(src, &whole, MapFrom::Photo, &[AT], &cancel)
        .expect("mapped")[0]
        .expect("a point");
    let mut state = ViewportState::new(ViewportRect::cell(160.0, 160.0, 1.0));
    state.mode = ViewportMode::Percent { value: 100.0 };
    state.centre = [there[0] / full.width as f64, there[1] / full.height as f64];
    let frame = r
        .viewport_frame(src, &state, &FrameOptions::default(), &cancel)
        .expect("frame");
    let view: Vec<f64> = frame.rgba.chunks(4).map(|p| f64::from(p[1])).collect();
    [
        (export, full.width, (there[0], there[1])),
        (view, frame.width, (80.0, 80.0)),
    ]
}

#[test]
fn a_healed_mark_leaves_no_trace_where_the_correction_shrinks_the_photo() {
    let gpu = match Gpu::start(GpuConfig::default()) {
        Ok(gpu) => Some(Arc::new(gpu)),
        Err(e) => {
            assert!(!gpu_required_by_env(), "no GPU adapter: {e}");
            eprintln!("device part skipped: {e}");
            None
        }
    };
    let (marked, clean) = (photo(true), photo(false));
    let mut cases = vec![("no correction".to_owned(), None)];
    for target in [1.1, 1.3, 1.8] {
        let (p, r) = correction_for(&marked, target);
        assert!((r - target).abs() < 0.02, "{target}: {r} {p:?}");
        cases.push((format!("shrink {target}"), Some(p)));
    }
    let mut renderers = vec![("host", renderer(None))];
    if let Some(gpu) = gpu {
        renderers.push(("device", renderer(Some(gpu))));
    }
    let reach = MARK_PX + 12.0;
    let mut failed = Vec::new();
    for (device, r) in &renderers {
        for (name, p) in &cases {
            let (a, b) = (healed(&marked, *p), healed(&clean, *p));
            r.navigate(a.id);
            settle(r, &a);
            let a = pictures(r, &a);
            settle(r, &b);
            let b = pictures(r, &b);
            for (k, view) in ["export", "100 % view"].into_iter().enumerate() {
                let t = trace(&a[k].0, &b[k].0, a[k].1, a[k].2, reach);
                eprintln!("{device}, {name}, {view}: trace {t:.2} codes");
                if t > 2.0 {
                    failed.push(format!("{device}, {name}, {view}: {t:.2}"));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
