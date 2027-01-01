//! Every picture the renderer makes carries the perspective correction (`docs/40-perspective.md`
//! section 2.4), with and without a device, and none changes without one.
//!
//! Needs `WGPU_BACKEND=vulkan` and Mesa lavapipe for the device's part; `YM_REQUIRE_GPU=1` makes its
//! absence a failure.

// Test arithmetic on small synthetic pictures.
#![allow(clippy::cast_precision_loss, clippy::float_cmp)]

mod common;

use std::sync::Arc;

use common::*;
use ym_color::display::OutputTarget;
use ym_core::pipeline::perspective::focal_diagonals;
use ym_core::pipeline::{
    FrameOptions, FullImage, FullRequest, FullTarget, MapFrom, NeutralOnly, PhotoSource,
    RenderOptions, Renderer, ViewportRect, ViewportState,
};
use ym_core::settings::{Crop, CropAspect, NormRect, Perspective};
use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
use ym_gpu::queue::CancelToken;

const MODEL: &str = "ILCE-7RM4";
const PROFILE: &str = "sony-ilce-7rm4";
const SIZE: (u32, u32) = (600, 400);

fn developed() -> Developed {
    let scene = Scene::new(
        SIZE.0,
        SIZE.1,
        light(PROFILE, 5000.0),
        Layout::Patchwork,
        0.5,
    )
    .noise(2e-4, 2e-6);
    Developed::new(&scene, MODEL)
}

fn correction(vertical_deg: f64, aspect: f64) -> Perspective {
    Perspective {
        vertical_deg,
        horizontal_deg: 0.0,
        amount: 100.0,
        aspect,
        lines: Vec::new().into(),
    }
}

/// The photo with a frame (a fraction of the crop canvas) and a correction.
fn with(d: &Developed, rect: NormRect, perspective: Option<Perspective>) -> PhotoSource {
    let mut s = d.source().settings.clone();
    s.input_mut().crop = Some(Crop {
        rect,
        angle_deg: 0.0,
        aspect: CropAspect::Free,
        auto: false,
        perspective,
    });
    d.source().with_settings(s)
}

fn export(r: &Renderer, src: &PhotoSource, target: FullTarget) -> FullImage {
    r.render_full(src, &FullRequest { target }, &CancelToken::new())
        .expect("render")
}

const SRGB: FullTarget = FullTarget::DisplayLinear(OutputTarget::Srgb);

#[test]
fn the_export_is_the_frame_of_the_crop_canvas_and_without_a_correction_nothing_changes() {
    let d = developed();
    let r = Renderer::neutral_only().expect("render thread");
    let plain = export(&r, &with(&d, NormRect::FULL, None), SRGB);
    let rest = export(
        &r,
        &with(&d, NormRect::FULL, Some(correction(0.0, 0.0))),
        SRGB,
    );
    assert!(plain.rgb == rest.rgb, "a correction at rest is none");

    let p = correction(15.0, 0.0);
    let src = with(&d, NormRect::FULL, Some(p));
    let canvas = (plain.width as f64, plain.height as f64);
    let focal = focal_diagonals(&src.raw.meta, src.sensor.as_ref());
    let plan = p.correction(focal).plan(canvas).expect("a canvas");
    assert!(plan.factor > 1.05, "{}", plan.factor);
    let full = export(&r, &src, SRGB);
    assert_eq!(
        (full.width, full.height),
        (plan.size.0.round() as usize, plan.size.1.round() as usize)
    );
    // The crop canvas has empty corners (black), the whole uncorrected photo has none.
    let empty = |i: &FullImage| i.rgb.chunks(3).filter(|p| p == &[0.0; 3]).count();
    assert!(empty(&full) > empty(&plain) + 100);

    // The DNG takes the pixels of the same frame.
    let rect = NormRect {
        x: 0.2,
        y: 0.25,
        width: 0.5,
        height: 0.5,
    };
    let src = with(&d, rect, Some(p));
    let (tiff, dng) = (
        export(&r, &src, SRGB),
        export(&r, &src, FullTarget::DngLinearAwg4),
    );
    assert_eq!((dng.width, dng.height), (tiff.width, tiff.height));
    assert_eq!(
        dng.window, None,
        "a corrected frame is baked into the pixels"
    );
    assert_ne!(
        tiff.rgb,
        export(&r, &with(&d, rect, None), SRGB).rgb,
        "the correction changes the picture"
    );

    // The view is made of the same crop canvas, and a correction is a new key: back and forth.
    let state = ViewportState::new(ViewportRect::cell(150.0, 100.0, 1.0));
    let frame = |src: &PhotoSource| {
        r.viewport_frame(src, &state, &FrameOptions::default(), &CancelToken::new())
            .expect("frame")
            .rgba
    };
    let (a, b) = (with(&d, rect, None), with(&d, rect, Some(p)));
    let (first_a, first_b) = (frame(&a), frame(&b));
    assert_ne!(first_a, first_b);
    assert_eq!(frame(&a), first_a);
    assert_eq!(frame(&b), first_b);
}

#[test]
fn points_mapped_to_the_view_and_back_go_through_the_correction() {
    let d = developed();
    let r = Renderer::neutral_only().expect("render thread");
    let src = with(&d, NormRect::FULL, Some(correction(20.0, 10.0)));
    let state = ViewportState::new(ViewportRect::cell(600.0, 400.0, 1.0));
    let cancel = CancelToken::new();
    let points = [[0.3, 0.2], [0.7, 0.8], [0.5, 0.5]];
    let there = r
        .map_points(&src, &state, MapFrom::Photo, &points, &cancel)
        .expect("mapped");
    let there: Vec<[f64; 2]> = there.into_iter().map(|p| p.expect("a point")).collect();
    let plain = r
        .map_points(
            &with(&d, NormRect::FULL, None),
            &state,
            MapFrom::Photo,
            &points,
            &cancel,
        )
        .expect("mapped");
    assert!((there[0][0] - plain[0].expect("a point")[0]).abs() > 5.0);
    let back = r
        .map_points(&src, &state, MapFrom::Cell, &there, &cancel)
        .expect("mapped");
    for (a, b) in points.iter().zip(back) {
        let b = b.expect("on the photo");
        assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 1e-6, "{a:?} {b:?}");
    }
}

#[test]
fn with_a_device_the_corrected_picture_is_the_cpus_picture() {
    let gpu = match Gpu::start(GpuConfig {
        poison: true,
        ..GpuConfig::default()
    }) {
        Ok(gpu) => Arc::new(gpu),
        Err(e) => {
            assert!(!gpu_required_by_env(), "no GPU adapter: {e}");
            eprintln!("skipped: {e}");
            return;
        }
    };
    let d = developed();
    let device = Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            gpu: Some(gpu),
            ..RenderOptions::default()
        },
    )
    .expect("render thread");
    let cpu = Renderer::neutral_only().expect("render thread");
    let rect = NormRect {
        x: 0.1,
        y: 0.1,
        width: 0.8,
        height: 0.8,
    };
    let src = with(&d, rect, Some(correction(18.0, 0.0)));
    let (a, b) = (export(&device, &src, SRGB), export(&cpu, &src, SRGB));
    assert_eq!((a.width, a.height), (b.width, b.height));
    let worst = a
        .rgb
        .iter()
        .zip(&b.rgb)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("export under a correction, device against CPU: {worst:.2e}");
    assert!(worst < 2e-3, "{worst}");
    let state = ViewportState::new(ViewportRect::cell(200.0, 130.0, 1.0));
    let frame = |r: &Renderer| {
        r.viewport_frame(&src, &state, &FrameOptions::default(), &CancelToken::new())
            .expect("frame")
            .rgba
    };
    let worst = frame(&device)
        .iter()
        .zip(frame(&cpu))
        .map(|(a, b)| a.abs_diff(b))
        .max()
        .expect("pixels");
    eprintln!("view under a correction, device against CPU: {worst} codes");
    assert!(worst <= 2, "{worst}");
}
