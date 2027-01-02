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
use serde_json::{Value, json};
use ym_color::display::OutputTarget;
use ym_core::pipeline::geometry::Geometry;
use ym_core::pipeline::perspective::{GuideLine, LineError, LineKind, focal_diagonals};
use ym_core::pipeline::{
    ChromaTap, ComputeDevice, FrameOptions, FullImage, FullRequest, FullTarget, MapFrom,
    NeutralOnly, PhotoSource, RenderOptions, Renderer, ViewportMode, ViewportRect, ViewportState,
};
use ym_core::settings::{
    Crop, CropAspect, DevelopSettings, LensKind, LensSettings, NormRect, Orientation, Perspective,
};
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
    // The linear DNG: its colour stage on the device reads through the device's sampler.
    let (a, b) = (
        export(&device, &src, FullTarget::DngLinearAwg4),
        export(&cpu, &src, FullTarget::DngLinearAwg4),
    );
    let worst = a
        .rgb
        .iter()
        .zip(&b.rgb)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("DNG under a correction, device against CPU: {worst:.2e}");
    // Scene-linear values, a wider range than the display's: the DNG pixels' bound of `render_gpu`. The
    // same photo without a correction measured 3.6e-3 here.
    assert!(worst < 1.4e-2, "{worst}");
    // The fit view, a 100 % view and the magnifier's patch: the device samples them (the host's sampler
    // is not run) and they are the CPU's pictures.
    let fit = ViewportState::new(ViewportRect::cell(200.0, 130.0, 1.0));
    let mut full_size = fit.clone();
    full_size.mode = ViewportMode::Percent { value: 100.0 };
    for (name, state) in [
        ("fit", Some(fit)),
        ("100 %", Some(full_size)),
        ("patch", None),
    ] {
        let frame = |r: &Renderer| {
            match &state {
                Some(s) => r.viewport_frame(&src, s, &FrameOptions::default(), &CancelToken::new()),
                None => r.perspective_patch(&src, [0.4, 0.6], 64, &CancelToken::new()),
            }
            .expect("frame")
        };
        let (a, b) = (frame(&device), frame(&cpu));
        assert_eq!(
            a.report.device,
            ComputeDevice::Gpu,
            "{name}: {:?}",
            a.report.notes
        );
        assert_eq!(
            a.report.timings.sample_ms, 0.0,
            "{name}: sampled on the host"
        );
        let worst = a
            .rgba
            .iter()
            .zip(&b.rgba)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .expect("pixels");
        eprintln!("{name} view under a correction, device against CPU: {worst} codes");
        assert!(worst <= 2, "{name}: {worst}");
    }
}

/// A renderer whose paper is a colour of its own, as the app's is.
fn on_paper(paper: [u8; 3]) -> Renderer {
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            background: paper,
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

#[test]
fn the_empty_part_of_a_corrected_view_is_paper_and_counts_for_nothing() {
    const PAPER: [u8; 3] = [200, 10, 150];
    let d = developed();
    let (marked, black) = (on_paper(PAPER), on_paper([0, 0, 0]));
    let src = with(&d, NormRect::FULL, Some(correction(20.0, 0.0)));
    let state = ViewportState::new(ViewportRect::cell(300.0, 200.0, 1.0));
    let cancel = CancelToken::new();
    let frame = marked
        .viewport_frame(&src, &state, &FrameOptions::default(), &cancel)
        .expect("frame");
    let paper = frame.rgba.chunks(4).filter(|p| p[..3] == PAPER).count();
    let plain = marked
        .viewport_frame(
            &with(&d, NormRect::FULL, None),
            &state,
            &FrameOptions::default(),
            &cancel,
        )
        .expect("frame");
    let plain_paper = plain.rgba.chunks(4).filter(|p| p[..3] == PAPER).count();
    assert!(paper > plain_paper + 1000, "{paper} {plain_paper}");
    // The histogram counts the photo, whatever colour the paper is.
    let bins = |r: &Renderer| r.histogram(&src, &cancel).expect("histogram");
    assert_eq!(bins(&marked), bins(&black));
    // An exported frame never holds it.
    let rect = NormRect {
        x: 0.3,
        y: 0.3,
        width: 0.4,
        height: 0.4,
    };
    let src = with(&d, rect, Some(correction(20.0, 0.0)));
    assert!(export(&marked, &src, SRGB).rgb == export(&black, &src, SRGB).rgb);
}

#[test]
fn a_patch_is_the_part_of_the_picture_at_full_size_around_the_point() {
    let d = developed();
    let r = on_paper([200, 10, 150]);
    let cancel = CancelToken::new();
    let rect = NormRect {
        x: 0.25,
        y: 0.25,
        width: 0.5,
        height: 0.5,
    };
    for p in [None, Some(correction(15.0, 5.0))] {
        // The open panel shows the whole crop canvas; the patch does so whatever the stored frame is.
        let whole = with(&d, NormRect::FULL, p);
        let mut state = ViewportState::new(ViewportRect::cell(64.0, 64.0, 1.0));
        let at = [0.5, 0.5];
        let image = {
            let full = export(&r, &whole, SRGB);
            (full.width, full.height)
        };
        let there = r
            .map_points(
                &whole,
                &ViewportState::new(ViewportRect::cell(image.0 as f64, image.1 as f64, 1.0)),
                MapFrom::Photo,
                &[at],
                &cancel,
            )
            .expect("mapped")[0]
            .expect("a point");
        state.mode = ViewportMode::Percent { value: 100.0 };
        state.centre = [there[0] / image.0 as f64, there[1] / image.1 as f64];
        let view = r
            .viewport_frame(&whole, &state, &FrameOptions::default(), &cancel)
            .expect("frame");
        let patch = r
            .perspective_patch(&with(&d, rect, p), at, 64, &cancel)
            .expect("patch");
        assert_eq!((patch.width, patch.height), (64, 64));
        let worst = patch
            .rgba
            .iter()
            .zip(&view.rgba)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .expect("pixels");
        // The dither is counted from another corner.
        assert!(worst <= 2, "{p:?}: {worst}");
    }
    // At a corner of the photo the point stays in the middle, with paper beyond the canvas.
    let patch = r
        .perspective_patch(&with(&d, NormRect::FULL, None), [0.0, 0.0], 64, &cancel)
        .expect("patch");
    assert_eq!(patch.rgba[..3], [200, 10, 150]);
    assert_ne!(patch.rgba[4 * (64 * 48 + 48)..][..3], [200, 10, 150]);
    assert!(
        r.perspective_patch(
            &with(&d, NormRect::FULL, None),
            [f64::NAN, 0.0],
            64,
            &cancel
        )
        .is_err()
    );
}

#[test]
fn two_lines_solve_to_angles_whatever_the_crop_says() {
    let d = developed();
    let r = Renderer::neutral_only().expect("render thread");
    let cancel = CancelToken::new();
    let line = |from, to| GuideLine {
        kind: LineKind::Vertical,
        from,
        to,
    };
    // Two edges that lean together towards the top: the camera looked up.
    let lines = [
        line([0.25, 0.9], [0.32, 0.1]),
        line([0.75, 0.9], [0.68, 0.1]),
    ];
    let solve = |src: &PhotoSource, lines: &[GuideLine]| {
        r.solve_perspective(src, lines, Orientation::Deg0, 0.0, &cancel)
            .expect("solve")
    };
    let plain = solve(&with(&d, NormRect::FULL, None), &lines).expect("angles");
    assert!(plain.vertical_deg > 3.0, "{plain:?}");
    assert!(plain.horizontal_deg == 0.0, "{plain:?}");
    assert!(plain.straighten_deg.abs() < 0.2, "{plain:?}");
    let rect = NormRect {
        x: 0.4,
        y: 0.4,
        width: 0.2,
        height: 0.2,
    };
    let corrected = with(&d, rect, Some(correction(25.0, 0.0)));
    assert_eq!(solve(&corrected, &lines), Ok(plain));
    assert_eq!(
        solve(
            &corrected,
            &[
                line([0.25, 0.9], [0.75, 0.1]),
                line([0.75, 0.9], [0.25, 0.1])
            ]
        ),
        Err(LineError::Crossing)
    );
    assert_eq!(
        solve(&corrected, &[line([0.5, 0.5], [0.5, 0.5001])]),
        Err(LineError::TooShort)
    );
}

/// `(pixels beside the final image that are not paper, such pixels in all, paper pixels well inside it,
/// pixels well inside it)` of a view of `src` on `state`.
fn beside_and_inside(r: &Renderer, src: &PhotoSource, state: &ViewportState) -> [usize; 4] {
    let cancel = CancelToken::new();
    let image = r.final_size(src, &cancel).expect("size");
    let frame = r
        .viewport_frame(src, state, &FrameOptions::default(), &cancel)
        .expect("frame");
    let map = state.view_to_final(image);
    // A device pixel's size in pixels of the final image: "well inside" is two device pixels from an edge.
    let step = map.m[0][0];
    let (w, h) = (image.0 as f64, image.1 as f64);
    let mut count = [0usize; 4];
    for (i, p) in frame.rgba.chunks(4).enumerate() {
        let (x, y) = map.apply(
            (i % frame.width) as f64 + 0.5,
            (i / frame.width) as f64 + 0.5,
        );
        let paper = p[..3] == PAPER;
        // A pixel the box filter covers in part is the photo's.
        let margin = 0.5 * step;
        if x < -margin || y < -margin || x > w + margin || y > h + margin {
            count[0] += usize::from(!paper);
            count[1] += 1;
        } else if x > 2.0 * step && y > 2.0 * step && x < w - 2.0 * step && y < h - 2.0 * step {
            count[2] += usize::from(paper);
            count[3] += 1;
        }
    }
    count
}

const PAPER: [u8; 3] = [200, 10, 150];

#[test]
fn beside_the_frame_of_a_cropped_photo_is_paper_in_every_view() {
    let scene =
        Scene::new(1200, 800, light(PROFILE, 5000.0), Layout::Patchwork, 0.5).noise(2e-4, 2e-6);
    let d = Developed::new(&scene, MODEL);
    let gpu = match Gpu::start(GpuConfig::default()) {
        Ok(gpu) => Some(Arc::new(gpu)),
        Err(e) => {
            assert!(!gpu_required_by_env(), "no GPU adapter: {e}");
            eprintln!("device part skipped: {e}");
            None
        }
    };
    let mut renderers = vec![("host", on_paper(PAPER))];
    if let Some(gpu) = gpu {
        let device = Renderer::new(
            Arc::new(NeutralOnly),
            RenderOptions {
                background: PAPER,
                gpu: Some(gpu),
                ..RenderOptions::default()
            },
        )
        .expect("render thread");
        renderers.push(("device", device));
    }
    // A frame of the photo's own shape in the middle, so that the canvas goes on around it.
    let rect = NormRect {
        x: 0.25,
        y: 0.25,
        width: 0.5,
        height: 0.5,
    };
    let mut cases = Vec::new();
    for (name, angle, bend, p) in [
        ("crop", 0.0, false, None),
        ("crop, straightened", 4.0, false, None),
        ("crop, bent", 0.0, true, None),
        ("crop, corrected", 0.0, false, Some(correction(15.0, 0.0))),
        (
            "crop, corrected, straightened and bent",
            3.0,
            true,
            Some(correction(12.0, 8.0)),
        ),
    ] {
        for sharpening in [100.0, 0.0] {
            let mut src = with(&d, rect, p);
            let mut s = src.settings.clone();
            if let Some(crop) = &mut s.input_mut().crop {
                crop.angle_deg = angle;
            }
            if bend {
                s.input_mut().lens = LensSettings {
                    kind: LensKind::Sonnar,
                    flares: 0.0,
                    edges: 0.0,
                    anamorphic: 100.0,
                };
            }
            s.output_mut().output_sharpening = sharpening;
            src = src.with_settings(s);
            cases.push((format!("{name}, sharpening {sharpening}"), src));
        }
    }
    let mut failed = Vec::new();
    for (device, r) in &renderers {
        for (name, src) in &cases {
            let image = r.final_size(src, &CancelToken::new()).expect("size");
            // Fit below 100 % (zoomed out), Fit above it, 100 % with paper left and right, and Before.
            let views = [
                ("fit, small cell", (260.0, 100.0), false, false),
                ("fit, large cell", (1900.0, 700.0), false, false),
                ("100 %", (image.0 as f64 + 300.0, 260.0), true, false),
                ("before", (260.0, 100.0), false, true),
            ];
            for (view, cell, full_size, before) in views {
                let mut state = ViewportState::new(ViewportRect::cell(cell.0, cell.1, 1.0));
                if full_size {
                    state.mode = ViewportMode::Percent { value: 100.0 };
                }
                state.before = before;
                let [leak, beside, holes, inside] = beside_and_inside(r, src, &state);
                assert!(
                    beside > 500 && inside > 500,
                    "{name} {view}: {beside} {inside}"
                );
                if leak != 0 || holes > inside / 100 {
                    failed.push(format!(
                        "{device}, {name}, {view}: {leak} of {beside} beside, {holes} of {inside} holes"
                    ));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
fn a_pick_beside_the_frame_is_nothing_and_a_square_at_its_edge_reads_the_photo() {
    let d = developed();
    let r = Renderer::neutral_only().expect("render thread");
    let cancel = CancelToken::new();
    let rect = NormRect {
        x: 0.25,
        y: 0.25,
        width: 0.5,
        height: 0.5,
    };
    for p in [None, Some(correction(15.0, 0.0))] {
        let src = with(&d, rect, p);
        let image = r.final_size(&src, &cancel).expect("size");
        // One device pixel a final pixel, 50 px of paper left and right of the photo.
        let mut state = ViewportState::new(ViewportRect::cell(
            image.0 as f64 + 100.0,
            image.1 as f64,
            1.0,
        ));
        state.mode = ViewportMode::Percent { value: 100.0 };
        let y = image.1 as f64 / 2.0;
        let beside = (40.0, y);
        assert_eq!(
            r.pick_point_at(&src, &state, beside, &cancel)
                .expect("pick"),
            None
        );
        assert_eq!(
            r.map_points(
                &src,
                &state,
                MapFrom::Cell,
                &[[beside.0, beside.1]],
                &cancel
            )
            .expect("mapped"),
            [None]
        );
        let square = |at| {
            r.sample_chroma_square(&src, None, ChromaTap::NodeInput, 3, &state, at, &cancel)
                .expect("square")
        };
        assert_eq!(square(beside), None);
        // Half a pixel inside the left edge: the square's outer half is paper and counts for nothing.
        assert!(square((50.5, y)).is_some(), "{p:?}");
    }
}

/// A graph whose stages take a size from the render: a mask with Grow, Feather and Refine edges, a
/// removal, and film with halation and grain.
fn stages() -> DevelopSettings {
    let link = |from: Value, to: Value| json!({ "from": { "node": from, "port": "picture" }, "to": { "node": to, "port": "picture" } });
    let doc = json!({ "nodes": { "items": [
        { "id": 1 },
        { "id": 2, "kind": "corrector", "pos": [1.0, 0.0], "trim": { "exposure_ev": 1.0 }, "masks": { "items": [
            { "kind": "brush", "mode": "add", "grow": 0.8, "feather": 0.5, "refine": 0.4, "strokes": [
                { "size": 0.12, "hardness": 0.8, "erase": false, "points": [[0.25, 0.25], [0.45, 0.3]] } ] } ] } },
        { "id": 3, "kind": "removal", "pos": [2.0, 0.0], "removals": [
            { "select": { "kind": "spot", "center": [0.4, 0.5], "radius": 0.03 }, "method": "heal" },
            { "select": { "kind": "spot", "center": [0.6, 0.7], "radius": 0.02 }, "method": "heal" } ] },
        { "id": 4, "kind": "film", "pos": [3.0, 0.0], "halation": { "amount": 200, "size": 120 },
          "grain": { "amount": 100, "size": 100, "seed": 7 } }
    ], "links": [ link(json!("input"), json!(1)), link(json!(1), json!(2)), link(json!(2), json!(3)),
        link(json!(3), json!(4)), link(json!(4), json!("output")) ] } });
    serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a graph")
        .0
}

#[test]
fn a_corrected_graph_is_the_same_in_tiles_as_whole_and_on_the_device() {
    let d = developed();
    let mut s = stages();
    *s.input_mut() = d.source().settings.input().clone();
    let rect = NormRect {
        x: 0.15,
        y: 0.15,
        width: 0.7,
        height: 0.7,
    };
    s.input_mut().crop = Some(Crop {
        rect,
        angle_deg: 0.0,
        aspect: CropAspect::Free,
        auto: false,
        perspective: Some(correction(18.0, 10.0)),
    });
    let src = d.source().with_settings(s);
    let renderer = |tile: usize, gpu: Option<Arc<Gpu>>| {
        Renderer::new(
            Arc::new(NeutralOnly),
            RenderOptions {
                full_tile_px: tile,
                gpu,
                data_root: Some(data_root()),
                ..RenderOptions::default()
            },
        )
        .expect("render thread")
    };
    let bits = |i: &FullImage| i.rgb.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let whole = export(&renderer(2048, None), &src, SRGB);
    for tile in [64, 160] {
        let tiled = export(&renderer(tile, None), &src, SRGB);
        assert!(bits(&tiled) == bits(&whole), "tiles of {tile} px");
    }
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
    let device = renderer(2048, Some(Arc::clone(&gpu)));
    let on_device = export(&device, &src, SRGB);
    let worst = on_device
        .rgb
        .iter()
        .zip(&whole.rgb)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("corrected graph, device against CPU export: {worst:.2e}");
    assert!(worst < 2e-2, "{worst}");
    // The views are compared without the Film node: a reduced view of a Film node has black rows at the
    // photo's top and bottom edges on the device, with or without a correction.
    let mut without_film = serde_json::to_value(&src.settings).expect("settings");
    for node in without_film["nodes"]["items"]
        .as_array_mut()
        .expect("nodes")
    {
        if node["kind"] == "film" {
            node["bypass"] = json!(true);
        }
    }
    let without_film: DevelopSettings = serde_json::from_value(without_film).expect("settings");
    let src = d
        .source()
        .with_settings(without_film.validated().expect("a graph").0);
    let cpu = renderer(2048, None);
    let fit = ViewportState::new(ViewportRect::cell(220.0, 150.0, 1.0));
    let mut full_size = fit.clone();
    full_size.mode = ViewportMode::Percent { value: 100.0 };
    for (name, state) in [("fit", fit), ("100 %", full_size)] {
        let frame = |r: &Renderer| {
            r.viewport_frame(&src, &state, &FrameOptions::default(), &CancelToken::new())
                .expect("frame")
        };
        let (a, b) = (frame(&device), frame(&cpu));
        let mut diffs: Vec<u8> = a
            .rgba
            .iter()
            .zip(&b.rgba)
            .map(|(a, b)| a.abs_diff(*b))
            .collect();
        diffs.sort_unstable();
        let (p999, worst) = (
            diffs[(diffs.len() - 1) * 999 / 1000],
            diffs[diffs.len() - 1],
        );
        eprintln!(
            "corrected graph, {name} view, device ({:?}) against CPU: p99.9 {p999}, worst {worst} codes",
            a.report.device
        );
        assert!(p999 <= 2, "{name}: {p999}");
    }
}

#[test]
fn a_masks_sizes_take_the_scale_of_the_photo_where_the_mask_is() {
    let buf = (600usize, 400usize);
    let correction = correction(20.0, 0.0).correction(0.6);
    let grid = |c| {
        let g = Geometry::new(1, &DevelopSettings::default()).with_correction(c);
        let out = g.output_size(buf.0, buf.1);
        g.grid(buf, out).sampler_grid()
    };
    let plain = grid(None).photo_frame();
    assert_eq!(
        plain.u_px_at([0.1, 0.1]).to_bits(),
        (1.0 / plain.pixel).to_bits()
    );
    assert_eq!(plain.u_px_max().to_bits(), (1.0 / plain.pixel).to_bits());

    let g = grid(Some(correction));
    let photo = g.photo_frame();
    // Output pixels per photo long edge, from the sampler's own positions: the inverse of the area of
    // one output pixel in the photo.
    for at in [[50.5, 40.5], [300.5, 200.5], [500.5, 350.5]] {
        let p = g.photo_at(at[0], at[1]).expect("inside");
        let x = g.photo_at(at[0] + 1.0, at[1]).expect("inside");
        let y = g.photo_at(at[0], at[1] + 1.0).expect("inside");
        let (w, h) = (photo.aspect[0], photo.aspect[1]);
        let det = (x[0] - p[0]) * w * (y[1] - p[1]) * h - (x[1] - p[1]) * h * (y[0] - p[0]) * w;
        let want = 1.0 / det.abs().sqrt();
        let got = photo.u_px_at(p);
        assert!((got / want - 1.0).abs() < 2e-3, "{at:?}: {got} {want}");
    }
    // A tilted-up camera's top is stretched, so a size on the photo is more output pixels there.
    assert!(photo.u_px_at([0.5, 0.1]) > 1.2 * photo.u_px_at([0.5, 0.9]));
    assert!(photo.u_px_max() >= photo.u_px_at([0.0, 0.0]));
}
