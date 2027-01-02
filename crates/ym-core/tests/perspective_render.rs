//! A view of a cropped photo shows the crop's frame and paper beside it, with and without a device,
//! whatever the canvas holds there.
//!
//! Needs `WGPU_BACKEND=vulkan` and Mesa lavapipe for the device's part; `YM_REQUIRE_GPU=1` makes its
//! absence a failure.

// Test arithmetic on small synthetic pictures.
#![allow(clippy::cast_precision_loss)]

mod common;

use std::sync::Arc;

use common::*;
use ym_core::pipeline::{
    ChromaTap, FrameOptions, MapFrom, NeutralOnly, PhotoSource, RenderOptions, Renderer,
    ViewportMode, ViewportRect, ViewportState,
};
use ym_core::settings::{Crop, CropAspect, LensKind, LensSettings, NormRect};
use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
use ym_gpu::queue::CancelToken;

const MODEL: &str = "ILCE-7RM4";
const PROFILE: &str = "sony-ilce-7rm4";

fn developed() -> Developed {
    let scene =
        Scene::new(600, 400, light(PROFILE, 5000.0), Layout::Patchwork, 0.5).noise(2e-4, 2e-6);
    Developed::new(&scene, MODEL)
}

/// The photo with a frame (a fraction of the crop canvas).
fn with(d: &Developed, rect: NormRect) -> PhotoSource {
    let mut s = d.source().settings.clone();
    s.input_mut().crop = Some(Crop {
        rect,
        angle_deg: 0.0,
        aspect: CropAspect::Free,
        auto: false,
    });
    d.source().with_settings(s)
}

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
    for (name, angle, bend) in [
        ("crop", 0.0, false),
        ("crop, straightened", 4.0, false),
        ("crop, bent", 0.0, true),
        ("crop, straightened and bent", 3.0, true),
    ] {
        for sharpening in [100.0, 0.0] {
            let mut src = with(&d, rect);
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
    {
        let src = with(&d, rect);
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
        assert!(square((50.5, y)).is_some());
    }
}
