//! The first and last rows and columns of a reduced view, where the photo covers only part of a
//! pixel: the sampler counts such a pixel as part of the photo, so the Film pictures and the mask
//! planes have to cover it too, on the CPU and on the device.
mod common;

use std::sync::Arc;

use common::*;
use serde_json::{Value, json};
use ym_core::pipeline::{
    FrameOptions, NeutralOnly, RenderOptions, RenderedFrame, Renderer, ViewportMode, ViewportRect,
    ViewportState,
};
use ym_core::settings::{DevelopSettings, Perspective};
use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
use ym_gpu::queue::CancelToken;

fn graph(node: Value, orientation: i64) -> DevelopSettings {
    let link = |from: Value, to: Value| json!({ "from": { "node": from, "port": "picture" }, "to": { "node": to, "port": "picture" } });
    let doc = json!({ "nodes": {
        "items": [ { "id": "input", "kind": "input", "orientation": orientation }, { "id": 1 }, node ],
        "links": [ link(json!("input"), json!(1)), link(json!(1), json!(2)), link(json!(2), json!("output")) ]
    } });
    serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a graph")
        .0
}

/// The mean green of each row (`turned` false) or column of a frame.
fn line(f: &RenderedFrame, i: usize, turned: bool) -> f64 {
    let n = if turned { f.height } else { f.width };
    (0..n)
        .map(|j| {
            let (x, y) = if turned { (i, j) } else { (j, i) };
            f64::from(f.rgba[(y * f.width + x) * 4 + 1])
        })
        .sum::<f64>()
        / n as f64
}

#[test]
fn the_partly_covered_edge_of_a_reduced_view_is_rendered_like_its_neighbour() {
    let gpu = match Gpu::start(GpuConfig::default()) {
        Ok(gpu) => Arc::new(gpu),
        Err(e) => {
            assert!(!gpu_required_by_env(), "no GPU adapter: {e}");
            eprintln!("skipped: {e}");
            return;
        }
    };
    let white = light("sony-ilce-7rm4", 4800.0);
    let scene = Scene::new(600, 400, white, Layout::Patchwork, 0.5);
    let d = Developed::new(&scene, "ILCE-7RM4");
    let renderer = |gpu: Option<Arc<Gpu>>| {
        Renderer::new(
            Arc::new(NeutralOnly),
            RenderOptions {
                gpu,
                data_root: Some(data_root()),
                ..RenderOptions::default()
            },
        )
        .expect("render thread")
    };
    let film = json!({ "id": 2, "kind": "film" });
    let blur = json!({ "id": 2, "kind": "blur", "type": "soft" });
    // A Brush mask over the whole photo.
    let masked = json!({ "id": 2, "kind": "corrector", "trim": { "exposure_ev": 2.0 }, "masks": { "items": [
        { "kind": "brush", "mode": "add", "strokes": [ { "size": 1.0, "hardness": 1.0, "erase": false,
          "points": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.25], [0.0, 0.25], [0.0, 0.5], [1.0, 0.5],
                     [1.0, 0.75], [0.0, 0.75], [0.0, 1.0], [1.0, 1.0]] } ] } ] } });
    // Fit zoom 0.3667 in both: the photo covers a third of the rows (or, turned, columns) 1 and 148.
    let mut bad = Vec::new();
    for (turned, orientation, cell) in [(false, 0, (220.0, 150.0)), (true, 90, (150.0, 220.0))] {
        for (name, node) in [("film", &film), ("blur", &blur), ("mask", &masked)] {
            let src = d.source().with_settings(graph(node.clone(), orientation));
            let state = ViewportState::new(ViewportRect::cell(cell.0, cell.1, 1.0));
            for (on, gpu) in [("cpu", None), ("device", Some(Arc::clone(&gpu)))] {
                let frame = renderer(gpu)
                    .viewport_frame(&src, &state, &FrameOptions::default(), &CancelToken::new())
                    .expect("frame");
                for (edge, inner) in [(1, 2), (148, 147)] {
                    let (a, b) = (line(&frame, edge, turned), line(&frame, inner, turned));
                    if (a - b).abs() > 6.0 {
                        bad.push(format!(
                            "{name}, {on}, turned {turned}: line {edge} {a:.0}, line {inner} {b:.0}"
                        ));
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// Seeded views, fit and panned, of the photo upright and turned, whole, cropped and straightened:
/// in every row and column of the view, the pixels the photo covers (those the view without the node
/// does not leave as paper or black) are rendered by the node. A row the Film or Blur picture or the
/// mask plane does not reach comes out black on the device and as it was without the node on the CPU.
#[test]
fn every_row_and_column_of_photo_pixels_of_seeded_views_is_rendered_by_the_node() {
    let gpu = match Gpu::start(GpuConfig::default()) {
        Ok(gpu) => Arc::new(gpu),
        Err(e) => {
            assert!(!gpu_required_by_env(), "no GPU adapter: {e}");
            eprintln!("skipped: {e}");
            return;
        }
    };
    let white = light("sony-ilce-7rm4", 4800.0);
    // Noise enough that a blur changes nearly every pixel.
    let scene = Scene::new(600, 400, white, Layout::Patchwork, 0.5).noise(4e-3, 4e-5);
    let d = Developed::new(&scene, "ILCE-7RM4");
    let renderer = |gpu: Option<Arc<Gpu>>| {
        Renderer::new(
            Arc::new(NeutralOnly),
            RenderOptions {
                gpu,
                data_root: Some(data_root()),
                ..RenderOptions::default()
            },
        )
        .expect("render thread")
    };
    let renderers = [("cpu", renderer(None)), ("device", renderer(Some(gpu)))];
    let mut seed = 0x2026_1031_u64;
    let mut next = move |n: u64| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) % n
    };
    let nodes = [
        json!({ "id": 2, "kind": "film" }),
        json!({ "id": 2, "kind": "blur", "type": "soft", "soft": { "radius": 100 } }),
        json!({ "id": 2, "kind": "corrector", "trim": { "exposure_ev": 2.0 }, "masks": { "items": [
            { "kind": "brush", "mode": "add", "strokes": [ { "size": 1.0, "hardness": 1.0, "erase": false,
              "points": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.25], [0.0, 0.25], [0.0, 0.5], [1.0, 0.5],
                         [1.0, 0.75], [0.0, 0.75], [0.0, 1.0], [1.0, 1.0]] } ] } ] } }),
    ];
    let mut bad = Vec::new();
    let mut partly_covered = 0;
    for case in 0..48 {
        let orientation = [0, 90][(case / 3) % 2];
        let crop = (case % 4 != 0).then(|| {
            let angle = if case % 4 == 3 { next(9) as f64 - 4.5 } else { 0.0 };
            let mut part = |base: u64, span: u64| (base + next(span)) as f64 / 100.0;
            json!({ "rect": { "x": part(15, 10), "y": part(15, 10), "width": part(40, 25), "height": part(40, 25) },
                    "angle_deg": angle, "aspect": "free" })
        });
        let cell = (120.0 + next(240) as f64, 100.0 + next(200) as f64);
        let percent = (next(2) == 0).then(|| 20.0 + next(60) as f64);
        let centre = [next(101) as f64 / 100.0, next(101) as f64 / 100.0];
        let graph = |node: Value| {
            let mut s = graph(node, orientation);
            s.input_mut().crop = crop
                .clone()
                .map(|c| serde_json::from_value(c).expect("a crop"));
            // Two views in five under a perspective correction, which is part of the crop.
            if case % 5 < 2 {
                let crop = s.input_mut().crop.get_or_insert_with(|| {
                    serde_json::from_value(
                        json!({ "rect": { "x": 0, "y": 0, "width": 1, "height": 1 },
                        "angle_deg": 0, "aspect": "free" }),
                    )
                    .expect("a crop")
                });
                crop.perspective = Some(Perspective {
                    vertical_deg: 15.0,
                    horizontal_deg: 6.0,
                    amount: 100.0,
                    aspect: 0.0,
                    lines: Vec::new().into(),
                });
            }
            d.source().with_settings(s)
        };
        let mut state = ViewportState::new(ViewportRect::cell(cell.0, cell.1, 1.0));
        if let Some(value) = percent {
            state.mode = ViewportMode::Percent { value };
            state.centre = centre;
        }
        // A removal at the photo's edge too: it changes a few pixels only, so its lines are held to
        // "not black" alone.
        let spot = json!({ "id": 2, "kind": "removal", "removals": [
            { "select": { "kind": "spot", "center": [0.17, 0.17], "radius": 0.06 }, "method": "heal" } ] });
        for (node, (on, r)) in [&nodes[case % 3], &spot]
            .into_iter()
            .flat_map(|n| renderers.iter().map(move |r| (n, r)))
        {
            let frame = |src| {
                r.viewport_frame(&src, &state, &FrameOptions::default(), &CancelToken::new())
                    .expect("frame")
            };
            // A view does not wait for a removal: without this the view with the node shows none.
            if node["kind"] == "removal" {
                wait_for_removals(r, &graph(node.clone()));
            }
            let plain = frame(graph(json!({ "id": 2, "kind": "corrector" })));
            let with = frame(graph(node.clone()));
            if node["kind"] == "removal" {
                let removals = r.removals_peek(&graph(node.clone())).expect("removals");
                assert!(
                    removals_ready(&removals),
                    "case {case}: a view without its removal"
                );
            }
            let (w, h) = (plain.width, plain.height);
            let paper = RenderOptions::default().background;
            for (turned, lines, across) in [(false, h, w), (true, w, h)] {
                for i in 0..lines {
                    let (mut photo, mut same, mut black) = (0, 0, 0);
                    for j in 0..across {
                        let (x, y) = if turned { (i, j) } else { (j, i) };
                        let at = (y * w + x) * 4;
                        let (p, q) = (&plain.rgba[at..at + 3], &with.rgba[at..at + 3]);
                        // A dark or bright pixel may stay as it is under any of the nodes.
                        if p != paper && p.iter().all(|&v| (24..=200).contains(&v)) {
                            photo += 1;
                            same += usize::from(p == q);
                            black += usize::from(q.iter().all(|&v| v < 4));
                        }
                    }
                    if photo >= 16
                        && (node["kind"] != "removal" && same * 2 > photo || black * 2 > photo)
                    {
                        bad.push(format!(
                            "case {case}, {on}, {}, line {i} of {lines} (turned {turned}): {photo} photo pixels, {same} as without the node, {black} black",
                            node["kind"]
                        ));
                    }
                }
            }
        }
        let frame = renderers[0]
            .1
            .viewport_frame(
                &graph(json!({ "id": 2, "kind": "corrector" })),
                &state,
                &FrameOptions::default(),
                &CancelToken::new(),
            )
            .expect("frame");
        let image = renderers[0]
            .1
            .final_size(
                &graph(json!({ "id": 2, "kind": "corrector" })),
                &CancelToken::new(),
            )
            .expect("size");
        let map = state.view_to_final(image);
        let partly = |t: f64, far: usize, n: usize| {
            let (a, b) = (-t / map.m[0][0], (far as f64 - t) / map.m[0][0]);
            (a - a.floor() > 0.5 && a >= 0.0 && a < n as f64)
                || (b - b.floor() > 0.0 && b - b.floor() < 0.5 && b >= 0.0 && b < n as f64)
        };
        partly_covered += usize::from(
            map.m[0][0] > 1.25
                && (partly(map.m[0][2], image.0, frame.width)
                    || partly(map.m[1][2], image.1, frame.height)),
        );
    }
    eprintln!("{partly_covered} of 48 reduced views have a partly covered row or column");
    assert!(partly_covered >= 8, "{partly_covered}");
    assert!(
        bad.is_empty(),
        "{} lines: {:#?}",
        bad.len(),
        &bad[..bad.len().min(30)]
    );
}
