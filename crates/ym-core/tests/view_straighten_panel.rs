//! The open Crop panel on a straightened photo: the view is the whole crop canvas with the photo
//! beside it, so the sampler finds more photo than the final image holds. The nodes are placed and
//! sized by the final image all the same: its pixels are those of a view without the panel's margin.
mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use serde_json::{Value, json};
use ym_core::pipeline::{
    FaceModel, FakeFace, FrameOptions, NeutralOnly, PhotoSource, RenderOptions, RenderedFrame,
    Renderer, ViewportMode, ViewportRect, ViewportState,
};
use ym_core::settings::{DevelopSettings, NormRect, Perspective};
use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
use ym_gpu::queue::CancelToken;

/// The panel's views: how much wider than the photo the cell is on each side, across or down. A cell
/// that is wider (or taller) than the photo fits it at the same scale and shows the canvas beside it.
const MARGINS: [(usize, usize); 2] = [(40, 0), (0, 40)];

fn settings(node: &Value, orientation: i64, angle: f64) -> DevelopSettings {
    let link = |from: Value, to: Value| json!({ "from": { "node": from, "port": "picture" }, "to": { "node": to, "port": "picture" } });
    let doc = json!({ "nodes": {
        "items": [ { "id": "input", "kind": "input", "orientation": orientation }, { "id": 1 }, node ],
        "links": [ link(json!("input"), json!(1)), link(json!(1), json!(2)), link(json!(2), json!("output")) ]
    } });
    let mut s = serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a graph")
        .0;
    s.input_mut().crop = Some(
        serde_json::from_value(
            json!({ "rect": { "x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0 },
            "angle_deg": angle, "aspect": "free" }),
        )
        .expect("a crop"),
    );
    s
}

fn frame(r: &Renderer, src: &PhotoSource, cell: (usize, usize)) -> RenderedFrame {
    let state = ViewportState::new(ViewportRect::cell(cell.0 as f64, cell.1 as f64, 1.0));
    r.viewport_frame(src, &state, &FrameOptions::default(), &CancelToken::new())
        .expect("frame")
}

/// Two faces found in every photo.
fn face_model() -> Arc<FaceModel> {
    FaceModel::fake(
        "straighten panel",
        24,
        Arc::new(|_, _, _| {
            [[0.12, 0.18, 0.26, 0.46], [0.60, 0.26, 0.20, 0.36]]
                .map(|[x, y, width, height]| FakeFace {
                    x,
                    y,
                    width,
                    height,
                    score: 0.9,
                })
                .to_vec()
        }),
    )
}

/// Each node, with how far in from the final image's edge it may differ, pixels of a 300 x 200 view:
/// what it reads beyond a pixel, which at the edge is the canvas under the panel's view and the edge's own
/// pixels without it.
fn nodes() -> [(&'static str, Value, usize); 8] {
    let blur = |kind: &str, body: Value| {
        let mut node = json!({ "id": 2, "kind": "blur", "type": kind });
        node[kind] = body;
        node
    };
    let masked = |mask: Value| {
        json!({ "id": 2, "kind": "corrector", "trim": { "exposure_ev": 2.0 },
            "masks": { "items": [mask] } })
    };
    [
        (
            "face",
            json!({ "id": 2, "kind": "face_refinement", "all": { "blemish": 0, "dark_circles": 100,
            "even_skin": 100, "texture": 0, "skin_contrast": 60, "shadow_desaturation": 0,
            "shine_removal": 0, "teeth_whitening": 0 } }),
            0,
        ),
        ("film", json!({ "id": 2, "kind": "film" }), 6),
        ("soft", blur("soft", json!({ "radius": 60 })), 11),
        ("lens", blur("lens", json!({ "radius": 60 })), 11),
        ("motion", blur("motion", json!({ "length": 60 })), 8),
        (
            "zoom",
            blur("zoom", json!({ "amount": 40, "center": [0.3, 0.6] })),
            6,
        ),
        (
            "brush",
            masked(
                json!({ "kind": "brush", "mode": "add", "strokes": [ { "size": 0.3,
            "hardness": 0.3, "erase": false, "points": [[0.2, 0.3], [0.8, 0.6]] } ] }),
            ),
            0,
        ),
        (
            "radial",
            masked(
                json!({ "kind": "radial", "mode": "add", "center": [0.65, 0.4],
            "radii": [0.25, 0.15], "feather": 0.5 }),
            ),
            0,
        ),
    ]
}

/// The pixels of the panel's view `a` against the view without the margin `b`: how many differ by
/// more than `bound` code values, and the largest difference.
fn against(a: &RenderedFrame, b: &RenderedFrame, bound: u8) -> (usize, u8) {
    let (mx, my) = ((a.width - b.width) / 2, (a.height - b.height) / 2);
    let (mut over, mut most) = (0, 0);
    for y in 0..b.height {
        for x in 0..b.width {
            let p = (y * b.width + x) * 4;
            let q = ((y + my) * a.width + x + mx) * 4;
            let d = (0..3)
                .map(|c| a.rgba[q + c].abs_diff(b.rgba[p + c]))
                .max()
                .unwrap_or(0);
            over += usize::from(d > bound);
            most = most.max(d);
        }
    }
    (over, most)
}

#[test]
fn a_removal_stays_healed_in_its_place_under_the_open_crop_panel() {
    let gpu = match Gpu::start(GpuConfig::default()) {
        Ok(gpu) => Arc::new(gpu),
        Err(e) => {
            assert!(!gpu_required_by_env(), "no GPU adapter: {e}");
            eprintln!("skipped: {e}");
            return;
        }
    };
    let white = light("sony-ilce-7rm4", 5000.0);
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
    let spot = json!({ "id": 2, "kind": "removal", "removals": [
        { "select": { "kind": "spot", "center": [0.62, 0.42], "radius": 0.04 }, "method": "heal" } ] });
    let plain = json!({ "id": 2, "kind": "corrector" });
    let mut bad = Vec::new();
    for (shape, (w, h), orientation) in [
        ("3:2", (600, 400), 0),
        ("3:2 turned", (600, 400), 90),
        ("square", (400, 400), 0),
    ] {
        let scene = Scene::new(w, h, white, Layout::Patchwork, 0.5).noise(4e-3, 4e-5);
        let d = Developed::new(&scene, "ILCE-7RM4");
        for angle in [0.1, 0.3, 1.0, 3.0, -5.0] {
            let source =
                |node: &Value| d.source().with_settings(settings(node, orientation, angle));
            for (on, r) in &renderers {
                let src = source(&spot);
                let (fw, fh) = r.final_size(&src, &CancelToken::new()).expect("size");
                // The view without a margin is half the final image exactly.
                let image = (fw / 2, fh / 2);
                frame(r, &src, image);
                wait_for_removals(r, &src);
                let closed = frame(r, &src, image);
                let without = frame(r, &source(&plain), image);
                assert_eq!((closed.width, closed.height), image);
                let healed = closed
                    .rgba
                    .chunks_exact(4)
                    .zip(without.rgba.chunks_exact(4))
                    .filter(|(p, q)| (0..3).any(|c| p[c].abs_diff(q[c]) > 4))
                    .count();
                assert!(
                    healed > 20,
                    "{shape}, {angle}, {on}: the spot is not healed"
                );
                for (mx, my) in MARGINS {
                    let open = frame(r, &src, (image.0 + 2 * mx, image.1 + 2 * my));
                    let (over, most) = against(&open, &closed, 2);
                    eprintln!(
                        "{shape}, {angle} deg, margin {mx},{my}, {on}: {over} pixels differ, at most by {most} ({healed} healed)"
                    );
                    if over > 0 {
                        bad.push(format!(
                            "{shape}, {angle} deg, margin {mx},{my}, {on}: {over} pixels differ, at most by {most}"
                        ));
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// How far from the edge of the view without the margin the farthest pixel is that differs from the
/// panel's view by more than 2 code values; `None` when none does.
fn deepest(a: &RenderedFrame, b: &RenderedFrame) -> Option<usize> {
    let (mx, my) = ((a.width - b.width) / 2, (a.height - b.height) / 2);
    (0..b.height)
        .flat_map(|y| (0..b.width).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            let p = (y * b.width + x) * 4;
            let q = ((y + my) * a.width + x + mx) * 4;
            (0..3).any(|c| a.rgba[q + c].abs_diff(b.rgba[p + c]) > 2)
        })
        .map(|(x, y)| x.min(y).min(b.width - 1 - x).min(b.height - 1 - y))
        .max()
}

#[test]
fn the_nodes_of_the_photo_are_the_same_under_the_open_crop_panel() {
    let gpu = match Gpu::start(GpuConfig::default()) {
        Ok(gpu) => Arc::new(gpu),
        Err(e) => {
            assert!(!gpu_required_by_env(), "no GPU adapter: {e}");
            eprintln!("skipped: {e}");
            return;
        }
    };
    let faces = face_model();
    let renderer = |gpu: Option<Arc<Gpu>>| {
        Renderer::new(
            Arc::new(NeutralOnly),
            RenderOptions {
                gpu,
                face_model: Some(Arc::clone(&faces)),
                data_root: Some(data_root()),
                ..RenderOptions::default()
            },
        )
        .expect("render thread")
    };
    let renderers = [("cpu", renderer(None)), ("device", renderer(Some(gpu)))];
    let nodes = nodes();
    let white = light("sony-ilce-7rm4", 5000.0);
    let mut bad = Vec::new();
    for (shape, (w, h), orientation) in [("3:2", (600, 400), 0), ("3:2 turned", (600, 400), 90)] {
        let scene = Scene::new(w, h, white, Layout::Patchwork, 0.5).noise(4e-3, 4e-5);
        let d = Developed::new(&scene, "ILCE-7RM4");
        for angle in [0.1, 3.0, -5.0] {
            for (name, node, edge) in &nodes {
                let src = d.source().with_settings(settings(node, orientation, angle));
                let plain = d.source().with_settings(settings(
                    &json!({ "id": 2, "kind": "corrector" }),
                    orientation,
                    angle,
                ));
                for (on, r) in &renderers {
                    let (fw, fh) = r.final_size(&src, &CancelToken::new()).expect("size");
                    let image = (fw / 2, fh / 2);
                    if *name == "face" {
                        r.navigate(src.id);
                        frame(r, &src, image);
                        let end = Instant::now() + Duration::from_secs(60);
                        while !r.faces_ready(&src) {
                            assert!(Instant::now() < end, "no faces");
                            std::thread::sleep(Duration::from_millis(10));
                        }
                    }
                    let closed = frame(r, &src, image);
                    let without = frame(r, &plain, image);
                    assert_ne!(closed.rgba, without.rgba, "{name}: the node does nothing");
                    for (mx, my) in MARGINS {
                        let open = frame(r, &src, (image.0 + 2 * mx, image.1 + 2 * my));
                        let (over, most) = against(&open, &closed, 2);
                        let depth = deepest(&open, &closed);
                        eprintln!(
                            "{shape}, {angle} deg, {name}, margin {mx},{my}, {on}: {over} pixels differ, at most by {most}, up to {depth:?} px in"
                        );
                        if depth.is_some_and(|d| d > *edge) {
                            bad.push(format!(
                                "{shape}, {angle} deg, {name}, margin {mx},{my}, {on}: {over} pixels differ, at most by {most}, up to {depth:?} px in"
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// A perspective correction, or a wide photo turned far, with its crop: where the photo does not cover the
/// final image, and the final image is not the box of the pixels the photo covers.
struct Shot {
    name: &'static str,
    size: (u32, u32),
    angle: f64,
    /// Vertical, Horizontal, Aspect.
    correction: Option<[f64; 3]>,
    rect: [f64; 4],
}

fn shots() -> Vec<Shot> {
    const FULL: [f64; 4] = [0.0, 0.0, 1.0, 1.0];
    const INNER: [f64; 4] = [0.25, 0.25, 0.5, 0.5];
    let shot = |name, angle, correction: [f64; 3], rect| Shot {
        name,
        size: (600, 400),
        angle,
        correction: Some(correction),
        rect,
    };
    vec![
        shot("vertical 10", 0.0, [10.0, 0.0, 0.0], FULL),
        shot("vertical 25", 0.0, [25.0, 0.0, 0.0], FULL),
        shot("vertical 25, cropped", 0.0, [25.0, 0.0, 0.0], INNER),
        shot("vertical 10, straightened", 3.0, [10.0, 0.0, 0.0], FULL),
        shot(
            "vertical 10, straightened, cropped",
            3.0,
            [10.0, 0.0, 0.0],
            INNER,
        ),
        shot("aspect 40", 0.0, [0.0, 0.0, 40.0], FULL),
        shot("horizontal 20, aspect -40", 0.0, [0.0, 20.0, -40.0], FULL),
        Shot {
            name: "3:1 turned 45",
            size: (900, 300),
            angle: 45.0,
            correction: None,
            rect: FULL,
        },
    ]
}

fn shot_settings(node: &Value, shot: &Shot) -> DevelopSettings {
    let mut s = settings(node, 0, shot.angle);
    let mut crop = s.input().crop.expect("a crop");
    let [x, y, width, height] = shot.rect;
    crop.rect = NormRect {
        x,
        y,
        width,
        height,
    };
    crop.perspective = shot.correction.map(|[v, h, aspect]| Perspective {
        vertical_deg: v,
        horizontal_deg: h,
        amount: 100.0,
        aspect,
        lines: Vec::new().into(),
    });
    s.input_mut().crop = Some(crop);
    // The output sharpening reads past the final image's edge, where the panel's view has canvas; a mask's 2 EV
    // lifts that difference several pixels in.
    s.output_mut().output_sharpening = 0.0;
    s
}

/// A view of one final pixel a view pixel, whatever the cell holds beside it.
fn at_full(r: &Renderer, src: &PhotoSource, cell: (usize, usize)) -> RenderedFrame {
    let mut state = ViewportState::new(ViewportRect::cell(cell.0 as f64, cell.1 as f64, 1.0));
    state.mode = ViewportMode::Percent { value: 100.0 };
    r.viewport_frame(src, &state, &FrameOptions::default(), &CancelToken::new())
        .expect("frame")
}

#[test]
fn the_nodes_stay_in_place_where_the_photo_does_not_cover_the_final_image() {
    let gpu = match Gpu::start(GpuConfig::default()) {
        Ok(gpu) => Arc::new(gpu),
        Err(e) => {
            assert!(!gpu_required_by_env(), "no GPU adapter: {e}");
            eprintln!("skipped: {e}");
            return;
        }
    };
    let faces = face_model();
    let renderer = |gpu: Option<Arc<Gpu>>| {
        Renderer::new(
            Arc::new(NeutralOnly),
            RenderOptions {
                gpu,
                face_model: Some(Arc::clone(&faces)),
                data_root: Some(data_root()),
                ..RenderOptions::default()
            },
        )
        .expect("render thread")
    };
    let renderers = [("cpu", renderer(None)), ("device", renderer(Some(gpu)))];
    let spot = json!({ "id": 2, "kind": "removal", "removals": [
        { "select": { "kind": "spot", "center": [0.56, 0.45], "radius": 0.03 }, "method": "heal" } ] });
    let plain = json!({ "id": 2, "kind": "corrector" });
    let mut all = vec![
        ("plain", json!({ "id": 2, "kind": "corrector" }), 0),
        ("removal", spot, 0),
    ];
    all.extend(nodes());
    let white = light("sony-ilce-7rm4", 5000.0);
    let mut bad = Vec::new();
    for shot in shots() {
        let scene =
            Scene::new(shot.size.0, shot.size.1, white, Layout::Patchwork, 0.5).noise(4e-3, 4e-5);
        let d = Developed::new(&scene, "ILCE-7RM4");
        // How far in the view itself differs with no node, by renderer and margin.
        let mut bare = std::collections::HashMap::new();
        for (name, node, edge) in &all {
            let src = d.source().with_settings(shot_settings(node, &shot));
            let without_it = d.source().with_settings(shot_settings(&plain, &shot));
            for (on, r) in &renderers {
                let (fw, fh) = r.final_size(&src, &CancelToken::new()).expect("size");
                let image = (fw, fh);
                if *name == "face" {
                    r.navigate(src.id);
                    at_full(r, &src, image);
                    let end = Instant::now() + Duration::from_secs(60);
                    while !r.faces_ready(&src) {
                        assert!(Instant::now() < end, "no faces");
                        std::thread::sleep(Duration::from_millis(10));
                    }
                }
                if *name == "removal" {
                    at_full(r, &src, image);
                    wait_for_removals(r, &src);
                }
                let closed = at_full(r, &src, image);
                let without = at_full(r, &without_it, image);
                if closed.rgba == without.rgba && *name != "plain" {
                    bad.push(format!(
                        "{}, {name}, {on}: the node does nothing",
                        shot.name
                    ));
                }
                for (mx, my) in MARGINS {
                    let open = at_full(r, &src, (image.0 + 2 * mx, image.1 + 2 * my));
                    let (over, most) = against(&open, &closed, 2);
                    let depth = deepest(&open, &closed);
                    if *name == "plain" {
                        bare.insert((*on, mx), depth.unwrap_or(0));
                    }
                    // A node's own reach is a share of the picture (the bounds are for 300 pixels of width).
                    let allowed = (edge * fw.max(fh).div_ceil(300)).max(bare[&(*on, mx)]);
                    if depth.is_some_and(|d| d > allowed) {
                        bad.push(format!(
                            "{}, {name}, margin {mx},{my}, {on}: {over} pixels differ, at most by {most}, up to {depth:?} px in",
                            shot.name
                        ));
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}
