//! The Object Removal node on the render (`docs/37-object-removal.md` sections 4, 7 and 9, task OR-07b): the plan, the CPU run, the
//! geometry, the key `m = w k`, the device route and Heal wired into the analysis worker.
//!
//! Every picture is made here: a raw from the test-only ARW writer (`Scene`) with a speck and a wire painted into its mosaic.
mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use serde_json::{Value, json};
use ym_color::display::OutputTarget;
use ym_core::pipeline::{
    FrameOptions, FullImage, FullRequest, FullTarget, NeutralOnly, PhotoSource, RemovalStatus,
    RenderOptions, Renderer, ViewportMode, ViewportRect, ViewportState,
};
use ym_core::settings::DevelopSettings;
use ym_gpu::queue::CancelToken;

const MODEL: &str = "ILCE-7RM4";
const W: u32 = 800;
const H: u32 = 540;

/// The photo: a flat field with a little noise, with the marks `paint` makes in its mosaic.
fn photo_with(paint: impl Fn(&mut [u16])) -> Developed {
    let scene = Scene::new(
        W,
        H,
        light("sony-ilce-7rm4", 4800.0),
        Layout::Uniform,
        0.08,
    )
    .noise(2e-4, 2e-6)
    .seed(5);
    let mut mosaic = scene.mosaic();
    paint(&mut mosaic);
    let dir = tempfile::tempdir().expect("temp dir");
    scene
        .builder(MODEL)
        .write_to(&dir.path().join("DSC00001.ARW"), &mosaic)
        .expect("write the raw");
    Developed::open(dir)
}

/// A square of raw values set to `value` (the speck), centred on `(cx, cy)`.
fn paint_square(m: &mut [u16], cx: u32, cy: u32, half: u32, value: u16) {
    for y in cy - half..=cy + half {
        for x in cx - half..=cx + half {
            m[(y * W + x) as usize] = value;
        }
    }
}

fn renderer(threads: usize) -> Renderer {
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            data_root: Some(data_root()),
            gpu: None,
            threads,
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

fn picture(from: Value, to: Value) -> Value {
    json!({ "from": { "node": from, "port": "picture" }, "to": { "node": to, "port": "picture" } })
}

fn line(ids: &[u32]) -> Vec<Value> {
    let mut links = Vec::new();
    let mut from = json!("input");
    for id in ids {
        links.push(picture(from, json!(id)));
        from = json!(id);
    }
    links.push(picture(from, json!("output")));
    links
}

fn graph(nodes: Vec<Value>, links: Vec<Value>) -> DevelopSettings {
    let mut items = vec![json!({ "id": 1 })];
    items.extend(nodes);
    let doc = json!({ "nodes": { "items": items, "links": links } });
    serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a valid graph")
        .0
}

fn removal_node(id: u32, removals: Vec<Value>) -> Value {
    json!({ "id": id, "kind": "removal", "pos": [id, 0.0], "removals": removals })
}

fn spot(id: u32, x: f64, y: f64, radius: f64) -> Value {
    json!({ "id": id, "select": { "kind": "spot", "center": [x, y], "radius": radius } })
}

/// The photo with one Removal node (2) after Main.
fn with_removals(src: &PhotoSource, removals: Vec<Value>) -> PhotoSource {
    src.with_settings(graph(vec![removal_node(2, removals)], line(&[1, 2])))
}

fn wait_until(what: &str, secs: u64, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(secs);
    while !done() {
        assert!(Instant::now() < end, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Asks as a viewer does and waits for the analyses.
fn settle_removals(r: &Renderer, src: &PhotoSource) {
    let _ = r.removals_viewer(src).expect("views");
    wait_until("the removal worker", 120, || !r.removal_worker_alive(src.id));
}

fn display(r: &Renderer, src: &PhotoSource) -> FullImage {
    r.render_full(
        src,
        &FullRequest {
            target: FullTarget::DisplayLinear(OutputTarget::Srgb),
        },
        &CancelToken::new(),
    )
    .expect("render")
}

fn cell(src: &PhotoSource, r: &Renderer, w: f64, h: f64) -> Vec<u8> {
    let mut st = ViewportState::new(ViewportRect::cell(w, h, 1.0));
    st.mode = ViewportMode::Percent { value: 100.0 };
    r.viewport_frame(
        src,
        &st,
        &FrameOptions {
            no_cache: true,
            ..FrameOptions::default()
        },
        &CancelToken::new(),
    )
    .expect("frame")
    .rgba
}

#[test]
fn smoke_a_speck_is_healed() {
    let d = photo_with(|m| paint_square(m, 400, 270, 1, 16000));
    let r = renderer(0);
    r.navigate(d.id);
    let plain = d.source();
    let src = with_removals(&plain, vec![spot(1, 0.5, 0.5, 0.004)]);
    settle_removals(&r, &src);
    let set = r.removals_viewer(&src).expect("views");
    for v in &set.views {
        eprintln!("removal {} status {:?}", v.id, v.status);
        if let Some(a) = &v.analysis {
            for p in &a.pieces {
                eprintln!("  piece {} t {:.5} band {:.2} {:?}", p.index, p.thickness, p.band_px, std::mem::discriminant(&p.analysis.base));
            }
        }
    }
    assert!(
        set.views
            .iter()
            .all(|v| v.status == RemovalStatus::Ready)
    );
    let before = display(&r, &plain);
    let after = display(&r, &src);
    let at = |img: &FullImage| {
        let i = (270 * W as usize + 400) * 3;
        [img.rgb[i], img.rgb[i + 1], img.rgb[i + 2]]
    };
    eprintln!("before {:?} after {:?}", at(&before), at(&after));
    let changed = before.rgb.iter().zip(&after.rgb).filter(|(a, b)| a != b).count();
    eprintln!("changed values {changed}; far {:?}", &before.rgb[(50 * W as usize + 50) * 3..][..3]);
    let far = (50 * W as usize + 50) * 3;
    assert_eq!(&before.rgb[far..far + 3], &after.rgb[far..far + 3]);
    assert_ne!(at(&before), at(&after));
}
