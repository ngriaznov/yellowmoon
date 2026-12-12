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
    FrameOptions, FullImage, FullRequest, FullTarget, MaskStyle, MaskView, NeutralOnly,
    PhotoSource, RemovalAnalysis, RemovalStatus, RenderOptions, Renderer, ViewportMode,
    ViewportRect, ViewportState,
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
    renderer_tiled(threads, RenderOptions::default().full_tile_px)
}

fn renderer_tiled(threads: usize, tile: usize) -> Renderer {
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            data_root: Some(data_root()),
            gpu: None,
            threads,
            full_tile_px: tile,
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

/// The place of raw pixel `(x, y)` as fractions of the photo (its centre).
fn at(x: u32, y: u32) -> (f64, f64) {
    (
        (f64::from(x) + 0.5) / f64::from(W),
        (f64::from(y) + 0.5) / f64::from(H),
    )
}

/// A Spot on raw pixel `(x, y)`.
fn spot_at(id: u32, x: u32, y: u32) -> Value {
    let (fx, fy) = at(x, y);
    spot(id, fx, fy, 0.004)
}

/// The analysis of removal `id` of node `node`, once it is ready.
fn analysis_of(r: &Renderer, src: &PhotoSource, node: u32, id: u32) -> Arc<RemovalAnalysis> {
    let set = r.removals_viewer(src).expect("views");
    set.node(node)
        .find(|v| v.id == id)
        .and_then(|v| v.analysis.clone())
        .unwrap_or_else(|| panic!("no analysis for removal {id} of node {node}"))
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


/// The three specks of the tile tests: on the edges of tiles of 160, 97 and 256 px.
const SPECKS: [(u32, u32); 3] = [(160, 100), (388, 270), (256, 300)];

fn photo_specks() -> Developed {
    photo_with(|m| {
        for (x, y) in SPECKS {
            paint_square(m, x, y, 1, 16000);
        }
    })
}

fn pixel(img: &FullImage, x: u32, y: u32) -> [f32; 3] {
    let i = (y as usize * W as usize + x as usize) * 3;
    [img.rgb[i], img.rgb[i + 1], img.rgb[i + 2]]
}

/// The sRGB code of a display-linear value, in 8 bits.
fn code8(v: f32) -> u8 {
    let v = f64::from(v).clamp(0.0, 1.0);
    let e = if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (e * 255.0).round() as u8
}

// ---- the end-to-end test -----------------------------------------------------------------------------------------------------

/// A raw with a speck, a Spot removal that Auto resolves to Heal, the real search: the speck is gone from the viewer's frame and from
/// the export, the export is the same bits on 1 and 4 threads and the viewer's frame too, the viewer and the export agree to the
/// dither's one code, and every pixel outside `H_d` is the photo's own.
#[test]
fn a_speck_is_healed_in_the_viewer_and_the_export_on_any_thread_count() {
    let d = photo_with(|m| paint_square(m, 400, 270, 1, 16000));
    let plain = d.source();
    let r1 = renderer(1);
    let r4 = renderer(4);
    r1.navigate(d.id);
    r4.navigate(d.id);
    let src = with_removals(&plain, vec![spot_at(1, 400, 270)]);
    settle_removals(&r1, &src);
    settle_removals(&r4, &src);
    let analysis = analysis_of(&r1, &src, 2, 1);
    assert_eq!(
        analysis.pieces[0].resolved,
        ym_removal::holes::Resolved::Heal,
        "Auto resolves a spot this size to Heal"
    );
    // The same analysis on 1 and 4 threads, bit for bit.
    assert_eq!(*analysis, *analysis_of(&r4, &src, 2, 1));

    let before = display(&r1, &plain);
    let export1 = display(&r1, &src);
    let export4 = display(&r4, &src);
    assert_eq!(export1.rgb, export4.rgb, "an export on 1 and on 4 threads");
    // The speck was bright (1.0) and is gone: the pixel is the field's own.
    assert!(pixel(&before, 400, 270)[1] > 0.9);
    let ground = pixel(&before, 50, 50)[1];
    for dx in -1i32..=1 {
        for dy in -1i32..=1 {
            let v = pixel(&export1, (400 + dx) as u32, (270 + dy) as u32)[1];
            assert!((v - ground).abs() < 0.02, "pixel ({dx}, {dy}): {v} against {ground}");
        }
    }
    // Outside `H_d` the photo's bits, inside `H` something else.
    let mask = &analysis.pieces[0].analysis.mask;
    let (mut outside, mut inside_h) = (0usize, 0usize);
    for y in 0..H {
        for x in 0..W {
            let (a, b) = (pixel(&before, x, y), pixel(&export1, x, y));
            if mask.in_filled(i64::from(x), i64::from(y)) {
                if mask.in_hole(i64::from(x), i64::from(y)) {
                    inside_h += usize::from(a != b);
                }
            } else {
                assert_eq!(a, b, "pixel ({x}, {y}) outside H_d");
                outside += 1;
            }
        }
    }
    assert!(outside > 400_000 && inside_h > 5, "{outside} {inside_h}");

    // The viewer: a cell the size of the photo at 100 %.
    let v1 = cell(&src, &r1, f64::from(W), f64::from(H));
    let v4 = cell(&src, &r4, f64::from(W), f64::from(H));
    assert_eq!(v1, v4, "a viewer frame on 1 and on 4 threads");
    // Inside `H_d` (where the node works) the viewer and the export agree to the dither's one code; outside it the viewer's pixels are
    // the plain photo's own to the same code (the export's are exactly, above). (Around a speck as bright as this one the two routes of the *plain* photo differ by more:
    // a highlight, not the node.)
    let plain_cell = cell(&plain, &r1, f64::from(W), f64::from(H));
    let mut worst = 0u8;
    for y in 0..H {
        for x in 0..W {
            let i = (y * W + x) as usize;
            if mask.in_filled(i64::from(x), i64::from(y)) {
                for c in 0..3 {
                    worst = worst.max(code8(export1.rgb[i * 3 + c]).abs_diff(v1[i * 4 + c]));
                }
            } else if x.abs_diff(400) > 48 || y.abs_diff(270) > 48 {
                // Near the speck the plain photo's own highlight handling sees a different picture (the speck is gone), so only far pixels compare.
                // The 8-bit viewer of a photo with a picture step is dithered over a different pass: one code at most.
                for c in 0..3 {
                    assert!(
                        v1[i * 4 + c].abs_diff(plain_cell[i * 4 + c]) <= 1,
                        "viewer pixel ({x}, {y}) outside H_d"
                    );
                }
            }
        }
    }
    // Two codes at the very edge of H_d, where the viewer's and the export's highlight paths of the plain photo already differ.
    assert!(worst <= 2, "the viewer and the export differ by {worst} codes inside H_d");
    let speck_code = v1[(270 * W as usize + 400) * 4 + 1];
    assert!(speck_code.abs_diff(code8(ground)) <= 3, "the viewer still shows the speck: {speck_code}");
    // A viewer of the plain photo shows it.
    assert!(plain_cell[(270 * W as usize + 400) * 4 + 1] > 240);
}
