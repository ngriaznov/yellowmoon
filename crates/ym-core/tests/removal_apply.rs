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
use ym_core::app::gpu::GpuStages;
use ym_core::export::{ExportContext, ExportControl, ExportParams, ExportPhoto, export_photo};
use ym_core::pipeline::{
    FrameOptions, FullImage, FullRequest, FullTarget, MaskStyle, MaskView, NeutralOnly,
    PhotoSource, RemovalAnalysis, RenderOptions, Renderer, ViewportMode, ViewportRect,
    ViewportState, grain_reaches,
};
use ym_core::settings::DevelopSettings;
use ym_export::{BitDepth, ColorSpace, ExportOptions, FormatKind, IfExists};
use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
use ym_gpu::queue::CancelToken;

const MODEL: &str = "ILCE-7RM4";
const W: u32 = 800;
const H: u32 = 540;

/// The photo: a flat field with a little noise, with the marks `paint` makes in its mosaic.
fn photo_with(paint: impl Fn(&mut [u16])) -> Developed {
    let scene = Scene::new(W, H, light("sony-ilce-7rm4", 4800.0), Layout::Uniform, 0.08)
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
    wait_until("the removal worker", 120, || {
        !r.removal_worker_alive(src.id)
    });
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
            assert!(
                (v - ground).abs() < 0.02,
                "pixel ({dx}, {dy}): {v} against {ground}"
            );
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
    assert!(
        worst <= 2,
        "the viewer and the export differ by {worst} codes inside H_d"
    );
    let speck_code = v1[(270 * W as usize + 400) * 4 + 1];
    assert!(
        speck_code.abs_diff(code8(ground)) <= 3,
        "the viewer still shows the speck: {speck_code}"
    );
    // A viewer of the plain photo shows it.
    assert!(plain_cell[(270 * W as usize + 400) * 4 + 1] > 240);
}

// ---- the key ---------------------------------------------------------------------------------------------------------------

fn corrector(id: u32, ev: f64) -> Value {
    json!({ "id": id, "kind": "corrector", "pos": [id, 0.0], "trim": { "exposure_ev": ev } })
}

/// A live Removal node's key is `m = w k`: a corrector keyed from it makes the +1 EV picture where the removal has weight 1 (inside
/// `H`), the 0 EV picture outside `H_d`, and something between them in the ramp.
#[test]
fn a_removal_nodes_key_is_its_weight_so_a_keyed_corrector_follows_the_hole() {
    let d = photo_with(|m| paint_square(m, 400, 270, 1, 16000));
    let plain = d.source();
    let r = renderer(2);
    r.navigate(d.id);
    // Node 5 sits off to the side (its picture goes nowhere); its key feeds the corrector 3.
    let mut links = line(&[1, 3]);
    links.push(picture(json!(1), json!(5)));
    links.push(json!({ "from": { "node": 5, "port": "key" }, "to": { "node": 3, "port": "key" } }));
    let keyed = plain.with_settings(graph(
        vec![
            corrector(3, 1.0),
            removal_node(5, vec![spot_at(1, 400, 270)]),
        ],
        links,
    ));
    settle_removals(&r, &keyed);
    let flat = |ev: f64| plain.with_settings(graph(vec![corrector(3, ev)], line(&[1, 3])));
    let (up, zero) = (display(&r, &flat(1.0)), display(&r, &flat(0.0)));
    let out = display(&r, &keyed);
    let mask = &analysis_of(&r, &keyed, 5, 1).pieces[0].analysis.mask;
    let (mut in_hole, mut between, mut outside) = (0usize, 0usize, 0usize);
    for y in 0..H {
        for x in 0..W {
            let (o, u, z) = (pixel(&out, x, y), pixel(&up, x, y), pixel(&zero, x, y));
            if mask.in_hole(i64::from(x), i64::from(y)) {
                assert_eq!(o, u, "pixel ({x}, {y}) in H is the +1 EV picture");
                in_hole += 1;
            } else if !mask.in_filled(i64::from(x), i64::from(y)) {
                assert_eq!(o, z, "pixel ({x}, {y}) outside H_d is the 0 EV picture");
                outside += 1;
            } else if o != u && o != z {
                between += 1;
            }
        }
    }
    assert!(in_hole > 3 && outside > 400_000, "{in_hole} {outside}");
    assert!(between > 0, "the ramp between H and H_d is neither picture");
}

/// Show mask of a Removal node: `w k` as grey, 1 in the hole and 0 far away, the same on any thread count.
#[test]
fn show_mask_of_a_removal_node_is_its_weight() {
    let d = photo_with(|m| paint_square(m, 400, 270, 1, 16000));
    let plain = d.source();
    let src = with_removals(&plain, vec![spot_at(1, 400, 270)]);
    let frame = |threads: usize| {
        let r = renderer(threads);
        r.navigate(d.id);
        settle_removals(&r, &src);
        let mut st = ViewportState::new(ViewportRect::cell(f64::from(W), f64::from(H), 1.0));
        st.mode = ViewportMode::Percent { value: 100.0 };
        st.mask_view = Some(MaskView {
            inner: None,
            node: 2,
            style: MaskStyle::MaskOnly,
            row: None,
            depth: false,
            face: None,
            spots: None,
        });
        r.viewport_frame(
            &src,
            &st,
            &FrameOptions {
                no_cache: true,
                ..FrameOptions::default()
            },
            &CancelToken::new(),
        )
        .expect("frame")
        .rgba
    };
    let (a, b) = (frame(1), frame(4));
    assert_eq!(a, b, "Show mask on 1 and on 4 threads");
    let at_px = |x: u32, y: u32| a[((y * W + x) * 4 + 1) as usize];
    assert_eq!(at_px(400, 270), 255, "weight 1 in the hole");
    assert_eq!(at_px(40, 40), 0, "weight 0 far away");
}

// ---- tiles -----------------------------------------------------------------------------------------------------------------

/// A tile with its widened area equals the whole frame: three specks on tile edges, two removals in one node and a second Removal node
/// after the first, exported in tiles of 97, 160 and 256 px on 1, 3 and 4 threads, all bit-equal to one tile.
#[test]
fn tiles_equal_the_whole_frame_for_any_tile_size_and_thread_count() {
    let d = photo_specks();
    let plain = d.source();
    let nodes = vec![
        removal_node(
            2,
            vec![
                spot_at(1, SPECKS[0].0, SPECKS[0].1),
                spot_at(2, SPECKS[1].0, SPECKS[1].1),
            ],
        ),
        removal_node(3, vec![spot_at(1, SPECKS[2].0, SPECKS[2].1)]),
    ];
    let src = plain.with_settings(graph(nodes, line(&[1, 2, 3])));
    let whole = renderer_tiled(1, 4096);
    whole.navigate(d.id);
    settle_removals(&whole, &src);
    let reference = display(&whole, &src);
    let before = display(&whole, &plain);
    assert_ne!(reference.rgb, before.rgb, "the removals did something");
    for (x, y) in SPECKS {
        let v = pixel(&reference, x, y)[1];
        assert!(v < 0.2, "speck ({x}, {y}) gone: {v}");
    }
    for tile in [97usize, 160, 256] {
        for threads in [1usize, 3, 4] {
            let r = renderer_tiled(threads, tile);
            r.navigate(d.id);
            settle_removals(&r, &src);
            assert!(
                display(&r, &src).rgb == reference.rgb,
                "tile {tile} on {threads} threads differs from the whole frame"
            );
        }
    }
}

// ---- the device ------------------------------------------------------------------------------------------------------------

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
            eprintln!("\n* GPU TESTS SKIPPED in removal_apply: {e}\n");
            None
        }
    }
}

/// With the device on, a photo with a live Removal node stays on the device (OR-13): no CPU reason, and the frame and the export
/// match the CPU renderer's.
#[test]
fn with_the_device_a_live_removal_node_stays_on_the_device_and_matches_the_cpu_renderer() {
    let Some(gpu) = gpu() else { return };
    let d = photo_with(|m| paint_square(m, 400, 270, 1, 16000));
    let src = with_removals(&d.source(), vec![spot_at(1, 400, 270)]);
    let cpu = renderer(2);
    cpu.navigate(d.id);
    settle_removals(&cpu, &src);
    let dev = Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            data_root: Some(data_root()),
            gpu: Some(gpu),
            gpu_stages: GpuStages::ALL,
            threads: 2,
            ..RenderOptions::default()
        },
    )
    .expect("render thread");
    dev.navigate(d.id);
    settle_removals(&dev, &src);
    // The device's raw group is not the CPU's to the bit (`docs/17`), so the removal photo is held to the plain photo's own distance:
    // the node adds nothing to it.
    let worst = |a: &FullImage, b: &FullImage| {
        a.rgb
            .iter()
            .zip(&b.rgb)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let plain = d.source();
    let base = worst(&display(&cpu, &plain), &display(&dev, &plain));
    let with = worst(&display(&cpu, &src), &display(&dev, &src));
    eprintln!("device against CPU, max abs: plain {base}, with the node {with}");
    assert!(
        with <= base.max(1e-4) * 1.01,
        "the export: {with} against the plain photo's {base}"
    );
    let state = {
        let mut st = ViewportState::new(ViewportRect::cell(f64::from(W), f64::from(H), 1.0));
        st.mode = ViewportMode::Percent { value: 100.0 };
        st
    };
    let ask = |r: &Renderer| {
        r.viewport_frame(
            &src,
            &state,
            &FrameOptions {
                no_cache: true,
                ..FrameOptions::default()
            },
            &CancelToken::new(),
        )
        .expect("frame")
    };
    let (a, b) = (ask(&cpu), ask(&dev));
    eprintln!(
        "frame: device {:?}, refused {}, reason {:?}, notes {:?}",
        b.report.device, b.report.device_refused, b.report.cpu_reason, b.report.notes
    );
    assert!(
        !b.report.device_refused && b.report.cpu_reason.is_none(),
        "the frame stays on the device: {:?}",
        b.report.cpu_reason
    );
    assert!(
        !b.report.notes.iter().any(|n| n.contains("Object Removal")),
        "no note about the node: {:?}",
        b.report.notes
    );
    let off = a
        .rgba
        .iter()
        .zip(&b.rgba)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0);
    eprintln!("frame, max code difference {off}");
    assert!(off <= 2, "the frame differs by {off} codes");
}

// ---- a thin wire -----------------------------------------------------------------------------------------------------------

/// A photo of patches with a one-pixel wire of raw 16000 along row 270, across the edges of the patches.
fn wire_photo() -> Developed {
    let scene = Scene::new(
        W,
        H,
        light("sony-ilce-7rm4", 4800.0),
        Layout::Patchwork,
        0.3,
    )
    .noise(2e-4, 2e-6)
    .seed(5);
    let mut mosaic = scene.mosaic();
    for x in 150..650 {
        mosaic[(270 * W + x) as usize] = 16000;
        mosaic[(271 * W + x) as usize] = 16000;
    }
    let dir = tempfile::tempdir().expect("temp dir");
    scene
        .builder(MODEL)
        .write_to(&dir.path().join("DSC00002.ARW"), &mosaic)
        .expect("write the raw");
    Developed::open(dir)
}

fn wire_stroke(id: u32, size: f64) -> Value {
    let (x0, y) = at(150, 270);
    let (x1, _) = at(649, 270);
    json!({ "id": id, "select": { "kind": "brush", "strokes": [ { "size": size, "points": [[x0, y + 0.5 / f64::from(H)], [x1, y + 0.5 / f64::from(H)]] } ] } })
}

/// A thin wire across patches takes the diffusion path (the real search chooses it: a piece under `0.0015 L` whose rim a source does not
/// match): the wire is gone from the export, the bits are the same on 1 and 4 threads and in tiles of 97 px, and outside `H_d` the
/// photo's own.
#[test]
fn a_thin_wire_takes_the_diffusion_path_and_is_gone_on_any_thread_count_and_tile() {
    let d = wire_photo();
    let plain = d.source();
    let src = with_removals(&plain, vec![wire_stroke(1, 0.003)]);
    let r1 = renderer(1);
    r1.navigate(d.id);
    settle_removals(&r1, &src);
    let analysis = analysis_of(&r1, &src, 2, 1);
    assert!(
        analysis
            .pieces
            .iter()
            .any(|p| matches!(p.analysis.base, ym_color::removal::Base::Diffuse { .. })),
        "the wire is a thin piece on the diffusion path"
    );
    let out1 = display(&r1, &src);
    let before = display(&r1, &plain);
    let r4 = renderer_tiled(4, 97);
    r4.navigate(d.id);
    settle_removals(&r4, &src);
    assert!(
        display(&r4, &src).rgb == out1.rgb,
        "1 thread whole, 4 threads in tiles of 97"
    );
    // The wire is far brighter than its neighbours before and no brighter than them after (the patches' own edges run through it).
    let (mut close, mut total) = (0usize, 0usize);
    for x in 200..600u32 {
        let near = pixel(&out1, x, 266)[1].max(pixel(&out1, x, 275)[1]);
        let (w0, w1) = (pixel(&before, x, 270)[1], pixel(&out1, x, 270)[1]);
        assert!(w0 > 0.9, "the wire is there before: {w0} against {near}");
        total += 1;
        close += usize::from(w1 <= near * 1.1 + 0.005);
    }
    assert!(
        close * 10 >= total * 9,
        "{close} of {total} wire pixels are no brighter than their neighbours"
    );
    // Outside `H_d` of every piece the photo's bits.
    let masks: Vec<_> = analysis.pieces.iter().map(|p| &p.analysis.mask).collect();
    let mut changed_outside = 0usize;
    for y in 0..H {
        for x in 0..W {
            let near_wire = masks
                .iter()
                .any(|m| m.in_filled(i64::from(x), i64::from(y)));
            if !near_wire && pixel(&before, x, y) != pixel(&out1, x, y) {
                changed_outside += 1;
            }
        }
    }
    assert_eq!(changed_outside, 0);
}

// ---- the export pipeline itself ---------------------------------------------------------------------------------------------

/// Exports `settings` of the photo through `export_photo` (the app's and the CLI's one path) to a PNG; the file's bytes, or the sentence.
fn export_file(
    d: &Developed,
    r: Renderer,
    settings: &DevelopSettings,
    out: &std::path::Path,
) -> Result<Vec<u8>, String> {
    let ctx = ExportContext::new(r).with_home(Some(out.to_path_buf()));
    let mut photo = ExportPhoto::from_session(&d.session, d.id).expect("export photo");
    photo.source = photo.source.with_settings(settings.clone());
    let opts = ExportOptions {
        format: FormatKind::Png,
        bit_depth: BitDepth::Sixteen,
        color_space: ColorSpace::Srgb,
        destination: Some(out.to_path_buf()),
        if_exists: IfExists::Replace,
        ..ExportOptions::default()
    };
    let report = export_photo(
        &ctx,
        &photo,
        &ExportParams::new(opts),
        &ExportControl::none(),
    )
    .map_err(|e| e.to_string())?;
    Ok(std::fs::read(&report.path).expect("read the export"))
}

/// `export_photo` with a Heal removal: a file is written, it has the speck healed (not the plain photo's bytes), it is the same bytes on 1
/// and 4 threads, and the export made its own analysis once (the check before the render makes it and the render takes it, `docs/37` section 15, OR-07c). A
/// removal that can't be made (a Fill, not built yet) refuses the export with its sentence and writes nothing.
#[test]
fn export_photo_heals_the_speck_and_refuses_a_removal_that_cannot_be_made() {
    let d = photo_with(|m| paint_square(m, 400, 270, 1, 16000));
    let plain = d.source();
    let src = with_removals(&plain, vec![spot_at(1, 400, 270)]);
    let dir = tempfile::tempdir().expect("temp dir");
    let (r1, r4) = (renderer(1), renderer(4));
    r1.navigate(d.id);
    r4.navigate(d.id);
    let before = r1.removal_export_analyses(d.id);
    let a = export_file(&d, r1.clone(), &src.settings, &dir.path().join("a")).expect("the export");
    assert_eq!(
        r1.removal_export_analyses(d.id) - before,
        1,
        "an export analyses once: the check before the render makes it and the render takes it (OR-07c)"
    );
    let b = export_file(&d, r4, &src.settings, &dir.path().join("b")).expect("the export");
    assert_eq!(a, b, "the file on 1 and on 4 threads");
    let p = export_file(&d, renderer(1), &plain.settings, &dir.path().join("c")).expect("plain");
    assert_ne!(a, p, "the removal changed the file");
    // A Spot this size is a Fill, and this renderer has no Fill model (no weights in the test data folder): the export is refused.
    let big = with_removals(&plain, vec![spot(1, 0.5, 0.5, 0.012)]);
    let err =
        export_file(&d, renderer(1), &big.settings, &dir.path().join("d")).expect_err("refused");
    assert!(err.contains("no Fill model"), "{err}");
    assert!(!dir.path().join("d").exists() || names_in(&dir.path().join("d")).is_empty());
}

/// The worker's Heal analyses (a Spot's and a thin wire's) are the same bits on 1, 3 and 4 threads.
#[test]
fn the_workers_heal_analyses_are_the_same_on_1_3_and_4_threads() {
    let speck = photo_with(|m| paint_square(m, 400, 270, 1, 16000));
    let wire = wire_photo();
    for (d, removal, node_pieces) in [
        (&speck, spot_at(1, 400, 270), 1usize),
        (&wire, wire_stroke(1, 0.003), 1),
    ] {
        let src = with_removals(&d.source(), vec![removal]);
        let mut seen: Vec<Arc<RemovalAnalysis>> = Vec::new();
        for threads in [1usize, 3, 4] {
            let r = renderer(threads);
            r.navigate(d.id);
            settle_removals(&r, &src);
            seen.push(analysis_of(&r, &src, 2, 1));
        }
        assert_eq!(seen[0].pieces.len(), node_pieces);
        assert!(
            *seen[0] == *seen[1] && *seen[0] == *seen[2],
            "analyses differ with the thread count"
        );
    }
}

// ---- geometry ----------------------------------------------------------------------------------------------------------------

/// The photo with a Removal node after Main and the Input's `orientation` and `crop` (`docs/37` section 4.5: the selection is in the
/// photo's frame; the render is quarter-turned, straightened and cropped after).
fn framed(src: &PhotoSource, input: Value, removals: Vec<Value>) -> PhotoSource {
    let mut input = input;
    input["id"] = json!("input");
    let doc = json!({ "nodes": {
        "items": [ input, { "id": 1 }, removal_node(2, removals) ],
        "links": line(&[1, 2]) } });
    src.with_settings(
        serde_json::from_value::<DevelopSettings>(doc)
            .expect("a document")
            .validated()
            .expect("a valid graph")
            .0,
    )
}

fn brightest(img: &FullImage) -> f32 {
    img.rgb.iter().copied().fold(0.0, f32::max)
}

/// The speck is healed whatever the geometry puts between the photo and the render: a quarter turn, a straightened crop (which resamples
/// the node's input) and a view at a quarter size (the reduced render's scale 4), each the same bits on 1 and 4 threads.
#[test]
fn the_speck_is_healed_under_a_quarter_turn_a_straightened_crop_and_a_reduced_view() {
    let d = photo_with(|m| paint_square(m, 400, 270, 1, 16000));
    let plain = d.source();
    let r1 = renderer(1);
    let r4 = renderer(4);
    r1.navigate(d.id);
    r4.navigate(d.id);
    let inputs = [
        json!({ "orientation": 90 }),
        json!({ "crop": { "rect": { "x": 0.2, "y": 0.2, "width": 0.6, "height": 0.6 }, "angle_deg": 3.0,
            "aspect": "original", "auto": false } }),
        json!({ "crop": { "rect": { "x": 0.25, "y": 0.1, "width": 0.5, "height": 0.8 }, "angle_deg": 0.0,
            "aspect": "original", "auto": false }, "orientation": 270 }),
    ];
    for input in inputs {
        let without = framed(&plain, input.clone(), Vec::new());
        let with = framed(&plain, input.clone(), vec![spot_at(1, 400, 270)]);
        settle_removals(&r1, &with);
        settle_removals(&r4, &with);
        let (a, b) = (display(&r1, &without), brightest_after(&r1, &with));
        assert!(
            brightest(&a) > 0.5,
            "the speck is in the picture without the node ({input})"
        );
        assert!(b < 0.2, "the speck is gone with the node: {b} ({input})");
        assert!(
            display(&r1, &with).rgb == display(&r4, &with).rgb,
            "1 and 4 threads ({input})"
        );
    }
    // A view at a quarter of the photo's size: the render is reduced (the analysis is not), and the speck is much weaker in it.
    let with = with_removals(&plain, vec![spot_at(1, 400, 270)]);
    settle_removals(&r1, &with);
    let fit = |src: &PhotoSource, r: &Renderer| {
        let st = ViewportState::new(ViewportRect::cell(
            f64::from(W) / 4.0,
            f64::from(H) / 4.0,
            1.0,
        ));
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
    };
    let (before, after) = (fit(&plain, &r1), fit(&with, &r1));
    assert_eq!(after, fit(&with, &r4), "a reduced view on 1 and 4 threads");
    let top = |p: &[u8]| p.chunks(4).map(|c| c[1]).max().unwrap_or(0);
    assert!(
        top(&before) > 100,
        "the speck shows in the reduced view: {}",
        top(&before)
    );
    // Gone, to the noise: the reduced picture's filter spreads the speck past the hole, so the node widens the hole by the filter's reach at
    // a reduced render (`docs/37` section 15, OR-07c; `a_reduced_view_has_a_healed_mark_gone_and_equal_to_the_reduced_export` measures it).
    assert!(
        top(&after) + 25 < top(&before),
        "weaker with the node: {} against {}",
        top(&after),
        top(&before)
    );
}

fn brightest_after(r: &Renderer, src: &PhotoSource) -> f32 {
    brightest(&display(r, src))
}

// ---- a reduced view ------------------------------------------------------------------------------------------------------

/// The viewer's frame of `src` in a cell of `w` by `h` pixels (the photo fitted in it).
fn fit_cell(src: &PhotoSource, r: &Renderer, w: f64, h: f64) -> Vec<u8> {
    let st = ViewportState::new(ViewportRect::cell(w, h, 1.0));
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

/// The export's display-linear picture reduced to `cw` by `ch` pixels by area (a box filter over the pixels each covers), in 8-bit
/// codes (not rounded), the green channel.
fn area_codes(img: &FullImage, cw: usize, ch: usize) -> Vec<f64> {
    let (sx, sy) = (f64::from(W) / cw as f64, f64::from(H) / ch as f64);
    let mut out = Vec::with_capacity(cw * ch);
    for j in 0..ch {
        for i in 0..cw {
            let (x0, x1) = (i as f64 * sx, (i + 1) as f64 * sx);
            let (y0, y1) = (j as f64 * sy, (j + 1) as f64 * sy);
            let (mut sum, mut wsum) = (0.0, 0.0);
            for y in y0.floor() as usize..(y1.ceil() as usize).min(H as usize) {
                let wy = (y1.min(y as f64 + 1.0) - y0.max(y as f64)).max(0.0);
                for x in x0.floor() as usize..(x1.ceil() as usize).min(W as usize) {
                    let wx = (x1.min(x as f64 + 1.0) - x0.max(x as f64)).max(0.0);
                    sum += wx * wy * f64::from(img.rgb[(y * W as usize + x) * 3 + 1]);
                    wsum += wx * wy;
                }
            }
            out.push(srgb_code(sum / wsum));
        }
    }
    out
}

fn srgb_code(v: f64) -> f64 {
    let v = v.clamp(0.0, 1.0);
    255.0
        * if v <= 0.003_130_8 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
}

/// What a reduced view of a photo with one removal measures (`docs/37` section 15, OR-07c): in 8-bit codes (green).
struct Reduced {
    /// The node's viewer frame against the frame of the photo without the mark, over the region the removal may touch.
    view_vs_clean: f64,
    /// The node's viewer frame against the node's full-resolution export reduced by area, over the same region.
    view_vs_export: f64,
    /// The same, for the photo without the mark (the two pipelines' own difference, not the node's).
    clean_view_vs_export: f64,
    /// The node's viewer frame against the plain photo's, outside the region and a margin of 6 pixels around it.
    outside: f64,
    /// The standard deviation of the clean frame over a patch away from the mark (the photo's noise at this scale).
    noise: f64,
}

#[allow(clippy::too_many_arguments)]
fn measure_reduced(
    plain: &PhotoSource,
    clean: &PhotoSource,
    with: &PhotoSource,
    r: &Renderer,
    rc: &Renderer,
    full_clean: &FullImage,
    full_with: &FullImage,
    cell: (usize, usize),
    region_px: (i64, i64, i64, i64),
) -> Reduced {
    let (cw, ch) = cell;
    let (vp, vc, vw) = (
        fit_cell(plain, r, cw as f64, ch as f64),
        fit_cell(clean, rc, cw as f64, ch as f64),
        fit_cell(with, r, cw as f64, ch as f64),
    );
    let (rc_codes, rw_codes) = (
        area_codes(full_clean, cw, ch),
        area_codes(full_with, cw, ch),
    );
    let (sx, sy) = (cw as f64 / f64::from(W), ch as f64 / f64::from(H));
    let (x0, x1) = (
        (region_px.0 as f64 * sx).floor() as i64,
        (region_px.2 as f64 * sx).ceil() as i64,
    );
    let (y0, y1) = (
        (region_px.1 as f64 * sy).floor() as i64,
        (region_px.3 as f64 * sy).ceil() as i64,
    );
    let g = |v: &[u8], i: usize| f64::from(v[i * 4 + 1]);
    let mut out = Reduced {
        view_vs_clean: 0.0,
        view_vs_export: 0.0,
        clean_view_vs_export: 0.0,
        outside: 0.0,
        noise: 0.0,
    };
    for y in 0..ch as i64 {
        for x in 0..cw as i64 {
            let i = y as usize * cw + x as usize;
            let inside = x >= x0 && x < x1 && y >= y0 && y < y1;
            let near = x >= x0 - 6 && x < x1 + 6 && y >= y0 - 6 && y < y1 + 6;
            if inside {
                out.view_vs_clean = out.view_vs_clean.max((g(&vw, i) - g(&vc, i)).abs());
                out.view_vs_export = out.view_vs_export.max((g(&vw, i) - rw_codes[i]).abs());
                out.clean_view_vs_export = out
                    .clean_view_vs_export
                    .max((g(&vc, i) - rc_codes[i]).abs());
            } else if !near {
                out.outside = out.outside.max((g(&vw, i) - g(&vp, i)).abs());
            }
        }
    }
    // The noise: a 20 by 20 patch of the clean frame at the top left.
    let patch: Vec<f64> = (4..24)
        .flat_map(|y| (4..24).map(move |x| (x, y)))
        .map(|(x, y)| g(&vc, y * cw + x))
        .collect();
    let mean = patch.iter().sum::<f64>() / patch.len() as f64;
    out.noise = (patch.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / patch.len() as f64).sqrt();
    out
}

/// The three reduced scales of the acceptance: 1 over 2, 1 over 4 and a Fit that is not a whole reduction (0.3).
const REDUCED_CELLS: [(usize, usize); 3] = [(400, 270), (200, 135), (240, 162)];

/// A mark on a flat field, removed by `method` (`"heal"` or `"fill"`), looked at in reduced views (`docs/37` section 15, OR-07c).
///
/// The removal's reduced render must be the photo with the mark gone, and must be what the full-resolution render gives once it is
/// reduced. Over the region the removal may touch (the hole and its band, grown by the reach of the reduction, `3 k + 2` photo pixels,
/// `k` the photo pixels of a view pixel), in 8-bit display codes of the green channel:
///
/// * the viewer's frame is the frame of the photo that never had the mark to within **3 noise sigmas + 1 code** (the photo's own noise at that
///   scale: the residual of the mark is at the noise level, not 25 codes under the mark);
/// * it is the export's picture reduced by area to within **2 codes more than the same two pipelines differ on the clean photo** (R7 and
///   R8 are skipped in a reduced view, and the view filters differently from a box; the node adds at most this), and for a Fill 3 noise
///   sigmas more (its grain is each render's own draw);
/// * outside the region and 6 pixels more the frame is the plain photo's, **exactly**.
///
/// At this photo's ground level one 8-bit code is 0.0022 LogC4 codes (0.034 stop: the display curve moves 30 codes a stop there, a stop
/// being 0.0648 of a LogC4 code), so 3 sigmas + 1 code is about 0.008 LogC4 codes.
fn reduced_views_have_the_mark_gone(
    method: &str,
    analyser: Option<Arc<ym_core::pipeline::RemovalAnalyser>>,
) {
    let d = photo_with(|m| paint_square(m, 400, 270, 1, 16000));
    let clean_d = photo_with(|_| {});
    let (plain, clean) = (d.source(), clean_d.source());
    let build = || {
        Renderer::new(
            Arc::new(NeutralOnly),
            RenderOptions {
                data_root: Some(data_root()),
                gpu: None,
                threads: 1,
                removal_analyser: analyser.clone(),
                ..RenderOptions::default()
            },
        )
        .expect("render thread")
    };
    let (r, rc) = (build(), build());
    r.navigate(d.id);
    rc.navigate(clean_d.id);
    let mut row = spot_at(1, 400, 270);
    row["method"] = json!(method);
    let with = with_removals(&plain, vec![row]);
    settle_removals(&r, &with);
    let analysis = analysis_of(&r, &with, 2, 1);
    let m = analysis.pieces[0].analysis.mask.window;
    let (full_clean, full_with) = (display(&rc, &clean), display(&r, &with));
    for (cw, ch) in REDUCED_CELLS {
        let k = f64::from(W) / cw as f64;
        let grow = (3.0 * k).ceil() as i64 + 2;
        let region = (m.x - grow, m.y - grow, m.x1() + grow, m.y1() + grow);
        let x = measure_reduced(
            &plain,
            &clean,
            &with,
            &r,
            &rc,
            &full_clean,
            &full_with,
            (cw, ch),
            region,
        );
        println!(
            "{method} {cw}x{ch}: vs clean {:.1} (noise {:.2}); vs export {:.1} (clean vs export {:.1}); outside {:.1}",
            x.view_vs_clean, x.noise, x.view_vs_export, x.clean_view_vs_export, x.outside
        );
        assert!(
            x.view_vs_clean <= 3.0 * x.noise + 1.0,
            "{method} {cw}x{ch}: the mark's residual is {:.1} codes, the noise {:.2}",
            x.view_vs_clean,
            x.noise
        );
        // A Fill's grain is each render's own draw (the noise is made from the render's pixels, `docs/37` section 4.3), so two renders of
        // one photo differ by two draws of the noise there: 3 more sigmas. A Heal copies the photo's own pixels and has no such term.
        let draws = if method == "fill" { 3.0 * x.noise } else { 0.0 };
        assert!(
            x.view_vs_export <= x.clean_view_vs_export + 2.0 + draws,
            "{method} {cw}x{ch}: the reduced view differs from the reduced export by {:.1} codes (the pipelines' own {:.1})",
            x.view_vs_export,
            x.clean_view_vs_export
        );
        assert_eq!(
            x.outside, 0.0,
            "{method} {cw}x{ch}: pixels outside the region changed"
        );
    }
}

#[test]
fn a_reduced_view_has_a_healed_mark_gone_and_equal_to_the_reduced_export() {
    reduced_views_have_the_mark_gone("heal", None);
}

/// The same with Fill (Big-LaMa's content): skipped, saying so, where the weights are not in `data/models/inpaint`
/// (`tools/fetch/inpaint.sh`); `YM_REQUIRE_INPAINT=1` makes that a failure.
#[test]
fn a_reduced_view_has_a_filled_mark_gone_and_equal_to_the_reduced_export() {
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    if !data
        .join("models/inpaint/big_lama.f16.safetensors")
        .exists()
    {
        assert!(
            std::env::var_os("YM_REQUIRE_INPAINT").is_none_or(|v| v == "0" || v.is_empty()),
            "no Big-LaMa weights in data/models/inpaint"
        );
        println!("SKIPPED: no Big-LaMa weights in data/models/inpaint (tools/fetch/inpaint.sh)");
        return;
    }
    reduced_views_have_the_mark_gone(
        "fill",
        Some(ym_core::pipeline::RemovalAnalyser::built_in_at(&data)),
    );
}

// ---- the grain's bound (OR-F12) -------------------------------------------------------------------------------------------------

/// The photo with a fine pattern a pixel or two wide in a square round `(600, 135)`: no block of a ring there is calm.
fn photo_with_weave() -> Developed {
    photo_with(|m| {
        for y in 85..185u32 {
            for x in 550..650u32 {
                let hash = (x / 2)
                    .wrapping_mul(0x9E37_79B9)
                    .wrapping_add((y / 2).wrapping_mul(0x85EB_CA6B));
                let gain =
                    0.8 + 0.4 * f64::from((hash.wrapping_mul(0xC2B2_AE35) >> 24) & 0xFF) / 255.0;
                let i = (y * W + x) as usize;
                let above = f64::from(m[i].saturating_sub(512)) * gain;
                m[i] = 512 + above.round() as u16;
            }
        }
    })
}

/// The grain of a hole with no calm block round it is bounded by the photo's noise, measured elsewhere; a hole on the clean field
/// keeps its grain. The same bits on 1 and 4 threads.
#[test]
fn the_grain_of_a_hole_among_fine_texture_is_bounded_by_the_photos_noise() {
    let d = photo_with_weave();
    let plain = d.source();
    let (r1, r4) = (renderer(1), renderer(4));
    r1.navigate(d.id);
    r4.navigate(d.id);
    let removals = |ids: [u32; 2]| {
        let (ax, ay) = at(600, 135);
        let (bx, by) = at(200, 400);
        let heal = |mut v: Value| {
            v["method"] = json!("heal");
            v
        };
        vec![
            heal(spot(ids[0], ax, ay, 0.012)),
            heal(spot(ids[1], bx, by, 0.012)),
        ]
    };
    let src = with_removals(&plain, removals([1, 2]));
    settle_removals(&r1, &src);
    settle_removals(&r4, &src);
    let textured = analysis_of(&r1, &src, 2, 1);
    let clean = analysis_of(&r1, &src, 2, 2);
    let share = |a: &RemovalAnalysis| a.pieces[0].analysis.grain_share;
    assert!(share(&textured) < 0.3, "textured {}", share(&textured));
    assert!(share(&clean) > 0.8, "clean {}", share(&clean));
    assert_eq!(*textured, *analysis_of(&r4, &src, 2, 1));
    assert_eq!(*clean, *analysis_of(&r4, &src, 2, 2));
    // In the other order, from a renderer that has seen nothing: the photo's table does not depend on which removal made it.
    let r = renderer(4);
    r.navigate(d.id);
    let other = with_removals(&plain, removals([2, 1]));
    settle_removals(&r, &other);
    assert_eq!(share(&analysis_of(&r, &other, 2, 2)), share(&textured));
    assert_eq!(share(&analysis_of(&r, &other, 2, 1)), share(&clean));
}

/// A Heal by hand from the clean field into the weave: the hole's grain is what the rim measures less what the copy has. A Film
/// node before the removal lifts the photo's bound when it adds grain, and only then; switching it does not analyse again.
#[test]
fn grain_upstream_lifts_the_bound_without_a_new_analysis() {
    let d = photo_with_weave();
    let plain = d.source();
    let r = renderer(4);
    r.navigate(d.id);
    let (fx, fy) = at(600, 135);
    let mut heal = spot(1, fx, fy, 0.012);
    heal["method"] = json!("heal");
    heal["source"] = json!({ "mode": "offset", "offset": [-0.2, 0.0] });
    let with_film = |amount: f64| {
        let film =
            json!({ "id": 3, "kind": "film", "pos": [1.0, 0.0], "grain": { "amount": amount } });
        plain.with_settings(graph(
            vec![film, removal_node(2, vec![heal.clone()])],
            line(&[1, 3, 2]),
        ))
    };
    // The roughness inside the hole: the mean squared difference of neighbours' green codes.
    let rough = |img: &FullImage| {
        let code = |x: u32, y: u32| f64::from(code8(pixel(img, x, y)[1]));
        let mut sum = 0.0;
        for y in 130..141 {
            for x in 595..606 {
                sum += (code(x + 1, y) - code(x, y)).powi(2);
            }
        }
        sum / 121.0
    };
    // Grain amount 0: the Film node adds none. Amount 0.001: it adds none that can be seen, and the bound is off.
    let (none, faint) = (with_film(0.0), with_film(0.001));
    assert!(!grain_reaches(&none.settings, 2) && grain_reaches(&faint.settings, 2));
    settle_removals(&r, &none);
    let share = analysis_of(&r, &none, 2, 1).pieces[0].analysis.grain_share;
    assert!(share < 0.3, "{share}");
    let analyses = r.removal_analyses(d.id);
    let bounded = rough(&display(&r, &none));
    let lifted = rough(&display(&r, &faint));
    assert!(lifted > 3.0 * bounded, "{bounded} {lifted}");
    assert_eq!(r.removal_analyses(d.id), analyses);
    assert_eq!(
        analysis_of(&r, &faint, 2, 1).pieces[0].analysis.grain_share,
        share
    );
}
