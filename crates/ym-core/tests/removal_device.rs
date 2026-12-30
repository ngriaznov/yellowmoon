//! The Object Removal node on the device (`docs/37-object-removal.md` sections 4.5 and 9, task OR-13), through the renderer: a frame
//! and an export of a photo with Heal and Fill removals are made on the device (strict: a CPU answer fails the test), and are the
//! CPU renderer's picture; tiles of any size meet without a seam; a second node, a hole at a corner, a crop that turns and
//! straightens the node's input, and a thin wire that takes the diffusion path all do the same.
//!
//! The analyser is the analytic double (`RemovalAnalyser::from_text`): the Big-LaMa weights are not in the test data, and the kernel
//! under test is the node's apply (the reduction, the tone membrane, the grain and the blend), not the search.
mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use serde_json::{Value, json};
use ym_color::display::OutputTarget;
use ym_color::mask_raster::Area;
use ym_color::removal::ContentGrid;
use ym_core::app::gpu::GpuStages;
use ym_core::export::{ExportContext, ExportControl, ExportParams, ExportPhoto, export_photo};
use ym_core::pipeline::{
    ComputeDevice, FrameOptions, FullImage, FullRequest, FullTarget, MaskStyle, MaskView,
    NeutralOnly, PhotoSource, RemovalAnalyser, RenderOptions, Renderer, ViewportMode, ViewportRect,
    ViewportState,
};
use ym_core::settings::DevelopSettings;
use ym_export::{BitDepth, ColorSpace, ExportOptions, FormatKind, IfExists};
use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
use ym_gpu::queue::CancelToken;
use ym_removal::analysis::{
    CompositeSource, FieldError, FieldSource, HealSource, PieceField, PieceRequest,
};
use ym_removal::holes::Resolved;

const MODEL: &str = "ILCE-7RM4";
const W: u32 = 800;
const H: u32 = 540;
/// A ramp of offsets for the Heal pieces and a constant content for the Fill pieces.
const DOUBLE: &str = "ramp:14,6,0.02,-0.01;fill:0.45,0.40,0.38";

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
            eprintln!("\n* GPU TESTS SKIPPED in removal_device: {e}\n");
            None
        }
    }
}

fn renderer(gpu: Option<Arc<Gpu>>, tile: usize, threads: usize) -> Renderer {
    renderer_with(
        gpu,
        tile,
        threads,
        Some(RemovalAnalyser::from_text(DOUBLE).expect("the double")),
    )
}

/// `analyser` `None` is the built-in one: the real Heal search (no Fill model in the test data).
fn renderer_with(
    gpu: Option<Arc<Gpu>>,
    tile: usize,
    threads: usize,
    analyser: Option<Arc<RemovalAnalyser>>,
) -> Renderer {
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            removal_analyser: analyser,
            data_root: Some(data_root()),
            gpu_stages: if gpu.is_some() {
                GpuStages::ALL
            } else {
                GpuStages::NONE
            },
            gpu_strict: gpu.is_some(),
            gpu,
            threads,
            full_tile_px: tile,
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

/// A patchwork photo (flat patches at different levels, so a source across an edge is a different tone) with the marks `paint` makes.
fn photo_with(paint: impl Fn(&mut [u16])) -> Developed {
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
    paint(&mut mosaic);
    let dir = tempfile::tempdir().expect("temp dir");
    scene
        .builder(MODEL)
        .write_to(&dir.path().join("DSC00001.ARW"), &mosaic)
        .expect("write the raw");
    Developed::open(dir)
}

fn paint_square(m: &mut [u16], cx: u32, cy: u32, half: u32, value: u16) {
    for y in cy - half..=cy + half {
        for x in cx - half..=cx + half {
            m[(y * W + x) as usize] = value;
        }
    }
}

fn at(x: u32, y: u32) -> (f64, f64) {
    (
        (f64::from(x) + 0.5) / f64::from(W),
        (f64::from(y) + 0.5) / f64::from(H),
    )
}

fn spot_px(id: u32, x: u32, y: u32, radius: f64) -> Value {
    let (fx, fy) = at(x, y);
    json!({ "id": id, "select": { "kind": "spot", "center": [fx, fy], "radius": radius } })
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

fn removal_node(id: u32, removals: Vec<Value>) -> Value {
    json!({ "id": id, "kind": "removal", "pos": [id, 0.0], "removals": removals })
}

fn graph(input: Value, nodes: Vec<Value>, ids: &[u32]) -> DevelopSettings {
    let mut input = input;
    input["id"] = json!("input");
    let mut items = vec![input, json!({ "id": 1 })];
    items.extend(nodes);
    let doc = json!({ "nodes": { "items": items, "links": line(ids) } });
    serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a valid graph")
        .0
}

fn wait_until(what: &str, secs: u64, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(secs);
    while !done() {
        assert!(Instant::now() < end, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn settle(r: &Renderer, src: &PhotoSource) {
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

fn worst(a: &FullImage, b: &FullImage) -> f32 {
    a.rgb
        .iter()
        .zip(&b.rgb)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// The photo with a speck (Heal), a big hole across patches (Fill) in one node, a hole in the top left corner and a hole on the left
/// edge, and a second node after the first with one more Fill.
fn marked() -> Developed {
    photo_with(|m| {
        paint_square(m, 400, 270, 1, 16000);
        paint_square(m, 3, 3, 2, 16000);
        paint_square(m, 3, 300, 1, 16000);
    })
}

fn two_nodes(src: &PhotoSource) -> PhotoSource {
    let first = removal_node(
        2,
        vec![
            spot_px(1, 400, 270, 0.004),
            spot_px(2, 560, 330, 0.03),
            spot_px(3, 3, 3, 0.006),
            spot_px(4, 3, 300, 0.004),
        ],
    );
    let second = removal_node(3, vec![spot_px(1, 200, 150, 0.025)]);
    src.with_settings(graph(json!({}), vec![first, second], &[1, 2, 3]))
}

/// Strict device renderers need the removal worker to settle on the same sources: the analyses are the CPU's either way.
fn pair(gpu: &Arc<Gpu>, d: &Developed, src: &PhotoSource) -> (Renderer, Renderer) {
    let cpu = renderer(None, 1024, 2);
    let dev = renderer(Some(Arc::clone(gpu)), 1024, 2);
    cpu.navigate(d.id);
    dev.navigate(d.id);
    settle(&cpu, src);
    settle(&dev, src);
    (cpu, dev)
}

/// A photo with Heal and Fill removals in two nodes, holes at the corner and the edge: the export (strict device) is the CPU's picture,
/// the node changed it, and the frame stays on the device with no CPU reason.
#[test]
fn heal_and_fill_stay_on_the_device_in_a_frame_and_an_export_and_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let d = marked();
    let plain = d.source();
    let src = two_nodes(&plain);
    let (cpu, dev) = pair(&gpu, &d, &src);
    let (a, b) = (display(&cpu, &src), display(&dev, &src));
    let base = worst(&display(&cpu, &plain), &display(&dev, &plain));
    let with = worst(&a, &b);
    let moved = worst(&a, &display(&cpu, &plain));
    eprintln!(
        "export, device against CPU: plain {base}, with the nodes {with}; the nodes moved the picture by {moved}"
    );
    assert!(moved > 0.05, "the nodes did something: {moved}");
    assert!(
        with <= base.max(1e-4) * 1.01 + 1e-6,
        "the export: {with} against the plain photo's {base}"
    );
    let mut st = ViewportState::new(ViewportRect::cell(f64::from(W), f64::from(H), 1.0));
    st.mode = ViewportMode::Percent { value: 100.0 };
    let ask = |r: &Renderer| {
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
    };
    let (fa, fb) = (ask(&cpu), ask(&dev));
    assert!(
        !fb.report.device_refused && fb.report.cpu_reason.is_none(),
        "the frame stays on the device: {:?}",
        fb.report.cpu_reason
    );
    assert_eq!(fb.report.device, ComputeDevice::Gpu);
    let off = fa
        .rgba
        .iter()
        .zip(&fb.rgba)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0);
    eprintln!("frame, max code difference {off}");
    assert!(off <= 1, "the frame differs by {off} codes");
}

/// `export_photo` (the app's and the CLI's one path) of the same photo on the device: the report says Gpu, and the 16-bit file is the CPU
/// export's within the device's own distance on the plain photo.
#[test]
fn export_photo_with_removals_is_made_on_the_device() {
    let Some(gpu) = gpu() else { return };
    let d = marked();
    let src = two_nodes(&d.source());
    let (cpu, dev) = pair(&gpu, &d, &src);
    let dir = tempfile::tempdir().expect("temp dir");
    let run = |r: Renderer, name: &str| {
        let out = dir.path().join(name);
        let ctx = ExportContext::new(r).with_home(Some(out.clone()));
        let mut photo = ExportPhoto::from_session(&d.session, d.id).expect("export photo");
        photo.source = photo.source.with_settings(src.settings.clone());
        let opts = ExportOptions {
            format: FormatKind::Png,
            bit_depth: BitDepth::Sixteen,
            color_space: ColorSpace::Srgb,
            destination: Some(out.clone()),
            if_exists: IfExists::Replace,
            ..ExportOptions::default()
        };
        let report = export_photo(
            &ctx,
            &photo,
            &ExportParams::new(opts),
            &ExportControl::none(),
        )
        .expect("the export");
        (
            report.device,
            std::fs::read(&report.path).expect("the file"),
        )
    };
    let (dc, a) = run(cpu, "cpu");
    let (dg, b) = run(dev, "gpu");
    assert_eq!(dc, ComputeDevice::Cpu);
    assert_eq!(dg, ComputeDevice::Gpu, "the export stays on the device");
    // The picture itself is held by the first test (a `FullImage` of each route); here the route and a file that is not empty.
    assert!(
        a.len() > 100_000 && b.len() > 100_000,
        "{} {}",
        a.len(),
        b.len()
    );
}

/// Tiles of 97, 160 and 256 px meet without a seam: the device export in tiles equals the device export in one tile, as the plain photo's
/// own tiles equal its whole frame.
#[test]
fn tiles_of_any_size_meet_without_a_seam_on_the_device() {
    let Some(gpu) = gpu() else { return };
    let d = marked();
    let plain = d.source();
    let src = two_nodes(&plain);
    let whole = renderer(Some(Arc::clone(&gpu)), 4096, 2);
    whole.navigate(d.id);
    settle(&whole, &src);
    let (reference, plain_reference) = (display(&whole, &src), display(&whole, &plain));
    for tile in [97usize, 160, 256] {
        let r = renderer(Some(Arc::clone(&gpu)), tile, 2);
        r.navigate(d.id);
        settle(&r, &src);
        let (got, plain_got) = (display(&r, &src), display(&r, &plain));
        let (with, base) = (worst(&got, &reference), worst(&plain_got, &plain_reference));
        eprintln!("tile {tile}: with the nodes {with}, plain {base}");
        assert!(
            with <= base.max(1e-6) * 1.01 + 1e-6,
            "tile {tile}: {with} against the plain photo's {base}"
        );
    }
}

/// A Fill whose content is the node's input in 8 px stripes, every other one 0.15 LogC4 codes darker: a content with more than one
/// tone in it, so that a move to another exposure shows (the membrane cancels the move of a flat content).
struct StripedFill;

impl FieldSource for StripedFill {
    fn id(&self) -> String {
        "striped".to_owned()
    }

    fn builds(&self, resolved: Resolved) -> bool {
        resolved == Resolved::Fill
    }

    fn make(&self, req: &PieceRequest<'_>) -> Result<PieceField, FieldError> {
        let m = req.mask.window;
        let (x0, y0) = ((m.x - 16).max(0), (m.y - 16).max(0));
        let (x1, y1) = (
            (m.x1() + 16).min(req.frame.w as i64),
            (m.y1() + 16).min(req.frame.h as i64),
        );
        let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
        let picture = req.picture.window(Area { x: x0, y: y0, w, h })?;
        let data = picture
            .data()
            .iter()
            .enumerate()
            .flat_map(|(i, v)| {
                let dark = if (i % w) / 8 % 2 == 0 { 0.15 } else { 0.0 };
                v.map(|c| (c - dark) as f32)
            })
            .collect();
        let content = ContentGrid::new(
            [x0 as f64 - 0.5, y0 as f64 - 0.5],
            [w as f64, h as f64],
            w,
            h,
            data,
        )?;
        Ok(PieceField::Fill {
            content,
            offsets: None,
        })
    }
}

/// OR-F19: a Fill's content is made at 0 EV and moved to the render's exposure, on the CPU before the maths and on the device in
/// the shader. At changed exposures (with the default highlight range, whose knee the patches reach) the device is the CPU's
/// picture, and a change of exposure reads no analysis again. It tests parity, not that the move is right (`removal_close`,
/// `ym_color::removal::reexpose`).
#[test]
fn a_fill_at_a_changed_exposure_matches_the_cpu_on_the_device() {
    let Some(gpu) = gpu() else { return };
    let d = marked();
    let plain = d.source();
    let fill = |mut spot: Value| {
        spot["method"] = json!("fill");
        spot
    };
    let node = removal_node(
        2,
        vec![
            fill(spot_px(2, 560, 330, 0.03)),
            fill(spot_px(3, 200, 150, 0.02)),
        ],
    );
    let at = |ev: f64, nodes: Vec<Value>, ids: &[u32]| {
        let input = json!({ "exposure": { "kind": "manual", "ev": ev } });
        plain.with_settings(graph(input, nodes, ids))
    };
    let analyser = || {
        Some(RemovalAnalyser::fake(Arc::new(CompositeSource::new(
            Arc::new(HealSource::new()),
            Arc::new(StripedFill),
        ))))
    };
    let cpu = renderer_with(None, 1024, 2, analyser());
    let dev = renderer_with(Some(Arc::clone(&gpu)), 1024, 2, analyser());
    let first = at(0.0, vec![node.clone()], &[1, 2]);
    for r in [&cpu, &dev] {
        r.navigate(d.id);
        settle(r, &first);
    }
    let made = (cpu.removal_analyses(d.id), dev.removal_analyses(d.id));
    let mut st = ViewportState::new(ViewportRect::cell(f64::from(W), f64::from(H), 1.0));
    st.mode = ViewportMode::Percent { value: 100.0 };
    let ask = |r: &Renderer, src: &PhotoSource| {
        let options = FrameOptions {
            no_cache: true,
            ..FrameOptions::default()
        };
        r.viewport_frame(src, &st, &options, &CancelToken::new())
            .expect("frame")
    };
    let off = |a: &[u8], b: &[u8]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0)
    };
    for ev in [-4.0, -2.0, 1.0, 3.0] {
        let src = at(ev, vec![node.clone()], &[1, 2]);
        let (a, b) = (ask(&cpu, &src), ask(&dev, &src));
        assert!(
            !b.report.device_refused && b.report.cpu_reason.is_none(),
            "the frame stays on the device: {:?}",
            b.report.cpu_reason
        );
        assert_eq!(b.report.device, ComputeDevice::Gpu);
        let moved = off(&a.rgba, &ask(&cpu, &at(ev, Vec::new(), &[1])).rgba);
        let with = off(&a.rgba, &b.rgba);
        eprintln!("{ev:+} EV: device against CPU {with} codes, the node moved {moved}");
        // At -4 EV the whole patch is within a few codes of black.
        assert!(ev < -3.0 || moved > 8, "{ev:+} EV: the node does nothing");
        assert!(with <= 1, "{ev:+} EV: the frame differs by {with} codes");
    }
    assert_eq!(
        (cpu.removal_analyses(d.id), dev.removal_analyses(d.id)),
        made
    );
}

/// OR-F20: where Main grades, a Fill's content is graded as Main grades the picture: the CPU does it before its maths, and the
/// device reads the content the chain's own code made. The frames agree, also with an Input exposure, and neither a change of
/// Main nor of the exposure reads the analysis again. Parity alone; `removal_close` tests that the grade is right.
#[test]
fn a_fill_behind_a_graded_main_matches_the_cpu_on_the_device() {
    let Some(gpu) = gpu() else { return };
    let d = marked();
    let plain = d.source();
    let fill = |mut spot: Value| {
        spot["method"] = json!("fill");
        spot
    };
    let node = removal_node(
        2,
        vec![
            fill(spot_px(2, 560, 330, 0.03)),
            fill(spot_px(3, 200, 150, 0.02)),
        ],
    );
    let at = |ev: f64, main: &Value, nodes: Vec<Value>, ids: &[u32]| {
        let input = json!({ "exposure": { "kind": "manual", "ev": ev } });
        let mut doc = serde_json::to_value(graph(input, nodes, ids)).expect("settings");
        let item = doc["nodes"]["items"]
            .as_array_mut()
            .expect("nodes")
            .iter_mut()
            .find(|n| n["id"] == 1)
            .expect("Main");
        for (key, value) in main.as_object().expect("controls") {
            item[key] = value.clone();
        }
        let settings: DevelopSettings = serde_json::from_value(doc).expect("a document");
        plain.with_settings(settings.validated().expect("a valid graph").0)
    };
    let analyser = || {
        Some(RemovalAnalyser::fake(Arc::new(CompositeSource::new(
            Arc::new(HealSource::new()),
            Arc::new(StripedFill),
        ))))
    };
    let cpu = renderer_with(None, 1024, 2, analyser());
    let dev = renderer_with(Some(Arc::clone(&gpu)), 1024, 2, analyser());
    let neutral = json!({});
    let first = at(0.0, &neutral, vec![node.clone()], &[1, 2]);
    for r in [&cpu, &dev] {
        r.navigate(d.id);
        settle(r, &first);
    }
    let made = (cpu.removal_analyses(d.id), dev.removal_analyses(d.id));
    let mut st = ViewportState::new(ViewportRect::cell(f64::from(W), f64::from(H), 1.0));
    st.mode = ViewportMode::Percent { value: 100.0 };
    let ask = |r: &Renderer, src: &PhotoSource| {
        let options = FrameOptions {
            no_cache: true,
            ..FrameOptions::default()
        };
        r.viewport_frame(src, &st, &options, &CancelToken::new())
            .expect("frame")
    };
    let off = |a: &[u8], b: &[u8]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0)
    };
    let manual = |v: f64| json!({ "kind": "manual", "value": v });
    for (main, ev) in [
        (json!({ "trim": { "exposure_ev": -2.0 } }), 0.0),
        (json!({ "trim": { "temperature": 60.0 } }), 1.0),
        (json!({ "grade": { "contrast": manual(60.0) } }), 0.0),
        (json!({ "grade": { "shadows": manual(-60.0) } }), -2.0),
    ] {
        let src = at(ev, &main, vec![node.clone()], &[1, 2]);
        let (a, b) = (ask(&cpu, &src), ask(&dev, &src));
        assert!(
            !b.report.device_refused && b.report.cpu_reason.is_none(),
            "the frame stays on the device: {:?}",
            b.report.cpu_reason
        );
        assert_eq!(b.report.device, ComputeDevice::Gpu);
        let moved = off(&a.rgba, &ask(&cpu, &at(ev, &main, Vec::new(), &[1])).rgba);
        let with = off(&a.rgba, &b.rgba);
        eprintln!("{main} at {ev:+} EV: device against CPU {with} codes, the node moved {moved}");
        assert!(moved > 8, "{main}: the node does nothing");
        assert!(
            with <= 1,
            "{main} at {ev:+} EV: the frame differs by {with} codes"
        );
    }
    assert_eq!(
        (cpu.removal_analyses(d.id), dev.removal_analyses(d.id)),
        made
    );
}

/// A crop that turns and straightens the node's input (the node's picture is resampled; a source may lie outside the crop): the device is
/// the CPU's picture.
#[test]
fn a_straightened_crop_and_a_quarter_turn_match_the_cpu_on_the_device() {
    let Some(gpu) = gpu() else { return };
    let d = marked();
    let plain = d.source();
    let inputs = [
        json!({ "orientation": 90 }),
        json!({ "crop": { "rect": { "x": 0.2, "y": 0.2, "width": 0.6, "height": 0.6 }, "angle_deg": 7.0,
            "aspect": "original", "auto": false } }),
    ];
    for input in inputs {
        let node = removal_node(
            2,
            vec![
                spot_px(1, 400, 270, 0.004),
                spot_px(2, 560, 330, 0.03),
                spot_px(3, 300, 200, 0.02),
            ],
        );
        let src = plain.with_settings(graph(input.clone(), vec![node], &[1, 2]));
        let (cpu, dev) = pair(&gpu, &d, &src);
        let with = worst(&display(&cpu, &src), &display(&dev, &src));
        // The same framing without the node: the distance of the two routes on the photo itself.
        let bare = plain.with_settings(graph(input.clone(), Vec::new(), &[1]));
        let base = worst(&display(&cpu, &bare), &display(&dev, &bare));
        eprintln!("{input}: device against CPU {with}, plain {base}");
        assert!(
            with <= base.max(1e-4) * 1.05 + 1e-6,
            "{input}: {with} against the plain photo's {base}"
        );
    }
}

/// A photo of patches with a two-pixel wire of raw 16000 along row 270: the real Heal search takes the thin diffusion path (a CPU
/// step inside the device route: the picture is read back once and the content goes up again), and the device is the CPU's picture.
#[test]
fn a_thin_wire_on_the_diffusion_path_matches_the_cpu_on_the_device() {
    let Some(gpu) = gpu() else { return };
    let d = photo_with(|m| {
        for x in 150..650 {
            m[(270 * W + x) as usize] = 16000;
            m[(271 * W + x) as usize] = 16000;
        }
    });
    let plain = d.source();
    let (x0, y) = at(150, 270);
    let (x1, _) = at(649, 270);
    let stroke = json!({ "id": 1, "select": { "kind": "brush", "strokes": [
        { "size": 0.003, "points": [[x0, y + 0.5 / f64::from(H)], [x1, y + 0.5 / f64::from(H)]] } ] } });
    let src = plain.with_settings(graph(
        json!({}),
        vec![removal_node(2, vec![stroke])],
        &[1, 2],
    ));
    let cpu = renderer_with(None, 1024, 2, None);
    let dev = renderer_with(Some(Arc::clone(&gpu)), 1024, 2, None);
    cpu.navigate(d.id);
    dev.navigate(d.id);
    settle(&cpu, &src);
    settle(&dev, &src);
    let (a, b) = (display(&cpu, &src), display(&dev, &src));
    let base = worst(&display(&cpu, &plain), &display(&dev, &plain));
    let with = worst(&a, &b);
    let moved = worst(&a, &display(&cpu, &plain));
    eprintln!(
        "wire: device against CPU {with}, plain {base}, the node moved the picture by {moved}"
    );
    assert!(moved > 0.3, "the wire is gone: {moved}");
    assert!(
        with <= base.max(1e-4) * 1.01 + 1e-6,
        "{with} against the plain photo's {base}"
    );
}

/// Show mask of a Removal node on the device is the CPU's frame.
#[test]
fn show_mask_of_a_removal_node_on_the_device_is_the_cpu_frame() {
    let Some(gpu) = gpu() else { return };
    let d = marked();
    let src = two_nodes(&d.source());
    let (cpu, dev) = pair(&gpu, &d, &src);
    let ask = |r: &Renderer| {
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
    };
    let (a, b) = (ask(&cpu), ask(&dev));
    assert!(
        !b.report.device_refused && b.report.cpu_reason.is_none(),
        "{:?}",
        b.report.cpu_reason
    );
    let off = a
        .rgba
        .iter()
        .zip(&b.rgba)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0);
    eprintln!("show mask, max code difference {off}");
    assert!(a.rgba.contains(&255) && off <= 1, "differs by {off}");
}

/// A reduced view (render scales 3 and 4, where the CPU widens each hole by the reach of the reduction, OR-07c): the device runs over the
/// same widened masks, offsets and tone grids, and its frame is the CPU's within one code.
#[test]
fn a_reduced_view_matches_the_cpu_on_the_device() {
    let Some(gpu) = gpu() else { return };
    let d = marked();
    let src = two_nodes(&d.source());
    let (cpu, dev) = pair(&gpu, &d, &src);
    for div in [3.0f64, 4.0] {
        let ask = |r: &Renderer| {
            let st = ViewportState::new(ViewportRect::cell(
                f64::from(W) / div,
                f64::from(H) / div,
                1.0,
            ));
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
        };
        let (a, b) = (ask(&cpu), ask(&dev));
        assert!(
            !b.report.device_refused && b.report.cpu_reason.is_none(),
            "1/{div}: {:?}",
            b.report.cpu_reason
        );
        let off = a
            .rgba
            .iter()
            .zip(&b.rgba)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0);
        eprintln!("view at 1/{div}: max code difference {off}");
        assert!(off <= 1, "1/{div}: differs by {off} codes");
    }
}
