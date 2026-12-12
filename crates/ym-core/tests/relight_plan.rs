//! The Relight node in the render graph (`docs/36-relight.md` sections 3.6, 3.7, 4.4 to 4.6, 5 and 7, task RL-07): the surface
//! worker and its cache, the raster pass for the planes, and the CPU run of the light through the corrector's step.
//!
//! These tests run on **analytic surfaces** (`SurfaceEngine::fake`, the scenes of `ym_color::relight_scene`), so they need no
//! weights and no network: the real network is checked in `crates/ym-ml/tests/normal.rs`.
mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::*;
use serde_json::{Value, json};
use ym_color::display::OutputTarget;
use ym_color::relight_scene::AnalyticScene;
use ym_color::relight_surface::{ModelOutput, SurfaceError, SurfaceModel, SurfacePicture};
use ym_core::pipeline::{
    DepthModel, FrameOptions, FullRequest, FullTarget, NeutralOnly, PhotoSource, RenderError,
    RenderOptions, RenderedFrame, Renderer, SurfaceEngine, SurfacePhase, ViewportRect,
    ViewportState,
};
use ym_core::settings::{
    DevelopSettings, ExposureSetting, NO_SURFACE_MODEL_SENTENCE, WhiteBalanceSetting,
};
use ym_gpu::queue::CancelToken;

const MODEL: &str = "ILCE-7RM4";
const CELL: f64 = 240.0;

// ---- fakes ---------------------------------------------------------------------------------------------------------

/// An analytic surface that counts its runs and keeps the pictures it was given.
struct Counting {
    inner: Arc<dyn SurfaceModel>,
    runs: Arc<AtomicUsize>,
    pictures: Arc<Mutex<Vec<Vec<u8>>>>,
    name: String,
    fail: Arc<Mutex<Option<String>>>,
}

impl SurfaceModel for Counting {
    fn weights_id(&self) -> String {
        self.name.clone()
    }

    fn run(
        &self,
        picture: &SurfacePicture<'_>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<ModelOutput, SurfaceError> {
        self.runs.fetch_add(1, Ordering::SeqCst);
        self.pictures.lock().unwrap().push(picture.rgb.to_vec());
        if let Some(why) = self.fail.lock().unwrap().clone() {
            return Err(SurfaceError::Model(why));
        }
        self.inner.run(picture, cancelled)
    }
}

struct Spy {
    engine: Arc<SurfaceEngine>,
    runs: Arc<AtomicUsize>,
    pictures: Arc<Mutex<Vec<Vec<u8>>>>,
    fail: Arc<Mutex<Option<String>>>,
}

fn spy(scene: AnalyticScene, long_px: usize) -> Spy {
    let runs = Arc::new(AtomicUsize::new(0));
    let pictures = Arc::new(Mutex::new(Vec::new()));
    let fail = Arc::new(Mutex::new(None));
    let engine = SurfaceEngine::fake(Arc::new(Counting {
        inner: <dyn SurfaceModel>::fake(scene, long_px),
        runs: Arc::clone(&runs),
        pictures: Arc::clone(&pictures),
        name: format!("spy:{scene:?}:{long_px}"),
        fail: Arc::clone(&fail),
    }));
    Spy {
        engine,
        runs,
        pictures,
        fail,
    }
}

fn options(engine: Option<Arc<SurfaceEngine>>, tile: usize, threads: usize) -> RenderOptions {
    RenderOptions {
        surface_model: engine,
        depth_model: Some(DepthModel::fake_default()),
        data_root: Some(data_root()),
        full_tile_px: tile,
        threads,
        gpu: None,
        ..RenderOptions::default()
    }
}

fn renderer(engine: Option<Arc<SurfaceEngine>>) -> Renderer {
    Renderer::new(
        Arc::new(NeutralOnly),
        options(
            engine,
            RenderOptions::default().full_tile_px,
            RenderOptions::default().threads,
        ),
    )
    .expect("render thread")
}

fn photo() -> Developed {
    let scene = Scene::new(
        640,
        420,
        light("sony-ilce-7rm4", 4800.0),
        Layout::Patchwork,
        0.5,
    )
    .noise(2e-4, 2e-6)
    .seed(5);
    Developed::new(&scene, MODEL)
}

// ---- documents ------------------------------------------------------------------------------------------------------

/// The four light types with their values.
fn light_of(ty: &str) -> Value {
    json!({ "type": ty, "softness": 25,
        "directional": { "azimuth_deg": 300, "elevation_deg": 40 },
        "point": { "position": [0.45, 0.4], "height": 10, "reach": 45 },
        "spot": { "position": [0.2, 0.2], "target": [0.55, 0.55], "height": 20, "reach": 80, "beam_deg": 70, "beam_edge": 40 },
        "fill": { "azimuth_deg": 20, "elevation_deg": 10, "spread": 20, "occlusion": 60, "radius": 30 } })
}

/// Input, Main, node 2 (a Relight node with this `light` and `trim`, and these masks), Output.
fn graph_with(node: Value) -> DevelopSettings {
    let doc = json!({ "nodes": { "items": [ { "id": 1 }, node ], "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } },
    ] } });
    serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a valid graph")
        .0
}

fn relight(ty: &str, exposure_ev: f64) -> Value {
    json!({ "id": 2, "kind": "relight", "pos": [1.0, 0.0],
        "trim": { "exposure_ev": exposure_ev }, "light": light_of(ty) })
}

fn plain() -> DevelopSettings {
    let doc = json!({ "nodes": { "items": [ { "id": 1 } ], "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": "output", "port": "picture" } },
    ] } });
    serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a valid graph")
        .0
}

fn edit_node(
    src: &PhotoSource,
    f: impl FnOnce(&mut ym_core::settings::RelightNode),
) -> PhotoSource {
    let mut s = src.settings.clone();
    f(s.nodes.relight_mut(2).expect("node 2"));
    src.with_settings(s)
}

// ---- rendering ------------------------------------------------------------------------------------------------------

fn full_bits(r: &Renderer, src: &PhotoSource) -> Result<Vec<u32>, RenderError> {
    r.render_full(
        src,
        &FullRequest {
            target: FullTarget::DisplayLinear(OutputTarget::Srgb),
        },
        &CancelToken::new(),
    )
    .map(|f| f.rgb.iter().map(|v| v.to_bits()).collect())
}

fn picture_view() -> ViewportState {
    ViewportState::new(ViewportRect::cell(CELL, CELL, 1.0))
}

fn frame(r: &Renderer, src: &PhotoSource) -> RenderedFrame {
    r.viewport_frame(
        src,
        &picture_view(),
        &FrameOptions::default(),
        &CancelToken::new(),
    )
    .expect("frame")
}

fn wait_until(what: &str, secs: u64, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(secs);
    while !done() {
        assert!(Instant::now() < end, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Draws the photo as a viewer does (which asks the worker for the surface), then waits for the worker to end.
fn settled(r: &Renderer, src: &PhotoSource) -> RenderedFrame {
    let _ = frame(r, src);
    wait_until("the surface worker", 60, || {
        !r.surface_worker_alive(src.id) && r.surface_ready(src)
    });
    frame(r, src)
}

// ---- the node lights the photo ---------------------------------------------------------------------------------------

/// Each light type changes the picture (a node at Exposure +1), a node at Exposure 0 with every other control at its identity is
/// the photo as it was (the same bits as a graph with no node), and a bypassed node is too.
#[test]
fn each_light_type_lights_the_photo_and_the_identity_is_exact() {
    let d = photo();
    let s = spy(AnalyticScene::Hemisphere, 96);
    let r = Renderer::new(
        Arc::new(NeutralOnly),
        options(Some(s.engine.clone()), 256, 2),
    )
    .expect("render thread");
    let base = full_bits(&r, &d.source().with_settings(plain())).expect("plain");
    for ty in ["directional", "point", "spot", "fill"] {
        let lit =
            full_bits(&r, &d.source().with_settings(graph_with(relight(ty, 1.0)))).expect("lit");
        assert_ne!(lit, base, "{ty}: the light changed nothing");
        let none = full_bits(&r, &d.source().with_settings(graph_with(relight(ty, 0.0))))
            .expect("identity");
        assert_eq!(none, base, "{ty}: Exposure 0 is not the identity");
        let mut node = relight(ty, 1.0);
        node["bypass"] = json!(true);
        let off = full_bits(&r, &d.source().with_settings(graph_with(node))).expect("bypassed");
        assert_eq!(off, base, "{ty}: a bypassed node changed the picture");
    }
    // The surface was made for the lit renders only, once (an export keeps nothing, so each export makes its own).
    assert!(
        s.runs.load(Ordering::SeqCst) >= 4,
        "the exports made no surface"
    );
}

/// The tile seams of the planes: the same bits at 97, 160 and 256 px tiles (and 1, 3 and 4 threads), on a hemisphere and on a step,
/// for every type of light (the Fill with Occlusion reads `v`).
#[test]
fn the_planes_have_no_seams_at_any_tile_size() {
    let d = photo();
    for scene in [AnalyticScene::Hemisphere, AnalyticScene::Step] {
        let configs = [(97usize, 1usize), (160, 3), (256, 4)];
        for ty in ["directional", "point", "spot", "fill"] {
            let src = d.source().with_settings(graph_with(relight(ty, 1.2)));
            let mut first: Option<Vec<u32>> = None;
            for &(tile, threads) in &configs {
                let s = spy(scene, 96);
                let r = Renderer::new(
                    Arc::new(NeutralOnly),
                    options(Some(s.engine), tile, threads),
                )
                .expect("render thread");
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("pool");
                let bits = pool.install(|| full_bits(&r, &src)).expect("render");
                match &first {
                    None => first = Some(bits),
                    Some(f) => assert!(
                        *f == bits,
                        "{scene:?} {ty}: tile {tile} on {threads} threads is other bits"
                    ),
                }
            }
        }
    }
}

/// A repeat of the same render is the same bits.
#[test]
fn a_repeat_is_the_same_bits() {
    let d = photo();
    let s = spy(AnalyticScene::Hemisphere, 96);
    let r = Renderer::new(Arc::new(NeutralOnly), options(Some(s.engine), 160, 3))
        .expect("render thread");
    let src = d.source().with_settings(graph_with(relight("fill", 1.0)));
    assert!(full_bits(&r, &src).expect("a") == full_bits(&r, &src).expect("b"));
}

// ---- missing model --------------------------------------------------------------------------------------------------

/// A copy with no surface model: the node is the identity in a view, and an export is refused with the `surface` error.
#[test]
fn without_the_model_the_node_is_the_identity_in_a_view_and_an_export_is_refused() {
    let d = photo();
    let r = renderer(None);
    let src = d
        .source()
        .with_settings(graph_with(relight("directional", 1.0)));
    let plain_src = d.source().with_settings(plain());
    assert_eq!(frame(&r, &src).rgba, frame(&r, &plain_src).rgba);
    assert_eq!(
        r.unmakeable_surface(&src.settings).as_deref(),
        Some(NO_SURFACE_MODEL_SENTENCE)
    );
    // A node that does nothing needs no model.
    let inert = d
        .source()
        .with_settings(graph_with(relight("directional", 0.0)));
    assert_eq!(r.unmakeable_surface(&inert.settings), None);
    assert!(!r.surface_worker_alive(src.id));
}

// ---- analysis once -------------------------------------------------------------------------------------------------

/// A viewer draws the node as the identity until the surface is ready, and then lit; the listener hears the worker; one surface
/// serves the node whatever the light, the trims or the grade do.
#[test]
fn analysis_is_made_once_and_the_light_is_cheap() {
    let d = photo();
    let s = spy(AnalyticScene::Hemisphere, 96);
    let r = renderer(Some(s.engine.clone()));
    let heard = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&heard);
    r.set_surface_listener(Arc::new(move |_, phase| sink.lock().unwrap().push(phase)));
    let id = d.id;
    r.navigate(id);
    let src = d
        .source()
        .with_settings(graph_with(relight("directional", 1.0)));
    let plain_src = d.source().with_settings(plain());

    // Until the surface exists the node is the identity, and the head says so.
    let before = frame(&r, &src);
    assert_eq!(
        before.rgba,
        frame(&r, &plain_src).rgba,
        "the node is not the identity before its surface"
    );
    wait_until("the worker", 60, || {
        !r.surface_worker_alive(id) && r.surface_ready(&src)
    });
    let lit = frame(&r, &src);
    assert_ne!(
        lit.rgba, before.rgba,
        "the node changed nothing once the surface was there"
    );
    assert_eq!(
        heard.lock().unwrap().as_slice(),
        [
            SurfacePhase::Started,
            SurfacePhase::Finished { failed: None }
        ]
    );
    assert_eq!(
        (
            s.runs.load(Ordering::SeqCst),
            r.surface_networks(id),
            r.surface_workers(id)
        ),
        (1, 1, 1)
    );
    assert_eq!(r.depth_networks(id), 0, "a Relight node made a depth map");
    let maps = r.surface_light_maps(id);
    assert_eq!(maps, 1);

    // A drag of the light's direction: a light map for each value, no surface, no depth map, no visibility plane.
    let mut cur = src.clone();
    for az in [310.0, 320.0, 330.0, 340.0, 350.0] {
        cur = edit_node(&cur, |n| n.light.directional.azimuth_deg = az);
        let _ = frame(&r, &cur);
    }
    assert_eq!(r.surface_light_maps(id), maps + 5);
    // A drag of the Exposure trim, Temperature, Tint and the grade: none.
    let maps = r.surface_light_maps(id);
    for ev in [0.2, 0.4, 0.6, 0.8] {
        cur = edit_node(&cur, |n| n.trim.exposure_ev = ev);
        let _ = frame(&r, &cur);
    }
    for t in [-30.0, 30.0] {
        cur = edit_node(&cur, |n| n.trim.temperature = t);
        let _ = frame(&r, &cur);
    }
    cur = edit_node(&cur, |n| n.trim.tint = 20.0);
    let _ = frame(&r, &cur);
    cur = edit_node(&cur, |n| {
        n.grade.contrast =
            ym_core::settings::AutoOr::Manual(ym_core::settings::PercentValue { value: 25.0 })
    });
    let _ = frame(&r, &cur);
    assert_eq!(
        r.surface_light_maps(id),
        maps,
        "a trim or the grade made a light map"
    );
    // Softness and Spread are the light's own values: a light map each, still no surface.
    for sf in [10.0, 30.0] {
        cur = edit_node(&cur, |n| n.light.softness = sf);
        let _ = frame(&r, &cur);
    }
    assert_eq!(r.surface_light_maps(id), maps + 2);
    cur = edit_node(&cur, |n| {
        n.light.light_type = ym_core::settings::LightType::Fill;
        n.light.fill.spread = 10.0;
    });
    let _ = settled(&r, &cur);
    for sp in [20.0, 40.0] {
        cur = edit_node(&cur, |n| n.light.fill.spread = sp);
        let _ = frame(&r, &cur);
    }
    assert_eq!(
        (
            s.runs.load(Ordering::SeqCst),
            r.surface_networks(id),
            r.surface_workers(id),
            r.depth_networks(id)
        ),
        (1, 1, 1, 0),
        "a light, a trim or the grade made a new surface or a depth map"
    );

    // The Input's exposure does not make a new surface; Kelvin does.
    for ev in [-1.0, -0.5, 0.5, 1.0] {
        let mut st = cur.settings.clone();
        st.input_mut().exposure = ExposureSetting::manual_ev(ev);
        let _ = frame(&r, &cur.with_settings(st));
    }
    std::thread::sleep(Duration::from_millis(400));
    wait_until("the worker", 60, || !r.surface_worker_alive(id));
    assert_eq!(
        s.runs.load(Ordering::SeqCst),
        1,
        "the Input's exposure made a new surface"
    );
    let mut st = cur.settings.clone();
    st.input_mut().white_balance = WhiteBalanceSetting::manual_kelvin(3600.0, 0.0);
    let warm = cur.with_settings(st);
    let _ = settled(&r, &warm);
    assert_eq!(
        s.runs.load(Ordering::SeqCst),
        2,
        "Kelvin did not make a new surface"
    );
    // Every picture the network saw was made at 0 EV and brought to mid-grey, whatever the exposure said.
    let seen = s.pictures.lock().unwrap();
    assert_eq!(seen.len(), 2);
    assert_ne!(seen[0], seen[1], "Kelvin did not change the picture");
}

/// A Fill with Occlusion reads `v`: a change of the Radius makes a new visibility plane and no network; so does nothing else.
#[test]
fn a_radius_change_makes_a_visibility_plane_and_no_network() {
    let d = photo();
    let s = spy(AnalyticScene::Groove, 96);
    let r = renderer(Some(s.engine.clone()));
    r.navigate(d.id);
    let src = d.source().with_settings(graph_with(relight("fill", 1.0)));
    let _ = settled(&r, &src);
    assert_eq!(r.surface_visibility_runs(d.id), 1);
    let mut cur = src;
    for radius in [10.0, 40.0, 70.0] {
        cur = edit_node(&cur, |n| n.light.fill.radius = radius);
        let _ = frame(&r, &cur);
    }
    assert_eq!(
        r.surface_visibility_runs(d.id),
        4,
        "a Radius change did not make one plane each"
    );
    for occ in [20.0, 80.0] {
        cur = edit_node(&cur, |n| n.light.fill.occlusion = occ);
        let _ = frame(&r, &cur);
    }
    cur = edit_node(&cur, |n| n.trim.exposure_ev = 0.5);
    let _ = frame(&r, &cur);
    assert_eq!(r.surface_visibility_runs(d.id), 4);
    assert_eq!(
        (s.runs.load(Ordering::SeqCst), r.surface_networks(d.id)),
        (1, 1)
    );
}

/// A photo with a Relight node and a Depth row makes one depth map and one surface, never one shared map.
#[test]
fn a_photo_with_a_relight_node_and_a_depth_row_makes_one_of_each() {
    let d = photo();
    let s = spy(AnalyticScene::Hemisphere, 96);
    let r = renderer(Some(s.engine.clone()));
    r.navigate(d.id);
    let doc = json!({ "nodes": { "items": [
        { "id": 1 },
        { "id": 2, "kind": "relight", "pos": [1.0, 0.0], "trim": { "exposure_ev": 1.0 }, "light": light_of("directional") },
        { "id": 3, "kind": "corrector", "pos": [2.0, 0.0], "trim": { "exposure_ev": 0.5 },
          "masks": { "invert": false, "items": [ { "kind": "depth", "mode": "add" } ] } },
    ], "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 2, "port": "picture" }, "to": { "node": 3, "port": "picture" } },
        { "from": { "node": 3, "port": "picture" }, "to": { "node": "output", "port": "picture" } },
    ] } });
    let settings = serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a valid graph")
        .0;
    let src = d.source().with_settings(settings);
    let _ = frame(&r, &src);
    wait_until("both workers", 60, || {
        !r.surface_worker_alive(d.id)
            && !r.depth_worker_alive(d.id)
            && r.surface_ready(&src)
            && r.depth_ready(&src)
    });
    let _ = frame(&r, &src);
    assert_eq!((r.surface_networks(d.id), r.depth_networks(d.id)), (1, 1));
    assert_eq!(s.runs.load(Ordering::SeqCst), 1);
}

/// A surface that cannot be made is the head's "Can't be made", kept for its key until "Try again".
#[test]
fn a_surface_that_fails_is_kept_as_a_failure_until_it_is_retried() {
    let d = photo();
    let s = spy(AnalyticScene::Hemisphere, 96);
    *s.fail.lock().unwrap() = Some("the network fell over".to_owned());
    let r = renderer(Some(s.engine.clone()));
    let heard = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&heard);
    r.set_surface_listener(Arc::new(move |_, phase| sink.lock().unwrap().push(phase)));
    r.navigate(d.id);
    let src = d
        .source()
        .with_settings(graph_with(relight("directional", 1.0)));
    let _ = frame(&r, &src);
    wait_until("the failure", 60, || {
        !r.surface_worker_alive(d.id) && r.surface_failure(&src).is_some()
    });
    let sentence = "The surface can't be made: the network fell over.";
    assert_eq!(r.surface_failure(&src).as_deref(), Some(sentence));
    assert_eq!(
        heard.lock().unwrap().last(),
        Some(&SurfacePhase::Finished {
            failed: Some(sentence.to_owned())
        })
    );
    // Nothing asks again by itself.
    let _ = frame(&r, &src);
    std::thread::sleep(Duration::from_millis(400));
    assert_eq!(s.runs.load(Ordering::SeqCst), 1);
    // "Try again".
    *s.fail.lock().unwrap() = None;
    r.surface_retry(&src);
    wait_until("the surface", 60, || {
        !r.surface_worker_alive(d.id) && r.surface_ready(&src)
    });
    assert_eq!(r.surface_failure(&src), None);
    assert_eq!(s.runs.load(Ordering::SeqCst), 2);
}

/// A node at its identity starts no worker; the Show views of RL-17 ask for the surface through `surface_wanted`.
#[test]
fn a_node_at_its_identity_starts_no_worker() {
    let d = photo();
    let s = spy(AnalyticScene::Hemisphere, 96);
    let r = renderer(Some(s.engine.clone()));
    r.navigate(d.id);
    let src = d
        .source()
        .with_settings(graph_with(relight("directional", 0.0)));
    let _ = frame(&r, &src);
    std::thread::sleep(Duration::from_millis(400));
    assert_eq!(r.surface_workers(d.id), 0);
    assert!(!ym_core::pipeline::surface_wanted(&src.settings, false));
    assert!(ym_core::pipeline::surface_wanted(&src.settings, true));
    let mut node = relight("directional", 1.0);
    node["bypass"] = json!(true);
    let off = d.source().with_settings(graph_with(node));
    assert!(!ym_core::pipeline::surface_wanted(&off.settings, true));
    assert_eq!(s.runs.load(Ordering::SeqCst), 0);
}

/// With the real weights (`data/models/normal`): the network makes a surface of the synthetic photo, whose planes are the grid's.
/// Run by hand: `cargo test -p ym-core --test relight_plan -- --ignored`.
#[test]
#[ignore = "needs the MoGe-2 weights and takes seconds"]
fn the_real_network_makes_a_surface() {
    let Some(engine) = SurfaceEngine::probe(&data_root()) else {
        eprintln!("no weights in data/models/normal: skipped");
        return;
    };
    let d = photo();
    let r = renderer(Some(engine));
    let src = d
        .source()
        .with_settings(graph_with(relight("directional", 1.0)));
    let planes = r
        .surface_planes(&src, &CancelToken::new())
        .expect("a surface");
    assert!(planes.width > 0 && planes.valid > 0 && planes.f_tilde > 0.0);
}

// ---- RL-17: Show surface map and Show light ----------------------------------------------------------------------------

/// A mask view of node 2 in the cell.
fn view_of(style: ym_core::pipeline::MaskStyle) -> ViewportState {
    let mut st = picture_view();
    st.mask_view = Some(ym_core::pipeline::MaskView {
        node: 2,
        style,
        row: None,
        depth: false,
        face: None,
        inner: None,
        spots: None,
    });
    st
}

fn frame_of(r: &Renderer, src: &PhotoSource, st: &ViewportState) -> RenderedFrame {
    r.viewport_frame(src, st, &FrameOptions::default(), &CancelToken::new())
        .expect("frame")
}

/// Draws the view as a viewer does (which asks the worker for the surface), waits for the worker to end, and draws it again.
fn settled_view(r: &Renderer, src: &PhotoSource, st: &ViewportState) -> RenderedFrame {
    let _ = frame_of(r, src, st);
    wait_until("the surface worker", 60, || {
        !r.surface_worker_alive(src.id) && r.surface_ready(src)
    });
    frame_of(r, src, st)
}

/// The place of a pixel of the 240 px cell in long edges from the photo's centre (the photo is 640 x 420 and fits the cell's width).
fn place(x: usize, y: usize) -> (f64, f64) {
    (
        (x as f64 + 0.5 - CELL / 2.0) / CELL,
        (y as f64 + 0.5 - CELL / 2.0) / CELL,
    )
}

/// The pixels of the cell that are the photo (not the letterbox), at least two pixels inside its edge.
fn photo_pixels() -> impl Iterator<Item = (usize, usize)> {
    let half = CELL * 420.0 / 640.0 / 2.0;
    let (lo, hi) = (CELL / 2.0 - half + 2.0, CELL / 2.0 + half - 2.0);
    (0..CELL as usize)
        .flat_map(|y| (0..CELL as usize).map(move |x| (x, y)))
        .filter(move |&(x, y)| {
            (y as f64) >= lo && (y as f64) < hi && x >= 2 && x < CELL as usize - 2
        })
}

fn rgb_at(f: &RenderedFrame, x: usize, y: usize) -> [f64; 3] {
    let i = 4 * (y * f.width + x);
    [0, 1, 2].map(|c| f64::from(f.rgba[i + c]) / 255.0)
}

/// Show surface map of a hemisphere is its analytic surface, `rgb = (n + 1) / 2`: the frame, over the pixels well inside the hemisphere
/// and over the wall, is within the quantisation of the codes and the guided refinement of the planes. It makes no light map, and it is
/// a view of a node at its identity.
#[test]
fn show_surface_map_of_a_hemisphere_is_the_analytic_surface() {
    use ym_core::pipeline::MaskStyle;
    let d = photo();
    let s = spy(AnalyticScene::Hemisphere, 96);
    let r = renderer(Some(s.engine.clone()));
    let src = d
        .source()
        .with_settings(graph_with(relight("directional", 0.0)));
    let st = view_of(MaskStyle::SurfaceMap);
    let f = settled_view(&r, &src, &st);
    let (mut sum, mut worst, mut count) = (0.0f64, 0.0f64, 0usize);
    let (mut sum_in, mut count_in) = (0.0f64, 0usize);
    for (x, y) in photo_pixels() {
        let (a, b) = place(x, y);
        let hit = AnalyticScene::Hemisphere.hit(a, b).expect("a wall");
        let want = hit.normal.map(|v| (v + 1.0) / 2.0);
        let got = rgb_at(&f, x, y);
        let err = (0..3).map(|c| (got[c] - want[c]).abs()).fold(0.0, f64::max);
        sum += err;
        count += 1;
        if a * a + b * b < 0.08 * 0.08 {
            sum_in += err;
            count_in += 1;
        }
        worst = worst.max(err);
    }
    let (mean, mean_in) = (sum / count as f64, sum_in / count_in as f64);
    eprintln!(
        "RL-17 surface map of a hemisphere: mean error {mean:.4} over {count} pixels, {mean_in:.4} in the middle ({count_in}), worst {worst:.3}"
    );
    assert!(
        mean < 0.012,
        "the surface map is not the analytic one: mean error {mean}"
    );
    assert!(
        mean_in < 0.005,
        "the middle of the hemisphere is not the analytic surface: {mean_in}"
    );
    // The middle of the hemisphere faces the camera: (0.5, 0.5, 1).
    let mid = rgb_at(&f, CELL as usize / 2, CELL as usize / 2);
    assert!(
        (mid[0] - 0.5).abs() < 0.02 && (mid[1] - 0.5).abs() < 0.02 && mid[2] > 0.97,
        "{mid:?}"
    );
    // It made the surface once, and no light map.
    assert_eq!(s.runs.load(Ordering::SeqCst), 1);
    assert_eq!(
        r.surface_light_maps(d.id),
        0,
        "Show surface map made a light map"
    );
}

/// The node's key as the oracle gives it on the analytic hemisphere: `m` (the frame of Show mask) times `L` at the true normal.
fn expected_key(mask: &RenderedFrame, light: &ym_color::relight::Light, x: usize, y: usize) -> f64 {
    let (a, b) = place(x, y);
    let hit = AnalyticScene::Hemisphere.hit(a, b).expect("a wall");
    let map = ym_color::relight::LightMap::from_handles(light, [0.0; 3], [0.0; 3]);
    let m = rgb_at(mask, x, y)[0];
    (m * map.at(hit.normal, [0.0; 3], 0.0, None)).clamp(0.0, 1.0)
}

/// A Relight node with a Radial row, so that `m` is not 1 everywhere.
fn masked(ty: &str, ev: f64) -> Value {
    let mut node = relight(ty, ev);
    node["masks"] = json!({ "invert": false, "items": [
        { "kind": "radial", "center": [0.5, 0.5], "radii": [0.3, 0.25], "feather": 0.5 } ] });
    node
}

/// Show light is `m` times the oracle's `L`; Show mask is `m` alone and does not run the light map; both are views of a node whose
/// trim and grade are at their identity.
#[test]
fn show_light_is_m_times_l_and_show_mask_is_m_alone() {
    use ym_color::relight::{Directional, Light};
    use ym_core::pipeline::MaskStyle;
    let d = photo();
    let s = spy(AnalyticScene::Hemisphere, 96);
    let r = renderer(Some(s.engine.clone()));
    // Exposure 0: the node does nothing to the picture, and the view still shows its light.
    let src = d
        .source()
        .with_settings(graph_with(masked("directional", 0.0)));
    let mask_frame = frame_of(&r, &src, &view_of(MaskStyle::MaskOnly));
    assert_eq!(r.surface_workers(d.id), 0, "Show mask asked for a surface");
    let light = settled_view(&r, &src, &view_of(MaskStyle::Light));
    assert_eq!(
        r.surface_light_maps(d.id),
        1,
        "one light map for the one light"
    );
    let oracle = Light::Directional(Directional {
        azimuth_deg: 300.0,
        elevation_deg: 40.0,
        softness: 25.0,
    });
    let (mut sum, mut worst, mut n, mut lit) = (0.0f64, 0.0f64, 0usize, 0usize);
    for (x, y) in photo_pixels() {
        let want = expected_key(&mask_frame, &oracle, x, y);
        let got = rgb_at(&light, x, y);
        // Grey: the same value in every channel.
        assert!((got[0] - got[1]).abs() < 1e-9 && (got[1] - got[2]).abs() < 1e-9);
        let err = (got[0] - want).abs();
        sum += err;
        worst = worst.max(err);
        n += 1;
        lit += usize::from(got[0] > 0.2);
    }
    let mean = sum / n as f64;
    eprintln!(
        "RL-17 Show light against m x L of the oracle: mean {mean:.4}, worst {worst:.3} over {n} pixels ({lit} lit)"
    );
    assert!(mean < 0.012, "Show light is not m x L: mean error {mean}");
    assert!(lit > 500, "the light was not seen");
    // It is not Show mask: the mask alone is white where the light is dark.
    assert_ne!(light.rgba, mask_frame.rgba);
    let centre = rgb_at(&mask_frame, CELL as usize / 2, CELL as usize / 2)[0];
    assert!(centre > 0.95, "the Radial's middle is not 1: {centre}");
}

/// A Fill's occlusion is in Show light: the key is darker where the wall meets the hemisphere, and the same everywhere Occlusion is 0.
#[test]
fn show_light_includes_a_fills_occlusion() {
    use ym_core::pipeline::MaskStyle;
    let d = photo();
    let s = spy(AnalyticScene::Hemisphere, 96);
    let r = renderer(Some(s.engine.clone()));
    let with = |o: f64| {
        let mut node = relight("fill", 0.0);
        node["light"]["fill"]["occlusion"] = json!(o);
        d.source().with_settings(graph_with(node))
    };
    let (open, shut) = (with(0.0), with(100.0));
    let st = view_of(MaskStyle::Light);
    let a = settled_view(&r, &open, &st);
    let b = settled_view(&r, &shut, &st);
    let (mut darker, mut lighter) = (0usize, 0usize);
    for (x, y) in photo_pixels() {
        let (va, vb) = (rgb_at(&a, x, y)[0], rgb_at(&b, x, y)[0]);
        darker += usize::from(vb + 1.5 / 255.0 < va);
        lighter += usize::from(vb > va + 1.5 / 255.0);
    }
    eprintln!("RL-17 Fill occlusion in Show light: {darker} pixels darker, {lighter} lighter");
    assert!(
        darker > 200,
        "occlusion changed nothing in Show light: {darker}"
    );
    assert_eq!(lighter, 0, "occlusion made the key lighter");
}

/// No surface yet, no model, a bypassed node and a node that is not a Relight node: what each view shows.
#[test]
fn the_views_leave_the_photo_until_there_is_a_surface_and_a_relight_node() {
    use ym_core::pipeline::MaskStyle;
    let d = photo();
    let styles = [MaskStyle::SurfaceMap, MaskStyle::Light];
    // No model: the photo, as without a view.
    let none = renderer(None);
    let src = d
        .source()
        .with_settings(graph_with(relight("directional", 1.0)));
    let plain_frame = frame_of(&none, &src, &picture_view()).rgba;
    for style in styles {
        assert_eq!(
            frame_of(&none, &src, &view_of(style)).rgba,
            plain_frame,
            "{style:?} with no model"
        );
    }
    // A bypassed node: the photo.
    let s = spy(AnalyticScene::Hemisphere, 96);
    let r = renderer(Some(s.engine.clone()));
    let mut node = relight("directional", 1.0);
    node["bypass"] = json!(true);
    let off = d.source().with_settings(graph_with(node));
    let off_frame = frame_of(&r, &off, &picture_view()).rgba;
    for style in styles {
        assert_eq!(
            frame_of(&r, &off, &view_of(style)).rgba,
            off_frame,
            "{style:?} of a bypassed node"
        );
    }
    assert_eq!(
        r.surface_workers(d.id),
        0,
        "a bypassed node started the worker"
    );
    // A surface that is not made yet: the photo (the first frame), and the worker is asked for it.
    let r = renderer(Some(s.engine.clone()));
    let inert = d
        .source()
        .with_settings(graph_with(relight("directional", 0.0)));
    let plain_frame = frame_of(&r, &inert, &picture_view()).rgba;
    for style in styles {
        let first = frame_of(&r, &inert, &view_of(style));
        if r.surface_ready(&inert) {
            continue;
        }
        assert_eq!(first.rgba, plain_frame, "{style:?} before the surface");
    }
    wait_until("the worker", 60, || {
        !r.surface_worker_alive(inert.id) && r.surface_ready(&inert)
    });
    assert_eq!(r.surface_workers(d.id), 1);
    for style in styles {
        assert_ne!(
            frame_of(&r, &inert, &view_of(style)).rgba,
            plain_frame,
            "{style:?} with a surface"
        );
    }
    // A corrector is not a Relight node: its views are Show mask.
    let doc = json!({ "id": 2, "kind": "corrector", "pos": [1.0, 0.0], "trim": { "exposure_ev": 1.0 },
        "masks": { "invert": false, "items": [ { "kind": "radial", "center": [0.5, 0.5], "radii": [0.3, 0.25] } ] } });
    let corrector = d.source().with_settings(graph_with(doc));
    let mask_only = frame_of(&r, &corrector, &view_of(MaskStyle::MaskOnly)).rgba;
    for style in styles {
        assert_eq!(
            frame_of(&r, &corrector, &view_of(style)).rgba,
            mask_only,
            "{style:?} of a corrector"
        );
    }
}

/// The views are the viewport's: not in the Before view, the readout, an export, a thumbnail or the frames that follow.
#[test]
fn the_views_are_never_in_the_before_view_the_readout_an_export_or_a_thumbnail() {
    use ym_core::pipeline::MaskStyle;
    let d = photo();
    let s = spy(AnalyticScene::Hemisphere, 96);
    let r = renderer(Some(s.engine.clone()));
    let src = d
        .source()
        .with_settings(graph_with(masked("directional", 1.0)));
    let export = |r: &Renderer| full_bits(r, &src).expect("export");
    let before_export = export(&r);
    let plain_frame = settled(&r, &src).rgba;
    let thumb = r
        .thumbnail_png(&src, &CancelToken::new())
        .expect("thumbnail");
    let nodes: Vec<_> = r
        .node_thumbnails(&src, &CancelToken::new())
        .expect("node thumbnails")
        .into_iter()
        .map(|t| t.png)
        .collect();
    for style in [MaskStyle::SurfaceMap, MaskStyle::Light] {
        let shown = settled_view(&r, &src, &view_of(style));
        assert_ne!(shown.rgba, plain_frame, "{style:?} drew the photo");
        // The Before view is the Before view.
        let mut with = view_of(style);
        with.before = true;
        let mut without = picture_view();
        without.before = true;
        assert_eq!(
            frame_of(&r, &src, &with).rgba,
            frame_of(&r, &src, &without).rgba,
            "{style:?}: Before"
        );
        // The readout reads the photo.
        for css in [(120.0, 120.0), (60.0, 100.0)] {
            let a = r
                .sample_pixel(&src, &view_of(style), css, &CancelToken::new())
                .expect("reading");
            let b = r
                .sample_pixel(&src, &picture_view(), css, &CancelToken::new())
                .expect("reading");
            assert_eq!(a, b, "{style:?}: readout at {css:?}");
        }
        // The next frames of the photo are the photo (the frame cache keeps the views apart).
        assert_eq!(
            frame_of(&r, &src, &picture_view()).rgba,
            plain_frame,
            "{style:?}: the frame after"
        );
    }
    assert_eq!(export(&r), before_export, "the export changed");
    assert_eq!(
        r.thumbnail_png(&src, &CancelToken::new())
            .expect("thumbnail"),
        thumb,
        "the thumbnail changed"
    );
    let after: Vec<_> = r
        .node_thumbnails(&src, &CancelToken::new())
        .expect("node thumbnails")
        .into_iter()
        .map(|t| t.png)
        .collect();
    assert_eq!(after, nodes, "the node thumbnails changed");
}

// ---- the depth under a handle (RL-16b) -------------------------------------------------------------------------------

/// `Renderer::surface_depth` answers `rho` under photo-frame points from the cache and starts nothing: none before there is a
/// surface (and with no model), 1 on a plane at the median, the near wall below and the far wall above 1 on a step, `f~`.
#[test]
fn the_surface_depth_reads_the_cache_and_starts_no_run() {
    let d = photo();
    let points = [[0.1, 0.5], [0.9, 0.5], [0.5, 0.5]];
    // No model: no answer.
    let none = renderer(None);
    assert_eq!(none.surface_depth(d.id, &points), None);
    // A model that has not run: no answer, and asking does not start the worker.
    let s = spy(AnalyticScene::Step, 96);
    let r = renderer(Some(s.engine.clone()));
    r.navigate(d.id);
    assert_eq!(r.surface_depth(d.id, &points), None);
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(s.runs.load(Ordering::SeqCst), 0, "a query started a run");
    assert_eq!(r.surface_workers(d.id), 0);
    // Made by a viewer: the step's walls, the right one nearer.
    let src = d.source().with_settings(graph_with(relight("point", 1.0)));
    let _ = settled(&r, &src);
    let runs = s.runs.load(Ordering::SeqCst);
    let got = r.surface_depth(d.id, &points).expect("a surface");
    let (far, near) = (got.rho[0].expect("left"), got.rho[1].expect("right"));
    assert!(near < far, "near {near} far {far}");
    assert!((far / near - 1.5).abs() < 1e-3, "ratio {}", far / near);
    assert!(
        (near - 1.0).abs() < 1e-3 || (far - 1.0).abs() < 1e-3,
        "one wall is the median"
    );
    assert!(got.f_tilde > 0.0);
    assert!(
        (got.aspect - 640.0 / 420.0).abs() < 0.05,
        "aspect {}",
        got.aspect
    );
    assert_eq!(got.rho.len(), points.len());
    assert_eq!(
        s.runs.load(Ordering::SeqCst),
        runs,
        "a query made a surface"
    );
    // A plane at the median: rho 1.
    let s = spy(AnalyticScene::Plane, 96);
    let r = renderer(Some(s.engine.clone()));
    r.navigate(d.id);
    let _ = settled(&r, &src);
    let got = r.surface_depth(d.id, &[[0.3, 0.3]]).expect("a surface");
    assert!((got.rho[0].expect("surface") - 1.0).abs() < 1e-3);
    // An unknown photo has none.
    assert_eq!(
        r.surface_depth(ym_core::session::PhotoId(9999), &points),
        None
    );
}
