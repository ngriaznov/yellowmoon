//! Skin sources for a removal (`docs/37-object-removal.md` sections 3.4, 3.5 and 9, task OR-09), on a **fake finder** and the mock
//! face models of `ym_retouch` (no weights). The mock skin is the ellipse inscribed in the face's box, with the mouth cut out.
//!
//! What is checked: a Heal on a face copies from that face's skin only (inside it, away from the mouth); a removal off the face is
//! not restricted; the Auto rule heals on skin up to 0.020 of the long edge; the key sees the faces only for a removal that meets
//! one; a face too small to find says so; no Face Refinement node is needed; the face worker runs once for a node and a removal.
mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::*;
use serde_json::{Value, json};
use ym_core::pipeline::{
    FaceModel, FakeFace, NeutralOnly, PhotoSource, RemovalAnalysis, RemovalSet, RemovalStatus,
    RenderOptions, Renderer, SkinNote,
};
use ym_core::settings::{DevelopSettings, NO_FILL_MODEL_SENTENCE, NormRect};
use ym_removal::skin::OnSkin;

const MODEL: &str = "ILCE-7RM4";
/// The face, as the finder gives it: shares of the picture (192 x 294 px of 640 x 420).
const FACE: [f64; 4] = [0.30, 0.12, 0.30, 0.70];
/// A second, small face (40 x 40 px): under the size floor of the tests that raise it.
const SMALL: [f64; 4] = [0.80, 0.60, 0.0625, 0.095];

fn model(faces: Vec<[f64; 4]>, floor: u32, calls: Arc<AtomicUsize>) -> Arc<FaceModel> {
    FaceModel::fake(
        &format!("skin{faces:?}{floor}"),
        floor,
        Arc::new(move |_, _, _| {
            calls.fetch_add(1, Ordering::SeqCst);
            faces
                .iter()
                .map(|f| FakeFace {
                    x: f[0],
                    y: f[1],
                    width: f[2],
                    height: f[3],
                    score: 0.9,
                })
                .collect()
        }),
    )
}

fn renderer(model: Option<Arc<FaceModel>>) -> Renderer {
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            face_model: model,
            data_root: Some(data_root()),
            gpu: None,
            ..RenderOptions::default()
        },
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

fn graph(nodes: Vec<Value>, order: &[u32]) -> DevelopSettings {
    let mut items = vec![json!({ "id": 1 })];
    items.extend(nodes);
    let mut links = Vec::new();
    let mut from = json!("input");
    for id in order {
        links.push(json!({ "from": { "node": from, "port": "picture" }, "to": { "node": id, "port": "picture" } }));
        from = json!(id);
    }
    links.push(json!({ "from": { "node": from, "port": "picture" }, "to": { "node": "output", "port": "picture" } }));
    serde_json::from_value::<DevelopSettings>(
        json!({ "nodes": { "items": items, "links": links } }),
    )
    .expect("a document")
    .validated()
    .expect("a valid graph")
    .0
}

fn removal_node(id: u32, removals: Vec<Value>) -> Value {
    json!({ "id": id, "kind": "removal", "pos": [id, 0.0], "removals": removals })
}

fn face_node(id: u32) -> Value {
    json!({ "id": id, "kind": "face_refinement", "pos": [id, 0.0] })
}

fn spot(id: u32, method: &str, x: f64, y: f64, radius: f64) -> Value {
    json!({ "id": id, "method": method, "select": { "kind": "spot", "center": [x, y], "radius": radius } })
}

fn one(removals: Vec<Value>) -> DevelopSettings {
    graph(vec![removal_node(2, removals)], &[1, 2])
}

fn wait_until(what: &str, secs: u64, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(secs);
    while !done() {
        assert!(Instant::now() < end, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Asks as a viewer does and waits until every removal has an analysis or a final state and both workers are idle.
fn settled(r: &Renderer, src: &PhotoSource) -> RemovalSet {
    let _ = r.removals_viewer(src).expect("views");
    wait_until("the workers", 60, || {
        !r.removal_worker_alive(src.id) && !r.faces_worker_alive(src.id)
    });
    let mut set = r.removals_viewer(src).expect("views");
    wait_until("the analyses", 60, || {
        set = r.removals_viewer(src).expect("views");
        !set.finding() && !r.removal_worker_alive(src.id)
    });
    set
}

fn analysis(set: &RemovalSet, id: u32) -> Arc<RemovalAnalysis> {
    set.node(2)
        .find(|v| v.id == id)
        .and_then(|v| v.analysis.clone())
        .unwrap_or_else(|| {
            panic!(
                "no analysis for removal {id}: {:?}",
                set.node(2).map(|v| &v.status).collect::<Vec<_>>()
            )
        })
}

/// Whether the photo-frame pixel is inside the face's ellipse shrunk by `shrink_px`, and outside the mouth grown by `grow_px`.
fn on_skin(px: [f64; 2], shrink_px: f64, grow_px: f64) -> bool {
    let (w, h) = (640.0, 420.0);
    let (cx, cy) = ((FACE[0] + FACE[2] / 2.0) * w, (FACE[1] + FACE[3] / 2.0) * h);
    let (rx, ry) = (FACE[2] * w / 2.0 - shrink_px, FACE[3] * h / 2.0 - shrink_px);
    let inside = ((px[0] - cx) / rx).powi(2) + ((px[1] - cy) / ry).powi(2) <= 1.0;
    // The mock mouth: an ellipse at (0.5, 0.74) of the face's box, semi-axes (0.16, 0.05) of it.
    let (mx, my) = (
        (FACE[0] + 0.5 * FACE[2]) * w,
        (FACE[1] + 0.74 * FACE[3]) * h,
    );
    let (mrx, mry) = (0.16 * FACE[2] * w + grow_px, 0.05 * FACE[3] * h + grow_px);
    let in_mouth = ((px[0] - mx) / mrx).powi(2) + ((px[1] - my) / mry).powi(2) <= 1.0;
    inside && !in_mouth
}

/// The place a Heal on a spot at `(x, y)` copies from, in photo pixels.
fn source_of(a: &RemovalAnalysis, x: f64, y: f64) -> [f64; 2] {
    let o = a.chosen_offset([640, 420]).expect("a heal piece");
    [x * 640.0 + o[0] * 640.0, y * 420.0 + o[1] * 640.0]
}

#[test]
fn a_heal_on_a_face_copies_from_its_skin_only() {
    let d = photo();
    let calls = Arc::new(AtomicUsize::new(0));
    let r = renderer(Some(model(vec![FACE], 24, calls)));
    r.navigate(d.id);
    // A mole near the face's upper cheek; the radius makes a heal on skin (0.016 of the long edge or less).
    let src = d
        .source()
        .with_settings(one(vec![spot(1, "heal", 0.45, 0.34, 0.006)]));
    let set = settled(&r, &src);
    let a = analysis(&set, 1);
    assert_eq!(a.pieces.len(), 1);
    assert_eq!(a.pieces[0].skin, OnSkin::Face(0));
    assert!(a.pieces[0].restricted);
    assert_eq!(a.skin_note(), SkinNote::Skin);
    let s = source_of(&a, 0.45, 0.34);
    assert!(
        on_skin(s, 2.0, 2.0),
        "the source {s:?} left the face's skin"
    );
    assert_ne!(s, [0.45 * 640.0, 0.34 * 420.0]);
}

#[test]
fn a_removal_off_the_face_is_not_restricted() {
    let d = photo();
    let r = renderer(Some(model(vec![FACE], 24, Arc::new(AtomicUsize::new(0)))));
    r.navigate(d.id);
    let src = d
        .source()
        .with_settings(one(vec![spot(1, "heal", 0.85, 0.2, 0.006)]));
    let set = settled(&r, &src);
    let a = analysis(&set, 1);
    assert_eq!(a.pieces[0].skin, OnSkin::No);
    assert!(!a.pieces[0].restricted);
    assert_eq!(a.skin_note(), SkinNote::None);
}

#[test]
fn the_auto_rule_heals_on_skin_and_fills_off_it() {
    let d = photo();
    let r = renderer(Some(model(vec![FACE], 24, Arc::new(AtomicUsize::new(0)))));
    r.navigate(d.id);
    // Radius 0.008 is a thickness of 0.016: past the small-heal limit (0.010), within the skin limit (0.020).
    let src = d.source().with_settings(one(vec![
        spot(1, "auto", 0.45, 0.34, 0.008),
        spot(2, "auto", 0.85, 0.2, 0.008),
    ]));
    let set = settled(&r, &src);
    if let (Some(on), Some(off)) = (
        set.node(2)
            .find(|v| v.id == 1)
            .and_then(|v| v.analysis.clone()),
        set.node(2)
            .find(|v| v.id == 2)
            .and_then(|v| v.analysis.clone()),
    ) {
        assert_eq!(on.piece_methods().0, 1, "on skin it heals");
        assert_eq!(off.piece_methods().1, 1, "off skin it fills");
    } else {
        // The off-skin Fill needs the network's weights; without them the removal says so and the on-skin one still heals. That removal 2
        // is "Can't be made" with the no-model sentence, and not with some other reason, shows that the Auto rule chose Fill for it.
        let on = analysis(&set, 1);
        assert_eq!(on.piece_methods().0, 1, "on skin it heals");
        let off = set.node(2).find(|v| v.id == 2).expect("removal 2");
        match &off.status {
            RemovalStatus::Failed(cant) => assert_eq!(
                cant.row_sentence(),
                NO_FILL_MODEL_SENTENCE,
                "off skin the Auto rule chose Fill, which has no model here"
            ),
            other => panic!("removal 2 has no analysis and is not failed: {other:?}"),
        }
    }
}

#[test]
fn the_key_sees_the_faces_only_for_a_removal_that_meets_one() {
    let d = photo();
    let r = renderer(Some(model(vec![FACE], 24, Arc::new(AtomicUsize::new(0)))));
    r.navigate(d.id);
    let src = d.source().with_settings(one(vec![
        spot(1, "heal", 0.45, 0.34, 0.006),
        spot(2, "heal", 0.90, 0.10, 0.003),
    ]));
    let _ = settled(&r, &src);
    let before = r.removal_analyses(d.id);
    assert_eq!(before, 2);
    // A crop that keeps both the face and the far spot changes the face picture: only the removal on the face is found again.
    let mut s = src.settings.clone();
    s.input_mut().crop = Some(ym_core::settings::Crop {
        rect: NormRect {
            x: 0.02,
            y: 0.02,
            width: 0.96,
            height: 0.96,
        },
        angle_deg: 0.0,
        aspect: ym_core::settings::CropAspect::Free,
        auto: false,
        perspective: None,
    });
    let cropped = src.with_settings(s);
    let _ = settled(&r, &cropped);
    assert_eq!(
        r.removal_analyses(d.id),
        before + 1,
        "only the removal that meets the face was found again"
    );
}

#[test]
fn a_face_under_the_floor_says_so() {
    let d = photo();
    // A 24 px floor finds the small face; a floor of 80 px drops it.
    let r = renderer(Some(model(
        vec![FACE, SMALL],
        80,
        Arc::new(AtomicUsize::new(0)),
    )));
    r.navigate(d.id);
    let src = d
        .source()
        .with_settings(one(vec![spot(1, "heal", 0.83, 0.65, 0.004)]));
    let set = settled(&r, &src);
    let a = analysis(&set, 1);
    assert_eq!(a.pieces[0].skin, OnSkin::SmallFace);
    assert!(!a.pieces[0].restricted);
    assert_eq!(a.skin_note(), SkinNote::SmallFace);
}

#[test]
fn no_face_refinement_node_is_needed_and_the_finder_runs_once_for_both() {
    let d = photo();
    let calls = Arc::new(AtomicUsize::new(0));
    let r = renderer(Some(model(vec![FACE], 24, Arc::clone(&calls))));
    r.navigate(d.id);
    let only = d
        .source()
        .with_settings(one(vec![spot(1, "heal", 0.45, 0.34, 0.006)]));
    let set = settled(&r, &only);
    assert!(a_restricted(&set));
    assert_eq!(r.faces_analyses(d.id), 1);
    assert_eq!(r.faces_workers(d.id), 1);
    // The same photo with a Face Refinement node as well: the analysis already made is the one both use.
    let both = d.source().with_settings(graph(
        vec![
            removal_node(2, vec![spot(1, "heal", 0.45, 0.34, 0.006)]),
            face_node(3),
        ],
        &[1, 2, 3],
    ));
    let _ = r.removals_viewer(&both).expect("views");
    let _ = r.faces_ready(&both);
    r.faces_prepare(&both);
    wait_until("the face worker", 60, || !r.faces_worker_alive(d.id));
    let _ = settled(&r, &both);
    assert_eq!(r.faces_analyses(d.id), 1, "the faces were found once");
    assert_eq!(calls.load(Ordering::SeqCst), 1, "the finder ran once");
}

fn a_restricted(set: &RemovalSet) -> bool {
    set.node(2)
        .filter_map(|v| v.analysis.clone())
        .any(|a| a.skin_note() == SkinNote::Skin)
}

#[test]
fn a_photo_with_no_face_model_is_not_restricted() {
    let d = photo();
    let r = renderer(None);
    r.navigate(d.id);
    let src = d
        .source()
        .with_settings(one(vec![spot(1, "heal", 0.45, 0.34, 0.006)]));
    let set = settled(&r, &src);
    let a = analysis(&set, 1);
    assert_eq!(a.skin_note(), SkinNote::None);
    assert_eq!(r.faces_analyses(d.id), 0);
    let _ = Mutex::new(());
}
