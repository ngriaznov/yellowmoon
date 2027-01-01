//! The removal worker, its cache and its states (`docs/37-object-removal.md` sections 3.2, 3.3, 3.8, 6.2 and 9, task OR-06).
//!
//! The tests run on a **fake analyser** (`RemovalAnalyser::fake` with a field made by hand), so they need no weights: what
//! they count is what the worker makes and when.
mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::*;
use serde_json::{Value, json};
use ym_core::pipeline::{
    CantBeMade, NeutralOnly, PhotoSource, RemovalAnalyser, RemovalPhase, RemovalSet, RemovalStatus,
    RenderError, RenderOptions, Renderer,
};
use ym_core::settings::{DevelopSettings, ExposureSetting, WhiteBalanceSetting};
use ym_gpu::queue::CancelToken;
use ym_removal::analysis::{
    FieldError, FieldSource, NotBuilt, PieceField, PieceRequest, TestField,
};
use ym_removal::holes::Resolved;

const MODEL: &str = "ILCE-7RM4";

// ---- fakes ---------------------------------------------------------------------------------------------------------

/// A field source that counts the pieces it is asked for.
struct Counting {
    inner: TestField,
    pieces: Arc<AtomicUsize>,
}

impl FieldSource for Counting {
    fn id(&self) -> String {
        format!("counting:{}", self.inner.id())
    }

    fn builds(&self, resolved: Resolved) -> bool {
        self.inner.builds(resolved)
    }

    fn make(&self, req: &PieceRequest<'_>) -> Result<PieceField, FieldError> {
        self.pieces.fetch_add(1, Ordering::SeqCst);
        self.inner.make(req)
    }
}

fn renderer_with(source: Option<Arc<dyn FieldSource>>) -> Renderer {
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            removal_analyser: source.map(RemovalAnalyser::fake),
            data_root: Some(data_root()),
            gpu: None,
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

fn renderer(offset: [i16; 2]) -> Renderer {
    renderer_with(Some(Arc::new(TestField::constant(offset))))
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

// ---- documents -----------------------------------------------------------------------------------------------------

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

fn graph(nodes: Vec<Value>, order: &[u32]) -> DevelopSettings {
    let mut items = vec![json!({ "id": 1 })];
    items.extend(nodes);
    let doc = json!({ "nodes": { "items": items, "links": line(order) } });
    serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a valid graph")
        .0
}

fn corrector(id: u32, ev: f64) -> Value {
    json!({ "id": id, "kind": "corrector", "pos": [id, 0.0], "trim": { "exposure_ev": ev } })
}

fn node(id: u32, removals: Vec<Value>) -> Value {
    json!({ "id": id, "kind": "removal", "pos": [id, 0.0], "removals": removals })
}

fn spot(id: u32, x: f64, y: f64) -> Value {
    json!({ "id": id, "method": "heal", "select": { "kind": "spot", "center": [x, y], "radius": 0.02 } })
}

fn spot_r(id: u32, x: f64, y: f64, radius: f64) -> Value {
    json!({ "id": id, "method": "heal", "select": { "kind": "spot", "center": [x, y], "radius": radius } })
}

/// Input, Main, one Removal node (2) with these removals, Output.
fn one(removals: Vec<Value>) -> DevelopSettings {
    graph(vec![node(2, removals)], &[1, 2])
}

fn edited(src: &PhotoSource, f: impl FnOnce(&mut DevelopSettings)) -> PhotoSource {
    let mut s = src.settings.clone();
    f(&mut s);
    src.with_settings(s)
}

fn wait_until(what: &str, secs: u64, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(secs);
    while !done() {
        assert!(Instant::now() < end, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Asks as a viewer does, then waits for the worker to end.
fn settled(r: &Renderer, src: &PhotoSource) -> RemovalSet {
    let _ = r.removals_viewer(src).expect("views");
    wait_until("the removal worker", 60, || !r.removal_worker_alive(src.id));
    r.removals_viewer(src).expect("views")
}

fn ready(set: &RemovalSet, node: u32, id: u32) -> bool {
    set.node(node)
        .any(|v| v.id == id && v.status == RemovalStatus::Ready && v.analysis.is_some())
}

fn analysis_of(set: &RemovalSet, node: u32, id: u32) -> Arc<ym_core::pipeline::RemovalAnalysis> {
    set.node(node)
        .find(|v| v.id == id)
        .and_then(|v| v.analysis.clone())
        .unwrap_or_else(|| panic!("no analysis for removal {id} of node {node}"))
}

fn status_of(set: &RemovalSet, node: u32, id: u32) -> RemovalStatus {
    set.node(node)
        .find(|v| v.id == id)
        .map(|v| v.status.clone())
        .expect("a view")
}

// ---- the states ----------------------------------------------------------------------------------------------------

/// A viewer never waits: a fresh photo gives views with no analysis (the identity) and the worker makes them; then they are Ready.
#[test]
fn a_viewer_never_waits_and_the_worker_makes_the_analyses() {
    let d = photo();
    let r = renderer([0, 100]);
    let heard = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&heard);
    r.set_removal_listener(Arc::new(move |_, phase| sink.lock().unwrap().push(phase)));
    r.navigate(d.id);
    let src = d
        .source()
        .with_settings(one(vec![spot(1, 0.5, 0.5), spot(2, 0.2, 0.3)]));
    let t = Instant::now();
    let first = r.removals_viewer(&src).expect("views");
    assert!(
        t.elapsed() < Duration::from_millis(100),
        "the viewer waited for the analysis"
    );
    assert_eq!(first.views.len(), 2);
    assert!(
        first.views.iter().all(|v| v.analysis.is_none()
            && matches!(v.status, RemovalStatus::Waiting | RemovalStatus::Running)),
        "a fresh photo had an analysis or a final state"
    );
    assert!(first.finding());
    assert_eq!(r.removal_analyses(d.id), 0);
    wait_until("the worker", 60, || {
        !r.removal_worker_alive(d.id) && r.removal_analyses(d.id) == 2
    });
    let set = r.removals_viewer(&src).expect("views");
    assert!(ready(&set, 2, 1) && ready(&set, 2, 2));
    assert!(!set.finding());
    assert_eq!(
        heard.lock().unwrap().as_slice(),
        [
            RemovalPhase::Started,
            RemovalPhase::Progress { done: 1, total: 2 },
            RemovalPhase::Progress { done: 2, total: 2 },
            RemovalPhase::Finished { failed: None }
        ]
    );
    assert_eq!((r.removal_analyses(d.id), r.removal_workers(d.id)), (2, 1));
    assert_eq!(r.removal_export_analyses(d.id), 0);
    // Asking again makes nothing.
    let _ = settled(&r, &src);
    assert_eq!((r.removal_analyses(d.id), r.removal_workers(d.id)), (2, 1));
    // A photo with no removal makes no worker.
    let plain = d
        .source()
        .with_settings(graph(vec![corrector(2, 0.3)], &[1, 2]));
    assert!(r.removals_viewer(&plain).expect("views").views.is_empty());
}

/// The head shows "Finding… (n of m)": the progress is there while the worker works, and gone after.
#[test]
fn the_progress_counts_the_removals() {
    let d = photo();
    let r = renderer([0, 100]);
    r.navigate(d.id);
    let src = d.source().with_settings(one(vec![
        spot(1, 0.5, 0.5),
        spot(2, 0.2, 0.3),
        spot(3, 0.8, 0.7),
    ]));
    assert_eq!(r.removal_progress(d.id), None);
    let _ = r.removals_viewer(&src).expect("views");
    let mut seen = Vec::new();
    wait_until("the worker", 60, || {
        if let Some(p) = r.removal_progress(d.id) {
            seen.push(p);
        }
        !r.removal_worker_alive(d.id) && r.removal_analyses(d.id) == 3
    });
    assert!(
        seen.iter()
            .all(|&(done, total)| done <= total && total == 3)
    );
    assert_eq!(
        r.removal_progress(d.id),
        None,
        "progress stays after the end"
    );
}

// ---- analysis once -------------------------------------------------------------------------------------------------

/// A drag of any node's slider before or after the node, of Edge, the eye, the bypass, the crop, the turn and the lens sliders make no
/// new analysis; the Input's exposure makes none; Kelvin makes one for each removal, and the old field is used meanwhile.
#[test]
fn analysis_once() {
    let d = photo();
    let pieces = Arc::new(AtomicUsize::new(0));
    let r = renderer_with(Some(Arc::new(Counting {
        inner: TestField::constant([0, 100]),
        pieces: Arc::clone(&pieces),
    })));
    r.navigate(d.id);
    let src = d.source().with_settings(graph(
        vec![
            corrector(2, 0.0),
            node(3, vec![spot(1, 0.5, 0.5), spot(2, 0.2, 0.3)]),
            corrector(4, 0.0),
        ],
        &[1, 2, 3, 4],
    ));
    let first = settled(&r, &src);
    assert!(ready(&first, 3, 1) && ready(&first, 3, 2));
    let base = r.removal_analyses(d.id);
    assert_eq!(base, 2);
    let base_pieces = pieces.load(Ordering::SeqCst);
    let mut cur = src.clone();
    let touch = |cur: &mut PhotoSource, what: &str, f: &dyn Fn(&mut DevelopSettings)| {
        *cur = edited(cur, |s| f(s));
        let set = r.removals_viewer(cur).expect("views");
        std::thread::sleep(Duration::from_millis(30));
        assert!(
            set.views.iter().all(|v| v.status == RemovalStatus::Ready),
            "{what}: a removal left Ready"
        );
        assert!(
            set.views.iter().all(|v| !v.stale),
            "{what}: a removal went stale"
        );
    };
    // Sliders of the nodes before and after.
    for ev in [0.2, 0.4, 0.8] {
        touch(&mut cur, "a corrector before", &|s| {
            s.nodes.corrector_mut(2).expect("node").trim.exposure_ev = ev;
        });
        touch(&mut cur, "a corrector after", &|s| {
            s.nodes.corrector_mut(4).expect("node").trim.exposure_ev = ev;
        });
    }
    // Main's grade.
    touch(&mut cur, "the Main node", &|s| {
        s.main_mut().trim.temperature = 25.0;
    });
    // Edge, the eye of one removal, the bypass.
    for edge in [10.0, 40.0, 90.0] {
        touch(&mut cur, "Edge", &|s| {
            s.nodes.removal_mut(3).expect("node").removals[0].edge = edge;
        });
    }
    touch(&mut cur, "the bypass", &|s| {
        s.nodes.removal_mut(3).expect("node").bypass = true;
    });
    touch(&mut cur, "the bypass off", &|s| {
        s.nodes.removal_mut(3).expect("node").bypass = false;
    });
    // The crop, the turn and the lens sliders.
    touch(&mut cur, "the crop", &|s| {
        s.input_mut().crop = Some(ym_core::settings::Crop {
            rect: ym_core::settings::NormRect {
                x: 0.1,
                y: 0.1,
                width: 0.7,
                height: 0.7,
            },
            angle_deg: 3.0,
            aspect: ym_core::settings::CropAspect::Free,
            auto: false,
            perspective: None,
        });
    });
    touch(&mut cur, "the turn", &|s| {
        s.input_mut().orientation = ym_core::settings::Orientation::Deg90;
    });
    touch(&mut cur, "the lens", &|s| {
        s.input_mut().lens.flares = 40.0;
        s.input_mut().lens.edges = 30.0;
        s.input_mut().lens.anamorphic = 20.0;
    });
    // The Input's exposure.
    for ev in [-1.0, 0.5, 1.0] {
        touch(&mut cur, "the Input's exposure", &|s| {
            s.input_mut().exposure = ExposureSetting::manual_ev(ev);
        });
    }
    // The eye of the second removal (and back): it is not asked for while off, and made again on again only if the cache has gone.
    cur = edited(&cur, |s| {
        s.nodes.removal_mut(3).expect("node").removals[1].enabled = false;
    });
    let _ = r.removals_viewer(&cur).expect("views");
    std::thread::sleep(Duration::from_millis(400));
    wait_until("the worker", 60, || !r.removal_worker_alive(d.id));
    cur = edited(&cur, |s| {
        s.nodes.removal_mut(3).expect("node").removals[1].enabled = true;
    });
    let _ = settled(&r, &cur);
    assert_eq!(
        (r.removal_analyses(d.id), pieces.load(Ordering::SeqCst)),
        (base, base_pieces),
        "a slider, the eye, the crop, the turn, the lens or the Input's exposure made an analysis"
    );

    // Kelvin makes one for each removal, and the old field is used until the new one is there.
    let warm = edited(&cur, |s| {
        s.input_mut().white_balance = WhiteBalanceSetting::manual_kelvin(3600.0, 0.0);
    });
    let meanwhile = r.removals_viewer(&warm).expect("views");
    for v in &meanwhile.views {
        assert!(
            v.analysis.is_some() && v.stale,
            "removal {} had no old field while the new one was made",
            v.id
        );
    }
    let old = analysis_of(&meanwhile, 3, 1);
    wait_until("the worker", 60, || {
        !r.removal_worker_alive(d.id) && r.removal_analyses(d.id) == base + 2
    });
    let now = r.removals_viewer(&warm).expect("views");
    assert!(ready(&now, 3, 1) && ready(&now, 3, 2));
    assert!(now.views.iter().all(|v| !v.stale));
    // The field is the same fixed offset, so the analyses agree where the pictures do not matter.
    assert_eq!(analysis_of(&now, 3, 1).hole_px, old.hole_px);
    assert_eq!(
        r.removal_analyses(d.id),
        base + 2,
        "Kelvin did not make one each"
    );
}

/// An edit of one removal makes the analysis of that one, and of those whose search windows it overlaps, and of no other.
#[test]
fn an_edit_of_one_removal_makes_only_its_own_and_its_neighbours() {
    let d = photo();
    let r = renderer([0, 100]);
    r.navigate(d.id);
    // 1 is far from 2 and 3; 2 and 3 are near each other.
    let removals = |radius: f64| {
        vec![
            spot(1, 0.1, 0.7),
            spot_r(2, 0.6, 0.3, radius),
            spot(3, 0.66, 0.3),
        ]
    };
    let src = d.source().with_settings(one(removals(0.02)));
    let set = settled(&r, &src);
    assert!((1..=3).all(|i| ready(&set, 2, i)));
    assert_eq!(r.removal_analyses(d.id), 3);
    let one_before = analysis_of(&set, 2, 1);
    let two = src.with_settings(one(removals(0.025)));
    let set2 = settled(&r, &two);
    assert!((1..=3).all(|i| ready(&set2, 2, i)));
    assert_eq!(
        r.removal_analyses(d.id),
        3 + 2,
        "an edit made more or fewer than its own and its neighbour"
    );
    assert!(
        Arc::ptr_eq(&one_before, &analysis_of(&set2, 2, 1)),
        "the far removal was made again"
    );
}

// ---- an export makes its own ---------------------------------------------------------------------------------------

#[test]
fn an_export_makes_its_own_analyses_and_keeps_none() {
    let d = photo();
    let r = renderer([0, 100]);
    r.navigate(d.id);
    let src = d
        .source()
        .with_settings(one(vec![spot(1, 0.5, 0.5), spot(2, 0.2, 0.3)]));
    let set = r
        .removals_export(&src, &CancelToken::new())
        .expect("an export set");
    assert!(ready(&set, 2, 1) && ready(&set, 2, 2));
    assert_eq!(r.removal_export_analyses(d.id), 2);
    assert_eq!(
        (r.removal_analyses(d.id), r.removal_workers(d.id)),
        (0, 0),
        "an export used or woke the viewer's worker"
    );
    // Keeps nothing: a second export makes them again.
    let _ = r.removals_export(&src, &CancelToken::new()).expect("again");
    assert_eq!(r.removal_export_analyses(d.id), 4);
    // The same bytes as the worker's.
    let viewer = settled(&r, &src);
    for id in [1, 2] {
        assert_eq!(*analysis_of(&viewer, 2, id), *analysis_of(&set, 2, id));
    }
    // Once the viewer has them, an export takes them as they are.
    let before = r.removal_export_analyses(d.id);
    let _ = r.removals_export(&src, &CancelToken::new()).expect("third");
    assert_eq!(r.removal_export_analyses(d.id), before);
}

/// An export analyses once (OR-07c): the check before the render holds its analyses and the render's own call takes them. They are held
/// only while the export lives, and the viewer's worker is never used or woken.
#[test]
fn an_export_holds_its_analyses_for_its_render_and_frees_them_when_it_ends() {
    let d = photo();
    let r = renderer([0, 100]);
    r.navigate(d.id);
    let src = d
        .source()
        .with_settings(one(vec![spot(1, 0.5, 0.5), spot(2, 0.2, 0.3)]));
    let held = r
        .hold_export_removals(&src, &CancelToken::new())
        .expect("the preflight");
    assert_eq!(r.removal_export_analyses(d.id), 2);
    // The render's own call takes the held set: the same analyses, none made.
    let again = r
        .removals_export(&src, &CancelToken::new())
        .expect("render");
    assert_eq!(
        r.removal_export_analyses(d.id),
        2,
        "the render analysed again"
    );
    assert!(ready(&again, 2, 1) && ready(&again, 2, 2));
    // Other settings are another export: they are made.
    let other = d.source().with_settings(one(vec![spot(1, 0.6, 0.5)]));
    let _ = r
        .removals_export(&other, &CancelToken::new())
        .expect("other");
    assert_eq!(r.removal_export_analyses(d.id), 3);
    assert_eq!(
        (r.removal_analyses(d.id), r.removal_workers(d.id)),
        (0, 0),
        "an export used or woke the viewer's worker"
    );
    // Nothing is kept once the export ends.
    drop(held);
    let _ = r.removals_export(&src, &CancelToken::new()).expect("after");
    assert_eq!(
        r.removal_export_analyses(d.id),
        5,
        "the analyses outlived the export"
    );
}

/// The windows of one pass share the raw group (OR-07c): the pictures are the ones a read of each window by itself gives, bit for bit, and
/// the group is made once for the pass, not once a window.
#[test]
fn the_windows_of_a_pass_share_one_raw_group_and_are_the_same_bits() {
    let d = photo();
    let r = renderer([0, 100]);
    r.navigate(d.id);
    let src = d.source();
    let areas = [
        ym_color::mask_raster::Area {
            x: 40,
            y: 30,
            w: 120,
            h: 90,
        },
        ym_color::mask_raster::Area {
            x: 300,
            y: 200,
            w: 200,
            h: 150,
        },
        ym_color::mask_raster::Area {
            x: 0,
            y: 0,
            w: 640,
            h: 420,
        },
    ];
    let cancel = CancelToken::new();
    let shared = r
        .removal_windows_shared(&src, &areas, &cancel)
        .expect("a pass");
    for (area, (picture, guide)) in areas.iter().zip(&shared) {
        let (alone, alone_guide) = r.removal_window(&src, *area, &cancel).expect("alone");
        assert_eq!(picture.data(), alone.data(), "{area:?}");
        assert_eq!(*guide, alone_guide, "{area:?}");
    }
    assert_eq!(r.removal_window_reads(d.id), 3);
    assert_eq!(r.removal_group_reads(d.id), 1, "a group for each window");
}

/// The prepared chain of a photo is kept for its next pass (the analysis reader's renderer keeps the photo until it is left or memory is
/// short), and the windows are the same bits as when the chain is prepared again.
#[test]
fn the_next_pass_of_a_photo_does_not_prepare_the_chain_again() {
    let d = photo();
    let r = renderer([0, 100]);
    r.navigate(d.id);
    let src = d.source();
    let areas = [ym_color::mask_raster::Area {
        x: 40,
        y: 30,
        w: 120,
        h: 90,
    }];
    let cancel = CancelToken::new();
    let first = r
        .removal_windows_shared(&src, &areas, &cancel)
        .expect("a pass");
    assert_eq!(r.removal_group_reads(d.id), 1);
    let second = r
        .removal_windows_shared(&src, &areas, &cancel)
        .expect("a pass");
    assert_eq!(
        r.removal_group_reads(d.id),
        1,
        "the second pass prepared the chain again"
    );
    assert_eq!(first[0].0.data(), second[0].0.data());
    assert_eq!(first[0].1, second[0].1);
    // A memory warning lets it go; the next pass makes it again, and the same bits.
    assert_eq!(r.release_analysis_caches(), 1);
    let third = r
        .removal_windows_shared(&src, &areas, &cancel)
        .expect("a pass");
    assert_eq!(r.removal_group_reads(d.id), 2);
    assert_eq!(first[0].0.data(), third[0].0.data());
    // Leaving the photo lets it go too.
    r.navigate(ym_core::session::PhotoId(d.id.0 + 1000));
    let fourth = r
        .removal_windows_shared(&src, &areas, &cancel)
        .expect("a pass");
    assert_eq!(r.removal_group_reads(d.id), 3);
    assert_eq!(first[0].0.data(), fourth[0].0.data());
}

/// An export that is cancelled says so.
#[test]
fn a_cancelled_export_is_cancelled() {
    let d = photo();
    let r = renderer([0, 100]);
    r.navigate(d.id);
    let src = d.source().with_settings(one(vec![spot(1, 0.5, 0.5)]));
    let cancel = CancelToken::new();
    cancel.cancel();
    assert!(matches!(
        r.removals_export(&src, &cancel),
        Err(RenderError::Cancelled)
    ));
}

// ---- the forbidden sets ---------------------------------------------------------------------------------------------

/// A source is never inside another hole of this node: a field that lands on the next removal is refused for the one it was made for.
#[test]
fn a_source_is_never_inside_another_hole_of_the_node() {
    let d = photo();
    // 0.3 and 0.39375 of the width are 60 px apart, inside the search window.
    let r = renderer([60, 0]);
    r.navigate(d.id);
    let src = d
        .source()
        .with_settings(one(vec![spot(1, 0.3, 0.5), spot(2, 0.39375, 0.5)]));
    let set = settled(&r, &src);
    assert_eq!(
        status_of(&set, 2, 1),
        RemovalStatus::Failed(CantBeMade::NothingToCopy),
        "a source inside the other hole was let through"
    );
    assert!(ready(&set, 2, 2), "the other removal was not made");
    // The export says it with the sentence.
    let err = r
        .removals_export(&src, &CancelToken::new())
        .expect_err("an export refused");
    let RenderError::Removal(sentence) = err else {
        panic!("not a removal error");
    };
    assert_eq!(
        sentence,
        "Removal 1 can't be made. Nothing to copy from here. Mark a smaller area, or delete the removal, and export again."
    );
}

/// Nor inside the holes of an earlier Removal node.
#[test]
fn a_source_is_never_inside_a_hole_of_an_earlier_removal_node() {
    let d = photo();
    let r = renderer([60, 0]);
    r.navigate(d.id);
    let src = d.source().with_settings(graph(
        vec![
            node(2, vec![spot(1, 0.39375, 0.5)]),
            node(3, vec![spot(1, 0.3, 0.5)]),
        ],
        &[1, 2, 3],
    ));
    let set = settled(&r, &src);
    assert!(ready(&set, 2, 1));
    assert_eq!(
        status_of(&set, 3, 1),
        RemovalStatus::Failed(CantBeMade::NothingToCopy)
    );
    // The earlier node sees nothing of the later one: it is free to copy from where the later hole is.
    let src2 = d.source().with_settings(graph(
        vec![
            node(2, vec![spot(1, 0.3, 0.5)]),
            node(3, vec![spot(1, 0.39375, 0.5)]),
        ],
        &[1, 2, 3],
    ));
    let set2 = settled(&r, &src2);
    assert!(
        ready(&set2, 2, 1),
        "an earlier node was held by a later hole"
    );
    assert!(ready(&set2, 3, 1));
}

// ---- overlaps and order ---------------------------------------------------------------------------------------------

/// Every permutation of three overlapping removals gives the same analyses bit for bit, and the apply order is by id.
#[test]
fn every_permutation_of_three_overlapping_removals_gives_the_same_analyses() {
    let d = photo();
    let ids = [(1u32, 0.50, 0.50), (2, 0.52, 0.52), (3, 0.54, 0.50)];
    let perms: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut first: Option<Vec<Arc<ym_core::pipeline::RemovalAnalysis>>> = None;
    for p in perms {
        // A fresh renderer each time: nothing carries over.
        let r = renderer([0, 100]);
        r.navigate(d.id);
        let removals: Vec<Value> = p
            .iter()
            .map(|&i| spot(ids[i].0, ids[i].1, ids[i].2))
            .collect();
        let src = d.source().with_settings(one(removals));
        let set = settled(&r, &src);
        let made: Vec<_> = (1..=3).map(|i| analysis_of(&set, 2, i)).collect();
        assert!((1..=3).all(|i| ready(&set, 2, i)), "{p:?}: not all made");
        let order: Vec<usize> = set
            .node(2)
            .filter(|v| v.analysis.is_some())
            .map(|v| v.id as usize)
            .collect();
        let _ = order;
        // The apply reads the lower id last, whatever the list.
        let apply = set.pieces_for_apply(2);
        let want: Vec<ym_color::removal::PieceAnalysis> = (1..=3u32)
            .rev()
            .flat_map(|i| {
                analysis_of(&set, 2, i)
                    .pieces
                    .iter()
                    .map(|q| q.analysis.clone())
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(apply.len(), want.len());
        for (g, w) in apply.iter().zip(want.iter()) {
            assert_eq!(*g, w, "{p:?}: the apply order is not by descending id");
        }
        match &first {
            None => first = Some(made),
            Some(f) => {
                for (a, b) in f.iter().zip(made.iter()) {
                    assert_eq!(**a, **b, "{p:?}: other analyses");
                }
            }
        }
    }
}

// ---- the photo's edge and corner -------------------------------------------------------------------------------------

/// A hole at the photo's edge and corner is made, its sources inside the photo.
#[test]
fn a_hole_at_the_edge_and_the_corner_is_made() {
    let d = photo();
    for (x, y, offset) in [
        (0.0, 0.5, [150i16, 0i16]),
        (1.0, 0.5, [-150, 0]),
        (0.5, 0.0, [0, 150]),
        (0.0, 0.0, [150, 100]),
        (1.0, 1.0, [-150, -100]),
    ] {
        let r = renderer(offset);
        r.navigate(d.id);
        let src = d.source().with_settings(one(vec![spot(1, x, y)]));
        let set = settled(&r, &src);
        assert!(ready(&set, 2, 1), "({x}, {y}): not made");
        assert!(analysis_of(&set, 2, 1).hole_px > 0, "({x}, {y}): no hole");
    }
    // A source outside the photo is always refused.
    let r = renderer([-300, 0]);
    r.navigate(d.id);
    let src = d.source().with_settings(one(vec![spot(1, 0.0, 0.5)]));
    let set = settled(&r, &src);
    assert_eq!(
        status_of(&set, 2, 1),
        RemovalStatus::Failed(CantBeMade::NothingToCopy)
    );
}

// ---- limits and methods that are not built ---------------------------------------------------------------------------

/// A hole that is too big is "Can't be made", with the sentence of the limit.
#[test]
fn a_hole_over_the_limit_can_not_be_made() {
    let d = photo();
    let r = renderer([0, 100]);
    r.navigate(d.id);
    let src = d.source().with_settings(one((1..=6)
        .map(|i| spot_r(i, 0.15 * f64::from(i), 0.3, 0.1))
        .collect()));
    let set = settled(&r, &src);
    assert!(
        (1..=6).all(|i| matches!(
            status_of(&set, 2, i),
            RemovalStatus::Failed(CantBeMade::TooBig)
        )),
        "holes over a quarter of the photo were made"
    );
    // Each of them alone is within the limit.
    let one_src = d
        .source()
        .with_settings(one(vec![spot_r(1, 0.5, 0.3, 0.1)]));
    let alone = renderer([0, 200]);
    alone.navigate(d.id);
    assert!(ready(&settled(&alone, &one_src), 2, 1));
    assert!(set.first_failure().is_some());
}

/// Heal is built and Fill is not (OR-12): a Fill removal is "Can't be made", and an export says why.
#[test]
fn a_method_that_is_not_built_can_not_be_made_and_refuses_the_export() {
    let d = photo();
    let r = Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            data_root: Some(data_root()),
            gpu: None,
            // Heal built, Fill not: the built-in analyser has both since OR-12 and OR-07b.
            removal_analyser: Some(RemovalAnalyser::fake(Arc::new(
                ym_removal::analysis::CompositeSource::new(
                    Arc::new(ym_removal::analysis::HealSource::new()),
                    Arc::new(NotBuilt),
                ),
            ))),
            ..RenderOptions::default()
        },
    )
    .expect("render thread");
    r.navigate(d.id);
    let fill = json!({ "id": 2, "method": "fill",
        "select": { "kind": "spot", "center": [0.2, 0.2], "radius": 0.02 } });
    let src = d.source().with_settings(one(vec![spot(1, 0.5, 0.5), fill]));
    let set = settled(&r, &src);
    assert!(
        !matches!(
            status_of(&set, 2, 1),
            RemovalStatus::Failed(CantBeMade::NotBuilt(_))
        ),
        "Heal is built"
    );
    assert_eq!(
        status_of(&set, 2, 2),
        RemovalStatus::Failed(CantBeMade::NotBuilt(Resolved::Fill))
    );
    assert!(
        set.node(2)
            .filter(|v| v.id == 2)
            .all(|v| v.analysis.is_none())
    );
    let RenderError::Removal(sentence) = r
        .removals_export(&src, &CancelToken::new())
        .expect_err("refused")
    else {
        panic!("not a removal error");
    };
    assert_eq!(
        sentence,
        "Removal 2 can't be made. Filling is not available in this version. Update Yellowmoon, or delete the removal, and export again."
    );
    // A removal with a source the person gave needs no search: it is made.
    let manual = json!({ "id": 1, "method": "heal", "source": { "mode": "offset", "offset": [-0.3, 0.0] },
        "select": { "kind": "spot", "center": [0.5, 0.5], "radius": 0.02 } });
    let src = d.source().with_settings(one(vec![manual]));
    let reads = r.removal_window_reads(d.id);
    let set = settled(&r, &src);
    assert!(ready(&set, 2, 1), "a manual source was not made");
    // No search window is read. The grain's bound (`docs/37` section 4.3) reads once, the box of the pixels the grain is
    // measured on round the hole (the photo's noise table was made for the first removal and is kept).
    assert_eq!(
        r.removal_window_reads(d.id),
        reads + 1,
        "a manual source searched the picture"
    );
    let analysis = set.analysis(2, 1).expect("an analysis");
    let ring = &analysis.pieces[0].analysis.rim_band;
    let span = |c: usize| {
        let values = ring.iter().map(|p| p[c]);
        values.clone().max().expect("a ring") - values.min().expect("a ring") + 1
    };
    let (w, h) = (span(0), span(1));
    // The spot's radius is 16 px on this photo of 800 by 540: the box is the hole and its band, a hundredth of the photo.
    assert!(w < 80 && h < 80, "{w} x {h}");
    eprintln!("the ring's box: {w} x {h} px");
}

/// A removal that is off, or selects nothing, or sits in a bypassed node, asks for no analysis (the bypass keeps the holes).
#[test]
fn removals_that_do_nothing_ask_for_nothing() {
    let d = photo();
    let r = renderer([0, 100]);
    r.navigate(d.id);
    let off = json!({ "id": 1, "enabled": false, "method": "heal",
        "select": { "kind": "spot", "center": [0.5, 0.5], "radius": 0.02 } });
    let src = d.source().with_settings(one(vec![off]));
    assert!(r.removals_viewer(&src).expect("views").views.is_empty());
    assert!(!r.removal_worker_alive(d.id));
    assert_eq!(r.removal_workers(d.id), 0);
}

/// An edit of the selection of a removal that has a fix: while the new one is made, the old fix is used where the old and the new
/// holes overlap (a viewer never waits and never shows the old hole's fix over the new one's surroundings).
#[test]
fn a_selection_edit_uses_the_old_fix_where_the_holes_overlap_meanwhile() {
    let d = photo();
    let r = renderer([0, 100]);
    r.navigate(d.id);
    let src = d.source().with_settings(one(vec![spot(1, 0.5, 0.5)]));
    let set = settled(&r, &src);
    let old = analysis_of(&set, 2, 1);
    let moved = d.source().with_settings(one(vec![spot(1, 0.5, 0.505)]));
    let meanwhile = r.removals_viewer(&moved).expect("views");
    let v = &meanwhile.views[0];
    assert!(v.stale, "the old fix was not marked as old");
    assert!(
        matches!(v.status, RemovalStatus::Waiting | RemovalStatus::Running),
        "the status was not that of a fix being found"
    );
    let kept = v.analysis.as_ref().expect("the old fix is used");
    assert!(
        kept.hole_px > 0 && kept.hole_px <= old.hole_px,
        "the old fix was not cut to the overlap"
    );
    wait_until("the worker", 60, || !r.removal_worker_alive(d.id));
    let now = r.removals_viewer(&moved).expect("views");
    assert!(ready(&now, 2, 1) && !now.views[0].stale);
}

// ---- the app's wire (OR-06b) ---------------------------------------------------------------------------------------

/// The listener hears each analysis as it is made, with the slot already holding it, so the app can read the states then.
#[test]
fn the_listener_hears_each_analysis_after_it_is_in_the_slot() {
    let d = photo();
    let r = Arc::new(renderer([0, 100]));
    let seen: Arc<Mutex<Vec<(RemovalPhase, usize)>>> = Arc::default();
    {
        let (sink, reader, id) = (Arc::clone(&seen), Arc::clone(&r), d.id);
        let src = d
            .source()
            .with_settings(one(vec![spot(1, 0.5, 0.5), spot(2, 0.2, 0.3)]));
        r.set_removal_listener(Arc::new(move |_, phase| {
            // What a peek shows at that moment: how many removals are Ready.
            let ready_now = reader.removals_peek(&src).map_or(0, |s| {
                s.views
                    .iter()
                    .filter(|v| v.status == RemovalStatus::Ready)
                    .count()
            });
            let _ = id;
            sink.lock().unwrap().push((phase, ready_now));
        }));
    }
    r.navigate(d.id);
    let src = d
        .source()
        .with_settings(one(vec![spot(1, 0.5, 0.5), spot(2, 0.2, 0.3)]));
    let _ = r.removals_viewer(&src).expect("views");
    wait_until("the worker", 60, || {
        !r.removal_worker_alive(d.id) && r.removal_analyses(d.id) == 2
    });
    let heard = seen.lock().unwrap().clone();
    assert_eq!(
        heard,
        vec![
            (RemovalPhase::Started, 0),
            (RemovalPhase::Progress { done: 1, total: 2 }, 1),
            (RemovalPhase::Progress { done: 2, total: 2 }, 2),
            (RemovalPhase::Finished { failed: None }, 2),
        ]
    );
}

/// A peek reads the slot and asks for nothing: on a fresh photo it starts no worker and every removal is Waiting; after the worker made
/// them it shows them Ready with their offsets.
#[test]
fn a_peek_starts_no_worker_and_gives_the_chosen_offset_in_long_edges() {
    let d = photo();
    let r = renderer([0, 100]);
    r.navigate(d.id);
    let src = d.source().with_settings(one(vec![spot(1, 0.5, 0.5)]));
    let peeked = r.removals_peek(&src).expect("a peek");
    assert_eq!(peeked.views.len(), 1);
    assert!(peeked.views[0].analysis.is_none() && peeked.finding());
    assert_eq!(r.removal_workers(d.id), 0, "a peek started a worker");
    assert_eq!(r.removal_progress(d.id), None);
    let set = settled(&r, &src);
    let peeked = r.removals_peek(&src).expect("a peek");
    assert!(ready(&peeked, 2, 1));
    // The field is `[0, 100]` pixels: no shift across, 100 px down, in long edges of the 640 px long edge.
    assert_eq!(peeked.frame_px, [640, 420]);
    let got = peeked.source_offset(2, 1).expect("a Heal has a source");
    assert!((got[0] - 0.0).abs() < 1e-12 && (got[1] - 100.0 / 640.0).abs() < 1e-12);
    assert_eq!(set.source_offset(2, 1), Some(got));
    assert_eq!(set.source_offset(2, 9), None);
    assert_eq!(analysis_of(&set, 2, 1).piece_methods().1, 0);
}

/// An Object removal's hole is outlined as simplified rings of photo-frame points; the analysis of a Spot is made into one that says
/// it is an Object's (the click needs SAM weights, so the outline is tested on the same masks).
#[test]
fn an_object_removals_hole_is_outlined_as_a_few_rings_of_photo_frame_points() {
    let d = photo();
    let r = renderer([0, 100]);
    r.navigate(d.id);
    let src = d
        .source()
        .with_settings(one(vec![spot_r(1, 0.5, 0.5, 0.05), spot(2, 0.2, 0.3)]));
    let set = settled(&r, &src);
    // A Spot's and a Brush's outline come from their settings.
    assert!(set.hole_rings(2, 1).is_empty());
    let mut a = (*analysis_of(&set, 2, 1)).clone();
    a.object = true;
    let rings = a.hole_rings(set.frame_px);
    assert_eq!(rings.len(), 1, "one disc, one ring");
    let ring = &rings[0];
    assert!(
        ring.len() >= 8 && ring.len() <= ym_core::pipeline::HOLE_RING_POINTS,
        "{} points",
        ring.len()
    );
    // Radius 0.05 of the long edge (640 px, so 32 px) round (0.5, 0.5) of 640 by 420: shares of the width and the height.
    let (cx, cy) = (0.5 * 640.0, 0.5 * 420.0);
    for p in ring {
        assert!((0.0..=1.0).contains(&p[0]) && (0.0..=1.0).contains(&p[1]));
        let d = ((p[0] * 640.0 - cx).powi(2) + (p[1] * 420.0 - cy).powi(2)).sqrt();
        assert!((d - 32.0).abs() < 4.0, "{d} px from the middle");
    }
    // The shoelace area is the disc's, to a few per cent, whatever the simplification.
    let area: f64 = ring
        .iter()
        .zip(ring.iter().cycle().skip(1))
        .map(|(a, b)| a[0] * 640.0 * b[1] * 420.0 - b[0] * 640.0 * a[1] * 420.0)
        .sum::<f64>()
        .abs()
        / 2.0;
    let disc = std::f64::consts::PI * 32.0 * 32.0;
    assert!(
        (area - disc).abs() / disc < 0.06,
        "area {area} against {disc}"
    );
    // Deterministic.
    assert_eq!(a.hole_rings(set.frame_px), rings);
}

/// `mask_find` on a removal is refused with a plain sentence when the id is not an Object removal of the node, before the model is asked
/// for, so it holds on a copy that has no Object model too.
#[test]
fn a_find_on_a_removal_that_is_not_an_object_removal_is_refused() {
    use ym_core::pipeline::ObjectPrompt;
    let d = photo();
    let r = renderer([0, 100]);
    let src = d.source().with_settings(graph(
        vec![corrector(3, 0.0), node(2, vec![spot(1, 0.5, 0.5)])],
        &[1, 3, 2],
    ));
    let click = ObjectPrompt::Point {
        x: 0.5,
        y: 0.5,
        positive: true,
    };
    let want = "That removal is not an Object removal. Select an Object removal and try again.";
    for (node, id) in [(2, 1), (2, 9), (3, 1), (9, 1)] {
        match r.removal_mask_find(&src, node, id, click, &CancelToken::new()) {
            Err(RenderError::Mask(m)) => assert_eq!(m, want, "node {node} removal {id}"),
            other => panic!("node {node} removal {id}: {other:?}"),
        }
    }
}

// ---- a pixel is made once (docs/37 section 15, OR-F3) --------------------------------------------------------------

/// A photo large enough for a removal's window to be a small part of it, with noise and clipped highlights.
fn large_photo() -> Developed {
    let scene = Scene::new(
        1600,
        1200,
        light("sony-ilce-7rm4", 4800.0),
        Layout::Patchwork,
        1.2,
    )
    .noise(2e-4, 2e-6)
    .seed(7);
    Developed::new(&scene, MODEL)
}

fn prepared(r: &Renderer, src: &PhotoSource) -> RemovalSet {
    r.removal_prepare(src);
    wait_until("the removals", 120, || !r.removal_worker_alive(src.id));
    r.removals_viewer(src).expect("a set")
}

/// Windows that overlap share the pixels of the raw chain, and are the bits of windows read on their own.
#[test]
fn overlapping_windows_are_the_bits_of_windows_read_alone() {
    let d = large_photo();
    let r = renderer_with(None);
    r.navigate(d.id);
    let src = d.source();
    let area = |x, y, w, h| ym_color::mask_raster::Area { x, y, w, h };
    // A window, the same one moved by a little (two strips), one inside, one across a corner, and one apart.
    let areas = [
        area(300, 200, 500, 480),
        area(337, 231, 500, 480),
        area(400, 300, 101, 77),
        area(0, 0, 420, 360),
        area(1000, 700, 600, 500),
        area(250, 180, 700, 600),
    ];
    let cancel = CancelToken::new();
    let together = r
        .removal_windows_shared(&src, &areas, &cancel)
        .expect("a pass");
    let alone = renderer_with(None);
    for (a, (picture, guide)) in areas.iter().zip(&together) {
        let (p, g) = alone.removal_window(&src, *a, &cancel).expect("a window");
        let bits = |v: &[[f64; 3]]| v.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(picture.data()), bits(p.data()), "{a:?}");
        assert_eq!(
            guide.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            g.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "{a:?}"
        );
    }
}

/// A neighbouring spot and another variant make only what no earlier window made; a memory warning lets the pixels go; an export
/// neither takes nor keeps them; and the analyses are those of a renderer that had nothing kept.
#[test]
fn a_pixel_of_the_raw_chain_is_made_once_while_the_photo_is_looked_at() {
    let d = large_photo();
    let r = renderer_with(None);
    r.navigate(d.id);
    let base = d.source();
    let src = |removals: Vec<Value>| base.with_settings(one(removals));
    let made = || r.removal_window_pixels(d.id);

    let a = spot_r(1, 0.5, 0.5, 0.008);
    let b = spot_r(2, 0.53, 0.52, 0.008);
    prepared(&r, &src(vec![a.clone()]));
    let first = made();
    // `first` is the search window and the windows of the photo's noise table. The table outlives a memory warning, so the
    // same removal analysed again makes the search window's own pixels.
    r.release_analysis_caches();
    let mut a1 = a.clone();
    a1["variant"] = json!(1);
    prepared(&r, &src(vec![a1]));
    let window = made() - first;
    assert!(window > 0 && window < first, "{window} of {first}");
    let first_of_two = made();

    // The second spot's window is the first's moved, and the first is analysed again (its neighbour's hole is in its window).
    prepared(&r, &src(vec![a.clone(), b.clone()]));
    assert_eq!(r.removal_analyses(d.id), 4);
    let added = made() - first_of_two;
    assert!(added > 0 && added < window / 2, "{added} of {window}");

    // Another variant of a removal reads nothing.
    let before = made();
    let mut c = a.clone();
    c["variant"] = json!(1);
    let set = prepared(&r, &src(vec![c.clone(), b.clone()]));
    assert_eq!(made(), before);

    // Nothing kept: the same analyses.
    let fresh = renderer_with(None);
    let cancel = CancelToken::new();
    let alone = fresh
        .removals_export(&src(vec![c.clone(), b.clone()]), &cancel)
        .expect("an export");
    for id in [1, 2] {
        let pieces = |s: &RemovalSet| {
            let a = s.analysis(2, id).expect("an analysis");
            format!("{:?}", a.pieces)
        };
        assert_eq!(pieces(&set), pieces(&alone), "removal {id}");
    }

    // A memory warning lets the pixels go: the next pass makes its window again.
    r.release_analysis_caches();
    c["variant"] = json!(2);
    let before = made();
    prepared(&r, &src(vec![c, b.clone()]));
    assert!(made() - before >= window, "{} < {window}", made() - before);

    // An export keeps nothing of its own.
    let r2 = renderer_with(None);
    r2.navigate(d.id);
    r2.removals_export(&src(vec![a.clone()]), &cancel)
        .expect("an export");
    let exported = r2.removal_window_pixels(d.id);
    prepared(&r2, &src(vec![a]));
    assert_eq!(r2.removal_window_pixels(d.id), exported + first);
}

// ---- what the person waits for (OR-F3) -----------------------------------------------------------------------------

/// The photo with an Object Removal node that holds nothing: the noise table is made ahead, and the first removal does not
/// make another. A photo without the node reads nothing.
#[test]
fn a_node_without_a_removal_makes_the_noise_table_and_a_photo_without_a_node_reads_nothing() {
    let d = photo();
    let r = renderer([0, 100]);
    r.navigate(d.id);
    let plain = d
        .source()
        .with_settings(graph(vec![corrector(2, 0.3)], &[1, 2]));
    prepared(&r, &plain);
    assert_eq!(
        (r.removal_window_reads(d.id), r.removal_noise_tables(d.id)),
        (0, 0)
    );
    prepared(&r, &d.source().with_settings(one(Vec::new())));
    assert_eq!(r.removal_noise_tables(d.id), 1);
    let ahead = r.removal_window_reads(d.id);
    assert_eq!(ahead, 36, "the table's windows");
    let set = prepared(&r, &d.source().with_settings(one(vec![spot(1, 0.5, 0.5)])));
    assert!(ready(&set, 2, 1));
    assert_eq!(r.removal_noise_tables(d.id), 1);
}

/// A removal asked for while the table is being made ahead waits for it: one table, not two.
#[test]
fn a_removal_that_comes_while_the_table_is_made_waits_for_it() {
    let d = photo();
    let r = renderer([0, 100]);
    r.navigate(d.id);
    r.removal_prepare(&d.source().with_settings(one(Vec::new())));
    wait_until("the table's first window", 60, || {
        r.removal_window_reads(d.id) > 0
    });
    let set = prepared(&r, &d.source().with_settings(one(vec![spot(1, 0.5, 0.5)])));
    assert!(ready(&set, 2, 1));
    assert_eq!(r.removal_noise_tables(d.id), 1);
}

/// Leaving the photo stops the table that is being made ahead; coming back, it is made.
#[test]
fn leaving_the_photo_stops_the_table_and_the_next_visit_makes_it() {
    let d = large_photo();
    let r = renderer([0, 100]);
    r.navigate(d.id);
    let src = d.source().with_settings(one(Vec::new()));
    r.removal_prepare(&src);
    wait_until("the table's first window", 60, || {
        r.removal_window_reads(d.id) > 0
    });
    r.navigate(ym_core::session::PhotoId(d.id.0 + 1000));
    wait_until("the worker's end", 120, || !r.removal_worker_alive(src.id));
    assert_eq!(r.removal_noise_tables(d.id), 0, "it went on to the end");
    r.navigate(d.id);
    prepared(&r, &src);
    assert_eq!(r.removal_noise_tables(d.id), 1);
}

/// A new removal that makes an older one be analysed again is analysed first; the analyses are the bits of an export's, which
/// takes them in the order of the ids.
#[test]
fn the_new_removal_is_analysed_first_and_the_order_changes_no_bits() {
    let d = large_photo();
    let r = renderer_with(None);
    r.navigate(d.id);
    let base = d.source();
    let a = spot_r(1, 0.5, 0.5, 0.008);
    let b = spot_r(2, 0.53, 0.52, 0.008);
    prepared(&r, &base.with_settings(one(vec![a.clone()])));
    let both = base.with_settings(one(vec![a, b]));
    let first = Arc::new(Mutex::new(None));
    let (heard, asker, asked) = (Arc::clone(&first), r.clone(), both.clone());
    r.set_removal_listener(Arc::new(move |_, phase| {
        if phase == (RemovalPhase::Progress { done: 1, total: 2 }) {
            let set = asker.removals_viewer(&asked).expect("views");
            *heard.lock().expect("lock") = Some((ready(&set, 2, 1), ready(&set, 2, 2)));
        }
    }));
    let set = prepared(&r, &both);
    assert_eq!(*first.lock().expect("lock"), Some((false, true)));
    assert_eq!(r.removal_analyses(d.id), 3);
    let alone = renderer_with(None)
        .removals_export(&both, &CancelToken::new())
        .expect("an export");
    for id in [1, 2] {
        let pieces =
            |s: &RemovalSet| format!("{:?}", s.analysis(2, id).expect("an analysis").pieces);
        assert_eq!(pieces(&set), pieces(&alone), "removal {id}");
    }
}

/// Left and opened again while its run is still stopping: the removals are asked for again, not taken as under way. The stopped run
/// made nothing more, and before this was checked nothing asked until the next change.
#[test]
fn a_photo_opened_again_while_its_run_stops_is_asked_for_again() {
    let d = photo();
    let r = renderer([0, 100]);
    r.navigate(d.id);
    let src = d
        .source()
        .with_settings(one(vec![spot(1, 0.5, 0.5), spot(2, 0.2, 0.3)]));
    let (again, asked) = (r.clone(), src.clone());
    let once = std::sync::atomic::AtomicBool::new(false);
    r.set_removal_listener(Arc::new(move |id, phase| {
        if phase == (RemovalPhase::Progress { done: 1, total: 2 })
            && !once.swap(true, std::sync::atomic::Ordering::SeqCst)
        {
            again.navigate(ym_core::session::PhotoId(id.0 + 1000));
            again.navigate(id);
            again.removal_prepare(&asked);
        }
    }));
    r.removal_prepare(&src);
    wait_until("both removals", 60, || {
        !r.removal_worker_alive(d.id) && r.removal_analyses(d.id) == 2
    });
    let set = r.removals_peek(&src).expect("views");
    assert!(ready(&set, 2, 1) && ready(&set, 2, 2));
}

/// An edit taken back before the worker began it: the wish for the edit is replaced, not analysed over the analysis that is
/// already there (which would show the photo without its fix until that was made again).
#[test]
fn an_edit_taken_back_leaves_no_wish_for_it() {
    let d = photo();
    let r = renderer([0, 100]);
    r.navigate(d.id);
    let kept = d.source().with_settings(one(vec![spot(1, 0.5, 0.5)]));
    prepared(&r, &kept);
    r.removal_prepare(&d.source().with_settings(one(vec![spot(1, 0.2, 0.3)])));
    r.removal_prepare(&kept);
    wait_until("the worker's end", 60, || !r.removal_worker_alive(d.id));
    assert_eq!(r.removal_analyses(d.id), 1);
    assert!(ready(&r.removals_peek(&kept).expect("views"), 2, 1));
}
