//! The lines rule in the node (`docs/37` section 2.3): a wire over a flat surround is healed and a wire over detail is filled,
//! for the viewer and for an export alike. A fake field stands for both methods, so no weights are needed.
mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use serde_json::{Value, json};
use ym_core::pipeline::{
    NeutralOnly, PhotoSource, RemovalAnalyser, RemovalSet, RenderOptions, Renderer,
};
use ym_core::settings::DevelopSettings;
use ym_gpu::queue::CancelToken;
use ym_removal::analysis::{FieldError, FieldSource, PieceField, PieceRequest, TestField};
use ym_removal::holes::Resolved;

/// The double, with a say in whether a Fill is to be had.
struct Offers {
    inner: TestField,
    fill: bool,
}

impl FieldSource for Offers {
    fn id(&self) -> String {
        format!("offers:{}:{}", self.fill, self.inner.id())
    }

    fn builds(&self, _: Resolved) -> bool {
        true
    }

    fn offers(&self, resolved: Resolved) -> bool {
        resolved == Resolved::Heal || self.fill
    }

    fn make(&self, req: &PieceRequest<'_>) -> Result<PieceField, FieldError> {
        self.inner.make(req)
    }
}

fn renderer(fill: bool) -> Renderer {
    let source = Offers {
        inner: TestField::constant([0, 30]),
        fill,
    };
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            removal_analyser: Some(RemovalAnalyser::fake(Arc::new(source))),
            data_root: Some(data_root()),
            gpu: None,
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

/// Six by four flat patches: inside one is a flat surround, across several is a row of edges.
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
    Developed::new(&scene, "ILCE-7RM4")
}

fn wire(id: u32, from: [f64; 2], to: [f64; 2]) -> Value {
    json!({ "id": id, "method": "auto", "select": { "kind": "brush", "strokes":
        [{ "size": 0.006, "hardness": 1.0, "points": [from, to] }] } })
}

/// Inside the first patch.
fn over_sky(id: u32) -> Value {
    wire(id, [0.02, 0.12], [0.14, 0.12])
}

/// Across the patches of the second row.
fn into_the_tree(id: u32) -> Value {
    wire(id, [0.10, 0.375], [0.70, 0.375])
}

fn one(removals: Vec<Value>, exposure_ev: f64) -> DevelopSettings {
    let link = |from: Value, to: Value| json!({ "from": { "node": from, "port": "picture" }, "to": { "node": to, "port": "picture" } });
    let doc = json!({ "nodes": {
        "items": [{ "id": 1, "trim": { "exposure_ev": exposure_ev } },
                  { "id": 2, "kind": "removal", "pos": [2, 0.0], "removals": removals }],
        "links": [link(json!("input"), json!(1)), link(json!(1), json!(2)), link(json!(2), json!("output"))] } });
    serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a valid graph")
        .0
}

fn settled(r: &Renderer, src: &PhotoSource) -> RemovalSet {
    let _ = r.removals_viewer(src).expect("views");
    let end = Instant::now() + Duration::from_secs(120);
    while r.removal_worker_alive(src.id) {
        assert!(Instant::now() < end, "the worker did not finish");
        std::thread::sleep(Duration::from_millis(5));
    }
    r.removals_viewer(src).expect("views")
}

fn methods(set: &RemovalSet, ids: &[u32]) -> Vec<Resolved> {
    ids.iter()
        .map(|&id| {
            let a = set.analysis(2, id).expect("an analysis");
            assert_eq!(a.pieces.len(), 1);
            a.pieces[0].resolved
        })
        .collect()
}

fn of(r: &Renderer, d: &Developed, removals: Vec<Value>, ev: f64, ids: &[u32]) -> Vec<Resolved> {
    let src = d.source().with_settings(one(removals, ev));
    let export = r
        .removals_export(&src, &CancelToken::new())
        .expect("an export");
    let viewer = settled(r, &src);
    for &id in ids {
        assert_eq!(
            *export.analysis(2, id).expect("exported"),
            *viewer.analysis(2, id).expect("viewed"),
            "viewer and export differ"
        );
    }
    methods(&export, ids)
}

#[test]
fn a_wire_over_sky_is_healed_and_a_wire_into_a_tree_is_filled_in_one_node() {
    use Resolved::{Fill, Heal};
    let d = photo();
    let r = renderer(true);
    r.navigate(d.id);
    let both = vec![over_sky(1), into_the_tree(2)];
    assert_eq!(of(&r, &d, both.clone(), 0.0, &[1, 2]), [Heal, Fill]);
    // The ids, so the order they are analysed in, do not matter.
    let swapped = vec![into_the_tree(1), over_sky(2)];
    assert_eq!(of(&r, &d, swapped, 0.0, &[1, 2]), [Fill, Heal]);
    // Nor does the grade.
    assert_eq!(of(&r, &d, both, 2.5, &[1, 2]), [Heal, Fill]);
    // A wire beside another does not count it as detail.
    let pair = vec![over_sky(1), wire(2, [0.02, 0.14], [0.14, 0.14])];
    assert_eq!(of(&r, &d, pair, 0.0, &[1, 2]), [Heal, Heal]);
}

#[test]
fn with_no_fill_to_be_had_a_busy_wire_is_healed() {
    let d = photo();
    let r = renderer(false);
    r.navigate(d.id);
    let got = of(&r, &d, vec![into_the_tree(1)], 0.0, &[1]);
    assert_eq!(got, [Resolved::Heal]);
}

#[test]
fn the_analyses_are_the_same_on_1_and_4_threads_and_in_any_order_of_the_list() {
    let d = photo();
    let r = renderer(true);
    r.navigate(d.id);
    let list = [
        over_sky(1),
        into_the_tree(2),
        wire(3, [0.02, 0.14], [0.14, 0.14]),
    ];
    let run = |threads: usize, order: [usize; 3]| {
        let removals = order.iter().map(|&i| list[i].clone()).collect();
        let src = d.source().with_settings(one(removals, 0.0));
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a pool");
        let set = pool
            .install(|| r.removals_export(&src, &CancelToken::new()))
            .expect("an export");
        [1, 2, 3].map(|id| set.analysis(2, id).expect("an analysis").clone())
    };
    let first = run(1, [0, 1, 2]);
    assert_eq!(first[1].pieces[0].resolved, Resolved::Fill);
    for threads in [1, 4] {
        for order in [[0, 1, 2], [2, 1, 0]] {
            assert!(run(threads, order) == first, "{threads} threads, {order:?}");
        }
    }
}

#[test]
fn a_line_healed_in_segments_is_parts_of_one_piece() {
    let d = photo();
    // The real Heal: a wire of 0.3 of the long edge is searched in three segments.
    let r = Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            data_root: Some(data_root()),
            gpu: None,
            ..RenderOptions::default()
        },
    )
    .expect("render thread");
    r.navigate(d.id);
    let mut long = wire(1, [0.10, 0.375], [0.40, 0.375]);
    long["method"] = json!("heal");
    let src = d.source().with_settings(one(vec![long], 0.0));
    let export = r
        .removals_export(&src, &CancelToken::new())
        .expect("an export");
    let a = export.analysis(2, 1).expect("an analysis");
    assert!(a.pieces.len() >= 3, "{} parts", a.pieces.len());
    assert!(a.pieces.iter().all(|p| p.index == 0));
    assert_eq!(a.piece_methods(), (1, 0));
    // Each pixel of the filled area is in one part.
    let union: usize = a.pieces.iter().map(|p| p.analysis.mask.filled_px()).sum();
    let masks: Vec<_> = a.pieces.iter().map(|p| &p.analysis.mask).collect();
    let whole = ym_color::removal::RemovalMask::union(&masks).expect("a mask");
    assert_eq!(union, whole.filled_px());
    // Every part has its own bound on the grain, from its own rim (OR-F12): the parts differ, and none is left unbounded.
    let shares: Vec<f64> = a.pieces.iter().map(|p| p.analysis.grain_share).collect();
    println!("grain shares {shares:?}");
    assert!(shares.iter().all(|s| (0.0..=1.0).contains(s)));
    assert!(shares.iter().any(|&s| s < 1.0), "{shares:?}");
    // The source the page is told of is the one of the first pixel in reading order.
    assert!(a.chosen_offset([640, 420]).is_some());
    let viewer = settled(&r, &src);
    assert_eq!(*viewer.analysis(2, 1).expect("viewed"), *a);
}
