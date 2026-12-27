//! A Heal that finds no source at once goes down a ladder (`docs/37` section 3.4) before it is refused.
//!
//! The photo is a noisy flat ramp with a thin dark hair on it, marked as three touching removals: the middle one's band lies
//! inside its neighbours' margins, so it had nothing to compare and the export stopped (OR-F4).
mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use serde_json::{Value, json};
use ym_color::display::OutputTarget;
use ym_core::pipeline::{
    CantBeMade, FullRequest, FullTarget, NeutralOnly, PhotoSource, RemovalStatus, RenderOptions,
    Renderer,
};
use ym_core::settings::DevelopSettings;
use ym_gpu::queue::CancelToken;

const W: u32 = 1200;
const H: u32 = 800;

fn hair_photo() -> Developed {
    let scene = Scene::new(W, H, light("sony-ilce-7rm4", 4800.0), Layout::Ramp, 0.5);
    let mut mosaic = scene.mosaic();
    for y in 397..=402 {
        for x in 586..=614 {
            let i = (y * W + x) as usize;
            mosaic[i] = (scene.black + 0.3 * (f64::from(mosaic[i]) - scene.black)) as u16;
        }
    }
    let dir = tempfile::tempdir().expect("temp dir");
    scene
        .builder("ILCE-7RM4")
        .write_to(&dir.path().join("DSC00001.ARW"), &mosaic)
        .expect("write the raw");
    Developed::open(dir)
}

/// A brush removal along the hair from column `x0` to `x1`.
fn part(id: u32, x0: f64, x1: f64) -> Value {
    let at = |x: f64| [x / f64::from(W), 400.0 / f64::from(H)];
    json!({ "id": id, "method": "heal", "select": { "kind": "brush", "grow": 0, "refine": 0,
        "strokes": [{ "size": 7.0 / f64::from(W), "hardness": 1.0, "erase": false, "points": [at(x0), at(x1)] }] } })
}

/// The removals of one node on the hair photo, found, with what failed.
fn found(
    removals: Vec<Value>,
    threads: usize,
    full_tile_px: usize,
) -> (Developed, Renderer, DevelopSettings) {
    let d = hair_photo();
    let r = Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            data_root: Some(data_root()),
            gpu: None,
            threads,
            full_tile_px,
            ..RenderOptions::default()
        },
    )
    .expect("render thread");
    let link = |a: Value, b: Value| json!({ "from": { "node": a, "port": "picture" }, "to": { "node": b, "port": "picture" } });
    let doc = json!({ "nodes": { "items": [{ "id": 1 }, { "id": 2, "kind": "removal", "pos": [2, 0.0], "removals": removals }],
        "links": [link(json!("input"), json!(1)), link(json!(1), json!(2)), link(json!(2), json!("output"))] } });
    let settings = serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a valid graph")
        .0;
    r.navigate(d.id);
    let src = d.source().with_settings(settings.clone());
    let _ = r.removals_viewer(&src).expect("views");
    let end = Instant::now() + Duration::from_secs(120);
    while r.removal_worker_alive(d.id) {
        assert!(Instant::now() < end, "timed out");
        std::thread::sleep(Duration::from_millis(5));
    }
    (d, r, settings)
}

fn parts() -> Vec<Value> {
    vec![
        part(1, 589.0, 597.0),
        part(2, 598.0, 602.0),
        part(3, 603.0, 611.0),
    ]
}

fn display(r: &Renderer, src: &PhotoSource) -> Vec<f32> {
    r.render_full(
        src,
        &FullRequest {
            target: FullTarget::DisplayLinear(OutputTarget::Srgb),
        },
        &CancelToken::new(),
    )
    .expect("render")
    .rgb
}

/// The whole picture as displayed, after the removals of `list`; fails on a removal that cannot be made.
fn healed(list: Vec<Value>, threads: usize, full_tile_px: usize) -> Vec<f32> {
    let (d, r, settings) = found(list, threads, full_tile_px);
    let src = d.source().with_settings(settings);
    let set = r.removals_viewer(&src).expect("views");
    if let Some((node, id, why)) = set.first_failure() {
        panic!("removal {id} of node {node}: {why:?}");
    }
    display(&r, &src)
}

#[test]
fn one_hair_marked_as_three_touching_removals_heals() {
    let full = RenderOptions::default().full_tile_px;
    let reference = healed(parts(), 1, full);
    let reversed: Vec<Value> = parts().into_iter().rev().collect();
    assert!(
        healed(reversed, 4, 160) == reference,
        "4 threads, tiles of 160 px, the list reversed"
    );
}

#[test]
fn a_heal_with_nothing_to_copy_from_at_any_rung_says_so() {
    // Another removal is lines across the whole photo, closer together than the spot is high: no offset of the spot clears
    // them, at any level, with the margins or without, within any radius.
    let lines: Vec<Value> = (0..27)
        .map(|i| {
            let y = (10.0 + 30.0 * f64::from(i)) / f64::from(H);
            json!({ "size": 4.0 / f64::from(W), "hardness": 1.0, "erase": false, "points": [[0.0, y], [1.0, y]] })
        })
        .collect();
    let list = vec![
        json!({ "id": 1, "method": "heal", "select": { "kind": "brush", "grow": 0, "refine": 0, "strokes": lines } }),
        json!({ "id": 2, "method": "heal", "select": { "kind": "spot",
            "center": [0.5, 0.5], "radius": 25.0 / f64::from(W) } }),
    ];
    let (d, r, settings) = found(list, 2, RenderOptions::default().full_tile_px);
    let set = r
        .removals_viewer(&d.source().with_settings(settings))
        .expect("views");
    let spot = set.views.iter().find(|v| v.id == 2).expect("the spot");
    assert_eq!(
        spot.status,
        RemovalStatus::Failed(CantBeMade::NothingToCopy)
    );
}
