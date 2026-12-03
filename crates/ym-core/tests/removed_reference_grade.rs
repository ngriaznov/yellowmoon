//! A Reference Grade node of the 0.2.5 test versions in an old document (`docs/35-agent-reference-grade.md` section 12, AG-03).
//!
//! The numeric node is gone. A settings document that holds one (an album, a preset, a `--settings` file, pasted settings) reads
//! without it: its picture input is bridged to whatever its picture output fed, its key links are dropped, and the document says it
//! had one. The albums and the presets are tested where they open (`tests/album.rs`, `tests/presets.rs`); this file tests the
//! reader and the render.
mod common;

use std::sync::Arc;

use common::*;
use serde_json::{Value, json};
use ym_core::pipeline::{FullRequest, FullTarget, NeutralOnly, RenderOptions, Renderer};
use ym_core::settings::{
    DevelopSettings, GraphError, NodeGraph, NodeId, NodeKind, NodeLink, NodeRef, Port,
    REMOVED_REFERENCE_GRADE_NOTICE, SettingsError, has_removed_reference_grade,
};
use ym_gpu::queue::CancelToken;
use ym_looks::library::LookId;

fn link(from: Value, fp: &str, to: Value, tp: &str) -> Value {
    json!({ "from": { "node": from, "port": fp }, "to": { "node": to, "port": tp } })
}

/// What a beta wrote for a Reference Grade node: every field, as a fitted node has them.
fn beta_node(id: u32, x: f64) -> Value {
    json!({
        "id": id, "kind": "reference_grade", "name": "Match", "pos": [x, 0], "strength": 80, "skin_protection": false,
        "grade": { "saturation": { "kind": "manual", "value": -12 },
                   "curve": { "luma": [[0, 0], [0.2784, 0.27], [1, 1]] } },
        "hue_curves": { "hue_vs_hue": [ { "hue_deg": 0, "value": -4 }, { "hue_deg": 120, "value": 6 } ],
                        "hue_vs_sat": [ { "hue_deg": 240, "value": 1.2 } ] },
        "elements": { "sky": { "exposure_ev": -0.3, "hue_deg": 8, "chroma": 1.1 }, "subject": { "exposure_ev": 0.2 } },
        "masks": { "invert": false, "items": [ { "kind": "radial", "mode": "add" } ] }
    })
}

fn read(doc: Value) -> DevelopSettings {
    DevelopSettings::from_value(doc, &LookId::neutral())
        .expect("a document that reads")
        .0
}

fn picture(from: u32, to: u32) -> Value {
    link(json!(from), "picture", json!(to), "picture")
}

fn to_output(from: u32) -> Value {
    link(json!(from), "picture", json!("output"), "picture")
}

/// A document with the nodes and links given, over `Input -> 1`.
fn doc(items: Vec<Value>, links: Vec<Value>) -> Value {
    let mut all = vec![link(json!("input"), "picture", json!(1), "picture")];
    all.extend(links);
    json!({ "nodes": { "items": items, "links": all } })
}

#[test]
fn the_node_is_read_away_and_the_photo_is_the_one_without_it() {
    let corrector = json!({ "id": 2, "kind": "corrector", "name": "Sky", "pos": [1, 0],
        "grade": { "contrast": { "kind": "manual", "value": 12 } } });
    let after = json!({ "id": 4, "kind": "corrector", "name": "After", "pos": [3, 0] });
    let with = doc(
        vec![corrector.clone(), beta_node(3, 2.0), after.clone()],
        vec![picture(1, 2), picture(2, 3), picture(3, 4), to_output(4)],
    );
    let without = doc(
        vec![corrector, after],
        vec![picture(1, 2), picture(2, 4), to_output(4)],
    );
    assert!(has_removed_reference_grade(&with));
    assert!(!has_removed_reference_grade(&without));
    assert_eq!(read(with), read(without));
}

#[test]
fn the_node_in_front_of_the_output_and_two_in_a_row_are_bridged() {
    // After Main, the last before the Output.
    let with = doc(vec![beta_node(2, 1.0)], vec![picture(1, 2), to_output(2)]);
    let without = doc(vec![], vec![to_output(1)]);
    assert_eq!(read(with), read(without));
    // Two in series.
    let with = doc(
        vec![beta_node(2, 1.0), beta_node(3, 2.0)],
        vec![picture(1, 2), picture(2, 3), to_output(3)],
    );
    let without = doc(vec![], vec![to_output(1)]);
    let s = read(with);
    assert_eq!(s, read(without));
    assert_eq!(s.nodes.numbered().len(), 1, "only Main is left");
}

#[test]
fn what_the_node_fed_is_fed_by_what_fed_the_node_and_its_key_links_are_dropped() {
    // Main feeds the node, the node feeds a Film node and a corrector; a key link goes into it and one comes out of it.
    let film = json!({ "id": 4, "kind": "film", "pos": [3, 0] });
    let corrector = json!({ "id": 5, "kind": "corrector", "pos": [3, 1] });
    let mix = json!({ "id": 6, "kind": "parallel", "pos": [4, 0] });
    let with = doc(
        vec![
            beta_node(2, 1.0),
            json!({ "id": 3, "kind": "corrector", "pos": [1, 1] }),
            film.clone(),
            corrector.clone(),
            mix.clone(),
        ],
        vec![
            picture(1, 2),
            picture(1, 3),
            link(json!(3), "key", json!(2), "key"),
            link(json!(2), "key", json!(5), "key"),
            picture(2, 4),
            picture(2, 5),
            link(json!(4), "picture", json!(6), "picture.1"),
            link(json!(5), "picture", json!(6), "picture.2"),
            to_output(6),
        ],
    );
    let without = doc(
        vec![
            json!({ "id": 3, "kind": "corrector", "pos": [1, 1] }),
            film,
            corrector,
            mix,
        ],
        vec![
            picture(1, 3),
            picture(1, 4),
            picture(1, 5),
            link(json!(4), "picture", json!(6), "picture.1"),
            link(json!(5), "picture", json!(6), "picture.2"),
            to_output(6),
        ],
    );
    let s = read(with);
    assert_eq!(s, read(without));
    let id = NodeId::Corrector(2);
    assert!(
        s.nodes
            .links
            .iter()
            .all(|l| l.from.node != id && l.to.node != id)
    );
    assert!(s.nodes.links.contains(&NodeLink {
        from: NodeRef::picture(NodeId::MAIN),
        to: NodeRef::picture(NodeId::Corrector(4)),
    }));
    assert!(
        !s.nodes
            .links
            .iter()
            .any(|l| l.from.port == Port::Key || l.to.port == Port::Key)
    );
}

#[test]
fn a_document_that_never_had_the_node_says_nothing_and_a_really_unknown_kind_is_still_refused() {
    let plain = doc(vec![], vec![to_output(1)]);
    assert!(!has_removed_reference_grade(&plain));
    assert!(!has_removed_reference_grade(&json!({})));
    assert!(!has_removed_reference_grade(
        &json!({ "nodes": { "items": 3 } })
    ));
    let later = doc(
        vec![json!({ "id": 2, "kind": "a_kind_from_a_later_build", "pos": [1, 0] })],
        vec![picture(1, 2), to_output(2)],
    );
    let e = DevelopSettings::from_value(later, &LookId::neutral()).expect_err("refused");
    assert!(
        matches!(e, SettingsError::Graph(GraphError::UnknownKind(ref k)) if k == "a_kind_from_a_later_build"),
        "{e:?}"
    );
    // The kind name is not one of the build's any more.
    assert!(NodeKind::parse("reference_grade").is_err());
    assert!(NodeKind::ALL.iter().all(|k| k.name() != "reference_grade"));
    // A node written the way a patch adds nodes is refused too: only a document reads the old kind.
    let patch: Result<ym_core::settings::SettingsPatch, _> = serde_json::from_value(
        json!({ "nodes": { "2": { "kind": "reference_grade", "pos": [1, 0] } } }),
    );
    assert!(
        patch.is_err_and(|e| e.to_string().contains("reference_grade")),
        "a patch with the removed kind is refused with the kind's name"
    );
    assert!(NodeGraph::read(plain["nodes"].clone(), &LookId::neutral()).is_ok());
    assert!(!REMOVED_REFERENCE_GRADE_NOTICE.is_empty());
}

const MODEL: &str = "ILCE-7RM4";
const PROFILE: &str = "sony-ilce-7rm4";

fn renderer() -> Renderer {
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            data_root: Some(data_root()),
            threads: 2,
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

fn bits(r: &Renderer, src: &ym_core::pipeline::PhotoSource) -> Vec<u32> {
    r.render_full(
        src,
        &FullRequest {
            target: FullTarget::DisplayLinear(ym_color::display::OutputTarget::Srgb),
        },
        &CancelToken::new(),
    )
    .expect("a render")
    .rgb
    .iter()
    .map(|v| v.to_bits())
    .collect()
}

/// The photo of a document that holds the node renders as the photo of the same document without it, bit for bit.
#[test]
fn the_photo_renders_as_if_the_node_were_bypassed() {
    let scene = Scene::new(320, 210, light(PROFILE, 4800.0), Layout::Patchwork, 0.5)
        .noise(2e-4, 2e-6)
        .seed(5);
    let d = Developed::new(&scene, MODEL);
    let src = d.source();
    let corrector = json!({ "id": 2, "kind": "corrector", "pos": [1, 0],
        "grade": { "contrast": { "kind": "manual", "value": 25 } } });
    let with = doc(
        vec![corrector.clone(), beta_node(3, 2.0)],
        vec![picture(1, 2), picture(2, 3), to_output(3)],
    );
    let without = doc(vec![corrector], vec![picture(1, 2), to_output(2)]);
    let (with, without) = (read(with), read(without));
    assert_eq!(with, without);
    let r = renderer();
    let a = bits(&r, &src.with_settings(with));
    let b = bits(&r, &src.with_settings(without));
    assert_eq!(a, b);
    // The grade is in the picture: the photo is not the one a bare graph renders.
    let bare = bits(
        &r,
        &src.with_settings(read(doc(vec![], vec![to_output(1)]))),
    );
    assert_ne!(a, bare);
}
