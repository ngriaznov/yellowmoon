//! The Object Removal node's settings (`docs/37-object-removal.md` sections 5, 6.1 to 6.3): the format and its defaults (the Object
//! Grow of 0.2), every refusal and its text, clamping and its reports, the 200 and 64 limits, the list patches and their undo,
//! Reset, Copy and Paste (Object clicks arrive empty), the XMP text and the JSON schema.
#![allow(clippy::field_reassign_with_default)]

mod common;

use std::path::{Path, PathBuf};

use common::{Layout, Scene, estimates_of_file, light};
use serde_json::{Value, json};
use ym_core::session::PhotoId;
use ym_core::settings::{
    DevelopSettings, FieldRef, GraphError, MAX_REMOVALS, NodeId, NodeKind, NodePatch, Port,
    REMOVAL_EDGE_RANGE, REMOVAL_OFFSET_RANGE, REMOVAL_RADIUS_RANGE, REMOVAL_STROKE_SIZE_RANGE,
    Removal, RemovalChange, RemovalMethod, RemovalNode, RemovalSelect, RemovalSource,
    RemovalsPatch, ResolvedSettings, SettingsError, SettingsField, SettingsPatch, SpotSelect,
    ports_in, ports_out,
};
use ym_looks::library::LookId;

fn uid(n: u32) -> NodeId {
    NodeId::Corrector(n)
}

fn link(from: Value, fp: &str, to: Value, tp: &str) -> Value {
    json!({ "from": { "node": from, "port": fp }, "to": { "node": to, "port": tp } })
}

fn line(ids: &[u32]) -> Vec<Value> {
    let mut links = Vec::new();
    let mut from = json!("input");
    for id in ids {
        links.push(link(from, "picture", json!(id), "picture"));
        from = json!(id);
    }
    links.push(link(from, "picture", json!("output"), "picture"));
    links
}

fn doc(items: Vec<Value>, links: Vec<Value>) -> Value {
    json!({ "nodes": { "items": items, "links": links } })
}

fn read(doc: Value) -> Result<(DevelopSettings, Vec<FieldRef>), SettingsError> {
    DevelopSettings::from_value(doc, &LookId::neutral())
}

fn with_node(body: Value) -> Result<(DevelopSettings, Vec<FieldRef>), SettingsError> {
    let mut node = json!({ "id": 2, "kind": "removal" });
    if let (Some(n), Some(b)) = (node.as_object_mut(), body.as_object()) {
        n.extend(b.clone());
    }
    read(doc(vec![node], line(&[1, 2])))
}

fn with_removal(body: Value) -> Result<(DevelopSettings, Vec<FieldRef>), SettingsError> {
    with_node(json!({ "removals": [body] }))
}

fn node_of(s: &DevelopSettings) -> &RemovalNode {
    s.nodes.removal(2).expect("removal node 2")
}

fn base() -> DevelopSettings {
    with_node(json!({})).expect("a default node").0
}

fn patch_of(v: Value) -> SettingsPatch {
    serde_json::from_value(v).expect("a patch")
}

fn item_of(v: &Value) -> Value {
    v["nodes"]["items"]
        .as_array()
        .and_then(|a| a.iter().find(|i| i["kind"] == json!("removal")))
        .cloned()
        .expect("a removal item")
}

/// Every number of a document as a float, so 30 and 30.0 compare equal.
fn floats(v: &Value) -> Value {
    match v {
        Value::Number(n) => json!(n.as_f64()),
        Value::Array(a) => Value::Array(a.iter().map(floats).collect()),
        Value::Object(o) => Value::Object(o.iter().map(|(k, x)| (k.clone(), floats(x))).collect()),
        other => other.clone(),
    }
}

fn reported(clamped: &[FieldRef]) -> bool {
    clamped.contains(&FieldRef {
        node: uid(2),
        field: SettingsField::Removals,
    })
}

fn spot(x: f64, y: f64) -> Value {
    json!({ "select": { "kind": "spot", "center": [x, y], "radius": 0.004 } })
}

/// The node of `docs/37` section 6.1, the example.
fn example() -> Value {
    json!({ "id": 2, "kind": "removal", "name": "Object Removal", "bypass": false, "pos": [1, 0],
      "removals": [
        { "id": 1, "select": { "kind": "spot", "center": [0.31, 0.12], "radius": 0.004, "grow": 0 },
          "method": "auto", "source": { "mode": "auto" }, "variant": 0, "edge": 30, "enabled": true },
        { "id": 2, "select": { "kind": "brush", "grow": 0, "refine": 0,
            "strokes": [ { "size": 0.012, "hardness": 0.6, "erase": false,
                           "points": [[0.10, 0.84], [0.48, 0.80], [0.91, 0.77]] } ] },
          "method": "heal", "source": { "mode": "offset", "offset": [0.0, -0.02] },
          "variant": 0, "edge": 30, "enabled": true } ] })
}

#[test]
fn a_new_node_has_the_defaults_of_the_spec() {
    let (s, clamped) = with_node(json!({})).unwrap();
    assert!(clamped.is_empty());
    let n = node_of(&s);
    assert_eq!(n.name, "Object Removal");
    assert!(!n.bypass);
    assert!(n.removals.is_empty(), "a new node has no removals");
    assert!(n.is_inert());
    // `removals` is always written, and a note only when it is not empty.
    let written = item_of(&serde_json::to_value(&s).unwrap());
    assert_eq!(written["removals"], json!([]));
    assert!(written.get("note").is_none());
    assert!(written.get("masks").is_none() && written.get("trim").is_none());
}

#[test]
fn a_removal_left_to_its_defaults_is_written_whole() {
    // The Object's Grow reads 0.2 when it is left out, the mask row's own default being 0 (`docs/37` section 6.1).
    let (s, _) = with_node(json!({ "removals": [
        { "select": { "kind": "object" } },
        { "select": { "kind": "brush" } },
        { "select": { "kind": "spot" } } ] }))
    .unwrap();
    let list = &node_of(&s).removals;
    assert_eq!(list.iter().map(|r| r.id).collect::<Vec<_>>(), [1, 2, 3]);
    match &list[0].select {
        RemovalSelect::Object(o) => {
            assert_eq!(o.grow, 0.2);
            assert_eq!(o.refine, 0.5);
            assert!(o.points.is_empty() && o.box_.is_none());
        }
        other => panic!("{other:?}"),
    }
    match &list[1].select {
        RemovalSelect::Brush(b) => assert_eq!((b.grow, b.refine, b.strokes.len()), (0.0, 0.0, 0)),
        other => panic!("{other:?}"),
    }
    match &list[2].select {
        RemovalSelect::Spot(p) => {
            assert_eq!((p.center, p.radius, p.grow), ([0.5, 0.5], 0.004, 0.0));
        }
        other => panic!("{other:?}"),
    }
    for r in list {
        assert_eq!(r.method, RemovalMethod::Auto);
        assert_eq!(r.source, RemovalSource::Auto);
        assert_eq!((r.variant, r.edge, r.enabled), (0, 30.0, true));
    }
    // A stroke starts at 0.008 of the long edge, not the mask Brush's 0.03.
    let (s, _) = with_removal(json!({ "select": { "kind": "brush", "strokes": [ {} ] } })).unwrap();
    match &node_of(&s).removals[0].select {
        RemovalSelect::Brush(b) => {
            assert_eq!(b.strokes[0].size, 0.008);
            assert_eq!(b.strokes[0].hardness, 0.5);
            assert!(!b.strokes[0].erase);
        }
        other => panic!("{other:?}"),
    }
    // Written, every default is there, and in the order of the spec's tables.
    let text = serde_json::to_string(&item_of(&serde_json::to_value(&s).unwrap())).unwrap();
    let first = &item_of(
        &serde_json::to_value(
            &with_node(json!({ "removals": [
        { "select": { "kind": "object" } } ] }))
            .unwrap()
            .0,
        )
        .unwrap(),
    )["removals"][0];
    assert_eq!(
        floats(first),
        floats(
            &json!({ "id": 1, "select": { "kind": "object", "points": [], "box": null, "grow": 0.2, "refine": 0.5 },
            "method": "auto", "source": { "mode": "auto" }, "variant": 0, "edge": 30, "enabled": true })
        )
    );
    assert!(text.contains("\"size\":0.008"), "{text}");
}

#[test]
fn the_written_order_of_a_removal_is_the_specs() {
    let s = with_node(json!({ "removals": [
        { "select": { "kind": "object", "points": [[0.1, 0.2, true]], "box": [0.1, 0.1, 0.3, 0.3] } },
        { "select": { "kind": "brush", "strokes": [ { "points": [[0.1, 0.2]] } ] },
          "source": { "mode": "offset", "offset": [0.01, 0.02] } },
        spot(0.3, 0.4) ] }))
    .unwrap()
    .0;
    let text = serde_json::to_string(&node_of(&s).removals).unwrap();
    let order = |keys: &[&str]| {
        let at: Vec<usize> = keys
            .iter()
            .map(|k| {
                text.find(&format!("\"{k}\":"))
                    .unwrap_or_else(|| panic!("{k}"))
            })
            .collect();
        assert!(at.windows(2).all(|w| w[0] < w[1]), "{keys:?} in {text}");
    };
    order(&[
        "id", "select", "kind", "points", "box", "grow", "refine", "method", "source", "variant",
        "edge", "enabled",
    ]);
    assert!(
        text.contains(r#""source":{"mode":"offset","offset":[0.01,0.02]}"#),
        "{text}"
    );
    assert!(text.contains(r#""select":{"kind":"brush","strokes":[{"size":0.008,"hardness":0.5,"erase":false,"points":[[0.1,0.2]]}],"grow":0.0,"refine":0.0}"#), "{text}");
    assert!(
        text.contains(r#""select":{"kind":"spot","center":[0.3,0.4],"radius":0.004,"grow":0.0}"#),
        "{text}"
    );
}

#[test]
fn the_example_of_the_spec_reads_and_writes_back_the_same() {
    let (s, clamped) = read(doc(vec![example()], line(&[1, 2]))).unwrap();
    assert!(clamped.is_empty(), "{clamped:?}");
    let n = node_of(&s);
    assert_eq!(n.removals.len(), 2);
    assert_eq!(n.removals[1].method, RemovalMethod::Heal);
    assert_eq!(n.removals[1].source, RemovalSource::Offset([0.0, -0.02]));
    assert_eq!(n.pos, [1.0, 0.0]);
    let written = serde_json::to_value(&s).unwrap();
    assert_eq!(floats(&item_of(&written)), floats(&example()));
    // And again: what is written is read back as it was.
    let back = read(written).unwrap().0;
    assert_eq!(back, s);
}

#[test]
fn the_ports_are_a_correctors_and_ids_are_shared() {
    assert_eq!(ports_in(NodeKind::Removal), ports_in(NodeKind::Corrector));
    assert_eq!(
        ports_out(NodeKind::Removal),
        [Port::Picture, Port::Key].as_slice()
    );
    let items = vec![
        json!({ "id": 2, "kind": "removal" }),
        json!({ "id": 3, "kind": "corrector" }),
    ];
    let mut links = line(&[1, 2, 3]);
    links.push(link(json!(2), "key", json!(3), "key"));
    assert!(read(doc(items.clone(), links)).is_ok());
    let mut links = line(&[1, 2, 3]);
    links.push(link(json!(2), "picture", json!(3), "key"));
    assert_eq!(
        read(doc(items, links)).unwrap_err().to_string(),
        GraphError::LinkPortTypes.to_string()
    );
    let e = read(doc(
        vec![
            json!({ "id": 2, "kind": "removal" }),
            json!({ "id": 2, "kind": "blur" }),
        ],
        line(&[1, 2]),
    ))
    .unwrap_err();
    assert_eq!(e.to_string(), "Two nodes have the id 2.");
    // Main cannot be one, and a new id needs its kind.
    assert!(read(doc(vec![json!({ "id": 1, "kind": "removal" })], line(&[1]))).is_err());
    let e = read(doc(vec![json!({ "id": 2, "removals": [] })], line(&[1, 2]))).unwrap_err();
    assert!(e.to_string().contains("kind"), "{e}");
}

#[test]
fn the_limit_of_64_nodes_counts_this_kind() {
    let items: Vec<Value> = (2..=64)
        .map(|i| json!({ "id": i, "kind": "removal" }))
        .collect();
    assert!(
        read(doc(items, line(&[1]))).is_ok(),
        "Main and 63 nodes are 64"
    );
    let items: Vec<Value> = (2..=65)
        .map(|i| json!({ "id": i, "kind": "removal" }))
        .collect();
    let e = read(doc(items, line(&[1]))).unwrap_err();
    assert_eq!(e.to_string(), "A photo can have up to 64 nodes.");
    let mut items: Vec<Value> = (2..=33)
        .map(|i| json!({ "id": i, "kind": "removal" }))
        .collect();
    items.extend((34..=65).map(|i| json!({ "id": i, "kind": "film" })));
    assert!(read(doc(items, line(&[1]))).is_err());
}

#[test]
fn the_limit_of_200_removals_has_its_sentence() {
    let many = |n: usize| -> Value {
        json!({ "removals": (0..n).map(|i| spot(0.001 * i as f64, 0.5)).collect::<Vec<_>>() })
    };
    assert_eq!(MAX_REMOVALS, 200);
    let (s, _) = with_node(many(200)).unwrap();
    assert_eq!(node_of(&s).removals.len(), 200);
    let e = with_node(many(201)).unwrap_err();
    assert_eq!(e.to_string(), "A node can have up to 200 removals.");
    // A patch that would make 201 is refused whole.
    let mut s = s;
    let before = s.clone();
    let e = s
        .apply_patch(
            &patch_of(json!({ "nodes": { "2": { "removals": { "add": [ spot(0.9, 0.9) ] } } } })),
            None,
        )
        .unwrap_err();
    assert_eq!(e.to_string(), "A node can have up to 200 removals.");
    assert_eq!(s, before, "a refused patch changes nothing");
}

#[test]
fn an_unknown_field_is_refused_with_its_text() {
    for field in [
        "strength", "masks", "trim", "grade", "light", "range", "name_",
    ] {
        let e = with_node(json!({ field: {} })).unwrap_err();
        if field == "name_" {
            assert!(matches!(e, SettingsError::Parse(_)), "{e}");
        } else {
            assert_eq!(
                e.to_string(),
                format!("An Object Removal node has no field called “{field}”.")
            );
        }
    }
    // Another kind has no `removals`.
    for (kind, name) in [
        ("corrector", "A corrector"),
        ("blur", "A Blur node"),
        ("relight", "A Relight node"),
        ("film", "A film node"),
    ] {
        let node = json!({ "id": 2, "kind": kind, "removals": [] });
        let e = read(doc(vec![node], line(&[1, 2]))).unwrap_err();
        assert_eq!(
            e.to_string(),
            format!("{name} has no field called “removals”.")
        );
    }
    // A removal and a selection have fields of their own.
    let e = with_removal(json!({ "select": { "kind": "spot" }, "opacity": 1 })).unwrap_err();
    assert!(
        e.to_string()
            .ends_with("A removal has no field called “opacity”."),
        "{e}"
    );
    let e = with_removal(json!({ "select": { "kind": "spot", "feather": 0.1 } })).unwrap_err();
    assert!(
        e.to_string()
            .ends_with("A spot selection has no field called “feather”."),
        "{e}"
    );
    let e = with_removal(json!({ "select": { "kind": "object", "radius": 0.1 } })).unwrap_err();
    assert!(
        e.to_string()
            .ends_with("An object selection has no field called “radius”."),
        "{e}"
    );
    let e = with_removal(
        json!({ "select": { "kind": "spot" }, "source": { "mode": "auto", "speed": 1 } }),
    )
    .unwrap_err();
    assert!(
        e.to_string()
            .ends_with("A removal's source has no field called “speed”."),
        "{e}"
    );
}

#[test]
fn an_unknown_method_and_an_unknown_selection_have_their_texts() {
    for word in ["clone", "Heal", "inpaint", ""] {
        let e = with_removal(json!({ "select": { "kind": "spot" }, "method": word })).unwrap_err();
        assert!(matches!(e, SettingsError::Parse(_)), "{e}");
        assert!(
            e.to_string()
                .ends_with(&format!("A removal has no method called “{word}”.")),
            "{e}"
        );
    }
    // A method that is not a word is a plain parse error.
    for bad in [json!(3), json!(null), json!(["heal"])] {
        let e = with_removal(json!({ "select": { "kind": "spot" }, "method": bad })).unwrap_err();
        assert!(matches!(e, SettingsError::Parse(_)), "{e}");
        assert!(e.to_string().contains("method must be a word"), "{e}");
    }
    let said = "A removal is selected with a brush, an object or a spot.";
    for sel in [
        json!({ "kind": "lasso" }),
        json!({ "kind": "radial" }),
        json!({ "kind": 3 }),
        json!({}),
        json!("spot"),
        json!(null),
    ] {
        let e = with_removal(json!({ "select": sel })).unwrap_err();
        assert!(e.to_string().ends_with(said), "{e}");
    }
    let e = with_removal(json!({ "method": "heal" })).unwrap_err();
    assert!(
        e.to_string().ends_with(said),
        "a removal with no selection: {e}"
    );
    // A source in a mode that does not exist, or at an offset without one.
    let e = with_removal(json!({ "select": { "kind": "spot" }, "source": { "mode": "clone" } }))
        .unwrap_err();
    assert!(
        e.to_string()
            .ends_with("A removal's source has no mode called “clone”."),
        "{e}"
    );
    let e = with_removal(json!({ "select": { "kind": "spot" }, "source": { "mode": "offset" } }))
        .unwrap_err();
    assert!(e.to_string().contains("needs its “offset”"), "{e}");
}

#[test]
fn a_value_of_the_wrong_shape_is_a_parse_error() {
    for body in [
        json!({ "removals": 3 }),
        json!({ "removals": {} }),
        json!({ "removals": [3] }),
        json!({ "removals": [[]] }),
        json!({ "removals": [ { "select": { "kind": "spot", "radius": "big" } } ] }),
        json!({ "removals": [ { "select": { "kind": "spot", "center": [0.5] } } ] }),
        json!({ "removals": [ { "select": { "kind": "brush", "strokes": [ [0.1, 0.5, false, []] ] } } ] }),
        json!({ "removals": [ { "select": { "kind": "object", "points": [[0.1, 0.2]] } } ] }),
        json!({ "removals": [ { "select": { "kind": "spot" }, "variant": 1.5 } ] }),
        json!({ "removals": [ { "select": { "kind": "spot" }, "variant": "two" } ] }),
        json!({ "removals": [ { "select": { "kind": "spot" }, "id": -1 } ] }),
        json!({ "removals": [ { "select": { "kind": "spot" }, "enabled": "yes" } ] }),
        json!({ "removals": [ { "select": { "kind": "spot" }, "edge": "soft" } ] }),
    ] {
        let e = with_node(body.clone()).unwrap_err();
        assert!(matches!(e, SettingsError::Parse(_)), "{body}: {e}");
    }
}

#[test]
fn ids_are_unique_and_a_missing_one_is_the_next_free() {
    let e = with_node(json!({ "removals": [
        { "id": 3, "select": { "kind": "spot" } }, { "id": 3, "select": { "kind": "spot" } } ] }))
    .unwrap_err();
    assert_eq!(e.to_string(), "Two removals have the id 3.");
    let (s, _) = with_node(json!({ "removals": [
        { "id": 7, "select": { "kind": "spot" } },
        { "select": { "kind": "spot" } },
        { "id": 2, "select": { "kind": "spot" } },
        { "id": 0, "select": { "kind": "spot" } } ] }))
    .unwrap();
    let ids: Vec<u32> = node_of(&s).removals.iter().map(|r| r.id).collect();
    assert_eq!(
        ids,
        [7, 8, 2, 9],
        "a missing id is one past the largest, in list order"
    );
}

#[test]
fn numbers_are_clamped_and_reported_by_path() {
    let (s, clamped) = with_node(json!({ "removals": [
        { "select": { "kind": "spot", "center": [1.2, -0.1], "radius": 0.5, "grow": 3 },
          "source": { "mode": "offset", "offset": [0.5, -0.9] }, "variant": 150, "edge": 140 },
        { "select": { "kind": "spot", "radius": 0.00001 }, "variant": -4, "edge": -3 },
        { "select": { "kind": "brush", "grow": -2, "refine": 4, "strokes": [
            { "size": 0.9, "hardness": 2, "points": [[1.5, -0.5]] }, { "size": 0.0001 } ] } },
        { "select": { "kind": "object", "grow": 2, "refine": -1, "points": [[2, -2, true]],
            "box": [0.9, 0.8, 0.1, 0.2] } } ] }))
    .unwrap();
    assert!(reported(&clamped), "{clamped:?}");
    let l = &node_of(&s).removals;
    match &l[0].select {
        RemovalSelect::Spot(p) => assert_eq!((p.center, p.radius, p.grow), ([1.0, 0.0], 0.1, 1.0)),
        other => panic!("{other:?}"),
    }
    assert_eq!(l[0].source, RemovalSource::Offset([0.30, -0.30]));
    assert_eq!((l[0].variant, l[0].edge), (99, 100.0));
    match &l[1].select {
        RemovalSelect::Spot(p) => assert_eq!(p.radius, 0.0005),
        other => panic!("{other:?}"),
    }
    assert_eq!((l[1].variant, l[1].edge), (0, 0.0));
    match &l[2].select {
        RemovalSelect::Brush(b) => {
            assert_eq!((b.grow, b.refine), (-1.0, 1.0));
            assert_eq!((b.strokes[0].size, b.strokes[0].hardness), (0.25, 1.0));
            assert_eq!(b.strokes[0].points, [[1.0, 0.0]]);
            assert_eq!(b.strokes[1].size, 0.001);
        }
        other => panic!("{other:?}"),
    }
    match &l[3].select {
        RemovalSelect::Object(o) => {
            assert_eq!((o.grow, o.refine), (1.0, 0.0));
            assert_eq!(o.points, [(1.0, 0.0, true)]);
            assert_eq!(
                o.box_,
                Some([0.1, 0.2, 0.9, 0.8]),
                "a box is read corner to corner"
            );
        }
        other => panic!("{other:?}"),
    }
    // The ranges of the constants are the spec's.
    assert_eq!(REMOVAL_EDGE_RANGE, (0.0, 100.0));
    assert_eq!(REMOVAL_OFFSET_RANGE, (-0.30, 0.30));
    assert_eq!(REMOVAL_RADIUS_RANGE, (0.0005, 0.1));
    assert_eq!(REMOVAL_STROKE_SIZE_RANGE, (0.001, 0.25));
    // A value that is in range is not reported.
    let (_, clamped) = read(doc(vec![example()], line(&[1, 2]))).unwrap();
    assert!(!reported(&clamped));
}

#[test]
fn a_number_that_is_not_finite_is_refused_by_its_path_and_nothing_is_applied() {
    let nan = f64::NAN;
    let mut s = base();
    s.apply_patch(
        &patch_of(json!({ "nodes": { "2": { "removals": { "add": [ spot(0.2, 0.2) ] } } } })),
        None,
    )
    .unwrap();
    let before = s.clone();
    let bad = |select: RemovalSelect, edge: f64, source: RemovalSource| NodePatch {
        removals: Some(RemovalsPatch {
            add: vec![Removal {
                edge,
                source,
                ..Removal::new(select)
            }],
            ..RemovalsPatch::default()
        }),
        ..NodePatch::default()
    };
    let cases = [
        (
            bad(
                RemovalSelect::Spot(SpotSelect {
                    radius: nan,
                    ..SpotSelect::default()
                }),
                30.0,
                RemovalSource::Auto,
            ),
            "removals[1].select.radius",
        ),
        (
            bad(
                RemovalSelect::Spot(SpotSelect::default()),
                f64::INFINITY,
                RemovalSource::Auto,
            ),
            "removals[1].edge",
        ),
        (
            bad(
                RemovalSelect::Spot(SpotSelect::default()),
                30.0,
                RemovalSource::Offset([0.0, nan]),
            ),
            "removals[1].source.offset[1]",
        ),
    ];
    for (np, path) in cases {
        let e = s
            .apply_patch(&SettingsPatch::node(uid(2), np), None)
            .unwrap_err();
        assert!(matches!(e, SettingsError::NotFinite(_)), "{e}");
        assert!(e.to_string().contains(path), "{path}: {e}");
        assert_eq!(s, before, "nothing is applied");
    }
}

#[test]
fn the_name_is_trimmed_cut_and_an_empty_one_reads_as_the_default() {
    let (s, _) = with_node(json!({ "name": "  Dust on the sky  " })).unwrap();
    assert_eq!(node_of(&s).name, "Dust on the sky");
    let (s, _) = with_node(json!({ "name": "  " })).unwrap();
    assert_eq!(node_of(&s).name, "Object Removal");
    let (s, _) = with_node(json!({ "name": "x".repeat(40) })).unwrap();
    assert_eq!(node_of(&s).name.chars().count(), 32);
}

#[test]
fn the_list_patches_add_change_remove_and_reorder_and_report_the_field() {
    let mut s = base();
    let report = s
        .apply_patch(
            &patch_of(json!({ "nodes": { "2": { "removals": { "add": [
                spot(0.1, 0.1), spot(0.2, 0.2), spot(0.3, 0.3) ] } } } })),
            None,
        )
        .unwrap();
    assert_eq!(
        report.changed,
        vec![FieldRef {
            node: uid(2),
            field: SettingsField::Removals
        }]
    );
    let ids =
        |s: &DevelopSettings| -> Vec<u32> { node_of(s).removals.iter().map(|r| r.id).collect() };
    assert_eq!(ids(&s), [1, 2, 3]);
    // Change by id: a part left out keeps what the removal has.
    s.apply_patch(
        &patch_of(json!({ "nodes": { "2": { "removals": { "change": [
            { "id": 2, "method": "heal", "edge": 55, "source": { "mode": "offset", "offset": [0.05, 0.0] } },
            { "id": 3, "enabled": false, "variant": 4 } ] } } } })),
        None,
    )
    .unwrap();
    let r2 = node_of(&s).removal(2).unwrap();
    assert_eq!(
        (r2.method, r2.edge, r2.variant),
        (RemovalMethod::Heal, 55.0, 0)
    );
    assert_eq!(r2.source, RemovalSource::Offset([0.05, 0.0]));
    assert!(matches!(&r2.select, RemovalSelect::Spot(p) if p.center == [0.2, 0.2]));
    let r3 = node_of(&s).removal(3).unwrap();
    assert!(!r3.enabled);
    assert_eq!(r3.variant, 4);
    // Reorder: the ids listed come first, the others after them in their order.
    s.apply_patch(
        &patch_of(json!({ "nodes": { "2": { "removals": { "order": [3, 1] } } } })),
        None,
    )
    .unwrap();
    assert_eq!(ids(&s), [3, 1, 2]);
    // Remove, and an add after it takes the next free id.
    s.apply_patch(
        &patch_of(json!({ "nodes": { "2": { "removals": { "remove": [1], "add": [ spot(0.9, 0.9) ] } } } })),
        None,
    )
    .unwrap();
    assert_eq!(ids(&s), [3, 2, 4]);
    // A change that clamps is reported as clamped, and one that changes nothing reports nothing.
    let report = s
        .apply_patch(
            &patch_of(json!({ "nodes": { "2": { "removals": { "change": [ { "id": 2, "edge": 500 } ] } } } })),
            None,
        )
        .unwrap();
    assert!(reported(&report.clamped));
    assert_eq!(node_of(&s).removal(2).unwrap().edge, 100.0);
    let report = s
        .apply_patch(
            &patch_of(json!({ "nodes": { "2": { "removals": { "change": [ { "id": 2, "edge": 100 } ] } } } })),
            None,
        )
        .unwrap();
    assert!(report.is_empty(), "{report:?}");
    // A patch that says nothing says nothing.
    assert!(
        patch_of(json!({ "nodes": { "2": { "removals": {} } } })).nodes[&uid(2)]
            .removals
            .as_ref()
            .is_some_and(RemovalsPatch::is_empty)
    );
    // Another part of a patch of the node: the name changes no removal and re-runs nothing.
    let report = s
        .apply_patch(
            &patch_of(json!({ "nodes": { "2": { "name": "Dust" } } })),
            None,
        )
        .unwrap();
    assert_eq!(report.changed.len(), 1);
    assert_eq!(report.first_group(), None);
    let report = s
        .apply_patch(&patch_of(json!({ "nodes": { "2": { "removals": { "change": [ { "id": 2, "edge": 20 } ] } } } })), None)
        .unwrap();
    assert!(
        report.first_group().is_some(),
        "a removal's change re-renders"
    );
}

#[test]
fn a_patch_that_names_a_removal_the_node_lacks_is_refused_whole() {
    let mut s = base();
    s.apply_patch(
        &patch_of(json!({ "nodes": { "2": { "removals": { "add": [ spot(0.1, 0.1) ] } } } })),
        None,
    )
    .unwrap();
    let before = s.clone();
    for body in [
        json!({ "change": [ { "id": 1, "edge": 5 }, { "id": 9, "edge": 5 } ] }),
        json!({ "remove": [ 9 ] }),
        json!({ "remove": [ 1, 1 ] }),
    ] {
        let e = s
            .apply_patch(
                &patch_of(json!({ "nodes": { "2": { "removals": body } } })),
                None,
            )
            .unwrap_err();
        assert!(
            e.to_string().starts_with("The patch names removal "),
            "{body}: {e}"
        );
        assert_eq!(s, before, "{body}");
    }
    let e = s
        .apply_patch(
            &patch_of(json!({ "nodes": { "2": { "removals": { "add": [
                { "id": 1, "select": { "kind": "spot" } } ] } } } })),
            None,
        )
        .unwrap_err();
    assert_eq!(e.to_string(), "Two removals have the id 1.");
    assert_eq!(s, before);
    // A patch that names a field the kind lacks is refused with the kind's sentence.
    for (field, body) in [
        ("masks", json!({ "items": [] })),
        ("trim", json!({ "exposure_ev": 1 })),
    ] {
        let e = s
            .apply_patch(
                &patch_of(json!({ "nodes": { "2": { field: body } } })),
                None,
            )
            .unwrap_err();
        assert_eq!(
            e.to_string(),
            format!("An Object Removal node has no field called “{field}”.")
        );
    }
    // Another kind has no `removals` in a patch either.
    let e = s
        .apply_patch(
            &patch_of(json!({ "nodes": { "1": { "removals": { "remove": [1] } } } })),
            None,
        )
        .unwrap_err();
    assert_eq!(e.to_string(), "A corrector has no field called “removals”.");
    // An unknown part of the list patch is a parse error.
    assert!(
        serde_json::from_value::<SettingsPatch>(
            json!({ "nodes": { "2": { "removals": { "insert": [] } } } })
        )
        .is_err()
    );
}

#[test]
fn a_node_patch_adds_the_node_removes_it_and_refuses_the_wrong_kind() {
    let mut s = DevelopSettings::default();
    let report = s
        .apply_patch(
            &patch_of(json!({ "nodes": { "2": { "kind": "removal" } },
                "links": serde_json::to_value(line(&[1, 2])).unwrap() })),
            None,
        )
        .unwrap();
    assert_eq!(report.added, vec![uid(2)]);
    assert!(report.changed.contains(&FieldRef {
        node: uid(2),
        field: SettingsField::Removals
    }));
    assert_eq!(
        node_of(&s),
        &RemovalNode {
            pos: node_of(&s).pos,
            ..RemovalNode::default()
        }
    );
    let e = s
        .apply_patch(
            &patch_of(json!({ "nodes": { "2": { "kind": "relight" } } })),
            None,
        )
        .unwrap_err();
    assert_eq!(
        e.to_string(),
        "Node 2 is an Object Removal node, not a Relight node."
    );
    let e = s
        .apply_patch(
            &patch_of(json!({ "nodes": { "1": { "kind": "removal" } } })),
            None,
        )
        .unwrap_err();
    assert_eq!(
        e.to_string(),
        "Node 1 is a corrector, not an Object Removal node."
    );
    let report = s
        .apply_patch(
            &patch_of(
                json!({ "remove": ["2"], "links": serde_json::to_value(line(&[1])).unwrap() }),
            ),
            None,
        )
        .unwrap();
    assert_eq!(report.removed, vec![uid(2)]);
    assert!(s.nodes.removal(2).is_none());
}

#[test]
fn a_stroke_or_a_spot_drag_is_one_undo_step_and_folds() {
    let mut s = base();
    s.apply_patch(
        &patch_of(json!({ "nodes": { "2": { "removals": { "add": [
            { "select": { "kind": "brush", "strokes": [ { "points": [[0.1, 0.1]] } ] } },
            spot(0.5, 0.5) ] } } } })),
        None,
    )
    .unwrap();
    let before = s.clone();
    // A stroke grows by a patch of the selection per move; the undo is the one patch between the two documents.
    for n in 2..6 {
        let pts: Vec<Value> = (0..n)
            .map(|i| json!([0.1 + 0.05 * f64::from(i), 0.1]))
            .collect();
        s.apply_patch(
            &patch_of(json!({ "nodes": { "2": { "removals": { "change": [
                { "id": 1, "select": { "kind": "brush", "strokes": [ { "points": pts } ] } } ] } } } })),
            None,
        )
        .unwrap();
    }
    match &node_of(&s).removal(1).unwrap().select {
        RemovalSelect::Brush(b) => assert_eq!(b.strokes[0].points.len(), 5),
        other => panic!("{other:?}"),
    }
    let undo = SettingsPatch::between(&s, &before);
    let mut back = s.clone();
    back.apply_patch(&undo, None).unwrap();
    assert_eq!(back, before);
    let redo = SettingsPatch::between(&before, &s);
    let mut fwd = before.clone();
    fwd.apply_patch(&redo, None).unwrap();
    assert_eq!(fwd, s);
    // A spot drag: a patch per frame.
    let mut drag = before.clone();
    for x in [0.52, 0.55, 0.6] {
        drag.apply_patch(
            &patch_of(json!({ "nodes": { "2": { "removals": { "change": [
                { "id": 2, "select": { "kind": "spot", "center": [x, 0.5], "radius": 0.004 } } ] } } } })),
            None,
        )
        .unwrap();
    }
    let undo = SettingsPatch::between(&drag, &before);
    let mut back = drag.clone();
    back.apply_patch(&undo, None).unwrap();
    assert_eq!(back, before);
    // Two patches of the node fold into one: a `set` is the whole list, so the later one wins; the changes are kept in order.
    let mut a = NodePatch {
        removals: Some(RemovalsPatch {
            change: vec![RemovalChange {
                id: 1,
                edge: Some(10.0),
                ..RemovalChange::default()
            }],
            ..RemovalsPatch::default()
        }),
        ..NodePatch::default()
    };
    let b = NodePatch {
        removals: Some(RemovalsPatch {
            change: vec![RemovalChange {
                id: 1,
                edge: Some(20.0),
                ..RemovalChange::default()
            }],
            ..RemovalsPatch::default()
        }),
        ..NodePatch::default()
    };
    let mut p = SettingsPatch::node(uid(2), std::mem::take(&mut a));
    let q = SettingsPatch::node(uid(2), b);
    let mut s1 = before.clone();
    s1.apply_patch(&p, None).unwrap();
    s1.apply_patch(&q, None).unwrap();
    p = p.and(uid(2), q.nodes[&uid(2)].clone());
    let mut s2 = before.clone();
    s2.apply_patch(&p, None).unwrap();
    assert_eq!(s1, s2);
}

#[test]
fn undo_is_the_patch_between_two_settings_and_reset_removes_every_removal() {
    let a = base();
    let mut b = a.clone();
    b.apply_patch(
        &patch_of(json!({ "nodes": { "2": { "bypass": true, "name": "Dust",
            "removals": { "add": [ spot(0.2, 0.3), spot(0.6, 0.7) ] } } } })),
        None,
    )
    .unwrap();
    let undo = SettingsPatch::between(&b, &a);
    let mut back = b.clone();
    back.apply_patch(&undo, None).unwrap();
    assert_eq!(back, a);
    let redo = SettingsPatch::between(&a, &b);
    let mut fwd = a.clone();
    fwd.apply_patch(&redo, None).unwrap();
    assert_eq!(fwd, b);
    // A node that was added or removed is carried whole, with its kind.
    let empty = DevelopSettings::default();
    let add = SettingsPatch::between(&empty, &b);
    let mut c = empty.clone();
    c.apply_patch(&add, None).unwrap();
    assert_eq!(c.nodes.removal(2), b.nodes.removal(2));
    let drop = SettingsPatch::between(&b, &empty);
    let mut d = b.clone();
    d.apply_patch(&drop, None).unwrap();
    assert!(d.nodes.removal(2).is_none());
    // Reset of the head: every removal goes; name, bypass, place and links stay.
    let reset = SettingsPatch::reset_node_in(&b, uid(2), &LookId::neutral());
    let mut r = b.clone();
    r.apply_patch(&reset, None).unwrap();
    assert!(node_of(&r).removals.is_empty());
    assert!(node_of(&r).bypass);
    assert_eq!(node_of(&r).name, "Dust");
    assert_eq!(r.nodes.links, b.nodes.links);
    // And the field's own Reset does the same.
    let one = SettingsPatch::reset_in(&b, uid(2), SettingsField::Removals, &LookId::neutral());
    let mut r = b.clone();
    r.apply_patch(&one, None).unwrap();
    assert!(node_of(&r).removals.is_empty());
    // Reset source puts one removal's source back to automatic with variant 0.
    let mut e = b.clone();
    e.apply_patch(
        &patch_of(json!({ "nodes": { "2": { "removals": { "change": [
            { "id": 1, "source": { "mode": "offset", "offset": [0.1, 0.1] }, "variant": 3 } ] } } } })),
        None,
    )
    .unwrap();
    e.apply_patch(
        &patch_of(json!({ "nodes": { "2": { "removals": { "change": [
            { "id": 1, "source": { "mode": "auto" }, "variant": 0 } ] } } } })),
        None,
    )
    .unwrap();
    assert_eq!(node_of(&e).removal(1), node_of(&b).removal(1));
}

fn resolved_of(settings: &DevelopSettings) -> ResolvedSettings {
    let dir = tempfile::tempdir().unwrap();
    let scene = Scene::new(
        256,
        192,
        light("sony-ilce-7rm4", 5200.0),
        Layout::Patchwork,
        0.5,
    );
    let (_, est, profile) = estimates_of_file(&scene.write(dir.path(), "a.ARW", "ILCE-7RM4"));
    ResolvedSettings::resolve(PhotoId(3), settings, &est, &profile, None).unwrap()
}

#[test]
fn copy_carries_the_removals_and_paste_leaves_object_clicks_empty() {
    let mut src = base();
    src.apply_patch(
        &patch_of(json!({ "nodes": { "2": { "name": "Dust", "removals": { "add": [
            spot(0.31, 0.12),
            { "select": { "kind": "brush", "strokes": [ { "size": 0.012, "points": [[0.1, 0.8], [0.9, 0.7]] } ] },
              "method": "heal", "source": { "mode": "offset", "offset": [0.0, -0.02] }, "variant": 2 },
            { "select": { "kind": "object", "points": [[0.5, 0.5, true], [0.6, 0.5, false]], "box": [0.4, 0.4, 0.7, 0.7],
                "grow": 0.3 }, "method": "fill", "edge": 60 } ] } } } })),
        None,
    )
    .unwrap();
    let resolved = resolved_of(&src);
    // The node has no Auto: the resolved settings hold it as it is.
    assert_eq!(resolved.settings.nodes.removal(2), src.nodes.removal(2));
    let copy = SettingsPatch::copied_from(&resolved);
    let node = copy.nodes.get(&uid(2)).expect("the node is in the copy");
    assert_eq!(node.kind, Some(NodeKind::Removal));
    let mut target = DevelopSettings::default();
    target
        .apply_patch(
            &patch_of(json!({ "nodes": { "7": { "kind": "removal" } },
                "links": serde_json::to_value(line(&[1, 7])).unwrap() })),
            None,
        )
        .unwrap();
    let paste = copy.pasted_onto(&target);
    assert!(paste.remove.contains(&uid(7)), "the target's own node goes");
    target.apply_patch(&paste, None).unwrap();
    let n = target.nodes.removal(2).expect("pasted");
    assert_eq!(n.name, "Dust");
    assert_eq!(n.removals.len(), 3);
    // The spot, the stroke and the manual offset are kept as they are.
    assert_eq!(n.removals[0], node_of(&src).removals[0]);
    assert_eq!(n.removals[1], node_of(&src).removals[1]);
    // The Object removal arrives empty, with everything else it had.
    match &n.removals[2].select {
        RemovalSelect::Object(o) => {
            assert!(o.points.is_empty() && o.box_.is_none());
            assert_eq!(o.grow, 0.3);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(
        (n.removals[2].method, n.removals[2].edge),
        (RemovalMethod::Fill, 60.0)
    );
    assert_eq!(target.nodes.links, src.nodes.links);
    // The node's own helpers say the same, and a preset has none.
    assert_eq!(node_of(&src).emptied_for_copy().removals[2], n.removals[2]);
    assert!(node_of(&src).emptied_for_preset().removals.is_empty());
    assert_eq!(node_of(&src).emptied_for_preset().name, "Dust");
    assert!(node_of(&src).emptied_for_preset().is_inert());
}

#[test]
fn the_xmp_text_holds_the_node_and_reads_back() {
    let mut s = base();
    s.apply_patch(
        &patch_of(json!({ "nodes": { "2": { "removals": { "add": [
            spot(0.31, 0.12),
            { "select": { "kind": "object", "points": [[0.25, 0.75, true]] }, "method": "fill" } ] } } } })),
        None,
    )
    .unwrap();
    let text = serde_json::to_string(&s).unwrap();
    assert!(text.contains("\"kind\":\"removal\""));
    assert!(text.contains("\"method\":\"fill\""));
    assert!(text.contains("\"points\":[[0.25,0.75,true]]"));
    let back: DevelopSettings = serde_json::from_str(&text).unwrap();
    assert_eq!(back, s);
    let resolved = resolved_of(&s);
    assert_eq!(resolved.settings.nodes.removal(2), s.nodes.removal(2));
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
        .to_path_buf()
}

fn schema() -> Value {
    serde_json::from_str(
        &std::fs::read_to_string(repo_root().join("crates/ym-core/schema/settings.schema.json"))
            .unwrap(),
    )
    .unwrap()
}

#[test]
fn the_schema_validates_what_the_core_writes_and_refuses_what_it_refuses() {
    let schema = schema();
    let v = jsonschema::validator_for(&schema).expect("a schema");
    let mut full = base();
    full.apply_patch(
        &patch_of(json!({ "nodes": { "2": { "removals": { "add": [
            { "select": { "kind": "object", "points": [[0.5, 0.5, true]], "box": [0.1, 0.1, 0.9, 0.9] } },
            { "select": { "kind": "object" } },
            { "select": { "kind": "brush", "strokes": [ { "points": [[0.1, 0.2], [0.3, 0.4]] } ] }, "method": "heal",
              "source": { "mode": "offset", "offset": [0.1, -0.1] } },
            spot(0.4, 0.6) ] } } } })),
        None,
    )
    .unwrap();
    for s in [
        base(),
        full,
        read(doc(vec![example()], line(&[1, 2]))).unwrap().0,
    ] {
        let written = serde_json::to_value(&s).unwrap();
        let problems: Vec<String> = v.iter_errors(&written).map(|e| e.to_string()).collect();
        assert!(problems.is_empty(), "{problems:?}");
    }
    let bad = |body: Value| {
        let mut node = json!({ "id": 2, "kind": "removal" });
        node.as_object_mut()
            .unwrap()
            .extend(body.as_object().unwrap().clone());
        json!({ "nodes": { "items": [node] } })
    };
    let removal = |r: Value| bad(json!({ "removals": [r] }));
    for body in [
        bad(json!({ "strength": 1 })),
        bad(json!({ "masks": {} })),
        bad(json!({ "trim": {} })),
        bad(json!({ "removals": 3 })),
        bad(json!({ "removals": (0..201).map(|_| spot(0.5, 0.5)).collect::<Vec<_>>() })),
        removal(json!({})),
        removal(json!({ "select": { "kind": "lasso" } })),
        removal(json!({ "select": { "kind": "spot" }, "method": "clone" })),
        removal(json!({ "select": { "kind": "spot" }, "opacity": 1 })),
        removal(json!({ "select": { "kind": "spot" }, "edge": 101 })),
        removal(json!({ "select": { "kind": "spot" }, "edge": -1 })),
        removal(json!({ "select": { "kind": "spot" }, "variant": 100 })),
        removal(json!({ "select": { "kind": "spot" }, "variant": 1.5 })),
        removal(json!({ "select": { "kind": "spot" }, "source": { "mode": "clone" } })),
        removal(json!({ "select": { "kind": "spot" }, "source": { "mode": "offset" } })),
        removal(
            json!({ "select": { "kind": "spot" }, "source": { "mode": "offset", "offset": [0.4, 0] } }),
        ),
        removal(json!({ "select": { "kind": "spot", "radius": 0.2 } })),
        removal(json!({ "select": { "kind": "spot", "radius": 0.0001 } })),
        removal(json!({ "select": { "kind": "spot", "feather": 0.1 } })),
        removal(json!({ "select": { "kind": "spot", "center": [2, 0.5] } })),
        removal(json!({ "select": { "kind": "brush", "strokes": [ { "size": 0.5 } ] } })),
        removal(json!({ "select": { "kind": "brush", "strokes": [ { "colour": 1 } ] } })),
        removal(json!({ "select": { "kind": "object", "points": [[0.5, 0.5]] } })),
        removal(json!({ "select": { "kind": "object", "grow": 2 } })),
    ] {
        assert!(!v.is_valid(&body), "the schema accepted {body}");
    }
    // Every one of these the core refuses or clamps too, none is a schema-only rule.
    assert!(with_node(json!({ "strength": 1 })).is_err());
}

#[test]
fn the_schema_defaults_and_ranges_are_the_cores_and_its_descriptions_are_product_text() {
    let s = schema();
    let defs = &s["$defs"];
    let r = RemovalNode::default();
    let n = &defs["removal_node"]["properties"];
    assert_eq!(n["kind"]["const"], json!("removal"));
    assert_eq!(n["name"]["default"], json!(r.name));
    assert_eq!(n["removals"]["maxItems"], json!(MAX_REMOVALS));
    let rm = &defs["removal"]["properties"];
    let d = Removal::new(RemovalSelect::Spot(SpotSelect::default()));
    assert_eq!(rm["edge"]["default"].as_f64(), Some(d.edge));
    assert_eq!(
        (
            rm["edge"]["minimum"].as_f64(),
            rm["edge"]["maximum"].as_f64()
        ),
        (Some(REMOVAL_EDGE_RANGE.0), Some(REMOVAL_EDGE_RANGE.1))
    );
    assert_eq!(rm["variant"]["default"], json!(d.variant));
    assert_eq!(rm["variant"]["maximum"], json!(99));
    assert_eq!(rm["enabled"]["default"], json!(true));
    let words: Vec<&str> = [
        RemovalMethod::Auto,
        RemovalMethod::Heal,
        RemovalMethod::Fill,
    ]
    .iter()
    .map(|m| m.name())
    .collect();
    assert_eq!(rm["method"]["enum"], json!(words));
    assert_eq!(rm["method"]["default"], json!("auto"));
    let kinds: Vec<&str> = defs["removal_select"]["oneOf"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|o| o["properties"]["kind"]["const"].as_str())
        .collect();
    assert_eq!(kinds, ym_core::settings::REMOVAL_SELECT_KINDS);
    let pick = |kind: &str| -> Value {
        defs["removal_select"]["oneOf"]
            .as_array()
            .unwrap()
            .iter()
            .find(|o| o["properties"]["kind"]["const"] == json!(kind))
            .unwrap()["properties"]
            .clone()
    };
    assert_eq!(pick("object")["grow"]["default"], json!(0.2));
    assert_eq!(pick("object")["refine"]["default"], json!(0.5));
    assert_eq!(pick("brush")["grow"]["default"], json!(0));
    assert_eq!(pick("spot")["radius"]["default"], json!(0.004));
    assert_eq!(
        (
            pick("spot")["radius"]["minimum"].as_f64(),
            pick("spot")["radius"]["maximum"].as_f64()
        ),
        (Some(REMOVAL_RADIUS_RANGE.0), Some(REMOVAL_RADIUS_RANGE.1))
    );
    let st = &defs["removal_stroke"]["properties"];
    assert_eq!(st["size"]["default"], json!(0.008));
    assert_eq!(
        (
            st["size"]["minimum"].as_f64(),
            st["size"]["maximum"].as_f64()
        ),
        (
            Some(REMOVAL_STROKE_SIZE_RANGE.0),
            Some(REMOVAL_STROKE_SIZE_RANGE.1)
        )
    );
    let src = &defs["removal_source"]["oneOf"][1]["properties"]["offset"];
    assert_eq!(
        src["prefixItems"][0]["minimum"],
        json!(REMOVAL_OFFSET_RANGE.0)
    );
    assert_eq!(
        src["prefixItems"][0]["maximum"],
        json!(REMOVAL_OFFSET_RANGE.1)
    );
    // A node inside a Reference Grade reads the same way.
    assert_eq!(
        defs["inner_removal_node"]["properties"]["kind"]["const"],
        json!("removal")
    );
    // Every description is present and plain: no empty text, no TODO, no names of work items, no ARRI.
    for name in [
        "removal_node",
        "removal",
        "removal_select",
        "removal_source",
        "removal_stroke",
    ] {
        let t = defs[name]["description"].as_str().unwrap_or("");
        assert!(t.len() > 30, "{name}");
    }
    let mut texts = Vec::new();
    collect_descriptions(&defs["removal_node"], &mut texts);
    collect_descriptions(&defs["removal"], &mut texts);
    collect_descriptions(&defs["removal_select"], &mut texts);
    collect_descriptions(&defs["removal_source"], &mut texts);
    collect_descriptions(&defs["removal_stroke"], &mut texts);
    for t in texts {
        for bad in [
            "TODO",
            "OR-0",
            "ARRI",
            "ALEXA",
            "research/",
            "tools/",
            "SAM",
        ] {
            assert!(!t.contains(bad), "{t:?} says {bad:?}");
        }
    }
    // Each field of a removal, and of each selection, has one.
    for (field, def) in rm.as_object().unwrap() {
        assert!(
            def["description"].as_str().is_some() || def.get("$ref").is_some(),
            "removal.{field}"
        );
    }
    for kind in ["brush", "object", "spot"] {
        for (field, def) in pick(kind).as_object().unwrap() {
            if field != "kind" {
                assert!(
                    def["description"].as_str().is_some_and(|t| t.len() > 20),
                    "{kind}.{field}"
                );
            }
        }
    }
}

fn collect_descriptions(v: &Value, out: &mut Vec<String>) {
    match v {
        Value::Object(m) => {
            if let Some(Value::String(t)) = m.get("description") {
                out.push(t.clone());
            }
            for x in m.values() {
                collect_descriptions(x, out);
            }
        }
        Value::Array(a) => a.iter().for_each(|x| collect_descriptions(x, out)),
        _ => {}
    }
}

#[test]
fn the_kind_is_in_all_and_its_names_are_the_specs() {
    assert!(NodeKind::ALL.contains(&NodeKind::Removal));
    assert_eq!(NodeKind::Removal.name(), "removal");
    assert_eq!(NodeKind::Removal.with_article(), "an Object Removal node");
    assert_eq!(NodeKind::Removal.sentence(), "An Object Removal node");
    assert_eq!(NodeKind::parse("removal").unwrap(), NodeKind::Removal);
    assert!(NodeKind::Removal.is_numbered_extra());
    assert!(!NodeKind::Removal.is_mixer_family());
    assert!(!NodeKind::Removal.is_mixer());
    for f in SettingsField::ALL {
        let has = f.belongs_to(NodeKind::Removal);
        let want = matches!(
            f,
            SettingsField::Name
                | SettingsField::Bypass
                | SettingsField::Pos
                | SettingsField::Note
                | SettingsField::Removals
        );
        assert_eq!(has, want, "{f:?}");
    }
    assert_eq!(SettingsField::Removals.name(), "removals");
    assert!(!SettingsField::Removals.belongs_to(NodeKind::Corrector));
    assert!(!SettingsField::Masks.belongs_to(NodeKind::Removal));
    // The sentences of the node's own errors name the kind as the spec writes it.
    let e = read(doc(
        vec![json!({ "id": 2, "kind": "removal", "light": {} })],
        line(&[1, 2]),
    ))
    .unwrap_err();
    assert_eq!(
        e.to_string(),
        "An Object Removal node has no field called “light”."
    );
}

#[test]
fn an_older_build_refuses_the_kind_with_the_unknown_kind_sentence() {
    // This build knows it; an older one reads `NodeKind::parse` and says this sentence (`docs/37` section 8).
    let e = NodeKind::parse("inpaint").unwrap_err();
    assert!(
        e.to_string().contains("does not have. Update Yellowmoon."),
        "{e}"
    );
}

/// The tone's rim lies where the ramp ends at the default Edge (`docs/37` section 4.2, OR-F6): the maths crate holds the two
/// numbers it takes from here and from the hole's rules.
#[test]
fn the_tones_rim_is_at_the_default_edge() {
    assert_eq!(
        ym_color::removal::tone::TONE_RIM_OF_BAND,
        ym_core::settings::REMOVAL_EDGE_DEFAULT / 100.0
    );
    assert_eq!(
        ym_color::removal::tone::TONE_RIM_MIN_PX,
        ym_removal::holes::EDGE_MIN_OUTPUT_PX
    );
}

// ---- grain upstream of a removal (OR-F12) ------------------------------------------------------------------------------------

/// A removal node 2 reading what `links` make of `items`, after Main (node 1), which `"input"` in a link stands for.
fn reached(mut items: Vec<Value>, links: &[(&str, &str, &str)]) -> bool {
    items.push(json!({ "id": 1 }));
    items.push(json!({ "id": 2, "kind": "removal", "pos": [9.0, 0.0] }));
    let node = |s: &str| match s {
        "input" => json!(1),
        _ => s.parse::<u32>().map_or_else(|_| json!(s), |n| json!(n)),
    };
    let links = links
        .iter()
        .map(|(from, to, port)| {
            let out = if *port == "key" { "key" } else { "picture" };
            json!({ "from": { "node": node(from), "port": out }, "to": { "node": node(to), "port": port } })
        })
        .chain([json!({
            "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } })])
        .collect();
    let (s, _) = read(doc(items, links)).expect("settings");
    ym_core::pipeline::grain_reaches(&s, 2)
}

fn film(extra: Value) -> Value {
    let mut node = json!({ "id": 3, "kind": "film", "pos": [1.0, 0.0] });
    node.as_object_mut()
        .expect("object")
        .extend(extra.as_object().expect("object").clone());
    node
}

#[test]
fn grain_reaches_a_removal_only_from_a_film_node_that_renders_grain_into_its_picture() {
    let line = [
        ("input", "3", "picture"),
        ("3", "2", "picture"),
        ("2", "output", "picture"),
    ];
    assert!(reached(vec![film(json!({}))], &line));
    for off in [
        json!({ "bypass": true }),
        json!({ "strength": 0.0 }),
        json!({ "grain": { "amount": 0.0 } }),
    ] {
        assert!(!reached(vec![film(off.clone())], &line), "{off}");
    }
    // After the removal, and not linked at all.
    assert!(!reached(
        vec![film(json!({}))],
        &[
            ("input", "2", "picture"),
            ("2", "3", "picture"),
            ("3", "output", "picture")
        ]
    ));
    assert!(!reached(
        vec![film(json!({}))],
        &[("input", "2", "picture"), ("2", "output", "picture")]
    ));
    // Through a corrector behind it.
    assert!(reached(
        vec![
            film(json!({})),
            json!({ "id": 4, "kind": "corrector", "pos": [2.0, 0.0] })
        ],
        &[
            ("input", "3", "picture"),
            ("3", "4", "picture"),
            ("4", "2", "picture"),
            ("2", "output", "picture")
        ]
    ));
}

#[test]
fn grain_reaches_through_a_mixer_as_far_as_the_mixer_renders_it() {
    let links = [
        ("input", "3", "picture"),
        ("input", "4", "picture.1"),
        ("3", "4", "picture.2"),
        ("4", "2", "picture"),
        ("2", "output", "picture"),
    ];
    let mixer = |extra: Value| {
        let mut m = json!({ "id": 4, "pos": [2.0, 0.0] });
        m.as_object_mut()
            .expect("object")
            .extend(extra.as_object().expect("object").clone());
        vec![film(json!({})), m]
    };
    assert!(reached(mixer(json!({ "kind": "layer" })), &links));
    assert!(reached(mixer(json!({ "kind": "parallel" })), &links));
    for off in [
        json!({ "kind": "layer", "bypass": true }),
        json!({ "kind": "layer", "opacity": 0.0 }),
        json!({ "kind": "parallel", "bypass": true }),
    ] {
        assert!(!reached(mixer(off.clone()), &links), "{off}");
    }
}

#[test]
fn grain_reaches_from_inside_a_reference_grade_unless_its_strength_is_zero() {
    let pic = |from: Value, to: Value| json!({ "from": { "node": from, "port": "picture" }, "to": { "node": to, "port": "picture" } });
    for (strength, expected) in [(1.0, true), (0.0, false)] {
        let container = json!({ "id": 3, "kind": "agent_grade", "pos": [1.0, 0.0], "strength": strength,
            "graph": { "items": [ { "id": "input" }, { "id": 1, "kind": "film" }, { "id": "output" } ],
                "links": [ pic(json!("input"), json!(1)), pic(json!(1), json!("output")) ] } });
        let got = reached(
            vec![container],
            &[
                ("input", "3", "picture"),
                ("3", "2", "picture"),
                ("2", "output", "picture"),
            ],
        );
        assert_eq!(got, expected, "strength {strength}");
    }
}
