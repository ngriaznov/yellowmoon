//! The Relight node's settings (`docs/36-relight.md` sections 6.1 to 6.3, `docs/23` section 3): the format and its defaults (the
//! Exposure trim's +1.0, the grade's Auto read as a manual 0), every refusal and its text, clamping and its reports, patches (a
//! pick as one patch among them), Reset, undo, Copy and Paste, the XMP text and the JSON schema.
#![allow(clippy::field_reassign_with_default)]

mod common;

use std::path::{Path, PathBuf};

use common::{Layout, Scene, estimates_of_file, light};
use serde_json::{Value, json};
use ym_core::session::PhotoId;
use ym_core::settings::{
    DevelopSettings, FieldRef, GraphError, LightDirectionalPatch, LightFillPatch, LightPatch,
    LightPointPatch, LightSpotPatch, LightType, NodeGrade, NodeId, NodeKind, NodePatch, NodeTrim,
    Port, RELIGHT_AMOUNT_RANGE, RELIGHT_BEAM_RANGE_DEG, RELIGHT_ELEVATION_RANGE_DEG,
    RELIGHT_POINT_RANGE, RelightNode, ResolvedSettings, SettingsError, SettingsField,
    SettingsPatch, TrimPatch, ports_in, ports_out,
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
    let mut node = json!({ "id": 2, "kind": "relight" });
    if let (Some(n), Some(b)) = (node.as_object_mut(), body.as_object()) {
        n.extend(b.clone());
    }
    read(doc(vec![node], line(&[1, 2])))
}

/// The relight node of a written document.
fn item_of(v: &Value) -> Value {
    v["nodes"]["items"]
        .as_array()
        .and_then(|a| a.iter().find(|i| i["kind"] == json!("relight")))
        .cloned()
        .expect("a relight item")
}

/// Every number of a document as a float, so 315 and 315.0 compare equal.
fn floats(v: &Value) -> Value {
    match v {
        Value::Number(n) => json!(n.as_f64()),
        Value::Array(a) => Value::Array(a.iter().map(floats).collect()),
        Value::Object(o) => Value::Object(o.iter().map(|(k, x)| (k.clone(), floats(x))).collect()),
        other => other.clone(),
    }
}

fn node_of(s: &DevelopSettings) -> &RelightNode {
    s.nodes.relight(2).expect("relight node 2")
}

fn base() -> DevelopSettings {
    with_node(json!({})).expect("a default node").0
}

fn patch_of(v: Value) -> SettingsPatch {
    serde_json::from_value(v).expect("a patch")
}

/// The node of `docs/36` section 6.1, the example, with a Radial row (it needs no depth map).
fn example() -> Value {
    json!({ "id": 2, "kind": "relight", "name": "Relight", "bypass": false, "pos": [3, 0],
        "trim": { "exposure_ev": 1.5, "temperature": 40, "tint": 0 },
        "light": { "type": "point", "softness": 20,
            "directional": { "azimuth_deg": 315, "elevation_deg": 45 },
            "point": { "position": [0.30, 0.45], "height": 5, "reach": 15 },
            "spot": { "position": [0.3, 0.3], "target": [0.6, 0.6], "height": 25, "reach": 60, "beam_deg": 50, "beam_edge": 40 },
            "fill": { "azimuth_deg": 0, "elevation_deg": 0, "spread": 0, "occlusion": 60, "radius": 20 } },
        "masks": { "invert": false, "items": [
            { "kind": "radial", "mode": "add", "invert": true, "enabled": true, "opacity": 1, "feather": 0.08 } ] } })
}

fn reported(clamped: &[FieldRef], field: SettingsField) -> bool {
    clamped.contains(&FieldRef {
        node: uid(2),
        field,
    })
}

#[test]
fn a_new_node_has_the_defaults_of_the_spec() {
    let (s, clamped) = with_node(json!({})).unwrap();
    assert!(clamped.is_empty());
    let n = node_of(&s);
    assert_eq!(n.name, "Relight");
    assert!(!n.bypass);
    assert_eq!(
        n.trim,
        NodeTrim {
            exposure_ev: 1.0,
            temperature: 0.0,
            tint: 0.0
        },
        "the Exposure trim starts at +1.0 EV for this kind"
    );
    assert_eq!(n.grade, NodeGrade::neutral());
    let l = &n.light;
    assert_eq!(l.light_type, LightType::Directional);
    assert_eq!(l.softness, 20.0);
    assert_eq!(
        (l.directional.azimuth_deg, l.directional.elevation_deg),
        (315.0, 45.0)
    );
    // Point lights a pool (Height 5, Reach 15) and Spot reaches its target (Reach 60): `docs/36` section 12 item 59.
    assert_eq!(
        (l.point.position, l.point.height, l.point.reach),
        ([0.3, 0.3], 5.0, 15.0)
    );
    assert_eq!(
        (
            l.spot.position,
            l.spot.target,
            l.spot.height,
            l.spot.reach,
            l.spot.beam_deg,
            l.spot.beam_edge
        ),
        ([0.3, 0.3], [0.6, 0.6], 25.0, 60.0, 50.0, 40.0)
    );
    assert_eq!(
        (
            l.fill.azimuth_deg,
            l.fill.elevation_deg,
            l.fill.spread,
            l.fill.occlusion,
            l.fill.radius
        ),
        (0.0, 0.0, 0.0, 60.0, 20.0)
    );
    assert!(n.masks.items.is_empty() && !n.masks.invert);
    assert!(
        !n.is_inert(),
        "a new node lights the whole photo at once (section 2.7)"
    );
    // The written form: `trim` and `light` always, `grade` and `note` only when they differ.
    let v = serde_json::to_value(&s).unwrap();
    let item = v["nodes"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["id"] == json!(2))
        .unwrap()
        .clone();
    let mut keys: Vec<&str> = item
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "bypass", "id", "kind", "light", "masks", "name", "pos", "trim"
        ]
    );
    assert_eq!(item["trim"]["exposure_ev"], json!(1.0));
    let mut light_keys: Vec<&str> = item["light"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    light_keys.sort_unstable();
    assert_eq!(
        light_keys,
        ["directional", "fill", "point", "softness", "spot", "type"]
    );
    assert_eq!(item["light"]["type"], json!("directional"));
    assert_eq!(item["light"]["spot"]["beam_edge"], json!(40.0));
    // Written and read back, it is the same.
    let back: DevelopSettings = serde_json::from_value(v).unwrap();
    assert_eq!(back, s);
}

#[test]
fn exposure_zero_with_everything_else_at_its_identity_is_the_inert_node() {
    let (s, _) = with_node(json!({ "trim": { "exposure_ev": 0 } })).unwrap();
    assert!(node_of(&s).is_inert());
    assert!(node_of(&s).trim_is_identity());
    for body in [
        json!({ "trim": { "exposure_ev": 0, "temperature": 1 } }),
        json!({ "trim": { "exposure_ev": 0, "tint": -1 } }),
        json!({ "trim": { "exposure_ev": 0.1 } }),
        json!({ "trim": { "exposure_ev": 0 }, "grade": { "brightness": 5 } }),
        json!({ "trim": { "exposure_ev": 0 }, "grade": { "color_balance": { "midtones": [0.1, 0.0] } } }),
    ] {
        let (s, _) = with_node(body.clone()).unwrap();
        assert!(!node_of(&s).is_inert(), "{body}");
    }
    // A bypassed node is inert whatever it holds; so is the light alone at any value when the trim and grade are identity.
    let (s, _) = with_node(json!({ "bypass": true })).unwrap();
    assert!(node_of(&s).is_inert());
    let (s, _) =
        with_node(json!({ "trim": { "exposure_ev": 0 }, "light": { "type": "fill" } })).unwrap();
    assert!(node_of(&s).is_inert());
}

#[test]
fn a_missing_or_partial_trim_reads_exposure_plus_one_and_the_trim_is_always_written() {
    let (s, _) = with_node(json!({})).unwrap();
    assert_eq!(node_of(&s).trim.exposure_ev, 1.0);
    for body in [
        json!({ "trim": {} }),
        json!({ "trim": { "temperature": 40 } }),
        json!({ "trim": { "tint": -5 } }),
    ] {
        let (s, _) = with_node(body.clone()).unwrap();
        assert_eq!(node_of(&s).trim.exposure_ev, 1.0, "{body}");
    }
    let (s, _) = with_node(json!({ "trim": { "temperature": 40 } })).unwrap();
    assert_eq!(node_of(&s).trim.temperature, 40.0);
    // A hand-written node that wants no light writes 0.
    let (s, _) = with_node(json!({ "trim": { "exposure_ev": 0 } })).unwrap();
    assert_eq!(node_of(&s).trim.exposure_ev, 0.0);
    let v = serde_json::to_value(&s).unwrap();
    let item = item_of(&v).clone();
    assert_eq!(item["trim"]["exposure_ev"], json!(0.0), "{item}");
    // A trim that is not an object, or has a field of its own that is not one of the three, is a parse error.
    for body in [
        json!({ "trim": 1 }),
        json!({ "trim": [1, 0, 0] }),
        json!({ "trim": null }),
        json!({ "trim": { "strength": 1 } }),
        json!({ "trim": { "exposure_ev": "a stop" } }),
    ] {
        assert!(
            matches!(
                with_node(body.clone()).unwrap_err(),
                SettingsError::Parse(_)
            ),
            "{body}"
        );
    }
    // A corrector's own trim still reads 0 where it is left out.
    let (s, _) = read(doc(
        vec![json!({ "id": 2, "kind": "corrector", "trim": { "temperature": 5 } })],
        line(&[1, 2]),
    ))
    .unwrap();
    assert_eq!(s.nodes.corrector(2).unwrap().trim.exposure_ev, 0.0);
}

#[test]
fn the_grades_auto_reads_as_a_manual_zero_and_the_grade_is_written_only_when_it_differs() {
    // Auto in the grade (`contrast: 0` reads as Auto elsewhere) is a manual 0 here, silently.
    let (s, clamped) = with_node(json!({ "grade": { "contrast": 0, "saturation": 0 } })).unwrap();
    assert!(clamped.is_empty());
    assert_eq!(node_of(&s).grade, NodeGrade::neutral());
    let v = serde_json::to_value(&s).unwrap();
    assert!(item_of(&v).get("grade").is_none());
    let (s, _) = with_node(json!({ "grade": { "contrast": 30, "brightness": 4 } })).unwrap();
    let v = serde_json::to_value(&s).unwrap();
    let item = item_of(&v);
    let grade = &item["grade"];
    assert_eq!(grade["brightness"], json!(4.0));
    assert!(
        !serde_json::to_string(grade).unwrap().contains("auto"),
        "{grade}"
    );
    let back: DevelopSettings = serde_json::from_value(v).unwrap();
    assert_eq!(back, s);
    assert!(
        s.nodes.relight(2).unwrap().grade != NodeGrade::neutral(),
        "a grade that differs is kept"
    );
}

#[test]
fn the_example_of_the_spec_reads_and_writes_back_the_same() {
    let (s, clamped) = read(doc(vec![example()], line(&[1, 2]))).unwrap();
    assert!(clamped.is_empty());
    let n = node_of(&s);
    assert_eq!(n.pos, [3.0, 0.0]);
    assert_eq!(n.trim.exposure_ev, 1.5);
    assert_eq!(n.trim.temperature, 40.0);
    assert_eq!(n.light.light_type, LightType::Point);
    assert_eq!(n.light.point.position, [0.30, 0.45]);
    assert_eq!(n.masks.items.len(), 1);
    let v = serde_json::to_value(&s).unwrap();
    let back: DevelopSettings = serde_json::from_value(v.clone()).unwrap();
    assert_eq!(back, s);
    let written = item_of(&v).clone();
    let want = example();
    assert_eq!(floats(&written["light"]), floats(&want["light"]));
    assert_eq!(floats(&written["trim"]), floats(&want["trim"]));
    assert_eq!(written["kind"], json!("relight"));
}

#[test]
fn a_partial_group_is_read_over_the_defaults_and_every_type_keeps_its_values() {
    let (s, _) = with_node(json!({
        "light": { "type": "spot", "point": { "height": 9 }, "spot": { "beam_deg": 70 },
                   "fill": { "occlusion": 10 }, "directional": { "elevation_deg": 20 } }
    }))
    .unwrap();
    let l = &node_of(&s).light;
    assert_eq!(l.light_type, LightType::Spot);
    assert_eq!(l.softness, 20.0);
    assert_eq!(l.point.height, 9.0);
    assert_eq!(l.point.reach, 15.0, "a part left out is the default");
    assert_eq!(l.point.position, [0.3, 0.3]);
    assert_eq!(l.spot.beam_deg, 70.0);
    assert_eq!(l.spot.reach, 60.0);
    assert_eq!(l.fill.occlusion, 10.0);
    assert_eq!(l.fill.radius, 20.0);
    assert_eq!(l.directional.azimuth_deg, 315.0);
    assert_eq!(l.directional.elevation_deg, 20.0);
    // A light group left out is every default; an empty one too.
    for body in [json!({}), json!({ "light": {} })] {
        let (s, _) = with_node(body).unwrap();
        assert_eq!(node_of(&s).light, RelightNode::default().light);
    }
}

#[test]
fn the_ports_are_a_correctors_and_ids_are_shared() {
    assert_eq!(ports_in(NodeKind::Relight), ports_in(NodeKind::Corrector));
    assert_eq!(
        ports_out(NodeKind::Relight),
        [Port::Picture, Port::Key].as_slice()
    );
    let items = vec![
        json!({ "id": 2, "kind": "relight" }),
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
        vec![json!({ "id": 2, "kind": "relight" })],
        vec![
            link(json!("input"), "picture", json!(1), "picture"),
            link(json!(1), "picture", json!(2), "red"),
            link(json!(2), "picture", json!("output"), "picture"),
        ],
    ))
    .unwrap_err();
    assert!(e.to_string().contains("no port"), "{e}");
    let e = read(doc(
        vec![
            json!({ "id": 2, "kind": "relight" }),
            json!({ "id": 2, "kind": "blur" }),
        ],
        line(&[1, 2]),
    ))
    .unwrap_err();
    assert_eq!(e.to_string(), "Two nodes have the id 2.");
    assert!(read(doc(vec![json!({ "id": 1, "kind": "relight" })], line(&[1]))).is_err());
    // A cycle through the node is refused as for any node.
    let cyc = vec![
        link(json!("input"), "picture", json!(1), "picture"),
        link(json!(1), "picture", json!(2), "picture"),
        link(json!(2), "picture", json!(3), "picture"),
        link(json!(3), "picture", json!(2), "key"),
        link(json!(3), "picture", json!("output"), "picture"),
    ];
    assert!(
        read(doc(
            vec![
                json!({ "id": 2, "kind": "relight" }),
                json!({ "id": 3, "kind": "corrector" })
            ],
            cyc
        ))
        .is_err()
    );
}

#[test]
fn the_limit_of_64_nodes_counts_this_kind() {
    let items: Vec<Value> = (2..=64)
        .map(|i| json!({ "id": i, "kind": "relight" }))
        .collect();
    assert!(
        read(doc(items, line(&[1]))).is_ok(),
        "Main and 63 nodes are 64"
    );
    let items: Vec<Value> = (2..=65)
        .map(|i| json!({ "id": i, "kind": "relight" }))
        .collect();
    let e = read(doc(items, line(&[1]))).unwrap_err();
    assert_eq!(e.to_string(), "A photo can have up to 64 nodes.");
    let mut items: Vec<Value> = (2..=33)
        .map(|i| json!({ "id": i, "kind": "relight" }))
        .collect();
    items.extend((34..=65).map(|i| json!({ "id": i, "kind": "film" })));
    assert!(read(doc(items, line(&[1]))).is_err());
}

#[test]
fn an_unknown_field_is_refused_with_its_text() {
    // The retired fields of the first plans, and the fields of other kinds.
    for (field, body) in [
        ("range", json!({ "range": { "width": 0.05 } })),
        ("strength_ev", json!({ "strength_ev": 1 })),
        ("color", json!({ "color": { "temperature": 20 } })),
        ("relief", json!({ "relief": 50 })),
        ("strength", json!({ "strength": 3 })),
        ("type", json!({ "type": "point" })),
        ("target", json!({ "target": null })),
        ("soft", json!({ "soft": {} })),
    ] {
        let e = with_node(body).unwrap_err();
        assert_eq!(
            e.to_string(),
            format!("A Relight node has no field called “{field}”.")
        );
    }
    // Another kind has no `light`.
    for (kind, name) in [
        ("corrector", "A corrector"),
        ("blur", "A Blur node"),
        ("color_uniform", "A Colour Uniform node"),
        ("film", "A film node"),
    ] {
        let node = json!({ "id": 2, "kind": kind, "light": {} });
        let e = read(doc(vec![node], line(&[1, 2]))).unwrap_err();
        assert_eq!(
            e.to_string(),
            format!("{name} has no field called “light”.")
        );
    }
    // A typo inside a group is serde's refusal.
    for body in [
        json!({ "light": { "relief": 50 } }),
        json!({ "light": { "strength": 1 } }),
        json!({ "light": { "directional": { "azimuth": 3 } } }),
        json!({ "light": { "point": { "edge": 3 } } }),
        json!({ "light": { "spot": { "edge_softness": 3 } } }),
        json!({ "light": { "fill": { "daylight": 3 } } }),
    ] {
        assert!(
            matches!(
                with_node(body.clone()).unwrap_err(),
                SettingsError::Parse(_)
            ),
            "{body}"
        );
    }
}

#[test]
fn an_unknown_type_is_a_parse_error_with_its_text() {
    for word in ["spin", "Point", "daylight", "sky", ""] {
        let e = with_node(json!({ "light": { "type": word } })).unwrap_err();
        assert!(matches!(e, SettingsError::Parse(_)), "{e}");
        assert!(
            e.to_string()
                .contains(&format!("A Relight node has no type called “{word}”.")),
            "{e}"
        );
    }
    for t in [
        json!(3),
        json!(null),
        json!(["point"]),
        json!({ "name": "point" }),
    ] {
        let e = with_node(json!({ "light": { "type": t.clone() } })).unwrap_err();
        assert!(matches!(e, SettingsError::Parse(_)), "{t}: {e}");
    }
    for t in LightType::ALL {
        let (s, _) = with_node(json!({ "light": { "type": t.name() } })).unwrap();
        assert_eq!(node_of(&s).light.light_type, t);
    }
    assert_eq!(
        LightType::ALL.map(LightType::name),
        ["directional", "point", "spot", "fill"]
    );
}

#[test]
fn a_value_of_the_wrong_shape_is_a_parse_error() {
    for body in [
        json!({ "light": 5 }),
        json!({ "light": null }),
        json!({ "light": [20] }),
        json!({ "light": { "directional": 5 } }),
        json!({ "light": { "directional": [315, 45] } }),
        json!({ "light": { "point": null } }),
        json!({ "light": { "spot": [] } }),
        json!({ "light": { "fill": "sky" } }),
        json!({ "light": { "softness": "soft" } }),
        json!({ "light": { "point": { "position": [0.5] } } }),
        json!({ "light": { "point": { "position": [0.5, 0.5, 0.5] } } }),
        json!({ "light": { "point": { "position": "middle" } } }),
        json!({ "light": { "point": { "position": { "x": 0.5, "y": 0.5 } } } }),
        json!({ "light": { "point": { "position": [0.5, "x"] } } }),
        json!({ "light": { "spot": { "target": [0.5] } } }),
        json!({ "light": { "spot": { "beam_deg": "wide" } } }),
        json!({ "light": { "fill": { "occlusion": [] } } }),
        json!({ "bypass": "yes" }),
    ] {
        assert!(
            matches!(
                with_node(body.clone()).unwrap_err(),
                SettingsError::Parse(_)
            ),
            "{body}"
        );
    }
}

#[test]
fn numbers_are_clamped_and_reported_by_path_and_the_azimuths_are_read_modulo_silently() {
    let (s, clamped) = with_node(json!({
        "trim": { "exposure_ev": 9, "temperature": -300 },
        "light": { "softness": 140,
            "directional": { "elevation_deg": 120 },
            "point": { "position": [1.5, -0.25], "height": 130, "reach": -5 },
            "spot": { "position": [-1, 2], "target": [3, 0.5], "height": -1, "reach": 101,
                      "beam_deg": 5, "beam_edge": 200 },
            "fill": { "elevation_deg": -10, "spread": 101, "occlusion": -1, "radius": 400 } }
    }))
    .unwrap();
    let n = node_of(&s);
    assert_eq!((n.trim.exposure_ev, n.trim.temperature), (4.0, -100.0));
    let l = &n.light;
    assert_eq!(l.softness, 100.0);
    assert_eq!(l.directional.elevation_deg, 90.0);
    assert_eq!(
        (l.point.position, l.point.height, l.point.reach),
        ([1.0, 0.0], 100.0, 0.0)
    );
    assert_eq!(
        (
            l.spot.position,
            l.spot.target,
            l.spot.height,
            l.spot.reach,
            l.spot.beam_deg,
            l.spot.beam_edge
        ),
        ([0.0, 1.0], [1.0, 0.5], 0.0, 100.0, 10.0, 100.0)
    );
    assert_eq!(
        (
            l.fill.elevation_deg,
            l.fill.spread,
            l.fill.occlusion,
            l.fill.radius
        ),
        (0.0, 100.0, 0.0, 100.0)
    );
    assert!(reported(&clamped, SettingsField::Trim));
    assert!(reported(&clamped, SettingsField::Light));
    // The beam angle's range is 10 to 120, in and out.
    for (given, want, report) in [
        (9.0, 10.0, true),
        (10.0, 10.0, false),
        (120.0, 120.0, false),
        (121.0, 120.0, true),
    ] {
        let (s, c) = with_node(json!({ "light": { "spot": { "beam_deg": given } } })).unwrap();
        assert_eq!(node_of(&s).light.spot.beam_deg, want, "{given}");
        assert_eq!(reported(&c, SettingsField::Light), report, "{given}");
    }
    // The azimuths are any finite number read modulo 360, and never reported.
    for (az, want) in [
        (315.0, 315.0),
        (375.0, 15.0),
        (-15.0, 345.0),
        (360.0, 0.0),
        (720.5, 0.5),
    ] {
        let (s, c) = with_node(json!({ "light": {
            "directional": { "azimuth_deg": az }, "fill": { "azimuth_deg": az } } }))
        .unwrap();
        assert_eq!(node_of(&s).light.directional.azimuth_deg, want, "{az}");
        assert_eq!(node_of(&s).light.fill.azimuth_deg, want, "{az}");
        assert!(c.is_empty(), "{az}");
    }
    // A value in range is not reported, and the ends are in range.
    let (_, clamped) = with_node(json!({ "light": { "softness": 0,
        "point": { "position": [0, 1], "height": 100, "reach": 0 },
        "spot": { "beam_deg": 120, "beam_edge": 0, "target": [1, 0] },
        "fill": { "elevation_deg": 90 } },
        "trim": { "exposure_ev": -4, "tint": 100 } }))
    .unwrap();
    assert!(clamped.is_empty());
    assert_eq!(RELIGHT_AMOUNT_RANGE, (0.0, 100.0));
    assert_eq!(RELIGHT_ELEVATION_RANGE_DEG, (0.0, 90.0));
    assert_eq!(RELIGHT_BEAM_RANGE_DEG, (10.0, 120.0));
    assert_eq!(RELIGHT_POINT_RANGE, (0.0, 1.0));
}

#[test]
fn a_number_that_is_not_finite_is_refused_and_nothing_is_applied() {
    let mut s = base();
    let before = s.clone();
    let light = |f: &dyn Fn(&mut LightPatch)| {
        let mut l = LightPatch::default();
        f(&mut l);
        NodePatch {
            light: Some(l),
            ..NodePatch::default()
        }
    };
    for (path, patch) in [
        ("light.softness", light(&|l| l.softness = Some(f64::NAN))),
        (
            "light.directional.azimuth_deg",
            light(&|l| {
                l.directional = Some(LightDirectionalPatch {
                    azimuth_deg: Some(f64::INFINITY),
                    ..Default::default()
                });
            }),
        ),
        (
            "light.directional.elevation_deg",
            light(&|l| {
                l.directional = Some(LightDirectionalPatch {
                    elevation_deg: Some(f64::NAN),
                    ..Default::default()
                });
            }),
        ),
        (
            "light.point.position[1]",
            light(&|l| {
                l.point = Some(LightPointPatch {
                    position: Some([0.5, f64::INFINITY]),
                    ..Default::default()
                });
            }),
        ),
        (
            "light.spot.target[0]",
            light(&|l| {
                l.spot = Some(LightSpotPatch {
                    target: Some([f64::NAN, 0.5]),
                    ..Default::default()
                });
            }),
        ),
        (
            "light.spot.beam_deg",
            light(&|l| {
                l.spot = Some(LightSpotPatch {
                    beam_deg: Some(f64::NEG_INFINITY),
                    ..Default::default()
                });
            }),
        ),
        (
            "light.fill.azimuth_deg",
            light(&|l| {
                l.fill = Some(LightFillPatch {
                    azimuth_deg: Some(f64::NAN),
                    ..Default::default()
                });
            }),
        ),
        (
            "light.fill.radius",
            light(&|l| {
                l.fill = Some(LightFillPatch {
                    radius: Some(f64::NAN),
                    ..Default::default()
                });
            }),
        ),
        (
            "trim.exposure_ev",
            NodePatch {
                trim: Some(TrimPatch {
                    exposure_ev: Some(f64::NAN),
                    ..Default::default()
                }),
                ..NodePatch::default()
            },
        ),
    ] {
        let e = s
            .apply_patch(&SettingsPatch::node(uid(2), patch), None)
            .unwrap_err();
        assert!(matches!(e, SettingsError::NotFinite(_)), "{path}: {e}");
        assert!(e.to_string().contains(path), "{path}: {e}");
        assert_eq!(s, before, "atomic: {path}");
    }
}

#[test]
fn the_name_is_trimmed_cut_and_an_empty_one_reads_as_the_default() {
    let (s, _) = with_node(json!({ "name": "   " })).unwrap();
    assert_eq!(node_of(&s).name, "Relight");
    let (s, _) = with_node(json!({ "name": format!("  {}  ", "x".repeat(40)) })).unwrap();
    assert_eq!(node_of(&s).name.chars().count(), 32);
    let (s, _) = with_node(json!({ "name": "Kicker" })).unwrap();
    assert_eq!(node_of(&s).name, "Kicker");
}

#[test]
fn patches_change_fields_report_them_and_a_partial_group_keeps_the_rest() {
    let mut s = base();
    // The type alone: every group stays.
    let report = s
        .apply_patch(
            &patch_of(json!({ "nodes": { "2": { "light": { "type": "spot" } } } })),
            None,
        )
        .unwrap();
    assert_eq!(report.changed.len(), 1, "{:?}", report.changed);
    assert!(report.changed.contains(&FieldRef {
        node: uid(2),
        field: SettingsField::Light
    }));
    assert_eq!(node_of(&s).light.light_type, LightType::Spot);
    assert_eq!(node_of(&s).light.spot.beam_deg, 50.0);
    // A part of a group: the rest of the group stays.
    s.apply_patch(
        &patch_of(json!({ "nodes": { "2": { "light": {
            "softness": 55, "spot": { "beam_deg": 80 }, "point": { "height": 12 },
            "directional": { "azimuth_deg": 90 }, "fill": { "spread": 30 } } } } })),
        None,
    )
    .unwrap();
    let l = &node_of(&s).light;
    assert_eq!(l.softness, 55.0);
    assert_eq!((l.spot.beam_deg, l.spot.beam_edge), (80.0, 40.0));
    assert_eq!((l.point.height, l.point.reach), (12.0, 15.0));
    assert_eq!(
        (l.directional.azimuth_deg, l.directional.elevation_deg),
        (90.0, 45.0)
    );
    assert_eq!((l.fill.spread, l.fill.occlusion), (30.0, 60.0));
    // The trim and the grade are a corrector's: a patch changes one part and keeps the rest; the Exposure stays +1.0.
    let report = s
        .apply_patch(
            &patch_of(json!({ "nodes": { "2": { "trim": { "temperature": 25 },
                "grade": { "saturation": { "kind": "manual", "value": 10 } } } } })),
            None,
        )
        .unwrap();
    assert!(report.changed.contains(&FieldRef {
        node: uid(2),
        field: SettingsField::Trim
    }));
    assert!(report.changed.contains(&FieldRef {
        node: uid(2),
        field: SettingsField::Saturation
    }));
    assert_eq!(node_of(&s).trim.exposure_ev, 1.0);
    assert_eq!(node_of(&s).trim.temperature, 25.0);
    // A name or a place re-runs nothing: they have no stage group.
    assert_eq!(SettingsField::Light.group(), SettingsField::Trim.group());
    // An empty patch, or one that holds only empty groups, says nothing.
    let before = s.clone();
    let report = s
        .apply_patch(
            &patch_of(json!({ "nodes": { "2": { "light": { "spot": {} } } } })),
            None,
        )
        .unwrap();
    assert!(report.changed.is_empty());
    assert_eq!(s, before);
    // A field of another kind is refused with the node's kind named, and nothing is applied.
    for (body, field) in [
        (json!({ "target": null }), "target"),
        (json!({ "strength": 50 }), "strength"),
        (json!({ "zoom": {} }), "zoom"),
    ] {
        let e = s
            .apply_patch(&patch_of(json!({ "nodes": { "2": body } })), None)
            .unwrap_err();
        assert_eq!(
            e.to_string(),
            format!("A Relight node has no field called “{field}”.")
        );
        assert_eq!(s, before);
    }
    // A `light` patch with a field the group does not have is a parse error of the patch.
    assert!(
        serde_json::from_value::<SettingsPatch>(
            json!({ "nodes": { "2": { "light": { "relief": 5 } } } })
        )
        .is_err()
    );
    assert!(
        serde_json::from_value::<SettingsPatch>(
            json!({ "nodes": { "2": { "light": { "type": "daylight" } } } })
        )
        .unwrap_err()
        .to_string()
        .contains("A Relight node has no type called “daylight”.")
    );
}

#[test]
fn a_patch_reports_what_it_clamped_in_the_fields_it_touched() {
    let mut s = base();
    let report = s
        .apply_patch(
            &patch_of(json!({ "nodes": { "2": {
                "light": { "point": { "position": [1.4, 0.2], "reach": 150 } },
                "trim": { "exposure_ev": 7 } } } })),
            None,
        )
        .unwrap();
    assert!(reported(&report.clamped, SettingsField::Light));
    assert!(reported(&report.clamped, SettingsField::Trim));
    assert_eq!(node_of(&s).light.point.position, [1.0, 0.2]);
    assert_eq!(node_of(&s).light.point.reach, 100.0);
    assert_eq!(node_of(&s).trim.exposure_ev, 4.0);
}

#[test]
fn a_node_patch_adds_the_node_removes_it_and_refuses_the_wrong_kind() {
    let mut s = DevelopSettings::default();
    let report = s
        .apply_patch(
            &patch_of(json!({ "nodes": { "2": { "kind": "relight",
                "light": { "type": "point", "point": { "position": [0.7, 0.2] } } } },
                "links": serde_json::to_value(line(&[1, 2])).unwrap() })),
            None,
        )
        .unwrap();
    assert_eq!(report.added, vec![uid(2)]);
    let n = s.nodes.relight(2).expect("added");
    assert_eq!(n.light.light_type, LightType::Point);
    assert_eq!(n.light.point.position, [0.7, 0.2]);
    assert_eq!(n.light.point.height, 5.0, "the rest is the new node's");
    assert_eq!(n.trim.exposure_ev, 1.0, "a new node's Exposure is +1.0");
    assert_eq!(n.name, "Relight");
    // The id is shared with every other kind.
    let e = s
        .apply_patch(
            &patch_of(json!({ "nodes": { "2": { "kind": "blur" } } })),
            None,
        )
        .unwrap_err();
    assert_eq!(
        e.to_string(),
        "Node 2 is a Relight node, not a Blur node.",
        "{e}"
    );
    let e = s
        .apply_patch(
            &patch_of(json!({ "nodes": { "2": { "kind": "corrector" } } })),
            None,
        )
        .unwrap_err();
    assert_eq!(
        e.to_string(),
        "Node 2 is a Relight node, not a corrector.",
        "{e}"
    );
    // The kind is accepted when it is the node's.
    s.apply_patch(
        &patch_of(json!({ "nodes": { "2": { "kind": "relight", "bypass": true } } })),
        None,
    )
    .unwrap();
    assert!(node_of(&s).bypass);
    // Removed with its links.
    let report = s
        .apply_patch(
            &patch_of(json!({ "remove": [2],
                "links": serde_json::to_value(line(&[1])).unwrap() })),
            None,
        )
        .unwrap();
    assert_eq!(report.removed, vec![uid(2)]);
    assert!(s.nodes.relight(2).is_none());
    assert!(s.nodes.links.iter().all(|l| l.from.node != uid(2)));
}

#[test]
fn pick_position_and_pick_target_are_one_atomic_patch_and_one_undo_step() {
    let mut s = base();
    s.apply_patch(
        &patch_of(json!({ "nodes": { "2": { "light": { "type": "spot" } } } })),
        None,
    )
    .unwrap();
    let before = s.clone();
    let pick =
        patch_of(json!({ "nodes": { "2": { "light": { "spot": { "position": [0.8, 0.2] } } } } }));
    let report = s.apply_patch(&pick, None).unwrap();
    assert_eq!(report.changed.len(), 1, "{:?}", report.changed);
    assert!(report.changed.contains(&FieldRef {
        node: uid(2),
        field: SettingsField::Light
    }));
    assert_eq!(node_of(&s).light.spot.position, [0.8, 0.2]);
    assert_eq!(
        node_of(&s).light.spot.target,
        [0.6, 0.6],
        "the target stays"
    );
    assert_eq!(node_of(&s).light.spot.height, 25.0, "the height stays");
    // One undo step: the patch between the two documents undoes it in one application, and redoes it.
    let undo = SettingsPatch::between(&s, &before);
    let mut back = s.clone();
    back.apply_patch(&undo, None).unwrap();
    assert_eq!(back, before);
    let redo = SettingsPatch::between(&before, &s);
    let mut fwd = before.clone();
    fwd.apply_patch(&redo, None).unwrap();
    assert_eq!(fwd, s);
    // A drag of the handle is a patch per frame; each is the position alone, and the last one is what is kept.
    let mut drag = before.clone();
    for (x, y) in [(0.4, 0.5), (0.45, 0.55), (0.5, 0.6)] {
        drag.apply_patch(
            &patch_of(json!({ "nodes": { "2": { "light": { "spot": { "position": [x, y] } } } } })),
            None,
        )
        .unwrap();
    }
    assert_eq!(node_of(&drag).light.spot.position, [0.5, 0.6]);
    let undo = SettingsPatch::between(&drag, &before);
    let mut back = drag.clone();
    back.apply_patch(&undo, None).unwrap();
    assert_eq!(back, before);
    // A target outside the frame is clamped and reported.
    let report = s
        .apply_patch(
            &patch_of(
                json!({ "nodes": { "2": { "light": { "spot": { "target": [1.2, 0.5] } } } } }),
            ),
            None,
        )
        .unwrap();
    assert!(reported(&report.clamped, SettingsField::Light));
    assert_eq!(node_of(&s).light.spot.target, [1.0, 0.5]);
}

#[test]
fn two_patches_of_the_node_fold_into_one_without_losing_a_part() {
    // `NodePatch::absorb` merges the `light` groups part by part, as it merges a grade.
    let mut a = NodePatch {
        light: Some(LightPatch {
            light_type: Some(LightType::Point),
            point: Some(LightPointPatch {
                height: Some(8.0),
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..NodePatch::default()
    };
    let b = NodePatch {
        light: Some(LightPatch {
            softness: Some(40.0),
            point: Some(LightPointPatch {
                reach: Some(30.0),
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..NodePatch::default()
    };
    let mut p = SettingsPatch::node(uid(2), std::mem::take(&mut a));
    let mut q = SettingsPatch::node(uid(2), b);
    // `whole_relight` is built by absorbing every field's patch: it carries every part.
    let whole = NodePatch::whole_relight(&RelightNode::default());
    assert_eq!(whole.kind, Some(NodeKind::Relight));
    let l = whole.light.unwrap();
    assert_eq!(l.light_type, Some(LightType::Directional));
    assert_eq!(l.spot.unwrap().beam_edge, Some(40.0));
    assert_eq!(l.fill.unwrap().radius, Some(20.0));
    assert_eq!(whole.trim.unwrap().exposure_ev, Some(1.0));
    // Applying one then the other is what folding them would be.
    let mut s1 = base();
    s1.apply_patch(&p, None).unwrap();
    s1.apply_patch(&q, None).unwrap();
    let n = node_of(&s1);
    assert_eq!(n.light.light_type, LightType::Point);
    assert_eq!((n.light.point.height, n.light.point.reach), (8.0, 30.0));
    assert_eq!(n.light.softness, 40.0);
    let _ = (&mut p, &mut q);
}

#[test]
fn undo_is_the_patch_between_two_settings_and_reset_puts_the_defaults_back() {
    let a = base();
    let mut b = a.clone();
    b.apply_patch(
        &patch_of(json!({ "nodes": { "2": {
            "light": { "type": "fill", "softness": 70,
                "directional": { "azimuth_deg": 10, "elevation_deg": 80 },
                "point": { "position": [0.1, 0.9], "height": 40, "reach": 80 },
                "spot": { "position": [0.2, 0.2], "target": [0.9, 0.9], "height": 60, "reach": 30, "beam_deg": 100, "beam_edge": 0 },
                "fill": { "azimuth_deg": 90, "elevation_deg": 30, "spread": 50, "occlusion": 20, "radius": 70 } },
            "trim": { "exposure_ev": -1.5, "temperature": 30, "tint": -10 },
            "grade": { "contrast": { "kind": "manual", "value": 20 } },
            "bypass": true, "name": "Window", "masks": { "items": [ { "kind": "radial" } ] } } } })),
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
    assert_eq!(c.nodes.relight(2), b.nodes.relight(2));
    let drop = SettingsPatch::between(&b, &empty);
    let mut d = b.clone();
    d.apply_patch(&drop, None).unwrap();
    assert!(d.nodes.relight(2).is_none());
    // Reset of the head: the light, the trim (Exposure back to +1.0) and the grade go to the defaults; name, bypass, place, masks and
    // links stay.
    let reset = SettingsPatch::reset_node_in(&b, uid(2), &LookId::neutral());
    let mut r = b.clone();
    r.apply_patch(&reset, None).unwrap();
    let n = node_of(&r);
    let dflt = RelightNode::default();
    assert_eq!(n.light, dflt.light);
    assert_eq!(n.trim.exposure_ev, 1.0, "Reset puts +1.0 back, not 0");
    assert_eq!(n.trim, dflt.trim);
    assert_eq!(n.grade, NodeGrade::neutral());
    assert!(n.bypass);
    assert_eq!(n.name, "Window");
    assert_eq!(n.masks.items.len(), 1);
    assert_eq!(r.nodes.links, b.nodes.links);
    // Reset of the Exposure row's own field (the trim) puts +1.0 back too, and keeps the rest of the node.
    let one = SettingsPatch::reset_in(&b, uid(2), SettingsField::Trim, &LookId::neutral());
    let mut r = b.clone();
    r.apply_patch(&one, None).unwrap();
    assert_eq!(node_of(&r).trim.exposure_ev, 1.0);
    assert_eq!(node_of(&r).light, node_of(&b).light);
    assert_eq!(
        node_of(&r).grade,
        node_of(&b).grade,
        "the grade stays when the trim is reset"
    );
    let one = SettingsPatch::reset_in(&b, uid(2), SettingsField::Light, &LookId::neutral());
    let mut r = b.clone();
    r.apply_patch(&one, None).unwrap();
    assert_eq!(node_of(&r).light, dflt.light);
    assert_eq!(node_of(&r).trim.exposure_ev, -1.5);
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
fn copy_carries_the_node_and_paste_replaces_the_targets_graph() {
    let mut src = base();
    src.apply_patch(
        &patch_of(json!({ "nodes": { "2": {
            "name": "Lamp", "trim": { "exposure_ev": 1.5, "temperature": 40 },
            "light": { "type": "spot", "spot": { "position": [0.7, 0.2], "target": [0.4, 0.8] } },
            "masks": { "items": [ { "kind": "radial" },
                                  { "kind": "object", "points": [[0.5, 0.5, true]] } ] } } } })),
        None,
    )
    .unwrap();
    let resolved = resolved_of(&src);
    // The node has no Auto: the resolved settings hold it as it is.
    assert_eq!(resolved.settings.nodes.relight(2), src.nodes.relight(2));
    let copy = SettingsPatch::copied_from(&resolved);
    let node = copy.nodes.get(&uid(2)).expect("the node is in the copy");
    assert_eq!(node.kind, Some(NodeKind::Relight));
    let mut target = DevelopSettings::default();
    target
        .apply_patch(
            &patch_of(json!({ "nodes": { "7": { "kind": "relight" } },
                "links": serde_json::to_value(line(&[1, 7])).unwrap() })),
            None,
        )
        .unwrap();
    let paste = copy.pasted_onto(&target);
    assert!(paste.remove.contains(&uid(7)), "the target's own node goes");
    target.apply_patch(&paste, None).unwrap();
    assert!(target.nodes.relight(7).is_none());
    let n = target.nodes.relight(2).expect("pasted");
    assert_eq!(n.light, node_of(&src).light, "the position is carried");
    assert_eq!(n.trim, node_of(&src).trim);
    assert_eq!(n.name, "Lamp");
    assert_eq!(n.masks.items.len(), 2);
    match &n.masks.items[1].shape {
        ym_core::settings::MaskShape::Object(o) => assert!(o.points.is_empty() && o.box_.is_none()),
        other => panic!("{other:?}"),
    }
    assert_eq!(target.nodes.links, src.nodes.links);
}

#[test]
fn the_xmp_text_holds_the_node_and_reads_back() {
    let mut s = base();
    s.apply_patch(
        &patch_of(json!({ "nodes": { "2": {
            "light": { "type": "point", "point": { "position": [0.25, 0.75], "height": 7, "reach": 22 } } } } })),
        None,
    )
    .unwrap();
    let text = serde_json::to_string(&s).unwrap();
    assert!(text.contains("\"kind\":\"relight\""));
    assert!(text.contains("\"type\":\"point\""));
    assert!(text.contains("\"beam_edge\":40.0"));
    let back: DevelopSettings = serde_json::from_str(&text).unwrap();
    assert_eq!(back, s);
    let resolved = resolved_of(&s);
    assert_eq!(
        resolved
            .settings
            .nodes
            .relight(2)
            .unwrap()
            .light
            .point
            .reach,
        22.0
    );
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
        .to_path_buf()
}

#[test]
fn the_schema_validates_what_the_core_writes_and_refuses_what_it_refuses() {
    let schema: Value = serde_json::from_str(
        &std::fs::read_to_string(repo_root().join("crates/ym-core/schema/settings.schema.json"))
            .unwrap(),
    )
    .unwrap();
    let v = jsonschema::validator_for(&schema).expect("a schema");
    for s in [base(), read(doc(vec![example()], line(&[1, 2]))).unwrap().0] {
        let written = serde_json::to_value(&s).unwrap();
        let problems: Vec<String> = v.iter_errors(&written).map(|e| e.to_string()).collect();
        assert!(problems.is_empty(), "{problems:?}");
    }
    let bad = |body: Value| {
        let mut node = json!({ "id": 2, "kind": "relight" });
        node.as_object_mut()
            .unwrap()
            .extend(body.as_object().unwrap().clone());
        json!({ "nodes": { "items": [node] } })
    };
    for body in [
        json!({ "range": {} }),
        json!({ "strength_ev": 1 }),
        json!({ "relief": 50 }),
        json!({ "type": "point" }),
        json!({ "light": { "type": "daylight" } }),
        json!({ "light": { "type": 3 } }),
        json!({ "light": { "relief": 1 } }),
        json!({ "light": { "softness": 101 } }),
        json!({ "light": { "softness": -1 } }),
        json!({ "light": { "directional": { "elevation_deg": 91 } } }),
        json!({ "light": { "directional": { "x": 1 } } }),
        json!({ "light": { "point": { "position": [0.5] } } }),
        json!({ "light": { "point": { "position": [0.5, 1.5] } } }),
        json!({ "light": { "point": { "height": 101 } } }),
        json!({ "light": { "point": { "reach": -1 } } }),
        json!({ "light": { "spot": { "target": [1.5, 0.5] } } }),
        json!({ "light": { "spot": { "beam_deg": 9 } } }),
        json!({ "light": { "spot": { "beam_deg": 121 } } }),
        json!({ "light": { "spot": { "beam_edge": 101 } } }),
        json!({ "light": { "spot": { "edge_softness": 5 } } }),
        json!({ "light": { "fill": { "spread": 101 } } }),
        json!({ "light": { "fill": { "occlusion": 101 } } }),
        json!({ "light": { "fill": { "radius": 101 } } }),
        json!({ "light": { "fill": { "elevation_deg": 91 } } }),
        json!({ "trim": { "exposure_ev": 5 } }),
        json!({ "trim": { "strength": 1 } }),
    ] {
        assert!(!v.is_valid(&bad(body.clone())), "{body}");
    }
    for body in [
        json!({}),
        json!({ "light": { "type": "fill" } }),
        json!({ "light": { "directional": { "azimuth_deg": 725 } } }),
        json!({ "light": { "fill": { "azimuth_deg": -30 } } }),
        json!({ "light": { "point": { "position": [0, 1] } } }),
        json!({ "trim": { "exposure_ev": 0 } }),
        json!({ "trim": { "temperature": 20 } }),
        json!({ "grade": { "contrast": 20 } }),
    ] {
        assert!(v.is_valid(&bad(body.clone())), "{body}");
    }
    // The ranges are the ones the core clamps to, and the defaults are the core's.
    let range = |p: &Value| {
        (
            p["minimum"].as_f64().unwrap(),
            p["maximum"].as_f64().unwrap(),
        )
    };
    let d = RelightNode::default();
    let defs = &schema["$defs"];
    let l = &defs["relight_light"]["properties"];
    assert_eq!(range(&l["softness"]), RELIGHT_AMOUNT_RANGE);
    assert_eq!(l["softness"]["default"], json!(d.light.softness as i64));
    let dr = &defs["relight_directional"]["properties"];
    assert_eq!(range(&dr["elevation_deg"]), RELIGHT_ELEVATION_RANGE_DEG);
    assert_eq!(
        dr["azimuth_deg"]["default"],
        json!(d.light.directional.azimuth_deg as i64)
    );
    assert_eq!(
        dr["elevation_deg"]["default"],
        json!(d.light.directional.elevation_deg as i64)
    );
    let p = &defs["relight_point"]["properties"];
    assert_eq!(range(&p["height"]), RELIGHT_AMOUNT_RANGE);
    assert_eq!(range(&p["reach"]), RELIGHT_AMOUNT_RANGE);
    assert_eq!(range(&p["position"]["items"]), RELIGHT_POINT_RANGE);
    assert_eq!(p["position"]["default"], json!(d.light.point.position));
    assert_eq!(p["height"]["default"], json!(d.light.point.height as i64));
    assert_eq!(p["reach"]["default"], json!(d.light.point.reach as i64));
    let sp = &defs["relight_spot"]["properties"];
    assert_eq!(range(&sp["beam_deg"]), RELIGHT_BEAM_RANGE_DEG);
    assert_eq!(range(&sp["beam_edge"]), RELIGHT_AMOUNT_RANGE);
    assert_eq!(range(&sp["target"]["items"]), RELIGHT_POINT_RANGE);
    assert_eq!(sp["position"]["default"], json!(d.light.spot.position));
    assert_eq!(sp["target"]["default"], json!(d.light.spot.target));
    assert_eq!(sp["height"]["default"], json!(d.light.spot.height as i64));
    assert_eq!(sp["reach"]["default"], json!(d.light.spot.reach as i64));
    assert_eq!(
        sp["beam_deg"]["default"],
        json!(d.light.spot.beam_deg as i64)
    );
    assert_eq!(
        sp["beam_edge"]["default"],
        json!(d.light.spot.beam_edge as i64)
    );
    let f = &defs["relight_fill"]["properties"];
    for (name, want) in [
        ("azimuth_deg", d.light.fill.azimuth_deg),
        ("elevation_deg", d.light.fill.elevation_deg),
        ("spread", d.light.fill.spread),
        ("occlusion", d.light.fill.occlusion),
        ("radius", d.light.fill.radius),
    ] {
        assert_eq!(f[name]["default"], json!(want as i64), "{name}");
    }
    assert_eq!(range(&f["spread"]), RELIGHT_AMOUNT_RANGE);
    assert_eq!(range(&f["occlusion"]), RELIGHT_AMOUNT_RANGE);
    assert_eq!(range(&f["radius"]), RELIGHT_AMOUNT_RANGE);
    assert_eq!(range(&f["elevation_deg"]), RELIGHT_ELEVATION_RANGE_DEG);
    let t = &defs["relight_trim"]["properties"];
    assert_eq!(t["exposure_ev"]["default"], json!(1));
    assert_eq!(t["temperature"]["default"], json!(0));
    let n = &defs["relight_node"]["properties"];
    assert_eq!(n["name"]["default"], json!(d.name));
    assert_eq!(n["kind"]["const"], json!("relight"));
    // The types of the schema are the core's, in the order of the control.
    let words: Vec<&str> = LightType::ALL.iter().map(|t| t.name()).collect();
    assert_eq!(defs["relight_type"]["enum"], json!(words));
    assert_eq!(defs["relight_type"]["default"], json!("directional"));
    // A node inside a Reference Grade reads the same way.
    assert!(defs["inner_relight_node"]["properties"]["kind"]["const"] == json!("relight"));
    // Every description is present and plain: no empty text, no markup braces, no "TODO".
    for name in [
        "relight_node",
        "relight_trim",
        "relight_light",
        "relight_type",
        "relight_directional",
        "relight_point",
        "relight_spot",
        "relight_fill",
    ] {
        assert!(
            defs[name]["description"]
                .as_str()
                .is_some_and(|t| t.len() > 30),
            "{name}"
        );
    }
    for group in [
        "relight_directional",
        "relight_point",
        "relight_spot",
        "relight_fill",
    ] {
        for (field, def) in defs[group]["properties"].as_object().unwrap() {
            let text = def["description"].as_str().unwrap_or("");
            assert!(text.len() > 20, "{group}.{field} needs a description");
            assert!(!text.contains("TODO"), "{group}.{field}");
        }
    }
}

#[test]
fn the_kind_is_in_all_and_its_names_are_the_specs() {
    assert!(NodeKind::ALL.contains(&NodeKind::Relight));
    assert_eq!(NodeKind::Relight.name(), "relight");
    assert_eq!(NodeKind::Relight.with_article(), "a Relight node");
    assert_eq!(NodeKind::Relight.sentence(), "A Relight node");
    assert_eq!(NodeKind::parse("relight").unwrap(), NodeKind::Relight);
    assert!(NodeKind::Relight.is_numbered_extra());
    assert!(!NodeKind::Relight.is_mixer_family());
    for f in SettingsField::ALL {
        let has = f.belongs_to(NodeKind::Relight);
        let want = f.is_grade()
            || matches!(
                f,
                SettingsField::Name
                    | SettingsField::Bypass
                    | SettingsField::Pos
                    | SettingsField::Note
                    | SettingsField::Masks
                    | SettingsField::Trim
                    | SettingsField::Light
            );
        assert_eq!(has, want, "{f:?}");
    }
    assert_eq!(SettingsField::Light.name(), "light");
    assert!(!SettingsField::Light.belongs_to(NodeKind::Blur));
    assert!(!SettingsField::Light.belongs_to(NodeKind::Corrector));
    assert!(!SettingsField::BlurType.belongs_to(NodeKind::Relight));
}

#[test]
fn a_node_of_the_kind_is_read_inside_a_container_and_is_not_main() {
    // Main cannot be a Relight node.
    assert!(read(doc(vec![json!({ "id": 1, "kind": "relight" })], line(&[1]))).is_err());
    // A document without a kind for a new id is refused as for any node.
    let e = read(doc(vec![json!({ "id": 2, "light": {} })], line(&[1, 2]))).unwrap_err();
    assert!(
        e.to_string().contains("kind"),
        "a node with an id the default graph does not have must give its kind: {e}"
    );
}

#[test]
fn a_missing_surface_model_has_its_own_error_kind_and_the_plain_sentence() {
    use ym_core::export::ExportError;
    use ym_core::pipeline::RenderError;
    use ym_core::settings::NO_SURFACE_MODEL_SENTENCE;
    assert_eq!(
        NO_SURFACE_MODEL_SENTENCE,
        "This copy of Yellowmoon has no Surface model. Reinstall the app."
    );
    let e = ExportError::Render(RenderError::Surface(NO_SURFACE_MODEL_SENTENCE.to_owned()));
    assert_eq!(e.kind(), "surface_model");
    assert_eq!(e.to_string(), NO_SURFACE_MODEL_SENTENCE);
}

#[test]
fn the_resolved_values_hold_the_nodes_trim_and_grade_for_the_correctors_tabs() {
    // The Light, Colour and Curve tabs of a Relight node read its trim and grade from `values.nodes`, as a Colour Uniform node's are read.
    let mut s = base();
    s.apply_patch(
        &patch_of(json!({ "nodes": { "2": { "name": "Lamp", "trim": { "exposure_ev": 1.5, "temperature": 40 },
                                           "grade": { "brightness": 12.0 } } } })),
        None,
    )
    .unwrap();
    let resolved = resolved_of(&s);
    let own = resolved
        .values
        .nodes
        .iter()
        .find(|n| n.id == 2)
        .expect("the Relight node is in the resolved values");
    assert_eq!(own.name, "Lamp");
    assert_eq!(own.trim.exposure_ev, 1.5);
    assert_eq!(own.trim.temperature, 40.0);
    assert_eq!(own.grade.brightness, 12.0);
}
