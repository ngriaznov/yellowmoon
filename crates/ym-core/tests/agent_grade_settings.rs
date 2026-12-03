//! The Reference Grade container's settings (`docs/35-agent-reference-grade.md` sections 2 and 11): the kind, its fields and defaults,
//! `note` on every numbered node, the inner graph and its checks with their sentences, the recursive patch, undo (`between`), Copy and
//! Paste, and the form the document is written in.
#![allow(clippy::field_reassign_with_default)]

mod common;

use common::{Layout, Scene, estimates_of_file, light};
use ym_core::session::PhotoId;
use ym_core::settings::ResolvedSettings;

use serde_json::{Value, json};
use ym_core::settings::{
    DevelopSettings, FieldRef, NodeId, NodeKind, NodePatch, SettingsError, SettingsField,
    SettingsPatch,
};
use ym_looks::library::LookId;

fn id(n: u32) -> NodeId {
    NodeId::Corrector(n)
}

fn link(from: Value, fp: &str, to: Value, tp: &str) -> Value {
    json!({ "from": { "node": from, "port": fp }, "to": { "node": to, "port": tp } })
}

fn read(doc: Value) -> Result<(DevelopSettings, Vec<FieldRef>), SettingsError> {
    DevelopSettings::from_value(doc, &LookId::neutral())
}

fn text_of<T>(r: Result<T, SettingsError>) -> String {
    match r {
        Ok(_) => panic!("expected an error"),
        Err(e) => e.to_string(),
    }
}

fn patch_of(v: Value) -> SettingsPatch {
    serde_json::from_value(v).expect("a patch")
}

/// The example of `docs/35` section 2.1, linked Input → Main → Reference Grade → Output.
fn example() -> Value {
    json!({ "nodes": {
      "items": [
        { "id": 4, "kind": "agent_grade", "name": "Reference Grade", "bypass": false, "pos": [3, 0],
          "strength": 1,
          "summary": "A warm, low-key look with crushed blacks and muted greens; faces kept warm.",
          "graph": {
            "items": [
              { "id": "input" },
              { "id": 1, "kind": "corrector", "name": "Global look",
                "note": "Warm the frame and lower its key to the reference's.",
                "trim": { "exposure_ev": -0.6, "temperature": 40 } },
              { "id": 2, "kind": "corrector", "name": "People",
                "note": "Keep both faces warm and a little lighter than the frame.",
                "trim": { "exposure_ev": 0.2 },
                "masks": { "items": [ { "kind": "object", "box": [0.12, 0.10, 0.40, 1.0],
                  "points": [[0.2, 0.15, true]], "feather": 0.01, "refine": 0.6 } ] } },
              { "id": "output" }
            ],
            "links": [
              link(json!("input"), "picture", json!(1), "picture"),
              link(json!(1), "picture", json!(2), "picture"),
              link(json!(2), "picture", json!("output"), "picture")
            ] } }
      ],
      "links": [
        link(json!("input"), "picture", json!(1), "picture"),
        link(json!(1), "picture", json!(4), "picture"),
        link(json!(4), "picture", json!("output"), "picture")
      ] } })
}

#[test]
fn the_example_of_the_spec_reads_and_writes_back_the_same() {
    let (s, clamped) = read(example()).expect("reads");
    assert!(clamped.is_empty());
    let node = s.nodes.agent_grade(4).expect("the container");
    assert_eq!(node.name, "Reference Grade");
    assert!((node.strength - 1.0).abs() < f64::EPSILON);
    assert_eq!(node.graph.numbered().len(), 2);
    assert_eq!(s.nodes.kind_of(id(4)), Some(NodeKind::AgentGrade));
    assert_eq!(
        node.graph.corrector(1).expect("inner 1").note,
        "Warm the frame and lower its key to the reference's."
    );
    // Inner node 1 is an ordinary corrector: a manual 0 everywhere, not Main's Auto.
    assert!(
        !node
            .graph
            .corrector(1)
            .expect("inner 1")
            .grade
            .contrast
            .is_auto()
    );
    // It writes back to a document that reads to the same settings.
    let written = serde_json::to_value(&s.nodes).expect("writes");
    let (back, _) = read(json!({ "nodes": written })).expect("reads again");
    assert_eq!(back, s);
    let again = serde_json::to_value(&back.nodes).expect("writes");
    assert_eq!(
        serde_json::to_string(&again).expect("text"),
        serde_json::to_string(&serde_json::to_value(&s.nodes).expect("writes")).expect("text")
    );
}

#[test]
fn a_document_without_the_new_things_is_written_as_before() {
    let (s, _) = DevelopSettings::from_value(json!({}), &LookId::neutral()).expect("default");
    let text = serde_json::to_string(&s.nodes).expect("writes");
    assert!(!text.contains("note"), "{text}");
    assert!(!text.contains("agent_grade"), "{text}");
    assert!(!text.contains("summary"), "{text}");
}

#[test]
fn a_container_at_its_defaults_is_written_without_its_optional_fields() {
    let (s, _) = read(json!({ "nodes": { "items": [
        { "id": 2, "kind": "agent_grade" } ],
        "links": [
        link(json!("input"), "picture", json!(1), "picture"),
        link(json!(1), "picture", json!(2), "picture"),
        link(json!(2), "picture", json!("output"), "picture") ] } }))
    .expect("reads");
    let node = s.nodes.agent_grade(2).expect("node");
    assert_eq!(node.name, "Reference Grade");
    assert!(node.graph.is_default_inner());
    let written = serde_json::to_value(&s.nodes).expect("writes");
    let items = written["items"].as_array().expect("items");
    let item = items.iter().find(|i| i["id"] == json!(2)).expect("item");
    assert_eq!(item["kind"], json!("agent_grade"));
    assert!(item.get("graph").is_none(), "{item}");
    assert!(item.get("summary").is_none(), "{item}");
    assert!(item.get("note").is_none(), "{item}");
    assert_eq!(item["strength"], json!(1.0));
}

#[test]
fn a_note_is_on_every_numbered_kind_and_is_cut_at_240_characters() {
    let long = "x".repeat(300);
    for kind in [
        "corrector",
        "film",
        "face_refinement",
        "color_uniform",
        "blur",
        "parallel",
        "layer",
        "splitter",
        "combiner",
        "agent_grade",
    ] {
        let doc = json!({ "nodes": { "items": [
            { "id": 2, "kind": kind, "note": long } ],
            "links": [ link(json!("input"), "picture", json!(1), "picture"),
                       link(json!(1), "picture", json!("output"), "picture") ] } });
        let (s, _) = read(doc).unwrap_or_else(|e| panic!("{kind}: {e}"));
        assert_eq!(s.nodes.note_of(2).map(str::len), Some(240), "{kind}");
    }
    // Main has one too, and the Input and the Output do not.
    let (s, _) =
        read(json!({ "nodes": { "items": [ { "id": 1, "note": "the base" } ] } })).expect("main");
    assert_eq!(s.nodes.note_of(1), Some("the base"));
    let text = text_of(read(
        json!({ "nodes": { "items": [ { "id": "input", "note": "x" } ] } }),
    ));
    assert!(text.contains("note"), "{text}");
}

#[test]
fn the_inner_graph_has_its_own_ids_and_no_main() {
    // Inner id 1 is an ordinary corrector and may be removed.
    let (mut s, _) = read(example()).expect("reads");
    let p = patch_of(json!({ "nodes": { "4": { "graph": {
        "remove": [1],
        "links": [ link(json!("input"), "picture", json!(2), "picture"),
                   link(json!(2), "picture", json!("output"), "picture") ] } } } }));
    let report = s.apply_patch(&p, None).expect("applies");
    assert!(
        report
            .changed
            .contains(&FieldRef::new(id(4), SettingsField::Graph))
    );
    assert!(
        s.nodes
            .agent_grade(4)
            .expect("node")
            .graph
            .corrector(1)
            .is_none()
    );
    // The photo's Main is untouched.
    assert!(s.nodes.main.grade.contrast.is_auto());
}

#[test]
fn the_inner_rules_have_their_sentences() {
    let with_inner = |inner: Value| {
        read(json!({ "nodes": { "items": [
            { "id": 2, "kind": "agent_grade", "graph": inner } ],
            "links": [ link(json!("input"), "picture", json!(1), "picture"),
                       link(json!(1), "picture", json!(2), "picture"),
                       link(json!(2), "picture", json!("output"), "picture") ] } }))
    };
    // A container inside a container.
    let text = text_of(with_inner(json!({ "items": [
        { "id": 1, "kind": "agent_grade" } ],
        "links": [ link(json!("input"), "picture", json!(1), "picture"),
                   link(json!(1), "picture", json!("output"), "picture") ] })));
    assert_eq!(
        text,
        "A Reference Grade can't hold another Reference Grade."
    );
    // More than 32 nodes.
    let items: Vec<Value> = (1..=33)
        .map(|i| json!({ "id": i, "kind": "corrector" }))
        .collect();
    let text = text_of(with_inner(json!({ "items": items })));
    assert_eq!(text, "A Reference Grade can hold up to 32 nodes.");
    let items: Vec<Value> = (1..=32)
        .map(|i| json!({ "id": i, "kind": "corrector" }))
        .collect();
    assert!(with_inner(json!({ "items": items })).is_ok());
    // The Output needs one picture link.
    let text = text_of(with_inner(json!({ "links": [] })));
    assert_eq!(text, "The output needs one picture link.");
    // A cycle.
    let text = text_of(with_inner(json!({ "items": [
        { "id": 1, "kind": "corrector" }, { "id": 2, "kind": "corrector" } ],
        "links": [ link(json!("input"), "picture", json!(1), "picture"),
                   link(json!(1), "picture", json!(2), "picture"),
                   link(json!(1), "key", json!(2), "key"),
                   link(json!(2), "key", json!(1), "key"),
                   link(json!(2), "picture", json!("output"), "picture") ] })));
    assert!(text.contains("circle") || text.contains("can't"), "{text}");
    // Two links into one input, and an unknown node.
    let text = text_of(with_inner(
        json!({ "items": [ { "id": 1, "kind": "corrector" } ],
        "links": [ link(json!("input"), "picture", json!(1), "picture"),
                   link(json!("input"), "picture", json!(1), "picture"),
                   link(json!(1), "picture", json!("output"), "picture") ] }),
    ));
    assert!(text.contains("An input can have one link"), "{text}");
    let text = text_of(with_inner(json!({ "links": [
        link(json!("input"), "picture", json!(9), "picture"),
        link(json!(9), "picture", json!("output"), "picture") ] })));
    assert!(text.contains("node 9"), "{text}");
    // The inner Input and Output carry no settings.
    let text = text_of(with_inner(json!({ "items": [
        { "id": "input", "exposure": { "kind": "manual", "value": 1 } } ] })));
    assert!(text.contains("exposure"), "{text}");
    // An unknown kind inside.
    let text = text_of(with_inner(
        json!({ "items": [ { "id": 1, "kind": "wobble" } ] }),
    ));
    assert!(text.contains("wobble"), "{text}");
    // A duplicate id.
    let text = text_of(with_inner(json!({ "items": [
        { "id": 1, "kind": "corrector" }, { "id": 1, "kind": "corrector" } ] })));
    assert!(text.contains("Two nodes have the id 1"), "{text}");
}

#[test]
fn the_container_counts_as_one_of_the_64() {
    let mut items: Vec<Value> = (2..=64)
        .map(|i| json!({ "id": i, "kind": "corrector" }))
        .collect();
    items.push(json!({ "id": 65, "kind": "agent_grade" }));
    let text = text_of(read(json!({ "nodes": { "items": items } })));
    assert_eq!(text, "A photo can have up to 64 nodes.");
    // Its 32 inner nodes do not count against the photo.
    let inner: Vec<Value> = (1..=32)
        .map(|i| json!({ "id": i, "kind": "corrector" }))
        .collect();
    let mut items: Vec<Value> = (2..=63)
        .map(|i| json!({ "id": i, "kind": "corrector" }))
        .collect();
    items.push(json!({ "id": 64, "kind": "agent_grade", "graph": { "items": inner } }));
    assert!(read(json!({ "nodes": { "items": items } })).is_ok());
}

#[test]
fn a_patch_that_breaks_an_inner_check_changes_nothing() {
    let (mut s, _) = read(example()).expect("reads");
    let before = s.clone();
    // A cycle inside.
    let p = patch_of(json!({ "nodes": { "4": { "graph": { "links": [
        link(json!("input"), "picture", json!(1), "picture"),
        link(json!(1), "picture", json!(2), "picture"),
        link(json!(2), "key", json!(1), "key"),
        link(json!(1), "key", json!(2), "key"),
        link(json!(2), "picture", json!("output"), "picture") ] } } } }));
    assert!(s.apply_patch(&p, None).is_err());
    assert_eq!(s, before);
    // A container in a container.
    let p = patch_of(json!({ "nodes": { "4": { "graph": { "nodes": {
        "9": { "kind": "agent_grade" } } } } } }));
    let text = text_of(s.apply_patch(&p, None));
    assert_eq!(
        text,
        "A Reference Grade can't hold another Reference Grade."
    );
    assert_eq!(s, before);
    // The 33rd inner node.
    let nodes: serde_json::Map<String, Value> = (3..=40)
        .map(|i| (i.to_string(), json!({ "kind": "corrector" })))
        .collect();
    let p = patch_of(json!({ "nodes": { "4": { "graph": { "nodes": nodes } } } }));
    let text = text_of(s.apply_patch(&p, None));
    assert_eq!(text, "A Reference Grade can hold up to 32 nodes.");
    assert_eq!(s, before);
    // An inner Input takes no setting.
    let p = patch_of(json!({ "nodes": { "4": { "graph": { "nodes": {
        "input": { "note": "x" } } } } } }));
    assert!(s.apply_patch(&p, None).is_err());
    assert_eq!(s, before);
}

#[test]
fn the_recursive_patch_changes_strength_summary_note_and_inner_nodes() {
    let (mut s, _) = read(example()).expect("reads");
    let p = patch_of(json!({ "nodes": { "4": {
        "strength": 0.4,
        "summary": "Cooler.",
        "note": "Mine",
        "graph": { "nodes": {
            "2": { "note": "Lighter faces", "trim": { "exposure_ev": 0.5 } },
            "3": { "kind": "blur", "name": "Soft", "soft": { "radius": 5 } } },
          "links": [ link(json!("input"), "picture", json!(1), "picture"),
                     link(json!(1), "picture", json!(2), "picture"),
                     link(json!(2), "picture", json!(3), "picture"),
                     link(json!(3), "picture", json!("output"), "picture") ] } } } }));
    let report = s.apply_patch(&p, None).expect("applies");
    let node = s.nodes.agent_grade(4).expect("node");
    assert!((node.strength - 0.4).abs() < f64::EPSILON);
    assert_eq!(node.summary, "Cooler.");
    assert_eq!(node.note, "Mine");
    assert_eq!(node.graph.note_of(2), Some("Lighter faces"));
    assert_eq!(node.graph.blur(3).expect("blur").name, "Soft");
    for field in [
        SettingsField::Strength,
        SettingsField::Summary,
        SettingsField::Note,
        SettingsField::Graph,
    ] {
        assert!(
            report.changed.contains(&FieldRef::new(id(4), field)),
            "{field:?}"
        );
    }
    // A strength out of range is clamped and said.
    let p = patch_of(json!({ "nodes": { "4": { "strength": 1.5 } } }));
    let report = s.apply_patch(&p, None).expect("applies");
    assert!((s.nodes.agent_grade(4).expect("node").strength - 1.0).abs() < f64::EPSILON);
    assert!(
        report
            .clamped
            .contains(&FieldRef::new(id(4), SettingsField::Strength))
    );
    // Fields of other kinds are refused with the node's kind.
    let p = patch_of(json!({ "nodes": { "4": { "opacity": 0.5 } } }));
    let text = text_of(s.apply_patch(&p, None));
    assert!(
        text.contains("A Reference Grade node has no field called “opacity”"),
        "{text}"
    );
    let p = patch_of(json!({ "nodes": { "2": { "summary": "x" } } }));
    assert!(s.apply_patch(&p, None).is_err());
}

#[test]
fn a_note_patch_works_on_every_kind_and_re_runs_nothing() {
    let (mut s, _) = read(json!({ "nodes": { "items": [
        { "id": 2, "kind": "film" }, { "id": 3, "kind": "layer" } ],
        "links": [ link(json!("input"), "picture", json!(1), "picture"),
                   link(json!(1), "picture", json!(2), "picture"),
                   link(json!(2), "picture", json!(3), "picture.1"),
                   link(json!(3), "picture", json!("output"), "picture") ] } }))
    .expect("reads");
    let p = patch_of(json!({ "nodes": {
        "1": { "note": "main" }, "2": { "note": "film" }, "3": { "note": "layer" } } }));
    let report = s.apply_patch(&p, None).expect("applies");
    assert_eq!(s.nodes.note_of(1), Some("main"));
    assert_eq!(s.nodes.note_of(2), Some("film"));
    assert_eq!(s.nodes.note_of(3), Some("layer"));
    for n in [1, 2, 3] {
        assert!(
            report
                .changed
                .contains(&FieldRef::new(id(n), SettingsField::Note))
        );
    }
    // Name, note, summary and pos re-run nothing.
    for f in [SettingsField::Note, SettingsField::Summary] {
        assert_eq!(f.group(), None);
    }
    assert_eq!(report.first_group(), None);
}

#[test]
fn undo_goes_back_through_between_and_the_inner_graph() {
    let (from, _) = read(example()).expect("reads");
    let mut to = from.clone();
    let p = patch_of(json!({ "nodes": { "4": {
        "strength": 0.5, "summary": "S",
        "graph": { "remove": [1], "nodes": { "2": { "note": "n" }, "5": { "kind": "film" } },
          "links": [ link(json!("input"), "picture", json!(2), "picture"),
                     link(json!(2), "picture", json!(5), "picture"),
                     link(json!(5), "picture", json!("output"), "picture") ] } } } }));
    to.apply_patch(&p, None).expect("applies");
    // The patch that goes from `from` to `to`, applied to `from`, gives `to`.
    let forth = SettingsPatch::between(&from, &to);
    let mut x = from.clone();
    x.apply_patch(&forth, None).expect("forth");
    assert_eq!(x, to);
    // And back.
    let back = SettingsPatch::between(&to, &from);
    let mut y = to.clone();
    y.apply_patch(&back, None).expect("back");
    assert_eq!(y, from);
    // A container the photo does not have is added whole.
    let (plain, _) = DevelopSettings::from_value(json!({}), &LookId::neutral()).expect("plain");
    let add = SettingsPatch::between(&plain, &from);
    let mut z = plain.clone();
    z.apply_patch(&add, None).expect("added");
    assert_eq!(z, from);
}

#[test]
fn copy_and_paste_carry_a_container_whole_and_leave_object_clicks_behind() {
    let (from, _) = read(example()).expect("reads");
    let resolved = resolved_of(&from);
    let patch = SettingsPatch::copied_from(&resolved);
    let (mut target, _) =
        DevelopSettings::from_value(json!({}), &LookId::neutral()).expect("target");
    target
        .apply_patch(&patch.pasted_onto(&target), None)
        .expect("pasted");
    let got = target.nodes.agent_grade(4).expect("the container arrived");
    assert_eq!(
        got.summary,
        from.nodes.agent_grade(4).expect("node").summary
    );
    assert_eq!(got.graph.numbered().len(), 2);
    assert_eq!(
        got.graph.note_of(2),
        from.nodes.agent_grade(4).expect("node").graph.note_of(2)
    );
    // The inner Object row arrived without its clicks.
    let row = &got.graph.masks_of(2).expect("masks").items[0];
    let text = serde_json::to_string(row).expect("row");
    assert!(!text.contains("0.15"), "{text}");
    assert_eq!(target.nodes.links, from.nodes.links);
}

#[test]
fn a_container_ports_are_a_correctors() {
    use ym_core::settings::{Port, ports_in, ports_out};
    assert_eq!(ports_in(NodeKind::AgentGrade), &[Port::Picture, Port::Key]);
    assert_eq!(ports_out(NodeKind::AgentGrade), &[Port::Picture, Port::Key]);
    assert!(NodeKind::ALL.contains(&NodeKind::AgentGrade));
    assert_eq!(NodeKind::AgentGrade.name(), "agent_grade");
    assert_eq!(
        NodeKind::parse("agent_grade").expect("kind"),
        NodeKind::AgentGrade
    );
    assert!(NodePatch::default().kind.is_none());
}

#[test]
fn the_inner_graph_may_use_the_key_ports_of_its_input_and_output() {
    let (s, _) = read(json!({ "nodes": { "items": [
        { "id": 2, "kind": "agent_grade", "graph": { "items": [
            { "id": 1, "kind": "corrector" } ],
            "links": [ link(json!("input"), "picture", json!(1), "picture"),
                       link(json!("input"), "key", json!(1), "key"),
                       link(json!(1), "picture", json!("output"), "picture"),
                       link(json!(1), "key", json!("output"), "key") ] } } ],
        "links": [ link(json!("input"), "picture", json!(1), "picture"),
                   link(json!(1), "picture", json!(2), "picture"),
                   link(json!(1), "key", json!(2), "key"),
                   link(json!(2), "picture", json!("output"), "picture") ] } }))
    .expect("reads");
    assert_eq!(s.nodes.agent_grade(2).expect("node").graph.links.len(), 4);
    // The photo's own Input has no key to give.
    let text = text_of(read(
        json!({ "nodes": { "items": [ { "id": 2, "kind": "corrector" } ],
        "links": [ link(json!("input"), "picture", json!(1), "picture"),
                   link(json!("input"), "key", json!(2), "key"),
                   link(json!(1), "picture", json!("output"), "picture") ] } }),
    ));
    assert!(text.contains("key"), "{text}");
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
fn the_schema_validates_a_container_and_refuses_what_the_core_refuses() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("schema/settings.schema.json");
    let schema: Value =
        serde_json::from_str(&std::fs::read_to_string(root).expect("schema")).expect("json");
    let v = jsonschema::validator_for(&schema).expect("a schema");
    // The example as given and as the core writes it.
    assert!(
        v.is_valid(&example()),
        "{:?}",
        v.iter_errors(&example())
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
    );
    let (s, _) = read(example()).expect("reads");
    let written = serde_json::to_value(&s).expect("writes");
    let problems: Vec<String> = v.iter_errors(&written).map(|e| e.to_string()).collect();
    assert!(problems.is_empty(), "{problems:?}");
    // A note is allowed on a node of every kind that has one; too long a note is refused.
    let mut with_note = example();
    with_note["nodes"]["items"][0]["note"] = json!("why");
    assert!(v.is_valid(&with_note));
    with_note["nodes"]["items"][0]["note"] = json!("x".repeat(241));
    assert!(!v.is_valid(&with_note));
    // What the core refuses inside, the schema does too.
    for edit in [
        |d: &mut Value| d["nodes"]["items"][0]["graph"]["items"][1]["kind"] = json!("agent_grade"),
        |d: &mut Value| d["nodes"]["items"][0]["graph"]["items"][1]["kind"] = json!("outside"),
        |d: &mut Value| d["nodes"]["items"][0]["graph"]["items"][0]["exposure"] = json!({}),
        |d: &mut Value| d["nodes"]["items"][0]["strength"] = json!(1.5),
        |d: &mut Value| d["nodes"]["items"][0]["summary"] = json!("x".repeat(241)),
        |d: &mut Value| d["nodes"]["items"][0]["wobble"] = json!(1),
        |d: &mut Value| d["nodes"]["items"][0]["graph"]["extra"] = json!(1),
    ] {
        let mut d = example();
        edit(&mut d);
        assert!(!v.is_valid(&d), "{d}");
    }
}
