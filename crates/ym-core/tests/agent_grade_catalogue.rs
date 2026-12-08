//! The catalogue the Reference Grade agent reads (`docs/35` sections 6.5 and 13, the Catalogue row): every example
//! of the generated catalogue passes the core's checks, only the kinds and mask kinds this machine can make appear,
//! and a kind added to the schema appears with no other change. Also the shipped brief, additions and tables.

use serde_json::{Value, json};
use ym_core::agent_grade::{
    Availability, SETTINGS_SCHEMA, Tables, brief, catalogue_additions, catalogue_for, generate,
    tables_text, version_older,
};
use ym_core::settings::{DevelopSettings, MaskKind, MaskSupport};
use ym_core::version::PIPELINE_VERSION;
use ym_looks::library::LookId;

fn schema() -> Value {
    serde_json::from_str(SETTINGS_SCHEMA).expect("the schema is JSON")
}

/// The photo's graph with Main, the container after it and the example inside.
fn photo_with(inner: &Value) -> Value {
    json!({ "nodes": {
        "items": [ { "id": 2, "kind": "agent_grade", "graph": inner } ],
        "links": [
            { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
            { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
            { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
        ] } })
}

fn read(doc: Value) -> Result<(), String> {
    DevelopSettings::from_value(doc, &LookId::neutral())
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// A machine that can make every kind (the Mac with every model).
fn everything() -> Availability {
    Availability::everything()
}

#[test]
fn every_example_passes_the_cores_checks() {
    let c = catalogue_for(&everything()).expect("the catalogue");
    assert!(c.examples.len() > 25, "{} examples", c.examples.len());
    let mut failed = Vec::new();
    for e in &c.examples {
        if let Err(why) = read(photo_with(&e.graph)) {
            failed.push(format!("{}: {why}", e.name));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

#[test]
fn every_kind_the_core_can_make_has_an_example_and_a_section() {
    let c = catalogue_for(&everything()).expect("the catalogue");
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
    ] {
        assert!(c.node_kinds.iter().any(|k| k == kind), "{kind}");
        assert!(
            c.text.contains(&format!("### {kind}\n")),
            "no section for {kind}"
        );
    }
    for kind in MaskKind::ALL {
        assert!(
            c.mask_kinds.iter().any(|k| k == kind.name()),
            "the schema has no mask row for {}",
            kind.name()
        );
        assert!(
            c.examples
                .iter()
                .any(|e| e.name == format!("mask:{}", kind.name())),
            "no example for {}",
            kind.name()
        );
    }
    // The container itself, the Input and the Output are not nodes to build.
    for kind in ["agent_grade", "input", "output"] {
        assert!(!c.node_kinds.iter().any(|k| k == kind), "{kind}");
        assert!(!c.text.contains(&format!("### {kind}\n")), "{kind}");
    }
    assert!(!c.text.contains("agent_grade"), "no nesting is offered");
}

#[test]
fn only_what_this_machine_can_make_appears() {
    // A Linux computer with the SAM weights and no depth weights, and no face models.
    let masks = MaskSupport::new(true, MaskSupport::bare().vision);
    let a = Availability::of_machine(false, masks);
    let c = catalogue_for(&a).expect("the catalogue");
    assert!(!c.node_kinds.iter().any(|k| k == "face_refinement"));
    for gone in ["subject", "people", "depth"] {
        assert!(!c.mask_kinds.iter().any(|k| k == gone), "{gone}");
        assert!(!c.examples.iter().any(|e| e.name == format!("mask:{gone}")));
        assert!(
            !c.text.contains(&format!("`{gone}`\n")),
            "{gone} is described"
        );
    }
    assert!(
        !c.text.contains("face_refinement"),
        "Face Refinement is described"
    );
    assert!(
        !c.text.contains("Face Refinement"),
        "Face Refinement is described"
    );
    assert!(
        !c.text.contains("Apple Vision"),
        "Apple Vision is described"
    );
    assert!(c.mask_kinds.iter().any(|k| k == "object"));
    assert!(c.mask_kinds.iter().any(|k| k == "linear"));
    // Without the SAM weights Object goes too.
    let c =
        catalogue_for(&Availability::of_machine(true, MaskSupport::bare())).expect("the catalogue");
    assert!(!c.mask_kinds.iter().any(|k| k == "object"));
    assert!(c.node_kinds.iter().any(|k| k == "face_refinement"));
    // Every example that remains still passes, and the object example no longer sits in a field shape.
    for e in &c.examples {
        assert!(read(photo_with(&e.graph)).is_ok(), "{}", e.name);
        assert!(
            !e.name.contains("Object mask"),
            "an Object shape is offered without Object: {}",
            e.name
        );
    }
}

#[test]
fn a_kind_added_to_the_schema_appears_with_no_other_change() {
    let mut s = schema();
    // A new node kind and a new mask kind, as a person adding them to the schema would write them.
    s["$defs"]["zap_node"] = json!({
        "description": "A Zap node: zaps the picture.",
        "type": "object",
        "additionalProperties": false,
        "required": ["id", "kind"],
        "properties": {
            "id": { "type": "integer", "minimum": 2, "maximum": 2147483647 },
            "kind": { "const": "zap" },
            "name": { "type": "string", "default": "Zap" },
            "power": { "description": "How hard, in stops.", "type": "number", "minimum": 0, "maximum": 8, "default": 1 }
        }
    });
    s["$defs"]["nodes"]["properties"]["items"]["items"]["oneOf"]
        .as_array_mut()
        .expect("options")
        .push(json!({ "$ref": "#/$defs/zap_node" }));
    s["$defs"]["mask_zip"] = json!({
        "description": "Zip: selects the zipped part.",
        "type": "object",
        "required": ["kind"],
        "properties": {
            "kind": { "const": "zip" },
            "tightness": { "description": "0 to 1.", "type": "number", "minimum": 0, "maximum": 1, "default": 0.5 }
        }
    });
    s["$defs"]["mask"]["oneOf"]
        .as_array_mut()
        .expect("options")
        .push(json!({ "$ref": "#/$defs/mask_zip" }));

    let c = generate(&s, catalogue_additions(), &everything()).expect("the catalogue");
    assert!(c.node_kinds.iter().any(|k| k == "zap"));
    assert!(c.mask_kinds.iter().any(|k| k == "zip"));
    assert!(c.text.contains("### zap\n"), "no section for the new kind");
    assert!(
        c.text
            .contains("- `power`: number 0..8 (default 1) — How hard, in stops.")
    );
    assert!(c.text.contains("### mask row `zip`"));
    let node = c
        .examples
        .iter()
        .find(|e| e.name == "node:zap")
        .expect("an example of the new kind");
    assert_eq!(node.graph["items"][1]["kind"], "zap");
    let row = c
        .examples
        .iter()
        .find(|e| e.name == "mask:zip")
        .expect("an example of the new mask kind");
    assert_eq!(row.graph["items"][1]["masks"]["items"][0]["kind"], "zip");
    // And a machine that lacks it does not get it.
    let b = generate(
        &s,
        "",
        &everything()
            .without_node_kind("zap")
            .without_mask_kind("zip"),
    )
    .expect("the catalogue");
    assert!(!b.text.contains("zap") && !b.text.contains("Zap"));
    assert!(!b.text.contains("zip") && !b.text.contains("Zip"));
}

#[test]
fn the_generator_is_a_function_of_its_inputs() {
    let a = catalogue_for(&everything()).expect("the catalogue");
    let b = catalogue_for(&everything()).expect("the catalogue");
    assert_eq!(a.text, b.text);
    assert_eq!(a.examples, b.examples);
}

#[test]
fn the_catalogue_is_product_text() {
    let c = catalogue_for(&everything()).expect("the catalogue");
    // Nothing about the program's own documents, tasks or files, and no names of the other brand.
    for bad in [
        "docs/",
        "BL-0",
        "S-11",
        "ARRI",
        "ALEXA",
        "Alexa",
        "Arri",
        "research/",
        "tools/",
    ] {
        assert!(!c.text.contains(bad), "the catalogue says {bad:?}");
    }
    // The units the proof of concept found missing are said where the field is.
    for must in [
        "fraction of the photo's long edge",
        "LogC4 code value",
        "NODE hue",
        "Fraction",
    ] {
        let _ = must;
    }
    assert!(
        c.text
            .contains("Softness of the edge as a fraction of the photo's long edge")
    );
    assert!(
        c.text
            .contains("LogC4 code value (0 to 1) of the luma of the node's input picture")
    );
    assert!(c.text.contains("the NODE hue"));
    assert!(c.text.contains("The hue pull is full up to 90 degrees"));
    // Its size is bounded: the catalogue goes with every round.
    assert!(c.text.len() < 60_000, "{} characters", c.text.len());
}

#[test]
fn the_brief_and_additions_are_ours_and_say_what_the_owner_decided() {
    let b = brief();
    for bad in [
        "ARRI",
        "ALEXA",
        "Alexa",
        "$K",
        "$RG_WORK",
        "render.sh",
        "python",
        "gaps.py",
        "shell toolkit",
    ] {
        assert!(!b.contains(bad), "the brief says {bad:?}");
        assert!(
            !catalogue_additions().contains(bad),
            "the additions say {bad:?}"
        );
    }
    // Skin keeps a natural minimum under a near-colourless reference; faces go grey only for a black-and-white one.
    assert!(b.contains("natural minimum"));
    assert!(b.contains("black-and-white"));
    // The answer's fields of docs/35 section 5.3.
    for field in [
        "`look`",
        "`changed`",
        "`graph`",
        "`notes`",
        "`regions`",
        "`done`",
        "`reasons`",
    ] {
        assert!(b.contains(field), "{field}");
    }
    assert!(b.contains("600 characters") && b.contains("240 characters"));
    // The person's edits stand unless they make a gap worse.
    assert!(b.contains("Their edits stand"));
}

#[test]
fn the_tables_carry_the_current_pipeline_version() {
    let t = Tables::builtin().expect("the shipped tables parse");
    assert!(
        t.is_current(),
        "effects.json is {} and hue_map.json is {}; the pipeline is {PIPELINE_VERSION}: run tools/agent-grade/calibrate again (docs/35 section 16, decision 45)",
        t.effects.pipeline_version,
        t.hue_map.pipeline_version
    );
    assert!(!version_older(PIPELINE_VERSION, PIPELINE_VERSION));
    assert!(version_older("0.17.0", "0.18.0"));
    assert!(version_older("0.9.9", "0.10.0"));
    assert!(!version_older("0.18.1", "0.18.0"));
    assert!(version_older("nonsense", "0.18.0"));
}

#[test]
fn the_tables_read_as_text_and_the_hue_map_turns_both_ways() {
    let text = tables_text().expect("text");
    assert!(text.contains("# Control strengths and hue map"));
    assert!(text.contains("## Hue map"));
    let t = Tables::builtin().expect("tables");
    assert!(!t.effects.controls.is_empty(), "no control is measured");
    for c in &t.effects.controls {
        assert!(text.contains(&c.control), "{}", c.control);
    }
    let h = &t.hue_map;
    // At every row of the table the two directions agree, and in between they come back to where they began.
    for (n, d) in h.node_hue.iter().zip(&h.display_hue) {
        assert!((h.node_to_display(*n) - d).abs() < 1e-6, "{n}");
        let back = h.display_to_node(*d);
        let diff = (back - n + 540.0).rem_euclid(360.0) - 180.0;
        assert!(diff.abs() < 1e-6, "{n} -> {d} -> {back}");
    }
    for node in [5.0, 44.0, 101.0, 199.0, 275.0, 351.0] {
        let shown = h.node_to_display(node);
        let back = h.display_to_node(shown);
        let diff = (back - node + 540.0).rem_euclid(360.0) - 180.0;
        assert!(diff.abs() < 0.5, "{node} -> {shown} -> {back}");
    }
}

#[test]
fn a_table_that_is_not_a_table_is_refused() {
    let t = Tables::builtin().expect("tables");
    let mut bad = serde_json::to_value(&t.hue_map).expect("json");
    bad["display_hue"] = json!([1.0]);
    assert!(Tables::parse(ym_core::agent_grade::EFFECTS_JSON, &bad.to_string()).is_err());
    assert!(Tables::parse("{}", ym_core::agent_grade::HUE_MAP_JSON).is_err());
}

/// Prints the catalogue for a look (`cargo test -p ym-core --test agent_grade_catalogue print_ -- --ignored --nocapture`).
#[test]
#[ignore = "prints the catalogue"]
fn print_the_catalogue() {
    let c = catalogue_for(&everything()).expect("the catalogue");
    println!("{}", c.text);
    println!(
        "--- {} characters, {} examples",
        c.text.len(),
        c.examples.len()
    );
}

/// The first sentence of the text after `from`, to the end of its line.
fn after<'a>(text: &'a str, from: &str) -> &'a str {
    let i = text.find(from).unwrap_or_else(|| panic!("no {from:?}"));
    text[i..].lines().next().expect("a line")
}

#[test]
fn the_brief_orders_the_masks_people_then_subject_then_object_and_brush_last() {
    let b = brief();
    let at = |needle: &str| b.find(needle).unwrap_or_else(|| panic!("no {needle:?}"));
    let choosing = at("## Choosing a mask");
    assert!(choosing < at("## A person is always one selection"));
    // People first, then Subject, then Object, then the gradients, and Brush last.
    let order = [
        "a People row, whenever the catalogue lists one",
        "a Subject row when the catalogue lists one",
        "**Other objects**",
        "Linear and Radial rows are gradients",
        "A Brush row is the last choice.",
    ];
    let mut last = choosing;
    for needle in order {
        let i = at(needle);
        assert!(i > last, "{needle:?} is out of order");
        last = i;
    }
    assert!(b.contains("One People row selects every person at once"));
    assert!(b.contains("one Object row per person"));
    assert!(b.contains("never make or trim the outline") || b.contains("never make or trim"));
    assert!(!b.contains("refuses") && !b.contains("Never a Brush"));
    assert!(b.contains("Never select a whole person, subject or object with a Brush row"));
    assert!(b.contains("A Brush row the person added stays as it is"));
    assert!(b.contains("`refine`, `grow`, `feather`"));
    // The old rule that sent every person to an Object row is gone.
    assert!(!b.contains("Several people: one row per person."));
}

#[test]
fn the_box_and_the_points_of_one_element_go_in_one_object_row() {
    let b = brief();
    let at = |needle: &str| b.find(needle).unwrap_or_else(|| panic!("no {needle:?}"));
    // The rule sits in "Choosing a mask", after the Object rows and before the gradients, so the order of AG-13 holds.
    let rule = at("One Object row holds the box AND its points together");
    assert!(rule > at("**Other objects**") && rule < at("Linear and Radial rows are gradients"));
    assert!(b.contains(
        "Never split one element into a row with the box and a second row with the points"
    ));
    assert!(b.contains("two separate selections that only add up"));
    // A People row that finds nobody is said, and the agent then uses one Object row per person.
    assert!(b.contains("Vision found no person"));
    let c = catalogue_for(&everything()).expect("the catalogue");
    assert!(c.text.contains("go in ONE Object row, never in two"));
}

#[test]
fn a_machine_with_people_and_subject_lists_them_with_examples_and_lists_brush_too() {
    let c = catalogue_for(&everything()).expect("the catalogue");
    for kind in ["people", "subject"] {
        assert!(c.mask_kinds.iter().any(|k| k == kind), "{kind}");
        assert!(c.text.contains(&format!("### mask row `{kind}`")), "{kind}");
        assert!(
            c.examples.iter().any(|e| e.name == format!("mask:{kind}")),
            "{kind}"
        );
    }
    // Brush stays in the catalogue on every machine: the last choice, after the detectors.
    assert!(c.mask_kinds.iter().any(|k| k == "brush"));
    assert!(c.text.contains("### mask row `brush`"));
    assert!(c.examples.iter().any(|e| e.name == "mask:brush"));
    // The additions: what People and Subject select, no points, the fields, an example of each.
    for must in [
        "find their selection themselves and need no points",
        "`feather`, `grow` and `refine`",
        "{\"kind\":\"people\",\"feather\":0.01,\"grow\":0,\"refine\":0.6}",
        "{\"kind\":\"subject\",\"feather\":0.01,\"grow\":0,\"refine\":0.6}",
        "The mask picture shows exactly what they found",
        "**Brush rows are the last choice.**",
    ] {
        assert!(c.text.contains(must), "{must:?}");
    }
    // The example answer's People node uses a People row.
    let at = c
        .text
        .find("**The shape of a whole answer.**")
        .expect("the answer");
    let answer = &c.text[at..at + 1600];
    assert!(answer.contains("\"kind\": \"people\""), "{answer}");
    assert!(!answer.contains("\"kind\": \"object\""), "{answer}");
    assert!(after(&c.text, "The People node uses a People row").contains("Object row"));
    // No marker of the generator reaches the agent.
    assert!(!c.text.contains("<!--"));
}

#[test]
fn a_machine_without_people_and_subject_is_told_to_use_object_rows_and_not_told_about_them() {
    // The Linux availability: the SAM weights, and no Vision.
    let masks = MaskSupport::new(true, MaskSupport::bare().vision);
    let c = catalogue_for(&Availability::of_machine(true, masks)).expect("the catalogue");
    assert!(!c.mask_kinds.iter().any(|k| k == "people" || k == "subject"));
    assert!(!c.text.contains("find their selection themselves"));
    assert!(!c.text.contains("A People row finds"));
    assert!(!c.text.contains("A Subject row finds"));
    assert!(!c.text.contains("\"kind\":\"people\""));
    assert!(!c.text.contains("\"kind\": \"people\""));
    assert!(
        c.text
            .contains("This computer has no People row, so the People node uses an Object row")
    );
    let at = c
        .text
        .find("**The shape of a whole answer.**")
        .expect("the answer");
    assert!(c.text[at..at + 1600].contains("\"kind\": \"object\""));
    assert!(c.mask_kinds.iter().any(|k| k == "brush"));
    assert!(c.text.contains("**Brush rows are the last choice.**"));
    assert!(!c.text.contains("<!--"));
    // Only Vision's People: its entry is there, Subject's is not.
    let people_only = Availability::everything().without_mask_kind("subject");
    let c = catalogue_for(&people_only).expect("the catalogue");
    assert!(c.text.contains("A People row finds every person itself"));
    assert!(!c.text.contains("A Subject row finds"));
    assert!(!c.text.contains("\"kind\":\"subject\""));
}

#[test]
fn the_catalogue_does_not_offer_relight() {
    // On a machine that can make everything, the agent is still not given the node (`docs/36` section 6.6).
    let c = catalogue_for(&everything()).expect("the catalogue");
    assert!(!c.node_kinds.iter().any(|k| k == "relight"));
    assert!(!c.examples.iter().any(|e| e.name.contains("relight")));
    let low = c.text.to_ascii_lowercase();
    assert!(!low.contains("relight"), "the catalogue names Relight");
    // Nor any of the fields only Relight has.
    for only_relight in ["surface", "softness_px", "fill", "occlusion"] {
        let hit = low
            .lines()
            .find(|l| l.starts_with("- `") && l.contains(&format!("`{only_relight}`")));
        assert!(hit.is_none(), "a Relight field appears: {hit:?}");
    }
    // The schema still has the kind: the exclusion is the catalogue's, and one line unlocks it.
    assert!(
        schema()["$defs"]["relight_node"].is_object(),
        "the schema has Relight"
    );
}

#[test]
fn a_graph_the_agent_proposes_with_relight_is_still_a_graph_the_core_reads() {
    // The core reads Relight inside a container (a person may add it by hand); the refusal is the service's, so that
    // a person's own work is never refused. `ym-agents` tests that sentence.
    let inner = json!({
        "items": [ { "id": "input" }, { "id": 1, "kind": "relight" }, { "id": "output" } ],
        "links": [
            { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
            { "from": { "node": 1, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
        ] });
    assert!(read(photo_with(&inner)).is_ok());
    assert!(ym_core::agent_grade::is_not_offered("relight"));
    assert!(!ym_core::agent_grade::is_not_offered("corrector"));
}

#[test]
fn the_relight_descriptions_are_product_text_the_day_the_node_is_offered() {
    // Rename the kind so the exclusion no longer matches: this is the text the agent would read after the owner's yes.
    let mut s = schema();
    for def in ["relight_node", "inner_relight_node"] {
        if s["$defs"][def]["properties"]["kind"]["const"] == "relight" {
            s["$defs"][def]["properties"]["kind"]["const"] = json!("relit");
        }
    }
    let c = generate(&s, "", &everything()).expect("the catalogue");
    assert!(
        c.node_kinds.iter().any(|k| k == "relit"),
        "the renamed kind is not listed"
    );
    for bad in [
        "docs/",
        "BL-0",
        "S-11",
        "RL-",
        "ARRI",
        "ALEXA",
        "Alexa",
        "Arri",
        "research/",
        "tools/",
    ] {
        assert!(!c.text.contains(bad), "the Relight text says {bad:?}");
    }
    for must in ["stops", "A Relight node: adds one light to the photo"] {
        assert!(c.text.contains(must), "the Relight text lacks {must:?}");
    }
    // Every description of the Relight types in the schema is a full sentence, none empty.
    for (name, def) in s["$defs"].as_object().expect("defs") {
        if name.contains("relight") {
            let d = def["description"].as_str().unwrap_or("");
            assert!(d.len() > 20, "{name} has no plain description");
        }
    }
}
