//! `docs/10-cli.md` and `ym render --help` are tested against each other and against the code
//! (`docs/23` section 11): the table of *Where the flags land*, the closing paragraph of the help, the
//! example files of *Settings*, the sentence for the form of Yellowmoon 0.1 and the sentences of the `mask` error for
//! Subject and People.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use common::Sandbox;
use predicates::prelude::*;
use serde_json::Value;
use ym_core::settings::{DevelopSettings, OLD_FORM_SENTENCE};
use ym_looks::library::LookId;

fn repo_root() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("the repository")
        .to_path_buf()
}

fn read(path: &str) -> String {
    std::fs::read_to_string(repo_root().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// The flags that set a field of the Input, as `cli.rs` has them.
const INPUT_FLAGS: &[&str] = &[
    "--exposure",
    "--exposure-offset",
    "--wb",
    "--light",
    "--lens",
    "--flares",
    "--edges",
    "--anamorphic",
    "--nr",
    "--sharpen",
    "--rolloff",
    "--no-neural",
    "--no-highlight-recovery",
    "--no-lens",
    "--no-ca",
    "--auto-crop",
];
/// The flags that set a field of Main (node 1).
const MAIN_FLAGS: &[&str] = &[
    "--contrast",
    "--brightness",
    "--highlights",
    "--shadows",
    "--white",
    "--black",
    "--saturation",
];
/// The flags that set a field of the Output.
const OUTPUT_FLAGS: &[&str] = &["--look", "--intensity", "--output-sharpening"];
/// The options that touch no node: the whole graph (`--settings`), the camera profile of the run, the
/// Output and Run groups and the options every command has.
const OTHER_FLAGS: &[&str] = &[
    "--settings",
    "--preset",
    "--recursive",
    "--profile",
    "--format",
    "--quality",
    "--bits",
    "--compression",
    "--colour-space",
    "--color-space",
    "--long-edge",
    "--out",
    "--name",
    "--skip-existing",
    "--overwrite",
    "--jobs",
    "--json",
    "--cpu",
    "--require-gpu",
    "--auto-provider",
    "--apple-auto",
    "--cfa-full",
    "--auto-instructions",
    "--apple-auto-instructions",
    "--quiet",
    "--verbose",
    "--help",
];

fn flags_in(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i + 2 < bytes.len() {
        if bytes[i] == b'-'
            && bytes[i + 1] == b'-'
            && bytes[i + 2].is_ascii_lowercase()
            && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'-'))
        {
            let end = text[i + 2..]
                .find(|c: char| !(c.is_ascii_lowercase() || c == '-'))
                .map_or(text.len(), |n| i + 2 + n);
            out.insert(text[i..end].trim_end_matches('-').to_owned());
            i = end;
        } else {
            i += 1;
        }
    }
    out
}

/// The text of `ym render --help`.
fn help() -> String {
    let sb = Sandbox::new();
    let out = sb.ym().args(["render", "--help"]).assert().success();
    String::from_utf8_lossy(&out.get_output().stdout).into_owned()
}

/// The long options the help lists (the option lines, not the examples or the closing paragraph).
fn help_options(help: &str) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    for line in help.lines() {
        let t = line.trim_start();
        if line.starts_with("  ") && (t.starts_with("--") || t.starts_with('-')) {
            let first = t.split_whitespace().next().unwrap_or("");
            let first = if first.ends_with(',') {
                t.split_whitespace().nth(1).unwrap_or("")
            } else {
                first
            };
            found.extend(flags_in(first));
        }
    }
    found
}

/// The closing paragraph of the help: from "Settings are a graph of nodes." to its end.
fn help_paragraph(help: &str) -> String {
    let start = help
        .find("Settings are a graph of nodes.")
        .expect("the closing paragraph of the help");
    help[start..].trim_end().to_owned()
}

/// The table of *Where the flags land* as `flag -> (node, field)`.
fn doc_table(doc: &str) -> BTreeMap<String, (String, String)> {
    let start = doc
        .find("### Where the flags land")
        .expect("the table of Where the flags land");
    let section = &doc[start..];
    let end = section[4..].find("\n### ").map_or(section.len(), |n| n + 4);
    let mut rows = BTreeMap::new();
    for line in section[..end].lines() {
        if !line.starts_with("| `--") {
            continue;
        }
        let cells: Vec<&str> = line.trim_matches('|').split('|').map(str::trim).collect();
        assert_eq!(cells.len(), 3, "a row of three cells: {line}");
        let node = if cells[1].starts_with("Input") {
            "Input"
        } else if cells[1].starts_with("Main") {
            "Main"
        } else if cells[1].starts_with("Output") {
            "Output"
        } else {
            "the whole graph"
        };
        for flag in flags_in(cells[0]) {
            rows.insert(flag, (node.to_owned(), cells[2].to_owned()));
        }
    }
    rows
}

#[test]
fn the_cli_documentation_and_the_help_agree() {
    let help = help();
    let doc = read("docs/10-cli.md");

    // 1. Every long option of `ym render` is classified: it sets a field of a node or it touches
    //    none. A new flag has to be put in one of the lists, and so in the table.
    let classified: BTreeSet<&str> = INPUT_FLAGS
        .iter()
        .chain(MAIN_FLAGS)
        .chain(OUTPUT_FLAGS)
        .chain(OTHER_FLAGS)
        .copied()
        .collect();
    let listed = help_options(&help);
    assert!(listed.len() > 30, "the help lists the options: {listed:?}");
    for flag in &listed {
        assert!(
            classified.contains(flag.as_str()),
            "{flag} is an option of `ym render` that this test does not know: say which node it sets, and put it in \
             docs/10 (Where the flags land) and in the help's closing paragraph, or list it as an option that sets no node"
        );
    }
    for flag in INPUT_FLAGS.iter().chain(MAIN_FLAGS).chain(OUTPUT_FLAGS) {
        assert!(
            listed.contains(*flag),
            "{flag} is not an option of the help"
        );
    }

    // 2. The table of docs/10 has a row for every settings flag, with its node and a field, and every
    //    row names a real option.
    let table = doc_table(&doc);
    for (flags, node) in [
        (INPUT_FLAGS, "Input"),
        (MAIN_FLAGS, "Main"),
        (OUTPUT_FLAGS, "Output"),
    ] {
        for flag in flags {
            let (found, field) = table
                .get(*flag)
                .unwrap_or_else(|| panic!("{flag} has no row in Where the flags land"));
            assert_eq!(found, node, "{flag} sets a field of the {node}");
            assert!(
                field.contains('`'),
                "{flag} says which field it sets: {field}"
            );
        }
    }
    assert_eq!(table["--settings"].0, "the whole graph");
    for flag in table.keys() {
        assert!(
            listed.contains(flag.as_str()),
            "the table names {flag}, which is not an option of `ym render`"
        );
        assert!(
            INPUT_FLAGS.contains(&flag.as_str())
                || MAIN_FLAGS.contains(&flag.as_str())
                || OUTPUT_FLAGS.contains(&flag.as_str())
                || flag == "--settings",
            "the table has a row for {flag}, which sets no field of a node"
        );
    }

    // 3. The closing paragraph of the help lists the same flags for the Input, Main and the Output, and
    //    docs/10 quotes it word for word.
    let paragraph = help_paragraph(&help);
    assert!(
        doc.contains(&paragraph),
        "docs/10 quotes the help's closing paragraph"
    );
    assert!(
        paragraph.contains(
            "other nodes (correctors, Colour Uniform nodes, Blur nodes, Relight nodes, Object Removal nodes, mixers, splitters and combiners, Face Refinement nodes, and Film nodes whose stocks `ym film list` shows)"
        ),
        "the paragraph names the mixers, splitters and combiners (docs/25 section 6)"
    );
    let list = |opener: &str| -> BTreeSet<String> {
        let at = paragraph
            .find(opener)
            .unwrap_or_else(|| panic!("{opener} in the paragraph"));
        let rest = &paragraph[at + opener.len()..];
        flags_in(&rest[..rest.find(')').expect("a closing bracket")])
    };
    for (opener, flags) in [
        ("the Input (", INPUT_FLAGS),
        ("node 1, Main (", MAIN_FLAGS),
        ("the Output (", OUTPUT_FLAGS),
    ] {
        let want: BTreeSet<String> = flags.iter().map(|f| (*f).to_owned()).collect();
        assert_eq!(list(opener), want, "the paragraph's flags for {opener}");
    }
    // The `--settings` text of the help names the node-first form.
    assert!(help.contains("a graph of nodes (the `ym:Settings` of an export's XMP is one)"));
    // `--json` is a hidden flag: it is in neither the help nor the closing paragraph.
    assert!(!help.contains("--json"), "--json is hidden from the help");
    // The example in the paragraph is a document the core reads.
    let example = paragraph
        .split("for example ")
        .nth(1)
        .and_then(|rest| rest.split("; the `ym:Settings`").next())
        .expect("the example of the paragraph");
    let (s, clamped) =
        DevelopSettings::from_json(example, &LookId::neutral()).expect("the example reads");
    assert!(clamped.is_empty());
    assert_eq!(
        s.main_grade().contrast,
        ym_core::settings::PercentSetting::manual_value(20.0)
    );
}

/// The JSON blocks (` ```json `) of a stretch of a document.
fn json_blocks(section: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut rest = section;
    while let Some(start) = rest.find("```json\n") {
        let body = &rest[start + 8..];
        let end = body.find("```").expect("the end of a block");
        blocks.push(body[..end].to_owned());
        rest = &body[end + 3..];
    }
    blocks
}

#[test]
fn the_settings_example_of_the_readme_is_a_settings_file_the_core_reads() {
    let readme = read("README.md");
    let start = readme.find("## Command line").expect("the section");
    let blocks = json_blocks(&readme[start..]);
    assert_eq!(blocks.len(), 1, "the one example file");
    let value: Value = serde_json::from_str(&blocks[0]).expect("the example is JSON");
    let (settings, clamped) =
        DevelopSettings::from_value(value, &LookId::neutral()).expect("the example reads");
    assert!(clamped.is_empty(), "{clamped:?}");
    assert_eq!(
        settings.nodes.corrector(2).map(|c| c.name.as_str()),
        Some("Sky")
    );
    assert_eq!(
        settings.nodes.corrector(2).map(|c| c.masks.items.len()),
        Some(1)
    );
    assert_eq!(settings.nodes.links.len(), 3);
}

#[test]
fn the_example_files_of_docs_10_are_settings_files_the_core_reads() {
    let doc = read("docs/10-cli.md");
    let start = doc
        .find("### The node-first form")
        .expect("the node-first form");
    let end = doc[start..]
        .find("\n### The help text")
        .map_or(doc.len(), |n| start + n);
    let blocks = json_blocks(&doc[start..end]);
    assert_eq!(
        blocks.len(),
        18,
        "the complete small file, the per-file example, the Brush row, the Object row, the Parallel and the Splitter-and-Combiner examples of docs/25, the Face Refinement example of docs/27, the Colour Uniform example of docs/32, the Blur example of docs/33 and its two Blur the background examples (Depth and Subject), the Relight example of docs/36 and its three examples (a People row, a Depth row and a Spot), the Object Removal example of docs/37 and its Fill example, and the Mask Intersect example of this section"
    );

    // The complete small file: read over the default graph, checked, and written back unchanged.
    let value: Value = serde_json::from_str(&blocks[0]).expect("the example is JSON");
    let (settings, clamped) =
        DevelopSettings::from_value(value, &LookId::neutral()).expect("the example reads");
    assert!(clamped.is_empty(), "{clamped:?}");
    let written = serde_json::to_value(&settings).expect("writes");
    let (again, clamped) =
        DevelopSettings::from_value(written.clone(), &LookId::neutral()).expect("reads again");
    assert!(clamped.is_empty());
    assert_eq!(again, settings, "written back unchanged");
    assert_eq!(serde_json::to_value(&again).expect("writes"), written);
    // What the example says.
    assert_eq!(
        settings.input().exposure,
        ym_core::settings::ExposureSetting::manual_ev(0.3)
    );
    assert_eq!(
        settings.main_grade().contrast,
        ym_core::settings::PercentSetting::manual_value(20.0)
    );
    assert_eq!(
        settings.nodes.corrector(2).map(|c| c.name.as_str()),
        Some("Sky")
    );
    assert_eq!(
        settings.nodes.corrector(2).map(|c| c.masks.items.len()),
        Some(1)
    );
    assert_eq!(settings.output().look_intensity, 80.0);
    assert_eq!(settings.nodes.links.len(), 3);

    // The per-file example: an object keyed by ARW names, each value a document of that form.
    let per_file: Value = serde_json::from_str(&blocks[1]).expect("the per-file example is JSON");
    let map = per_file.as_object().expect("an object");
    assert!(map.len() >= 2);
    for (name, doc) in map {
        assert!(name.to_ascii_lowercase().ends_with(".arw"), "{name}");
        DevelopSettings::from_value(doc.clone(), &LookId::neutral())
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }

    // The Brush row: a row of a corrector's masks that the core reads and can make, with its strokes.
    let row: Value = serde_json::from_str(&blocks[2]).expect("the Brush example is JSON");
    let doc = serde_json::json!({ "nodes": { "items": [
        { "id": 2, "kind": "corrector", "masks": { "items": [row] } }
    ], "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
    ] } });
    let (settings, clamped) =
        DevelopSettings::from_value(doc, &LookId::neutral()).expect("the Brush example reads");
    assert!(clamped.is_empty(), "{clamped:?}");
    let item = &settings.nodes.corrector(2).expect("node 2").masks.items[0];
    let ym_core::settings::MaskShape::Brush(brush) = &item.shape else {
        panic!("the example is a Brush row");
    };
    assert_eq!(brush.strokes.len(), 2);
    assert!(brush.strokes[1].erase && brush.strokes[0].points.len() == 3);
    assert_eq!((brush.grow, brush.feather, brush.refine), (0.2, 0.3, 0.5));
    assert_eq!(
        ym_core::pipeline::unmakeable_mask(&settings),
        None,
        "this version makes a Brush mask"
    );
    // The Object row: its points and its box are what the core reads and `ym` makes the mask from; a copy of Yellowmoon without the
    // model refuses it with the sentence `docs/10` quotes (`ym` and the app write the same bytes, which `parity.rs` shows).
    let row: Value = serde_json::from_str(&blocks[3]).expect("the Object example is JSON");
    let doc = serde_json::json!({ "nodes": { "items": [
        { "id": 2, "kind": "corrector", "masks": { "items": [row] } }
    ], "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
    ] } });
    let (settings, clamped) =
        DevelopSettings::from_value(doc, &LookId::neutral()).expect("the Object example reads");
    assert!(clamped.is_empty(), "{clamped:?}");
    let item = &settings.nodes.corrector(2).expect("node 2").masks.items[0];
    let ym_core::settings::MaskShape::Object(object) = &item.shape else {
        panic!("the example is an Object row");
    };
    assert_eq!(object.points, [(0.52, 0.41, true), (0.6, 0.55, false)]);
    assert_eq!(object.box_, Some([0.4, 0.3, 0.7, 0.6]));
    assert_eq!(
        ym_core::pipeline::unmakeable_mask_with(
            &settings,
            ym_core::settings::MaskSupport::bare().with_object(true)
        ),
        None,
        "this version makes an Object mask where the model is"
    );
    assert_eq!(
        ym_core::pipeline::unmakeable_mask(&settings).as_deref(),
        Some(ym_core::settings::NO_OBJECT_MODEL_SENTENCE),
        "and says so where it is not"
    );
    assert!(
        read("docs/10-cli.md").contains(&format!(
            "\"{}\"",
            ym_core::settings::NO_OBJECT_MODEL_SENTENCE
        )),
        "docs/10 quotes the sentence"
    );
    // The Parallel example of `docs/25` section 2.4: a Parallel of two masked correctors, fed by Main.
    let value: Value = serde_json::from_str(&blocks[4]).expect("the Parallel example is JSON");
    let (settings, clamped) =
        DevelopSettings::from_value(value, &LookId::neutral()).expect("the Parallel example reads");
    assert!(clamped.is_empty(), "{clamped:?}");
    assert_eq!(
        settings
            .nodes
            .kind_of(ym_core::settings::NodeId::Corrector(4)),
        Some(ym_core::settings::NodeKind::Parallel)
    );
    assert_eq!(settings.nodes.node_count(), 4);
    assert_eq!(settings.nodes.links.len(), 6);
    assert!(settings.nodes.links.iter().any(|l| {
        l.to.node == ym_core::settings::NodeId::Corrector(4)
            && l.to.port == ym_core::settings::Port::PictureN(2)
    }));
    let written = serde_json::to_value(&settings).expect("writes");
    let (again, _) = DevelopSettings::from_value(written, &LookId::neutral()).expect("reads again");
    assert_eq!(again, settings, "written back unchanged");
    // The Splitter-and-Combiner example: a Splitter, three correctors and a Combiner.
    let value: Value = serde_json::from_str(&blocks[5]).expect("the trio example is JSON");
    let (settings, clamped) =
        DevelopSettings::from_value(value, &LookId::neutral()).expect("the trio example reads");
    assert!(clamped.is_empty(), "{clamped:?}");
    assert_eq!(
        settings
            .nodes
            .kind_of(ym_core::settings::NodeId::Corrector(2)),
        Some(ym_core::settings::NodeKind::Splitter)
    );
    assert_eq!(
        settings
            .nodes
            .kind_of(ym_core::settings::NodeId::Corrector(6)),
        Some(ym_core::settings::NodeKind::Combiner)
    );
    assert_eq!(settings.nodes.links.len(), 9);
    let written = serde_json::to_value(&settings).expect("writes");
    let (again, _) = DevelopSettings::from_value(written, &LookId::neutral()).expect("reads again");
    assert_eq!(again, settings, "written back unchanged");
    // The Face Refinement example (`docs/27`, S-11a): per-face amounts, the face-number rule and a protected stroke.
    let value: Value =
        serde_json::from_str(&blocks[6]).expect("the Face Refinement example is JSON");
    let (settings, clamped) = DevelopSettings::from_value(value, &LookId::neutral())
        .expect("the Face Refinement example reads");
    assert!(clamped.is_empty(), "{clamped:?}");
    assert_eq!(
        settings
            .nodes
            .kind_of(ym_core::settings::NodeId::Corrector(2)),
        Some(ym_core::settings::NodeKind::FaceRefinement)
    );
    let face = settings.nodes.face_refinement(2).expect("node 2");
    assert!(!face.same_for_all && face.faces.len() == 2 && face.protect.strokes.len() == 1);
    assert_eq!(face.settings_for_face(1).blemish, 45.0);
    assert_eq!(face.settings_for_face(2).teeth_whitening, 40.0);
    // A face past the list takes face 1's.
    assert_eq!(face.settings_for_face(7), face.settings_for_face(1));
    assert_eq!(face.settings_for_face(2).even_skin, 25.0);
    let written = serde_json::to_value(&settings).expect("writes");
    let (again, _) = DevelopSettings::from_value(written, &LookId::neutral()).expect("reads again");
    assert_eq!(again, settings, "written back unchanged");
    // The Colour Uniform example (`docs/32` section 5.1, CU-03): the target, the amounts and the seeded Colour range row.
    let value: Value =
        serde_json::from_str(&blocks[7]).expect("the Colour Uniform example is JSON");
    let (settings, clamped) = DevelopSettings::from_value(value, &LookId::neutral())
        .expect("the Colour Uniform example reads");
    assert!(clamped.is_empty(), "{clamped:?}");
    assert_eq!(
        settings
            .nodes
            .kind_of(ym_core::settings::NodeId::Corrector(2)),
        Some(ym_core::settings::NodeKind::ColorUniform)
    );
    let node = settings.nodes.color_uniform(2).expect("node 2");
    let target = node.target.expect("a target");
    assert_eq!(
        (target.hue_deg, target.saturation, target.lightness_ev),
        (26.0, 9.7, -0.03)
    );
    assert_eq!(
        (
            node.compress.hue,
            node.compress.saturation,
            node.compress.lightness
        ),
        (60.0, 60.0, 0.0)
    );
    assert_eq!(node.masks.items.len(), 1);
    let written = serde_json::to_value(&settings).expect("writes");
    // A node with neither `trim` nor `grade` writes neither (`docs/32` section 12a.3).
    let item = written["nodes"]["items"]
        .as_array()
        .and_then(|a| a.iter().find(|n| n["id"] == 2))
        .expect("node 2 written");
    assert!(
        item.get("trim").is_none() && item.get("grade").is_none(),
        "{item}"
    );
    let (again, _) = DevelopSettings::from_value(written, &LookId::neutral()).expect("reads again");
    assert_eq!(again, settings, "written back unchanged");
    // The graded form the text of `docs/10` describes (`docs/32` section 12a): the same node with `trim` and `grade`.
    let mut graded: Value =
        serde_json::from_str(&blocks[7]).expect("the Colour Uniform example is JSON");
    graded["nodes"]["items"][0]["trim"] = serde_json::json!({ "exposure_ev": 0.5 });
    graded["nodes"]["items"][0]["grade"] = serde_json::json!({
        "contrast": { "kind": "manual", "value": 15 },
        "saturation": { "kind": "manual", "value": -20 },
        "curve": { "luma": [[0, 0], [0.5, 0.55], [1, 1]] } });
    let (graded, clamped) =
        DevelopSettings::from_value(graded, &LookId::neutral()).expect("the graded example reads");
    assert!(clamped.is_empty(), "{clamped:?}");
    let g = graded.nodes.color_uniform(2).expect("node 2");
    assert_eq!(g.trim.exposure_ev, 0.5);
    assert_eq!(g.grade.curve.luma.len(), 3);
    // The Blur example (`docs/33` section 5.1, BL-02): the lens group and a Radial row.
    let value: Value = serde_json::from_str(&blocks[8]).expect("the Blur example is JSON");
    let (settings, clamped) =
        DevelopSettings::from_value(value, &LookId::neutral()).expect("the Blur example reads");
    assert!(clamped.is_empty(), "{clamped:?}");
    assert_eq!(
        settings
            .nodes
            .kind_of(ym_core::settings::NodeId::Corrector(2)),
        Some(ym_core::settings::NodeKind::Blur)
    );
    let node = settings.nodes.blur(2).expect("node 2");
    assert_eq!(node.blur_type, ym_core::settings::BlurType::Lens);
    assert_eq!(
        (
            node.lens.radius,
            node.lens.blades,
            node.lens.rotation_deg,
            node.lens.highlights
        ),
        (50.0, 6, 15.0, 60.0)
    );
    assert!(node.respect_mask_edges);
    assert_eq!(node.masks.items.len(), 1);
    assert!(matches!(
        node.masks.items[0].shape,
        ym_core::settings::MaskShape::Radial(_)
    ));
    let written = serde_json::to_value(&settings).expect("writes");
    let (again, _) = DevelopSettings::from_value(written, &LookId::neutral()).expect("reads again");
    assert_eq!(again, settings, "written back unchanged");
    // The Relight example (`docs/36` section 6.1, RL-04): the whole node and a Radial row, read, checked and written back unchanged;
    // the two examples after it are a Directional node with a People row and a Point node with a Depth row.
    let value: Value = serde_json::from_str(&blocks[11]).expect("the Relight example is JSON");
    let (settings, clamped) =
        DevelopSettings::from_value(value, &LookId::neutral()).expect("the Relight example reads");
    assert!(clamped.is_empty(), "{clamped:?}");
    assert_eq!(
        settings
            .nodes
            .kind_of(ym_core::settings::NodeId::Corrector(2)),
        Some(ym_core::settings::NodeKind::Relight)
    );
    let node = settings.nodes.relight(2).expect("node 2");
    assert_eq!(node.light.light_type, ym_core::settings::LightType::Point);
    assert_eq!(node.light.point.position, [0.30, 0.45]);
    assert_eq!((node.trim.exposure_ev, node.trim.temperature), (1.5, 40.0));
    assert!(matches!(
        node.masks.items[0].shape,
        ym_core::settings::MaskShape::Radial(_)
    ));
    let written = serde_json::to_value(&settings).expect("writes");
    let (again, _) = DevelopSettings::from_value(written, &LookId::neutral()).expect("reads again");
    assert_eq!(again, settings, "written back unchanged");
    for (n, light_type, softness) in [
        (12, ym_core::settings::LightType::Directional, 40.0),
        (13, ym_core::settings::LightType::Point, 30.0),
    ] {
        let value: Value = serde_json::from_str(&blocks[n]).expect("JSON");
        let (settings, clamped) =
            DevelopSettings::from_value(value, &LookId::neutral()).expect("reads");
        assert!(clamped.is_empty(), "{clamped:?}");
        let node = settings.nodes.relight(2).expect("node 2");
        assert_eq!(node.light.light_type, light_type);
        assert_eq!(node.light.softness, softness);
        assert_eq!(node.trim.exposure_ev, 1.0, "the Exposure starts at +1.0");
    }
    // The Spot example (RL-12): the Spot's group as written, a Radial row, the Exposure of 1.5, read with nothing clamped and written
    // back unchanged. `parity.rs` and `parity_gpu.rs` render this node through the app's path and through the binary.
    let value: Value = serde_json::from_str(&blocks[14]).expect("the Spot example is JSON");
    let (settings, clamped) =
        DevelopSettings::from_value(value, &LookId::neutral()).expect("the Spot example reads");
    assert!(clamped.is_empty(), "{clamped:?}");
    let node = settings.nodes.relight(2).expect("node 2");
    assert_eq!(node.light.light_type, ym_core::settings::LightType::Spot);
    assert_eq!(node.light.softness, 30.0);
    assert_eq!(node.light.spot.position, [0.25, 0.2]);
    assert_eq!(node.light.spot.target, [0.6, 0.6]);
    assert_eq!(node.trim.exposure_ev, 1.5);
    assert!(matches!(
        node.masks.items[0].shape,
        ym_core::settings::MaskShape::Radial(_)
    ));
    let written = serde_json::to_value(&settings).expect("writes");
    let (again, _) = DevelopSettings::from_value(written, &LookId::neutral()).expect("reads again");
    assert_eq!(again, settings, "written back unchanged");
    // The Object Removal example (`docs/37` section 6.1, OR-04): a Spot and a Brush with a Heal, read as written (no clamping), the
    // Object grow default not involved, and written back unchanged.
    let value: Value =
        serde_json::from_str(&blocks[15]).expect("the Object Removal example is JSON");
    let (settings, clamped) = DevelopSettings::from_value(value, &LookId::neutral())
        .expect("the Object Removal example reads");
    assert!(clamped.is_empty(), "{clamped:?}");
    assert_eq!(
        settings
            .nodes
            .kind_of(ym_core::settings::NodeId::Corrector(2)),
        Some(ym_core::settings::NodeKind::Removal)
    );
    let node = settings.nodes.removal(2).expect("node 2");
    assert_eq!(node.name, "Object Removal");
    assert_eq!(node.removals.len(), 2);
    assert!(matches!(
        node.removals[0].select,
        ym_core::settings::RemovalSelect::Spot(_)
    ));
    assert_eq!(
        node.removals[1].method,
        ym_core::settings::RemovalMethod::Heal
    );
    assert_eq!(
        node.removals[1].source,
        ym_core::settings::RemovalSource::Offset([0.0, -0.02])
    );
    let written = serde_json::to_value(&settings).expect("writes");
    let (again, _) = DevelopSettings::from_value(written, &LookId::neutral()).expect("reads again");
    assert_eq!(again, settings, "written back unchanged");
    // The Fill example of the same section: a Spot that heals and a Brush that fills, read as written and written back unchanged.
    let value: Value = serde_json::from_str(&blocks[16]).expect("the Fill example is JSON");
    let (settings, clamped) =
        DevelopSettings::from_value(value, &LookId::neutral()).expect("the Fill example reads");
    assert!(clamped.is_empty(), "{clamped:?}");
    let node = settings.nodes.removal(2).expect("node 2");
    assert_eq!(node.removals.len(), 2);
    assert_eq!(
        node.removals[0].method,
        ym_core::settings::RemovalMethod::Heal
    );
    assert_eq!(
        node.removals[1].method,
        ym_core::settings::RemovalMethod::Fill
    );
    assert!(matches!(
        node.removals[1].select,
        ym_core::settings::RemovalSelect::Brush(_)
    ));
    let written = serde_json::to_value(&settings).expect("writes");
    let (again, _) = DevelopSettings::from_value(written, &LookId::neutral()).expect("reads again");
    assert_eq!(again, settings, "written back unchanged");
    // The Mask Intersect example (MI-07): a document the core reads, whose node intersects, written back with the field once.
    let value: Value = serde_json::from_str(&blocks[17]).expect("the Intersect example is JSON");
    let (settings, clamped) =
        DevelopSettings::from_value(value, &LookId::neutral()).expect("the example reads");
    assert!(clamped.is_empty(), "{clamped:?}");
    let masks = &settings.nodes.corrector(2).expect("node 2").masks;
    assert_eq!(masks.combine, ym_core::settings::MaskCombine::Intersect);
    assert_eq!(masks.items.len(), 2);
    assert_eq!(
        serde_json::to_string(&settings)
            .expect("writes")
            .matches("\"combine\":\"intersect\"")
            .count(),
        1
    );
    // The two Blur the background examples (BL-10): a Lens node with an inverted Depth row and with an inverted Subject row, read
    // as written (the rows' own fields, no clamping), and written back unchanged.
    for (index, kind) in [(9, "depth"), (10, "subject")] {
        let value: Value = serde_json::from_str(&blocks[index]).expect("the example is JSON");
        assert_eq!(
            value["nodes"]["items"][0]["masks"]["items"][0]["kind"],
            kind
        );
        let (settings, clamped) = DevelopSettings::from_value(value, &LookId::neutral())
            .unwrap_or_else(|e| panic!("the {kind} example reads: {e:?}"));
        assert!(clamped.is_empty(), "{kind}: {clamped:?}");
        let node = settings.nodes.blur(2).expect("node 2");
        assert_eq!(node.blur_type, ym_core::settings::BlurType::Lens, "{kind}");
        assert!(node.respect_mask_edges, "{kind}");
        assert_eq!(node.masks.items.len(), 1, "{kind}");
        assert!(node.masks.items[0].invert, "{kind}: the row is inverted");
        let written = serde_json::to_value(&settings).expect("writes");
        let (again, _) =
            DevelopSettings::from_value(written, &LookId::neutral()).expect("reads again");
        assert_eq!(again, settings, "{kind}: written back unchanged");
    }
    // The unknown-kind sentence is quoted with “outside”, and “parallel” is a kind.
    let doc_text = read("docs/10-cli.md");
    assert!(doc_text.contains(
        "This settings file has a node of a kind (“outside”) that this version of Yellowmoon does not have. Update Yellowmoon."
    ));
    assert!(!doc_text.contains("a kind (“parallel”)"));
    // And `ym` takes both files as `--settings` does: they are read, and checked, before any photo is
    // opened; the photo named here is not there, so the run ends for want of a photo (exit 5), never as a
    // settings error (exit 2).
    let sb = Sandbox::new();
    for (label, text) in [
        ("small", &blocks[0]),
        ("per-file", &blocks[1]),
        ("parallel", &blocks[4]),
        ("trio", &blocks[5]),
        ("face", &blocks[6]),
        ("uniform", &blocks[7]),
        ("blur", &blocks[8]),
        ("blur-depth", &blocks[9]),
        ("blur-subject", &blocks[10]),
        ("relight", &blocks[11]),
        ("relight-people", &blocks[12]),
        ("relight-depth", &blocks[13]),
        ("relight-spot", &blocks[14]),
        ("removal", &blocks[15]),
        ("removal-fill", &blocks[16]),
    ] {
        let file = sb.root().join(format!("{label}.json"));
        std::fs::write(&file, text).expect("write");
        sb.ym()
            .args(["render", "--cpu", "--settings"])
            .arg(&file)
            .arg(sb.root().join("not-there.ARW"))
            .assert()
            .code(predicate::ne(2));
    }
}

#[test]
fn the_mask_error_sentences_for_subject_and_people_are_the_same_in_docs_10_docs_23_and_the_code() {
    // `docs/23` section 3.10 gives the sentence for node 2 and a Subject row; `docs/10` quotes it; the core builds it for
    // every node and both kinds, and `ym` prints it (`render.rs` runs the binary).
    let subject = "Node 2 has a Subject mask, and this computer cannot make one. Use a Mac that supports Subject masks, or remove the mask.";
    assert!(
        read("docs/10-cli.md").contains(subject),
        "docs/10 quotes the sentence"
    );
    assert!(
        read("docs/23-nodes.md").contains(subject),
        "docs/23 section 3.10 quotes the sentence"
    );
    assert_eq!(
        ym_core::settings::unmakeable_mask_sentence(2, ym_core::settings::MaskKind::Subject)
            .as_deref(),
        Some(subject)
    );
    assert_eq!(
        ym_core::settings::unmakeable_mask_sentence(7, ym_core::settings::MaskKind::People)
            .as_deref(),
        Some(
            "Node 7 has a People mask, and this computer cannot make one. Use a Mac that supports People masks, or remove the mask."
        )
    );
    // The row's own words in the app (`docs/23` section 7.6), by the core's function and by the page's.
    for (kind, text) in [
        (
            ym_core::settings::MaskKind::Subject,
            "Subject masks need a Mac that supports them",
        ),
        (
            ym_core::settings::MaskKind::People,
            "People masks need a Mac that supports them",
        ),
    ] {
        assert_eq!(
            ym_core::settings::unsupported_row_sentence(kind).as_deref(),
            Some(text)
        );
        assert!(read("docs/23-nodes.md").contains(text), "docs/23: {text}");
        assert!(
            read("src/state/maskRows.ts").contains(text),
            "the page says: {text}"
        );
    }
}

#[test]
fn the_sentence_for_the_form_of_yellowmoon_0_1_is_the_same_in_the_docs_and_in_the_code() {
    // docs/10 and docs/23 section 3.12 say it; the core and `ym` print it.
    assert!(
        read("docs/10-cli.md").contains(&format!("> {OLD_FORM_SENTENCE}")),
        "docs/10 quotes the sentence"
    );
    assert!(
        read("docs/23-nodes.md").contains(OLD_FORM_SENTENCE),
        "docs/23 section 3.12 quotes the sentence"
    );
    // `ym render --settings` with a flat file (the form of 0.1): a usage error, exit 2, the sentence on
    // stderr, nothing rendered.
    let sb = Sandbox::new();
    let arw = sb.arw("a.ARW");
    let file = sb.root().join("old.json");
    std::fs::write(
        &file,
        r#"{ "look": "builtin:neutral", "contrast": { "kind": "manual", "value": 20 } }"#,
    )
    .expect("write");
    sb.ym()
        .args(["render", "--settings"])
        .arg(&file)
        .arg(&arw)
        .assert()
        .code(2)
        .stderr(predicate::str::contains(OLD_FORM_SENTENCE));
    assert!(!sb.default_export().exists(), "nothing was rendered");
    // The same through stdin, and inside a per-file entry.
    sb.ym()
        .args(["render", "--settings", "-"])
        .arg(&arw)
        .write_stdin(r#"{ "exposure": { "kind": "auto" } }"#)
        .assert()
        .code(2)
        .stderr(predicate::str::contains(OLD_FORM_SENTENCE));
    sb.ym()
        .args(["render", "--settings", "-"])
        .arg(&arw)
        .write_stdin(r#"{ "a.ARW": { "orientation": 90 } }"#)
        .assert()
        .code(2)
        .stderr(predicate::str::contains(OLD_FORM_SENTENCE));
}

/// The text of a `## `-section of docs/10, from its heading to the next.
fn section(doc: &str, heading: &str) -> String {
    let start = doc
        .find(&format!("\n## {heading}\n"))
        .unwrap_or_else(|| panic!("the section {heading}"));
    let rest = &doc[start + 1..];
    let end = rest[3..].find("\n## ").map_or(rest.len(), |n| n + 3);
    rest[..end].to_owned()
}

#[test]
fn the_film_documentation_the_help_and_ym_film_list_agree() {
    let doc = read("docs/10-cli.md");
    let film = section(&doc, "`film`");
    let sb = Sandbox::new();

    // `ym --help` lists the command, and the command lists `list`.
    let top = sb.ym().arg("--help").assert().success();
    let top = String::from_utf8_lossy(&top.get_output().stdout).into_owned();
    assert!(top.contains("film"), "{top}");
    let sub = sb.ym().args(["film", "--help"]).assert().success();
    assert!(String::from_utf8_lossy(&sub.get_output().stdout).contains("list"));

    // The columns of the text, and the keys of the JSON, are the documented ones.
    let text = sb.ym().args(["film", "list"]).assert().success();
    let text = String::from_utf8_lossy(&text.get_output().stdout).into_owned();
    let header: Vec<&str> = text
        .lines()
        .next()
        .unwrap()
        .split("  ")
        .filter(|c| !c.trim().is_empty())
        .map(str::trim)
        .collect();
    assert_eq!(header, ["ID", "NAME", "KIND", "ISO", "MATCHING PAPER"]);
    assert!(
        film.contains("the columns ID, NAME, KIND"),
        "docs/10 names the columns"
    );
    for column in &header {
        assert!(film.contains(column), "{column}");
    }
    let json = sb.ym().args(["film", "list", "--json"]).assert().success();
    let v: Value = serde_json::from_slice(&json.get_output().stdout).expect("JSON");
    for key in v.as_object().unwrap().keys() {
        assert!(
            film.contains(&format!("\"{key}\"")),
            "docs/10 names the key {key}"
        );
    }
    for key in v["stocks"][0]
        .as_object()
        .unwrap()
        .keys()
        .chain(v["papers"][0].as_object().unwrap().keys())
    {
        assert!(
            film.contains(&format!("\"{key}\"")),
            "docs/10 names the key {key}"
        );
    }
    for kind in v["stocks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["kind"].as_str().unwrap())
        .collect::<BTreeSet<_>>()
    {
        assert!(
            film.contains(&format!("`{kind}`")),
            "docs/10 names the kind {kind}"
        );
    }

    // The credit line and the refusals are word for word the code's.
    assert!(film.contains(ym_core::film::FILM_CREDIT), "the credit line");
    assert_eq!(v["credit"], serde_json::json!(ym_core::film::FILM_CREDIT));
    let catalogue = ym_core::film::catalogue().expect("the catalogue");
    let stock = catalogue.check_stock("x").unwrap_err();
    let paper = catalogue.check_paper("x").unwrap_err();
    assert!(film.contains(&stock), "{stock}");
    assert!(film.contains(&paper), "{paper}");
    assert!(doc.contains(&stock) || film.contains(&stock));

    // The Film row of `ym doctor`.
    let doctor = sb.ym().arg("doctor").assert().success();
    let doctor = String::from_utf8_lossy(&doctor.get_output().stdout).into_owned();
    let row = doctor
        .lines()
        .find(|l| l.starts_with("Film "))
        .expect("a Film row");
    let value = row.trim_start_matches("Film").trim();
    assert!(
        film.contains(&format!("`{value}`")),
        "docs/10 shows the row `{value}`"
    );
}

/// The long options of a command's help.
fn options_of(args: &[&str]) -> BTreeSet<String> {
    let sb = Sandbox::new();
    let out = sb.ym().args(args).arg("--help").assert().success();
    help_options(&String::from_utf8_lossy(&out.get_output().stdout))
}

#[test]
fn docs_10_has_the_rows_of_presets_and_albums() {
    let doc = read("docs/10-cli.md");
    // The command table has a row for every presets subcommand, and the rows name the flags the help has.
    for sub in ["list", "save", "import", "export", "remove"] {
        assert!(
            doc.contains(&format!("| `ym presets {sub}")),
            "a row for `ym presets {sub}`"
        );
        for flag in options_of(&["presets", sub]) {
            if ["--help", "--quiet", "--verbose"].contains(&flag.as_str()) {
                continue;
            }
            let row = doc
                .lines()
                .find(|l| l.starts_with(&format!("| `ym presets {sub}")))
                .expect("the row");
            let section = &doc[doc.find("## `presets`").expect("the section")..];
            assert!(
                row.contains(&flag) || section.contains(&flag),
                "docs/10 names {flag} of `ym presets {sub}`"
            );
        }
    }
    for row in [
        "| `ym render <album.ymalbum>` |",
        "| `ym info <album.ymalbum>` |",
        "| `--preset <name or file>` |",
    ] {
        assert!(doc.contains(row), "{row}");
    }
    for sentence in [
        "The album already has the settings of its photos.",
        "Give an album on its own, or photos.",
        "This file has changed since the album was saved.",
    ] {
        assert!(doc.contains(sentence), "{sentence}");
    }
    // The help of `render` says what `--preset` does.
    assert!(help().contains("--preset <NAME_OR_FILE>"));
}
