//! The perspective correction as the settings keep it (`docs/40-perspective.md` section 4).

use serde_json::{Value, json};
use ym_core::presets::{Preset, PresetGroup};
use ym_core::settings::{DevelopSettings, LineKind, Perspective, SettingsError, SettingsPatch};
use ym_looks::library::LookId;

fn look() -> LookId {
    LookId::builtin("neutral")
}

fn document(perspective: Value) -> Value {
    json!({ "nodes": { "items": [{ "id": "input", "crop": {
        "rect": { "x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0 },
        "angle_deg": 0.0,
        "aspect": "free",
        "perspective": perspective,
    } }] } })
}

fn read(perspective: Value) -> Result<DevelopSettings, SettingsError> {
    DevelopSettings::from_value(document(perspective), &look()).map(|(s, _)| s)
}

fn held(perspective: Value) -> Option<Perspective> {
    read(perspective)
        .expect("read")
        .input()
        .crop
        .expect("a crop")
        .perspective
}

fn line(kind: &str, x: f64) -> Value {
    json!({ "kind": kind, "from": [x, 0.1], "to": [x, 0.9] })
}

#[test]
fn every_number_is_held_to_its_range_and_amount_is_100_when_left_out() {
    let p = held(
        json!({ "vertical_deg": 90.0, "horizontal_deg": -31.0, "aspect": -80.0,
        "lines": [{ "kind": "level", "from": [-1.0, 0.5], "to": [2.0, 0.5] }] }),
    )
    .expect("a correction");
    assert_eq!(
        (p.vertical_deg, p.horizontal_deg, p.amount, p.aspect),
        (30.0, -30.0, 100.0, -50.0)
    );
    let l = p.lines.iter().next().expect("a line");
    assert_eq!(
        (l.kind, l.from, l.to),
        (LineKind::Level, [0.0, 0.5], [1.0, 0.5])
    );
    let p = held(json!({ "vertical_deg": 1.0, "amount": 500.0 })).expect("a correction");
    assert_eq!(p.amount, 120.0);
}

#[test]
fn at_rest_is_none_whatever_amount_says_and_none_is_not_written() {
    for rest in [
        json!(null),
        json!({}),
        json!({ "amount": 40.0, "lines": [] }),
        json!({ "vertical_deg": -0.0, "amount": 0.0 }),
    ] {
        let s = read(rest.clone()).expect("read");
        assert_eq!(s.input().crop.expect("a crop").perspective, None, "{rest}");
        let text = serde_json::to_string(&s).expect("json");
        assert!(!text.contains("perspective"), "{text}");
    }
    // Lines alone, or Aspect alone, are something to keep.
    assert!(held(json!({ "lines": [line("vertical", 0.5)] })).is_some());
    assert!(held(json!({ "aspect": 5.0 })).is_some());
}

#[test]
fn at_most_two_lines_of_a_kind_the_newest() {
    let lines: Vec<Value> = [
        ("vertical", 0.1),
        ("level", 0.2),
        ("vertical", 0.3),
        ("level", 0.4),
        ("vertical", 0.5),
        ("level", 0.6),
        ("level", 0.7),
    ]
    .iter()
    .map(|&(k, x)| line(k, x))
    .collect();
    let p = held(json!({ "lines": lines })).expect("a correction");
    let kept: Vec<f64> = p.lines.iter().map(|l| l.from[0]).collect();
    assert_eq!(kept, [0.3, 0.5, 0.6, 0.7]);
}

#[test]
fn a_bad_line_is_refused_with_an_error() {
    for bad in [
        json!({ "lines": [{ "kind": "slanted", "from": [0, 0], "to": [1, 1] }] }),
        json!({ "lines": [{ "kind": "level", "from": [0], "to": [1, 1] }] }),
        json!({ "lines": [{ "kind": "level", "from": [0, 0] }] }),
        json!({ "lines": [{ "kind": "level", "from": [0, null], "to": [1, 1] }] }),
        json!({ "lines": [{ "kind": "level", "from": [0, 0], "to": [1, 1], "width": 2 }] }),
        json!({ "lines": 4 }),
        json!({ "skew": 1.0 }),
    ] {
        assert!(read(bad.clone()).is_err(), "{bad}");
    }
}

#[test]
fn what_is_written_is_read_back() {
    let s = read(json!({ "vertical_deg": 14.5, "amount": 80.0, "aspect": 3.0,
        "lines": [line("vertical", 0.3), line("vertical", 0.7)] }))
    .expect("read");
    let text = serde_json::to_string(&s).expect("json");
    let (back, clamped) = DevelopSettings::from_json(&text, &look()).expect("read");
    assert_eq!(back, s);
    assert!(clamped.is_empty(), "{clamped:?}");
    // A file from before the field existed reads as it did.
    let old = read(json!(null)).expect("read");
    assert_eq!(old.input().crop.expect("a crop").perspective, None);
}

#[test]
fn copy_settings_and_presets_leave_it_out_as_they_leave_the_crop() {
    let source = read(json!({ "vertical_deg": 10.0 })).expect("read");
    let preset = Preset::from_settings("p", &source, &PresetGroup::ALL, None).expect("a preset");
    assert_eq!(preset.settings.input().crop, None);
    assert!(!preset.to_json().expect("json").contains("perspective"));

    let mut target = read(json!({ "horizontal_deg": -4.0 })).expect("read");
    let own = target.input().crop;
    let patch = SettingsPatch::input(ym_core::settings::NodePatch {
        crop: Some(source.input().crop),
        ..Default::default()
    });
    let pasted = patch.pasted_onto(&target);
    target.apply_patch(&pasted, None).expect("pasted");
    assert_eq!(target.input().crop, own);
}
