//! Detection and card copy of Fujifilm bodies (`docs/39-fuji-raf.md` section 3, `docs/03-camera-profiles.md`).

mod common;

use std::collections::BTreeMap;

use common::{repo_root, store};
use ym_profiles::detect::MatchKind;
use ym_profiles::registry::BodyMatch;

/// The Fujifilm table of docs/03: model -> (profile, kind).
fn docs_table() -> BTreeMap<String, (String, BodyMatch)> {
    let text = std::fs::read_to_string(repo_root().join("docs/03-camera-profiles.md")).unwrap();
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let cells: Vec<&str> = line
            .trim()
            .trim_matches('|')
            .split('|')
            .map(str::trim)
            .collect();
        if cells.len() != 3 || !cells[1].starts_with("fujifilm-") {
            continue;
        }
        let kind = match cells[2] {
            "exact" => BodyMatch::Exact,
            "same colour data" => BodyMatch::SensorFamily,
            "stand-in" => BodyMatch::Default,
            other => panic!("unknown match cell {other:?}"),
        };
        for model in cells[0].split(',') {
            out.insert(model.trim().to_string(), (cells[1].to_string(), kind));
        }
    }
    out
}

#[test]
fn the_list_equals_the_table_in_docs_03() {
    let ours: BTreeMap<_, _> = store()
        .registry()
        .named_bodies_of("FUJIFILM")
        .map(|b| (b.model.clone(), (b.profile.to_string(), b.match_kind)))
        .collect();
    assert_eq!(ours, docs_table());
}

#[test]
fn every_listed_body_is_found_under_its_model_string_and_never_takes_the_a7r_iv() {
    let s = store();
    let mut n = 0;
    for b in s.registry().named_bodies_of("FUJIFILM") {
        n += 1;
        for model in [
            b.model.clone(),
            b.model.to_lowercase(),
            b.model.replace(' ', ""),
        ] {
            let m = s.detect("FUJIFILM", &model, None);
            assert_eq!(m.profile, b.profile, "{model}");
            assert_eq!(m.body, b.body);
            assert_eq!(m.model, b.model);
            assert!(m.profile.as_str().starts_with("fujifilm-"), "{model}");
        }
        let open = ["X10", "X-S1", "XF1"].contains(&b.model.as_str());
        assert_eq!(b.open.is_some(), open, "{}", b.model);
    }
    assert!(n > 55, "{n}");
}

#[test]
fn model_strings_as_cameras_write_them() {
    let s = store();
    let check = |make: &str, model: &str, profile: &str, stand_in: bool| {
        let m = s.detect(make, model, Some(375));
        assert_eq!(m.profile.as_str(), profile, "{make} {model}");
        assert_eq!(m.is_stand_in(), stand_in, "{make} {model}");
        // Sony's model ID means nothing on another maker's file.
        assert_eq!(m.model_id, None);
        assert_eq!(m.white_scale, [1.0; 3]);
        m
    };
    check("FUJIFILM", "X-T3", "fujifilm-x-t3", false);
    check("Fujifilm\0", " GFX 100 ", "fujifilm-gfx-100", false);
    check("FUJIFILM", "GFX 100S", "fujifilm-gfx-100", true);
    check("FUJIFILM", "GFX50S II", "fujifilm-gfx-100", true);
    check("FUJIFILM", "FinePix X10", "fujifilm-x-t3", true);
    let x100 = check("FUJIFILM", "FinePix X100", "fujifilm-x-t3", true);
    assert_eq!(x100.how, MatchKind::Default);
    // Unknown models, by their names.
    assert_eq!(
        check("FUJIFILM", "GFX 200", "fujifilm-gfx-100", true).body,
        "Fujifilm GFX 200"
    );
    check("FUJIFILM", "X-T9", "fujifilm-x-t3", true);
    check("FUJIFILM", "", "fujifilm-x-t3", true);
}

#[test]
fn other_makers_and_sony_are_as_before() {
    let s = store();
    for make in ["SONY", "HASSELBLAD", "Canon", "", "FUJI"] {
        let m = s.detect(make, "X-T3", None);
        assert_eq!(m.profile.as_str(), "sony-ilce-7rm4", "{make}");
        assert_eq!(m.how, MatchKind::Default, "{make}");
    }
    assert_eq!(
        s.detect("SONY", "ILCE-9", None).profile.as_str(),
        "sony-ilce-9"
    );
}

#[test]
fn the_card_says_the_three_sentences() {
    let s = store();
    let copy = |model: &str| s.camera_copy(&s.detect("FUJIFILM", model, None));

    let exact = copy("X-T3");
    assert_eq!(exact.detected, "Fujifilm X-T3");
    assert_eq!(exact.profile, "X-T3");
    assert_eq!(exact.automatic_row, "X-T3");
    assert_eq!((exact.stand_in, exact.note), (false, None));

    let family = copy("X-T30 II");
    assert_eq!(
        family.note.as_deref(),
        Some("Uses the X-T3 profile, a camera with the same published colour data.")
    );
    assert_eq!(family.automatic_row, "X-T30 II · X-T3 profile");
    assert!(family.stand_in);
    assert_eq!(
        copy("GFX100S").note.as_deref(),
        Some("Uses the GFX 100 profile, a camera with the same published colour data.")
    );

    assert_eq!(
        copy("X-T5").note.as_deref(),
        Some(
            "No measured profile for this camera. Its colours are borrowed from the Fujifilm X-T3, so they are an estimate."
        )
    );
    assert_eq!(
        copy("GFX 50S").note.as_deref(),
        Some(
            "No measured profile for this camera. Its colours are borrowed from the Fujifilm GFX 100, so they are an estimate."
        )
    );
    // The Sony sentence still counts the Sony cameras only.
    let sony = s.camera_copy(&s.detect("SONY", "ILCE-1", None));
    assert!(sony.note.unwrap().contains("Eleven Sony cameras"));
}

#[test]
fn a_profile_can_still_be_forced() {
    let s = store();
    let m = s
        .detect_forced("FUJIFILM", "X-T5", None, "fujifilm-x-t4")
        .unwrap();
    assert_eq!(m.profile.as_str(), "fujifilm-x-t4");
    assert!(matches!(m.how, MatchKind::Forced { .. }));
}
