//! The white scale of a RAF from its own tag 0xF00C (`docs/39-fuji-raf.md` section 3), tested where the truth
//! is known: on the three bodies with published curves the scale for their own profile must be 1, 1, 1.
//! The tag values are those of public CC0 files of the three bodies.

mod common;

use common::store;
use serde_json::Value;
use ym_profiles::file_white::{EMBEDDED_JSON, FileWhites, recorded_whites, white_scale};

const MEASURED: [(&str, [u32; 8]); 3] = [
    ("fujifilm-x-t3", [302, 367, 823, 17, 302, 619, 482, 21]),
    ("fujifilm-x-t4", [302, 375, 878, 17, 302, 632, 506, 21]),
    ("fujifilm-gfx-100", [302, 336, 842, 17, 302, 587, 494, 21]),
];

#[test]
fn the_measured_bodies_come_out_at_one() {
    for (id, tag) in MEASURED {
        let p = store().profile_by_name(id).unwrap();
        let whites = FileWhites::from_tag(&tag).unwrap();
        let got = white_scale(&whites, p).unwrap();
        eprintln!(
            "{id}: daylight {:.3?}, tungsten {:.3?}, apart {:.1} %",
            got.scale,
            got.tungsten,
            100.0 * got.disagreement()
        );
        for k in [0, 2] {
            assert!((got.scale[k] - 1.0).abs() < 0.02, "{id}: {got:?}");
            assert!((got.tungsten[k] - 1.0).abs() < 0.05, "{id}: {got:?}");
        }
        assert_eq!(got.scale[1], 1.0);
        // Read as D65, the name EXIF gives code 21, the own scale would be 8 to 11 % off.
        let d65 = p.locus.rgb_at(6504.0);
        assert!((d65[0] / whites.daylight[0] - 1.0).abs() > 0.06, "{id}");
    }
}

#[test]
fn a_green_of_256_reads_the_same_way() {
    let a = FileWhites::from_tag(&[302, 367, 823, 17, 302, 619, 482, 21]).unwrap();
    let b = FileWhites::from_tag(&[604, 734, 1646, 17, 604, 1238, 964, 21]).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.daylight, [302.0 / 619.0, 1.0, 302.0 / 482.0]);
}

#[test]
fn anything_else_in_the_tag_is_refused() {
    let good = [302, 367, 823, 17, 302, 619, 482, 21];
    assert!(FileWhites::from_tag(&good[..7]).is_none());
    assert!(FileWhites::from_tag(&[good.as_slice(), &[0]].concat()).is_none());
    assert!(FileWhites::from_tag(&[302, 367, 823, 21, 302, 619, 482, 17]).is_none());
    for zero in [0, 1, 2, 4, 5, 6] {
        let mut bad = good;
        bad[zero] = 0;
        assert!(FileWhites::from_tag(&bad).is_none(), "{zero}");
    }
    // A scale no sensor can have is not used.
    let p = store().profile_by_name("fujifilm-x-t3").unwrap();
    let wild = FileWhites::from_tag(&[302, u32::MAX, 823, 17, 302, u32::MAX, 482, 21]).unwrap();
    assert!(white_scale(&wild, p).is_none());
}

fn table() -> Value {
    serde_json::from_str(EMBEDDED_JSON).unwrap()
}

#[test]
fn the_table_of_recorded_whites_is_sound() {
    let schema = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("schema/fujifilm-whites.schema.json"),
    )
    .unwrap();
    let schema = jsonschema::validator_for(&serde_json::from_str(&schema).unwrap()).unwrap();
    let table = table();
    assert!(schema.is_valid(&table), "{:?}", schema.validate(&table));

    let rows = table["models"].as_array().unwrap();
    let mut seen = std::collections::BTreeSet::new();
    for row in rows {
        let model = row["model"].as_str().unwrap();
        let from = row["from_firmware"].as_str();
        assert!(seen.insert((model, from)), "{model} twice");
        assert_eq!(
            row["files"].as_array().unwrap().len(),
            row["count"],
            "{model}"
        );
        // Every row is what the reader gives for it, and a scale the renderer can use.
        let tag: Vec<u32> = serde_json::from_value(row["tag"].clone()).unwrap();
        let whites = FileWhites::from_tag(&tag).expect(model);
        assert_eq!(recorded_whites(model, from), Some(whites), "{model}");
        let registry = store().registry();
        let profile = registry
            .named_body("FUJIFILM", model)
            .map(|b| &b.profile)
            .or_else(|| registry.maker_default("FUJIFILM", model))
            .expect("a profile");
        let profile = store().profile_by_name(profile.as_str()).unwrap();
        let got = white_scale(&whites, profile).expect(model);
        eprintln!(
            "{model}: daylight {:.3?}, apart {:.1} %",
            got.scale,
            100.0 * got.disagreement()
        );
    }
}

#[test]
fn a_measured_body_states_what_the_table_holds() {
    for (id, tag) in MEASURED {
        let model = match id {
            "fujifilm-x-t3" => "X-T3",
            "fujifilm-x-t4" => "X-T4",
            _ => "GFX100",
        };
        assert_eq!(recorded_whites(model, None), FileWhites::from_tag(&tag));
    }
}

#[test]
fn recorded_whites_follow_model_and_firmware() {
    let usual = FileWhites::from_tag(&[302, 390, 810, 17, 302, 658, 473, 21]);
    let later = FileWhites::from_tag(&[302, 381, 842, 17, 302, 646, 494, 21]);
    for firmware in [None, Some("0100"), Some("0202")] {
        assert_eq!(recorded_whites("X-T5", firmware), usual, "{firmware:?}");
    }
    for firmware in ["0203", "0400"] {
        assert_eq!(recorded_whites("x-t5", Some(firmware)), later, "{firmware}");
    }
    assert_eq!(
        recorded_whites("FinePix X100", None),
        recorded_whites("X100", None)
    );
    assert!(recorded_whites("X-T9", None).is_none());
    assert!(recorded_whites("", Some("0100")).is_none());
}
