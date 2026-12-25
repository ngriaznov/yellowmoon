//! DN-12: the camera card of each kind of DNG (`docs/38-dng-input.md` sections 3, 5.8, 6.5, 7.9, 10.2).
//!
//! Synthetic files from `DngBuilder`; the card is what `PhotoCamera::card` gives the RAW tab, and
//! the camera line of `ym info` reads the same text.

mod common;

use ym_core::camera::PhotoCamera;
use ym_core::dng_route::{BEFORE_NOTE, DEMOSAICED_NOTE, PRORAW_NOTE};
use ym_raw::metadata::RawMetadata;
use ym_raw::testgen::{DngBuilder, DngCfa};

fn card_of(builder: &DngBuilder) -> ym_core::camera::CameraCard {
    let meta: RawMetadata =
        ym_raw::metadata::probe_bytes(&builder.build()).expect("probe a synthetic DNG");
    PhotoCamera::new(&common::profiles(), &meta, None).card()
}

fn lines(note: &Option<String>) -> Vec<&str> {
    note.as_deref().unwrap_or("").lines().collect()
}

#[test]
fn a_dng_from_another_maker_says_where_its_colours_come_from() {
    let mut b = DngBuilder::cfa(32, 32, DngCfa::bayer("RGGB"));
    b.make = "Google".into();
    b.model = "Pixel 4a".into();
    let card = card_of(&b);
    assert_eq!(card.detected, "Google Pixel 4a");
    assert_eq!(card.profile, "Matrices in the file");
    assert!(!card.stand_in);
    assert_eq!(
        lines(&card.note),
        [
            "Google Pixel 4a. Colours come from the matrices in the file.",
            BEFORE_NOTE
        ]
    );
    assert_eq!(card.raw_mode, "DNG");
}

/// The app words its own sentence for a camera that sends none, and those speak of Sony's profiles.
#[test]
fn the_app_gets_the_sentence_of_a_matrix_route_photo() {
    for (make, model) in [("Canon", "Canon EOS 5D Mark III"), ("Google", "Pixel 4a")] {
        let mut b = DngBuilder::cfa(32, 32, DngCfa::bayer("RGGB"));
        b.make = make.into();
        b.model = model.into();
        let meta = ym_raw::metadata::probe_bytes(&b.build()).expect("probe a synthetic DNG");
        let camera = PhotoCamera::new(&common::profiles(), &meta, None);
        let note = camera.card().note.expect("a sentence");
        assert_eq!(camera.info().note.as_deref(), Some(note.as_str()), "{make}");
    }
}

/// The app's STAND-IN tag follows the flag, not the match: a matrix-route DNG of a body with no
/// profile matches by default and has no stand-in.
#[test]
fn the_app_gets_the_stand_in_tag_of_each_kind_of_photo() {
    use ym_profiles::detect::MatchKind;
    let dng = |make: &str, model: &str| {
        let mut b = DngBuilder::cfa(32, 32, DngCfa::bayer("RGGB"));
        b.make = make.into();
        b.model = model.into();
        b.build()
    };
    let raf = |model: &str| {
        let data = vec![2000_u16; 48 * 36];
        let mut b = ym_raw::testgen::raf::RafBuilder::xtrans(48, 36, 14, &data);
        b.model = model.into();
        b.build()
    };
    let cfa = |model| {
        DngBuilder::cfa(32, 32, DngCfa::bayer("RGGB"))
            .sony(model)
            .build()
    };
    let sony = cfa("ILCE-1");
    let exact = cfa("ILCE-7RM4");
    for (name, file, stand_in) in [
        ("matrix route", dng("Canon", "Canon EOS 5D Mark III"), false),
        ("Sony stand-in", sony, true),
        ("Fujifilm stand-in", raf("X-A5"), true),
        ("exact Sony", exact, false),
        ("exact Fujifilm", raf("X-T3"), false),
    ] {
        let meta = ym_raw::metadata::probe_bytes(&file).expect("probe");
        let camera = PhotoCamera::new(&common::profiles(), &meta, None);
        let info = camera.info();
        assert_eq!(info.stand_in, stand_in, "{name}");
        assert_eq!(info.stand_in, camera.card().stand_in, "{name}");
        if name == "matrix route" {
            assert_ne!(info.match_kind, MatchKind::Exact);
        }
    }
}

/// The Look tab names no profile for a matrix-route DNG, also when its body matches one exactly.
#[test]
fn the_app_is_told_which_photos_are_on_the_matrix_route() {
    use ym_profiles::detect::MatchKind;
    let info = |file: Vec<u8>| {
        let meta = ym_raw::metadata::probe_bytes(&file).expect("probe");
        PhotoCamera::new(&common::profiles(), &meta, None).info()
    };
    let mut canon = DngBuilder::cfa(32, 32, DngCfa::bayer("RGGB"));
    canon.make = "Canon".into();
    canon.model = "Canon EOS 5D Mark III".into();
    assert!(info(canon.build()).matrix_route);

    let linear = info(DngBuilder::linear(16, 16, 3).sony("ILCE-7RM4").build());
    assert_eq!(linear.match_kind, MatchKind::Exact);
    assert!(linear.matrix_route);

    let data = vec![600_u16; 64 * 48];
    let arw = ym_raw::testgen::ArwBuilder::new("ILCE-7M4", 64, 48).build(&data);
    assert!(!info(arw).matrix_route);

    let mut fuji = DngBuilder::cfa(32, 32, DngCfa::bayer("RGGB"));
    fuji.make = "FUJIFILM".into();
    fuji.model = "X-T3".into();
    let fuji = info(fuji.build());
    assert!(
        fuji.profile_id.starts_with("fujifilm-"),
        "{}",
        fuji.profile_id
    );
    assert!(!fuji.matrix_route);
}

#[test]
fn a_file_with_no_make_shows_its_model_and_one_with_neither_shows_dng() {
    let mut b = DngBuilder::cfa(32, 32, DngCfa::bayer("RGGB"));
    b.make = String::new();
    b.model = "Box 7".into();
    assert_eq!(card_of(&b).detected, "Box 7");
    b.model = String::new();
    let card = card_of(&b);
    assert_eq!(card.detected, "DNG");
    assert!(
        card.note
            .as_deref()
            .unwrap_or("")
            .starts_with("DNG. Colours come from")
    );
}

#[test]
fn our_own_export_says_so_and_that_the_grade_is_already_in_it() {
    let b = DngBuilder::linear(16, 16, 3).sony("ILCE-7M4").own_export();
    let card = card_of(&b);
    assert_eq!(card.detected, "Yellowmoon export");
    assert_eq!(
        lines(&card.note)[..2],
        [
            "Yellowmoon export. Colours come from the matrices in the file.",
            "The look and grade are already in this file; the pipeline applies its own on top."
        ]
    );
}

#[test]
fn a_sony_photo_the_converter_demosaiced_keeps_its_name_and_says_so() {
    let b = DngBuilder::linear(16, 16, 3).sony("ILCE-7M4");
    let card = card_of(&b);
    assert!(!card.stand_in);
    let note = lines(&card.note);
    assert!(
        note[0].ends_with("Colours come from the matrices in the file."),
        "{note:?}"
    );
    assert!(note.contains(&DEMOSAICED_NOTE), "{note:?}");
}

#[test]
fn a_sony_dng_with_its_mosaic_has_the_card_of_its_arw() {
    let b = DngBuilder::cfa(32, 32, DngCfa::bayer("RGGB")).sony("ILCE-7M4");
    let card = card_of(&b);
    // The registry's own words, not the matrix route's.
    assert_ne!(card.profile, "Matrices in the file");
    let note = card.note.unwrap_or_default();
    assert!(!note.contains("matrices in the file"), "{note}");
    assert!(!note.contains(BEFORE_NOTE), "{note}");
}

#[test]
fn an_apple_raw_says_apple_processed_it() {
    let mut b = DngBuilder::linear(16, 16, 3);
    b.make = "Apple".into();
    b.model = "iPhone 15 Pro".into();
    let note = card_of(&b).note;
    assert!(lines(&note).contains(&PRORAW_NOTE), "{note:?}");
    // A mosaic from the same maker (an older iPhone) is not a ProRAW.
    let mut b = DngBuilder::cfa(32, 32, DngCfa::bayer("RGGB"));
    b.make = "Apple".into();
    b.model = "iPhone 6s Plus".into();
    let note = card_of(&b).note;
    assert!(!lines(&note).contains(&PRORAW_NOTE), "{note:?}");
}

/// DN-09 opens a one-plane (monochrome) file: it passes `require_built` and its card says so. A
/// four-plane LinearRaw opens too (DN-14); a two-plane one is refused with its own sentence.
#[test]
fn a_monochrome_file_opens_with_its_card_and_a_two_plane_linear_raw_is_refused() {
    for bytes in [
        DngBuilder::linear(16, 16, 1).build(),
        DngBuilder::cfa(16, 16, DngCfa::single(1, 1)).build(),
    ] {
        let meta = ym_raw::metadata::probe_bytes(&bytes).expect("the reader builds this layout");
        let meta = ym_core::dng_route::require_built(meta).expect("a monochrome file opens");
        let card = PhotoCamera::new(&common::profiles(), &meta, None).card();
        assert!(
            card.note
                .as_deref()
                .unwrap_or("")
                .contains(ym_core::dng_route::MONOCHROME_NOTE),
            "the card says it is black and white: {:?}",
            card.note
        );
    }

    let meta = ym_raw::metadata::probe_bytes(&DngBuilder::linear(16, 16, 2).build())
        .expect("the reader builds this layout");
    let err = ym_core::dng_route::require_built(meta).expect_err("two planes are refused");
    assert_eq!(
        err.to_string(),
        "This DNG has two colour channels. Yellowmoon can't place its colours."
    );
    assert!(matches!(
        err,
        ym_raw::error::RawError::Dng(ym_raw::error::DngRefusal::TwoColourPlanes)
    ));
}
