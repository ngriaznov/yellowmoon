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
/// four-plane LinearRaw has no route to the three planes the chain carries, so it is still refused with
/// the NotYet sentence, for the plane count, and no card is made.
#[test]
fn a_monochrome_file_opens_with_its_card_and_a_four_plane_linear_raw_is_refused() {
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

    let meta = ym_raw::metadata::probe_bytes(&DngBuilder::linear(16, 16, 4).build())
        .expect("the reader builds this layout");
    let err = ym_core::dng_route::require_built(meta).expect_err("not opened yet");
    assert_eq!(
        err.to_string(),
        "Yellowmoon can't read this kind of DNG yet."
    );
    let ym_raw::error::RawError::Dng(ym_raw::error::DngRefusal::NotYet { what }) = &err else {
        panic!("expected NotYet, got {err:?}");
    };
    assert!(
        what.contains("4 colour planes"),
        "refused for the plane count: {what}"
    );
}
