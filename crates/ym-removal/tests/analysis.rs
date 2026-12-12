//! The analysis helpers of OR-06 (`docs/37` sections 3.2 to 3.8): per-piece masks, the forbidden set, the test field, the manual
//! offset, the source checks and Refine edges.

use ym_color::mask_raster::{Area, Stroke};
use ym_color::removal::RemovalMask;
use ym_removal::analysis::{
    FieldError, ForbiddenSet, TestField, check_sources, manual_offset_px, piece_masks,
    refine_selection,
};
use ym_removal::holes::{Frame, Hole, HoleSettings, Selection, SpotSelection, build_hole};

const FRAME: Frame = Frame {
    width: 600,
    height: 400,
};

fn spot(x: f64, y: f64, radius: f64) -> Hole {
    build_hole(
        &Selection::Spot(SpotSelection {
            center: [x, y],
            radius,
        }),
        &HoleSettings::default(),
        FRAME,
    )
    .expect("a hole")
}

#[test]
fn a_spot_has_one_piece_mask_over_its_hole() {
    let hole = spot(0.5, 0.5, 0.02);
    let masks = piece_masks(&hole).expect("masks");
    assert_eq!(masks.len(), 1);
    let m: &RemovalMask = &masks[0];
    assert!(
        m.in_filled(300, 200),
        "the centre is not in the filled area"
    );
    assert!(!m.in_filled(10, 10));
}

#[test]
fn a_brush_of_two_separate_strokes_has_two_pieces() {
    let strokes = vec![
        Stroke {
            size: 0.02,
            hardness: 1.0,
            erase: false,
            points: vec![[0.2, 0.3], [0.25, 0.3]],
        },
        Stroke {
            size: 0.02,
            hardness: 1.0,
            erase: false,
            points: vec![[0.7, 0.7], [0.75, 0.7]],
        },
    ];
    let hole =
        build_hole(&Selection::Brush(strokes), &HoleSettings::default(), FRAME).expect("a hole");
    let masks = piece_masks(&hole).expect("masks");
    assert_eq!(masks.len(), hole.pieces.len());
    assert_eq!(masks.len(), 2);
    // Each mask holds its own piece only.
    assert!(masks[0].in_filled(135, 120) ^ masks[1].in_filled(135, 120));
}

#[test]
fn an_empty_hole_has_no_masks() {
    let hole = build_hole(
        &Selection::Brush(Vec::new()),
        &HoleSettings::default(),
        FRAME,
    )
    .expect("a hole");
    assert!(piece_masks(&hole).expect("masks").is_empty());
}

#[test]
fn the_forbidden_set_is_the_holes_grown_by_the_margin() {
    let hole = spot(0.5, 0.5, 0.02);
    let mut set = ForbiddenSet::new();
    assert!(set.is_empty());
    assert!(!set.contains(300, 200));
    set.add_hole(&hole, 3);
    assert!(!set.is_empty());
    assert!(set.contains(300, 200));
    // Just outside the filled area but inside the margin.
    let w = hole.mask.window;
    let m = piece_masks(&hole).expect("masks").remove(0);
    let edge = (w.x..w.x1())
        .rev()
        .find(|&x| m.in_filled(x, 200))
        .expect("a filled pixel");
    assert!(set.contains(edge + 3, 200));
    assert!(!set.contains(edge + 20, 200));
    assert!(!set.contains(-5, -5));
    // An empty hole adds nothing.
    let mut none = ForbiddenSet::new();
    none.add_hole(
        &build_hole(
            &Selection::Brush(Vec::new()),
            &HoleSettings::default(),
            FRAME,
        )
        .expect("hole"),
        3,
    );
    assert!(none.is_empty());
}

#[test]
fn the_test_field_parses_and_refuses_what_it_does_not_know() {
    assert_eq!(
        TestField::parse("const:3,-4").expect("const"),
        TestField::constant([3, -4])
    );
    assert_eq!(
        TestField::parse("ramp:1,2,0.5,0.25;fill:0.1,0.2,0.3")
            .expect("ramp")
            .fill,
        [0.1, 0.2, 0.3]
    );
    assert!(TestField::parse("const:1").is_err());
    assert!(TestField::parse("shift:1,2").is_err());
    assert!(TestField::parse("const:1,2;colour:1").is_err());
    assert!(TestField::parse("const:a,2").is_err());
    // Far offsets are held to the field's range.
    let big = TestField::parse("const:100000,0").expect("const");
    assert!(i32::from(big.base[0]) < 100_000);
}

#[test]
fn a_manual_offset_is_in_fractions_of_the_long_edge() {
    assert_eq!(manual_offset_px([0.1, -0.05], FRAME), [60, -30]);
    assert_eq!(manual_offset_px([f64::NAN, 0.0], FRAME), [0, 0]);
    assert_eq!(
        manual_offset_px([1e9, -1e9], FRAME)[0],
        manual_offset_px([1e9, 0.0], FRAME)[0]
    );
}

#[test]
fn the_sources_must_lie_in_the_photo_outside_the_forbidden_set_and_outside_the_hole() {
    use ym_color::removal::OffsetField;
    let hole = spot(0.5, 0.5, 0.02);
    let mask = piece_masks(&hole).expect("masks").remove(0);
    let frame = ym_color::removal::Window::new(0, 0, FRAME.width, FRAME.height);
    let none = ForbiddenSet::new();
    let ok = OffsetField::constant(mask.window, [0, 100]);
    assert_eq!(check_sources(&ok, &mask, frame, &none), Ok(()));
    // Off the photo.
    let off = OffsetField::constant(mask.window, [0, 1000]);
    assert!(matches!(
        check_sources(&off, &mask, frame, &none),
        Err(FieldError::NothingToCopy)
    ));
    // Into its own hole.
    let own = OffsetField::constant(mask.window, [2, 0]);
    assert!(matches!(
        check_sources(&own, &mask, frame, &none),
        Err(FieldError::NothingToCopy)
    ));
    // Into another hole.
    let other = spot(0.5, 0.75, 0.02);
    let mut forbidden = ForbiddenSet::new();
    forbidden.add_hole(&other, 2);
    let into = OffsetField::constant(mask.window, [0, 100]);
    assert!(matches!(
        check_sources(&into, &mask, frame, &forbidden),
        Err(FieldError::NothingToCopy)
    ));
}

#[test]
fn refine_edges_is_the_identity_at_zero_and_for_a_spot() {
    let spot_sel = Selection::Spot(SpotSelection {
        center: [0.5, 0.5],
        radius: 0.02,
    });
    let guide = |_: Area| -> Result<Vec<f64>, FieldError> { panic!("the guide was read") };
    assert_eq!(
        refine_selection(&spot_sel, 80.0, FRAME, 4, &guide).expect("spot"),
        spot_sel
    );
    let brush = Selection::Brush(vec![Stroke {
        size: 0.03,
        hardness: 1.0,
        erase: false,
        points: vec![[0.3, 0.3], [0.4, 0.3]],
    }]);
    assert_eq!(
        refine_selection(&brush, 0.0, FRAME, 4, &guide).expect("zero"),
        brush
    );
}

#[test]
fn refine_edges_follows_the_guide_and_is_deterministic() {
    let brush = Selection::Brush(vec![Stroke {
        size: 0.05,
        hardness: 1.0,
        erase: false,
        points: vec![[0.3, 0.5], [0.4, 0.5]],
    }]);
    // A guide with an edge down the middle of the stroke: dark left of x = 210, bright right of it.
    let guide = |a: Area| -> Result<Vec<f64>, FieldError> {
        let mut g = Vec::with_capacity(a.w * a.h);
        for _y in 0..a.h {
            for x in 0..a.w {
                g.push(if a.x + (x as i64) < 210 { 0.1 } else { 0.9 });
            }
        }
        Ok(g)
    };
    let a = refine_selection(&brush, 100.0, FRAME, 4, &guide).expect("refined");
    let b = refine_selection(&brush, 100.0, FRAME, 4, &guide).expect("again");
    assert_eq!(a, b, "a refinement is not repeatable");
    assert!(matches!(a, Selection::Object(_)));
    let plain = build_hole(&brush, &HoleSettings::default(), FRAME).expect("plain");
    let refined = build_hole(&a, &HoleSettings::default(), FRAME).expect("refined");
    assert_ne!(
        plain.hole_px(),
        refined.hole_px(),
        "Refine edges changed nothing on a stroke across an edge"
    );
}
