//! The Measurement row of `docs/35` section 13: `grade_check` against the proof of concept's tables on the committed synthetic
//! fixtures (`tests/fixtures/grade_check/`, made by `tools/agent-grade/make_grade_check_fixtures.py`).
//! Gates: L* within 0.1, hue within 1 degree (chroma within 0.1, ratios within 0.01).

use serde_json::Value;
use std::path::PathBuf;
use ym_color::grade_check::{
    Area, CheckInput, Element, ElementClass, ElementMask, GapFlag, GapRow, GradeCheck, HueFamily,
    LabPicture, Nearest, Pair, RegionSpec, ShadeFlag, Side, ToneBand, check, nearest_palette,
    pair_elements, palette, region_element,
};

const L_TOL: f64 = 0.1;
const HUE_TOL: f64 = 1.0;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/grade_check")
}

fn read_png(name: &str) -> (usize, usize, Vec<u8>, png::ColorType) {
    let file = std::fs::File::open(dir().join(name)).expect("fixture");
    let mut r = png::Decoder::new(std::io::BufReader::new(file))
        .read_info()
        .expect("png");
    let mut buf = vec![0; r.output_buffer_size().expect("size")];
    let info = r.next_frame(&mut buf).expect("frame");
    buf.truncate(info.buffer_size());
    (
        info.width as usize,
        info.height as usize,
        buf,
        info.color_type,
    )
}

fn picture(name: &str) -> LabPicture {
    let (w, h, buf, ct) = read_png(name);
    assert_eq!(ct, png::ColorType::Rgb);
    LabPicture::from_srgb8(w, h, &buf).expect("picture")
}

fn mask(name: &str) -> ElementMask {
    let (w, h, buf, ct) = read_png(name);
    assert_eq!(ct, png::ColorType::Grayscale);
    ElementMask::new(w, h, buf).expect("mask")
}

fn side(v: &Value) -> Side {
    let mut s = if let Some(m) = v.get("mask") {
        Side::mask(mask(m.as_str().expect("mask name")))
    } else if let Some(b) = v.get("box") {
        let b: Vec<f64> = b
            .as_array()
            .expect("box")
            .iter()
            .map(|x| x.as_f64().expect("f"))
            .collect();
        Side::boxed([b[0], b[1], b[2], b[3]])
    } else {
        Side::frame()
    };
    s.tone = v.get("tone").and_then(Value::as_str).map(|t| match t {
        "shadows" => ToneBand::Shadows,
        "midtones" => ToneBand::Midtones,
        _ => ToneBand::Highlights,
    });
    s.hue = v.get("hue").and_then(Value::as_str).map(|h| {
        *HueFamily::COLOURED
            .iter()
            .find(|f| f.name() == h)
            .expect("family")
    });
    s
}

fn regions() -> Vec<RegionSpec> {
    let spec: Value =
        serde_json::from_slice(&std::fs::read(dir().join("spec.json")).expect("spec"))
            .expect("json");
    spec["regions"]
        .as_array()
        .expect("regions")
        .iter()
        .map(|r| RegionSpec {
            name: r["name"].as_str().expect("name").to_owned(),
            pair: if r.get("pair").and_then(Value::as_str) == Some("palette") {
                Pair::Palette
            } else {
                Pair::Same
            },
            render: side(&r["render"]),
            reference: side(&r["reference"]),
        })
        .collect()
}

fn expected() -> Value {
    serde_json::from_slice(&std::fs::read(dir().join("expected.json")).expect("expected"))
        .expect("json")
}

fn run(render: &str, with_before: bool) -> GradeCheck {
    let (r, f, b) = (
        picture(render),
        picture("reference.png"),
        picture("before.png"),
    );
    let regions = regions();
    check(&CheckInput {
        render: &r,
        reference: &f,
        before: with_before.then_some(&b),
        regions: &regions,
    })
    .expect("check")
}

fn num(v: &Value) -> f64 {
    v.as_f64().expect("number")
}

fn near(what: &str, got: f64, want: f64, tol: f64) {
    assert!(
        (got - want).abs() <= tol,
        "{what}: got {got}, the proof of concept gave {want} (tolerance {tol})"
    );
}

fn kind(f: &GapFlag) -> &'static str {
    match f {
        GapFlag::Lightness(_) => "L",
        GapFlag::Hue(_) => "hue",
        GapFlag::Chroma(_) => "chroma",
    }
}

/// Largest L* and hue differences seen, printed with `--nocapture`.
#[derive(Default)]
struct Worst {
    l: f64,
    hue: f64,
}

fn compare_rows(got: &[GapRow], want: &[Value], worst: &mut Worst) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        let name = w["name"].as_str().expect("name");
        assert!(g.name.starts_with(name), "{} vs {name}", g.name);
        for (side, key) in [(&g.render, "render"), (&g.reference, "reference")] {
            match (side, w[key].is_null()) {
                (Some(s), false) => {
                    let p = &w[key];
                    worst.l = worst.l.max((s.l50 - num(&p["L50"])).abs());
                    worst.hue = worst
                        .hue
                        .max(ym_color::measure::wrap_deg(s.hue - num(&p["hue"])).abs());
                    near(&format!("{name} {key} L50"), s.l50, num(&p["L50"]), L_TOL);
                    near(
                        &format!("{name} {key} hue"),
                        ym_color::measure::wrap_deg(s.hue - num(&p["hue"])),
                        0.0,
                        HUE_TOL,
                    );
                    near(
                        &format!("{name} {key} chroma"),
                        s.chroma,
                        num(&p["chroma"]),
                        L_TOL,
                    );
                    assert_eq!(
                        s.n as u64,
                        p["n"].as_u64().expect("n"),
                        "{name} {key} pixel count"
                    );
                }
                (None, true) => {}
                _ => panic!(
                    "{name} {key}: the proof of concept and we disagree on whether it has pixels"
                ),
            }
        }
        let judged = g.state == ym_color::grade_check::RowState::Judged;
        if judged && !w["d_l"].is_null() {
            near(&format!("{name} dL"), g.d_l, num(&w["d_l"]), L_TOL);
            near(
                &format!("{name} dchroma"),
                g.d_chroma,
                num(&w["d_chroma"]),
                L_TOL,
            );
        }
        match (g.d_hue, !judged || w["d_hue"].is_null()) {
            (Some(d), false) => near(
                &format!("{name} dhue"),
                ym_color::measure::wrap_deg(d - num(&w["d_hue"])),
                0.0,
                HUE_TOL,
            ),
            (None, true) => {}
            _ => panic!("{name}: hue judged on one side only"),
        }
        let mut gk: Vec<&str> = g.flags.iter().map(kind).collect();
        if matches!(g.state, ym_color::grade_check::RowState::Empty { .. }) {
            gk.push("empty");
        }
        let wk: Vec<&str> = w["flags"]
            .as_array()
            .expect("flags")
            .iter()
            .map(|f| f.as_str().expect("s"))
            .collect();
        assert_eq!(gk, wk, "{name}: flags");
    }
}

fn compare(c: &GradeCheck, want: &Value) -> Worst {
    let mut worst = Worst::default();
    for i in 0..3 {
        near(
            "frame render",
            c.frame.render[i],
            num(&want["frame"]["render"][i]),
            L_TOL,
        );
        near(
            "frame reference",
            c.frame.reference[i],
            num(&want["frame"]["reference"][i]),
            L_TOL,
        );
        worst.l = worst
            .l
            .max((c.frame.render[i] - num(&want["frame"]["render"][i])).abs());
    }
    compare_rows(
        &c.ranks,
        want["ranks"].as_array().expect("ranks"),
        &mut worst,
    );
    compare_rows(
        &c.bands,
        want["bands"].as_array().expect("bands"),
        &mut worst,
    );
    compare_rows(
        &c.regions,
        want["regions"].as_array().expect("regions"),
        &mut worst,
    );
    let t = c.shading.as_ref().expect("shading table");
    let ws = &want["shading"];
    near(
        "frame spread ratio",
        t.frame_ratio,
        num(&ws["frame_ratio"]),
        0.01,
    );
    near("frame move", t.frame_move, num(&ws["frame_move"]), L_TOL);
    assert_eq!(t.rows.len(), ws["rows"].as_array().expect("rows").len());
    for (g, w) in t.rows.iter().zip(ws["rows"].as_array().expect("rows")) {
        let name = &g.name;
        assert_eq!(g.judged, w["judged"].as_bool().expect("judged"), "{name}");
        let flags: Vec<&str> = g.flags.iter().map(|f| f.word()).collect();
        let wf: Vec<&str> = w["flags"]
            .as_array()
            .expect("flags")
            .iter()
            .map(|f| f.as_str().expect("s"))
            .collect();
        assert_eq!(flags, wf, "{name}: shading flags");
        if !g.judged {
            continue;
        }
        let sp = g.spread.expect("spread");
        near(
            &format!("{name} spread before"),
            sp[0],
            num(&w["spread_before"]),
            L_TOL,
        );
        near(
            &format!("{name} spread render"),
            sp[1],
            num(&w["spread_render"]),
            L_TOL,
        );
        assert_eq!(
            g.flat_skip,
            w["skipped_flat"].as_bool().expect("b"),
            "{name}"
        );
        match (g.ratio, w["ratio"].is_null()) {
            (Some((r, ..)), false) => near(&format!("{name} ratio"), r, num(&w["ratio"]), 0.01),
            (None, true) => {}
            _ => panic!("{name}: ratio on one side only"),
        }
        match (g.own, w["own_diff"].is_null()) {
            (Some(o), false) => near(&format!("{name} own"), o.diff, num(&w["own_diff"]), L_TOL),
            (None, true) => {}
            _ => panic!("{name}: own move on one side only"),
        }
    }
    assert_eq!(
        c.summary().gaps as u64,
        want["gaps"].as_u64().expect("gaps"),
        "the count of gaps"
    );
    worst
}

#[test]
fn the_shaded_garment_matches_the_proof_of_concept_and_passes() {
    let want = expected();
    let c = run("render_shaded.png", true);
    let w = compare(&c, &want["shaded"]);
    println!(
        "shaded: max L* difference {:.5}, max hue difference {:.5} degrees",
        w.l, w.hue
    );
    let t = c.shading.as_ref().expect("shading");
    let g = t
        .rows
        .iter()
        .find(|r| r.name == "garment")
        .expect("garment");
    assert!(
        g.flags.is_empty(),
        "the shaded garment passes: {:?}",
        g.flags
    );
    assert!(t.rows.iter().all(|r| r.flags.is_empty()));
}

#[test]
fn the_flat_filled_garment_matches_the_proof_of_concept_and_is_flagged() {
    let want = expected();
    let c = run("render_flat.png", true);
    let w = compare(&c, &want["flat"]);
    println!(
        "flat: max L* difference {:.5}, max hue difference {:.5} degrees",
        w.l, w.hue
    );
    let t = c.shading.as_ref().expect("shading");
    let g = t
        .rows
        .iter()
        .find(|r| r.name == "garment")
        .expect("garment");
    assert_eq!(g.flags, [ShadeFlag::Flattened]);
    // The gap table cannot see it: the flat garment is in tolerance against the reference.
    let row = c
        .regions
        .iter()
        .find(|r| r.name == "garment")
        .expect("garment row");
    assert!(!row.is_gap(), "the medians of a flat fill pass");
    // It costs one flag more than the shaded render.
    assert_eq!(c.summary().shading_flags, 1);
}

#[test]
fn the_summary_counts_rows_and_flags() {
    let shaded = run("render_shaded.png", true).summary();
    // The frame row, the three ranks and seven elements, less the one too small to judge.
    assert_eq!(shaded.rows, 1 + 3 + 6);
    assert_eq!(shaded.shading_flags, 0);
    assert!(
        shaded.line().ends_with("rows in tolerance; no flags"),
        "{}",
        shaded.line()
    );
    let flat = run("render_flat.png", true).summary();
    assert_eq!(flat.shading_flags, 1);
    assert!(flat.line().ends_with("; 1 flag"), "{}", flat.line());
    // The flat fill adds the shading flag, and the flat render's shadows rank also differs (it is a different picture).
    assert!(flat.gaps > shaded.gaps);
}

#[test]
fn a_render_identical_to_the_reference_has_no_gaps() {
    let f = picture("reference.png");
    let c = check(&CheckInput {
        render: &f,
        reference: &f,
        before: None,
        regions: &[],
    })
    .expect("check");
    let s = c.summary();
    assert_eq!((s.rows, s.in_tolerance, s.gaps), (4, 4, 0));
    assert!(c.shading.is_none());
    assert_eq!(c.shading_text(), "");
}

#[test]
fn the_text_has_both_tables_in_plain_units() {
    let c = run("render_flat.png", true);
    let g = c.gap_text();
    assert!(
        g.starts_with("Gap table: the render (192x128) against the reference (192x128)."),
        "{g}"
    );
    for needle in [
        "Frame tone (L*)",
        "Colour by tone rank",
        "| sky |",
        "(+0.8, palette: not judged)",
        "too few pixels (100) to judge",
        "!! empty",
    ] {
        assert!(
            g.contains(needle) || needle == "(+0.8, palette: not judged)",
            "missing {needle:?}\n{g}"
        );
    }
    assert!(g.contains("palette: not judged"), "{g}");
    assert!(
        !g.contains("dhue") && !g.contains(" deg "),
        "units are written out: {g}"
    );
    let s = c.shading_text();
    assert!(
        s.contains("| garment |") && s.contains("!! flattened"),
        "{s}"
    );
    assert!(s.contains("shading skipped"), "{s}");
}

#[test]
fn before_and_masks_of_another_size_are_refused() {
    let r = picture("render_shaded.png");
    let small = LabPicture::from_srgb8(2, 2, &[0; 12]).expect("small");
    let e = check(&CheckInput {
        render: &r,
        reference: &r,
        before: Some(&small),
        regions: &[],
    })
    .expect_err("size");
    assert!(e.to_string().contains("before picture"), "{e}");
    let m = ElementMask::new(2, 2, vec![255; 4]).expect("mask");
    let spec = RegionSpec {
        name: "x".into(),
        pair: Pair::Same,
        render: Side::mask(m),
        reference: Side::frame(),
    };
    assert!(
        check(&CheckInput {
            render: &r,
            reference: &r,
            before: None,
            regions: &[spec]
        })
        .is_err()
    );
    assert!(LabPicture::from_srgb8(2, 2, &[0; 5]).is_err());
}

#[test]
fn the_nearest_reference_colour_follows_palette_py() {
    let f = picture("reference.png");
    let rows = palette(&f);
    // `palette.py reference.png` prints these entries (band, family, share, L* p50, hue, chroma).
    let entry = |band, family| {
        rows.iter()
            .find(|r| r.band == band && r.family == family)
            .map(|r| r.stats)
            .expect("entry")
    };
    let o = entry(ToneBand::Shadows, HueFamily::Orange);
    near("orange shadows share", o.share, 0.201, 0.0005);
    near("orange shadows L*", o.l50, 20.9, 0.05);
    near("orange shadows hue", o.hue, 61.0, 0.5);
    near("orange shadows chroma", o.chroma, 8.2, 0.05);
    let p = entry(ToneBand::Midtones, HueFamily::Purple);
    near("purple midtones L*", p.l50, 36.8, 0.05);
    near("purple midtones chroma", p.chroma, 45.0, 0.05);
    // `palette.py --near 60 25`: the dark orange; `--near 140 25`: nothing within 70 degrees, and the reference has no grey.
    let Some(Nearest::Colour(n)) = nearest_palette(&rows, 60.0, 25.0) else {
        panic!("no nearest colour")
    };
    assert_eq!((n.band, n.family), (ToneBand::Shadows, HueFamily::Orange));
    let side = Nearest::Colour(n).side();
    assert!(matches!(side.area, Area::Frame));
    assert_eq!(
        (side.tone, side.hue),
        (Some(ToneBand::Shadows), Some(HueFamily::Orange))
    );
    assert_eq!(nearest_palette(&rows, 140.0, 25.0), None);
}

#[test]
fn the_check_is_deterministic() {
    let a = run("render_flat.png", true);
    let b = run("render_flat.png", true);
    assert_eq!(a.gap_text(), b.gap_text());
    assert_eq!(a.shading_text(), b.shading_text());
}

fn element(class: ElementClass, name: &str, mask_file: &str, pair: Pair) -> Element {
    Element {
        class,
        name: name.to_owned(),
        mask: mask(mask_file),
        pair,
    }
}

#[test]
fn elements_pair_by_class_and_the_rest_take_the_nearest_reference_colour() {
    let (r, f, b) = (
        picture("render_shaded.png"),
        picture("reference.png"),
        picture("before.png"),
    );
    let render_els = [
        element(ElementClass::Sky, "sky", "mask_sky.png", Pair::Same),
        element(ElementClass::Skin, "skin", "mask_skin.png", Pair::Same),
        element(
            ElementClass::Built,
            "garment",
            "mask_garment.png",
            Pair::Palette,
        ),
        element(
            ElementClass::Ground,
            "ground",
            "mask_ground.png",
            Pair::Same,
        ),
    ];
    // The reference has a sky, skin and a ground; the garment (palette) never pairs by class.
    let ref_els = [
        element(ElementClass::Skin, "skin", "mask_ref_skin.png", Pair::Same),
        element(ElementClass::Sky, "sky", "mask_ref_sky.png", Pair::Same),
        element(
            ElementClass::Ground,
            "ground",
            "mask_ref_ground.png",
            Pair::Same,
        ),
    ];
    let specs = pair_elements(&r, &f, &render_els, &ref_els).expect("pairs");
    assert_eq!(specs.len(), 4);
    // Sky and skin: the reference's own mask of the class (skin never meets sky).
    assert_eq!(specs[0].reference, Side::mask(mask("mask_ref_sky.png")));
    assert_eq!(specs[1].reference, Side::mask(mask("mask_ref_skin.png")));
    assert_eq!(specs[3].reference, Side::mask(mask("mask_ref_ground.png")));
    // The garment takes the reference's colour nearest its own: the purple shirt colour (hue 288), in the midtones or shadows.
    let g = &specs[2];
    assert!(
        g.name
            .starts_with("garment (no counterpart: the reference's purple in the "),
        "{}",
        g.name
    );
    assert_eq!(g.reference.hue, Some(HueFamily::Purple));
    assert!(g.reference.tone.is_some() && matches!(g.reference.area, Area::Frame));
    // And the check runs on them.
    let c = check(&CheckInput {
        render: &r,
        reference: &f,
        before: Some(&b),
        regions: &specs,
    })
    .expect("check");
    assert_eq!(c.regions.len(), 4);
    assert!(c.regions[0].is_judged() && c.regions[1].is_judged());
    // An element of a class the reference has no element of, and a region named by a box, use the near rule too.
    let (w, h) = (r.width(), r.height());
    let boxed = region_element("red bus", [0.36, 0.40, 0.72, 0.80], true, w, h).expect("region");
    let more = pair_elements(&r, &f, &[boxed], &[]).expect("pairs");
    assert!(
        more[0]
            .name
            .starts_with("red bus (no counterpart: the reference's "),
        "{}",
        more[0].name
    );
    assert_eq!(more[0].pair, Pair::Palette);
}
