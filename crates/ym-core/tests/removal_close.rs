//! Removals close to one another, or to the photo's edge, come out as clean as one alone (`docs/37` sections 3.8 and 4.2).
//!
//! The photo is a noiseless horizontal ramp with a dark disc wherever a removal is put, so the truth is the ramp itself. A removal's
//! **error** is the largest difference from the truth, in stops, over the pixels near its marks. The yardstick of every case is the
//! same removal alone on the same ramp: close ones may not be worse than the worst of them alone by more than [`SLACK_STOPS`].
//!
//! Heal is the real search. Fill is a double whose content is the truth made darker by [`DARKER_CODES`], as a model's content is
//! off: the tone membrane of section 4.2 has to put all of it back, and a rim sample that says "no mismatch" leaves it dark.
mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use serde_json::{Value, json};
use ym_color::display::OutputTarget;
use ym_color::mask_raster::Area;
use ym_color::removal::ContentGrid;
use ym_core::pipeline::{
    FullImage, FullRequest, FullTarget, NeutralOnly, PhotoSource, RemovalAnalyser, RenderOptions,
    Renderer,
};
use ym_core::settings::{DevelopSettings, ExposureSetting};
use ym_gpu::queue::CancelToken;
use ym_removal::analysis::{
    CompositeSource, FieldError, FieldSource, HealSource, PieceField, PieceRequest,
};
use ym_removal::holes::Resolved;

const MODEL: &str = "ILCE-7RM4";
const W: u32 = 1200;
const H: u32 = 800;
/// The radius of a spot in pixels (0.6 % of the long edge).
const RADIUS: f64 = 7.2;
/// The dark disc painted under every spot.
const MARK: f64 = 5.0;
/// How much darker than the truth the Fill double's content is, in LogC4 codes (0.77 stops).
const DARKER_CODES: f64 = 0.05;
/// The most a removal may be worse next to another than alone, in stops. A rim sample that says nothing where it has no band
/// leaves a good part of [`DARKER_CODES`] (0.5 to 5.5 stops measured); one alone is 0.001 stops.
const SLACK_STOPS: f64 = 0.01;
/// The most one Fill may be off at three stops up or down, in stops: a capped correction leaves about a stop, and the
/// content's constant shift is not exactly a gain where LogC4 is not logarithmic.
const LIFTED_STOPS: f64 = 0.1;

/// A Fill whose content is the ramp, darker. The ramp does not change down a column, so a row far from the spots is the truth.
struct DarkerFill;

impl FieldSource for DarkerFill {
    fn id(&self) -> String {
        "darker".to_owned()
    }

    fn builds(&self, resolved: Resolved) -> bool {
        resolved == Resolved::Fill
    }

    fn make(&self, req: &PieceRequest<'_>) -> Result<PieceField, FieldError> {
        let m = req.mask.window;
        let x0 = (m.x - 16).max(0);
        let x1 = (m.x1() + 16).min(req.frame.w as i64);
        let y0 = (m.y - 16).max(0);
        let y1 = (m.y1() + 16).min(req.frame.h as i64);
        let row = req.picture.window(Area {
            x: x0,
            y: 16,
            w: (x1 - x0) as usize,
            h: 1,
        })?;
        let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
        let mut data = Vec::with_capacity(w * h * 3);
        for _ in 0..h {
            for v in row.data() {
                data.extend(v.map(|c| (c - DARKER_CODES) as f32));
            }
        }
        let content = ContentGrid::new(
            [x0 as f64 - 0.5, y0 as f64 - 0.5],
            [w as f64, h as f64],
            w,
            h,
            data,
        )?;
        Ok(PieceField::Fill {
            content,
            offsets: None,
        })
    }
}

/// The ramp with a dark disc at each of `marks` (photo pixels).
fn photo(marks: &[[f64; 2]]) -> Developed {
    photo_at(marks, 0.5)
}

/// [`photo`] with the ramp's peak at `level` of the raw range.
fn photo_at(marks: &[[f64; 2]], level: f64) -> Developed {
    let scene = Scene::new(W, H, light("sony-ilce-7rm4", 4800.0), Layout::Ramp, level);
    let mut mosaic = scene.mosaic();
    for y in 0..H {
        for x in 0..W {
            let (px, py) = (f64::from(x), f64::from(y));
            if marks.iter().any(|m| (px - m[0]).hypot(py - m[1]) <= MARK) {
                let i = (y * W + x) as usize;
                mosaic[i] = (scene.black + 0.3 * (f64::from(mosaic[i]) - scene.black)) as u16;
            }
        }
    }
    let dir = tempfile::tempdir().expect("temp dir");
    scene
        .builder(MODEL)
        .write_to(&dir.path().join("DSC00001.ARW"), &mosaic)
        .expect("write the raw");
    Developed::open(dir)
}

fn renderer() -> Renderer {
    renderer_tiled(0, RenderOptions::default().full_tile_px)
}

fn renderer_tiled(threads: usize, full_tile_px: usize) -> Renderer {
    let analyser = RemovalAnalyser::fake(Arc::new(CompositeSource::new(
        Arc::new(HealSource::new()),
        Arc::new(DarkerFill),
    )));
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            removal_analyser: Some(analyser),
            data_root: Some(data_root()),
            gpu: None,
            threads,
            full_tile_px,
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

fn spot(id: u32, at: [f64; 2], method: &str) -> Value {
    json!({ "id": id, "method": method, "select": { "kind": "spot",
        "center": [(at[0] + 0.5) / f64::from(W), (at[1] + 0.5) / f64::from(H)],
        "radius": RADIUS / f64::from(W) } })
}

/// One brush removal of a dab at each of `at`.
fn dabs(at: &[[f64; 2]], method: &str) -> Value {
    let stroke = |p: [f64; 2]| {
        let p = [(p[0] + 0.5) / f64::from(W), (p[1] + 0.5) / f64::from(H)];
        json!({ "size": 2.0 * RADIUS / f64::from(W), "hardness": 1.0, "erase": false, "points": [p, p] })
    };
    json!({ "id": 1, "method": method, "select": { "kind": "brush", "grow": 0, "refine": 0,
        "strokes": at.iter().map(|&p| stroke(p)).collect::<Vec<_>>() } })
}

/// The Removal nodes (ids 2, 3, ...) in a line after Main.
fn settings(nodes: &[Vec<Value>]) -> DevelopSettings {
    let link = |from: Value, to: Value| json!({ "from": { "node": from, "port": "picture" }, "to": { "node": to, "port": "picture" } });
    let mut items = vec![json!({ "id": 1 })];
    let mut links = Vec::new();
    let mut from = json!("input");
    links.push(link(from, json!(1)));
    from = json!(1);
    for (i, removals) in nodes.iter().enumerate() {
        let id = i as u32 + 2;
        items.push(json!({ "id": id, "kind": "removal", "pos": [id, 0.0], "removals": removals }));
        links.push(link(from, json!(id)));
        from = json!(id);
    }
    links.push(link(from, json!("output")));
    let doc = json!({ "nodes": { "items": items, "links": links } });
    let mut out = serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a valid graph")
        .0;
    plain_input(&mut out);
    out
}

/// No sharpening and no noise reduction: they would spread a mark past its hole and hide small errors under a floor.
fn plain_input(s: &mut DevelopSettings) {
    let input = s.input_mut();
    input.exposure = ExposureSetting::manual_ev(0.0);
    input.sharpen =
        serde_json::from_value(json!({ "kind": "manual", "amount": 0.0, "radius_px": 1.0 }))
            .expect("sharpen");
    input.noise_reduction = serde_json::from_value(
        json!({ "kind": "manual", "luminance": 0.0, "color": 0.0, "detail": 50.0 }),
    )
    .expect("noise reduction");
}

fn display(r: &Renderer, src: &PhotoSource) -> FullImage {
    r.render_full(
        src,
        &FullRequest {
            target: FullTarget::DisplayLinear(OutputTarget::Srgb),
        },
        &CancelToken::new(),
    )
    .expect("render")
}

/// The largest difference from `truth`, in stops, within 2.5 radii of any of `marks`.
fn error_stops(
    r: &Renderer,
    d: &Developed,
    truth: &FullImage,
    marks: &[[f64; 2]],
    nodes: &[Vec<Value>],
) -> f64 {
    r.navigate(d.id);
    let src = d.source().with_settings(settings(nodes));
    let _ = r.removals_viewer(&src).expect("views");
    let end = Instant::now() + Duration::from_secs(120);
    while r.removal_worker_alive(d.id) {
        assert!(
            Instant::now() < end,
            "timed out waiting for the removal worker"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let set = r.removals_viewer(&src).expect("views");
    if let Some((node, id, why)) = set.first_failure() {
        panic!("removal {id} of node {node}: {why:?}");
    }
    worst_stops(&display(r, &src), truth, marks)
}

/// The largest difference of `out` from `truth`, in stops, within 2.5 radii of any of `marks`.
fn worst_stops(out: &FullImage, truth: &FullImage, marks: &[[f64; 2]]) -> f64 {
    let mut worst = 0.0f64;
    for y in 0..H {
        for x in 0..W {
            let (px, py) = (f64::from(x), f64::from(y));
            if !marks
                .iter()
                .any(|m| (px - m[0]).hypot(py - m[1]) <= 2.5 * RADIUS)
            {
                continue;
            }
            let i = (y * W + x) as usize * 3;
            for c in 0..3 {
                let stops = ((f64::from(out.rgb[i + c]) + 1e-4)
                    / (f64::from(truth.rgb[i + c]) + 1e-4))
                    .log2();
                worst = worst.max(stops.abs());
            }
        }
    }
    worst
}

/// The truth: the ramp with no mark and no removal.
fn truth() -> FullImage {
    let d = photo(&[]);
    display(&renderer(), &d.source().with_settings(settings(&[])))
}

/// The error of one removal of `at` alone on the ramp.
fn alone(truth: &FullImage, at: [f64; 2], method: &str) -> f64 {
    let d = photo(&[at]);
    error_stops(&renderer(), &d, truth, &[at], &[vec![spot(1, at, method)]])
}

const A: [f64; 2] = [600.0, 400.0];

fn right_of(a: [f64; 2], by: f64) -> [f64; 2] {
    [a[0] + by, a[1]]
}

/// Two removals of one node, two nodes, and two pieces of one brush removal, at distances from holes that overlap (10 px between
/// centres) and touch (14 px) to well apart (60 px).
fn close_case(method: &str) {
    let truth = truth();
    let mut report = Vec::new();
    let mut failed = false;
    let mut check = |name: String, got: f64, yard: f64| {
        let line = format!("{method} {name}: {got:.3} stops (alone {yard:.3})");
        failed |= got > yard + SLACK_STOPS;
        eprintln!("{line}");
        report.push(line);
    };
    for by in [10.0, 14.0, 20.0, 35.0, 60.0] {
        let b = right_of(A, by);
        let yard = alone(&truth, A, method).max(alone(&truth, b, method));
        let d = photo(&[A, b]);
        let one = [vec![spot(1, A, method), spot(2, b, method)]];
        check(
            format!("two removals {by} px"),
            error_stops(&renderer(), &d, &truth, &[A, b], &one),
            yard,
        );
        // Two nodes: the mark is under the first node's spot only (the first node cannot know what a later one will take
        // out), and the second node's spot is over clean ramp next to it.
        let first = photo(&[A]);
        let two = [vec![spot(1, A, method)], vec![spot(1, b, method)]];
        check(
            format!("two nodes {by} px"),
            error_stops(&renderer(), &first, &truth, &[A, b], &two),
            yard,
        );
        if by >= 20.0 {
            let one_dab = |at: [f64; 2]| {
                let d = photo(&[at]);
                error_stops(&renderer(), &d, &truth, &[at], &[vec![dabs(&[at], method)]])
            };
            let yard = one_dab(A).max(one_dab(b));
            check(
                format!("two dabs of one removal {by} px"),
                error_stops(
                    &renderer(),
                    &d,
                    &truth,
                    &[A, b],
                    &[vec![dabs(&[A, b], method)]],
                ),
                yard,
            );
        }
    }
    println!("{}", report.join("\n"));
    assert!(!failed, "{}", report.join("\n"));
}

#[test]
fn fills_close_together_are_as_clean_as_one_alone() {
    close_case("fill");
}

#[test]
fn heals_close_together_are_as_clean_as_one_alone() {
    close_case("heal");
}

/// A hole cut by the photo's edge or corner has rim samples with no band there.
#[test]
fn a_removal_at_the_edge_or_the_corner_is_as_clean_as_one_in_the_middle() {
    let truth = truth();
    let mut report = Vec::new();
    let mut failed = false;
    for method in ["fill", "heal"] {
        let yard = alone(&truth, A, method);
        for at in [
            [2.0, 400.0],
            [600.0, 2.0],
            [f64::from(W) - 3.0, 400.0],
            [2.0, 2.0],
            [f64::from(W) - 3.0, f64::from(H) - 3.0],
        ] {
            let got = alone(&truth, at, method);
            failed |= got > yard + SLACK_STOPS;
            report.push(format!(
                "{method} at {at:?}: {got:.3} stops (middle {yard:.3})"
            ));
        }
    }
    println!("{}", report.join("\n"));
    assert!(!failed, "{}", report.join("\n"));
}

/// A Fill's content is made at Input exposure 0 EV (section 3.2), so the whole of a later lift is in the rim mismatch: the cap
/// (section 4.2) must let it through, whether the lift is the Input's exposure or Main's. One removal, away from the edge.
#[test]
fn a_fill_is_as_clean_three_stops_up_or_down() {
    // The error of a Fill of `A` over the ramp with `edit` made to the settings of both it and the truth.
    let run = |level: f64, edit: &dyn Fn(&mut DevelopSettings)| {
        let render = |marks: &[[f64; 2]], nodes: &[Vec<Value>]| {
            let d = photo_at(marks, level);
            let r = renderer();
            let mut s = settings(nodes);
            edit(&mut s);
            r.navigate(d.id);
            let src = d.source().with_settings(s);
            let _ = r.removals_viewer(&src).expect("views");
            let end = Instant::now() + Duration::from_secs(120);
            while r.removal_worker_alive(d.id) {
                assert!(Instant::now() < end, "timed out");
                std::thread::sleep(Duration::from_millis(5));
            }
            display(&r, &src)
        };
        let truth = render(&[], &[]);
        let out = render(&[A], &[vec![spot(1, A, "fill")]]);
        worst_stops(&out, &truth, &[A])
    };
    let input = |ev: f64| {
        move |s: &mut DevelopSettings| s.input_mut().exposure = ExposureSetting::manual_ev(ev)
    };
    let main = |ev: f64| {
        move |s: &mut DevelopSettings| {
            let mut doc = serde_json::to_value(&*s).expect("a document");
            doc["nodes"]["items"]
                .as_array_mut()
                .expect("nodes")
                .iter_mut()
                .find(|n| n["id"] == 1)
                .expect("Main")["trim"]["exposure_ev"] = json!(ev);
            *s = serde_json::from_value(doc).expect("a document");
        }
    };
    let cases = [
        ("Input 0", 0.1, run(0.1, &input(0.0))),
        ("Input +3", 0.1, run(0.1, &input(3.0))),
        ("Input -3", 0.95, run(0.95, &input(-3.0))),
        ("Input -4", 0.95, run(0.95, &input(-4.0))),
        ("Main +3", 0.1, run(0.1, &main(3.0))),
        ("Main -3", 0.95, run(0.95, &main(-3.0))),
        ("Main -4", 0.95, run(0.95, &main(-4.0))),
    ];
    let report: Vec<String> = cases
        .iter()
        .map(|(n, level, e)| format!("{n} (ramp {level}): {e:.3} stops"))
        .collect();
    println!("{}", report.join("\n"));
    assert!(
        cases.iter().all(|c| c.2 <= LIFTED_STOPS),
        "{}",
        report.join("\n")
    );
}

/// A Fill whose content is the picture 48 rows higher (an even step, so the mosaic and its demosaic repeat). The ramp and the stripes do
/// not change down a column, so that is the truth.
struct FarFill;

impl FieldSource for FarFill {
    fn id(&self) -> String {
        "far".to_owned()
    }

    fn builds(&self, resolved: Resolved) -> bool {
        resolved == Resolved::Fill
    }

    fn make(&self, req: &PieceRequest<'_>) -> Result<PieceField, FieldError> {
        let m = req.mask.window;
        let x0 = (m.x - 16).max(0);
        let x1 = (m.x1() + 16).min(req.frame.w as i64);
        let y0 = (m.y - 16).max(0);
        let y1 = (m.y1() + 16).min(req.frame.h as i64);
        let row = req.picture.window(Area {
            x: x0,
            y: y0 - 48,
            w: (x1 - x0) as usize,
            h: (y1 - y0) as usize,
        })?;
        let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
        let mut data = Vec::with_capacity(w * h * 3);
        for v in row.data() {
            data.extend(v.map(|c| c as f32));
        }
        let content = ContentGrid::new(
            [x0 as f64 - 0.5, y0 as f64 - 0.5],
            [w as f64, h as f64],
            w,
            h,
            data,
        )?;
        Ok(PieceField::Fill {
            content,
            offsets: None,
        })
    }
}

/// Stripes 8 px wide down the photo, in turn mid grey, red and nearly black, so a spot on [`A`] has a mid tone under it and a
/// rim that is mostly dark or strongly coloured.
fn striped(marks: &[[f64; 2]]) -> Developed {
    let scene = Scene::new(W, H, light("sony-ilce-7rm4", 4800.0), Layout::Uniform, 0.3);
    let mut mosaic = scene.mosaic();
    for y in 0..H {
        for x in 0..W {
            let c = [0usize, 1, 1, 2][((y & 1) * 2 + (x & 1)) as usize];
            let factor = match ((x + 4 + 24 - A[0] as u32 % 24) / 8) % 3 {
                0 => [1.0; 3],
                1 => [1.0, 0.08, 0.06],
                _ => [0.03; 3],
            }[c];
            let dark = marks
                .iter()
                .any(|m| (f64::from(x) - m[0]).hypot(f64::from(y) - m[1]) <= MARK);
            let i = (y * W + x) as usize;
            let signal = factor * if dark { 0.3 } else { 1.0 };
            mosaic[i] = (scene.black + signal * (f64::from(mosaic[i]) - scene.black)) as u16;
        }
    }
    let dir = tempfile::tempdir().expect("temp dir");
    scene
        .builder(MODEL)
        .write_to(&dir.path().join("DSC00001.ARW"), &mosaic)
        .expect("write the raw");
    Developed::open(dir)
}

/// The largest difference in sRGB 8-bit codes between the two pictures' means down each column of the spot of [`A`], in any
/// channel. The stripes run down the photo, so a column's mean is its tone; the grain, which differs from pixel to pixel,
/// averages out.
fn worst_codes(out: &FullImage, truth: &FullImage) -> f64 {
    let code = |v: f64| {
        let v = v.clamp(0.0, 1.0);
        255.0
            * if v <= 0.003_130_8 {
                12.92 * v
            } else {
                1.055 * v.powf(1.0 / 2.4) - 0.055
            }
    };
    let reach = RADIUS.floor() as i64;
    let mut worst = 0.0f64;
    for dx in -reach..=reach {
        let half = (RADIUS * RADIUS - (dx * dx) as f64).sqrt().floor() as i64;
        for c in 0..3 {
            let mean = |img: &FullImage| {
                let sum: f64 = (-half..=half)
                    .map(|dy| {
                        let (x, y) = (A[0] as i64 + dx, A[1] as i64 + dy);
                        f64::from(img.rgb[(y * i64::from(W) + x) as usize * 3 + c])
                    })
                    .sum();
                sum / (2 * half + 1) as f64
            };
            worst = worst.max((code(mean(out)) - code(mean(truth))).abs());
        }
    }
    worst
}

/// OR-F19: the content of a Fill is made at Input exposure 0 EV and here is exactly right there. At any other exposure the fill
/// must still be the picture: a LogC4 offset taken from a dark or red rim moves the mid tone under the spot by far too little.
/// One analysis serves every exposure, and tiles and threads give the same bits.
///
/// The limits: the content is a double (rows of the photo itself), so only the move of the content is tested, not what a model
/// makes, and the scene is noiseless, at the default highlight range, with no crop, turn or lens change. The bound of 6 sRGB
/// codes is above the double's own miss (the demosaic of a stripe's edge column, 0.1 codes at 0 EV, 5 at +4 EV).
#[test]
fn a_fill_on_a_dark_and_red_rim_keeps_its_colour_at_any_exposure() {
    // The double's content, exact: no darker.
    let renderer = |tile: usize, threads: usize| {
        let analyser = RemovalAnalyser::fake(Arc::new(CompositeSource::new(
            Arc::new(HealSource::new()),
            Arc::new(FarFill),
        )));
        Renderer::new(
            Arc::new(NeutralOnly),
            RenderOptions {
                removal_analyser: Some(analyser),
                data_root: Some(data_root()),
                gpu: None,
                threads,
                full_tile_px: tile,
                ..RenderOptions::default()
            },
        )
        .expect("render thread")
    };
    let (marked, clean) = (striped(&[A]), striped(&[]));
    let at = |d: &Developed, nodes: &[Vec<Value>], ev: f64| {
        let mut s = settings(nodes);
        s.input_mut().exposure = ExposureSetting::manual_ev(ev);
        d.source().with_settings(s)
    };
    let fill = [vec![spot(1, A, "fill")]];
    let (r, plain) = (
        renderer(0, RenderOptions::default().full_tile_px),
        renderer(0, RenderOptions::default().full_tile_px),
    );
    r.navigate(marked.id);
    let _ = r.removals_viewer(&at(&marked, &fill, 0.0)).expect("views");
    let end = Instant::now() + Duration::from_secs(120);
    while r.removal_worker_alive(marked.id) {
        assert!(Instant::now() < end, "timed out");
        std::thread::sleep(Duration::from_millis(5));
    }
    let analyses = r.removal_analyses(marked.id);
    let mut report = Vec::new();
    let mut worst = 0.0f64;
    for ev in [0.0, -4.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0] {
        let got = worst_codes(
            &display(&r, &at(&marked, &fill, ev)),
            &display(&plain, &at(&clean, &[], ev)),
        );
        worst = worst.max(got);
        report.push(format!("{ev:+} EV: {got:.2} codes"));
    }
    println!("{}", report.join("\n"));
    assert_eq!(r.removal_analyses(marked.id), analyses);
    assert!(worst <= 6.0, "{}", report.join("\n"));

    let src = at(&marked, &fill, -2.0);
    let whole = display(&r, &src);
    for (tile, threads) in [(64, 1), (101, 3)] {
        let other = renderer(tile, threads);
        other.navigate(marked.id);
        let _ = other.removals_viewer(&src).expect("views");
        while other.removal_worker_alive(marked.id) {
            assert!(Instant::now() < end + Duration::from_secs(120), "timed out");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            display(&other, &src).rgb == whole.rgb,
            "tile {tile}, {threads} threads"
        );
    }
}

/// [`settings`] of one Fill on [`A`] behind a Main with the controls of `main` (the fields of a node in a settings file), at
/// Input exposure `ev`.
fn graded_fill(main: &Value, removals: &[Vec<Value>], ev: f64) -> DevelopSettings {
    let mut s = settings(removals);
    let mut doc = serde_json::to_value(&s).expect("settings");
    let node = doc["nodes"]["items"]
        .as_array_mut()
        .expect("nodes")
        .iter_mut()
        .find(|n| n["id"] == 1)
        .expect("Main");
    for (key, value) in main.as_object().expect("controls") {
        node[key] = value.clone();
    }
    s = serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a valid graph")
        .0;
    s.input_mut().exposure = ExposureSetting::manual_ev(ev);
    s
}

/// OR-F20: the content of a Fill is made from a picture no node has graded, and Main stands before the removal node. The fill
/// must be the picture with Main's trim and grade, also together with an Input exposure, with one analysis for all of them
/// and the same bits for any tiles and threads. The double and the bound are OR-F19's.
#[test]
fn a_fill_goes_through_the_grade_of_the_nodes_before_it() {
    let renderer = |tile: usize, threads: usize| {
        let analyser = RemovalAnalyser::fake(Arc::new(CompositeSource::new(
            Arc::new(HealSource::new()),
            Arc::new(FarFill),
        )));
        Renderer::new(
            Arc::new(NeutralOnly),
            RenderOptions {
                removal_analyser: Some(analyser),
                data_root: Some(data_root()),
                gpu: None,
                threads,
                full_tile_px: tile,
                ..RenderOptions::default()
            },
        )
        .expect("render thread")
    };
    let manual = |v: f64| json!({ "kind": "manual", "value": v });
    let cases = [
        (
            "trim -2 EV",
            json!({ "trim": { "exposure_ev": -2.0 } }),
            0.0,
        ),
        ("trim +2 EV", json!({ "trim": { "exposure_ev": 2.0 } }), 0.0),
        (
            "temperature +60",
            json!({ "trim": { "temperature": 60.0 } }),
            0.0,
        ),
        (
            "shadows -60",
            json!({ "grade": { "shadows": manual(-60.0) } }),
            0.0,
        ),
        (
            "black +60",
            json!({ "grade": { "black": manual(60.0) } }),
            0.0,
        ),
        (
            "contrast +60",
            json!({ "grade": { "contrast": manual(60.0) } }),
            0.0,
        ),
        (
            "trim +2 EV at -2 EV",
            json!({ "trim": { "exposure_ev": 2.0 } }),
            -2.0,
        ),
        (
            "contrast +60 at -2 EV",
            json!({ "grade": { "contrast": manual(60.0) } }),
            -2.0,
        ),
    ];
    let (marked, clean) = (striped(&[A]), striped(&[]));
    let fill = [vec![spot(1, A, "fill")]];
    let (r, plain) = (
        renderer(0, RenderOptions::default().full_tile_px),
        renderer(0, RenderOptions::default().full_tile_px),
    );
    let views = |r: &Renderer, src: &PhotoSource| {
        r.navigate(marked.id);
        let _ = r.removals_viewer(src).expect("views");
        let end = Instant::now() + Duration::from_secs(120);
        while r.removal_worker_alive(marked.id) {
            assert!(Instant::now() < end, "timed out");
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    let neutral = json!({});
    views(
        &r,
        &marked
            .source()
            .with_settings(graded_fill(&neutral, &fill, 0.0)),
    );
    let analyses = r.removal_analyses(marked.id);
    let mut report = Vec::new();
    let mut worst = 0.0f64;
    for (name, main, ev) in &cases {
        let got = worst_codes(
            &display(
                &r,
                &marked.source().with_settings(graded_fill(main, &fill, *ev)),
            ),
            &display(
                &plain,
                &clean.source().with_settings(graded_fill(main, &[], *ev)),
            ),
        );
        worst = worst.max(got);
        report.push(format!("{name}: {got:.2} codes"));
    }
    println!("{}", report.join("\n"));
    assert_eq!(r.removal_analyses(marked.id), analyses);
    assert!(worst <= 6.0, "{}", report.join("\n"));

    let src = marked
        .source()
        .with_settings(graded_fill(&cases[3].1, &fill, -1.0));
    let whole = display(&r, &src);
    for (tile, threads) in [(64, 1), (101, 3)] {
        let other = renderer(tile, threads);
        views(&other, &src);
        assert!(
            display(&other, &src).rgb == whole.rgb,
            "tile {tile}, {threads} threads"
        );
    }
}

/// Touching and overlapping spots and one in a corner, of both methods: the same bits for any tile size, on 1, 3 and 4 threads
/// and whatever the order of the list (`docs/37` section 3.8).
#[test]
fn close_removals_give_the_same_bits_for_any_tiles_threads_and_order() {
    let marks = [A, right_of(A, 10.0), right_of(A, 60.0), [2.0, 2.0]];
    let d = photo(&marks);
    for method in ["heal", "fill"] {
        let list: Vec<Value> = marks
            .iter()
            .zip(1..)
            .map(|(&m, id)| spot(id, m, method))
            .collect();
        let render = |threads: usize, tile: usize, list: Vec<Value>| {
            let r = renderer_tiled(threads, tile);
            // `error_stops` settles the analyses; the second render reuses them.
            let _ = error_stops(&r, &d, &truth(), &marks, std::slice::from_ref(&list));
            display(&r, &d.source().with_settings(settings(&[list]))).rgb
        };
        let reference = render(1, 4096, list.clone());
        let reversed: Vec<Value> = list.iter().rev().cloned().collect();
        for (threads, tile) in [(3, 97), (4, 160)] {
            assert!(
                render(threads, tile, reversed.clone()) == reference,
                "{method}: {threads} threads, tiles of {tile} px, the list reversed"
            );
        }
    }
}
