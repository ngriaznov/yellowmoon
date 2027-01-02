//! Measures what a stage does under a perspective correction (`docs/40-perspective.md` section 2.6, PC-G6).
//!
//! For each stage the photo is rendered with the correction, with and without the stage, and without the
//! correction, with and without the stage. The stage's **effect** (with minus without) of the uncorrected
//! picture is carried through the correction's projective map (this file's own, in `f64`) and compared with
//! the effect in the corrected picture, so that plain resampling differences do not hide anything.
//!
//! ```text
//! YELLOWMOON_DATA=$PWD/data YM_EFFECT_OUT=/tmp/x cargo test -p ym-core --test perspective_effect \
//!     -- --ignored --nocapture
//! ```
//!
//! `YM_EFFECT_STAGES` and `YM_EFFECT_CASES` are comma-separated filters (parts of names); `YM_EFFECT_FILE` is
//! a raw file to use instead of the synthetic picture (it is read only).

// Measuring arithmetic on pictures.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

mod common;

use std::path::PathBuf;
use std::sync::Arc;

use common::*;
use serde_json::{Value, json};
use ym_color::display::OutputTarget;
use ym_color::relight_scene::AnalyticScene;
use ym_color::relight_surface::SurfaceModel;
use ym_core::pipeline::perspective::focal_diagonals;
use ym_core::pipeline::{FullImage, FullRequest, FullTarget, PhotoSource, Renderer};
use ym_core::settings::{Crop, CropAspect, DevelopSettings, NormRect, Perspective};
use ym_gpu::queue::CancelToken;

const MODEL: &str = "ILCE-7RM4";

/// One correction: the sliders and the focal length in 35 mm millimetres.
#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    v: f64,
    h: f64,
    aspect: f64,
    f35: f64,
}

const fn case(name: &'static str, v: f64, h: f64, aspect: f64, f35: f64) -> Case {
    Case {
        name,
        v,
        h,
        aspect,
        f35,
    }
}

const CASES: [Case; 8] = [
    case("v10-24mm", 10.0, 0.0, 0.0, 24.0),
    case("v20-24mm", 20.0, 0.0, 0.0, 24.0),
    case("v10-50mm", 10.0, 0.0, 0.0, 50.0),
    case("v20-50mm", 20.0, 0.0, 0.0, 50.0),
    case("limit", 30.0, 30.0, 0.0, 16.0),
    case("h20-24mm", 0.0, 20.0, 0.0, 24.0),
    case("v10h10-24mm", 10.0, 10.0, 0.0, 24.0),
    case("v10a30-24mm", 10.0, 0.0, 30.0, 24.0),
];

// ---------------------------------------------------------------------------------------------
// The map, written from `docs/40` section 2
// ---------------------------------------------------------------------------------------------

/// The corrected picture of a `w x h` canvas: where a position of it lies on the uncorrected canvas.
struct Map {
    w: f64,
    h: f64,
    f: f64,
    v: f64,
    t: f64,
    ax: f64,
    ay: f64,
    /// The middle of the bounding box of the corrected photo, and the size of the crop canvas.
    middle: (f64, f64),
    size: (f64, f64),
    /// Where the rendered frame starts on the crop canvas, pixels.
    origin: (f64, f64),
}

impl Map {
    /// `focal` is the focal length in canvas diagonals, `angles` the applied Vertical and Horizontal.
    fn new(w: f64, h: f64, focal: f64, (v, t): (f64, f64), aspect: f64) -> Self {
        let s = aspect / 100.0;
        let mut m = Self {
            w,
            h,
            f: focal * w.hypot(h),
            v: v.to_radians(),
            t: t.to_radians(),
            ax: (-s).exp2(),
            ay: s.exp2(),
            middle: (0.0, 0.0),
            size: (w, h),
            origin: (0.0, 0.0),
        };
        let corners = [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)].map(|(x, y)| m.forward(x, y));
        let span = |i: fn(&(f64, f64)) -> f64| {
            let lo = corners.iter().map(i).fold(f64::INFINITY, f64::min);
            let hi = corners.iter().map(i).fold(f64::NEG_INFINITY, f64::max);
            (lo, hi)
        };
        let (x, y) = (span(|p| p.0), span(|p| p.1));
        let g = ((x.1 - x.0) / w).max((y.1 - y.0) / h).max(1.0);
        m.middle = (f64::midpoint(x.0, x.1), f64::midpoint(y.0, y.1));
        m.size = (g * w, g * h);
        m
    }

    /// `A H`: a canvas position on the corrected plane.
    fn forward(&self, px: f64, py: f64) -> (f64, f64) {
        let (x, y) = ((px - self.w / 2.0) / self.f, (py - self.h / 2.0) / self.f);
        // Ry, then Rx.
        let (st, ct) = self.t.sin_cos();
        let (x, z) = (x * ct + st, ct - x * st);
        let (sv, cv) = self.v.sin_cos();
        let (y, z) = (y * cv - z * sv, y * sv + z * cv);
        (self.ax * self.f * x / z, self.ay * self.f * y / z)
    }

    /// The uncorrected canvas position of a position of the corrected picture.
    fn back(&self, ox: f64, oy: f64) -> (f64, f64) {
        let x = (ox + self.origin.0 - self.size.0 / 2.0 + self.middle.0) / (self.ax * self.f);
        let y = (oy + self.origin.1 - self.size.1 / 2.0 + self.middle.1) / (self.ay * self.f);
        // Rx(-v), then Ry(-t).
        let (sv, cv) = self.v.sin_cos();
        let (y, z) = (y * cv + sv, cv - y * sv);
        let (st, ct) = self.t.sin_cos();
        let (x, z) = (x * ct - z * st, x * st + z * ct);
        (self.f * x / z + self.w / 2.0, self.f * y / z + self.h / 2.0)
    }

    /// The rendered-frame position of an uncorrected canvas position.
    fn place(&self, px: f64, py: f64) -> (f64, f64) {
        let (x, y) = self.forward(px, py);
        (
            x - self.middle.0 + self.size.0 / 2.0 - self.origin.0,
            y - self.middle.1 + self.size.1 / 2.0 - self.origin.1,
        )
    }

    /// The largest frame about the middle of the crop canvas with its proportions that holds no paper (the app
    /// never stores a frame with an empty corner), as a fraction of the canvas.
    fn inside_frame(&self) -> NormRect {
        let holds = |k: f64| {
            let o = (1.0 - k) / 2.0;
            [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
                .iter()
                .all(|&(u, v)| {
                    let (x, y) = self.back((o + u * k) * self.size.0, (o + v * k) * self.size.1);
                    x >= 0.0 && y >= 0.0 && x <= self.w && y <= self.h
                })
        };
        let (mut lo, mut hi) = (0.05, 1.0);
        for _ in 0..40 {
            let mid = f64::midpoint(lo, hi);
            if holds(mid) { lo = mid } else { hi = mid }
        }
        NormRect {
            x: (1.0 - lo) / 2.0,
            y: (1.0 - lo) / 2.0,
            width: lo,
            height: lo,
        }
    }

    /// Corrected-picture pixels per uncorrected pixel at a corrected position (the square root of the area).
    fn magnification(&self, ox: f64, oy: f64) -> f64 {
        let (a, b, c) = (
            self.back(ox, oy),
            self.back(ox + 1.0, oy),
            self.back(ox, oy + 1.0),
        );
        let det = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
        1.0 / det.abs().sqrt()
    }
}

// ---------------------------------------------------------------------------------------------
// Pictures
// ---------------------------------------------------------------------------------------------

/// An sRGB-encoded picture in codes (0 to 255, not rounded).
struct Codes {
    w: usize,
    h: usize,
    d: Vec<f64>,
}

fn encode(v: f32) -> f64 {
    let v = f64::from(v).clamp(0.0, 1.0);
    255.0
        * if v <= 0.003_130_8 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
}

impl Codes {
    fn of(img: &FullImage) -> Self {
        Self {
            w: img.width,
            h: img.height,
            d: img.rgb.iter().map(|&v| encode(v)).collect(),
        }
    }

    fn minus(&self, other: &Codes) -> Codes {
        assert_eq!((self.w, self.h), (other.w, other.h), "sizes");
        Codes {
            w: self.w,
            h: self.h,
            d: self.d.iter().zip(&other.d).map(|(a, b)| a - b).collect(),
        }
    }

    /// Catmull-Rom at the continuous position `(x, y)`, pixel centres at `i + 0.5`.
    fn sample(&self, x: f64, y: f64) -> [f64; 3] {
        let (x, y) = (x - 0.5, y - 0.5);
        let (x0, y0) = (x.floor(), y.floor());
        let weights = |t: f64| {
            [
                ((-0.5 * t + 1.0) * t - 0.5) * t,
                (1.5 * t - 2.5) * t * t + 1.0,
                ((-1.5 * t + 2.0) * t + 0.5) * t,
                (0.5 * t - 0.5) * t * t,
            ]
        };
        let (wx, wy) = (weights(x - x0), weights(y - y0));
        let mut out = [0.0; 3];
        for (j, wy) in wy.iter().enumerate() {
            let yy = (y0 as i64 + j as i64 - 1).clamp(0, self.h as i64 - 1) as usize;
            for (i, wx) in wx.iter().enumerate() {
                let xx = (x0 as i64 + i as i64 - 1).clamp(0, self.w as i64 - 1) as usize;
                for (c, o) in out.iter_mut().enumerate() {
                    *o += wx * wy * self.d[3 * (yy * self.w + xx) + c];
                }
            }
        }
        out
    }

    fn save(&self, path: &std::path::Path, value: impl Fn(f64) -> f64) {
        // Reduced to at most 900 px wide, so that the kept pictures stay small.
        let step = self.w.div_ceil(900).max(1);
        let (w, h) = (self.w / step, self.h / step);
        let mut data = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    let v = self.d[3 * (y * step * self.w + x * step) + c];
                    data.push(value(v).clamp(0.0, 255.0) as u8);
                }
            }
        }
        let file = std::fs::File::create(path).expect("create a picture");
        let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w as u32, h as u32);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()
            .expect("header")
            .write_image_data(&data)
            .expect("pixels");
    }
}

// ---------------------------------------------------------------------------------------------
// The stages
// ---------------------------------------------------------------------------------------------

/// A graph of Main and one more node.
fn graph(node: &Value) -> DevelopSettings {
    let mut n = json!({ "id": 2, "pos": [1.0, 0.0] });
    n.as_object_mut()
        .expect("an object")
        .extend(node.as_object().expect("an object").clone());
    let link = |from: Value, to: Value| json!({ "from": { "node": from, "port": "picture" }, "to": { "node": to, "port": "picture" } });
    let doc = json!({ "nodes": { "items": [ { "id": 1 }, n ], "links": [
        link(json!("input"), json!(1)), link(json!(1), json!(2)), link(json!(2), json!("output")) ] } });
    serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a graph")
        .0
}

/// A corrector of +1.5 EV through a Brush of one short level stroke about `at`.
fn brushed(at: [f64; 2], grow: f64, feather: f64, refine: f64) -> Value {
    json!({ "kind": "corrector", "trim": { "exposure_ev": 1.5 }, "masks": { "invert": false, "items": [ {
        "kind": "brush", "mode": "add", "grow": grow, "feather": feather, "refine": refine,
        "strokes": [ { "size": 0.1, "hardness": 1.0, "erase": false,
            "points": [[at[0] - 0.06, at[1]], [at[0] + 0.06, at[1]]] } ] } ] } })
}

/// A stage: its name, the node with it, and the node without it (`None`: no node beside Main).
struct Stage {
    name: String,
    with: Value,
    without: Option<Value>,
    /// The places (photo fractions) whose mask widths are measured.
    mask_at: Option<[f64; 2]>,
}

fn stages() -> Vec<Stage> {
    let mut out = Vec::new();
    let places = [
        ("far", [0.28, 0.2]),
        ("mid", [0.5, 0.5]),
        ("near", [0.5, 0.72]),
    ];
    let mask = |name: String, with: Value, at: [f64; 2]| {
        let mut without = with.clone();
        without["trim"]["exposure_ev"] = json!(0.0);
        Stage {
            name,
            with,
            without: Some(without),
            mask_at: Some(at),
        }
    };
    for (place, at) in places {
        out.push(mask(
            format!("hard-{place}"),
            brushed(at, 0.0, 0.0, 0.0),
            at,
        ));
        out.push(mask(
            format!("feather-{place}"),
            brushed(at, 0.0, 0.6, 0.0),
            at,
        ));
        out.push(mask(
            format!("grow-{place}"),
            brushed(at, 1.0, 0.0, 0.0),
            at,
        ));
        out.push(mask(
            format!("refine-{place}"),
            brushed(at, 0.0, 0.0, 1.0),
            at,
        ));
        let radial = json!({ "kind": "corrector", "trim": { "exposure_ev": 1.5 }, "masks": { "items": [
            { "kind": "radial", "center": at, "radii": [0.12, 0.08], "feather": 0.4 } ] } });
        out.push(mask(format!("radial-{place}"), radial, at));
    }
    let film = |name: &str, halation: f64, grain: f64| Stage {
        name: name.to_owned(),
        with: json!({ "kind": "film", "halation": { "amount": halation, "size": 150 },
            "grain": { "amount": grain, "size": 100, "seed": 3 } }),
        without: Some(
            json!({ "kind": "film", "halation": { "amount": 0, "size": 150 },
            "grain": { "amount": 0, "size": 100, "seed": 3 } }),
        ),
        mask_at: None,
    };
    out.push(film("film-halation", 300.0, 0.0));
    out.push(film("film-grain", 0.0, 200.0));
    out.push(Stage {
        name: "blur-soft".to_owned(),
        with: json!({ "kind": "blur", "type": "soft", "soft": { "radius": 30 } }),
        without: Some(json!({ "kind": "blur", "bypass": true })),
        mask_at: None,
    });
    out.push(Stage {
        name: "relight".to_owned(),
        with: json!({ "kind": "relight", "light": { "type": "point" },
            "trim": { "exposure_ev": 1.5 } }),
        without: None,
        mask_at: None,
    });
    for (place, at) in places {
        out.push(Stage {
            name: format!("heal-{place}"),
            with: json!({ "kind": "removal", "removals": [
                { "select": { "kind": "spot", "center": at, "radius": 0.025 }, "method": "heal" } ] }),
            without: Some(json!({ "kind": "removal" })),
            mask_at: None,
        });
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Measuring
// ---------------------------------------------------------------------------------------------

fn wanted(var: &str, name: &str) -> bool {
    std::env::var(var)
        .map(|v| v.split(',').any(|p| name.contains(p)))
        .unwrap_or(true)
}

fn synthetic() -> Developed {
    let scene = Scene::new(
        1200,
        800,
        light("sony-ilce-7rm4", 5000.0),
        Layout::Uniform,
        0.16,
    )
    .noise(1e-5, 1e-7);
    Developed::new(&scene, MODEL)
}

/// A patched picture with dark dots where the Heal stages look.
fn dotted() -> Developed {
    let mut scene = Scene::new(
        1200,
        800,
        light("sony-ilce-7rm4", 5000.0),
        Layout::Patchwork,
        0.4,
    )
    .noise(2e-4, 2e-6);
    scene.seed = 9;
    let mut mosaic = scene.mosaic();
    for (fx, fy) in [(0.28, 0.2), (0.5, 0.5), (0.5, 0.72)] {
        for y in 0..800u32 {
            for x in 0..1200u32 {
                if (f64::from(x) - fx * 1200.0).hypot(f64::from(y) - fy * 800.0) < 12.0 {
                    let i = (y * 1200 + x) as usize;
                    mosaic[i] = 512 + (mosaic[i] - 512.min(mosaic[i])) / 6;
                }
            }
        }
    }
    let dir = tempfile::tempdir().expect("temp dir");
    scene
        .builder(MODEL)
        .write_to(&dir.path().join("DSC00001.ARW"), &mosaic)
        .expect("write the synthetic ARW");
    Developed::open(dir)
}

fn real(path: &std::path::Path) -> Developed {
    let dir = tempfile::tempdir().expect("temp dir");
    let name = path.file_name().expect("a file name");
    std::os::unix::fs::symlink(path, dir.path().join(name)).expect("link the raw file");
    Developed::open(dir)
}

fn with_settings(
    src: &PhotoSource,
    node: Option<&Value>,
    correction: Option<Perspective>,
    rect: NormRect,
) -> PhotoSource {
    let mut s = node.map_or_else(|| src.settings.clone(), graph);
    let input = src.settings.input();
    *s.input_mut() = input.clone();
    s.input_mut().crop = Some(Crop {
        rect,
        angle_deg: 0.0,
        aspect: CropAspect::Free,
        auto: false,
        perspective: correction,
    });
    src.with_settings(s)
}

fn render(r: &Renderer, src: &PhotoSource) -> Codes {
    let target = FullTarget::DisplayLinear(OutputTarget::Srgb);
    Codes::of(
        &r.render_full(src, &FullRequest { target }, &CancelToken::new())
            .expect("render"),
    )
}

/// What the two effects differ by.
#[derive(Default)]
struct Report {
    /// The largest effect, codes.
    effect: f64,
    /// The largest difference of the effects and the 99.9th percentile of it over the pixels with an effect, codes.
    worst: f64,
    p999: f64,
    /// The mean difference over the pixels with an effect, codes.
    mean: f64,
    /// `worst` after both effects are averaged over 7 x 7 pixels, which takes away what is left of the
    /// resampling of a sharp edge.
    smooth: f64,
    /// For a mask: the transition's width (area between 10 and 90 % over the length of the 50 % contour) in the
    /// corrected picture and in the carried one, pixels, and the area above 50 %.
    width: (f64, f64),
    area: (f64, f64),
}

fn compare(corrected: &Codes, carried: &Codes, keep: &[bool]) -> Report {
    let mut r = Report::default();
    let mut diffs = Vec::new();
    for (i, _) in keep
        .iter()
        .enumerate()
        .take(corrected.w * corrected.h)
        .filter(|(_, k)| **k)
    {
        let a: f64 = (0..3)
            .map(|c| corrected.d[3 * i + c].abs())
            .fold(0.0, f64::max);
        let b: f64 = (0..3)
            .map(|c| carried.d[3 * i + c].abs())
            .fold(0.0, f64::max);
        r.effect = r.effect.max(a);
        let d = (0..3)
            .map(|c| (corrected.d[3 * i + c] - carried.d[3 * i + c]).abs())
            .fold(0.0, f64::max);
        r.worst = r.worst.max(d);
        if a > 1.0 || b > 1.0 {
            diffs.push(d);
        }
    }
    let (w, h) = (corrected.w, corrected.h);
    for c in 0..3 {
        // Sums over [0, x) x [0, y) of the difference and of the pixels kept.
        let mut sum = vec![(0.0, 0u32); (w + 1) * (h + 1)];
        for y in 0..h {
            let mut row = (0.0, 0);
            for x in 0..w {
                let i = y * w + x;
                if keep[i] {
                    row.0 += corrected.d[3 * i + c] - carried.d[3 * i + c];
                    row.1 += 1;
                }
                let up = sum[y * (w + 1) + x + 1];
                sum[(y + 1) * (w + 1) + x + 1] = (up.0 + row.0, up.1 + row.1);
            }
        }
        for y in 0..h.saturating_sub(6) {
            for x in 0..w.saturating_sub(6) {
                let at = |x: usize, y: usize| sum[y * (w + 1) + x];
                let (a, b, d, e) = (at(x, y), at(x + 7, y), at(x, y + 7), at(x + 7, y + 7));
                if e.1 + a.1 - b.1 - d.1 == 49 {
                    r.smooth = r.smooth.max((e.0 + a.0 - b.0 - d.0).abs() / 49.0);
                }
            }
        }
    }
    diffs.sort_by(f64::total_cmp);
    if !diffs.is_empty() {
        r.p999 = diffs[(diffs.len() - 1) * 999 / 1000];
        r.mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
    }
    r
}

/// The 10 to 90 % width and the area above 50 % of an effect whose plateau is `top` codes (green channel).
fn edge(e: &Codes, keep: &[bool], top: f64) -> (f64, f64) {
    let at = |x: usize, y: usize| e.d[3 * (y * e.w + x) + 1] / top;
    let (mut band, mut contour, mut area) = (0.0, 0.0, 0.0);
    for y in 0..e.h - 1 {
        for x in 0..e.w - 1 {
            if !keep[y * e.w + x] {
                continue;
            }
            let v = at(x, y);
            if v > 0.1 && v < 0.9 {
                band += 1.0;
            }
            if v > 0.5 {
                area += 1.0;
            }
            // The length of the contour: crossings along x and y, times pi / 4 for their mean direction.
            let cross = |w: f64| f64::from(u8::from((v > 0.5) != (w > 0.5)));
            contour += std::f64::consts::FRAC_PI_4 * (cross(at(x + 1, y)) + cross(at(x, y + 1)));
        }
    }
    (band / contour.max(1.0), area)
}

#[test]
#[ignore = "a measurement, run by hand"]
fn the_effect_of_each_stage_under_a_correction() {
    let out = std::env::var_os("YM_EFFECT_OUT").map(PathBuf::from);
    let file = std::env::var_os("YM_EFFECT_FILE").map(PathBuf::from);
    let (flat_photo, textured) = match file.as_deref() {
        Some(f) => (real(f), None),
        None => (synthetic(), Some(dotted())),
    };
    let tag = file
        .as_deref()
        .and_then(|p| p.file_stem())
        .map_or_else(|| "synth".to_owned(), |s| s.to_string_lossy().into_owned());
    let r = Renderer::new(
        Arc::new(ym_core::pipeline::NeutralOnly),
        ym_core::pipeline::RenderOptions {
            data_root: Some(data_root()),
            surface_model: Some(ym_core::pipeline::SurfaceEngine::fake(
                <dyn SurfaceModel>::fake(AnalyticScene::Hemisphere, 96),
            )),
            ..ym_core::pipeline::RenderOptions::default()
        },
    )
    .expect("render thread");
    println!(
        "| stage | case | effect | worst | p99.9 | mean | worst 7x7 | width corr / want | area corr / want | local scale |"
    );
    for case in CASES.iter().filter(|c| wanted("YM_EFFECT_CASES", c.name)) {
        let at_focal = |d: &Developed| {
            let mut src = d.source();
            let mut raw = (*src.raw).clone();
            raw.meta.focal_length_35mm = Some(case.f35 as _);
            src.raw = Arc::new(raw);
            src
        };
        let flat_src = at_focal(&flat_photo);
        let textured_src = textured.as_ref().map(at_focal);
        let mut src = flat_src.clone();
        let p = Perspective {
            vertical_deg: case.v,
            horizontal_deg: case.h,
            amount: 100.0,
            aspect: case.aspect,
            lines: Vec::new().into(),
        };
        let focal = focal_diagonals(&src.raw.meta, src.sensor.as_ref());
        let plain = render(&r, &with_settings(&src, None, None, NormRect::FULL));
        let (w, h) = (plain.w as f64, plain.h as f64);
        // The angles as applied (the limits scale them back together).
        let applied = p.correction(focal).plan((w, h)).expect("a plan");
        let factor = if applied.limited {
            applied.vertical_deg / case.v
        } else {
            1.0
        };
        let mut map = Map::new(w, h, focal, (case.v * factor, case.h * factor), case.aspect);
        let rect = map.inside_frame();
        map.origin = (rect.x * map.size.0, rect.y * map.size.1);
        let corrected_size = render(&r, &with_settings(&src, None, Some(p), rect));
        assert!(
            (corrected_size.w as f64 - rect.width * map.size.0).abs() <= 1.0
                && (corrected_size.h as f64 - rect.height * map.size.1).abs() <= 1.0,
            "{}: this map's frame is not the renderer's {} x {}",
            case.name,
            corrected_size.w,
            corrected_size.h
        );
        // The same size as the renderer's, so that the positions agree to the pixel.
        let (cw, ch) = (corrected_size.w, corrected_size.h);
        // Pixels well inside the photo.
        let keep: Vec<bool> = (0..cw * ch)
            .map(|i| {
                let (x, y) = map.back((i % cw) as f64 + 0.5, (i / cw) as f64 + 0.5);
                x > 4.0 && y > 4.0 && x < w - 4.0 && y < h - 4.0
            })
            .collect();
        for s in stages()
            .iter()
            .filter(|s| wanted("YM_EFFECT_STAGES", &s.name))
        {
            let corr = Some(p);
            // Masks on the flat picture (the effect is the mask), the others on the textured one.
            src = match &textured_src {
                Some(t) if s.mask_at.is_none() && s.name != "relight" => t.clone(),
                _ => flat_src.clone(),
            };
            let full = NormRect::FULL;
            let a = render(&r, &with_settings(&src, Some(&s.with), corr, rect));
            let b = render(&r, &with_settings(&src, s.without.as_ref(), corr, rect));
            let c = render(&r, &with_settings(&src, Some(&s.with), None, full));
            let e = render(&r, &with_settings(&src, s.without.as_ref(), None, full));
            let corrected = a.minus(&b);
            let flat = c.minus(&e);
            let mut carried = Codes {
                w: cw,
                h: ch,
                d: vec![0.0; 3 * cw * ch],
            };
            for i in (0..cw * ch).filter(|&i| keep[i]) {
                let (x, y) = map.back((i % cw) as f64 + 0.5, (i / cw) as f64 + 0.5);
                carried.d[3 * i..3 * i + 3].copy_from_slice(&flat.sample(x, y));
            }
            let mut rep = compare(&corrected, &carried, &keep);
            let mut local = 1.0;
            if let Some(at) = s.mask_at {
                let top = (0..cw * ch)
                    .filter(|&i| keep[i])
                    .map(|i| corrected.d[3 * i + 1])
                    .fold(1.0, f64::max);
                let (wa, aa) = edge(&corrected, &keep, top);
                let (wb, ab) = edge(&carried, &keep, top);
                rep.width = (wa, wb);
                rep.area = (aa, ab);
                // The corrected position of the mask's middle.
                let (fx, fy) = map.place(at[0] * w, at[1] * h);
                local = map.magnification(fx, fy);
            }
            println!(
                "| {} | {} | {:.1} | {:.1} | {:.1} | {:.2} | {:.2} | {:.2} / {:.2} | {:.0} / {:.0} | {:.3} |",
                s.name,
                case.name,
                rep.effect,
                rep.worst,
                rep.p999,
                rep.mean,
                rep.smooth,
                rep.width.0,
                rep.width.1,
                rep.area.0,
                rep.area.1,
                local
            );
            if let Some(out) = &out {
                std::fs::create_dir_all(out).expect("the picture folder");
                let name = format!("{tag}-{}-{}", s.name, case.name);
                a.save(&out.join(format!("{name}-with.png")), |v| v);
                c.save(&out.join(format!("{name}-plain.png")), |v| v);
                let mut diff = corrected.minus(&carried);
                for (i, k) in keep.iter().enumerate() {
                    if !k {
                        diff.d[3 * i..3 * i + 3].fill(0.0);
                    }
                }
                diff.save(&out.join(format!("{name}-diff.png")), |v| 128.0 + 4.0 * v);
            }
        }
    }
}

/// The time of a view of a 24 MP photo with raster masks, corrected and not, while a slider of a masked
/// node moves (so the colour pass runs, and the planes are kept).
#[test]
#[ignore = "a timing, run by hand"]
fn the_time_of_a_corrected_view_with_masks() {
    let scene = Scene::new(
        6000,
        4000,
        light("sony-ilce-7rm4", 5000.0),
        Layout::Patchwork,
        0.4,
    );
    let d = Developed::new(&scene, MODEL);
    let gpu = ym_gpu::device::Gpu::start(ym_gpu::device::GpuConfig::default())
        .ok()
        .map(Arc::new);
    for (device, gpu) in [("cpu", None), ("device", gpu)] {
        let r = Renderer::new(
            Arc::new(ym_core::pipeline::NeutralOnly),
            ym_core::pipeline::RenderOptions {
                data_root: Some(data_root()),
                gpu,
                ..ym_core::pipeline::RenderOptions::default()
            },
        )
        .expect("render thread");
        for (name, correction) in [
            ("straight", None),
            (
                "corrected",
                Some(Perspective {
                    vertical_deg: 15.0,
                    horizontal_deg: 5.0,
                    amount: 100.0,
                    aspect: 0.0,
                    lines: Vec::new().into(),
                }),
            ),
        ] {
            let node = brushed([0.35, 0.35], 0.5, 0.5, 0.5);
            let state = ym_core::pipeline::ViewportState::new(
                ym_core::pipeline::ViewportRect::cell(2560.0, 1600.0, 1.0),
            );
            let mut times = Vec::new();
            for i in 0..8 {
                let mut node = node.clone();
                node["trim"]["exposure_ev"] = json!(1.0 + f64::from(i) * 0.05);
                let src = with_settings(&d.source(), Some(&node), correction, NormRect::FULL);
                let start = std::time::Instant::now();
                r.viewport_frame(
                    &src,
                    &state,
                    &ym_core::pipeline::FrameOptions::default(),
                    &CancelToken::new(),
                )
                .expect("frame");
                times.push(start.elapsed().as_secs_f64() * 1e3);
            }
            let first = times.remove(0);
            times.sort_by(f64::total_cmp);
            println!(
                "{device} {name}: first {first:.0} ms, median of the next 7 {:.0} ms",
                times[3]
            );
        }
    }
}
