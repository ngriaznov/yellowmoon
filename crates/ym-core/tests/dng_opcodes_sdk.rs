//! G12 and the opcode part of G16 (`docs/38-dng-input.md` sections 8 and 25, task DN-10): every
//! opcode Yellowmoon applies, against what the DNG SDK's own renderer (`dng_validate`, a test oracle
//! only, `tools/dng/build_dng_validate.sh`) does with the same synthetic file.
//!
//! * List 1 (integer samples before levels): the SDK's stage 2 against our decoder, sample for
//!   sample.
//! * The value opcodes of `OpcodeList3` (`GainMap` and `FixVignetteRadial` within 2e-4 of white; the
//!   integer operations within two 16-bit codes): the SDK's stage 3 of a LinearRaw file against
//!   [`OpcodeStage::apply_rgb`].
//! * The warps (within 2e-4 of white): the SDK's stage 3 against `LensGeometry::from_warp` and the
//!   Catmull-Rom resample, on content smooth enough that the SDK's own phase quantisation (about
//!   0.06 px) stays under the bound; and, as the independent reference of the fallback of section
//!   8.4, an analytic scene sampled through the warp as the specification words it.
//!
//! The numbers are printed (`--nocapture`). Without `dng_validate` (`$DNG_VALIDATE` or
//! `testdata/dng_sdk/dng_validate`) the SDK parts say so and pass, unless `YM_REQUIRE_EXTERNAL_TOOLS`
//! is set; the analytic parts always run.
mod common;

use std::path::{Path, PathBuf};

use common::tiffmini::Tiff;
use ym_core::pipeline::opcode_source::OpcodeSource;
use ym_gpu::cpu::lens::{LensGeometry, LensSwitches, LensTags};
use ym_gpu::cpu::resample::resample_lens;
use ym_gpu::cpu::{Rect, RgbImage};
use ym_raw::dng;
use ym_raw::testgen::dng::{AreaSpec, DngBuilder, DngCfa, Opcode, Warp2Plane};

const W: usize = 256;
const H: usize = 192;

fn dng_validate() -> Option<PathBuf> {
    let from_env = std::env::var_os("DNG_VALIDATE").map(PathBuf::from);
    let default = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/dng_sdk/dng_validate");
    let found = from_env.into_iter().chain([default]).find(|p| p.is_file());
    if found.is_none() {
        assert!(
            std::env::var_os("YM_REQUIRE_EXTERNAL_TOOLS").is_none(),
            "dng_validate is required (YM_REQUIRE_EXTERNAL_TOOLS) and not found"
        );
        eprintln!("dng_validate not found: the SDK comparisons are skipped");
    }
    found
}

/// Runs the SDK on `bytes` and returns its stage `stage` (2 or 3) as `(samples per pixel, samples)`.
fn sdk_stage(binary: &Path, bytes: &[u8], stage: u8, name: &str) -> (usize, Vec<u16>) {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let file = dir.path().join(format!("{name}.dng"));
    std::fs::write(&file, bytes).expect("write the dng");
    let base = dir.path().join(format!("{name}_stage"));
    let out = std::process::Command::new(binary)
        .arg(format!("-{stage}"))
        .arg(&base)
        .arg(&file)
        .output()
        .expect("run dng_validate");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "dng_validate failed:\n{text}");
    let tif = std::fs::read(base.with_extension("tif")).expect("the stage's tif");
    let tiff = Tiff::new(&tif).expect("a tiff");
    let (w, h, spp, samples) = tiff.uncompressed_u16(tiff.ifd0());
    assert!(w > 0 && h > 0, "{text}");
    (spp, samples)
}

/// The smooth scene: plane `c` at pixel `(x, y)`, in 0 to 1.
fn scene(c: usize, x: f64, y: f64) -> f64 {
    let c = c as f64;
    0.42 + 0.05
        * (std::f64::consts::TAU * (x / 310.0 + 0.2 * c)).sin()
        * (std::f64::consts::TAU * (y / 270.0 - 0.1 * c)).cos()
        + 0.06 * (x / W as f64) * (1.0 + 0.3 * c)
        + 0.05 * (y / H as f64)
}

fn scene_codes() -> Vec<f64> {
    let mut out = Vec::with_capacity(W * H * 3);
    for y in 0..H {
        for x in 0..W {
            for c in 0..3 {
                out.push((scene(c, x as f64, y as f64) * 65_535.0).round());
            }
        }
    }
    out
}

fn linear(opcodes: Vec<Opcode>) -> Vec<u8> {
    DngBuilder::linear(W as u32, H as u32, 3)
        .samples(scene_codes())
        .opcodes(3, opcodes)
        .build()
}

/// The planar image of the file's own samples, 0 to 1.
fn planar(samples: &[u16]) -> RgbImage {
    let mut img = RgbImage::new(W, H);
    for (i, px) in samples.chunks_exact(3).enumerate() {
        for (c, &v) in px.iter().enumerate() {
            img.data[c * W * H + i] = f32::from(v) / 65_535.0;
        }
    }
    img
}

fn max_diff(planar: &[f32], interleaved: &[u16], mask: impl Fn(usize, usize) -> bool) -> f64 {
    let mut worst = 0.0f64;
    for i in 0..W * H {
        if !mask(i % W, i / W) {
            continue;
        }
        for c in 0..3 {
            let a = f64::from(planar[c * W * H + i]);
            let b = f64::from(interleaved[i * 3 + c]) / 65_535.0;
            worst = worst.max((a - b).abs());
        }
    }
    worst
}

fn source_of(bytes: &[u8]) -> (OpcodeSource, Vec<u16>) {
    let image = dng::decode_bytes(bytes).expect("the file decodes");
    let source = OpcodeSource::from_lists(&image.info.opcodes, (W, H), (0, 0), true, true);
    (
        source,
        image.data.as_u16().expect("16-bit samples").to_vec(),
    )
}

// ---------------------------------------------------------------------------------------------
// The value opcodes of list 3
// ---------------------------------------------------------------------------------------------

fn whole() -> AreaSpec {
    AreaSpec::whole(W as u32, H as u32, 3)
}

#[test]
fn value_opcodes_of_list_3_match_the_sdk() {
    let Some(binary) = dng_validate() else {
        return;
    };
    let ramp = |n: usize, lo: f32, hi: f32| -> Vec<f32> {
        (0..n)
            .map(|i| lo + (hi - lo) * i as f32 / (n - 1) as f32)
            .collect()
    };
    let table: Vec<u16> = (0..=65_535u32)
        .map(|i| {
            let x = f64::from(i) / 65_535.0;
            ((0.05 + 0.8 * x.powf(0.8)) * 65_535.0).round() as u16
        })
        .collect();
    // (name, opcode, bound in units of white).
    let cases: Vec<(&str, Opcode, f64)> = vec![
        (
            "GainMap",
            Opcode::GainMap {
                area: whole(),
                points: [3, 4],
                spacing: [0.5, 1.0 / 3.0],
                origin: [0.0, 0.0],
                map_planes: 3,
                gains: (0..36)
                    .map(|i| 0.9 + 0.003 * (i % 7) as f32 + 0.01 * (i / 12) as f32)
                    .collect(),
            },
            2e-4,
        ),
        (
            "FixVignetteRadial",
            Opcode::FixVignetteRadial {
                k: [0.25, -0.1, 0.05, 0.0, 0.0],
                center: [0.45, 0.55],
            },
            2e-4,
        ),
        (
            "ScalePerRow",
            Opcode::ScalePerRow {
                area: whole(),
                scales: ramp(H, 0.8, 1.2),
            },
            3e-5,
        ),
        (
            "ScalePerColumn",
            Opcode::ScalePerColumn {
                area: whole(),
                scales: ramp(W, 1.1, 0.7),
            },
            3e-5,
        ),
        (
            "DeltaPerRow",
            Opcode::DeltaPerRow {
                area: whole(),
                deltas: ramp(H, -300.0, 500.0),
            },
            3e-5,
        ),
        (
            "DeltaPerColumn",
            Opcode::DeltaPerColumn {
                area: whole(),
                deltas: ramp(W, 400.0, -200.0),
            },
            3e-5,
        ),
        (
            "MapTable",
            Opcode::MapTable {
                area: whole(),
                table,
            },
            3e-5,
        ),
        (
            "MapPolynomial",
            Opcode::MapPolynomial {
                area: whole(),
                coefficients: vec![0.02, 0.7, 0.25],
            },
            3e-5,
        ),
    ];
    println!("G12, value opcodes of list 3 (max |ours - SDK| in units of white):");
    for (name, opcode, bound) in cases {
        let bytes = linear(vec![opcode]);
        let (spp, sdk) = sdk_stage(&binary, &bytes, 3, name);
        assert_eq!(spp, 3);
        let (source, data) = source_of(&bytes);
        let stage = source.list3.expect("a value stage");
        let mut img = planar(&data);
        stage.apply_rgb(&mut img, [1.0; 3]).expect("rgb");
        let worst = max_diff(&img.data, &sdk, |_, _| true);
        println!("  {name:<18} {worst:.2e} (bound {bound:.0e})");
        assert!(worst <= bound, "{name}: {worst} against {bound}");
    }
}

// ---------------------------------------------------------------------------------------------
// The warps
// ---------------------------------------------------------------------------------------------

/// The warp specification, written out from the specification text (not shared with the code
/// under test): the source position of destination pixel `(x, y)` for plane `c`.
struct Spec {
    centre: [f64; 2],
    kind: SpecKind,
}

enum SpecKind {
    Rect {
        planes: Vec<([f64; 4], [f64; 2])>,
    },
    Rect2 {
        planes: Vec<Warp2Plane>,
        reciprocal: bool,
    },
    Fisheye {
        planes: Vec<[f64; 4]>,
    },
}

impl Spec {
    fn source(&self, c: usize, x: f64, y: f64) -> (f64, f64) {
        let (cx, cy) = (self.centre[0] * W as f64, self.centre[1] * H as f64);
        let md = (cx.max(W as f64 - cx)).hypot(cy.max(H as f64 - cy));
        let (dx, dy) = ((x - cx) / md, (y - cy) / md);
        let r2 = dx * dx + dy * dy;
        let r = r2.sqrt();
        let (ox, oy) = match &self.kind {
            SpecKind::Rect { planes } => {
                let (k, t) = planes[c.min(planes.len() - 1)];
                let f = k[0] + k[1] * r2 + k[2] * r2 * r2 + k[3] * r2 * r2 * r2;
                (
                    dx * f + 2.0 * t[0] * dx * dy + t[1] * (r2 + 2.0 * dx * dx),
                    dy * f + 2.0 * t[1] * dx * dy + t[0] * (r2 + 2.0 * dy * dy),
                )
            }
            SpecKind::Rect2 { planes, reciprocal } => {
                let p = &planes[c.min(planes.len() - 1)];
                let rr = r.min(1.0).clamp(p.valid_range[0], p.valid_range[1]);
                let mut f = 0.0;
                let mut pow = 1.0;
                for k in p.radial {
                    f += k * pow;
                    pow *= rr;
                }
                if *reciprocal {
                    f = 1.0 / f;
                }
                (
                    dx * f
                        + 2.0 * p.tangential[0] * dx * dy
                        + p.tangential[1] * (r2 + 2.0 * dx * dx),
                    dy * f
                        + 2.0 * p.tangential[1] * dx * dy
                        + p.tangential[0] * (r2 + 2.0 * dy * dy),
                )
            }
            SpecKind::Fisheye { planes } => {
                let k = planes[c.min(planes.len() - 1)];
                let ratio = if r < 1e-12 {
                    k[0]
                } else {
                    let t = r.atan();
                    (k[0] * t + k[1] * t.powi(3) + k[2] * t.powi(5) + k[3] * t.powi(7)) / r
                };
                (dx * ratio, dy * ratio)
            }
        };
        (cx + ox * md, cy + oy * md)
    }
}

fn warp_cases() -> Vec<(&'static str, Opcode, Spec)> {
    let k6 = |a: f64, b: f64| [a, b, 0.01, 0.0, 0.0, 0.0];
    let rect_planes = vec![
        ([1.0, 0.03, 0.01, 0.0], [0.0, 0.0]),
        ([1.0, 0.03, 0.01, 0.0], [0.0, 0.0]),
        ([1.0, 0.03, 0.01, 0.0], [0.0, 0.0]),
    ];
    let mut tan = rect_planes.clone();
    for p in &mut tan {
        p.1 = [0.004, -0.006];
    }
    let ca = vec![
        ([1.0006, 0.03, 0.01, 0.0], [0.0, 0.0]),
        ([1.0, 0.03, 0.01, 0.0], [0.0, 0.0]),
        ([0.9994, 0.03, 0.01, 0.0], [0.0, 0.0]),
    ];
    let to_op = |planes: &[([f64; 4], [f64; 2])], centre: [f64; 2]| Opcode::WarpRectilinear {
        planes: planes
            .iter()
            .map(|(k, t)| [k[0], k[1], k[2], k[3], t[0], t[1]])
            .collect(),
        center: centre,
    };
    let _ = k6;
    let mut r2plane = Warp2Plane::simple(1.0, 0.0);
    r2plane.radial[1] = 0.02;
    r2plane.radial[3] = 0.015;
    r2plane.valid_range = [0.0, 0.8];
    r2plane.tangential = [0.002, 0.001];
    vec![
        (
            "WarpRectilinear",
            to_op(&rect_planes, [0.5, 0.5]),
            Spec {
                centre: [0.5, 0.5],
                kind: SpecKind::Rect {
                    planes: rect_planes.clone(),
                },
            },
        ),
        (
            "WarpRectilinear tangential, off-centre",
            to_op(&tan, [0.44, 0.56]),
            Spec {
                centre: [0.44, 0.56],
                kind: SpecKind::Rect { planes: tan },
            },
        ),
        (
            "WarpRectilinear with CA planes",
            to_op(&ca, [0.5, 0.5]),
            Spec {
                centre: [0.5, 0.5],
                kind: SpecKind::Rect { planes: ca },
            },
        ),
        (
            "WarpRectilinear2",
            Opcode::WarpRectilinear2 {
                planes: vec![r2plane; 3],
                center: [0.5, 0.5],
                reciprocal: false,
            },
            Spec {
                centre: [0.5, 0.5],
                kind: SpecKind::Rect2 {
                    planes: vec![r2plane; 3],
                    reciprocal: false,
                },
            },
        ),
        (
            "WarpRectilinear2 reciprocal",
            Opcode::WarpRectilinear2 {
                planes: vec![r2plane; 3],
                center: [0.5, 0.5],
                reciprocal: true,
            },
            Spec {
                centre: [0.5, 0.5],
                kind: SpecKind::Rect2 {
                    planes: vec![r2plane; 3],
                    reciprocal: true,
                },
            },
        ),
        (
            "WarpFisheye",
            Opcode::WarpFisheye {
                planes: vec![[1.0, 0.1, 0.0, 0.0]; 3],
                center: [0.5, 0.5],
            },
            Spec {
                centre: [0.5, 0.5],
                kind: SpecKind::Fisheye {
                    planes: vec![[1.0, 0.1, 0.0, 0.0]; 3],
                },
            },
        ),
    ]
}

/// Our warped image of the file's own samples.
fn warped(bytes: &[u8]) -> (RgbImage, LensGeometry) {
    let (source, data) = source_of(bytes);
    let model = source.warp.expect("the warp is read");
    let geo = LensGeometry::from_warp(
        W,
        H,
        model,
        true,
        true,
        &LensTags::default(),
        LensSwitches::default(),
    )
    .expect("a geometry");
    let img = resample_lens(&planar(&data), &geo, Rect::whole(W, H)).expect("the resample");
    (img, geo)
}

/// Whether every tap of the destination pixel is inside the image for all planes (both renderers
/// agree on what is inside; the edge rule is the difference).
fn inside(geo: &LensGeometry, x: usize, y: usize) -> bool {
    geo.source_positions(x as f64 + 0.5, y as f64 + 0.5)
        .iter()
        .all(|&(sx, sy)| sx >= 3.5 && sy >= 3.5 && sx <= W as f64 - 3.5 && sy <= H as f64 - 3.5)
}

#[test]
fn warps_follow_the_specification_on_an_analytic_scene() {
    println!("G12 fallback, warps against the analytic scene (max abs error, units of white):");
    for (name, opcode, spec) in warp_cases() {
        let bytes = linear(vec![opcode]);
        let (img, geo) = warped(&bytes);
        let mut worst = 0.0f64;
        for y in 0..H {
            for x in 0..W {
                if !inside(&geo, x, y) {
                    continue;
                }
                for c in 0..3 {
                    let (sx, sy) = spec.source(c, x as f64, y as f64);
                    let want = scene(c, sx, sy);
                    // The scene is sampled at 16-bit codes, so the reference is too.
                    let got = f64::from(img.data[c * W * H + y * W + x]);
                    worst = worst.max((got - want).abs());
                }
            }
        }
        println!("  {name:<40} {worst:.2e}");
        assert!(worst <= 2e-4, "{name}: {worst}");
    }
}

#[test]
fn warps_match_the_sdk() {
    let Some(binary) = dng_validate() else {
        return;
    };
    println!("G12, warps against the SDK (max abs difference, units of white; CA residual in px):");
    for (name, opcode, spec) in warp_cases() {
        let bytes = linear(vec![opcode]);
        let (spp, sdk) = sdk_stage(&binary, &bytes, 3, "warp");
        assert_eq!(spp, 3);
        let (img, geo) = warped(&bytes);
        let worst = max_diff(&img.data, &sdk, |x, y| inside(&geo, x, y));
        // The residual lateral CA of the SDK's rendering against the specification, in pixels:
        // the SDK's own phase quantisation shows here (about 0.06 px).
        let mut sum = 0.0f64;
        let mut n = 0usize;
        for y in (8..H - 8).step_by(4) {
            for x in (8..W - 8).step_by(4) {
                if !inside(&geo, x, y) {
                    continue;
                }
                let i = y * W + x;
                for c in 0..3 {
                    let (sx, sy) = spec.source(c, x as f64, y as f64);
                    let (px, py) = (sx + 1.0, sy);
                    let g = |q: (f64, f64)| scene(c, q.0, q.1);
                    let slope = (g((px, py)) - g((px - 2.0, py))) / 2.0;
                    if slope.abs() > 1e-4 {
                        let diff = f64::from(sdk[i * 3 + c]) / 65_535.0 - g((sx, sy));
                        sum += (diff / slope).abs();
                        n += 1;
                    }
                }
            }
        }
        println!(
            "  {name:<40} {worst:.2e}   SDK position error {:.3} px",
            sum / n.max(1) as f64
        );
        assert!(worst <= 2e-4, "{name}: {worst}");
    }
}

// ---------------------------------------------------------------------------------------------
// List 1: the integer samples
// ---------------------------------------------------------------------------------------------

#[test]
fn list_1_operations_match_the_sdk_sample_for_sample() {
    let Some(binary) = dng_validate() else {
        return;
    };
    let (w, h) = (64u32, 48u32);
    let samples: Vec<f64> = (0..w * h)
        .map(|i| f64::from(3000 + (i * 977 + (i / w) * 131) % 52_000))
        .collect();
    let area = AreaSpec::whole(w, h, 1);
    let table: Vec<u16> = (0..=65_535u32)
        .map(|i| ((i * 3) / 4 + 100) as u16)
        .collect();
    let mut flat: Vec<f64> = vec![20_000.0; (w * h) as usize];
    flat[7 * w as usize + 9] = 65_535.0;
    flat[20 * w as usize + 31] = 3_000.0;
    let cases: Vec<(&str, Vec<f64>, Opcode)> = vec![
        (
            "MapTable",
            samples.clone(),
            Opcode::MapTable { area, table },
        ),
        (
            "ScalePerColumn",
            samples.clone(),
            Opcode::ScalePerColumn {
                area,
                scales: (0..w).map(|i| 0.9 + 0.01 * i as f32).collect(),
            },
        ),
        (
            "DeltaPerRow",
            samples.clone(),
            Opcode::DeltaPerRow {
                area,
                deltas: (0..h).map(|i| 13.0 * i as f32).collect(),
            },
        ),
        (
            "FixBadPixelsConstant",
            flat.clone(),
            Opcode::FixBadPixelsConstant {
                constant: 65_535,
                bayer_phase: 0,
            },
        ),
        (
            "FixBadPixelsList (points)",
            flat,
            Opcode::FixBadPixelsList {
                bayer_phase: 0,
                points: vec![(7, 9), (20, 31)],
                rects: vec![],
            },
        ),
    ];
    println!(
        "G12, list 1 against the SDK's stage 2 (differing samples of {}):",
        w * h
    );
    for (name, data, opcode) in cases {
        let bytes = DngBuilder::cfa(w, h, DngCfa::bayer("RGGB"))
            .samples(data)
            .opcodes(1, vec![opcode])
            .build();
        let (spp, sdk) = sdk_stage(&binary, &bytes, 2, "list1");
        assert_eq!(spp, 1);
        let ours = dng::decode_bytes(&bytes).expect("decodes").data;
        let ours = ours.as_u16().expect("16-bit samples");
        let differing = ours.iter().zip(&sdk).filter(|(a, b)| a != b).count();
        println!("  {name:<28} {differing}");
        assert_eq!(differing, 0, "{name}");
    }
}
