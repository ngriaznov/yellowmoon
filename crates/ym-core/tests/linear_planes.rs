//! DN-14: LinearRaw DNGs with four planes (a four-colour camera's file after a converter) open and render
//! (`docs/38-dng-input.md` section 35). The photos are synthetic DNGs from the builder: flat colour patches
//! made from a made-up four-colour sensor (a `ColorMatrix` of four rows), so that what the pipeline must
//! give is known in closed form and the same scene can be written as a four-colour mosaic too.
//!
//! * The reader: the planes and the levels per plane come out right.
//! * The colour: R1 per plane and the projection to three planes agree with an independent `f64`
//!   computation (the file's `ColorMatrix` inverted in the test, through XYZ, to linear Rec. 709), and
//!   with what method G gives the same scene as a four-colour mosaic.
//! * The opcodes of lists 2 and 3 (`GainMap` with four planes, `FixVignetteRadial`) act on the four planes.
//! * The photo opens through `Media`, renders on the CPU and on the device with no CPU fallback, and
//!   tiles equal the whole frame.
//! * What stays refused: two colour planes and more than four.

mod common;

use std::sync::Arc;

use ym_color::gamut::matrices;
use ym_core::pipeline::raw::{
    Beyond, FrameData, RawParams, RawPlan, beyond_group, planes_image, require_known_layout,
};
use ym_gpu::cpu::detail::NoiseReduction;
use ym_gpu::cpu::sharpen::SharpenParams;
use ym_gpu::queue::CancelToken;
use ym_noise::model::NoiseModel;
use ym_raw::decode::{DecodeOptions, RawImage, Samples, decode_bytes};
use ym_raw::layout::Layout;
use ym_raw::testgen::dng::{AreaSpec, DngColour, DngShape, Opcode};
use ym_raw::testgen::{DngBuilder, DngCfa};

const W: u32 = 160;
const H: u32 = 120;
/// Black and white level of each plane, different on purpose.
const BLACK: [f64; 4] = [256.0, 260.0, 264.0, 268.0];
const WHITE: [f64; 4] = [4000.0, 4020.0, 4040.0, 4060.0];

/// The sensor: `XYZ to camera` with one row per plane, made up (a red, a green, a blue and an emerald-ish
/// plane). Full column rank, every row positive on the patches below.
const CM_RGBE: [[f64; 3]; 4] = [
    [1.00, -0.25, -0.10],
    [-0.30, 1.05, 0.10],
    [0.02, -0.15, 0.90],
    [-0.20, 0.60, 0.45],
];

/// A cyan, magenta, yellow, green sensor: the complements are sums of the primaries' rows.
fn cm_cmyg() -> [[f64; 3]; 4] {
    let (r, g, b) = (CM_RGBE[0], CM_RGBE[1], CM_RGBE[2]);
    let add = |p: [f64; 3], q: [f64; 3]| {
        [
            0.6 * (p[0] + q[0]),
            0.6 * (p[1] + q[1]),
            0.6 * (p[2] + q[2]),
        ]
    };
    // Plane colours in `CFAPlaneColor` order: green, cyan, magenta, yellow.
    [g, add(g, b), add(r, b), add(r, g)]
}

/// The XYZ of the four patches (the quadrants of the image).
const PATCHES: [[f64; 3]; 4] = [
    [0.17, 0.18, 0.20],
    [0.35, 0.30, 0.08],
    [0.12, 0.30, 0.05],
    [0.10, 0.06, 0.45],
];

/// A sensor and the codes of its planes.
#[derive(Clone, Copy)]
struct Sensor {
    cm: [[f64; 3]; 4],
    codes: [u8; 4],
}

fn rgbe() -> Sensor {
    Sensor {
        cm: CM_RGBE,
        codes: [0, 1, 2, 3],
    }
}

fn cmyg() -> Sensor {
    Sensor {
        cm: cm_cmyg(),
        codes: [1, 3, 4, 5],
    }
}

/// The patch of pixel `(x, y)`: the four quadrants.
fn patch_of(x: u32, y: u32) -> usize {
    usize::from(x >= W / 2) + 2 * usize::from(y >= H / 2)
}

/// The normalised value of plane `p` on patch `i`: `CM * XYZ`.
fn plane_value(s: &Sensor, patch: usize, p: usize) -> f64 {
    (0..3).map(|c| s.cm[p][c] * PATCHES[patch][c]).sum()
}

/// The colour tags of the sensor: one illuminant (D65), the neutral of D65.
fn colour(s: &Sensor) -> DngColour {
    let d65 = [0.9505, 1.0, 1.089];
    let neutral: Vec<f64> = (0..4)
        .map(|p| (0..3).map(|c| s.cm[p][c] * d65[c]).sum())
        .collect();
    let top = neutral.iter().copied().fold(0.0, f64::max);
    DngColour {
        color_matrix: [Some(s.cm.iter().flatten().copied().collect()), None],
        illuminant: [Some(21), None],
        as_shot_neutral: Some(neutral.iter().map(|n| n / top).collect()),
        ..DngColour::default()
    }
}

/// The stored code of a normalised value on plane `p`.
fn code(v: f64, p: usize) -> f64 {
    (BLACK[p] + v * (WHITE[p] - BLACK[p])).round()
}

/// The value of plane `p` on patch `i` as the stored code gives it back: what R1 must produce.
fn stored_value(s: &Sensor, patch: usize, p: usize) -> f64 {
    (code(plane_value(s, patch, p), p) - BLACK[p]) / (WHITE[p] - BLACK[p])
}

/// A four-plane LinearRaw file of the flat patches.
fn linear4(s: &Sensor) -> DngBuilder {
    let mut samples = Vec::with_capacity((W * H * 4) as usize);
    for y in 0..H {
        for x in 0..W {
            for p in 0..4 {
                samples.push(code(plane_value(s, patch_of(x, y), p), p));
            }
        }
    }
    let mut b = DngBuilder::linear(W, H, 4)
        .samples(samples)
        .black_level([1, 1], BLACK.to_vec())
        .white_level(WHITE.to_vec())
        .colour(Some(colour(s)));
    b.shape = DngShape::Linear {
        colors: s.codes.to_vec(),
    };
    b
}

/// The same scene as a four-colour 2 by 2 mosaic (RGBE for the first sensor, CYGM for the second).
fn mosaic4(s: &Sensor) -> DngBuilder {
    let letters = if s.codes == [0, 1, 2, 3] {
        "RGBC"
    } else {
        "GCMY"
    };
    let cfa = DngCfa::from_letters(2, 2, letters);
    let mut samples = Vec::with_capacity((W * H) as usize);
    for y in 0..H {
        for x in 0..W {
            // The plane of the phase, in the order of `CFAPlaneColor`.
            let p = usize::from(cfa.plane_at(x, y));
            samples.push(code(plane_value(s, patch_of(x, y), p), p));
        }
    }
    DngBuilder::cfa(W, H, cfa)
        .samples(samples)
        // One black level per phase: the plane's own.
        .black_level(
            [2, 2],
            (0..4).map(|ph| BLACK[usize::from(cfa_plane(ph))]).collect(),
        )
        .white_level(WHITE.to_vec())
        .colour(Some(colour(s)))
}

/// The plane of the phase `ph` (raster order of the 2 by 2 repeat) of the mosaic: the repeat lists the planes in
/// order for both sensors.
fn cfa_plane(ph: usize) -> u8 {
    ph as u8
}

fn decode(bytes: &[u8]) -> Arc<RawImage> {
    Arc::new(decode_bytes(bytes, &DecodeOptions::default()).expect("decode the synthetic DNG"))
}

fn frame_of(b: &DngBuilder) -> (Arc<RawImage>, FrameData) {
    let raw = decode(&b.build());
    let frame = FrameData::new(&raw).expect("frame");
    (raw, frame)
}

fn params() -> RawParams {
    RawParams {
        g0: [1.0, 1.0, 1.0],
        neural_demosaic: false,
        highlight_recovery: true,
        lens_corrections: true,
        chromatic_aberration: true,
        vignetting: true,
        noise_reduction: NoiseReduction {
            luminance: 0.0,
            color: 0.0,
            detail: 0.0,
        },
        sharpen: SharpenParams {
            amount: 0.0,
            radius_px: 0.8,
        },
        iso: 100.0,
        noise: NoiseModel::new(1e-4, 1e-6),
        diffraction: None,
    }
}

// ---------------------------------------------------------------------------------------------
// The closed form
// ---------------------------------------------------------------------------------------------

fn inverse3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let c =
        |r1: usize, r2: usize, c1: usize, c2: usize| m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1];
    [
        [
            c(1, 2, 1, 2) / det,
            -c(0, 2, 1, 2) / det,
            c(0, 1, 1, 2) / det,
        ],
        [
            -c(1, 2, 0, 2) / det,
            c(0, 2, 0, 2) / det,
            -c(0, 1, 0, 2) / det,
        ],
        [
            c(1, 2, 0, 1) / det,
            -c(0, 2, 0, 1) / det,
            c(0, 1, 0, 1) / det,
        ],
    ]
}

/// The linear Rec. 709 colour of the patch `i` as the file's matrices place it: the pseudo-inverse of
/// the file's `ColorMatrix` (the specification's `PseudoInverse(XYZtoCamera)` for four planes), applied
/// to the patch's planes, then XYZ to Rec. 709. Computed here in `f64` and independent of the crate's
/// matrix code.
fn expected_rgb(s: &Sensor, patch: usize) -> [f64; 3] {
    // (CM^T CM)^-1 CM^T.
    let mut ata = [[0.0; 3]; 3];
    for (i, row) in ata.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|p| s.cm[p][i] * s.cm[p][j]).sum();
        }
    }
    let inv = inverse3(ata);
    let u: Vec<f64> = (0..4).map(|p| stored_value(s, patch, p)).collect();
    let xyz: Vec<f64> = (0..3)
        .map(|i| {
            (0..4)
                .map(|p| (0..3).map(|j| inv[i][j] * s.cm[p][j]).sum::<f64>() * u[p])
                .sum()
        })
        .collect();
    let m = matrices().xyz_to_rec709;
    std::array::from_fn(|c| (0..3).map(|i| m[c][i] * xyz[i]).sum())
}

/// The pixels of a patch's interior, `margin` away from every edge of the quadrant.
fn interior(patch: usize, margin: u32) -> impl Iterator<Item = (u32, u32)> {
    let (x0, y0) = (
        if patch.is_multiple_of(2) { 0 } else { W / 2 },
        if patch < 2 { 0 } else { H / 2 },
    );
    (y0 + margin..y0 + H / 2 - margin)
        .flat_map(move |y| (x0 + margin..x0 + W / 2 - margin).map(move |x| (x, y)))
}

fn at(img: &ym_gpu::cpu::RgbImage, x: u32, y: u32, c: usize) -> f32 {
    img.data[c * img.width * img.height + y as usize * img.width + x as usize]
}

// ---------------------------------------------------------------------------------------------
// The reader
// ---------------------------------------------------------------------------------------------

#[test]
fn the_reader_gives_four_planes_and_their_levels() {
    for (name, s) in [("rgbe", rgbe()), ("cmyg", cmyg())] {
        let raw = decode(&linear4(&s).build());
        let Layout::Linear {
            planes,
            plane_colors,
            gray,
            levels,
            ..
        } = &raw.layout
        else {
            panic!("{name}: {:?}", raw.layout)
        };
        assert_eq!((*planes, *gray), (4, false), "{name}");
        let codes: Vec<u8> = plane_colors.iter().map(|c| c.code()).collect();
        assert_eq!(codes, s.codes, "{name}");
        for p in 0..4 {
            assert_eq!(
                levels.black_at(0, 0, p),
                BLACK[p] as f32,
                "{name} black {p}"
            );
            assert_eq!(levels.white_of(p), WHITE[p] as f32, "{name} white {p}");
        }
        assert_eq!((raw.data.width(), raw.channels()), (W as usize * 4, 4));
        let Samples::U16(data) = &raw.data else {
            panic!("{name}: integer samples are u16")
        };
        // The first pixel is the first patch's four planes.
        for p in 0..4 {
            assert_eq!(
                f64::from(data.data[p]),
                code(plane_value(&s, 0, p), p),
                "{name} plane {p}"
            );
        }
    }
}

#[test]
fn per_plane_black_levels_with_a_repeat_come_out_per_plane_and_per_phase() {
    // A 2 by 2 black repeat that differs per phase and per plane.
    let black: Vec<f64> = (0..16).map(|i| 200.0 + 3.0 * i as f64).collect();
    let b = linear4(&rgbe()).black_level([2, 2], black.clone());
    let raw = decode(&b.build());
    let Layout::Linear { levels, .. } = &raw.layout else {
        panic!()
    };
    for y in 0..2u32 {
        for x in 0..2u32 {
            for p in 0..4usize {
                assert_eq!(
                    levels.black_at(x, y, p),
                    black[((y * 2 + x) as usize) * 4 + p] as f32,
                    "({x}, {y}) plane {p}"
                );
            }
        }
    }
    // The frame carries them from its own corner, and R1 reads them per phase and plane.
    let frame = FrameData::new(&raw).expect("frame");
    let img = planes_image(&frame, None, None, &CancelToken::new()).expect("planes");
    assert_eq!((img.width, img.height), (W as usize, H as usize));
    assert!(img.data.iter().all(|v| v.is_finite()));
}

// ---------------------------------------------------------------------------------------------
// The colour
// ---------------------------------------------------------------------------------------------

#[test]
fn the_planes_are_projected_to_the_colour_the_files_matrices_give() {
    let mut worst = 0.0f64;
    for (name, s) in [("rgbe", rgbe()), ("cmyg", cmyg())] {
        let (_, frame) = frame_of(&linear4(&s));
        assert!(matches!(frame.beyond, Some(Beyond::Planes(_))), "{name}");
        require_known_layout(&frame).expect("a known layout");
        let img = planes_image(&frame, None, None, &CancelToken::new()).expect("planes");
        for patch in 0..4 {
            let want = expected_rgb(&s, patch);
            for (x, y) in interior(patch, 2) {
                for (c, want) in want.iter().enumerate() {
                    let got = f64::from(at(&img, x, y, c));
                    let d = (got - want).abs();
                    worst = worst.max(d);
                    // The closed form reads the stored codes, so only f32 arithmetic is left.
                    assert!(
                        d < 2e-5,
                        "{name} patch {patch} ({x}, {y}) channel {c}: {got} against {want}"
                    );
                }
            }
        }
    }
    eprintln!(
        "[DN-14] projection against the closed form: worst |d| = {worst:.3e} (linear Rec. 709, 16-bit codes)"
    );
}

#[test]
fn a_four_plane_linear_file_gives_the_colour_of_the_same_scene_as_a_four_colour_mosaic() {
    let mut worst = 0.0f64;
    for (name, s) in [("rgbe", rgbe()), ("cmyg", cmyg())] {
        let (_, lin) = frame_of(&linear4(&s));
        let (_, mos) = frame_of(&mosaic4(&s));
        assert!(matches!(mos.beyond, Some(Beyond::Mosaic { .. })), "{name}");
        let a = beyond_group(&lin).expect("linear");
        let b = beyond_group(&mos).expect("mosaic");
        // Method G reads a window around each pixel: stay clear of the patch edges by more than it.
        for patch in 0..4 {
            for (x, y) in interior(patch, 9) {
                for c in 0..3 {
                    let d = f64::from((at(&a, x, y, c) - at(&b, x, y, c)).abs());
                    worst = worst.max(d);
                    assert!(
                        d < 5e-4,
                        "{name} patch {patch} ({x}, {y}) channel {c}: {} against {}",
                        at(&a, x, y, c),
                        at(&b, x, y, c)
                    );
                }
            }
        }
    }
    eprintln!(
        "[DN-14] LinearRaw against the same scene as a four-colour mosaic (method G), flat patches: worst |d| = {worst:.3e}"
    );
}

#[test]
fn float_samples_give_the_same_colour_as_integers() {
    let s = rgbe();
    let ints = linear4(&s);
    // The same planes as floats in file units, with white level 1 and black 0.
    let mut floats = DngBuilder::linear(W, H, 4)
        .sample_type(32, true)
        .samples(
            (0..H)
                .flat_map(|y| (0..W).map(move |x| (x, y)))
                .flat_map(|(x, y)| (0..4).map(move |p| plane_value(&s, patch_of(x, y), p)))
                .collect(),
        )
        .white_level(vec![1.0; 4])
        .colour(Some(colour(&s)));
    floats.shape = DngShape::Linear {
        colors: s.codes.to_vec(),
    };
    let (_, a) = frame_of(&ints);
    let (raw, b) = frame_of(&floats);
    assert!(matches!(raw.data, Samples::F32(_)));
    let a = planes_image(&a, None, None, &CancelToken::new()).expect("u16");
    let b = planes_image(&b, None, None, &CancelToken::new()).expect("f32");
    let mut worst = 0.0f32;
    for patch in 0..4 {
        for (x, y) in interior(patch, 2) {
            for c in 0..3 {
                worst = worst.max((at(&a, x, y, c) - at(&b, x, y, c)).abs());
            }
        }
    }
    eprintln!("[DN-14] f32 against u16 samples of the same scene: worst |d| = {worst:.3e}");
    assert!(worst < 4e-4, "{worst}");
}

// ---------------------------------------------------------------------------------------------
// Opcodes
// ---------------------------------------------------------------------------------------------

fn area(planes: u32) -> AreaSpec {
    AreaSpec::whole(W, H, planes)
}

/// A `GainMap` of 2 by 2 points with four planes, each plane its own gain: 1.10, 1.20, 1.30, 1.40 on the
/// whole image (the four corners hold the same value).
fn gain_map() -> Opcode {
    Opcode::GainMap {
        area: area(4),
        points: [2, 2],
        spacing: [1.0, 1.0],
        origin: [0.0, 0.0],
        map_planes: 4,
        gains: (0..4).flat_map(|_| [1.10f32, 1.20, 1.30, 1.40]).collect(),
    }
}

#[test]
fn a_gain_map_with_four_planes_acts_on_each_plane_before_the_projection() {
    let s = rgbe();
    for list in [2usize, 3] {
        let plain = linear4(&s);
        let with = linear4(&s).opcodes(list, vec![gain_map()]);
        let (_, f0) = frame_of(&plain);
        let (raw, f1) = frame_of(&with);
        let plan = RawPlan::new(&raw, &f1, &params()).expect("plan");
        assert!(plan.opcodes_on_planes, "list {list}");
        let vignette = plan
            .vignette
            .as_ref()
            .expect("the opcodes are the vignette stage");
        let (l2, l3) = (vignette.opcodes(), vignette.after_demosaic());
        assert_eq!(
            (l2.is_some(), l3.is_some()),
            (list == 2, list == 3),
            "list {list}"
        );
        let a = planes_image(&f0, None, None, &CancelToken::new()).expect("plain");
        let b = planes_image(&f1, l2, l3, &CancelToken::new()).expect("with the map");
        // Independent: the planes times their gains, then the projection of the closed form.
        let gains = [1.10, 1.20, 1.30, 1.40];
        let mut worst = 0.0f64;
        for patch in 0..4 {
            let want = projected(&s, patch, &gains);
            for (x, y) in interior(patch, 2) {
                for (c, w) in want.iter().enumerate() {
                    worst = worst.max((f64::from(at(&b, x, y, c)) - w).abs());
                }
            }
        }
        eprintln!(
            "[DN-14] GainMap, four planes, list {list}: worst |d| against the closed form = {worst:.3e}"
        );
        assert!(worst < 2e-5, "list {list}: {worst}");
        assert!(
            (at(&a, 8, 8, 0) - at(&b, 8, 8, 0)).abs() > 1e-3,
            "the map did something"
        );
    }
}

/// The patch's colour with every plane's value times `gain[p]` (the planes are normalised, so the gain
/// scales the value above black).
fn projected(s: &Sensor, patch: usize, gain: &[f64; 4]) -> [f64; 3] {
    // The values are the stored ones times the plane's gain; the projection is still the file's own.
    let u: Vec<f64> = (0..4)
        .map(|p| stored_value(s, patch, p) * gain[p])
        .collect();
    let mut ata = [[0.0; 3]; 3];
    for (i, row) in ata.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|p| s.cm[p][i] * s.cm[p][j]).sum();
        }
    }
    let inv = inverse3(ata);
    let xyz: Vec<f64> = (0..3)
        .map(|i| {
            (0..4)
                .map(|p| (0..3).map(|j| inv[i][j] * s.cm[p][j]).sum::<f64>() * u[p])
                .sum()
        })
        .collect();
    let m = matrices().xyz_to_rec709;
    std::array::from_fn(|c| (0..3).map(|i| m[c][i] * xyz[i]).sum())
}

#[test]
fn a_radial_vignette_fix_acts_on_the_four_planes_and_the_stages_do_not_run_it_twice() {
    let s = rgbe();
    let fix = Opcode::FixVignetteRadial {
        k: [0.4, 0.0, 0.0, 0.0, 0.0],
        center: [0.5, 0.5],
    };
    let (raw, frame) = frame_of(&linear4(&s).opcodes(3, vec![fix]));
    let plan = RawPlan::new(&raw, &frame, &params()).expect("plan");
    let vignette = plan.vignette.as_ref().expect("stage");
    let stage = vignette.after_demosaic().expect("list 3");
    assert!(stage.has_vignetting());
    let plain = planes_image(&frame, None, None, &CancelToken::new()).expect("plain");
    let fixed = planes_image(&frame, None, Some(stage), &CancelToken::new()).expect("fixed");
    // The centre is nearly untouched and the corner gains `1 + 0.4 r^2` with r = 1 at the farthest corner.
    let ratio = |x: u32, y: u32| at(&fixed, x, y, 1) / at(&plain, x, y, 1);
    assert!(
        (ratio(W / 2, H / 2) - 1.0).abs() < 0.02,
        "{}",
        ratio(W / 2, H / 2)
    );
    assert!(ratio(1, 1) > 1.3, "{}", ratio(1, 1));
}

// ---------------------------------------------------------------------------------------------
// Refusals
// ---------------------------------------------------------------------------------------------

#[test]
fn two_colour_planes_are_refused_with_their_sentence_and_five_are_too_many() {
    use ym_raw::error::DngRefusal;
    let two = DngBuilder::linear(32, 32, 2).build();
    let err = match ym_raw::metadata::probe_bytes(&two) {
        Err(e) => e,
        Ok(meta) => ym_core::dng_route::check(&meta).expect_err("two planes"),
    };
    assert_eq!(
        err.to_string(),
        "This DNG has two colour channels. Yellowmoon can't place its colours."
    );
    assert!(matches!(
        err,
        ym_raw::error::RawError::Dng(DngRefusal::TwoColourPlanes)
    ));
    // Five planes are over the specification's own ceiling, whatever the layout.
    let mut five = DngBuilder::linear(32, 32, 4);
    five.shape = DngShape::Linear {
        colors: vec![0, 1, 2, 3, 4],
    };
    five = five.raw_tag(0x0115, ym_raw::testgen::dng::TagValue::Short(vec![5]));
    let err = match ym_raw::metadata::probe_bytes(&five.build()) {
        Err(e) => e,
        Ok(_) => panic!("five planes open"),
    };
    assert_eq!(
        err.to_string(),
        "This DNG has more colour channels than Yellowmoon can read."
    );
}

#[test]
fn the_four_plane_file_is_not_refused() {
    let bytes = linear4(&rgbe()).build();
    let meta = ym_raw::metadata::probe_bytes(&bytes).expect("probe");
    ym_core::dng_route::check(&meta).expect("a four-plane LinearRaw file opens");
}

// ---------------------------------------------------------------------------------------------
// The estimates
// ---------------------------------------------------------------------------------------------

#[test]
fn the_preview_of_the_estimates_is_the_projected_colour_and_flags_a_clipped_plane() {
    let s = rgbe();
    let raw = decode(&linear4(&s).build());
    let preview = ym_core::auto::build_preview(&raw).expect("preview");
    assert!(preview.rgb.iter().all(|v| v.is_finite()));
    // Block (0, 0) is inside patch 0: its mean colour is the patch's.
    let want = expected_rgb(&s, 0);
    for (c, w) in want.iter().enumerate() {
        assert!(
            (f64::from(preview.rgb[c]) - w).abs() < 4e-4,
            "channel {c}: {} against {}",
            preview.rgb[c],
            want[c]
        );
    }
    assert!(preview.clip.iter().all(|c| *c == 0), "nothing is clipped");
    // One plane at its white level in a corner clips that block, and only the planes' own rule says so.
    let mut samples = Vec::new();
    for y in 0..H {
        for x in 0..W {
            for p in 0..4 {
                let v = if x < 8 && y < 8 && p == 3 {
                    WHITE[3]
                } else {
                    code(plane_value(&s, patch_of(x, y), p), p)
                };
                samples.push(v);
            }
        }
    }
    let mut b = DngBuilder::linear(W, H, 4)
        .samples(samples)
        .black_level([1, 1], BLACK.to_vec())
        .white_level(WHITE.to_vec())
        .colour(Some(colour(&s)));
    b.shape = DngShape::Linear {
        colors: s.codes.to_vec(),
    };
    let preview = ym_core::auto::build_preview(&decode(&b.build())).expect("preview");
    assert_eq!(preview.clip[0], 1, "the clipped block");
    assert_eq!(preview.clip.iter().map(|c| u32::from(*c)).sum::<u32>(), 1);
}

// ---------------------------------------------------------------------------------------------
// Opening and rendering, on the CPU and on the device
// ---------------------------------------------------------------------------------------------

mod open {
    use std::io::Write as _;

    use super::common::{base_env, settle};
    use super::*;
    use ym_color::display::OutputTarget;
    use ym_core::app::gpu::GpuStages;
    use ym_core::pipeline::{
        FullImage, FullRequest, FullTarget, NeutralOnly, PhotoSource, RenderOptions, Renderer,
    };
    use ym_core::session::{OpenOptions, Session};
    use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};

    /// Opens `bytes` through the session (`Media` probes, checks and decodes) and renders it in full with
    /// tiles of `tile` pixels, on the device when `gpu` is given (a strict policy).
    pub fn open_and_render(
        name: &str,
        bytes: &[u8],
        gpu: Option<&Arc<Gpu>>,
        tile: usize,
    ) -> FullImage {
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir =
            std::env::temp_dir().join(format!("ym-dn14-{}-{call}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join(format!("{name}.dng"));
        std::fs::write(&path, bytes).expect("write");
        let session = Session::new(base_env());
        let out = session.open(std::slice::from_ref(&path), OpenOptions::default());
        assert_eq!(out.added.len(), 1, "{name} opens");
        settle(&session);
        let id = out.added[0];
        let view = session.view(id).expect("view");
        let raw = session.raw_image(id).expect("raw");
        let source = PhotoSource::from_view(&view, raw);
        let renderer = Renderer::new(
            Arc::new(NeutralOnly),
            RenderOptions {
                gpu: gpu.map(Arc::clone),
                gpu_stages: GpuStages::ALL,
                gpu_strict: gpu.is_some(),
                full_tile_px: tile,
                ..RenderOptions::default()
            },
        )
        .expect("render thread");
        let picture = renderer
            .render_full(
                &source,
                &FullRequest {
                    target: FullTarget::DisplayLinear(OutputTarget::Srgb),
                },
                &CancelToken::new(),
            )
            .expect("render");
        let _ = std::fs::remove_dir_all(&dir);
        picture
    }

    pub fn gpu() -> Option<Arc<Gpu>> {
        match Gpu::start(GpuConfig::default()) {
            Ok(g) => Some(Arc::new(g)),
            Err(e) => {
                assert!(
                    !gpu_required_by_env(),
                    "YM_REQUIRE_GPU is set but no GPU adapter could be opened: {e}"
                );
                let _ = writeln!(
                    std::io::stderr(),
                    "\n* GPU TESTS SKIPPED in linear_planes: {e}\n"
                );
                None
            }
        }
    }

    /// Every file of the tests: the two sensors, integer and float samples.
    pub fn files() -> Vec<(&'static str, Vec<u8>)> {
        let s = rgbe();
        let mut floats = DngBuilder::linear(W, H, 4)
            .sample_type(32, true)
            .samples(
                (0..H)
                    .flat_map(|y| (0..W).map(move |x| (x, y)))
                    .flat_map(|(x, y)| (0..4).map(move |p| plane_value(&s, patch_of(x, y), p)))
                    .collect(),
            )
            .white_level(vec![1.0; 4])
            .colour(Some(colour(&s)));
        floats.shape = DngShape::Linear {
            colors: s.codes.to_vec(),
        };
        vec![
            ("rgbe-u16", linear4(&rgbe()).build()),
            ("cmyg-u16", linear4(&cmyg()).build()),
            ("rgbe-f32", floats.build()),
            (
                "rgbe-opcodes",
                linear4(&rgbe())
                    .opcodes(2, vec![gain_map()])
                    .opcodes(
                        3,
                        vec![Opcode::FixVignetteRadial {
                            k: [0.2, 0.0, 0.0, 0.0, 0.0],
                            center: [0.5, 0.5],
                        }],
                    )
                    .build(),
            ),
        ]
    }

    fn worst(a: &FullImage, b: &FullImage) -> f32 {
        a.rgb
            .iter()
            .zip(&b.rgb)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn four_plane_files_open_through_media_and_render_on_the_cpu() {
        for (name, bytes) in files() {
            let picture = open_and_render(name, &bytes, None, 1024);
            assert_eq!(
                (picture.width, picture.height),
                (W as usize, H as usize),
                "{name}"
            );
            assert!(picture.rgb.iter().all(|v| v.is_finite()), "{name}");
            assert!(picture.rgb.iter().any(|v| *v > 0.0), "{name}");
            // The patches are four different colours.
            let px = |x: usize, y: usize| {
                let i = (y * picture.width + x) * 3;
                [picture.rgb[i], picture.rgb[i + 1], picture.rgb[i + 2]]
            };
            let (a, b, c, d) = (
                px(W as usize / 4, H as usize / 4),
                px(3 * W as usize / 4, H as usize / 4),
                px(W as usize / 4, 3 * H as usize / 4),
                px(3 * W as usize / 4, 3 * H as usize / 4),
            );
            for (i, (p, q)) in [(a, b), (a, c), (a, d), (b, c), (b, d), (c, d)]
                .into_iter()
                .enumerate()
            {
                assert!(
                    (0..3).any(|k| (p[k] - q[k]).abs() > 1e-3),
                    "{name}: patches differ ({i})"
                );
            }
        }
    }

    #[test]
    fn a_four_plane_file_renders_the_colour_of_the_same_scene_as_a_four_colour_mosaic() {
        let mut worst_d = 0.0f32;
        for (name, lin, mos) in [
            ("rgbe", linear4(&rgbe()), mosaic4(&rgbe())),
            ("cmyg", linear4(&cmyg()), mosaic4(&cmyg())),
        ] {
            let a = open_and_render(name, &lin.build(), None, 1024);
            let b = open_and_render(name, &mos.build(), None, 1024);
            for patch in 0..4 {
                for (x, y) in interior(patch, 12) {
                    let i = (y as usize * a.width + x as usize) * 3;
                    for c in 0..3 {
                        let d = (a.rgb[i + c] - b.rgb[i + c]).abs();
                        worst_d = worst_d.max(d);
                        assert!(
                            d < 5e-3,
                            "{name} patch {patch} ({x}, {y}) channel {c}: {} against {}",
                            a.rgb[i + c],
                            b.rgb[i + c]
                        );
                    }
                }
            }
        }
        eprintln!(
            "[DN-14] rendered display-linear sRGB, LinearRaw against the four-colour mosaic of the same scene, patch interiors: worst |d| = {worst_d:.3e}"
        );
    }

    #[test]
    fn tiles_equal_the_whole_frame_on_the_cpu() {
        for (name, bytes) in files() {
            let whole = open_and_render(name, &bytes, None, 4096);
            let tiled = open_and_render(name, &bytes, None, 64);
            assert_eq!(whole.rgb, tiled.rgb, "{name}: tiles of 64 px");
        }
    }

    #[test]
    fn a_four_plane_photo_renders_on_the_device_without_a_cpu_fallback() {
        let Some(gpu) = gpu() else { return };
        let mut worst_d = 0.0f32;
        for (name, bytes) in files() {
            let host = open_and_render(name, &bytes, None, 4096);
            let device = open_and_render(name, &bytes, Some(&gpu), 4096);
            assert!(
                !device.fell_back_to_cpu,
                "{name}: {:?}",
                device.report.notes
            );
            assert_eq!(
                (device.width, device.height),
                (W as usize, H as usize),
                "{name}"
            );
            let d = worst(&host, &device);
            worst_d = worst_d.max(d);
            // The projection is the host's one pass on both sides (`docs/38` section 35): no kernel runs for
            // the raw group, and the picture is the same bits with a device and without.
            assert_eq!(device.report.runs.raw_groups, 1, "{name}");
            assert_eq!(device.report.runs.device_groups, 0, "{name}");
            eprintln!("[DN-14] {name}: device against host picture, max |d| = {d:.3e}");
            assert!(d < 2e-3, "{name}: {d}");
            // Tiles on the device equal the whole frame on the device.
            let tiled = open_and_render(name, &bytes, Some(&gpu), 64);
            assert!(!tiled.fell_back_to_cpu, "{name} tiled");
            assert_eq!(device.rgb, tiled.rgb, "{name}: device tiles of 64 px");
        }
        eprintln!("[DN-14] device against CPU, worst over the files: max |d| = {worst_d:.3e}");
    }
}
