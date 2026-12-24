//! One source per kind of lens correction, and the lens card's wording for a DNG
//! (`docs/38-dng-input.md` section 8.3, task DN-10).
//!
//! A DNG's opcodes win for the kind they carry (vignetting: `GainMap`, `FixVignetteRadial`;
//! distortion and lateral CA: the warps); a kind with no opcode falls back to Sony's tables when the
//! file has them. The tables are put into the decoded file by hand (DN-06 reads them from a
//! converter's maker note). An ARW has no lens line.

use std::sync::Arc;

use ym_core::camera::{LensLine, OPCODE_NOT_APPLIED_NOTE};
use ym_core::pipeline::raw::{FrameData, RawParams, RawPlan};
use ym_gpu::cpu::detail::NoiseReduction;
use ym_gpu::cpu::sharpen::SharpenParams;
use ym_noise::model::NoiseModel;
use ym_raw::decode::{DecodeOptions, RawImage, decode_bytes};
use ym_raw::metadata::{LensTable, LensTags};
use ym_raw::testgen::dng::{AreaSpec, DngBuilder, DngCfa, Opcode, OpcodeEntry};

const W: u32 = 96;
const H: u32 = 64;

fn vignette_opcode() -> Opcode {
    Opcode::FixVignetteRadial {
        k: [0.3, -0.1, 0.0, 0.0, 0.0],
        center: [0.5, 0.5],
    }
}

fn warp_opcode(ca: bool) -> Opcode {
    let k = |a: f64| [a, 0.02, 0.005, 0.0, 0.0, 0.0];
    Opcode::WarpRectilinear {
        planes: vec![k(1.0 + if ca { 0.0004 } else { 0.0 }), k(1.0), k(1.0)],
        center: [0.5, 0.5],
    }
}

fn decode(b: &DngBuilder) -> RawImage {
    decode_bytes(&b.build(), &DecodeOptions::default()).expect("the file decodes")
}

fn base() -> DngBuilder {
    DngBuilder::cfa(W, H, DngCfa::bayer("RGGB"))
}

fn sony_tables(vignetting: bool, distortion: bool, ca: bool) -> LensTags {
    let table = |knots: &[i16]| {
        let mut raw = vec![knots.len() as i16];
        raw.extend_from_slice(knots);
        LensTable { raw }
    };
    LensTags {
        vignetting: vignetting.then(|| table(&[0, -400, -1500, -3500, -6000])),
        distortion: distortion.then(|| table(&[0, 30, 100, 220, 400, 650])),
        chromatic_aberration: ca.then(|| {
            let mut raw = vec![8i16];
            raw.extend_from_slice(&[0, 300, 800, 1500, 0, -300, -800, -1500]);
            LensTable { raw }
        }),
    }
}

fn params() -> RawParams {
    RawParams {
        g0: [1.0; 3],
        neural_demosaic: false,
        highlight_recovery: false,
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
        noise: NoiseModel {
            a: 2.0e-5,
            b: 1.0e-8,
            delta: [0.0; 4],
            sigma_row: 0.0,
            q: 1.0 / 65535.0,
        },
        diffraction: None,
    }
}

fn plan_of(raw: RawImage, params: &RawParams) -> RawPlan {
    let raw = Arc::new(raw);
    let frame = FrameData::new(&raw).expect("frame");
    RawPlan::new(&raw, &frame, params).expect("plan")
}

fn line(raw: &RawImage) -> LensLine {
    LensLine::of(&raw.meta).expect("a DNG has a lens line")
}

// ---------------------------------------------------------------------------------------------
// The lens card
// ---------------------------------------------------------------------------------------------

#[test]
fn the_lens_line_says_from_the_file_when_the_opcodes_carry_the_kinds() {
    let b = base()
        .opcodes(2, vec![vignette_opcode()])
        .opcodes(3, vec![warp_opcode(false)]);
    let l = line(&decode(&b));
    assert_eq!(
        l.text(),
        "Lens corrections: from the file (vignetting, distortion)"
    );
    assert_eq!(l.note, None);
}

#[test]
fn the_lens_line_names_the_lateral_ca_of_a_warp_with_differing_planes() {
    let b = base().opcodes(3, vec![warp_opcode(true)]);
    assert_eq!(
        line(&decode(&b)).text(),
        "Lens corrections: from the file (distortion, chromatic aberration)"
    );
}

#[test]
fn the_lens_line_says_which_kinds_come_from_the_file_and_which_from_sonys_tables() {
    let b = base().opcodes(2, vec![vignette_opcode()]);
    let mut raw = decode(&b);
    raw.meta.lens_corrections = Some(sony_tables(true, true, false));
    // The vignetting table of the file is not used: the opcode is the source of that kind.
    assert_eq!(
        line(&raw).text(),
        "Lens corrections: from the file (vignetting) and Sony's tables (distortion)"
    );
}

#[test]
fn the_lens_line_says_sonys_tables_when_there_are_no_opcodes() {
    let mut raw = decode(&base());
    raw.meta.lens_corrections = Some(sony_tables(true, true, true));
    assert_eq!(line(&raw).text(), "Lens corrections: Sony's tables");
}

#[test]
fn the_lens_line_says_none_for_a_file_without_lens_data() {
    let l = line(&decode(&base()));
    assert_eq!(l.text(), "Lens data: none");
    assert_eq!(l.note, None);
}

#[test]
fn a_mandatory_opcode_that_is_not_applied_adds_its_sentence() {
    let mut b = base().opcodes(2, vec![vignette_opcode()]);
    b.opcodes[1].push(OpcodeEntry {
        opcode: Opcode::Raw {
            id: 7777,
            version: [1, 6, 0, 0],
            data: vec![1, 2, 3, 4],
        },
        flags: 0,
    });
    let l = line(&decode(&b));
    assert_eq!(l.text(), "Lens corrections: from the file (vignetting)");
    assert_eq!(l.note, Some(OPCODE_NOT_APPLIED_NOTE));
    assert_eq!(
        OPCODE_NOT_APPLIED_NOTE,
        "A correction in this file is not applied."
    );
    // An optional one is skipped without a word.
    let mut b = base().opcodes(2, vec![vignette_opcode()]);
    b.opcodes[1].push(OpcodeEntry {
        opcode: Opcode::Raw {
            id: 7777,
            version: [1, 6, 0, 0],
            data: vec![],
        },
        flags: 1,
    });
    assert_eq!(line(&decode(&b)).note, None);
}

// ---------------------------------------------------------------------------------------------
// The one-source rule in the plan
// ---------------------------------------------------------------------------------------------

#[test]
fn the_opcodes_win_for_their_kind_and_the_sony_table_of_that_kind_is_not_read() {
    let b = base()
        .opcodes(2, vec![vignette_opcode()])
        .opcodes(3, vec![warp_opcode(true)]);
    let mut raw = decode(&b);
    raw.meta.lens_corrections = Some(sony_tables(true, true, true));
    let plan = plan_of(raw, &params());
    // Vignetting: the opcode stage, no Sony knots (the profile is the flat one of an opcode-only
    // profile).
    let v = plan.vignette.as_ref().expect("a vignetting stage");
    assert!(v.opcodes().is_some());
    assert!(v.knot_attenuations().iter().all(|&g| g == 1.0));
    // Distortion and CA: the warp, with no Sony knots beside it.
    let geo = plan.lens.as_ref().expect("a lens geometry");
    assert!(geo.warp().is_some());
    assert!(geo.distortion_knots().is_none());
    assert!(geo.ca_knots().is_none());
    assert!(plan.has_opcode_stages());
}

#[test]
fn a_kind_with_no_opcode_falls_back_to_the_sony_tables() {
    // A vignetting opcode only: distortion and CA come from the tables.
    let b = base().opcodes(2, vec![vignette_opcode()]);
    let mut raw = decode(&b);
    raw.meta.lens_corrections = Some(sony_tables(false, true, true));
    let plan = plan_of(raw, &params());
    assert!(
        plan.vignette
            .as_ref()
            .is_some_and(|v| v.opcodes().is_some())
    );
    let geo = plan.lens.as_ref().expect("a lens geometry from the tables");
    assert!(geo.warp().is_none());
    assert!(geo.distortion_knots().is_some());
    assert!(geo.ca_knots().is_some());
    // A warp without CA and a Sony CA table: the warp's distortion, Sony's CA, and the Sony
    // vignetting table with no vignetting opcode.
    let b = base().opcodes(3, vec![warp_opcode(false)]);
    let mut raw = decode(&b);
    raw.meta.lens_corrections = Some(sony_tables(true, true, true));
    let plan = plan_of(raw, &params());
    let v = plan.vignette.as_ref().expect("the Sony vignetting");
    assert!(v.opcodes().is_none());
    assert!(v.knot_attenuations().iter().any(|&g| g != 1.0));
    let geo = plan.lens.as_ref().expect("geometry");
    assert!(geo.warp().is_some());
    assert!(
        geo.distortion_knots().is_none(),
        "the warp is the distortion"
    );
    assert!(
        geo.ca_knots().is_some(),
        "the warp has no CA: Sony's table is"
    );
}

#[test]
fn the_switches_turn_off_either_source() {
    let b = base()
        .opcodes(2, vec![vignette_opcode()])
        .opcodes(3, vec![warp_opcode(true)]);
    let mut p = params();
    p.lens_corrections = false;
    let plan = plan_of(decode(&b), &p);
    assert!(
        plan.vignette.is_none(),
        "no vignetting opcode with lens corrections off"
    );
    assert!(
        plan.lens.as_ref().is_none_or(|g| g.is_identity()),
        "no distortion with lens corrections off"
    );
    let mut p = params();
    p.chromatic_aberration = false;
    let plan = plan_of(decode(&b), &p);
    let geo = plan.lens.as_ref().expect("the distortion stays");
    assert!(geo.warp().is_some());
    assert!(!geo.ca_on_mosaic() && geo.ca_curves().ok().flatten().is_none());
}

#[test]
fn a_file_without_opcodes_plans_exactly_as_before() {
    let mut raw = decode(&base());
    raw.meta.lens_corrections = Some(sony_tables(true, true, true));
    let plan = plan_of(raw, &params());
    assert!(!plan.has_opcode_stages());
    assert!(plan.warp.is_none() && !plan.opcodes_not_applied);
}

#[test]
fn a_whole_area_gain_map_is_an_opcode_stage_of_the_plan() {
    let area = AreaSpec::whole(W, H, 1);
    let b = base().opcodes(
        2,
        vec![Opcode::GainMap {
            area,
            points: [2, 2],
            spacing: [1.0, 1.0],
            origin: [0.0, 0.0],
            map_planes: 1,
            gains: vec![1.0, 1.5, 1.0, 1.5],
        }],
    );
    let plan = plan_of(decode(&b), &params());
    let stage = plan
        .vignette
        .as_ref()
        .and_then(|v| v.opcodes())
        .expect("a stage");
    assert!(stage.has_vignetting());
    // The Before view's plan leaves the vignetting opcode out.
    let mut p = params();
    p.vignetting = false;
    assert!(plan_of(decode(&b), &p).vignette.is_none());
}

/// What a converter writes for some Sony bodies: red and blue differ from green (a lateral CA) and
/// the green polynomial is `1`, so the warp bends nothing for green.
fn ca_only_warp() -> Opcode {
    let k = |a: f64| [a, 0.0, 0.0, 0.0, 0.0, 0.0];
    Opcode::WarpRectilinear {
        planes: vec![k(1.0004), k(1.0), k(0.9996)],
        center: [0.5, 0.5],
    }
}

#[test]
fn a_warp_that_does_not_bend_green_carries_the_ca_and_leaves_distortion_to_sonys_table() {
    let b = base().opcodes(3, vec![ca_only_warp()]);
    let mut raw = decode(&b);
    assert_eq!(
        line(&raw).text(),
        "Lens corrections: from the file (chromatic aberration)"
    );
    raw.meta.lens_corrections = Some(sony_tables(true, true, true));
    assert_eq!(
        line(&raw).text(),
        "Lens corrections: from the file (chromatic aberration) and Sony's tables (vignetting, distortion)"
    );
    let plan = plan_of(raw, &params());
    let geo = plan.lens.as_ref().expect("geometry");
    assert!(geo.warp().is_some());
    assert!(geo.distortion_knots().is_some(), "Sony's distortion stays");
    assert!(geo.ca_knots().is_none(), "the warp is the CA");
    assert!(
        plan.vignette
            .as_ref()
            .is_some_and(|v| v.opcodes().is_none())
    );
}

// ---------------------------------------------------------------------------------------------
// The Sony route: Sony's table of a kind wins over the file's opcode of that kind (the owner,
// 2026-12-18; `docs/38` section 8.3)
// ---------------------------------------------------------------------------------------------

/// A decoded synthetic DNG that the pipeline treats as a Sony photo (`takes_sony_route`).
fn sony_route(b: &DngBuilder) -> RawImage {
    let mut raw = decode(b);
    raw.meta.dng.as_mut().expect("a DNG").kind = ym_raw::dng::DngKind::Sony;
    assert!(ym_raw::dng::sony::takes_sony_route(
        raw.meta.dng.as_deref().expect("a DNG")
    ));
    raw
}

#[test]
fn on_the_sony_route_the_tables_win_and_an_unused_opcode_is_no_missing_correction() {
    let b = base()
        .opcodes(2, vec![vignette_opcode()])
        .opcodes(3, vec![warp_opcode(true)]);
    let mut raw = sony_route(&b);
    raw.meta.lens_corrections = Some(sony_tables(true, true, true));
    let l = line(&raw);
    assert_eq!(l.text(), "Lens corrections: Sony's tables");
    assert_eq!(l.note, None, "an opcode left unused is not 'not applied'");
    let plan = plan_of(raw, &params());
    let v = plan.vignette.as_ref().expect("the Sony vignetting");
    assert!(v.opcodes().is_none());
    let geo = plan.lens.as_ref().expect("geometry");
    assert!(geo.warp().is_none());
    assert!(geo.distortion_knots().is_some() && geo.ca_knots().is_some());
    assert!(!plan.has_opcode_stages() && plan.warp.is_none());
}

#[test]
fn on_the_sony_route_the_opcodes_serve_the_kinds_the_tables_lack() {
    let b = base()
        .opcodes(2, vec![vignette_opcode()])
        .opcodes(3, vec![warp_opcode(true)]);
    let mut raw = sony_route(&b);
    // Tables for distortion only: vignetting and CA come from the file, distortion from Sony.
    raw.meta.lens_corrections = Some(sony_tables(false, true, false));
    assert_eq!(
        line(&raw).text(),
        "Lens corrections: from the file (vignetting, chromatic aberration) and Sony's tables (distortion)"
    );
    let plan = plan_of(raw, &params());
    assert!(
        plan.vignette
            .as_ref()
            .is_some_and(|v| v.opcodes().is_some())
    );
    let geo = plan.lens.as_ref().expect("geometry");
    assert!(geo.warp().is_some());
    assert!(geo.distortion_knots().is_some(), "Sony's distortion table");
    assert!(geo.ca_knots().is_none(), "the warp's CA");
    // No tables at all: the opcodes carry everything, as on any other file.
    let mut raw = sony_route(&b);
    raw.meta.lens_corrections = None;
    assert_eq!(
        line(&raw).text(),
        "Lens corrections: from the file (vignetting, distortion, chromatic aberration)"
    );
}

// ---------------------------------------------------------------------------------------------
// The vignetting opcodes at 1/k on the frames that are already a colour image
// ---------------------------------------------------------------------------------------------

/// The mean of every `k` by `k` block of each plane of `img`.
fn box_bin(img: &ym_gpu::cpu::RgbImage, k: usize) -> ym_gpu::cpu::RgbImage {
    let (ow, oh) = (img.width / k, img.height / k);
    let mut out = ym_gpu::cpu::RgbImage::new(ow, oh);
    let (n, on) = (img.width * img.height, ow * oh);
    for c in 0..3 {
        for y in 0..oh {
            for x in 0..ow {
                let mut s = 0.0f32;
                for yy in 0..k {
                    for xx in 0..k {
                        s += img.data[c * n + (y * k + yy) * img.width + x * k + xx];
                    }
                }
                out.data[c * on + y * ow + x] = s / (k * k) as f32;
            }
        }
    }
    out
}

fn largest_difference(a: &ym_gpu::cpu::RgbImage, b: &ym_gpu::cpu::RgbImage) -> f32 {
    assert_eq!((a.width, a.height), (b.width, b.height));
    a.data
        .iter()
        .zip(&b.data)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// A bright vignetting lift that is large at the corners, so that an operation placed at the wrong
/// pixel is far from right: `1 + 0.5 r^2` reaches 1.5 at the corner.
fn lift() -> Opcode {
    Opcode::FixVignetteRadial {
        k: [0.5, 0.0, 0.0, 0.0, 0.0],
        center: [0.5, 0.5],
    }
}

#[test]
fn a_method_g_frame_at_one_fourth_has_its_list_3_vignetting_where_the_full_frame_has_it() {
    use ym_core::pipeline::raw::{generic_demosaic, mosaic_rgb};
    use ym_gpu::queue::CancelToken;
    let (w, h) = (192u32, 144u32);
    let samples: Vec<f64> = (0..w * h)
        .map(|i| 30000.0 + f64::from(i % 97) * 5.0)
        .collect();
    let b = DngBuilder::cfa(w, h, DngCfa::xtrans())
        .samples(samples)
        .opcodes(3, vec![lift()]);
    let raw = decode(&b);
    let params = params();
    let raw = Arc::new(raw);
    let frame = FrameData::new(&raw).expect("frame");
    assert!(frame.beyond.is_some(), "X-Trans takes method G");
    let plan = RawPlan::new(&raw, &frame, &params).expect("plan");
    let cancel = CancelToken::new();
    let full = generic_demosaic(&frame, None, &params.noise, &cancel).expect("method G");
    let one = mosaic_rgb(&full, &plan, &params, 1, &cancel).expect("k 1");
    let four = mosaic_rgb(&full, &plan, &params, 4, &cancel).expect("k 4");
    let want = box_bin(&one, 4);
    let worst = largest_difference(&four, &want);
    // The lift is 1.5 at the corner: at the wrong position the difference is of the lift itself (0.2
    // here), 40 times the bound. What is left (measured 2.7e-3) is the lift's change over a bin times
    // the texture inside it: the bin's mean is not the lift at its centre.
    let plain = box_bin(&full, 4);
    let lifted = largest_difference(&want, &plain);
    eprintln!("method G, k 4 against k 1 binned: {worst:e} (the lift itself: {lifted:e})");
    assert!(lifted > 0.1, "the opcode does something: {lifted}");
    assert!(worst < 5e-3, "{worst}");
}

#[test]
fn a_linear_frame_at_one_fourth_has_its_list_2_gain_map_where_the_full_frame_has_it() {
    use ym_core::pipeline::raw::reduced_rgb;
    use ym_gpu::queue::CancelToken;
    let (w, h) = (96u32, 64u32);
    let samples: Vec<f64> = (0..w * h * 3)
        .map(|i| 20000.0 + f64::from(i % 89) * 3.0)
        .collect();
    let gains: Vec<f32> = (0..12).map(|i| 0.7 + 0.1 * (i % 5) as f32).collect();
    let b = DngBuilder::linear(w, h, 3).samples(samples).opcodes(
        2,
        vec![Opcode::GainMap {
            area: AreaSpec::whole(w, h, 3),
            points: [3, 4],
            spacing: [0.5, 1.0 / 3.0],
            origin: [0.0, 0.0],
            map_planes: 1,
            gains,
        }],
    );
    let raw = Arc::new(decode(&b));
    let params = params();
    let frame = FrameData::new(&raw).expect("frame");
    assert!(frame.reduced, "LinearRaw is camera RGB here");
    let plan = RawPlan::new(&raw, &frame, &params).expect("plan");
    let cancel = CancelToken::new();
    let one = reduced_rgb(&frame, &plan, &params, 1, &cancel).expect("k 1");
    let four = reduced_rgb(&frame, &plan, &params, 4, &cancel).expect("k 4");
    let worst = largest_difference(&four, &box_bin(&one, 4));
    eprintln!("linear, k 4 against k 1 binned: {worst:e}");
    // The map's gains differ by up to 0.4 across the frame: at the wrong position the difference is of
    // that order (the bound of 5e-3 is a tenth of the 0.05 it makes at the wrong position); measured
    // 2.1e-3, the map's change over a bin times the texture inside it.
    assert!(worst < 5e-3, "{worst}");
}
