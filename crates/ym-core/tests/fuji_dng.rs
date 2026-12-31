//! A Fujifilm mosaic DNG on the profiles (`docs/39-fuji-raf.md` section 3.1): the route, the exposure
//! offset behind `BaselineExposure`, the white scale of a borrowed profile, the as-shot white, and a DNG
//! against the RAF of the same samples, all on synthetic files.
mod common;

use std::sync::Arc;

use common::*;
use ym_color::consts::{D65_XY, xy_to_xyz};
use ym_color::display::OutputTarget;
use ym_color::exposure::FUJI_ENGINE_GAIN_EV;
use ym_core::auto::{AutoEstimates, AutoInputs, IlluminantModels, IlluminantSource};
use ym_core::camera::PhotoCamera;
use ym_core::dng_route::{
    ColorRoute, camera_gain_ev, color_route_of, route_name, uses_matrix_route,
};
use ym_core::pipeline::{FullImage, FullRequest, FullTarget, NeutralOnly, RenderOptions, Renderer};
use ym_gpu::queue::CancelToken;
use ym_profiles::detect::MatchKind;
use ym_profiles::file_white::{EMBEDDED_JSON, recorded_whites, white_scale};
use ym_raw::layout::CfaColor;
use ym_raw::metadata::{RawMetadata, probe_bytes};
use ym_raw::raf::StandardWhite;
use ym_raw::raf::codec::CodecMosaic;
use ym_raw::testgen::dng::Opcode;
use ym_raw::testgen::dng::{DngBuilder, DngCfa, DngColour};
use ym_raw::testgen::raf::{CameraBlockSpec, RafBuilder, radial_block, radial_samples};

const W: u32 = 1200;
const H: u32 = 804;
const BLACK: f64 = 1024.0;
const WHITE: f64 = 16383.0;

/// A plausible XYZ (D65) to camera matrix; made up, not any camera's.
const CM: [f64; 9] = [0.9, -0.3, -0.1, -0.4, 1.2, 0.2, -0.05, 0.1, 0.6];
/// The same at illuminant A, which the white scale does not read.
const CM_A: [f64; 9] = [1.1, -0.5, 0.0, -0.3, 1.05, 0.3, 0.0, 0.05, 0.6];

/// The mosaic samples of a patchwork under a light of 5200 K, and that light in camera values.
fn samples(xtrans: bool) -> (Vec<u16>, [f64; 3]) {
    let white = light("fujifilm-x-t3", 5200.0);
    let scene = Scene::new(W, H, white, Layout::Patchwork, 0.3);
    let empty = vec![0u16; (W * H) as usize];
    let cfa = if xtrans {
        RafBuilder::xtrans(W, H, 14, &empty).codec_mosaic()
    } else {
        RafBuilder::bayer(W, H, 14, &empty).codec_mosaic()
    };
    let data = (0..H)
        .flat_map(|y| (0..W).map(move |x| (x, y)))
        .map(|(x, y)| {
            let color = match &cfa {
                CodecMosaic::XTrans(t) => t[((y % 6) * 6 + x % 6) as usize],
                CodecMosaic::Bayer(p) => p.color_at(x as usize, y as usize),
            };
            let plane = match color {
                CfaColor::Red => 0,
                CfaColor::Blue => 2,
                _ => 1,
            };
            (BLACK + scene.signal(x, y, plane).clamp(0.0, 1.0) * (WHITE - BLACK)).round() as u16
        })
        .collect();
    (data, white)
}

/// Tag `0xF00C` as the cameras' own RAFs state it.
fn stated(model: &str) -> Vec<u32> {
    match model {
        "X-T3" => vec![302, 367, 823, 17, 302, 619, 482, 21],
        "X-T5" => vec![302, 390, 810, 17, 302, 658, 473, 21],
        "X-E4" => vec![302, 379, 861, 17, 302, 639, 498, 21],
        other => panic!("no tag written down for {other}"),
    }
}

/// The light as a RAF states it: integer gains, green (1000) first, then red and blue.
fn gains(white: [f64; 3]) -> [u32; 3] {
    let gain = |v: f64| (1000.0 / v).round() as u32;
    [1000, gain(white[0]), gain(white[2])]
}

/// The same light as a DNG states it, so that both files hold one ratio.
fn neutral(white: [f64; 3]) -> Vec<f64> {
    let [g, r, b] = gains(white).map(f64::from);
    vec![g / r, 1.0, g / b]
}

/// An X-Trans or Bayer DNG of `samples`, as a converter would name and tag it.
fn dng(make: &str, model: &str, xtrans: bool, baseline: Option<f64>) -> DngBuilder {
    let (data, white) = samples(xtrans);
    // The pattern of the synthetic RAF, so that the two files hold the same samples.
    let letter = |color: CfaColor| match color {
        CfaColor::Red => 'R',
        CfaColor::Blue => 'B',
        _ => 'G',
    };
    let empty = [0u16; 12 * 12];
    let pattern = if xtrans {
        RafBuilder::xtrans(12, 12, 14, &empty).codec_mosaic()
    } else {
        RafBuilder::bayer(12, 12, 14, &empty).codec_mosaic()
    };
    let cfa = match pattern {
        CodecMosaic::XTrans(t) => {
            DngCfa::from_letters(6, 6, &t.iter().map(|c| letter(*c)).collect::<String>())
        }
        CodecMosaic::Bayer(p) => DngCfa::from_letters(
            2,
            2,
            &[(0, 0), (1, 0), (0, 1), (1, 1)]
                .map(|(x, y)| letter(p.color_at(x, y)))
                .iter()
                .collect::<String>(),
        ),
    };
    let mut b = DngBuilder::cfa(W, H, cfa)
        .samples(data.iter().map(|v| f64::from(*v)).collect())
        .colour(Some(DngColour {
            color_matrix: [Some(CM_A.to_vec()), Some(CM.to_vec())],
            illuminant: [Some(17), Some(21)],
            as_shot_neutral: Some(neutral(white)),
            baseline_exposure: baseline,
            ..DngColour::default()
        }))
        .black_level([1, 1], vec![BLACK])
        .white_level(vec![WHITE]);
    b.make = make.into();
    b.model = model.into();
    b
}

fn meta(b: &DngBuilder) -> RawMetadata {
    probe_bytes(&b.build()).expect("probe")
}

fn open(name: &str, bytes: &[u8]) -> Developed {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(dir.path().join(name), bytes).expect("write");
    Developed::open(dir)
}

#[test]
fn only_a_fujifilm_mosaic_of_the_x_and_gfx_bodies_takes_the_profiles() {
    for xtrans in [true, false] {
        // The first X100 writes "FinePix X100", and a body nobody has listed goes by its name.
        for model in ["X-T3", "GFX 50S", "X100V", "X100S", "FinePix X100", "X-T9"] {
            let m = meta(&dng("FUJIFILM", model, xtrans, Some(0.15)));
            assert_eq!(color_route_of(&m), ColorRoute::Fujifilm, "{model}");
            assert!(!uses_matrix_route(m.dng.as_deref().expect("a DNG")));
        }
        for (make, model) in [
            ("FUJIFILM", "FinePix S5Pro"),
            ("FUJIFILM", "FinePix S3Pro"),
            ("Leica", "X2"),
        ] {
            let m = meta(&dng(make, model, xtrans, Some(0.15)));
            assert_eq!(color_route_of(&m), ColorRoute::Matrix, "{make} {model}");
            assert!(uses_matrix_route(m.dng.as_deref().expect("a DNG")));
        }
    }
    // A demosaiced file keeps the matrices: a converter may already have changed its colour.
    let mut linear = DngBuilder::linear(64, 48, 3);
    linear.make = "FUJIFILM".into();
    linear.model = "X-T3".into();
    assert_eq!(color_route_of(&meta(&linear)), ColorRoute::Matrix);
}

#[test]
fn baseline_exposure_is_read_as_the_offset_it_stands_for() {
    let gain = |b: Option<f64>| camera_gain_ev(&meta(&dng("FUJIFILM", "X-T3", true, b)));
    let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-6, "{a} against {b}");
    // The offset is -(BaselineExposure + 0.57) and the gain is the engine's minus the offset.
    near(gain(Some(0.15)), FUJI_ENGINE_GAIN_EV + 0.72);
    near(gain(Some(1.00)), FUJI_ENGINE_GAIN_EV + 1.57);
    // Not stated: absent, 0, an implied offset of 0 and a damaged value.
    for b in [None, Some(0.0), Some(-0.57), Some(-0.575), Some(20.0)] {
        near(gain(b), FUJI_ENGINE_GAIN_EV + 0.72);
    }
}

/// A tag block of a RAF: the exposure offset (when given) beside one other tag of odd length.
fn tag_block(offset: Option<(i16, i16)>) -> Vec<u8> {
    let mut tags: Vec<(u16, Vec<u8>)> = vec![(0x2000, vec![7; 3])];
    if let Some((num, den)) = offset {
        let value = [num.to_be_bytes(), den.to_be_bytes()].concat();
        tags.push((0x9650, value));
    }
    encode_tags(tags)
}

/// The bytes of a tag block.
fn encode_tags(tags: Vec<(u16, Vec<u8>)>) -> Vec<u8> {
    let mut block = u32::try_from(tags.len())
        .expect("few")
        .to_be_bytes()
        .to_vec();
    for (tag, value) in tags {
        block.extend(tag.to_be_bytes());
        block.extend(u16::try_from(value.len()).expect("short").to_be_bytes());
        block.extend(value);
    }
    block
}

/// The private data as the converter lays it out: a maker note of odd length, padded, then the RAF
/// record.
fn private_data(block: &[u8]) -> Vec<u8> {
    private_data_of([9u8; 132], block)
}

/// The same with a RAF header of its own in the record.
fn private_data_of(header: [u8; 132], block: &[u8]) -> Vec<u8> {
    let mut record = b"MM".to_vec();
    record.extend(132u32.to_be_bytes());
    record.extend(header);
    record.extend(u32::try_from(block.len()).expect("small").to_be_bytes());
    record.extend(block);
    // Four bytes follow the tag block in real files.
    record.extend([0; 4]);
    let mut out = b"Adobe\0".to_vec();
    for (name, body) in [(b"MakN", vec![1u8; 11]), (b"RAF ", record)] {
        out.extend(name);
        out.extend(u32::try_from(body.len()).expect("small").to_be_bytes());
        out.extend(&body);
        if body.len() % 2 == 1 {
            out.push(0);
        }
    }
    out
}

/// Where the `RAF ` record's name starts in [`private_data`].
const RECORD_AT: usize = 6 + 8 + 11 + 1;

fn recorded(private: Vec<u8>, baseline: f64) -> RawMetadata {
    let mut b = dng("FUJIFILM", "X-T3", true, Some(baseline));
    b.private_data = Some(private);
    meta(&b)
}

#[test]
fn the_offset_in_the_raf_record_goes_before_baseline_exposure() {
    let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-6, "{a} against {b}");
    let gain = |offset| camera_gain_ev(&recorded(private_data(&tag_block(Some(offset))), 0.15));
    near(gain((-158, 100)), FUJI_ENGINE_GAIN_EV + 1.58);
    // As in a RAF: 0, a zero denominator and more than 5 EV read as -0.72.
    for offset in [(0, 100), (-72, 0), (-600, 100)] {
        near(gain(offset), FUJI_ENGINE_GAIN_EV + 0.72);
    }
    // The same value in a RAF gives the same gain.
    let (data, _) = samples(true);
    for offset in [(-158, 100), (0, 100)] {
        let mut raf = RafBuilder::xtrans(W, H, 14, &data);
        raf.model = "X-T3".to_owned();
        raf.exposure = offset;
        let raf = probe_bytes(&raf.build()).expect("probe");
        near(camera_gain_ev(&raf), gain(offset));
    }
}

#[test]
fn a_record_that_cannot_be_read_falls_back_to_baseline_exposure() {
    let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-6, "{a} against {b}");
    // `BaselineExposure` 1.00 stands for an offset of -1.57.
    let fallback = FUJI_ENGINE_GAIN_EV + 1.57;
    let gain = |private: Vec<u8>| camera_gain_ev(&recorded(private, 1.0));
    let block = tag_block(Some((-72, 100)));
    let whole = private_data(&block);
    near(gain(whole.clone()), FUJI_ENGINE_GAIN_EV + 0.72);
    near(gain(Vec::new()), fallback);
    near(gain(private_data(&tag_block(None))), fallback);
    // Cut at every length up to the end of the tag block (four spare bytes and a pad byte follow).
    let end = whole.len() - 4 - (whole.len() % 2);
    for length in 0..end - 1 {
        near(gain(whole[..length].to_vec()), fallback);
    }
    // Each length and count made too large, and a byte order the converter does not write.
    let header = RECORD_AT + 8 + 2;
    let dir = header + 4 + 132;
    for at in [6 + 4, RECORD_AT + 4, header, dir, dir + 4] {
        let mut damaged = whole.clone();
        damaged[at..at + 4].copy_from_slice(&u32::MAX.to_be_bytes());
        near(gain(damaged), fallback);
    }
    let mut little = whole.clone();
    little[RECORD_AT + 8..RECORD_AT + 10].copy_from_slice(b"II");
    near(gain(little), fallback);
    // A count one above the entries that are there.
    let mut count = block.clone();
    count[3] += 1;
    near(gain(private_data(&count)), fallback);
    // Another maker's file is not read at all.
    let mut other = dng("Leica", "X2", true, Some(1.0));
    other.private_data = Some(whole);
    assert_eq!(
        meta(&other).dng.expect("a DNG").raf_exposure_offset_ev,
        None
    );
}

#[test]
fn a_file_without_an_as_shot_white_takes_no_white_scale() {
    let mut b = dng("FUJIFILM", "X-T5", true, Some(0.15));
    b.colour.as_mut().expect("colour").as_shot_neutral = None;
    let d = open("DSCF0001.DNG", &b.build());
    let view = d.session.view(d.id).expect("view");
    assert_eq!(view.camera.matched.white_scale, [1.0; 3]);
}

#[test]
fn a_stand_in_that_is_not_in_the_table_takes_the_d65_matrix() {
    let scale = |b: &DngBuilder| {
        let d = open("DSCF0001.DNG", &b.build());
        let view = d.session.view(d.id).expect("view");
        let stand_in = view.camera.matched.how != MatchKind::Exact;
        assert_eq!(
            route_name(&d.source().raw.meta, stand_in).map(|r| r.id),
            Some(if stand_in {
                "fujifilm_stand_in"
            } else {
                "fujifilm_registry"
            })
        );
        assert!(view.estimates.route.is_none(), "the spectral profile route");
        view.camera.matched.white_scale
    };
    let one = [1.0; 3];
    for xtrans in [true, false] {
        let d = |model| dng("FUJIFILM", model, xtrans, Some(0.15));
        // A body with its own curves.
        assert_eq!(scale(&d("X-T3")), one);
        // A stand-in: the profile's D55 white over the body's white for D65.
        assert!(recorded_whites("X-T9", None).is_none());
        let got = scale(&d("X-T9"));
        let store = profiles();
        let curves = store
            .profile_by_name("fujifilm-x-t3")
            .expect("profile")
            .locus
            .rgb_at(5503.0);
        let white = xy_to_xyz(D65_XY);
        let body: [f64; 3] =
            std::array::from_fn(|r| (0..3).map(|c| CM[3 * r + c] * white[c]).sum());
        for k in [0, 2] {
            let want = curves[k] * body[1] / body[k];
            assert!((got[k] - want).abs() < 1e-9, "{got:?}, channel {k}: {want}");
        }
        assert_eq!(got[1], 1.0);
    }
}

#[test]
fn a_white_scale_follows_the_calibration_and_needs_a_d65_matrix() {
    let scale = |colour: &dyn Fn(&mut DngColour)| {
        let mut b = dng("FUJIFILM", "X-T9", true, Some(0.15));
        colour(b.colour.as_mut().expect("colour"));
        let d = open("DSCF0001.DNG", &b.build());
        d.session
            .view(d.id)
            .expect("view")
            .camera
            .matched
            .white_scale
    };
    let plain = scale(&|_| {});
    let calibrated = scale(&|c| {
        c.camera_calibration[1] = Some(vec![1.1, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    });
    assert!(
        (calibrated[0] * 1.1 - plain[0]).abs() < 1e-9,
        "{calibrated:?}"
    );
    let balanced = scale(&|c| c.analog_balance = Some(vec![1.0, 1.0, 1.2]));
    assert!((balanced[2] * 1.2 - plain[2]).abs() < 1e-9, "{balanced:?}");
    // Only a matrix for another light, and a scale outside the registry's range.
    assert_eq!(scale(&|c| c.illuminant = [Some(17), Some(20)]), [1.0; 3]);
    assert_eq!(
        scale(&|c| c.analog_balance = Some(vec![8.0, 1.0, 1.0])),
        [1.0; 3]
    );
}

#[test]
fn the_as_shot_white_of_a_dng_is_read() {
    for xtrans in [true, false] {
        let b = dng("FUJIFILM", "X-T3", xtrans, Some(0.15));
        let want = b
            .colour
            .clone()
            .expect("colour")
            .as_shot_neutral
            .expect("neutral");
        let wb = meta(&b).wb_as_shot.expect("an as-shot white");
        // Green over red and green over blue, whatever the mosaic's order.
        let [r, g1, g2, bl] = wb.map(f64::from);
        assert_eq!(g1, g2);
        assert!((g1 / r - want[0]).abs() < 1e-3, "{wb:?}");
        assert!((g1 / bl - want[2]).abs() < 1e-3, "{wb:?}");
    }
}

/// The linear picture without the parts that read the noise estimate, which follows the ISO: the synthetic
/// RAF states one and the DNG does not.
fn linear(d: &Developed) -> FullImage {
    let renderer = Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            data_root: Some(data_root()),
            ..RenderOptions::default()
        },
    )
    .expect("render thread");
    let src = d.source();
    let mut s = src.settings.clone();
    s.input_mut().noise_reduction =
        ym_core::settings::AutoOr::Manual(ym_core::settings::NoiseReductionValue {
            luminance: 0.0,
            color: 0.0,
            detail: 50.0,
        });
    s.input_mut().sharpen = ym_core::settings::AutoOr::Manual(ym_core::settings::SharpenValue {
        amount: 0.0,
        radius_px: 0.8,
    });
    s.output_mut().output_sharpening = 0.0;
    s.input_mut().decode.neural_demosaic = false;
    renderer
        .render_full(
            &src.with_settings(s),
            &FullRequest {
                target: FullTarget::DisplayLinear(OutputTarget::Viewport),
            },
            &CancelToken::new(),
        )
        .expect("full render")
}

/// A synthetic X-T3 RAF and the DNG a converter would make of it: the same samples and the same white.
fn raf_and_dng(model: &str, xtrans: bool) -> (Vec<u8>, Vec<u8>) {
    let (data, white) = samples(xtrans);
    let mut raf = if xtrans {
        RafBuilder::xtrans(W, H, 14, &data)
    } else {
        RafBuilder::bayer(W, H, 14, &data)
    };
    raf.strip = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    raf.model = model.to_owned();
    raf.black = vec![BLACK as u32; raf.black.len()];
    raf.as_shot = gains(white);
    raf.exposure = (-72, 100);
    raf.whites = stated(model);
    // The DNG below states no lens correction, so the RAF has no lens tables either.
    raf.lens = Default::default();
    let raf = raf.build();
    // A converter keeps the camera's frame as the default crop.
    let crop = probe_bytes(&raf)
        .expect("probe")
        .crop
        .expect("a camera crop");
    let mut converted = dng("FUJIFILM", model, xtrans, Some(0.15));
    converted.default_crop = Some(([crop.x, crop.y], [crop.width, crop.height]));
    (raf, converted.build())
}

#[test]
fn a_dng_renders_as_the_raf_of_the_same_samples() {
    for xtrans in [true, false] {
        let (raf, converted) = raf_and_dng("X-T3", xtrans);
        let a = open("DSCF0001.ARW", &raf);
        let b = open("DSCF0001.DNG", &converted);
        let (a, b) = (linear(&a), linear(&b));
        assert_eq!((a.width, a.height), (b.width, b.height), "xtrans {xtrans}");
        let mut difference: Vec<f32> = a
            .rgb
            .iter()
            .zip(&b.rgb)
            .map(|(x, y)| (x - y).abs())
            .collect();
        difference.sort_by(f32::total_cmp);
        // All but one value in a thousand: the Bayer demosaic reads the noise estimate where it chooses a
        // direction, so a few pixels on the edges of the patches may differ with the ISO.
        let most = difference[difference.len() - difference.len() / 1000 - 1];
        assert!(most < 1e-3, "xtrans {xtrans}: 99.9th percentile {most}");
    }
}

/// The light estimate and the white scale of a file, with the light estimator of its profile.
fn estimated(env: &ym_core::session::SessionEnv, name: &str, bytes: &[u8]) -> ([f64; 3], [f64; 3]) {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join(name);
    std::fs::write(&path, bytes).expect("write");
    let raw = ym_raw::decode::decode(&path).expect("decode");
    let camera = PhotoCamera::new(&env.profiles, &raw.meta, None);
    let profile = env.profiles.resolve(&camera.matched);
    let model = env.illuminants.get(profile.id.as_str());
    let est = AutoEstimates::compute(
        &raw,
        &AutoInputs {
            profile,
            illuminant_model: model.map(Arc::as_ref),
            priors: &env.priors,
        },
    )
    .expect("estimates");
    assert!(matches!(
        est.illuminant.source,
        IlluminantSource::Model {
            prior_used: true,
            ..
        }
    ));
    (est.color.w_scene_initial, camera.matched.white_scale)
}

/// The DNG of a body against its RAF: the same white scale and the same light estimate. `own` says that the
/// body has curves of its own, so the scale is 1, 1, 1.
fn assert_dng_reads_as_raf(model: &str, own: bool) {
    let mut env = base_env();
    env.illuminants = Arc::new(IlluminantModels::load(&data_root(), &env.profiles));
    for xtrans in [true, false] {
        let (raf, converted) = raf_and_dng(model, xtrans);
        let (a, scale_a) = estimated(&env, "a.RAF", &raf);
        let (b, scale_b) = estimated(&env, "b.DNG", &converted);
        assert_eq!(scale_a, scale_b, "{model}, xtrans {xtrans}");
        assert_eq!(scale_a == [1.0; 3], own, "{model}: {scale_a:?}");
        // Not the same bits: the DNG states the white as a neutral, rounded fractions of the RAF's gains.
        for (x, y) in a.iter().zip(&b) {
            assert!(
                (x / y - 1.0).abs() < 1e-5,
                "{model}, xtrans {xtrans}: {a:?} {b:?}"
            );
        }
    }
}

#[test]
fn a_dng_gets_the_light_estimate_of_its_raf() {
    assert_dng_reads_as_raf("X-T3", true);
}

/// The X-T5's matrix here (a made-up one) disagrees with its tag.
#[test]
fn a_dng_of_a_stand_in_gets_the_light_estimate_of_its_raf() {
    assert_dng_reads_as_raf("X-T5", false);
}

#[test]
fn a_dng_of_a_sensor_family_body_gets_the_light_estimate_of_its_raf() {
    assert_dng_reads_as_raf("X-E4", false);
}

/// The record of a converted file that states the firmware of the camera.
fn firmware_record(firmware: &[u8; 4]) -> Vec<u8> {
    let mut header = [0u8; 132];
    header[44..48].copy_from_slice(firmware);
    private_data_of(header, &tag_block(Some((-72, 100))))
}

#[test]
fn a_dng_takes_the_whites_of_its_firmware() {
    let scale = |private: Option<Vec<u8>>| {
        let mut b = dng("FUJIFILM", "X-T5", true, Some(0.15));
        b.private_data = private;
        let m = meta(&b);
        let camera = PhotoCamera::new(&profiles(), &m, None);
        camera.matched.white_scale
    };
    let want = |firmware| {
        let store = profiles();
        let profile = store.profile_by_name("fujifilm-x-t3").expect("profile");
        let whites = recorded_whites("X-T5", firmware).expect("in the table");
        white_scale(&whites, profile).expect("a scale").scale
    };
    assert_ne!(want(None), want(Some("0203")));
    assert_eq!(scale(None), want(None));
    assert_eq!(scale(Some(firmware_record(b"0100"))), want(None));
    assert_eq!(scale(Some(firmware_record(b"0203"))), want(Some("0203")));
    assert_eq!(scale(Some(firmware_record(b"0400"))), want(Some("0203")));
    // No digits, or a record cut short: the usual values.
    assert_eq!(scale(Some(firmware_record(b"v2.3"))), want(None));
    let whole = firmware_record(b"0203");
    for length in 0..RECORD_AT + 8 + 6 + 48 {
        assert_eq!(
            scale(Some(whole[..length].to_vec())),
            want(None),
            "{length}"
        );
    }
}

/// For every row of the table, whatever the body's match (own curves, sensor family or stand-in), the DNG
/// takes the white scale of the RAF that states the row's tag.
#[test]
fn every_model_of_the_table_has_one_white_scale_for_raf_and_dng() {
    let table: serde_json::Value = serde_json::from_str(EMBEDDED_JSON).expect("the table");
    let rows = table["models"].as_array().expect("rows");
    let store = profiles();
    let (raf, converted) = raf_and_dng("X-T3", true);
    let raf = probe_bytes(&raf).expect("RAF");
    let converted = probe_bytes(&converted).expect("DNG");
    let mut matches = std::collections::HashSet::new();
    // The two whose header states no firmware are rows as any other.
    for model in ["X-A3", "X-A10"] {
        assert!(rows.iter().any(|row| row["model"] == model), "{model}");
    }
    for row in rows {
        let model = row["model"].as_str().expect("model");
        let tag: Vec<u32> = serde_json::from_value(row["tag"].clone()).expect("tag");
        let mut a = raf.clone();
        a.model = model.to_owned();
        a.raf.as_deref_mut().expect("a RAF").standard_whites = tag
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&[g, r, b, illuminant]| StandardWhite {
                illuminant,
                grb: [g, r, b],
            })
            .collect();
        let mut b = converted.clone();
        b.model = model.to_owned();
        b.dng.as_deref_mut().expect("a DNG").raf_firmware =
            row["from_firmware"].as_str().map(str::to_owned);
        let [a, b] = [a, b].map(|m| PhotoCamera::new(&store, &m, None).matched);
        assert_eq!(a.how, b.how, "{model}");
        assert_eq!(a.white_scale, b.white_scale, "{model}");
        // A body with curves of its own keeps 1, 1, 1; every other one takes the file's white.
        assert_eq!(
            a.how == MatchKind::Exact,
            a.white_scale == [1.0; 3],
            "{model}"
        );
        matches.insert(std::mem::discriminant(&a.how));
    }
    assert_eq!(matches.len(), 3, "exact, family and stand-in bodies");
}

#[test]
fn a_dng_of_the_table_without_an_as_shot_white_takes_no_white_scale() {
    for model in ["X-T5", "X-E4"] {
        let mut b = dng("FUJIFILM", model, true, Some(0.15));
        b.colour.as_mut().expect("colour").as_shot_neutral = None;
        let m = meta(&b);
        assert!(recorded_whites(&m.model, None).is_some(), "{model}");
        let camera = PhotoCamera::new(&profiles(), &m, None);
        assert_eq!(camera.matched.white_scale, [1.0; 3], "{model}");
    }
}

/// The camera's frame of the synthetic RAF, `(x, y, width, height)`.
const FRAME: [u32; 4] = [4, 2, W - 8, H - 4];

/// The private data of a converted file with the camera's block: the size, the frame and the block.
fn with_block(block: &[u8]) -> Vec<u8> {
    let pair = |a: u32, b: u32| {
        [a, b]
            .into_iter()
            .flat_map(|v| u16::try_from(v).expect("small").to_be_bytes())
            .collect::<Vec<u8>>()
    };
    let [x, y, w, h] = FRAME;
    private_data(&encode_tags(vec![
        (0x0100, pair(H, W)),
        (0x0110, pair(y, x)),
        (0x0111, pair(h, w)),
        (0xC000, block.to_vec()),
    ]))
}

/// A converted X-Trans file with the frame of the RAF and, when given, the camera's block.
fn converted(make: &str, block: Option<&[u8]>, opcodes: bool) -> DngBuilder {
    let mut b = dng(make, "X-T3", true, Some(0.15));
    let [x, y, w, h] = FRAME;
    b.default_crop = Some(([x, y], [w, h]));
    b.private_data = block.map(with_block);
    if opcodes {
        b = b.opcodes(
            3,
            vec![
                Opcode::WarpRectilinear {
                    planes: vec![[0.97, 0.03, 0.0, 0.0, 0.0, 0.0]],
                    center: [0.5; 2],
                },
                Opcode::FixVignetteRadial {
                    k: [0.3, 0.1, 0.0, 0.0, 0.0],
                    center: [0.5; 2],
                },
            ],
        );
    }
    b
}

fn render(b: &DngBuilder) -> Vec<f32> {
    linear(&open("DSCF0001.DNG", &b.build())).rgb
}

fn lens_line(m: &RawMetadata) -> String {
    let line = ym_core::camera::LensLine::of(m).expect("a line");
    format!("{}: {}", line.label, line.value)
}

/// The RAF of the same samples with `tables`.
fn raf_of(tables: ym_raw::raf::RafLensTables) -> Vec<u8> {
    let (data, white) = samples(true);
    let mut raf = RafBuilder::xtrans(W, H, 14, &data);
    raf.strip = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    raf.black = vec![BLACK as u32; raf.black.len()];
    raf.as_shot = gains(white);
    raf.lens = tables;
    raf.build()
}

/// The public tables the camera writes beside `spec`'s block, worked out here: a knot at every third
/// sample, percent cut towards zero.
fn public_tables(spec: &CameraBlockSpec) -> ym_raw::raf::RafLensTables {
    let half_diagonal = f64::from(W).hypot(f64::from(H)) / 2.0;
    let first = [half_diagonal as i32, 9];
    let radii: Vec<[i32; 2]> = (1..=9)
        .map(|k| {
            let r = 1420.0 * (f64::from(k) / 8.0).sqrt();
            [r.round() as i32, 1420]
        })
        .collect();
    let at = |of: &dyn Fn(usize) -> [i32; 2]| (1..=9).map(|k| of(3 * k)).collect::<Vec<_>>();
    let table = |values: Vec<[i32; 2]>| {
        let mut out = vec![first];
        out.extend(&radii);
        out.extend(values);
        out
    };
    let distortion = at(&|i| {
        let percent = (i64::from(spec.distortion[i]) - 65_536) * 10_000 / 95;
        [percent as i32, 65_536]
    });
    let vignetting = at(&|i| {
        let light = 2048_i64 * 2048 * 100 / i64::from(spec.vignetting[i]);
        [light as i32, 2048]
    });
    let mut ca = table(at(&|i| [i32::from(spec.red[i]), 65_536]));
    ca.extend(at(&|i| [i32::from(spec.blue[i]), 65_536]));
    ca.push(first);
    ym_raw::raf::RafLensTables {
        distortion: Some(table(distortion)),
        chromatic_aberration: Some(ca),
        vignetting: Some(table(vignetting)),
        zoom: None,
    }
}

fn file_tables(m: &RawMetadata) -> Option<ym_raw::raf::FujiLensCorrection> {
    ym_core::dng_route::file_lens_tables(m)
}

#[test]
fn the_cameras_block_corrects_a_dng_as_the_raf_tables_correct_the_raf() {
    let spec = CameraBlockSpec::typical((W, H));
    let raf = raf_of(public_tables(&spec));
    let dng = converted("FUJIFILM", Some(&spec.build()), true);
    let (of_raf, of_dng) = (probe_bytes(&raf).expect("probe"), meta(&dng));
    assert!(file_tables(&of_raf).is_some());
    assert_eq!(file_tables(&of_dng), file_tables(&of_raf));
    assert_eq!(lens_line(&of_dng), lens_line(&of_raf));
    // The file's own warp and vignetting are gone, so they are applied no second time.
    assert!(of_dng.dng.as_deref().expect("a DNG").opcodes.is_empty());
    let with = render(&dng);
    assert_eq!(
        with,
        render(&converted("FUJIFILM", Some(&spec.build()), false))
    );
    let raf = linear(&open("DSCF0001.ARW", &raf)).rgb;
    assert_eq!(raf.len(), with.len());
    let mut difference: Vec<f32> = raf.iter().zip(&with).map(|(a, b)| (a - b).abs()).collect();
    difference.sort_by(f32::total_cmp);
    let most = difference[difference.len() - difference.len() / 1000 - 1];
    assert!(most < 1e-3, "99.9th percentile {most}");
}

#[test]
fn a_camera_that_states_no_correction_is_not_corrected_by_the_files_opcodes() {
    let none = CameraBlockSpec {
        sensor: Some((W, H)),
        ..CameraBlockSpec::default()
    };
    let dng = converted("FUJIFILM", Some(&none.build()), true);
    assert_eq!(file_tables(&meta(&dng)), Some(Default::default()));
    assert_eq!(lens_line(&meta(&dng)), "Lens data: none");
    assert_eq!(render(&dng), render(&converted("FUJIFILM", None, false)));
    // One table of zeros leaves the others in use.
    for (kind, change) in [
        (
            "distortion",
            (|s| s.distortion = [0; 31]) as fn(&mut CameraBlockSpec),
        ),
        ("vignetting", |s| s.vignetting = [0; 28]),
        ("chromatic aberration", |s| {
            (s.red, s.blue) = ([0; 28], [0; 28])
        }),
    ] {
        let mut spec = CameraBlockSpec::typical((W, H));
        change(&mut spec);
        let dng = converted("FUJIFILM", Some(&spec.build()), true);
        let line = lens_line(&meta(&dng));
        assert!(
            line.starts_with("Lens corrections") && !line.contains(kind),
            "{line}"
        );
    }
}

#[test]
fn a_block_that_cannot_be_used_leaves_the_file_as_it_is() {
    let good = CameraBlockSpec::typical((W, H));
    let mut damaged = good.clone();
    damaged.vignetting[0] = 100;
    // A table the rules of a RAF's tables refuse: a factor that folds the image over.
    let mut folded = good.clone();
    folded.distortion[24] = 45_000;
    folded.distortion[21] = 90_000;
    let plain = converted("FUJIFILM", None, true);
    let as_is = meta(&plain).dng.expect("a DNG");
    assert!(as_is.raf_lens.is_none() && !as_is.opcodes.is_empty());
    let want = render(&plain);
    for block in [damaged.build(), folded.build()] {
        let b = converted("FUJIFILM", Some(&block), true);
        let info = meta(&b).dng.expect("a DNG");
        assert_eq!(info.raf_lens, None);
        assert_eq!(info.opcodes, as_is.opcodes);
        assert_eq!(render(&b), want);
    }
    // A file cut to another size than the camera's frame.
    let mut cut = converted("FUJIFILM", Some(&good.build()), true);
    cut.default_crop = Some(([FRAME[0], FRAME[1]], [FRAME[2] / 2, FRAME[3] / 2]));
    assert_eq!(meta(&cut).dng.expect("a DNG").raf_lens, None);
    assert_ne!(
        render(&converted("FUJIFILM", Some(&good.build()), true)),
        want
    );
}

#[test]
fn a_file_of_another_make_never_reads_the_block() {
    let mut spec = CameraBlockSpec::typical((W, H));
    spec.black = Some(1020);
    let other = meta(&converted("Leica", Some(&spec.build()), true))
        .dng
        .expect("a DNG");
    assert_eq!(other.raf_lens, None);
    assert!(!other.opcodes.is_empty());
    assert!(other.levels.black.iter().all(|&b| f64::from(b) == BLACK));
}

#[test]
fn the_cameras_black_takes_the_place_of_the_files() {
    let black = |value| CameraBlockSpec {
        black: Some(value),
        ..CameraBlockSpec::default()
    };
    let b = converted("FUJIFILM", Some(&black(1020).build()), false);
    let levels = meta(&b).dng.expect("a DNG").levels;
    assert!(levels.black.iter().all(|&v| v == 1020.0));
    let mut stated = converted("FUJIFILM", None, false);
    stated = stated.black_level([1, 1], vec![1020.0]);
    assert_eq!(render(&b), render(&stated));
    // Too far from the file's to be the same level.
    let far = converted("FUJIFILM", Some(&black(900).build()), false);
    let levels = meta(&far).dng.expect("a DNG").levels;
    assert!(levels.black.iter().all(|&v| f64::from(v) == BLACK));
}

#[test]
fn a_block_without_a_distortion_table_takes_the_distortion_of_the_files_warp() {
    let spec = CameraBlockSpec {
        old_shape: true,
        sensor: None,
        ..CameraBlockSpec::typical((W, H))
    };
    let with_warp = |tangential: f64| {
        converted("FUJIFILM", Some(&spec.build()), false).opcodes(
            3,
            vec![Opcode::WarpRectilinear {
                planes: vec![[0.97, 0.03, 0.0, 0.0, tangential, 0.0]],
                center: [0.5; 2],
            }],
        )
    };
    let read = file_tables(&meta(&with_warp(0.0))).expect("tables");
    assert!(read.vignetting.is_some() && read.chromatic_aberration.is_some());
    // The warp takes a corrected radius r to r (0.97 + 0.03 r^2) of the half-diagonal of the whole image;
    // the table states the factor over 0.97 at the raw radius of the frame.
    let frame = f64::from(FRAME[2]).hypot(f64::from(FRAME[3]));
    let scale = frame / f64::from(W).hypot(f64::from(H));
    let table = read.distortion.expect("distortion");
    for r in [0.5, 0.8, 1.0] {
        let corrected: f64 = r * scale;
        let factor = 0.97 + 0.03 * corrected * corrected;
        let raw = corrected * factor / scale;
        let got = table.eval(raw);
        assert!((got - factor / 0.97).abs() < 5e-4, "r {r}: {got}");
    }
    // A warp that a radial table cannot state leaves the file as it is.
    let info = meta(&with_warp(0.01)).dng.expect("a DNG");
    assert_eq!(info.raf_lens, None);
    assert!(!info.opcodes.is_empty());
}

#[test]
fn a_dng_with_two_samples_per_photosite_is_read_from_the_frame_the_raf_holds() {
    let (data, _) = samples(true);
    let two = |make: &str| {
        let values = data
            .iter()
            .flat_map(|v| [f64::from(*v / 2), f64::from(*v)])
            .collect();
        dng(make, "X10", true, Some(0.15))
            .cfa_samples(2)
            .samples(values)
            .black_level([1, 1], vec![BLACK; 2])
    };
    let one = dng("FUJIFILM", "X10", true, Some(0.15));
    let info = meta(&two("FUJIFILM")).dng.expect("a DNG");
    assert_eq!((info.samples_per_pixel, info.mosaic_sample()), (2, 1));
    assert_eq!(render(&two("FUJIFILM")), render(&one));
    // Another maker's file, and a FinePix one, keep the first sample.
    let other = meta(&two("Leica")).dng.expect("a DNG");
    assert_eq!(other.mosaic_sample(), 0);
}

/// A converted file with the 4096 byte block and the warp a converter writes: three planes.
fn radial_dng(block: &[u8]) -> DngBuilder {
    converted("FUJIFILM", Some(block), false).opcodes(
        3,
        vec![
            Opcode::WarpRectilinear {
                planes: vec![
                    [0.9695, 0.0302, 0.0, 0.0, 0.0, 0.0],
                    [0.97, 0.03, 0.0, 0.0, 0.0, 0.0],
                    [0.9706, 0.0298, 0.0, 0.0, 0.0, 0.0],
                ],
                center: [0.5; 2],
            },
            Opcode::FixVignetteRadial {
                k: [0.3, 0.1, 0.0, 0.0, 0.0],
                center: [0.5; 2],
            },
        ],
    )
}

#[test]
fn the_radial_block_gives_a_dng_its_distortion_and_framing() {
    let block = radial_block(radial_samples(-6.0, 1.02));
    let b = radial_dng(&block);
    let info = meta(&b).dng.expect("a DNG");
    let read = info.raf_lens.as_ref().expect("tables");
    // The zoom is the block's, the distortion its table (not the warp's), the CA the warp's.
    assert!((read.zoom.expect("a zoom") - 1.0 / 1.02).abs() < 1e-4);
    let distortion = read.distortion.as_ref().expect("distortion");
    assert!((distortion.eval(1.0) - 0.94).abs() < 1e-4);
    let [red, blue] = read.chromatic_aberration.as_ref().expect("CA");
    assert!(red.eval(1.0) < 1.0 && blue.eval(1.0) > 1.0);
    assert!(read.vignetting.is_none());
    // The warp is gone, the vignetting opcode stays and is named.
    assert_eq!(info.opcodes.list(3).len(), 1);
    assert_eq!(
        lens_line(&meta(&b)),
        "Lens corrections: from the file (vignetting, distortion, chromatic aberration)"
    );
    // A block that states no distortion and no framing leaves the warp's CA.
    let flat = radial_dng(&radial_block(radial_samples(0.0, 1.0)));
    let read = meta(&flat).dng.expect("a DNG").raf_lens.expect("tables");
    assert!(read.distortion.is_none() && read.zoom.is_none());
    assert!(read.chromatic_aberration.is_some());
}

#[test]
fn a_raf_and_its_dng_are_framed_by_the_stated_zoom() {
    use ym_core::pipeline::fuji_lens::fuji_lens_stages;
    let switches = ym_gpu::cpu::lens::LensSwitches::default();
    // Unscaled, smaller than the whole raw (as the cameras do), and pincushion framed to the corner.
    for (percent, zoom, within) in [
        (-6.0, 1.0, true),
        (-6.0, 0.99, true),
        (5.0, 1.0 / 1.05, true),
        (-6.0, 1.3, false),
    ] {
        let block = radial_block(radial_samples(percent, 1.0 / zoom));
        let (data, white) = samples(true);
        let mut raf = RafBuilder::xtrans(W, H, 14, &data);
        raf.strip = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        raf.black = vec![BLACK as u32; raf.black.len()];
        raf.as_shot = gains(white);
        raf.lens = stated_public_tables(percent);
        raf.camera_block = Some(block.clone());
        let of_raf = file_tables(&probe_bytes(&raf.build()).expect("probe")).expect("tables");
        let of_dng = file_tables(&meta(&radial_dng(&block))).expect("tables");
        let stated = of_raf.zoom.expect("a zoom");
        assert!((stated - zoom).abs() < 1e-4);
        assert_eq!(of_dng.zoom, of_raf.zoom);
        let [w, h] = [FRAME[2] as usize, FRAME[3] as usize];
        for lens in [&of_raf, &of_dng] {
            let stages = fuji_lens_stages(lens, w, h, switches).expect("stages");
            assert!(stages.geometry.frame_is_valid() || percent > 0.0);
            if within {
                assert!(
                    (stages.zoom - stated).abs() < 2e-3,
                    "{percent} {zoom}: {}",
                    stages.zoom
                );
            } else {
                // Past the raw: lowered to the largest that stays inside.
                assert!(stages.zoom < 1.2, "{}", stages.zoom);
            }
        }
    }
}

/// The public tables of a RAF whose distortion is `percent r^2`.
fn stated_public_tables(percent: f64) -> ym_raw::raf::RafLensTables {
    let half_diagonal = f64::from(FRAME[2]).hypot(f64::from(FRAME[3])) / 2.0;
    let mut distortion = vec![[half_diagonal as i32, 11]];
    distortion.extend((0..=10).map(|k| [k, 10]));
    distortion.extend((0..=10).map(|k| {
        let r = f64::from(k) / 10.0;
        [(percent * r * r * 1000.0).round() as i32, 1000]
    }));
    ym_raw::raf::RafLensTables {
        distortion: Some(distortion),
        ..Default::default()
    }
}

/// A converted file whose record has no camera block at all.
fn without_block(b: &mut DngBuilder) {
    let [x, y, w, h] = FRAME;
    let pair = |a: u32, b: u32| {
        [a, b]
            .into_iter()
            .flat_map(|v| u16::try_from(v).expect("small").to_be_bytes())
            .collect::<Vec<u8>>()
    };
    b.private_data = Some(private_data(&encode_tags(vec![
        (0x0100, pair(H, W)),
        (0x0110, pair(y, x)),
        (0x0111, pair(h, w)),
    ])));
}

/// The warp a converter writes, plane by plane, and a vignetting opcode.
fn warped(block: Option<&[u8]>, planes: Vec<[f64; 6]>, center: f64) -> DngBuilder {
    let mut b = converted("FUJIFILM", block, false);
    if block.is_none() {
        without_block(&mut b);
    }
    b.opcodes(
        3,
        vec![
            Opcode::WarpRectilinear {
                planes,
                center: [center, 0.5],
            },
            Opcode::FixVignetteRadial {
                k: [0.3, 0.1, 0.0, 0.0, 0.0],
                center: [0.5; 2],
            },
        ],
    )
}

const BARREL: [[f64; 6]; 3] = [
    [0.9395, 0.0602, 0.0, 0.0, 0.0, 0.0],
    [0.94, 0.06, 0.0, 0.0, 0.0, 0.0],
    [0.9406, 0.0598, 0.0, 0.0, 0.0, 0.0],
];

#[test]
fn a_dng_without_tables_in_the_block_is_framed_as_a_raf_from_its_warp() {
    // No block, a length that holds no tables, and the lengths of the bodies that have none.
    let blocks = [
        None,
        Some(vec![0; 4096]),
        Some(vec![0; 22_192]),
        Some(vec![0; 24_176]),
        Some(vec![0; 77]),
    ];
    for block in blocks {
        let b = warped(block.as_deref(), BARREL.to_vec(), 0.5);
        let info = meta(&b).dng.expect("a DNG");
        let read = info.raf_lens.as_ref().expect("tables");
        assert!(read.zoom.is_none() && read.vignetting.is_none());
        let distortion = read.distortion.as_ref().expect("distortion");
        let [red, blue] = read.chromatic_aberration.as_ref().expect("CA");
        // The warp takes a corrected radius r to r f(r) of the whole image's half-diagonal; the tables
        // state green's factor over its centre's, and the other planes against green.
        let scale =
            f64::from(FRAME[2]).hypot(f64::from(FRAME[3])) / f64::from(W).hypot(f64::from(H));
        let at = |plane: [f64; 6], r: f64| r * (plane[0] + plane[1] * r * r);
        for corrected in [0.5, 0.8, 1.0] {
            let corrected = corrected * scale;
            let raw = at(BARREL[1], corrected) / scale;
            let f = at(BARREL[1], corrected) / corrected / 0.94;
            assert!((distortion.eval(raw) - f).abs() < 5e-4);
            let ratio = at(BARREL[0], corrected) / at(BARREL[1], corrected);
            assert!((red.eval(raw) - ratio).abs() < 3e-5);
            let ratio = at(BARREL[2], corrected) / at(BARREL[1], corrected);
            assert!((blue.eval(raw) - ratio).abs() < 3e-5);
        }
        // The warp is replaced, the vignetting opcode stays.
        assert_eq!(info.opcodes.list(3).len(), 1);
        assert_eq!(
            lens_line(&meta(&b)),
            "Lens corrections: from the file (vignetting, distortion, chromatic aberration)"
        );
    }
    // One plane states no CA.
    let one = warped(None, vec![BARREL[1]], 0.5);
    let read = meta(&one).dng.expect("a DNG").raf_lens.expect("tables");
    assert!(read.distortion.is_some() && read.chromatic_aberration.is_none());
}

#[test]
fn a_warp_that_tables_cannot_state_stays_the_files() {
    let tangential = [0.94, 0.06, 0.0, 0.0, 0.01, 0.0];
    // It folds over inside the radius the table would read it at.
    let folds = [1.0, 0.0, -0.6, 0.0, 0.0, 0.0];
    for (planes, center) in [
        (vec![tangential; 3], 0.5),
        (BARREL.to_vec(), 0.55),
        (BARREL[..2].to_vec(), 0.5),
        (vec![BARREL[1], folds, BARREL[1]], 0.5),
        (vec![folds, BARREL[1], BARREL[1]], 0.5),
    ] {
        let b = warped(None, planes.clone(), center);
        let info = meta(&b).dng.expect("a DNG");
        assert_eq!(info.raf_lens, None, "{planes:?} {center}");
        // What another maker's file reads: nothing was taken out.
        let mut other = b.clone();
        other.make = "Leica".to_owned();
        assert_eq!(
            info.opcodes,
            meta(&other).dng.expect("a DNG").opcodes,
            "{planes:?}"
        );
    }
    // Without a warp there is nothing to restate.
    let mut none = converted("FUJIFILM", None, false);
    without_block(&mut none);
    assert_eq!(meta(&none).dng.expect("a DNG").raf_lens, None);
}

#[test]
fn a_converters_white_is_read_as_the_rafs() {
    let white = |make: &str, record: bool, stated: f64| {
        let mut b = converted(make, None, false);
        if record {
            without_block(&mut b);
        }
        let levels = meta(&b.white_level(vec![stated]))
            .dng
            .expect("a DNG")
            .levels;
        levels.white[0]
    };
    for (stated, read) in [
        (4000.0, 4095.0),
        (4094.0, 4095.0),
        (4095.0, 4095.0),
        (15_871.0, 16_383.0),
        (16_383.0, 16_383.0),
    ] {
        assert_eq!(white("FUJIFILM", true, stated), read, "{stated}");
    }
    // Without the RAF's record, or for another maker, the file's white stands.
    assert_eq!(white("FUJIFILM", false, 4000.0), 4000.0);
    assert_eq!(white("Leica", true, 4000.0), 4000.0);
}

#[test]
fn a_converted_file_of_the_cameras_frame_is_not_scaled() {
    // A converter scales the EXR bodies' half-size readout to another shape.
    let scaled = |mut b: DngBuilder| {
        b.default_scale = Some([1.25, 1.3]);
        b
    };
    let size = |b: &DngBuilder| ym_core::auto::meta_image_size(&meta(b));
    let frame = (FRAME[2] as usize, FRAME[3] as usize);
    let raf = probe_bytes(&raf_of(Default::default())).expect("probe");
    assert_eq!(ym_core::auto::meta_image_size(&raf), frame);

    let with_record = converted("FUJIFILM", Some(&[]), false);
    let b = scaled(with_record.clone());
    assert_eq!(meta(&b).dng.expect("a DNG").default_scale, None);
    assert_eq!(size(&b), frame);
    assert_eq!(render(&b), render(&with_record));

    // Another maker's file, one without the RAF's record and one cut to another size keep theirs.
    let mut cut = with_record;
    cut.default_crop = Some(([FRAME[0], FRAME[1]], [FRAME[2] / 2, FRAME[3] / 2]));
    for b in [
        converted("Leica", Some(&[]), false),
        converted("FUJIFILM", None, false),
        cut,
    ] {
        let [w, h] = b.default_crop.expect("a crop").1.map(f64::from);
        let b = scaled(b);
        assert!(meta(&b).dng.expect("a DNG").default_scale.is_some());
        assert_eq!(size(&b), ((w * 1.25) as usize, (h * 1.3).round() as usize));
    }
}
