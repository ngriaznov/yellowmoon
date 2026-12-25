//! A Fujifilm mosaic DNG on the profiles (`docs/39-fuji-raf.md` section 3.1): the route, the exposure
//! offset behind `BaselineExposure`, the white scale of a borrowed profile, the as-shot white, and a DNG
//! against the RAF of the same samples, all on synthetic files.
mod common;

use std::sync::Arc;

use common::*;
use ym_color::consts::{D65_XY, xy_to_xyz};
use ym_color::display::OutputTarget;
use ym_color::exposure::FUJI_ENGINE_GAIN_EV;
use ym_core::dng_route::{
    ColorRoute, camera_gain_ev, color_route_of, route_name, uses_matrix_route,
};
use ym_core::pipeline::{FullImage, FullRequest, FullTarget, NeutralOnly, RenderOptions, Renderer};
use ym_gpu::queue::CancelToken;
use ym_raw::layout::CfaColor;
use ym_raw::metadata::{RawMetadata, probe_bytes};
use ym_raw::raf::codec::CodecMosaic;
use ym_raw::testgen::dng::{DngBuilder, DngCfa, DngColour};
use ym_raw::testgen::raf::RafBuilder;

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
    let header = [9u8; 132];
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
fn a_stand_in_takes_its_white_scale_from_the_d65_matrix() {
    let scale = |b: &DngBuilder| {
        let d = open("DSCF0001.DNG", &b.build());
        let view = d.session.view(d.id).expect("view");
        let stand_in = view.camera.matched.how != ym_profiles::detect::MatchKind::Exact;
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
        // A body with its own curves, and one of the same sensor family.
        assert_eq!(scale(&d("X-T3")), one);
        assert_eq!(scale(&d("X-E4")), one);
        // A stand-in: the profile's D55 white over the body's white for D65.
        let got = scale(&d("X-T5"));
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
        let mut b = dng("FUJIFILM", "X-T5", true, Some(0.15));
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

#[test]
fn a_dng_renders_as_the_raf_of_the_same_samples() {
    for xtrans in [true, false] {
        let (data, white) = samples(xtrans);
        let mut raf = if xtrans {
            RafBuilder::xtrans(W, H, 14, &data)
        } else {
            RafBuilder::bayer(W, H, 14, &data)
        };
        raf.strip = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        raf.model = "X-T3".to_owned();
        raf.black = vec![BLACK as u32; raf.black.len()];
        raf.as_shot = gains(white);
        raf.exposure = (-72, 100);
        // The DNG below states no lens correction, so the RAF has no lens tables either.
        raf.lens = Default::default();
        let raf = raf.build();
        // A converter keeps the camera's frame as the default crop.
        let crop = probe_bytes(&raf)
            .expect("probe")
            .crop
            .expect("a camera crop");
        let mut converted = dng("FUJIFILM", "X-T3", xtrans, Some(0.15));
        converted.default_crop = Some(([crop.x, crop.y], [crop.width, crop.height]));
        let a = open("DSCF0001.ARW", &raf);
        let b = open("DSCF0001.DNG", &converted.build());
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
