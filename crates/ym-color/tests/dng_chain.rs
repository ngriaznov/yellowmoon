//! The fused chain of a photo on the matrix route (`docs/38` sections 5.4 to 5.6): the user's white
//! lands on `2^EV (1, 1, 1)`, Manual at the readout reproduces Auto, the presets and Pick white move the
//! scene light through the file's matrices, Apple Auto's nudge moves the white, and the stages of the
//! Sony route are identities. Synthetic matrices only.

use ym_color::chain::{ChainError, ChainSettings, ColorEstimates, FusedChain};
use ym_color::consts::Vec3;
use ym_color::dng_matrix::{DngColorError, DngColorInput, MatrixRoute};
use ym_color::exposure::ExposureSetting;
use ym_color::spectral::{ClassProbabilities, LightClass};
use ym_color::wb::{LightSource, SceneLight, WhiteBalance};

const CM_D65: [f64; 9] = [0.98, -0.30, -0.12, -0.43, 1.21, 0.24, -0.04, 0.13, 0.51];
const CM_A: [f64; 9] = [1.16, -0.60, 0.04, -0.33, 1.06, 0.31, 0.00, 0.05, 0.61];
const FM_A: [f64; 9] = [0.70, 0.18, 0.09, 0.30, 0.78, -0.08, 0.03, -0.30, 1.10];
const FM_D65: [f64; 9] = [0.66, 0.20, 0.12, 0.28, 0.80, -0.08, 0.02, -0.25, 1.05];

fn input(forward: bool) -> DngColorInput {
    DngColorInput {
        planes: 3,
        color_matrix: [Some(CM_A.to_vec()), Some(CM_D65.to_vec())],
        calibration_illuminant: [Some(17), Some(21)],
        forward_matrix: if forward {
            [Some(FM_A.to_vec()), Some(FM_D65.to_vec())]
        } else {
            [None, None]
        },
        as_shot_neutral: Some(vec![0.46, 1.0, 0.71]),
        ..DngColorInput::default()
    }
}

fn estimates(route: &MatrixRoute) -> ColorEstimates {
    let (n, _) = route.as_shot().unwrap();
    let w = [n[0], n[1], n[2]];
    let sol = route.solve_white(&n).unwrap();
    ColorEstimates {
        scene: SceneLight::from_parts(
            w,
            ClassProbabilities::only(LightClass::Daylight),
            0.5,
            sol.cct_k,
            sol.duv,
        )
        .unwrap(),
        w_scene_initial: w,
        white_scale: [1.0; 3],
        ev_auto: 0.4,
        white_shift_mired: 0.0,
        tint_shift: 0.0,
    }
}

fn chain(
    route: &MatrixRoute,
    est: &ColorEstimates,
    light: LightSource,
    wb: WhiteBalance,
    ev: f64,
    picked: Option<Vec3>,
) -> FusedChain {
    est.chain_matrix_route(route, light, wb, ExposureSetting::Manual { ev }, picked)
        .unwrap()
}

fn close(a: Vec3, b: Vec3, tol: f64) -> bool {
    a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= tol)
}

#[test]
fn the_as_shot_white_lands_on_a_neutral_triple_at_the_exposure() {
    for forward in [false, true] {
        let route = MatrixRoute::new(&input(forward)).unwrap();
        let est = estimates(&route);
        let c = chain(
            &route,
            &est,
            LightSource::Auto,
            WhiteBalance::Auto,
            0.75,
            None,
        );
        // A white surface of brightness s records s * n; the raw stages balance it to s * (1, 1, 1).
        for s in [0.05, 0.2, 0.6] {
            let out = c.apply([s, s, s]).0;
            let want = s * 0.75f64.exp2();
            assert!(close(out, [want; 3], 1e-12), "{forward}: {out:?}");
        }
        // Everything the Sony route does between camera and ARRI is out of the chain.
        let st = c.stages();
        assert_eq!(st.w_a_scene, [1.0; 3]);
        assert_eq!(st.g_user, [1.0; 3]);
        assert_eq!(st.c3_c4, [1.0; 3]);
        assert_eq!(st.sensor_map, ym_color::consts::linalg::IDENTITY);
        assert_eq!(st.awg3_to_awg4, ym_color::consts::linalg::IDENTITY);
        assert!(c.readout().kelvin_k >= 2000.0 && c.readout().kelvin_k <= 11000.0);
    }
}

#[test]
fn manual_at_the_readout_reproduces_auto_up_to_the_rounding() {
    let route = MatrixRoute::new(&input(false)).unwrap();
    let est = estimates(&route);
    let auto = chain(
        &route,
        &est,
        LightSource::Auto,
        WhiteBalance::Auto,
        0.0,
        None,
    );
    let ro = auto.readout();
    let manual = chain(
        &route,
        &est,
        LightSource::Auto,
        WhiteBalance::manual(ro.kelvin_k, ro.tint).unwrap(),
        0.0,
        None,
    );
    // The white balanced for the rounded Kelvin and tint is within the rounding of the as-shot white.
    let a = auto.apply([0.2; 3]).0;
    let m = manual.apply([0.2; 3]).0;
    for k in 0..3 {
        assert!(
            (a[k] - m[k]).abs() < 0.02 * a[k].abs().max(0.2),
            "{a:?} {m:?}"
        );
    }
}

#[test]
fn a_manual_white_moves_the_picture_the_way_a_white_balance_does() {
    let route = MatrixRoute::new(&input(false)).unwrap();
    let est = estimates(&route);
    let cool = chain(
        &route,
        &est,
        LightSource::Auto,
        WhiteBalance::manual(3200.0, 0.0).unwrap(),
        0.0,
        None,
    );
    let warm = chain(
        &route,
        &est,
        LightSource::Auto,
        WhiteBalance::manual(9000.0, 0.0).unwrap(),
        0.0,
        None,
    );
    // Balanced for tungsten, a daylight white comes out blue; balanced for shade it comes out warm.
    let blue = cool.apply([0.3; 3]).0;
    let orange = warm.apply([0.3; 3]).0;
    assert!(blue[2] > blue[0], "{blue:?}");
    assert!(orange[0] > orange[2], "{orange:?}");
    // A positive tint (magenta) takes green out; a negative tint puts it in.
    let plus = chain(
        &route,
        &est,
        LightSource::Auto,
        WhiteBalance::manual(5500.0, 30.0).unwrap(),
        0.0,
        None,
    );
    let minus = chain(
        &route,
        &est,
        LightSource::Auto,
        WhiteBalance::manual(5500.0, -30.0).unwrap(),
        0.0,
        None,
    );
    let p = plus.apply([0.3; 3]).0;
    let m = minus.apply([0.3; 3]).0;
    let green_of = |v: Vec3| v[1] / ((v[0] + v[2]) / 2.0);
    assert!(green_of(p) < green_of(m), "{p:?} {m:?}");
}

#[test]
fn the_presets_put_the_scene_light_at_their_temperature_through_the_file_matrices() {
    let route = MatrixRoute::new(&input(false)).unwrap();
    let est = estimates(&route);
    for (light, k) in [
        (LightSource::Day, 5500.0),
        (LightSource::Shade, 7500.0),
        (LightSource::Tungsten, 3200.0),
    ] {
        let c = chain(&route, &est, light, WhiteBalance::Auto, 0.0, None);
        assert_eq!(c.scene().cct_k, k);
        assert_eq!(c.scene().duv, 0.0);
        assert_eq!(c.scene().confidence, 1.0);
        // The white of that light is the neutral of the preset: the balanced raw of the preset's own
        // light renders neutral.
        let n = route.neutral_at_cct(k).unwrap();
        let balanced = [
            n[0] / est.w_scene_initial[0],
            1.0 / est.w_scene_initial[1],
            n[2] / est.w_scene_initial[2],
        ];
        let out = c
            .apply([0.2 * balanced[0], 0.2 * balanced[1], 0.2 * balanced[2]])
            .0;
        assert!(close(out, [0.2; 3], 1e-12), "{k}: {out:?}");
        assert!(
            (c.readout().kelvin_k - k).abs() <= 150.0,
            "{k}: {:?}",
            c.readout()
        );
    }
    // LED and Fluorescent keep the as-shot white.
    let auto = chain(
        &route,
        &est,
        LightSource::Auto,
        WhiteBalance::Auto,
        0.0,
        None,
    );
    for light in [LightSource::Led, LightSource::Fluorescent] {
        let c = chain(&route, &est, light, WhiteBalance::Auto, 0.0, None);
        assert_eq!(c.matrix(), auto.matrix());
    }
}

#[test]
fn pick_white_renders_the_picked_sample_neutral_and_refuses_what_the_sony_route_refuses() {
    let route = MatrixRoute::new(&input(true)).unwrap();
    let est = estimates(&route);
    // A greenish grey sample, balanced with g0.
    let sample = [0.18, 0.2, 0.19];
    let c = chain(
        &route,
        &est,
        LightSource::Auto,
        WhiteBalance::Auto,
        0.0,
        Some(sample),
    );
    let out = c.apply(sample).0;
    let mean = (out[0] + out[1] + out[2]) / 3.0;
    assert!(close(out, [mean; 3], 1e-12), "{out:?}");
    assert_eq!(c.scene().confidence, 1.0);
    // Too bright and too dark are the Sony route's refusals.
    let bright = est
        .chain_matrix_route(
            &route,
            LightSource::Auto,
            WhiteBalance::Auto,
            ExposureSetting::Auto,
            Some([5.0, 5.0, 5.0]),
        )
        .unwrap_err();
    assert!(matches!(bright, ChainError::Pick(_)), "{bright:?}");
}

#[test]
fn apple_autos_nudge_moves_the_white_along_the_locus_and_across_it() {
    let route = MatrixRoute::new(&input(false)).unwrap();
    let est = estimates(&route);
    let base = chain(
        &route,
        &est,
        LightSource::Auto,
        WhiteBalance::Auto,
        0.0,
        None,
    );
    let nudge = |mired: f64, tint: f64| {
        let mut e = est;
        e.white_shift_mired = mired;
        e.tint_shift = tint;
        e.metering_chain_matrix_route(&route).unwrap()
    };
    // A negative shift is a higher Kelvin: the camera is balanced for a bluer light.
    let warmer = nudge(-15.0, 0.0);
    let cooler = nudge(15.0, 0.0);
    assert!(
        warmer.readout().kelvin_k > base.readout().kelvin_k,
        "{:?}",
        warmer.readout()
    );
    assert!(
        cooler.readout().kelvin_k < base.readout().kelvin_k,
        "{:?}",
        cooler.readout()
    );
    // A tint nudge moves the readout's tint by its amount and keeps the Kelvin.
    let magenta = nudge(0.0, 6.0);
    assert!(
        (magenta.readout().tint - base.readout().tint - 6.0).abs() < 1.0,
        "{:?}",
        magenta.readout()
    );
    // No nudge is the Auto chain, bit for bit.
    assert_eq!(
        nudge(0.0, 0.0).matrix(),
        est.metering_chain_matrix_route(&route).unwrap().matrix()
    );
}

#[test]
fn the_clip_level_is_the_first_channel_to_clip_of_a_neutral_surface() {
    let route = MatrixRoute::new(&input(false)).unwrap();
    let est = estimates(&route);
    let c = chain(
        &route,
        &est,
        LightSource::Auto,
        WhiteBalance::Auto,
        0.0,
        None,
    );
    let w = est.scene.w_scene;
    let want = w.iter().map(|v| 1.0 / v).fold(f64::INFINITY, f64::min);
    assert!((c.clip().balanced - want).abs() < 1e-15);
}

#[test]
fn files_that_are_not_three_planes_are_refused_by_the_chain() {
    let mono = MatrixRoute::new(&DngColorInput {
        planes: 1,
        ..DngColorInput::default()
    })
    .unwrap();
    let est = ColorEstimates {
        scene: SceneLight::from_parts(
            [1.0; 3],
            ClassProbabilities::only(LightClass::Daylight),
            0.0,
            6500.0,
            0.0,
        )
        .unwrap(),
        w_scene_initial: [1.0; 3],
        white_scale: [1.0; 3],
        ev_auto: 0.0,
        white_shift_mired: 0.0,
        tint_shift: 0.0,
    };
    let err = est.metering_chain_matrix_route(&mono).unwrap_err();
    assert_eq!(err, ChainError::Matrix(DngColorError::Planes(1)));
}

#[test]
fn a_bad_exposure_or_white_balance_is_refused_as_on_the_sony_route() {
    let route = MatrixRoute::new(&input(false)).unwrap();
    let est = estimates(&route);
    let settings = |ev: f64, wb: WhiteBalance| ChainSettings {
        exposure_ev: ev,
        white_balance: wb,
        ..ChainSettings::default()
    };
    assert!(matches!(
        FusedChain::build_matrix_route(
            &route,
            &est.scene,
            est.w_scene_initial,
            &settings(f64::NAN, WhiteBalance::Auto)
        ),
        Err(ChainError::InvalidExposure(_))
    ));
    assert!(matches!(
        FusedChain::build_matrix_route(
            &route,
            &est.scene,
            est.w_scene_initial,
            &settings(
                0.0,
                WhiteBalance::Manual {
                    kelvin: 1000.0,
                    tint: 0.0
                }
            )
        ),
        Err(ChainError::Wb(_))
    ));
}
