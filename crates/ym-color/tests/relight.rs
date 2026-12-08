//! RL-06 (`docs/36-relight.md` sections 4.1 to 4.4 and 9: "Key and law", "Light types", "No roll-off"): the light maps of the four types,
//! the key `kappa = m L` and the node's step as the corrector's own blend with `kappa` for `m`.

use std::collections::BTreeMap;

use ym_color::consts::Vec3;
use ym_color::consts::linalg::Mat3;
use ym_color::curve::CurveSet;
use ym_color::display::{
    ChainParams, ColorChain, CorrectorStep, MainNode, NodeParams, NodeSet, Trim, key_blend,
};
use ym_color::gamut::LinearAwg4;
use ym_color::grade::{GradeParams, grade_luma};
use ym_color::logc::LogC4;
use ym_color::plan::{MAIN_NODE, PictureSource, PlanGraph, PlanNode, Stop, compile};
use ym_color::relight::{
    Directional, Fill, Light, LightMap, Point, Spot, cone_cosines, fill_law, key, light_direction,
    light_map, light_place, node_pixel, reach_length, window, wrapped_lambert,
};
use ym_color::relight_scene::{AnalyticScene, FakeSurface};
use ym_color::relight_surface::SurfacePlanes;
use ym_color::tone::ToneParams;

// ---- a corrector chain, as tests/masks.rs builds one ----------------------------------------------------

fn matrix() -> Mat3 {
    let gain = 0.25_f64.exp2();
    [
        [0.92, 0.10, -0.02],
        [0.04, 0.97, -0.01],
        [-0.03, 0.08, 0.95],
    ]
    .map(|row| row.map(|v| v * gain))
}

fn base() -> ChainParams {
    let tone = ToneParams::new(0.5, 0.5, 0.18 * 3.58_f64.exp2(), 0.002).unwrap();
    ChainParams::new(matrix(), tone)
}

/// The chain with one corrector, node 2, after Main.
fn chain_with(params: NodeParams) -> ColorChain {
    let nodes = vec![
        PlanNode {
            id: MAIN_NODE,
            pos: [0.0, 0.0],
            picture: Some(PictureSource::Input),
            key: None,
        },
        PlanNode {
            id: 2,
            pos: [1.0, 0.0],
            picture: Some(PictureSource::Node(MAIN_NODE)),
            key: None,
        },
    ];
    let plan = compile(
        &PlanGraph {
            nodes,
            output: PictureSource::Node(2),
        },
        Stop::Output,
    )
    .unwrap();
    let mut p = base();
    p.nodes = NodeSet {
        plan,
        main: MainNode::default(),
        others: BTreeMap::from([(2, params)]),
    };
    ColorChain::new(&p).unwrap()
}

fn pixels() -> Vec<Vec3> {
    vec![
        [0.18, 0.18, 0.18],
        [0.5, 0.3, 0.2],
        [0.02, 0.03, 0.08],
        [0.9, 0.8, 0.1],
        [0.3, 0.05, 0.4],
        [0.05, 0.4, 0.1],
        [2.0, 1.5, 1.0],
        [0.002, 0.003, 0.004],
    ]
}

/// Main's output for a camera pixel when Main is at its defaults: C7 (linear AWG4) and C8 (LogC4).
fn c8_of(px: Vec3) -> (Vec3, LogC4) {
    let p = base();
    let c6 = ym_color::consts::linalg::mul_vec(&p.matrix, px);
    let c7 = p.tone.apply_rgb(c6);
    (c7, LinearAwg4(c7).to_logc4())
}

fn ev(ev: f64) -> NodeParams {
    NodeParams {
        trim: Trim {
            exposure_ev: ev,
            ..Trim::default()
        },
        ..NodeParams::default()
    }
}

/// A node that changes the picture in every way a corrector can: the trims, contrast and saturation.
fn busy() -> NodeParams {
    NodeParams {
        trim: Trim {
            exposure_ev: 0.8,
            temperature: 35.0,
            tint: -12.0,
        },
        grade: GradeParams {
            contrast: 40.0,
            saturation: -35.0,
            ..GradeParams::default()
        },
        ..NodeParams::default()
    }
}

/// `in + k (out - in)` written out.
fn mix(v_in: LogC4, out: LogC4, k: f64) -> LogC4 {
    LogC4([0, 1, 2].map(|c| v_in.0[c] + k * (out.0[c] - v_in.0[c])))
}

fn lin_of(v: LogC4) -> Vec3 {
    v.to_linear().0
}

// ---- the surfaces ------------------------------------------------------------------------------------------

fn planes(scene: AnalyticScene, w: usize, h: usize) -> SurfacePlanes {
    let out = FakeSurface::new(scene, w.max(h), 3.7).output(w, h);
    SurfacePlanes::from_model(&out, None, 1).unwrap()
}

fn directional(az: f64, el: f64, softness: f64) -> Light {
    Light::Directional(Directional {
        azimuth_deg: az,
        elevation_deg: el,
        softness,
    })
}

// ---- the key and the law -------------------------------------------------------------------------------------

#[test]
fn exposure_zero_with_the_grade_at_its_identity_is_the_inputs_bits() {
    let step = CorrectorStep::new(&NodeParams::default());
    assert!(step.is_identity());
    for px in pixels() {
        let (c7, c8) = c8_of(px);
        for (m, l) in [(1.0, 1.0), (0.5, 0.7), (1.0, 0.0), (0.0, 1.0)] {
            assert_eq!(node_pixel(&step, c8, Some(c7), m, l), c8);
        }
    }
    // A bypassed node is the same, whatever it would do.
    let bypassed = CorrectorStep::new(&NodeParams {
        bypass: true,
        ..busy()
    });
    assert!(bypassed.is_identity());
    let (c7, c8) = c8_of(pixels()[1]);
    assert_eq!(node_pixel(&bypassed, c8, Some(c7), 1.0, 1.0), c8);
}

#[test]
fn a_key_of_zero_is_the_inputs_bits_and_a_key_of_one_is_the_grade() {
    let step = CorrectorStep::new(&busy());
    for px in pixels() {
        let (c7, c8) = c8_of(px);
        // m = 0, or L = 0 (the sky, a surface facing away from a hard light).
        assert_eq!(node_pixel(&step, c8, Some(c7), 0.0, 1.0), c8);
        assert_eq!(node_pixel(&step, c8, Some(c7), 1.0, 0.0), c8);
        assert_eq!(node_pixel(&step, c8, Some(c7), 0.0, 0.0), c8);
        assert_eq!(
            node_pixel(&step, c8, Some(c7), 1.0, 1.0),
            step.graded(c8, Some(c7))
        );
    }
    assert_eq!(key(1.0, 0.37), 0.37);
    assert_eq!(key(0.37, 1.0), 0.37);
    assert_eq!(key(0.0, 0.9), 0.0);
    assert_eq!(key(f64::NAN, 0.9), 0.0);
    assert_eq!(key(1.0, 1.2), 1.0);
}

#[test]
fn a_node_whose_light_map_is_one_equals_a_corrector_bit_for_bit() {
    // A flat normal under a Directional light at 90 degrees elevation and Softness 0: L = 1 at every pixel, read from the planes.
    let p = planes(AnalyticScene::Plane, 48, 32);
    let l = light_map(&directional(315.0, 90.0, 0.0), &p.view());
    assert!(l.iter().all(|&v| v == 1.0), "L is exactly 1 everywhere");
    for params in [ev(1.0), ev(-1.0), busy(), NodeParams::default()] {
        let corrector = chain_with(params.clone());
        let step = CorrectorStep::new(&params);
        for px in pixels() {
            let want = corrector.apply_logc4_pixel(px);
            let (_, c8) = c8_of(px);
            // The corrector reads Main's picture, a LogC4 register: its linear values are decoded from it.
            let got = node_pixel(&step, c8, None, 1.0, l[0]);
            assert_eq!(got, want, "{px:?}");
        }
    }
}

#[test]
fn plus_one_ev_through_a_key_of_one_is_exactly_two_in_linear_light() {
    let up = CorrectorStep::new(&ev(1.0));
    let down = CorrectorStep::new(&ev(-1.0));
    let mut worst = 0.0_f64;
    for lin in [
        1e-4, 0.0005, 0.002, 0.01, 0.05, 0.18, 0.5, 1.0, 2.0, 4.0, 16.0,
    ] {
        let v = LinearAwg4([lin, lin * 0.5, lin * 2.0]).to_logc4();
        let two = lin_of(node_pixel(&up, v, None, 1.0, 1.0));
        let half = lin_of(node_pixel(&down, v, None, 1.0, 1.0));
        for (c, scale) in [1.0, 0.5, 2.0].into_iter().enumerate() {
            let x = lin * scale;
            for (got, want) in [(two[c], 2.0 * x), (half[c], 0.5 * x)] {
                let err = (got - want).abs() / want.abs().max(1e-3);
                worst = worst.max(err);
                assert!(err < 1e-12, "{x}: got {got}, want {want}");
            }
        }
        // +1 EV and -1 EV at a key of 1 are exact opposites in linear light.
        let back = lin_of(node_pixel(
            &down,
            LinearAwg4(two).to_logc4(),
            None,
            1.0,
            1.0,
        ));
        for c in 0..3 {
            let x = lin * [1.0, 0.5, 2.0][c];
            assert!((back[c] - x).abs() / x.max(1e-3) < 1e-12);
        }
    }
    eprintln!("+1 EV through a key of 1: worst relative error against 2.0 x {worst:.2e}");
}

#[test]
fn a_key_between_zero_and_one_is_the_correctors_blend() {
    let step = CorrectorStep::new(&ev(1.0));
    for px in pixels() {
        let (c7, c8) = c8_of(px);
        let graded = step.graded(c8, Some(c7));
        for k in [0.1, 0.25, 0.5, 0.75, 0.9] {
            assert_eq!(node_pixel(&step, c8, Some(c7), 1.0, k), mix(c8, graded, k));
            assert_eq!(node_pixel(&step, c8, Some(c7), k, 1.0), mix(c8, graded, k));
            // m L is the key: the product is taken once.
            assert_eq!(
                node_pixel(&step, c8, Some(c7), 0.5, k),
                mix(c8, graded, 0.5 * k)
            );
        }
    }
    assert_eq!(
        key_blend(LogC4([0.1; 3]), LogC4([0.9; 3]), 1.0),
        LogC4([0.9; 3])
    );
    assert_eq!(
        key_blend(LogC4([0.1; 3]), LogC4([0.9; 3]), 0.0),
        LogC4([0.1; 3])
    );
}

#[test]
fn half_a_key_is_half_a_stop_in_the_log_range() {
    let step = CorrectorStep::new(&ev(1.0));
    for lin in [0.05, 0.18, 0.5, 1.0, 4.0] {
        let v = LinearAwg4([lin; 3]).to_logc4();
        let out = lin_of(node_pixel(&step, v, None, 0.5, 1.0))[0];
        let stops = (out / lin).log2();
        assert!((stops - 0.5).abs() < 0.03, "linear {lin}: {stops} stops");
    }
}

/// RL-06's measurement (`docs/36` section 4.1): in deep shadows the blend is a mix in code space and is a little less than a true gain.
/// Prints the table `docs/STATUS.md` quotes: the difference, in stops, between the corrector's LogC4 blend through a key `kappa` and the
/// true gain `2^(kappa ev)` in linear light.
#[test]
fn the_blend_against_a_true_gain_in_deep_shadows() {
    let up = CorrectorStep::new(&ev(1.0));
    let down = CorrectorStep::new(&ev(-1.0));
    let lins = [
        1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.02, 0.05, 0.18, 0.5, 1.0, 4.0,
    ];
    eprintln!("blend minus true gain, in stops (+1 EV | -1 EV), by linear AWG4 value and key");
    eprint!("{:>8}", "linear");
    let keys = [0.1, 0.25, 0.5, 0.75, 0.9];
    for k in keys {
        eprint!(" | k={k:<4}      ");
    }
    eprintln!();
    let mut worst_above = 0.0_f64;
    let mut worst_below = 0.0_f64;
    for lin in lins {
        let v = LinearAwg4([lin; 3]).to_logc4();
        eprint!("{lin:>8.0e}");
        for k in keys {
            let a = lin_of(node_pixel(&up, v, None, 1.0, k))[0];
            let b = lin_of(node_pixel(&down, v, None, 1.0, k))[0];
            let da = (a / (lin * k.exp2())).log2();
            let db = (b / (lin * (-k).exp2())).log2();
            eprint!(" | {da:+.3} {db:+.3}");
            if lin >= 0.05 {
                worst_above = worst_above.max(da.abs()).max(db.abs());
            } else {
                worst_below = worst_below.max(da.abs()).max(db.abs());
            }
        }
        eprintln!();
    }
    eprintln!(
        "worst |difference|: linear >= 0.05: {worst_above:.3} stops; below 0.05: {worst_below:.3} stops"
    );
    // Above the toe the blend is within 0.12 stop of a true gain (the sketch's own bound); the deep shadows are a few tenths of a
    // stop at most, and the full key (0 and 1) is exact.
    assert!(worst_above < 0.12, "{worst_above}");
    assert!(worst_below < 1.0, "{worst_below}");
}

#[test]
fn temperature_and_tint_through_a_key_of_one_are_the_correctors_trim() {
    let params = NodeParams {
        trim: Trim {
            exposure_ev: 0.0,
            temperature: 40.0,
            tint: -20.0,
        },
        ..NodeParams::default()
    };
    let corrector = chain_with(params.clone());
    let step = CorrectorStep::new(&params);
    for px in pixels() {
        let (_, c8) = c8_of(px);
        assert_eq!(
            node_pixel(&step, c8, None, 1.0, 1.0),
            corrector.apply_logc4_pixel(px)
        );
    }
}

#[test]
fn the_grades_other_controls_through_a_key_are_a_correctors_with_the_mask_kappa() {
    // The independent composition (the stage modules, as tests/masks.rs writes it) blended by kappa.
    use ym_color::grade::Grade;
    let params = busy();
    let step = CorrectorStep::new(&params);
    let made = |v: LogC4| {
        let mut lin = v.to_linear().0;
        let mut v = v;
        if let Some(g) = params.trim.gain() {
            lin = [lin[0] * g[0], lin[1] * g[1], lin[2] * g[2]];
            v = LinearAwg4(lin).to_logc4();
        }
        params.curves.bake().apply(
            ym_color::warp::Warp::new(&params.warp)
                .apply(Grade::new(&params.grade).apply(v, grade_luma(LinearAwg4(lin)))),
        )
    };
    let _ = CurveSet::default();
    for px in pixels() {
        let (c7, c8) = c8_of(px);
        for k in [0.2, 0.5, 0.83] {
            let got = node_pixel(&step, c8, Some(c7), 1.0, k);
            let want = mix(c8, made(c8), k);
            for c in 0..3 {
                assert!((got.0[c] - want.0[c]).abs() < 1e-12, "{px:?} k {k}");
            }
        }
    }
}

#[test]
fn a_clipped_highlight_is_moved_by_exposure_exactly_as_a_corrector_moves_it() {
    // No roll-off in the key (section 4.3): the same step, no term that depends on the picture.
    let corrector = chain_with(ev(1.0));
    let step = CorrectorStep::new(&ev(1.0));
    for px in [[3.0, 3.0, 3.0], [20.0, 12.0, 8.0], [1.0, 1.0, 1.0]] {
        let (_, c8) = c8_of(px);
        assert_eq!(
            node_pixel(&step, c8, None, 1.0, 1.0),
            corrector.apply_logc4_pixel(px)
        );
    }
}

#[test]
fn no_nan_on_black_huge_negative_and_subnormal_codes() {
    let steps = [
        CorrectorStep::new(&ev(1.0)),
        CorrectorStep::new(&busy()),
        CorrectorStep::new(&NodeParams {
            trim: Trim {
                exposure_ev: -4.0,
                temperature: 100.0,
                tint: 100.0,
            },
            ..NodeParams::default()
        }),
    ];
    let odd: [Vec3; 8] = [
        [0.0, 0.0, 0.0],
        [1e30, 1e30, 1e30],
        [-5.0, -1e-3, 0.0],
        [5e-324, 1e-310, 1e-300],
        [-1e30, 1e30, 0.0],
        [1e-12, -1e-12, 1e-12],
        [65504.0, 65504.0, 65504.0],
        [0.18, -0.18, 0.18],
    ];
    for step in &steps {
        // LogC4 codes outside the usual 0 to 1, as the sanitised picture can hold.
        for code in [-2.0, -1e-3, 0.0, 1e-12, 1.0, 1.5, 5.0] {
            let out = node_pixel(step, LogC4([code, 1.0 - code, 0.5 * code]), None, 0.6, 0.9);
            assert!(out.0.iter().all(|c| c.is_finite()), "code {code}: {out:?}");
        }
        for lin in odd {
            for (m, l) in [(1.0, 1.0), (0.7, 0.3), (1.0, 5e-324), (0.5, 1.0)] {
                let out = node_pixel(step, LinearAwg4(lin).to_logc4(), None, m, l);
                assert!(
                    out.0.iter().all(|c| c.is_finite()),
                    "{lin:?} {m} {l}: {out:?}"
                );
            }
        }
    }
}

#[test]
fn the_key_does_not_depend_on_the_trim_the_grade_or_the_input() {
    // `light_map` takes planes and a light and nothing else: two nodes of different trims and grades over two different inputs get
    // the same key bits.
    let p = planes(AnalyticScene::Hemisphere, 64, 48);
    let light = directional(300.0, 35.0, 20.0);
    let a = light_map(&light, &p.view());
    let b = light_map(&light, &p.view());
    assert_eq!(a, b);
    let m = 0.8;
    let ka: Vec<f64> = a.iter().map(|&l| key(m, l)).collect();
    let kb: Vec<f64> = b.iter().map(|&l| key(m, l)).collect();
    assert_eq!(ka, kb);
    // And the key is the same for every thread count.
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| light_map(&light, &p.view()));
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| light_map(&light, &p.view()));
    assert_eq!(one, a);
    assert_eq!(four, a);
}

#[test]
fn a_flat_normal_gives_the_same_key_everywhere_and_mirror_images_mirror() {
    let p = planes(AnalyticScene::Plane, 40, 30);
    let l = light_map(&directional(300.0, 35.0, 20.0), &p.view());
    assert!(l.iter().all(|&v| v == l[0]));
    // Mirror symmetry: a mirrored hemisphere under the mirrored azimuth gives the mirrored light map.
    let (w, h) = (64, 40);
    let p = planes(AnalyticScene::Hemisphere, w, h);
    let a = light_map(&directional(300.0, 35.0, 20.0), &p.view());
    let b = light_map(&directional(60.0, 35.0, 20.0), &p.view());
    for y in 0..h {
        for x in 0..w {
            // The hemisphere is centred, so it is its own mirror image up to the half-pixel grid (exactly symmetric here).
            let (la, lb) = (a[y * w + x], b[y * w + (w - 1 - x)]);
            assert!((la - lb).abs() < 1e-4, "({x}, {y}): {la} against {lb}");
        }
    }
    // A ramp of L is continuous: on a smooth surface under a Point light and a Spot, neighbouring pixels differ by little (the
    // hemisphere's foot is a true corner of the normals and is left out).
    let (w, h) = (96, 64);
    let p = planes(AnalyticScene::Ramp, w, h);
    for light in [
        Light::Point(Point {
            position: [0.5, 0.5],
            height: 5.0,
            reach: 40.0,
            softness: 20.0,
        }),
        Light::Spot(Spot {
            position: [0.3, 0.3],
            target: [0.6, 0.6],
            height: 25.0,
            reach: 60.0,
            beam_deg: 50.0,
            beam_edge: 40.0,
            softness: 20.0,
        }),
    ] {
        let l = light_map(&light, &p.view());
        let mut worst = 0.0_f64;
        for y in 0..h {
            for x in 1..w {
                worst = worst.max((l[y * w + x] - l[y * w + x - 1]).abs());
            }
        }
        // The beam's edge crosses a few pixels on a grid this small; a step would be 1.
        assert!(worst < 0.3, "{light:?}: {worst}");
        assert!(l.iter().any(|&v| v > 0.2));
    }
}

// ---- the light types ----------------------------------------------------------------------------------------------

fn unit(v: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

#[test]
fn directional_against_hand_computed_values_at_five_normals() {
    // Azimuth 315 and elevation 45: Lv = (-0.5, -0.5, sqrt(0.5)). Softness 20: D = (N.Lv + 0.2) / 1.2.
    let lv = light_direction(315.0, 45.0);
    assert!((lv[0] + 0.5).abs() < 1e-15 && (lv[1] + 0.5).abs() < 1e-15);
    assert!((lv[2] - 0.5_f64.sqrt()).abs() < 1e-15);
    let s = 0.5_f64.sqrt();
    let cases: [([f64; 3], f64); 5] = [
        ([0.0, 0.0, 1.0], (s + 0.2) / 1.2),
        ([-0.5, -0.5, s], 1.0),
        ([0.5, 0.5, s], 0.2 / 1.2),
        ([1.0, 0.0, 0.0], 0.0),
        ([0.0, -1.0, 0.0], 0.7 / 1.2),
    ];
    let map = LightMap::from_handles(&directional(315.0, 45.0, 20.0), [0.0; 3], [0.0; 3]);
    for (n, want) in cases {
        let got = map.at(n, [0.0; 3], 0.0, None);
        assert!((got - want).abs() < 1e-12, "{n:?}: {got} against {want}");
    }
    // Softness 0 is the plain Lambert term; 100 a half-Lambert.
    assert!((wrapped_lambert([0.0, 0.0, 1.0], lv, 0.0) - s).abs() < 1e-15);
    assert!((wrapped_lambert([0.0, 1.0, 0.0], lv, 1.0) - 0.25).abs() < 1e-15);
}

#[test]
fn the_sky_is_not_lit_and_half_sky_is_half_lit() {
    let map = LightMap::from_handles(&directional(315.0, 45.0, 20.0), [0.0; 3], [0.0; 3]);
    let n = [-0.5, -0.5, 0.5_f64.sqrt()];
    assert_eq!(map.at(n, [0.0; 3], 1.0, None), 0.0);
    assert_eq!(map.at(n, [0.0; 3], 0.5, None), 0.5);
}

fn point_at(r: f64, height: f64, reach: f64) -> f64 {
    // The handle's surface is at (0, 0, -1.4) (the median distance on the optical axis); the light is on the camera's ray, so on the axis.
    let p_h = [0.0, 0.0, -1.4];
    let light = Light::Point(Point {
        position: [0.5, 0.5],
        height,
        reach,
        softness: 0.0,
    });
    let map = LightMap::from_handles(&light, p_h, [0.0; 3]);
    let pl = light_place(p_h, height);
    // A surface point r in front of... behind the light along its own normal: the light is straight above it, D = 1.
    let p = [pl[0], pl[1], pl[2] - r];
    map.at([0.0, 0.0, 1.0], p, 0.0, None)
}

#[test]
fn points_window_is_one_at_zero_a_little_over_a_half_at_half_the_reach_and_zero_at_the_reach() {
    for reach in [10.0, 40.0, 100.0] {
        let big_r = reach_length(reach);
        let f = |r: f64| point_at(r, 20.0, reach);
        // r = 0 is held to a hair's breadth, so the value is the window at 1e-9.
        assert!((f(1e-9) - 1.0).abs() < 1e-12);
        assert!(
            (f(big_r / 2.0) - 0.5625).abs() < 1e-12,
            "R/2: {}",
            f(big_r / 2.0)
        );
        assert!(f(big_r) < 1e-12, "the window closes at R: {}", f(big_r));
        assert_eq!(f(big_r * 1.5), 0.0);
        assert!((window(big_r / 2.0, big_r) - 0.5625).abs() < 1e-15);
    }
    assert_eq!(reach_length(0.0), 0.02);
    assert_eq!(reach_length(100.0), 2.0);
    assert!((reach_length(15.0) - 0.3).abs() < 1e-15);
}

#[test]
fn points_light_stands_on_the_cameras_ray_by_height() {
    let p_h = [0.1, -0.05, -1.4];
    let len = (0.1_f64.powi(2) + 0.05_f64.powi(2) + 1.4_f64.powi(2)).sqrt();
    assert_eq!(light_place(p_h, 0.0), p_h, "Height 0 sits on the surface");
    let pl = light_place(p_h, 100.0);
    let d = [pl[0] - p_h[0], pl[1] - p_h[1], pl[2] - p_h[2]];
    assert!(
        ((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() - 1.0).abs() < 1e-15,
        "a long edge"
    );
    // Toward the camera: along -P_h / |P_h|.
    assert!((d[0] + p_h[0] / len).abs() < 1e-15 && (d[2] + p_h[2] / len).abs() < 1e-15);
    // Reading the handle from planes: a handle on a flat plane at the median distance is (a, b, -f~).
    let p = planes(AnalyticScene::Plane, 40, 30);
    let v = p.view();
    let h = v.handle([0.5, 0.5]);
    let (a, b) = v.frame.place(20.0, 15.0);
    assert_eq!(h, [a, b, -p.f_tilde]);
}

#[test]
fn a_point_light_over_a_plane_peaks_under_the_light() {
    let (w, h) = (60, 40);
    let p = planes(AnalyticScene::Plane, w, h);
    let light = Light::Point(Point {
        position: [0.5, 0.5],
        height: 20.0,
        reach: 60.0,
        softness: 0.0,
    });
    let l = light_map(&light, &p.view());
    let (mut best, mut at) = (0.0, 0);
    for (i, &v) in l.iter().enumerate() {
        if v > best {
            (best, at) = (v, i);
        }
    }
    let (px, py) = (at % w, at / w);
    assert!(
        px.abs_diff(w / 2) <= 1 && py.abs_diff(h / 2) <= 1,
        "peak at ({px}, {py})"
    );
    assert!(best <= 1.0);
    // The default Reach 15 is a pool: R = 0.3 long edges, so the light stops at 0.3 of the picture's long side.
    let pool = Light::Point(Point {
        position: [0.5, 0.5],
        height: 5.0,
        reach: 15.0,
        softness: 0.0,
    });
    let lp = light_map(&pool, &p.view());
    let lit = lp.iter().filter(|&&v| v > 0.05).count() as f64 / lp.len() as f64;
    assert!(lit < 1.0 / 3.0 && lp.contains(&0.0), "{lit}");
}

fn spot_k(beam_deg: f64, beam_edge: f64, angle_rad: f64) -> f64 {
    // The light is at the origin side: the surface is straight down the axis, then the same distance off the axis by `angle`.
    let p_h = [0.0, 0.0, -1.4];
    let light = Light::Spot(Spot {
        position: [0.5, 0.5],
        target: [0.5, 0.5],
        height: 0.0,
        reach: 100.0,
        beam_deg,
        beam_edge,
        softness: 0.0,
    });
    // The axis points from the light at P_h toward the target (taken as P_t = p_h - (0, 0, 1): into the picture).
    let p_t = [0.0, 0.0, -2.4];
    let map = LightMap::from_handles(&light, p_h, p_t);
    // A surface at angle `a` from the axis, 0.1 long edges from the light, facing the light.
    let r = 0.1;
    let p = [r * angle_rad.sin(), 0.0, -1.4 - r * angle_rad.cos()];
    // The normal faces the light so that D = 1: N = (light - p) / r.
    let lv = unit([p_h[0] - p[0], p_h[1] - p[1], p_h[2] - p[2]]);
    let w = window(r, reach_length(100.0));
    map.at(lv, p, 0.0, None) / w
}

#[test]
fn spots_cone_at_the_axis_the_inner_and_outer_angles_and_outside() {
    // Beam 60 degrees (outer 30), Beam edge 50 (inner 15).
    let (outer, inner) = (30.0_f64.to_radians(), 15.0_f64.to_radians());
    assert!((spot_k(60.0, 50.0, 0.0) - 1.0).abs() < 1e-12, "on the axis");
    assert!(
        (spot_k(60.0, 50.0, inner * 0.5) - 1.0).abs() < 1e-12,
        "inside the inner cone"
    );
    assert!(
        (spot_k(60.0, 50.0, inner) - 1.0).abs() < 1e-9,
        "at the inner angle"
    );
    let mid = spot_k(60.0, 50.0, (inner + outer) / 2.0);
    assert!(mid > 0.0 && mid < 1.0, "between: {mid}");
    assert!(spot_k(60.0, 50.0, outer).abs() < 1e-9, "at the outer angle");
    assert_eq!(spot_k(60.0, 50.0, outer * 1.2), 0.0);
    assert_eq!(spot_k(60.0, 50.0, 2.0), 0.0);
    // The inner cone is (1 - Beam edge / 100) of the outer one.
    let (co, ci) = cone_cosines(60.0, 50.0);
    assert!((co - outer.cos()).abs() < 1e-15 && (ci - inner.cos()).abs() < 1e-15);
}

#[test]
fn beam_edge_zero_is_a_continuous_edge_never_a_step() {
    let outer = 25.0_f64.to_radians();
    let mut prev = spot_k(50.0, 0.0, outer - 3e-3);
    let (mut worst, mut saw_zero, mut saw_one) = (0.0_f64, false, false);
    let steps = 600;
    for i in 1..=steps {
        let a = outer - 3e-3 + 6e-3 * f64::from(i) / f64::from(steps);
        let k = spot_k(50.0, 0.0, a);
        worst = worst.max((k - prev).abs());
        saw_zero |= k == 0.0;
        saw_one |= (k - 1.0).abs() < 1e-9;
        prev = k;
    }
    // The smoothstep is taken over 1e-3 rad: a step of 1e-5 rad moves it by 1.5e-5 / 1e-3 = 0.015 at most.
    assert!(worst < 0.02, "largest jump {worst}");
    assert!(saw_zero && saw_one);
    // A target on the light has no axis: no NaN.
    let light = Light::Spot(Spot {
        position: [0.5, 0.5],
        target: [0.5, 0.5],
        height: 0.0,
        reach: 50.0,
        beam_deg: 50.0,
        beam_edge: 40.0,
        softness: 20.0,
    });
    let p_h = [0.0, 0.0, -1.4];
    let v =
        LightMap::from_handles(&light, p_h, p_h).at([0.0, 0.0, 1.0], [0.0, 0.0, -1.45], 0.0, None);
    assert!(v.is_finite());
}

#[test]
fn fills_law_at_five_normals_and_its_limits() {
    let lv = light_direction(0.0, 0.0);
    assert_eq!(lv[0], 0.0);
    assert!(
        (lv[1] + 1.0).abs() < 1e-15 && lv[2].abs() < 1e-15,
        "the default is the picture's top"
    );
    // Spread 0: (N.Lv + 1) / 2.
    let cases: [([f64; 3], f64); 5] = [
        ([0.0, -1.0, 0.0], 1.0),
        ([0.0, 0.0, 1.0], 0.5),
        ([1.0, 0.0, 0.0], 0.5),
        ([0.0, 1.0, 0.0], 0.0),
        (unit([0.0, -1.0, 1.0]), (0.5_f64.sqrt() + 1.0) / 2.0),
    ];
    for (n, want) in cases {
        assert!((fill_law(n, lv, 0.0) - want).abs() < 1e-12, "{n:?}");
    }
    for spread in [0.0, 0.1, 0.5, 1.0] {
        let a: f64 = spread;
        assert!(
            (fill_law(lv, lv, a) - 1.0).abs() < 1e-15,
            "1 at the light's direction"
        );
        let far = fill_law([0.0, 1.0, 0.0], lv, a);
        assert!(
            (far - a / (1.0 + a)).abs() < 1e-15,
            "facing away keeps a / (1 + a): {far}"
        );
        // Monotonic in N.Lv and equal to Directional's wrap at w = 1 + 2a to 1e-12.
        let mut prev = -1.0;
        for k in 0..=200 {
            let x = -1.0 + 0.01 * f64::from(k);
            let n = [(1.0 - x * x).sqrt(), -x, 0.0];
            let l = fill_law(n, lv, a);
            assert!((0.0..=1.0).contains(&l));
            assert!(l > prev, "strictly increasing");
            prev = l;
            let w = wrapped_lambert(n, lv, 1.0 + 2.0 * a);
            assert!(
                (l - w).abs() < 1e-12,
                "the wrap with w = 1 + 2a: {l} against {w}"
            );
        }
    }
    // Through the light map, with the panel's numbers: Spread 100 keeps one half at the far side.
    let fill = Light::Fill(Fill {
        azimuth_deg: 0.0,
        elevation_deg: 0.0,
        spread: 100.0,
        occlusion: 0.0,
        radius: 20.0,
    });
    let map = LightMap::from_handles(&fill, [0.0; 3], [0.0; 3]);
    assert!((map.at([0.0, 1.0, 0.0], [0.0; 3], 0.0, None) - 0.5).abs() < 1e-15);
    // The sky is unlit under Fill too.
    assert_eq!(map.at([0.0, -1.0, 0.0], [0.0; 3], 1.0, None), 0.0);
}

#[test]
fn fills_occlusion_multiplies_by_one_minus_o_plus_o_v_and_zero_is_the_hemisphere_law() {
    let mk = |o: f64| {
        Light::Fill(Fill {
            azimuth_deg: 0.0,
            elevation_deg: 0.0,
            spread: 20.0,
            occlusion: o,
            radius: 20.0,
        })
    };
    let n = unit([0.0, -1.0, 1.0]);
    let base = LightMap::from_handles(&mk(0.0), [0.0; 3], [0.0; 3]).at(n, [0.0; 3], 0.0, None);
    // Occlusion 0: bit for bit the law, whatever v is.
    for v in [0.0, 0.3, 1.0] {
        let got =
            LightMap::from_handles(&mk(0.0), [0.0; 3], [0.0; 3]).at(n, [0.0; 3], 0.0, Some(v));
        assert_eq!(got.to_bits(), base.to_bits());
    }
    // No plane at all: the law; v = 1: the law to rounding.
    let m60 = LightMap::from_handles(&mk(60.0), [0.0; 3], [0.0; 3]);
    assert_eq!(m60.at(n, [0.0; 3], 0.0, None).to_bits(), base.to_bits());
    assert!((m60.at(n, [0.0; 3], 0.0, Some(1.0)) - base).abs() < 1e-15);
    // Occlusion 100 is L v, and 60 is between.
    let m100 = LightMap::from_handles(&mk(100.0), [0.0; 3], [0.0; 3]);
    assert!((m100.at(n, [0.0; 3], 0.0, Some(0.4)) - base * 0.4).abs() < 1e-15);
    let l60 = m60.at(n, [0.0; 3], 0.0, Some(0.4));
    assert!((l60 - base * (1.0 - 0.6 + 0.6 * 0.4)).abs() < 1e-15);
    assert!(mk(60.0).uses_visibility() && !mk(0.0).uses_visibility());
}

// ---- the cross-check against the design sketch --------------------------------------------------------------------

#[test]
fn the_oracle_agrees_with_the_design_sketch() {
    let text = include_str!("fixtures/relight_ref.json");
    let j: serde_json::Value = serde_json::from_str(text).unwrap();
    let (h, w) = (
        j["h"].as_u64().unwrap() as usize,
        j["w"].as_u64().unwrap() as usize,
    );
    let f_tilde = j["f_tilde"].as_f64().unwrap();
    let nums = |v: &serde_json::Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let (n, p, sky) = (nums(&j["n"]), nums(&j["p"]), nums(&j["sky"]));
    let n3 = |i: usize| [n[3 * i], n[3 * i + 1], n[3 * i + 2]];
    let p3 = |i: usize| [p[3 * i], p[3 * i + 1], p[3 * i + 2]];
    // The sketch's reading of a handle: the pixel `int(share * size)`, the place there, or rho = 1 on the sky.
    let read = |share: [f64; 2]| {
        let x = ((share[0] * w as f64) as usize).min(w - 1);
        let y = ((share[1] * h as f64) as usize).min(h - 1);
        let i = y * w + x;
        if sky[i] > 0.5 {
            let u = w.max(h) as f64;
            let a = (x as f64 + 0.5 - w as f64 / 2.0) / u;
            let b = (y as f64 + 0.5 - h as f64 / 2.0) / u;
            [a, b, -f_tilde]
        } else {
            p3(i)
        }
    };
    let get = |l: &serde_json::Value, k: &str, d: f64| {
        l.get(k).and_then(serde_json::Value::as_f64).unwrap_or(d)
    };
    let pair = |l: &serde_json::Value, k: &str| {
        let v = nums(&l[k]);
        [v[0], v[1]]
    };
    let mut worst = 0.0_f64;
    for (name, entry) in j["lights"].as_object().unwrap() {
        let l = &entry["light"];
        let want = nums(&entry["l"]);
        let (light, hp, ht) = match l["type"].as_str().unwrap() {
            "directional" => (
                Light::Directional(Directional {
                    azimuth_deg: get(l, "az", 315.0),
                    elevation_deg: get(l, "el", 45.0),
                    softness: get(l, "softness", 20.0),
                }),
                [0.0; 3],
                [0.0; 3],
            ),
            "point" => (
                Light::Point(Point {
                    position: pair(l, "pos"),
                    height: get(l, "height", 25.0),
                    reach: get(l, "reach", 15.0),
                    softness: get(l, "softness", 20.0),
                }),
                read(pair(l, "pos")),
                [0.0; 3],
            ),
            "spot" => (
                Light::Spot(Spot {
                    position: pair(l, "pos"),
                    target: pair(l, "target"),
                    height: get(l, "height", 25.0),
                    reach: get(l, "reach", 15.0),
                    beam_deg: get(l, "beam", 50.0),
                    beam_edge: get(l, "beam_edge", 40.0),
                    softness: get(l, "softness", 20.0),
                }),
                read(pair(l, "pos")),
                read(pair(l, "target")),
            ),
            "fill" => (
                Light::Fill(Fill {
                    azimuth_deg: get(l, "fill_az", 0.0),
                    elevation_deg: get(l, "fill_el", 0.0),
                    spread: get(l, "spread", 0.0),
                    occlusion: get(l, "occlusion", 60.0),
                    radius: 20.0,
                }),
                [0.0; 3],
                [0.0; 3],
            ),
            other => panic!("{other}"),
        };
        let map = LightMap::from_handles(&light, hp, ht);
        let mut lit = 0;
        for i in 0..w * h {
            let got = map.at(n3(i), p3(i), sky[i], None);
            let err = (got - want[i]).abs();
            worst = worst.max(err);
            assert!(
                err < 1e-12,
                "{name} pixel {i}: {got} against the sketch's {}",
                want[i]
            );
            lit += usize::from(got > 0.0);
        }
        assert!(
            lit > 0 && lit < w * h || name.starts_with("directional") || name == "fill",
            "{name}: lit {lit}"
        );
    }
    eprintln!("light maps against relight_ref.py: worst difference {worst:.2e}");
    // The node: v + kappa (G(v) - v) for the Exposure trim.
    let mut worst_node = 0.0_f64;
    for s in j["node"].as_array().unwrap() {
        let step = CorrectorStep::new(&ev(s["ev"].as_f64().unwrap()));
        let k = s["kappa"].as_f64().unwrap();
        let input = s["in"].as_array().unwrap();
        let output = s["out"].as_array().unwrap();
        for (i, o) in input.iter().zip(output) {
            let (i, o) = (nums(i), nums(o));
            let v = LinearAwg4([i[0], i[1], i[2]]).to_logc4();
            let got = lin_of(node_pixel(&step, v, None, 1.0, k));
            for c in 0..3 {
                let err = (got[c] - o[c]).abs() / o[c].abs().max(1e-3);
                worst_node = worst_node.max(err);
                assert!(
                    err < 1e-10,
                    "ev {} kappa {k}: {} against {}",
                    s["ev"],
                    got[c],
                    o[c]
                );
            }
        }
    }
    eprintln!("node against relight_ref.py: worst relative difference {worst_node:.2e}");
}
