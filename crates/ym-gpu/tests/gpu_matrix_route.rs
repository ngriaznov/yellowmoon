//! DN-07, the device flag of `docs/38` section 5: the matrix route's colour on the GPU against the CPU
//! reference (f64), in every storage mode the device supports.
//!
//! The route is fused on the CPU into the one 3 by 3 the colour kernel already multiplies by (C1 to C6),
//! so the kernel has no second path to flag: the "flag" is the matrix itself, and this test proves the
//! kernel gives the CPU's pixels for the matrices the route builds, with and without a ForwardMatrix, for
//! the as-shot white and for a manual one. The gate is the stated maximum absolute error below.

mod common;

use common::chains::{self, camera_image, pixel};
use common::gpus;
use ym_color::chain::ColorEstimates;
use ym_color::consts::Vec3;
use ym_color::display::{ChainParams, ColorChain, OutputTarget};
use ym_color::dng_matrix::{DngColorInput, MatrixRoute};
use ym_color::exposure::ExposureSetting;
use ym_color::spectral::{ClassProbabilities, LightClass};
use ym_color::wb::{LightSource, SceneLight, WhiteBalance};
use ym_gpu::kernels::PixelData;
use ym_gpu::kernels::color::{ColorImage, ColorOutput, PreparedChain, Stop};
use ym_gpu::queue::{JobSpec, Priority};

/// The maximum absolute error of the C6 output (scene-linear AWG4, values up to about 2) between the GPU
/// in f32 and the CPU in f64: measured in the storage modes of Mesa lavapipe, see the printed line.
const C6_GATE: f64 = 2e-5;

const CM_D65: [f64; 9] = [0.98, -0.30, -0.12, -0.43, 1.21, 0.24, -0.04, 0.13, 0.51];
const CM_A: [f64; 9] = [1.16, -0.60, 0.04, -0.33, 1.06, 0.31, 0.00, 0.05, 0.61];
const FM_A: [f64; 9] = [0.70, 0.18, 0.09, 0.30, 0.78, -0.08, 0.03, -0.30, 1.10];
const FM_D65: [f64; 9] = [0.66, 0.20, 0.12, 0.28, 0.80, -0.08, 0.02, -0.25, 1.05];

fn route(forward: bool) -> MatrixRoute {
    MatrixRoute::new(&DngColorInput {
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
    })
    .expect("route")
}

fn matrix_of(route: &MatrixRoute, wb: WhiteBalance) -> ym_color::consts::linalg::Mat3 {
    let (n, _) = route.as_shot().expect("as shot");
    let w = [n[0], n[1], n[2]];
    let sol = route.solve_white(&n).expect("white");
    let est = ColorEstimates {
        scene: SceneLight::from_parts(
            w,
            ClassProbabilities::only(LightClass::Daylight),
            0.5,
            sol.cct_k,
            sol.duv,
        )
        .expect("light"),
        w_scene_initial: w,
        white_scale: [1.0; 3],
        ev_auto: 0.0,
        white_shift_mired: 0.0,
        tint_shift: 0.0,
    };
    *est.chain_matrix_route(
        route,
        LightSource::Auto,
        wb,
        ExposureSetting::Manual { ev: 0.25 },
        None,
    )
    .expect("chain")
    .matrix()
}

#[test]
fn the_matrix_route_colour_matches_the_cpu_reference_on_the_gpu() {
    let (w, h) = (67usize, 41usize);
    let img = camera_image(w, h, 0xD07);
    let n = w * h;
    let cams: Vec<Vec3> = (0..n).map(|i| pixel(&img, i)).collect();
    let mut worst_all = 0.0f64;
    for dev in gpus() {
        for forward in [false, true] {
            let r = route(forward);
            for wb in [
                WhiteBalance::Auto,
                WhiteBalance::Manual {
                    kelvin: 4200.0,
                    tint: 12.0,
                },
            ] {
                let m = matrix_of(&r, wb);
                let mut params = ChainParams::new(m, chains::identity_tone());
                params.output = OutputTarget::Srgb;
                let chain = ColorChain::new(&params).expect("chain");
                let cpu: Vec<Vec3> = cams
                    .iter()
                    .map(|&c| chain.trace(c).c6_linear_awg4)
                    .collect();
                let (chain2, img2) = (chain.clone(), img.clone());
                let gpu: Vec<ColorImage> = dev
                    .gpu
                    .run(JobSpec::new(Priority::Viewport), move |ctx, _| {
                        let p = PreparedChain::new(ctx, &chain2)?;
                        Ok(vec![p.render(
                            ctx,
                            &img2,
                            (0, 0),
                            ColorOutput::Stage(Stop::C6),
                        )?])
                    })
                    .expect("GPU render");
                let PixelData::F32Planar(g) = &gpu[0].data else {
                    panic!("expected f32 planes");
                };
                let mut worst = 0.0f64;
                for (i, c) in cpu.iter().enumerate() {
                    for ch in 0..3 {
                        worst = worst.max((f64::from(g[ch * n + i]) - c[ch]).abs());
                    }
                }
                eprintln!(
                    "matrix route C6 {:?} forward={forward} {wb:?}: max |GPU - CPU| = {worst:.3e}",
                    dev.mode
                );
                assert!(
                    worst <= C6_GATE,
                    "{:?} {forward} {wb:?}: {worst:.3e}",
                    dev.mode
                );
                worst_all = worst_all.max(worst);
            }
        }
    }
    eprintln!("matrix route parity: worst over all modes {worst_all:.3e} (gate {C6_GATE:e})");
}
