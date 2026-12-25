//! DN-18: the noise estimate reads the real mosaic. Synthetic DNGs with Poisson-Gaussian noise of
//! known strength, `var = a * mean + b`, on flat patches: the fit of a mosaic that is not Bayer must
//! be as close to the truth as the fit of a Bayer mosaic of the same scene, for 16-bit and for
//! floating-point samples.

use std::path::Path;

use ym_core::auto::estimate_noise_with_prior;
use ym_noise::priors::{NoisePrior, PriorStore};
use ym_raw::decode::{DecodeOptions, decode_bytes};
use ym_raw::layout::BlockCfa;
use ym_raw::testgen::{DngBuilder, DngCfa};

const WIDTH: u32 = 3072;
const HEIGHT: u32 = 2304;
const BLACK: f64 = 1024.0;
const WHITE: f64 = 16383.0;

/// `(a, b)` of the noise, from a base ISO to a high one.
const NOISE: [(f64, f64); 4] = [
    (4e-5, 4e-7),
    (1.6e-4, 2e-6),
    (6.4e-4, 1.6e-5),
    (2.5e-3, 2e-4),
];

/// Signal levels at which the fitted variance is compared with the true one.
const LEVELS: [f64; 3] = [0.01, 0.05, 0.3];

/// Uniform in `(0, 1]` from a seeded generator (SplitMix64).
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((z ^ (z >> 31)) >> 11) + 1) as f64 / (1u64 << 53) as f64
}

/// The normalised samples of the scene under `cfa`: patches of 96 by 96 photosites whose level runs
/// from deep shadow to 0.6, red and blue weaker than green as under a daylight white balance.
fn scene(cfa: &DngCfa, a: f64, b: f64) -> Vec<f64> {
    let mut state = 18;
    (0..HEIGHT)
        .flat_map(|y| (0..WIDTH).map(move |x| (x, y)))
        .map(|(x, y)| {
            let patch = (x / 192 * 7 + y / 192 * 13) % 48;
            let level = 0.004 * (150.0f64).powf(f64::from(patch) / 47.0);
            let gain = [0.5, 1.0, 0.65, 0.8][usize::from(cfa.plane_at(x, y))];
            let mean = level * gain;
            let (u, v) = (uniform(&mut state), uniform(&mut state));
            let gauss = (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos();
            mean + (a * mean + b).sqrt() * gauss
        })
        .collect()
}

/// The fitted `ln(var / truth)` at [`LEVELS`] and `fitted b / true b`.
fn fit(cfa: &DngCfa, (a, b): (f64, f64), float: bool, priors: &PriorStore) -> ([f64; 3], f64) {
    let normalised = scene(cfa, a, b);
    let builder = DngBuilder::cfa(WIDTH, HEIGHT, cfa.clone());
    let builder = if float {
        builder
            .sample_type(32, true)
            .black_level([1, 1], vec![0.0])
            .white_level(vec![1.0])
            .samples(normalised)
    } else {
        let codes = normalised
            .iter()
            .map(|v| (v * (WHITE - BLACK) + BLACK).round().clamp(0.0, WHITE))
            .collect();
        builder
            .sample_type(16, false)
            .black_level([1, 1], vec![BLACK])
            .white_level(vec![WHITE])
            .samples(codes)
    };
    // A block mosaic is read at full resolution, so that its noise is the noise of a photosite.
    let options = DecodeOptions {
        block_cfa: BlockCfa::Full,
        ..DecodeOptions::default()
    };
    let raw = decode_bytes(&builder.build(), &options).expect("decode");
    let model = estimate_noise_with_prior(&raw, priors, NoisePrior::none())
        .expect("estimate")
        .model;
    let error = LEVELS.map(|mu| ((model.a * mu + model.b) / (a * mu + b)).ln());
    (error, model.b / b)
}

fn worst(error: [f64; 3]) -> f64 {
    error.into_iter().map(f64::abs).fold(0.0, f64::max)
}

#[test]
fn the_fit_of_another_mosaic_is_as_close_to_the_truth_as_bayers() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/cameras/noise");
    let priors = PriorStore::load_dir(&dir).expect("the shipped noise priors load");
    let layouts = [
        ("Bayer", DngCfa::bayer("RGGB")),
        ("X-Trans", DngCfa::xtrans()),
        ("Quad Bayer", DngCfa::quad_bayer()),
        ("RGBE", DngCfa::rgbe()),
        ("CYGM", DngCfa::cygm()),
    ];
    for float in [false, true] {
        // Bayer comes first and sets the mark for the others.
        let mut bayer = [0.0; NOISE.len()];
        for (name, cfa) in &layouts {
            for (i, &noise) in NOISE.iter().enumerate() {
                let (error, b) = fit(cfa, noise, float, &priors);
                println!(
                    "{name} {} a {:e} b {:e}: ln(var/truth) {error:.3?}, b ratio {b:.2}",
                    if float { "f32" } else { "u16" },
                    noise.0,
                    noise.1
                );
                if *name == "Bayer" {
                    bayer[i] = worst(error);
                }
                assert!(
                    worst(error) <= bayer[i] + 0.005 && (b - 1.0).abs() < 0.05,
                    "{name}: {error:?} against Bayer's worst {:.3}, b ratio {b:.3}",
                    bayer[i]
                );
            }
        }
    }
}

/// `ym info` names the mosaic of a DNG that is not Bayer (`docs/10`); a Bayer file keeps its order.
#[test]
fn a_mosaic_that_is_not_bayer_is_named_by_its_repeat() {
    let name = |cfa| {
        let builder = DngBuilder::cfa(48, 48, cfa);
        let raw = decode_bytes(&builder.build(), &DecodeOptions::default()).expect("decode");
        ym_raw::dng::mosaic_name(raw.meta.dng.as_deref().expect("a DNG"))
    };
    assert_eq!(name(DngCfa::bayer("GBRG")), None);
    assert_eq!(
        name(DngCfa::xtrans()).map(|n| (n.len(), n.split('/').count())),
        Some((41, 6))
    );
    assert_eq!(
        name(DngCfa::quad_bayer()),
        Some("RRGG/RRGG/GGBB/GGBB".to_owned())
    );
    assert_eq!(name(DngCfa::cygm()).map(|n| n.len()), Some(5));
}
