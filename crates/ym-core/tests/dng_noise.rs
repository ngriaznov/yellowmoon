//! DN-12: the noise estimate of a DNG that is not from a Sony body, with and without the file's own
//! `NoiseProfile` (`docs/38-dng-input.md` section 9 and section 29).
//!
//! The public DNGs come from `tools/fetch/dng-samples.sh` into `testdata/dng/` (never committed); the
//! test skips with a message when they are absent (`YM_REQUIRE_DNG_SAMPLES=1` makes that a failure).
//! Files whose layout the reader does not build yet are skipped and named.
//!
//! The comparison (owner, 2026-12-18, question 51; narrowed 2026-12-19, question 54): the estimate
//! seeded by the file's profile against the data-only estimate (`NoisePrior::none()`), for every file
//! whose `NoiseProfile` seeds the estimate (`PriorSource::File`). A file without a profile is
//! printed with how far its class prior sits from the data, marked "not gated: no profile", and
//! the ones outside the spread are listed as a known limit.
//!
//! "Within the estimator's own spread": the estimator reports no standard error, so its spread is
//! measured. The mosaic is cut into four quadrants, each is estimated on its own with the default
//! prior (the class prior of the sensor size, no file profile), and the spread at a signal level is
//! the standard deviation over the four of the natural logarithm of the model's variance there. A
//! quadrant has a quarter of the data, so the scatter of the whole-image estimate is smaller than
//! this figure (about half); the test states the comparison against the full figure and prints
//! both.

use std::path::{Path, PathBuf};

use ym_core::auto::{estimate_noise_with_prior, noise_prior, pool_key};
use ym_noise::priors::{BodyClass, NoisePrior, PriorSource, PriorStore};
use ym_raw::decode::RawImage;
use ym_raw::layout::{Layout, Rect};
use ym_raw::testgen::{ArwBuilder, DngBuilder, DngCfa};

/// Signal levels, normalised, at which models are compared (the pool's agreement levels).
const LEVELS: [f64; 3] = [0.02, 0.1, 0.4];

fn samples_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/dng")
}

fn dng_files() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(makers) = std::fs::read_dir(samples_dir()) else {
        return out;
    };
    for maker in makers.flatten() {
        let Ok(files) = std::fs::read_dir(maker.path()) else {
            continue;
        };
        for file in files.flatten() {
            let path = file.path();
            if path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("dng"))
            {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

fn priors() -> PriorStore {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/cameras/noise");
    PriorStore::load_dir(&dir).expect("the shipped noise priors load")
}

/// The raw cut to a quadrant (even-aligned, so the CFA phase is kept) by narrowing its crop.
fn quadrant(raw: &RawImage, qx: usize, qy: usize) -> Option<RawImage> {
    let area = ym_core::auto::image_area(raw);
    let (w, h) = ((area.width / 2) & !1, (area.height / 2) & !1);
    let mut sub = raw.clone();
    let Layout::Bayer { crop, .. } = &mut sub.layout else {
        return None;
    };
    *crop = Some(Rect {
        x: (area.x + qx * w) as u32,
        y: (area.y + qy * h) as u32,
        width: w as u32,
        height: h as u32,
    });
    Some(sub)
}

fn ln_vars(model: &ym_noise::model::NoiseModel) -> [f64; 3] {
    LEVELS.map(|mu| model.pixel_variance(mu, 0).ln())
}

fn std_dev(v: &[f64]) -> f64 {
    let m = v.iter().sum::<f64>() / v.len() as f64;
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
}

#[test]
fn the_file_noise_profile_moves_the_estimate_less_than_the_estimators_own_spread() {
    let files = dng_files();
    if files.is_empty() {
        assert!(
            std::env::var_os("YM_REQUIRE_DNG_SAMPLES").is_none(),
            "YM_REQUIRE_DNG_SAMPLES is set but testdata/dng has no files"
        );
        eprintln!("SKIP dng_noise: run tools/fetch/dng-samples.sh to download the public DNGs");
        return;
    }
    let store = priors();
    let mut compared = 0usize;
    let mut gated = 0usize;
    let mut failures = Vec::new();
    let mut no_profile_outside = Vec::new();
    println!(
        "| file | profile seeds | class | ln-var change, file vs default (3 levels) | spread | file vs data only | default vs data only | gate |"
    );
    for file in &files {
        let name = file
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        let raw = match ym_raw::decode::decode(file) {
            Ok(raw) => raw,
            Err(e) => {
                eprintln!("{name}: not opened yet ({e})");
                continue;
            }
        };
        if raw.is_reduced() {
            eprintln!("{name}: three planes, no mosaic to measure; the prior alone is used");
            continue;
        }
        let seeded = noise_prior(&store, &raw.meta);
        let mut plain_meta = raw.meta.clone();
        if let Some(info) = plain_meta.dng.as_deref_mut() {
            info.noise_profile = None;
        }
        let plain = noise_prior(&store, &plain_meta);
        let with_file = estimate_noise_with_prior(&raw, &store, seeded.clone()).expect("estimate");
        let default = estimate_noise_with_prior(&raw, &store, plain.clone()).expect("estimate");
        let none = estimate_noise_with_prior(&raw, &store, NoisePrior::none()).expect("estimate");
        let quads: Vec<[f64; 3]> = (0..4)
            .filter_map(|i| quadrant(&raw, i & 1, i >> 1))
            .map(|q| {
                ln_vars(
                    &estimate_noise_with_prior(&q, &store, plain.clone())
                        .expect("estimate")
                        .model,
                )
            })
            .collect();
        assert_eq!(quads.len(), 4, "{name}");
        let spread: Vec<f64> = (0..3)
            .map(|l| std_dev(&quads.iter().map(|q| q[l]).collect::<Vec<_>>()))
            .collect();
        let (f, d, n) = (
            ln_vars(&with_file.model),
            ln_vars(&default.model),
            ln_vars(&none.model),
        );
        let gap = |a: &[f64; 3], b: &[f64; 3]| -> Vec<f64> {
            (0..3).map(|l| (a[l] - b[l]).abs()).collect()
        };
        let has_profile = matches!(seeded.source, PriorSource::File(_));
        let (vs_default, vs_none, default_vs_none) = (gap(&f, &d), gap(&f, &n), gap(&d, &n));
        println!(
            "| {name} | {has_profile} | {:?} | {vs_default:.3?} | {spread:.3?} | {vs_none:.3?} | {default_vs_none:.3?} | {} |",
            plain.source,
            if has_profile {
                "gated"
            } else {
                "not gated: no profile"
            },
        );
        compared += 1;
        let within = |gaps: &[f64]| gaps.iter().zip(&spread).all(|(g, s)| g <= s);
        if has_profile {
            // The owner's answers (STATUS questions 51 and 54): the file-seeded estimate is held to
            // the data-only estimate, for every file whose profile seeds it.
            gated += 1;
            if !within(&vs_none) {
                failures.push(name);
            }
        } else if !within(&default_vs_none) {
            no_profile_outside.push(name);
        }
    }
    assert!(compared > 0, "no public DNG with a mosaic opened");
    assert!(gated > 0, "no public DNG with a NoiseProfile was compared");
    println!("profile files gated: {gated} of {compared}");
    println!(
        "no-profile files whose class prior is outside the spread (known limit, not gated): {no_profile_outside:?}"
    );
    assert!(
        failures.is_empty(),
        "outside the estimator's spread: {failures:?}"
    );
}

fn probe(builder: &DngBuilder) -> ym_raw::metadata::RawMetadata {
    ym_raw::metadata::probe_bytes(&builder.build()).expect("probe a synthetic DNG")
}

#[test]
fn a_dng_from_another_maker_never_meets_a_sony_models_key_or_prior() {
    let store = priors();
    let model = "ILCE-7RM4";
    let arw = ym_raw::metadata::probe_bytes(
        &ArwBuilder::new(model, 64, 48).build(&vec![600u16; 64 * 48]),
    )
    .expect("probe an ARW");
    assert_eq!(pool_key(&arw).model, model, "an ARW keeps its key");

    // A Sony DNG is keyed and seeded as its ARW.
    let sony = probe(&DngBuilder::cfa(32, 32, DngCfa::bayer("RGGB")).sony(model));
    assert_eq!(pool_key(&sony).model, model);
    // (The prior itself needs an ISO, which the synthetic DNG has not; the ISO-for-ISO equality of
    // a Sony DNG's prior with its ARW's is `ym_noise::priors` tests and gate G2's card checks.)
    assert!(!matches!(
        noise_prior(&store, &sony).source,
        PriorSource::File(_)
    ));
    assert!(matches!(
        noise_prior(&store, &arw).source,
        PriorSource::Class(BodyClass::FullFrame)
    ));

    // The same model string from another maker is a different body.
    let mut other = DngBuilder::cfa(32, 32, DngCfa::bayer("RGGB"));
    other.make = "Acme".into();
    other.model = model.into();
    let other = probe(&other);
    assert_eq!(pool_key(&other).model, "Acme ILCE-7RM4");
    assert_ne!(pool_key(&other).model, pool_key(&sony).model);

    // A file with no maker is not taken for a Sony body by its model string either.
    let mut anon = DngBuilder::cfa(32, 32, DngCfa::bayer("RGGB"));
    anon.make = String::new();
    anon.model = model.into();
    assert_eq!(pool_key(&probe(&anon)).model, "DNG ILCE-7RM4");

    // Our own export has no maker or model of its own: its key is its own.
    let own = probe(&DngBuilder::linear(16, 16, 3).sony(model).own_export());
    assert_eq!(pool_key(&own).model, "Yellowmoon export");
}

#[test]
fn only_a_dng_that_is_not_from_sony_is_seeded_by_its_noise_profile() {
    let store = priors();
    let profile = vec![3.0e-4, 2.0e-6];
    let seeded = |make: &str, model: &str| {
        let mut b = DngBuilder::cfa(32, 32, DngCfa::bayer("RGGB"));
        b.make = make.into();
        b.model = model.into();
        b.colour.as_mut().expect("colour tags").noise_profile = Some(profile.clone());
        noise_prior(&store, &probe(&b))
    };
    let other = seeded("Acme", "X1");
    assert_eq!(other.source, PriorSource::File(BodyClass::FullFrame));
    assert!((other.a_center().expect("a") / 3.0e-4 - 1.0).abs() < 1e-12);
    assert!((other.b_center().expect("b") / 2.0e-6 - 1.0).abs() < 1e-12);
    // Sony's own photos keep the prior their ARW gets (no ISO in a synthetic file: none).
    let sony = seeded("SONY", "ILCE-7RM4");
    assert!(
        !matches!(sony.source, PriorSource::File(_)),
        "{:?}",
        sony.source
    );
}
