//! `pipeline::fuji_lens`: a RAF's lens tables in the types the lens stages take, against the f64
//! evaluation of `ym_raw::raf::FujiLensCorrection` for the three layouts, on a 102 MP frame
//! (`docs/39-fuji-raf.md` section 4.3).

use ym_core::pipeline::fuji_lens::{FujiStages, fuji_lens_stages, fuji_lens_stages_at};
use ym_gpu::cpu::Rect as Rect2;
use ym_gpu::cpu::lens::{LensGeometry, LensSwitches};
use ym_raw::layout::Rect;
use ym_raw::raf::{FujiLensCorrection, RafLensTables};

/// The 102 MP image of the GFX 100 bodies.
const W: usize = 11648;
const H: usize = 8736;

/// Largest distance, in pixels of the 102 MP frame, between the geometry and the f64 evaluation
/// for the distortion, and for where red and blue are sampled. Measured: 0.072 and 0.001.
const DISTORTION_PX: f64 = 0.15;
const CA_PX: f64 = 0.01;
/// The same for the curves of the mosaic CA step, against each table at its raw radius.
/// Measured: 0.12.
const MOSAIC_PX: f64 = 0.2;

fn rational(v: f64) -> [i32; 2] {
    #[allow(clippy::cast_possible_truncation)] // small numbers by construction
    [(v * 1e6).round() as i32, 1_000_000]
}

/// Tables of the layout with `n` distortion knots, about as strong as the strongest surveyed
/// wide-angle lenses: 8 % of barrel, CA of 1e-3, a corner at 55 % of the light.
fn tables(n: usize) -> RafLensTables {
    tables_with(n, &|r| -11.0 * r * r + 3.0 * r * r * r * r)
}

/// [`tables`] with the distortion `d` in percent.
fn tables_with(n: usize, d: &dyn Fn(f64) -> f64) -> RafLensTables {
    let radii: Vec<f64> = match n {
        11 => (0..11).map(|k| f64::from(k) / 10.0).collect(),
        _ => (1..=n).map(|k| (k as f64 / 8.0).sqrt()).collect(),
    };
    let ca: Vec<f64> = if n == 11 {
        radii[1..].to_vec()
    } else {
        radii.clone()
    };
    let hd = (W as f64).hypot(H as f64) / 2.0;
    let count = radii.len() as f64;
    let lead = hd / count;
    let column = |xs: &[f64], f: &dyn Fn(f64) -> f64| -> Vec<[i32; 2]> {
        xs.iter().map(|&r| rational(f(r))).collect()
    };
    let with = |xs: &[f64], columns: &[&dyn Fn(f64) -> f64]| -> Vec<[i32; 2]> {
        let mut out = vec![rational(lead)];
        out.extend(column(xs, &|r| r));
        for f in columns {
            out.extend(column(xs, f));
        }
        out
    };
    let mut chromatic = with(
        &ca,
        &[&|r| 1.2e-3 * r * r - 2e-4 * r, &|r| {
            -8e-4 * r + 3e-4 * r * r * r
        }],
    );
    if ca.len() == 9 {
        chromatic.push(rational(lead));
    }
    RafLensTables {
        distortion: Some(with(&radii, &[d])),
        chromatic_aberration: Some(chromatic),
        vignetting: Some(with(&radii, &[&|r| 100.0 - 45.0 * r * r])),
        zoom: None,
    }
}

fn correction(n: usize) -> FujiLensCorrection {
    read(&tables(n))
}

fn read(tables: &RafLensTables) -> FujiLensCorrection {
    let crop = Rect {
        x: 0,
        y: 0,
        width: W as u32,
        height: H as u32,
    };
    FujiLensCorrection::read(tables, W as u32, crop).expect("a correction")
}

fn stages(lens: &FujiLensCorrection, switches: LensSwitches) -> FujiStages {
    fuji_lens_stages(lens, W, H, switches).expect("stages")
}

#[test]
fn the_geometry_and_the_gain_follow_the_f64_evaluation_at_102_mp() {
    let hd = (W as f64).hypot(H as f64) / 2.0;
    for n in [11, 9, 8] {
        let lens = correction(n);
        let [red, blue] = lens.chromatic_aberration.clone().expect("CA");
        let light = lens.vignetting.clone().expect("vignetting");
        let got = stages(&lens, LensSwitches::default());
        let profile = got.vignette.expect("a profile");
        let (mut distortion, mut ca) = (0.0f64, 0.0f64);
        for i in 0..=4000 {
            // Radii of the output, along the x axis of the offset from the centre.
            let r = f64::from(i) / 4000.0;
            let [at_red, at_green, at_blue] = got
                .geometry
                .source_positions(W as f64 / 2.0 + r * hd, H as f64 / 2.0);
            let green = at_green.0 - W as f64 / 2.0;
            let zoomed = got.zoom * r;
            let want = hd * zoomed * lens.source_factor(zoomed);
            distortion = distortion.max((green - want).abs());
            // Red and blue against green, at green's raw radius.
            let raw = lens.raw_radius(zoomed);
            for (got, table) in [(at_red, &red), (at_blue, &blue)] {
                let shift = got.0 - W as f64 / 2.0 - green;
                ca = ca.max((shift - want * (table.eval(raw) - 1.0)).abs());
            }
            // Vignetting is the file's table itself, at the raw radius.
            assert!((profile.attenuation_at(r) - light.eval(r)).abs() < 1e-12);
            assert!((profile.gain_at(r) * light.eval(r) - 1.0).abs() < 1e-12);
        }
        eprintln!("{n} knots at 102 MP: distortion {distortion:.3} px, CA {ca:.3} px");
        assert!(distortion <= DISTORTION_PX, "{n}: {distortion} px");
        assert!(ca <= CA_PX, "{n}: {ca} px");
    }
}

#[test]
fn the_mosaic_curves_shift_as_the_tables_say() {
    let hd = (W as f64).hypot(H as f64) / 2.0;
    for n in [11, 9, 8] {
        let lens = correction(n);
        let [red, blue] = lens.chromatic_aberration.clone().expect("CA");
        let geometry = stages(&lens, LensSwitches::default())
            .geometry
            .with_auto_crop()
            .with_ca_on_mosaic();
        assert!(geometry.ca_on_mosaic());
        let curves = geometry.mosaic_ca_curves().expect("curves");
        let mut worst = 0.0f64;
        for i in 1..=1000 {
            // A raw radius within the frame.
            let r = f64::from(i) / 1000.0;
            for (curve, table) in [(&curves.red, &red), (&curves.blue, &blue)] {
                let want = r * hd * (table.eval(r) - 1.0);
                worst = worst.max((curve.shift_at(r * hd) - want).abs());
            }
        }
        eprintln!("{n} knots: mosaic CA curves within {worst:.3} px");
        assert!(worst <= MOSAIC_PX, "{n}: {worst} px");
    }
}

#[test]
fn the_switches_leave_out_their_kind() {
    let lens = correction(9);
    let [red, _] = lens.chromatic_aberration.clone().expect("CA");
    let only_ca = stages(
        &lens,
        LensSwitches {
            lens_corrections: false,
            chromatic_aberration: true,
        },
    );
    assert!(only_ca.vignette.is_none());
    assert!(only_ca.geometry.distortion_table().is_none());
    // The output is the raw then: the CA table is the file's.
    let (got, _) = only_ca.geometry.ca_tables().expect("CA");
    assert_eq!(got.xs(), red.radii());
    assert_eq!(got.ys(), red.values());
    let no_ca = stages(
        &lens,
        LensSwitches {
            lens_corrections: true,
            chromatic_aberration: false,
        },
    );
    assert!(no_ca.geometry.ca_tables().is_none());
    assert!(no_ca.geometry.distortion_table().is_some() && no_ca.vignette.is_some());
}

/// How far inside the frame's edge (pixel centres) the three colours of the output's border
/// pixels are sampled at the closest; negative when one of them is outside.
fn margin(geometry: &LensGeometry) -> f64 {
    let (w, h) = (W as f64, H as f64);
    let across = (0..W).flat_map(|x| [(x as f64 + 0.5, 0.5), (x as f64 + 0.5, h - 0.5)]);
    let down = (0..H).flat_map(|y| [(0.5, y as f64 + 0.5), (w - 0.5, y as f64 + 0.5)]);
    across
        .chain(down)
        .flat_map(|(x, y)| geometry.source_positions(x, y))
        .map(|(x, y)| (x - 0.5).min(w - 0.5 - x).min(y - 0.5).min(h - 0.5 - y))
        .fold(f64::INFINITY, f64::min)
}

#[test]
fn barrel_distortion_is_zoomed_out_to_the_edge_of_the_raw_and_no_further() {
    for n in [11, 9, 8] {
        let got = stages(&correction(n), LensSwitches::default());
        assert!(got.zoom > 1.02, "{n}: {}", got.zoom);
        let inside = margin(&got.geometry);
        // Nothing outside, and the frame reaches the edge.
        assert!((-1e-6..0.01).contains(&inside), "{n}: {inside} px");
        // The output keeps the frame's size.
        assert_eq!(got.geometry.auto_crop(), Rect2::whole(W, H), "{n}");
    }
}

#[test]
fn pincushion_distortion_is_not_zoomed() {
    for n in [11, 9, 8] {
        let lens = read(&tables_with(n, &|r| 4.0 * r * r));
        let got = stages(&lens, LensSwitches::default());
        assert!((got.zoom - 1.0).abs() < f64::EPSILON, "{n}: {}", got.zoom);
        assert!(got.geometry.auto_crop().w < W, "{n}");
    }
}

#[test]
fn a_binned_frame_keeps_the_zoom_of_the_full_one() {
    for n in [11, 9, 8] {
        let lens = correction(n);
        let start = std::time::Instant::now();
        let full = stages(&lens, LensSwitches::default());
        eprintln!("{n} knots at 102 MP: zoom search {:?}", start.elapsed());
        for k in [2, 4, 8] {
            // 11648 x 8736 divides by 8.
            let binned =
                fuji_lens_stages_at(&lens, W / k, H / k, LensSwitches::default(), full.zoom)
                    .expect("stages");
            let scale = k as f64;
            let mut worst = 0.0f64;
            for i in 0..=64 {
                for j in 0..=48 {
                    let x = f64::from(i) * (W / k) as f64 / 64.0;
                    let y = f64::from(j) * (H / k) as f64 / 48.0;
                    let got = binned.geometry.source_positions(x, y);
                    let want = full.geometry.source_positions(x * scale, y * scale);
                    for (g, w) in got.iter().zip(want) {
                        worst = worst
                            .max((g.0 * scale - w.0).abs())
                            .max((g.1 * scale - w.1).abs());
                    }
                }
            }
            assert!(worst < 1e-8, "{n} knots, k = {k}: {worst} px");
        }
    }
}
