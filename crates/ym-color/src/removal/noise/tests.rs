use super::*;
use crate::removal::grain::unit_noise;

/// The mixing matrix of the synthetic noise: channels correlated about as in the photos.
const MIX: Matrix = [
    [0.010, 0.002, 0.001],
    [0.002, 0.008, 0.002],
    [0.001, 0.002, 0.006],
];

type Pixels = Vec<Pixel>;

fn truth() -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| MIX[i][k] * MIX[j][k]).sum()))
}

fn white(seed: u32, x: i64, y: i64) -> [f64; 3] {
    let z: [f64; 3] = std::array::from_fn(|c| unit_noise(seed, x, y, c));
    std::array::from_fn(|i| (0..3).map(|k| MIX[i][k] * z[k]).sum())
}

/// A ring of rim band, `width` wide, round a disc of `radius`; the high-pass of `picture`, in reading order.
fn ring(radius: f64, width: f64, picture: &dyn Fn(i64, i64) -> [f64; 3]) -> Pixels {
    let r = (radius + width).ceil() as i64;
    let mut out = Vec::new();
    for y in -r..=r {
        for x in -r..=r {
            let d = ((x * x + y * y) as f64).sqrt();
            if d > radius && d <= radius + width {
                out.extend(pixel(&|a, b| Some(picture(a, b)), x, y));
            }
        }
    }
    out
}

/// The covariance of every pixel's high-pass, scaled as the measure is.
fn all_of(pixels: &[Pixel]) -> Matrix {
    let mut out = [[0.0; 3]; 3];
    for (_, v, _) in pixels {
        for i in 0..3 {
            for j in 0..3 {
                out[i][j] += v[i] * v[j] * HIGH_PASS_GAIN / pixels.len() as f64;
            }
        }
    }
    out
}

/// Over several seeds: the sd of the measure over that of all pixels (mean of the channels), and the red-green correlation.
fn over_seeds(radius: f64, width: f64, make: &dyn Fn(u32, i64, i64) -> [f64; 3]) -> (f64, f64) {
    let (mut calm, mut all) = ([[0.0; 3]; 3], [[0.0; 3]; 3]);
    for seed in 0..24 {
        let pixels = ring(radius, width, &|x, y| make(seed, x, y));
        let (c, p) = (covariance(&pixels), all_of(&pixels));
        for i in 0..3 {
            for j in 0..3 {
                calm[i][j] += c[i][j];
                all[i][j] += p[i][j];
            }
        }
    }
    let ratio = (0..3).map(|i| (calm[i][i] / all[i][i]).sqrt()).sum::<f64>() / 3.0;
    (ratio, calm[0][1] / (calm[0][0] * calm[1][1]).sqrt())
}

/// Noise averaged over a `side` by `side` footprint (bilinear area weights), as a reduced picture's is.
fn reduced(seed: u32, x: i64, y: i64, side: f64) -> [f64; 3] {
    let mut out = [0.0; 3];
    let (x0, y0) = (x as f64 * side, y as f64 * side);
    for py in y0.floor() as i64..(y0 + side).ceil() as i64 {
        for px in x0.floor() as i64..(x0 + side).ceil() as i64 {
            let wx = ((px as f64 + 1.0).min(x0 + side) - (px as f64).max(x0)) / side;
            let wy = ((py as f64 + 1.0).min(y0 + side) - (py as f64).max(y0)) / side;
            let v = white(seed, px, py);
            for c in 0..3 {
                out[c] += wx * wy * v[c];
            }
        }
    }
    out
}

fn smoothed(seed: u32, x: i64, y: i64) -> [f64; 3] {
    let mut out = [0.0; 3];
    for dy in -1..=1 {
        for dx in -1..=1 {
            let v = white(seed, x + dx, y + dy);
            for c in 0..3 {
                out[c] += v[c] / 9.0;
            }
        }
    }
    out
}

#[test]
fn unbiased_on_white_resampled_and_smoothed_noise() {
    let t = truth();
    let true_corr = t[0][1] / (t[0][0] * t[1][1]).sqrt();
    let c = covariance(&ring(150.0, 18.0, &|x, y| white(3, x, y)));
    for i in 0..3 {
        let r = (c[i][i] / t[i][i]).sqrt();
        eprintln!("white channel {i}: sd measured / truth {r:.4}");
        assert!((r - 1.0).abs() < 0.05);
    }
    for (radius, width) in [
        (15.0, 3.0),
        (15.0, 18.0),
        (60.0, 18.0),
        (150.0, 3.0),
        (150.0, 18.0),
    ] {
        let w = over_seeds(radius, width, &white);
        let a = over_seeds(radius, width, &|s, x, y| reduced(s, x, y, 2.5));
        let s = over_seeds(radius, width, &smoothed);
        eprintln!(
            "r {radius} band {width}: white {:.4} corr {:.3} (true {true_corr:.3}), resampled {:.4}, 3x3 mean {:.4}",
            w.0, w.1, a.0, s.0
        );
        assert!((w.0 - 1.0).abs() < 0.04);
        assert!((a.0 - 1.0).abs() < 0.06);
        assert!((w.1 - true_corr).abs() < 0.05);
        assert!(s.0 > 0.85 && s.0 < 1.05);
    }
}

/// White noise with busy texture right of `x = edge`.
fn part_textured(x: i64, y: i64) -> [f64; 3] {
    let mut v = white(5, x, y);
    if x > 0 {
        let t = 0.1 * unit_noise(9, x, y, 0);
        for e in &mut v {
            *e += t;
        }
    }
    v
}

#[test]
fn texture_on_part_of_the_rim_is_left_out() {
    let pixels = ring(60.0, 18.0, &part_textured);
    let t = truth();
    let calm = (covariance(&pixels)[0][0] / t[0][0]).sqrt();
    let all = (all_of(&pixels)[0][0] / t[0][0]).sqrt();
    eprintln!("half textured: calm {calm:.3}, all {all:.3}");
    assert!((calm - 1.0).abs() < 0.08 && all > 5.0);
}

#[test]
fn a_flat_part_is_no_measurement() {
    // Clipped white over most of the ring: what is left is measured, not the nothing.
    let t = truth();
    for clipped_from in [20i64, 0, -30] {
        let pixels = ring(40.0, 18.0, &|x, y| {
            if y > clipped_from {
                [1.0; 3]
            } else {
                white(4, x, y)
            }
        });
        let calm = (covariance(&pixels)[0][0] / t[0][0]).sqrt();
        eprintln!("flat below y = {clipped_from}: sd measured / truth {calm:.3}");
        // The pixels next to the step are high-passed across it: texture, not calm.
        assert!((calm - 1.0).abs() < 0.12, "{calm}");
    }
    // A mark inside a clipped area beside noise: the edge is not noise. Nothing, or the noise past it; never the step.
    for clipped_to in [57i64, 45, 30] {
        let pixels = ring(12.0, 8.0, &|x, y| {
            if y < clipped_to - 40 {
                white(4, x, y)
            } else {
                [1.0; 3]
            }
        });
        let sd = covariance(&pixels)[0][0].sqrt();
        eprintln!(
            "mark in a clipped area, edge at {}: sd / truth {:.3}",
            clipped_to - 40,
            sd / t[0][0].sqrt()
        );
        assert!(sd < 1.3 * t[0][0].sqrt(), "{sd}");
    }
    let flat = covariance(&ring(40.0, 18.0, &|_, _| [0.7, 0.2, 0.9]));
    assert_eq!(flat, [[0.0; 3]; 3]);
    assert_eq!(covariance(&[]), [[0.0; 3]; 3]);
    assert_eq!(positive_root(flat), [[0.0; 3]; 3]);
}

#[test]
fn the_measure_is_continuous_in_the_pixels() {
    // One block's noise is scaled from below the others' to far above, in small steps: the answer moves with it and never jumps.
    // With a hard quarter a block entering or leaving is a step of a whole block, here one of about six.
    for (radius, width) in [(15.0, 3.0), (15.0, 18.0)] {
        let at = |gain: f64| {
            let pixels = ring(radius, width, &|x, y| {
                let v = white(7, x, y);
                if x.div_euclid(BLOCK) == 2 && y.div_euclid(BLOCK) == 0 {
                    v.map(|e| e * gain)
                } else {
                    v
                }
            });
            covariance(&pixels)[0][0].sqrt()
        };
        let mut worst = 0.0f64;
        let mut before = at(0.2);
        for i in 1..=4000 {
            let now = at(0.2 + f64::from(i) * 0.0007);
            worst = worst.max((now - before).abs() / before);
            before = now;
        }
        eprintln!(
            "r {radius} band {width}: largest step {worst:.2e} of the sd for a gain step of 7e-4"
        );
        assert!(worst < 0.004, "{worst}");
    }
    // An f32 copy of the pixels answers as the f64 ones do.
    let pixels = ring(15.0, 3.0, &|x, y| white(7, x, y));
    let narrow: Pixels = pixels
        .iter()
        .map(|p| (p.0, p.1.map(|e| f64::from(e as f32)), p.2))
        .collect();
    let (a, b) = (covariance(&pixels), covariance(&narrow));
    assert!((a[0][0] - b[0][0]).abs() < 1e-5 * a[0][0]);
}

/// A heal from a source exactly as noisy as its target: what is left of grain, as a share of the noise.
#[test]
fn a_source_as_noisy_as_the_target_gets_little_grain() {
    let t = truth();
    for (radius, width) in [(15.0, 3.0), (15.0, 18.0), (60.0, 18.0), (150.0, 18.0)] {
        let mut left = 0.0;
        for seed in 0..40 {
            let a = covariance(&ring(radius, width, &|x, y| white(seed, x, y)));
            let b = covariance(&ring(radius, width, &|x, y| white(seed + 100, x, y)));
            let root = positive_root(std::array::from_fn(|i| {
                std::array::from_fn(|j| a[i][j] - b[i][j])
            }));
            left += (root[0].iter().map(|e| e * e).sum::<f64>() / t[0][0]).sqrt() / 40.0;
        }
        eprintln!("r {radius} band {width}: grain left / noise {left:.3}");
        assert!(left < 0.5);
    }
}

#[test]
fn the_root_squares_to_the_positive_part() {
    let t = truth();
    let r = positive_root(t);
    for i in 0..3 {
        for j in 0..3 {
            let sq: f64 = (0..3).map(|k| r[i][k] * r[k][j]).sum();
            assert!((sq - t[i][j]).abs() < 1e-18);
        }
    }
    let negative = [[-1.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, -3.0]];
    assert_eq!(positive_root(negative), [[0.0; 3]; 3]);
    assert_eq!(positive_root([[f64::NAN; 3]; 3]), [[0.0; 3]; 3]);
    let tiny = positive_root([[1e-30, 1e-40, 0.0], [1e-40, 1e-30, 0.0], [0.0, 0.0, 0.0]]);
    assert!(tiny.iter().flatten().all(|e| e.is_finite()));
}

/// The sd of the measure's first channel.
fn sd_of(pixels: &[Pixel]) -> f64 {
    covariance(pixels)[0][0].max(0.0).sqrt()
}

#[test]
fn the_answer_fades_to_nothing_as_the_measurements_do() {
    // Every pixel of the ring counts by the same share, from full to none: the answer goes to 0 without a step.
    let full = ring(15.0, 3.0, &|x, y| white(2, x, y));
    let at = |share: f64| {
        let pixels: Pixels = full.iter().map(|p| (p.0, p.1, share)).collect();
        sd_of(&pixels)
    };
    let whole = at(1.0);
    let mut before = at(0.0);
    assert_eq!(before, 0.0);
    let mut worst = 0.0f64;
    for i in 1..=1000 {
        let share = f64::from(i) / 1000.0;
        let now = at(share * share);
        worst = worst.max((now - before).abs() / whole);
        before = now;
    }
    eprintln!("fading the pixels out: largest step {worst:.3} of the full sd");
    assert!(worst < 0.03 && (before - whole).abs() < 1e-12, "{worst}");
}

/// One 16-bit code.
const CODE: f64 = 1.0 / 65_536.0;

#[test]
fn a_very_clean_area_has_grain_no_larger_than_its_own_noise() {
    // Noise from a quarter of a code to four codes, where the flat test decides, and ramps of 0.5 to 2 codes a pixel.
    // Whatever it decides, the answer is at most the noise itself (with the little that leaving out the flattest pixels
    // adds): far inside the 2e-4 the device may differ by.
    let mut largest_step = 0.0f64;
    for slope in [0.0, 0.5, 1.0, 2.0] {
        let mut before: Option<f64> = None;
        for i in 0..=200 {
            let amplitude = 0.25 + f64::from(i) * 0.02;
            let pixels = ring(30.0, 10.0, &|x, y| {
                white(2, x, y).map(|e| 0.4 + CODE * (slope * (x + y) as f64 + amplitude * e / 0.01))
            });
            let sd = sd_of(&pixels);
            assert!(
                sd <= 1.5 * amplitude * CODE,
                "slope {slope}, {amplitude} codes: {sd}"
            );
            if let Some(b) = before {
                largest_step = largest_step.max((sd - b).abs());
            }
            before = Some(sd);
        }
    }
    eprintln!("clean areas: largest step {:.3} codes", largest_step / CODE);
    assert!(largest_step < 1.0 * CODE);
}
