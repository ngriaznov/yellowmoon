//! DN-17: highlight recovery on the mosaics that are not Bayer (`docs/38` section 6.4). Every scene
//! is a mosaic with black 256 and white 4096, so a plane clips where its light passes 1.

use std::sync::Arc;

use ym_core::pipeline::raw::{
    FrameData, generic_demosaic, generic_demosaic_recovered, generic_r1, generic_recovery,
};
use ym_gpu::cpu::cfa_demosaic::cfa_demosaic;
use ym_gpu::cpu::highlights_phases;
use ym_gpu::cpu::{Cfa, ClipMask, Mosaic as Bayer, Rect, RgbImage, highlights};
use ym_gpu::queue::CancelToken;
use ym_noise::model::NoiseModel;
use ym_raw::decode::{DecodeOptions, decode_bytes};
use ym_raw::layout::BlockCfa;

use super::{Mosaic, QUAD, XTRANS};

const BLACK: f32 = 256.0;
const WHITE: f32 = 4096.0;
/// The gains of [`params`].
const G0: [f32; 3] = [2.0, 1.0, 1.6];

/// A layout with its colour matrix and the raw value every plane takes for a neutral of level 1
/// (that is, after the gains, 1 in all three planes of the chain).
struct Layout {
    name: &'static str,
    mosaic: Mosaic,
    matrix: Vec<i32>,
    neutral: Vec<f32>,
}

fn base(rows: u16, pattern: &[u8], plane_colors: &[u8], width: u32, height: u32) -> Mosaic {
    let planes = plane_colors.len();
    Mosaic {
        width,
        height,
        rows,
        cols: rows,
        pattern: pattern.to_vec(),
        plane_colors: plane_colors.to_vec(),
        black_repeat: 1,
        black: vec![BLACK as u16],
        white: vec![WHITE as u32; planes],
    }
}

/// `X (P X)^-1 (1 / g0)` for the four-colour matrices, where `P` is the route's own projection.
fn neutral_of(m: &Mosaic, matrix: &[i32]) -> Vec<f32> {
    neutral_at(m, matrix, G0)
}

fn neutral_at(m: &Mosaic, matrix: &[i32], g0: [f32; 3]) -> Vec<f32> {
    if m.plane_colors.len() == 3 {
        return g0.iter().map(|g| 1.0 / g).collect();
    }
    let raw = Arc::new(
        decode_bytes(&m.dng_with(&m.samples(), matrix), &DecodeOptions::default()).expect("decode"),
    );
    let route = ym_core::dng_route::pipeline_route_of(&raw.meta)
        .expect("matrices")
        .expect("a DNG route");
    let x = &route.xyz_to_camera;
    let mut a = [[0.0f64; 4]; 3];
    for (r, row) in a.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().take(3).enumerate() {
            *v = x
                .iter()
                .zip(route.projection[r])
                .map(|(x, p)| p * x[c])
                .sum();
        }
        row[3] = 1.0 / f64::from(g0[r]);
    }
    // Gauss-Jordan.
    for i in 0..3 {
        let pivot = a[i][i];
        a[i].iter_mut().for_each(|v| *v /= pivot);
        for r in (0..3).filter(|&r| r != i) {
            let f = a[r][i];
            let row = a[i];
            a[r].iter_mut().zip(row).for_each(|(v, p)| *v -= f * p);
        }
    }
    x.iter()
        .map(|row| (0..3).map(|c| row[c] * a[c][3]).sum::<f64>() as f32)
        .collect()
}

fn layouts(width: u32, height: u32) -> Vec<Layout> {
    let rgb = [1000, 100, 100, 100, 1000, 100, 100, 100, 1000];
    let rgbe = [
        2000, -600, -200, -400, 1300, 100, 50, -200, 1100, -500, 1100, 400,
    ];
    let cygm = [
        -350, 1150, 1150, 1600, -700, 900, 1500, 800, -200, -400, 1300, 100,
    ];
    [
        (
            "X-Trans",
            base(6, &XTRANS, &[0, 1, 2], width, height),
            rgb.to_vec(),
        ),
        (
            "Quad Bayer",
            base(4, &QUAD, &[0, 1, 2], width, height),
            rgb.to_vec(),
        ),
        (
            "RGBE",
            base(2, &[0, 1, 2, 3], &[0, 1, 2, 3], width, height),
            rgbe.to_vec(),
        ),
        (
            "CYGM",
            base(2, &[0, 1, 2, 3], &[3, 4, 5, 1], width, height),
            cygm.to_vec(),
        ),
    ]
    .into_iter()
    .map(|(name, mosaic, matrix)| {
        let neutral = neutral_of(&mosaic, &matrix);
        assert!(neutral.iter().all(|&v| v > 0.0), "{name}: {neutral:?}");
        Layout {
            name,
            mosaic,
            matrix,
            neutral,
        }
    })
    .collect()
}

/// The frame whose photosite `(x, y)` sees `light(x, y, plane)`, clipped at the white level.
fn frame(l: &Layout, light: impl Fn(u32, u32, usize) -> f32) -> FrameData {
    let m = &l.mosaic;
    let samples: Vec<u16> = (0..m.height)
        .flat_map(|y| (0..m.width).map(move |x| (x, y)))
        .map(|(x, y)| {
            let phase = (y % u32::from(m.rows)) * u32::from(m.cols) + x % u32::from(m.cols);
            let v = light(x, y, usize::from(m.pattern[phase as usize])).clamp(0.0, 1.0);
            (BLACK + v * (WHITE - BLACK)).round() as u16
        })
        .collect();
    let raw = decode_bytes(
        &m.dng_with(&samples, &l.matrix),
        &DecodeOptions {
            block_cfa: BlockCfa::Full,
            ..DecodeOptions::default()
        },
    )
    .expect("decode");
    FrameData::new(&Arc::new(raw)).expect("frame")
}

/// No noise: the demosaic's curve takes the samples as they are.
fn quiet() -> NoiseModel {
    NoiseModel::new(0.0, 0.0)
}

/// The demosaiced image with the gains, as the chain sees it.
fn render(frame: &FrameData, recovery: bool) -> RgbImage {
    let cancel = CancelToken::new();
    let r = generic_recovery(frame, recovery, G0, None, &cancel).expect("recovery");
    let mut img =
        generic_demosaic_recovered(frame, None, r.as_ref(), &quiet(), &cancel).expect("method G");
    let n = img.width * img.height;
    for (i, v) in img.data.iter_mut().enumerate() {
        *v *= G0[i / n];
    }
    img
}

fn pixel(img: &RgbImage, x: usize, y: usize) -> [f32; 3] {
    let n = img.width * img.height;
    std::array::from_fn(|c| img.data[c * n + y * img.width + x])
}

fn centre(img: &RgbImage) -> [f32; 3] {
    pixel(img, img.width / 2, img.height / 2)
}

fn spread(p: [f32; 3]) -> f32 {
    let hi = p.iter().copied().fold(f32::MIN, f32::max);
    let lo = p.iter().copied().fold(f32::MAX, f32::min);
    (hi - lo) / hi
}

/// R5 of the Bayer path on the same flat colour: the reference the other layouts are held to.
fn bayer_r5(colour: [f32; 3]) -> [f32; 3] {
    let (w, h) = (16, 16);
    let mut m = Bayer::new(w, h, Cfa::RGGB);
    let mut mask = ClipMask::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let c = Cfa::RGGB.color_at(x, y).plane();
            let v = (colour[c] / G0[c]).min(1.0);
            mask.data[y * w + x] = u8::from(v >= 0.995);
            m.data[y * w + x] = v * G0[c];
        }
    }
    highlights::reconstruct(&mut m, &mask).expect("R5");
    [m.get(6, 6), m.get(7, 6), m.get(7, 7)]
}

/// A neutral patch is neutral (linear light, so at every exposure) with one, some and all planes
/// clipped, and as far from the truth as on Bayer. Without the switch it is coloured.
#[test]
fn a_clipped_neutral_patch_is_as_neutral_as_on_bayer() {
    for l in layouts(48, 48) {
        let top = l.neutral.iter().copied().fold(0.0, f32::max);
        let mut order = l.neutral.clone();
        order.sort_by(f32::total_cmp);
        // Levels of light at which exactly one, all but one, and all of the planes clip.
        let n = order.len();
        let levels = [
            0.5 * (1.0 / order[n - 1] + 1.0 / order[n - 2]),
            0.5 * (1.0 / order[1] + 1.0 / order[0]),
            2.0 / order[0],
        ];
        for (i, level) in levels.into_iter().enumerate() {
            let f = frame(&l, |_, _, c| level * l.neutral[c]);
            let got = centre(&render(&f, true));
            assert!(spread(got) < 2e-3, "{} level {i}: {got:?}", l.name);
            // All clipped: the brightest clip bound. Otherwise the light itself.
            let gain = l
                .neutral
                .iter()
                .map(|u| (1.0 / top) / u)
                .fold(0.0, f32::max)
                * top;
            let want = if i == 2 { gain } else { level };
            if l.mosaic.plane_colors.len() == 3 {
                assert!(
                    (got[1] - want).abs() < 2e-3 * want,
                    "{}: {got:?} {want}",
                    l.name
                );
            }
            let off = centre(&render(&f, false));
            assert!(spread(off) > 0.01 || i == 2, "{} off: {off:?}", l.name);
        }
    }
}

/// A coloured patch with one, two and three planes clipped comes out as R5 makes it on Bayer.
#[test]
fn a_clipped_coloured_patch_is_what_r5_makes_of_it_on_bayer() {
    let patches = [
        [1.6, 1.3, 1.0], // green clipped
        [2.6, 1.3, 1.0], // red and green
        [2.6, 1.3, 1.9], // all
        [2.6, 0.8, 1.0], // red
    ];
    for l in layouts(48, 48).into_iter().take(2) {
        for colour in patches {
            let f = frame(&l, |_, _, c| colour[c] / G0[c]);
            let (got, want) = (centre(&render(&f, true)), bayer_r5(colour));
            for c in 0..3 {
                assert!(
                    (got[c] - want[c]).abs() < 3e-3,
                    "{} {colour:?}: {got:?} {want:?}",
                    l.name
                );
            }
        }
    }
}

/// A neutral ramp through the clip points of every plane stays neutral and on the ramp. Measured
/// with the companded demosaic of DN-16: a pixel within 1.3 ramp steps of the ramp, neighbours at
/// most 3.0 steps up and 0.3 down, and the three channels within 0.7 % of each other. A step here
/// is 1 % of the clip level or less.
#[test]
fn a_ramp_into_clipping_has_no_colour_and_stays_on_the_ramp() {
    for l in layouts(192, 36) {
        let low = l.neutral.iter().copied().fold(f32::INFINITY, f32::min);
        let high = l.neutral.iter().copied().fold(0.0, f32::max);
        let from = 0.7 / high;
        let step = (1.3 / low - from) / 192.0;
        let f = frame(&l, |x, _, c| (from + step * x as f32) * l.neutral[c]);
        let img = render(&f, true);
        // All planes clipped: the ramp ends at the brightest clip bound.
        let top = 1.0 / low;
        let mut last = pixel(&img, 8, 18);
        for x in 9..184 {
            let p = pixel(&img, x, 18);
            let truth = (from + step * x as f32).min(top);
            assert!(spread(p) < 0.01, "{} x {x}: {p:?}", l.name);
            for (v, before) in p.into_iter().zip(last) {
                assert!((v - truth).abs() < 1.6 * step, "{} x {x}: {p:?}", l.name);
                let rise = (v - before) / step;
                assert!((-0.5..3.5).contains(&rise), "{} x {x}: {rise}", l.name);
            }
            last = p;
        }
    }
}

#[test]
fn an_unclipped_photo_is_untouched_bit_for_bit() {
    let cancel = CancelToken::new();
    for l in layouts(48, 48) {
        let f = frame(&l, |x, y, c| {
            (0.3 + 0.008 * ((x * 3 + y) % 80) as f32) * (1.0 + 0.01 * c as f32)
        });
        assert_eq!(
            generic_recovery(&f, true, G0, None, &cancel).expect("recovery"),
            None
        );
        let a = generic_demosaic(&f, None, &quiet(), &cancel).expect("method G");
        let n = a.width * a.height;
        let b = render(&f, true);
        for (i, (a, b)) in a.data.iter().zip(&b.data).enumerate() {
            assert_eq!((a * G0[i / n]).to_bits(), b.to_bits());
        }
    }
}

/// A textured, blown blob that lies across the border of the demosaic's tiles and of the offset
/// pass's bands.
fn blob(l: &Layout) -> FrameData {
    frame(l, |x, y, c| {
        let d = (x as f32 - 1024.0).hypot(y as f32 - 130.0) / 110.0;
        let level = (2.6 - 1.6 * d).max(0.2) + 0.004 * ((x * 7 + y * 13) % 29) as f32;
        let v = level * l.neutral[c] * [1.1, 0.95, 1.0, 1.05][c];
        // Nothing between R1's threshold and R5's, so that R1's mask is the whole-frame reference.
        if (0.965..0.995).contains(&v) {
            0.979
        } else {
            v
        }
    })
}

#[test]
fn tiles_equal_the_whole_frame_and_any_thread_count() {
    for l in layouts(1100, 260) {
        let f = blob(&l);
        let cancel = CancelToken::new();
        let r = generic_recovery(&f, true, G0, None, &cancel).expect("recovery");
        let tiled =
            generic_demosaic_recovered(&f, None, r.as_ref(), &quiet(), &cancel).expect("method G");
        let plain = generic_demosaic(&f, None, &quiet(), &cancel).expect("method G");
        assert_ne!(
            tiled.data, plain.data,
            "{}: something was recovered",
            l.name
        );

        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool");
        let again = one.install(|| {
            let r = generic_recovery(&f, true, G0, None, &cancel).expect("recovery");
            generic_demosaic_recovered(&f, None, r.as_ref(), &quiet(), &cancel).expect("method G")
        });
        assert_eq!(again.data, tiled.data, "{}: one thread", l.name);

        if l.mosaic.plane_colors.len() == 3 {
            let (mut mosaic, mask) = generic_r1(&f).expect("R1");
            highlights_phases::reconstruct(&mut mosaic, &mask, &[G0[0], G0[1], G0[2], 1.0])
                .expect("R5");
            let Some(ym_core::pipeline::raw::Beyond::Mosaic { bank, .. }) = &f.beyond else {
                panic!()
            };
            let whole = cfa_demosaic(&mosaic, bank, &quiet(), Rect::new(0, 0, f.width, f.height))
                .expect("method G");
            let worst = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max)
            };
            let (r1, _) = generic_r1(&f).expect("R1");
            let base =
                cfa_demosaic(&r1, bank, &quiet(), Rect::new(0, 0, f.width, f.height)).expect("G");
            println!(
                "{}: without recovery {}, with {}",
                l.name,
                worst(&base.data, &plain.data),
                worst(&whole.data, &tiled.data)
            );
            assert!(worst(&whole.data, &tiled.data) < 1e-5, "{}", l.name);
        }
    }
}

#[test]
fn the_device_route_agrees_with_the_cpu() {
    use std::io::Write as _;
    use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
    use ym_gpu::queue::{JobSpec, Priority};

    let gpu = match Gpu::start(GpuConfig::default()) {
        Ok(g) => g,
        Err(e) => {
            assert!(!gpu_required_by_env(), "no GPU adapter: {e}");
            let _ = writeln!(
                std::io::stderr(),
                "\n* GPU TEST SKIPPED in highlights: {e}\n"
            );
            return;
        }
    };
    for l in layouts(1100, 260) {
        let f = Arc::new(blob(&l));
        let cancel = CancelToken::new();
        let r = generic_recovery(&f, true, G0, None, &cancel).expect("recovery");
        assert!(r.is_some(), "{}: the blob is clipped", l.name);
        let cpu =
            generic_demosaic_recovered(&f, None, r.as_ref(), &quiet(), &cancel).expect("method G");
        // What R5 rebuilds above the white level passes the companded demosaic.
        let top = cpu.data.iter().copied().fold(0.0, f32::max);
        assert!(top > 1.05, "{}: {top}", l.name);
        let frame = Arc::clone(&f);
        let dev = gpu
            .run(JobSpec::new(Priority::Export), move |ctx, token| {
                ym_core::pipeline::raw::generic_demosaic_device_recovered(
                    ctx,
                    token,
                    &frame,
                    None,
                    r.as_ref(),
                    &quiet(),
                )
            })
            .expect("device");
        let worst = cpu
            .data
            .iter()
            .zip(&dev.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(worst <= 2e-5, "{}: {worst}", l.name);
    }
}

/// [`layouts`] under other as-shot gains.
fn layouts_at(width: u32, height: u32, g0: [f32; 3]) -> Vec<Layout> {
    layouts(width, height)
        .into_iter()
        .map(|mut l| {
            l.neutral = neutral_at(&l.mosaic, &l.matrix, g0);
            l
        })
        .collect()
}

/// [`render`] with recovery, under other as-shot gains.
fn render_at(frame: &FrameData, g0: [f32; 3]) -> RgbImage {
    let cancel = CancelToken::new();
    let r = generic_recovery(frame, true, g0, None, &cancel).expect("recovery");
    let mut img =
        generic_demosaic_recovered(frame, None, r.as_ref(), &quiet(), &cancel).expect("method G");
    let n = img.width * img.height;
    for (i, v) in img.data.iter_mut().enumerate() {
        *v *= g0[i / n];
    }
    img
}

/// The normal distribution's cumulative function (Abramowitz and Stegun 7.1.26).
fn normal_cdf(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.327_591 * (x.abs() / std::f32::consts::SQRT_2));
    let poly = [
        1.061_405_4,
        -1.453_152,
        1.421_413_8,
        -0.284_496_74,
        0.254_829_6,
    ]
    .into_iter()
    .fold(0.0, |a, c| a * t + c)
        * t;
    0.5 * (1.0 + (1.0 - poly * (-x * x / 2.0).exp()).copysign(x))
}

/// A neutral blown area against a dark ground (0.02 of the clip), with a hard edge and with edges
/// blurred by 1 and 2 px, at six angles, six sub-cell offsets and two white balances: the channel
/// spread within 6 px of the edge after method G, of the clip. The bounds are a little above what
/// was measured; the same scenes without clipping measure from 0.05 to 0.98 (hard edges) as the
/// demosaic's own fringe.
#[test]
fn a_blown_area_against_a_dark_ground_keeps_a_bounded_fringe() {
    // Per blur, per layout: (99th percentile, mean).
    let bounds: [[(f32, f32); 4]; 3] = [
        [(0.46, 0.048), (0.47, 0.075), (0.47, 0.074), (1.05, 0.123)],
        [(0.38, 0.043), (0.34, 0.060), (0.23, 0.043), (0.60, 0.081)],
        [(0.21, 0.032), (0.41, 0.056), (0.29, 0.044), (0.50, 0.077)],
    ];
    for (blur, per_layout) in [0.0f32, 1.0, 2.0].into_iter().zip(bounds) {
        for (l, (p99_bound, mean_bound)) in per_layout.into_iter().enumerate() {
            let mut spreads = Vec::new();
            let mut name = "";
            for g0 in [[1.3, 1.0, 2.4], [2.4, 1.0, 1.4]] {
                let lay = &layouts_at(48, 48, g0)[l];
                name = lay.name;
                let low = lay.neutral.iter().copied().fold(f32::MAX, f32::min);
                let bright = 1.3 / low;
                let dark = bright * 0.02 / 1.3;
                for deg in [0.0f32, 7.0, 30.0, 45.0, 63.0, 90.0] {
                    for k in 0..6u8 {
                        let (s, c) = deg.to_radians().sin_cos();
                        let dist = move |x: u32, y: u32| {
                            (x as f32 - 23.0) * c + (y as f32 - 23.0) * s + f32::from(k)
                        };
                        let f = frame(lay, |x, y, p| {
                            let d = dist(x, y);
                            let cover = if blur == 0.0 {
                                (d + 0.5).clamp(0.0, 1.0)
                            } else {
                                normal_cdf(d / blur)
                            };
                            (dark + (bright - dark) * cover) * lay.neutral[p]
                        });
                        let img = render_at(&f, g0);
                        for y in 8..40u32 {
                            for x in (8..40u32).filter(|&x| dist(x, y).abs() <= 6.0) {
                                let p = pixel(&img, x as usize, y as usize);
                                let hi = p.iter().copied().fold(f32::MIN, f32::max);
                                let lo = p.iter().copied().fold(f32::MAX, f32::min);
                                spreads.push((hi - lo) * low);
                            }
                        }
                    }
                }
            }
            spreads.sort_by(f32::total_cmp);
            let p99 = spreads[spreads.len() * 99 / 100];
            let mean = spreads.iter().sum::<f32>() / spreads.len() as f32;
            println!("blur {blur} {name}: p99 {p99:.3}, mean {mean:.4}");
            assert!(p99 < p99_bound, "blur {blur} {name}: p99 {p99}");
            assert!(mean < mean_bound, "blur {blur} {name}: mean {mean}");
        }
    }
}

/// Neutral ramps through the clip levels at five angles and 0.3, 1 and 3 % of the clip per
/// photosite stay smooth and neutral.
#[test]
fn neutral_ramps_at_any_angle_and_slope_stay_smooth() {
    // The largest channel spread per layout.
    let spreads = [0.035, 0.05, 0.06, 0.10];
    for (l, spread_bound) in layouts(192, 192).into_iter().zip(spreads) {
        let low = l.neutral.iter().copied().fold(f32::INFINITY, f32::min);
        let high = l.neutral.iter().copied().fold(0.0, f32::max);
        let top = 1.0 / low;
        let (mut err, mut up, mut down, mut spr) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for slope in [0.003f32, 0.01, 0.03] {
            for deg in [0.0f32, 17.0, 45.0, 71.0, 90.0] {
                let (s, c) = deg.to_radians().sin_cos();
                let step = slope * top;
                let mid = 0.5 * (1.0 / high + top);
                let level = move |x: f32, y: f32| mid + step * ((x - 96.0) * c + (y - 96.0) * s);
                let f = frame(&l, |x, y, p| {
                    level(x as f32, y as f32).max(0.0) * l.neutral[p]
                });
                let img = render(&f, true);
                for y in 10..180usize {
                    for x in 10..180usize {
                        let truth = level(x as f32, y as f32);
                        if truth < 0.7 / high || truth > 1.3 * top {
                            continue;
                        }
                        let t = truth.min(top);
                        let tq = level(x as f32 + 1.0, y as f32).min(top);
                        let (p, q) = (pixel(&img, x, y), pixel(&img, x + 1, y));
                        spr = spr.max(spread(p));
                        for i in 0..3 {
                            err = err.max((p[i] - t).abs() / top);
                            let extra = ((q[i] - p[i]) - (tq - t)) / top;
                            up = up.max(extra);
                            down = down.min(extra);
                        }
                    }
                }
            }
        }
        println!(
            "{}: error {err:.4}, extra step +{up:.4} {down:.4} of the clip, spread {spr:.4}",
            l.name
        );
        assert!(err < 0.08, "{}: error {err}", l.name);
        assert!(up < 0.10 && down > -0.07, "{}: steps {up} {down}", l.name);
        assert!(spr < spread_bound, "{}: spread {spr}", l.name);
    }
}

/// A red, a green and a blue lamp blown in the middle: recovery leaves the hue no further from
/// that of the same lamp unclipped than clipping alone does.
#[test]
fn a_coloured_lamp_keeps_its_hue() {
    for l in layouts(96, 96) {
        for colour in [[3.0f32, 0.15, 0.1], [0.1, 2.2, 0.3], [0.08, 0.2, 2.8]] {
            let distance = |x: u32, y: u32| (x as f32 - 47.3).hypot(y as f32 - 46.8);
            let lamp = |strength: f32| {
                frame(&l, |x, y, p| {
                    let k = (1.6 - distance(x, y) / 18.0).clamp(0.01, 1.0) * strength;
                    if l.mosaic.plane_colors.len() == 3 {
                        k * colour[p] / G0[p]
                    } else {
                        k * colour[p.min(2)] * l.neutral[p]
                    }
                })
            };
            let truth = render(&lamp(0.25), true);
            let on = render(&lamp(1.0), true);
            let off = render(&lamp(1.0), false);
            let chroma = |p: [f32; 3]| {
                let s = p.iter().sum::<f32>();
                p.map(|v| v / s)
            };
            let (mut with, mut without) = (0.0f32, 0.0f32);
            let mut n = 0u16;
            for y in 20..76 {
                for x in 20..76 {
                    if distance(x, y) > 24.0 {
                        continue;
                    }
                    let want = chroma(pixel(&truth, x as usize, y as usize));
                    let error = |img: &RgbImage| {
                        let got = chroma(pixel(img, x as usize, y as usize));
                        (0..3).map(|i| (got[i] - want[i]).abs()).sum::<f32>()
                    };
                    with += error(&on);
                    without += error(&off);
                    n += 1;
                }
            }
            let (with, without) = (with / f32::from(n), without / f32::from(n));
            assert!(
                with < without + 0.001,
                "{} {colour:?}: {with} against {without}",
                l.name
            );
        }
    }
}

/// A value of the standard normal distribution for photosite `(x, y)`, the same every run.
fn normal(x: u32, y: u32) -> f32 {
    let hash = |k: u32| {
        let mut h = x.wrapping_mul(0x9E37_79B9) ^ y.wrapping_mul(0x85EB_CA6B) ^ k;
        h ^= h >> 16;
        h = h.wrapping_mul(0x7FEB_352D);
        h ^= h >> 15;
        h = h.wrapping_mul(0x846C_A68B);
        h ^= h >> 16;
        (f64::from(h) / f64::from(u32::MAX)) as f32
    };
    (-2.0 * hash(1).max(1e-7).ln()).sqrt() * (std::f32::consts::TAU * hash(2)).cos()
}

/// DN-19: a sensor that stops under the white level of its file. A neutral light that passes the
/// stop comes out neutral, whichever planes reach it; without the switch it has the cast. The image
/// is linear light, so what is neutral here is neutral at 0 EV, at -2.5 EV and at any other.
#[test]
fn a_sensor_that_stops_under_the_white_level_is_recovered() {
    for stop in [0.97f32, 0.9] {
        for l in layouts(48, 48) {
            let mut order = l.neutral.clone();
            order.sort_by(f32::total_cmp);
            // All but one and all of the planes clip. The scene has no noise, so the plane
            // that does not clip is kept clear of the flagged 1.5 % under the stop and of the
            // 2 % the pile is compared with.
            for (i, level) in [0.5 * (1.0 / order[1] + 0.98 / order[0]), 2.0 / order[0]]
                .into_iter()
                .enumerate()
            {
                let f = frame(&l, |_, _, c| (stop * level * l.neutral[c]).min(stop));
                let got = centre(&render(&f, true));
                assert!(spread(got) < 2e-3, "{} {stop} level {i}: {got:?}", l.name);
                let off = centre(&render(&f, false));
                assert!(spread(off) > 0.01, "{} {stop} {i} off: {off:?}", l.name);
            }
        }
    }
}

/// The same with noise below the stop, a few photosites stuck at the white level, and a dark ground:
/// the blown half is neutral, the ground keeps the bits it has without recovery.
#[test]
fn a_blown_half_under_the_white_level_is_neutral_beside_a_dark_ground() {
    for l in layouts(128, 96) {
        let f = frame(&l, |x, y, c| {
            if (x, y) == (7, 9) || (x, y) == (90, 40) {
                1.0
            } else if x >= 64 {
                // Photosites stop within 0.1 % of one another.
                0.97 - 0.000_25 * ((x * 5 + y * 3) % 5) as f32
            } else {
                0.2 * l.neutral[c] * (1.0 + 0.02 * normal(x, y))
            }
        });
        let on = render(&f, true);
        let off = render(&f, false);
        for y in 8..88 {
            for x in 80..120 {
                let p = pixel(&on, x, y);
                assert!(spread(p) < 0.01, "{} ({x}, {y}): {p:?}", l.name);
            }
            for x in 8..48 {
                assert_eq!(pixel(&on, x, y), pixel(&off, x, y), "{}", l.name);
            }
        }
    }
}

/// What has no clip level under the white level: a noisy, evenly lit surface, the brightest thing
/// in its frame; one specular spot; a dark frame; a sensor that stops above 0.98.
#[test]
fn a_frame_without_a_low_clip_level_is_left_as_it_was() {
    let cancel = CancelToken::new();
    for l in layouts(256, 192) {
        // No recovery, or (where noise reaches the white level) recovery from 0.98 as before.
        let nothing = |name: &str, f: FrameData| {
            let r = generic_recovery(&f, true, G0, None, &cancel).expect("recovery");
            assert!(
                r.is_none() || format!("{r:?}").contains("from: 0.98 "),
                "{} {name}: {r:?}",
                l.name
            );
        };
        for level in [0.87f32, 0.9, 0.95] {
            for noise in [0.001, 0.003, 0.02] {
                nothing(
                    &format!("flat {level} noise {noise}"),
                    frame(&l, |x, y, _| level * (1.0 + noise * normal(x, y))),
                );
            }
        }
        nothing(
            "spot",
            frame(&l, |x, y, _| {
                let d = (x as f32 - 100.0).hypot(y as f32 - 90.0) / 12.0;
                0.2 + 0.75 * (-d * d).exp() + 0.002 * normal(x, y)
            }),
        );
        nothing("dark", frame(&l, |x, y, _| 0.03 + 0.01 * normal(x, y)));
        nothing(
            "ramp",
            frame(&l, |x, y, _| {
                0.6 + 0.35 * (x as f32 + y as f32 / 192.0) / 257.0
            }),
        );
    }
}

/// A frame clipped at the white level takes R5 from 0.98 of the range, as before, also with a
/// cluster of one plane under that level (X-Trans sensors have them). A frame that stops at 0.99,
/// with nothing at 0.995, has no recovery, as before.
#[test]
fn a_frame_that_clips_above_the_fixed_fraction_keeps_its_bits() {
    let cancel = CancelToken::new();
    for l in layouts(128, 96) {
        for cluster in [0.3f32, 0.972] {
            let scene = |stop: f32| {
                frame(&l, |x, y, c| {
                    if x >= 64 {
                        stop
                    } else if x < 32 && c == 0 {
                        cluster
                    } else {
                        0.3 * l.neutral[c] * (1.0 + 0.02 * normal(x, y))
                    }
                })
            };
            let of = |stop| generic_recovery(&scene(stop), true, G0, None, &cancel).expect("R5");
            assert_eq!(of(0.99), None, "{} {cluster}", l.name);
            let white = of(1.0);
            assert!(
                format!("{white:?}").contains("from: 0.98 "),
                "{} {cluster}: {white:?}",
                l.name
            );
        }
    }
}
