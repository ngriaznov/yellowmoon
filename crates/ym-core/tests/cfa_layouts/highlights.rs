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
    if m.plane_colors.len() == 3 {
        return G0.iter().map(|g| 1.0 / g).collect();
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
        row[3] = 1.0 / f64::from(G0[r]);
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

/// A neutral ramp through the clip points of every plane stays neutral and on the ramp. R5 gives one
/// estimate to a cell, so the rebuilt planes climb in a staircase with the cell's period (as R5 does
/// on Bayer with its 2 by 2 cells), and method G filters across it. Measured with the companded
/// demosaic of DN-16: a pixel within 4.2 ramp steps of the ramp, neighbours at most 6.2 steps up
/// and 1.2 down, and the three channels within 3.3 % of each other (the one column where the first
/// plane of CYGM clips; 7 % with the switch off). A step here is 1 % of the clip level or less.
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
            // The bound of this new test, not an old gate: 3.3 % at the one column where the first
            // plane of CYGM clips, under 1.7 % everywhere else.
            assert!(spread(p) < 0.035, "{} x {x}: {p:?}", l.name);
            for (v, before) in p.into_iter().zip(last) {
                assert!((v - truth).abs() < 4.5 * step, "{} x {x}: {p:?}", l.name);
                let rise = (v - before) / step;
                assert!((-2.0..7.0).contains(&rise), "{} x {x}: {rise}", l.name);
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
