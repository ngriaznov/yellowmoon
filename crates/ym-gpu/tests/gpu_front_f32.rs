//! The raw front for samples that are `f32` in file units (floating-point and wide-integer DNGs,
//! `docs/38` section 32): the prep pass (R1, R3, R4, clip bits) and the sigma plane on the device
//! against the CPU stages, on a range scene (black 0, white 1, values from 2^-20 to 16 times white,
//! negatives, exact zeros) and on a natural scene with uneven levels in file units; and the slab cut.
//!
//! What is asserted, and what was measured on lavapipe:
//!
//! | Case | Asserted | Measured |
//! |---|---|---|
//! | prep on the range scene, 4 CFA phases, rectangles at odd origins | bit-identical to the CPU, clip bits identical | see the printout |
//! | prep on a natural scene with uneven fractional levels | bit-identical, clip bits identical | see the printout |
//! | prep with a vignetting profile | at most [`VIGNETTE_BOUND`] | see the printout |
//! | the sigma plane, range scene and natural scene | relative at most [`SIGMA_BOUND`] | see the printout |
//! | two, three and four slabs of the same samples; five | bit-identical to one; refused | 0 differing |
//! | the samples read back | the bits uploaded | 0 differing |

mod common;
#[path = "front_common/mod.rs"]
mod front_common;

use common::exact::assert_bit_equal;
use common::{TestGpu, gpus};
use front_common::{
    compare_scaled, crop, noise_model, on_device, ref_sigma_params, vignette_profile,
};
use ym_gpu::cpu::normalize::{self, Levels};
use ym_gpu::cpu::{Cfa, Rect, gains, synth, vignette};
use ym_gpu::device::StorageMode;
use ym_gpu::kernels::prep::{self, DeviceRaw, MAX_SLAB_SAMPLES, PrepParams, VignetteTable};
use ym_gpu::kernels::sigma;

const GAINS: [f32; 3] = [2.0, 1.0, 1.6];
const G0: [f32; 3] = [2.0, 1.0, 1.6];
/// As in `gpu_front.rs`: one ulp of the vignette gain.
const VIGNETTE_BOUND: f32 = 1.2e-7;
/// As in `gpu_reduced.rs`.
const SIGMA_BOUND: f32 = 5e-7;

fn f32_device() -> Option<&'static TestGpu> {
    gpus().iter().find(|d| d.mode == StorageMode::F32)
}

/// A float raw scene.
#[derive(Clone)]
struct FloatScene {
    width: usize,
    height: usize,
    cfa: Cfa,
    data: Vec<f32>,
}

impl FloatScene {
    /// Values from 2^-20 to 16 (exponent uniform), a quarter of them negative, with exact zeros, the
    /// white level and values just below and above the clip fraction. Levels: black 0, white 1.
    fn range(width: usize, height: usize, cfa: Cfa, seed: u64) -> FloatScene {
        let mut rng = synth::Rng::new(seed);
        let mut data: Vec<f32> = (0..width * height)
            .map(|_| {
                let e = rng.range(-20.0, 4.0);
                let m = e.exp2();
                if rng.next_u64().is_multiple_of(4) {
                    -m * 0.05
                } else {
                    m
                }
            })
            .collect();
        let specials = [
            0.0,
            1.0,
            0.995,
            0.994_999,
            16.0,
            2.0f32.powi(-20),
            2.0f32.powi(-18),
        ];
        for (i, v) in specials.iter().enumerate() {
            if i < data.len() {
                data[i] = *v;
            }
        }
        FloatScene {
            width,
            height,
            cfa,
            data,
        }
    }

    /// Natural content in file units with fractional uneven levels.
    fn natural(width: usize, height: usize, cfa: Cfa, seed: u64, levels: &Levels) -> FloatScene {
        let img = synth::natural(width, height, seed);
        let m = synth::mosaic_from_rgb(&img, cfa);
        let mut rng = synth::Rng::new(seed + 5);
        let data = m
            .data
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let p = ((i / width) & 1) * 2 + ((i % width) & 1);
                let range = levels.white[p] - levels.black[p];
                levels.black[p] + (v * 1.3 + 0.004 * rng.gaussian()) * range
            })
            .collect();
        FloatScene {
            width,
            height,
            cfa,
            data,
        }
    }
}

fn range_levels() -> Levels {
    Levels::uniform(0.0, 1.0)
}

fn fractional_levels() -> Levels {
    Levels {
        black: [100.25, 102.5, 101.125, 99.75],
        white: [16383.0, 16000.5, 16100.0, 15900.25],
    }
}

fn params(levels: &Levels, vig: bool) -> PrepParams {
    PrepParams {
        levels: *levels,
        gains: GAINS,
        apply_gains: true,
        vignette: vig.then(|| VignetteTable::from_profile(&vignette_profile()).expect("table")),
    }
}

fn run_prep(
    dev: &TestGpu,
    s: &FloatScene,
    levels: Levels,
    vig: bool,
    rect: Rect,
    slab: usize,
) -> (Vec<f32>, Vec<u8>) {
    let s = s.clone();
    on_device(dev, move |ctx| {
        let raw =
            DeviceRaw::upload_in_slabs(ctx, "f32", s.width, s.height, s.cfa, &s.data, None, slab)?;
        let (m, mask) = prep::prep(ctx, &raw, rect, &params(&levels, vig), true)?;
        Ok((m, mask.expect("mask")))
    })
}

fn cpu_front(s: &FloatScene, levels: &Levels, vig: bool) -> (Vec<f32>, Vec<u8>) {
    let (mut m, mask) =
        normalize::normalize(&s.data, s.width, s.height, s.cfa, levels, None).expect("normalize");
    if vig {
        vignette::apply_vignette(&mut m, &vignette_profile());
    }
    gains::apply_gains(&mut m, GAINS);
    (m.data, mask.data)
}

fn rect_mask(mask: &[u8], w: usize, rect: Rect) -> Vec<u8> {
    (rect.y..rect.y1())
        .flat_map(|y| (rect.x..rect.x1()).map(move |x| (x, y)))
        .map(|(x, y)| mask[y * w + x])
        .collect()
}

fn rects(w: usize, h: usize) -> Vec<Rect> {
    vec![
        Rect::whole(w, h),
        Rect::new(1, 1, w - 2, h - 2),
        Rect::new(
            (w / 2) | 1,
            (h / 3) | 1,
            w - ((w / 2) | 1),
            (h - h / 3).max(1) - 1,
        ),
    ]
}

#[test]
fn prep_on_the_range_scene_has_the_cpus_bits() {
    let Some(dev) = f32_device() else { return };
    let mut n = 0;
    for (i, cfa) in Cfa::ALL.into_iter().enumerate() {
        for (w, h) in [(64, 48), (67, 53), (5, 7)] {
            let s = FloatScene::range(w, h, cfa, 40 + i as u64);
            let levels = range_levels();
            let (cpu, cpu_mask) = cpu_front(&s, &levels, false);
            for rect in rects(w, h) {
                if rect.is_empty() || rect.x1() > w || rect.y1() > h {
                    continue;
                }
                let (gpu, mask) = run_prep(dev, &s, levels, false, rect, MAX_SLAB_SAMPLES);
                assert_bit_equal(
                    &format!("range {} {w}x{h} {rect:?}", cfa.name()),
                    &gpu,
                    &crop(&cpu, w, rect),
                );
                assert_eq!(
                    mask,
                    rect_mask(&cpu_mask, w, rect),
                    "clip bits {} {w}x{h}",
                    cfa.name()
                );
                n += 1;
            }
        }
    }
    eprintln!("[f32 front] range scene: {n} runs bit-identical to the CPU, clip bits identical");
}

#[test]
fn prep_on_a_natural_scene_with_fractional_levels_has_the_cpus_bits() {
    let Some(dev) = f32_device() else { return };
    let levels = fractional_levels();
    let mut n = 0;
    for (i, cfa) in Cfa::ALL.into_iter().enumerate() {
        for (w, h) in [(64, 48), (67, 53)] {
            let s = FloatScene::natural(w, h, cfa, 9 + i as u64, &levels);
            let (cpu, cpu_mask) = cpu_front(&s, &levels, false);
            for rect in rects(w, h) {
                let (gpu, mask) = run_prep(dev, &s, levels, false, rect, MAX_SLAB_SAMPLES);
                assert_bit_equal(
                    &format!("natural {} {w}x{h} {rect:?}", cfa.name()),
                    &gpu,
                    &crop(&cpu, w, rect),
                );
                assert_eq!(mask, rect_mask(&cpu_mask, w, rect));
                n += 1;
            }
        }
    }
    eprintln!("[f32 front] natural scene: {n} runs bit-identical to the CPU, clip bits identical");
}

#[test]
fn prep_with_the_profile_is_within_the_vignette_bound() {
    let Some(dev) = f32_device() else { return };
    let mut worst = 0.0f32;
    for (scene, levels) in [
        (FloatScene::range(67, 53, Cfa::RGGB, 3), range_levels()),
        (
            FloatScene::natural(67, 53, Cfa::GBRG, 4, &fractional_levels()),
            fractional_levels(),
        ),
    ] {
        let (cpu, _) = cpu_front(&scene, &levels, true);
        let rect = Rect::whole(scene.width, scene.height);
        let (gpu, _) = run_prep(dev, &scene, levels, true, rect, MAX_SLAB_SAMPLES);
        worst = worst.max(compare_scaled(&gpu, &cpu).0);
    }
    eprintln!("[f32 front] prep with the profile: worst {worst:e}");
    assert!(worst <= VIGNETTE_BOUND, "{worst:e}");
}

#[test]
fn a_tiny_value_survives_and_a_huge_one_passes() {
    let Some(dev) = f32_device() else { return };
    let s = FloatScene::range(16, 16, Cfa::RGGB, 1);
    let levels = Levels::uniform(0.0, 1.0);
    let (gpu, mask) = run_prep(
        dev,
        &s,
        levels,
        false,
        Rect::whole(16, 16),
        MAX_SLAB_SAMPLES,
    );
    // First row: x 4 is 16.0 (an R position), x 5 is 2^-20 (G), x 6 is 2^-18 (R).
    assert_eq!(gpu[5], 2.0f32.powi(-20) * GAINS[1]);
    assert_eq!(gpu[6], 2.0f32.powi(-18) * GAINS[0]);
    assert_eq!(gpu[4], 16.0 * GAINS[0]);
    // 0.995 is clipped, the value just below it is not, white and 16 are.
    assert_eq!(mask[2], 1);
    assert_eq!(mask[3], 0);
    assert_eq!(mask[1], 1);
    assert_eq!(mask[4], 1);
    assert_eq!(mask[0], 0);
}

fn run_sigma(dev: &TestGpu, s: &FloatScene, levels: Levels) -> Vec<f32> {
    let model = noise_model();
    let g0_pos: [f32; 4] = std::array::from_fn(|p| G0[s.cfa.color_at(p & 1, p >> 1).plane()]);
    let sp = ym_noise::sigma_map::SigmaParams::new(&model, g0_pos);
    let s = s.clone();
    on_device(dev, move |ctx| {
        let raw = DeviceRaw::upload(ctx, "f32", s.width, s.height, s.cfa, &s.data, None)?;
        sigma::sigma_plane(ctx, &raw, &levels, &sp)
    })
}

/// `ym-core`'s `sigma_plane` for float samples: R1 and R4 over the frame, `sigma_quad` on the halves.
fn ref_sigma(s: &FloatScene, levels: &Levels) -> Vec<f32> {
    use ym_noise::sigma_map::{HalfPlanes, QstepMap, sigma_quad};
    let (hw, hh) = (s.width / 2, s.height / 2);
    let (mut m, _) =
        normalize::normalize(&s.data, s.width, s.height, s.cfa, levels, None).expect("normalize");
    gains::apply_gains(&mut m, G0);
    let scene = front_common::RawScene {
        width: s.width,
        height: s.height,
        cfa: s.cfa,
        data: Vec::new(),
        qstep: None,
    };
    let sp = ref_sigma_params(&scene, G0, &noise_model());
    let mut planes = vec![0.0f32; 4 * hw * hh];
    for p in 0..4usize {
        let (px, py) = (p & 1, p >> 1);
        for j in 0..hh {
            for i in 0..hw {
                planes[(p * hh + j) * hw + i] = m.data[(2 * j + py) * s.width + 2 * i + px];
            }
        }
    }
    let mut out = vec![0.0f32; hw * hh];
    sigma_quad(
        &sp,
        &HalfPlanes {
            data: &planes,
            width: hw,
            height: hh,
        },
        QstepMap::None,
        None,
        &mut out,
    )
    .expect("sigma");
    out
}

#[test]
fn the_sigma_plane_matches_the_cpu() {
    let Some(dev) = f32_device() else { return };
    let mut worst = (0.0f32, String::new());
    for (n, cfa) in Cfa::ALL.into_iter().enumerate() {
        for (w, h) in [(96, 64), (131, 77), (33, 41)] {
            for (s, levels) in [
                (FloatScene::range(w, h, cfa, 60 + n as u64), range_levels()),
                (
                    FloatScene::natural(w, h, cfa, 70 + n as u64, &fractional_levels()),
                    fractional_levels(),
                ),
            ] {
                let want = ref_sigma(&s, &levels);
                let got = run_sigma(dev, &s, levels);
                assert_eq!(got.len(), want.len());
                for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
                    let d = if a == b {
                        0.0
                    } else {
                        (a - b).abs() / b.abs().max(1e-6)
                    };
                    if d.is_nan() || d > worst.0 {
                        worst = (d, format!("{} {w}x{h} cell {i}", cfa.name()));
                    }
                }
            }
        }
    }
    eprintln!(
        "[f32 front] sigma plane: worst relative difference {:e} ({})",
        worst.0, worst.1
    );
    assert!(worst.0 <= SIGMA_BOUND, "{:e} {}", worst.0, worst.1);
}

#[test]
fn slabs_give_the_bits_of_one() {
    let Some(dev) = f32_device() else { return };
    let levels = fractional_levels();
    let (w, h) = (67usize, 90usize);
    let s = FloatScene::natural(w, h, Cfa::GBRG, 33, &levels);
    let rect = Rect::whole(w, h);
    let (one, one_mask) = run_prep(dev, &s, levels, true, rect, MAX_SLAB_SAMPLES);
    // A slab holds `max_slab_samples / 2` floats. Cuts that fall inside rows (0.37 of a row), in
    // two, three and four slabs.
    for per_slab in [w * h / 2 + 11, w * h / 3 + 5, w * h / 4 + 3] {
        let (split, mask) = run_prep(dev, &s, levels, true, rect, 2 * per_slab);
        assert_bit_equal(&format!("{per_slab} floats a slab"), &split, &one);
        assert_eq!(mask, one_mask);
        let s2 = s.clone();
        let (count, back) = on_device(dev, move |ctx| {
            let raw = DeviceRaw::upload_in_slabs(
                ctx,
                "r",
                s2.width,
                s2.height,
                s2.cfa,
                &s2.data,
                None,
                2 * per_slab,
            )?;
            Ok((raw.slab_count(), raw.read_f32(ctx)?))
        });
        assert!((2..=4).contains(&count), "{count} slabs");
        assert_eq!(
            back.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            s.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        // The sigma plane reads across the cuts too.
        let split_sigma = {
            let s3 = s.clone();
            let model = noise_model();
            let g0_pos: [f32; 4] =
                std::array::from_fn(|p| G0[s3.cfa.color_at(p & 1, p >> 1).plane()]);
            let sp = ym_noise::sigma_map::SigmaParams::new(&model, g0_pos);
            on_device(dev, move |ctx| {
                let raw = DeviceRaw::upload_in_slabs(
                    ctx,
                    "r",
                    s3.width,
                    s3.height,
                    s3.cfa,
                    &s3.data,
                    None,
                    2 * per_slab,
                )?;
                sigma::sigma_plane(ctx, &raw, &levels, &sp)
            })
        };
        assert_bit_equal(
            "sigma across slabs",
            &split_sigma,
            &run_sigma(dev, &s, levels),
        );
    }
    // Five slabs are refused.
    let per_slab = w * h / 5 - 1;
    let s2 = s.clone();
    let refused = on_device(dev, move |ctx| {
        Ok(DeviceRaw::upload_in_slabs(
            ctx,
            "r",
            s2.width,
            s2.height,
            s2.cfa,
            &s2.data,
            None,
            2 * per_slab,
        )
        .is_err())
    });
    assert!(refused, "five slabs are not supported");
    eprintln!("[f32 front] 2, 3 and 4 slabs: bit-identical to one slab; 5 refused");
}

/// The public HDRMerge float files (`testdata/dng/Canon`, `tools/fetch`), when present: the
/// uncompressed 32-bit one, 23.4 million samples (94 MB on the device), through the prep pass and the
/// sigma plane against the CPU.
#[test]
fn a_public_float_file_has_the_cpus_bits_on_the_device() {
    use ym_raw::layout::{CfaColor, Layout};
    let Some(dev) = f32_device() else { return };
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/dng/Canon");
    let path = root.join("hdrmerge-bayer-fp32-uncompressed.dng");
    if !path.exists() {
        eprintln!(
            "[f32 front] {} is not there, the public-file test is skipped",
            path.display()
        );
        return;
    }
    let raw = ym_raw::decode::decode(&path).expect("decodes");
    let data = raw.data.as_f32().expect("float samples");
    let Layout::Bayer { pattern, .. } = &raw.layout else {
        panic!("a Bayer file")
    };
    let c = |x: usize, y: usize| match pattern.color_at(x, y) {
        CfaColor::Red => ym_gpu::cpu::CfaColor::Red,
        CfaColor::Green => ym_gpu::cpu::CfaColor::Green,
        CfaColor::Blue => ym_gpu::cpu::CfaColor::Blue,
    };
    let cfa = Cfa::new([[c(0, 0), c(1, 0)], [c(0, 1), c(1, 1)]]);
    let levels = Levels {
        black: raw.black,
        white: raw.white,
    };
    let (w, h) = (data.width, data.height);
    let scene = FloatScene {
        width: w,
        height: h,
        cfa,
        data: data.data.clone(),
    };
    let (cpu, cpu_mask) = cpu_front(&scene, &levels, false);
    let rects = [
        Rect::whole(w, h),
        Rect::new(w / 2 - 301, h / 2 - 201, 602, 402),
        Rect::new(w - 513, h - 257, 513, 257),
    ];
    for rect in rects {
        let (gpu, mask) = run_prep(dev, &scene, levels, false, rect, MAX_SLAB_SAMPLES);
        assert_bit_equal(&format!("public file {rect:?}"), &gpu, &crop(&cpu, w, rect));
        assert_eq!(mask, rect_mask(&cpu_mask, w, rect), "clip bits {rect:?}");
    }
    // Sigma: a 1024 x 768 crop at an even origin (the plane of the whole file is 5.8 million cells).
    let (cx, cy, cw, ch) = ((w / 2) & !1, (h / 2) & !1, 1024usize, 768usize);
    let crop_data: Vec<f32> = (cy..cy + ch)
        .flat_map(|y| scene.data[y * w + cx..y * w + cx + cw].to_vec())
        .collect();
    let part = FloatScene {
        width: cw,
        height: ch,
        cfa,
        data: crop_data,
    };
    let want = ref_sigma(&part, &levels);
    let got = run_sigma(dev, &part, levels);
    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| {
            if a == b {
                0.0
            } else {
                (a - b).abs() / b.abs().max(1e-6)
            }
        })
        .fold(0.0f32, f32::max);
    eprintln!(
        "[f32 front] public fp32 file {w} x {h}: prep bit-identical on 3 rectangles, sigma worst {worst:e}"
    );
    assert!(worst <= SIGMA_BOUND, "{worst:e}");
}
