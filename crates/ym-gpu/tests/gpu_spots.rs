//! Show spots on the device against its CPU reference (`docs/37-object-removal.md` section 2.6, `ym_color::spots`).
//!
//! | Case | Asserted | Gate |
//! |---|---|---|
//! | a textured LogC4 picture with specks, a slanted letterbox, `sigma` 3 and 11 | the device's grey code against the reference's `shown`, per pixel | within one code of 255 on at least 99.9 % of the pixels, never more than 2 |
//! | the same, a core cut out of the frame with the reach round it | the core's pixels equal the whole frame's, bit for bit | exact |
//! | a flat picture | mid grey (127 or 128, the rounding of a value at 0.5) everywhere inside | exact |
//!
//! The device is the lavapipe software Vulkan adapter in CI (`WGPU_BACKEND=vulkan`, `YM_REQUIRE_GPU=1`).

mod common;

use common::{Rng, TestGpu, gpus};
use ym_color::spots::{Core, SpotsFrame, quantise, radius_px, shown_plane};
use ym_gpu::cpu::Placement;
use ym_gpu::device::StorageMode;
use ym_gpu::image::GpuImage;
use ym_gpu::kernels::spots::encode_spots;
use ym_gpu::pool::PooledBuffer;
use ym_gpu::queue::{JobSpec, Priority};
use ym_gpu::stream::PassList;

fn f32_devices() -> impl Iterator<Item = &'static TestGpu> {
    gpus().iter().filter(|d| d.mode == StorageMode::F32)
}

/// A LogC4-looking picture: smooth texture, noise and specks about three Thresholds deep, and a slanted letterbox.
fn picture(w: usize, h: usize, seed: u64) -> (Vec<f32>, Vec<u8>) {
    let mut rng = Rng(seed);
    let mut rgb = vec![0.0f32; 3 * w * h];
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f64 / w as f64, y as f64 / h as f64);
            let base =
                0.38 + 0.12 * (fx * 7.0).sin() * (fy * 3.0).cos() + 0.004 * rng.range(-1.0, 1.0);
            let speck = if (x * 7 + y * 13) % 211 == 0 {
                -0.02
            } else if (x * 5 + y * 3) % 307 == 0 {
                0.02
            } else {
                0.0
            };
            let v = (base + speck) as f32;
            let i = y * w + x;
            rgb[3 * i] = v;
            rgb[3 * i + 1] = v * 0.95 + 0.01;
            rgb[3 * i + 2] = v * 0.9 + 0.02;
        }
    }
    let outside: Vec<u8> = (0..w * h)
        .map(|i| u8::from((i % w) + 2 * (i / w) > w + h))
        .collect();
    (rgb, outside)
}

/// The device's RGBA8 words for the core of `rgb` as grey codes, `None` outside the photo.
fn device_codes(
    dev: &TestGpu,
    (w, h): (usize, usize),
    rgb: &[f32],
    outside: Option<&[u8]>,
    core: Core,
    sigma: f64,
    t: f64,
) -> Vec<Option<u8>> {
    // Planar: the three planes, then the letterbox flag when there is one.
    let n = w * h;
    let mut data = vec![0.0f32; 3 * n];
    for i in 0..n {
        for c in 0..3 {
            data[c * n + i] = rgb[3 * i + c];
        }
    }
    let planes = if let Some(o) = outside {
        data.extend(o.iter().map(|&v| f32::from(v)));
        4
    } else {
        3
    };
    let bytes = dev
        .gpu
        .run(JobSpec::new(Priority::Viewport), move |ctx, _| {
            let picture = GpuImage::upload(
                ctx,
                "spots picture",
                w,
                h,
                planes,
                &data,
                Placement::whole(w, h),
            )?;
            let mut passes = PassList::new(ctx, "spots");
            let dst = passes.keep(ctx.pool().acquire(
                "spots rgba8",
                (core.w * core.h * 4) as u64,
                ym_gpu::image::IMAGE_USAGE,
            )?);
            encode_spots(
                ctx,
                &mut passes,
                &picture,
                core,
                sigma,
                t,
                [10, 20, 30],
                &dst,
            )?;
            let read = passes.read(&dst, 0, (core.w * core.h * 4) as u64)?;
            let mut done = passes.submit()?.finish()?;
            let _: &PooledBuffer = &dst;
            Ok(done.take(read))
        })
        .expect("spots");
    bytes
        .chunks_exact(4)
        .map(|p| {
            if p[..3] == [10, 20, 30] {
                None
            } else {
                assert!(p[0] == p[1] && p[1] == p[2] && p[3] == 255, "{p:?}");
                Some(p[0])
            }
        })
        .collect()
}

fn reference(frame: &SpotsFrame<'_>, core: Core, sigma: f64, t: f64) -> Vec<Option<u8>> {
    let shown = shown_plane(frame, core, sigma, t);
    (0..core.w * core.h)
        .map(|k| {
            let (x, y) = (core.x + k % core.w, core.y + k / core.w);
            let out = frame.outside.is_some_and(|o| o[y * frame.width + x] != 0);
            (!out).then(|| quantise(shown[k]))
        })
        .collect()
}

#[test]
fn the_device_grey_is_the_references_to_within_a_code() {
    let (w, h) = (97, 61);
    let (rgb, outside) = picture(w, h, 0x5107);
    for sigma in [3.0, 11.0] {
        let frame = SpotsFrame {
            width: w,
            height: h,
            rgb: &rgb,
            outside: Some(&outside),
        };
        let core = Core { x: 0, y: 0, w, h };
        let want = reference(&frame, core, sigma, 0.0065);
        let mut seen = false;
        for dev in f32_devices() {
            seen = true;
            let got = device_codes(dev, (w, h), &rgb, Some(&outside), core, sigma, 0.0065);
            let (mut off, mut worst, mut specks) = (0usize, 0i32, 0usize);
            for (g, r) in got.iter().zip(&want) {
                match (g, r) {
                    (Some(g), Some(r)) => {
                        let d = (i32::from(*g) - i32::from(*r)).abs();
                        worst = worst.max(d);
                        off += usize::from(d > 0);
                        specks += usize::from(*r < 40 || *r > 215);
                    }
                    (None, None) => {}
                    other => panic!("the paper differs: {other:?}"),
                }
            }
            eprintln!(
                "[gpu_spots] sigma {sigma}: {off} of {} pixels differ, worst {worst} codes, {specks} stretched pixels",
                got.len()
            );
            assert!(specks > 10, "the picture has specks the view stretches");
            assert!(worst <= 2, "worst {worst}");
            assert!(
                off * 1000 <= got.len(),
                "{off} of {} pixels differ",
                got.len()
            );
        }
        if !seen {
            eprintln!("[gpu_spots] no f32 device here");
        }
    }
}

#[test]
fn a_core_with_the_reach_round_it_is_the_whole_frames_on_the_device() {
    let (w, h) = (97, 61);
    let (rgb, outside) = picture(w, h, 0x77);
    let sigma = 3.0;
    let r = radius_px(sigma);
    let (tx, ty, tw, th) = (30usize, 20usize, 25usize, 18usize);
    let (x0, y0) = (tx - r, ty - r);
    let (x1, y1) = ((tx + tw + r).min(w), (ty + th + r).min(h));
    let (fw, fh) = (x1 - x0, y1 - y0);
    let mut trgb = Vec::new();
    let mut tout = Vec::new();
    for y in y0..y1 {
        for x in x0..x1 {
            let i = y * w + x;
            trgb.extend_from_slice(&rgb[3 * i..3 * i + 3]);
            tout.push(outside[i]);
        }
    }
    for dev in f32_devices() {
        let whole = device_codes(
            dev,
            (w, h),
            &rgb,
            Some(&outside),
            Core { x: 0, y: 0, w, h },
            sigma,
            0.0065,
        );
        let tile = device_codes(
            dev,
            (fw, fh),
            &trgb,
            Some(&tout),
            Core {
                x: tx - x0,
                y: ty - y0,
                w: tw,
                h: th,
            },
            sigma,
            0.0065,
        );
        for y in 0..th {
            for x in 0..tw {
                assert_eq!(tile[y * tw + x], whole[(ty + y) * w + tx + x], "({x}, {y})");
            }
        }
    }
}

#[test]
fn a_flat_picture_is_mid_grey_on_the_device() {
    let (w, h) = (40, 30);
    let rgb = vec![0.4f32; 3 * w * h];
    for dev in f32_devices() {
        let got = device_codes(
            dev,
            (w, h),
            &rgb,
            None,
            Core { x: 0, y: 0, w, h },
            4.0,
            0.0065,
        );
        assert!(
            got.iter().all(|c| matches!(c, Some(127 | 128))),
            "{:?}",
            &got[..4]
        );
    }
}
