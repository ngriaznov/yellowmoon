//! Method A on the device against the CPU, by region of the frame: the two differ no more in the 8 px
//! bands along the four frame borders than inside (DN-15c). The F550EXR file of `docs/38` section 36.7 had
//! its device differences crowd at the top and right borders; they were single clusters of flipped hard
//! thresholds (top: one band of the picture 830 px wide; right: one 15 by 12 px corner), not a border fault.
//! This test holds the generic claim on synthetic frames whose sizes are no multiple of the block, the step or
//! the tile: noise at every border, radii 0 to 2, and a border band's share of samples over 1e-4 at most four
//! times the interior's (plus a count of 8, so one flipped decision cannot fail it).
mod common;
#[path = "denoise_common/mod.rs"]
mod denoise_common;

use common::{TestGpu, gpus};
use ym_gpu::cpu::detail::NoiseReduction;
use ym_gpu::cpu::frame_denoise::{DenoiseMethod, FrameDenoise};
use ym_gpu::cpu::{RgbImage, synth};
use ym_gpu::device::{GpuContext, GpuError, StorageMode};
use ym_gpu::kernels::bm_dct::frame_denoise;
use ym_gpu::queue::{JobSpec, Priority};
use ym_noise::model::NoiseModel;

const GAINS: [f32; 3] = [1.9, 1.0, 1.5];

fn model_scene(w: usize, h: usize, seed: u64, a: f64, b: f64) -> RgbImage {
    let mut img = synth::natural(w, h, seed);
    let n = img.plane_len();
    let mut rng = synth::Rng::new(seed.wrapping_add(91));
    for (c, &g) in GAINS.iter().enumerate() {
        let g = f64::from(g);
        for v in &mut img.data[c * n..(c + 1) * n] {
            let y = 0.5 * f64::from(*v) * f64::from(*v) * g;
            let sd = (g * a * y + g * g * b).max(0.0).sqrt();
            *v = (y + sd * f64::from(rng.gaussian())) as f32;
        }
    }
    img
}

fn on_device<R: Send + 'static>(
    dev: &TestGpu,
    job: impl FnOnce(&GpuContext) -> Result<R, GpuError> + Send + 'static,
) -> R {
    dev.gpu
        .run(JobSpec::new(Priority::Viewport), move |ctx, _| job(ctx))
        .expect("job")
}

#[test]
fn borders_differ_no_more_than_the_interior() {
    let Some(dev) = gpus().iter().find(|d| d.mode == StorageMode::F32) else {
        return;
    };
    let (iso, a, b) = (6400.0f32, 2e-3, 2e-6);
    let nr = NoiseReduction::auto(iso);
    for (w, h) in [(251usize, 187usize), (203, 157)] {
        for radius in 0..3usize {
            // left, right, top, bottom bands of 8 px, interior: samples over 1e-4, samples
            let mut cnt = [0usize; 5];
            let mut area = [0usize; 5];
            for seed in 0..2u64 {
                let img = model_scene(w, h, 500 + seed, a, b);
                let fd = FrameDenoise {
                    radius,
                    ..FrameDenoise::resolve(
                        DenoiseMethod::BmDct,
                        &nr,
                        iso,
                        &NoiseModel::new(a, b),
                        GAINS,
                    )
                    .expect("method A")
                };
                let want = fd.apply(&img);
                let im = img.clone();
                let got = on_device(dev, move |ctx| frame_denoise(ctx, &im, &fd));
                let n = w * h;
                for c in 0..3 {
                    for y in 0..h {
                        for x in 0..w {
                            let i = c * n + y * w + x;
                            let bad = (got.data[i] - want.data[i]).abs() > 1e-4;
                            let regs = [x < 8, x >= w - 8, y < 8, y >= h - 8];
                            for (k, &r) in regs.iter().enumerate() {
                                if r {
                                    area[k] += 1;
                                    cnt[k] += usize::from(bad);
                                }
                            }
                            if !regs.contains(&true) {
                                area[4] += 1;
                                cnt[4] += usize::from(bad);
                            }
                        }
                    }
                }
            }
            let rate = |k: usize| cnt[k] as f64 / area[k] as f64;
            for (k, name) in ["left", "right", "top", "bottom"].iter().enumerate() {
                eprintln!(
                    "[DN-15c] {w}x{h} R{radius} {name}: {}/{} (interior {}/{})",
                    cnt[k], area[k], cnt[4], area[4]
                );
                assert!(
                    cnt[k] <= 8 || rate(k) <= 4.0 * rate(4),
                    "{w}x{h} R{radius}: the {name} border differs more than the interior"
                );
            }
        }
    }
}
