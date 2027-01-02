//! The sampler on the device under a perspective correction (`docs/40-perspective.md`, gate PC-G4)
//! against the CPU port, on the grids the renderer makes: random corrections (both angles to 30 degrees,
//! Amount, Aspect), Straighten to 45, every orientation and quarter turn, with and without the lens's bend,
//! zooms from 0.02 to 4, windows and tiles. The bounds are the sampler's own (`ym-gpu`'s `gpu_sampler`),
//! the inside mask is the CPU's bit for bit and a tile is the whole frame bit for bit.
//!
//! Needs `WGPU_BACKEND=vulkan` and Mesa lavapipe; `YM_REQUIRE_GPU=1` makes their absence a failure.

// Test arithmetic on small synthetic pictures.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

use ym_core::pipeline::geometry::{Affine, Geometry};
use ym_core::pipeline::perspective::{Correction, focal_in_diagonals};
use ym_core::settings::NormRect;
use ym_gpu::cpu::RgbImage;
use ym_gpu::cpu::sampler::{Kernel, Sampled, SamplerGrid, SamplerWarp, sample_to_camera};
use ym_gpu::device::{Gpu, GpuConfig, GpuError, gpu_required_by_env};
use ym_gpu::image::GpuImage;
use ym_gpu::kernels::sampler::{encode_sample_at, sample};
use ym_gpu::queue::{JobSpec, Priority};
use ym_gpu::stream::PassList;

/// The sampler's bound on a software adapter (`gpu_sampler::VALUE_BOUND`).
const VALUE_BOUND: f64 = 1.2e-6;
/// The same on a hardware adapter (`gpu_sampler::VALUE_BOUND_HARDWARE`).
const VALUE_BOUND_HARDWARE: f64 = 5e-6;
/// With the bend on a photo of 50 MP and more: the bend's own rounding grows with the half-diagonal, and
/// `gpu_sampler` gives it this bound at 50 MP (`WARP_FAR_CORNER_BOUND`, and on hardware).
const WARP_LARGE_BOUND: f64 = 1e-5;
const WARP_LARGE_BOUND_HARDWARE: f64 = 2e-5;
/// Photo-frame positions (planes 4 and 5, fractions of the photo) against the CPU's. The first measured
/// maximum on lavapipe is recorded in `docs/17` section 11; the bound is twice it and is never loosened.
const PHOTO_BOUND: f64 = 4.5e-7;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn between(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[((self.next() * from.len() as f64) as usize).min(from.len() - 1)]
    }
}

fn device() -> Option<Gpu> {
    match Gpu::start(GpuConfig {
        poison: true,
        ..GpuConfig::default()
    }) {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            assert!(!gpu_required_by_env(), "no GPU adapter: {e}");
            eprintln!("skipped: {e}");
            None
        }
    }
}

fn run<R: Send + 'static>(
    gpu: &Gpu,
    job: impl FnOnce(&ym_gpu::device::GpuContext) -> Result<R, GpuError> + Send + 'static,
) -> R {
    gpu.run(JobSpec::new(Priority::Viewport), move |ctx, _| job(ctx))
        .expect("GPU job")
}

fn bend() -> SamplerWarp {
    SamplerWarp::new(
        [-0.0402, -0.0494, 0.0069, 0.0128, 0.0329],
        [-0.1157, -0.0196, 0.0294, 0.0297, -0.0529],
        -0.02,
        0.01,
        1.06,
        3,
    )
}

/// A random corrected geometry, the case number choosing the orientation, the turns and the bend.
fn any_geometry(rng: &mut Lcg, case: usize) -> Geometry {
    let mut g = Geometry::camera_only(1 + (case % 8) as u16);
    g.quarter_turns = (case / 8 % 4) as u8;
    g.angle_deg = if case.is_multiple_of(11) {
        0.0
    } else {
        rng.between(-45.0, 45.0)
    };
    let (x, y) = (rng.between(0.0, 0.4), rng.between(0.0, 0.4));
    if !case.is_multiple_of(3) {
        g.crop = NormRect {
            x,
            y,
            width: rng.between(0.3, 1.0 - x),
            height: rng.between(0.3, 1.0 - y),
        };
    }
    let f35 = rng.pick(&[14.0, 24.0, 35.0, 50.0, 85.0, 135.0, 200.0]);
    g.with_correction(Some(Correction::new(
        rng.between(-30.0, 30.0),
        rng.between(-30.0, 30.0),
        rng.between(0.0, 120.0),
        rng.between(-50.0, 50.0),
        focal_in_diagonals(f35, (3, 2), (3, 2)),
    )))
    .with_warp((case % 2 == 1).then(bend))
}

/// The pixel `(x, y)` of a photo: a smooth field with gradients of the order of the other sampler tests and
/// noise, a function of the absolute position so that every window of it agrees.
fn photo(x: usize, y: usize, w: usize, h: usize) -> [f32; 3] {
    let noise = |c: u64| {
        let mut v = (x as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add((y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f))
            .wrapping_add(c.wrapping_mul(0x1656_67b1_9e37_79f9));
        v ^= v >> 29;
        v = v.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        v ^= v >> 32;
        0.02 * ((v >> 40) as f64 / (1u64 << 24) as f64 * 2.0 - 1.0)
    };
    let (fx, fy) = (x as f64 / w as f64, y as f64 / h as f64);
    [
        (0.5 + 0.35 * (fx * 7.0).sin() * (fy * 3.0).cos() + noise(0)) as f32,
        (0.2 + 0.6 * fx * fy + noise(1)) as f32,
        (0.9 - 0.5 * fx + 0.2 * (fy * 11.0).sin() + noise(2)) as f32,
    ]
}

/// The window of the photo a sampling of the output rectangle reads, as the pipeline takes it (3 px for
/// the filters), and its origin.
fn source_window(
    grid: &SamplerGrid,
    off: (usize, usize),
    w: usize,
    h: usize,
) -> Option<(RgbImage, (usize, usize))> {
    let (bw, bh) = (grid.buffer.0 as usize, grid.buffer.1 as usize);
    let (x0, y0, x1, y1) = grid.source_bounds(off.0, off.1, w, h, 3)?;
    let (ww, wh) = (x1 - x0, y1 - y0);
    if ww * wh > 4_000_000 {
        return None;
    }
    let mut img = RgbImage::new(ww, wh);
    for y in 0..wh {
        for x in 0..ww {
            img.set_pixel(x, y, photo(x0 + x, y0 + y, bw, bh));
        }
    }
    Some((img, (x0, y0)))
}

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let e = (f64::from(x) - f64::from(y)).abs();
            if e.is_nan() { f64::INFINITY } else { e }
        })
        .fold(0.0, f64::max)
}

/// Samples on the device with the photo-frame planes: the six planes.
fn sample_positions(
    gpu: &Gpu,
    img: &RgbImage,
    origin: (usize, usize),
    grid: SamplerGrid,
    off: (usize, usize),
    w: usize,
    h: usize,
) -> Vec<f32> {
    let img = img.clone();
    run(gpu, move |ctx| {
        let src = GpuImage::upload_rgb(ctx, "test input", &img)?;
        let mut passes = PassList::new(ctx, "test");
        let out = encode_sample_at(&mut passes, &src, origin, &grid, off, w, h, true)?;
        let id = out.encode_read(&mut passes)?;
        let _src = passes.keep(src.buf);
        let done = passes.submit()?.finish()?;
        out.take(&done, id)
    })
}

fn gpu_sample(
    gpu: &Gpu,
    img: &RgbImage,
    origin: (usize, usize),
    grid: SamplerGrid,
    off: (usize, usize),
    w: usize,
    h: usize,
) -> Sampled {
    let img = img.clone();
    run(gpu, move |ctx| sample(ctx, &img, origin, &grid, off, w, h))
}

fn bit_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn corrected_grids_match_the_cpu_port_and_tiles_match_the_frame() {
    let Some(gpu) = device() else { return };
    let bound = if gpu.info().is_software {
        VALUE_BOUND
    } else {
        VALUE_BOUND_HARDWARE
    };
    let bent_bound = if gpu.info().is_software {
        WARP_LARGE_BOUND
    } else {
        WARP_LARGE_BOUND_HARDWARE
    };
    let mut rng = Lcg(0x40_04);
    let (mut cases, mut boxes, mut bicubics, mut masked, mut bent, mut tiles) = (0, 0, 0, 0, 0, 0);
    // Worst value error: without the bend, bent on the small photo, bent on the larger ones.
    let (mut worst, mut worst_photo) = ([0.0f64; 3], 0.0f64);
    let mut case = 0usize;
    while cases < 640 {
        case += 1;
        let zoom = 0.02 * 200.0f64.powf(rng.next());
        // The large photos at the zooms whose window of them stays small enough to make.
        let buf = match case % 5 {
            0 if zoom > 0.4 => (9504, 6336),
            1 if zoom > 0.8 => (17_000, 11_800),
            2 => (211, 157),
            _ => (600, 400),
        };
        let g = any_geometry(&mut rng, case);
        let (ow, oh) = g.output_size(buf.0, buf.1);
        let (vw, vh) = (
            ((ow as f64 * zoom) as usize).max(1),
            ((oh as f64 * zoom) as usize).max(1),
        );
        // A view at this zoom: a pan into the picture, or a little past its edge.
        let (w, h) = (
            (rng.between(8.0, 150.0) as usize).min(vw + 16),
            (rng.between(8.0, 110.0) as usize).min(vh + 16),
        );
        let pan = |rng: &mut Lcg, view: usize, win: usize| {
            let reach = view.saturating_sub(win) as f64;
            rng.between(-4.0, reach + 4.0).round() / zoom
        };
        let view = Affine::scale_translate(
            1.0 / zoom,
            1.0 / zoom,
            pan(&mut rng, vw, w),
            pan(&mut rng, vh, h),
        );
        let grid = g.grid_from(buf, view);
        // Every third view is cut to the photo's frame.
        let grid = if case % 3 == 1 {
            grid.cut_to(&view, (ow, oh))
        } else {
            grid
        };
        let sg = grid.sampler_grid();
        assert!(sg.perspective.is_some() || g.correction.is_none());
        if sg.perspective.is_none() {
            continue;
        }
        let off = (0, 0);
        let Some((img, origin)) = source_window(&sg, off, w, h) else {
            continue;
        };
        let cpu = sample_to_camera(&img, origin, &sg, off, w, h);
        let six = sample_positions(&gpu, &img, origin, sg, off, w, h);
        let n = w * h;
        let mask: Vec<u8> = six[3 * n..4 * n]
            .iter()
            .map(|&v| u8::from(v != 0.0))
            .collect();
        let cpu_mask = cpu.outside.clone().unwrap_or_else(|| vec![0; n]);
        let what = format!("case {case} zoom {zoom:.3} buf {buf:?} {w}x{h} {g:?}");
        assert_eq!(mask, cpu_mask, "{what}: the inside mask differs");
        let mut planar = Vec::with_capacity(3 * n);
        for c in 0..3 {
            planar.extend_from_slice(cpu.img.plane(c));
        }
        let d = max_diff(&six[..3 * n], &planar);
        let large_bend = sg.warp.is_some() && buf.0 > 600;
        let bound = if large_bend { bent_bound } else { bound };
        assert!(d <= bound, "{what}: max error {d:e} above {bound:e}");
        let slot = &mut worst[usize::from(sg.warp.is_some()) + usize::from(large_bend)];
        *slot = slot.max(d);
        let taps = sg.kernel().taps();
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if mask[i] != 0 {
                    assert!((0..3).all(|c| six[c * n + i].to_bits() == 0), "{what}");
                    continue;
                }
                let p = sg.photo_position(x, y, taps);
                for a in 0..2 {
                    worst_photo = worst_photo.max((f64::from(six[(4 + a) * n + i]) - p[a]).abs());
                }
            }
        }
        cases += 1;
        bent += usize::from(sg.warp.is_some());
        masked += usize::from(cpu.outside.is_some());
        match sg.kernel() {
            Kernel::Box(_) => boxes += 1,
            Kernel::Bicubic => bicubics += 1,
            Kernel::Copy => panic!("{what}: a corrected grid is never a copy"),
        }

        // A tile of it, from its own window of the photo: the same bits.
        let (tx, ty) = (
            (rng.next() * w as f64) as usize,
            (rng.next() * h as f64) as usize,
        );
        let (tw, th) = (
            1 + (rng.next() * (w - tx) as f64) as usize,
            1 + (rng.next() * (h - ty) as f64) as usize,
        );
        let Some((timg, torigin)) = source_window(&sg, (tx, ty), tw, th) else {
            continue;
        };
        let tile = sample_positions(&gpu, &timg, torigin, sg, (tx, ty), tw, th);
        tiles += 1;
        for c in 0..6 {
            for y in 0..th {
                let from = c * n + (ty + y) * w + tx;
                let got = &tile[c * tw * th + y * tw..][..tw];
                if c < 4 {
                    assert!(
                        bit_equal(got, &six[from..from + tw]),
                        "{what}: tile ({tx}, {ty}) {tw}x{th} plane {c} row {y}"
                    );
                } else {
                    // Positions are read for pixels of the photo only.
                    for x in 0..tw {
                        if mask[(ty + y) * w + tx + x] == 0 {
                            assert_eq!(
                                got[x].to_bits(),
                                six[from + x].to_bits(),
                                "{what}: tile plane {c}"
                            );
                        }
                    }
                }
            }
        }
    }
    println!(
        "corrected sampler vs CPU port: {cases} cases ({bicubics} Catmull-Rom, {boxes} box, {bent} bent, \
         {masked} with paper, {tiles} tiles), worst value errors {worst:?}, worst photo position {worst_photo:.3e}"
    );
    assert!(boxes > 100 && bicubics > 100 && bent > 200 && masked > 100 && tiles > 400);
    assert!(worst_photo <= PHOTO_BOUND, "{worst_photo:e}");
}

/// The position error on the device itself, in buffer pixels, far from the buffer's origin: a ramp around the
/// middle of a small window of a large photo, which Catmull-Rom reproduces exactly, so that a value says where
/// it was read. The same through a straightened grid (the column and row tables, exact to 1e-7 px) is the
/// floor of the measurement (the rounding of the weights and sums).
#[test]
fn the_position_error_on_the_device_far_from_the_origin() {
    let Some(gpu) = device() else { return };
    let mut rng = Lcg(0x40_05);
    let mut worst = [0.0f64; 2];
    let mut count = [0u64; 2];
    let buf = (17_000usize, 11_800usize);
    let mut case = 0usize;
    while case < 300 {
        case += 1;
        let corrected = case.is_multiple_of(2);
        let mut g = any_geometry(&mut rng, case);
        g.warp = None;
        g.crop = NormRect::FULL;
        if !corrected {
            g.correction = None;
        }
        let (ow, oh) = g.output_size(buf.0, buf.1);
        let (w, h) = (8usize, 8usize);
        let view = Affine::scale_translate(
            1.0,
            1.0,
            rng.between(0.6, 1.0) * (ow - w) as f64,
            rng.between(0.6, 1.0) * (oh - h) as f64,
        );
        let sg = g.grid_from(buf, view).sampler_grid();
        let Some((x0, y0, x1, y1)) = sg.source_bounds(0, 0, w, h, 3) else {
            continue;
        };
        let (ww, wh) = (x1 - x0, y1 - y0);
        if ww > 64 || wh > 64 || sg.kernel() != Kernel::Bicubic {
            continue;
        }
        let (mx, my) = (ww / 2, wh / 2);
        let mut img = RgbImage::new(ww, wh);
        for y in 0..wh {
            for x in 0..ww {
                let v = |p: usize, m: usize| (p as f64 - m as f64) as f32 / 32.0;
                img.set_pixel(x, y, [v(x, mx), v(y, my), 0.0]);
            }
        }
        let got = gpu_sample(&gpu, &img, (x0, y0), sg, (0, 0), w, h);
        for y in 0..h {
            for x in 0..w {
                // Only where all sixteen taps are on the ramp (the edge is replicated).
                let Some((px, py)) = sg.source(x, y) else {
                    continue;
                };
                // A widened filter does not give a ramp back to the last digit (its weights are not centred
                // on the position: up to 0.015 px), so only pixels the correction does not widen say where
                // they were read.
                if sg.widening(x as f64 + 0.5, y as f64 + 0.5) != [1.0; 2] {
                    continue;
                }
                let local = (px - x0 as f64, py - y0 as f64);
                let on_ramp = |v: f64, n: usize| v > 2.0 && v < n as f64 - 2.0;
                if !on_ramp(local.0, ww) || !on_ramp(local.1, wh) {
                    continue;
                }
                let want = [local.0 - 0.5 - mx as f64, local.1 - 0.5 - my as f64];
                let v = got.img.pixel(x, y);
                for a in 0..2 {
                    let e = (f64::from(v[a]) * 32.0 - want[a]).abs();
                    worst[usize::from(corrected)] = worst[usize::from(corrected)].max(e);
                }
                count[usize::from(corrected)] += 1;
            }
        }
    }
    println!(
        "position error on the device at up to (17000, 11800): corrected {:.3e} px over {} pixels, \
         straightened {:.3e} px over {} pixels",
        worst[1], count[1], worst[0], count[0]
    );
    assert!(count[0] > 2000 && count[1] > 2000, "{count:?}");
    assert!(
        worst[1] <= DEVICE_POSITION_BOUND_PX,
        "measured maxima: corrected {:.3e} px, straightened {:.3e} px; the corrected bound is \
         {DEVICE_POSITION_BOUND_PX:e} px",
        worst[1],
        worst[0]
    );
}

/// Twice the first measured maximum on lavapipe (4.241e-6 px, against 1.725e-6 through the tables); never
/// loosened. It has only been measured on lavapipe: Metal's division and fused multiply-adds may round
/// differently, and it is applied there too.
const DEVICE_POSITION_BOUND_PX: f64 = 8.5e-6;
