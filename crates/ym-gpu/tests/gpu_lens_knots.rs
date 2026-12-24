//! The device kernels for lens tables whose knots have radii of their own (`PrepRadii`,
//! `BinRadii`, `BinSigmaRadii`, `LensRadii`; `docs/39-fuji-raf.md` section 4.3) against the CPU,
//! for the three layouts of the Fujifilm tables. The bounds are those of the evenly spaced path
//! (`gpu_front.rs`, `gpu_reduced.rs`, `gpu_lens.rs`).

mod common;
#[path = "denoise_common/mod.rs"]
mod denoise_common;
#[path = "front_common/mod.rs"]
mod front_common;

use common::exact::{assert_bit_equal, assert_tiles_equal_whole};
use common::{TestGpu, gpus};
use denoise_common::compare;
use front_common::{
    RawScene, compare_scaled, cpu_front, crop, on_device, ref_bin_mosaic, ref_binned_sigma,
    ref_gain_plane, ref_noise_factor, uneven_levels,
};
use ym_gpu::cpu::lens::{LensGeometry, LensSwitches, LensTags};
use ym_gpu::cpu::resample::resample_lens;
use ym_gpu::cpu::spline::LinearKnots;
use ym_gpu::cpu::synth;
use ym_gpu::cpu::vignette::{VignetteProfile, apply_vignette};
use ym_gpu::cpu::{Cfa, Placement, Rect};
use ym_gpu::device::StorageMode;
use ym_gpu::image::GpuImage;
use ym_gpu::kernels::bin::{self, BinParams};
use ym_gpu::kernels::lens as klens;
use ym_gpu::kernels::prep::{self, DeviceRaw, PrepParams, VignetteTable};
use ym_gpu::stream::PassList;

/// The bounds of the evenly spaced path: see `gpu_front.rs` (one ulp of the gain), `gpu_reduced.rs`
/// and `gpu_lens.rs` (the resample on small frames and at the corner of a large one).
const VIGNETTE_BOUND: f32 = 1.2e-7;
const SIGMA_BOUND: f32 = 5e-7;
const RESAMPLE_BOUND: f32 = 6e-6;
const CORNER_BOUND: f32 = 6e-5;

const GAINS: [f32; 3] = [2.0, 1.0, 1.6];

fn f32_device() -> Option<&'static TestGpu> {
    gpus().iter().find(|d| d.mode == StorageMode::F32)
}

/// The three layouts: eleven radii from the centre, linear in the radius; nine or eight at
/// `sqrt(k / 8)` after the centre, linear in the squared radius.
const LAYOUTS: [usize; 3] = [11, 9, 8];

fn table(n: usize, value: impl Fn(f64) -> f64) -> LinearKnots {
    let radii: Vec<f64> = match n {
        11 => (0..11).map(|k| f64::from(k) / 10.0).collect(),
        _ => (0..=n).map(|k| (k as f64 / 8.0).sqrt()).collect(),
    };
    let values: Vec<f64> = radii.iter().map(|&r| value(r)).collect();
    LinearKnots::at_radii(&radii, &values, n != 11).expect("knots")
}

fn profile(n: usize) -> VignetteProfile {
    VignetteProfile::from_table(table(n, |r| 1.0 - 0.55 * r * r + 0.1 * r * r * r * r))
}

/// Barrel distortion of `barrel` at the corner, with CA.
fn geometry(w: usize, h: usize, n: usize, barrel: f64) -> LensGeometry {
    LensGeometry::from_knots(
        w,
        h,
        Some(table(n, |r| 1.0 - barrel * r * r)),
        Some([
            table(n, |r| 1.0 + 4e-3 * r * r),
            table(n, |r| 1.0 - 3e-3 * r),
        ]),
    )
    .with_auto_crop()
}

fn prep_params(profile: &VignetteProfile) -> PrepParams {
    PrepParams {
        levels: uneven_levels(),
        gains: GAINS,
        apply_gains: true,
        vignette: Some(VignetteTable::from_profile(profile).expect("table")),
    }
}

#[test]
fn prep_with_knots_at_radii_matches_the_cpu_and_tiles_equal_the_frame() {
    let Some(dev) = f32_device() else { return };
    let mut worst = 0.0f32;
    for n in LAYOUTS {
        let profile = profile(n);
        for (w, h) in [(160, 96), (131, 77)] {
            let scene = RawScene::new(w, h, Cfa::GRBG, 5, &uneven_levels());
            let (cpu, _) = cpu_front(&scene, &uneven_levels(), GAINS, Some(&profile));
            let rects = [Rect::whole(w, h), Rect::new(33, 17, 64, 48)];
            let (s, p) = (scene.clone(), prep_params(&profile));
            let got = on_device(dev, move |ctx| {
                let raw = DeviceRaw::upload(ctx, "raw", s.width, s.height, s.cfa, &s.data, None)?;
                let mut out = Vec::new();
                for r in rects {
                    out.push(prep::prep(ctx, &raw, r, &p, false)?.0);
                }
                Ok(out)
            });
            worst = worst.max(compare_scaled(&got[0], &cpu.data).0);
            assert_bit_equal("prep tile", &got[1], &crop(&got[0], w, rects[1]));
        }
    }
    eprintln!("[lens knots] prep: worst {worst:e}");
    assert!(worst <= VIGNETTE_BOUND, "{worst:e}");
}

#[test]
fn prep_at_the_corner_of_a_102_mp_frame_has_the_cpus_gain() {
    let Some(dev) = f32_device() else { return };
    let (w, h) = (11648usize, 8736usize);
    let tiles = [
        Rect::new(w - 64, h - 64, 64, 64),
        Rect::new(w / 2 + 1, h / 2 + 1, 64, 64),
        // Around the radius of a knot (sqrt(1/2) of the half-diagonal).
        Rect::new(9900, 7430, 64, 64),
    ];
    let mut rng = synth::Rng::new(5);
    let data: Vec<u16> = (0..w * h)
        .map(|_| (120.0 + rng.next_f32() * 15000.0) as u16)
        .collect();
    let mut worst = 0.0f32;
    for n in LAYOUTS {
        let profile = profile(n);
        let (d, p) = (data.clone(), prep_params(&profile));
        let got = on_device(dev, move |ctx| {
            let raw = DeviceRaw::upload(ctx, "102mp", w, h, Cfa::RGGB, &d, None)?;
            let mut out = Vec::new();
            for r in tiles {
                out.push(prep::prep(ctx, &raw, r, &p, false)?.0);
            }
            Ok(out)
        });
        for (r, g) in tiles.iter().zip(&got) {
            let words: Vec<u16> = (r.y..r.y1())
                .flat_map(|y| data[y * w + r.x..y * w + r.x1()].to_vec())
                .collect();
            let (mut m, _) = ym_gpu::cpu::normalize::normalize_tile(
                &words,
                r.w,
                r.h,
                Placement::whole(w, h).offset(r.x, r.y),
                Cfa::RGGB.shifted(r.x, r.y),
                &uneven_levels(),
                None,
            )
            .expect("tile");
            apply_vignette(&mut m, &profile);
            ym_gpu::cpu::gains::apply_gains(&mut m, GAINS);
            worst = worst.max(compare_scaled(g, &m.data).0);
        }
    }
    eprintln!("[lens knots] prep at 102 MP: worst {worst:e}");
    assert!(worst <= VIGNETTE_BOUND, "{worst:e}");
}

#[test]
fn the_binning_and_its_sigma_with_knots_at_radii_match_the_cpu() {
    let Some(dev) = f32_device() else { return };
    let (mut worst_bin, mut worst_sigma) = (0.0f32, 0.0f32);
    for n in LAYOUTS {
        let profile = profile(n);
        let table = VignetteTable::from_profile(&profile).expect("table");
        let (w, h) = (131, 78);
        let img = synth::natural(w, h, 5);
        let m = synth::mosaic_from_rgb(&img, Cfa::BGGR);
        let mut rng = synth::Rng::new(4);
        let (hw, hh) = (w / 2, h / 2);
        let sigma: Vec<f32> = (0..hw * hh)
            .map(|_| 0.001 + 0.02 * rng.next_f32())
            .collect();
        for k in [2usize, 4, 8] {
            let (ow, oh) = (w / k, h / k);
            let gains = ref_gain_plane(&profile, w, h, k, ow, oh);
            let mut want = ref_bin_mosaic(&m, k);
            for plane in want.data.chunks_mut(ow * oh) {
                for (v, g) in plane.iter_mut().zip(&gains) {
                    *v *= *g;
                }
            }
            let (m2, t2) = (m.clone(), table.clone());
            let got = on_device(dev, move |ctx| bin::bin_mosaic(ctx, &m2, k, Some(t2), 3));
            worst_bin = worst_bin.max(compare_scaled(&got.data, &want.data).0);

            let want = ref_binned_sigma(&sigma, hw, hh, Some(&gains), k, ow, oh);
            let params = BinParams {
                k,
                cfa: Cfa::BGGR,
                frame_w: w,
                frame_h: h,
                vignette: Some(table.clone()),
            };
            let s = sigma.clone();
            let got = on_device(dev, move |ctx| {
                let plane = GpuImage::upload(ctx, "sig", hw, hh, 1, &s, Placement::whole(hw, hh))?;
                let mut passes = PassList::new(ctx, "bin sigma");
                let out = bin::encode_bin_sigma(&mut passes, &plane, &params, ref_noise_factor(k))?;
                let read = out.encode_read(&mut passes)?;
                let done = passes.submit()?.finish()?;
                out.take(&done, read)
            });
            for (g, c) in got.iter().zip(&want) {
                worst_sigma = worst_sigma.max((g - c).abs() / c.max(1e-6));
            }
        }
    }
    eprintln!("[lens knots] bin {worst_bin:e}, binned sigma {worst_sigma:e}");
    assert!(worst_bin <= VIGNETTE_BOUND, "{worst_bin:e}");
    assert!(worst_sigma <= SIGMA_BOUND, "{worst_sigma:e}");
}

#[test]
fn r9_with_knots_at_radii_matches_the_cpu_and_tiles_equal_the_output() {
    let Some(dev) = f32_device() else { return };
    let mut worst = 0.0f32;
    for n in LAYOUTS {
        for (w, h, on_mosaic) in [(200, 140, false), (131, 97, true)] {
            let geo = geometry(w, h, n, 0.09);
            let geo = if on_mosaic {
                geo.with_ca_on_mosaic()
            } else {
                geo
            };
            let (cw, ch) = geo.output_size();
            let img = synth::natural(w, h, 6);
            let whole = assert_tiles_equal_whole("r9 knots", cw, ch, 3, &[32, 64], |out| {
                let sub = img.extract(geo.source_rect(out));
                let table = klens::LensTable::from_geometry(&geo).expect("table");
                on_device(dev, move |ctx| {
                    let input = GpuImage::upload_rgb(ctx, "src", &sub)?;
                    let mut passes = PassList::new(ctx, "lens tile");
                    let o = klens::encode_lens(
                        &mut passes,
                        &input,
                        Rect::whole(sub.width, sub.height),
                        &table,
                        out,
                    )?;
                    let read = o.encode_read(&mut passes)?;
                    let done = passes.submit()?.finish()?;
                    o.take(&done, read)
                })
            });
            let want = resample_lens(&img, &geo, Rect::whole(cw, ch)).expect("cpu");
            worst = worst.max(compare(&whole, &want.data).max);
        }
    }
    eprintln!("[lens knots] R9: worst {worst:e}");
    assert!(worst <= RESAMPLE_BOUND, "{worst:e}");
}

/// The far corner on the largest frames, with the distortion as strong as the surveyed lenses of
/// those sensors have it: 3.5 % at 102 MP, 9 % at 40 MP. The error follows the displacement in
/// pixels (an `f32` holds it); at 9 % of a 102 MP frame, which no surveyed lens has, it is
/// 8e-5 here and 6.5e-5 on the evenly spaced path.
#[test]
fn r9_at_the_far_corner_of_large_frames() {
    let Some(dev) = f32_device() else { return };
    let mut worst = 0.0f32;
    for (w, h, barrel) in [(11648usize, 8736usize, 0.035), (7728, 5152, 0.09)] {
        for n in LAYOUTS {
            let geo = geometry(w, h, n, barrel);
            let (cw, ch) = geo.output_size();
            for out in [
                Rect::new(cw - 64, ch - 64, 64, 64),
                Rect::new(cw / 2 + 1, ch / 2 + 1, 64, 64),
            ] {
                let at = geo.source_rect(out);
                let mut patch = synth::natural(at.w, at.h, 3);
                patch.place = Placement::whole(w, h).offset(at.x, at.y);
                let want = resample_lens(&patch, &geo, out).expect("cpu");
                let (p, g) = (patch.clone(), geo.clone());
                let got = on_device(dev, move |ctx| klens::lens(ctx, &p, &g, out));
                let e = compare(&got.data, &want.data).max;
                eprintln!("[lens knots] R9 {w}x{h} {n} knots: {e:e}");
                worst = worst.max(e);
            }
        }
    }
    assert!(worst <= CORNER_BOUND, "{worst:e}");
}

/// A Sony lens given through the constructors for knots at radii: the same map and gain as through
/// the Sony constructors, and the same pixels on the device within the resample bound.
#[test]
fn sony_tables_at_their_radii_give_the_sony_geometry() {
    let tags = LensTags {
        vignetting: vec![0, -400, -1500, -3500, -6000],
        distortion: vec![0, 300, 900, 1800, 3000, 4500, 6200],
        ca: vec![0, 9000, 18000, 30000, 0, -9000, -18000, -30000],
    };
    let again = |t: &LinearKnots| LinearKnots::at_radii(&t.xs(), t.ys(), false).expect("knots");
    let (w, h) = (200, 140);
    let sony = LensGeometry::new(w, h, &tags, LensSwitches::default())
        .expect("lens")
        .with_auto_crop();
    let (red, blue) = sony.ca_tables().expect("CA");
    let other = LensGeometry::from_knots(
        w,
        h,
        sony.distortion_table().map(again),
        Some([again(red), again(blue)]),
    )
    .with_auto_crop();
    assert_eq!(sony.crop(), other.crop());
    for y in 0..h {
        for x in 0..w {
            let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
            for (a, b) in sony
                .source_positions(px, py)
                .into_iter()
                .zip(other.source_positions(px, py))
            {
                assert!((a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9);
            }
        }
    }
    let light = VignetteProfile::from_tag(&tags.vignetting).expect("vignetting");
    let same = VignetteProfile::from_table(again(light.table()));
    for i in 0..=1100 {
        let r = f64::from(i) / 1000.0;
        assert!((light.gain_at(r) - same.gain_at(r)).abs() < 1e-12);
    }
    let Some(dev) = f32_device() else { return };
    let img = synth::natural(w, h, 6);
    let (cw, ch) = sony.output_size();
    let out = Rect::whole(cw, ch);
    let want = resample_lens(&img, &sony, out).expect("cpu");
    let got = on_device(dev, move |ctx| klens::lens(ctx, &img, &other, out));
    let e = compare(&got.data, &want.data).max;
    eprintln!("[lens knots] a Sony lens at its radii, device against the Sony CPU: {e:e}");
    assert!(e <= RESAMPLE_BOUND, "{e:e}");
}
