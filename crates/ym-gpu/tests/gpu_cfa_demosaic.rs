//! Method G on the device (`docs/38-dng-input.md` section 6.4, gate G16, task DN-09): the kernel
//! `cfa_demosaic.wgsl` against its CPU reference `cpu::cfa_demosaic::cfa_demosaic`, and a tile of
//! the device against the device's frame.
//!
//! **Parity bound.** The CPU sums the 121 taps in `f64`; the device sums them in `f32` in the same
//! order. On a mosaic in `0..1` the two agree within [`PARITY`] = 2e-5 absolute (the number the
//! spec proposes); the measured worst case is printed.
//!
//! The mosaics reach below black and above white and carry a noise model, so both halves of the
//! curve and the correction are compared.
//!
//! **Tile equals frame.** A device tile is the same per-photosite computation with the same
//! inputs, so it equals the device's frame exactly: the bound is 0.

mod common;

use common::gpus;
use ym_gpu::cpu::Placement;
use ym_gpu::cpu::cfa_demosaic::eval::patterns;
use ym_gpu::cpu::cfa_demosaic::{Prior, cfa_demosaic, mosaic_from_image};
use ym_gpu::cpu::phases::PhaseMosaic;
use ym_gpu::cpu::synth;
use ym_gpu::cpu::tiling::Rect;
use ym_gpu::kernels::cfa_demosaic::{DeviceTaps, run_cfa_demosaic};
use ym_gpu::queue::{JobSpec, Priority};
use ym_noise::model::NoiseModel;

/// The stated bound of the parity test: absolute, on a mosaic in the unit range.
const PARITY: f32 = 2e-5;
const RADIUS: usize = 5;

/// A noisy file's model: about ISO 12800.
fn noise() -> NoiseModel {
    NoiseModel::new(1.5e-3, 1.5e-5)
}

/// `mosaic` shifted a little below black and stretched above white.
fn past_the_ends(mut mosaic: PhaseMosaic) -> PhaseMosaic {
    for v in &mut mosaic.data {
        *v = *v * 1.1 - 0.05;
    }
    mosaic
}

fn job() -> JobSpec {
    JobSpec::new(Priority::Export)
}

#[test]
fn the_kernel_is_the_cpu_reference_within_the_stated_bound_for_every_pattern() {
    let (w, h) = (97usize, 83usize);
    let img = synth::natural(w, h, 7);
    let mut worst_all = 0.0f32;
    for dev in gpus() {
        for pat in patterns() {
            let bank = pat.bank(RADIUS, &Prior::FITTED).expect("bank");
            let m = past_the_ends(mosaic_from_image(&img, &pat.map(), &pat.mix));
            let core = Rect::whole(w, h);
            let want = cfa_demosaic(&m, &bank, &noise(), core).expect("reference");
            let (bank_d, m_d) = (bank.clone(), m.clone());
            let got = dev
                .gpu
                .run(job(), move |ctx, _| {
                    let taps = DeviceTaps::upload(ctx, &bank_d)?;
                    run_cfa_demosaic(ctx, &m_d, &taps, &noise(), core)
                })
                .expect("device");
            let worst = got.max_abs_diff(&want);
            println!(
                "{} ({:?}): worst |device - reference| = {worst:.3e}",
                pat.name, dev.mode
            );
            assert!(worst <= PARITY, "{}: {worst} > {PARITY}", pat.name);
            assert_eq!(got.place, want.place);
            worst_all = worst_all.max(worst);
        }
    }
    println!("worst over all patterns: {worst_all:.3e} (bound {PARITY:.0e})");
}

#[test]
fn a_device_tile_is_the_device_frame_exactly() {
    let Some(dev) = gpus().first() else { return };
    let (w, h) = (113usize, 91usize);
    let img = synth::natural(w, h, 11);
    for pat in patterns() {
        let bank = pat.bank(RADIUS, &Prior::FITTED).expect("bank");
        let map = pat.map();
        let m = past_the_ends(mosaic_from_image(&img, &map, &pat.mix));
        let taps_frame = |core: Rect, mosaic: &PhaseMosaic| {
            let (bank, mosaic) = (bank.clone(), mosaic.clone());
            dev.gpu
                .run(job(), move |ctx, _| {
                    let taps = DeviceTaps::upload(ctx, &bank)?;
                    run_cfa_demosaic(ctx, &mosaic, &taps, &noise(), core)
                })
                .expect("device")
        };
        let frame = taps_frame(Rect::whole(w, h), &m);
        let halo = bank.halo();
        for core in [
            Rect::new(0, 0, 32, 32),
            Rect::new(81, 59, 32, 32),
            Rect::new(40, 30, 33, 21),
            Rect::new(0, 50, 113, 7),
        ] {
            let x0 = core.x.saturating_sub(halo);
            let y0 = core.y.saturating_sub(halo);
            let (x0, y0) = (x0 - x0 % map.cols(), y0 - y0 % map.rows());
            let (x1, y1) = ((core.x1() + halo).min(w), (core.y1() + halo).min(h));
            let tile_rect = Rect::new(x0, y0, x1 - x0, y1 - y0);
            let mut data = Vec::new();
            for y in tile_rect.y..tile_rect.y1() {
                data.extend_from_slice(&m.data[y * w + tile_rect.x..y * w + tile_rect.x1()]);
            }
            let tile = PhaseMosaic {
                width: tile_rect.w,
                height: tile_rect.h,
                place: Placement::whole(w, h).offset(tile_rect.x, tile_rect.y),
                map: map.clone(),
                data,
            };
            let local = Rect::new(core.x - tile_rect.x, core.y - tile_rect.y, core.w, core.h);
            let got = taps_frame(local, &tile);
            let want = frame.extract(core);
            assert_eq!(
                got.data, want.data,
                "{}: the device tile {core:?} is not the device frame",
                pat.name
            );
        }
    }
}
