//! Method G, the generic linear demosaic (`docs/38-dng-input.md` section 6.4, task DN-09): the
//! CPU reference's properties. The device twin is `tests/gpu_cfa_demosaic.rs`; gate G13 is
//! `examples/cfa_gate.rs`.

use ym_gpu::cpu::cfa_demosaic::eval::{Pattern, patterns};
use ym_gpu::cpu::cfa_demosaic::{FilterBank, Prior, cfa_demosaic, fold_index, mosaic_from_image};
use ym_gpu::cpu::demosaic::{self, Method};
use ym_gpu::cpu::metrics::psnr;
use ym_gpu::cpu::phases::{PhaseMap, PhaseMosaic};
use ym_gpu::cpu::synth;
use ym_gpu::cpu::tiling::Rect;
use ym_gpu::cpu::{Cfa, CpuError, Mosaic, Placement, RgbImage};

const RADIUS: usize = 5;

fn pattern(name: &str) -> Pattern {
    patterns()
        .into_iter()
        .find(|p| p.name == name)
        .expect("a pattern")
}

#[test]
fn a_folded_index_is_inside_the_frame_and_keeps_its_phase() {
    for period in [1usize, 2, 4, 6] {
        for n in [2 * period, 2 * period + 1, 17, 40, 101] {
            for i in -30isize..(n as isize + 30) {
                let f = fold_index(i, n, period);
                assert!(f < n, "index {i} of {n} (period {period}) folded to {f}");
                if (0..n as isize).contains(&i) {
                    assert_eq!(f as isize, i);
                } else if period > 1 && n >= 2 * period {
                    assert_eq!(
                        (f as isize - i).rem_euclid(period as isize),
                        0,
                        "index {i} of {n} (period {period}) folded to {f}: another phase"
                    );
                }
            }
        }
    }
    // Period 2 and the plain mirror agree: mirroring about the edge sample keeps the parity.
    for i in -20isize..60 {
        assert_eq!(fold_index(i, 40, 2), ym_gpu::cpu::mirror(i, 40));
    }
}

#[test]
fn the_filters_are_deterministic_and_pass_a_flat_colour_for_every_pattern() {
    for pat in patterns() {
        let a = pat.bank(RADIUS, &Prior::FITTED).expect("bank");
        let b = pat.bank(RADIUS, &Prior::FITTED).expect("bank");
        assert_eq!(a, b, "{}: two syntheses differ", pat.name);
        // A flat colour through the mosaic comes out flat and the same colour, borders included.
        for colour in [[0.2f32, 0.5, 0.1], [0.9, 0.9, 0.9], [0.0, 0.3, 0.6]] {
            let mut img = RgbImage::new(37, 29);
            for y in 0..29 {
                for x in 0..37 {
                    img.set_pixel(x, y, colour);
                }
            }
            let m = mosaic_from_image(&img, &pat.map(), &pat.mix);
            let out = cfa_demosaic(&m, &a, Rect::whole(37, 29)).expect("demosaic");
            let worst = out.max_abs_diff(&img);
            assert!(
                worst < 2e-3,
                "{} {colour:?}: a flat colour is off by {worst}",
                pat.name
            );
        }
    }
}

#[test]
fn a_tile_with_its_halo_is_the_frame_bit_for_bit_at_every_position() {
    let (w, h) = (101usize, 89usize);
    let img = synth::natural(w, h, 5);
    for pat in patterns() {
        let bank = pat.bank(RADIUS, &Prior::FITTED).expect("bank");
        let map = pat.map();
        let m = mosaic_from_image(&img, &map, &pat.mix);
        let frame = cfa_demosaic(&m, &bank, Rect::whole(w, h)).expect("frame");
        let halo = bank.halo();
        // Corners, edges and the middle; cores that start off the repeat.
        for core in [
            Rect::new(0, 0, 24, 24),
            Rect::new(77, 0, 24, 24),
            Rect::new(0, 65, 24, 24),
            Rect::new(77, 65, 24, 24),
            Rect::new(31, 17, 29, 41),
            Rect::new(5, 3, 1, 1),
            Rect::new(0, 0, w, 8),
        ] {
            // The tile: the core grown by the halo, its corner a multiple of the repeat.
            let want = Rect::new(
                core.x.saturating_sub(halo),
                core.y.saturating_sub(halo),
                0,
                0,
            );
            let x0 = want.x - want.x % map.cols();
            let y0 = want.y - want.y % map.rows();
            let x1 = (core.x1() + halo).min(w);
            let y1 = (core.y1() + halo).min(h);
            let tile_rect = Rect::new(x0, y0, x1 - x0, y1 - y0);
            let mut data = Vec::with_capacity(tile_rect.area());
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
            let got = cfa_demosaic(&tile, &bank, local).expect("tile");
            assert_eq!(got.place, Placement::whole(w, h).offset(core.x, core.y));
            let want = frame.extract(core);
            assert_eq!(
                got.data, want.data,
                "{}: the tile {core:?} is not the frame",
                pat.name
            );
        }
    }
}

#[test]
fn a_tile_without_enough_halo_is_refused_not_guessed() {
    let (w, h) = (64usize, 64usize);
    let pat = pattern("xtrans");
    let bank = pat.bank(RADIUS, &Prior::FITTED).expect("bank");
    let m = mosaic_from_image(&synth::natural(w, h, 1), &pat.map(), &pat.mix);
    let tile = PhaseMosaic {
        width: 12,
        height: 12,
        place: Placement::whole(w, h).offset(24, 24),
        map: m.map.clone(),
        data: vec![0.5; 144],
    };
    assert!(matches!(
        cfa_demosaic(&tile, &bank, Rect::new(3, 3, 6, 6)),
        Err(CpuError::Mismatch(_))
    ));
    assert!(matches!(
        cfa_demosaic(&tile, &bank, Rect::new(8, 8, 6, 6)),
        Err(CpuError::RectOutside { .. })
    ));
    // Filters of another mosaic.
    let other = pattern("quad").bank(RADIUS, &Prior::FITTED).expect("bank");
    assert!(matches!(
        cfa_demosaic(&m, &other, Rect::whole(w, h)),
        Err(CpuError::Mismatch(_))
    ));
}

#[test]
fn the_synthesis_refuses_what_it_cannot_make() {
    let pat = pattern("xtrans");
    let (map, resp, proj) = (pat.map(), pat.responses(), pat.projection());
    for radius in [0, 7] {
        assert!(FilterBank::synthesize(&map, &resp, &proj, radius, &Prior::FITTED).is_err());
    }
    let mut bad = Prior::FITTED;
    bad.luma_len = f64::NAN;
    assert!(FilterBank::synthesize(&map, &resp, &proj, 3, &bad).is_err());
    bad = Prior::FITTED;
    bad.noise = 0.0;
    assert!(FilterBank::synthesize(&map, &resp, &proj, 3, &bad).is_err());
    let mut short = resp.clone();
    short.0.pop();
    assert!(FilterBank::synthesize(&map, &short, &proj, 3, &Prior::FITTED).is_err());
    // Responses that make a plane's covariance degenerate everywhere still give a positive system
    // (the noise ridge), so a zero plane is not an error.
    let mut zero = resp;
    zero.0[0] = [0.0; 3];
    assert!(FilterBank::synthesize(&map, &zero, &proj, 3, &Prior::FITTED).is_ok());
}

#[test]
fn bilinear_of_a_bayer_mosaic_is_the_textbook_bilinear() {
    let pat = pattern("bayer");
    let bank = pat.bilinear().expect("bilinear");
    assert_eq!(bank.radius(), 1);
    let (w, h) = (48usize, 40usize);
    let img = synth::natural(w, h, 9);
    let m = mosaic_from_image(&img, &pat.map(), &pat.mix);
    let ours = cfa_demosaic(&m, &bank, Rect::whole(w, h)).expect("demosaic");
    let bayer = Mosaic::from_data(w, h, Cfa::RGGB, m.data.clone()).expect("mosaic");
    let theirs = demosaic::demosaic(&bayer, Method::Bilinear);
    // The same interpolation; the border differs in how the missing neighbours are replaced.
    let mut worst = 0.0f32;
    for c in 0..3 {
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                let d = (ours.plane(c)[y * w + x] - theirs.plane(c)[y * w + x]).abs();
                worst = worst.max(d);
            }
        }
    }
    assert!(
        worst < 2e-6,
        "bilinear differs from the textbook one by {worst}"
    );
}

#[test]
fn method_g_is_well_above_bilinear_on_a_synthetic_scene_for_every_pattern() {
    let img = synth::natural(160, 128, 3);
    for pat in patterns() {
        let g = pat.bank(RADIUS, &Prior::FITTED).expect("bank");
        let b = pat.bilinear().expect("bilinear");
        let m = mosaic_from_image(&img, &pat.map(), &pat.mix);
        let core = Rect::whole(160, 128);
        let og = psnr(&cfa_demosaic(&m, &g, core).expect("g"), &img, 10, 1.0);
        let ob = psnr(&cfa_demosaic(&m, &b, core).expect("b"), &img, 10, 1.0);
        println!("{}: method G {og:.2} dB, bilinear {ob:.2} dB", pat.name);
        assert!(og > ob + 3.0, "{}: {og} against bilinear {ob}", pat.name);
    }
}

#[test]
fn a_mosaic_with_one_phase_per_plane_is_a_valid_repeat() {
    // A 1 by 3 stripe filter: the least square repeat.
    let map = PhaseMap::new(1, 3, 3, vec![0, 1, 2]).expect("map");
    let pat = pattern("bayer");
    let bank = FilterBank::synthesize(&map, &pat.responses(), &pat.projection(), 3, &Prior::FITTED)
        .expect("stripes");
    let img = synth::natural(40, 30, 2);
    let m = mosaic_from_image(&img, &map, &pat.mix);
    let out = cfa_demosaic(&m, &bank, Rect::whole(40, 30)).expect("demosaic");
    assert!(out.data.iter().all(|v| v.is_finite()));
}
