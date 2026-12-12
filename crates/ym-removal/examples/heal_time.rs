//! Times Heal on a 24 MP sized synthetic picture (`docs/37` section 10: a spot or thin mark at most 0.3 s, a larger heal
//! at most 2 s, on four cores). Run: `cargo run -p ym-removal --release --example heal_time`.
//!
//! The picture is made only over the window a piece needs (a 6000 x 4000 frame's window), from a smooth random
//! texture; the time printed is the heal alone (the picture's making is printed apart).

use std::time::Instant;

use ym_color::mask_raster::{Area, Stroke};
use ym_removal::heal::{HealContext, HealOptions, Picture};
use ym_removal::holes::{Frame, HoleSettings, Selection, SpotSelection, build_hole};

fn mix(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

fn vnoise(x: i64, y: i64, cell: i64, seed: u32) -> f64 {
    let (fx, fy) = (
        x.rem_euclid(cell) as f64 / cell as f64,
        y.rem_euclid(cell) as f64 / cell as f64,
    );
    let (ix, iy) = (x.div_euclid(cell), y.div_euclid(cell));
    let v = |a: i64, b: i64| {
        f64::from(mix(
            mix(mix(seed).wrapping_add((ix + a) as u32)).wrapping_add((iy + b) as u32)
        )) / f64::from(u32::MAX)
    };
    (v(0, 0) * (1.0 - fx) + v(1, 0) * fx) * (1.0 - fy) + (v(0, 1) * (1.0 - fx) + v(1, 1) * fx) * fy
}

fn texture(x: i64, y: i64) -> [f32; 3] {
    let mut o = [0.0f32; 3];
    for (c, v) in o.iter_mut().enumerate() {
        let s = c as u32 * 17;
        *v = (0.2
            + 0.3 * vnoise(x, y, 32, 1 + s)
            + 0.2 * vnoise(x, y, 8, 2 + s)
            + 0.1 * vnoise(x, y, 2, 3 + s)) as f32;
    }
    o
}

fn run(name: &str, sel: &Selection) {
    let frame = Frame {
        width: 6000,
        height: 4000,
    };
    let hole = build_hole(
        sel,
        &HoleSettings {
            grow: 0.0,
            edge: 30.0,
        },
        frame,
    )
    .expect("a hole");
    let ctx = HealContext::new(&hole, None, None).expect("context");
    let opts = HealOptions::default();
    for k in 0..hole.pieces.len() {
        let p = &hole.pieces[k];
        let t0 = Instant::now();
        let w: Area = ctx.required_window(k, &opts).expect("window");
        let n = w.w * w.h;
        let mut data = [
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        ];
        for y in w.y..w.y1() {
            for x in w.x..w.x1() {
                let v = if hole.mask.in_filled(x, y) {
                    [0.9; 3]
                } else {
                    texture(x, y)
                };
                for c in 0..3 {
                    data[c].push(v[c]);
                }
            }
        }
        let made = t0.elapsed();
        let pic = Picture {
            window: w,
            planes: [&data[0], &data[1], &data[2]],
        };
        let mut times = Vec::new();
        let mut last = None;
        for _ in 0..3 {
            let t = Instant::now();
            last = Some(ctx.heal_piece(k, &pic, &opts).expect("a heal"));
            times.push(t.elapsed().as_secs_f64());
        }
        let ph = last.expect("a heal ran");
        println!(
            "{name}: piece {k}, t {:.4} L ({:.0} px), length {:.3} L, window {}x{} px ({:.1} MP, made in {made:.2?}), {} segment(s), path {:?}: heal {:.3} s, {:.3} s, {:.3} s",
            p.thickness,
            p.thickness_px,
            p.length,
            w.w,
            w.h,
            n as f64 / 1e6,
            ph.segments.len(),
            ph.path,
            times[0],
            times[1],
            times[2]
        );
    }
}

fn main() {
    println!("threads: {}", rayon::current_num_threads());
    run(
        "spot of radius 0.4 % L",
        &Selection::Spot(SpotSelection {
            center: [0.5, 0.5],
            radius: 0.004,
        }),
    );
    run(
        "dust of radius 0.05 % L (thin class)",
        &Selection::Spot(SpotSelection {
            center: [0.5, 0.5],
            radius: 0.0005,
        }),
    );
    run(
        "road marking, 0.005 L thick, 0.4 L long",
        &Selection::Brush(vec![Stroke {
            size: 0.005,
            hardness: 1.0,
            erase: false,
            points: vec![[0.3, 0.5], [0.7, 0.5]],
        }]),
    );
    run(
        "mole at a face's scale, radius 0.012 L",
        &Selection::Spot(SpotSelection {
            center: [0.5, 0.5],
            radius: 0.012,
        }),
    );
}
