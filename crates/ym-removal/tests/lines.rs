//! The busy rule (`docs/37` section 2.3): which pieces Auto asks about, and the spread of the picture round them.

use ym_color::mask_raster::{Area, Stroke};
use ym_color::removal::{Picture, Window};
use ym_removal::analysis::{FieldError, ForbiddenSet, PictureSource, piece_masks};
use ym_removal::holes::{
    AUTO_RING_BUSY_STOPS, Frame, Hole, HoleSettings, Method, Resolved, Selection, build_hole,
    choose,
};
use ym_removal::ring::{CODES_PER_STOP, block_px, ring_spread};

const FRAME: Frame = Frame {
    width: 1200,
    height: 800,
};

/// A picture given by a function of the pixel: the LogC4 code of a grey.
struct Grey<F: Fn(i64, i64) -> f64>(F);

impl<F: Fn(i64, i64) -> f64> PictureSource for Grey<F> {
    fn window(&self, a: Area) -> Result<Picture, FieldError> {
        Ok(Picture::from_fn(Window::new(a.x, a.y, a.w, a.h), |x, y| {
            [(self.0)(x, y); 3]
        }))
    }

    fn guide(&self, a: Area) -> Result<Vec<f64>, FieldError> {
        Ok(vec![0.0; a.w * a.h])
    }
}

fn hole(size: f64, points: &[[f64; 2]]) -> Hole {
    let stroke = Stroke {
        size,
        hardness: 1.0,
        erase: false,
        points: points.to_vec(),
    };
    let settings = HoleSettings {
        grow: 0.0,
        edge: 30.0,
    };
    build_hole(&Selection::Brush(vec![stroke]), &settings, FRAME).expect("a hole")
}

fn wire() -> Hole {
    hole(0.005, &[[0.2, 0.5], [0.6, 0.5]])
}

fn spread(h: &Hole, picture: &dyn PictureSource, excluded: &dyn Fn(i64, i64) -> bool) -> f64 {
    let masks = piece_masks(h).expect("masks");
    ring_spread(picture, &masks[0], &h.pieces[0], FRAME, excluded).expect("a spread")
}

/// A pseudo-random number in -1..1 that depends on the pixel alone.
fn noise(x: i64, y: i64) -> f64 {
    let mut v = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (y as u64).rotate_left(32);
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((v ^ (v >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

#[test]
fn a_piece_fits_a_fill_when_it_is_no_longer_than_the_short_side() {
    assert!(wire().pieces[0].fits_a_fill(FRAME));
    assert!(hole(0.008, &[[0.5, 0.5]]).pieces[0].fits_a_fill(FRAME));
    // Longer than the photo's short side: no crop of the Fill holds it.
    assert!(!hole(0.005, &[[0.05, 0.5], [0.95, 0.5]]).pieces[0].fits_a_fill(FRAME));
}

#[test]
fn a_flat_and_a_graded_surround_are_smooth_and_an_edge_is_busy() {
    let none = |_: i64, _: i64| false;
    let h = wire();
    assert!(spread(&h, &Grey(|_, _| 0.4), &none) < 1e-9);
    // A sky graded by one stop over 500 px.
    let graded = Grey(|_, y| 0.4 + y as f64 / 500.0 * CODES_PER_STOP);
    assert!(spread(&h, &graded, &none) < AUTO_RING_BUSY_STOPS / 2.0);
    // A step of half a stop beside the line, along all of it.
    let edge = Grey(|_, y| {
        if y < 403 {
            0.4
        } else {
            0.4 + 0.5 * CODES_PER_STOP
        }
    });
    assert!(spread(&h, &edge, &none) > AUTO_RING_BUSY_STOPS);
}

#[test]
fn a_tenth_of_busy_line_is_enough_and_another_hole_is_left_out() {
    let none = |_: i64, _: i64| false;
    let h = wire();
    // Detail beside the last sixth of the line only.
    let roof = Grey(|x, y| {
        if x > 640 && (x / 8 + y / 8) % 2 == 0 {
            0.45
        } else {
            0.4
        }
    });
    assert!(spread(&h, &roof, &none) > AUTO_RING_BUSY_STOPS);
    // A second wire beside this one is detail only if its hole is not known.
    let two = Grey(|_, y| if (406..410).contains(&y) { 0.2 } else { 0.4 });
    assert!(spread(&h, &two, &none) > AUTO_RING_BUSY_STOPS);
    assert!(spread(&h, &two, &|_, y| (404..412).contains(&y)) < 1e-9);
}

#[test]
fn noise_is_not_detail() {
    let none = |_: i64, _: i64| false;
    // Uniform noise of +-0.35 stop a pixel: a standard deviation of 0.2 stop, twice the threshold.
    let noisy = Grey(|x, y| 0.3 + 0.35 * CODES_PER_STOP * noise(x, y));
    assert_eq!(block_px(FRAME), 4);
    let s = spread(&wire(), &noisy, &none);
    assert!(s > 0.02 && s < 0.07, "{s}");
}

#[test]
fn auto_fills_a_busy_piece_that_the_thickness_would_heal_and_on_skin_only_a_line() {
    let auto =
        |h: &Hole, busy: bool, skin: bool| choose(h, Method::Auto, |_| skin, |_| busy)[0].method;
    // A dot, a short dab and a small spot: healed when calm, filled when busy, and healed however busy on skin.
    for h in [
        hole(0.004, &[[0.5, 0.5]]),
        hole(0.008, &[[0.5, 0.5]]),
        hole(0.008, &[[0.5, 0.5], [0.516, 0.5]]),
    ] {
        assert_eq!(auto(&h, false, false), Resolved::Heal);
        assert_eq!(auto(&h, true, false), Resolved::Fill);
        assert_eq!(auto(&h, true, true), Resolved::Heal);
    }
    // A wire is filled when busy, on skin too.
    let line = wire();
    for skin in [false, true] {
        assert_eq!(auto(&line, false, skin), Resolved::Heal);
        assert_eq!(auto(&line, true, skin), Resolved::Fill);
        // Forced methods do not ask.
        for (m, want) in [
            (Method::Heal, Resolved::Heal),
            (Method::Fill, Resolved::Fill),
        ] {
            assert_eq!(choose(&line, m, |_| skin, |_| true)[0].method, want);
        }
    }
    // On skin up to 0.020 of the long edge is healed, however busy; off skin a piece of that size is large and filled.
    let mole = hole(0.016, &[[0.5, 0.5]]);
    assert_eq!(auto(&mole, true, true), Resolved::Heal);
    assert_eq!(auto(&mole, false, false), Resolved::Fill);
    // Too long for one crop of the Fill: healed, however busy.
    let long = hole(0.005, &[[0.05, 0.5], [0.95, 0.5]]);
    assert_eq!(auto(&long, true, false), Resolved::Heal);
    // What is round a piece is measured only where the answer can change.
    let dot = hole(0.004, &[[0.5, 0.5]]);
    assert!(dot.pieces[0].asks_what_is_round_it(FRAME, false));
    assert!(!dot.pieces[0].asks_what_is_round_it(FRAME, true));
    assert!(line.pieces[0].asks_what_is_round_it(FRAME, true));
}

#[test]
fn the_spread_and_the_choice_have_the_same_bits_on_any_threads_and_in_any_order() {
    // A noisy, graded picture with edges, so that every sum has something to round.
    let picture = Grey(|x, y| {
        0.3 + y as f64 / 900.0 * CODES_PER_STOP
            + 0.35 * CODES_PER_STOP * noise(x, y)
            + if x > 500 && (y / 16) % 2 == 0 {
                0.02
            } else {
                0.0
            }
    });
    let lines = [
        wire(),
        hole(0.005, &[[0.2, 0.52], [0.6, 0.52]]),
        hole(0.005, &[[0.45, 0.45], [0.55, 0.56]]),
    ];
    let run = |threads: usize, order: &[usize]| -> Vec<(u64, Resolved)> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a pool");
        pool.install(|| {
            let mut got = vec![(0, Resolved::Heal); lines.len()];
            for &i in order {
                let mut others = ForbiddenSet::new();
                for &j in order {
                    if j != i {
                        others.add_hole(&lines[j], 0);
                    }
                }
                let s = spread(&lines[i], &picture, &|x, y| others.contains(x, y));
                let busy = s > AUTO_RING_BUSY_STOPS;
                let method = choose(&lines[i], Method::Auto, |_| false, |_| busy)[0].method;
                got[i] = (s.to_bits(), method);
            }
            got
        })
    };
    let first = run(1, &[0, 1, 2]);
    assert!(first.iter().all(|&(bits, _)| f64::from_bits(bits) > 0.0));
    for threads in [1, 4] {
        for order in [[0, 1, 2], [2, 1, 0], [1, 2, 0]] {
            assert_eq!(run(threads, &order), first, "{threads} threads, {order:?}");
        }
    }
}
