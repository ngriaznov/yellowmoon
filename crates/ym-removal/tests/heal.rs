//! The heal row of `docs/37` section 9 (task OR-08): the search, its constraints, the best 8, a manual offset, the
//! segments of a long piece, the thin class and the diffusion path.

use ym_color::mask_raster::{Area, Stroke};
use ym_removal::heal::{
    Candidate, HealContext, HealError, HealOptions, MIN_SEPARATION_PX, Mask, Picture, PieceHeal,
    STORED_CANDIDATES, THIN_COPY_MAX_RIM, ThinPath, telea::telea_fill,
};
use ym_removal::holes::{
    Frame, HealPath, Hole, HoleSettings, Selection, SpotSelection, build_hole,
};

// ---- synthetic pictures ---------------------------------------------------------------------------

fn mix(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

fn hash01(x: i64, y: i64, seed: u32) -> f64 {
    let h = mix(mix(mix(seed ^ 0x9e37_79b9).wrapping_add(x as u32)).wrapping_add(y as u32));
    f64::from(h) / f64::from(u32::MAX)
}

/// Value noise: bilinear between lattice points `cell` pixels apart.
fn vnoise(x: i64, y: i64, cell: i64, seed: u32) -> f64 {
    let (fx, fy) = (
        x.rem_euclid(cell) as f64 / cell as f64,
        y.rem_euclid(cell) as f64 / cell as f64,
    );
    let (ix, iy) = (x.div_euclid(cell), y.div_euclid(cell));
    let v = |a, b| hash01(ix + a, iy + b, seed);
    let top = v(0, 0) * (1.0 - fx) + v(1, 0) * fx;
    let bot = v(0, 1) * (1.0 - fx) + v(1, 1) * fx;
    top * (1.0 - fy) + bot * fy
}

/// A smooth random texture with detail at 8, 4 and 2 pixels, a code in about 0.2 to 0.8, per channel.
fn texture(x: i64, y: i64) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    for (c, o) in out.iter_mut().enumerate() {
        let s = c as u32 * 17;
        *o = (0.2
            + 0.3 * vnoise(x, y, 8, 1 + s)
            + 0.2 * vnoise(x, y, 4, 2 + s)
            + 0.1 * vnoise(x, y, 2, 3 + s)) as f32;
    }
    out
}

struct Planes {
    window: Area,
    data: [Vec<f32>; 3],
}

impl Planes {
    fn new(window: Area, f: impl Fn(i64, i64) -> [f32; 3]) -> Self {
        let n = window.w * window.h;
        let mut data = [
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        ];
        for y in window.y..window.y1() {
            for x in window.x..window.x1() {
                let v = f(x, y);
                for c in 0..3 {
                    data[c].push(v[c]);
                }
            }
        }
        Self { window, data }
    }
    fn picture(&self) -> Picture<'_> {
        Picture {
            window: self.window,
            planes: [&self.data[0], &self.data[1], &self.data[2]],
        }
    }
}

fn frame(w: usize, h: usize) -> Frame {
    Frame {
        width: w,
        height: h,
    }
}

fn spot(x: f64, y: f64, r: f64) -> Selection {
    Selection::Spot(SpotSelection {
        center: [x, y],
        radius: r,
    })
}

fn hole_of(sel: &Selection, f: Frame) -> Hole {
    build_hole(
        sel,
        &HoleSettings {
            grow: 0.0,
            edge: 30.0,
        },
        f,
    )
    .expect("a hole")
}

/// The picture over the window the piece needs, from `f` (the hole's pixels are overwritten by `garbage`).
fn pic_for(
    ctx: &HealContext,
    hole: &Hole,
    k: usize,
    opts: &HealOptions,
    f: impl Fn(i64, i64) -> [f32; 3],
) -> Planes {
    let w = ctx.required_window(k, opts).expect("a window");
    Planes::new(w, |x, y| {
        if hole.mask.in_filled(x, y) {
            [0.97, 0.02, 0.5]
        } else {
            f(x, y)
        }
    })
}

fn heal(hole: &Hole, k: usize, f: impl Fn(i64, i64) -> [f32; 3], opts: HealOptions) -> PieceHeal {
    let ctx = HealContext::new(hole, None, None).expect("context");
    let p = pic_for(&ctx, hole, k, &opts, f);
    ctx.heal_piece(k, &p.picture(), &opts).expect("a heal")
}

fn footprint(ph: &PieceHeal) -> Vec<(i64, i64)> {
    let f = ph.footprint;
    let mut v = Vec::new();
    for y in f.y..f.y1() {
        for x in f.x..f.x1() {
            if ph.segment_at(x, y).is_some() {
                v.push((x, y));
            }
        }
    }
    v
}

/// Every pixel of the piece's `H_d` and of its rim band, shifted by `o`, is inside the photo, outside every filled
/// area, outside the forbidden set and inside the allowed set eroded by 3 px.
fn assert_sources_ok(
    hole: &Hole,
    ph: &PieceHeal,
    o: [i16; 2],
    forbidden: Option<&Mask>,
    allowed: Option<&Mask>,
) {
    let f = hole.frame;
    let reach = (0.003 * f.long_edge() as f64).max(3.0);
    let cells = footprint(ph);
    let check = |x: i64, y: i64| {
        let (sx, sy) = (x + i64::from(o[0]), y + i64::from(o[1]));
        assert!(
            sx >= 0 && sy >= 0 && sx < f.width as i64 && sy < f.height as i64,
            "source ({sx},{sy}) outside the photo"
        );
        assert!(
            !hole.mask.in_filled(sx, sy),
            "source ({sx},{sy}) inside a hole"
        );
        if let Some(m) = forbidden {
            assert!(!m.get(sx, sy), "source ({sx},{sy}) forbidden");
        }
        if let Some(m) = allowed {
            for dy in -3i64..=3 {
                for dx in -3i64..=3 {
                    if dx * dx + dy * dy <= 9 {
                        assert!(
                            m.get(sx + dx, sy + dy),
                            "source ({sx},{sy}) not inside the eroded allowed mask"
                        );
                    }
                }
            }
        }
    };
    for &(x, y) in &cells {
        check(x, y);
    }
    // The band: pixels within `reach` of the footprint that are not filled or forbidden.
    let r = reach.ceil() as i64;
    let mut seen = std::collections::BTreeSet::new();
    for &(x, y) in &cells {
        for dy in -r..=r {
            for dx in -r..=r {
                if (dx * dx + dy * dy) as f64 <= reach * reach {
                    seen.insert((x + dx, y + dy));
                }
            }
        }
    }
    for (x, y) in seen {
        let inside = x >= 0 && y >= 0 && x < f.width as i64 && y < f.height as i64;
        if inside && !hole.mask.in_filled(x, y) && !forbidden.is_some_and(|m| m.get(x, y)) {
            check(x, y);
        }
    }
}

fn assert_candidates_ordered(c: &[Candidate]) {
    assert!(!c.is_empty() && c.len() <= STORED_CANDIDATES);
    for w in c.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        let ka = (a.score, a.offset[1], a.offset[0]);
        let kb = (b.score, b.offset[1], b.offset[0]);
        assert!(
            ka.0 < kb.0 || (ka.0 == kb.0 && (ka.1, ka.2) < (kb.1, kb.2)),
            "{ka:?} before {kb:?}"
        );
    }
    for (i, a) in c.iter().enumerate() {
        for b in &c[..i] {
            let far = i64::from(a.offset[0] - b.offset[0]).abs() >= MIN_SEPARATION_PX
                || i64::from(a.offset[1] - b.offset[1]).abs() >= MIN_SEPARATION_PX;
            assert!(
                far,
                "{:?} and {:?} are under {MIN_SEPARATION_PX} px apart",
                a.offset, b.offset
            );
        }
    }
}

// ---- the search -------------------------------------------------------------------------------------

fn periodic(x: i64, y: i64) -> [f32; 3] {
    let (px, py) = (x.rem_euclid(32), y.rem_euclid(40));
    let mut o = [0.0f32; 3];
    for (c, v) in o.iter_mut().enumerate() {
        *v = (0.2 + 0.6 * hash01(px, py, 100 + c as u32)) as f32;
    }
    o
}

#[test]
fn the_best_offset_of_a_repeated_texture_is_the_period() {
    let f = frame(1200, 800);
    let hole = hole_of(&spot(0.5, 0.5, 0.004), f);
    let ph = heal(&hole, 0, periodic, HealOptions::default());
    let s = &ph.segments[0];
    assert_candidates_ordered(&s.candidates);
    // The nearest periods are (+-32, 0) at 32 px and (0, +-40): equal scores for +-32 settle by (dy, dx).
    assert_eq!(s.candidates[0].offset, [-32, 0]);
    assert_eq!(s.candidates[1].offset, [32, 0]);
    assert!(
        s.candidates[0].rim < 1e-9,
        "a perfect match has no rim error: {}",
        s.candidates[0].rim
    );
    assert_eq!(
        s.candidates[0].score, s.candidates[1].score,
        "the two periods tie exactly"
    );
    // The copy restores the texture exactly on every pixel of H_d.
    for (x, y) in footprint(&ph) {
        let o = ph.offset_at(x, y).unwrap();
        assert_eq!(
            periodic(x + i64::from(o[0]), y + i64::from(o[1])),
            periodic(x, y)
        );
    }
}

#[test]
fn a_patch_of_known_texture_is_recovered() {
    let f = frame(1200, 800);
    let hole = hole_of(&spot(0.5, 0.5, 0.012), f);
    let o_true = [110i16, -62];
    // D is a box round the hole; there the picture is the texture of D + o_true, so p and p + o_true agree.
    let d = Area {
        x: 600 - 70,
        y: 400 - 70,
        w: 140,
        h: 140,
    };
    let in_d = |x: i64, y: i64| x >= d.x && y >= d.y && x < d.x1() && y < d.y1();
    let pic = move |x: i64, y: i64| {
        if in_d(x, y) {
            texture(x + i64::from(o_true[0]), y + i64::from(o_true[1]))
        } else {
            texture(x, y)
        }
    };
    let ph = heal(&hole, 0, pic, HealOptions::default());
    let s = &ph.segments[0];
    assert_candidates_ordered(&s.candidates);
    assert_eq!(s.chosen, o_true);
    assert!(s.candidates[0].rim < 1e-6, "{}", s.candidates[0].rim);
    for (x, y) in footprint(&ph) {
        let truth = pic(x, y);
        let got = pic(x + i64::from(o_true[0]), y + i64::from(o_true[1]));
        assert_eq!(truth, got);
    }
}

#[test]
fn the_same_bits_on_one_three_and_four_threads() {
    let f = frame(1200, 800);
    let hole = hole_of(&spot(0.4, 0.45, 0.01), f);
    let ctx = HealContext::new(&hole, None, None).unwrap();
    let opts = HealOptions::default();
    let p = pic_for(&ctx, &hole, 0, &opts, texture);
    let run = |n: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| ctx.heal_piece(0, &p.picture(), &opts).unwrap())
    };
    let (a, b, c) = (run(1), run(3), run(4));
    assert_eq!(a, b);
    assert_eq!(a, c);
    // Bitwise, not only equal: the scores' bits.
    for (x, y) in a.segments[0]
        .candidates
        .iter()
        .zip(&c.segments[0].candidates)
    {
        assert_eq!(x.score.to_bits(), y.score.to_bits());
    }
}

#[test]
fn the_best_eight_are_stored_and_refresh_walks_them() {
    let f = frame(1200, 800);
    let hole = hole_of(&spot(0.5, 0.5, 0.01), f);
    let base = heal(&hole, 0, texture, HealOptions::default());
    let c = base.segments[0].candidates.clone();
    assert_eq!(
        c.len(),
        STORED_CANDIDATES,
        "a textured picture has eight distinct sources"
    );
    assert_candidates_ordered(&c);
    for v in 0..20u32 {
        let ph = heal(
            &hole,
            0,
            texture,
            HealOptions {
                variant: v,
                ..HealOptions::default()
            },
        );
        let s = &ph.segments[0];
        assert_eq!(
            s.candidates, c,
            "the candidates do not depend on the variant"
        );
        assert_eq!(s.rank, (v % 8) as usize);
        assert_eq!(s.chosen, c[(v % 8) as usize].offset);
        let (x, y) = footprint(&ph)[0];
        assert_eq!(ph.offset_at(x, y), Some(s.chosen));
    }
    // The field the apply reads has the chosen offset on H_d and [0, 0] elsewhere in the box.
    let field = base.offset_field();
    let (x, y) = footprint(&base)[0];
    assert_eq!(field.get(x, y), base.segments[0].chosen);
}

#[test]
fn a_manual_offset_runs_no_search() {
    let f = frame(1200, 800);
    let hole = hole_of(&spot(0.5, 0.5, 0.01), f);
    let ctx = HealContext::new(&hole, None, None).unwrap();
    let opts = HealOptions {
        manual: Some([40, 7]),
        ..HealOptions::default()
    };
    let searched_opts = HealOptions::default();
    // A window that holds the piece, its band and its source and nothing else: no search could find a source in it
    // (the search of the same window fails), and the offset is taken.
    let w = Area {
        x: 560,
        y: 360,
        w: 120,
        h: 100,
    };
    let p = Planes::new(w, texture);
    let ph = ctx.heal_piece(0, &p.picture(), &opts).unwrap();
    let s = &ph.segments[0];
    assert!(s.manual && s.candidates.is_empty() && s.valid);
    assert_eq!(s.chosen, [40, 7]);
    assert_eq!(ph.offset_at(600, 400), Some([40, 7]));
    // The same picture searched gives another offset (the dragged one is not what the search would choose).
    let found = ctx.heal_piece(0, &p.picture(), &searched_opts).unwrap();
    assert_ne!(found.segments[0].chosen, [40, 7]);
    assert!(!found.segments[0].candidates.is_empty());
    // A dragged source onto the hole itself is reported, not refused.
    let on_hole = HealOptions {
        manual: Some([3, 0]),
        ..HealOptions::default()
    };
    assert!(!ctx.heal_piece(0, &p.picture(), &on_hole).unwrap().segments[0].valid);
}

#[test]
fn no_source_is_inside_any_hole() {
    // Two spots one period apart: the perfect source of one is the other, and is forbidden.
    let f = frame(1200, 800);
    let sel = Selection::Brush(vec![
        Stroke {
            size: 0.008,
            hardness: 1.0,
            erase: false,
            points: vec![[600.0 / 1200.0, 0.5]],
        },
        Stroke {
            size: 0.008,
            hardness: 1.0,
            erase: false,
            points: vec![[(600.0 + 32.0) / 1200.0, 0.5]],
        },
    ]);
    let hole = hole_of(&sel, f);
    assert_eq!(hole.pieces.len(), 2, "two pieces");
    let ctx = HealContext::new(&hole, None, None).unwrap();
    for k in 0..2 {
        let opts = HealOptions::default();
        let p = pic_for(&ctx, &hole, k, &opts, periodic);
        let ph = ctx.heal_piece(k, &p.picture(), &opts).unwrap();
        assert_candidates_ordered(&ph.segments[0].candidates);
        for c in &ph.segments[0].candidates {
            assert_sources_ok(&hole, &ph, c.offset, None, None);
        }
    }
}

#[test]
fn sources_stay_outside_forbidden_sets_and_inside_the_allowed_mask() {
    let f = frame(1200, 800);
    let hole = hole_of(&spot(0.5, 0.5, 0.004), f);
    // The nearest periods are forbidden (another removal's hole), and sources are only allowed on the right half.
    let forbidden = Mask::from_fn(
        Area {
            x: 520,
            y: 340,
            w: 160,
            h: 120,
        },
        |x, y| {
            (x - 568).abs() < 12 && (y - 400).abs() < 12
                || (x - 632).abs() < 12 && (y - 400).abs() < 12
        },
    );
    let allowed = Mask::from_fn(
        Area {
            x: 0,
            y: 0,
            w: 1200,
            h: 800,
        },
        |x, _| x >= 560,
    );
    let ctx = HealContext::new(&hole, Some(&forbidden), Some(&allowed)).unwrap();
    let opts = HealOptions::default();
    let p = pic_for(&ctx, &hole, 0, &opts, periodic);
    let ph = ctx.heal_piece(0, &p.picture(), &opts).unwrap();
    assert_candidates_ordered(&ph.segments[0].candidates);
    assert_ne!(ph.segments[0].chosen, [-32, 0]);
    assert_ne!(ph.segments[0].chosen, [32, 0]);
    for c in &ph.segments[0].candidates {
        assert_sources_ok(&hole, &ph, c.offset, Some(&forbidden), Some(&allowed));
    }
    // Without the sets the period is found.
    let free = heal(&hole, 0, periodic, HealOptions::default());
    assert_eq!(free.segments[0].chosen, [-32, 0]);
}

#[test]
fn an_empty_allowed_mask_leaves_nothing_to_copy_from() {
    let f = frame(1200, 800);
    let hole = hole_of(&spot(0.5, 0.5, 0.004), f);
    let allowed = Mask::from_fn(
        Area {
            x: 0,
            y: 0,
            w: 4,
            h: 4,
        },
        |_, _| true,
    );
    let ctx = HealContext::new(&hole, None, Some(&allowed)).unwrap();
    let opts = HealOptions::default();
    let p = pic_for(&ctx, &hole, 0, &opts, texture);
    assert_eq!(
        ctx.heal_piece(0, &p.picture(), &opts),
        Err(HealError::NoSource)
    );
}

#[test]
fn a_hole_at_the_edge_and_at_the_corner_copies_from_inside_the_photo() {
    let f = frame(1200, 800);
    for (cx, cy) in [(0.0, 0.5), (1.0, 0.5), (0.5, 0.0), (0.0, 0.0), (1.0, 1.0)] {
        let hole = hole_of(&spot(cx, cy, 0.01), f);
        let ph = heal(&hole, 0, texture, HealOptions::default());
        assert_candidates_ordered(&ph.segments[0].candidates);
        for c in &ph.segments[0].candidates {
            assert_sources_ok(&hole, &ph, c.offset, None, None);
        }
        // The hole is cut to the photo.
        assert!(ph.footprint.x >= 0 && ph.footprint.y >= 0);
        assert!(ph.footprint.x1() <= 1200 && ph.footprint.y1() <= 800);
    }
}

#[test]
fn a_long_marking_is_cut_into_segments_of_at_most_a_tenth_of_the_long_edge() {
    let f = frame(3000, 2000);
    // A band 0.006 L thick and 0.45 L long: the "segments" class.
    let sel = Selection::Brush(vec![Stroke {
        size: 0.006,
        hardness: 1.0,
        erase: false,
        points: vec![[0.30, 0.50], [0.30 + 0.45, 0.50]],
    }]);
    let hole = hole_of(&sel, f);
    assert_eq!(hole.pieces.len(), 1);
    let t0 = std::time::Instant::now();
    let ph = heal(&hole, 0, texture, HealOptions::default());
    eprintln!("long marking heal: {:?}", t0.elapsed());
    assert_eq!(ph.path, HealPath::Segments);
    assert_eq!(ph.segments.len(), 5, "0.45 L is five segments of 0.09 L");
    let l = 3000.0;
    for (i, s) in ph.segments.iter().enumerate() {
        assert_eq!(s.index, i);
        assert!(!s.candidates.is_empty());
        assert_candidates_ordered(&s.candidates);
        for c in &s.candidates {
            assert_sources_ok(&hole, &ph, c.offset, None, None);
        }
        // The extent along x of a segment's pixels is at most 0.10 L (plus the band's reach at the ends).
        let xs: Vec<i64> = footprint(&ph)
            .into_iter()
            .filter(|&(x, y)| ph.segment_at(x, y) == Some(i))
            .map(|(x, _)| x)
            .collect();
        let span = (xs.iter().max().unwrap() - xs.iter().min().unwrap() + 1) as f64;
        assert!(span <= 0.10 * l + 2.0 * 16.0, "segment {i} spans {span}");
    }
    // Every pixel of H_d has an offset.
    let field = ph.offset_field();
    for (x, y) in footprint(&ph) {
        assert_eq!(field.get(x, y), ph.offset_at(x, y).unwrap());
    }
}

// ---- the thin class -----------------------------------------------------------------------------

#[test]
fn telea_fills_a_linear_picture_closely() {
    let (w, h) = (40usize, 30usize);
    let truth = |x: usize, y: usize| {
        let (x, y) = (x as f64, y as f64);
        [
            0.2 + 0.01 * x + 0.004 * y,
            0.5 - 0.003 * x + 0.008 * y,
            0.1 + 0.002 * x - 0.005 * y,
        ]
    };
    let mut px: Vec<[f64; 3]> = (0..w * h).map(|i| truth(i % w, i / w)).collect();
    // A wire on a slant, three pixels thick, painted dark.
    let mut unknown = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let d = (x as f64 - 0.6 * y as f64 - 10.0).abs();
            if d < 1.8 && (6..24).contains(&y) {
                unknown[y * w + x] = true;
                px[y * w + x] = [0.0, 0.0, 0.0];
            }
        }
    }
    assert!(unknown.iter().filter(|&&u| u).count() > 60);
    telea_fill(w, h, &mut px, &unknown, 5.0);
    let mut worst = 0.0f64;
    for (i, p) in px.iter().enumerate() {
        let t = truth(i % w, i / w);
        for c in 0..3 {
            worst = worst.max((p[c] - t[c]).abs());
        }
    }
    // Not exact since there is no gradient term (OR-F13): a filled value is a mean of known values, so it lags a ramp
    // by up to about the slope (at most 0.01 a pixel here) times the few pixels to the hole's middle.
    println!("worst error on a linear picture {worst:e}");
    assert!(
        worst < 0.01,
        "a linear picture is filled closely: {worst:e}"
    );
    // The same call twice gives the same bits.
    let mut again: Vec<[f64; 3]> = (0..w * h)
        .map(|i| {
            if unknown[i] {
                [0.0; 3]
            } else {
                truth(i % w, i / w)
            }
        })
        .collect();
    telea_fill(w, h, &mut again, &unknown, 5.0);
    assert_eq!(again, px);
}

/// Skies for the thin class: the clean value at a pixel (what a perfect repair gives) and the noise on it.
#[derive(Clone, Copy)]
enum Scene {
    /// A flat sky with noise (sigma 0.003 codes).
    Flat,
    /// A gradient with the same noise.
    Gradient,
    /// A smooth bright blob (a cloud) with the same noise.
    Blob,
    /// The smooth random texture of the other tests, with no noise.
    Texture,
}

impl Scene {
    fn clean(self, x: i64, y: i64) -> [f64; 3] {
        let g = match self {
            Scene::Flat => 0.4,
            Scene::Gradient => 0.35 + 0.00008 * x as f64 + 0.00015 * y as f64,
            Scene::Blob => {
                let (dx, dy) = (x as f64 - 1500.0, y as f64 - 1000.0);
                0.3 + 0.2 * (-(dx * dx + dy * dy) / (2.0 * 250.0 * 250.0)).exp()
            }
            Scene::Texture => return texture(x, y).map(f64::from),
        };
        [g, g * 1.1, g * 1.3]
    }

    fn pic(self, x: i64, y: i64) -> [f32; 3] {
        let c = self.clean(x, y);
        let noise = !matches!(self, Scene::Texture);
        let n = |k: u32| {
            if noise {
                0.01 * (hash01(x, y, 50 + k) - 0.5)
            } else {
                0.0
            }
        };
        [
            (c[0] + n(0)) as f32,
            (c[1] + n(1)) as f32,
            (c[2] + n(2)) as f32,
        ]
    }
}

fn rms(v: &[f64]) -> f64 {
    (v.iter().map(|e| e * e).sum::<f64>() / v.len() as f64).sqrt()
}

/// The thin-class report: the diffusion fill's and the best copy's error against the clean picture over `H_d`
/// (the copy's after taking out its mean error, standing in for the tone correction of section 4.2).
fn thin_report(name: &str, sel: &Selection, scene: Scene) -> (PieceHeal, f64, f64) {
    let f = frame(3000, 2000);
    let hole = hole_of(sel, f);
    assert_eq!(hole.pieces.len(), 1, "{name}");
    let ctx = HealContext::new(&hole, None, None).unwrap();
    let opts = HealOptions::default();
    let p = pic_for(&ctx, &hole, 0, &opts, move |x, y| scene.pic(x, y));
    let ph = ctx.heal_piece(0, &p.picture(), &opts).unwrap();
    assert_eq!(ph.path, HealPath::Diffusion, "{name} is in the thin class");
    let o = ph.segments[0].chosen;
    let fill = ctx.thin_fill(0, &p.picture(), o).unwrap();
    let (mut e_diff, mut e_copy) = (Vec::new(), Vec::new());
    for (x, y) in footprint(&ph) {
        let m = scene.clean(x, y);
        let d = fill.get(x, y).unwrap();
        let c = scene.pic(x + i64::from(o[0]), y + i64::from(o[1]));
        for ch in 0..3 {
            e_diff.push(d[ch] - m[ch]);
            e_copy.push(f64::from(c[ch]) - m[ch]);
        }
    }
    let mean = e_copy.iter().sum::<f64>() / e_copy.len() as f64;
    let e_copy: Vec<f64> = e_copy.iter().map(|e| e - mean).collect();
    let (rd, rc) = (rms(&e_diff), rms(&e_copy));
    let t = ph.thin.unwrap();
    println!(
        "thin class, {name}: choice {:?}, best rim {:.3}; RMS error vs the clean picture, diffusion + high band {rd:.5}, copy {rc:.5}",
        t.path, t.rim
    );
    (ph, rd, rc)
}

#[test]
fn the_thin_class_on_wires_and_dust() {
    let wire = |w: f64| {
        Selection::Brush(vec![Stroke {
            size: w,
            hardness: 1.0,
            erase: false,
            points: vec![[0.3, 0.4], [0.7, 0.6]],
        }])
    };
    let dust = spot(0.5, 0.5, 0.0006);
    // (name, selection, scene, the path the choice must take, if the case settles it). The choice follows the best
    // copy's rim score alone (a source that shares the rim's structure is copied; where none does the diffusion is
    // used). Over noise the score depends on how much of the band's variance is gradient, so the sky cases with a
    // gradient or a cloud are reported and not pinned: both paths leave the noise's own error there.
    let cases = [
        (
            "wire over a flat noisy sky",
            wire(0.0011),
            Scene::Flat,
            Some(ThinPath::Diffusion),
        ),
        (
            "dust over a flat noisy sky",
            dust.clone(),
            Scene::Flat,
            Some(ThinPath::Diffusion),
        ),
        (
            "wire over a gradient sky",
            wire(0.0011),
            Scene::Gradient,
            None,
        ),
        (
            "dust over a gradient sky",
            dust.clone(),
            Scene::Gradient,
            None,
        ),
        ("wire across a cloud", wire(0.0011), Scene::Blob, None),
        ("dust on a cloud", dust.clone(), Scene::Blob, None),
        ("wire across texture", wire(0.0011), Scene::Texture, None),
    ];
    for (name, sel, scene, want) in cases {
        let (ph, rd, rc) = thin_report(name, &sel, scene);
        let t = ph.thin.unwrap();
        if let Some(want) = want {
            assert_eq!(t.path, want, "{name}: rim {}", t.rim);
        }
        assert_eq!(
            t.path == ThinPath::Copy,
            t.rim <= THIN_COPY_MAX_RIM,
            "{name}"
        );
        // Either path leaves an error of the order of the noise (sigma 0.003, so 0.006 for a copy of noise).
        let bound = if matches!(scene, Scene::Texture) {
            0.2
        } else {
            0.012
        };
        assert!(
            rd < bound && rc < bound,
            "{name}: diffusion {rd}, copy {rc}"
        );
    }
}

#[test]
fn the_thin_class_copies_where_a_source_shares_the_structure() {
    // A hair across a periodic texture (a fence, a brick wall): a source matches the rim, so the copy is used.
    let f = frame(3000, 2000);
    let hair = Selection::Brush(vec![Stroke {
        size: 0.0010,
        hardness: 1.0,
        erase: false,
        points: vec![[0.5, 0.45], [0.55, 0.5]],
    }]);
    let hole = hole_of(&hair, f);
    let ph = heal(&hole, 0, periodic, HealOptions::default());
    assert_eq!(ph.path, HealPath::Diffusion);
    let t = ph.thin.unwrap();
    println!(
        "thin class, hair over a periodic texture: path {:?}, best rim {:.6}",
        t.path, t.rim
    );
    assert_eq!(t.path, ThinPath::Copy);
    assert!(t.rim < 1e-6);
}

#[test]
fn the_diffusion_path_leaves_other_pixels_alone_and_is_a_function_of_the_picture() {
    let f = frame(3000, 2000);
    let sel = spot(0.5, 0.5, 0.0006);
    let hole = hole_of(&sel, f);
    let ctx = HealContext::new(&hole, None, None).unwrap();
    let opts = HealOptions::default();
    let p = pic_for(&ctx, &hole, 0, &opts, |x, y| Scene::Gradient.pic(x, y));
    let a = ctx.thin_fill(0, &p.picture(), [20, 5]).unwrap();
    let b = ctx.thin_fill(0, &p.picture(), [20, 5]).unwrap();
    assert_eq!(a, b);
    // A grade of the input (a gain of 1.1 in codes) moves the fill with it: it is computed from the picture it gets.
    let q = Planes::new(p.window, |x, y| {
        let v = pic_for_value(&p, x, y);
        [v[0] * 1.1, v[1] * 1.1, v[2] * 1.1]
    });
    let c = ctx.thin_fill(0, &q.picture(), [20, 5]).unwrap();
    let (x, y) = (1500, 1000);
    let (va, vc) = (a.get(x, y).unwrap(), c.get(x, y).unwrap());
    assert!((vc[1] / va[1] - 1.1).abs() < 0.02, "{va:?} {vc:?}");
}

fn pic_for_value(p: &Planes, x: i64, y: i64) -> [f32; 3] {
    let w = &p.window;
    let i = (y - w.y) as usize * w.w + (x - w.x) as usize;
    [p.data[0][i], p.data[1][i], p.data[2][i]]
}

// ---- no random numbers ----------------------------------------------------------------------------

#[test]
fn the_heal_module_uses_no_random_numbers() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let forbidden = [
        "rand::",
        "rand_",
        "thread_rng",
        "StdRng",
        "SmallRng",
        "getrandom",
        "fastrand",
        "RandomState",
        "OsRng",
        "ThreadRng",
        "random(",
        "gen_range",
        ".shuffle(",
        "SystemTime",
        "Instant::now",
    ];
    for file in ["src/heal.rs", "src/heal/telea.rs"] {
        let text = std::fs::read_to_string(root.join(file)).unwrap();
        for (n, line) in text.lines().enumerate() {
            let code = line.trim_start();
            if code.starts_with("//") {
                continue;
            }
            for word in forbidden {
                assert!(
                    !code.contains(word),
                    "{file}:{}: `{word}` in `{code}`",
                    n + 1
                );
            }
        }
    }
    let manifest = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
    for dep in ["rand", "fastrand", "getrandom", "oorandom"] {
        assert!(
            !manifest.lines().any(|l| l.trim_start().starts_with(dep)),
            "a `{dep}` dependency"
        );
    }
}

// ---- the ladder of a search that finds nothing -----------------------------------------------------

/// A disc of pixels, as another removal's hole is.
fn disc(x: i64, y: i64, centre: [i64; 2], r: i64) -> bool {
    let (dx, dy) = (x - centre[0], y - centre[1]);
    dx * dx + dy * dy <= r * r
}

/// A heal whose search finds something at once keeps its offset, rim and score, next to other removals too: these
/// were taken from the search before it had a ladder.
#[test]
fn a_heal_that_finds_a_source_at_once_keeps_its_bits() {
    let f = frame(1200, 800);
    let hole = hole_of(&spot(0.5, 0.5, 0.008), f);
    let whole = Area {
        x: 0,
        y: 0,
        w: 1200,
        h: 800,
    };
    let opts = HealOptions::default();
    let mut got = Vec::new();
    for neighbours in [
        &[][..],
        &[[622, 400]],
        &[[578, 400], [622, 400]],
        &[[600, 370], [640, 400], [560, 410]],
    ] {
        let holes = Mask::from_fn(whole, |x, y| neighbours.iter().any(|&c| disc(x, y, c, 10)));
        let grown = Mask::from_fn(whole, |x, y| neighbours.iter().any(|&c| disc(x, y, c, 15)));
        let ctx = HealContext::new(&hole, Some(&grown), None)
            .unwrap()
            .with_holes(Some(&holes));
        let p = pic_for(&ctx, &hole, 0, &opts, texture);
        let s = &ctx.heal_piece(0, &p.picture(), &opts).unwrap().segments[0];
        let best = s.candidates[0];
        got.push((best.offset, best.score, best.rim.to_bits()));
    }
    let want: [([i16; 2], u64, u64); 4] = [
        ([9, -32], 4612231897160771104, 4608981751851864982),
        ([6, -33], 4611836514860654200, 4608259838234665094),
        ([-6, 33], 4612607206226290693, 4611061389198844166),
        ([-78, -28], 4613370166143608744, 4607209786040714264),
    ];
    for ((offset, score, rim), (want_offset, want_score, want_rim)) in got.into_iter().zip(want) {
        assert_eq!((offset, rim), (want_offset, want_rim));
        // Not to the bit: the score holds an `ln`, and the platform's libm may round its last bit its own way.
        let want_score = f64::from_bits(want_score);
        assert!(
            (score - want_score).abs() <= 1e-12 * want_score,
            "{score} {want_score}"
        );
    }
}

const WHOLE: Area = Area {
    x: 0,
    y: 0,
    w: 1200,
    h: 800,
};

/// A spot's heal with `blocked` (other holes with their margin), `holes` (the other holes themselves) and `allowed` (skin).
fn ladder(
    hole: &Hole,
    blocked: impl Fn(i64, i64) -> bool,
    holes: impl Fn(i64, i64) -> bool,
    allowed: Option<&Mask>,
    widen: u32,
) -> Result<PieceHeal, HealError> {
    let grown = Mask::from_fn(WHOLE, &blocked);
    let bare = Mask::from_fn(WHOLE, holes);
    let ctx = HealContext::new(hole, Some(&grown), allowed)
        .unwrap()
        .with_holes(Some(&bare));
    let opts = HealOptions {
        widen,
        ..HealOptions::default()
    };
    let p = pic_for(&ctx, hole, 0, &opts, texture);
    ctx.heal_piece(0, &p.picture(), &opts)
}

/// Every source of the footprint is outside the hole and `blocked`.
fn assert_clear(hole: &Hole, ph: &PieceHeal, blocked: impl Fn(i64, i64) -> bool) {
    for (x, y) in footprint(ph) {
        let o = ph.offset_at(x, y).unwrap();
        let (sx, sy) = (x + i64::from(o[0]), y + i64::from(o[1]));
        assert!(
            !hole.mask.in_filled(sx, sy) && !blocked(sx, sy),
            "({x}, {y}) copies from ({sx}, {sy})"
        );
    }
}

/// A skin with one narrow place to copy from, a disc 60 px below the mark that holds the piece and its band with 1 px to
/// spare: no coarse cell has all four of its pixels in it, and level 0 has the offsets that do (OR-F4, the hair on a face:
/// with a neighbour and without one).
#[test]
fn a_narrow_place_to_copy_from_is_found_below_the_coarsest_level() {
    let f = frame(1200, 800);
    let hole = hole_of(&spot(0.5, 0.5, 0.008), f);
    // The eroded skin keeps 3 px inside the edge.
    let skin = Mask::from_fn(WHOLE, |x, y| disc(x, y, [600, 460], 24));
    for neighbour in [false, true] {
        let near = |x, y| neighbour && disc(x, y, [630, 400], 12);
        let ph = ladder(&hole, near, near, Some(&skin), 0).expect("a source");
        let o = ph.segments[0].chosen;
        assert!(o[0].abs() <= 4 && (o[1] - 60).abs() <= 4, "{o:?}");
        assert_clear(&hole, &ph, near);
        for (x, y) in footprint(&ph) {
            assert!(skin.get(x + i64::from(o[0]), y + i64::from(o[1])));
        }
    }
}

/// Neighbours' margins cover the whole band (OR-F4, a hair marked in three): the band then leaves out the holes themselves.
/// The margin still bounds where the source lies.
#[test]
fn a_band_swallowed_by_the_margins_is_compared_without_them() {
    let f = frame(1200, 800);
    let hole = hole_of(&spot(0.5, 0.5, 0.008), f);
    let grown = |x, y| disc(x, y, [600, 400], 30);
    let ph = ladder(&hole, grown, |_, _| false, None, 0).expect("a source");
    assert_clear(&hole, &ph, grown);
}

/// Nothing to copy from within the piece's own radius: the radius grows in steps, and the picture read grows with it.
#[test]
fn the_radius_grows_only_where_nothing_is_within_it() {
    let f = frame(1200, 800);
    let hole = hole_of(&spot(0.5, 0.5, 0.004), f);
    // A spot this size searches 8 thicknesses, about 77 px of the 144 px at most.
    let blocked = |x, y| disc(x, y, [600, 400], 70);
    let none = |_, _| false;
    assert_eq!(
        ladder(&hole, blocked, none, None, 0).unwrap_err(),
        HealError::NoSource
    );
    let ph = ladder(&hole, blocked, none, None, 1).expect("a source further out");
    assert_clear(&hole, &ph, blocked);
    assert!(
        ph.segments[0].radius_px > 80.0,
        "{}",
        ph.segments[0].radius_px
    );
}

/// No rung finds anything: still refused, and the widening ends at the largest radius.
#[test]
fn a_place_with_nothing_to_copy_from_is_refused_at_every_rung() {
    let f = frame(1200, 800);
    let hole = hole_of(&spot(0.5, 0.5, 0.008), f);
    let all = |x: i64, y: i64| !disc(x, y, [600, 400], 40);
    let grown = Mask::from_fn(WHOLE, all);
    let ctx = HealContext::new(&hole, Some(&grown), None).unwrap();
    let mut opts = HealOptions::default();
    let mut steps = 0;
    loop {
        let p = pic_for(&ctx, &hole, 0, &opts, texture);
        assert!(matches!(
            ctx.heal_piece(0, &p.picture(), &opts),
            Err(HealError::NoSource | HealError::NoRim)
        ));
        if !ctx.can_widen(0, &opts).unwrap() {
            break;
        }
        opts.widen += 1;
        steps += 1;
        assert!(steps < 10);
    }
    assert!(steps >= 1);
    let cancelled = HealContext::new(&hole, Some(&grown), None)
        .unwrap()
        .with_cancel(&|| true);
    let p = pic_for(&ctx, &hole, 0, &HealOptions::default(), texture);
    assert_eq!(
        cancelled
            .heal_piece(0, &p.picture(), &HealOptions::default())
            .unwrap_err(),
        HealError::Cancelled
    );
}

/// On a flat grey with noise, the fill holds no dots: its worst error stays inside the noise's own range (with the
/// paper's gradient term, the slopes of single noisy pixels were carried into the hole and past that range, OR-F13).
#[test]
fn telea_does_not_carry_the_slopes_of_noise_into_the_hole() {
    let (w, h) = (80usize, 80usize);
    let noise = |x: usize, y: usize| {
        let mut v = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (y as u64).rotate_left(32);
        v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((v ^ (v >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    let mut worst = 0.0f64;
    for (cx, cy) in [(20, 20), (60, 20), (20, 60), (60, 60), (40, 40)] {
        let mut px: Vec<[f64; 3]> = (0..w * h)
            .map(|i| [0.4 + 0.02 * noise(i % w, i / w); 3])
            .collect();
        let unknown: Vec<bool> = (0..w * h)
            .map(|i| (i % w).abs_diff(cx).pow(2) + (i / w).abs_diff(cy).pow(2) <= 20)
            .collect();
        telea_fill(w, h, &mut px, &unknown, 5.0);
        for (i, p) in px.iter().enumerate() {
            if unknown[i] {
                worst = worst.max((p[0] - 0.4).abs());
            }
        }
    }
    println!("worst error on noise of +-0.02: {worst:.4}");
    assert!(worst < 0.02, "{worst}");
}

// ---- the inside of a source (OR-F16) ----------------------------------------------------------------

/// A weave that repeats every 64 by 80 pixels, plain to the eye: a code of 0.4 to 0.5.
fn weave(x: i64, y: i64) -> [f32; 3] {
    let v = 0.4 + 0.1 * hash01(x.rem_euclid(64) / 2, y.rem_euclid(80) / 2, 7);
    [v as f32; 3]
}

/// Every copy of a repeating texture matches the rim alike, and today's search takes the one to the right. A bright
/// streak in the **inside** of that area, clear of its rim band, leaves its rim a perfect match: only what it holds
/// tells it from the clean ones.
#[test]
fn a_source_that_holds_a_streak_loses_to_a_clean_one() {
    let f = frame(1200, 800);
    let hole = hole_of(&spot(0.5, 0.5, 0.016), f);
    let streaked = |x: i64, y: i64| {
        // Inside the area the offset (64, 0) copies from, round (664, 400).
        if (x - 664).abs() <= 9 && (y - 400 - (x - 664) / 2).abs() <= 2 {
            [0.8; 3]
        } else {
            weave(x, y)
        }
    };
    let clean = heal(&hole, 0, weave, HealOptions::default());
    assert_eq!(clean.segments[0].chosen, [64, 0]);
    let ph = heal(&hole, 0, streaked, HealOptions::default());
    assert_ne!(ph.segments[0].chosen, [64, 0]);
    for (x, y) in footprint(&ph) {
        let o = ph.offset_at(x, y).unwrap();
        assert_eq!(
            streaked(x + i64::from(o[0]), y + i64::from(o[1])),
            weave(x, y)
        );
    }
}

/// A mark on a wire: the wire goes through, so a source holds it inside too, and that costs nothing.
#[test]
fn a_mark_on_a_line_still_takes_the_copy_that_continues_it() {
    let f = frame(1200, 800);
    let hole = hole_of(&spot(0.5, 0.5, 0.016), f);
    let wire = |x: i64, y: i64| {
        if (y - 400).abs() <= 2 {
            [0.85; 3]
        } else {
            weave(x, y)
        }
    };
    let ph = heal(&hole, 0, wire, HealOptions::default());
    for (x, y) in footprint(&ph) {
        let o = ph.offset_at(x, y).unwrap();
        assert_eq!(wire(x + i64::from(o[0]), y + i64::from(o[1])), wire(x, y));
    }
}
