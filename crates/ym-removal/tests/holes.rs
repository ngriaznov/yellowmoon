//! The holes row of `docs/37` section 9 (task OR-05): the analytic shapes at 1, 2 and 4 scales.

use ym_color::mask_raster::{SourcePlane, Stroke};
use ym_removal::holes::{
    AUTO_SKIN_MAX, AUTO_SMALL_MAX, AUTO_THIN_MAX, Choice, EDGE_MIN_OUTPUT_PX, Frame,
    HEAL_DIFFUSION_BELOW, HealPath, Hole, HoleSettings, LimitState, Method, ObjectSelection, Piece,
    Resolved, Rule, Selection, SpotSelection, Summary, build_hole, check_limits, choose,
    heal_path_of, rule_of, summarise,
};

/// The base long edge; the scales are 1, 2 and 4 times it. The frame is 4:3.
const BASE: usize = 2000;
const SCALES: [usize; 3] = [1, 2, 4];

fn frame(scale: usize) -> Frame {
    Frame {
        width: BASE * scale,
        height: BASE * scale * 3 / 4,
    }
}

fn stroke(size: f64, points: &[[f64; 2]]) -> Stroke {
    Stroke {
        size,
        hardness: 1.0,
        erase: false,
        points: points.to_vec(),
    }
}

fn spot(x: f64, y: f64, radius: f64) -> Selection {
    Selection::Spot(SpotSelection {
        center: [x, y],
        radius,
    })
}

/// An Object mask whose box is the rectangle `[x0, x1) x [y0, y1)`, in units of 0.001 of the long edge (the photo
/// is 1000 x 750 of them), with five units of empty mask round it: its edges fall on pixel edges at every scale.
fn rect(x0: usize, y0: usize, x1: usize, y1: usize) -> Selection {
    let m = 5;
    let (bx0, by0, bx1, by1) = (x0 - m, y0 - m, x1 + m, y1 + m);
    let (w, h) = (bx1 - bx0, by1 - by0);
    let mut data = vec![0u16; w * h];
    for y in m..h - m {
        for x in m..w - m {
            data[y * w + x] = 65535;
        }
    }
    Selection::Object(ObjectSelection {
        mask: SourcePlane {
            key: 1,
            width: w,
            height: h,
            data,
        },
        box_frac: [
            bx0 as f64 / 1000.0,
            by0 as f64 / 750.0,
            bx1 as f64 / 1000.0,
            by1 as f64 / 750.0,
        ],
    })
}

fn settings(grow: f64) -> HoleSettings {
    HoleSettings { grow, edge: 30.0 }
}

fn hole(sel: &Selection, grow: f64, scale: usize) -> Hole {
    build_hole(sel, &settings(grow), frame(scale)).expect("a hole")
}

/// The hole's pixels as a list of `(x, y)`.
fn pixels(h: &Hole) -> Vec<(i64, i64)> {
    let w = h.mask.window;
    let mut v = Vec::new();
    for y in w.y..w.y1() {
        for x in w.x..w.x1() {
            if h.mask.in_hole(x, y) {
                v.push((x, y));
            }
        }
    }
    v
}

// ---- the selections -----------------------------------------------------------------------------

#[test]
fn a_spot_is_the_disc_of_pixels_within_its_radius() {
    for scale in SCALES {
        let f = frame(scale);
        let (cx, cy, r) = (
            0.3 * f.width as f64,
            0.4 * f.height as f64,
            0.007 * f.long_edge() as f64,
        );
        let h = hole(&spot(0.3, 0.4, 0.007), 0.0, scale);
        let mut want = Vec::new();
        for y in 0..f.height as i64 {
            for x in 0..f.width as i64 {
                let (dx, dy) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
                if dx * dx + dy * dy <= r * r {
                    want.push((x, y));
                }
            }
        }
        assert_eq!(pixels(&h), want, "scale {scale}");
        assert_eq!(h.pieces.len(), 1);
        assert_eq!(h.hole_px(), want.len() as u64);
    }
}

#[test]
fn a_brush_hole_is_drawn_at_the_analysis_resolution_and_matches_the_capsule() {
    // A horizontal stroke of diameter 0.01 L. A hard stamp is 1 inside R - 1 and 0.5 half a pixel inside R, so
    // the hole holds every pixel within R - 1 of the path and none at R or more.
    for scale in SCALES {
        let f = frame(scale);
        let long = f.long_edge() as f64;
        let r = 0.5 * 0.01 * long;
        let (y, xa, xb) = (
            0.5 * f.height as f64,
            0.2 * f.width as f64,
            0.8 * f.width as f64,
        );
        let h = hole(
            &Selection::Brush(vec![stroke(0.01, &[[0.2, 0.5], [0.8, 0.5]])]),
            0.0,
            scale,
        );
        let mut inside = 0;
        for py in 0..f.height as i64 {
            for px in 0..f.width as i64 {
                let (cx, cy) = (px as f64 + 0.5, py as f64 + 0.5);
                let dx = (xa - cx).max(cx - xb).max(0.0);
                let d = dx.hypot(cy - y);
                let m = h.mask.in_hole(px, py);
                if d <= r - 1.0 {
                    assert!(m, "scale {scale}: ({px}, {py}) at {d} of R {r} must be in");
                    inside += 1;
                }
                if d >= r {
                    assert!(
                        !m,
                        "scale {scale}: ({px}, {py}) at {d} of R {r} must be out"
                    );
                }
            }
        }
        assert!(inside > 0);
        assert_eq!(h.pieces.len(), 1);
        // t = D - 1 pixel (the disc shrunk by half a pixel each side), within a pixel.
        assert!(
            (h.pieces[0].thickness_px - (2.0 * r - 2.0)).abs() <= 1.5,
            "{:?}",
            h.pieces[0]
        );
    }
}

#[test]
fn the_threshold_is_one_half() {
    for (code, in_hole) in [(32767u16, false), (32768, true)] {
        let sel = Selection::Object(ObjectSelection {
            mask: SourcePlane {
                key: 2,
                width: 4,
                height: 4,
                data: vec![code; 16],
            },
            box_frac: [0.25, 0.25, 0.75, 0.75],
        });
        let h = hole(&sel, 0.0, 1);
        assert_eq!(!h.is_empty(), in_hole, "code {code}");
        if in_hole {
            // The box is 1000 x 750 pixels at (500, 375).
            assert_eq!(h.mask.hole_px(), 1000 * 750);
            assert!(h.mask.in_hole(500, 375) && h.mask.in_hole(1499, 1124));
            assert!(!h.mask.in_hole(499, 375) && !h.mask.in_hole(1500, 1124));
        }
    }
}

/// The pixels whose centre is within `r` of the pixel rectangle `[x0, x1) x [y0, y1)`'s pixel centres.
fn rect_grown(x0: i64, y0: i64, x1: i64, y1: i64, r: f64, f: Frame) -> Vec<(i64, i64)> {
    let mut v = Vec::new();
    for y in 0..f.height as i64 {
        for x in 0..f.width as i64 {
            let nx = x.clamp(x0, x1 - 1);
            let ny = y.clamp(y0, y1 - 1);
            let d2 = ((x - nx) * (x - nx) + (y - ny) * (y - ny)) as f64;
            if d2 <= r * r {
                v.push((x, y));
            }
        }
    }
    v
}

#[test]
fn an_object_mask_is_resampled_and_grown_by_the_euclidean_radius() {
    // A rectangle of 100 x 40 mask pixels; at scale s its edges are on pixel edges at multiples of 2 s. The mask
    // is resampled bilinearly (as the masks are), so a straight edge is exact and the corners are cut by less
    // than one mask pixel (2 s pixels).
    use std::collections::HashSet;
    for scale in SCALES {
        let f = frame(scale);
        let k = (2 * scale) as i64;
        let sel = rect(300, 200, 400, 240);
        let (x0, y0, x1, y1) = (300 * k, 200 * k, 400 * k, 240 * k);
        let set = |h: &Hole| -> HashSet<(i64, i64)> { pixels(h).into_iter().collect() };
        let plain = set(&hole(&sel, 0.0, scale));
        let all: HashSet<_> = rect_grown(x0, y0, x1, y1, 0.0, f).into_iter().collect();
        let core: HashSet<_> = rect_grown(x0 + k, y0 + k, x1 - k, y1 - k, 0.0, f)
            .into_iter()
            .collect();
        assert!(
            plain.is_subset(&all) && core.is_subset(&plain),
            "scale {scale}"
        );
        // The straight edges are exact: the middle of each side.
        let (mx, my) = ((x0 + x1) / 2, (y0 + y1) / 2);
        for (x, y, inside) in [
            (x0, my, true),
            (x0 - 1, my, false),
            (x1 - 1, my, true),
            (x1, my, false),
            (mx, y0, true),
            (mx, y0 - 1, false),
            (mx, y1 - 1, true),
            (mx, y1, false),
        ] {
            assert_eq!(plain.contains(&(x, y)), inside, "scale {scale} ({x}, {y})");
        }
        // The Object default, Grow 20: 0.002 L, a real radius.
        let r = 0.002 * f.long_edge() as f64;
        let grown = set(&hole(&sel, 20.0, scale));
        let outer: HashSet<_> = rect_grown(x0, y0, x1, y1, r, f).into_iter().collect();
        let inner: HashSet<_> = rect_grown(x0 + k, y0 + k, x1 - k, y1 - k, r, f)
            .into_iter()
            .collect();
        assert!(
            grown.is_subset(&outer) && inner.is_subset(&grown),
            "scale {scale}"
        );
        // The grown hole is the plain hole grown by r, exactly.
        let base: Vec<(i64, i64)> = plain.iter().copied().collect();
        let mut want = 0usize;
        let reach = r.ceil() as i64 + 1;
        for y in y0 - reach..y1 + reach {
            for x in x0 - reach..x1 + reach {
                let near = (-reach..=reach).any(|dy| {
                    (-reach..=reach).any(|dx| {
                        (dx * dx + dy * dy) as f64 <= r * r && plain.contains(&(x + dx, y + dy))
                    })
                });
                want += usize::from(near);
                assert_eq!(grown.contains(&(x, y)), near, "scale {scale} ({x}, {y})");
            }
        }
        assert_eq!(grown.len(), want);
        assert!(!base.is_empty());
    }
}

#[test]
fn grow_and_erode_by_the_euclidean_radius_at_every_scale() {
    for scale in SCALES {
        let f = frame(scale);
        let long = f.long_edge() as f64;
        let (cx, cy) = (0.3 * f.width as f64, 0.4 * f.height as f64);
        let base = spot(0.3, 0.4, 0.01);
        // Grow 50 is 0.005 L. The grown hole is the pixels within 0.005 L of a pixel of the disc.
        let h = hole(&base, 50.0, scale);
        let disc = pixels(&hole(&base, 0.0, scale));
        let r = 0.005 * long;
        let mut want = 0;
        let reach = (0.01 * long + r) as i64 + 3;
        for y in cy as i64 - reach..cy as i64 + reach {
            for x in cx as i64 - reach..cx as i64 + reach {
                let near = disc.iter().any(|&(a, b)| {
                    let (dx, dy) = ((a - x) as f64, (b - y) as f64);
                    dx * dx + dy * dy <= r * r
                });
                if near {
                    want += 1;
                    assert!(h.mask.in_hole(x, y), "scale {scale} ({x}, {y})");
                }
            }
        }
        assert_eq!(h.mask.hole_px(), want, "scale {scale}");
        // Grow -50: what is left is the pixels of the disc with no outside pixel within 0.005 L.
        let e = hole(&base, -50.0, scale);
        let mut kept = 0;
        for &(x, y) in &disc {
            let mut clear = true;
            'o: for dy in -(r.ceil() as i64)..=(r.ceil() as i64) {
                for dx in -(r.ceil() as i64)..=(r.ceil() as i64) {
                    let (ox, oy) = (x + dx, y + dy);
                    let (fx, fy) = (ox as f64 + 0.5 - cx, oy as f64 + 0.5 - cy);
                    let outside = fx * fx + fy * fy > (0.01 * long) * (0.01 * long);
                    if outside && ((dx * dx + dy * dy) as f64) <= r * r {
                        clear = false;
                        break 'o;
                    }
                }
            }
            assert_eq!(e.mask.in_hole(x, y), clear, "scale {scale} ({x}, {y})");
            kept += u64::from(clear);
        }
        assert_eq!(e.mask.hole_px(), kept);
        // A Grow that takes the whole hole away makes an empty hole.
        assert!(hole(&spot(0.3, 0.4, 0.004), -100.0, scale).is_empty());
    }
}

#[test]
fn islands_are_filled_solid_and_a_gap_stops_it() {
    let ring = |gap: bool| {
        let mut pts: Vec<[f64; 2]> =
            vec![[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6], [0.4, 0.4]];
        if gap {
            pts.truncate(4); // the last side is missing
        }
        Selection::Brush(vec![stroke(0.01, &pts)])
    };
    for scale in SCALES {
        let f = frame(scale);
        let closed = hole(&ring(false), 0.0, scale);
        let (cx, cy) = (
            (0.5 * f.width as f64) as i64,
            (0.5 * f.height as f64) as i64,
        );
        assert!(closed.mask.in_hole(cx, cy), "scale {scale}");
        assert_eq!(closed.pieces.len(), 1);
        // The inside is solid: every pixel of the square's inside is in the hole.
        for y in (0.4 * f.height as f64) as i64 + 1..(0.6 * f.height as f64) as i64 - 1 {
            for x in (0.4 * f.width as f64) as i64 + 1..(0.6 * f.width as f64) as i64 - 1 {
                assert!(closed.mask.in_hole(x, y));
            }
        }
        // With the last side missing the inside is open and stays out.
        let open = hole(&ring(true), 0.0, scale);
        assert!(!open.mask.in_hole(cx, cy));
        // The filled ring is much thicker than its stroke.
        assert!(closed.pieces[0].thickness > 0.1 && open.pieces[0].thickness < 0.02);
    }
}

#[test]
fn an_empty_selection_makes_no_hole_and_bad_numbers_are_refused() {
    let f = frame(1);
    let none = [
        Selection::Brush(vec![]),
        Selection::Brush(vec![stroke(0.01, &[])]),
        spot(0.5, 0.5, 0.0),
    ];
    for s in none {
        let h = build_hole(&s, &settings(0.0), f).expect("ok");
        assert!(h.is_empty() && h.mask.hole_px() == 0 && h.mask.filled_px() == 0);
    }
    assert!(build_hole(&spot(f64::NAN, 0.5, 0.01), &settings(0.0), f).is_err());
    assert!(build_hole(&spot(0.5, 0.5, 0.01), &settings(f64::INFINITY), f).is_err());
    assert!(
        build_hole(
            &spot(0.5, 0.5, 0.01),
            &settings(0.0),
            Frame {
                width: 0,
                height: 5
            }
        )
        .is_err()
    );
    let bad = Selection::Object(ObjectSelection {
        mask: SourcePlane {
            key: 0,
            width: 3,
            height: 3,
            data: vec![0; 8],
        },
        box_frac: [0.0, 0.0, 1.0, 1.0],
    });
    assert!(build_hole(&bad, &settings(0.0), f).is_err());
}

// ---- the pieces, the thickness and the rule -----------------------------------------------------

struct Shape {
    name: &'static str,
    sel: Selection,
    /// The thickness as a fraction of the long edge.
    t: f64,
    /// The length as a fraction of the long edge (checked within 10 %), 0 to skip.
    length: f64,
    skin: bool,
    method: Resolved,
    rule: Rule,
    path: HealPath,
}

fn shapes() -> Vec<Shape> {
    // Hard brush strokes are D - 1 pixel thick; a pixel is 1/L, so the strokes are listed by D and the test
    // allows a pixel and a half.
    vec![
        Shape {
            name: "dust",
            sel: spot(0.3, 0.4, 0.0012),
            t: 0.0024,
            length: 0.0,
            skin: false,
            method: Resolved::Heal,
            rule: Rule::Thin,
            path: HealPath::Patch,
        },
        Shape {
            name: "fine dust",
            sel: spot(0.3, 0.4, 0.0004),
            t: 0.0008,
            length: 0.0,
            skin: false,
            method: Resolved::Heal,
            rule: Rule::Thin,
            path: HealPath::Diffusion,
        },
        Shape {
            name: "hair",
            sel: Selection::Brush(vec![stroke(0.0025, &[[0.1, 0.2], [0.4, 0.35], [0.7, 0.3]])]),
            t: 0.0025,
            length: 0.0,
            skin: false,
            method: Resolved::Heal,
            rule: Rule::Thin,
            path: HealPath::Patch,
        },
        Shape {
            name: "wire",
            sel: Selection::Brush(vec![stroke(0.006, &[[0.05, 0.3], [0.95, 0.31]])]),
            t: 0.006,
            length: 0.9,
            skin: false,
            method: Resolved::Heal,
            rule: Rule::Small,
            path: HealPath::Segments,
        },
        Shape {
            name: "marking",
            sel: rect(100, 450, 500, 457),
            t: 0.007,
            length: 0.4,
            skin: false,
            method: Resolved::Heal,
            rule: Rule::Small,
            path: HealPath::Segments,
        },
        Shape {
            name: "mole on skin",
            sel: spot(0.5, 0.5, 0.007),
            t: 0.014,
            length: 0.0,
            skin: true,
            method: Resolved::Heal,
            rule: Rule::SkinSmall,
            path: HealPath::Segments,
        },
        Shape {
            name: "mole off skin",
            sel: spot(0.5, 0.5, 0.007),
            t: 0.014,
            length: 0.0,
            skin: false,
            method: Resolved::Fill,
            rule: Rule::Large,
            path: HealPath::Segments,
        },
        Shape {
            name: "big mole on skin",
            sel: spot(0.5, 0.5, 0.011),
            t: 0.022,
            length: 0.0,
            skin: true,
            method: Resolved::Fill,
            rule: Rule::Large,
            path: HealPath::Segments,
        },
        Shape {
            name: "sign",
            sel: rect(150, 100, 270, 180),
            t: 0.08,
            length: 0.12,
            skin: false,
            method: Resolved::Fill,
            rule: Rule::Large,
            path: HealPath::Segments,
        },
    ]
}

#[test]
fn thickness_and_the_auto_rule_are_the_same_at_every_scale() {
    for shape in shapes() {
        let mut seen: Vec<Choice> = Vec::new();
        for scale in SCALES {
            let h = hole(&shape.sel, 0.0, scale);
            let l = frame(scale).long_edge() as f64;
            assert_eq!(h.pieces.len(), 1, "{} at {scale}", shape.name);
            let p = &h.pieces[0];
            assert!(
                (p.thickness_px - shape.t * l).abs() <= 2.5,
                "{} at {scale}: t = {} px, want {}",
                shape.name,
                p.thickness_px,
                shape.t * l
            );
            assert!((p.thickness - p.thickness_px / l).abs() < 1e-12);
            if shape.length > 0.0 {
                assert!(
                    (p.length - shape.length).abs() <= 0.1 * shape.length,
                    "{} at {scale}: length {}",
                    shape.name,
                    p.length
                );
            }
            assert!(p.length_px >= p.thickness_px);
            let c = choose(&h, Method::Auto, |_| shape.skin, |_| false);
            assert_eq!(c[0].method, shape.method, "{} at {scale}", shape.name);
            assert_eq!(c[0].rule, shape.rule, "{} at {scale}", shape.name);
            assert_eq!(c[0].heal_path, shape.path, "{} at {scale}", shape.name);
            assert_eq!(c[0].on_skin, shape.skin);
            seen.push(c[0]);
        }
        assert!(
            seen.iter().all(|c| *c == seen[0]),
            "{}: the choice moved with the scale",
            shape.name
        );
    }
}

#[test]
fn a_hole_cut_by_the_photos_edge_keeps_its_thickness() {
    for scale in SCALES {
        let f = frame(scale);
        let l = f.long_edge() as f64;
        // Half a disc of diameter 0.04 L at the left edge, and a quarter at the corner.
        for (x, y) in [(0.0, 0.5), (0.0, 0.0)] {
            let h = hole(&spot(x, y, 0.02), 0.0, scale);
            assert_eq!(h.pieces.len(), 1);
            assert!(
                (h.pieces[0].thickness_px - 0.04 * l).abs() <= 2.5,
                "{:?}",
                h.pieces[0]
            );
            assert_eq!(
                choose(&h, Method::Auto, |_| false, |_| false)[0].method,
                Resolved::Fill
            );
        }
    }
}

#[test]
fn pieces_are_8_connected_and_in_reading_order() {
    let sel = Selection::Brush(vec![
        stroke(0.004, &[[0.8, 0.8]]),
        stroke(0.004, &[[0.2, 0.2]]),
        stroke(0.004, &[[0.5, 0.5]]),
    ]);
    for scale in SCALES {
        let h = hole(&sel, 0.0, scale);
        assert_eq!(h.pieces.len(), 3);
        let xs: Vec<i64> = h.pieces.iter().map(|p| p.bbox.x).collect();
        assert!(xs[0] < xs[1] && xs[1] < xs[2], "{xs:?}");
        for (i, p) in h.pieces.iter().enumerate() {
            assert_eq!(p.index, i);
        }
        assert_eq!(h.hole_px(), h.mask.hole_px());
    }
}

#[test]
fn pieces_touching_at_a_corner_are_one_and_a_gap_makes_two() {
    // A 40 x 30 photo and a mask of the same size over all of it: its pixels are the hole's pixels.
    let f = Frame {
        width: 40,
        height: 30,
    };
    let pattern = |on: &[(usize, usize)]| {
        let mut data = vec![0u16; 40 * 30];
        for &(x, y) in on {
            data[y * 40 + x] = 65535;
        }
        Selection::Object(ObjectSelection {
            mask: SourcePlane {
                key: 3,
                width: 40,
                height: 30,
                data,
            },
            box_frac: [0.0, 0.0, 1.0, 1.0],
        })
    };
    let go = |on: &[(usize, usize)]| build_hole(&pattern(on), &settings(0.0), f).expect("hole");
    let diagonal = go(&[(10, 10), (11, 11)]);
    assert_eq!(diagonal.pieces.len(), 1);
    assert_eq!(diagonal.pieces[0].area_px, 2);
    let apart = go(&[(10, 10), (12, 11), (3, 20)]);
    assert_eq!(apart.pieces.len(), 3);
    // Reading order: by the first pixel's row, then column.
    let firsts: Vec<(i64, i64)> = apart.pieces.iter().map(|p| (p.bbox.y, p.bbox.x)).collect();
    assert_eq!(firsts, vec![(10, 10), (11, 12), (20, 3)]);
    // A one pixel hole is a piece of thickness 1.
    assert_eq!(go(&[(5, 5)]).pieces[0].thickness_px, 1.0);
}

#[test]
fn the_edge_band_is_min_of_half_a_percent_and_half_the_thickness() {
    for scale in SCALES {
        let f = frame(scale);
        let l = f.long_edge() as f64;
        for (r, thin) in [(0.0012, true), (0.007, false)] {
            let h = hole(&spot(0.5, 0.5, r), 0.0, scale);
            let p = &h.pieces[0];
            let b = (0.005 * l).min(0.5 * p.thickness_px);
            assert!((p.band_px - b).abs() < 1e-9);
            assert_eq!(thin, 0.5 * p.thickness_px < 0.005 * l);
            // H_d is H grown by the band, exactly.
            let hole_px = pixels(&h);
            let reach = b.ceil() as i64 + 1;
            let w = h.mask.window;
            for y in w.y..w.y1() {
                for x in w.x..w.x1() {
                    let near = hole_px.iter().any(|&(a, c)| {
                        let (dx, dy) = ((a - x) as f64, (c - y) as f64);
                        dx * dx + dy * dy <= b * b
                    });
                    assert_eq!(h.mask.in_filled(x, y), near, "scale {scale} ({x}, {y})");
                }
            }
            let _ = reach;
            // Nothing outside the box.
            assert!(!h.mask.in_filled(w.x - 1, w.y) && !h.mask.in_filled(w.x1(), w.y1()));
            // The ramp at Edge 0, 30 and 100.
            // (at least 1.5 pixels, `EDGE_MIN_OUTPUT_PX`, and never past the band)
            assert_eq!(p.edge_px(0.0), EDGE_MIN_OUTPUT_PX);
            assert!((p.edge_px(100.0) - p.band_px).abs() < 1e-12);
            assert!((p.edge_px(30.0) - (0.3 * p.band_px).max(EDGE_MIN_OUTPUT_PX)).abs() < 1e-12);
        }
    }
}

#[test]
fn the_rule_at_its_boundaries() {
    assert_eq!(rule_of(AUTO_THIN_MAX, false), Rule::Thin);
    assert_eq!(rule_of(AUTO_THIN_MAX + 1e-9, false), Rule::Small);
    assert_eq!(rule_of(AUTO_SMALL_MAX, false), Rule::Small);
    assert_eq!(rule_of(AUTO_SMALL_MAX + 1e-9, false), Rule::Large);
    assert_eq!(rule_of(AUTO_SMALL_MAX + 1e-9, true), Rule::SkinSmall);
    assert_eq!(rule_of(AUTO_SKIN_MAX, true), Rule::SkinSmall);
    assert_eq!(rule_of(AUTO_SKIN_MAX + 1e-9, true), Rule::Large);
    assert_eq!(rule_of(0.0001, true), Rule::Thin);
    assert_eq!(
        heal_path_of(HEAL_DIFFUSION_BELOW - 1e-9),
        HealPath::Diffusion
    );
    assert_eq!(heal_path_of(HEAL_DIFFUSION_BELOW), HealPath::Patch);
    assert_eq!(heal_path_of(AUTO_THIN_MAX), HealPath::Patch);
    assert_eq!(heal_path_of(AUTO_THIN_MAX + 1e-9), HealPath::Segments);
}

#[test]
fn a_removal_with_a_thin_and_a_big_piece_heals_and_fills_and_a_forced_method_wins() {
    let sel = Selection::Brush(vec![
        stroke(0.002, &[[0.1, 0.1], [0.3, 0.1]]),
        stroke(0.05, &[[0.7, 0.7]]),
    ]);
    let h = hole(&sel, 0.0, 1);
    assert_eq!(h.pieces.len(), 2);
    let auto = choose(&h, Method::Auto, |_| false, |_| false);
    assert_eq!(auto[0].method, Resolved::Heal);
    assert_eq!(auto[1].method, Resolved::Fill);
    assert_eq!(summarise(&auto), Summary::Both);
    assert_eq!(
        summarise(&auto).auto_line(),
        Some("Auto: healing and filling")
    );
    assert_eq!(summarise(&auto).row_label(), Some("Heal and fill"));
    // On skin only the second piece is asked about.
    let skin = choose(&h, Method::Auto, |p: &Piece| p.index == 1, |_| false);
    assert!(skin[1].on_skin && !skin[0].on_skin);
    assert_eq!(skin[1].method, Resolved::Fill);
    for (m, want) in [
        (Method::Heal, Resolved::Heal),
        (Method::Fill, Resolved::Fill),
    ] {
        assert!(
            choose(&h, m, |_| false, |_| false)
                .iter()
                .all(|c| c.method == want)
        );
    }
    assert_eq!(summarise(&[]).auto_line(), None);
    assert_eq!(summarise(&auto[..1]).auto_line(), Some("Auto: healing"));
    assert_eq!(summarise(&auto[1..]).auto_line(), Some("Auto: filling"));
}

// ---- the limits ----------------------------------------------------------------------------------

#[test]
fn the_limits_are_8_percent_a_hole_and_25_percent_a_node() {
    let f = Frame {
        width: 1000,
        height: 1000,
    };
    let a = f.area_px();
    let pct = |p: f64| (p / 100.0 * a as f64) as u64;
    assert_eq!(check_limits(&[pct(7.9)], f), vec![LimitState::Within]);
    assert_eq!(check_limits(&[pct(8.1)], f), vec![LimitState::HoleTooBig]);
    assert_eq!(check_limits(&[pct(8.0)], f), vec![LimitState::Within]);
    // Three of 8 % are 24 %: fine. Four of 7 % are 28 %: every one is too big, whatever the order.
    assert_eq!(check_limits(&[pct(8.0); 3], f), vec![LimitState::Within; 3]);
    let four = check_limits(&[pct(7.0), pct(7.0), pct(7.0), pct(7.0)], f);
    assert_eq!(four, vec![LimitState::NodeTooBig; 4]);
    let mixed = check_limits(&[pct(1.0), pct(9.0), pct(8.0), pct(8.0)], f);
    assert_eq!(
        mixed,
        vec![
            LimitState::NodeTooBig,
            LimitState::HoleTooBig,
            LimitState::NodeTooBig,
            LimitState::NodeTooBig
        ]
    );
    assert!(mixed.iter().all(|s| s.is_too_big()));
    assert!(check_limits(&[], f).is_empty());
}

#[test]
fn the_same_input_gives_the_same_hole() {
    let sel = Selection::Brush(vec![
        stroke(0.01, &[[0.2, 0.3], [0.6, 0.7]]),
        stroke(0.02, &[[0.8, 0.2]]),
    ]);
    for scale in SCALES {
        assert_eq!(hole(&sel, 20.0, scale), hole(&sel, 20.0, scale));
    }
}

#[test]
fn the_ramp_has_a_floor_of_one_and_a_half_pixels_but_never_passes_the_band() {
    use ym_removal::holes::ramp_px;
    assert_eq!(ramp_px(10.0, 0.0), EDGE_MIN_OUTPUT_PX);
    assert!((ramp_px(10.0, 100.0) - 10.0).abs() < 1e-12);
    assert!((ramp_px(10.0, 50.0) - 5.0).abs() < 1e-12);
    // A thin piece's band is under the floor: the ramp is the band, at any Edge.
    assert!((ramp_px(1.0, 0.0) - 1.0).abs() < 1e-12);
    assert!((ramp_px(1.0, 100.0) - 1.0).abs() < 1e-12);
    // Edge is clamped to 0 to 100.
    assert_eq!(ramp_px(10.0, -5.0), ramp_px(10.0, 0.0));
    assert_eq!(ramp_px(10.0, 500.0), ramp_px(10.0, 100.0));
}
