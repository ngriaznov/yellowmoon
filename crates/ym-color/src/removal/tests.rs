//! The OR-07 (first half) rows of `docs/37` section 9, at the maths level.

use super::double::{
    content_constant, content_from_fn, content_ramp, disc_mask, fill_piece, heal_constant_piece,
    offset_ramp, textured_scene,
};
use super::grain;
use super::tone::{self, mean_value_weights, membrane_weights, point_in_polygon, trace_outline};
use super::*;
use super::{geo, structure};
use crate::logc::{logc4_decode, logc4_encode};

const FRAME: Window = Window {
    x: 0,
    y: 0,
    w: 96,
    h: 96,
};

fn heal_piece(centre: [f64; 2], radius: f64, band: f64, offset: [i16; 2]) -> PieceAnalysis {
    heal_constant_piece(FRAME, centre, radius, band, offset, 6.0).unwrap()
}

fn ctx<'a>(v: &'a Picture, edge_px: f64) -> Render<'a> {
    Render {
        v,
        texture: None,
        key: None,
        edge_px,
        seed: 7,
        unbounded_grain: false,
    }
}

fn bits(p: [f64; 3]) -> [u64; 3] {
    [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]
}

/// A scene with every kind of bit pattern: NaN, infinities, subnormals, huge and negative values.
fn wild_scene() -> Picture {
    Picture::from_fn(FRAME, |x, y| {
        let mut p = [0.0; 3];
        for (c, e) in p.iter_mut().enumerate() {
            let hi = grain::hash(3, x as u32, y as u32, 2 * c as u32);
            let lo = grain::hash(3, x as u32, y as u32, 2 * c as u32 + 1);
            *e = f64::from_bits((u64::from(hi) << 32) | u64::from(lo));
        }
        p
    })
}

/// A scene periodic in x with the given period.
fn periodic_scene(period: i64) -> Picture {
    Picture::from_fn(FRAME, |x, y| {
        let xm = x.rem_euclid(period);
        let mut p = [0.4; 3];
        for (c, e) in p.iter_mut().enumerate() {
            *e += 0.03 * grain::unit_noise(11, xm, y, c);
        }
        p
    })
}

// --- identity -----------------------------------------------------------------------------------

#[test]
fn identity_outside_filled_area_is_the_inputs_bits() {
    let v = wild_scene();
    let piece = heal_piece([48.0, 48.0], 8.0, 3.0, [20, 0]);
    let out = render_pieces(std::slice::from_ref(&piece), &ctx(&v, 3.0));
    let mut inside = 0;
    for y in 0..96 {
        for x in 0..96 {
            if piece.mask.in_filled(x, y) {
                inside += 1;
            } else {
                assert_eq!(
                    bits(out.get(x, y).unwrap()),
                    bits(v.get(x, y).unwrap()),
                    "pixel ({x}, {y})"
                );
            }
        }
    }
    assert!(inside > 200);
}

#[test]
fn no_removal_and_zero_key_are_the_inputs_bits() {
    let v = wild_scene();
    let none = render_pieces(&[], &ctx(&v, 3.0));
    assert!(
        v.data()
            .iter()
            .zip(none.data())
            .all(|(a, b)| bits(*a) == bits(*b))
    );
    let piece = heal_piece([48.0, 48.0], 8.0, 3.0, [20, 0]);
    let zero = |_: i64, _: i64| 0.0;
    let c = Render {
        key: Some(&zero),
        ..ctx(&v, 3.0)
    };
    let out = render_pieces(std::slice::from_ref(&piece), &c);
    assert!(
        v.data()
            .iter()
            .zip(out.data())
            .all(|(a, b)| bits(*a) == bits(*b))
    );
}

#[test]
fn weight_is_one_in_the_hole_zero_outside_and_a_continuous_ramp_between() {
    let piece = heal_piece([48.0, 48.0], 8.0, 4.0, [20, 0]);
    let m = &piece.mask;
    let edge = 3.0;
    for y in 0..96 {
        for x in 0..96 {
            let w = m.weight(x, y, edge);
            match m.cell(x, y) {
                CELL_HOLE => assert_eq!(w, 1.0),
                0 => assert_eq!(w, 0.0),
                _ => assert!((0.0..1.0).contains(&w)),
            }
        }
    }
    // Along a ray out of the centre the weight never rises and steps by at most 1 / edge per pixel.
    let mut last = 1.0;
    for x in 48..70 {
        let w = m.weight(x, 48, edge);
        assert!(
            w <= last + 1e-12 && last - w <= 1.0 / edge + 1e-6,
            "x {x}: {last} -> {w}"
        );
        last = w;
    }
    assert_eq!(
        m.weight(48 + 8 + 3, 48, edge),
        0.0,
        "distance 3 is the ramp's end"
    );
    assert_eq!(
        m.weight(48 + 8 + 1, 48, 0.0),
        0.0,
        "a ramp of 0 is a hard edge"
    );
}

#[test]
fn key_is_w_times_k_and_the_blend_is_the_laws() {
    let v = textured_scene(FRAME, [0.4; 3], 0.02, 5);
    let piece = heal_piece([48.0, 48.0], 8.0, 4.0, [20, 0]);
    let half = |_: i64, _: i64| 0.5;
    let c = Render {
        key: Some(&half),
        ..ctx(&v, 3.0)
    };
    let red = Reduction::zero(&piece);
    for (x, y) in [(48, 48), (48 + 9, 48), (48 + 11, 48), (10, 10)] {
        let m = key_at(&piece, &c, x, y);
        assert_eq!(m, piece.mask.weight(x, y, 3.0) * 0.5);
    }
    let mut out = v.clone();
    render_piece(&piece, &red, &c, &mut out);
    let (x, y) = (48, 48);
    let f = fill_value(&piece, &red, &c, x, y);
    let vv = v.get(x, y).unwrap();
    let o = out.get(x, y).unwrap();
    for ch in 0..3 {
        assert_eq!(o[ch], vv[ch] + 0.5 * (f[ch] - vv[ch]));
    }
}

// --- the gather and the offsets --------------------------------------------------------------------

#[test]
fn constant_offset_at_scale_one_is_an_exact_copy() {
    let v = textured_scene(FRAME, [0.4; 3], 0.05, 9);
    let piece = heal_piece([30.0, 40.0], 7.0, 3.0, [25, -3]);
    let out = render_pieces_with(&piece, &v, Reduction::zero(&piece));
    for y in 0..96 {
        for x in 0..96 {
            if piece.mask.in_hole(x, y) {
                assert_eq!(
                    bits(out.get(x, y).unwrap()),
                    bits(v.get(x + 25, y - 3).unwrap()),
                    "({x}, {y})"
                );
            }
        }
    }
}

fn render_pieces_with(piece: &PieceAnalysis, v: &Picture, red: Reduction) -> Picture {
    let mut out = v.clone();
    render_piece(piece, &red, &ctx(v, 3.0), &mut out);
    out
}

#[test]
fn gather_is_exact_at_integers_and_bilinear_between() {
    let v = Picture::from_fn(Window::new(0, 0, 4, 4), |x, y| {
        [x as f64 * 10.0 + y as f64, f64::INFINITY * 0.0 + 1.0, 2.0]
    });
    assert_eq!(bits(v.sample(2.0, 1.0)), bits(v.get(2, 1).unwrap()));
    let s = v.sample(1.5, 2.25);
    assert!((s[0] - (15.0 + 2.25)).abs() < 1e-12);
    // A neighbour's NaN does not leak into an integer place.
    let mut w = v.clone();
    w.set(2, 1, [f64::NAN; 3]);
    assert_eq!(bits(w.sample(1.0, 1.0)), bits(v.get(1, 1).unwrap()));
    // The edge repeats.
    assert_eq!(bits(v.sample(-3.0, 9.0)), bits(v.get(0, 3).unwrap()));
}

#[test]
fn offset_ramp_and_content_grid_double() {
    let w = Window::new(0, 0, 10, 10);
    let o = offset_ramp(w, [5, -2], [0.5, 0.0]);
    assert_eq!(o.get(0, 0), [5, -2]);
    assert_eq!(o.get(4, 0), [7, -2]);
    let g = content_ramp(
        w,
        [0.1, 0.2, 0.3],
        [[0.01, 0.0], [0.0, 0.02], [0.005, 0.005]],
    )
    .unwrap();
    for (x, y) in [(0.0, 0.0), (3.0, 4.0), (9.0, 9.0), (4.5, 2.25)] {
        let s = g.sample(x, y);
        let want = [0.1 + 0.01 * x, 0.2 + 0.02 * y, 0.3 + 0.005 * x + 0.005 * y];
        for c in 0..3 {
            assert!(
                (s[c] - want[c]).abs() < 2e-7,
                "{x},{y},{c}: {} vs {}",
                s[c],
                want[c]
            );
        }
    }
    assert!(ContentGrid::new([0.0; 2], [0.0, 1.0], 1, 1, vec![0.0; 3]).is_err());
    assert!(content_constant(Window::new(0, 0, 0, 0), [0.0; 3]).is_err());
}

// --- the mask --------------------------------------------------------------------------------------

#[test]
fn distance_plane_matches_brute_force() {
    let w = Window::new(5, 7, 23, 17);
    let cell = |x: i64, y: i64| -> u8 {
        let h = grain::hash(1, x as u32, y as u32, 0);
        if h.is_multiple_of(23) {
            CELL_HOLE
        } else if h.is_multiple_of(3) {
            CELL_BAND
        } else {
            0
        }
    };
    let m = RemovalMask::from_fn(w, cell).unwrap();
    let holes: Vec<(i64, i64)> = (w.y..w.y1())
        .flat_map(|y| (w.x..w.x1()).map(move |x| (x, y)))
        .filter(|&(x, y)| cell(x, y) == CELL_HOLE)
        .collect();
    assert!(!holes.is_empty());
    for y in w.y..w.y1() {
        for x in w.x..w.x1() {
            if cell(x, y) == CELL_BAND {
                let d = holes
                    .iter()
                    .map(|&(a, b)| (((a - x).pow(2) + (b - y).pow(2)) as f64).sqrt())
                    .fold(f64::INFINITY, f64::min);
                // weight at edge 100: 1 - d / 100.
                let got = m.weight(x, y, 100.0);
                assert!(
                    (got - (1.0 - d / 100.0)).abs() < 1e-6,
                    "({x}, {y}): {got} vs {d}"
                );
            }
        }
    }
    assert!(RemovalMask::from_cells(w, vec![0; 3]).is_err());
    assert!(RemovalMask::from_cells(w, vec![9; w.len()]).is_err());
}

#[test]
fn outline_is_a_closed_8_connected_boundary() {
    let m = disc_mask(Window::new(0, 0, 40, 40), [20.0, 20.0], 8.0, 3.0).unwrap();
    let path = trace_outline(&m);
    assert!(path.len() > 40);
    for i in 0..path.len() {
        let (a, b) = (path[i], path[(i + 1) % path.len()]);
        assert!(
            (a[0] - b[0]).abs() <= 1 && (a[1] - b[1]).abs() <= 1 && a != b,
            "step {i}"
        );
        assert!(m.in_filled(a[0], a[1]));
        // On the boundary: some 4-neighbour is outside.
        assert!(
            [[1, 0], [-1, 0], [0, 1], [0, -1]]
                .iter()
                .any(|d| !m.in_filled(a[0] + d[0], a[1] + d[1]))
        );
    }
    // One pixel and an empty mask.
    let one = RemovalMask::from_fn(Window::new(0, 0, 3, 3), |x, y| {
        if (x, y) == (1, 1) { CELL_HOLE } else { 0 }
    })
    .unwrap();
    assert_eq!(trace_outline(&one), vec![[1, 1]]);
    let none = RemovalMask::from_fn(Window::new(0, 0, 3, 3), |_, _| 0).unwrap();
    assert!(trace_outline(&none).is_empty());
}

#[test]
fn rim_and_grid_sizes_follow_the_spec() {
    assert_eq!(tone::rim_count(10), 8);
    assert_eq!(tone::rim_count(41), 9);
    assert_eq!(tone::rim_count(100_000), 128);
    assert_eq!(tone::grid_side(5), 4);
    assert_eq!(tone::grid_side(101), 26);
    assert_eq!(tone::grid_side(10_000), 64);
    let piece = heal_piece([48.0, 48.0], 20.0, 3.0, [0, 0]);
    assert_eq!(piece.tone.nx(), tone::grid_side(piece.mask.window.w));
    assert_eq!(piece.tone.rim_count(), piece.rim.len());
    assert!(piece.rim.len() >= 8 && piece.rim.len() <= 128);
}

// --- the membrane ----------------------------------------------------------------------------------

fn regular_polygon(n: usize, r: f64) -> Vec<[f64; 2]> {
    (0..n)
        .map(|k| {
            let a = std::f64::consts::TAU * k as f64 / n as f64;
            [r * a.cos(), r * a.sin()]
        })
        .collect()
}

#[test]
fn mean_value_weights_sum_to_one_are_positive_and_reproduce_linear_functions() {
    let poly = regular_polygon(24, 10.0);
    let mut checked = 0;
    for j in -9..=9 {
        for i in -9..=9 {
            let u = [f64::from(i) * 0.97 + 0.013, f64::from(j) * 0.93 - 0.007];
            if !point_in_polygon(u, &poly) {
                continue;
            }
            let w = mean_value_weights(u, &poly);
            assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(w.iter().all(|&e| e > 0.0), "{u:?}");
            let lx: f64 = w.iter().zip(&poly).map(|(l, p)| l * p[0]).sum();
            let ly: f64 = w.iter().zip(&poly).map(|(l, p)| l * p[1]).sum();
            assert!((lx - u[0]).abs() < 1e-10 && (ly - u[1]).abs() < 1e-10);
            checked += 1;
        }
    }
    assert!(checked > 200);
}

#[test]
fn grid_weights_of_a_piece_sum_to_one() {
    let piece = heal_piece([48.0, 48.0], 18.0, 3.0, [0, 0]);
    let t = &piece.tone;
    for j in 0..t.ny() {
        for i in 0..t.nx() {
            let s: f64 = t.weights_at(i, j).iter().sum();
            assert!((s - 1.0).abs() < 1e-9, "node ({i}, {j}): {s}");
        }
    }
}

#[test]
fn membrane_equals_delta_k_at_the_rim() {
    let piece = heal_piece([48.0, 48.0], 14.0, 3.0, [0, 0]);
    let poly: Vec<[f64; 2]> = piece
        .rim
        .iter()
        .map(|s| [s.pos[0] as f64, s.pos[1] as f64])
        .collect();
    let delta: Vec<[f64; 3]> = (0..poly.len())
        .map(|k| [0.01 * k as f64 - 0.05, (k as f64).sin() * 0.05, 0.02])
        .collect();
    let mut worst_grid = 0.0f64;
    for (k, r) in poly.iter().enumerate() {
        // The exact membrane: the weights are 1 on the rim sample itself.
        let w = membrane_weights(*r, &poly);
        let mut n = [0.0; 3];
        for (l, d) in w.iter().zip(&delta) {
            for c in 0..3 {
                n[c] += l * d[c];
            }
        }
        assert_eq!(n, delta[k], "sample {k}");
        // The grid's bilinear interpolation at the rim is within the grid's error.
        let grid = piece.tone.membrane(&delta);
        let g = piece.tone.interp(&grid, r[0], r[1]);
        for c in 0..3 {
            worst_grid = worst_grid.max((g[c] - delta[k][c]).abs());
        }
    }
    eprintln!(
        "grid interpolation at the rim, worst deviation from delta_k (codes, range of delta 0.1): {worst_grid:.4}"
    );
    assert!(worst_grid < 0.05);
}

#[test]
fn nodes_outside_the_piece_use_the_same_coordinates_and_edges_interpolate() {
    let poly = regular_polygon(12, 5.0);
    let u = [7.0, 1.5];
    let w = membrane_weights(u, &poly);
    assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-10);
    assert!(
        w.iter().any(|&e| e < 0.0),
        "outside a polygon some weights are negative"
    );
    let lx: f64 = w.iter().zip(&poly).map(|(l, p)| l * p[0]).sum();
    let ly: f64 = w.iter().zip(&poly).map(|(l, p)| l * p[1]).sum();
    assert!((lx - u[0]).abs() < 1e-9 && (ly - u[1]).abs() < 1e-9);
    let on_edge = [
        (poly[0][0] + poly[1][0]) / 2.0,
        (poly[0][1] + poly[1][1]) / 2.0,
    ];
    let e = mean_value_weights(on_edge, &poly);
    assert!((e[0] - 0.5).abs() < 1e-9 && (e[1] - 0.5).abs() < 1e-9);
}

/// An L shape (non-convex), counter-clockwise, and a C shape.
fn l_polygon() -> Vec<[f64; 2]> {
    vec![
        [0.0, 0.0],
        [20.0, 0.0],
        [20.0, 6.0],
        [6.0, 6.0],
        [6.0, 20.0],
        [0.0, 20.0],
    ]
}

fn c_polygon() -> Vec<[f64; 2]> {
    vec![
        [0.0, 0.0],
        [20.0, 0.0],
        [20.0, 5.0],
        [5.0, 5.0],
        [5.0, 15.0],
        [20.0, 15.0],
        [20.0, 20.0],
        [0.0, 20.0],
    ]
}

#[test]
fn non_convex_polygons_have_linear_precision_and_the_membrane_equals_delta_k_at_the_rim() {
    for (name, poly) in [("L", l_polygon()), ("C", c_polygon())] {
        // Densify the edges so the polygon looks like a rim: samples every 2 px.
        let mut dense = Vec::new();
        for i in 0..poly.len() {
            let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
            let n = ((b[0] - a[0]).hypot(b[1] - a[1]) / 2.0).round() as usize;
            for k in 0..n {
                let t = k as f64 / n as f64;
                dense.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
            }
        }
        let lin = |x: f64, y: f64| [0.002 * x - 0.05, -0.001 * y + 0.03, 0.0005 * (x + y)];
        let delta: Vec<[f64; 3]> = dense.iter().map(|p| lin(p[0], p[1])).collect();
        let mut worst = 0.0f64;
        let mut negative = false;
        // Every place of a fine lattice over the box, inside the shape, in the notch and outside it.
        for j in -6..=46 {
            for i in -6..=46 {
                let u = [f64::from(i) * 0.5 + 0.013, f64::from(j) * 0.5 - 0.021];
                let w = membrane_weights(u, &dense);
                assert!(w.iter().all(|e| e.is_finite()), "{name} {u:?}");
                assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-8, "{name} {u:?}");
                negative |= w.iter().any(|&e| e < 0.0);
                let mut n = [0.0; 3];
                for (l, d) in w.iter().zip(&delta) {
                    for c in 0..3 {
                        n[c] += l * d[c];
                    }
                }
                let want = lin(u[0], u[1]);
                for c in 0..3 {
                    worst = worst.max((n[c] - want[c]).abs());
                }
            }
        }
        eprintln!(
            "{name} polygon: linear precision, worst error over the lattice {worst:.2e} codes"
        );
        assert!(worst < 1e-9, "{name}: {worst}");
        assert!(negative, "{name}: the notch should give negative weights");
        // The membrane equals delta_k at each rim sample, exactly.
        let rand_delta: Vec<[f64; 3]> = (0..dense.len())
            .map(|k| {
                [
                    (k as f64 * 1.7).sin() * 0.05,
                    (k as f64).cos() * 0.04,
                    0.01 * (k % 5) as f64,
                ]
            })
            .collect();
        for (k, r) in dense.iter().enumerate() {
            let w = membrane_weights(*r, &dense);
            let mut n = [0.0; 3];
            for (l, d) in w.iter().zip(&rand_delta) {
                for c in 0..3 {
                    n[c] += l * d[c];
                }
            }
            assert_eq!(n, rand_delta[k], "{name} sample {k}");
        }
        // Very close to an edge and to a vertex: finite, summing to 1.
        for (a, b) in [([10.0, 0.0], [10.0, 0.0]), ([0.0, 0.0], [20.0, 0.0])] {
            for e in [1e-3, 1e-6, 1e-9, 1e-12, 1e-14] {
                for u in [
                    [a[0] + 0.3, a[1] + e],
                    [a[0] + 0.3, a[1] - e],
                    [b[0] - 0.7, b[1] + e],
                    [e, e],
                    [-e, 20.0 + e],
                ] {
                    let w = membrane_weights(u, &dense);
                    assert!(w.iter().all(|x| x.is_finite()), "{name} {u:?}");
                    assert!(
                        (w.iter().sum::<f64>() - 1.0).abs() < 1e-6,
                        "{name} {u:?} {}",
                        w.iter().sum::<f64>()
                    );
                }
            }
        }
    }
}

#[test]
fn a_linear_delta_is_reproduced_in_every_cell() {
    let piece = heal_piece([48.0, 48.0], 20.0, 3.0, [0, 0]);
    let t = &piece.tone;
    let lin = |x: f64, y: f64| [0.002 * x - 0.05, -0.001 * y + 0.03, 0.0005 * (x + y)];
    let delta: Vec<[f64; 3]> = piece
        .rim
        .iter()
        .map(|s| lin(s.pos[0] as f64, s.pos[1] as f64))
        .collect();
    let grid = t.membrane(&delta);
    let poly: Vec<[f64; 2]> = piece
        .rim
        .iter()
        .map(|s| [s.pos[0] as f64, s.pos[1] as f64])
        .collect();
    // Every node, inside the polygon or out, carries the linear function.
    for j in 0..t.ny() {
        for i in 0..t.nx() {
            let u = t.node(i, j);
            {
                let want = lin(u[0], u[1]);
                for c in 0..3 {
                    assert!((grid[j * t.nx() + i][c] - want[c]).abs() < 1e-9);
                }
            }
        }
    }
    // Every pixel of H_d, in cells with all four nodes inside the polygon and in the cells on the rim, carries it.
    let w = t.window;
    let (mut inner_worst, mut edge_worst) = (0.0f64, 0.0f64);
    for y in w.y..w.y1() {
        for x in w.x..w.x1() {
            let fi = (x - w.x) as f64 / (w.w - 1) as f64 * (t.nx() - 1) as f64;
            let fj = (y - w.y) as f64 / (w.h - 1) as f64 * (t.ny() - 1) as f64;
            let (i0, j0) = (
                (fi.floor() as usize).min(t.nx() - 2),
                (fj.floor() as usize).min(t.ny() - 2),
            );
            let all_in = [(i0, j0), (i0 + 1, j0), (i0, j0 + 1), (i0 + 1, j0 + 1)]
                .iter()
                .all(|&(i, j)| point_in_polygon(t.node(i, j), &poly));
            let got = t.interp(&grid, x as f64, y as f64);
            let want = lin(x as f64, y as f64);
            let err = (0..3).map(|c| (got[c] - want[c]).abs()).fold(0.0, f64::max);
            if all_in {
                inner_worst = inner_worst.max(err);
            } else {
                edge_worst = edge_worst.max(err);
            }
        }
    }
    eprintln!(
        "linear delta: cells inside worst {inner_worst:.2e}, cells on the rim worst {edge_worst:.2e} (codes; gradient 0.002/px, cell 4 px)"
    );
    assert!(inner_worst < 1e-9);
    assert!(edge_worst < 1e-9);
}

// --- the rim mismatch -------------------------------------------------------------------------------

/// A scene periodic in x (period 40) with `c` added left of x = 40.
fn stepped_scene(c: [f64; 3]) -> Picture {
    let p = periodic_scene(40);
    Picture::from_fn(FRAME, |x, y| {
        let mut v = p.get(x, y).unwrap();
        if x < 40 {
            for k in 0..3 {
                v[k] += c[k];
            }
        }
        v
    })
}

#[test]
fn periodic_source_has_no_mismatch() {
    let v = periodic_scene(40);
    let piece = heal_piece([30.0, 48.0], 8.0, 3.0, [40, 0]);
    let red = reduce(&piece, &ctx(&v, 3.0));
    assert!(red.delta_k.iter().all(|d| *d == [0.0; 3]));
    assert!(red.grid.iter().all(|d| *d == [0.0; 3]));
}

#[test]
fn a_constant_rim_mismatch_is_removed_exactly() {
    let c = [0.03, -0.05, 0.1];
    let v = stepped_scene(c);
    let piece = heal_piece([20.0, 48.0], 8.0, 3.0, [40, 0]);
    let mut red = reduce(&piece, &ctx(&v, 3.0));
    for d in &red.delta_k {
        for k in 0..3 {
            assert!((d[k] - c[k]).abs() < 1e-12, "{d:?}");
        }
    }
    red.grain = [[0.0; 3]; 3];
    let out = render_pieces_with(&piece, &v, red);
    for y in 0..96 {
        for x in 0..96 {
            if piece.mask.in_hole(x, y) {
                let (o, t) = (out.get(x, y).unwrap(), v.get(x, y).unwrap());
                for k in 0..3 {
                    assert!((o[k] - t[k]).abs() < 1e-12, "({x}, {y})");
                }
            }
        }
    }
}

/// A content made from a picture darker or lighter than the node's (a Fill at another exposure) is corrected in full: the cap
/// is taken about the offset the samples have in common. A Heal's is about 0, so it stays.
#[test]
fn a_contents_common_offset_is_not_capped() {
    for sign in [1.0, -1.0] {
        let v = Picture::from_fn(FRAME, |_, _| [0.5; 3]);
        let content = content_ramp(FRAME, [0.5 - 0.3 * sign; 3], [[0.0; 2]; 3]).unwrap();
        let piece = fill_piece(FRAME, [20.0, 48.0], 8.0, 3.0, content, 6.0).unwrap();
        let red = reduce(&piece, &ctx(&v, 3.0));
        for d in &red.delta_k {
            assert!(d.iter().all(|e| (e - 0.3 * sign).abs() < 1e-6), "{d:?}");
        }
    }
}

/// An outlier of a content is still limited to [`C_MAX_CODES`] from the common offset, and a content whose samples are all
/// within it keeps the bits of the plain cap: the mean of the band itself.
#[test]
fn a_contents_outliers_are_still_capped() {
    // Right of x = 26 the content is far darker than the picture: some samples of the rim meet it.
    let v = Picture::from_fn(FRAME, |_, _| [0.5; 3]);
    let piece_of = |step: f64| {
        let content =
            content_from_fn(FRAME, |x, _| [if x > 26.0 { 0.5 - step } else { 0.48 }; 3]).unwrap();
        fill_piece(FRAME, [20.0, 48.0], 8.0, 3.0, content, 6.0).unwrap()
    };
    let far = reduce(&piece_of(0.45), &ctx(&v, 3.0));
    let most = far.delta_k.iter().map(|d| d[0]).fold(0.0, f64::max);
    let least = far.delta_k.iter().map(|d| d[0]).fold(1.0, f64::min);
    assert!((least - f64::from(0.5_f32 - 0.48)).abs() < 1e-6, "{least}");
    assert!((C_MAX_CODES..0.45).contains(&most), "{most}");
    let piece = piece_of(0.08);
    let near = reduce(&piece, &ctx(&v, 3.0));
    for (d, s) in near.delta_k.iter().zip(&piece.rim) {
        let mut sum = 0.0;
        for p in &s.band {
            sum += 0.5
                - f64::from(if f64::from(p[0]) > 26.0 {
                    (0.5 - 0.08) as f32
                } else {
                    0.48_f32
                });
        }
        assert!((d[0] - sum / s.band.len() as f64).abs() < 1e-6);
    }
}

#[test]
fn rim_mismatch_is_capped_at_two_stops() {
    for sign in [1.0, -1.0] {
        let v = stepped_scene([0.5 * sign; 3]);
        let piece = heal_piece([20.0, 48.0], 8.0, 3.0, [40, 0]);
        let red = reduce(&piece, &ctx(&v, 3.0));
        for d in &red.delta_k {
            assert_eq!(*d, [sign * C_MAX_CODES; 3]);
        }
    }
    assert_eq!(C_MAX_CODES, 0.1296);
}

#[test]
fn a_fill_compares_the_rim_with_the_content() {
    let v = textured_scene(FRAME, [0.4; 3], 0.0, 1);
    let f = content_constant(FRAME, [0.35, 0.40, 0.45]).unwrap();
    let piece = fill_piece(FRAME, [48.0, 48.0], 10.0, 3.0, f, 6.0).unwrap();
    let red = reduce(&piece, &ctx(&v, 3.0));
    for d in &red.delta_k {
        for (k, want) in [0.05, 0.0, -0.05].iter().enumerate() {
            assert!((d[k] - want).abs() < 1e-6, "{d:?}");
        }
    }
}

#[test]
fn a_fill_with_a_graded_input_moves_with_the_rim() {
    let g = [0.02, -0.03, 0.01];
    let v1 = textured_scene(FRAME, [0.4; 3], 0.02, 3);
    let v2 = Picture::from_fn(FRAME, |x, y| {
        let p = v1.get(x, y).unwrap();
        [p[0] + g[0], p[1] + g[1], p[2] + g[2]]
    });
    let content = content_ramp(
        FRAME,
        [0.4; 3],
        [[0.001, 0.0], [0.0, 0.001], [0.0005, 0.0005]],
    )
    .unwrap();
    let piece = fill_piece(FRAME, [48.0, 48.0], 12.0, 3.0, content, 6.0).unwrap();
    let (c1, c2) = (ctx(&v1, 3.0), ctx(&v2, 3.0));
    let (r1, r2) = (reduce(&piece, &c1), reduce(&piece, &c2));
    let mut moved = 0;
    for y in 0..96 {
        for x in 0..96 {
            if piece.mask.in_filled(x, y) {
                let (a, b) = (
                    fill_value(&piece, &r1, &c1, x, y),
                    fill_value(&piece, &r2, &c2, x, y),
                );
                for k in 0..3 {
                    assert!(
                        (b[k] - a[k] - g[k]).abs() < 1e-9,
                        "({x}, {y}) ch {k}: {}",
                        b[k] - a[k]
                    );
                }
                moved += 1;
            }
        }
    }
    assert!(moved > 300);
}

// --- code domain against linear light ---------------------------------------------------------------

#[test]
fn code_domain_correction_against_a_linear_light_gain_on_a_ramp() {
    // The scene: linear light L0 * s(x) with a shading ramp s across the hole (0.6 to 1.4); the Fill's content is the same scene
    // darker by a gain g in linear light. The exact repair is the gain 1 / g. The code-domain correction adds the rim's mismatch in
    // codes. Report how far the second is from the first.
    let gain = 0.85;
    let mut worst_log = 0.0f64;
    eprintln!(
        "code-domain correction against a linear gain (g = {gain}), shading 0.6 to 1.4 across a 20 px hole:"
    );
    eprintln!(
        "  L0        worst code error   in stops of this level   (one stop is 0.0648 codes in the log part)"
    );
    for l0 in [0.18, 0.05, 0.01, 1e-3, 1e-4, 1e-5] {
        let shade = |x: f64| 1.0 + 0.4 * (x - 48.0) / 10.0;
        let v = Picture::from_fn(FRAME, |x, _| [logc4_encode(l0 * shade(x as f64)); 3]);
        let content =
            content_from_fn(FRAME, |x, _| [logc4_encode(gain * l0 * shade(x)); 3]).unwrap();
        let piece = fill_piece(FRAME, [48.0, 48.0], 10.0, 3.0, content, 6.0).unwrap();
        let c = ctx(&v, 3.0);
        let mut red = reduce(&piece, &c);
        red.grain = [[0.0; 3]; 3];
        let mut worst = 0.0f64;
        let mut worst_stops = 0.0f64;
        for y in 0..96 {
            for x in 0..96 {
                if piece.mask.in_hole(x, y) {
                    let got = fill_value(&piece, &red, &c, x, y)[0];
                    let truth = v.get(x, y).unwrap()[0];
                    worst = worst.max((got - truth).abs());
                    // The same error as a ratio in linear light.
                    worst_stops =
                        worst_stops.max((logc4_decode(got) / logc4_decode(truth)).log2().abs());
                }
            }
        }
        eprintln!("  {l0:<9.0e} {worst:<18.5} {worst_stops:.4}");
        if l0 >= 0.18 {
            worst_log = worst;
        }
    }
    // In the log part the correction is a gain to within a few hundredths of a stop.
    assert!(worst_log < 0.003, "{worst_log}");
}

// --- the grain --------------------------------------------------------------------------------------

#[test]
fn grain_hash_known_answers_for_the_wgsl_twin() {
    assert_eq!(grain::mix(0), 0);
    // Values from an independent implementation (Python integers), so a WGSL twin can be checked against them.
    assert_eq!(grain::mix(1), 0x6889_90c0);
    assert_eq!(grain::hash(0, 0, 0, 0), 0xc792_2d58);
    assert_eq!(grain::hash(1, 2, 3, 4), 0x0b04_2451);
    assert_eq!(grain::hash(0xdead_beef, 6000, 4000, 5), 0x7d25_5395);
    assert_eq!(grain::uniform_sum(1, 2, 3, 0), 157_562);
    assert_eq!(grain::seed_of(b"removal-1", 0), 0x6919_3bd5);
    assert_ne!(
        grain::seed_of(b"removal-1", 0),
        grain::seed_of(b"removal-1", 1)
    );
}

#[test]
fn grain_has_mean_zero_and_unit_variance_over_a_million_draws() {
    for ch in 0..3 {
        let (mut sum, mut sq) = (0.0f64, 0.0f64);
        for y in 0..1000i64 {
            for x in 0..1000i64 {
                let z = grain::unit_noise(42, x, y, ch);
                sum += z;
                sq += z * z;
            }
        }
        let n = 1e6;
        let (mean, var) = (sum / n, sq / n - (sum / n).powi(2));
        eprintln!("grain channel {ch}: mean {mean:+.5}, variance {var:.5} over 1e6 draws");
        assert!(
            mean.abs() < 0.01 && (var - 1.0).abs() < 0.01,
            "{mean} {var}"
        );
    }
}

#[test]
fn grain_channels_are_not_correlated_and_tiles_agree() {
    let (mut s01, mut s02) = (0.0, 0.0);
    for y in 0..300i64 {
        for x in 0..300i64 {
            let z = [
                grain::unit_noise(5, x, y, 0),
                grain::unit_noise(5, x, y, 1),
                grain::unit_noise(5, x, y, 2),
            ];
            s01 += z[0] * z[1];
            s02 += z[0] * z[2];
        }
    }
    assert!((s01 / 9e4).abs() < 0.02 && (s02 / 9e4).abs() < 0.02);
    // The noise is a function of the place: tiles of any size give the whole frame's bits.
    for tile in [97i64, 160, 256] {
        for ty in (0..300).step_by(tile as usize) {
            for tx in (0..300).step_by(tile as usize) {
                for y in ty..(ty + tile).min(300) {
                    for x in tx..(tx + tile).min(300) {
                        let a = grain::noise_rgb(
                            5,
                            x,
                            y,
                            &[[0.01, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 0.03]],
                        );
                        let b = grain::noise_rgb(
                            5,
                            x,
                            y,
                            &[[0.01, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 0.03]],
                        );
                        assert_eq!(bits(a), bits(b));
                    }
                }
            }
        }
    }
    // A negative place wraps; no matrix, or one that is not a number, gives none.
    assert_eq!(
        grain::unit_noise(1, -1, -1, 0),
        grain::unit_noise(1, i64::from(u32::MAX), i64::from(u32::MAX), 0)
    );
    assert_eq!(grain::noise_rgb(1, 3, 4, &[[0.0; 3]; 3]), [0.0; 3]);
    assert_eq!(grain::noise_rgb(1, 3, 4, &[[f64::NAN; 3]; 3]), [0.0; 3]);
}

#[test]
fn grain_is_only_added_a_quieter_target_gets_none() {
    // Rim flat, source textured: nothing is added. Rim textured, source flat: the rim's own noise.
    let flat_rim = Picture::from_fn(FRAME, |x, y| {
        if x >= 64 {
            [0.4 + 0.05 * grain::unit_noise(2, x, y, 0), 0.4, 0.4]
        } else {
            [0.4; 3]
        }
    });
    let piece = heal_piece([40.0, 48.0], 8.0, 3.0, [40, 0]);
    let red = reduce(&piece, &ctx(&flat_rim, 3.0));
    assert!(red.sigma().iter().all(|e| *e < 1e-9), "{:?}", red.sigma());
    assert!(red.base_noise[0][0] > 1e-4 && red.rim_noise[0][0] == 0.0);

    let noisy_rim = Picture::from_fn(FRAME, |x, y| {
        if x < 64 {
            [0.4 + 0.05 * grain::unit_noise(2, x, y, 0), 0.4, 0.4]
        } else {
            [0.4; 3]
        }
    });
    let red = reduce(&piece, &ctx(&noisy_rim, 3.0));
    let sigma = red.sigma();
    assert!(
        (sigma[0] - red.rim_noise[0][0].sqrt()).abs() < 1e-9,
        "a flat source adds the rim's own noise"
    );
    assert!(sigma[1] < 1e-9);
    assert!(sigma[0] > 0.035 && sigma[0] < 0.065, "{}", sigma[0]);
}

/// A blown patch beside a mark in noise (a lamp, a piece of sky): it holds no measurement and must not count as calm. A rule
/// that took the calmest quarter of the surroundings, the patch with them, gave this removal no grain.
#[test]
fn a_clipped_patch_beside_the_mark_does_not_take_the_grain_away() {
    let v = Picture::from_fn(FRAME, |x, y| {
        if x >= 54 {
            [1.0; 3]
        } else {
            std::array::from_fn(|c| 0.2 + 0.01 * grain::unit_noise(2, x, y, c))
        }
    });
    let content = content_constant(FRAME, [0.2; 3]).unwrap();
    let piece = fill_piece(FRAME, [42.0, 48.0], 8.0, 8.0, content, 3.0).unwrap();
    let red = reduce(&piece, &ctx(&v, 3.0));
    for (c, sigma) in red.sigma().into_iter().enumerate() {
        eprintln!("channel {c}: grain {:.3} of the noise", sigma / 0.01);
        assert!((sigma / 0.01 - 1.0).abs() < 0.15, "{sigma}");
    }
}

#[test]
fn no_nan_on_black_huge_negative_and_subnormal_codes() {
    let values = [0.0, 1e30, -5.0, 5e-324, 1e-310, f64::MAX / 4.0, -1e300];
    for &val in &values {
        let v = Picture::from_fn(FRAME, |x, y| {
            let wob = if (x + y) % 7 == 0 { val * 0.5 } else { val };
            [val, wob, if x % 2 == 0 { val } else { 0.0 }]
        });
        let heal = heal_piece([48.0, 48.0], 8.0, 3.0, [20, 5]);
        let content = content_constant(FRAME, [val.clamp(-1e30, 1e30); 3]).unwrap();
        let fill = fill_piece(FRAME, [48.0, 48.0], 8.0, 3.0, content, 6.0).unwrap();
        let both = [heal, fill];
        let out = render_pieces(&both, &ctx(&v, 3.0));
        for p in out.data() {
            assert!(p.iter().all(|e| e.is_finite()), "{val}: {p:?}");
        }
        for piece in &both {
            let red = reduce(piece, &ctx(&v, 3.0));
            assert!(
                red.delta_k
                    .iter()
                    .chain(&red.grid)
                    .all(|d| d.iter().all(|e| e.is_finite())),
                "{val}"
            );
            assert!(
                red.sigma().iter().all(|e| e.is_finite() && *e >= 0.0),
                "{val}"
            );
        }
    }
}

#[test]
fn rim_at_the_picture_edge_and_outside_it_is_safe() {
    let v = textured_scene(FRAME, [0.4; 3], 0.02, 4);
    // A hole in the corner: part of every rim band is outside the photo; a hole whose source is outside the picture.
    for (centre, off) in [
        ([2.0, 2.0], [10, 10]),
        ([93.0, 93.0], [-5, -5]),
        ([48.0, 48.0], [200, 0]),
    ] {
        let piece = heal_piece(centre, 8.0, 3.0, off);
        let out = render_pieces(std::slice::from_ref(&piece), &ctx(&v, 3.0));
        assert!(out.data().iter().all(|p| p.iter().all(|e| e.is_finite())));
        let red = reduce(&piece, &ctx(&v, 3.0));
        assert!(
            red.delta_k
                .iter()
                .all(|d| d.iter().all(|e| e.abs() <= C_MAX_CODES))
        );
    }
}

#[test]
fn reduction_is_the_same_bits_on_one_three_and_four_threads() {
    let v = textured_scene(FRAME, [0.4; 3], 0.03, 8);
    let piece = heal_piece([48.0, 48.0], 14.0, 3.0, [30, 4]);
    let want = format!("{:?}", reduce(&piece, &ctx(&v, 3.0)));
    for threads in [1, 3, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let got = pool.install(|| format!("{:?}", reduce(&piece, &ctx(&v, 3.0))));
        assert_eq!(got, want, "{threads} threads");
    }
}

#[test]
fn render_is_a_function_of_its_inputs_only() {
    let v = textured_scene(FRAME, [0.4; 3], 0.03, 8);
    let piece = heal_piece([48.0, 48.0], 14.0, 3.0, [30, 4]);
    let a = render_pieces(std::slice::from_ref(&piece), &ctx(&v, 3.0));
    let b = render_pieces(std::slice::from_ref(&piece), &ctx(&v, 3.0));
    assert!(
        a.data()
            .iter()
            .zip(b.data())
            .all(|(p, q)| bits(*p) == bits(*q))
    );
    // The picture changed inside the hole only, and by something.
    let mut changed = 0;
    for y in 0..96 {
        for x in 0..96 {
            let same = bits(a.get(x, y).unwrap()) == bits(v.get(x, y).unwrap());
            if !piece.mask.in_filled(x, y) {
                assert!(same);
            } else if !same {
                changed += 1;
            }
        }
    }
    assert!(changed > 400);
}

// --- where the tone is matched (OR-F6) ------------------------------------------------------------

#[test]
fn a_mark_on_a_curved_shade_is_healed_with_the_tone_from_where_the_blend_ends() {
    // Known truth: a flat picture with a soft rise of light under the mark, a x (40^2 - r^2), and a source on the flat part.
    let frame = Window::new(0, 0, 200, 96);
    let (cx, cy, radius, band, a) = (40.0, 48.0, 10.0, 12.0, 5e-5);
    let v = Picture::from_fn(frame, |x, y| {
        let r2 = (x as f64 - cx).powi(2) + (y as f64 - cy).powi(2);
        [0.4 + a * (1600.0 - r2).max(0.0); 3]
    });
    let piece = heal_constant_piece(frame, [cx, cy], radius, band, [100, 0], 6.0).unwrap();
    let edge = tone::TONE_RIM_OF_BAND * band;
    let out = render_pieces(std::slice::from_ref(&piece), &ctx(&v, edge));
    // A membrane from samples at the distance R from the middle of such a rise is off there by a x R^2. The rim and its band end
    // within TONE_BAND_PX of the ramp's end; a rim at the edge of H_d would be off by a x (radius + band)^2 or more.
    let got = out.get(40, 48).unwrap()[0];
    let want = v.get(40, 48).unwrap()[0];
    let bound = a * (radius + edge + tone::TONE_BAND_PX).powi(2);
    assert!(bound < a * (radius + band).powi(2));
    assert!(
        (got - want).abs() < bound,
        "{got} for {want}, bound {bound}"
    );
}

#[test]
fn the_tones_rim_lies_at_the_default_ramps_end_and_the_grains_band_stays_round_the_filled_area() {
    let (radius, band) = (20.0, 12.0);
    let piece = heal_piece([48.0, 48.0], radius, band, [0, 0]);
    // The band as the mask's pixels reach it: a pixel or so from the one asked for.
    let far = piece
        .mask
        .distances()
        .iter()
        .zip(piece.mask.cells())
        .filter(|(_, c)| **c != 0)
        .map(|(d, _)| f64::from(*d))
        .fold(0.0, f64::max);
    assert!((far - band).abs() < 1.5, "{far}");
    let ramp = tone::TONE_RIM_OF_BAND * far;
    let from_hole = |x: i64, y: i64| {
        let i = piece.mask.window.index(x, y).unwrap();
        f64::from(piece.mask.distances()[i])
    };
    for s in &piece.rim {
        let d = from_hole(s.pos[0], s.pos[1]);
        assert!(d <= ramp && d > ramp - 1.5, "a sample {d} from H");
        for p in &s.band {
            let (dx, dy) = (i64::from(p[0]) - s.pos[0], i64::from(p[1]) - s.pos[1]);
            assert!(((dx * dx + dy * dy) as f64).sqrt() <= tone::TONE_BAND_PX);
        }
    }
    for p in &piece.rim_band {
        assert!(!piece.mask.in_filled(i64::from(p[0]), i64::from(p[1])));
    }
}

/// Two marks near enough that their bands meet, and so one piece, but apart at the default ramp's end: the rim goes round both.
#[test]
fn marks_that_fall_apart_closer_in_keep_one_rim_round_all_of_them() {
    let window = Window::new(10, 30, 70, 36);
    let centres = [[30.0f64, 48.0], [58.0, 48.0]];
    let (radius, band) = (6.0, 12.0);
    let mask = RemovalMask::from_fn(window, |x, y| {
        let d = centres
            .iter()
            .map(|c| (x as f64 - c[0]).hypot(y as f64 - c[1]))
            .fold(f64::INFINITY, f64::min);
        if d <= radius {
            CELL_HOLE
        } else if d <= radius + band {
            CELL_BAND
        } else {
            0
        }
    })
    .unwrap();
    let base = Base::Heal {
        offsets: OffsetField::constant(window, [0, 40]),
    };
    let piece = PieceAnalysis::build(mask, base, FRAME, 6.0, &|_, _| false).unwrap();
    for c in centres {
        let round = piece
            .rim
            .iter()
            .filter(|s| (s.pos[0] as f64 - c[0]).hypot(s.pos[1] as f64 - c[1]) < radius + band)
            .count();
        assert!(round >= 3, "{round} samples round the mark at {c:?}");
    }
    // No farther out than it takes to join them: the gap between the marks is 16, so half of it and a pixel.
    for s in &piece.rim {
        let i = window.index(s.pos[0], s.pos[1]).unwrap();
        assert!(piece.mask.distances()[i] <= 9.0);
    }
}

/// The parts of a split mask hold every pixel of `H_d` once, with the unsplit mask's cells and weights bit for bit; a label whose
/// pixels fall apart (the two arms of a U) gives one part for each arm; and the parts together are the mask again.
#[test]
fn split_parts_partition_the_mask_and_keep_its_weights() {
    let window = Window::new(10, 20, 40, 30);
    // A U: two arms and a floor, two pixels of band round a hole three wide.
    let hole = |x: i64, y: i64| {
        let (x, y) = (x - 10, y - 20);
        ((5..8).contains(&x) && (4..24).contains(&y))
            || ((30..33).contains(&x) && (4..24).contains(&y))
            || ((5..33).contains(&x) && (21..24).contains(&y))
    };
    let mask = RemovalMask::from_fn(window, |x, y| {
        if hole(x, y) {
            CELL_HOLE
        } else if (-2..=2).any(|d| hole(x + d, y) || hole(x, y + d)) {
            CELL_BAND
        } else {
            0
        }
    })
    .expect("mask");
    // The upper slice holds both arms and no floor.
    let parts = mask.split_by(|_, y| usize::from(y >= 35));
    assert_eq!(parts.iter().map(|p| p.0).collect::<Vec<_>>(), [0, 0, 1]);
    for y in 18..52 {
        for x in 8..52 {
            let holders: Vec<&RemovalMask> = parts
                .iter()
                .map(|p| &p.1)
                .filter(|p| p.in_filled(x, y))
                .collect();
            assert_eq!(holders.len(), usize::from(mask.in_filled(x, y)));
            for p in holders {
                assert_eq!(p.cell(x, y), mask.cell(x, y));
                for edge in [0.0, 1.5, 2.0, 7.0] {
                    assert_eq!(
                        p.weight(x, y, edge).to_bits(),
                        mask.weight(x, y, edge).to_bits()
                    );
                }
            }
        }
    }
    let masks: Vec<&RemovalMask> = parts.iter().map(|p| &p.1).collect();
    let whole = RemovalMask::union(&masks).expect("a mask");
    for y in 18..52 {
        for x in 8..52 {
            assert_eq!(whole.cell(x, y), mask.cell(x, y));
            assert_eq!(
                whole.weight(x, y, 2.0).to_bits(),
                mask.weight(x, y, 2.0).to_bits()
            );
        }
    }
}

/// OR-F15, the shape of the golden Heal chart: a slanted line cut in two near the right edge of a bright patch, with a dark gap
/// under the patch. Past the edge both flanks of the line are flat grey, and the healed end of the first part has to be that
/// grey, wherever near the cut the edge lies: it came out up to 0.10 off while the rim was sampled 16 px apart (0.034 now).
#[test]
fn the_end_of_a_part_at_a_cut_keeps_to_its_flat_flanks() {
    for edge in (756..=786).step_by(3) {
        let worst = line_end_off_grey(edge, true);
        assert!(worst < 0.055, "edge at {edge}: {worst} from the flanks");
    }
}

/// The same for a short line that is a piece of its own and ends where the part was cut: the fault was not the cut's
/// (up to 0.074 off then, 0.048 now).
#[test]
fn the_end_of_a_thin_piece_keeps_to_its_flat_flanks() {
    for edge in (756..=786).step_by(3) {
        let worst = line_end_off_grey(edge, false);
        assert!(worst < 0.055, "edge at {edge}: {worst} from the flanks");
    }
}

/// The greatest distance from the flanks' grey in the hole, from 5 px past the patch's right `edge` to the line's end at x 793:
/// the first part of a longer line cut there (`cut`), or a line that ends there.
fn line_end_off_grey(edge: i64, cut: bool) -> f64 {
    const GREY: f64 = 0.45;
    let frame = Window::new(0, 0, 1248, 832);
    let picture = Picture::from_fn(frame, |x, y| {
        let v = match (x < edge, y) {
            (true, ..262) => 0.7,
            (true, 262..266) => 0.2,
            _ => GREY,
        };
        [v; 3]
    });
    let end = if cut { 1.0 } else { (793.0 - 686.0) / 213.0 };
    let to_line = |x: i64, y: i64| {
        let (ax, ay, bx, by) = (686.0, 250.0, 899.0, 275.0);
        let (px, py) = (x as f64 - ax, y as f64 - ay);
        let (dx, dy) = (bx - ax, by - ay);
        let t = ((px * dx + py * dy) / (dx * dx + dy * dy)).clamp(0.0, end);
        (px - t * dx).hypot(py - t * dy)
    };
    let mask = RemovalMask::from_fn(Window::new(680, 244, 226, 38), |x, y| {
        let d = to_line(x, y);
        if d <= 2.0 {
            CELL_HOLE
        } else if d <= 5.5 {
            CELL_BAND
        } else {
            0
        }
    })
    .expect("mask");
    let own = if cut {
        let parts = mask.split_by(|x, _| usize::from(x >= 793));
        assert_eq!(parts.len(), 2);
        parts[0].1.clone()
    } else {
        mask.clone()
    };
    let offsets = OffsetField::constant(own.window, [0, -19]);
    let others = |x: i64, y: i64| mask.in_filled(x, y) && !own.in_filled(x, y);
    let piece = PieceAnalysis::build(own.clone(), Base::Heal { offsets }, frame, 6.0, &others)
        .expect("piece");
    let ctx = Render {
        v: &picture,
        texture: None,
        key: None,
        edge_px: 1.5,
        seed: 1,
        unbounded_grain: false,
    };
    let made = reduce(&piece, &ctx);
    let mut worst = 0.0f64;
    for y in own.window.y..own.window.y1() {
        for x in (edge + 5).max(780)..own.window.x1() {
            if !own.in_hole(x, y) {
                continue;
            }
            let base = base_at(&piece, &ctx, x, y);
            let delta = piece.tone.interp(&made.grid, x as f64, y as f64);
            worst = worst.max((base[1] + delta[1] - GREY).abs());
        }
    }
    worst
}

/// OR-F15: a narrow dark line that runs into a round hole and that the source does not have is one thing on the rim, wherever it
/// meets it. It does not get the weight of 16 px of rim when a sample lands on it and none when the samples pass it by.
#[test]
fn a_dark_line_across_the_rim_weighs_what_it_covers() {
    const GREY: f64 = 0.45;
    let mut made_off = Vec::new();
    for at in 0..16 {
        let frame = Window::new(0, 0, 400, 400);
        // A dark line 3 px wide from the left to the hole's left side, at a height of `200 + at`.
        let picture = Picture::from_fn(frame, |x, y| {
            let line = x < 170 && (200 + at..203 + at).contains(&y);
            [if line { 0.1 } else { GREY }; 3]
        });
        let mask =
            disc_mask(Window::new(150, 150, 101, 101), [200.0, 200.0], 40.0, 6.0).expect("mask");
        let offsets = OffsetField::constant(mask.window, [120, 0]);
        let piece = PieceAnalysis::build(mask, Base::Heal { offsets }, frame, 6.0, &|_, _| false)
            .expect("piece");
        let ctx = Render {
            v: &picture,
            texture: None,
            key: None,
            edge_px: 1.5,
            seed: 1,
            unbounded_grain: false,
        };
        let made = reduce(&piece, &ctx);
        // 6 px inside the hole's edge, where the line meets it.
        let delta = piece.tone.interp(&made.grid, 166.0, 201.0 + at as f64);
        made_off.push(-delta[1]);
    }
    // Sampled 16 px apart this was 0 at nine of the sixteen places and 0.076 at others.
    assert!(
        made_off.iter().all(|&d| (0.02..0.09).contains(&d)),
        "{made_off:?}"
    );
}

// ---------------------------------------------------------------------------------------------
// OR-F15: structure on the rim does not steer the tone
// ---------------------------------------------------------------------------------------------

const WALL: f64 = 0.45;
const WIDE_FRAME: Window = Window {
    x: 0,
    y: 0,
    w: 320,
    h: 320,
};
/// The band radius (the grain's reach) of these pieces, and the noise of their photo.
const REACH_PX: f64 = 18.0;
const NOISE: f64 = 0.003;

/// A square hole, `100..140` on both axes, with an edge band of 6 px.
fn square_mask() -> RemovalMask {
    RemovalMask::from_fn(Window::new(94, 94, 52, 52), |x, y| {
        let out = (100 - x).max(x - 139).max(100 - y).max(y - 139).max(0);
        match out {
            0 => CELL_HOLE,
            1..=6 => CELL_BAND,
            _ => 0,
        }
    })
    .expect("mask")
}

/// `value(x, y)` in all channels, with the photo's noise on it.
fn noisy(value: impl Fn(i64, i64) -> f64 + Sync) -> Picture {
    let grain = textured_scene(WIDE_FRAME, [0.0; 3], NOISE, 3);
    Picture::from_fn(WIDE_FRAME, |x, y| {
        let v = value(x, y);
        grain.get(x, y).expect("in the frame").map(|n| v + n)
    })
}

/// The piece analysed on `photo`: with its structure found, as the analysis does it.
fn analysed(piece: PieceAnalysis, photo: &Picture) -> PieceAnalysis {
    let none = |_: i64, _: i64| false;
    let found = structure::find(&piece, photo, WIDE_FRAME, REACH_PX, &none);
    piece
        .without_structure(found, WIDE_FRAME, REACH_PX, &none)
        .expect("piece")
}

fn square_piece(base: Base) -> PieceAnalysis {
    PieceAnalysis::build(square_mask(), base, WIDE_FRAME, REACH_PX, &|_, _| false).expect("piece")
}

fn heal_from_the_right() -> PieceAnalysis {
    let offsets = OffsetField::constant(square_mask().window, [90, 0]);
    square_piece(Base::Heal { offsets })
}

fn fill_of(f: impl Fn(f64, f64) -> f64) -> PieceAnalysis {
    let content = content_from_fn(Window::new(80, 80, 80, 90), |x, y| [f(x, y); 3]).expect("grid");
    square_piece(Base::Fill {
        content,
        offsets: None,
    })
}

/// The tone correction at the pixels of the hole, green.
fn correction(piece: &PieceAnalysis, photo: &Picture) -> Vec<([i64; 2], f64)> {
    let made = reduce(piece, &ctx(photo, 1.5));
    let w = piece.mask.window;
    (w.y..w.y1())
        .flat_map(|y| (w.x..w.x1()).map(move |x| [x, y]))
        .filter(|&[x, y]| piece.mask.in_hole(x, y))
        .map(|[x, y]| ([x, y], piece.tone.interp(&made.grid, x as f64, y as f64)[1]))
        .collect()
}

fn largest(of: &[([i64; 2], f64)], of_places: impl Fn(i64, i64) -> bool) -> f64 {
    of.iter()
        .filter(|(p, _)| of_places(p[0], p[1]))
        .fold(0.0, |m, (_, d)| m.max(d.abs()))
}

/// A trim 3 px wide just below the straight lower side of the hole, where the rim's bands lie.
fn trimmed(y: i64) -> bool {
    (142..145).contains(&y)
}

fn wall_with_a_trim() -> Picture {
    noisy(|x, y| if trimmed(y) && x < 170 { 0.12 } else { WALL })
}

/// The wall with its trim as a content of a lower resolution has it: a mean over 7 rows.
fn blurred_trim(_: f64, y: f64) -> f64 {
    let y = y as i64;
    (y - 3..=y + 3)
        .map(|y| if trimmed(y) { 0.12 } else { WALL })
        .sum::<f64>()
        / 7.0
}

#[test]
fn a_trim_beside_a_straight_side_leaves_the_wall_its_tone() {
    let photo = wall_with_a_trim();
    // The content has the trim's blur, so the pixels of the hole next to it are not the wall's to begin with.
    let inside = |_: i64, y: i64| y < 137;
    let of = |piece: PieceAnalysis| {
        let before = largest(&correction(&piece, &photo), inside);
        let after = largest(&correction(&analysed(piece, &photo), &photo), inside);
        (before, after)
    };
    let (before, after) = of(heal_from_the_right());
    assert!(before > 0.03, "heal: {before}");
    assert!(after < 0.006, "heal: {after}");
    // A blurred trim also has a shoulder within a stop of the wall: that is not another surface and still counts, so a Fill
    // keeps a part of the smudge.
    let (before, after) = of(fill_of(blurred_trim));
    assert!(before > 0.03, "fill: {before}");
    assert!(after < before / 3.0, "fill: {after} of {before}");
}

#[test]
fn a_dark_line_across_the_rim_does_not_darken_the_patch() {
    let photo = noisy(|x, _| if (118..121).contains(&x) { 0.1 } else { WALL });
    let piece = heal_from_the_right();
    let off_the_line = |x: i64, _: i64| !(112..127).contains(&x);
    let before = largest(&correction(&piece, &photo), off_the_line);
    let after = largest(&correction(&analysed(piece, &photo), &photo), |_, _| true);
    assert!(before > 0.015, "{before}");
    assert!(after < 0.006, "{after}");
}

#[test]
fn smooth_shading_and_a_tone_difference_below_a_stop_keep_every_pixel() {
    // The photo is shaded twice as strongly as the copy and is brighter; or it is one tone, a little under a stop brighter.
    let shade = |x: i64, y: i64| 0.0012 * x as f64 + 0.0016 * y as f64;
    let shaded = noisy(|x, y| {
        if x < 170 {
            0.2 + shade(x, y)
        } else {
            0.18 + 0.5 * shade(x - 90, y)
        }
    });
    let brighter = noisy(|x, _| if x < 170 { WALL } else { WALL - 0.05 });
    for (photo, piece) in [
        (&shaded, heal_from_the_right()),
        (&shaded, fill_of(|x, y| 0.2 + 0.0006 * x + 0.0008 * y)),
        (&brighter, heal_from_the_right()),
        (&brighter, fill_of(|_, _| WALL - 0.05)),
    ] {
        let plain = correction(&piece, photo);
        let found = analysed(piece, photo);
        assert!(found.structure.is_empty(), "{}", found.structure.len());
        assert!(largest(&plain, |_, _| true) > 0.04);
        assert_eq!(correction(&found, photo), plain);
    }
}

/// The wall with a shadow of `depth` from `x = 120` on, across the hole.
fn wall_in_shadow(depth: f64) -> Picture {
    noisy(move |x, _| if x < 120 { WALL } else { WALL - depth })
}

/// The corrections of the hole's middle rows left of the shadow's edge and right of it, away from the edge itself.
fn lit_and_shadowed(of: &[([i64; 2], f64)]) -> (Vec<f64>, Vec<f64>) {
    let side = |keep: fn(i64) -> bool| {
        of.iter()
            .filter(|(p, _)| (115..125).contains(&p[1]) && keep(p[0]))
            .map(|&(_, d)| d)
            .collect::<Vec<_>>()
    };
    let (lit, shadowed) = (side(|x| x < 108), side(|x| x > 132));
    assert!(!lit.is_empty() && !shadowed.is_empty());
    (lit, shadowed)
}

#[test]
fn a_shadow_edge_across_the_rim_still_gives_a_heal_both_tones() {
    // Under the two stops that a Heal's correction is limited to.
    let photo = wall_in_shadow(0.12);
    // Copied from further left, where the wall is lit all over.
    let offsets = OffsetField::constant(square_mask().window, [-70, 0]);
    let found = analysed(square_piece(Base::Heal { offsets }), &photo);
    // Nothing near the middle of either tone: no correction on the lit side, the shadow's on the other.
    let (lit, shadowed) = lit_and_shadowed(&correction(&found, &photo));
    assert!(lit.iter().all(|d| d.abs() < 0.035), "{lit:?}");
    assert!(
        shadowed.iter().all(|d| (d + 0.12).abs() < 0.035),
        "{shadowed:?}"
    );
}

#[test]
fn a_shadow_below_half_a_stop_across_a_fills_rim_gives_both_tones() {
    let photo = wall_in_shadow(0.02);
    let found = analysed(fill_of(|_, _| WALL), &photo);
    assert!(found.structure.is_empty(), "{}", found.structure.len());
    let (lit, shadowed) = lit_and_shadowed(&correction(&found, &photo));
    assert!(lit.iter().all(|d| d.abs() < 0.008), "{lit:?}");
    assert!(
        shadowed.iter().all(|d| (d + 0.02).abs() < 0.008),
        "{shadowed:?}"
    );
}

/// A Fill's content is made from this very picture, so a rim that reads more than half a stop off it is taken for another
/// surface, such as a strip of the object the mark missed. A shadow the content does not have looks just the same at analysis:
/// the Fill keeps its own tone there (OR-F17).
#[test]
fn a_shadow_a_fill_misses_by_over_half_a_stop_gives_no_tone() {
    let photo = wall_in_shadow(0.15);
    let found = analysed(fill_of(|_, _| WALL), &photo);
    let off = largest(&correction(&found, &photo), |_, _| true);
    assert!(off < 0.006, "{off}");
}

/// A dark floor starts right below the hole, where the lower rim lies, and the content has it a shade too light: most of what
/// those rim samples see agrees with itself, so only its level says that it is not the patch's surface.
#[test]
fn another_surface_beside_the_hole_does_not_tone_the_patch() {
    let floor = |y: i64| y >= 142;
    let photo = noisy(|_, y| if floor(y) { 0.2 } else { WALL });
    let piece = fill_of(|_, y| if floor(y as i64) { 0.24 } else { WALL });
    let inside = |_: i64, y: i64| y < 137;
    let before = largest(&correction(&piece, &photo), inside);
    let after = largest(&correction(&analysed(piece, &photo), &photo), inside);
    assert!(before > 0.015, "{before}");
    assert!(after < 0.006, "{after}");
}

#[test]
fn widened_forms_keep_what_was_found() {
    let photo = wall_with_a_trim();
    let found = analysed(heal_from_the_right(), &photo);
    assert!(!found.structure.is_empty());
    let wide = geo::widen_piece(&found, 3, 6.0, WIDE_FRAME, REACH_PX, &|_, _| false, &|| {
        false
    })
    .expect("not cancelled")
    .expect("widened");
    assert_eq!(wide.structure, found.structure);
    let inside = largest(&correction(&wide, &photo), |_, y| y < 137);
    assert!(inside < 0.006, "{inside}");
}

// ---------------------------------------------------------------------------------------------
// OR-F17: a mark that misses a part of the object
// ---------------------------------------------------------------------------------------------

/// What a mark left of the object along the hole's right side, wider than the grain's reach: every pixel that the stretches
/// there read lies on it, so the stretch's own median is the strip.
#[test]
fn a_missed_strip_along_a_whole_stretch_does_not_tone_a_fill() {
    let photo = noisy(|x, _| if (140..164).contains(&x) { 0.2 } else { WALL });
    let piece = fill_of(|_, _| WALL);
    let before = largest(&correction(&piece, &photo), |_, _| true);
    let after = largest(&correction(&analysed(piece, &photo), &photo), |_, _| true);
    assert!(before > 0.06, "{before}");
    assert!(after < 0.006, "{after}");
}

/// A content that is off its rim all round has nothing that agrees with it: the median judges it, and it gets its tone.
#[test]
fn a_fill_off_its_rim_all_round_still_gets_its_tone() {
    let photo = noisy(|_, _| WALL);
    let found = analysed(fill_of(|_, _| WALL - 0.1), &photo);
    assert!(found.structure.is_empty(), "{}", found.structure.len());
    for (p, d) in &correction(&found, &photo) {
        assert!((d - 0.1).abs() < 0.006, "{p:?} {d}");
    }
}

/// The same for a hole whose rim is partly walled in, here by another hole over its left half: the samples with no band
/// there say nothing, and do not count as agreeing.
#[test]
fn samples_without_a_band_do_not_hold_off_a_fills_fallback() {
    let photo = noisy(|_, _| WALL);
    let others = |x: i64, _: i64| x < 130;
    let piece = fill_of(|_, _| WALL - 0.1);
    let Base::Fill { content, .. } = piece.base else {
        unreachable!("a fill")
    };
    let base = Base::Fill {
        content,
        offsets: None,
    };
    let piece =
        PieceAnalysis::build(square_mask(), base, WIDE_FRAME, REACH_PX, &others).expect("piece");
    let found = structure::find(&piece, &photo, WIDE_FRAME, REACH_PX, &others);
    let found = piece
        .without_structure(found, WIDE_FRAME, REACH_PX, &others)
        .expect("piece");
    for (p, d) in &correction(&found, &photo) {
        assert!((d - 0.1).abs() < 0.006, "{p:?} {d}");
    }
}

/// A mark too small on every side, 8 px of the object left all round, decided at Input exposure 0 EV and rendered both there
/// and 3 EV brighter: the patch has the background's tone, not the object's, and the later exposure's.
#[test]
fn a_mark_too_small_on_every_side_keeps_the_backgrounds_tone_at_any_exposure() {
    /// Three stops in LogC4 codes.
    const THREE_EV: f64 = 3.0 * structure::LEVEL_APART;
    let object = |x: i64, y: i64| (92..148).contains(&x) && (92..148).contains(&y);
    let at = |lift: f64| noisy(move |x, y| lift + if object(x, y) { 0.2 } else { WALL });
    let found = analysed(fill_of(|_, _| WALL), &at(0.0));
    for lift in [0.0, THREE_EV] {
        for (p, d) in &correction(&found, &at(lift)) {
            assert!((d - lift).abs() < 0.006, "{p:?} at {lift}: {d}");
        }
    }
}

/// A missed white strip on a red cover: the cap cuts each channel at its own place, which would tint the patch.
#[test]
fn a_missed_strip_of_another_colour_does_not_tint_a_fill() {
    const RED: [f64; 3] = [0.45, 0.25, 0.25];
    const WHITE: [f64; 3] = [0.56, 0.6, 0.6];
    let grain = textured_scene(WIDE_FRAME, [0.0; 3], NOISE, 3);
    let photo = Picture::from_fn(WIDE_FRAME, |x, y| {
        let of = if (140..164).contains(&x) { WHITE } else { RED };
        let n = grain.get(x, y).expect("in the frame");
        std::array::from_fn(|c| of[c] + n[c])
    });
    let content = content_from_fn(Window::new(80, 80, 80, 90), |_, _| RED).expect("grid");
    let piece = square_piece(Base::Fill {
        content,
        offsets: None,
    });
    let largest_of = |piece: &PieceAnalysis| {
        let made = reduce(piece, &ctx(&photo, 1.5));
        let mut most = [0.0f64; 3];
        for y in 100..140 {
            for x in 100..140 {
                let d = piece.tone.interp(&made.grid, f64::from(x), f64::from(y));
                for c in 0..3 {
                    most[c] = most[c].max(d[c].abs());
                }
            }
        }
        most
    };
    let before = largest_of(&piece);
    assert!(before[1] > before[0] + 0.01, "{before:?}");
    let after = largest_of(&analysed(piece, &photo));
    assert!(after.iter().all(|&d| d < 0.006), "{after:?}");
}
