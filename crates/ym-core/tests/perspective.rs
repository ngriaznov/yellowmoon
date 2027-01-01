//! The geometry of the perspective correction on the CPU (`docs/40-perspective.md` sections 2, 3 and 8):
//! gates PC-G2 (lines drawn on synthetic cameras come out upright and level) and PC-G5 (no empty pixel on
//! the frame's edge), and the properties the other tasks rely on. Random inputs come from fixed seeds.

// Test arithmetic on small synthetic pictures.
#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

use ym_core::pipeline::geometry::{FIT_MARGIN_PX, Geometry, canvas_to_oriented, fit_inside};
use ym_core::pipeline::perspective::{
    Correction, DIAGONAL_35MM_MM, GuideLine, LineError, LineKind, MAX_FACTOR, MIN_CORNER_W,
    Outline, SolvedAngles, fit_in_outline, focal_in_diagonals, largest_in_outline,
};
use ym_core::settings::NormRect;
use ym_gpu::cpu::RgbImage;
use ym_gpu::cpu::sampler::{SamplerWarp, sample_to_camera};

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

const FOCALS: [f64; 7] = [14.0, 24.0, 35.0, 50.0, 85.0, 135.0, 200.0];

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

fn focal(f35: f64) -> f64 {
    focal_in_diagonals(f35, (3, 2), (3, 2))
}

/// A correction with every slider somewhere in (or at the end of) its range.
fn any_correction(rng: &mut Lcg) -> Correction {
    Correction::new(
        rng.between(-30.0, 30.0),
        rng.between(-30.0, 30.0),
        rng.between(0.0, 120.0),
        rng.between(-50.0, 50.0),
        focal(rng.pick(&FOCALS)),
    )
}

fn any_geometry(rng: &mut Lcg) -> Geometry {
    let mut g = Geometry::camera_only(1 + (rng.next() * 8.0) as u16);
    g.quarter_turns = (rng.next() * 4.0) as u8;
    g.angle_deg = rng.between(-45.0, 45.0);
    g.with_correction(Some(any_correction(rng)))
        .with_warp((rng.next() < 0.25).then(bend))
}

// ---------------------------------------------------------------------------------------------
// PC-G2
// ---------------------------------------------------------------------------------------------

/// A line of the synthetic scene in the photo as it is on the canvas (after the bend, when there is one).
#[derive(Clone, Copy)]
struct Drawn {
    kind: LineKind,
    from: (f64, f64),
    to: (f64, f64),
}

/// The sensor's picture of one line: a soft ridge about 1.5 px wide.
fn picture(geometry: &Geometry, buf: (usize, usize), line: Drawn) -> RgbImage {
    let (cw, ch) = geometry.canvas_size(buf.0, buf.1);
    let canvas = (cw as f64, ch as f64);
    let (dx, dy) = (line.to.0 - line.from.0, line.to.1 - line.from.1);
    let len = dx.hypot(dy);
    let mut img = RgbImage::new(buf.0, buf.1);
    for y in 0..buf.1 {
        for x in 0..buf.0 {
            let s = [
                (x as f64 + 0.5) / buf.0 as f64,
                (y as f64 + 0.5) / buf.1 as f64,
            ];
            let o = ym_core::pipeline::geometry::sensor_to_oriented(geometry.exif_orientation, s);
            let c = ym_core::pipeline::geometry::oriented_to_canvas(geometry.quarter_turns, o);
            let (mut px, mut py) = (c[0] * canvas.0, c[1] * canvas.1);
            if let Some(w) = &geometry.warp {
                (px, py) = w.photo_to_canvas(canvas, px, py);
            }
            let d = ((px - line.from.0) * dy - (py - line.from.1) * dx) / len;
            let v = (-d * d / (2.0 * 1.5 * 1.5)).exp() as f32;
            img.set_pixel(x, y, [v, v, v]);
        }
    }
    img
}

/// The angle (degrees) by which the ridge in `out` is off upright (or level), found between the output
/// positions `a` and `b`: sub-pixel centroids across the line, then a straight line through them.
fn measured_tilt(out: &RgbImage, kind: LineKind, a: (f64, f64), b: (f64, f64)) -> (f64, usize) {
    let vertical = kind == LineKind::Vertical;
    // `u` runs along the line, `v` across it.
    let flip = |p: (f64, f64)| if vertical { (p.1, p.0) } else { p };
    let (a, b) = (flip(a), flip(b));
    let (along, across) = if vertical {
        (out.height, out.width)
    } else {
        (out.width, out.height)
    };
    let at = |u: usize, v: usize| {
        let (x, y) = if vertical { (v, u) } else { (u, v) };
        f64::from(out.pixel(x, y)[0])
    };
    let lo = (a.0.min(b.0) + 4.0).max(0.0) as usize;
    let hi = ((a.0.max(b.0) - 4.0) as usize).min(along.saturating_sub(1));
    let mut points = Vec::new();
    for u in lo..=hi {
        let t = (u as f64 + 0.5 - a.0) / (b.0 - a.0);
        let mut centre = a.1 + t * (b.1 - a.1);
        let mut whole = true;
        for _ in 0..4 {
            let first = (centre - 9.0).floor();
            if first < 1.0 || centre + 10.0 >= across as f64 - 1.0 {
                whole = false;
                break;
            }
            let (mut sum, mut moment) = (0.0, 0.0);
            for v in first as usize..first as usize + 19 {
                // A smooth window about the last centre keeps the centroid unbiased.
                let d = v as f64 + 0.5 - centre;
                let weight = at(u, v) * (-d * d / (2.0 * 4.0 * 4.0)).exp();
                sum += weight;
                moment += weight * d;
            }
            if sum < 0.5 {
                whole = false;
                break;
            }
            centre += 1.3 * moment / sum;
        }
        if whole {
            points.push((u as f64 + 0.5, centre));
        }
    }
    let n = points.len() as f64;
    let (mu, mv) = points
        .iter()
        .fold((0.0, 0.0), |s, p| (s.0 + p.0 / n, s.1 + p.1 / n));
    let (mut uu, mut uv) = (0.0, 0.0);
    for p in &points {
        uu += (p.0 - mu) * (p.0 - mu);
        uv += (p.0 - mu) * (p.1 - mv);
    }
    ((uv / uu).atan().to_degrees(), points.len())
}

/// `n` lines of one kind as the corrected picture has them upright or level, seen by the camera that
/// `truth` and `roll` describe.
fn scene(
    rng: &mut Lcg,
    geometry: &Geometry,
    truth: &Correction,
    roll_deg: f64,
    buf: (usize, usize),
    (kind, n): (LineKind, usize),
) -> Vec<Drawn> {
    let (cw, ch) = geometry.canvas_size(buf.0, buf.1);
    let (w, h) = (cw as f64, ch as f64);
    let plan = truth.plan((w, h)).expect("a canvas");
    assert!(!plan.limited);
    let (sin, cos) = (-roll_deg).to_radians().sin_cos();
    let photo = |x: f64, y: f64| {
        let (dx, dy) = (x - 0.5 * w, y - 0.5 * h);
        // About where the corrected photo is: a turned camera moves it a long way at a long focal length.
        let (x, y) = (
            plan.centre.0 + cos * dx - sin * dy,
            plan.centre.1 + sin * dx + cos * dy,
        );
        plan.inverse.apply(x, y).expect("in front of the camera")
    };
    let mut lines = Vec::new();
    for k in 0..n {
        let mut tries = 0;
        loop {
            tries += 1;
            assert!(tries < 10_000, "no such line: {truth:?} roll {roll_deg}");
            // One line on each side, so that two of a kind converge well outside the photo.
            let at = match (n, k) {
                (1, _) => rng.between(0.2, 0.8),
                (_, 0) => rng.between(0.25, 0.4),
                _ => rng.between(0.6, 0.75),
            };
            let (s, e) = (rng.between(0.18, 0.32), rng.between(0.68, 0.82));
            let (from, to) = match kind {
                LineKind::Vertical => (photo(at * w, s * h), photo(at * w, e * h)),
                LineKind::Level => (photo(s * w, at * h), photo(e * w, at * h)),
            };
            let inside = |p: (f64, f64)| {
                (0.04 * w..=0.96 * w).contains(&p.0) && (0.04 * h..=0.96 * h).contains(&p.1)
            };
            if inside(from) && inside(to) {
                lines.push(Drawn { kind, from, to });
                break;
            }
        }
    }
    lines
}

/// The drawn line as the settings keep it: fractions of the oriented photo.
fn stored(geometry: &Geometry, buf: (usize, usize), line: Drawn) -> GuideLine {
    let (cw, ch) = geometry.canvas_size(buf.0, buf.1);
    let canvas = (cw as f64, ch as f64);
    let place = |(x, y): (f64, f64)| {
        let (x, y) = match &geometry.warp {
            Some(w) => w.canvas_to_photo(canvas, x, y),
            None => (x, y),
        };
        canvas_to_oriented(geometry.quarter_turns, [x / canvas.0, y / canvas.1])
    };
    GuideLine {
        kind: line.kind,
        from: place(line.from),
        to: place(line.to),
    }
}

#[test]
fn pc_g2_lines_drawn_on_synthetic_cameras_come_out_upright_and_level() {
    let mixes: [(usize, usize); 8] = [
        (1, 0),
        (0, 1),
        (2, 0),
        (0, 2),
        (1, 1),
        (2, 1),
        (1, 2),
        (2, 2),
    ];
    let buf = (600usize, 400usize);
    let mut rng = Lcg(40);
    let (mut worst, mut measured, mut case) = (0.0f64, 0usize, 0usize);
    for mix in mixes {
        for exif in 1..=8u16 {
            for turns in 0..4u8 {
                let f35 = FOCALS[case % FOCALS.len()];
                // Every fifth case through the lens's bend.
                let warp = (case % 5 == 4).then(bend);
                case += 1;
                let mut g = Geometry::camera_only(exif).with_warp(warp);
                g.quarter_turns = turns;
                // A camera that only has the angles its lines can set (the others stay at 0), so that the
                // solve can meet every line exactly; drawn again where it is past the limits with the Aspect.
                let single = mix.0 + mix.1 == 1;
                let (cw, ch) = g.canvas_size(buf.0, buf.1);
                let (aspect, truth) = loop {
                    let aspect = rng.between(-50.0, 50.0);
                    let v = rng.between(-12.0, 12.0);
                    let h = rng.between(-12.0, 12.0);
                    let camera = |aspect| {
                        Correction::new(
                            if mix.0 > 0 && !single { v } else { 0.0 },
                            if mix.1 > 0 && !single { h } else { 0.0 },
                            100.0,
                            aspect,
                            focal(f35),
                        )
                    };
                    let within = camera(aspect)
                        .plan((cw as f64, ch as f64))
                        .is_some_and(|p| !p.limited);
                    if within {
                        break (aspect, camera(0.0));
                    }
                };
                // Large angles too: the Aspect is applied after Straighten and must not tip a line.
                let roll = rng.between(-15.0, 15.0);
                let mut lines = scene(&mut rng, &g, &truth, roll, buf, (LineKind::Vertical, mix.0));
                lines.extend(scene(
                    &mut rng,
                    &g,
                    &truth,
                    roll,
                    buf,
                    (LineKind::Level, mix.1),
                ));
                let guides: Vec<GuideLine> = lines.iter().map(|&l| stored(&g, buf, l)).collect();
                let solved = g
                    .solve_lines(buf, &guides, focal(f35), aspect)
                    .expect("lines that can be used");
                assert!(
                    !solved.limited,
                    "{mix:?} {f35} aspect {aspect} roll {roll} {truth:?} {solved:?} {guides:?}"
                );
                // An angle the lines do not set stays at 0.
                if mix.1 == 0 {
                    assert_eq!(solved.horizontal_deg, 0.0);
                }
                if mix.0 == 0 {
                    assert_eq!(solved.vertical_deg, 0.0);
                }
                if lines.len() == 1 {
                    assert_eq!((solved.vertical_deg, solved.horizontal_deg), (0.0, 0.0));
                }
                g.angle_deg = solved.straighten_deg;
                let g = g.with_correction(Some(Correction::new(
                    solved.vertical_deg,
                    solved.horizontal_deg,
                    100.0,
                    aspect,
                    focal(f35),
                )));
                let (ow, oh) = g.output_size(buf.0, buf.1);
                let grid = g.grid(buf, (ow, oh)).sampler_grid();
                for (line, guide) in lines.iter().zip(&guides) {
                    let src = picture(&g, buf, *line);
                    let end = |p| g.oriented_to_final(buf, p).expect("in front");
                    let (a, b) = (end(guide.from), end(guide.to));
                    // Only the part of the output the line is in.
                    let span = |p: f64, q: f64, limit: usize| {
                        let lo = ((p.min(q) - 24.0).floor().max(0.0) as usize).min(limit);
                        let hi = ((p.max(q) + 24.0).ceil().max(0.0) as usize).min(limit);
                        (lo, hi - lo)
                    };
                    let ((x0, w), (y0, h)) = (span(a.0, b.0, ow), span(a.1, b.1, oh));
                    let out = sample_to_camera(&src, (0, 0), &grid, (x0, y0), w, h).img;
                    let shift = |p: (f64, f64)| (p.0 - x0 as f64, p.1 - y0 as f64);
                    let (tilt, points) = measured_tilt(&out, line.kind, shift(a), shift(b));
                    assert!(
                        points > 100,
                        "{points} points of {mix:?} exif {exif} {turns}"
                    );
                    assert!(
                        tilt.abs() < 0.02,
                        "mix {mix:?} exif {exif} turns {turns} f35 {f35} bend {}: {:?} off by {tilt} deg",
                        warp.is_some(),
                        line.kind
                    );
                    worst = worst.max(tilt.abs());
                    measured += 1;
                }
            }
        }
    }
    eprintln!("PC-G2: {measured} lines in {case} pictures, the worst off by {worst:.4} deg");
}

#[test]
fn lines_are_refused_with_the_reason() {
    let g = Geometry::camera_only(1);
    let line = |kind, from, to| GuideLine { kind, from, to };
    let v = LineKind::Vertical;
    let solve = |lines: &[GuideLine]| g.solve_lines((600, 400), lines, focal(35.0), 0.0);
    let a = line(v, [0.2, 0.2], [0.2, 0.8]);
    assert_eq!(solve(&[]), Err(LineError::Count));
    assert_eq!(solve(&[a, a, a]), Err(LineError::Count));
    assert_eq!(solve(&[a; 5]), Err(LineError::Count));
    assert_eq!(
        solve(&[line(v, [0.5, 0.5], [0.5, 0.5])]),
        Err(LineError::TooShort)
    );
    assert_eq!(
        solve(&[line(v, [f64::NAN, 0.5], [0.5, 0.9])]),
        Err(LineError::TooShort)
    );
    // Two verticals that cross in the photo, and the same two drawn as one of each kind.
    let (p, q) = (
        line(v, [0.3, 0.1], [0.6, 0.9]),
        line(v, [0.6, 0.1], [0.3, 0.9]),
    );
    assert_eq!(solve(&[p, q]), Err(LineError::Crossing));
    assert!(solve(&[p, line(LineKind::Level, q.from, q.to)]).is_ok());
    assert_eq!(
        LineError::Crossing.to_string(),
        "These two lines cross. Draw them along edges that run the same way."
    );
    // The extensions meeting inside the photo is enough.
    let (p, q) = (
        line(v, [0.3, 0.05], [0.4, 0.2]),
        line(v, [0.6, 0.05], [0.5, 0.2]),
    );
    assert_eq!(solve(&[p, q]), Err(LineError::Crossing));
    // One line moves Straighten only.
    let s = solve(&[line(v, [0.5, 0.1], [0.55, 0.9])]).expect("one line");
    assert_eq!(
        (s.vertical_deg, s.horizontal_deg, s.limited),
        (0.0, 0.0, false)
    );
    // A line far off level-or-upright is held to the slider.
    let s = solve(&[line(v, [0.1, 0.1], [0.9, 0.4])]).expect("one line");
    assert!(s.limited && s.straighten_deg.abs() == 45.0, "{s:?}");
}

#[test]
fn at_the_limits_straighten_is_solved_again() {
    let g = Geometry::camera_only(1);
    let buf = (600usize, 400usize);
    let mut rng = Lcg(52);
    // A camera tilted beyond the slider (34 deg at 50 mm) and rolled: two verticals say so.
    for roll in [-8.0f64, 0.0, 6.0] {
        let (w, h) = (600.0, 400.0);
        let f = focal(50.0) * f64::hypot(w, h);
        let (st, ct) = 34.0f64.to_radians().sin_cos();
        let (sr, cr) = (-roll).to_radians().sin_cos();
        // A point of the corrected picture seen by the camera: un-rolled, then un-tilted (Rx transposed).
        let seen = |x: f64, y: f64| {
            let (x, y) = (cr * x - sr * y, sr * x + cr * y);
            let (x, y, z) = (x / f, ct * (y / f) + st, -st * (y / f) + ct);
            [0.5 + f * x / z / w, 0.5 + f * y / z / h]
        };
        let lines = [-120.0, 120.0].map(|x| GuideLine {
            kind: LineKind::Vertical,
            from: seen(x, -40.0 - 10.0 * rng.next()),
            to: seen(x, 90.0),
        });
        let s = g
            .solve_lines(buf, &lines, focal(50.0), 0.0)
            .expect("two lines");
        assert!(s.limited && s.horizontal_deg == 0.0, "{s:?}");
        assert!((s.vertical_deg - 30.0).abs() < 1e-9, "{s:?}");
        // The tilt that is left over is the same on both sides: the picture is not tipped.
        let fixed = g.with_correction(Some(Correction::new(30.0, 0.0, 100.0, 0.0, focal(50.0))));
        let mut fixed = fixed;
        fixed.angle_deg = s.straighten_deg;
        let tilt = |l: &GuideLine| {
            let a = fixed.oriented_to_final(buf, l.from).expect("in front");
            let b = fixed.oriented_to_final(buf, l.to).expect("in front");
            ((b.0 - a.0) / (b.1 - a.1)).atan().to_degrees()
        };
        let (left, right) = (tilt(&lines[0]), tilt(&lines[1]));
        assert!(
            (left + right).abs() < 0.1,
            "roll {roll}: {left} {right} {s:?}"
        );
    }
}

/// The sum of the squared residuals of `lines` at the angles `(v, h, roll)` in degrees: the sine-like
/// distance of each line's plane normal from upright or level, as `docs/40` section 2.3 defines it, written
/// here on its own.
fn line_cost(buf: (f64, f64), f: f64, lines: &[GuideLine], [v, h, roll]: [f64; 3]) -> f64 {
    let (sv, cv) = v.to_radians().sin_cos();
    let (sh, ch) = h.to_radians().sin_cos();
    let (sr, cr) = roll.to_radians().sin_cos();
    lines
        .iter()
        .map(|l| {
            let ray = |p: [f64; 2]| [(p[0] - 0.5) * buf.0 / f, (p[1] - 0.5) * buf.1 / f, 1.0];
            let (p, q) = (ray(l.from), ray(l.to));
            let n = [
                p[1] * q[2] - p[2] * q[1],
                p[2] * q[0] - p[0] * q[2],
                p[0] * q[1] - p[1] * q[0],
            ];
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            let n = n.map(|v| v / len);
            // Ry, then Rx, then Rz.
            let a = [ch * n[0] + sh * n[2], n[1], -sh * n[0] + ch * n[2]];
            let b = [a[0], cv * a[1] - sv * a[2], sv * a[1] + cv * a[2]];
            let c = [cr * b[0] - sr * b[1], sr * b[0] + cr * b[1]];
            let r = match l.kind {
                LineKind::Vertical => c[1],
                LineKind::Level => c[0],
            };
            r * r
        })
        .sum()
}

/// A line of any sort: anywhere, almost upright, almost level or very short.
fn any_line(rng: &mut Lcg, kind: LineKind, near: Option<GuideLine>) -> GuideLine {
    let point = |rng: &mut Lcg| [rng.between(0.0, 1.0), rng.between(0.0, 1.0)];
    let from = point(rng);
    let to = match (rng.next() * 5.0) as u32 {
        // Very short.
        0 => [
            from[0] + rng.between(-0.01, 0.01),
            from[1] + rng.between(-0.01, 0.01),
        ],
        // Nearly upright or nearly level, as the kind says or the other way.
        1 => [from[0] + rng.between(-0.02, 0.02), rng.between(0.0, 1.0)],
        2 => [rng.between(0.0, 1.0), from[1] + rng.between(-0.02, 0.02)],
        _ => point(rng),
    };
    match near {
        // Nearly parallel to, or nearly on, an earlier line.
        Some(l) if rng.next() < 0.25 => {
            let (dx, dy) = (rng.between(-0.2, 0.2), rng.between(-0.2, 0.2));
            let jitter = rng.pick(&[0.0, 1e-6, 1e-3]);
            GuideLine {
                kind,
                from: [l.from[0] + dx, l.from[1] + dy],
                to: [l.to[0] + dx + jitter, l.to[1] + dy],
            }
        }
        _ => GuideLine { kind, from, to },
    }
}

#[test]
fn any_lines_give_a_finite_answer_in_range_no_worse_than_none() {
    let mixes: [(usize, usize); 8] = [
        (1, 0),
        (0, 1),
        (2, 0),
        (0, 2),
        (1, 1),
        (2, 1),
        (1, 2),
        (2, 2),
    ];
    let buf = (600usize, 400usize);
    let size = (600.0, 400.0);
    let g = Geometry::camera_only(1);
    let mut rng = Lcg(53);
    let (mut solved, mut limited, mut worse) = (0usize, 0usize, 0.0f64);
    let (mut moved, mut jumps) = (0.0f64, Vec::new());
    for k in 0..9000 {
        let (nv, nl) = mixes[k % mixes.len()];
        let mut lines: Vec<GuideLine> = Vec::new();
        for i in 0..nv + nl {
            let kind = if i < nv {
                LineKind::Vertical
            } else {
                LineKind::Level
            };
            let near = lines.last().copied();
            lines.push(any_line(&mut rng, kind, near));
        }
        let f35 = rng.pick(&FOCALS);
        let aspect = rng.between(-50.0, 50.0);
        let solve = |lines: &[GuideLine]| g.solve_lines(buf, lines, focal(f35), aspect);
        let Ok(s) = solve(&lines) else { continue };
        solved += 1;
        limited += usize::from(s.limited);
        let angles = [s.vertical_deg, s.horizontal_deg, s.straighten_deg];
        assert!(angles.iter().all(|a| a.is_finite()), "{lines:?} {s:?}");
        assert!(s.vertical_deg.abs() <= 30.0 + 1e-9 && s.horizontal_deg.abs() <= 30.0 + 1e-9);
        assert!(s.straighten_deg.abs() <= 45.0);
        let f = focal(f35) * f64::hypot(size.0, size.1);
        let excess = line_cost(size, f, &lines, angles) - line_cost(size, f, &lines, [0.0; 3]);
        // The pull may cost a millionth of the squared angles.
        assert!(
            excess < 2e-6,
            "{f35} mm, {lines:?}: {s:?} worse by {excess}"
        );
        worse = worse.max(excess);
        // One end moved by a ten-thousandth of a pixel.
        let i = (rng.next() * lines.len() as f64) as usize % lines.len();
        let at = |d: f64| {
            let mut other = lines.clone();
            other[i].to[0] += d / 600.0;
            solve(&other).ok()
        };
        let apart = |a: &SolvedAngles, b: &SolvedAngles| {
            (a.vertical_deg - b.vertical_deg)
                .abs()
                .max((a.horizontal_deg - b.horizontal_deg).abs())
                .max((a.straighten_deg - b.straighten_deg).abs())
        };
        let Some(t) = at(1e-4) else { continue };
        if t.limited != s.limited {
            continue;
        }
        moved = moved.max(apart(&s, &t));
        if apart(&s, &t) <= 0.01 {
            continue;
        }
        // A steep change or a jump? Halve the move towards the half with the larger change: what stays
        // large down to a move of 1e-4 / 2^24 px is a jump.
        let (mut lo, mut a, mut hi, mut b) = (0.0, s, 1e-4, t);
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            let Some(m) = at(mid) else { break };
            if apart(&a, &m) >= apart(&m, &b) {
                (hi, b) = (mid, m);
            } else {
                (lo, a) = (mid, m);
            }
        }
        if a.limited == b.limited && apart(&a, &b) > 0.05 {
            jumps.push(format!(
                "{f35} mm aspect {aspect}: {lines:?} line {i} at {lo} px: {a:?} then {b:?}"
            ));
        }
    }
    eprintln!(
        "random lines: {solved} solved, {limited} at a limit, cost over no correction at most {worse:.2e}; the largest change for a move of 1e-4 px is {moved:.2e} deg, {} jumps",
        jumps.len()
    );
    assert!(solved > 3000 && limited > 100);
    // Two answers can be as good as each other (mirror images, for lines that contradict each other); this
    // seed meets none.
    assert!(jumps.is_empty(), "{:#?}", &jumps[..jumps.len().min(5)]);
}

// ---------------------------------------------------------------------------------------------
// Maps
// ---------------------------------------------------------------------------------------------

#[test]
fn forward_and_inverse_are_each_others_inverse_and_the_two_grids_agree() {
    let mut rng = Lcg(41);
    let (mut worst_plan, mut worst_final) = (0.0f64, 0.0f64);
    let buf = (6000usize, 4000usize);
    for _ in 0..300 {
        let mut g = any_geometry(&mut rng);
        g.crop = NormRect {
            x: rng.between(0.0, 0.3),
            y: rng.between(0.0, 0.3),
            width: rng.between(0.3, 0.7),
            height: rng.between(0.3, 0.7),
        };
        let (cw, ch) = g.canvas_size(buf.0, buf.1);
        let plan = g.correction_plan(buf.0, buf.1);
        if let Some(plan) = plan {
            for _ in 0..8 {
                let (x, y) = (rng.next() * cw as f64, rng.next() * ch as f64);
                let (qx, qy) = plan.forward.apply(x, y).expect("in front");
                let (bx, by) = plan.inverse.apply(qx, qy).expect("in front");
                worst_plan = worst_plan.max((bx - x).hypot(by - y));
            }
        }
        let out = g.output_size(buf.0, buf.1);
        let grid = g.grid(buf, out);
        let sampler = grid.sampler_grid();
        for _ in 0..8 {
            let (x, y) = ((rng.next() * out.0 as f64), (rng.next() * out.1 as f64));
            assert_eq!(grid.source_at(x, y), sampler.source_at(x, y));
            let Some(o) = g.final_to_oriented(buf, x, y) else {
                continue;
            };
            assert!(sampler.photo_at(x, y).is_some());
            if let Some((cx, cy)) = sampler.canvas_of(x, y) {
                let (bx, by) = sampler.output_of_canvas(cx, cy).expect("invertible");
                worst_final = worst_final.max((bx - x).hypot(by - y));
            }
            // A bend's clamp to the photo does not round-trip.
            if g.warp.is_none() || o.iter().all(|c| (0.001..0.999).contains(c)) {
                let (bx, by) = g.oriented_to_final(buf, o).expect("in front");
                // The grid's output of the crop's own size is the final image up to the rounded size.
                worst_final = worst_final.max((bx - x).hypot(by - y));
            }
        }
    }
    eprintln!("round trips: plan {worst_plan:.2e} px, final image {worst_final:.2e} px");
    assert!(worst_plan < 1e-6 && worst_final < 1e-6);
}

#[test]
fn a_correction_that_goes_to_zero_gives_the_picture_without_one() {
    let mut rng = Lcg(42);
    let buf = (600usize, 400usize);
    let mut worst = 0.0f64;
    for _ in 0..100 {
        let mut plain = Geometry::camera_only(1 + (rng.next() * 8.0) as u16)
            .with_warp((rng.next() < 0.3).then(bend));
        plain.quarter_turns = (rng.next() * 4.0) as u8;
        plain.angle_deg = rng.pick(&[0.0, 3.5, -20.0]);
        plain.crop = NormRect {
            x: rng.between(0.0, 0.2),
            y: rng.between(0.0, 0.2),
            width: rng.between(0.4, 0.8),
            height: rng.between(0.4, 0.8),
        };
        if rng.next() < 0.5 {
            plain = plain.at_full_resolution();
        }
        let tiny = plain.with_correction(Some(Correction::new(
            1e-7,
            -1e-7,
            100.0,
            1e-7,
            focal(rng.pick(&FOCALS)),
        )));
        assert!(tiny.correction.is_some());
        let out = plain.output_size(buf.0, buf.1);
        assert_eq!(tiny.output_size(buf.0, buf.1), out);
        let (a, b) = (plain.grid(buf, out), tiny.grid(buf, out));
        for y in (0..out.1).step_by(7) {
            for x in (0..out.0).step_by(7) {
                if let (Some(p), Some(q)) = (a.source(x, y), b.source(x, y)) {
                    worst = worst.max((p.0 - q.0).hypot(p.1 - q.1));
                }
            }
        }
        // An identity correction is no correction at all.
        let none = plain.with_correction(Some(Correction::new(20.0, 5.0, 0.0, 0.0, focal(35.0))));
        assert_eq!(none, plain);
    }
    eprintln!("continuity: a correction of 1e-7 deg moves a position by at most {worst:.2e} px");
    assert!(worst < 1e-5);
}

#[test]
fn the_crop_canvas_does_not_jump_not_even_where_the_limit_starts() {
    let canvas = (6000.0, 4000.0);
    let mut worst = 0.0f64;
    for (h, aspect) in [(0.0, 0.0), (11.0, 30.0), (-25.0, -50.0)] {
        for f35 in [14.0, 35.0, 200.0] {
            let mut last: Option<[f64; 4]> = None;
            for k in 0..=3000 {
                let v = f64::from(k) * 0.01;
                let p = Correction::new(v, h * v / 30.0, 100.0, aspect, focal(f35))
                    .plan(canvas)
                    .expect("a canvas");
                let now = [p.centre.0, p.centre.1, p.size.0, p.size.1];
                if let Some(last) = last {
                    for i in 0..4 {
                        worst = worst.max((now[i] - last[i]).abs());
                    }
                }
                last = Some(now);
            }
        }
    }
    eprintln!("the crop canvas moves by at most {worst:.2} px of 6000 per 0.01 deg");
    // A steep but continuous move: 0.01 deg of a 14 mm lens near its limit.
    assert!(worst < 12.0, "{worst}");
}

#[test]
fn the_limits_hold_and_say_so() {
    let mut rng = Lcg(43);
    let (mut limited, mut worst_factor, mut least_w) = (0usize, 0.0f64, f64::INFINITY);
    for _ in 0..600 {
        let canvas = rng.pick(&[(6000.0, 4000.0), (4000.0, 6000.0), (3000.0, 3000.0)]);
        let c = any_correction(&mut rng);
        let p = c.plan(canvas).expect("a canvas");
        let centre = p.forward.homogeneous(0.5 * canvas.0, 0.5 * canvas.1)[2];
        let w = [(0.0, 0.0), (canvas.0, 0.0), (0.0, canvas.1), canvas]
            .into_iter()
            .map(|(x, y)| p.forward.homogeneous(x, y)[2] / centre)
            .fold(f64::INFINITY, f64::min);
        least_w = least_w.min(w);
        worst_factor = worst_factor.max(p.factor);
        assert!(w >= MIN_CORNER_W - 1e-9 && p.factor <= MAX_FACTOR + 1e-9);
        assert!(p.factor >= 1.0);
        let full = (
            c.amount_pct / 100.0 * c.vertical_deg,
            c.amount_pct / 100.0 * c.horizontal_deg,
        );
        if p.limited {
            limited += 1;
            // Both angles by the same part, and one of the two limits is reached.
            assert!((p.vertical_deg * full.1 - p.horizontal_deg * full.0).abs() < 1e-9);
            assert!(
                w < MIN_CORNER_W + 1e-6 || p.factor > MAX_FACTOR - 1e-6,
                "{w} {}",
                p.factor
            );
            // The applied angles are the most: every smaller part is within too.
            for k in 1..20 {
                let t = f64::from(k) / 20.0;
                let q = Correction::new(
                    p.vertical_deg * t,
                    p.horizontal_deg * t,
                    100.0,
                    c.aspect,
                    c.focal_diagonals,
                )
                .plan(canvas)
                .expect("a canvas");
                assert!(!q.limited, "{t} of {p:?}");
            }
        } else {
            assert!((p.vertical_deg - full.0).abs() < 1e-9);
            assert!((p.horizontal_deg - full.1).abs() < 1e-9);
        }
    }
    eprintln!(
        "limits: {limited} of 600 held back; g at most {worst_factor:.6}, w at least {least_w:.6}"
    );
    assert!(limited > 20);
    // The spec's example: 24 mm and 10 degrees is 1.11 times the canvas.
    let p = Correction::new(10.0, 0.0, 100.0, 0.0, focal(24.0))
        .plan((6000.0, 4000.0))
        .expect("a canvas");
    assert!((p.factor - 1.11).abs() < 0.01 && !p.limited, "{}", p.factor);
}

#[test]
fn the_focal_length_refers_to_the_whole_sensor_picture() {
    let whole = focal_in_diagonals(24.0, (6000, 4000), (6000, 4000));
    assert!((whole - 24.0 / DIAGONAL_35MM_MM).abs() < 1e-15);
    // The same picture cut by the lens's auto crop is more diagonals long.
    let cut = focal_in_diagonals(24.0, (6000, 4000), (5700, 3800));
    assert!((cut - whole * 6000.0 / 5700.0).abs() < 1e-12);
    // A reduced view has the same number of diagonals.
    let small = focal_in_diagonals(24.0, (750, 500), (750, 500));
    assert!((small - whole).abs() < 1e-12);
}

// ---------------------------------------------------------------------------------------------
// The inside test and the bounds
// ---------------------------------------------------------------------------------------------

#[test]
fn the_inside_rows_and_the_source_bounds_are_the_predicates_own() {
    let mut rng = Lcg(44);
    let buf = (300usize, 200usize);
    for case in 0..80 {
        let g = any_geometry(&mut rng);
        let out = (
            rng.between(60.0, 200.0) as usize,
            rng.between(60.0, 200.0) as usize,
        );
        // Every other grid shows only a window of its output, as a view of a cropped photo does.
        let window = (case % 2 == 1).then(|| {
            let (x0, y0) = (rng.between(0.0, 40.0), rng.between(0.0, 40.0));
            [
                x0,
                y0,
                x0 + rng.between(1.0, 150.0),
                y0 + rng.between(1.0, 150.0),
            ]
        });
        let grid = g.grid(buf, out).sampler_grid().with_window(window);
        let off = (rng.between(0.0, 20.0) as usize, 3usize);
        let (w, h) = (out.0, out.1);
        for n in [1usize, 3] {
            let rows = grid.inside_rows(off, w, h, n);
            for y in 0..h {
                for j in 0..n {
                    for i in 0..n {
                        let iv = rows[(y * n + j) * n + i];
                        for x in 0..w {
                            let inside = grid
                                .source_at(
                                    (off.0 + x) as f64 + (i as f64 + 0.5) / n as f64,
                                    (off.1 + y) as f64 + (j as f64 + 0.5) / n as f64,
                                )
                                .is_some();
                            let claimed = iv[0] <= x as i32 && x as i32 <= iv[1];
                            assert_eq!(inside, claimed, "case {case} row {y} x {x}: {iv:?}");
                        }
                    }
                }
            }
        }
        let (ox, oy) = (off.0, off.1);
        let bounds = grid.source_bounds(ox, oy, w, h, 3);
        for y in oy..oy + h {
            for x in ox..ox + w {
                let Some((sx, sy)) = grid.source(x, y) else {
                    continue;
                };
                let (x0, y0, x1, y1) = bounds.expect("the rectangle samples the photo");

                // Two pixels of filter about every position are inside the bounds.
                assert!(
                    (x0 as f64) <= (sx - 2.0).max(0.0)
                        && (y0 as f64) <= (sy - 2.0).max(0.0)
                        && (x1 as f64) >= (sx + 2.0).min(buf.0 as f64)
                        && (y1 as f64) >= (sy + 2.0).min(buf.1 as f64),
                    "case {case}: ({sx}, {sy}) outside {bounds:?}"
                );
            }
        }
    }
}

#[test]
fn the_picture_does_not_depend_on_the_thread_count() {
    let mut rng = Lcg(45);
    let buf = (300usize, 200usize);
    let mut src = RgbImage::new(buf.0, buf.1);
    for y in 0..buf.1 {
        for x in 0..buf.0 {
            src.set_pixel(
                x,
                y,
                [rng.next() as f32, rng.next() as f32, rng.next() as f32],
            );
        }
    }
    for _ in 0..6 {
        let g = any_geometry(&mut rng);
        for out in [(220usize, 150usize), (60, 40)] {
            let grid = g.grid(buf, out).sampler_grid();
            let on = |threads: usize| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("a pool")
                    .install(|| sample_to_camera(&src, (0, 0), &grid, (0, 0), out.0, out.1))
            };
            assert_eq!(on(1), on(5));
            // A tile is the same pixels as the whole picture.
            let whole = on(2);
            let tile = sample_to_camera(&src, (0, 0), &grid, (17, 11), 30, 20);
            for y in 0..20 {
                for x in 0..30 {
                    assert_eq!(tile.img.pixel(x, y), whole.img.pixel(x + 17, y + 11));
                }
            }
        }
    }
}

#[test]
fn the_aspect_alone_is_a_correction_applied_after_straighten() {
    let mut g = Geometry::camera_only(1).with_correction(Some(Correction::new(
        0.0,
        0.0,
        100.0,
        50.0,
        focal(35.0),
    )));
    let plan = g.correction_plan(600, 400).expect("a correction");
    assert!((plan.factor - 2f64.sqrt()).abs() < 1e-12);
    g.angle_deg = 30.0;
    // A level line of the straightened picture stays level: two output pixels of a row read buffer
    // positions that differ along the straighten direction only, whatever the Aspect.
    let out = g.output_size(600, 400);
    let grid = g.grid((600, 400), out);
    let (a, b) = (
        grid.source_at(300.0, 200.0).expect("inside"),
        grid.source_at(340.0, 200.0).expect("inside"),
    );
    let angle = (b.1 - a.1).atan2(b.0 - a.0).to_degrees();
    assert!((angle + 30.0).abs() < 1e-9, "{angle}");
}

#[test]
fn a_corrected_picture_is_never_a_copy() {
    let g = Geometry::camera_only(1)
        .at_full_resolution()
        .with_correction(Some(Correction::new(1e-7, 0.0, 100.0, 0.0, focal(35.0))));
    let out = g.output_size(600, 400);
    let grid = g.grid((600, 400), out);
    assert!(!grid.is_pixel_copy() && !grid.sampler_grid().is_pixel_copy());
    assert_eq!(
        grid.sampler_grid().kernel(),
        ym_gpu::cpu::sampler::Kernel::Bicubic
    );
    // Seen small, the kernel is the box, by the largest shrink of the picture.
    let small = g.grid((600, 400), (150, 100)).sampler_grid();
    assert!(matches!(
        small.kernel(),
        ym_gpu::cpu::sampler::Kernel::Box(_)
    ));
}

// ---------------------------------------------------------------------------------------------
// The DNG's upright geometry
// ---------------------------------------------------------------------------------------------

#[test]
fn the_upright_geometry_of_a_corrected_photo_samples_the_baked_positions() {
    let mut rng = Lcg(46);
    let (w, h) = (97usize, 61usize);
    let mut worst = 0.0f64;
    for exif in 1..=8u16 {
        for turns in 0..4u8 {
            let mut baked = Geometry::camera_only(exif)
                .with_warp((turns % 2 == 0).then(bend))
                .with_correction(Some(any_correction(&mut rng)))
                .at_full_resolution();
            baked.quarter_turns = turns;
            baked.angle_deg = rng.between(-20.0, 20.0);
            baked.crop = NormRect {
                x: 0.2573,
                y: 0.1931,
                width: 0.4981,
                height: 0.5113,
            };
            let up = baked.upright(w, h, true);
            let (bw, bh) = baked.output_size(w, h);
            let (uw, uh) = up.output_size(w, h);
            let swapped = (5..=8).contains(&exif) != (turns % 2 == 1);
            assert_eq!((uw, uh), if swapped { (bh, bw) } else { (bw, bh) });
            let (gb, gu) = (baked.grid((w, h), (bw, bh)), up.grid((w, h), (uw, uh)));
            for y in 0..uh {
                for x in 0..uw {
                    // The upright pixel in the oriented picture, then the user's turns.
                    let (mut px, mut py) = match exif {
                        2 => (uw - 1 - x, y),
                        3 => (uw - 1 - x, uh - 1 - y),
                        4 => (x, uh - 1 - y),
                        5 => (y, x),
                        6 => (uh - 1 - y, x),
                        7 => (uh - 1 - y, uw - 1 - x),
                        8 => (y, uw - 1 - x),
                        _ => (x, y),
                    };
                    let (mut ow, mut oh) = if (5..=8).contains(&exif) {
                        (uh, uw)
                    } else {
                        (uw, uh)
                    };
                    for _ in 0..turns {
                        (px, py) = (oh - 1 - py, px);
                        (ow, oh) = (oh, ow);
                    }
                    assert_eq!((ow, oh), (bw, bh));
                    match (gu.source(x, y), gb.source(px, py)) {
                        (None, None) => {}
                        (Some(a), Some(b)) => worst = worst.max((a.0 - b.0).hypot(a.1 - b.1)),
                        other => panic!("exif {exif} turns {turns} ({x}, {y}): {other:?}"),
                    }
                }
            }
        }
    }
    eprintln!("upright against baked: at most {worst:.2e} px");
    assert!(worst < 1e-6);
}

// ---------------------------------------------------------------------------------------------
// The frame: PC-G5 and the two functions
// ---------------------------------------------------------------------------------------------

/// The pixels on the edge of the output that have no photo.
fn empty_edge_pixels(geometry: Geometry, buf: (usize, usize)) -> usize {
    let (ow, oh) = geometry.output_size(buf.0, buf.1);
    let grid = geometry.grid(buf, (ow, oh));
    let top_and_bottom = (0..ow).flat_map(|x| [(x, 0), (x, oh - 1)]);
    let sides = (0..oh).flat_map(|y| [(0, y), (ow - 1, y)]);
    top_and_bottom
        .chain(sides)
        .filter(|&(x, y)| grid.source(x, y).is_none())
        .count()
}

#[test]
fn pc_g5_no_empty_pixel_on_the_frames_edge() {
    let mut rng = Lcg(47);
    let sizes = [
        (6000usize, 4000usize),
        (4024, 6048),
        (3000, 3000),
        (7008, 2304),
        (9504, 6336),
        (4000, 3000),
    ];
    let (mut frames, mut empty, mut least) = (0usize, 0usize, f64::INFINITY);
    for _ in 0..1500 {
        let (w, h) = rng.pick(&sizes);
        let g = any_geometry(&mut rng);
        let outline = g.outline(w, h);
        let width = rng.between(0.1, 1.0);
        let height = rng.between(0.1, 1.0);
        let rect = NormRect {
            x: rng.next() * (1.0 - width),
            y: rng.next() * (1.0 - height),
            width,
            height,
        };
        let aspect = rng.pick(&[1.5, 1.0 / 1.5, 1.0, 0.8, 16.0 / 9.0, 4.0]);
        for frame in [
            fit_in_outline(rect, &outline, FIT_MARGIN_PX),
            largest_in_outline(aspect, &outline, FIT_MARGIN_PX),
        ] {
            let mut framed = g;
            framed.crop = frame;
            let (cw, ch) = outline.size;
            least = least.min((frame.width * cw).min(frame.height * ch));
            frames += 1;
            empty += empty_edge_pixels(framed.at_full_resolution(), (w, h));
            for k in [1usize, 3, 8, 16] {
                empty += empty_edge_pixels(framed, ((w + k / 2) / k, (h + k / 2) / k));
            }
            assert_eq!(empty, 0, "{w}x{h} {g:?} {rect:?} -> {frame:?}");
        }
    }
    eprintln!(
        "PC-G5: {frames} frames at full size and four reductions, {empty} empty pixels; the smallest side {least:.0} px"
    );
}

/// Whether the four corners of `r` are inside the outline (by at least `margin`, less a rounding) and on
/// the canvas.
fn inside(outline: &Outline, r: NormRect, margin: f64) -> bool {
    let (w, h) = outline.size;
    let c = outline.corners;
    let area: f64 = (0..4)
        .map(|k| c[k][0] * c[(k + 1) % 4][1] - c[(k + 1) % 4][0] * c[k][1])
        .sum();
    [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        .into_iter()
        .all(|(i, j)| {
            let (x, y) = ((r.x + i * r.width) * w, (r.y + j * r.height) * h);
            let on_canvas = x > -1e-6 && y > -1e-6 && x < w + 1e-6 && y < h + 1e-6;
            on_canvas
                && (0..4).all(|k| {
                    let (a, b) = (c[k], c[(k + 1) % 4]);
                    let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
                    let d = area.signum() * (ex * (y - a[1]) - ey * (x - a[0])) / ex.hypot(ey);
                    d >= margin - 1e-6
                })
        })
}

/// The largest half height of a frame of `aspect` about `(cx, cy)`, found by bisection on [`inside`]; for a
/// centre that is not inside, the (negative) distance it is out by, so that the whole function is concave.
fn half_height_at(outline: &Outline, aspect: f64, cx: f64, cy: f64) -> f64 {
    let (w, h) = outline.size;
    let frame = |k: f64| NormRect {
        x: (cx - aspect * k) / w,
        y: (cy - k) / h,
        width: 2.0 * aspect * k / w,
        height: 2.0 * k / h,
    };
    if !inside(outline, frame(0.0), FIT_MARGIN_PX) {
        let c = outline.corners;
        let area: f64 = (0..4)
            .map(|k| c[k][0] * c[(k + 1) % 4][1] - c[(k + 1) % 4][0] * c[k][1])
            .sum();
        return (0..4)
            .map(|k| {
                let (a, b) = (c[k], c[(k + 1) % 4]);
                let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
                area.signum() * (ex * (cy - a[1]) - ey * (cx - a[0])) / ex.hypot(ey) - FIT_MARGIN_PX
            })
            .chain([cx, cy, w - cx, h - cy])
            .fold(0.0, f64::min);
    }
    let (mut lo, mut hi) = (0.0, w.max(h));
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if inside(outline, frame(mid), FIT_MARGIN_PX) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// The largest value of a concave function of one variable on `lo..hi`, by ternary search.
fn peak(mut lo: f64, mut hi: f64, f: &dyn Fn(f64) -> f64) -> f64 {
    for _ in 0..50 {
        let third = (hi - lo) / 3.0;
        if f(lo + third) < f(hi - third) {
            lo += third;
        } else {
            hi -= third;
        }
    }
    f(0.5 * (lo + hi))
}

#[test]
fn the_largest_frame_is_the_largest_a_search_finds() {
    let mut rng = Lcg(48);
    let (mut worst_short, mut worst_over) = (0.0f64, 0.0f64);
    for _ in 0..40 {
        let g = any_geometry(&mut rng);
        let outline = g.outline(600, 400);
        let aspect = rng.pick(&[1.5, 0.6, 1.0, 16.0 / 9.0, 4.0]);
        let got = largest_in_outline(aspect, &outline, FIT_MARGIN_PX);
        assert!(
            inside(&outline, got, FIT_MARGIN_PX),
            "{got:?} in {outline:?}"
        );
        let (w, h) = outline.size;
        assert!((got.width * w / (got.height * h) - aspect).abs() < 1e-9);
        // The height is concave in the centre, and so is its largest value along `y` in `x`.
        let best = peak(0.0, w, &|x| {
            peak(0.0, h, &|y| half_height_at(&outline, aspect, x, y))
        });
        let half = 0.5 * got.height * h;
        worst_short = worst_short.max(best - half);
        worst_over = worst_over.max(half - best);
    }
    eprintln!(
        "largest against a search (canvas 600 px): the search finds at most {worst_short:.2e} px more, and at most {worst_over:.2e} px less"
    );
    assert!(worst_short < 1e-5 && worst_over < 1e-3);
}

#[test]
fn the_fit_shrinks_no_more_than_it_must_and_is_todays_for_a_turned_rectangle() {
    let mut rng = Lcg(49);
    let (w, h) = (6000.0, 4000.0);
    let mut worst = 0.0f64;
    for _ in 0..400 {
        let mut g = Geometry::camera_only(1);
        g.angle_deg = rng.between(-45.0, 45.0);
        let outline = g.outline(6000, 4000);
        let (width, height) = (rng.between(0.2, 1.0), rng.between(0.2, 1.0));
        let rect = NormRect {
            x: rng.next() * (1.0 - width),
            y: rng.next() * (1.0 - height),
            width,
            height,
        };
        let a = fit_inside(rect, g.angle_deg, w, h, FIT_MARGIN_PX);
        let b = fit_in_outline(rect, &outline, FIT_MARGIN_PX);
        for (x, y) in [
            (a.x, b.x),
            (a.y, b.y),
            (a.width, b.width),
            (a.height, b.height),
        ] {
            worst = worst.max((x - y).abs());
        }
    }
    eprintln!(
        "fit_in_outline against fit_inside for a turned rectangle: {worst:.2e} of the canvas"
    );
    assert!(worst < 1e-9);

    for _ in 0..400 {
        let g = any_geometry(&mut rng);
        let outline = g.outline(6000, 4000);
        let size = rng.between(0.05, 0.6);
        let rect = NormRect {
            x: rng.next() * (1.0 - size),
            y: rng.next() * (1.0 - size),
            width: size,
            height: size,
        };
        let fitted = fit_in_outline(rect, &outline, FIT_MARGIN_PX);
        assert!(inside(&outline, fitted, FIT_MARGIN_PX), "{fitted:?}");
        // A frame that is inside is left alone.
        assert_eq!(fit_in_outline(fitted, &outline, FIT_MARGIN_PX), fitted);
        let (cx, cy) = (rect.x + 0.5 * rect.width, rect.y + 0.5 * rect.height);
        let same_centre = (fitted.x + 0.5 * fitted.width - cx).abs() < 1e-9
            && (fitted.y + 0.5 * fitted.height - cy).abs() < 1e-9;
        if same_centre && fitted.width < rect.width - 1e-9 {
            let bigger = NormRect {
                x: cx - fitted.width * 0.5005,
                y: cy - fitted.height * 0.5005,
                width: fitted.width * 1.001,
                height: fitted.height * 1.001,
            };
            assert!(!inside(&outline, bigger, FIT_MARGIN_PX), "{bigger:?}");
        }
    }
}

#[test]
fn nothing_panics_on_numbers_that_make_no_sense() {
    let odd = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        1e-300,
        1e300,
        -1e300,
        35.0,
    ];
    let mut rng = Lcg(50);
    for _ in 0..3000 {
        let mut n = || rng.pick(&odd);
        let c = Correction::new(n(), n(), n(), n(), n());
        let canvas = (n(), n());
        let _ = c.plan(canvas);
        let mut g = Geometry::camera_only(6).with_correction(Some(c));
        g.angle_deg = n();
        g.crop = NormRect {
            x: n(),
            y: n(),
            width: n().min(1.0),
            height: n().min(1.0),
        };
        let rect = g.crop;
        let outline = Outline {
            corners: [[n(), n()], [n(), n()], [n(), n()], [n(), n()]],
            size: (n(), n()),
        };
        let _ = fit_in_outline(rect, &outline, n());
        let _ = largest_in_outline(n(), &outline, n());
        let _ = focal_in_diagonals(n(), (0, 0), (0, 0));
        let line = GuideLine {
            kind: LineKind::Level,
            from: [n(), n()],
            to: [n(), n()],
        };
        let _ = g.solve_lines((60, 40), &[line, line], n(), n());
        let _ = g.solve_lines((0, 0), &[line], n(), n());
    }
    // Empty and one-pixel buffers.
    let g = Geometry::camera_only(1)
        .with_correction(Some(Correction::new(20.0, 10.0, 100.0, 5.0, 0.8)));
    for buf in [(0usize, 0usize), (1, 1), (1, 400), (400, 1)] {
        let out = g.output_size(buf.0, buf.1);
        let grid = g.grid(buf, (out.0.min(8), out.1.min(8))).sampler_grid();
        let _ = grid.kernel();
        let _ = grid.source(0, 0);
        let _ = grid.source_bounds(0, 0, 4, 4, 1);
        let _ = g.final_to_oriented(buf, 0.5, 0.5);
        let _ = g.oriented_to_final(buf, [0.5, 0.5]);
        let _ = g.crop_window(buf.0, buf.1);
    }
}

// ---------------------------------------------------------------------------------------------
// The fixture for the TypeScript port (PC-07)
// ---------------------------------------------------------------------------------------------

const FIXTURE: &str = "tests/fixtures/perspective_frames.json";

fn rect_of(v: &serde_json::Value) -> NormRect {
    let f = |k: &str| v[k].as_f64().expect("a number");
    NormRect {
        x: f("x"),
        y: f("y"),
        width: f("width"),
        height: f("height"),
    }
}

fn rect_json(r: NormRect) -> serde_json::Value {
    serde_json::json!({ "x": r.x, "y": r.y, "width": r.width, "height": r.height })
}

/// Inputs of the two frame functions and their answers. Written again with
/// `YM_WRITE_FIXTURES=1 cargo test -p ym-core --test perspective fixture`.
fn make_fixture() -> serde_json::Value {
    let mut rng = Lcg(51);
    let mut cases = Vec::new();
    for k in 0..80 {
        let mut g = any_geometry(&mut rng);
        if k % 8 == 0 {
            // Without a correction, and without an angle either now and then.
            g.correction = None;
            if k % 16 == 0 {
                g.angle_deg = 0.0;
            }
        }
        let (w, h) = rng.pick(&[(6000usize, 4000usize), (4000, 6000), (3000, 3000)]);
        let outline = g.outline(w, h);
        let width = rng.between(0.05, 1.0);
        let height = rng.between(0.05, 1.0);
        let rect = NormRect {
            x: rng.next() * (1.0 - width),
            y: rng.next() * (1.0 - height),
            width,
            height,
        };
        let aspect = rng.pick(&[1.5, 1.0 / 1.5, 1.0, 0.8, 16.0 / 9.0]);
        let margin = rng.pick(&[0.0, FIT_MARGIN_PX]);
        cases.push(serde_json::json!({
            "corners": outline.corners,
            "width": outline.size.0,
            "height": outline.size.1,
            "margin": margin,
            "rect": rect_json(rect),
            "fit": rect_json(fit_in_outline(rect, &outline, margin)),
            "aspect": aspect,
            "largest": rect_json(largest_in_outline(aspect, &outline, margin)),
        }));
    }
    serde_json::json!({ "cases": cases })
}

#[test]
fn the_fixture_of_the_frame_functions_is_their_answers() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE);
    if std::env::var_os("YM_WRITE_FIXTURES").is_some() {
        let text = serde_json::to_string_pretty(&make_fixture()).expect("json");
        std::fs::write(&path, text + "\n").expect("written");
    }
    let text = std::fs::read_to_string(&path).expect("the fixture");
    let fixture: serde_json::Value = serde_json::from_str(&text).expect("json");
    let cases = fixture["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 80);
    for case in cases {
        let n = |v: &serde_json::Value| v.as_f64().expect("a number");
        let outline = Outline {
            corners: std::array::from_fn(|k| std::array::from_fn(|i| n(&case["corners"][k][i]))),
            size: (n(&case["width"]), n(&case["height"])),
        };
        let margin = n(&case["margin"]);
        let answers = [
            (
                fit_in_outline(rect_of(&case["rect"]), &outline, margin),
                rect_of(&case["fit"]),
            ),
            (
                largest_in_outline(n(&case["aspect"]), &outline, margin),
                rect_of(&case["largest"]),
            ),
        ];
        for (got, want) in answers {
            for (a, b) in [
                (got.x, want.x),
                (got.y, want.y),
                (got.width, want.width),
                (got.height, want.height),
            ] {
                assert!((a - b).abs() < 1e-9, "{got:?} is not {want:?}: {case}");
            }
        }
    }
}

const PLAN_FIXTURE: &str = "tests/fixtures/perspective_plan.json";

/// One case of the plan's fixture: `[width, height]` of the canvas, then Vertical, Horizontal, Amount,
/// Aspect, the focal length as 35 mm equivalent millimetres, and Straighten.
type PlanCase = ([f64; 2], [f64; 4], f64, f64);

/// The cases: every slider alone, mixes, both limit rules, three canvas shapes, Aspect alone, none.
fn plan_cases() -> Vec<PlanCase> {
    let (land, port, square) = ([6000.0, 4000.0], [4000.0, 6000.0], [3000.0, 3000.0]);
    let mut cases: Vec<PlanCase> = vec![
        // No correction: at rest, and Amount 0.
        (land, [0.0, 0.0, 100.0, 0.0], 35.0, 0.0),
        (port, [0.0, 0.0, 100.0, 0.0], 24.0, 7.5),
        (land, [20.0, -10.0, 0.0, 0.0], 35.0, -3.0),
    ];
    for canvas in [land, port] {
        // Each slider alone, both ways.
        for v in [10.0, -10.0, 30.0] {
            cases.push((canvas, [v, 0.0, 100.0, 0.0], 24.0, 0.0));
            cases.push((canvas, [0.0, v, 100.0, 0.0], 50.0, 0.0));
        }
        for amount in [40.0, 120.0] {
            cases.push((canvas, [14.0, -6.0, amount, 0.0], 35.0, -1.4));
        }
        for aspect in [50.0, -50.0, 12.0] {
            cases.push((canvas, [0.0, 0.0, 100.0, aspect], 35.0, 0.0));
        }
        cases.push((canvas, [0.0, 0.0, 100.0, -20.0], 35.0, 30.0));
        // Limits: a wide lens (a corner comes too close), a long one (the crop canvas gets too large),
        // with and without Aspect.
        cases.push((canvas, [30.0, 30.0, 120.0, 0.0], 14.0, 0.0));
        cases.push((canvas, [-30.0, 0.0, 120.0, 0.0], 12.0, 2.0));
        cases.push((canvas, [30.0, -30.0, 120.0, 0.0], 85.0, -5.0));
        cases.push((canvas, [30.0, 30.0, 120.0, 50.0], 35.0, 0.0));
        cases.push((canvas, [25.0, 20.0, 120.0, -50.0], 20.0, 45.0));
    }
    cases.push((square, [14.5, 0.0, 100.0, 0.0], 18.0, -0.3));
    cases.push((square, [30.0, 30.0, 120.0, 0.0], 24.0, 10.0));
    let mut rng = Lcg(55);
    while cases.len() < 64 {
        let canvas = rng.pick(&[land, port, square]);
        cases.push((
            canvas,
            [
                rng.between(-30.0, 30.0),
                rng.between(-30.0, 30.0),
                rng.between(0.0, 120.0),
                rng.between(-50.0, 50.0),
            ],
            rng.pick(&FOCALS),
            rng.between(-45.0, 45.0),
        ));
    }
    cases
}

/// Inputs of [`Correction::plan`] and of the outline, and the answers. Written again with
/// `YM_WRITE_FIXTURES=1 cargo test -p ym-core --test perspective fixture`.
fn make_plan_fixture() -> serde_json::Value {
    let cases: Vec<_> = plan_cases()
        .into_iter()
        .map(|([w, h], [v, u, amount, aspect], f35, angle_deg)| {
            let c = Correction::new(v, u, amount, aspect, focal(f35));
            let p = c.plan((w, h)).expect("a canvas");
            serde_json::json!({
                "width": w,
                "height": h,
                "vertical_deg": v,
                "horizontal_deg": u,
                "amount": amount,
                "aspect": aspect,
                "focal_diagonals": c.focal_diagonals,
                "angle_deg": angle_deg,
                "factor": p.factor,
                "size": [p.size.0, p.size.1],
                "centre": [p.centre.0, p.centre.1],
                "stretch": [p.stretch.0, p.stretch.1],
                "corners": p.corners,
                "applied_vertical_deg": p.vertical_deg,
                "applied_horizontal_deg": p.horizontal_deg,
                "limited": p.limited,
                "outline": p.outline(angle_deg).corners,
            })
        })
        .collect();
    serde_json::json!({ "cases": cases })
}

/// Every number of `got` is `want`'s.
fn same_json(got: &serde_json::Value, want: &serde_json::Value) {
    use serde_json::Value::{Array, Number, Object};
    match (got, want) {
        (Number(a), Number(b)) => {
            let (a, b) = (a.as_f64().expect("f64"), b.as_f64().expect("f64"));
            assert!((a - b).abs() < 1e-9 * a.abs().max(1.0), "{a} is not {b}");
        }
        (Array(a), Array(b)) => {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b).for_each(|(a, b)| same_json(a, b));
        }
        (Object(a), Object(b)) => {
            assert_eq!(a.len(), b.len());
            a.iter().for_each(|(k, a)| same_json(a, &b[k]));
        }
        _ => assert_eq!(got, want),
    }
}

#[test]
fn the_fixture_of_the_plan_is_its_answers() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(PLAN_FIXTURE);
    if std::env::var_os("YM_WRITE_FIXTURES").is_some() {
        let text = serde_json::to_string_pretty(&make_plan_fixture()).expect("json");
        std::fs::write(&path, text + "\n").expect("written");
    }
    let text = std::fs::read_to_string(&path).expect("the fixture");
    let fixture: serde_json::Value = serde_json::from_str(&text).expect("json");
    same_json(&make_plan_fixture(), &fixture);
    // Both limit rules are among the cases: a corner at the least third coordinate, and a crop canvas at
    // its largest.
    let (mut corner, mut factor) = (0, 0);
    for ([w, h], [v, u, amount, aspect], f35, _) in plan_cases() {
        let p = Correction::new(v, u, amount, aspect, focal(f35))
            .plan((w, h))
            .expect("a canvas");
        if p.limited {
            let at =
                |x, y| p.forward.homogeneous(x, y)[2] / p.forward.homogeneous(0.5 * w, 0.5 * h)[2];
            let least = at(0.0, 0.0).min(at(w, 0.0)).min(at(0.0, h)).min(at(w, h));
            corner += usize::from(least < MIN_CORNER_W + 1e-6);
            factor += usize::from(p.factor > MAX_FACTOR - 1e-6);
        }
    }
    eprintln!("the plan's fixture: {corner} cases at the corner rule, {factor} at the factor rule");
    assert!(corner >= 3 && factor >= 3, "{corner} {factor}");
}
