//! Which pixels round a hole are **structure** and not tone (`docs/37` section 4.2, OR-F15).
//!
//! A rim sample compares the photo with its source in a band 2.5 px wide. Where something else than the patch's own surface lies
//! there (a dark trim right outside the hole, a wire across the rim, the blurred shoulder of an edge in a Fill's content), the
//! difference it reads is no difference of tone, and the membrane would carry it into the hole. Two rules say so, for every
//! pixel of the ring the grain reads, each judged with the stretch of rim nearest to it:
//!
//! 1. **Level.** The source at the pixel is more than [`LEVEL_APART`] (one stop) from the source at the patch's own edge, straight
//!    in from the pixel: another surface lies between, and what is measured on it says nothing about the patch.
//! 2. **Fit.** `d = photo - source` over the stretch's **wide** band (the grain's reach, without the pixels of rule 1) has a
//!    robust plane: it starts at the median and is fitted again, [`REFITS`] times, to the pixels near it, so that a correction
//!    that changes across the band is followed. A pixel farther from the plane than [`SPREAD`] times `max(1.4826 MAD of the
//!    distances, the photo's noise)`, in any channel, is structure.
//!
//! Smooth shading, a uniform difference of tone and even texture spread the wide band as much as they spread the narrow one,
//! and lose nothing.

use super::{Base, Picture, PieceAnalysis, Window, tone};

/// How many spreads from the median a pixel may lie.
pub const SPREAD: f64 = 3.0;
/// The standard deviation of a normal spread for one median absolute deviation.
const MAD_SIGMA: f64 = 1.4826;
/// How often the plane is fitted again to the pixels that fit it.
const REFITS: usize = 3;
/// How far, in LogC4 codes, the source at a rim pixel may lie from the source at the patch's edge: one stop, half of
/// [`super::C_MAX_CODES`].
pub const LEVEL_APART: f64 = 0.0648;

/// The median (the lower of the two middle values) of `values`, which are reordered. 0 for none.
fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mid = (values.len() - 1) / 2;
    *values.select_nth_unstable_by(mid, f64::total_cmp).1
}

/// The box of the picture [`find`] reads: the ring of `band_radius_px` round the piece and where its samples copy it from.
#[must_use]
pub fn read_box(piece: &PieceAnalysis, band_radius_px: f64) -> Window {
    let g = band_radius_px.max(0.0).ceil() as i64 + 1;
    let w = piece.mask.window;
    let ring = [w.x - g, w.y - g, w.x1() + g, w.y1() + g];
    let mut b = ring;
    if let Base::Heal { offsets } = &piece.base {
        for sample in &piece.rim {
            let o = offsets.get(sample.pos[0], sample.pos[1]);
            let (dx, dy) = (i64::from(o[0]), i64::from(o[1]));
            b = [
                b[0].min(ring[0] + dx),
                b[1].min(ring[1] + dy),
                b[2].max(ring[2] + dx),
                b[3].max(ring[3] + dy),
            ];
        }
    }
    Window::new(b[0], b[1], (b[2] - b[0]) as usize, (b[3] - b[1]) as usize)
}

/// A pixel of a stretch's wide band.
struct Read {
    /// The pixel.
    pos: [i64; 2],
    /// The photo minus the source.
    d: [f64; 3],
    /// The photo.
    photo: [f64; 3],
    /// Whether this stretch judges the pixel: its sample is the nearest one.
    own: bool,
}

/// The least squares plane `v = a + b x + c y` through `points`; none when they do not span one.
fn plane(points: impl Iterator<Item = ([f64; 2], f64)>) -> Option<[f64; 3]> {
    let (mut n, mut sx, mut sy, mut sv) = (0.0, 0.0, 0.0, 0.0);
    let (mut xx, mut xy, mut yy, mut xv, mut yv) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for ([x, y], v) in points {
        n += 1.0;
        sx += x;
        sy += y;
        sv += v;
        xx += x * x;
        xy += x * y;
        yy += y * y;
        xv += x * v;
        yv += y * v;
    }
    if n < 3.0 {
        return None;
    }
    let (xx, xy, yy) = (xx - sx * sx / n, xy - sx * sy / n, yy - sy * sy / n);
    let (xv, yv) = (xv - sx * sv / n, yv - sy * sv / n);
    let det = xx * yy - xy * xy;
    if det <= 1e-9 * n * n {
        return None;
    }
    let (b, c) = ((xv * yy - yv * xy) / det, (yv * xx - xv * xy) / det);
    Some([(sv - b * sx - c * sy) / n, b, c])
}

/// A pixel of the ring: how far (squared) the nearest outline pixel is, which sample's stretch holds that, and that pixel.
#[derive(Clone, Copy)]
struct Nearest {
    d2: i64,
    sample: usize,
    outline: [i64; 2],
}

/// The structure pixels round `piece`, in reading order, read from the analysis picture `v` (which covers [`read_box`]).
///
/// `frame`, `band_radius_px` and `excluded` are those of [`PieceAnalysis::build`]; `noise(level, place)` is the standard deviation
/// of the photo's noise per channel at that code and place. A thin piece's diffusion makes its base only at apply time, so nothing
/// is said about it.
#[must_use]
pub fn find(
    piece: &PieceAnalysis,
    v: &Picture,
    frame: Window,
    band_radius_px: f64,
    excluded: &dyn Fn(i64, i64) -> bool,
    noise: &dyn Fn([f64; 3], [i64; 2]) -> [f64; 3],
) -> Vec<[i32; 2]> {
    if matches!(piece.base, Base::Diffuse { .. }) {
        return Vec::new();
    }
    let Ok(area) = tone::tone_area(&piece.mask) else {
        return Vec::new();
    };
    let outline = tone::trace_outline(&area);
    let samples = piece.rim.len();
    if outline.is_empty() || samples == 0 {
        return Vec::new();
    }
    let reach = band_radius_px.max(0.0);
    let ri = reach.ceil() as i64;
    let a = area.window;
    let ring = Window::new(
        a.x - ri,
        a.y - ri,
        a.w + 2 * ri as usize,
        a.h + 2 * ri as usize,
    );
    let disc: Vec<(i64, i64, i64)> = (-ri..=ri)
        .flat_map(|dy| (-ri..=ri).map(move |dx| (dx, dy, dx * dx + dy * dy)))
        .filter(|&(_, _, d2)| (d2 as f64) <= reach * reach)
        .collect();
    let mut nearest: Vec<Option<Nearest>> = vec![None; ring.w * ring.h];
    let mut stretches = vec![Vec::new(); samples];
    for (j, &q) in outline.iter().enumerate() {
        let sample = tone::stretch_of(j, samples, outline.len());
        stretches[sample].push(q);
        for &(dx, dy, d2) in &disc {
            let (x, y) = (q[0] + dx, q[1] + dy);
            if let Some(at) = ring.index(x, y)
                && nearest[at].is_none_or(|n| d2 < n.d2)
                && frame.contains(x, y)
                && !area.in_filled(x, y)
                && !excluded(x, y)
            {
                nearest[at] = Some(Nearest {
                    d2,
                    sample,
                    outline: q,
                });
            }
        }
    }
    // From the outline to just inside `H`, along the line from a ring pixel.
    let depth = 1.0
        + piece
            .mask
            .distances()
            .iter()
            .zip(area.cells())
            .filter(|(_, c)| **c != 0)
            .fold(0.0f64, |m, (&d, _)| m.max(f64::from(d)));

    let mut found = Vec::new();
    let mut seen = vec![usize::MAX; nearest.len()];
    // The stretch's wide band: `d`, the photo, and whether the pixel is this stretch's own to judge.
    let mut wide: Vec<Read> = Vec::new();
    let mut column: Vec<f64> = Vec::new();
    for (i, (sample, stretch)) in piece.rim.iter().zip(&stretches).enumerate() {
        let offset = piece
            .offsets()
            .map_or([0, 0], |f| f.get(sample.pos[0], sample.pos[1]));
        let source = |x: i64, y: i64| match &piece.base {
            Base::Heal { .. } | Base::Diffuse { .. } => {
                let (sx, sy) = (x + i64::from(offset[0]), y + i64::from(offset[1]));
                v.get(sx, sy)
            }
            Base::Fill { content, .. } => Some(content.sample(x as f64, y as f64)),
        };
        // A rim pixel's own source has to lie in the photo and in no hole.
        let copies = |x: i64, y: i64| {
            !matches!(piece.base, Base::Heal { .. }) || {
                let (sx, sy) = (x + i64::from(offset[0]), y + i64::from(offset[1]));
                frame.contains(sx, sy) && !piece.mask.in_filled(sx, sy) && !excluded(sx, sy)
            }
        };
        wide.clear();
        for q in stretch {
            for &(dx, dy, _) in &disc {
                let (x, y) = (q[0] + dx, q[1] + dy);
                let Some(at) = ring.index(x, y) else { continue };
                let Some(near) = nearest[at] else { continue };
                if seen[at] == i {
                    continue;
                }
                seen[at] = i;
                if !copies(x, y) {
                    continue;
                }
                let (Some(p), Some(s)) = (v.get(x, y), source(x, y)) else {
                    continue;
                };
                let own = near.sample == i;
                let (nx, ny) = ((near.outline[0] - x) as f64, (near.outline[1] - y) as f64);
                let step = depth / nx.hypot(ny).max(1.0);
                let patch = source(
                    (near.outline[0] as f64 + nx * step).round() as i64,
                    (near.outline[1] as f64 + ny * step).round() as i64,
                );
                if patch.is_some_and(|b| (0..3).any(|c| (s[c] - b[c]).abs() > LEVEL_APART)) {
                    if own {
                        found.push([x as i32, y as i32]);
                    }
                    continue;
                }
                let d = [p[0] - s[0], p[1] - s[1], p[2] - s[2]];
                if d.iter().all(|e| e.is_finite()) {
                    wide.push(Read {
                        pos: [x, y],
                        d,
                        photo: p,
                        own,
                    });
                }
            }
        }
        if wide.is_empty() {
            continue;
        }
        let mut level = [0.0; 3];
        let mut centre = [0.0; 3];
        let mut mad = [0.0; 3];
        for c in 0..3 {
            column.clear();
            column.extend(wide.iter().map(|w| w.photo[c]));
            level[c] = median(&mut column);
            column.clear();
            column.extend(wide.iter().map(|w| w.d[c]));
            centre[c] = median(&mut column);
            for d in &mut column {
                *d = (*d - centre[c]).abs();
            }
            mad[c] = median(&mut column);
        }
        let floor = noise(level, sample.pos);
        let at = |p: [i64; 2]| {
            [
                (p[0] - sample.pos[0]) as f64 / reach.max(1.0),
                (p[1] - sample.pos[1]) as f64 / reach.max(1.0),
            ]
        };
        let mut planes = [
            [centre[0], 0.0, 0.0],
            [centre[1], 0.0, 0.0],
            [centre[2], 0.0, 0.0],
        ];
        let mut limit: [f64; 3] =
            std::array::from_fn(|c| SPREAD * (MAD_SIGMA * mad[c]).max(floor[c]));
        for c in 0..3 {
            for _ in 0..REFITS {
                let p = planes[c];
                let inliers = wide.iter().filter_map(|w| {
                    let q = at(w.pos);
                    ((w.d[c] - p[0] - p[1] * q[0] - p[2] * q[1]).abs() <= limit[c])
                        .then_some((q, w.d[c]))
                });
                if let Some(fit) = plane(inliers) {
                    planes[c] = fit;
                }
                let p = planes[c];
                column.clear();
                column.extend(wide.iter().map(|w| {
                    let q = at(w.pos);
                    (w.d[c] - p[0] - p[1] * q[0] - p[2] * q[1]).abs()
                }));
                limit[c] = SPREAD * (MAD_SIGMA * median(&mut column)).max(floor[c]);
            }
        }
        found.extend(
            wide.iter()
                .filter(|w| {
                    let q = at(w.pos);
                    w.own
                        && (0..3).any(|c| {
                            let p = planes[c];
                            (w.d[c] - p[0] - p[1] * q[0] - p[2] * q[1]).abs() > limit[c]
                        })
                })
                .map(|w| [w.pos[0] as i32, w.pos[1] as i32]),
        );
    }
    found.sort_unstable_by_key(|q| (q[1], q[0]));
    found
}
