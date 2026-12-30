//! Which pixels round a hole are **structure** and not tone (`docs/37` section 4.2, OR-F15 and OR-F17).
//!
//! A rim sample compares the photo with its source in a band 2.5 px wide. Where something else than the patch's own surface lies
//! there (a dark trim right outside the hole, a wire across the rim, a strip of the object that the mark misses), the difference
//! it reads is no difference of tone, and the membrane would carry it into the hole. Every pixel of the ring the grain reads is
//! judged, each with the stretch of rim nearest to it, on `d = photo - source` in LogC4 codes (any channel counts):
//!
//! 1. **Level.** The source at the pixel is more than a stop ([`LEVEL_APART`]) from the source at the patch's own edge, straight
//!    in from the pixel: another surface lies between, and what is measured on it says nothing about the patch.
//! 2. **Then, for a Heal, the median.** `d` is more than a stop from the median of `d` over the stretch's **wide** band (the
//!    grain's reach, without the pixels of rule 1). Shading and a difference of tone that stay within a stop of it lose nothing.
//! 3. **Then, for a Fill, no difference.** `d` is more than half a stop ([`FILL_APART`]) from **0**. A Fill's content is made
//!    from this very picture, at the same exposure, so it meets its rim with nearly no difference. The reference does not come
//!    from the stretch, so it also holds where a missed thing fills a whole stretch, which rule 2 cannot tell from tone.
//!
//! **The fallback of rule 3.** Where fewer than a quarter of the samples that have a band agree with 0 on it, the piece as a
//! whole is off its rim and rule 3 would leave it little to take a tone from: then the Fill is judged by the median, as a Heal
//! is. A sample with no band (the photo's edge, another hole) says nothing either way.
//!
//! All of it is decided at analysis, at Input exposure 0 EV, so a later exposure does not move it.

use super::{Base, Picture, PieceAnalysis, Window, tone};

/// How far, in LogC4 codes, two values lie apart before they belong to different surfaces: one stop, half of
/// [`super::C_MAX_CODES`].
pub const LEVEL_APART: f64 = 0.0648;

/// How far, in LogC4 codes, a Fill's `d` lies from 0 before the pixel is another surface: half a stop.
pub const FILL_APART: f64 = LEVEL_APART / 2.0;

/// The fallback of a Fill's rule needs this share of the samples with a band, one in so many, to agree with "no difference".
const AGREEING_ONE_IN: usize = 4;

/// Whether `d` lies more than `apart` from `reference` in any channel.
fn is_apart(d: &[f64; 3], reference: &[f64; 3], apart: f64) -> bool {
    (0..3).any(|c| (d[c] - reference[c]).abs() > apart)
}

/// Whether the mean of `photo - source` over a sample's own band, where both are there, is within [`FILL_APART`] of 0, or
/// `None` for a sample with no such pixel.
fn band_agrees(
    band: &[[i32; 2]],
    v: &Picture,
    source: &dyn Fn(i64, i64) -> Option<[f64; 3]>,
) -> Option<bool> {
    let (mut sum, mut count) = ([0.0; 3], 0u32);
    for p in band {
        let (x, y) = (i64::from(p[0]), i64::from(p[1]));
        if let (Some(a), Some(b)) = (v.get(x, y), source(x, y))
            && (0..3).all(|c| (a[c] - b[c]).is_finite())
        {
            for c in 0..3 {
                sum[c] += a[c] - b[c];
            }
            count += 1;
        }
    }
    (count > 0).then(|| !is_apart(&sum.map(|s| s / f64::from(count)), &[0.0; 3], FILL_APART))
}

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
    /// Whether this stretch judges the pixel: its sample is the nearest one.
    own: bool,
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
/// `frame`, `band_radius_px` and `excluded` are those of [`PieceAnalysis::build`]. A thin piece's diffusion makes its base only
/// at apply time, so nothing is said about it.
#[must_use]
pub fn find(
    piece: &PieceAnalysis,
    v: &Picture,
    frame: Window,
    band_radius_px: f64,
    excluded: &dyn Fn(i64, i64) -> bool,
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

    // The pixels of rule 1, then what the median says, and for a Fill what "no difference" says (the fallback picks).
    let mut found = Vec::new();
    let (mut by_median, mut by_zero) = (Vec::new(), Vec::new());
    let (mut banded, mut agreeing) = (0usize, 0usize);
    let fill = matches!(piece.base, Base::Fill { .. });
    let mut seen = vec![usize::MAX; nearest.len()];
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
        if fill && let Some(agrees) = band_agrees(&sample.band, v, &source) {
            banded += 1;
            agreeing += usize::from(agrees);
        }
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
                        own,
                    });
                }
            }
        }
        if wide.is_empty() {
            continue;
        }
        let centre: [f64; 3] = std::array::from_fn(|c| {
            column.clear();
            column.extend(wide.iter().map(|w| w.d[c]));
            median(&mut column)
        });
        for w in wide.iter().filter(|w| w.own) {
            let pos = [w.pos[0] as i32, w.pos[1] as i32];
            if is_apart(&w.d, &centre, LEVEL_APART) {
                by_median.push(pos);
            }
            if fill && is_apart(&w.d, &[0.0; 3], FILL_APART) {
                by_zero.push(pos);
            }
        }
    }
    found.extend(if fill && agreeing * AGREEING_ONE_IN >= banded {
        by_zero
    } else {
        by_median
    });
    found.sort_unstable_by_key(|q| (q[1], q[0]));
    found
}
