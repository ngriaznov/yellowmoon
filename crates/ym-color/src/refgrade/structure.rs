//! The structure term P6 and the per-object clipping of the Reference Grade fit (`docs/34` sections 5.10.2 and 5.10.3).
//!
//! The walls of section 5.4 read the mean or the median of a group. This module reads how brightness and colour vary **inside** one
//! object of the photo's object map (`PixelScene::object`): the object's brightness slope `s`, its colour move `z` (a complex
//! similarity, regularised toward 1) and the **hue turn `H`** (how far the candidate's Oklab
//! colours lie across the hue direction of the object's own uniform move, a pixel counting by its absolute colour strength), each from two sets of pairs (the pixels against the object's mean, and
//! the neighbouring pixels of the sample's grid); `s` and `z` are compared with the same numbers over the whole frame. The
//! unevenness `U` of the first build is still computed and reported, but it is not in the cost (`docs/34` section 5.10.2).
//!
//! Everything the photo fixes is made once ([`Structure::new`]); a candidate costs one pass over the sample's pixels and pairs, in pixel
//! order, in `f64`, with no sum split across threads (`docs/34` section 5.7).

use super::measure::{PixelScene, Px};

/// The weight of a pixel in the colour sums: `min(1, C* / 8)` of the photo's own chroma (`docs/34` decision 90). Smooth; no colour
/// is cut off by it.
const CHROMA_WEIGHT_FROM: f64 = 8.0;
/// An object's structure numbers exist from this many sample pixels, and a pair set from this many pairs; the term's ramp is 0 here, so
/// the term counts above it.
pub const STRUCTURE_MIN_N: usize = 24;
/// The structure term's ramp reaches 1 at this many sample pixels.
pub const STRUCTURE_FULL_N: usize = 96;
/// The per-object clipping looks at an object from more than this many sample pixels (the ramp is 0 here) ...
pub const CLIP_MIN_N: usize = 8;
/// ... and counts fully from this many.
pub const CLIP_FULL_N: usize = 32;
/// The brightness slope is read only when the pairs' brightness differences have an rms of at least this, in L\*.
const SLOPE_MIN_RMS: f64 = 1.0;
/// `s` and `|z|` are clamped below at this, so that the logarithm of a ratio is finite.
const RATIO_FLOOR: f64 = 0.05;

/// The bands (dead zones) of the structure term: a statistic inside its band costs nothing. Each `K` equals its `B` (`docs/34`
/// section 5.10.4, rule 2). Set by the rule of section 5.10.4 from the dev photos under harmless moves; the table is there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StructureBands {
    /// `B_s`: the band of `|ln(s_g / s_frame)|`.
    pub s: f64,
    /// `B_z`: the band of `|ln(|z_g| / |z_frame|)|`.
    pub z: f64,
    /// `B_U`: the band of `U_g`, in CIELAB units. **Diagnostic only**: `U` is reported and no longer costs (`docs/34` section 5.10.2).
    pub u: f64,
    /// `B_H`: the band of the hue turn `H_g`, in degrees.
    pub h: f64,
}

/// The bands of the shipped fit: the 98th percentile of each statistic over the 2,106 objects of the 123 dev photos under the 38 harmless
/// moves, white balance and tint moves among them (80,028 values each; 0.4024, 0.4086, 4.888 and 4.785 before rounding). `B_U` is a
/// diagnostic. `docs/34` section 5.10.4 has the table.
pub const STRUCTURE_BANDS: StructureBands = StructureBands {
    s: 0.402,
    z: 0.409,
    u: 4.89,
    h: 4.78,
};
/// The weight of the structure term in the objective: the smallest of 1, 2, 4, 8 and 16 that meets the rule of `docs/34` section
/// 5.10.4, rule 3, **else 16 and the failure reported**: none of 1, 2, 4 and 8 met it (`docs/34` section 5.10.4 has the numbers).
pub const STRUCTURE_WEIGHT: f64 = 16.0;
/// The share of an object's pixels that may be clipped (or crushed) beyond the photo's own and the frame's licence (`docs/34`
/// section 5.10.3).
pub const OBJECT_CLIP_SLACK: f64 = 0.02;
/// The scale of the per-object clip term.
pub const OBJECT_CLIP_SCALE: f64 = 0.04;

/// `ramp(n; a -> b)`: 0 at `a`, 1 at `b`, linear between.
#[must_use]
pub fn ramp(n: usize, a: usize, b: usize) -> f64 {
    ((n as f64 - a as f64) / (b as f64 - a as f64)).clamp(0.0, 1.0)
}

/// One pair of a set, or one pixel against the set's mean: the photo's brightness difference `dl` and colour difference `d` (a\*, b\*),
/// the weight, and the pixels the candidate's differences come from.
#[derive(Debug, Clone, Copy)]
struct Entry {
    dl: f64,
    d: [f64; 2],
    w: f64,
    a: u32,
    b: u32,
}

/// A set of pairs (spread: each pixel against the mean of the set; texture: neighbours of the grid) with the photo's sums.
#[derive(Debug, Clone)]
struct StructSet {
    spread: bool,
    entries: Vec<Entry>,
    /// `sum dl^2` over the set.
    sll: f64,
    /// `sum w |d|^2`.
    cw: f64,
    /// `sum w`: the regulariser's `lambda`.
    lambda: f64,
    /// The hue turn's photo side of a spread set; none for an object with no colour (and for the frame's sets, which have no hue turn).
    spread_hue: Option<SpreadHue>,
    /// The hue turn's pairs of a texture set.
    pair_hue: Option<PairHue>,
}

/// What a set says about a candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SetNumbers {
    /// The brightness slope `s` (clamped), or the frame's own `s` when the photo's differences are too small to read one.
    pub s: f64,
    /// The frame's brightness slope for this kind of set.
    pub s_frame: f64,
    /// `|z|` (clamped): how much the object's colours were scaled.
    pub z_abs: f64,
    /// The frame's `|z|` for this kind of set.
    pub z_frame_abs: f64,
    /// `arg z`, in degrees: the object's own rotation of its colours (not compared with anything).
    pub z_turn_deg: f64,
    /// The unevenness `U`, in CIELAB units: a diagnostic, not in the cost.
    pub u: f64,
    /// The hue turn `H`, in degrees: the rms of the signed distance of the candidate's pixels (or, for the texture set, of the
    /// neighbouring pairs) across the hue direction of what the object's own uniform move predicts (`docs/34` section 5.10.2). 0 for an
    /// object with no colour.
    pub h_deg: f64,
}

impl SetNumbers {
    /// `|ln(s / s_frame)|`.
    #[must_use]
    pub fn s_dev(&self) -> f64 {
        (self.s / self.s_frame).ln().abs()
    }

    /// `|ln(|z| / |z_frame|)|`.
    #[must_use]
    pub fn z_dev(&self) -> f64 {
        (self.z_abs / self.z_frame_abs).ln().abs()
    }

    /// `T_set` of `docs/34` section 5.10.2 for these bands (`s`, `z` and `H`; `U` is not in it).
    #[must_use]
    pub fn cost(&self, b: &StructureBands) -> f64 {
        let dead = |x: f64, band: f64| (x - band).max(0.0) / band;
        let sq = |x: f64| x * x;
        sq(dead(self.s_dev(), b.s)) + sq(dead(self.z_dev(), b.z)) + sq(dead(self.h_deg, b.h))
    }
}

/// The raw numbers of a set before the frame's are known.
#[derive(Debug, Clone, Copy)]
struct Raw {
    s: Option<f64>,
    z: [f64; 2],
    u: f64,
}

/// The weight of a pixel in the hue turn: `min(1, |p| / C_FULL)` of the photo's Oklab chroma (`docs/34` section 5.10.2). A soft
/// weight of the absolute colour strength: a near-grey pixel barely counts, ordinary skin counts fully.
const HUE_C_FULL: f64 = 0.04;
/// The hue turn's regulariser per unit of weight, in Oklab (about one CIELAB unit): `lambda = sum(omega) * sigma^2`.
const HUE_SIGMA: f64 = 0.003;
/// A prediction shorter than this has no direction: its `t` is 0.
const HUE_PRED_MIN: f64 = 1e-12;

/// What the photo fixes for the hue turn of an object's spread set: each pixel's Oklab colour `p` and weight `omega`, and their
/// weighted mean `m`.
#[derive(Debug, Clone)]
struct SpreadHue {
    p: Vec<[f64; 2]>,
    omega: Vec<f64>,
    omega_sum: f64,
    m: [f64; 2],
}

/// The texture set's pairs as positions in the object's spread entries (the `t` of a pixel comes from the spread set's fit).
#[derive(Debug, Clone)]
struct PairHue {
    ia: Vec<u32>,
    ib: Vec<u32>,
}

impl StructSet {
    fn new(spread: bool, entries: Vec<Entry>) -> Option<Self> {
        if entries.is_empty() {
            return None;
        }
        let (mut sll, mut cw, mut lambda) = (0.0, 0.0, 0.0);
        for e in &entries {
            sll += e.dl * e.dl;
            cw += e.w * (e.d[0] * e.d[0] + e.d[1] * e.d[1]);
            lambda += e.w;
        }
        Some(Self {
            spread,
            entries,
            sll,
            cw,
            lambda,
            spread_hue: None,
            pair_hue: None,
        })
    }

    /// The spread set with the photo's side of its hue turn (`docs/34` section 5.10.2): each pixel's Oklab colour and weight. An object
    /// with no colour (every weight 0) has no hue turn.
    fn with_spread_hue(mut self, px: &[Px]) -> Self {
        let p: Vec<[f64; 2]> = self.entries.iter().map(|e| px[e.a as usize].ok).collect();
        let omega: Vec<f64> = p
            .iter()
            .map(|c| (c[0].hypot(c[1]) / HUE_C_FULL).min(1.0))
            .collect();
        let omega_sum: f64 = omega.iter().sum();
        if omega_sum > 0.0 {
            let m = weighted_mean(&p, &omega, omega_sum);
            self.spread_hue = Some(SpreadHue {
                p,
                omega,
                omega_sum,
                m,
            });
        }
        self
    }

    /// The texture set with its pairs as positions in the spread entries (`pos[pixel]` is the position of a pixel there).
    fn with_pair_hue(mut self, pos: &dyn Fn(u32) -> u32) -> Self {
        self.pair_hue = Some(PairHue {
            ia: self.entries.iter().map(|e| pos(e.a)).collect(),
            ib: self.entries.iter().map(|e| pos(e.b)).collect(),
        });
        self
    }

    /// The signed distance `t` (radians; for weak colours the displacement in units of `C_FULL`) of each pixel of a spread set from
    /// the object's own uniform move, for a candidate (`docs/34` section 5.10.2): the move `z` (a complex similarity about the
    /// weighted means, regularised toward 1) predicts the candidate's colour from the photo's; `t` is how far the candidate lies
    /// across the hue direction of its prediction. `None` when the set has no hue turn.
    fn hue_ts(&self, px: &[Px]) -> Option<Vec<f64>> {
        let hue = self.spread_hue.as_ref()?;
        let q: Vec<[f64; 2]> = self.entries.iter().map(|e| px[e.a as usize].ok).collect();
        let mq = weighted_mean(&q, &hue.omega, hue.omega_sum);
        let (mut nr, mut ni, mut den) = (0.0, 0.0, 0.0);
        for ((p, q), &w) in hue.p.iter().zip(&q).zip(&hue.omega) {
            let d = [p[0] - hue.m[0], p[1] - hue.m[1]];
            let dq = [q[0] - mq[0], q[1] - mq[1]];
            nr += w * (d[0] * dq[0] + d[1] * dq[1]);
            ni += w * (d[0] * dq[1] - d[1] * dq[0]);
            den += w * (d[0] * d[0] + d[1] * d[1]);
        }
        let lambda = hue.omega_sum * HUE_SIGMA * HUE_SIGMA;
        let z = [(nr + lambda) / (den + lambda), ni / (den + lambda)];
        Some(
            hue.p
                .iter()
                .zip(&q)
                .map(|(p, q)| {
                    let d = [p[0] - hue.m[0], p[1] - hue.m[1]];
                    let dq = [q[0] - mq[0], q[1] - mq[1]];
                    let zd = [z[0] * d[0] - z[1] * d[1], z[0] * d[1] + z[1] * d[0]];
                    let pred = [zd[0] + mq[0], zd[1] + mq[1]];
                    // `q - pred`, taken as `d' - z d` so that the identity gives exactly 0.
                    let r = [dq[0] - zd[0], dq[1] - zd[1]];
                    let len = pred[0].hypot(pred[1]);
                    if len < HUE_PRED_MIN {
                        0.0
                    } else {
                        (pred[0] * r[1] - pred[1] * r[0]) / len / len.max(HUE_C_FULL)
                    }
                })
                .collect(),
        )
    }

    /// The set's numbers for a candidate: one pass for the slope and the colour move, one for the unevenness (when `want_u`: a
    /// diagnostic) and the hue turn (when `want_h`).
    fn raw(&self, px: &[Px], want_u: bool) -> Raw {
        let n = self.entries.len() as f64;
        // The candidate's differences: against its own means (spread), or between the neighbours (texture).
        let (lbar, cbar) = if self.spread {
            let (mut sl, mut sa, mut sb, mut sw) = (0.0, 0.0, 0.0, 0.0);
            for e in &self.entries {
                let q = &px[e.a as usize];
                sl += q.lab[0];
                sa += e.w * q.lab[1];
                sb += e.w * q.lab[2];
                sw += e.w;
            }
            let c = if sw > 0.0 {
                [sa / sw, sb / sw]
            } else {
                [0.0, 0.0]
            };
            (sl / n, c)
        } else {
            (0.0, [0.0, 0.0])
        };
        let diff = |e: &Entry| -> (f64, [f64; 2]) {
            if self.spread {
                let q = &px[e.a as usize];
                (q.lab[0] - lbar, [q.lab[1] - cbar[0], q.lab[2] - cbar[1]])
            } else {
                let (p, q) = (&px[e.a as usize], &px[e.b as usize]);
                (
                    q.lab[0] - p.lab[0],
                    [q.lab[1] - p.lab[1], q.lab[2] - p.lab[2]],
                )
            }
        };
        let (mut sld, mut zr, mut zi) = (0.0, 0.0, 0.0);
        for e in &self.entries {
            let (dl, d) = diff(e);
            sld += e.dl * dl;
            zr += e.w * (e.d[0] * d[0] + e.d[1] * d[1]);
            zi += e.w * (e.d[0] * d[1] - e.d[1] * d[0]);
        }
        let s = (self.sll >= n * SLOPE_MIN_RMS * SLOPE_MIN_RMS).then(|| sld / self.sll);
        let den = self.cw + self.lambda;
        let z = if den > 0.0 {
            [(zr + self.lambda) / den, zi / den]
        } else {
            [1.0, 0.0]
        };
        let mut u = 0.0;
        if want_u && self.lambda > 0.0 {
            let mut sum = 0.0;
            for e in &self.entries {
                let (_, d) = diff(e);
                let (re, im) = (z[0] * e.d[0] - z[1] * e.d[1], z[0] * e.d[1] + z[1] * e.d[0]);
                sum += e.w * ((d[0] - re) * (d[0] - re) + (d[1] - im) * (d[1] - im));
            }
            u = (sum / self.lambda).sqrt();
        }
        Raw { s, z, u }
    }
}

/// An object of the photo with its sets.
#[derive(Debug, Clone)]
struct ObjectFixed {
    id: u16,
    members: Vec<u32>,
    skin_share: f64,
    /// The weight of the structure term: `ramp(n; 24 -> 96)` and 2 for an object that is at least half skin; 0 for no term.
    v: f64,
    /// `ramp(n; 8 -> 32)` of the per-object clipping.
    clip_ramp: f64,
    /// The share of the object's pixels clipped at the top and crushed in the photo `P` (`[hi, lo25]`).
    p_clip: [f64; 2],
    spread: Option<StructSet>,
    texture: Option<StructSet>,
}

/// What a candidate's picture says about one object.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectStat {
    /// The object's number in the map.
    pub id: u16,
    /// Its sample pixels.
    pub n: usize,
    /// The share of its sample pixels that are skin.
    pub skin_share: f64,
    /// The spread set's numbers (the pixels against the object's mean), if the object has a term.
    pub spread: Option<SetNumbers>,
    /// The texture set's numbers (the grid's neighbours), if the object has 24 pairs.
    pub texture: Option<SetNumbers>,
    /// `v_g * T_g`, the object's part of the term before `STRUCTURE_WEIGHT`.
    pub cost: f64,
}

/// What the photo fixes for the structure term and the per-object clipping: its objects, their pairs and the frame's.
#[derive(Debug, Clone, Default)]
pub struct Structure {
    frame_spread: Option<StructSet>,
    frame_texture: Option<StructSet>,
    objects: Vec<ObjectFixed>,
    /// Whether a skin object's colour move is compared with the photo as it is (`|z| = 1`) and not with the frame's (`docs/34` section
    /// 5.10.2, *Skin hold*): set when the candidates are rendered with the skin hold.
    skin_held: bool,
}

/// The `omega`-weighted mean of `v` (`omega_sum` is the sum of the weights).
fn weighted_mean(v: &[[f64; 2]], omega: &[f64], omega_sum: f64) -> [f64; 2] {
    let (mut a, mut b) = (0.0, 0.0);
    for (c, &w) in v.iter().zip(omega) {
        a += w * c[0];
        b += w * c[1];
    }
    [a / omega_sum, b / omega_sum]
}

fn chroma_weight(q: &Px) -> f64 {
    (q.chroma / CHROMA_WEIGHT_FROM).min(1.0)
}

/// The photo's spread entries over `members` (pixel numbers): each pixel against the brightness mean and the weighted colour mean.
fn spread_entries(px: &[Px], members: &[u32]) -> Vec<Entry> {
    let (mut sl, mut sa, mut sb, mut sw) = (0.0, 0.0, 0.0, 0.0);
    for &i in members {
        let q = &px[i as usize];
        let w = chroma_weight(q);
        sl += q.lab[0];
        sa += w * q.lab[1];
        sb += w * q.lab[2];
        sw += w;
    }
    let n = members.len() as f64;
    let lbar = sl / n;
    let cbar = if sw > 0.0 {
        [sa / sw, sb / sw]
    } else {
        [0.0, 0.0]
    };
    members
        .iter()
        .map(|&i| {
            let q = &px[i as usize];
            Entry {
                dl: q.lab[0] - lbar,
                d: [q.lab[1] - cbar[0], q.lab[2] - cbar[1]],
                w: chroma_weight(q),
                a: i,
                b: i,
            }
        })
        .collect()
}

/// The photo's texture entries: each pixel of `scope` (pixel numbers on a grid `grid_width` wide) with its right and its lower
/// neighbour, when both are in the scope.
fn texture_entries(px: &[Px], grid_width: usize, in_scope: impl Fn(usize) -> bool) -> Vec<Entry> {
    let n = px.len();
    let mut out = Vec::new();
    let mut push = |i: usize, j: usize| {
        let (p, q) = (&px[i], &px[j]);
        out.push(Entry {
            dl: q.lab[0] - p.lab[0],
            d: [q.lab[1] - p.lab[1], q.lab[2] - p.lab[2]],
            w: chroma_weight(p).min(chroma_weight(q)),
            a: i as u32,
            b: j as u32,
        });
    };
    for i in 0..n {
        if !in_scope(i) {
            continue;
        }
        if (i % grid_width) + 1 < grid_width && i + 1 < n && in_scope(i + 1) {
            push(i, i + 1);
        }
        if i + grid_width < n && in_scope(i + grid_width) {
            push(i, i + grid_width);
        }
    }
    out
}

impl Structure {
    /// Builds what the photo `px` (the picture the walls read) fixes, from the scene's object numbers. A scene with no object map gives
    /// an empty structure: no term and no per-object clip.
    #[must_use]
    pub fn new(px: &[Px], scene: &PixelScene) -> Self {
        if scene.object.len() != px.len() || px.is_empty() {
            return Self::default();
        }
        let n = px.len();
        let top = usize::from(scene.object.iter().copied().max().unwrap_or(0));
        let mut members: Vec<Vec<u32>> = vec![Vec::new(); top + 1];
        for (i, &o) in scene.object.iter().enumerate() {
            if o != 0 {
                members[usize::from(o)].push(i as u32);
            }
        }
        let gw = scene.grid_width;
        let mut objects = Vec::new();
        for (id, m) in members.into_iter().enumerate().skip(1) {
            let count = m.len();
            if count <= CLIP_MIN_N {
                continue;
            }
            let skin = m.iter().filter(|&&i| scene.skin[i as usize]).count();
            let (spread, texture) = if count >= STRUCTURE_MIN_N {
                let spread =
                    StructSet::new(true, spread_entries(px, &m)).map(|s| s.with_spread_hue(px));
                // The position of each member pixel in the spread entries (the members are in pixel order).
                let pos = |i: u32| m.binary_search(&i).unwrap_or(0) as u32;
                let texture = (gw > 0)
                    .then(|| texture_entries(px, gw, |i| usize::from(scene.object[i]) == id))
                    .filter(|e| e.len() >= STRUCTURE_MIN_N)
                    .and_then(|e| StructSet::new(false, e))
                    .map(|s| s.with_pair_hue(&pos));
                (spread, texture)
            } else {
                (None, None)
            };
            let v = if count > STRUCTURE_MIN_N {
                ramp(count, STRUCTURE_MIN_N, STRUCTURE_FULL_N)
                    * if 2 * skin >= count { 2.0 } else { 1.0 }
            } else {
                0.0
            };
            let mut o = ObjectFixed {
                id: id as u16,
                members: m,
                skin_share: skin as f64 / count as f64,
                v,
                clip_ramp: ramp(count, CLIP_MIN_N, CLIP_FULL_N),
                p_clip: [0.0; 2],
                spread,
                texture,
            };
            o.p_clip = clip_shares_of(px, &o.members);
            objects.push(o);
        }
        if objects.is_empty() {
            return Self::default();
        }
        let wants_terms = objects.iter().any(|o| o.spread.is_some());
        let (frame_spread, frame_texture) = if wants_terms {
            let all: Vec<u32> = (0..n as u32).collect();
            (
                StructSet::new(true, spread_entries(px, &all)),
                (gw > 0)
                    .then(|| texture_entries(px, gw, |_| true))
                    .and_then(|e| StructSet::new(false, e)),
            )
        } else {
            (None, None)
        };
        Self {
            frame_spread,
            frame_texture,
            objects,
            skin_held: false,
        }
    }

    /// Tells the term that the candidates are rendered with the skin hold: the colour operators do not act on skin, so a skin object's colour
    /// move `z` is compared with 1 (the photo as it is) and not with the frame's `z`, which the operators move (`docs/34` section 5.10.2).
    /// The brightness slope keeps the frame's: the luma curve is not held. An object counts as skin by the rule of the term's own doubling
    /// (at least half of its sample pixels are skin).
    pub fn set_skin_held(&mut self, held: bool) {
        self.skin_held = held;
    }

    /// Whether the photo has no object with a term or a clip share: every number here is 0.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    /// The objects' clip baselines read again from the photo `p_px` **as it is** (`P`), when the walls read a moved photo (`docs/34`
    /// section 5.8): the per-object clip never reads `P'`.
    pub fn rebase_clip(&mut self, p_px: &[Px]) {
        for o in &mut self.objects {
            o.p_clip = clip_shares_of(p_px, &o.members);
        }
    }

    /// The share of each object's pixels that are clipped and crushed in `px` (`[hi, lo25]`), one entry per object in this structure's
    /// order; `[0, 0]` for an object the per-object clipping does not look at.
    #[must_use]
    pub fn clip_shares(&self, px: &[Px]) -> Vec<[f64; 2]> {
        self.objects
            .iter()
            .map(|o| {
                if o.clip_ramp > 0.0 {
                    clip_shares_of(px, &o.members)
                } else {
                    [0.0; 2]
                }
            })
            .collect()
    }

    /// The per-object clip term of `docs/34` section 5.10.3 from a candidate's shares ([`Structure::clip_shares`]): `base` is the
    /// frame's `[p_hi, p_lo25]` in `P` and `allowed` P5's allowance for the frame (`[A_hi, A_lo25]`).
    #[must_use]
    pub fn clip_term(&self, shares: &[[f64; 2]], base: [f64; 2], allowed: [f64; 2]) -> f64 {
        let mut sum = 0.0;
        for (o, s) in self.objects.iter().zip(shares) {
            if o.clip_ramp <= 0.0 {
                continue;
            }
            for k in 0..2 {
                let a = o.p_clip[k] + OBJECT_CLIP_SLACK + (allowed[k] - base[k]).max(0.0);
                let over = ((s[k] - a).max(0.0)) / OBJECT_CLIP_SCALE;
                sum += o.clip_ramp * over * over;
            }
        }
        sum
    }

    /// The objects' numbers for a candidate (`docs/34` section 5.10.5) with their parts of the term, in object order. The unevenness `U`
    /// is computed here (a diagnostic).
    #[must_use]
    pub fn stats(&self, px: &[Px], bands: &StructureBands) -> Vec<ObjectStat> {
        self.numbers(px, bands, true)
    }

    fn numbers(&self, px: &[Px], bands: &StructureBands, want_u: bool) -> Vec<ObjectStat> {
        let fs = self.frame_spread.as_ref().map(|s| s.raw(px, false));
        let ft = self.frame_texture.as_ref().map(|s| s.raw(px, false));
        let numbers = |set: &Option<StructSet>,
                       frame: &Option<Raw>,
                       h_deg: f64,
                       z_rebased: bool|
         -> Option<SetNumbers> {
            let set = set.as_ref()?;
            let raw = set.raw(px, want_u);
            let frame = frame.as_ref();
            let s_frame = frame.and_then(|f| f.s).map_or(1.0, |s| s.max(RATIO_FLOOR));
            let s = raw.s.map_or(s_frame, |s| s.max(RATIO_FLOOR));
            let zf = if z_rebased {
                [1.0, 0.0]
            } else {
                frame.map_or([1.0, 0.0], |f| f.z)
            };
            Some(SetNumbers {
                s,
                s_frame,
                z_abs: raw.z[0].hypot(raw.z[1]).max(RATIO_FLOOR),
                z_frame_abs: zf[0].hypot(zf[1]).max(RATIO_FLOOR),
                z_turn_deg: raw.z[1].atan2(raw.z[0]).to_degrees(),
                u: raw.u,
                h_deg,
            })
        };
        self.objects
            .iter()
            .map(|o| {
                let (spread, texture) = if let Some(sp) = &o.spread {
                    let (hs, ht) = hue_turns(sp, o.texture.as_ref(), px);
                    let rebased = self.skin_held && o.skin_share >= 0.5;
                    (
                        numbers(&o.spread, &fs, hs, rebased),
                        numbers(&o.texture, &ft, ht, rebased),
                    )
                } else {
                    (None, None)
                };
                let t = [spread, texture]
                    .iter()
                    .flatten()
                    .map(|s| s.cost(bands))
                    .fold(0.0, f64::max);
                ObjectStat {
                    id: o.id,
                    n: o.members.len(),
                    skin_share: o.skin_share,
                    spread,
                    texture,
                    cost: o.v * t,
                }
            })
            .collect()
    }

    /// The structure term before `STRUCTURE_WEIGHT`: `sum over objects of v_g * T_g`, in object order.
    #[must_use]
    pub fn term(&self, px: &[Px], bands: &StructureBands) -> f64 {
        if self.objects.iter().all(|o| o.v <= 0.0) {
            return 0.0;
        }
        self.numbers(px, bands, false).iter().map(|s| s.cost).sum()
    }
}

/// The hue turn `H` of an object's two sets for a candidate, in degrees (`docs/34` section 5.10.2): the spread set's is the rms of the
/// `t` of its pixels; the texture set's is the rms difference of the `t` of the two pixels of a pair over the square root of 2, with
/// `t` from the spread set's fit. `(0, 0)` for an object with no colour.
fn hue_turns(spread: &StructSet, texture: Option<&StructSet>, px: &[Px]) -> (f64, f64) {
    let Some(t) = spread.hue_ts(px) else {
        return (0.0, 0.0);
    };
    let rms = |sum: f64, n: usize| (sum / n.max(1) as f64).sqrt().to_degrees();
    let hs = rms(t.iter().map(|x| x * x).sum(), t.len());
    let ht = texture.and_then(|s| s.pair_hue.as_ref()).map_or(0.0, |p| {
        let sum: f64 =
            p.ia.iter()
                .zip(&p.ib)
                .map(|(&a, &b)| {
                    let d = t[b as usize] - t[a as usize];
                    0.5 * d * d
                })
                .sum();
        rms(sum, p.ia.len())
    });
    (hs, ht)
}

/// The shares of `members` of `px` that are clipped at the top and crushed.
fn clip_shares_of(px: &[Px], members: &[u32]) -> [f64; 2] {
    let n = members.len().max(1) as f64;
    let mut hi = 0usize;
    let mut lo = 0usize;
    for &i in members {
        hi += usize::from(px[i as usize].hi);
        lo += usize::from(px[i as usize].lo25);
    }
    [hi as f64 / n, lo as f64 / n]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::refgrade::measure::PixelScene;
    use crate::refgrade::network::Network;
    use crate::refgrade::objective::{Fixed, candidate_measure, clip_term, terms};

    const W: usize = 128;
    const H: usize = 64;

    /// A deterministic value in -1 to 1 for a pixel and a channel.
    fn noise(i: usize, k: u64) -> f64 {
        let mut z =
            (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ k.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    fn px_lab(lab: [f64; 3]) -> Px {
        Px::new(lab, [lab[1] * 0.004, lab[2] * 0.004], false, false)
    }

    /// The synthetic photo: object 1 (the upper left quarter) one hue over 60 L\* (four stops), object 2 (the upper right quarter)
    /// another hue over 40 L\*, and a background under them. Returns the Lab of every pixel and the scene.
    fn photo() -> (Vec<[f64; 3]>, PixelScene) {
        let mut lab = Vec::with_capacity(W * H);
        let mut scene = PixelScene::blank(W * H);
        scene.object = vec![0; W * H];
        scene.grid_width = W;
        for y in 0..H {
            for x in 0..W {
                let i = y * W + x;
                let (l, hue_deg, base_c, slope, id) = if y < 32 && x < 64 {
                    (20.0 + 60.0 * y as f64 / 31.0, 50.0, 30.0, 1.0, 1u16)
                } else if y < 32 {
                    (30.0 + 40.0 * (x - 64) as f64 / 63.0, 200.0, 12.0, 0.3, 2)
                } else {
                    (10.0 + 80.0 * x as f64 / 127.0, 120.0, 20.0, 0.1, 0)
                };
                let l = l + 3.0 * noise(i, 1);
                let c = base_c + slope * (l - 20.0) + 1.5 * noise(i, 2);
                let h = (hue_deg + 3.0 * noise(i, 3)).to_radians();
                lab.push([l, c * h.cos(), c * h.sin()]);
                scene.object[i] = id;
            }
        }
        (lab, scene)
    }

    fn pixels(lab: &[[f64; 3]]) -> Vec<Px> {
        lab.iter().map(|&l| px_lab(l)).collect()
    }

    /// Applies `f(lab, object, x, y)` to every pixel.
    fn moved(
        lab: &[[f64; 3]],
        scene: &PixelScene,
        f: impl Fn([f64; 3], u16, usize, usize) -> [f64; 3],
    ) -> Vec<Px> {
        lab.iter()
            .enumerate()
            .map(|(i, &l)| px_lab(f(l, scene.object[i], i % W, i / W)))
            .collect()
    }

    fn rotate(l: [f64; 3], deg: f64) -> [f64; 3] {
        let (s, c) = deg.to_radians().sin_cos();
        [l[0], l[1] * c - l[2] * s, l[1] * s + l[2] * c]
    }

    /// The largest of a number of an object over its two sets.
    fn of(stats: &[ObjectStat], id: u16, f: impl Fn(&SetNumbers) -> f64) -> f64 {
        let s = stats.iter().find(|s| s.id == id).expect("the object");
        [s.spread, s.texture]
            .iter()
            .flatten()
            .map(f)
            .fold(0.0, f64::max)
    }

    /// The largest `H` of an object over its two sets.
    fn h_of(stats: &[ObjectStat], id: u16) -> f64 {
        of(stats, id, |n| n.h_deg)
    }

    /// The largest `U` of an object over its two sets (a diagnostic).
    fn u_of(stats: &[ObjectStat], id: u16) -> f64 {
        of(stats, id, |n| n.u)
    }

    /// RG-26 (`docs/34` section 5.10.2, *Skin hold*): with the candidates rendered with the skin hold, a skin object keeps its colour while the
    /// frame's colours move, which is what the hold is for: its colour move `z` is compared with 1 (the photo as it is) and not with
    /// the frame's, which the colour operators move. Without the flag the same candidate costs the skin object; with it, nothing, and every
    /// other object, the brightness slope and the hue turn read as before.
    #[test]
    fn a_held_skin_object_is_compared_with_the_photo_and_not_with_the_frame() {
        let (lab, mut scene) = photo();
        for i in 0..W * H {
            scene.skin[i] = scene.object[i] == 2;
        }
        let px = pixels(&lab);
        let free = Structure::new(&px, &scene);
        let mut held = free.clone();
        held.set_skin_held(true);
        let cost = |st: &Structure, cand: &[Px], id: u16| {
            st.stats(cand, &STRUCTURE_BANDS)
                .iter()
                .find(|o| o.id == id)
                .expect("the object")
                .cost
        };
        // The frame goes quiet and the skin object does not.
        let quiet = moved(
            &lab,
            &scene,
            |l, o, _, _| {
                if o == 2 { l } else { [l[0], 0.0, 0.0] }
            },
        );
        assert!(cost(&free, &quiet, 2) > 0.0, "{}", cost(&free, &quiet, 2));
        assert_eq!(cost(&held, &quiet, 2), 0.0);
        assert_eq!(cost(&free, &quiet, 1), cost(&held, &quiet, 1));
        // The skin object's own move as a whole (a scale of 0.8, within the band) is free, and one that is too large is not: the
        // object is held to the photo, so the element grade's chroma is not tied to the frame's.
        let own = |k: f64| {
            moved(&lab, &scene, move |l, o, _, _| {
                if o == 2 {
                    [l[0], l[1] * k, l[2] * k]
                } else {
                    l
                }
            })
        };
        assert_eq!(cost(&held, &own(0.8), 2), 0.0);
        assert!(cost(&held, &own(0.4), 2) > 0.0);
        // A candidate that is the photo has no cost either way, and a turn that depends on the level still costs the held skin object.
        assert_eq!(cost(&held, &px, 2), 0.0);
        let turned = moved(&lab, &scene, |l, o, _, _| {
            if o == 2 {
                rotate(l, 2.5 * (l[0] - 50.0))
            } else {
                l
            }
        });
        assert!(cost(&held, &turned, 2) > 0.0);
    }

    #[test]
    fn the_structure_term_is_exactly_zero_at_the_identity() {
        let (lab, scene) = photo();
        let px = pixels(&lab);
        let st = Structure::new(&px, &scene);
        assert!(!st.is_empty());
        assert_eq!(st.term(&px, &STRUCTURE_BANDS), 0.0);
        for s in st.stats(&px, &STRUCTURE_BANDS) {
            assert_eq!(s.cost, 0.0);
            for n in [s.spread, s.texture].into_iter().flatten() {
                assert_eq!(
                    (n.s, n.z_abs, n.u, n.h_deg),
                    (n.s_frame, n.z_frame_abs, 0.0, 0.0)
                );
                assert_eq!(n.s, 1.0);
            }
        }
        // And through the objective: the photo against itself has no structure term and no per-object clip.
        let net = Network::shipped().expect("the network");
        let f = Fixed::new(&net, &px, &scene, &px, &scene, true).expect("a fixed part");
        let c = candidate_measure(&px, &scene, &f);
        let t = terms(&c, &f);
        assert_eq!((t.structure, t.clip_objects), (0.0, 0.0));
        assert_eq!(clip_term(&f, &c), 0.0);
    }

    /// Object 1 turned by `turn(l, x)` degrees (a function of its level and of its place), and what `H` and the term read.
    fn turn_reads_past_the_band(name: &str, turn: impl Fn([f64; 3], usize) -> f64) {
        let (lab, scene) = photo();
        let px = pixels(&lab);
        let st = Structure::new(&px, &scene);
        let cand = moved(&lab, &scene, |l, id, x, _| {
            if id == 1 { rotate(l, turn(l, x)) } else { l }
        });
        let stats = st.stats(&cand, &STRUCTURE_BANDS);
        let h = h_of(&stats, 1);
        println!(
            "H of the object under the {name} turn: {h:.2} degrees (band {}); U {:.2}",
            STRUCTURE_BANDS.h,
            u_of(&stats, 1)
        );
        assert!(
            h > STRUCTURE_BANDS.h,
            "{name}: H {h} against {}",
            STRUCTURE_BANDS.h
        );
        assert!(st.term(&cand, &STRUCTURE_BANDS) > 0.0, "{name}");
        // The other object was not touched.
        assert!(h_of(&stats, 2) <= 1e-9, "{name}");
    }

    #[test]
    fn a_hue_turn_that_depends_on_the_level_raises_the_hue_turn_past_its_band() {
        // 20 degrees per two stops (30 L* here) on the object that spans four stops: the turn grows with the level, from -20 to +20
        // degrees about the middle.
        turn_reads_past_the_band("level", |l, _| 20.0 * (l[0] - 50.0) / 30.0);
    }

    #[test]
    fn a_hue_turn_that_depends_on_the_place_raises_the_hue_turn_past_its_band() {
        // 40 degrees from the left of the object to its right (plus and minus 20).
        turn_reads_past_the_band("place", |_, x| 40.0 * (x as f64 / 63.0 - 0.5));
    }

    #[test]
    fn moves_that_are_one_move_for_the_whole_object_keep_the_hue_turn_under_half_the_band() {
        let (lab, scene) = photo();
        let px = pixels(&lab);
        let st = Structure::new(&px, &scene);
        // CIE lightness of a doubled or halved luminance.
        let stops = |l: f64, ev: f64| {
            let y = if l > 8.0 {
                ((l + 16.0) / 116.0).powi(3)
            } else {
                l / 903.3
            };
            let y = (y * 2f64.powf(ev)).min(1.0);
            if y > 0.008856 {
                116.0 * y.cbrt() - 16.0
            } else {
                903.3 * y
            }
        };
        let cases: Vec<(&str, Vec<Px>)> = vec![
            (
                "rotation 20",
                moved(&lab, &scene, |l, _, _, _| rotate(l, 20.0)),
            ),
            (
                "saturation 1.3",
                moved(&lab, &scene, |l, _, _, _| [l[0], 1.3 * l[1], 1.3 * l[2]]),
            ),
            (
                "exposure +1",
                moved(&lab, &scene, |l, _, _, _| [stops(l[0], 1.0), l[1], l[2]]),
            ),
            (
                "exposure -1",
                moved(&lab, &scene, |l, _, _, _| [stops(l[0], -1.0), l[1], l[2]]),
            ),
            (
                "cast",
                moved(&lab, &scene, |l, _, _, _| [l[0], l[1] + 3.0, l[2] - 2.0]),
            ),
        ];
        for (name, cand) in &cases {
            let stats = st.stats(cand, &STRUCTURE_BANDS);
            for id in [1u16, 2] {
                let h = h_of(&stats, id);
                println!(
                    "H under {name}, object {id}: {h:.3} degrees (half the band {})",
                    STRUCTURE_BANDS.h / 2.0
                );
                assert!(
                    h <= STRUCTURE_BANDS.h / 2.0,
                    "{name}, object {id}: H {h} against half of {}",
                    STRUCTURE_BANDS.h
                );
            }
        }
    }

    /// The photo with object 1's colours scaled to a near-grey wall (median Oklab chroma under 0.01).
    fn near_grey_photo() -> (Vec<[f64; 3]>, PixelScene) {
        let (mut lab, scene) = photo();
        for (i, l) in lab.iter_mut().enumerate() {
            if scene.object[i] == 1 {
                *l = [l[0], 0.02 * l[1], 0.02 * l[2]];
            }
        }
        (lab, scene)
    }

    #[test]
    fn a_cast_on_a_near_grey_object_and_a_turn_of_a_near_grey_object_cost_little_against_a_strong_one()
     {
        let (lab, scene) = near_grey_photo();
        let px = pixels(&lab);
        let med = {
            let mut c: Vec<f64> = (0..W * H)
                .filter(|&i| scene.object[i] == 1)
                .map(|i| px[i].ok[0].hypot(px[i].ok[1]))
                .collect();
            c.sort_by(f64::total_cmp);
            c[c.len() / 2]
        };
        assert!(med < 0.01, "the near-grey object's median chroma {med}");
        let st = Structure::new(&px, &scene);
        // A cast (a translation in a* and b*) is a uniform move: the near-grey object reads under half the band.
        let cast = moved(&lab, &scene, |l, _, _, _| [l[0], l[1] + 3.0, l[2] - 2.0]);
        let h = h_of(&st.stats(&cast, &STRUCTURE_BANDS), 1);
        println!("H of a cast on the near-grey object: {h:.3} degrees");
        assert!(h <= STRUCTURE_BANDS.h / 2.0, "{h}");
        // The same turn of the hue by 60 degrees on the brighter half of the object (a turn that depends on the level), on the
        // near-grey object and on the strongly coloured one.
        let (slab, sscene) = photo();
        let spx = pixels(&slab);
        let sst = Structure::new(&spx, &sscene);
        let turn = |lab: &[[f64; 3]], scene: &PixelScene| {
            moved(lab, scene, |l, id, _, _| {
                if id == 1 && l[0] > 50.0 {
                    rotate(l, 60.0)
                } else {
                    l
                }
            })
        };
        let h_grey = h_of(&st.stats(&turn(&lab, &scene), &STRUCTURE_BANDS), 1);
        let h_strong = h_of(&sst.stats(&turn(&slab, &sscene), &STRUCTURE_BANDS), 1);
        println!("H of a 60 degree turn: near-grey {h_grey:.2}; strong {h_strong:.2}");
        assert!(h_grey < 0.25 * h_strong, "{h_grey} against {h_strong}");
        // An object with no colour at all has no hue turn, whatever the candidate does.
        let mut grey = lab.clone();
        for (i, l) in grey.iter_mut().enumerate() {
            if scene.object[i] == 1 {
                *l = [l[0], 0.0, 0.0];
            }
        }
        let gpx = pixels(&grey);
        let gst = Structure::new(&gpx, &scene);
        let cand = moved(&grey, &scene, |l, _, x, _| {
            rotate([l[0], 5.0, 0.0], x as f64)
        });
        assert_eq!(h_of(&gst.stats(&cand, &STRUCTURE_BANDS), 1), 0.0);
    }

    #[test]
    fn the_hue_turn_of_the_spread_set_and_of_the_texture_set_are_read_as_the_spec_says() {
        let (lab, scene) = photo();
        let px = pixels(&lab);
        let st = Structure::new(&px, &scene);
        // A turn of +-10 degrees that alternates from one column to the next: the spread set reads rms 10; the texture set reads the
        // difference of neighbours (20 degrees across a row pair, 0 across a column pair) over the square root of 2.
        let cand = moved(&lab, &scene, |l, id, x, _| {
            if id == 1 {
                rotate(l, if x % 2 == 0 { 10.0 } else { -10.0 })
            } else {
                l
            }
        });
        let stats = st.stats(&cand, &STRUCTURE_BANDS);
        let o = stats.iter().find(|s| s.id == 1).expect("object 1");
        let (hs, ht) = (
            o.spread.expect("spread").h_deg,
            o.texture.expect("texture").h_deg,
        );
        println!("H of an alternating +-10 degrees turn: spread {hs:.3}, texture {ht:.3}");
        assert!((hs - 10.0).abs() < 0.2, "{hs}");
        // Half the pairs are horizontal (20 degrees apart), half vertical (equal): sqrt((0.5 * 400) / 2) = 10.
        assert!((ht - 10.0).abs() < 0.2, "{ht}");
    }

    #[test]
    fn squeezing_one_objects_brightness_costs_and_squeezing_the_whole_frame_does_not() {
        let (lab, scene) = photo();
        let px = pixels(&lab);
        let st = Structure::new(&px, &scene);
        let squeeze = |l: [f64; 3]| [50.0 + 0.2 * (l[0] - 50.0), l[1], l[2]];
        let one = moved(
            &lab,
            &scene,
            |l, id, _, _| if id == 1 { squeeze(l) } else { l },
        );
        let all = moved(&lab, &scene, |l, _, _, _| squeeze(l));
        let stats = st.stats(&one, &STRUCTURE_BANDS);
        let o = stats.iter().find(|s| s.id == 1).expect("object 1");
        assert!(o.cost > 0.0, "the squeezed object: {o:?}");
        assert!(o.spread.expect("a spread set").s_dev() > STRUCTURE_BANDS.s);
        assert_eq!(st.term(&all, &STRUCTURE_BANDS), 0.0);
    }

    #[test]
    fn the_spread_set_and_the_texture_set_each_count_alone_and_the_larger_is_taken() {
        let (lab, scene) = photo();
        let px = pixels(&lab);
        let st = Structure::new(&px, &scene);
        // Keeps the object's gradient and wipes its fine texture: only the texture set sees it.
        let smooth = moved(&lab, &scene, |l, id, _, y| {
            if id == 1 {
                [20.0 + 60.0 * y as f64 / 31.0, l[1], l[2]]
            } else {
                l
            }
        });
        // Squeezes the gradient and keeps the fine texture: only the spread set sees it.
        let compressed = moved(&lab, &scene, |l, id, _, y| {
            if id == 1 {
                let trend = 20.0 + 60.0 * y as f64 / 31.0;
                [50.0 + 0.1 * (trend - 50.0) + (l[0] - trend), l[1], l[2]]
            } else {
                l
            }
        });
        for (name, cand, spread_seen, texture_seen) in [
            ("smooth", &smooth, false, true),
            ("compressed", &compressed, true, false),
        ] {
            let stats = st.stats(cand, &STRUCTURE_BANDS);
            let o = stats.iter().find(|s| s.id == 1).expect("object 1");
            let (a, b) = (
                o.spread.expect("spread").cost(&STRUCTURE_BANDS),
                o.texture.expect("texture").cost(&STRUCTURE_BANDS),
            );
            assert_eq!(
                (a > 0.0, b > 0.0),
                (spread_seen, texture_seen),
                "{name}: {a} {b}"
            );
            let v = ramp(o.n, STRUCTURE_MIN_N, STRUCTURE_FULL_N);
            assert_eq!(o.cost, v * a.max(b), "{name}");
        }
    }

    #[test]
    fn a_small_object_clipped_entirely_costs_the_object_clip_term_and_not_the_frames() {
        let (lab, mut scene) = photo();
        // A small object of 40 sample pixels (a 10 x 4 block in the background's lower left).
        for y in 40..44 {
            for x in 0..10 {
                scene.object[y * W + x] = 3;
            }
        }
        let px = pixels(&lab);
        let net = Network::shipped().expect("the network");
        let f = Fixed::new(&net, &px, &scene, &px, &scene, true).expect("a fixed part");
        let mut clipped = px.clone();
        for y in 40..44 {
            for x in 0..10 {
                clipped[y * W + x].hi = true;
            }
        }
        let c = candidate_measure(&clipped, &scene, &f);
        // The frame's share (40 of 8192) is under P5's slack, so the frame's own term is 0.
        let frame = crate::refgrade::objective::clip_over(c.m.hi, f.clip_base[0].max(0.0));
        assert_eq!(frame, 0.0);
        let t = terms(&c, &f);
        assert!(t.clip_objects > 100.0, "{}", t.clip_objects);
        assert_eq!(clip_term(&f, &c), t.clip_objects);
        let mut t = t;
        t.clip = clip_term(&f, &c);
        assert!(t.walls_and_clip() > 0.0 && t.total() > 0.0);
        // The look-only objective leaves the clip and the structure term out.
        assert_eq!(t.look_only_total(), 0.0);
    }

    #[test]
    fn the_clip_baseline_is_the_photo_as_it_is_and_not_the_moved_one() {
        let (lab, mut scene) = photo();
        for y in 40..44 {
            for x in 0..10 {
                scene.object[y * W + x] = 3;
            }
        }
        let px = pixels(&lab);
        let mut moved_px = px.clone();
        for y in 40..44 {
            for x in 0..10 {
                moved_px[y * W + x].hi = true;
            }
        }
        let net = Network::shipped().expect("the network");
        let coverage = crate::refgrade::objective::Coverage::of_sample(&px, &scene);
        let f = Fixed::with_moved_photo(
            &net, &px, &moved_px, &scene, &px, &scene, true, coverage, 0.5,
        )
        .expect("a fixed part");
        let c = candidate_measure(&moved_px, &scene, &f);
        // P' clips the object; P does not: the move is counted.
        assert!(terms(&c, &f).clip_objects > 100.0);
    }

    #[test]
    fn a_photo_without_an_object_map_has_no_structure_and_no_per_object_clip() {
        let (lab, mut scene) = photo();
        scene.object.clear();
        let px = pixels(&lab);
        let st = Structure::new(&px, &scene);
        assert!(st.is_empty());
        assert_eq!(st.term(&px, &STRUCTURE_BANDS), 0.0);
        assert!(st.clip_shares(&px).is_empty());
    }

    #[test]
    fn the_structure_term_is_a_wall_that_the_look_only_objective_leaves_out() {
        use crate::refgrade::objective::{CLIP_WEIGHT, Terms};
        let t = Terms {
            structure: 3.0,
            ..Terms::default()
        };
        assert_eq!(t.total(), 3.0);
        assert_eq!(t.walls_and_clip(), 3.0);
        assert_eq!(t.look_only_total(), 0.0);
        // `named` carries it, and the parts it lists (the diagnostic `clip_objects` apart) add up to the total.
        let t = Terms {
            structure: 3.0,
            clip: 2.0,
            clip_objects: 1.5,
            floor: 0.25,
            ..Terms::default()
        };
        let named = t.named();
        assert!(named.iter().any(|&(k, v)| k == "structure" && v == 3.0));
        assert!(
            named
                .iter()
                .any(|&(k, v)| k == "clip_objects" && v == CLIP_WEIGHT * 1.5)
        );
        let sum: f64 = named
            .iter()
            .filter(|&&(k, _)| k != "clip_objects")
            .map(|&(_, v)| v)
            .sum();
        assert_eq!(sum, t.total());
        // The clip term (the objects' part inside it) is not in the look-only objective either.
        assert_eq!(t.look_only_total(), 0.25);
    }

    /// What the structure term and the per-object clip add to one candidate's measure and terms, in time: `candidate_measure` and `terms`
    /// on the 8192 sample with the synthetic objects against the same picture with no object map. A timing, run by hand:
    /// `cargo test -p ym-color --lib refgrade::structure -- --ignored --nocapture`.
    #[test]
    #[ignore = "a timing: run by hand"]
    fn what_the_structure_term_adds_to_a_candidates_measure_in_time() {
        use crate::refgrade::objective::{Fixed, candidate_measure, clip_term, terms};
        let (lab, scene) = photo();
        let px = pixels(&lab);
        let cand = moved(&lab, &scene, |l, _, _, _| rotate(l, 7.0));
        let mut none = scene.clone();
        none.object.clear();
        let net = Network::shipped().expect("the network");
        let with = Fixed::new(&net, &px, &scene, &px, &scene, true).expect("a fixed part");
        let without = Fixed::new(&net, &px, &none, &px, &none, true).expect("a fixed part");
        let time = |f: &Fixed, sc: &PixelScene| {
            let mut best = f64::MAX;
            for _ in 0..7 {
                let t = std::time::Instant::now();
                for _ in 0..40 {
                    let c = candidate_measure(&cand, sc, f);
                    let mut x = terms(&c, f);
                    x.clip = clip_term(f, &c);
                    std::hint::black_box(x.total());
                }
                best = best.min(t.elapsed().as_secs_f64() / 40.0);
            }
            best
        };
        let (a, b) = (time(&without, &none), time(&with, &scene));
        println!(
            "MEASURE AND TERMS PER CANDIDATE: without objects {:.3} ms, with {:.3} ms, +{:.3} ms",
            a * 1e3,
            b * 1e3,
            (b - a) * 1e3
        );
    }

    #[test]
    fn what_the_plans_own_example_reads_on_the_synthetic_object() {
        // 20 degrees per two stops (30 L* here) and the larger turns: what `H` and `U` read, printed for the record in `docs/34` section 5.10.7.
        let (lab, scene) = photo();
        let px = pixels(&lab);
        let st = Structure::new(&px, &scene);
        let mut last = 0.0;
        for per_two_stops in [20.0, 30.0, 45.0] {
            let cand = moved(&lab, &scene, |l, id, _, _| {
                if id == 1 {
                    rotate(l, per_two_stops * (l[0] - 50.0) / 30.0)
                } else {
                    l
                }
            });
            let stats = st.stats(&cand, &STRUCTURE_BANDS);
            let h = h_of(&stats, 1);
            println!(
                "H at {per_two_stops} degrees per two stops: {h:.2} degrees (band {}); U {:.2}",
                STRUCTURE_BANDS.h,
                u_of(&stats, 1)
            );
            assert!(h > last, "H grows with the turn");
            last = h;
        }
    }
}
