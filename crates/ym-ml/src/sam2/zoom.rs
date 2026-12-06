//! Better Object masks (OM-01 measured them, OM-02 ships the first part). It holds the pieces that
//! `crates/ym-ml/examples/object_bench.rs` measures against ground truth, so that the numbers and the code that ships are
//! the same code. **The pipeline calls only [`CandidatePolicy::StableBestIou`] through [`takes_stable_best`]** (by way of
//! [`Sam2::decode_object`](super::Sam2::decode_object)); the zoomed second pass below is a prototype that nothing calls.
//!
//! * [`CandidatePolicy`] and [`choose_candidate`]: which of the decoder's four masks (the single-mask token and the three
//!   multimask tokens) is taken for a box or several points. A row with no box and [`STABLE_BEST_MIN_POINTS`] points or
//!   more takes `StableBestIou`; every other prompt keeps the single-mask token unless it is unstable (`Current`).
//! * [`s0_from_logits`] and [`soft_mask_logits`]: `S0` made by sampling the 256 x 256 *logits* bilinearly and taking the
//!   sigmoid afterwards (what `ym_retouch::teeth::crop_mask` does), at any long edge, instead of the sigmoid first.
//! * [`CropRect`], [`crop_rgb8`], [`remap_prompt`], [`mask_extent`]: the zoomed second pass. The prompt's extent, or the first
//!   pass's mask, gives a square-ish crop of the photo; the crop is encoded at the encoder's full resolution, the prompt is
//!   remapped into it, and [`s0_from_logits`] pastes the crop's logits back into the photo frame.
//!
//! Every rectangle is found in `f64` with the rounding written next to it, so the same inputs give the same crop on every
//! machine.

use rayon::prelude::*;

use super::{
    Decoded, LOGIT_CLAMP, LOW_RES_PX, Point, Prompt, STABILITY_THRESHOLD, SoftMask, kernels,
    s0_size, stability,
};

/// Which of the decoder's four candidates a box or a set of points takes (`Decoded` from
/// [`Sam2::decode_candidates`](super::Sam2::decode_candidates): index 0 is the single-mask token, 1 to 3 the multimask ones).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidatePolicy {
    /// What the product does today: the single-mask token, or the best multimask token by predicted IoU when the single
    /// mask is not stable (stability under [`STABILITY_THRESHOLD`]).
    Current,
    /// The candidate with the highest predicted IoU of all four.
    BestIou,
    /// The multimask candidate with the highest predicted IoU (tokens 1 to 3), never the single-mask token.
    BestMultiIou,
    /// The highest predicted IoU among the candidates whose stability is at least [`STABILITY_THRESHOLD`]; all four when none
    /// is stable. **A tie** (equal predicted IoU) goes to the lowest index: the single-mask token before the multimask ones.
    StableBestIou,
}

/// The fewest points a row with no box has to take the [`CandidatePolicy::StableBestIou`] rule (OM-02). Measured on 278
/// objects (`docs/STATUS.md`, OM-02), the mean IoU against the single-mask choice: 7 points and no box +0.66 points (19
/// objects better and 7 worse by more than 3); a box and 7 points +0.26 (4 and 1), a box and 3 points -0.17 (3 and 4, one
/// of them -41.6); a box alone -0.37. A box says which object is meant, so every row with a box keeps the single-mask choice.
/// The count is every point of the row, positive or negative (the bench measured positive points only).
pub const STABLE_BEST_MIN_POINTS: usize = 2;

/// Whether an Object row with this prompt takes [`CandidatePolicy::StableBestIou`]: it has **no box** and at least
/// [`STABLE_BEST_MIN_POINTS`] points. A prompt of points alone is ambiguous, which the stability fallback is for.
#[must_use]
pub fn takes_stable_best(prompt: &Prompt) -> bool {
    prompt.bbox.is_none() && prompt.points.len() >= STABLE_BEST_MIN_POINTS
}

/// The index (0 to 3, the order of [`Decoded::candidate_logits`]) the policy takes. `decoded` must hold four candidates, as
/// [`Sam2::decode_candidates`](super::Sam2::decode_candidates) makes it.
///
/// # Panics
///
/// When `decoded` holds fewer than four candidates: a mistake of the caller.
#[must_use]
pub fn choose_candidate(decoded: &Decoded, policy: CandidatePolicy) -> usize {
    assert_eq!(
        decoded.candidates(),
        4,
        "four candidates (decode_candidates)"
    );
    let argmax = |idx: &[usize]| {
        let mut best = idx[0];
        for &i in idx {
            if decoded.iou[i] > decoded.iou[best] {
                best = i;
            }
        }
        best
    };
    match policy {
        CandidatePolicy::Current => {
            if stability(decoded.candidate_logits(0)) >= STABILITY_THRESHOLD {
                0
            } else {
                argmax(&[1, 2, 3])
            }
        }
        CandidatePolicy::BestIou => argmax(&[0, 1, 2, 3]),
        CandidatePolicy::BestMultiIou => argmax(&[1, 2, 3]),
        CandidatePolicy::StableBestIou => {
            let stable: Vec<usize> = (0..4)
                .filter(|&i| stability(decoded.candidate_logits(i)) >= STABILITY_THRESHOLD)
                .collect();
            if stable.is_empty() {
                argmax(&[0, 1, 2, 3])
            } else {
                argmax(&stable)
            }
        }
    }
}

/// A rectangle of whole pixels inside a photo frame: where the zoomed pass looks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CropRect {
    /// Left edge, in pixels of the frame.
    pub x: usize,
    /// Top edge.
    pub y: usize,
    /// Width, at least 1.
    pub w: usize,
    /// Height, at least 1.
    pub h: usize,
}

/// The smallest side of a crop in pixels of the frame (or the frame's side when it is smaller): a crop of a few pixels would
/// only be an interpolated picture.
pub const MIN_CROP_SIDE_PX: f64 = 256.0;

impl CropRect {
    /// The crop for an object whose extent is `extent` (`[x0, y0, x1, y1]`, fractions of the frame), in a frame of
    /// `frame` pixels: the extent grown by `margin` of its size on each side, made square (the longer side wins) and held to
    /// the frame, centred on the extent and slid back inside the frame when it sticks out. A side is at least
    /// [`MIN_CROP_SIDE_PX`]. Edges are rounded as `round(c - side/2)` and `round(side)`, in `f64`.
    #[must_use]
    pub fn around(extent: [f32; 4], frame: (usize, usize), margin: f32) -> Self {
        let (fw, fh) = (frame.0.max(1) as f64, frame.1.max(1) as f64);
        let (x0, x1) = (
            f64::from(extent[0].min(extent[2])).clamp(0.0, 1.0) * fw,
            f64::from(extent[0].max(extent[2])).clamp(0.0, 1.0) * fw,
        );
        let (y0, y1) = (
            f64::from(extent[1].min(extent[3])).clamp(0.0, 1.0) * fh,
            f64::from(extent[1].max(extent[3])).clamp(0.0, 1.0) * fh,
        );
        let grow = 1.0 + 2.0 * f64::from(margin.max(0.0));
        let side = ((x1 - x0).max(y1 - y0) * grow).max(MIN_CROP_SIDE_PX);
        let (cw, ch) = (side.min(fw), side.min(fh));
        let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
        let w = (cw.round() as usize).clamp(1, frame.0.max(1));
        let h = (ch.round() as usize).clamp(1, frame.1.max(1));
        let place = |c: f64, len: usize, total: usize| -> usize {
            let s = (c - len as f64 / 2.0).round();
            s.clamp(0.0, (total - len) as f64) as usize
        };
        Self {
            x: place(cx, w, frame.0.max(1)),
            y: place(cy, h, frame.1.max(1)),
            w,
            h,
        }
    }

    /// The crop's share of the frame's area, 0 to 1.
    #[must_use]
    pub fn area_share(&self, frame: (usize, usize)) -> f64 {
        (self.w * self.h) as f64 / (frame.0.max(1) * frame.1.max(1)) as f64
    }

    /// The crop as `[x0, y0, x1, y1]` fractions of the frame.
    #[must_use]
    pub fn fractions(&self, frame: (usize, usize)) -> [f32; 4] {
        let (fw, fh) = (frame.0.max(1) as f64, frame.1.max(1) as f64);
        [
            (self.x as f64 / fw) as f32,
            (self.y as f64 / fh) as f32,
            ((self.x + self.w) as f64 / fw) as f32,
            ((self.y + self.h) as f64 / fh) as f32,
        ]
    }
}

/// The pixels of `rect` from an 8-bit RGB picture of `width` x `height` (rows top to bottom).
///
/// # Panics
///
/// When `rect` is not inside the picture or the buffer is not `3 * width * height` bytes: a mistake of the caller.
#[must_use]
pub fn crop_rgb8(rgb: &[u8], width: usize, height: usize, rect: &CropRect) -> Vec<u8> {
    assert_eq!(rgb.len(), 3 * width * height, "an RGB picture");
    assert!(
        rect.x + rect.w <= width && rect.y + rect.h <= height,
        "the crop is inside the picture"
    );
    let mut out = Vec::with_capacity(3 * rect.w * rect.h);
    for y in rect.y..rect.y + rect.h {
        let start = 3 * (y * width + rect.x);
        out.extend_from_slice(&rgb[start..start + 3 * rect.w]);
    }
    out
}

/// The prompt in the crop's own frame (fractions of the crop). A box is held to the crop; a point outside the crop is
/// dropped (a negative click far away does nothing to the object inside).
#[must_use]
pub fn remap_prompt(prompt: &Prompt, frame: (usize, usize), rect: &CropRect) -> Prompt {
    let (fw, fh) = (frame.0.max(1) as f64, frame.1.max(1) as f64);
    let map = |x: f32, y: f32| -> (f32, f32) {
        (
            ((f64::from(x) * fw - rect.x as f64) / rect.w as f64) as f32,
            ((f64::from(y) * fh - rect.y as f64) / rect.h as f64) as f32,
        )
    };
    let points = prompt
        .points
        .iter()
        .filter_map(|p| {
            let (x, y) = map(p.x, p.y);
            ((0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y)).then_some(Point {
                x,
                y,
                positive: p.positive,
            })
        })
        .collect();
    let bbox = prompt.bbox.map(|[x0, y0, x1, y1]| {
        let (a, b) = map(x0, y0);
        let (c, d) = map(x1, y1);
        [
            a.clamp(0.0, 1.0),
            b.clamp(0.0, 1.0),
            c.clamp(0.0, 1.0),
            d.clamp(0.0, 1.0),
        ]
    });
    Prompt { points, bbox }
}

/// The bounding box of the mask at logit > 0, as `[x0, y0, x1, y1]` fractions of the square the logits cover (cell edges),
/// or `None` for an empty mask.
#[must_use]
pub fn mask_extent(logits: &[f32]) -> Option<[f32; 4]> {
    assert_eq!(logits.len(), LOW_RES_PX * LOW_RES_PX, "256 x 256 logits");
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    let mut any = false;
    for (i, &v) in logits.iter().enumerate() {
        if v > 0.0 {
            let (x, y) = (i % LOW_RES_PX, i / LOW_RES_PX);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
            any = true;
        }
    }
    let n = LOW_RES_PX as f32;
    any.then(|| {
        [
            x0 as f32 / n,
            y0 as f32 / n,
            (x1 + 1) as f32 / n,
            (y1 + 1) as f32 / n,
        ]
    })
}

/// The union of two extents.
#[must_use]
pub fn union_extent(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}

/// What `S0` is outside the zoomed crop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Outside {
    /// 0 (logit -32): only what the crop found is in the mask.
    Zero,
    /// The first pass's logits, handed over to the crop's over a band of `blend` of the crop's side inside its border
    /// (0 is a hard hand-over).
    FirstPass {
        /// The width of the hand-over band as a fraction of the crop's side.
        blend: f32,
    },
}

/// One bilinear sample of 256 x 256 logits at `(u, v)`, fractions of the square (half-pixel centres, edges repeated).
#[inline]
fn sample(logits: &[f32], u: f64, v: f64) -> f32 {
    let n = LOW_RES_PX as f64;
    let gx = (u * n - 0.5).clamp(0.0, n - 1.0);
    let gy = (v * n - 0.5).clamp(0.0, n - 1.0);
    let (ix, iy) = (gx.floor() as usize, gy.floor() as usize);
    let (fx, fy) = ((gx - ix as f64) as f32, (gy - iy as f64) as f32);
    let (ix1, iy1) = ((ix + 1).min(LOW_RES_PX - 1), (iy + 1).min(LOW_RES_PX - 1));
    let at = |y: usize, x: usize| logits[y * LOW_RES_PX + x];
    let top = at(iy, ix) * (1.0 - fx) + at(iy, ix1) * fx;
    let bottom = at(iy1, ix) * (1.0 - fx) + at(iy1, ix1) * fx;
    top * (1.0 - fy) + bottom * fy
}

/// `S0` for a photo of `frame` pixels, `s0_long` pixels on the long edge, from logits sampled bilinearly **before** the
/// sigmoid. `first` are the 256 x 256 logits of the whole frame; `zoom` are the logits of a second pass over `crop`. Without
/// `zoom` this is the first pass alone with logit-space upsampling.
///
/// # Panics
///
/// When a logit array is not 256 x 256.
#[must_use]
pub fn s0_from_logits(
    first: &[f32],
    zoom: Option<(&[f32], CropRect)>,
    frame: (usize, usize),
    s0_long: usize,
    outside: Outside,
) -> SoftMask {
    assert_eq!(first.len(), LOW_RES_PX * LOW_RES_PX, "256 x 256 logits");
    let (fw, fh) = (frame.0.max(1) as f64, frame.1.max(1) as f64);
    let (width, height) = {
        let (w, h) = (frame.0.max(1), frame.1.max(1));
        if w >= h {
            (s0_long, ((s0_long * h + w / 2) / w).max(1))
        } else {
            (((s0_long * w + h / 2) / h).max(1), s0_long)
        }
    };
    let mut data = vec![0.0f32; width * height];
    data.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        let fy = (y as f64 + 0.5) / height as f64;
        for (x, out) in row.iter_mut().enumerate() {
            let fx = (x as f64 + 0.5) / width as f64;
            let base = match outside {
                Outside::Zero if zoom.is_some() => -LOGIT_CLAMP,
                _ => sample(first, fx, fy),
            };
            let logit = match zoom {
                None => base,
                Some((z, rect)) => {
                    let (u, v) = (
                        (fx * fw - rect.x as f64) / rect.w as f64,
                        (fy * fh - rect.y as f64) / rect.h as f64,
                    );
                    if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
                        base
                    } else {
                        let inner = sample(z, u, v);
                        let band = match outside {
                            Outside::FirstPass { blend } if blend > 0.0 => f64::from(blend),
                            _ => 0.0,
                        };
                        if band == 0.0 {
                            inner
                        } else {
                            // 0 on the crop's border, 1 at `band` of its side inside.
                            let edge = u.min(1.0 - u).min(v).min(1.0 - v) / band;
                            let t = edge.clamp(0.0, 1.0) as f32;
                            let t = t * t * (3.0 - 2.0 * t);
                            base * (1.0 - t) + inner * t
                        }
                    }
                }
            };
            *out = kernels::sigmoid(logit);
        }
    });
    SoftMask {
        width,
        height,
        data,
    }
}

/// [`s0_from_logits`] without a zoom at the size of today's `S0` ([`s0_size`], 1024 px on the long edge): the same grid as
/// [`soft_mask`](super::soft_mask), but the sigmoid is taken after the bilinear upsampling.
#[must_use]
pub fn soft_mask_logits(logits: &[f32], photo_width: usize, photo_height: usize) -> SoftMask {
    let (w, h) = s0_size(photo_width, photo_height);
    s0_from_logits(
        logits,
        None,
        (photo_width, photo_height),
        w.max(h),
        Outside::Zero,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_is_square_inside_the_frame_and_deterministic() {
        let c = CropRect::around([0.4, 0.2, 0.6, 0.8], (3000, 2000), 0.15);
        assert_eq!(
            c,
            CropRect::around([0.4, 0.2, 0.6, 0.8], (3000, 2000), 0.15)
        );
        // Taller than wide: side = 0.6 * 2000 * 1.3 = 1560, centred on x = 1500, y = 1000.
        assert_eq!((c.w, c.h), (1560, 1560));
        assert_eq!((c.x, c.y), (720, 220));
        assert!(c.x + c.w <= 3000 && c.y + c.h <= 2000);
    }

    #[test]
    fn crop_is_held_to_the_frame_and_slid_back() {
        let c = CropRect::around([0.0, 0.0, 1.0, 1.0], (3000, 2000), 0.15);
        assert_eq!((c.x, c.y, c.w, c.h), (0, 0, 3000, 2000));
        let c = CropRect::around([0.9, 0.9, 1.0, 1.0], (3000, 2000), 0.15);
        assert!(c.x + c.w <= 3000 && c.y + c.h <= 2000);
        assert!(c.w >= 256);
    }

    #[test]
    fn remap_puts_the_box_and_points_in_the_crop_frame() {
        let rect = CropRect {
            x: 500,
            y: 0,
            w: 1000,
            h: 1000,
        };
        let p = Prompt::rect(0.25, 0.1, 0.45, 0.9)
            .with_point(0.35, 0.5, true)
            .with_point(0.9, 0.5, false);
        let q = remap_prompt(&p, (2000, 1000), &rect);
        let b = q.bbox.expect("box");
        assert!((b[0] - 0.0).abs() < 1e-6 && (b[2] - 0.4).abs() < 1e-6);
        assert_eq!(q.points.len(), 1, "the point outside the crop is dropped");
        assert!((q.points[0].x - 0.2).abs() < 1e-6);
    }

    #[test]
    fn logit_upsampling_keeps_the_zero_crossing_between_two_cells() {
        // Left half -8, right half +8: sigmoid-then-bilinear and logit-then-sigmoid agree on the half, differ in the ramp.
        let mut l = vec![-8.0f32; 256 * 256];
        for y in 0..256 {
            for x in 128..256 {
                l[y * 256 + x] = 8.0;
            }
        }
        let m = soft_mask_logits(&l, 1024, 1024);
        assert!(m.data[512 * 1024 + 100] < 0.01 && m.data[512 * 1024 + 900] > 0.99);
        assert!((m.data[512 * 1024 + 511] - 0.5).abs() < 0.5);
    }

    #[test]
    fn extent_of_a_square_of_logits() {
        let mut l = vec![-1.0f32; 256 * 256];
        for y in 64..128 {
            for x in 32..96 {
                l[y * 256 + x] = 1.0;
            }
        }
        let e = mask_extent(&l).expect("extent");
        assert_eq!(e, [32.0 / 256.0, 64.0 / 256.0, 96.0 / 256.0, 128.0 / 256.0]);
        assert!(mask_extent(&vec![-1.0; 256 * 256]).is_none());
    }

    /// Four candidates: `stable[i]` makes candidate `i` a clean mask (stability 1) or a mask whose edge sits on the
    /// stability band (stability 0); `iou[i]` is its predicted IoU.
    fn four(stable: [bool; 4], iou: [f32; 4]) -> Decoded {
        let n = LOW_RES_PX * LOW_RES_PX;
        let mut logits = Vec::with_capacity(4 * n);
        for s in stable {
            // 0.01 is above -STABILITY_DELTA and not above STABILITY_DELTA: outside the inner area, inside the outer one.
            logits.extend(std::iter::repeat_n(if s { 10.0f32 } else { 0.01 }, n));
        }
        Decoded {
            logits,
            iou: iou.to_vec(),
            object_score: 1.0,
            chosen: 1,
            multimask: true,
            token: 1,
        }
    }

    #[test]
    fn only_a_prompt_of_two_points_or_more_and_no_box_takes_the_stable_best_rule() {
        let boxed = Prompt::rect(0.1, 0.1, 0.9, 0.9);
        assert!(
            !takes_stable_best(&boxed),
            "a box alone keeps the old choice"
        );
        assert!(!takes_stable_best(&Prompt::click(0.5, 0.5)));
        assert!(!takes_stable_best(
            &boxed.clone().with_point(0.5, 0.5, true)
        ));
        let two = Prompt::click(0.4, 0.5).with_point(0.6, 0.5, true);
        assert!(takes_stable_best(&two), "two points, no box");
        // A box keeps the single-mask choice whatever the number of points.
        assert!(!takes_stable_best(
            &boxed
                .clone()
                .with_point(0.4, 0.5, true)
                .with_point(0.6, 0.5, true)
                .with_point(0.5, 0.3, true)
        ));
        assert!(!takes_stable_best(
            &boxed.with_point(0.4, 0.5, true).with_point(0.9, 0.9, false)
        ));
        assert!(takes_stable_best(&two.with_point(0.9, 0.9, false)));
    }

    #[test]
    fn the_stable_best_rule_takes_the_best_iou_among_the_stable_candidates() {
        // Candidate 2 has the best IoU of the stable ones; candidate 3 has more but is not stable.
        let d = four([true, true, true, false], [0.80, 0.85, 0.90, 0.95]);
        assert_eq!(choose_candidate(&d, CandidatePolicy::StableBestIou), 2);
        // The old rule keeps the single-mask token while it is stable, whatever the IoUs say.
        assert_eq!(choose_candidate(&d, CandidatePolicy::Current), 0);
        // The single-mask token wins when it has the best IoU of the stable ones.
        let d = four([true, true, false, true], [0.95, 0.85, 0.99, 0.90]);
        assert_eq!(choose_candidate(&d, CandidatePolicy::StableBestIou), 0);
    }

    #[test]
    fn a_tie_goes_to_the_lowest_index_and_when_none_is_stable_all_four_compete() {
        let d = four([true, true, true, true], [0.9, 0.9, 0.9, 0.9]);
        assert_eq!(choose_candidate(&d, CandidatePolicy::StableBestIou), 0);
        let d = four([false, true, true, false], [0.7, 0.8, 0.8, 0.9]);
        assert_eq!(choose_candidate(&d, CandidatePolicy::StableBestIou), 1);
        let d = four([false; 4], [0.7, 0.9, 0.8, 0.9]);
        assert_eq!(choose_candidate(&d, CandidatePolicy::StableBestIou), 1);
        // The same decoder answer, asked twice, is the same choice.
        assert_eq!(
            choose_candidate(&d, CandidatePolicy::StableBestIou),
            choose_candidate(&d, CandidatePolicy::StableBestIou)
        );
    }
}
