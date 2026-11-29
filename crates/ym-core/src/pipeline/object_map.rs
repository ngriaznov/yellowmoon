//! The object map of a photo (`docs/34-reference-grade.md` section 5.10.1, RG-23): the objects SAM 2.1 finds from a fixed grid of
//! point prompts, as one number per pixel of the analysis picture. The Reference Grade fit's structure term and per-object clipping
//! read it; nothing else does.
//!
//! The steps, with the constants of the spec:
//!
//! 1. a [`GRID`] x [`GRID`] grid (12 x 12) of single positive points at the cell centres, row by row, each decoded with the multimask output;
//! 2. a prompt's candidate is the one of the highest predicted IoU; it is kept when that IoU is at least [`IOU_MIN`], the object score
//!    is above 0 and the stability of its 256 x 256 logits is at least [`STABILITY_MIN`];
//! 3. its logits are resized bilinearly to the analysis picture and binarised at logit 0; a mask under [`MIN_AREA`] of the picture is
//!    dropped;
//! 4. a mask whose IoU with an earlier kept one is at least [`DUPLICATE_IOU`] is dropped (prompt order);
//! 5. each pixel takes the smallest kept mask that contains it (the earlier number on a tie), or none.
//!
//! The decoder is a parameter ([`Candidate`] in, a function), so the same steps run on the real model and on the fake of the tests.
//! Every comparison is on integers or on an `f32` against a constant, and the prompts' results are gathered in prompt order, so the
//! map is the same on any number of threads. Each decode runs on one thread and the prompts run side by side.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use rayon::prelude::*;
use ym_color::mask_element::ObjectMap;
use ym_ml::sam2::{self, LOW_RES_PX};

use super::RenderError;

/// The points of the grid on each side: **12 x 12 = 144 prompts**. The plan started at 16 x 16 and said that if the objects took more
/// than 6 s per photo the grid drops to 12 x 12 (`docs/34` section 5.10.1, step 8, decision 86): RG-23 measured over 6 s (the encoder
/// and 256 decodes, 4 threads, Linux), so the rule fired and this is it.
pub const GRID: usize = 12;
/// A candidate is kept when its predicted IoU is at least this.
pub const IOU_MIN: f32 = 0.8;
/// A candidate is kept when the stability of its logits is at least this.
pub const STABILITY_MIN: f32 = 0.95;
/// A mask that covers less than this share of the analysis picture is dropped.
pub const MIN_AREA: f64 = 0.001;
/// A mask whose IoU with an earlier kept mask is at least this is dropped.
pub const DUPLICATE_IOU: f64 = 0.7;

/// What the decoder said for one prompt: the best candidate's 256 x 256 logits (clamped to +-32), its predicted IoU and the object
/// score.
#[derive(Debug, Clone)]
pub struct Candidate {
    /// The best candidate's logits, `256 * 256`, row-major.
    pub logits: Vec<f32>,
    /// Its predicted IoU.
    pub iou: f32,
    /// The object score logit.
    pub object_score: f32,
}

/// What one prompt gave: its mask, or nothing, or an error.
type PromptResult = Result<Option<Mask>, RenderError>;

/// A kept mask: a bit for each pixel of the analysis picture, and how many are set.
struct Mask {
    words: Vec<u64>,
    area: usize,
}

impl Mask {
    fn has(&self, p: usize) -> bool {
        self.words[p / 64] >> (p % 64) & 1 != 0
    }
}

fn lock_slot<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The prompt `k` of the grid, in prompt order: `((i + 0.5) / GRID, (j + 0.5) / GRID)` with `i` along the row, `j` down the rows.
#[must_use]
pub fn prompt_point(k: usize) -> (f32, f32) {
    let (j, i) = (k / GRID, k % GRID);
    (
        (i as f32 + 0.5) / GRID as f32,
        (j as f32 + 0.5) / GRID as f32,
    )
}

/// Where the time of a map went, for the evaluation and the timing test (`docs/34` section 5.10.1, step 8). The per-prompt sums are
/// added over every worker, so they can exceed the wall time of the prompts.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MapTimes {
    /// The wall time of all prompts (decode, keep tests, resize and binarise), in ms.
    pub prompts_wall_ms: f64,
    /// The decoder calls, summed over the prompts, in ms.
    pub decode_sum_ms: f64,
    /// The cheap keep tests (IoU, object score, stability), summed, in ms.
    pub keep_sum_ms: f64,
    /// The resize to the analysis picture and the binarise of the candidates that passed the keep tests, summed, in ms.
    pub resize_sum_ms: f64,
    /// The duplicate rule over the prompts in order, in ms.
    pub duplicates_ms: f64,
    /// The smallest-mask-wins assignment of every pixel, in ms.
    pub assign_ms: f64,
    /// The prompts whose candidate passed the keep tests.
    pub passed: usize,
    /// The masks kept after the duplicate rule.
    pub kept: usize,
}

/// Nanoseconds added from several threads.
#[derive(Default)]
struct Clock(AtomicU64);

impl Clock {
    fn add(&self, since: Instant) {
        let ns = u64::try_from(since.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.0.fetch_add(ns, Ordering::Relaxed);
    }

    fn ms(&self) -> f64 {
        self.0.load(Ordering::Relaxed) as f64 / 1e6
    }
}

/// One prompt's mask, or `None` when its candidate fails the keep rule or is too small (steps 2 and 3). The cheap tests come first and
/// the resize only for a candidate that passed them; `keep` and `resize` take the time of each.
fn mask_of(
    candidate: &Candidate,
    (w, h): (usize, usize),
    keep: &Clock,
    resize: &Clock,
    passed: &AtomicU64,
) -> Option<Mask> {
    let t = Instant::now();
    let keeps = !(candidate.iou.partial_cmp(&IOU_MIN) == Some(std::cmp::Ordering::Less)
        || candidate.iou.is_nan()
        || candidate.object_score.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
        || sam2::stability(&candidate.logits) < STABILITY_MIN);
    keep.add(t);
    if !keeps {
        return None;
    }
    passed.fetch_add(1, Ordering::Relaxed);
    let t = Instant::now();
    let resized = sam2::resize_logits(&candidate.logits, w, h);
    let mut words = vec![0u64; (w * h).div_ceil(64)];
    let mut area = 0usize;
    for (p, &v) in resized.iter().enumerate() {
        if v > 0.0 {
            words[p / 64] |= 1 << (p % 64);
            area += 1;
        }
    }
    resize.add(t);
    (area as f64 >= MIN_AREA * (w * h) as f64 && area > 0).then_some(Mask { words, area })
}

/// The IoU of two masks of the same size.
fn iou(a: &Mask, b: &Mask) -> f64 {
    let inter: usize = a
        .words
        .iter()
        .zip(&b.words)
        .map(|(x, y)| (x & y).count_ones() as usize)
        .sum();
    let union = a.area + b.area - inter;
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

/// The object map of a `width x height` analysis picture from the decoder `decode`, which is given a prompt's point and answers its
/// best candidate (`None`: nothing there, or the decoder failed for that prompt). `cancel` is asked before each prompt.
///
/// # Errors
///
/// [`RenderError::Cancelled`] when `cancel` says so; the first error of `decode`, by prompt order.
pub fn make_object_map(
    size: (usize, usize),
    decode: &(dyn Fn(f32, f32) -> Result<Option<Candidate>, RenderError> + Sync),
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<ObjectMap, RenderError> {
    make_object_map_timed(size, decode, cancel).map(|(map, _)| map)
}

/// [`make_object_map`] with the time of each step ([`MapTimes`]). The map does not depend on the clocks.
///
/// # Errors
///
/// As [`make_object_map`].
pub fn make_object_map_timed(
    (width, height): (usize, usize),
    decode: &(dyn Fn(f32, f32) -> Result<Option<Candidate>, RenderError> + Sync),
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<(ObjectMap, MapTimes), RenderError> {
    assert!(width > 0 && height > 0, "a picture to map");
    assert_eq!(LOW_RES_PX * LOW_RES_PX, 65_536, "the decoder's logits");
    let (decode_clock, keep_clock, resize_clock) =
        (Clock::default(), Clock::default(), Clock::default());
    let passed = AtomicU64::new(0);
    // The prompts side by side, a decode on one thread each (a worker of its own with a pool of one, so everything the decoder
    // parallelises runs in the same order on that thread: the same bits), the results kept by prompt number. A decode on one thread
    // takes longer than on four, but four decodes at once finish sooner than one after the other on four threads (`docs/34` section
    // 5.10.7 has the numbers).
    let t = Instant::now();
    let total = GRID * GRID;
    let slots: Vec<Mutex<Option<PromptResult>>> = (0..total).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let workers = rayon::current_num_threads().clamp(1, total);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().ok();
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= total {
                        break;
                    }
                    let one = || -> PromptResult {
                        if cancel() {
                            return Err(RenderError::Cancelled);
                        }
                        let (x, y) = prompt_point(k);
                        let t = Instant::now();
                        let decoded = decode(x, y)?;
                        decode_clock.add(t);
                        Ok(decoded.and_then(|c| {
                            mask_of(&c, (width, height), &keep_clock, &resize_clock, &passed)
                        }))
                    };
                    let made = match &pool {
                        Some(pool) => pool.install(one),
                        None => one(),
                    };
                    *lock_slot(&slots[k]) = Some(made);
                }
            });
        }
    });
    let prompts_wall = t.elapsed().as_secs_f64() * 1e3;
    let masks: Vec<PromptResult> = slots
        .into_iter()
        .map(|m| {
            m.into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .unwrap_or(Err(RenderError::Cancelled))
        })
        .collect();
    // Duplicates, in prompt order: against the masks kept before this one.
    let t = Instant::now();
    let mut kept: Vec<Mask> = Vec::new();
    for m in masks {
        let Some(m) = m? else { continue };
        if kept.iter().any(|k| iou(k, &m) >= DUPLICATE_IOU) {
            continue;
        }
        kept.push(m);
    }
    let duplicates = t.elapsed().as_secs_f64() * 1e3;
    // Each pixel takes the smallest kept mask that contains it (fewest pixels; the earlier number on a tie). The number is the mask's
    // place in prompt order, from 1.
    let t = Instant::now();
    let mut order: Vec<usize> = (0..kept.len()).collect();
    order.sort_by_key(|&i| (kept[i].area, i));
    let mut ids = vec![0u16; width * height];
    ids.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        for (x, id) in row.iter_mut().enumerate() {
            let p = y * width + x;
            if let Some(&i) = order.iter().find(|&&i| kept[i].has(p)) {
                // At most 144 prompts, so the number fits.
                *id = (i + 1) as u16;
            }
        }
    });
    let times = MapTimes {
        prompts_wall_ms: prompts_wall,
        decode_sum_ms: decode_clock.ms(),
        keep_sum_ms: keep_clock.ms(),
        resize_sum_ms: resize_clock.ms(),
        duplicates_ms: duplicates,
        assign_ms: t.elapsed().as_secs_f64() * 1e3,
        passed: passed.load(Ordering::Relaxed) as usize,
        kept: kept.len(),
    };
    Ok((ObjectMap { width, height, ids }, times))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Logits that are `+inside` where `f(u, v)` (the position as a fraction of the picture) says so and `-inside` elsewhere.
    fn shape(f: impl Fn(f32, f32) -> bool, inside: f32) -> Vec<f32> {
        (0..LOW_RES_PX * LOW_RES_PX)
            .map(|p| {
                let (x, y) = (p % LOW_RES_PX, p / LOW_RES_PX);
                let (u, v) = (
                    (x as f32 + 0.5) / LOW_RES_PX as f32,
                    (y as f32 + 0.5) / LOW_RES_PX as f32,
                );
                if f(u, v) { inside } else { -inside }
            })
            .collect()
    }

    fn cand(logits: Vec<f32>) -> Candidate {
        Candidate {
            logits,
            iou: 0.9,
            object_score: 1.0,
        }
    }

    fn run(size: (usize, usize), f: impl Fn(f32, f32) -> Option<Candidate> + Sync) -> ObjectMap {
        make_object_map(size, &|x, y| Ok(f(x, y)), &|| false).expect("a map")
    }

    #[test]
    fn the_prompts_are_the_cell_centres_row_by_row() {
        let g = GRID as f32;
        assert_eq!(prompt_point(0), (0.5 / g, 0.5 / g));
        assert_eq!(prompt_point(1), (1.5 / g, 0.5 / g));
        assert_eq!(prompt_point(GRID), (0.5 / g, 1.5 / g));
        assert_eq!(
            prompt_point(GRID * GRID - 1),
            ((g - 0.5) / g, (g - 0.5) / g)
        );
    }

    #[test]
    fn the_smallest_mask_wins_and_a_pixel_in_none_is_zero() {
        // A big square (prompts in it find it) with a small square inside (prompts in that find it): the big one is the rest.
        let big = |u: f32, v: f32| (0.1..0.9).contains(&u) && (0.1..0.9).contains(&v);
        let small = |u: f32, v: f32| (0.4..0.6).contains(&u) && (0.4..0.6).contains(&v);
        let map = run((64, 48), |x, y| {
            if small(x, y) {
                Some(cand(shape(small, 8.0)))
            } else if big(x, y) {
                Some(cand(shape(big, 8.0)))
            } else {
                None
            }
        });
        let at = |u: f64, v: f64| map.at([u, v]);
        let (inner, ring, outside) = (at(0.5, 0.5), at(0.2, 0.2), at(0.02, 0.02));
        assert_eq!(outside, 0);
        assert!(inner != 0 && ring != 0 && inner != ring, "{inner} {ring}");
        // Numbered in prompt order: the big square's first prompt (row 1, column 1) comes before the small one's.
        assert!(ring < inner, "{ring} {inner}");
        assert_eq!(map.count(), 2);
    }

    #[test]
    fn a_duplicate_of_an_earlier_mask_is_dropped_and_a_different_one_is_kept() {
        // Prompts in the left half find mask A; prompts in the right half find B, which is A shifted by a sixteenth (IoU high).
        let a = |u: f32, _| u < 0.55;
        let b = |u: f32, _| u < 0.6;
        let map = run((32, 32), |x, _| {
            Some(cand(shape(if x < 0.5 { a } else { b }, 8.0)))
        });
        assert_eq!(map.count(), 1, "B is a duplicate of A");
        // A mask whose IoU with the first is under 0.7 stays.
        let c = |u: f32, _| u > 0.3;
        let map = run((32, 32), |x, _| {
            Some(cand(shape(if x < 0.5 { a } else { c }, 8.0)))
        });
        assert_eq!(map.count(), 2);
    }

    #[test]
    fn a_mask_under_a_tenth_of_a_percent_is_dropped() {
        let tiny = |u: f32, v: f32| (u - 0.5).hypot(v - 0.5) < 0.012;
        let map = run((100, 100), |x, y| {
            tiny(x, y).then(|| cand(shape(tiny, 8.0)))
        });
        // The prompts at cell centres are not inside it at all; build the case where they are.
        assert_eq!(map.count(), 0);
        let hit = run((100, 100), |_, _| Some(cand(shape(tiny, 8.0))));
        assert_eq!(hit.count(), 0, "0.045 % of the picture");
        let bigger = |u: f32, v: f32| (u - 0.5).hypot(v - 0.5) < 0.03;
        let hit = run((100, 100), |_, _| Some(cand(shape(bigger, 8.0))));
        assert_eq!(hit.count(), 1, "0.28 % of the picture");
    }

    #[test]
    fn the_keep_rule_reads_the_iou_the_object_score_and_the_stability() {
        let half = |u: f32, _| u < 0.5;
        let good = |_x: f32, _y: f32| Some(cand(shape(half, 8.0)));
        assert_eq!(run((32, 32), good).count(), 1);
        let low_iou = run((32, 32), |x, y| {
            good(x, y).map(|c| Candidate { iou: 0.79, ..c })
        });
        assert_eq!(low_iou.count(), 0);
        let edge_iou = run((32, 32), |x, y| {
            good(x, y).map(|c| Candidate { iou: 0.8, ..c })
        });
        assert_eq!(edge_iou.count(), 1, "at least 0.8");
        let no_object = run((32, 32), |x, y| {
            good(x, y).map(|c| Candidate {
                object_score: 0.0,
                ..c
            })
        });
        assert_eq!(no_object.count(), 0, "the object score must be above 0");
        // Stability: a mask whose logits sit inside the band of 0.05 around 0 for a fifth of its area is under 0.95.
        let unstable = |u: f32, _| {
            if u < 0.4 {
                8.0
            } else if u < 0.6 {
                0.0
            } else {
                -8.0
            }
        };
        let logits: Vec<f32> = (0..LOW_RES_PX * LOW_RES_PX)
            .map(|p| unstable((p % LOW_RES_PX) as f32 / LOW_RES_PX as f32, 0.0))
            .collect();
        assert!(sam2::stability(&logits) < STABILITY_MIN);
        assert_eq!(run((32, 32), |_, _| Some(cand(logits.clone()))).count(), 0);
    }

    #[test]
    fn the_map_is_the_same_on_one_two_and_eight_threads_and_on_a_second_run() {
        let a = |u: f32, v: f32| (u - 0.3).hypot(v - 0.4) < 0.25;
        let b = |u: f32, v: f32| (u - 0.7).hypot(v - 0.6) < 0.2;
        let c = |u: f32, v: f32| (u - 0.7).hypot(v - 0.6) < 0.08;
        let decoder = move |x: f32, y: f32| {
            if c(x, y) {
                Some(cand(shape(c, 8.0)))
            } else if b(x, y) {
                Some(cand(shape(b, 8.0)))
            } else if a(x, y) {
                Some(cand(shape(a, 8.0)))
            } else {
                None
            }
        };
        let make = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("a pool")
                .install(|| run((96, 64), decoder))
        };
        let one = make(1);
        assert!(one.count() >= 3);
        for threads in [2, 8, 8] {
            assert_eq!(make(threads), one, "{threads} threads");
        }
    }

    #[test]
    fn a_cancelled_map_stops() {
        let r = make_object_map((8, 8), &|_, _| Ok(None), &|| true);
        assert!(matches!(r, Err(RenderError::Cancelled)));
    }
}
