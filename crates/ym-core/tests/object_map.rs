//! The object map of a photo (`docs/34-reference-grade.md` section 5.10.1, RG-23) on the real SAM 2.1 weights: the same bits on 1, 2
//! and 8 threads and on a second run, and the time per photo on 4 threads (steps 1 to 6 of the section, with the encoder).
//!
//! These tests need the shipped weights (`data/models/sam2/`, fetched by `tools/fetch/sam2.sh`) and say so and pass without them; the
//! synthetic layers of the same rules (smallest mask wins, the duplicate rule, the 0.1 % rule, the stability test, the threads) run
//! without weights in `ym_core::pipeline::object_map`'s own tests and in `reference_fit.rs` through the fake object model.

mod common;

use std::time::Instant;

use common::data_root;
use ym_color::mask_element::ObjectMap;
use ym_core::pipeline::object_map::{Candidate, GRID, IOU_MIN, MapTimes, make_object_map_timed};
use ym_ml::sam2::{Picture, Prompt, Sam2, WEIGHTS_FILE};

/// A picture of three coloured objects (a disc, a bar and a small square) on a graded background, 1024 x 683, 8 bits.
fn picture() -> (usize, usize, Vec<u8>) {
    let (w, h) = (1024usize, 683usize);
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let (u, v) = (x as f64 / w as f64, y as f64 / h as f64);
            let mut c = [60.0 + 70.0 * u, 90.0 + 60.0 * v, 120.0 + 40.0 * (1.0 - u)];
            if (u - 0.32).hypot((v - 0.5) * 0.667) < 0.17 {
                c = [200.0, 60.0, 50.0];
            }
            if (0.55..0.9).contains(&u) && (0.18..0.34).contains(&v) {
                c = [240.0, 220.0, 70.0];
            }
            if (0.62..0.7).contains(&u) && (0.62..0.74).contains(&v) {
                c = [30.0, 140.0, 60.0];
            }
            let o = 3 * (y * w + x);
            for k in 0..3 {
                rgb[o + k] = c[k].clamp(0.0, 255.0) as u8;
            }
        }
    }
    (w, h, rgb)
}

fn map_on(sam: &Sam2, threads: usize) -> (ObjectMap, f64, f64, MapTimes) {
    let (w, h, rgb) = picture();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("a pool");
    pool.install(|| {
        let t0 = Instant::now();
        let features = sam
            .encode(&Picture::new(w, h, &rgb).expect("a picture"))
            .expect("the encoder");
        let encode_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        sam.prepare_decodes(&features);
        let (map, times) = make_object_map_timed(
            ym_core::pipeline::thumbs::thumbnail_size((w, h), 512),
            &|x, y| {
                let d = sam
                    .decode_candidates_unless_refused(&features, &Prompt::click(x, y), IOU_MIN)
                    .expect("the decoder");
                Ok(d.map(|d| Candidate {
                    logits: d.low_res_logits().to_vec(),
                    iou: d.chosen_iou(),
                    object_score: d.object_score,
                }))
            },
            &|| false,
        )
        .expect("a map");
        (map, encode_ms, t1.elapsed().as_secs_f64() * 1e3, times)
    })
}

/// One decode alone, in ms, on `threads` threads: the median of five after one to warm up (the image's shared part is made by the
/// first decode and is not in the number).
fn one_decode_ms(sam: &Sam2, threads: usize) -> f64 {
    let (w, h, rgb) = picture();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("a pool");
    pool.install(|| {
        let features = sam
            .encode(&Picture::new(w, h, &rgb).expect("a picture"))
            .expect("the encoder");
        sam.prepare_decodes(&features);
        let prompt = Prompt::click(0.32, 0.5);
        let mut times: Vec<f64> = (0..6)
            .map(|_| {
                let t = Instant::now();
                sam.decode_candidates_unless_refused(&features, &prompt, IOU_MIN)
                    .expect("a decode");
                t.elapsed().as_secs_f64() * 1e3
            })
            .skip(1)
            .collect();
        times.sort_by(f64::total_cmp);
        times[2]
    })
}

#[test]
fn the_real_model_gives_one_map_on_1_2_and_8_threads_and_on_a_second_run() {
    let dir = data_root().join("models").join("sam2");
    if !dir.join(WEIGHTS_FILE).is_file() {
        eprintln!("[object map] data/models/sam2 is absent: skipped");
        return;
    }
    let sam = Sam2::load(&dir).expect("the weights load and match SHA256SUMS");
    let (first, ..) = map_on(&sam, 1);
    assert!(first.count() >= 2, "objects found: {:?}", first);
    assert_eq!((GRID, first.width), (12, 512));
    for threads in [2, 8, 8] {
        let (again, ..) = map_on(&sam, threads);
        assert_eq!(again, first, "{threads} threads");
    }
}

/// The time of the object map of one photo on 4 threads, with the encoder and where it goes, and of one decode alone: a timing, run by
/// hand: `cargo test -p ym-core --release --test object_map -- --ignored --nocapture`. On the Mac, through the workflow `mac-gpu`
/// (Actions, "Run workflow"): `tests` = `-p ym-core --test object_map` and `filter` = `--ignored` (the workflow passes the filter as
/// one quoted word after `--test-threads=1 --nocapture`, so `--ignored` reaches the test harness as a flag, with no name filter, and
/// the target's one ignored test runs; a name such as `takes_this_long` in the filter would find the test ignored and run nothing).
/// The dispatch fetches the SAM 2.1 weights first (`tools/fetch/sam2.sh`); without them this test says so and passes. The rule of
/// `docs/34` section 5.10.1, step 8 (more than 6 s a photo and the grid drops to 12 x 12) **fired** at RG-23 and the grid is 12 x 12;
/// the time is still over 6 s (`docs/STATUS.md` has the numbers), so this reports it and does not assert a limit the plan has no further
/// step for.
#[test]
#[ignore = "a timing: run by hand on a quiet machine"]
fn the_object_map_of_a_photo_takes_this_long_on_4_threads() {
    let dir = data_root().join("models").join("sam2");
    if !dir.join(WEIGHTS_FILE).is_file() {
        eprintln!("[object map] data/models/sam2 is absent: skipped");
        return;
    }
    let sam = Sam2::load(&dir).expect("the weights load");
    println!(
        "ONE DECODE alone: {:.0} ms on 1 thread, {:.0} ms on 4 threads (median of five)",
        one_decode_ms(&sam, 1),
        one_decode_ms(&sam, 4)
    );
    let (_, warm_encode, warm_map, _) = map_on(&sam, 4);
    println!("OBJECT MAP warm-up run: encoder {warm_encode:.0} ms, map {warm_map:.0} ms");
    let (map, encode_ms, map_ms, t) = map_on(&sam, 4);
    println!(
        "OBJECT MAP TIME 4 threads: encoder {encode_ms:.0} ms, {} decodes and the map {map_ms:.0} ms, total {:.2} s, {} objects",
        GRID * GRID,
        (encode_ms + map_ms) / 1e3,
        map.count()
    );
    println!(
        "OBJECT MAP BREAKDOWN: prompts wall {:.0} ms (decode sum {:.0} ms over the workers, keep tests {:.1} ms, resize and binarise {:.1} ms), duplicates {:.1} ms, assignment {:.1} ms; {} candidates passed the keep rule, {} masks kept",
        t.prompts_wall_ms,
        t.decode_sum_ms,
        t.keep_sum_ms,
        t.resize_sum_ms,
        t.duplicates_ms,
        t.assign_ms,
        t.passed,
        t.kept
    );
    assert!(map.count() >= 1);
}

#[test]
fn a_prompt_the_keep_rule_refuses_is_not_upscaled_and_the_others_are_unchanged() {
    let dir = data_root().join("models").join("sam2");
    if !dir.join(WEIGHTS_FILE).is_file() {
        eprintln!("[object map] data/models/sam2 is absent: skipped");
        return;
    }
    let sam = Sam2::load(&dir).expect("the weights load");
    // A small picture and a few prompts keep the test short (the encoder takes the time).
    let (w, h, rgb) = picture();
    let features = sam
        .encode(&Picture::new(w, h, &rgb).expect("a picture"))
        .expect("the encoder");
    let mut refused = 0;
    // The rule's own threshold and two higher ones, so that some prompts are refused whatever the picture says.
    for iou_min in [IOU_MIN, 0.95, 0.99] {
        for (x, y) in [
            (0.1f32, 0.1f32),
            (0.32, 0.5),
            (0.7, 0.26),
            (0.66, 0.68),
            (0.9, 0.9),
        ] {
            let prompt = Prompt::click(x, y);
            let full = sam.decode_candidates(&features, &prompt).expect("a decode");
            let gated = sam
                .decode_candidates_unless_refused(&features, &prompt, iou_min)
                .expect("a gated decode");
            let kept = full.chosen_iou() >= iou_min && full.object_score > 0.0;
            match gated {
                Some(g) => {
                    assert!(
                        kept,
                        "({x}, {y}) at {iou_min}: refused by the rule, not by the gate"
                    );
                    let bits = |d: &ym_ml::sam2::Decoded| -> Vec<u32> {
                        d.low_res_logits().iter().map(|v| v.to_bits()).collect()
                    };
                    assert_eq!(bits(&g), bits(&full), "({x}, {y}) logits");
                    assert_eq!(g.chosen_iou().to_bits(), full.chosen_iou().to_bits());
                    assert_eq!(g.object_score.to_bits(), full.object_score.to_bits());
                }
                None => {
                    assert!(
                        !kept,
                        "({x}, {y}) at {iou_min}: kept by the rule, refused by the gate"
                    );
                    refused += 1;
                }
            }
        }
    }
    println!("[object map] {refused} of 15 decodes refused before the upscaling");
}
