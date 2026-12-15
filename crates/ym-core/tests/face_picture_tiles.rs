//! The face picture is the final frame of a photo whose long edge is under 5,600 px read from the full-resolution raw group
//! (`thumbnail_scale`: a reduced group only when the photo is at least twice the picture's 1,400 px after the reduction), so
//! it makes every 512 px tile of the photo on the CPU. The tiles are made side by side (`Job::make_cpu_tiles`); these tests pin
//! that the picture is the same bytes as when they were made one after the other, and the same on one thread and on many.
//!
//! `FACE_PICTURE_DIGEST_ONE_TILE_AT_A_TIME` below is the digest the picture had before the tiles were made side by side (the tile-by-tile
//! code of 0.2.10-beta.1); the picture's bytes are not to move, so it is not to move.
//!
//! The timing guard `the_tiles_are_made_side_by_side` is ignored (it needs cores): run it with
//! `cargo test -p ym-core --release --test face_picture_tiles -- --ignored --nocapture`.
mod common;

use std::time::Instant;

use common::*;
use ym_core::pipeline::{PhotoSource, Renderer};
use ym_gpu::queue::CancelToken;

const MODEL: &str = "ILCE-7RM4";
const PROFILE: &str = "sony-ilce-7rm4";

/// The digest of the picture of `photo()` made one tile at a time.
const FACE_PICTURE_DIGEST_ONE_TILE_AT_A_TIME: u64 = 0x6b2d_2a1d_c564_06a0;

/// A 1,800 x 1,200 photo (4 x 3 tiles of 512 px, the right and bottom ones partial) with noise, so that the denoise, the chroma
/// stages and the false-colour stage all work.
fn photo() -> Developed {
    let scene =
        Scene::new(1800, 1200, light(PROFILE, 5500.0), Layout::Patchwork, 0.4).noise(2e-4, 2e-6);
    Developed::new(&scene, MODEL)
}

fn digest(src: &PhotoSource) -> u64 {
    let r = Renderer::neutral_only().expect("render thread");
    r.face_picture_digest(src, &CancelToken::new())
        .expect("the face picture")
}

fn on_threads(n: usize, src: &PhotoSource) -> u64 {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .expect("a pool")
        .install(|| digest(src))
}

#[test]
fn the_picture_is_the_bytes_it_was_when_the_tiles_were_made_one_at_a_time() {
    let d = photo();
    let src = d.source();
    let got = digest(&src);
    println!("face picture digest {got:016x}");
    assert_eq!(got, FACE_PICTURE_DIGEST_ONE_TILE_AT_A_TIME);
}

#[test]
fn the_picture_is_the_same_bytes_on_one_thread_and_on_many() {
    let d = photo();
    let src = d.source();
    let one = on_threads(1, &src);
    assert_eq!(one, on_threads(2, &src));
    assert_eq!(one, on_threads(7, &src));
    // A pool built as the face model's own (`FaceModel::run`): all the cores but one, at least one.
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    assert_eq!(one, on_threads(cores.saturating_sub(1).max(1), &src));
    // More workers than a batch holds tiles.
    assert_eq!(one, on_threads(16, &src));
    assert_eq!(one, digest(&src));
}

#[test]
#[ignore = "a measurement: needs cores"]
fn the_tiles_are_made_side_by_side() {
    let d = photo();
    let src = d.source();
    let time = |n: usize| {
        let t = Instant::now();
        let h = on_threads(n, &src);
        (t.elapsed().as_secs_f64(), h)
    };
    let (one, h1) = time(1);
    let (four, h4) = time(4);
    println!("face picture: 1 thread {one:.2} s, 4 threads {four:.2} s");
    assert_eq!(h1, h4);
    assert!(
        four < 0.75 * one,
        "four threads ({four:.2} s) are not faster than one ({one:.2} s)"
    );
}
