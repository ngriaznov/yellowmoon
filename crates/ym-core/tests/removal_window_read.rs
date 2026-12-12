//! The measurement of `docs/37` section 3.2 and OR-06: how long the first read of a full-resolution window of the analysis picture
//! takes on public sample raws, and a repeat. The raws are never in the repository: `tools/fetch/samples.sh` downloads them, and
//! `YELLOWMOON_REMOVAL_RAWS` names another folder of `.ARW` files. Skipped when there are none.
//!
//! `cargo test -p ym-core --release --test removal_window_read -- --nocapture`
mod common;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use ym_color::mask_raster::Area;
use ym_core::pipeline::{PhotoSource, Renderer};
use ym_core::session::{OpenOptions, Session, SessionEnv};
use ym_gpu::queue::CancelToken;

fn folder() -> PathBuf {
    std::env::var_os("YELLOWMOON_REMOVAL_RAWS").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/removal-fullres/raw"),
        PathBuf::from,
    )
}

/// The raws of the folder, smallest first.
fn raws() -> Vec<(u64, PathBuf)> {
    let mut v: Vec<(u64, PathBuf)> = std::fs::read_dir(folder())
        .map(|d| {
            d.filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("arw")))
                .filter_map(|p| Some((p.metadata().ok()?.len(), p)))
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

fn develop(path: &std::path::Path) -> PhotoSource {
    let env = SessionEnv::load(&common::data_root()).expect("data folder");
    let session = Session::new(env);
    let out = session.open(&[path.to_path_buf()], OpenOptions::default());
    assert!(session.wait_idle(Duration::from_secs(120)));
    let src = PhotoSource::from_session(&session, out.added[0]).expect("source");
    std::mem::forget(session); // the source reads from the session's photo for the length of the test
    src
}

#[test]
fn the_first_window_read_of_a_full_resolution_picture_is_timed() {
    let all = raws();
    if all.is_empty() {
        eprintln!(
            "removal_window_read: no raws in {}, skipped",
            folder().display()
        );
        return;
    }
    // A 24 MP file (the first of 24 to 26 MB) and the largest.
    let small = all
        .iter()
        .find(|(n, _)| (24_000_000..27_000_000).contains(n))
        .or_else(|| all.first());
    let big = all.last();
    let r = Renderer::neutral_only().expect("render thread");
    for (len, path) in [small, big].into_iter().flatten() {
        let name = path
            .file_name()
            .expect("name")
            .to_string_lossy()
            .into_owned();
        let src = develop(path);
        r.navigate(src.id);
        let cancel = CancelToken::new();
        let (w, h) = r.final_size(&src, &cancel).expect("size");
        let (aw, ah) = (1024.min(w), 1024.min(h));
        let area = Area {
            x: ((w - aw) / 2) as i64,
            y: ((h - ah) / 2) as i64,
            w: aw,
            h: ah,
        };
        let t = Instant::now();
        let (pic, guide) = r.removal_window(&src, area, &cancel).expect("first read");
        let first = t.elapsed();
        assert_eq!(guide.len(), aw * ah);
        let _ = pic;
        let other = Area {
            x: 0,
            y: 0,
            w: aw,
            h: ah,
        };
        let t = Instant::now();
        r.removal_window(&src, other, &cancel)
            .expect("second window");
        let second = t.elapsed();
        let t = Instant::now();
        r.removal_window(&src, area, &cancel).expect("repeat");
        let repeat = t.elapsed();
        eprintln!(
            "removal_window_read: {name} ({:.1} MB, {w} x {h}): first {aw}x{ah} window {:.2} s, another window {:.2} s, repeat {:.2} s",
            *len as f64 / 1e6,
            first.as_secs_f64(),
            second.as_secs_f64(),
            repeat.as_secs_f64(),
        );
    }
}
