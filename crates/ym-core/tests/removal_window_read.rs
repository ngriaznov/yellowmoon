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

// ---- the raw group of a pass (OR-07c) ------------------------------------------------------------------------------------------------

use serde_json::json;
use ym_core::settings::DevelopSettings;

/// The photo with a Removal node after Main and `n` Spot removals (small enough for Heal) spread over the middle of the frame.
fn with_spots(src: &PhotoSource, n: usize) -> PhotoSource {
    let removals: Vec<_> = (0..n)
        .map(|i| {
            let (col, row) = ((i % 5) as f64, (i / 5) as f64);
            json!({ "id": i + 1, "select": { "kind": "spot",
                "center": [0.3 + 0.1 * col, 0.4 + 0.2 * row], "radius": 0.0015 } })
        })
        .collect();
    let doc = json!({ "nodes": { "items": [ { "id": 1 },
        { "id": 2, "kind": "removal", "pos": [2.0, 0.0], "removals": removals } ],
        "links": [
            { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
            { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
            { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } } ] } });
    src.with_settings(
        serde_json::from_value::<DevelopSettings>(doc)
            .expect("a document")
            .validated()
            .expect("a valid graph")
            .0,
    )
}

/// One pass over 1, 3 and 10 removals of a 24 MP raw: the seconds and the raw groups it made (`docs/37` section 15, OR-07c).
/// `YELLOWMOON_REMOVAL_RAWS=<folder> cargo test -p ym-core --release --test removal_window_read passes -- --nocapture`
#[test]
fn a_pass_reads_the_raw_group_once_whatever_the_number_of_removals() {
    let all = raws();
    let Some((len, path)) = all
        .iter()
        .find(|(n, _)| (24_000_000..27_000_000).contains(n))
        .or_else(|| all.first())
    else {
        eprintln!("removal_window_read: no raws, skipped");
        return;
    };
    let r = Renderer::neutral_only().expect("render thread");
    let src = develop(path);
    r.navigate(src.id);
    let name = path
        .file_name()
        .expect("name")
        .to_string_lossy()
        .into_owned();
    for n in [1usize, 3, 10] {
        let with = with_spots(&src, n);
        // The analysis reader keeps the photo's prepared chain between passes (`docs/37` section 15, OR-F1); each pass here is
        // counted cold, as the first pass of a photo is.
        r.release_analysis_caches();
        let (reads0, groups0) = (
            r.removal_window_reads(src.id),
            r.removal_group_reads(src.id),
        );
        let t = Instant::now();
        let set = r
            .removals_export(&with, &CancelToken::new())
            .expect("the pass");
        let secs = t.elapsed().as_secs_f64();
        let (reads, groups) = (
            r.removal_window_reads(src.id) - reads0,
            r.removal_group_reads(src.id) - groups0,
        );
        eprintln!(
            "removal_window_read: {name} ({:.1} MB): {n} removals: {secs:.1} s, {reads} window reads, {groups} raw groups made",
            *len as f64 / 1e6
        );
        assert!(set.views.iter().all(|v| v.analysis.is_some()), "{n}");
        assert_eq!(
            groups, 1,
            "{n} removals made {groups} raw groups in one pass"
        );
    }
}
