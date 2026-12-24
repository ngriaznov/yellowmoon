//! The RAF reader on real public files, when they are there (`docs/39-fuji-raf.md`, RF-02). Set
//! `YM_RAF_DIR` to a folder of `.RAF` files, or put them in `testdata/raf/`; without any, the test
//! says so and passes. The comparison with LibRaw is `tools/oracle/raf_compare.py`, with rawler
//! `cargo run -p oracle --release --example raf_rawler`.

use std::path::PathBuf;

use ym_raw::decode::decode;
use ym_raw::error::{RafRefusal, RawError};
use ym_raw::metadata::probe;
use ym_raw::raf::RafCompression;

fn files() -> Vec<PathBuf> {
    let dir = std::env::var_os("YM_RAF_DIR").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/raf"),
        PathBuf::from,
    );
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| {
            path.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("raf"))
        })
        .collect();
    files.sort();
    files
}

#[test]
fn real_files_probe_and_the_uncompressed_ones_decode() {
    let files = files();
    if files.is_empty() {
        eprintln!("skipped: no RAF files (set YM_RAF_DIR)");
        return;
    }
    for path in files {
        let name = path.display();
        let meta = probe(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        let info = meta.raf.as_deref().expect("a RAF");
        assert!(info.crop.fits_in(meta.width, meta.height), "{name}");
        assert!(meta.wb_as_shot.is_some(), "{name}");
        assert!(meta.preview.is_some(), "{name}");
        match (info.compression, decode(&path)) {
            (RafCompression::Uncompressed, Ok(image)) => {
                let plane = image.data.as_u16().expect("u16");
                assert_eq!(
                    (plane.width, plane.height),
                    (meta.width as usize, meta.height as usize)
                );
                let top = plane.data.iter().copied().max().unwrap_or(0);
                assert!(u32::from(top) <= info.white, "{name}: {top} above white");
            }
            (RafCompression::Uncompressed, Err(e)) => panic!("{name}: {e}"),
            // RF-03 replaces this arm with a decode.
            (_, result) => assert!(
                matches!(result, Err(RawError::Raf(RafRefusal::CompressedNotYet))),
                "{name}"
            ),
        }
    }
}
