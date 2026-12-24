//! The RAF reader on real public files, when they are there (`docs/39-fuji-raf.md`, RF-02). Set
//! `YM_RAF_DIR` to a folder of `.RAF` files, or put them in `testdata/raf/`; without any, the test
//! says so and passes, unless `YM_REQUIRE_RAF` is set (the CI oracle job). The comparison with LibRaw is `tools/oracle/raf_compare.py`, with rawler
//! `cargo run -p oracle --release --example raf_rawler`.

use std::path::PathBuf;

use ym_raw::decode::decode;
use ym_raw::metadata::probe;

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
fn real_files_probe_and_decode() {
    let files = files();
    if files.is_empty() {
        assert!(
            std::env::var_os("YM_REQUIRE_RAF").is_none(),
            "YM_REQUIRE_RAF is set and there are no RAF files"
        );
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
        match decode(&path) {
            Ok(image) => {
                let plane = image.data.as_u16().expect("u16");
                assert_eq!(
                    (plane.width, plane.height),
                    (meta.width as usize, meta.height as usize)
                );
                let top = plane.data.iter().copied().max().unwrap_or(0);
                assert!(u32::from(top) <= info.white, "{name}: {top} above white");
            }
            Err(e) => panic!("{name}: {e}"),
        }
    }
}
