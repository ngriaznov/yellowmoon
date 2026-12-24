//! Gate RF-G1 for the compressed modes: every sample of every compressed RAF against `LibRaw`
//! (`docs/39-fuji-raf.md` section 6). No RAF is committed, so this runs only when the files are
//! there and says so otherwise:
//!
//! ```text
//! python3 -I tools/oracle/raf_reference.py REF_DIR RAF_DIR/*.RAF
//! YM_RAF_DIR=RAF_DIR YM_RAF_REF=REF_DIR cargo test -p ym-raw --test raf_codec_files -- --nocapture
//! ```

mod raf_strip;

use std::path::PathBuf;

use ym_raw::raf::codec::decode;

#[test]
fn every_compressed_file_equals_libraw() {
    let dirs = (
        std::env::var_os("YM_RAF_DIR"),
        std::env::var_os("YM_RAF_REF"),
    );
    let (Some(files), Some(references)) = dirs else {
        eprintln!("skipped: set YM_RAF_DIR and YM_RAF_REF to compare with LibRaw");
        return;
    };
    let mut paths: Vec<PathBuf> = std::fs::read_dir(files)
        .expect("YM_RAF_DIR")
        .map(|entry| entry.expect("a directory entry").path())
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("raf")))
        .collect();
    paths.sort();

    let mut compared = 0;
    let mut wrong = Vec::new();
    for path in paths {
        let file = std::fs::read(&path).expect("a RAF");
        let Some((strip, params)) = raf_strip::strip_of(&file) else {
            continue;
        };
        let name = path.file_stem().expect("a name").to_string_lossy();
        let reference = PathBuf::from(&references).join(format!("{name}.u16"));
        let reference =
            std::fs::read(&reference).unwrap_or_else(|e| panic!("{}: {e}", reference.display()));
        let plane = decode(strip, &params).unwrap_or_else(|e| panic!("{name}: {:?}", e.detail()));
        assert_eq!(
            reference.len(),
            plane.data.len() * 2,
            "{name}: another size"
        );
        let differences = plane
            .data
            .iter()
            .zip(reference.as_chunks::<2>().0)
            .filter(|&(&ours, &theirs)| ours != u16::from_le_bytes(theirs))
            .count();
        println!(
            "{name}: {} x {}, {} bits, {}, {}: {} samples, {differences} differences",
            params.width,
            params.height,
            params.bits,
            if params.lossless { "lossless" } else { "lossy" },
            if matches!(params.mosaic, ym_raw::raf::codec::CodecMosaic::XTrans(_)) {
                "X-Trans"
            } else {
                "Bayer"
            },
            plane.data.len(),
        );
        if differences != 0 {
            wrong.push(name.into_owned());
        }
        compared += 1;
    }
    assert!(compared > 0, "no compressed RAF in YM_RAF_DIR");
    assert!(wrong.is_empty(), "differences in {wrong:?}");
}
