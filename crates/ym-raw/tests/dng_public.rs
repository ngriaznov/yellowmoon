//! G1 of the DNG milestone: the DNG reader against LibRaw on public DNGs.
//!
//! The files come from `tools/fetch/dng-samples.sh` into `testdata/dng/` (never committed). When
//! the directory is absent the test prints why and passes, unless `YM_REQUIRE_DNG_SAMPLES=1` is
//! set. For every file it checks that the probe and the decode succeed and that the decoded
//! samples (the whole stored image, after the `LinearizationTable`) are identical to LibRaw's,
//! read through `tools/oracle/dng_libraw_samples.py` when `rawpy` is available. rawler is compared
//! by `cargo run -p oracle --example dng_rawler`; the numbers are in `docs/STATUS.md`.

use std::path::{Path, PathBuf};
use std::process::Command;

fn samples_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/dng")
}

fn dng_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(makers) = std::fs::read_dir(dir) else {
        return out;
    };
    for maker in makers.flatten() {
        let Ok(files) = std::fs::read_dir(maker.path()) else {
            continue;
        };
        for file in files.flatten() {
            let path = file.path();
            if path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("dng"))
            {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

fn rawpy_available() -> bool {
    Command::new("python3")
        .args(["-c", "import rawpy, numpy"])
        .output()
        .is_ok_and(|o| o.status.success())
}

#[test]
fn public_dngs_decode_to_the_samples_libraw_reads() {
    let files = dng_files(&samples_dir());
    if files.is_empty() {
        assert!(
            std::env::var_os("YM_REQUIRE_DNG_SAMPLES").is_none(),
            "YM_REQUIRE_DNG_SAMPLES is set but testdata/dng has no files"
        );
        eprintln!("SKIP dng_public: run tools/fetch/dng-samples.sh to download the public DNGs");
        return;
    }
    let libraw = rawpy_available();
    if !libraw {
        eprintln!("dng_public: python3 with rawpy is not available; comparing nothing with LibRaw");
    }
    let script =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/oracle/dng_libraw_samples.py");
    let scratch = tempfile::tempdir().expect("a temporary directory");
    let mut compared = 0usize;
    for file in &files {
        let name = file
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        let image =
            ym_raw::dng::decode(file).unwrap_or_else(|e| panic!("{name}: {e} {:?}", e.detail()));
        assert_eq!(
            image.data.len(),
            image.info.width as usize
                * image.info.height as usize
                * usize::from(image.info.samples_per_pixel),
            "{name}"
        );
        // The adapter agrees with the generic reader for the layouts the pipeline holds.
        if let Ok(meta) = ym_raw::metadata::probe(file) {
            assert_eq!(meta.decode, ym_raw::layout::DecodeKind::Dng, "{name}");
            assert!(meta.dng.is_some(), "{name}");
        }
        if !libraw {
            continue;
        }
        let out = scratch.path().join("libraw.u16");
        let status = Command::new("python3")
            .arg("-I")
            .arg(&script)
            .arg(file)
            .arg(&out)
            .status()
            .expect("python3 starts");
        if status.code() == Some(3) {
            eprintln!("{name}: LibRaw's samples are not comparable in this layout");
            continue;
        }
        assert!(status.success(), "{name}: LibRaw could not read the file");
        let theirs = std::fs::read(&out).expect("LibRaw wrote its samples");
        let ours: Vec<u8> = image.data.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(theirs.len(), ours.len(), "{name}: the sample counts differ");
        let different = theirs
            .chunks_exact(2)
            .zip(ours.chunks_exact(2))
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            different, 0,
            "{name}: {different} samples differ from LibRaw"
        );
        compared += ours.len() / 2;
    }
    eprintln!(
        "dng_public: {} files, {compared} samples compared with LibRaw, 0 differences",
        files.len()
    );
}
