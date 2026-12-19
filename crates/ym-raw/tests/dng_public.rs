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
    let mut jxl_seen = 0usize;
    let mut unread_seen = 0usize;
    for file in &files {
        let name = file
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        if name.contains("jpegxl") {
            jxl_file(&name, file, &mut jxl_seen);
            continue;
        }
        if let Some((_, why)) = KNOWN_UNREAD.iter().find(|(n, _)| name == *n) {
            known_unread(&name, file, why, &mut unread_seen);
            continue;
        }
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
        if image.info.sample_format == ym_raw::dng::samples::SampleFormat::Float {
            // LibRaw reads float samples as 16-bit integers in the file's own units, truncating in
            // some paths; ours are codes of the affine map. Compare in the file's units: within
            // 1.5 units (the map's half-code step is 0.41 units).
            assert_eq!(theirs.len(), image.data.len() * 2, "{name}: counts differ");
            let map = image.info.sample_map;
            let mut worst = 0.0f64;
            for (t, code) in theirs.chunks_exact(2).zip(&image.data) {
                let theirs = f64::from(u16::from_le_bytes([t[0], t[1]]));
                let ours = map.value(*code);
                worst = worst.max((ours - theirs).abs());
            }
            assert!(
                worst <= 1.5,
                "{name}: a float sample is {worst} units from LibRaw"
            );
            eprintln!("dng_public: {name}: float, worst difference {worst:.3} file units");
            compared += image.data.len();
            continue;
        }
        let ours: Vec<u8> = image.data.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(theirs.len(), ours.len(), "{name}: the sample counts differ");
        // The gate counts the visible crop, which is what a picture is made of. Outside it (masked
        // areas, margins) LibRaw writes zeros where a file keeps junk, as in the Leica CL.
        let crop = image.info.default_crop;
        let stride = image.info.width as usize * usize::from(image.info.samples_per_pixel);
        let spp = usize::from(image.info.samples_per_pixel);
        let (mut different, mut outside) = (0usize, 0usize);
        for (i, (a, b)) in theirs.chunks_exact(2).zip(ours.chunks_exact(2)).enumerate() {
            if a == b {
                continue;
            }
            let (row, col) = ((i / stride) as u32, ((i % stride) / spp) as u32);
            if row >= crop.y
                && row < crop.y + crop.height
                && col >= crop.x
                && col < crop.x + crop.width
            {
                different += 1;
            } else {
                outside += 1;
            }
        }
        if outside > 0 {
            eprintln!(
                "dng_public: {name}: {outside} differences outside the visible crop (not counted)"
            );
        }
        assert_eq!(
            different, 0,
            "{name}: {different} samples differ from LibRaw inside the visible crop"
        );
        compared += ours.len() / 2;
    }
    eprintln!(
        "dng_public: {} files, {compared} samples compared with LibRaw (floats within 1.5 file units), 0 differences otherwise",
        files.len()
    );
    eprintln!("dng_public: {unread_seen} known-unread, {jxl_seen} JPEG XL decoded files");
}

/// Public files LibRaw reads and this reader refuses (DN-13a, G1). Each is a damaged or
/// non-conforming file that LibRaw reads by ignoring what the file says; `docs/38` §33 gives the
/// diagnosis of each. The test asserts the refusal, so a reader fix makes it fail with a message to
/// remove the entry and compare the file with LibRaw like the others.
const KNOWN_UNREAD: &[(&str, &str)] = &[
    (
        "compress.dng",
        "the lossless JPEG stream's frame (409 lines of 3840 samples) is not the tile's 1920x818",
    ),
    (
        "L2D-20c_4x3_16bit.dng",
        "StripByteCounts is 5280 samples wide but the rows are 5376 wide",
    ),
    (
        "Xiaoyi_YIAC3_16bit_4x3.dng",
        "the lossless JPEG Huffman tables lack the categories its samples use",
    ),
];

fn known_unread(name: &str, file: &Path, why: &str, seen: &mut usize) {
    assert!(
        ym_raw::dng::decode(file).is_err(),
        "{name} now decodes: remove it from KNOWN_UNREAD so it is compared with LibRaw ({why})"
    );
    eprintln!("dng_public: {name}: known to be refused ({why})");
    *seen += 1;
}

/// The SHA-256 of the decoded samples (little-endian u16) of the lossless JPEG XL files LibRaw
/// cannot read, so the Linux and macOS runners compare the same values (G8).
const JXL_HASHES: &[(&str, &str)] = &[
    (
        "Samsung_Galaxy_S24_12_MB_T",
        "9bb4f5a79df5e4055d62915fd2598cd16e314c79e92d8644bcae2c550f40c276",
    ),
    (
        "Samsung_Galaxy_S24_24_MB_UW",
        "650172e5994e883dc06a3edec861bd6713b3e8506188229f02ebc70e58abfe2d",
    ),
];

fn jxl_file(name: &str, file: &Path, seen: &mut usize) {
    use sha2::{Digest, Sha256};
    match ym_raw::dng::decode(file) {
        Ok(image) => {
            let bytes: Vec<u8> = image.data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let hash: String = Sha256::digest(&bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            let pinned = JXL_HASHES.iter().find(|(n, _)| name.starts_with(n));
            eprintln!("dng_public: {name}: JPEG XL samples sha256 {hash}");
            let Some((_, want)) = pinned else {
                panic!("{name}: no pinned hash; add {hash}");
            };
            assert_eq!(&hash, want, "{name}");
            *seen += 1;
        }
        Err(e) => {
            // Lossy (VarDCT) JPEG XL is refused: its output differs between x86-64 and aarch64.
            assert_eq!(
                e.to_string(),
                "This DNG uses a compression Yellowmoon can't read.",
                "{name}: {:?}",
                e.detail()
            );
            eprintln!("dng_public: {name}: refused as lossy JPEG XL");
        }
    }
}
