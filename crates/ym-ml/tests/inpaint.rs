//! The Big-LaMa runtime (`ym_ml::inpaint`, OR-11) against the oracle fixtures of `training/inpaint/oracle.py`
//! (`docs/37-object-removal.md` section 9, the model row).
//!
//! The fixtures are six public photos with hand-drawn holes (`image`, `mask`) and two outputs of PyTorch on them:
//!
//! * `output_f16`: `training/inpaint/folded.py` on the **shipped file** (`big_lama.f16.safetensors`, widened to `f32`, `f32`
//!   compute): what this runtime must reproduce. **The gate compares with this one**: max abs 2e-3 and mean abs 2e-4 over the
//!   output in `[0, 1]` (the *starting* bound of `docs/37` section 9).
//! * `output`: the authors' generator with their original `f32` weights. Reported, not gated: the difference is the f16
//!   storage of the file (OR-10 measured up to 2.9e-3).
//!
//! The photo marked `trace` (`building`) also has the authors' activations at a few layers, compared stage by stage to find
//! the first layer that differs.
//!
//! Two sets of files, each skipped with a plain "SKIPPED" line when absent (`YM_REQUIRE_INPAINT=1` makes an absent set a
//! failure; CI sets it):
//!
//! * the weights in `data/models/inpaint/` (`tools/fetch/inpaint.sh`);
//! * the fixtures in `testdata/inpaint/oracle-1/` (`tools/fetch/inpaint.sh --fixtures`); `YM_INPAINT_ORACLE_DIR=/path` points
//!   at another folder of the same `.npz` files; `YM_INPAINT_PHOTOS=cat,lotus` limits the photos.
//!
//! A 512 px run is about 220 GMAC: these tests need an optimised build and are skipped in a debug build unless
//! `YM_INPAINT_FULL=1` (or `YM_REQUIRE_INPAINT=1`) asks. Run them with
//! `cargo test -p ym-ml --release --test inpaint -- --nocapture`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use ym_ml::inpaint::{InpaintNet, SIDE_PX, WEIGHTS_FILE, crop};

// ---- the gates ------------------------------------------------------------------------------------------------------

/// Largest absolute difference to the shipped file's reference, on the output in [0, 1] (the *starting* bound).
const MAX_ABS: f64 = 2e-3;
/// Mean absolute difference to the shipped file's reference.
const MEAN_ABS: f64 = 2e-4;
/// A sanity bound on the stages against the authors' f32 activations (the file is f16): relative RMS.
const STAGE_REL_RMS: f64 = 2e-2;

// ---- files ------------------------------------------------------------------------------------------------------

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn truthy(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v != "0" && !v.is_empty())
}

fn require() -> bool {
    truthy("YM_REQUIRE_INPAINT")
}

fn skip(msg: &str) {
    assert!(!require(), "{msg}");
    println!("SKIPPED: {msg}");
}

fn weights_dir() -> PathBuf {
    repo().join("data/models/inpaint")
}

fn oracle_dir() -> PathBuf {
    std::env::var_os("YM_INPAINT_ORACLE_DIR")
        .map_or_else(|| repo().join("testdata/inpaint/oracle-1"), PathBuf::from)
}

/// Whether the slow tests run in this build: always in an optimised build, in a debug build only when asked for.
fn heavy_ok() -> bool {
    if cfg!(debug_assertions) && !(require() || truthy("YM_INPAINT_FULL")) {
        println!(
            "SKIPPED: the Big-LaMa runtime needs an optimised build for this test (cargo test -p ym-ml --release --test inpaint); a 512 px run takes minutes in the dev profile (YM_INPAINT_FULL=1 runs it anyway)"
        );
        return false;
    }
    true
}

/// The model, or `None` after printing why not (or a panic when `YM_REQUIRE_INPAINT` is set).
fn model() -> Option<&'static InpaintNet> {
    static MODEL: OnceLock<Option<InpaintNet>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            if !weights_dir().join(WEIGHTS_FILE).exists() {
                skip(&format!(
                    "no Big-LaMa weights in {} (run tools/fetch/inpaint.sh)",
                    weights_dir().display()
                ));
                return None;
            }
            Some(InpaintNet::load(&weights_dir()).expect("the weights load and match SHA256SUMS"))
        })
        .as_ref()
}

/// A float32 array of an `.npz`.
struct Npy {
    shape: Vec<usize>,
    data: Vec<f32>,
}

fn u16_at(b: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([b[at], b[at + 1]]))
}

fn u32_at(b: &[u8], at: usize) -> usize {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as usize
}

/// Reads an uncompressed `.npz` of float32 arrays.
fn read_npz(path: &Path) -> HashMap<String, Npy> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let eocd = (0..=bytes.len() - 22)
        .rev()
        .find(|&i| bytes[i..i + 4] == [0x50, 0x4b, 0x05, 0x06])
        .expect("zip end record");
    let count = u16_at(&bytes, eocd + 10);
    let mut at = u32_at(&bytes, eocd + 16);
    let mut out = HashMap::new();
    for _ in 0..count {
        assert_eq!(
            bytes[at..at + 4],
            [0x50, 0x4b, 0x01, 0x02],
            "zip central header"
        );
        let (method, size) = (u16_at(&bytes, at + 10), u32_at(&bytes, at + 20));
        let (nlen, elen, clen) = (
            u16_at(&bytes, at + 28),
            u16_at(&bytes, at + 30),
            u16_at(&bytes, at + 32),
        );
        let local = u32_at(&bytes, at + 42);
        let name = String::from_utf8(bytes[at + 46..at + 46 + nlen].to_vec()).expect("utf-8 name");
        assert_eq!(method, 0, "{name} is stored, not compressed");
        let (lnlen, lelen) = (u16_at(&bytes, local + 26), u16_at(&bytes, local + 28));
        let body = &bytes[local + 30 + lnlen + lelen..][..size];
        out.insert(name.trim_end_matches(".npy").to_owned(), parse_npy(body));
        at += 46 + nlen + elen + clen;
    }
    out
}

fn parse_npy(b: &[u8]) -> Npy {
    assert_eq!(&b[..6], b"\x93NUMPY", "npy magic");
    let (hlen, start) = if b[6] == 1 {
        (u16_at(b, 8), 10)
    } else {
        (u32_at(b, 8), 12)
    };
    let header = std::str::from_utf8(&b[start..start + hlen]).expect("npy header");
    let descr = header
        .split("'descr':")
        .nth(1)
        .and_then(|s| s.split('\'').nth(1))
        .expect("descr");
    assert_eq!(descr, "<f4", "float32 array");
    assert!(header.contains("'fortran_order': False"), "C order");
    let shape = header
        .split("'shape':")
        .nth(1)
        .and_then(|s| s.split(['(', ')']).nth(1))
        .expect("shape")
        .split(',')
        .filter_map(|t| t.trim().parse().ok())
        .collect();
    let data = b[start + hlen..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Npy { shape, data }
}

/// `(1, C, H, W)` to `[y][x][channel]`.
fn nchw_to_hwc(a: &Npy) -> Vec<f32> {
    assert_eq!(a.shape.len(), 4, "{:?}", a.shape);
    let (c, h, w) = (a.shape[1], a.shape[2], a.shape[3]);
    let mut out = vec![0.0f32; a.data.len()];
    for ch in 0..c {
        for y in 0..h {
            for x in 0..w {
                out[(y * w + x) * c + ch] = a.data[(ch * h + y) * w + x];
            }
        }
    }
    out
}

/// The fixture files, in name order, or `None` after printing why not.
fn oracle_files() -> Option<Vec<PathBuf>> {
    let dir = oracle_dir();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "npz"))
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    if let Ok(only) = std::env::var("YM_INPAINT_PHOTOS") {
        let wanted: Vec<&str> = only.split(',').collect();
        files.retain(|p| {
            p.file_stem()
                .is_some_and(|s| wanted.contains(&s.to_string_lossy().as_ref()))
        });
    }
    if files.is_empty() {
        skip(&format!(
            "no oracle fixtures in {} (run tools/fetch/inpaint.sh --fixtures)",
            dir.display()
        ));
        return None;
    }
    Some(files)
}

// ---- one photo ------------------------------------------------------------------------------------------------------

/// The inputs of the net from a fixture: the picture `[y][x][r, g, b]` and the hole flags.
fn inputs(z: &HashMap<String, Npy>) -> (Vec<f32>, Vec<bool>) {
    let image = nchw_to_hwc(&z["image"]);
    let hole = z["mask"].data.iter().map(|&m| m > 0.5).collect();
    (image, hole)
}

/// What one output differs by from a reference (both `[1, 3, 512, 512]` NCHW in the fixture, ours `[y][x][c]`).
#[derive(Debug, Default, Clone, Copy)]
struct Diff {
    max_abs: f64,
    mean_abs: f64,
    rms: f64,
    max_in_hole: f64,
}

fn diff(ours: &[f32], reference: &Npy, hole: &[bool]) -> Diff {
    let want = nchw_to_hwc(reference);
    assert_eq!(ours.len(), want.len());
    let (mut max, mut sum, mut sq, mut max_hole) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (i, (&a, &b)) in ours.iter().zip(&want).enumerate() {
        let d = (f64::from(a) - f64::from(b)).abs();
        max = max.max(d);
        sum += d;
        sq += d * d;
        if hole[i / 3] {
            max_hole = max_hole.max(d);
        }
    }
    let n = ours.len() as f64;
    Diff {
        max_abs: max,
        mean_abs: sum / n,
        rms: (sq / n).sqrt(),
        max_in_hole: max_hole,
    }
}

fn rel_rms(ours: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(ours.len(), reference.len(), "same number of values");
    let (mut sq, mut r) = (0.0f64, 0.0f64);
    for (&a, &b) in ours.iter().zip(reference) {
        let d = f64::from(a) - f64::from(b);
        sq += d * d;
        r += f64::from(b) * f64::from(b);
    }
    (sq / r.max(1e-30)).sqrt()
}

// ---- the gates ------------------------------------------------------------------------------------------------------

#[test]
fn the_oracle_photos_match_the_shipped_files_own_reference() {
    let Some(net) = model() else { return };
    if !heavy_ok() {
        return;
    }
    let Some(files) = oracle_files() else { return };
    let (mut worst_max, mut worst_mean) = (0.0f64, 0.0f64);
    for file in &files {
        let z = read_npz(file);
        let (image, hole) = inputs(&z);
        let start = std::time::Instant::now();
        let out = net.infer(&image, &hole, SIDE_PX, &|| false).expect("runs");
        let seconds = start.elapsed().as_secs_f64();
        let name = file.file_stem().unwrap_or_default().to_string_lossy();
        let shipped = diff(&out, &z["output_f16"], &hole);
        let authors = diff(&out, &z["output"], &hole);
        println!(
            "{name:12} {seconds:5.1} s  against the shipped file: max {:.2e} mean {:.2e} rms {:.2e} (hole max {:.2e}); \
             against the authors' f32 model: max {:.2e} mean {:.2e}",
            shipped.max_abs,
            shipped.mean_abs,
            shipped.rms,
            shipped.max_in_hole,
            authors.max_abs,
            authors.mean_abs
        );
        worst_max = worst_max.max(shipped.max_abs);
        worst_mean = worst_mean.max(shipped.mean_abs);
        assert!(
            shipped.max_abs < MAX_ABS,
            "{name}: max abs {:.3e}",
            shipped.max_abs
        );
        assert!(
            shipped.mean_abs < MEAN_ABS,
            "{name}: mean abs {:.3e}",
            shipped.mean_abs
        );
        assert!(
            out.iter().all(|v| (0.0..=1.0).contains(v)),
            "{name}: a value outside [0, 1]"
        );
    }
    println!(
        "{} photos: worst max abs {worst_max:.2e} (gate {MAX_ABS:.0e}), worst mean abs {worst_mean:.2e} (gate {MEAN_ABS:.0e})",
        files.len()
    );
}

#[test]
fn the_traced_photo_matches_the_authors_activations_stage_by_stage() {
    let Some(net) = model() else { return };
    if !heavy_ok() {
        return;
    }
    let Some(files) = oracle_files() else { return };
    let mut traced = 0;
    for file in &files {
        let z = read_npz(file);
        if !z.contains_key("act_head_in") {
            continue;
        }
        traced += 1;
        let (image, hole) = inputs(&z);
        let mut seen: Vec<(String, [usize; 3], Vec<f32>)> = Vec::new();
        let out = net
            .infer_observed(
                &image,
                &hole,
                SIDE_PX,
                &|| false,
                &mut |name, shape, data| {
                    seen.push((name.to_owned(), shape, data.to_vec()));
                },
            )
            .expect("runs");
        let again = net.infer(&image, &hole, SIDE_PX, &|| false).expect("runs");
        assert_eq!(
            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            again.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "the observer changes nothing"
        );
        let name = file
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let mut stages = 0;
        for (stage, shape, data) in &seen {
            let key = format!("act_{stage}");
            // The fixture holds block 0's first Fourier unit only; the other units' taps have no reference.
            let Some(want) = z.get(&key) else {
                assert!(
                    stage.starts_with("b") && stage.contains("c"),
                    "{name}: the fixture has no {key}"
                );
                continue;
            };
            assert_eq!(
                want.shape,
                [1, shape[2], shape[0], shape[1]],
                "{key}: the fixture's shape (the spectrum is [1, 384, 64, 33])"
            );
            let reference = nchw_to_hwc(want);
            let rel = rel_rms(data, &reference);
            let max = data
                .iter()
                .zip(&reference)
                .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
                .fold(0.0, f64::max);
            println!("{name:10} {stage:16} {shape:?}  relative RMS {rel:.2e}  max abs {max:.2e}");
            assert!(rel < STAGE_REL_RMS, "{key}: relative RMS {rel:.3e}");
            stages += 1;
        }
        assert_eq!(stages, 13, "the stages observed");
    }
    if traced == 0 {
        skip("no traced photo among the fixtures (building.npz)");
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn the_same_bits_on_one_two_and_eight_threads_and_on_a_repeat() {
    let Some(net) = model() else { return };
    if !heavy_ok() {
        return;
    }
    let Some(files) = oracle_files() else { return };
    let z = read_npz(&files[0]);
    let (image, hole) = inputs(&z);
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        pool.install(|| net.infer(&image, &hole, SIDE_PX, &|| false).expect("runs"))
    };
    let first = bits(&run(1));
    for threads in [2, 8] {
        assert_eq!(bits(&run(threads)), first, "{threads} threads");
    }
    assert_eq!(bits(&run(1)), first, "a repeat");
    println!(
        "the same bits on 1, 2 and 8 threads and on a repeat ({} values of the 512 px output)",
        first.len()
    );
}

#[test]
fn smaller_crops_run_and_a_ragged_pool_gives_the_same_bits() {
    let Some(net) = model() else { return };
    // 128 px: the Fourier units work on 16 x 16 maps. Cheap enough for a debug build as well (about 14 GMAC).
    let side = 128usize;
    let mut s = 99u64;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 40) as f32 / (1u64 << 24) as f32
    };
    let image: Vec<f32> = (0..side * side * 3)
        .map(|i| {
            let (x, y) = ((i / 3) % side, (i / 3) / side);
            0.5 + 0.3 * ((x as f32 / 9.0).sin() * (y as f32 / 13.0).cos()) + 0.05 * next()
        })
        .collect();
    let hole: Vec<bool> = (0..side * side)
        .map(|p| {
            let (x, y) = ((p % side) as f32 - 64.0, (p / side) as f32 - 64.0);
            x * x + y * y < 20.0 * 20.0
        })
        .collect();
    if cfg!(debug_assertions) && !(require() || truthy("YM_INPAINT_FULL")) {
        println!("SKIPPED: the 128 px run is slow in a debug build (YM_INPAINT_FULL=1 runs it)");
        return;
    }
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        pool.install(|| net.infer(&image, &hole, side, &|| false).expect("runs"))
    };
    let first = run(1);
    for threads in [2, 3, 8] {
        assert_eq!(bits(&run(threads)), bits(&first), "{threads} threads");
    }
    assert!(first.iter().all(|v| (0.0..=1.0).contains(v)));
    // The hole is filled with something close to its surroundings: a smooth picture, so the fill is near the picture's mean.
    let mean_hole: f32 = hole
        .iter()
        .enumerate()
        .filter(|(_, h)| **h)
        .map(|(p, _)| first[p * 3])
        .sum::<f32>()
        / hole.iter().filter(|h| **h).count() as f32;
    assert!((mean_hole - 0.5).abs() < 0.3, "the fill's mean {mean_hole}");
}

#[test]
fn a_cancelled_run_stops_and_bad_inputs_are_refused() {
    let Some(net) = model() else { return };
    let side = 64usize;
    let image = vec![0.5f32; side * side * 3];
    let hole = vec![false; side * side];
    assert!(matches!(
        net.infer(&image, &hole, side, &|| true),
        Err(ym_ml::model::MlError::Cancelled)
    ));
    assert!(matches!(
        net.infer(&image[..10], &hole, side, &|| false),
        Err(ym_ml::model::MlError::Shape(_))
    ));
    assert!(matches!(
        net.infer(&image, &hole[..10], side, &|| false),
        Err(ym_ml::model::MlError::Shape(_))
    ));
    for bad in [0usize, 7, 32, 72, 96, 2048] {
        assert!(
            matches!(
                net.infer(&image, &hole, bad, &|| false),
                Err(ym_ml::model::MlError::Shape(_))
            ),
            "side {bad}"
        );
    }
    let mut not_finite = image.clone();
    not_finite[5] = f32::NAN;
    assert!(matches!(
        net.infer(&not_finite, &hole, side, &|| false),
        Err(ym_ml::model::MlError::Input(_))
    ));
}

#[test]
fn the_crop_helpers_and_the_net_make_a_picture_whose_known_pixels_are_the_inputs() {
    let Some(net) = model() else { return };
    if !heavy_ok() {
        return;
    }
    let Some(files) = oracle_files() else { return };
    let z = read_npz(&files[0]);
    let (image, hole) = inputs(&z);
    let out = net.infer(&image, &hole, SIDE_PX, &|| false).expect("runs");
    let done = crop::composite(&image, &hole, &out, 3).expect("composite");
    for (p, &h) in hole.iter().enumerate() {
        for k in 0..3 {
            let want = if h { out[p * 3 + k] } else { image[p * 3 + k] };
            assert_eq!(done[p * 3 + k].to_bits(), want.to_bits());
        }
    }
}

// ---- files that are wrong ---------------------------------------------------------------------------------------------

#[test]
fn a_damaged_or_foreign_file_is_an_error_and_never_a_panic() {
    use ym_ml::model::MlError;
    assert!(matches!(
        InpaintNet::from_bytes(b"not a safetensors file", None),
        Err(MlError::Weights(_))
    ));
    assert!(matches!(
        InpaintNet::from_bytes(&[], None),
        Err(MlError::Weights(_))
    ));
    assert!(matches!(
        InpaintNet::from_bytes(b"whatever", Some("00")),
        Err(MlError::Checksum { .. })
    ));
    let Some(_) = model() else { return };
    let bytes = std::fs::read(weights_dir().join(WEIGHTS_FILE)).expect("weights");
    // The hash of another file is refused before anything is parsed.
    assert!(matches!(
        InpaintNet::from_bytes(&bytes, Some(&"0".repeat(64))),
        Err(MlError::Checksum { .. })
    ));
    // A cut file is an error.
    assert!(InpaintNet::from_bytes(&bytes[..bytes.len() / 2], None).is_err());
}
