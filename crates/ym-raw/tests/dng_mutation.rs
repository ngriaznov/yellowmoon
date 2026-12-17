//! A stable-toolchain stand-in for the DNG fuzz targets (`crates/ym-raw/fuzz`, gate G9 of
//! `docs/38-dng-input.md`): byte mutations of the files of `testgen::dng::DngBuilder` go through
//! the DNG probe and decoder and through the ARW-shaped entry points the pipeline uses, and the
//! test proves that no case panics, none hangs and none asks the allocator for more than the
//! ceiling. It runs in `cargo test` on every CI job (the nightly `fuzz` job runs the real
//! libFuzzer targets, which find more); `YM_MUTATION_SECONDS` lengthens the run for a campaign.
//!
//! This binary holds exactly one test and a counting global allocator, so the numbers it reads
//! are those of one case at a time.
//!
//! The mutations are deterministic (`SplitMix64`): a failure names the file and the case, and the
//! bytes of the failing input are written to the temporary folder so that the case can be turned
//! into a unit test.

use std::alloc::{GlobalAlloc, Layout, System};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use ym_raw::decode::{DecodeOptions, decode_bytes};
use ym_raw::dng;
use ym_raw::metadata::probe_bytes;
use ym_raw::testgen::SplitMix64;
use ym_raw::testgen::dng::{DngBuilder, DngCfa, TagValue};

/// The most memory one case may have requested from the allocator at the same time: a quarter of
/// the 2 GiB `-rss_limit_mb` of the nightly fuzz job. The files here are under 10 KB, so a case
/// that asks for this much is allocating from a number it read in the file without a bound.
const ALLOC_CEILING: usize = 512 << 20;

/// The longest one case may run.
const CASE_SECONDS: u64 = 10;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

struct Counting;

// SAFETY: every call is forwarded to the system allocator unchanged; the counters only observe.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: `layout` is the caller's, passed through.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            note_alloc(layout.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: as above.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            note_alloc(layout.size());
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` and `layout` come from a matching `alloc`.
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: `ptr` and `layout` come from a matching `alloc`; `new_size` is the caller's.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
            note_alloc(new_size);
        }
        p
    }
}

fn note_alloc(size: usize) {
    let live = LIVE.fetch_add(size, Ordering::Relaxed) + size;
    PEAK.fetch_max(live, Ordering::Relaxed);
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// What a case does: every way in the reader has.
fn run_case(bytes: &[u8]) {
    let _ = dng::sniff(&ym_raw::tiff::MemSource(bytes));
    match dng::decode_bytes(bytes) {
        Ok(image) => {
            let info = &image.info;
            assert_eq!(
                image.data.len() as u64,
                u64::from(info.width) * u64::from(info.height) * u64::from(info.samples_per_pixel)
            );
        }
        Err(error) => {
            let _ = error.to_string();
            let _ = error.kind();
        }
    }
    let _ = dng::probe_bytes(bytes);
    let _ = probe_bytes(bytes);
    let _ = decode_bytes(bytes, &DecodeOptions::default());
}

/// The interesting numbers a forged header or count would hold.
const WORDS: [u64; 14] = [
    0,
    1,
    2,
    3,
    255,
    256,
    0xFFFF,
    0x1_0000,
    0x7FFF_FFFF,
    0x8000_0000,
    0xFFFF_FFFF,
    1 << 20,
    1 << 30,
    u64::MAX,
];

/// One deterministic mutation of `original`.
fn mutate(original: &[u8], rng: &mut SplitMix64) -> Vec<u8> {
    let mut bytes = original.to_vec();
    let len = bytes.len();
    if len == 0 {
        return bytes;
    }
    // The directories sit at the end of the file (the builder writes pixels first), so half of the
    // positions are drawn from the last 700 bytes.
    let position = |rng: &mut SplitMix64| -> usize {
        if rng.below(2) == 0 {
            rng.below(len as u64) as usize
        } else {
            len - 1 - rng.below(700.min(len as u64)) as usize
        }
    };
    match rng.below(8) {
        0 | 1 => {
            for _ in 0..1 + rng.below(4) {
                let at = position(rng);
                bytes[at] = rng.next_u64() as u8;
            }
        }
        2..=4 => {
            // A whole field set to a number that sits on a limit.
            let width = [2usize, 4, 4, 8][rng.below(4) as usize];
            let at = position(rng).min(len.saturating_sub(width));
            let value = WORDS[rng.below(WORDS.len() as u64) as usize];
            let le = rng.below(2) == 0;
            let raw = if le {
                value.to_le_bytes().to_vec()
            } else {
                value.to_be_bytes()[8 - width..].to_vec()
            };
            let take = if le { &raw[..width] } else { &raw[..] };
            bytes[at..at + width].copy_from_slice(take);
        }
        5 => bytes.truncate(rng.below(len as u64) as usize),
        6 => {
            // Remove or duplicate a span.
            let at = position(rng);
            let n = 1 + rng.below(32) as usize;
            if rng.below(2) == 0 {
                let end = (at + n).min(len);
                bytes.drain(at..end);
            } else {
                let end = (at + n).min(len);
                let span: Vec<u8> = bytes[at..end].to_vec();
                bytes.splice(at..at, span);
            }
        }
        _ => {
            // The byte-order mark.
            bytes[0] = if bytes[0] == b'I' { b'M' } else { b'I' };
            bytes[1] = bytes[0];
        }
    }
    bytes
}

/// Runs `run_case` and says how much memory it had requested at once.
fn measured(bytes: &[u8]) -> (std::thread::Result<()>, usize) {
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let outcome = catch_unwind(AssertUnwindSafe(|| run_case(bytes)));
    (outcome, PEAK.load(Ordering::Relaxed).saturating_sub(base))
}

/// Headers that claim an image of up to the sample ceiling (1 Gi samples, 2 GiB of codes) in a
/// file of a few hundred bytes. The first fuzz finding of DN-04: the decoder allocated and zeroed
/// the whole output before it had read a byte of a strip, so such a file cost 2 GiB and over a
/// second; it must fail on its first strip without allocating the output.
fn forged_geometry_costs_nothing() {
    for (w, h) in [(32_768u32, 32_768u32), (32_768, 16_384), (20_000, 20_000)] {
        for codec in [0, 1, 2] {
            let mut b = DngBuilder::cfa(16, 16, DngCfa::bayer("RGGB"))
                .raw_tag(0x0100, TagValue::Long(vec![w]))
                .raw_tag(0x0101, TagValue::Long(vec![h]))
                .raw_tag(0x0116, TagValue::Long(vec![h]));
            match codec {
                1 => b.codec = ym_raw::testgen::dng::DngCodec::Deflate { predictor: 1 },
                2 => {
                    b.codec = ym_raw::testgen::dng::DngCodec::Ljpeg {
                        predictor: 1,
                        components: ym_raw::testgen::dng::LjpegComponents::PerSample,
                    }
                }
                _ => {}
            }
            let bytes = b.build();
            let (outcome, used) = measured(&bytes);
            assert!(outcome.is_ok(), "{w}x{h} codec {codec} panicked");
            assert!(
                used <= 64 << 20,
                "{w}x{h} codec {codec}: a {} byte file had {} MiB requested at once",
                bytes.len(),
                used >> 20
            );
            assert!(
                matches!(
                    dng::decode_bytes(&bytes),
                    Err(ym_raw::error::RawError::Dng(
                        ym_raw::error::DngRefusal::Damaged { .. }
                    ))
                ),
                "{w}x{h} codec {codec} is damaged"
            );
        }
    }
}

struct Watch {
    case: AtomicU64,
    started: AtomicU64,
    done: AtomicBool,
}

#[test]
fn mutated_dng_files_never_panic_hang_or_over_allocate() {
    let seconds: u64 = std::env::var("YM_MUTATION_SECONDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(25);
    forged_geometry_costs_nothing();
    let files: Vec<Vec<u8>> = (0..160u64).map(|s| DngBuilder::random(s).build()).collect();
    let epoch = Instant::now();
    let watch = Arc::new(Watch {
        case: AtomicU64::new(0),
        started: AtomicU64::new(0),
        done: AtomicBool::new(false),
    });
    let worker_watch = watch.clone();
    let worker = std::thread::spawn(move || -> Result<(u64, usize), String> {
        let deadline = Duration::from_secs(seconds);
        let mut cases = 0u64;
        let mut largest = 0usize;
        // The unmutated files first: they are valid.
        let mut round = 0u64;
        while epoch.elapsed() < deadline || cases < files.len() as u64 * 4 {
            for (index, original) in files.iter().enumerate() {
                let mut rng = SplitMix64(round * 1_000_003 + index as u64);
                let bytes = if round == 0 {
                    original.clone()
                } else {
                    mutate(original, &mut rng)
                };
                cases += 1;
                worker_watch.case.store(cases, Ordering::SeqCst);
                worker_watch
                    .started
                    .store(epoch.elapsed().as_millis() as u64, Ordering::SeqCst);
                let (outcome, used) = measured(&bytes);
                largest = largest.max(used);
                let verdict = match outcome {
                    Err(_) => Some("panicked".to_owned()),
                    Ok(()) if used > ALLOC_CEILING => Some(format!(
                        "had {} MiB requested at once (ceiling {} MiB)",
                        used >> 20,
                        ALLOC_CEILING >> 20
                    )),
                    Ok(()) => None,
                };
                if let Some(what) = verdict {
                    let path =
                        std::env::temp_dir().join(format!("dng-mutation-{index}-{round}.dng"));
                    let _ = std::fs::write(&path, &bytes);
                    return Err(format!(
                        "file {index}, round {round}: the case {what}; the bytes are in {}",
                        path.display()
                    ));
                }
                if epoch.elapsed() >= deadline && cases >= files.len() as u64 * 4 {
                    break;
                }
            }
            round += 1;
        }
        Ok((cases, largest))
    });
    // The watchdog: a case that runs longer than the bound is a hang.
    while !worker.is_finished() {
        std::thread::sleep(Duration::from_millis(100));
        let started = watch.started.load(Ordering::SeqCst);
        let now = epoch.elapsed().as_millis() as u64;
        assert!(
            now.saturating_sub(started) < CASE_SECONDS * 1000 || worker.is_finished(),
            "case {} has run for more than {CASE_SECONDS} s (a hang)",
            watch.case.load(Ordering::SeqCst)
        );
    }
    watch.done.store(true, Ordering::SeqCst);
    let (cases, largest) = worker
        .join()
        .expect("the worker ends")
        .unwrap_or_else(|e| panic!("{e}"));
    eprintln!(
        "{cases} mutated files: no panic, no hang; the most one case had requested at once was {} KiB",
        largest >> 10
    );
}
