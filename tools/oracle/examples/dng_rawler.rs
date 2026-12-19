//! G1 against rawler (LGPL, test oracle only): compares the DNG reader of `ym-raw` with rawler on
//! the public DNGs of `tools/fetch/dng-samples.sh`.
//!
//! ```text
//! cargo run -p oracle --release --example dng_rawler -- testdata/dng/*/*
//! ```
//!
//! Per file it prints the samples compared and the differences (the whole stored image, after the
//! `LinearizationTable`), then how rawler's active area, crop, levels and orientation compare with
//! ours, and at the end one summary line per file (`G1-RAWLER`, tab separated).
//!
//! **The gate** (`docs/38` section 15, G1): 0 differences on a file without a `LinearizationTable`.
//! rawler **dithers** the output of a table, so on a file with one the gate (the owner, 2026-12-19:
//! "Recommended option") is: rawler's value lies between the table's entry before our stored value's
//! entry and the entry after it (inclusive). rawler's window is centred on the entry, so about half of
//! its samples are below ours; the run prints the old one-sided count (`outside the gate as worded`,
//! our entry to the next) for information and the gate's count (`outside both neighbours`), and the
//! tighter windows (midpoint, half-step) at tolerance 0, 1 and 2. A dithered last entry (65535)
//! can wrap round to a small value in rawler's 16-bit arithmetic; those samples are counted apart and
//! listed, because they are rawler's overflow and not a difference in reading.
//!
//! `YM_RAWLER_DUMP=DIR` also writes rawler's samples of each file into `DIR` (little-endian `u16`).
//!
//! Exit status 1 when a sample is outside its bound. A file ours refuses, a file rawler cannot read and
//! a floating-point file (reported for information, not gated: the gate is `dng_compare.py`) are listed with the reason and do not fail the run.

use std::collections::HashMap;
use std::path::PathBuf;

use oracle_checks::table_step::{
    Midpoint, Standing, excess, half_step_windows, judge, midpoint, midpoint_windows, steps,
    widest_step,
};
use rawler::RawImageData;

/// What rawler reads from a floating-point file, next to ours, for information (DN-13b: the gate for floats is the
/// exact reader of `tools/oracle/dng_compare.py`, not rawler): how many samples are bit-identical and the
/// largest difference over the whole stored image.
fn float_report(ours: &ym_raw::dng::DngImage, theirs: &[f32]) -> Outcome {
    let Some(ours) = ours.data.as_f32() else {
        return Outcome::Skipped("ours are not floating-point samples".to_owned());
    };
    if ours.len() != theirs.len() {
        return Outcome::Reported(format!(
            "rawler reads {} floating-point samples, ours {} (not gated)",
            theirs.len(),
            ours.len()
        ));
    }
    let equal = ours
        .iter()
        .zip(theirs)
        .filter(|(a, b)| a.to_bits() == b.to_bits())
        .count();
    let worst = ours
        .iter()
        .zip(theirs)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
        .fold(0.0, f64::max);
    let (lo, hi) = theirs
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(*v), hi.max(*v))
        });
    Outcome::Reported(format!(
        "rawler reads floats: {equal} of {} samples bit-identical to ours, largest difference {worst:.6} file units, rawler's range {lo} to {hi} (information, not gated)",
        ours.len()
    ))
}

/// What the comparison of one file found.
enum Outcome {
    /// Compared: the samples counted, the ones outside each bound and (table files) the wrapped ones.
    Compared {
        compared: usize,
        /// Outside the gate as worded (a file without a table: not equal).
        outside: usize,
        /// Outside the entry before and the entry after (a file without a table: the same as `outside`).
        outside_both: usize,
        wrapped: usize,
        /// Outside the midpoint window at tolerance 0, 1 and 2 (table files), and how many of those are at a table end.
        mid: Option<([usize; 3], [usize; 3], [usize; 3])>,
        table: Option<usize>,
        worst: u32,
    },
    /// Not compared, with the reason.
    Skipped(String),
    /// Read and reported for information only (a floating-point file), not gated.
    Reported(String),
    /// The shapes differ or ours failed on a file rawler read.
    Failed(String),
}

fn compare(path: &PathBuf, name: &str) -> Outcome {
    let ours = match ym_raw::dng::decode(path) {
        Ok(image) => image,
        Err(e) => return Outcome::Skipped(format!("ours refused it: {e}")),
    };
    let p = path.clone();
    let result = std::panic::catch_unwind(move || rawler::decode_file(&p));
    let theirs = match result {
        Ok(Ok(image)) => image,
        Ok(Err(e)) => return Outcome::Skipped(format!("rawler cannot read it: {e}")),
        Err(_) => return Outcome::Skipped("rawler panicked".to_owned()),
    };
    if let RawImageData::Float(theirs_f) = &theirs.data {
        return float_report(&ours, theirs_f);
    }
    let RawImageData::Integer(data) = &theirs.data else {
        return Outcome::Skipped(
            "rawler returned a sample type this tool does not compare".to_owned(),
        );
    };
    let Some(ours_data) = ours.data.as_u16() else {
        return Outcome::Skipped(
            "ours are floating-point or wide samples and rawler's are integers".to_owned(),
        );
    };
    let info = &ours.info;
    let spp = usize::from(info.samples_per_pixel);
    if (theirs.width, theirs.height, theirs.cpp) != (info.width as usize, info.height as usize, spp)
        || data.len() != ours_data.len()
    {
        return Outcome::Failed(format!(
            "{name}: shape differs: rawler {}x{}x{} ours {}x{}x{}",
            theirs.width, theirs.height, theirs.cpp, info.width, info.height, spp
        ));
    }
    if let Some(dir) = std::env::var_os("YM_RAWLER_DUMP") {
        // rawler's samples as little-endian u16 (`<name>.rawler.u16`), to look at a file that differs.
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let target = PathBuf::from(dir).join(format!("{name}.rawler.u16"));
        if let Err(e) = std::fs::write(&target, bytes) {
            println!("    could not write {}: {e}", target.display());
        }
    }
    let mut outside = 0usize;
    let mut outside_both = 0usize;
    let mut wrapped = 0usize;
    let mut worst = 0u32;
    let table = info.levels.linearization.as_deref();
    let mut mid = None;
    match table {
        None => {
            for (a, b) in data.iter().zip(ours_data) {
                if a != b {
                    outside += 1;
                    outside_both += 1;
                    worst = worst.max(u32::from(a.abs_diff(*b)));
                }
            }
        }
        Some(table) => {
            let steps = steps(table);
            let widest = widest_step(table);
            let windows = midpoint_windows(table, false);
            let extended = midpoint_windows(table, true);
            let halves = half_step_windows(table);
            let (first, last) = (table.first().copied(), table.last().copied());
            let mut counts = ([0usize; 3], [0usize; 3], [0usize; 3]);
            for (a, b) in data.iter().zip(ours_data) {
                for tol in 0..3 {
                    if midpoint(*b, *a, &windows, widest, tol as i32) == Midpoint::Outside {
                        counts.0[tol] += 1;
                        if Some(*b) == first || Some(*b) == last {
                            counts.1[tol] += 1;
                        }
                    }
                    if midpoint(*b, *a, &extended, widest, tol as i32) == Midpoint::Outside {
                        counts.2[tol] += 1;
                    }
                }
            }
            // the smallest tolerance the data need, with the last neighbour extended
            let needed = data
                .iter()
                .zip(ours_data)
                .map(|(a, b)| excess(*b, *a, &extended, widest))
                .max()
                .unwrap_or(0);
            println!(
                "    smallest tolerance that takes every sample in (last neighbour extended): {needed}, without extending: {}",
                data.iter()
                    .zip(ours_data)
                    .map(|(a, b)| excess(*b, *a, &windows, widest))
                    .max()
                    .unwrap_or(0)
            );
            let beyond = |windows: &HashMap<u16, (i32, i32)>, tol: i32| {
                data.iter()
                    .zip(ours_data)
                    .filter(|(a, b)| excess(**b, **a, windows, widest) > tol)
                    .count()
            };
            println!(
                "    outside the symmetric half-step window at tolerance 0, 1, 2: {}, {}, {}",
                beyond(&halves, 0),
                beyond(&halves, 1),
                beyond(&halves, 2)
            );
            for (a, b) in data.iter().zip(ours_data) {
                if excess(*b, *a, &halves, widest) > 2 {
                    println!(
                        "    beyond the half-step window by more than 2: ours {b} rawler {a} window {:?}",
                        halves.get(b)
                    );
                }
            }
            mid = Some(counts);
            for (i, (a, b)) in data.iter().zip(ours_data).enumerate() {
                match judge(*b, *a, &steps, widest) {
                    Standing::Above => {}
                    Standing::Below => outside += 1,
                    Standing::Wrapped => wrapped += 1,
                    Standing::Outside => {
                        if outside_both < 3 {
                            println!(
                                "    outside both neighbours at sample {i}: ours {b} rawler {a}"
                            );
                        }
                        outside += 1;
                        outside_both += 1;
                        worst = worst.max(u32::from(a.abs_diff(*b)));
                    }
                }
            }
        }
    }
    println!(
        "    active ours {:?} rawler {:?}; crop ours {:?} rawler {:?}",
        info.active_area, theirs.active_area, info.default_crop, theirs.crop_area
    );
    println!(
        "    black ours {:?} rawler {:?}; white ours {:?} rawler {:?}; orientation ours {} rawler {:?}",
        info.levels.black,
        theirs
            .blacklevel
            .levels
            .iter()
            .map(|r| r.n as f32 / r.d.max(1) as f32)
            .collect::<Vec<_>>(),
        info.levels.white,
        theirs.whitelevel.0,
        info.orientation,
        theirs.orientation
    );
    Outcome::Compared {
        compared: data.len(),
        outside,
        outside_both,
        wrapped,
        mid,
        table: table.map(<[u16]>::len),
        worst,
    }
}

fn main() {
    let mut files = Vec::new();
    for arg in std::env::args().skip(1) {
        files.push(PathBuf::from(arg));
    }
    let mut failed = 0;
    let mut summary = Vec::new();
    for path in files {
        let name = path
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        println!("{name}:");
        let line = match compare(&path, &name) {
            Outcome::Compared {
                compared,
                outside,
                outside_both,
                wrapped,
                mid,
                table,
                worst,
            } => {
                match table {
                    None => {
                        println!("    compared {compared}, differences {outside}, worst {worst}")
                    }
                    Some(n) => println!(
                        "    compared {compared} against the {n}-entry table: outside the gate as worded (between our value and the next entry) {outside}, outside both neighbouring entries {outside_both}, rawler's wrapped 65535 {wrapped}, worst {worst}"
                    ),
                }
                if let Some((m, ends, ext)) = mid {
                    println!(
                        "    outside the midpoint window at tolerance 0, 1, 2: {}, {}, {} (of which at the first or last table entry: {}, {}, {})",
                        m[0], m[1], m[2], ends[0], ends[1], ends[2]
                    );
                    println!(
                        "    the same with the last entry's missing neighbour one step above it: {}, {}, {}",
                        ext[0], ext[1], ext[2]
                    );
                }
                // The gate (docs/38 section 15, the owner 2026-12-19): rawler's value within the entry before to the entry
                // after ours. `outside` (the old one-sided wording) is printed for information.
                let bound = outside_both;
                if bound > 0 {
                    failed += 1;
                }
                format!(
                    "{name}\t{compared}\t{outside}\t{outside_both}\t{}\t{wrapped}\t{}",
                    table.map_or_else(|| "none".to_owned(), |n| format!("table {n}")),
                    mid.map_or_else(
                        || "-\t-".to_owned(),
                        |(m, _, e)| format!(
                            "{}/{}/{}\t{}/{}/{}",
                            m[0], m[1], m[2], e[0], e[1], e[2]
                        )
                    )
                )
            }
            Outcome::Reported(what) => {
                println!("    {what}");
                format!("{name}\t-\t-\t-\t-\t{what}")
            }
            Outcome::Skipped(why) => {
                println!("    not compared: {why}");
                format!("{name}\t-\t-\t-\t-\tnot compared: {why}")
            }
            Outcome::Failed(why) => {
                println!("    FAILED: {why}");
                failed += 1;
                format!("{name}\t-\t-\t-\t-\tFAILED: {why}")
            }
        };
        summary.push(line);
    }
    println!(
        "\nG1-RAWLER\tfile\tcompared\toutside our entry to the next (information)\toutside the gate (entry before to entry after)\tlinearization\twrapped (rawler's overflow)\toutside midpoint window at tolerance 0/1/2\tthe same, last neighbour extended"
    );
    for line in &summary {
        println!("G1-RAWLER\t{line}");
    }
    std::process::exit(i32::from(failed > 0));
}
