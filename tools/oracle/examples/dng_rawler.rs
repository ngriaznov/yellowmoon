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
//! rawler **dithers** the output of a table, so on a file with one the gate as the owner worded it
//! (2026-12-17) is the table step: rawler's value must lie between the table's entry for our stored
//! value and the next entry (inclusive). rawler's window is centred on the entry, so it reaches below
//! it too; the run counts the samples on each side apart and says both numbers (`outside the gate as
//! worded` and `outside both neighbours`). `--neighbours` takes the entry before and the entry after
//! as the bound for the exit status (the gate as worded is the default). A dithered last entry (65535)
//! can wrap round to a small value in rawler's 16-bit arithmetic; those samples are counted apart and
//! listed, because they are rawler's overflow and not a difference in reading.
//!
//! `YM_RAWLER_DUMP=DIR` also writes rawler's samples of each file into `DIR` (little-endian `u16`).
//!
//! Exit status 1 when a sample is outside its bound. A file ours refuses, a file rawler cannot read and
//! a floating-point file (compared in DN-13b) are listed with the reason and do not fail the run.

use std::path::PathBuf;

use oracle_checks::table_step::{Standing, judge, steps, widest_step};
use rawler::RawImageData;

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
        table: Option<usize>,
        worst: u32,
    },
    /// Not compared, with the reason.
    Skipped(String),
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
    let RawImageData::Integer(data) = &theirs.data else {
        return Outcome::Skipped("floating-point samples (DN-13b)".to_owned());
    };
    let info = &ours.info;
    let spp = usize::from(info.samples_per_pixel);
    if (theirs.width, theirs.height, theirs.cpp) != (info.width as usize, info.height as usize, spp)
        || data.len() != ours.data.len()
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
    match table {
        None => {
            for (a, b) in data.iter().zip(&ours.data) {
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
            for (i, (a, b)) in data.iter().zip(&ours.data).enumerate() {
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
        table: table.map(<[u16]>::len),
        worst,
    }
}

fn main() {
    let mut neighbours = false;
    let mut files = Vec::new();
    for arg in std::env::args().skip(1) {
        if arg == "--neighbours" {
            neighbours = true;
        } else {
            files.push(PathBuf::from(arg));
        }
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
                let bound = if neighbours { outside_both } else { outside };
                if bound > 0 {
                    failed += 1;
                }
                format!(
                    "{name}\t{compared}\t{outside}\t{outside_both}\t{}\t{wrapped}",
                    table.map_or_else(|| "none".to_owned(), |n| format!("table {n}"))
                )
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
        "\nG1-RAWLER\tfile\tcompared\toutside the gate as worded\toutside both neighbours\tlinearization\twrapped (rawler's overflow)"
    );
    for line in &summary {
        println!("G1-RAWLER\t{line}");
    }
    std::process::exit(i32::from(failed > 0));
}
