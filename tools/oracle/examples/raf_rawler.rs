//! RF-G1 against rawler (LGPL, test oracle only): the samples of `ym-raw`'s RAF reader against
//! rawler's, on the files the reader can decode.
//!
//! ```text
//! cargo run -p oracle --release --example raf_rawler -- FILE.RAF...
//! ```
//!
//! One tab-separated line per file. Exit status 1 when samples differ; a file ours cannot decode
//! and a file rawler cannot read are listed with the reason and do not fail the run. With
//! `YM_REQUIRE_RAF` set (the CI job) a file ours cannot decode fails it, and so does a run that
//! compared nothing.

use std::path::PathBuf;
use std::process::ExitCode;

// The rawler wrapper of the oracle binary; this example uses only part of it.
#[allow(dead_code)]
#[path = "../src/rawler_side.rs"]
mod rawler_side;

fn main() -> ExitCode {
    let required = std::env::var_os("YM_REQUIRE_RAF").is_some();
    let mut failed = false;
    let mut compared = 0;
    for path in std::env::args_os().skip(1).map(PathBuf::from) {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let ours = match ym_raw::decode::decode(&path) {
            Ok(image) => image,
            Err(error) => {
                println!("{name}\tskipped (ym-raw: {error})");
                failed |= required;
                continue;
            }
        };
        let theirs = match rawler_side::decode(&path) {
            Ok(image) => image,
            Err(error) => {
                println!("{name}\tskipped (rawler: {error})");
                continue;
            }
        };
        let Some(plane) = ours.data.as_u16() else {
            println!("{name}\tskipped (not 16-bit samples)");
            continue;
        };
        if (plane.width, plane.height) != (theirs.width, theirs.height) {
            println!(
                "{name}\tsize {}x{} vs {}x{}",
                plane.width, plane.height, theirs.width, theirs.height
            );
            failed = true;
            continue;
        }
        let different = plane
            .data
            .iter()
            .zip(&theirs.data)
            .filter(|(a, b)| a != b)
            .count();
        println!("{name}\t{} samples\t{different} differ", plane.data.len());
        failed |= different > 0;
        compared += 1;
    }
    println!("{compared} files compared");
    failed |= required && compared == 0;
    ExitCode::from(u8::from(failed))
}
