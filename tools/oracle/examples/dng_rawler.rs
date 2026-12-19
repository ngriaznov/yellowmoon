//! G1 against rawler (LGPL, test oracle only): compares the DNG reader of `ym-raw` with rawler on
//! the public DNGs of `tools/fetch/dng-samples.sh`.
//!
//! ```text
//! cargo run -p oracle --release --example dng_rawler -- testdata/dng/*/*
//! ```
//!
//! Per file it prints the samples compared and the differences (the whole stored image, after the
//! LinearizationTable), then how rawler's active area, crop, levels and orientation compare with
//! ours. Exit status 1 when any sample differs or a file cannot be compared.

use std::path::PathBuf;

use rawler::RawImageData;

fn main() {
    let mut failed = 0;
    for path in std::env::args().skip(1).map(PathBuf::from) {
        let name = path
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        let ours = match ym_raw::dng::decode(&path) {
            Ok(image) => image,
            Err(e) => {
                println!("{name}: ours refused: {e}");
                failed += 1;
                continue;
            }
        };
        let p = path.clone();
        let result = std::panic::catch_unwind(move || rawler::decode_file(&p));
        let theirs = match result {
            Ok(Ok(image)) => image,
            Ok(Err(e)) => {
                println!("{name}: rawler cannot read it: {e}");
                failed += 1;
                continue;
            }
            Err(_) => {
                println!("{name}: rawler panicked");
                failed += 1;
                continue;
            }
        };
        let RawImageData::Integer(data) = &theirs.data else {
            println!("{name}: rawler returned floating-point data");
            failed += 1;
            continue;
        };
        let Some(ours_data) = ours.data.as_u16() else {
            println!("{name}: floating-point or wide samples (not compared here)");
            failed += 1;
            continue;
        };
        let info = &ours.info;
        let spp = usize::from(info.samples_per_pixel);
        let mut line = format!("{name}: ");
        if (theirs.width, theirs.height, theirs.cpp)
            == (info.width as usize, info.height as usize, spp)
            && data.len() == ours_data.len()
        {
            let different = data.iter().zip(ours_data).filter(|(a, b)| a != b).count();
            line += &format!("compared {} differences {different}", data.len());
            if different > 0 {
                // rawler dithers the output of a LinearizationTable (it adds noise of up to one
                // table step); LibRaw and the DNG specification do a plain lookup. A difference
                // is explained when the file has a table and no sample is further off than the
                // widest step of that table.
                let widest = info.levels.linearization.as_ref().map(|table| {
                    table
                        .windows(2)
                        .map(|w| u32::from(w[0].abs_diff(w[1])))
                        .max()
                        .unwrap_or(0)
                });
                // A dithered 65535 can wrap round to a small value in rawler: those are rawler's
                // overflow, not a difference in reading.
                let wrapped = data
                    .iter()
                    .zip(ours_data)
                    .filter(|(a, b)| **b == u16::MAX && u32::from(**a) <= widest.unwrap_or(0))
                    .count();
                let off = data
                    .iter()
                    .zip(ours_data)
                    .filter(|(a, b)| !(**b == u16::MAX && u32::from(**a) <= widest.unwrap_or(0)))
                    .map(|(a, b)| u32::from(a.abs_diff(*b)))
                    .max()
                    .unwrap_or(0);
                match widest {
                    Some(step) if off <= step => {
                        line += &format!(
                            " (rawler dithers the LinearizationTable: largest difference {off}, widest table step {step}, {wrapped} dithered 65535 wrapped)"
                        )
                    }
                    _ => {
                        line +=
                            &format!(" (largest difference {off}, widest table step {widest:?})");
                        failed += 1;
                    }
                }
            }
        } else {
            line += &format!(
                "shape differs: rawler {}x{}x{} ours {}x{}x{}",
                theirs.width, theirs.height, theirs.cpp, info.width, info.height, spp
            );
            failed += 1;
        }
        println!("{line}");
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
    }
    std::process::exit(i32::from(failed > 0));
}
