//! Prints what the DNG reader finds in each file given: kind, layout, storage, levels, crops.
//!
//! ```text
//! cargo run -p ym-raw --release --example dng_dump -- testdata/dng/*/*.dng
//! ```
//!
//! With `--decode` it also decodes the pixels and prints their range. With `--out DIR` it writes
//! the whole decoded image of each file as little-endian `u16` (`<name>.u16`) next to a small
//! JSON description (`<name>.json`); `tools/oracle/dng_compare.py` reads both. `black` and `white` in
//! it are the levels read from the file, `used_black` and `used_white` those the pipeline takes.

use std::path::PathBuf;

fn main() {
    let mut decode = false;
    let mut out: Option<PathBuf> = None;
    let mut files: Vec<PathBuf> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--decode" {
            decode = true;
        } else if arg == "--out" {
            out = args.next().map(PathBuf::from);
        } else {
            files.push(PathBuf::from(arg));
        }
    }
    for file in files {
        println!("== {}", file.display());
        match ym_raw::dng::probe(&file) {
            Err(error) => println!("   probe: {error} [{:?}]", error.detail()),
            Ok(info) => {
                println!(
                    "   {:?} {} / {} / {:?}  v{:?}  {}x{} spp {} bits {} comp {} photo {} planar {} bigtiff {} le {}",
                    info.kind,
                    info.make,
                    info.model,
                    info.unique_camera_model,
                    info.dng_version,
                    info.width,
                    info.height,
                    info.samples_per_pixel,
                    info.bits_per_sample,
                    info.compression,
                    info.photometric,
                    info.planar,
                    info.big_tiff,
                    info.little_endian
                );
                println!("   layout {:?}", info.layout);
                println!(
                    "   storage {}",
                    match &info.storage {
                        ym_raw::metadata::RawStorage::Strips {
                            offsets,
                            rows_per_strip,
                            ..
                        } => format!("{} strips of {} rows", offsets.len(), rows_per_strip),
                        ym_raw::metadata::RawStorage::Tiles {
                            offsets,
                            tile_width,
                            tile_length,
                            ..
                        } => format!("{} tiles of {}x{}", offsets.len(), tile_width, tile_length),
                    }
                );
                println!(
                    "   active {:?} crop {:?} orient {} interleave {} scale {:?}",
                    info.active_area,
                    info.default_crop,
                    info.orientation,
                    info.row_interleave,
                    info.default_scale
                );
                println!(
                    "   levels repeat {:?} black {:?} dh {} dv {} white {:?} lin {}",
                    info.levels.black_repeat,
                    info.levels.black,
                    info.levels.black_delta_h.len(),
                    info.levels.black_delta_v.len(),
                    info.levels.white,
                    info.levels.linearization.as_ref().map_or(0, Vec::len)
                );
                println!(
                    "   colour cm {} fm {} illum {:?} neutral {:?} baseline {:?} opcodes {:?} private {}",
                    info.colour.color_matrix.iter().flatten().count(),
                    info.colour.forward_matrix.iter().flatten().count(),
                    info.colour.calibration_illuminant,
                    info.colour.as_shot_neutral,
                    info.baseline_exposure,
                    info.opcode_lists.iter().map(Vec::len).collect::<Vec<_>>(),
                    info.private_data.len()
                );
                if let Some(dir) = &out {
                    write_out(dir, &file);
                }
                if decode {
                    let started = std::time::Instant::now();
                    match ym_raw::dng::decode(&file) {
                        Ok(image) => {
                            let (min, max) = match &image.data {
                                ym_raw::dng::DngPixels::U16(d) => {
                                    let (lo, hi) =
                                        d.iter().fold((u16::MAX, 0u16), |(lo, hi), v| {
                                            (lo.min(*v), hi.max(*v))
                                        });
                                    (f64::from(lo), f64::from(hi))
                                }
                                ym_raw::dng::DngPixels::F32(d) => d
                                    .iter()
                                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                                        (lo.min(f64::from(*v)), hi.max(f64::from(*v)))
                                    }),
                            };
                            println!(
                                "   decoded {} samples min {min} max {max} in {:?}",
                                image.data.len(),
                                started.elapsed()
                            );
                        }
                        Err(error) => println!("   decode: {error} [{:?}]", error.detail()),
                    }
                }
            }
        }
    }
}

/// Writes the decoded samples and a JSON description of `file` into `dir`.
fn write_out(dir: &std::path::Path, file: &std::path::Path) {
    let Ok(image) = ym_raw::dng::decode(file) else {
        return;
    };
    let name = file
        .file_stem()
        .map_or_else(|| "dng".to_string(), |s| s.to_string_lossy().into_owned());
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let (bytes, ext): (Vec<u8>, &str) = match &image.data {
        ym_raw::dng::DngPixels::U16(d) => (d.iter().flat_map(|v| v.to_le_bytes()).collect(), "u16"),
        ym_raw::dng::DngPixels::F32(d) => (d.iter().flat_map(|v| v.to_le_bytes()).collect(), "f32"),
    };
    let _ = std::fs::write(dir.join(format!("{name}.{ext}")), bytes);
    let info = &image.info;
    let read = info.levels_replaced.as_deref().unwrap_or(&info.levels);
    let json = serde_json::json!({
        "width": info.width,
        "height": info.height,
        "spp": info.samples_per_pixel,
        "active": [info.active_area.x, info.active_area.y, info.active_area.width, info.active_area.height],
        "crop": [info.default_crop.x, info.default_crop.y, info.default_crop.width, info.default_crop.height],
        "orientation": info.orientation,
        "black_repeat": info.levels.black_repeat,
        "black": read.black,
        "white": read.white,
        "used_black": info.levels.black,
        "used_white": info.levels.white,
        "layout": format!("{:?}", info.layout),
    });
    let _ = std::fs::write(dir.join(format!("{name}.json")), json.to_string());
}
