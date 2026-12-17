//! Fuzzes the DNG pixel decoders (`docs/38-dng-input.md` sections 7.3 and 7.4, gate G9): the probe
//! and every decoder it dispatches to (uncompressed, lossless JPEG, Deflate with its predictors,
//! lossy JPEG, JPEG XL) for every layout, then the ARW-shaped decode the pipeline calls. Seed the
//! corpus with `gen_seeds --fuzz-root` (files of `testgen::dng::DngBuilder`).
//! Property: no panic, no hang, no allocation beyond the ceiling for any bytes; a success has
//! exactly `width * height * samples_per_pixel` samples, a failure is a typed error.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ym_raw::decode::{DecodeOptions, decode_bytes};
use ym_raw::dng;

fuzz_target!(|data: &[u8]| {
    match dng::decode_bytes(data) {
        Ok(image) => {
            let info = &image.info;
            assert_eq!(
                image.data.len() as u64,
                u64::from(info.width) * u64::from(info.height) * u64::from(info.samples_per_pixel)
            );
            let _ = image.sample(0, 0, 0);
            let _ = image.rect(info.active_area);
        }
        Err(error) => {
            let _ = error.to_string();
            let _ = error.kind();
            let _ = error.detail();
        }
    }
    // The pipeline's decode: the same file through the ARW-shaped types.
    match decode_bytes(data, &DecodeOptions::default()) {
        Ok(image) => {
            assert_eq!(image.pixel_width(), image.meta.width as usize);
            assert_eq!(image.pixel_height(), image.meta.height as usize);
        }
        Err(error) => {
            let _ = error.to_string();
            let _ = error.kind();
        }
    }
});
