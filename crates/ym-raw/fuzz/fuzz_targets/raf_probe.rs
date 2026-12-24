//! Fuzzes the RAF probe (`docs/39-fuji-raf.md` section 2, gate G7): the header, the tag block, the
//! private TIFF directory, the EXIF and maker note of the embedded JPEG, then the common probe a
//! RAF enters through. Seed the corpus with `gen_seeds --fuzz-root` (files of
//! `testgen::raf::RafBuilder`).
//! Property: no panic, no hang, no allocation beyond the ceiling for any bytes; a success
//! describes a consistent file, a failure is a typed error with a message.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ym_raw::raf;

fuzz_target!(|data: &[u8]| {
    match raf::probe_bytes(data) {
        Ok(info) => {
            let pixels = u64::from(info.width) * u64::from(info.height);
            assert!(info.width > 0 && info.height > 0 && pixels <= ym_raw::layout::MAX_PIXELS);
            assert!(matches!(info.bits, 12 | 14 | 16));
            assert!(info.crop.fits_in(info.width, info.height));
            assert!(info.black.len() == if info.mosaic.is_xtrans() { 36 } else { 4 });
            assert!(info.black.iter().all(|&b| b < info.white));
            assert!(info.strip_offset + info.strip_length <= data.len() as u64);
            assert!(info.jpeg.offset + info.jpeg.length <= data.len() as u64);
            let _ = info.mosaic.color_at(info.width as usize - 1, info.height as usize - 1);
        }
        Err(error) => {
            let _ = error.to_string();
            let _ = error.kind();
            let _ = error.detail();
        }
    }
    match ym_raw::metadata::probe_bytes(data) {
        Ok(meta) => {
            let _ = meta.layout();
        }
        Err(error) => {
            let _ = error.to_string();
            let _ = error.kind();
        }
    }
});
