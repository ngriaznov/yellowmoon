//! Fuzzes the decode of a whole RAF (`docs/39-fuji-raf.md`, gate G7): the probe, the three
//! uncompressed packings and the compressed stream, through the call the pipeline makes. Seed the
//! corpus with `gen_seeds --fuzz-root` (files of `testgen::raf::RafBuilder`).
//! Property: no panic, no hang, a failure is a typed error, and a file that cannot fill an image
//! does not get one: a success has at most eight samples per byte of input. A failure allocates no
//! more than that either, which the nightly job checks with `-malloc_limit_mb`.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ym_raw::decode::{DecodeOptions, decode_bytes};

fuzz_target!(|data: &[u8]| {
    // The other containers have their own targets.
    if !data.starts_with(ym_raw::raf::probe::MAGIC) {
        return;
    }
    match decode_bytes(data, &DecodeOptions::default()) {
        Ok(image) => {
            let pixels = image.meta.width as usize * image.meta.height as usize;
            assert_eq!(image.data.len(), pixels);
            assert!(pixels <= data.len() * 8);
        }
        Err(error) => {
            let _ = error.to_string();
            let _ = error.kind();
            let _ = error.detail();
        }
    }
});
