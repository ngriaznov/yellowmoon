//! Fuzzes the DNG probe (`docs/38-dng-input.md` section 7.8, gate G9): the container walker for
//! classic TIFF and BigTIFF, the raw IFD choice, the colour filter layout, the levels, the storage
//! lists, the colour tags and the opcode and private data blobs, then the ARW-shaped probe the
//! pipeline calls. Seed the corpus with `cargo run -p ym-raw --features testgen --example gen_seeds
//! -- --fuzz-root crates/ym-raw/fuzz/corpus` (files of `testgen::dng::DngBuilder`).
//! Property: no panic, no hang, no allocation beyond the ceiling for any bytes; a success describes
//! a consistent file, a failure is a typed error with a message.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ym_raw::dng::{self, RawLayout};
use ym_raw::tiff::MemSource;

fuzz_target!(|data: &[u8]| {
    let _ = dng::sniff(&MemSource(data));
    match dng::probe_bytes(data) {
        Ok(info) => {
            let planes = usize::from(info.layout.planes());
            assert!((1..=4).contains(&planes));
            assert!(info.width > 0 && info.height > 0);
            assert!((1..=4).contains(&info.samples_per_pixel));
            assert_eq!(info.layout.plane_colors().len(), planes);
            if let RawLayout::Cfa(cfa) = &info.layout {
                assert_eq!(
                    cfa.plane_of.len(),
                    usize::from(cfa.rows) * usize::from(cfa.cols)
                );
                assert!(cfa.plane_of.iter().all(|p| usize::from(*p) < planes));
                let _ = cfa.bayer_2x2();
                let _ = cfa.plane_at(info.width - 1, info.height - 1);
            }
            let (offsets, counts) = info.storage.chunks();
            assert_eq!(offsets.len(), counts.len());
            assert!(info.active_area.fits_in(info.width, info.height));
            assert!(info.default_crop.fits_in(info.width, info.height));
            let phase = info.levels.per_phase(&info.layout);
            assert!(phase.rows > 0 && phase.cols > 0);
            let _ = phase.black_at(info.width - 1, info.height - 1, 0);
            let _ = info.active_layout();
            let _ = info.crop_layout();
        }
        Err(error) => {
            let _ = error.to_string();
            let _ = error.kind();
            let _ = error.detail();
        }
    }
    // The ARW-shaped probe, which a DNG enters through (the pipeline's way in).
    if let Err(error) = ym_raw::metadata::probe_bytes(data) {
        let _ = error.to_string();
        let _ = error.kind();
    }
});
