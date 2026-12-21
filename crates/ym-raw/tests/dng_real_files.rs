//! Real, openly licensed DNG files that showed the DN-15a reader rules (`docs/38` section 36). The files are never
//! committed: the tests read their folders from the environment and skip when a folder or file is missing.
//!
//! - `YM_DNG_OPEN_DIR`: a folder holding `danyelle-north-vancouver-20200815-9376-hdr.dng` (a darktable 3.2.1 HDR merge,
//!   X-Trans, 32-bit floats in the other byte order, `WhiteLevel` the bits of 1.0), at the top or one folder down.
//! - `YM_DNG_CONVERTED_DIR`: the converter's folders `default`, `uncompressed`, `oldcompat` and `linear`, each with
//!   `s3pro.dng`, `s5pro.dng` and `f550.dng` (Fujifilm Super CCD SR and EXR, two samples per pixel).

use std::path::{Path, PathBuf};
use ym_raw::dng;

fn env_dir(name: &str) -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os(name)?);
    dir.is_dir().then_some(dir)
}

fn find(dir: &Path, name: &str) -> Option<PathBuf> {
    let direct = dir.join(name);
    if direct.is_file() {
        return Some(direct);
    }
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .find_map(|d| find(&d, name))
}

#[test]
fn the_hdr_merge_with_floats_in_the_other_byte_order_reads_as_a_daylight_scene() {
    let Some(dir) = env_dir("YM_DNG_OPEN_DIR") else {
        eprintln!("skipped: YM_DNG_OPEN_DIR is not set");
        return;
    };
    let Some(path) = find(&dir, "danyelle-north-vancouver-20200815-9376-hdr.dng") else {
        eprintln!("skipped: the X-Pro2 HDR file is not in {}", dir.display());
        return;
    };
    let image = dng::decode(&path).expect("the HDR merge decodes");
    let info = &image.info;
    assert!(
        info.float_order_swapped,
        "the floats are in the other byte order"
    );
    assert!(
        info.white_from_float_bits,
        "the integer white is the bits of a float"
    );
    assert_eq!(info.levels.white, vec![1.0; info.levels.white.len()]);
    let samples = image.data.as_f32().expect("f32 samples");
    assert!(samples.iter().all(|v| v.is_finite()));
    let (mut lo, mut hi, mut sum) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f64);
    for v in samples {
        lo = lo.min(*v);
        hi = hi.max(*v);
        sum += f64::from(*v);
    }
    let mean = sum / samples.len() as f64;
    eprintln!(
        "X-Pro2 HDR: samples {lo} to {hi}, mean {mean:.5}, white {:?}",
        info.levels.white
    );
    assert!(
        lo >= -0.5 && hi <= 64.0,
        "the samples are linear light near 0 to 1"
    );
    assert!(
        mean > 0.005 && mean < 0.9,
        "a daylight scene, not black: mean {mean}"
    );
}

#[test]
fn super_ccd_files_open_from_their_first_sample_in_every_converter_set() {
    let Some(dir) = env_dir("YM_DNG_CONVERTED_DIR") else {
        eprintln!("skipped: YM_DNG_CONVERTED_DIR is not set");
        return;
    };
    let mut seen = 0;
    for set in ["default", "uncompressed", "oldcompat"] {
        for name in ["s3pro", "s5pro", "f550"] {
            let path = dir.join(set).join(format!("{name}.dng"));
            if !path.is_file() {
                eprintln!("skipped: {}", path.display());
                continue;
            }
            let image = dng::decode(&path).unwrap_or_else(|e| panic!("{}: {e:?}", path.display()));
            let info = &image.info;
            assert_eq!(info.samples_per_pixel, 2, "{}", path.display());
            assert_eq!(info.used_samples(), 1);
            let data = image.data.as_u16().expect("16-bit samples");
            assert_eq!(
                data.len() as u64,
                u64::from(info.width) * u64::from(info.height)
            );
            let max = u32::from(*data.iter().max().expect("samples"));
            eprintln!(
                "{set}/{name}: {}x{} cfa {:?} black {:?} white {:?} max sample {max}",
                info.width,
                info.height,
                info.layout.cfa().map(|c| (c.rows, c.cols, c.planes)),
                info.levels.black,
                info.levels.white
            );
            // Samples may reach above the stated white level (the F550EXR's reach 4094 over a white of 3900).
            assert!(max > 0, "{}", path.display());
            seen += 1;
        }
    }
    eprintln!("{seen} Super CCD files read");
}
