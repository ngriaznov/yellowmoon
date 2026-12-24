//! The RAF reader on synthetic files (`docs/39-fuji-raf.md`, RF-02 and gate RF-G3). The real files
//! are in `raf_real.rs`.

use proptest::prelude::*;
use ym_raw::decode::{DecodeOptions, decode_bytes};
use ym_raw::error::RawError;
use ym_raw::layout::{CfaColor, CfaPattern, DecodeKind, Layout, Rect};
use ym_raw::metadata::{self, probe_bytes};
use ym_raw::raf::codec::CodecMosaic;
use ym_raw::raf::{self, RafCompression, RafMosaic, compressed, uncompressed::Packing};
use ym_raw::testgen::RafCodecEncoder;
use ym_raw::testgen::raf::{LAYOUT_BGGR, RafBuilder, XTRANS_STORED, pack};

const W: u32 = 48;
const H: u32 = 24;

fn samples(bits: u32) -> Vec<u16> {
    (0..W * H)
        .map(|i| ((i * 7919 + 13) % (1 << bits)) as u16)
        .collect()
}

fn decoded(file: &[u8]) -> Vec<u16> {
    let image = decode_bytes(file, &DecodeOptions::default()).expect("decode");
    image.data.as_u16().expect("u16").data.clone()
}

fn error_of(file: &[u8]) -> RawError {
    decode_bytes(file, &DecodeOptions::default()).expect_err("refused")
}

#[test]
fn an_xtrans_file_probes_and_decodes() {
    let values = samples(14);
    let file = RafBuilder::xtrans(W, H, 14, &values).build();
    let info = raf::probe_bytes(&file).expect("probe");
    assert_eq!(info.model, "X-T3");
    assert_eq!((info.width, info.height, info.bits), (W, H, 14));
    assert_eq!(info.compression, RafCompression::Uncompressed);
    assert_eq!(info.black, vec![1022; 36]);
    assert_eq!(info.white, 16383);
    assert_eq!(info.as_shot_grb, [302, 600, 450]);
    assert_eq!(info.standard_whites.len(), 2);
    assert_eq!(info.standard_whites[1].illuminant, 21);
    assert_eq!(info.standard_whites[1].grb, [302, 658, 473]);
    assert_eq!(info.exposure_offset_ev, Some(-0.72));
    assert_eq!(info.dynamic_range, Some(200));
    assert_eq!(info.aspect, Some([2, 3]));
    assert_eq!(info.lens.distortion.as_deref().map(<[_]>::len), Some(3));
    assert_eq!(
        info.crop,
        Rect {
            x: 4,
            y: 2,
            width: W - 8,
            height: H - 4
        }
    );
    // The stored table is turned round: raw (0, 0) is the last stored entry.
    let RafMosaic::XTrans { table } = &info.mosaic else {
        panic!("X-Trans");
    };
    for y in 0..12usize {
        for x in 0..12usize {
            let stored = XTRANS_STORED[35 - ((y % 6) * 6 + x % 6)];
            assert_eq!(table[(y % 6) * 6 + x % 6], stored);
            assert_eq!(info.mosaic.color_at(x, y).tiff_code(), stored);
        }
    }

    let meta = probe_bytes(&file).expect("probe");
    assert_eq!(
        meta.decode,
        DecodeKind::Raf {
            compression: RafCompression::Uncompressed
        }
    );
    assert_eq!(meta.iso, Some(400));
    assert_eq!(meta.orientation, 1);
    assert_eq!(meta.wb_as_shot, Some([600.0, 302.0, 302.0, 450.0]));
    let Layout::Cfa {
        cfa, levels, crop, ..
    } = meta.layout()
    else {
        panic!("a 6 by 6 layout");
    };
    assert_eq!((cfa.rows, cfa.cols, cfa.planes), (6, 6, 3));
    assert_eq!(crop, Some(info.crop));
    assert_eq!(levels.black_at(5, 7, 0), 1022.0);
    assert_eq!(levels.white_of(1), 16383.0);
    for y in 0..6u32 {
        for x in 0..6u32 {
            let colour = info.mosaic.color_at(x as usize, y as usize);
            assert_eq!(cfa.plane_at(x, y), colour.tiff_code());
        }
    }
    assert_eq!(decoded(&file), values);
}

#[test]
fn bayer_files_decode_in_every_packing() {
    for bits in [12, 14, 16] {
        let values = samples(bits);
        let builder = RafBuilder::bayer(W, H, bits, &values);
        assert_eq!(decoded(&builder.build()), values, "{bits} bits");
    }
    let values = samples(14);
    let mut packed = RafBuilder::bayer(W, H, 14, &values);
    packed.strip = pack(&values, Packing::High14);
    assert_eq!(decoded(&packed.build()), values);
}

#[test]
fn the_two_bayer_layouts_are_rggb_and_bggr() {
    let mut builder = RafBuilder::bayer(W, H, 12, &samples(12));
    let meta = probe_bytes(&builder.build()).expect("probe");
    assert!(matches!(
        meta.layout(),
        Layout::Bayer {
            pattern: CfaPattern::RGGB,
            ..
        }
    ));
    assert_eq!(meta.cfa, CfaPattern::RGGB);
    assert_eq!(meta.wb_as_shot, Some([600.0, 302.0, 302.0, 450.0]));

    builder.model = "X10".to_owned();
    builder.layout = LAYOUT_BGGR;
    let file = builder.build();
    let meta = probe_bytes(&file).expect("probe");
    assert_eq!(meta.cfa, CfaPattern::BGGR);
    assert_eq!(meta.wb_as_shot, Some([450.0, 302.0, 302.0, 600.0]));
    let info = raf::probe_bytes(&file).expect("probe");
    assert_eq!(info.mosaic.color_at(0, 0), CfaColor::Blue);
}

#[test]
fn a_raf_is_known_by_its_bytes_and_not_by_its_name() {
    let file = RafBuilder::bayer(W, H, 12, &samples(12)).build();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("renamed.ARW");
    std::fs::write(&path, &file).expect("write");
    let meta = metadata::probe(&path).expect("probe");
    assert!(meta.raf.is_some() && meta.dng.is_none());
    let preview = metadata::read_preview(&path)
        .expect("preview")
        .expect("a JPEG");
    assert!(preview.starts_with(&[0xFF, 0xD8, 0xFF]));
}

#[test]
fn a_compressed_file_probes_in_full_and_its_stream_is_checked() {
    for (mode, kind) in [
        (RafCompression::Lossless, "raf_lossless"),
        (RafCompression::Lossy, "raf_lossy"),
    ] {
        let mut builder = RafBuilder::xtrans(W, H, 14, &samples(14));
        builder.compression = mode;
        builder.strip = vec![0x49; 700];
        let file = builder.build();
        let meta = probe_bytes(&file).expect("probe");
        assert_eq!(meta.decode.id(), kind);
        assert_eq!(meta.raf.as_deref().map(|i| i.compression), Some(mode));
        // The strip is no stream at all.
        let error = error_of(&file);
        assert!(matches!(error, RawError::Corrupt { .. }), "{error:?}");

        let params = compressed::StripParams {
            width: W as usize,
            height: H as usize,
            bits: 14,
            mosaic: meta.raf.as_deref().expect("raf").mosaic.clone(),
            compression: mode,
        };
        assert!(compressed::decode(&builder.strip, &params).is_err());
    }
}

/// Real encoded streams in a container, through the public entry point, both mosaics.
#[test]
fn compressed_files_decode_through_the_container() {
    let (width, height) = (768u32, 12u32);
    let values: Vec<u16> = (0..width * height)
        .map(|i| (1000 + i % 977) as u16)
        .collect();
    let xtrans: [CfaColor; 36] =
        std::array::from_fn(|i| CfaColor::from_tiff_code(XTRANS_STORED[35 - i]).expect("a colour"));
    for (mut builder, mosaic) in [
        (
            RafBuilder::bayer(width, height, 14, &values),
            CodecMosaic::Bayer(CfaPattern::RGGB),
        ),
        (
            RafBuilder::xtrans(width, height, 14, &values),
            CodecMosaic::XTrans(xtrans),
        ),
    ] {
        let encoded = RafCodecEncoder::new(768, 12, 14, mosaic).encode(&values);
        builder.compression = RafCompression::Lossless;
        builder.strip = encoded.strip;
        assert_eq!(decoded(&builder.build()), values, "{mosaic:?}");
    }
}

#[test]
fn old_bodies_and_unknown_layouts_are_refused_with_the_sentence() {
    let sentence = "This Fujifilm camera's raw files are not supported. Yellowmoon reads the X and GFX cameras.";
    let refused = |builder: &RafBuilder| {
        let error = probe_bytes(&builder.build()).expect_err("refused");
        assert_eq!(error.to_string(), sentence, "{}", builder.model);
        assert_eq!(error.kind(), "unsupported");
    };
    let base = RafBuilder::bayer(W, H, 12, &samples(12));
    for model in [
        "FinePix X100",
        "FinePix HS50EXR",
        "FinePix S5Pro",
        "FinePixS2Pro",
        "DBP for GX680",
        "",
    ] {
        let mut builder = base.clone();
        builder.model = model.to_owned();
        refused(&builder);
    }
    for layout in [[128, 129, 130, 131], [0, 1, 2, 1], [1, 2, 1, 0]] {
        let mut builder = base.clone();
        builder.layout = layout;
        refused(&builder);
    }
    // The full-resolution readout of an EXR sensor is not a plain Bayer mosaic.
    let mut large = base.clone();
    large.model = "X10".to_owned();
    large.layout = LAYOUT_BGGR;
    (large.width, large.height) = (4032, 3016);
    refused(&large);
}

#[test]
fn damaged_files_are_corrupt() {
    let values = samples(14);
    let good = RafBuilder::xtrans(W, H, 14, &values);
    let corrupt = |file: &[u8], what: &str| {
        let error = error_of(file);
        assert!(
            matches!(error, RawError::Corrupt { .. }),
            "{what}: {error:?}"
        );
    };
    let file = good.build();
    for keep in [16, 100, 112, 148, 300, file.len() / 2, file.len() - 1] {
        corrupt(&file[..keep], &format!("cut to {keep}"));
    }
    for at in [84, 88, 92, 96, 100, 104, 108] {
        let mut broken = file.clone();
        broken[at..at + 4].copy_from_slice(&u32::MAX.to_be_bytes());
        corrupt(&broken, &format!("header word at {at}"));
    }
    let change = |edit: &dyn Fn(&mut RafBuilder), what: &str| {
        let mut builder = good.clone();
        edit(&mut builder);
        corrupt(&builder.build(), what);
    };
    change(&|b| b.strip.truncate(b.strip.len() - 2), "short strip");
    change(&|b| b.strip.push(0), "long strip");
    change(&|b| b.bits = 13, "bits");
    change(&|b| b.width = 0, "zero width");
    change(&|b| b.width = 60_000, "too large");
    change(&|b| b.crop_size = (H as u16, W as u16), "crop");
    change(&|b| b.black = vec![20_000; 36], "black above white");
    change(&|b| b.black = vec![1022; 4], "four black levels");
    change(&|b| b.as_shot = [302, 0, 450], "zero white");
    change(&|b| b.xtrans = Some(vec![1; 36]), "table counts");
    change(&|b| b.xtrans = Some(vec![3; 36]), "table colours");
    change(&|b| b.xtrans = Some(vec![1; 35]), "table length");
    change(&|b| b.xtrans = None, "no table");
    assert!(matches!(
        probe_bytes(b"FUJIFILMCCD-RAW "),
        Err(RawError::Corrupt { .. })
    ));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    #[test]
    fn mutated_and_cut_files_never_panic(
        xtrans in any::<bool>(),
        edits in proptest::collection::vec((any::<proptest::sample::Index>(), any::<u8>()), 0..24),
        keep in any::<proptest::sample::Index>(),
        cut in any::<bool>(),
    ) {
        let values = samples(12);
        let mut file = if xtrans {
            RafBuilder::xtrans(W, H, 12, &values).build()
        } else {
            RafBuilder::bayer(W, H, 12, &values).build()
        };
        for (index, value) in edits {
            let at = index.index(file.len());
            file[at] = value;
        }
        if cut {
            file.truncate(keep.index(file.len()));
        }
        let _ = decode_bytes(&file, &DecodeOptions::default());
    }
}
