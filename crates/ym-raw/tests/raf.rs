//! The RAF reader on synthetic files (`docs/39-fuji-raf.md`, RF-02 and gate RF-G3). The real files
//! are in `raf_real.rs`.

use proptest::prelude::*;
use ym_raw::decode::{DecodeOptions, decode_bytes};
use ym_raw::error::{RafRefusal, RawError};
use ym_raw::layout::{CfaColor, CfaPattern, DecodeKind, Layout, Rect};
use ym_raw::metadata::{self, probe_bytes};
use ym_raw::raf::codec::CodecMosaic;
use ym_raw::raf::{self, RafCompression, RafMosaic, compressed, uncompressed::Packing};
use ym_raw::testgen::RafCodecEncoder;
use ym_raw::testgen::raf::{
    LAYOUT_BGGR, RafBuilder, XTRANS_STORED, invalid_lens_tables, lens_tables, pack,
};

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
    assert_eq!(info.lens.distortion.as_deref().map(<[_]>::len), Some(19));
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

/// Every mode, depth and mosaic of the builder through the public entry point.
#[test]
fn the_builder_writes_every_mode_and_depth() {
    let (width, height) = (768u32, 12u32);
    for bits in [12, 14, 16] {
        let values: Vec<u16> = (0..width * height)
            .map(|i| ((i * 31 + i / 768 * 101) % (1 << bits)) as u16)
            .collect();
        for builder in [
            RafBuilder::xtrans(width, height, bits, &values),
            RafBuilder::bayer(width, height, bits, &values),
        ] {
            for quantizers in [None, Some(&[0u8, 3, 1][..])] {
                let mut builder = builder.clone();
                let encoded = builder.compress(&values, quantizers);
                assert_eq!(
                    decoded(&builder.build()),
                    encoded.decoded.data,
                    "{bits} bits {:?}",
                    builder.compression
                );
            }
        }
    }
}

#[test]
fn every_phase_of_the_xtrans_table_probes_and_the_codec_holds_two() {
    let (width, height) = (768u32, 12u32);
    let values: Vec<u16> = (0..width * height)
        .map(|i| (1000 + i % 977) as u16)
        .collect();
    let base = RafBuilder::xtrans(width, height, 14, &values);
    let base_info = raf::probe_bytes(&base.build()).expect("probe");
    let mut held = Vec::new();
    for (dx, dy) in (0..6).flat_map(|dy| (0..6).map(move |dx| (dx, dy))) {
        let mut builder = base.clone();
        builder.shift_xtrans(dx, dy);
        let file = builder.build();
        let info = raf::probe_bytes(&file).expect("probe");
        for (x, y) in (0..6).flat_map(|y| (0..6).map(move |x| (x, y))) {
            assert_eq!(
                info.mosaic.color_at(x, y),
                base_info.mosaic.color_at(x + dx, y + dy),
                "shift {dx},{dy}"
            );
        }
        assert_eq!(decoded(&file), values);

        // The same table on a compressed file: refused as not supported, or one of the two that
        // round trip. A stream that is nothing but a phase says which.
        let mut compressed = builder.clone();
        compressed.compression = RafCompression::Lossless;
        match error_of(&compressed.build()) {
            RawError::Raf(RafRefusal::CompressedMosaic) => {}
            RawError::Corrupt { .. } => {
                compressed.compress(&values, None);
                assert_eq!(decoded(&compressed.build()), values, "shift {dx},{dy}");
                if !held.contains(&info.mosaic) {
                    held.push(info.mosaic);
                }
            }
            other => panic!("shift {dx},{dy}: {other:?}"),
        }
    }
    assert_eq!(held.len(), 2);
}

/// X-T1, X-T10, X70 and X20 have a table the compressed data cannot hold. The camera is read, so
/// the sentence must not say otherwise, and the file is not damaged.
#[test]
fn a_compressed_file_with_another_phase_is_refused_as_not_supported() {
    let values = samples(14);
    let mut builder = RafBuilder::xtrans(W, H, 14, &values);
    builder.model = "X-T1".to_owned();
    builder.compression = RafCompression::Lossless;
    builder.shift_xtrans(1, 0);
    let file = builder.build();
    assert!(probe_bytes(&file).is_ok());
    let error = error_of(&file);
    assert!(
        matches!(error, RawError::Raf(RafRefusal::CompressedMosaic)),
        "{error:?}"
    );
    assert_eq!(
        error.to_string(),
        "Yellowmoon can't read this compressed Fujifilm file. It reads this camera's uncompressed files."
    );
    assert_eq!(error.kind(), "unsupported");
}

#[test]
fn the_tags_the_builder_varies_are_read_back() {
    let values = samples(14);
    let mut builder = RafBuilder::xtrans(W, H, 14, &values);
    builder.crop_16_9();
    builder.orientation = 6;
    builder.exposure = (-200, 100);
    builder.dynamic_range = 400;
    builder.whites = vec![302, 400, 700, 17, 302, 600, 500, 21];
    builder.lens.chromatic_aberration = Some(vec![[-1, 1000], [2, 1000]]);
    builder.lens.vignetting = Some(vec![[100, 1], [90, 1], [80, 1], [70, 1]]);
    let file = builder.build();
    let info = raf::probe_bytes(&file).expect("probe");
    assert_eq!(info.aspect, Some([9, 16]));
    assert!(info.crop.fits_in(W, H));
    let ratio = f64::from(info.crop.width) / f64::from(info.crop.height);
    assert!((ratio - 16.0 / 9.0).abs() < 0.15, "{:?}", info.crop);
    assert_eq!(info.orientation, 6);
    assert_eq!(info.exposure_offset_ev, Some(-2.0));
    assert_eq!(info.dynamic_range, Some(400));
    assert_eq!(info.standard_whites[0].grb, [302, 400, 700]);
    assert_eq!(info.standard_whites[1].grb, [302, 600, 500]);
    assert_eq!(info.lens, builder.lens);
    assert_eq!(decoded(&file), values);
}

/// Every damaged variant: a typed error, or (when only the bits of a stream moved) an image of the
/// right size. Never a panic.
#[test]
fn every_damaged_variant_of_the_builder_is_handled() {
    let (width, height) = (1536u32, 24u32);
    let values: Vec<u16> = (0..width * height)
        .map(|i| ((i * 7919 + i / 1536) % 16384) as u16)
        .collect();
    let plain = [
        RafBuilder::xtrans(width, height, 14, &values),
        RafBuilder::bayer(width, height, 14, &values),
    ];
    let mut builders = plain.to_vec();
    for quantizers in [None, Some(&[2u8, 0][..])] {
        for mut builder in plain.clone() {
            builder.compress(&values, quantizers);
            builders.push(builder);
        }
    }
    for builder in builders {
        assert!(decode_bytes(&builder.build(), &DecodeOptions::default()).is_ok());
        let damaged = builder.damaged();
        assert!(damaged.len() > 25);
        for case in damaged {
            let what = format!("{:?} {}", builder.compression, case.name);
            match decode_bytes(&case.file, &DecodeOptions::default()) {
                Ok(image) => {
                    assert!(!case.refused, "{what}: decoded");
                    assert_eq!(image.data.len(), values.len(), "{what}");
                }
                Err(error) => assert!(
                    matches!(error, RawError::Corrupt { .. }),
                    "{what}: {error:?}"
                ),
            }
        }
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

/// The header models of the public files of every body that is refused: FinePix, EXR, Super CCD
/// and the GX680 back (none of those files is fetched).
const REFUSED_MODELS: [&str; 30] = [
    "DBP for GX680",
    "FinePix E550",
    "FinePix E900",
    "FinePix F550EXR",
    "FinePix F600EXR",
    "FinePix F700",
    "FinePix F770EXR",
    "FinePix F900EXR",
    "FinePix HS10 HS11",
    "FinePix HS20EXR",
    "FinePix HS30EXR",
    "FinePix HS33EXR",
    "FinePix HS50EXR",
    "FinePix S1",
    "FinePix S100FS",
    "FinePix S200EXR",
    "FinePix S2Pro",
    "FinePix S3Pro",
    "FinePix S5000",
    "FinePix S5200",
    "FinePix S5500",
    "FinePix S5600",
    "FinePix S5Pro",
    "FinePix S6000fd",
    "FinePix S6500fd",
    "FinePix S7000",
    "FinePix S9500",
    "FinePix S9600",
    "FinePix SL1000",
    "",
];

#[test]
fn the_builders_lens_tables_are_applied_and_the_invalid_ones_are_not() {
    let base = RafBuilder::xtrans(768, 516, 14, &vec![0; 768 * 516]);
    for knots in [8, 9, 11] {
        let mut builder = base.clone();
        builder.lens = lens_tables(knots, builder.crop_size);
        let info = raf::probe_bytes(&builder.build()).expect("probe");
        let lens = info.lens_correction().expect("tables");
        assert!(
            lens.distortion.is_some()
                && lens.chromatic_aberration.is_some()
                && lens.vignetting.is_some(),
            "{knots} knots: {lens:?}"
        );
    }
    let mut builder = base;
    builder.lens = invalid_lens_tables();
    let info = raf::probe_bytes(&builder.build()).expect("probe");
    assert!(info.lens_correction().is_none());
}

#[test]
fn a_finepix_name_of_an_x_body_is_read() {
    let mut builder = RafBuilder::bayer(W, H, 12, &samples(12));
    for model in ["FinePix X100", "FinePix X10", "X100S"] {
        builder.model = model.to_owned();
        assert_eq!(probe_bytes(&builder.build()).expect(model).model, model);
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
    for model in REFUSED_MODELS {
        let mut builder = base.clone();
        builder.model = model.to_owned();
        refused(&builder);
        // Many of these bodies have no TIFF in the CFA block; the camera is judged first.
        let mut file = builder.build();
        let cfa = u32::from_be_bytes(*file[100..].first_chunk().expect("header")) as usize;
        file[cfa..cfa + 8].fill(0);
        let error = probe_bytes(&file).expect_err("refused");
        assert_eq!(error.to_string(), sentence, "{model} without a TIFF");
        assert_eq!(error_of(&file).to_string(), sentence, "{model}");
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
