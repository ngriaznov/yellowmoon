//! Round trips of the synthetic DNG builder (`ym_raw::testgen::dng`, task DN-04) through the DNG
//! probe and decoder (`docs/38-dng-input.md` sections 6.2, 7, 8 and 13).
//!
//! The builder knows what it wrote ([`DngBuilder::truth`]); every configuration the reader reads
//! must come back sample for sample (floats and wide integers through the documented sample map),
//! and every configuration the reader refuses must give its exact refusal. The builder is written
//! from the DNG and TIFF specifications and shares no code with the reader.

use ym_raw::dng::{self, DngInfo, PlaneColor, RawLayout, Stagger};
use ym_raw::error::{DngRefusal, RawError};
use ym_raw::testgen::ArwBuilder;
use ym_raw::testgen::dng::{
    AreaSpec, DngBuilder, DngCfa, DngCodec, DngColour, DngShape, LjpegComponents, Opcode,
    OpcodeEntry, TagValue, parse_opcode_list,
};

fn decode(b: &DngBuilder) -> dng::DngImage {
    dng::decode_bytes(&b.build()).unwrap_or_else(|e| panic!("{b:?}: {e:?} {:?}", e.detail()))
}

fn probe(b: &DngBuilder) -> DngInfo {
    dng::probe_bytes(&b.build()).unwrap_or_else(|e| panic!("{b:?}: {e:?} {:?}", e.detail()))
}

/// Decodes and compares with the builder's own account of the samples.
fn assert_round_trip(b: &DngBuilder) {
    let image = decode(b);
    let truth = b.truth();
    assert_eq!(image.info.width, truth.width, "{b:?}");
    assert_eq!(image.info.height, truth.height, "{b:?}");
    assert_eq!(
        usize::from(image.info.samples_per_pixel),
        truth.samples_per_pixel,
        "{b:?}"
    );
    assert_eq!(
        image.data.len(),
        truth.codes.len() + truth.values.len(),
        "{b:?}"
    );
    assert_eq!(image.info.is_wide(), truth.wide, "{b:?}");
    // The List 1 opcodes act on the decoded samples (DN-10, `docs/38` section 25), so the samples of a
    // file that has some differ from the ones written; `dng_opcodes.rs` checks what they do.
    let list_1_acts = b.opcodes[0].iter().any(|e| e.opcode.id() != 6);
    if !list_1_acts {
        if truth.wide {
            // Floats and wide integers decode to the value written, bit for bit (a 32-bit integer
            // to its f32 rounding).
            let ours = image.data.as_f32().expect("f32 samples");
            if let Some(at) = ours
                .iter()
                .zip(&truth.values)
                .position(|(a, b)| a.to_bits() != b.to_bits())
            {
                panic!(
                    "{b:?}: sample {at} is {} where {} was written",
                    ours[at], truth.values[at]
                );
            }
        } else {
            let ours = image.data.as_u16().expect("16-bit samples");
            if let Some(at) = ours.iter().zip(&truth.codes).position(|(a, b)| a != b) {
                panic!(
                    "{b:?}: sample {at} is {} where {} was written",
                    ours[at], truth.codes[at]
                );
            }
        }
    }
    assert_eq!(image.info.little_endian, b.little_endian);
    assert_eq!(image.info.big_tiff, b.big_tiff);
    assert_eq!(image.info.planar, b.planar && b.samples_per_pixel() > 1);
    assert_eq!(image.info.bits_per_sample, b.bits);
}

fn refusal(b: &DngBuilder) -> DngRefusal {
    match dng::probe_bytes(&b.build()).and_then(|info| {
        dng::decode_bytes(&b.build())?;
        Ok(info)
    }) {
        Err(RawError::Dng(r)) => r,
        other => panic!("{b:?}: expected a refusal, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------------------------
// The sweep
// ---------------------------------------------------------------------------------------------

#[test]
fn two_thousand_random_configurations_decode_to_the_samples_written() {
    // What the sweep reaches, so that it cannot go hollow.
    let mut seen = std::collections::BTreeMap::<String, usize>::new();
    for seed in 0..2000u64 {
        let b = DngBuilder::random(seed);
        assert_round_trip(&b);
        let mut note = |k: String| *seen.entry(k).or_default() += 1;
        note(match &b.shape {
            DngShape::Cfa(c) => format!(
                "cfa {}x{} planes {} layout {}",
                c.rows,
                c.cols,
                c.planes(),
                c.layout
            ),
            DngShape::Linear { colors } => format!("linear {}", colors.len()),
            DngShape::Gray => "gray".into(),
        });
        note(format!(
            "codec {}",
            format!("{:?}", b.codec).split('(').next().unwrap_or("")
        ));
        note(format!("bits {} float {}", b.bits, b.float));
        note(format!("bigtiff {} le {}", b.big_tiff, b.little_endian));
        note(format!(
            "tiles {}",
            matches!(b.storage, ym_raw::testgen::dng::DngStorage::Tiles { .. })
        ));
        note(format!("planar {}", b.planar));
        note(format!("interleave {}", b.row_interleave > 1));
        note(format!("active {}", b.active_area.is_some()));
        note(format!("sub {}", b.in_sub_ifd));
        note(format!("makn {}", b.private_data.is_some()));
        note(format!(
            "opcodes {}",
            b.opcodes.iter().any(|l| !l.is_empty())
        ));
        note(format!("table {}", b.linearization.is_some()));
    }
    for key in [
        "cfa 2x2 planes 3 layout 1",
        "cfa 2x2 planes 4 layout 1",
        "cfa 6x6 planes 3 layout 1",
        "cfa 4x4 planes 3 layout 1",
        "cfa 2x2 planes 3 layout 5",
        "linear 1",
        "linear 2",
        "linear 3",
        "linear 4",
        "gray",
        "codec Uncompressed",
        "codec Ljpeg",
        "codec Deflate",
        "bits 24 float true",
        "bits 32 float false",
        "bits 12 float false",
        "bigtiff true le false",
        "tiles true",
        "planar true",
        "interleave true",
        "active true",
        "sub true",
        "makn true",
        "opcodes true",
        "table true",
    ] {
        assert!(
            seen.get(key).copied().unwrap_or(0) >= 5,
            "the sweep reaches '{key}' only {:?} times: {seen:#?}",
            seen.get(key)
        );
    }
}

#[test]
fn the_same_seed_writes_the_same_bytes() {
    for seed in [0u64, 7, 99, 1234] {
        assert_eq!(
            DngBuilder::random(seed).build(),
            DngBuilder::random(seed).build()
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Layouts (docs/38 section 6.2)
// ---------------------------------------------------------------------------------------------

fn layouts() -> Vec<(&'static str, DngCfa, u32, u32)> {
    let mut out = vec![
        ("RGGB", DngCfa::bayer("RGGB"), 18, 14),
        ("GRBG", DngCfa::bayer("GRBG"), 18, 14),
        ("GBRG", DngCfa::bayer("GBRG"), 18, 14),
        ("BGGR", DngCfa::bayer("BGGR"), 18, 14),
        ("RYYB", DngCfa::bayer("RYYB"), 18, 14),
        ("X-Trans", DngCfa::xtrans(), 30, 24),
        ("Quad Bayer", DngCfa::quad_bayer(), 20, 16),
        ("Nona", DngCfa::block_bayer("RGGB", 3), 30, 24),
        ("Hexadeca", DngCfa::block_bayer("BGGR", 4), 32, 24),
        ("RGBE", DngCfa::rgbe(), 18, 14),
        ("CYGM", DngCfa::cygm(), 18, 14),
        ("RGBW", DngCfa::rgbw(), 18, 14),
        ("one plane", DngCfa::single(2, 2), 18, 14),
        (
            "3 by 5 unnamed",
            DngCfa::from_letters(3, 5, "RGBGRBGRGBRGBGR"),
            31,
            17,
        ),
        (
            "16 by 16",
            DngCfa::from_letters(16, 16, &"RGGB".repeat(64)),
            40,
            34,
        ),
    ];
    for code in 2..=9u8 {
        out.push(("staggered", DngCfa::bayer("RGGB").with_layout(code), 18, 14));
    }
    out
}

#[test]
fn every_mosaic_of_the_layout_table_is_read_back_exactly() {
    for (name, cfa, w, h) in layouts() {
        for codec in [
            DngCodec::Uncompressed,
            DngCodec::Deflate { predictor: 2 },
            DngCodec::Ljpeg {
                predictor: 1,
                components: LjpegComponents::PerSample,
            },
        ] {
            let bits = if matches!(codec, DngCodec::Deflate { .. }) {
                16
            } else {
                14
            };
            let b = DngBuilder::cfa(w, h, cfa.clone())
                .sample_type(bits, false)
                .codec(codec);
            assert_round_trip(&b);
            let info = probe(&b);
            let RawLayout::Cfa(read) = &info.layout else {
                panic!("{name}: not a mosaic");
            };
            assert_eq!(
                (usize::from(read.rows), usize::from(read.cols)),
                (usize::from(cfa.rows), usize::from(cfa.cols)),
                "{name}"
            );
            assert_eq!(usize::from(read.planes), cfa.planes(), "{name}");
            assert_eq!(read.plane_of, cfa.pattern, "{name}");
            let colours: Vec<u8> = read.plane_colors.iter().map(|c| c.code()).collect();
            assert_eq!(colours, cfa.plane_colors, "{name}");
            assert_eq!(read.stagger.code(), cfa.layout, "{name}");
            assert_eq!(read.stagger == Stagger::Rectangular, cfa.layout == 1);
            for (x, y) in [(0, 0), (1, 0), (0, 1), (5, 3), (w - 1, h - 1)] {
                assert_eq!(read.plane_at(x, y), cfa.plane_at(x, y), "{name} ({x},{y})");
            }
        }
    }
}

#[test]
fn mosaics_in_every_lossless_component_layout_decode() {
    for (name, cfa, w, h) in layouts() {
        let (w, h) = (w / 4 * 4, h / 2 * 2);
        for components in [
            LjpegComponents::Columns(2),
            LjpegComponents::Columns(4),
            LjpegComponents::Quad,
        ] {
            for predictor in [1u8, 4, 7] {
                let b = DngBuilder::cfa(w, h, cfa.clone())
                    .sample_type(12, false)
                    .codec(DngCodec::Ljpeg {
                        predictor,
                        components,
                    })
                    .tiles(8, 8);
                let image = decode(&b);
                assert_eq!(image.data, b.truth().codes, "{name} {components:?}");
            }
        }
    }
}

#[test]
fn the_pattern_starts_at_the_active_corner_and_the_reader_moves_it_to_the_stored_origin() {
    for (left, top) in [(0u32, 0u32), (1, 0), (0, 1), (3, 5), (2, 2)] {
        let b = DngBuilder::cfa(24, 20, DngCfa::bayer("RGGB")).active_area([top, left, 20, 24]);
        let info = probe(&b);
        assert_eq!(info.active_area.x, left);
        assert_eq!(info.active_area.y, top);
        let cfa = DngCfa::bayer("RGGB");
        // The file's pattern starts at the active corner (the DNG SDK's reading)...
        let active = info.active_layout().expect("a mosaic");
        for (x, y) in [(0u32, 0u32), (1, 0), (0, 1), (1, 1)] {
            assert_eq!(active.plane_at(x, y), cfa.plane_at(x, y));
        }
        // ...so the stored origin sees the pattern `left` columns and `top` rows before its start.
        let stored = info.layout.cfa().expect("a mosaic");
        for (x, y) in [(0u32, 0u32), (1, 0), (0, 1), (1, 1), (7, 9)] {
            assert_eq!(
                stored.plane_at(x, y),
                cfa.plane_at(x + 2 - left % 2, y + 2 - top % 2)
            );
        }
        // The decoded image is the whole stored image, margins included.
        assert_round_trip(&b);
    }
    let xtrans = DngBuilder::cfa(30, 24, DngCfa::xtrans()).active_area([3, 1, 24, 30]);
    let info = probe(&xtrans);
    let active = info.active_layout().expect("a mosaic");
    assert_eq!(active.plane_at(0, 0), DngCfa::xtrans().plane_at(0, 0));
    let stored = info.layout.cfa().expect("a mosaic");
    assert_eq!(stored.plane_at(1, 3), DngCfa::xtrans().plane_at(0, 0));
}

#[test]
fn linear_raw_with_one_to_four_planes_in_every_storage_and_codec() {
    for planes in 1..=4usize {
        for planar in [false, true] {
            for tiled in [false, true] {
                for (codec, bits) in [
                    (DngCodec::Uncompressed, 8u16),
                    (DngCodec::Uncompressed, 16),
                    (DngCodec::Deflate { predictor: 2 }, 16),
                    (
                        DngCodec::Ljpeg {
                            predictor: 6,
                            components: LjpegComponents::PerSample,
                        },
                        12,
                    ),
                    (
                        DngCodec::Ljpeg {
                            predictor: 1,
                            components: LjpegComponents::PerSample,
                        },
                        16,
                    ),
                ] {
                    let mut b = DngBuilder::linear(21, 13, planes)
                        .sample_type(bits, false)
                        .codec(codec)
                        .planar(planar);
                    b = if tiled { b.tiles(16, 8) } else { b.strips(5) };
                    assert_round_trip(&b);
                    let info = probe(&b);
                    assert_eq!(usize::from(info.layout.planes()), planes);
                    assert_eq!(info.photometric, 34_892);
                    if planes == 1 {
                        assert!(info.layout.is_monochrome());
                    }
                }
            }
        }
    }
    // The plane colours of two and four planes are read from CFAPlaneColor.
    let four = probe(&DngBuilder::linear(8, 8, 4));
    assert_eq!(
        four.layout.plane_colors(),
        [
            PlaneColor::Red,
            PlaneColor::Green,
            PlaneColor::Blue,
            PlaneColor::Cyan
        ]
    );
}

#[test]
fn a_grey_raw_is_a_monochrome_layout() {
    let b = DngBuilder::gray(17, 9);
    assert_round_trip(&b);
    let info = probe(&b);
    assert_eq!(info.photometric, 1);
    assert!(info.layout.is_monochrome());
}

// ---------------------------------------------------------------------------------------------
// Samples and compression
// ---------------------------------------------------------------------------------------------

#[test]
fn integers_of_every_width_in_every_codec_and_container() {
    for (big, le) in [(false, true), (false, false), (true, true), (true, false)] {
        for bits in [1u16, 2, 3, 5, 7, 8, 10, 12, 14, 16, 24, 32] {
            let mut codecs = vec![DngCodec::Uncompressed, DngCodec::Deflate { predictor: 1 }];
            if (2..=16).contains(&bits) {
                codecs.push(DngCodec::Ljpeg {
                    predictor: 1,
                    components: LjpegComponents::PerSample,
                });
            }
            if matches!(bits, 8 | 16 | 32) {
                codecs.extend([2u16, 34_892, 34_893].map(|p| DngCodec::Deflate { predictor: p }));
            }
            for codec in codecs {
                for tiled in [false, true] {
                    let mut b = DngBuilder::cfa(37, 19, DngCfa::bayer("GRBG"))
                        .sample_type(bits, false)
                        .codec(codec.clone())
                        .container(big, le);
                    if bits > 16 {
                        b = b.white_level(vec![f64::from(1u32 << 20)]);
                    }
                    b = if tiled { b.tiles(16, 8) } else { b.strips(7) };
                    assert_round_trip(&b);
                }
            }
        }
    }
}

#[test]
fn floats_of_16_24_and_32_bits_decode_bit_exactly() {
    for (big, le) in [(false, true), (true, false)] {
        for bits in [16u16, 24, 32] {
            for codec in [
                DngCodec::Uncompressed,
                DngCodec::Deflate { predictor: 1 },
                DngCodec::Deflate { predictor: 3 },
                DngCodec::Deflate { predictor: 34_894 },
                DngCodec::Deflate { predictor: 34_895 },
            ] {
                for (shape_planes, planar) in [(0usize, false), (3, false), (3, true)] {
                    for white in [1.0, 4.0, 0.5] {
                        let mut b = if shape_planes == 0 {
                            DngBuilder::cfa(37, 19, DngCfa::bayer("RGGB"))
                        } else {
                            DngBuilder::linear(19, 11, shape_planes).planar(planar)
                        };
                        b = b
                            .sample_type(bits, true)
                            .codec(codec.clone())
                            .container(big, le)
                            .white_level(vec![white])
                            .tiles(16, 8);
                        assert_round_trip(&b);
                        let info = probe(&b);
                        assert_eq!(info.sample_format, dng::samples::SampleFormat::Float);
                    }
                }
            }
        }
    }
}

#[test]
fn a_float_file_keeps_its_levels_in_file_units() {
    let b = DngBuilder::cfa(16, 8, DngCfa::bayer("RGGB"))
        .sample_type(32, true)
        .black_level([2, 2], vec![0.0, 0.01, 0.01, 0.02])
        .white_level(vec![1.5]);
    assert_round_trip(&b);
    let info = probe(&b);
    let phase = info.levels.per_phase(&info.layout);
    // BlackLevel is a RATIONAL, written with limited precision; the levels are not rescaled.
    for (got, want) in phase.black.iter().zip([0.0f32, 0.01, 0.01, 0.02]) {
        assert!((got - want).abs() < 1e-3, "{got} against {want}");
    }
    assert!(info.levels.white.iter().all(|w| *w == 1.5));
}

#[test]
fn floats_above_white_and_below_black_decode_exactly() {
    let values = vec![-0.1, 0.0, 0.5, 1.0, 1.5, 2.9, 3.9, 9.0, 1.0e-6, 1.0e6];
    let b = DngBuilder::cfa(10, 1, DngCfa::bayer("RGGB"))
        .sample_type(32, true)
        .white_level(vec![1.0])
        .samples(values.clone());
    assert_round_trip(&b);
    let image = decode(&b);
    let got = image.data.as_f32().expect("f32 samples");
    for (g, v) in got.iter().zip(&values) {
        assert_eq!(*g, *v as f32);
    }
}

#[test]
fn non_finite_float_samples_are_replaced_where_they_are_read() {
    // NaN and minus infinity become the lowest black level, plus infinity the highest white level.
    let values = vec![0.25, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.5, 4.0];
    let b = DngBuilder::cfa(6, 1, DngCfa::bayer("RGGB"))
        .sample_type(32, true)
        .white_level(vec![1.0])
        .samples(values);
    let image = decode(&b);
    let got = image.data.as_f32().expect("f32 samples");
    assert_eq!(got, [0.25, 0.0, 1.0, 0.0, 0.5, 4.0]);
}

#[test]
fn wide_integers_decode_to_f32() {
    // 24 bits are exact; 32 bits round to the nearest f32.
    let values = vec![0.0, 1.0, 16_777_215.0, 123_456.0];
    let b = DngBuilder::cfa(4, 1, DngCfa::bayer("RGGB"))
        .sample_type(24, false)
        .white_level(vec![16_777_215.0])
        .samples(values.clone());
    assert_round_trip(&b);
    let image = decode(&b);
    let got = image.data.as_f32().expect("f32 samples");
    assert_eq!(got, [0.0, 1.0, 16_777_215.0, 123_456.0]);
    let big = vec![0.0, 4_294_967_295.0, 16_777_217.0, 3_000_000_001.0];
    let b = DngBuilder::cfa(4, 1, DngCfa::bayer("RGGB"))
        .sample_type(32, false)
        .white_level(vec![4_294_967_295.0])
        .samples(big.clone());
    assert_round_trip(&b);
    let image = decode(&b);
    let got = image.data.as_f32().expect("f32 samples");
    for (g, v) in got.iter().zip(&big) {
        assert_eq!(*g, *v as f32);
    }
    // The rounding is to the nearest f32: 16,777,217 sits between 16,777,216 and 16,777,218.
    assert_eq!(got[2], 16_777_216.0);
}

#[test]
fn narrow_samples_and_fill_order() {
    for bits in [1u16, 2, 3, 4, 5, 6, 7, 8, 16] {
        for reversed in [false, true] {
            let mut b = DngBuilder::cfa(19, 7, DngCfa::bayer("RGGB")).sample_type(bits, false);
            b.fill_reversed = reversed;
            assert_round_trip(&b);
            assert_eq!(probe(&b).fill_order_reversed, reversed);
        }
    }
}

#[test]
fn a_linearization_table_is_applied_and_a_short_one_holds_its_last_entry() {
    let mut b = DngBuilder::cfa(16, 8, DngCfa::bayer("RGGB")).sample_type(12, false);
    b.linearization = Some((0..4096u32).map(|i| (i * 16).min(65_535) as u16).collect());
    assert_round_trip(&b);
    b.linearization = Some((0..100u16).map(|i| i * 600).collect());
    assert_round_trip(&b);
    // On samples that are mapped a table is damage.
    let mut wide = DngBuilder::cfa(8, 8, DngCfa::bayer("RGGB")).sample_type(32, false);
    wide.linearization = Some(vec![0, 1, 2]);
    assert!(matches!(refusal(&wide), DngRefusal::Damaged { .. }));
}

#[test]
fn row_interleave_and_tiles_that_do_not_divide_the_image() {
    for k in [2u32, 3, 4] {
        for codec in [
            DngCodec::Uncompressed,
            DngCodec::Deflate { predictor: 2 },
            DngCodec::Ljpeg {
                predictor: 1,
                components: LjpegComponents::PerSample,
            },
        ] {
            let mut b = DngBuilder::cfa(37, 29, DngCfa::bayer("RGGB"))
                .sample_type(16, false)
                .codec(codec)
                .tiles(16, 8);
            b.row_interleave = k;
            assert_round_trip(&b);
            assert_eq!(probe(&b).row_interleave, k);
            b.storage = ym_raw::testgen::dng::DngStorage::Strips { rows: 9 };
            assert_round_trip(&b);
        }
    }
}

#[test]
fn the_raw_image_in_a_subifd_with_or_without_a_preview_decoy() {
    for decoy in [false, true] {
        let mut b = DngBuilder::cfa(24, 16, DngCfa::bayer("RGGB"));
        b.in_sub_ifd = true;
        b.preview_decoy = decoy;
        assert_round_trip(&b);
        assert_eq!(probe(&b).width, 24);
    }
}

/// A lossy codec is supplied by the caller: here a stand-in that stores the samples as bytes, to
/// show the plumbing (compression code, per-chunk call); the real lossy JPEG is in `tests/dng_codecs`
/// of the crate's own tests.
#[test]
fn a_caller_supplied_encoder_is_called_per_chunk() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    let encoder: ym_raw::testgen::dng::ChunkEncoder = Arc::new(move |chunk| {
        counter.fetch_add(1, Ordering::SeqCst);
        chunk.samples.iter().map(|v| *v as u8).collect()
    });
    let b = DngBuilder::cfa(32, 16, DngCfa::bayer("RGGB"))
        .sample_type(8, false)
        .codec(DngCodec::Encoded {
            compression: 1,
            encoder,
        })
        .tiles(16, 8);
    // Compression 1 with byte samples is the uncompressed layout, so it reads back exactly.
    assert_round_trip(&b);
    assert_eq!(calls.load(Ordering::SeqCst), 2 * 2);
}

// ---------------------------------------------------------------------------------------------
// Levels, crops, orientation
// ---------------------------------------------------------------------------------------------

#[test]
fn black_levels_with_every_repeat_and_white_levels_per_plane() {
    // A mosaic: rows * cols values, any repeat.
    for (rows, cols) in [(1u16, 1u16), (2, 2), (3, 3), (2, 3), (6, 6)] {
        let n = usize::from(rows) * usize::from(cols);
        let black: Vec<f64> = (0..n).map(|i| 20.0 + i as f64).collect();
        let b = DngBuilder::cfa(30, 24, DngCfa::xtrans())
            .sample_type(14, false)
            .black_level([rows, cols], black.clone())
            .white_level(vec![15_000.0]);
        let info = probe(&b);
        assert_eq!(info.levels.black_repeat, [rows as u8, cols as u8]);
        assert_eq!(
            info.levels.black,
            black.iter().map(|v| *v as f32).collect::<Vec<_>>()
        );
        assert_eq!(info.levels.white, vec![15_000.0; 3]);
        assert!(info.levels.black_stated && info.levels.white_stated);
    }
    // LinearRaw: one black per plane and repeat cell, one white per plane.
    let b = DngBuilder::linear(12, 8, 3)
        .black_level([1, 1], vec![10.0, 20.0, 30.0])
        .white_level(vec![1000.0, 2000.0, 3000.0]);
    let info = probe(&b);
    assert_eq!(info.levels.black, vec![10.0, 20.0, 30.0]);
    assert_eq!(info.levels.white, vec![1000.0, 2000.0, 3000.0]);
    // Fractional levels (the Pixel files write them) are kept.
    let b = DngBuilder::cfa(8, 8, DngCfa::bayer("RGGB")).black_level([1, 1], vec![64.5]);
    assert_eq!(probe(&b).levels.black, vec![64.5]);
    // Without the tags the levels are the defaults and say so.
    let info = probe(&DngBuilder::cfa(8, 8, DngCfa::bayer("RGGB")).sample_type(12, false));
    assert!(!info.levels.black_stated && !info.levels.white_stated);
    assert_eq!(info.levels.white, vec![4095.0; 3]);
    // Per-row and per-column deltas.
    let mut b = DngBuilder::cfa(8, 6, DngCfa::bayer("RGGB"));
    b.black_delta_h = (0..8).map(|i| f64::from(i) * 0.5).collect();
    b.black_delta_v = (0..6).map(|i| f64::from(i) * -0.25).collect();
    let info = probe(&b);
    assert_eq!(info.levels.black_delta_h.len(), 8);
    assert_eq!(info.levels.black_delta_v.len(), 6);
    assert_eq!(info.levels.black_delta_h[3], 1.5);
    assert_eq!(info.levels.black_delta_v[4], -1.0);
}

#[test]
fn crops_scale_orientation_and_versions() {
    let mut b = DngBuilder::cfa(40, 30, DngCfa::bayer("RGGB")).active_area([2, 4, 28, 36]);
    b.default_crop = Some(([2, 2], [20, 10]));
    b.default_scale = Some([1.0, 2.0]);
    b.orientation = Some(6);
    b.dng_version = [1, 6, 0, 0];
    b.dng_backward_version = [1, 3, 0, 0];
    let info = probe(&b);
    assert_eq!((info.active_area.x, info.active_area.y), (4, 2));
    assert_eq!((info.active_area.width, info.active_area.height), (32, 26));
    // The default crop is relative to the corner of the active area.
    assert_eq!((info.default_crop.x, info.default_crop.y), (6, 4));
    assert_eq!(
        (info.default_crop.width, info.default_crop.height),
        (20, 10)
    );
    assert_eq!(info.default_scale, Some([1.0, 2.0]));
    assert_eq!(info.orientation, 6);
    assert_eq!(info.dng_version, [1, 6, 0, 0]);
    assert_eq!(info.dng_backward_version, Some([1, 3, 0, 0]));
}

// ---------------------------------------------------------------------------------------------
// Colour tags, kind, private data, opcodes
// ---------------------------------------------------------------------------------------------

#[test]
fn every_colour_tag_is_kept_with_its_count() {
    for planes in 1..=4usize {
        let mut b = DngBuilder::linear(8, 8, planes);
        b.colour = Some(DngColour::full(planes));
        let info = probe(&b);
        let colour = DngColour::full(planes);
        let near = |a: &Option<Vec<f64>>, b: &Option<Vec<f64>>| match (a, b) {
            (Some(a), Some(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4)
            }
            (None, None) => true,
            _ => false,
        };
        for i in 0..2 {
            assert!(near(&info.colour.color_matrix[i], &colour.color_matrix[i]));
            assert!(near(
                &info.colour.camera_calibration[i],
                &colour.camera_calibration[i]
            ));
            assert!(near(
                &info.colour.forward_matrix[i],
                &colour.forward_matrix[i]
            ));
            assert_eq!(info.colour.calibration_illuminant[i], colour.illuminant[i]);
        }
        assert!(near(&info.colour.analog_balance, &colour.analog_balance));
        assert!(near(&info.colour.as_shot_neutral, &colour.as_shot_neutral));
        let xy = info.colour.as_shot_white_xy.expect("white xy");
        assert!((xy[0] - 0.3127).abs() < 1e-4 && (xy[1] - 0.329).abs() < 1e-4);
        assert_eq!(info.baseline_exposure, Some(-0.5));
        assert_eq!(info.noise_profile, colour.noise_profile);
    }
}

#[test]
fn the_kind_comes_from_make_model_and_the_export_markers() {
    use dng::DngKind;
    assert_eq!(
        probe(&DngBuilder::cfa(8, 8, DngCfa::bayer("RGGB"))).kind,
        DngKind::Other
    );
    let sony = DngBuilder::cfa(8, 8, DngCfa::bayer("RGGB")).sony("ILCE-7RM4");
    assert_eq!(probe(&sony).kind, DngKind::Sony);
    // The own-export markers win over a Sony make.
    let own = sony.clone().own_export();
    assert_eq!(probe(&own).kind, DngKind::OwnExport);
    let mut named = sony;
    named.profile_name = Some("Yellowmoon".into());
    assert_eq!(probe(&named).kind, DngKind::OwnExport);
}

#[test]
fn the_maker_note_block_is_kept_as_the_converter_writes_it() {
    let arw = ArwBuilder::new("ILCE-7RM4", 64, 48);
    for original_offset in [1006u32, 5358] {
        let b = DngBuilder::cfa(16, 16, DngCfa::bayer("RGGB"))
            .sony("ILCE-7RM4")
            .maker_note_block(&arw, original_offset, &[(*b"SR2 ", vec![1, 2, 3, 4])]);
        let info = probe(&b);
        let data = &info.private_data;
        assert_eq!(&data[..6], b"Adobe\0");
        assert_eq!(&data[6..10], b"MakN");
        let len = u32::from_be_bytes(data[10..14].try_into().expect("four bytes")) as usize;
        assert_eq!(&data[14..16], b"II");
        // The original offset is big-endian whatever the mark says.
        let offset = u32::from_be_bytes(data[16..20].try_into().expect("four bytes"));
        assert_eq!(offset, original_offset);
        let note = &data[20..14 + len];
        assert_eq!(note, arw.maker_note_bytes(original_offset as usize));
        // The note is a Sony maker note directory: its first entry count is sane and its
        // SonyModelID (0xB001) names the A7R IV (model id 0x0164 = 356... the builder's own table).
        let count = u16::from_le_bytes([note[0], note[1]]) as usize;
        assert!(count > 3 && count < 40, "{count} entries");
        // The next sub-block follows the note.
        assert_eq!(&data[14 + len..18 + len], b"SR2 ");
        assert_eq!(data.len(), 14 + len + 8 + 4);
    }
}

#[test]
fn every_opcode_is_stored_whole_in_each_list() {
    for planes in [1u32, 3, 4] {
        let all = Opcode::every_kind(24, 16, planes);
        assert_eq!(all.len(), 14);
        let ids: Vec<u32> = all.iter().map(Opcode::id).collect();
        assert_eq!(ids, (1..=14).collect::<Vec<u32>>());
        for list in 1..=3usize {
            let b = DngBuilder::linear(24, 16, planes as usize).opcodes(list, all.clone());
            let info = probe(&b);
            for (i, bytes) in info.opcode_lists.iter().enumerate() {
                if i + 1 == list {
                    let parsed = parse_opcode_list(bytes).expect("a well-formed list");
                    assert_eq!(parsed.len(), 14);
                    for ((id, version, flags, data), opcode) in parsed.iter().zip(&all) {
                        assert_eq!(*id, opcode.id());
                        assert_eq!(*version, opcode.version());
                        assert_eq!(*flags, 0);
                        assert_eq!(data, &opcode.data());
                    }
                } else {
                    assert!(bytes.is_empty(), "list {} of {list}", i + 1);
                }
            }
            // The pixels of lists 2 and 3 are not touched by the opcodes; list 1 acts on them.
            assert_round_trip(&b);
        }
    }
}

#[test]
fn opcode_flags_and_unknown_opcodes_are_stored_as_written() {
    let mut b = DngBuilder::cfa(16, 16, DngCfa::bayer("RGGB"));
    b.opcodes[1] = vec![
        OpcodeEntry {
            opcode: Opcode::FixVignetteRadial {
                k: [0.1, 0.2, 0.3, 0.4, 0.5],
                center: [0.5, 0.5],
            },
            flags: 1,
        },
        OpcodeEntry {
            opcode: Opcode::Raw {
                id: 999,
                version: [1, 7, 0, 0],
                data: vec![9, 8, 7],
            },
            flags: 0,
        },
        OpcodeEntry {
            opcode: Opcode::MapTable {
                area: AreaSpec::whole(16, 16, 1),
                table: vec![0, 1000, 65_535],
            },
            flags: 3,
        },
    ];
    let info = probe(&b);
    let parsed = parse_opcode_list(&info.opcode_lists[1]).expect("well-formed");
    assert_eq!(
        parsed.iter().map(|p| (p.0, p.2)).collect::<Vec<_>>(),
        vec![(3, 1), (999, 0), (7, 3)]
    );
    assert_eq!(parsed[1].3, vec![9, 8, 7]);
    // The three lists in the raw IFD of a SubIFD file too.
    b.in_sub_ifd = true;
    assert_eq!(probe(&b).opcode_lists[1], info.opcode_lists[1]);
}

// ---------------------------------------------------------------------------------------------
// Refusals (G7) and what is not read yet
// ---------------------------------------------------------------------------------------------

#[test]
fn what_the_reader_refuses_gives_its_exact_refusal() {
    let base = || DngBuilder::cfa(16, 16, DngCfa::bayer("RGGB"));
    // A colour file without ColorMatrix1 or ForwardMatrix1.
    assert_eq!(refusal(&base().colour(None)), DngRefusal::NoColourInfo);
    assert_eq!(
        refusal(&DngBuilder::linear(16, 16, 3).colour(None)),
        DngRefusal::NoColourInfo
    );
    // More than four planes.
    let five = DngCfa {
        rows: 2,
        cols: 3,
        pattern: vec![0, 1, 2, 3, 4, 0],
        plane_colors: vec![0, 1, 2, 3, 4],
        layout: 1,
    };
    assert_eq!(
        refusal(&DngBuilder::cfa(16, 16, five).colour(Some(DngColour::standard(4)))),
        DngRefusal::TooManyPlanes
    );
    assert_eq!(
        refusal(
            &base()
                .raw_tag(0x0115, TagValue::Short(vec![5]))
                .raw_tag(0x0106, TagValue::Short(vec![34_892]))
        ),
        DngRefusal::TooManyPlanes
    );
    // A repeat above 16 by 16.
    let big = DngCfa::from_letters(
        17,
        2,
        &"RGGB"
            .repeat(8)
            .chars()
            .chain("RG".chars())
            .collect::<String>(),
    );
    assert_eq!(
        refusal(&DngBuilder::cfa(40, 40, big)),
        DngRefusal::PatternTooLarge
    );
    // A compression the specification does not define.
    for code in [2u16, 5, 99, 34_712] {
        assert_eq!(
            refusal(&base().raw_tag(0x0103, TagValue::Short(vec![code]))),
            DngRefusal::UnknownCompression,
            "compression {code}"
        );
    }
    // No raw image at all: only an RGB picture.
    assert_eq!(
        refusal(
            &base()
                .raw_tag(0x0106, TagValue::Short(vec![2]))
                .raw_tag(0x0115, TagValue::Short(vec![3]))
                .raw_tag(0x0102, TagValue::Short(vec![8, 8, 8]))
        ),
        DngRefusal::NotARaw
    );
    // An image over the sample ceiling.
    let mut huge = base();
    huge.raw_tags.push((0x0100, TagValue::Long(vec![1 << 20])));
    huge.raw_tags.push((0x0101, TagValue::Long(vec![1 << 20])));
    assert_eq!(refusal(&huge), DngRefusal::TooLarge);
    // SubTileBlockSize other than 1 by 1 is read by a later task.
    let mut sub = base();
    sub.sub_tile_block = [2, 2];
    assert!(matches!(refusal(&sub), DngRefusal::NotYet { .. }));
}

#[test]
fn damage_is_damage_and_a_bad_pattern_is_never_rggb() {
    let base = || DngBuilder::cfa(16, 16, DngCfa::bayer("RGGB"));
    let damaged = |b: DngBuilder| {
        assert!(matches!(refusal(&b), DngRefusal::Damaged { .. }), "{b:?}");
    };
    // Missing, short, long or out-of-range patterns.
    damaged(base().remove_raw_tag(0x828E));
    damaged(base().remove_raw_tag(0x828D));
    damaged(base().raw_tag(0x828E, TagValue::Bytes(vec![0, 1, 1])));
    damaged(base().raw_tag(0x828E, TagValue::Bytes(vec![0, 1, 1, 2, 0])));
    damaged(base().raw_tag(0x828E, TagValue::Bytes(vec![0, 1, 1, 3])));
    damaged(base().raw_tag(0x828E, TagValue::Bytes(vec![0, 0, 0, 0])));
    damaged(base().raw_tag(0xC616, TagValue::Bytes(vec![0, 1, 9])));
    damaged(base().raw_tag(0xC617, TagValue::Short(vec![10])));
    // The active area outside the image, empty or inverted.
    damaged(base().active_area([0, 0, 17, 16]));
    damaged(base().active_area([4, 4, 4, 8]));
    damaged(base().active_area([8, 0, 4, 16]));
    // Chunks outside the file, in the wrong number, empty.
    damaged(base().raw_tag(0x0117, TagValue::Long(vec![u32::MAX])));
    damaged(base().raw_tag(0x0111, TagValue::Long(vec![1, 2])));
    // A levels tag with the wrong number of values.
    damaged(base().black_level([2, 2], vec![1.0, 2.0, 3.0]));
    damaged(base().white_level(vec![1.0, 2.0]));
    damaged(base().raw_tag(0xC619, TagValue::Short(vec![0, 0])));
    // A row interleave beyond the chunk.
    damaged(base().raw_tag(0xC71F, TagValue::Long(vec![99])));
    // A predictor that does not fit the samples.
    let mut deflate = base();
    deflate.codec = DngCodec::Deflate { predictor: 3 };
    damaged(deflate);
    let mut float = base().sample_type(32, true).white_level(vec![1.0]);
    float.codec = DngCodec::Deflate { predictor: 2 };
    damaged(float);
    // Mixed bit depths and a bad planar value.
    damaged(DngBuilder::linear(8, 8, 3).raw_tag(0x0102, TagValue::Short(vec![8, 16, 8])));
    damaged(base().raw_tag(0x011C, TagValue::Short(vec![3])));
    // A white level that is not above black.
    damaged(
        DngBuilder::cfa(8, 8, DngCfa::bayer("RGGB"))
            .sample_type(32, true)
            .black_level([1, 1], vec![2.0])
            .white_level(vec![1.0]),
    );
}

#[test]
fn a_cut_file_is_damaged_never_a_panic() {
    let b = DngBuilder::cfa(32, 24, DngCfa::bayer("RGGB"))
        .codec(DngCodec::Deflate { predictor: 2 })
        .tiles(16, 8);
    let bytes = b.build();
    for len in (0..bytes.len()).step_by(7) {
        let _ = dng::probe_bytes(&bytes[..len]);
        let _ = dng::decode_bytes(&bytes[..len]);
    }
}

// ---------------------------------------------------------------------------------------------
// The ARW-shaped entry points
// ---------------------------------------------------------------------------------------------

#[test]
fn the_pipeline_entry_holds_a_bayer_dng_and_names_what_it_cannot_hold_yet() {
    use ym_raw::decode::{DecodeOptions, decode_bytes};
    use ym_raw::metadata::probe_bytes;
    for (name, cfa, w, h) in layouts() {
        let b = DngBuilder::cfa(w, h, cfa.clone()).sample_type(14, false);
        let bytes = b.build();
        let bayer = cfa.rows == 2
            && cfa.cols == 2
            && cfa.layout == 1
            && cfa.plane_colors == [0, 1, 2]
            && name != "RYYB";
        match probe_bytes(&bytes) {
            Ok(meta) => {
                assert_eq!(meta.decode, ym_raw::layout::DecodeKind::Dng, "{name}");
                // Full resolution, so that a block mosaic is not averaged (DN-08).
                let options = DecodeOptions {
                    block_cfa: ym_raw::layout::BlockCfa::Full,
                    ..DecodeOptions::default()
                };
                let image =
                    decode_bytes(&bytes, &options).unwrap_or_else(|e| panic!("{name}: {e:?}"));
                if image.channels() == 1 {
                    assert_eq!(
                        image.data.u16_plane().data.len(),
                        (w * h) as usize,
                        "{name}"
                    );
                    assert_eq!(image.data.u16_plane().data, b.truth().codes, "{name}");
                } else {
                    // A monochrome file is a grey image of three equal planes.
                    assert_eq!(
                        image.data.u16_plane().data.len(),
                        (w * h * 3) as usize,
                        "{name}"
                    );
                }
            }
            // A layout the pipeline cannot hold today is a typed `NotYet` (DN-08 builds them),
            // never damage and never RGGB.
            Err(RawError::Dng(DngRefusal::NotYet { .. })) => {
                assert!(!bayer, "{name} is a plain Bayer mosaic");
            }
            Err(other) => panic!("{name}: {other:?}"),
        }
    }
    // LinearRaw with three planes is held; the reader holds any count (DN-14 opens four, refuses two).
    for planes in [1usize, 2, 3, 4] {
        let b = DngBuilder::linear(12, 8, planes);
        match probe_bytes(&b.build()) {
            Ok(_) => {}
            Err(RawError::Dng(DngRefusal::NotYet { .. })) => assert_ne!(planes, 3),
            Err(other) => panic!("{planes} planes: {other:?}"),
        }
    }
}

#[test]
fn shapes_report_their_planes() {
    assert_eq!(DngShape::Gray.planes(), 1);
    assert_eq!(DngShape::Cfa(DngCfa::rgbe()).planes(), 4);
    assert_eq!(DngShape::Cfa(DngCfa::xtrans()).samples_per_pixel(), 1);
}

// ---------------------------------------------------------------------------------------------
// DN-15a: several samples per pixel, floats in the wrong byte order, an integer white that is a float
// (`docs/38` section 36)
// ---------------------------------------------------------------------------------------------

/// Sample `k` of every pixel of the interleaved `values`, `spp` samples per pixel.
fn nth_sample<T: Copy>(values: &[T], spp: usize, k: usize) -> Vec<T> {
    values.chunks(spp).map(|p| p[k]).collect()
}

/// A smooth gradient from 0 to a little over 1 with some zeros, as linear light.
fn gradient(w: usize, h: usize, spp: usize) -> Vec<f64> {
    (0..w * h * spp)
        .map(|i| {
            let (p, c) = (i / spp, i % spp);
            let (x, y) = (p % w, p / w);
            if (x + y) % 17 == 0 {
                0.0
            } else {
                ((x * 3 + y * 5 + c * 7) % 61) as f64 / 40.0 + 0.002
            }
        })
        .collect()
}

#[test]
fn a_mosaic_with_two_samples_per_pixel_is_read_from_its_first_sample() {
    let stagger_2x4 = DngCfa::from_letters(2, 4, "RGBGGRGB").with_layout(2);
    let cases = [
        (DngCfa::bayer("RGGB"), [2u16, 2]),
        (DngCfa::bayer("GRBG").with_layout(2), [2, 2]),
        (stagger_2x4, [2, 4]),
    ];
    for (cfa, repeat) in cases {
        for codec in [
            DngCodec::Uncompressed,
            DngCodec::Deflate { predictor: 1 },
            DngCodec::Deflate { predictor: 2 },
            DngCodec::Ljpeg {
                predictor: 1,
                components: LjpegComponents::PerSample,
            },
        ] {
            for (planar, tiles) in [(false, false), (false, true), (true, false), (true, true)] {
                let cells = usize::from(repeat[0]) * usize::from(repeat[1]);
                // Two values per phase, ordered row, column, sample; sample 1 is far from sample 0.
                let black: Vec<f64> = (0..cells * 2)
                    .map(|i| {
                        if i % 2 == 0 {
                            100.0 + (i / 2) as f64
                        } else {
                            900.0
                        }
                    })
                    .collect();
                let mut b = DngBuilder::cfa(37, 21, cfa.clone())
                    .cfa_samples(2)
                    .codec(codec.clone())
                    .planar(planar)
                    .black_level(repeat, black)
                    .white_level(vec![15_000.0, 3_000.0]);
                if tiles {
                    b = b.tiles(16, 8);
                }
                let image = decode(&b);
                let truth = b.truth();
                assert_eq!(image.info.samples_per_pixel, 2, "{b:?}");
                assert_eq!(image.info.used_samples(), 1, "{b:?}");
                assert!(image.info.drops_samples());
                assert_eq!(image.samples_per_pixel(), 1);
                let want = nth_sample(&truth.codes, 2, 0);
                assert_eq!(image.data.as_u16().expect("16-bit"), &want[..], "{b:?}");
                assert_eq!(
                    image.info.levels.black,
                    (0..cells).map(|i| 100.0 + i as f32).collect::<Vec<_>>(),
                    "{b:?}"
                );
                assert_eq!(image.info.levels.white, vec![15_000.0; 3], "{b:?}");
            }
        }
    }
    // A single white level stated for the mosaic applies to the first sample, and floats work too.
    let b = DngBuilder::cfa(16, 8, DngCfa::bayer("RGGB"))
        .cfa_samples(2)
        .sample_type(32, true)
        .samples(gradient(16, 8, 2))
        .white_level(vec![1.0]);
    let image = decode(&b);
    let want = nth_sample(&b.truth().values, 2, 0);
    assert_eq!(image.data.as_f32().expect("f32"), &want[..]);
    assert_eq!(image.info.levels.white, vec![1.0; 3]);
}

#[test]
fn a_mosaic_with_several_samples_in_a_stream_that_cannot_hold_them_is_refused_in_words() {
    for compression in [34_892u16, 52_546] {
        let b = DngBuilder::cfa(16, 8, DngCfa::bayer("RGGB"))
            .cfa_samples(2)
            .raw_tag(0x0103, TagValue::Short(vec![compression]));
        assert_eq!(refusal(&b), DngRefusal::SeveralSamples, "{compression}");
    }
    assert_eq!(
        DngRefusal::SeveralSamples.sentence(),
        "This DNG stores several samples per pixel in a way Yellowmoon can't read."
    );
    // A sample count that does not match BitsPerSample is still damage.
    let b = DngBuilder::cfa(16, 8, DngCfa::bayer("RGGB"))
        .cfa_samples(2)
        .raw_tag(0x0102, TagValue::Short(vec![16, 16, 16]));
    assert!(matches!(refusal(&b), DngRefusal::Damaged { .. }));
}

#[test]
fn floats_in_the_other_byte_order_are_read_in_it() {
    for bits in [16u16, 24, 32] {
        for (big, le) in [(false, true), (true, false)] {
            for codec in [DngCodec::Uncompressed, DngCodec::Deflate { predictor: 1 }] {
                for tiles in [false, true] {
                    let (w, h) = (96usize, 64usize);
                    let mut b = DngBuilder::cfa(w as u32, h as u32, DngCfa::bayer("RGGB"))
                        .sample_type(bits, true)
                        .container(big, le)
                        .codec(codec.clone())
                        .samples(gradient(w, h, 1))
                        .white_level(vec![1.0])
                        .float_order_opposite(true);
                    if tiles {
                        b = b.tiles(32, 16);
                    }
                    let info = probe(&b);
                    assert!(info.float_order_swapped, "{b:?}");
                    assert_round_trip(&b);
                    // The same samples in the header's own order are left alone.
                    let right = b.clone().float_order_opposite(false);
                    assert!(!probe(&right).float_order_swapped, "{right:?}");
                    assert_round_trip(&right);
                }
            }
        }
    }
}

#[test]
fn the_byte_order_rule_never_touches_integers_floats_in_order_or_flat_images() {
    // Integer files in both orders, with any values: never swapped, and `float_order_swapped` is a float fact.
    for (big, le) in [(false, true), (true, false)] {
        let b = DngBuilder::cfa(64, 64, DngCfa::bayer("RGGB")).container(big, le);
        assert!(!probe(&b).float_order_swapped);
        assert_round_trip(&b);
        assert!(
            decode(&b.clone().sample_type(32, false))
                .data
                .as_f32()
                .is_some()
        );
    }
    // An all-zero float image reads the same in both orders: not swapped.
    let b = DngBuilder::cfa(64, 64, DngCfa::bayer("RGGB"))
        .sample_type(32, true)
        .samples(vec![0.0; 64 * 64])
        .white_level(vec![1.0]);
    assert!(!probe(&b).float_order_swapped);
    // Floats with values over many magnitudes (HDR radiance) in the right order are never swapped.
    let wide: Vec<f64> = (0..64 * 64)
        .map(|i| 2f64.powi(i % 30 - 12) * (1.0 + f64::from(i % 7) / 8.0))
        .collect();
    for bits in [24u16, 32] {
        let b = DngBuilder::cfa(64, 64, DngCfa::bayer("RGGB"))
            .sample_type(bits, true)
            .samples(wide.clone())
            .white_level(vec![1.0]);
        assert!(!probe(&b).float_order_swapped, "{bits}");
        assert_round_trip(&b);
    }
    // Float samples that are not floats at all (noise) are plausible in neither order: unchanged.
    let noise: Vec<f64> = (0..64 * 64)
        .map(|i| f64::from(i as u32).sin() * 3.0e38)
        .collect();
    let b = DngBuilder::cfa(64, 64, DngCfa::bayer("RGGB"))
        .sample_type(32, true)
        .samples(noise)
        .white_level(vec![1.0]);
    assert!(!probe(&b).float_order_swapped);
}

#[test]
fn an_integer_white_level_that_is_the_bits_of_a_float_is_read_as_the_float() {
    let one = f64::from(1.0f32.to_bits());
    assert_eq!(one, 1_065_353_216.0);
    for bits in [16u16, 24, 32] {
        for opposite in [false, true] {
            let b = DngBuilder::cfa(96, 64, DngCfa::bayer("RGGB"))
                .sample_type(bits, true)
                .container(true, false)
                .samples(gradient(96, 64, 1))
                .white_level(vec![one])
                .float_order_opposite(opposite);
            let info = probe(&b);
            assert!(info.white_from_float_bits, "{bits} {opposite}");
            assert_eq!(info.levels.white, vec![1.0; 3]);
            assert_eq!(info.float_order_swapped, opposite);
            assert_round_trip(&b);
        }
    }
    // 2.5 as bits, with one value per plane of LinearRaw, floats in order.
    let bits_2_5 = f64::from(2.5f32.to_bits());
    let b = DngBuilder::linear(32, 32, 3)
        .sample_type(32, true)
        .samples(gradient(32, 32, 3))
        .white_level(vec![bits_2_5, bits_2_5, bits_2_5]);
    let info = probe(&b);
    assert_eq!(info.levels.white, vec![2.5; 3]);
    // Integer whites that are what they say stay: 65535 over samples that reach it, small whites, and a pattern that
    // is not a plausible float.
    let up: Vec<f64> = (0..64 * 64).map(|i| (i % 65_536) as f64).collect();
    for white in [65_535.0, 1.0, 4.0, 4_000_000_000.0] {
        let b = DngBuilder::cfa(64, 64, DngCfa::bayer("RGGB"))
            .sample_type(32, true)
            .samples(up.clone())
            .white_level(vec![white]);
        let info = probe(&b);
        assert!(!info.white_from_float_bits, "{white}");
        assert_eq!(info.levels.white, vec![white as f32; 3], "{white}");
    }
    // A white that is a float's bits but far from the data (the data is huge) stays.
    let b = DngBuilder::cfa(64, 64, DngCfa::bayer("RGGB"))
        .sample_type(32, true)
        .samples(up)
        .white_level(vec![one]);
    assert!(!probe(&b).white_from_float_bits);
    // Integer files never take the rule.
    let b = DngBuilder::cfa(16, 16, DngCfa::bayer("RGGB"))
        .sample_type(32, false)
        .white_level(vec![one]);
    assert!(!probe(&b).white_from_float_bits);
}
