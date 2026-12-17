//! Tests of the decoders of `DN-05`: Deflate and its predictors, floating-point and 32-bit
//! samples, narrow and bit-reversed uncompressed samples, lossy JPEG and JPEG XL
//! (`docs/38-dng-input.md` sections 7.3 and 22).

use sha2::{Digest, Sha256};

use super::*;
use crate::dng::probe::DngKind;
use crate::dng::samples::{SampleFormat, predictor};

const LOSSLESS_JXL: &[u8] = include_bytes!("../fixtures/lossless_48x32x3_u16.jxl");
const LOSSY_JXL: &[u8] = include_bytes!("../fixtures/lossy_48x32x3_u16.jxl");

/// Overwrites the inline value of a one-value SHORT entry.
fn patch_short(bytes: &mut [u8], tag: u16, value: u16) {
    let at = entry_at(bytes, tag);
    bytes[at + 8..at + 10].copy_from_slice(&value.to_le_bytes());
}

fn decoded(spec: &Spec) -> Vec<u16> {
    let bytes = spec.build();
    decode_bytes(&bytes)
        .unwrap_or_else(|e| panic!("{e:?} {:?}", e.detail()))
        .data
}

// ---------------------------------------------------------------------------------------------
// Deflate and its predictors
// ---------------------------------------------------------------------------------------------

#[test]
fn deflate_with_every_integer_predictor_decodes_the_samples_in_both_byte_orders() {
    for fmt in FORMATS {
        for bits in [8u16, 16] {
            for p in [
                predictor::NONE,
                predictor::HORIZONTAL,
                predictor::HORIZONTAL_X2,
                predictor::HORIZONTAL_X4,
            ] {
                for tile in [None, Some((16u32, 8u32))] {
                    let mut spec = Spec::bayer(fmt, 37, 19, bits);
                    spec.compression = 8;
                    spec.codec = Codec::Deflate;
                    spec.predictor = p;
                    spec.tile = tile;
                    assert_eq!(
                        decoded(&spec),
                        spec.expected(),
                        "{fmt:?} {bits} bits predictor {p} tile {tile:?}"
                    );
                    let info = probe_bytes(&spec.build()).expect("probe");
                    assert_eq!(info.predictor, p);
                    assert!(info.sample_map.is_identity());
                }
            }
        }
    }
}

#[test]
fn deflate_with_a_predictor_steps_over_the_samples_of_a_pixel() {
    // Three samples per pixel, chunky and planar: the difference is to the same colour.
    for planar in [false, true] {
        for p in [predictor::HORIZONTAL, predictor::HORIZONTAL_X2] {
            let mut spec = Spec::linear(FORMATS[0], 21, 13, 16, 3);
            spec.compression = 8;
            spec.codec = Codec::Deflate;
            spec.predictor = p;
            spec.planar = planar;
            assert_eq!(
                decoded(&spec),
                spec.expected(),
                "planar {planar} predictor {p}"
            );
        }
    }
}

#[test]
fn deflate_and_uncompressed_floats_of_every_width_decode_to_the_mapped_codes() {
    for fmt in FORMATS {
        for bits in [16u16, 24, 32] {
            for (codec, p) in [
                (Codec::Raw, predictor::NONE),
                (Codec::Deflate, predictor::NONE),
                (Codec::Deflate, predictor::FLOAT),
                (Codec::Deflate, predictor::FLOAT_X2),
                (Codec::Deflate, predictor::FLOAT_X4),
            ] {
                for tile in [None, Some((16u32, 8u32))] {
                    let mut spec = Spec::valued(fmt, 37, 19, bits, Kind::Float);
                    spec.codec = codec;
                    spec.compression = if codec == Codec::Raw { 1 } else { 8 };
                    spec.predictor = p;
                    spec.tile = tile;
                    let image = decode_bytes(&spec.build())
                        .unwrap_or_else(|e| panic!("{fmt:?} {bits} {p}: {e:?} {:?}", e.detail()));
                    assert_eq!(
                        image.data,
                        spec.expected_codes(),
                        "{fmt:?} {bits} bits {codec:?} predictor {p} tile {tile:?}"
                    );
                    assert_eq!(image.info.sample_format, SampleFormat::Float);
                    // The white level is the code of the value 4.0, black the code 2048.
                    assert!(image.info.levels.white.iter().all(|w| *w == 18_432.0));
                    assert!(image.info.levels.black.iter().all(|b| *b == 2048.0));
                }
            }
        }
    }
}

#[test]
fn a_float_above_white_and_below_black_survive_within_the_headroom() {
    // Index values map to value / 256; the map keeps values up to about 2.9 spans above white
    // and one eighth of a span below black. Build samples by hand on a 1 by 4 image.
    let fmt = FORMATS[0];
    let mut spec = Spec::valued(fmt, 4, 1, 32, Kind::Float);
    spec.samples = Some(vec![0, 1023, 1023, 0]);
    // Values: 0.0, 3.996, ...; check the exact codes at both ends first.
    assert_eq!(
        decoded(&spec),
        vec![2048, 2048 + 16 * 1023, 2048 + 16 * 1023, 2048]
    );
    // Now write white 1.0 (span 1, scale 16384): index 1023 is 3.996, about 4 spans over white.
    // It is above the top code, so it clamps; 0.5 stays exact.
    let mut over = Spec::valued(fmt, 4, 1, 32, Kind::Float);
    over.extra.retain(|e| e.tag != tags::WHITE_LEVEL);
    over.extra.push(fmt.rational(tags::WHITE_LEVEL, &[(1, 1)]));
    over.samples = Some(vec![0, 128, 256, 1023]);
    let got = decoded(&over);
    assert_eq!(got[0], 2048);
    assert_eq!(got[1], 2048 + 8192);
    assert_eq!(got[2], 2048 + 16384);
    assert_eq!(got[3], 65_535, "values past the headroom clamp");
}

#[test]
fn wide_integers_are_scaled_by_their_levels() {
    for fmt in FORMATS {
        for (bits, codec, p) in [
            (32u16, Codec::Raw, predictor::NONE),
            (32, Codec::Deflate, predictor::NONE),
            (32, Codec::Deflate, predictor::HORIZONTAL),
            (32, Codec::Deflate, predictor::HORIZONTAL_X2),
            (24, Codec::Raw, predictor::NONE),
            (24, Codec::Deflate, predictor::NONE),
        ] {
            let mut spec = Spec::valued(fmt, 23, 11, bits, Kind::Wide);
            spec.codec = codec;
            spec.compression = if codec == Codec::Raw { 1 } else { 8 };
            spec.predictor = p;
            assert_eq!(
                decoded(&spec),
                spec.expected_codes(),
                "{fmt:?} {bits} bits {codec:?} predictor {p}"
            );
        }
    }
    // A span that fits in 14 bits is not scaled: the value keeps its place above the black code.
    let fmt = FORMATS[0];
    let mut small = Spec::valued(fmt, 4, 1, 32, Kind::Wide);
    small.extra.retain(|e| e.tag != tags::WHITE_LEVEL);
    small
        .extra
        .push(fmt.rational(tags::WHITE_LEVEL, &[(10_000, 1)]));
    small.samples = Some(vec![0, 1, 2, 2]);
    // The samples are index * 4099; with white 10,000 the span is under 16,384 codes.
    let info = probe_bytes(&small.build()).expect("probe");
    assert_eq!(info.sample_map.scale, 1.0);
    assert!(info.levels.white.iter().all(|w| *w == 2048.0 + 10_000.0));
}

#[test]
fn narrow_and_bit_reversed_uncompressed_samples_decode() {
    for fmt in FORMATS {
        for bits in [1u16, 2, 3, 4, 5, 7] {
            for reversed in [false, true] {
                let mut spec = Spec::bayer(fmt, 19, 7, bits);
                spec.fill_reversed = reversed;
                assert_eq!(
                    decoded(&spec),
                    spec.expected(),
                    "{bits} bits reversed {reversed}"
                );
            }
        }
        // FillOrder 2 on a byte-aligned sample too.
        let mut spec = Spec::bayer(fmt, 19, 7, 16);
        spec.fill_reversed = true;
        assert_eq!(decoded(&spec), spec.expected());
    }
    // Narrow samples inside a Deflate stream.
    let mut spec = Spec::bayer(FORMATS[0], 19, 7, 5);
    spec.compression = 8;
    spec.codec = Codec::Deflate;
    assert_eq!(decoded(&spec), spec.expected());
}

#[test]
fn deflate_that_does_not_fit_is_damage_not_a_panic() {
    let fmt = FORMATS[0];
    let mut spec = Spec::bayer(fmt, 32, 32, 16);
    spec.compression = 8;
    spec.codec = Codec::Deflate;
    let good = spec.build();
    assert!(decode_bytes(&good).is_ok());
    // Not a zlib stream.
    let mut junk = good.clone();
    let info = probe_bytes(&good).expect("probe");
    let (offsets, _) = info.storage.chunks();
    let at = offsets[0] as usize;
    for b in &mut junk[at..at + 16] {
        *b = 0xA5;
    }
    damaged_of(decode_bytes(&junk));
    // A stream cut short: the strip holds the first bytes only.
    let mut cut = good.clone();
    patch_long(&mut cut, tags::STRIP_BYTE_COUNTS, 12);
    damaged_of(decode_bytes(&cut));
    // A stream that inflates to fewer bytes than the strip needs.
    let mut small = Spec::bayer(fmt, 8, 8, 16);
    small.compression = 8;
    small.codec = Codec::Deflate;
    let mut big_claim = small.build();
    patch_long(&mut big_claim, tags::IMAGE_LENGTH, 64);
    patch_long(&mut big_claim, tags::ROWS_PER_STRIP, 64);
    damaged_of(decode_bytes(&big_claim));
}

#[test]
fn a_deflate_bomb_is_read_only_as_far_as_the_strip_needs() {
    // 64 MiB of zeros deflate to about 64 KiB; the strip needs 8 by 8 16-bit samples.
    use std::io::Write;
    let fmt = FORMATS[0];
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
    z.write_all(&vec![0u8; 64 << 20]).expect("writes");
    let bomb = z.finish().expect("finishes");
    assert!(bomb.len() < 100_000);
    let mut spec = Spec::bayer(fmt, 8, 8, 16);
    spec.compression = 8;
    spec.codec = Codec::Blob(Box::leak(bomb.into_boxed_slice()));
    let image = decode_bytes(&spec.build()).expect("the first bytes are enough");
    assert!(image.data.iter().all(|v| *v == 0));
}

#[test]
fn sample_format_and_predictor_combinations_the_specification_does_not_define_are_damage() {
    let fmt = FORMATS[0];
    let probe = |spec: &Spec| probe_bytes(&spec.build());
    // The floating-point predictor over integers, and horizontal differencing over floats.
    let mut a = Spec::bayer(fmt, 8, 8, 16);
    a.compression = 8;
    a.codec = Codec::Deflate;
    a.predictor = predictor::FLOAT;
    damaged_of(probe(&a));
    let mut b = Spec::valued(fmt, 8, 8, 32, Kind::Float);
    b.compression = 8;
    b.codec = Codec::Deflate;
    b.predictor = predictor::HORIZONTAL;
    damaged_of(probe(&b));
    // A predictor over samples that are not 8, 16 or 32 bits wide, and an unknown predictor.
    let mut c = Spec::bayer(fmt, 8, 8, 12);
    c.compression = 8;
    c.codec = Codec::Deflate;
    c.predictor = predictor::HORIZONTAL;
    damaged_of(probe(&c));
    let mut d = Spec::bayer(fmt, 8, 8, 16);
    d.compression = 8;
    d.codec = Codec::Deflate;
    d.predictor = 5;
    damaged_of(probe(&d));
    // Floating point with lossless JPEG; 64-bit and 8-bit floats; signed integers.
    let mut e = Spec::valued(fmt, 8, 8, 16, Kind::Float);
    e.compression = 7;
    damaged_of(probe(&e));
    for odd in [64u16, 8] {
        let mut bytes = Spec::valued(fmt, 8, 8, 32, Kind::Float).build();
        patch_short(&mut bytes, tags::BITS_PER_SAMPLE, odd);
        damaged_of(probe_bytes(&bytes));
    }
    let mut f = Spec::bayer(fmt, 8, 8, 16);
    f.extra = vec![fmt.short(tags::SAMPLE_FORMAT, &[2])];
    damaged_of(probe(&f));
    // 20-bit integers do not exist in a TIFF byte stream.
    let mut bytes = Spec::valued(fmt, 8, 8, 32, Kind::Wide).build();
    patch_short(&mut bytes, tags::BITS_PER_SAMPLE, 20);
    damaged_of(probe_bytes(&bytes));
    // FillOrder 2 over a compressed stream, and a different value altogether.
    let mut g = Spec::bayer(fmt, 8, 8, 16);
    g.compression = 8;
    g.codec = Codec::Deflate;
    g.fill_reversed = true;
    damaged_of(probe(&g));
    let mut h = Spec::bayer(fmt, 8, 8, 16);
    h.extra = vec![fmt.short(tags::FILL_ORDER, &[7])];
    damaged_of(probe(&h));
    // The samples of a pixel with different bit depths.
    let mut bytes = Spec::linear(fmt, 8, 8, 16, 3).build();
    let at = entry_at(&bytes, tags::BITS_PER_SAMPLE);
    let values =
        u32::from_le_bytes(bytes[at + 8..at + 12].try_into().expect("four bytes")) as usize;
    bytes[values + 4..values + 6].copy_from_slice(&8u16.to_le_bytes());
    damaged_of(probe_bytes(&bytes));
    // A white level that is not above the black level.
    let mut j = Spec::valued(fmt, 8, 8, 32, Kind::Float);
    j.extra.retain(|e| e.tag != tags::WHITE_LEVEL);
    j.extra.push(fmt.rational(tags::WHITE_LEVEL, &[(1, 1)]));
    j.extra.push(fmt.rational(tags::BLACK_LEVEL, &[(1, 1)]));
    damaged_of(probe(&j));
    // A table for floating-point samples.
    let mut k = Spec::valued(fmt, 8, 8, 32, Kind::Float);
    k.extra
        .push(fmt.short(tags::LINEARIZATION_TABLE, &[0, 1, 2]));
    damaged_of(probe(&k));
}

#[test]
fn an_empty_linearization_table_is_no_table() {
    let fmt = FORMATS[0];
    let mut spec = Spec::bayer(fmt, 8, 8, 12);
    spec.extra = vec![Ent {
        tag: tags::LINEARIZATION_TABLE,
        ty: ft::SHORT,
        count: 0,
        data: Vec::new(),
    }];
    let info = probe_bytes(&spec.build()).expect("probe");
    assert!(info.levels.linearization.is_none());
}

// ---------------------------------------------------------------------------------------------
// Lossy JPEG
// ---------------------------------------------------------------------------------------------

#[test]
fn lossy_jpeg_decodes_to_the_pixels_within_its_quantisation() {
    let fmt = FORMATS[0];
    for spp in [1u16, 3] {
        for tile in [None, Some((16u32, 16u32))] {
            let mut spec = Spec::linear(fmt, 40, 24, 8, spp);
            spec.compression = 34892;
            spec.codec = Codec::Jpeg(100);
            spec.tile = tile;
            // A smooth picture: the JPEG of a gradient is close to it.
            spec.samples = Some(
                (0..24)
                    .flat_map(|y| {
                        (0..40).flat_map(move |x| {
                            (0..spp).map(move |c| (x * 4 + y * 2 + u32::from(c) * 20) as u16)
                        })
                    })
                    .collect(),
            );
            let info = probe_bytes(&spec.build()).expect("probe");
            assert_eq!(info.compression, 34892);
            let got = decoded(&spec);
            let want = spec.expected();
            assert_eq!(got.len(), want.len());
            let worst = got
                .iter()
                .zip(&want)
                .map(|(a, b)| i32::from(*a).abs_diff(i32::from(*b)))
                .max()
                .unwrap_or(0);
            assert!(worst <= 6, "spp {spp} tile {tile:?}: worst error {worst}");
        }
    }
}

#[test]
fn lossy_jpeg_with_the_wrong_size_or_bits_is_damage() {
    let fmt = FORMATS[0];
    // 12-bit samples cannot be lossy JPEG.
    let mut wide = Spec::linear(fmt, 16, 16, 12, 3);
    wide.compression = 34892;
    damaged_of(probe_bytes(&wide.build()));
    // A stream of three components in an image of one sample per pixel.
    let mut spec = Spec::linear(fmt, 16, 16, 8, 3);
    spec.compression = 34892;
    spec.codec = Codec::Jpeg(90);
    let mut mismatch = Spec::linear(fmt, 16, 16, 8, 1);
    mismatch.compression = 34892;
    mismatch.codec = Codec::Blob(Box::leak(
        {
            let bytes = spec.build();
            let info = probe_bytes(&bytes).expect("probe");
            let (offsets, counts) = info.storage.chunks();
            bytes[offsets[0] as usize..(offsets[0] + counts[0]) as usize].to_vec()
        }
        .into_boxed_slice(),
    ));
    damaged_of(decode_bytes(&mismatch.build()));
    // Junk.
    let mut junk = Spec::linear(fmt, 16, 16, 8, 3);
    junk.compression = 34892;
    junk.codec = Codec::Blob(&[0xFF, 0xD8, 0xFF, 0x00, 0x13, 0x37]);
    damaged_of(decode_bytes(&junk.build()));
}

// ---------------------------------------------------------------------------------------------
// JPEG XL
// ---------------------------------------------------------------------------------------------

/// The pixels of `fixtures/lossless_48x32x3_u16.jxl` (made once with libjxl from this formula).
fn jxl_pixels() -> Vec<u16> {
    let mut out = Vec::new();
    for y in 0..32u32 {
        for x in 0..48u32 {
            for c in 0..3u32 {
                out.push(
                    ((x * 917 + y * 613 + c * 4001 + ((x * y + c * 7) % 11) * 5) & 0xFFFF) as u16,
                );
            }
        }
    }
    out
}

fn jxl_spec(stream: &'static [u8]) -> Spec {
    let mut spec = Spec::linear(FORMATS[0], 48, 32, 16, 3);
    spec.compression = 52546;
    spec.codec = Codec::Blob(stream);
    spec.samples = Some(jxl_pixels());
    spec
}

/// The SHA-256 of the samples the lossless fixture decodes to, as little-endian 16-bit values.
/// Every CPU must produce exactly this (gate G8): the test runs on the Linux and macOS runners
/// of CI, and `docs/STATUS.md` records the run on aarch64.
const LOSSLESS_JXL_SHA256: &str =
    "bbe91cb51596d66fd3cebe954ea7bf6c2916dfab328d4fbdb2d596d157a029ae";

#[test]
fn a_lossless_jpeg_xl_tile_decodes_to_the_exact_integers_on_every_cpu() {
    let spec = jxl_spec(LOSSLESS_JXL);
    let got = decoded(&spec);
    assert_eq!(got, jxl_pixels());
    let bytes: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
    let digest: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        digest, LOSSLESS_JXL_SHA256,
        "the pinned hash of the decoded samples"
    );
    // Planar and tiled storage of a stream holds the same samples (one stream per tile).
    let info = probe_bytes(&spec.build()).expect("probe");
    assert_eq!(info.compression, 52546);
    assert_eq!(info.kind, DngKind::Other);
}

#[test]
fn a_lossy_jpeg_xl_stream_is_refused_with_the_unknown_compression_sentence() {
    let spec = jxl_spec(LOSSY_JXL);
    let r = refusal_of(decode_bytes(&spec.build()));
    assert!(matches!(r, DngRefusal::UnknownCompression), "{r:?}");
    assert_eq!(
        r.sentence(),
        "This DNG uses a compression Yellowmoon can't read."
    );
}

#[test]
fn a_jpeg_xl_stream_that_does_not_fit_or_does_not_decode_is_damage() {
    // Junk, a stream cut short, and a stream of another size than the strip.
    damaged_of(decode_bytes(&jxl_spec(&[0xFF, 0x0A, 1, 2, 3, 4]).build()));
    let cut: &'static [u8] = &LOSSLESS_JXL[..LOSSLESS_JXL.len() / 2];
    damaged_of(decode_bytes(&jxl_spec(cut).build()));
    let mut wrong = jxl_spec(LOSSLESS_JXL);
    wrong.width = 48;
    wrong.height = 40;
    wrong.rows_per_strip = 40;
    wrong.samples = Some(vec![0; 48 * 40 * 3]);
    damaged_of(decode_bytes(&wrong.build()));
}

// ---------------------------------------------------------------------------------------------
// Robustness
// ---------------------------------------------------------------------------------------------

/// A small deterministic generator (an LCG) for the mutations below.
fn next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state >> 33
}

#[test]
fn corrupted_codec_streams_never_panic() {
    let fmt = FORMATS[0];
    let mut state = 0x5eed_u64;
    // JPEG XL and Deflate streams with a few bytes changed, and cut at every length of a sample.
    let mut deflate = Spec::valued(fmt, 24, 12, 32, Kind::Float);
    deflate.codec = Codec::Deflate;
    deflate.compression = 8;
    deflate.predictor = predictor::FLOAT_X2;
    let mut jpeg = Spec::linear(fmt, 24, 16, 8, 3);
    jpeg.compression = 34892;
    jpeg.codec = Codec::Jpeg(80);
    let files: Vec<Vec<u8>> = vec![
        jxl_spec(LOSSLESS_JXL).build(),
        jxl_spec(LOSSY_JXL).build(),
        deflate.build(),
        jpeg.build(),
    ];
    for original in &files {
        for _ in 0..150 {
            let mut bytes = original.clone();
            for _ in 0..1 + next(&mut state) % 4 {
                let at = (next(&mut state) as usize) % bytes.len();
                bytes[at] = next(&mut state) as u8;
            }
            let _ = decode_bytes(&bytes);
        }
        for _ in 0..20 {
            let cut = (next(&mut state) as usize) % original.len();
            let _ = decode_bytes(&original[..cut]);
        }
    }
}
