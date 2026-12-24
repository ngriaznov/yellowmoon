//! The decoder of the compressed RAF stream against the test encoder (`docs/39a-raf-codec.md`):
//! the worked example of section 13, round trips, damaged data and the number of threads.

use std::assert_matches;

use rayon::ThreadPoolBuilder;
use ym_raw::error::RawError;
use ym_raw::layout::{CfaColor, CfaPattern};
use ym_raw::raf::codec::{CodecMosaic, CodecParams, decode};
use ym_raw::testgen::{EncodedStrip, RafCodecEncoder, SplitMix64};

fn xtrans(rows: &str) -> CodecMosaic {
    let mut colors = rows
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| match c {
            'R' => CfaColor::Red,
            'G' => CfaColor::Green,
            _ => CfaColor::Blue,
        });
    CodecMosaic::XTrans(std::array::from_fn(|_| colors.next().expect("36 letters")))
}

fn first_arrangement() -> CodecMosaic {
    xtrans("GGRGGB GGBGGR BRGRBG GGBGGR GGRGGB RBGBRG")
}

fn second_arrangement() -> CodecMosaic {
    xtrans("GBGGRG GRGGBG BGBRGR GRGGBG GBGGRG RGRBGB")
}

fn bayer_patterns() -> [CodecMosaic; 4] {
    use CfaColor::{Blue as B, Green as G, Red as R};
    [[R, G, G, B], [B, G, G, R], [G, R, B, G], [G, B, R, G]]
        .map(|p| CodecMosaic::Bayer(CfaPattern(p)))
}

/// The kinds of content of the round trips.
#[derive(Clone, Copy, Debug)]
enum Content {
    Random,
    Smooth,
    Noisy,
    Clipped,
    Black,
    White,
    Flat,
}

const CONTENTS: [Content; 7] = [
    Content::Random,
    Content::Smooth,
    Content::Noisy,
    Content::Clipped,
    Content::Black,
    Content::White,
    Content::Flat,
];

fn mosaic_of(content: Content, encoder: &RafCodecEncoder, seed: u64) -> Vec<u16> {
    let largest = (1u32 << encoder.bits) - 1;
    let mut random = SplitMix64(seed);
    let mut samples = Vec::with_capacity(encoder.width * encoder.height);
    for y in 0..encoder.height {
        for x in 0..encoder.width {
            let ramp = u32::try_from(x * 3 + y * 5).expect("small") % (largest / 2) + largest / 8;
            let mut noise =
                |span: u32| u32::try_from(random.below(u64::from(span))).expect("below the span");
            let value = match content {
                Content::Random => noise(largest + 1),
                Content::Smooth => ramp + noise(4),
                Content::Noisy => ramp + noise(600),
                // Flat at both ends with hard edges, and now and then a single far sample.
                Content::Clipped => match ((x / 37 + y / 11) % 2, noise(50)) {
                    (0, 0) => largest / 2,
                    (0, _) => 0,
                    (_, 0) => 1,
                    _ => largest,
                },
                Content::Black => 0,
                Content::White => largest,
                Content::Flat => largest / 3,
            };
            samples.push(u16::try_from(value.min(largest)).expect("12 to 16 bits"));
        }
    }
    samples
}

/// Encodes, decodes and checks: the decoder gives the encoder's reconstruction, which is the
/// input for a lossless stream and within the band's quantizer for a lossy one.
fn round_trip(encoder: &RafCodecEncoder, content: Content) -> EncodedStrip {
    let samples = mosaic_of(content, encoder, 0x5EED);
    let encoded = encoder.encode(&samples);
    let decoded = decode(&encoded.strip, &encoder.params())
        .unwrap_or_else(|e| panic!("{content:?}: {:?}", e.detail()));
    let what = format!(
        "{content:?}, {} bits, {:?}",
        encoder.bits, encoder.quantizers
    );
    if let Some(at) = (0..decoded.data.len()).find(|&i| decoded.data[i] != encoded.decoded.data[i])
    {
        panic!(
            "{what}: row {}, column {}: {} instead of {}",
            at / encoder.width,
            at % encoder.width,
            decoded.data[at],
            encoded.decoded.data[at]
        );
    }
    for (at, (&out, &want)) in decoded.data.iter().zip(&samples).enumerate() {
        let (x, y) = (at % encoder.width, at / encoder.width);
        let q = u16::from(encoder.quantizer(x / 768, y / 6));
        assert!(
            out.abs_diff(want) <= q,
            "{what}: ({x}, {y}): {out} for {want}, q {q}"
        );
    }
    encoded
}

/// Section 13: the first 13 bytes of the block stream, byte for byte.
#[test]
fn the_worked_example() {
    let encoder = RafCodecEncoder::new(768, 6, 14, first_arrangement());
    let mut samples = vec![0u16; 768 * 6];
    // g0[0], g0[2], g0[4], g0[6], g0[8], r0[1], g0[1], g0[10], all in the first row.
    let placed = [
        (0, 1000),
        (3, 1004),
        (6, 990),
        (9, 1010),
        (12, 995),
        (2, 500),
        (1, 1001),
        (15, 1591),
    ];
    for (x, value) in placed {
        samples[x] = value;
    }
    let encoded = encoder.encode(&samples);
    let mut head = encoded.strip[encoded.first_block_at..][..13].to_vec();
    head[12] &= 0xE0; // the last five bits belong to later samples
    assert_eq!(
        head,
        [
            0x01, 0xd0, 0x7d, 0x87, 0xbc, 0x7e, 0x47, 0xc6, 0x1e, 0x88, 0x10, 0x8d, 0xc0
        ]
    );
    let decoded = decode(&encoded.strip, &encoder.params()).expect("sound");
    for (x, value) in placed {
        assert_eq!(decoded.data[x], value, "column {x}");
    }
}

/// Section 13, the escape: 9000 as the first sample.
#[test]
fn the_worked_escape() {
    let encoder = RafCodecEncoder::new(768, 6, 14, first_arrangement());
    let mut samples = vec![0u16; 768 * 6];
    samples[0] = 9000;
    let encoded = encoder.encode(&samples);
    assert_eq!(
        encoded.strip[encoded.first_block_at..][..7],
        [0, 0, 0, 0, 0, 0x79, 0xae]
    );
    assert_eq!(
        decode(&encoded.strip, &encoder.params())
            .expect("sound")
            .data[0],
        9000
    );
}

/// The header of the example of section 2, field by field.
#[test]
fn the_header_is_that_of_the_text() {
    let encoder = RafCodecEncoder::new(7872, 5196, 14, first_arrangement());
    let encoded = encoder.encode(&vec![0; 7872 * 5196]);
    assert_eq!(
        encoded.strip[..16],
        [
            0x49, 0x53, 0x01, 0x10, 0x0e, 0x14, 0x4c, 0x21, 0x00, 0x1e, 0xc0, 0x03, 0x00, 0x0b,
            0x03, 0x62
        ]
    );
    let decoded = decode(&encoded.strip, &encoder.params()).expect("sound");
    assert!(decoded.data.iter().all(|&v| v == 0));
}

/// 12 and 16-bit lossless streams have no camera file: these round trips are their only check.
#[test]
fn lossless_round_trips_are_exact() {
    let mut escapes = 0;
    let mut wraps = 0;
    for bits in [12, 14, 16] {
        for mosaic in [first_arrangement(), bayer_patterns()[0]] {
            for content in CONTENTS {
                let tally =
                    round_trip(&RafCodecEncoder::new(1536, 24, bits, mosaic), content).tally;
                escapes += tally.escapes;
                wraps += tally.wraps;
                assert_eq!(tally.tables[..3], [0; 3]);
            }
        }
    }
    assert!(escapes > 0 && wraps > 0, "{escapes} escapes, {wraps} wraps");
}

#[test]
fn every_arrangement_and_pattern() {
    for mosaic in [first_arrangement(), second_arrangement()]
        .into_iter()
        .chain(bayer_patterns())
    {
        round_trip(&RafCodecEncoder::new(1536, 12, 14, mosaic), Content::Noisy);
        round_trip(
            &RafCodecEncoder::new(792, 12, 14, mosaic).lossy(&[5]),
            Content::Random,
        );
    }
}

/// Quantizers that change from band to band, among them 0, 1, 2, 3 and 255, with all the fine
/// tables in use.
#[test]
fn lossy_round_trips() {
    let cycle = [4, 4, 0, 1, 2, 3, 255, 255, 3, 17, 0, 4, 100];
    let mut tables = [0; 4];
    for bits in [12, 14, 16] {
        for mosaic in [first_arrangement(), bayer_patterns()[0]] {
            for content in CONTENTS {
                let encoder = RafCodecEncoder::new(1536, 96, bits, mosaic).lossy(&cycle);
                let tally = round_trip(&encoder, content).tally;
                for (all, one) in tables.iter_mut().zip(tally.tables) {
                    *all += one;
                }
            }
            for q in [0, 1, 2, 3, 255] {
                let encoder = RafCodecEncoder::new(768, 24, bits, mosaic).lossy(&[q]);
                round_trip(&encoder, Content::Noisy);
                round_trip(&encoder, Content::Random);
            }
        }
    }
    assert!(tables.iter().all(|&n| n > 1000), "{tables:?}");
}

/// A prefix may be longer than the `L` a camera writes, past the reader's window too.
#[test]
fn escapes_of_any_length() {
    for extra_zeros in [0, 1, 8, 15, 70] {
        for bits in [12, 16] {
            let mut encoder = RafCodecEncoder::new(768, 12, bits, first_arrangement());
            encoder.escape_every = 7;
            encoder.extra_zeros = extra_zeros;
            assert!(round_trip(&encoder, Content::Noisy).tally.escapes > 500);
            encoder.quantizers = Some(vec![6]);
            assert!(round_trip(&encoder, Content::Smooth).tally.escapes > 500);
        }
    }
}

/// One to sixteen blocks, the last one as narrow as the format allows.
#[test]
fn any_number_of_blocks() {
    for blocks in 1..=16 {
        let narrow = (768 * (blocks - 1) + 24).max(768);
        for width in [768 * blocks, narrow] {
            let mosaic = if blocks % 2 == 0 {
                first_arrangement()
            } else {
                bayer_patterns()[1]
            };
            round_trip(&RafCodecEncoder::new(width, 12, 14, mosaic), Content::Noisy);
        }
    }
}

fn pool(threads: usize) -> rayon::ThreadPool {
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("a pool")
}

/// The same samples, and for damaged data the same error, on any number of threads.
#[test]
fn the_number_of_threads_changes_nothing() {
    let encoder = RafCodecEncoder::new(5400, 36, 14, first_arrangement()).lossy(&[3, 9, 0]);
    let encoded = encoder.encode(&mosaic_of(Content::Noisy, &encoder, 1));
    let mut damaged = encoded.strip.clone();
    let end = damaged.len();
    // Zeros cut the third block short; all ones spoil the last one.
    let block = (end - encoded.first_block_at) / 8;
    damaged[encoded.first_block_at + 2 * block..][..block].fill(0);
    damaged[end - block / 2..].fill(0xFF);
    let error = |strip: &[u8]| {
        decode(strip, &encoder.params())
            .expect_err("damaged")
            .detail()
    };
    let first = pool(1).install(|| error(&damaged));
    for threads in [1, 2, 3, 8] {
        pool(threads).install(|| {
            let decoded = decode(&encoded.strip, &encoder.params()).expect("sound");
            assert_eq!(decoded, encoded.decoded, "{threads} threads");
            assert_eq!(error(&damaged), first, "{threads} threads");
        });
    }
}

fn assert_corrupt(strip: &[u8], params: &CodecParams, what: &str) {
    assert_matches!(
        decode(strip, params),
        Err(RawError::Corrupt { .. }),
        "{what}"
    );
}

#[test]
fn refusals_of_section_12() {
    let encoder = RafCodecEncoder::new(1536, 12, 14, first_arrangement());
    let params = encoder.params();
    let encoded = encoder.encode(&mosaic_of(Content::Noisy, &encoder, 2));
    let strip = &encoded.strip;

    assert_corrupt(&[], &params, "empty");
    assert_corrupt(&strip[..15], &params, "a short header");
    assert_corrupt(&strip[..20], &params, "a short size table");
    assert_corrupt(&strip[..strip.len() - 40], &params, "a short last block");
    // Each header field on its own; 0x55 is a valid value of none of them here.
    for at in 0..16 {
        let mut bad = strip.clone();
        bad[at] ^= 0x55;
        assert_corrupt(&bad, &params, &format!("header byte {at}"));
    }
    for (what, other) in [
        (
            "width",
            CodecParams {
                width: 1560,
                ..params
            },
        ),
        (
            "height",
            CodecParams {
                height: 18,
                ..params
            },
        ),
        ("bits", CodecParams { bits: 12, ..params }),
        (
            "mode",
            CodecParams {
                lossless: false,
                ..params
            },
        ),
        (
            "sensor",
            CodecParams {
                mosaic: bayer_patterns()[0],
                ..params
            },
        ),
        (
            "a shifted X-Trans table",
            CodecParams {
                mosaic: xtrans("GRGGBG BGBRGR GRGGBG GBGGRG RGRBGB GBGGRG"),
                ..params
            },
        ),
    ] {
        assert_corrupt(strip, &other, what);
    }
    // A block size that does not fit, and sizes whose sum would overflow 32 bits.
    let mut bad = strip.clone();
    bad[16..24].fill(0xFF);
    assert_corrupt(&bad, &params, "huge blocks");
    let mut bad = strip.clone();
    bad[16..20].copy_from_slice(&64u32.to_be_bytes());
    assert_corrupt(&bad, &params, "a block too short to fill its columns");

    let bayer = RafCodecEncoder::new(768, 12, 14, bayer_patterns()[0]);
    let strip = bayer.encode(&mosaic_of(Content::Flat, &bayer, 3)).strip;
    use CfaColor::{Green as G, Red as R};
    let params = CodecParams {
        mosaic: CodecMosaic::Bayer(CfaPattern([R, G, R, G])),
        ..bayer.params()
    };
    assert_corrupt(&strip, &params, "not a Bayer pattern");
}

/// Seeded damage: flipped bits, cut and extended strips, changed tables. Never a panic, and a
/// strip that still decodes gives a plane of the right size with samples in range.
#[test]
fn damaged_strips_never_panic() {
    let mut random = SplitMix64(39);
    let mut below = move |n: usize| usize::try_from(random.below(n as u64)).expect("below n");
    let encoders = [
        RafCodecEncoder::new(1536, 18, 14, first_arrangement()),
        RafCodecEncoder::new(792, 18, 12, first_arrangement()).lossy(&[0, 4, 255]),
        RafCodecEncoder::new(768, 18, 16, bayer_patterns()[0]).lossy(&[2, 30]),
        RafCodecEncoder::new(768, 18, 16, bayer_patterns()[3]),
    ];
    for encoder in encoders {
        let params = encoder.params();
        let encoded = encoder.encode(&mosaic_of(Content::Noisy, &encoder, 4));
        for round in 0..400 {
            let mut strip = encoded.strip.clone();
            match round % 6 {
                0 => {
                    for _ in 0..=below(8) {
                        let at = below(strip.len());
                        strip[at] ^= 1 << below(8);
                    }
                }
                1 => strip.truncate(below(strip.len())),
                2 => strip.extend(std::iter::repeat_n(0xFF, below(100))),
                3 => strip[below(16)] = u8::try_from(below(256)).expect("a byte"),
                // The tables.
                4 => {
                    strip[16 + below(encoded.first_block_at - 16)] =
                        u8::try_from(below(256)).expect("a byte")
                }
                _ => {
                    // A run of one value.
                    let at = below(strip.len() - 16) + 16;
                    let end = (at + below(2000)).min(strip.len());
                    strip[at..end].fill([0x00, 0xFF, 0x80][below(3)]);
                }
            }
            if let Ok(plane) = decode(&strip, &params) {
                assert_eq!((plane.width, plane.height), (params.width, params.height));
                assert!(plane.data.iter().all(|&v| u32::from(v) < 1 << params.bits));
            }
        }
        // Noise behind a sound header and size table.
        for _ in 0..50 {
            let mut strip = encoded.strip.clone();
            for byte in &mut strip[encoded.first_block_at..] {
                *byte = u8::try_from(below(256)).expect("a byte");
            }
            let _ = decode(&strip, &params);
        }
    }
}
