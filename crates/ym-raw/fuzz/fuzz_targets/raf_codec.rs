//! Fuzzes the decoder of the compressed RAF stream (`docs/39a-raf-codec.md`, gate G7 of
//! `docs/39`): the header and table checks, the bit reader, both mosaics, lossless and lossy.
//! Seed the corpus with `gen_seeds --fuzz-root` (strips of `testgen::RafCodecEncoder`).
//! Property: no panic, no hang, no allocation beyond the ceiling for any bytes; a success has
//! `width * height` samples of at most `bits` bits, a failure is a typed error.
//!
//! The first seven bytes choose what the container says (`gen_seeds` writes the same layout):
//!
//! | Byte | Meaning |
//! |---|---|
//! | 0 | bit 0: the rest is the strip as it is; clear: the harness writes a sound header and sizes |
//! | 1 | bits: 12, 14, 16 |
//! | 2 | mosaic: the two X-Trans arrangements, the four Bayer patterns, two that are refused |
//! | 3 | bit 0: lossless |
//! | 4 | blocks: below 192 one or two (fast runs), above it 1 to 16 |
//! | 5 | width of the last block, in steps of 24 |
//! | 6 | bands, 1 to 4 |
//!
//! With a written header the rest of the input is the quantizers and the bit streams, repeated to
//! the lengths needed, so that a short input still reaches the sample loop.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ym_raw::layout::{CfaColor, CfaPattern};
use ym_raw::raf::codec::{CodecMosaic, CodecParams, decode};

const BLOCK: usize = 768;

fn mosaic(choice: u8) -> CodecMosaic {
    use CfaColor::{Blue as B, Green as G, Red as R};
    let xtrans = |letters: &[u8; 36]| {
        CodecMosaic::XTrans(letters.map(|c| match c {
            b'R' => R,
            b'G' => G,
            _ => B,
        }))
    };
    let bayer = |p| CodecMosaic::Bayer(CfaPattern(p));
    match choice % 8 {
        0 => xtrans(b"GGRGGBGGBGGRBRGRBGGGBGGRGGRGGBRBGBRG"),
        1 => xtrans(b"GBGGRGGRGGBGBGBRGRGRGGBGGBGGRGRGRBGB"),
        2 => bayer([R, G, G, B]),
        3 => bayer([B, G, G, R]),
        4 => bayer([G, R, B, G]),
        5 => bayer([G, B, R, G]),
        6 => bayer([R, G, R, G]),
        _ => xtrans(b"GRGGBGBGBRGRGRGGBGGBGGRGRGRBGBGBGGRG"),
    }
}

/// A strip with a header that agrees with `params` and streams cut from `payload`.
fn strip_of(params: &CodecParams, payload: &[u8]) -> Vec<u8> {
    let blocks = params.width.div_ceil(BLOCK);
    let bands = params.height / 6;
    let be16 = |v: usize| (v as u16).to_be_bytes();
    let mut strip = vec![0x49, 0x53, u8::from(params.lossless)];
    strip.push(match params.mosaic {
        CodecMosaic::XTrans(_) => 16,
        CodecMosaic::Bayer(_) => 0,
    });
    strip.push(params.bits as u8);
    for field in [params.height, blocks * BLOCK, params.width, BLOCK] {
        strip.extend(be16(field));
    }
    strip.push(blocks as u8);
    strip.extend(be16(bands));
    // The least a block must hold, and some more so that damaged data can use more than that.
    let size = bands * 1024;
    for _ in 0..blocks {
        strip.extend((size as u32).to_be_bytes());
    }
    strip.resize(strip.len().next_multiple_of(16), 0);
    let mut bytes = payload.iter().copied().chain([0x5A]).cycle();
    if !params.lossless {
        strip.extend(bytes.by_ref().take(blocks * bands.next_multiple_of(16)));
    }
    strip.extend(bytes.take(blocks * size));
    strip
}

fuzz_target!(|data: &[u8]| {
    let Some((&[mode, bits, colors, lossless, blocks, narrow, bands], rest)) =
        data.split_first_chunk::<7>()
    else {
        return;
    };
    // Mostly small images, so that a run is fast.
    let blocks = 1 + usize::from(if blocks < 192 {
        blocks % 2
    } else {
        blocks % 16
    });
    let last = if blocks == 1 {
        BLOCK
    } else {
        24 * (1 + usize::from(narrow % 32))
    };
    let params = CodecParams {
        width: BLOCK * (blocks - 1) + last,
        height: 6 * (1 + usize::from(bands % 4)),
        bits: [12, 14, 16][usize::from(bits % 3)],
        lossless: lossless & 1 != 0,
        mosaic: mosaic(colors),
    };
    let built;
    let strip = if mode & 1 != 0 {
        rest
    } else {
        built = strip_of(&params, rest);
        &built
    };
    if let Ok(plane) = decode(strip, &params) {
        assert_eq!(plane.data.len(), params.width * params.height);
        assert!(plane.data.iter().all(|&v| u32::from(v) < 1 << params.bits));
    }
});
