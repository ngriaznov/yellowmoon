//! The uncompressed CFA strip (`docs/39-fuji-raf.md` section 2.1). Which packing a strip has is
//! decided by its length against the size of the image, never by the camera:
//!
//! | Strip length | Samples |
//! |---|---|
//! | `width * height * 2` | little-endian 16-bit words (14 and 16 bits, and any other) |
//! | `width * height * 12 / 8`, 12 bits | a little-endian bit stream, first sample in the low bits |
//! | `width * height * 14 / 8`, 14 bits | 32-bit little-endian words read from the top bit down |

use rayon::prelude::*;

use crate::error::RawError;
use crate::layout::Plane;

/// How the samples of a strip are packed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Packing {
    /// One little-endian `u16` per sample.
    Words16,
    /// 12 bits per sample, two samples in three bytes, the first in the low bits.
    Low12,
    /// 14 bits per sample in a stream of 32-bit little-endian words, the first in the top bits.
    High14,
}

impl Packing {
    /// The packing of a strip of `length` bytes for `pixels` samples of `bits` bits, or `None`
    /// when no packing has that length.
    #[must_use]
    pub fn of(length: u64, pixels: u64, bits: u16) -> Option<Self> {
        if length == pixels * 2 {
            return Some(Self::Words16);
        }
        let exact = |per: u64| {
            pixels
                .checked_mul(per)
                .filter(|b| b.is_multiple_of(8))
                .map(|b| b / 8)
        };
        match bits {
            12 if Some(length) == exact(12) => Some(Self::Low12),
            14 if Some(length) == exact(14) && length.is_multiple_of(4) => Some(Self::High14),
            _ => None,
        }
    }
}

/// Unpacks `strip` into a `width` x `height` plane.
///
/// # Errors
///
/// [`RawError::Corrupt`] when the size is not a camera's or the strip's length fits no packing.
pub fn decode(
    strip: &[u8],
    width: usize,
    height: usize,
    bits: u16,
) -> Result<Plane<u16>, RawError> {
    // The length is checked first: a strip that cannot fill the image allocates nothing.
    let pixels = (width as u64).saturating_mul(height as u64);
    let packing = Packing::of(strip.len() as u64, pixels, bits).ok_or_else(|| {
        RawError::corrupt(format!(
            "the raw data holds {} bytes, which fits no packing of {width} x {height} at {bits} bits",
            strip.len()
        ))
    })?;
    let mut plane = Plane::<u16>::try_new(width, height)?;
    plane
        .data
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, row)| {
            let first = y * width;
            match packing {
                Packing::Words16 => {
                    let stored = strip[first * 2..].as_chunks::<2>().0;
                    for (v, &word) in row.iter_mut().zip(stored) {
                        *v = u16::from_le_bytes(word);
                    }
                }
                Packing::Low12 => {
                    for (i, v) in row.iter_mut().enumerate() {
                        let bit = (first + i) * 12;
                        let at = bit / 8;
                        let two = u16::from_le_bytes([strip[at], strip[at + 1]]);
                        *v = (two >> (bit % 8)) & 0x0FFF;
                    }
                }
                Packing::High14 => {
                    // A sample can straddle two words; read both as one 64-bit number. The word
                    // past the last one reads as zero.
                    let words = strip.as_chunks::<4>().0;
                    let word = |k: usize| {
                        words
                            .get(k)
                            .map_or(0, |&w| u64::from(u32::from_le_bytes(w)))
                    };
                    for (i, v) in row.iter_mut().enumerate() {
                        let bit = (first + i) * 14;
                        let (k, shift) = (bit / 32, bit % 32);
                        let both = (word(k) << 32) | word(k + 1);
                        *v = ((both >> (64 - 14 - shift)) & 0x3FFF) as u16;
                    }
                }
            }
        });
    Ok(plane)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testgen::raf::pack;

    fn samples(n: usize, bits: u16) -> Vec<u16> {
        (0..n)
            .map(|i| ((i * 2_654_435 + 977) % (1usize << bits)) as u16)
            .collect()
    }

    #[test]
    fn each_packing_round_trips() {
        for (w, h) in [(16, 8), (32, 9), (48, 7)] {
            for (bits, packing) in [
                (12, Packing::Low12),
                (14, Packing::High14),
                (14, Packing::Words16),
                (16, Packing::Words16),
                (12, Packing::Words16),
            ] {
                let values = samples(w * h, bits);
                let strip = pack(&values, packing);
                assert_eq!(
                    Packing::of(strip.len() as u64, (w * h) as u64, bits),
                    Some(packing)
                );
                let plane = decode(&strip, w, h, bits).expect("decode");
                assert_eq!(plane.data, values, "{w}x{h} {packing:?}");
            }
        }
    }

    #[test]
    fn a_length_that_fits_no_packing_is_corrupt() {
        for length in [0, 1, 191, 193, 16 * 8 * 2 - 1, 16 * 8 * 2 + 4] {
            let strip = vec![0u8; length];
            let error = decode(&strip, 16, 8, 14).expect_err("length");
            assert!(matches!(error, RawError::Corrupt { .. }), "{length}");
        }
    }
}
