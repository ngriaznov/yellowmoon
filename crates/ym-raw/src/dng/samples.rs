//! Sample formats of a DNG beyond 16-bit unsigned integers (`docs/38-dng-input.md` sections 7.3
//! and 22): floating-point samples of 16, 24 and 32 bits, integer samples of 24 and 32 bits, and
//! the predictors of Deflate.
//!
//! # Representation
//!
//! Integers of 16 bits or fewer are `u16` codes, the samples themselves. Floating-point samples
//! and integers of 17 to 32 bits are kept at full precision as `f32` in the units of the file
//! (`docs/38` section 32): fp16 and fp24 widen to `f32` exactly, integers up to 24 bits are exact,
//! and a 32-bit integer rounds to the nearest `f32`. The file's black and white levels stay in the
//! same units. Nothing maps or clamps them.
//!
//! # Predictors
//!
//! `Predictor` applies to Deflate. 2 is TIFF horizontal differencing; 3 is the TIFF Technical
//! Note 3 floating-point predictor (the bytes of a row are separated by significance, most
//! significant first, then each byte is stored as the difference to the one before it); 34892 to
//! 34895 are the DNG variants that take the difference to the pixel two (X2) or four (X4) columns
//! to the left, which keeps the differences within one colour of a mosaic.

/// Whether the samples are integers or IEEE floating-point numbers (`SampleFormat`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleFormat {
    /// Unsigned integers (`SampleFormat` 1, the default).
    UnsignedInt,
    /// IEEE floating-point numbers of 16 (half), 24 or 32 bits (`SampleFormat` 3).
    Float,
}

/// `Predictor` values that change the bytes of a Deflate stream.
pub mod predictor {
    /// No prediction.
    pub const NONE: u16 = 1;
    /// TIFF horizontal differencing.
    pub const HORIZONTAL: u16 = 2;
    /// TIFF Technical Note 3, floating point.
    pub const FLOAT: u16 = 3;
    /// DNG: horizontal difference to two columns left.
    pub const HORIZONTAL_X2: u16 = 34_892;
    /// DNG: horizontal difference to four columns left.
    pub const HORIZONTAL_X4: u16 = 34_893;
    /// DNG: floating-point predictor with a step of two columns.
    pub const FLOAT_X2: u16 = 34_894;
    /// DNG: floating-point predictor with a step of four columns.
    pub const FLOAT_X4: u16 = 34_895;

    /// True for the predictors of floating-point samples.
    pub fn is_float(p: u16) -> bool {
        matches!(p, FLOAT | FLOAT_X2 | FLOAT_X4)
    }

    /// True for the predictors of integer samples that take differences.
    pub fn is_horizontal(p: u16) -> bool {
        matches!(p, HORIZONTAL | HORIZONTAL_X2 | HORIZONTAL_X4)
    }

    /// The distance in pixels to the sample a difference is taken against.
    pub fn column_step(p: u16) -> usize {
        match p {
            HORIZONTAL_X2 | FLOAT_X2 => 2,
            HORIZONTAL_X4 | FLOAT_X4 => 4,
            _ => 1,
        }
    }
}

/// Undoes the predictor on one row of integer samples stored as `bytes` (`bytes_per_sample` of 1,
/// 2 or 4, in the byte order of the file): the sum is taken per sample, modulo the sample width.
/// `step` is the distance in samples to the one before it (samples per pixel times the column
/// step).
pub fn undo_horizontal(
    bytes: &mut [u8],
    bytes_per_sample: usize,
    little_endian: bool,
    step: usize,
) {
    let step = step.max(1);
    match bytes_per_sample {
        1 => {
            for i in step..bytes.len() {
                bytes[i] = bytes[i].wrapping_add(bytes[i - step]);
            }
        }
        2 => {
            let read = |b: &[u8]| {
                if little_endian {
                    u16::from_le_bytes([b[0], b[1]])
                } else {
                    u16::from_be_bytes([b[0], b[1]])
                }
            };
            let n = bytes.len() / 2;
            for i in step..n {
                let sum = read(&bytes[i * 2..]).wrapping_add(read(&bytes[(i - step) * 2..]));
                let out = if little_endian {
                    sum.to_le_bytes()
                } else {
                    sum.to_be_bytes()
                };
                bytes[i * 2..i * 2 + 2].copy_from_slice(&out);
            }
        }
        4 => {
            let read = |b: &[u8]| {
                let a = [b[0], b[1], b[2], b[3]];
                if little_endian {
                    u32::from_le_bytes(a)
                } else {
                    u32::from_be_bytes(a)
                }
            };
            let n = bytes.len() / 4;
            for i in step..n {
                let sum = read(&bytes[i * 4..]).wrapping_add(read(&bytes[(i - step) * 4..]));
                let out = if little_endian {
                    sum.to_le_bytes()
                } else {
                    sum.to_be_bytes()
                };
                bytes[i * 4..i * 4 + 4].copy_from_slice(&out);
            }
        }
        _ => {}
    }
}

/// Undoes the floating-point predictor on one row: `row` holds `count * bytes_per_sample` bytes
/// (`count` samples), first the differences of the byte planes, most significant byte plane first.
/// Returns the samples as big-endian byte groups, one sample after another, in the same buffer
/// `out` (length of `row`). `step` is the distance in bytes to the byte a difference is taken
/// against (samples per pixel times the column step).
pub fn undo_float_row(row: &mut [u8], bytes_per_sample: usize, step: usize, out: &mut [u8]) {
    let step = step.max(1);
    for i in step..row.len() {
        row[i] = row[i].wrapping_add(row[i - step]);
    }
    let count = row.len() / bytes_per_sample.max(1);
    for (k, sample) in out.chunks_exact_mut(bytes_per_sample.max(1)).enumerate() {
        for (b, byte) in sample.iter_mut().enumerate() {
            *byte = row[b * count + k];
        }
    }
}

/// A 24-bit floating-point value (1 sign bit, 7 exponent bits with bias 63, 16 mantissa bits) as
/// an `f64`.
pub fn fp24_to_f64(bits: u32) -> f64 {
    let sign = if bits >> 23 & 1 == 1 { -1.0 } else { 1.0 };
    let exponent = (bits >> 16 & 0x7F) as i32;
    let mantissa = f64::from(bits & 0xFFFF);
    match exponent {
        0 => sign * mantissa * 2f64.powi(1 - 63 - 16),
        127 if mantissa == 0.0 => sign * f64::INFINITY,
        127 => f64::NAN,
        e => sign * (1.0 + mantissa / 65_536.0) * 2f64.powi(e - 63),
    }
}

/// A 16-bit half-precision value as an `f64`.
pub fn fp16_to_f64(bits: u16) -> f64 {
    f64::from(half::f16::from_bits(bits).to_f32())
}

/// A 32-bit single-precision value as an `f64`.
pub fn fp32_to_f64(bits: u32) -> f64 {
    f64::from(f32::from_bits(bits))
}

/// The value of one floating-point sample of `bits` (16, 24 or 32) given as its bit pattern.
pub fn float_value(bits_per_sample: u16, pattern: u32) -> f64 {
    match bits_per_sample {
        16 => fp16_to_f64(pattern as u16),
        24 => fp24_to_f64(pattern),
        _ => fp32_to_f64(pattern),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp24_follows_the_layout() {
        // 1.0: exponent 63, mantissa 0.
        assert_eq!(fp24_to_f64(63 << 16), 1.0);
        assert_eq!(fp24_to_f64(1 << 23 | 63 << 16), -1.0);
        // 1.5, 2.0 and the smallest normal number.
        assert_eq!(fp24_to_f64(63 << 16 | 0x8000), 1.5);
        assert_eq!(fp24_to_f64(64 << 16), 2.0);
        assert_eq!(fp24_to_f64(1 << 16), 2f64.powi(-62));
        // Subnormals, zero, infinity and NaN.
        assert_eq!(fp24_to_f64(1), 2f64.powi(-78));
        assert_eq!(fp24_to_f64(0), 0.0);
        assert_eq!(fp24_to_f64(127 << 16), f64::INFINITY);
        assert!(fp24_to_f64(127 << 16 | 1).is_nan());
    }

    #[test]
    fn a_float_pattern_widens_to_the_same_number_at_every_width() {
        let one = [(16u16, 0x3C00u32), (24, 63 << 16), (32, 0x3F80_0000)];
        for (bits, pattern) in one {
            assert_eq!(float_value(bits, pattern), 1.0, "{bits}");
        }
    }

    #[test]
    fn horizontal_differencing_sums_per_sample_and_wraps() {
        // Samples (3 per pixel, step 3): 10, 20, 30 | +1, +2, +3 | +255 wraps.
        let mut row = vec![10u8, 20, 30, 1, 2, 3, 255, 255, 255];
        undo_horizontal(&mut row, 1, true, 3);
        assert_eq!(row, vec![10, 20, 30, 11, 22, 33, 10, 21, 32]);
        // 16-bit, both byte orders.
        for le in [true, false] {
            let enc = |v: u16| if le { v.to_le_bytes() } else { v.to_be_bytes() };
            let mut row: Vec<u8> = [1000u16, 5, 0xFFFF].iter().flat_map(|v| enc(*v)).collect();
            undo_horizontal(&mut row, 2, le, 1);
            let got: Vec<u16> = row
                .chunks(2)
                .map(|c| {
                    if le {
                        u16::from_le_bytes([c[0], c[1]])
                    } else {
                        u16::from_be_bytes([c[0], c[1]])
                    }
                })
                .collect();
            assert_eq!(got, vec![1000, 1005, 1004]);
        }
        // X2: the difference is to two samples back.
        let mut row = vec![1u8, 2, 3, 4, 5, 6];
        undo_horizontal(&mut row, 1, true, 2);
        assert_eq!(row, vec![1, 2, 4, 6, 9, 12]);
    }

    #[test]
    fn the_float_predictor_separates_the_byte_planes() {
        // Two 32-bit samples, one channel: 1.0 (3F 80 00 00) and 2.0 (40 00 00 00). Byte planes
        // first: [3F 40][80 00][00 00][00 00], then each byte minus the one before it.
        let planes = [0x3Fu8, 0x40, 0x80, 0x00, 0, 0, 0, 0];
        let mut row = planes.to_vec();
        for i in (1..row.len()).rev() {
            row[i] = row[i].wrapping_sub(row[i - 1]);
        }
        let mut out = vec![0u8; 8];
        undo_float_row(&mut row, 4, 1, &mut out);
        assert_eq!(out, vec![0x3F, 0x80, 0, 0, 0x40, 0, 0, 0]);
    }
}
