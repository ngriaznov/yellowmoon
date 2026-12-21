//! Two repairs for floating-point DNGs whose writers disagree with the header (`docs/38-dng-input.md` section 36).
//!
//! 1. **Byte order.** The order of multi-byte samples that is not set by the compression comes from the header
//!    (`II` or `MM`). Some writers (darktable 3.2.1's HDR merge) write a big-endian header and little-endian floats.
//!    A fixed, deterministic sample of the image is read in both orders and a value counts as *plausible* when it
//!    is finite and either zero or within the window of the width (magnitude in `[2^-E, 2^E]`, `E` = 40 for 24 and
//!    32 bits, 11 for 16 bits, whose whole exponent range is narrower). The samples are read in the other order
//!    only when at least [`HIGH`] of them are plausible in the other order and at most [`LOW`] in the header's.
//! 2. **An integer `WhiteLevel` that is a float.** The same writer stores the white level 1.0 as the LONG
//!    1065353216, the bit pattern of 1.0. See [`white_as_float`].
//!
//! Both are decided once per image, from numbers only, and never look at a maker, a model or a program name.
//! Integer samples are never touched.

use super::probe::{DngInfo, check_wide_levels};
use super::read::float_byte_groups;
use super::samples::float_value;
use crate::tiff::ByteSource;

/// The share of the sampled values that must be plausible in the order that is taken.
pub const HIGH: f64 = 0.97;
/// The share at or below which the header's order is taken to be wrong.
pub const LOW: f64 = 0.85;
/// An integer white level counts as "far above every sample" when it exceeds the largest finite sample by this
/// factor.
pub const WHITE_FACTOR: f64 = 65_536.0;
/// A white level read from bits must not be more than this many times smaller than the largest sample...
pub const WHITE_BELOW: f64 = 256.0;
/// ...nor more than this many times larger.
pub const WHITE_ABOVE: f64 = 4096.0;

/// The exponent of the plausibility window for `bits`.
fn window_exponent(bits: u16) -> i32 {
    if bits == 16 { 11 } else { 40 }
}

/// True for a zero or a finite value whose magnitude is within the window of `bits`.
pub fn plausible(value: f64, bits: u16) -> bool {
    if !value.is_finite() {
        return false;
    }
    let m = value.abs();
    let e = window_exponent(bits);
    m == 0.0 || (m >= 2f64.powi(-e) && m <= 2f64.powi(e))
}

fn pattern(group: &[u8; 4], bps: usize, little_endian: bool) -> u32 {
    let g = &group[..bps];
    let mut v = 0u32;
    if little_endian {
        g.iter().rev().for_each(|b| v = v << 8 | u32::from(*b));
    } else {
        g.iter().for_each(|b| v = v << 8 | u32::from(*b));
    }
    v
}

/// The values of the sampled byte groups read in one byte order.
fn values(groups: &[[u8; 4]], bits: u16, little_endian: bool) -> Vec<f64> {
    let bps = usize::from(bits / 8);
    groups
        .iter()
        .map(|g| float_value(bits, pattern(g, bps, little_endian)))
        .collect()
}

fn share(values: &[f64], bits: u16) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().filter(|v| plausible(**v, bits)).count() as f64 / values.len() as f64
}

/// Whether the groups read as floats are plausible in the other order and not in the header's.
pub fn order_is_swapped(groups: &[[u8; 4]], bits: u16, header_little_endian: bool) -> bool {
    if groups.is_empty() {
        return false;
    }
    let stated = share(&values(groups, bits, header_little_endian), bits);
    let other = share(&values(groups, bits, !header_little_endian), bits);
    other >= HIGH && stated <= LOW
}

/// The float whose bit pattern is the integer white level `white`, when the rule of section 36.3 holds: `white`
/// exceeds [`WHITE_FACTOR`] times the largest finite sample `peak`, its 32 bits are a finite positive single,
/// and that single lies within `[peak / WHITE_BELOW, peak * WHITE_ABOVE]`.
pub fn white_as_float(white: f64, peak: f64) -> Option<f32> {
    if !(peak > 0.0 && peak.is_finite())
        || white.fract() != 0.0
        || !(0.0..4_294_967_296.0).contains(&white)
    {
        return None;
    }
    if white <= WHITE_FACTOR * peak {
        return None;
    }
    let f = f32::from_bits(white as u32);
    let fv = f64::from(f);
    (f.is_finite() && f > 0.0 && fv >= peak / WHITE_BELOW && fv <= peak * WHITE_ABOVE).then_some(f)
}

/// Decides both repairs for a floating-point image and applies them to `info`. `white_integers` holds the values of
/// `WhiteLevel` when the tag is a SHORT or LONG.
pub(super) fn resolve(src: &dyn ByteSource, info: &mut DngInfo, white_integers: Option<&[f64]>) {
    let bits = info.bits_per_sample;
    let by_header = info.compression == super::probe::COMPRESSION_NONE
        || (info.compression == super::probe::COMPRESSION_DEFLATE
            && !super::samples::predictor::is_float(info.predictor));
    let groups = if by_header {
        float_byte_groups(src, info)
    } else {
        Vec::new()
    };
    if !groups.is_empty() && order_is_swapped(&groups, bits, info.little_endian) {
        info.float_order_swapped = true;
    }
    let Some(stated) = white_integers.filter(|w| !w.is_empty() && !groups.is_empty()) else {
        return;
    };
    let le = info.sample_little_endian();
    let peak = values(&groups, bits, le)
        .into_iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |a, v| a.max(v.abs()));
    let read: Vec<Option<f32>> = stated.iter().map(|w| white_as_float(*w, peak)).collect();
    if read.iter().all(Option::is_none) {
        return;
    }
    let planes = info.levels.white.len();
    let white: Vec<f32> = (0..planes)
        .map(|i| {
            let k = if stated.len() == 1 {
                0
            } else {
                i.min(stated.len() - 1)
            };
            read[k].unwrap_or(info.levels.white[i])
        })
        .collect();
    let mut levels = info.levels.clone();
    levels.white = white;
    if check_wide_levels(&levels).is_ok() {
        info.levels = levels;
        info.white_from_float_bits = true;
    }
}
