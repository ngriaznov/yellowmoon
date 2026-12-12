//! The display encoding `E` of the fill model and its inverse (`docs/37-object-removal.md` section 3.6 step 2).
//!
//! Big-LaMa was trained on ordinary photographs, so it is fed the Input's picture through a fixed encoding of our own:
//!
//! ```text
//! E(v):  LogC4 codes v  ->  linear AWG4  ->  linear Rec.709  ->  clip negatives to 0
//!        ->  Reinhard  y = s x / (1 + s x)   (s = REINHARD_SCALE)  ->  sRGB transfer  ->  c
//! ```
//!
//! No look, no grade and no 8-bit rounding. `E` is exactly invertible on its range (the clip aside): `E⁻¹` is the sRGB
//! decode, `x = y / (s (1 - y))`, the Rec.709 to AWG4 matrix and the LogC4 encode. The model's output `C` goes back to the
//! Input's LogC4 codes through `E⁻¹`.
//!
//! The scale `s` = 1 / 0.82 keeps scene-linear 0.18 (middle grey, which LogC4 puts at code 0.2784) at 0.18 through the
//! Reinhard curve, so it lands at the sRGB code 0.4614, the 0.46 of an ordinary photograph's middle grey.
//!
//! The constants of LogC4 and of the AWG4 and Rec.709 primaries are `ym-color`'s; nothing is typed again here. The per-pixel
//! functions work in `f64` and the image functions round their results to `f32` (the network's precision).
//!
//! # The encodable range
//!
//! `E` is a bijection from the LogC4 codes whose Rec.709 values are all non-negative (the colours inside the Rec.709
//! gamut, at any brightness) onto `c` in `[0, 1)`: the Reinhard curve maps the whole of `[0, inf)` to `[0, 1)`. A colour
//! outside the gamut has its negative channels clipped, and `E⁻¹` returns the clipped colour. `E⁻¹` clamps `y` to
//! `1 - 2^-20` (about 8e5 in scene-linear light, far above LogC4's maximum code 1.0 at 470), so a saturated `1.0` from the
//! network gives a large finite code, never infinity.

use std::sync::LazyLock;

use rayon::prelude::*;
use ym_color::consts::linalg::{self, Mat3};
use ym_color::encode::{srgb_decode, srgb_encode};
use ym_color::gamut::{LinearAwg4, LinearRec709, matrices};
use ym_color::logc::LogC4;

/// The scale `s` of the Reinhard curve `s x / (1 + s x)`, `1 / (1 - 0.18)`: it solves `s x / (1 + s x) = x` at middle grey
/// `x = 0.18`, so middle grey keeps its value through the curve (`y = 0.18`, sRGB code 0.4614) and the full-resolution
/// bench (OR-02b) measured exactly this encoding.
pub const REINHARD_SCALE: f64 = 1.0 / 0.82;

/// The largest `y` the inverse accepts (see the module documentation).
const Y_MAX: f64 = 1.0 - 1.0 / 1_048_576.0;

/// Linear Rec.709 to linear AWG4: the exact inverse (in `f64`) of the pipeline's AWG4 to Rec.709 matrix. The matrix of an
/// invertible colour change always has an inverse; the identity is the (unreachable) fallback.
static REC709_TO_AWG4: LazyLock<Mat3> = LazyLock::new(|| {
    linalg::inv(&matrices().awg4_to_rec709).unwrap_or([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
});

/// `E` of one pixel: LogC4 codes to the display codes the network sees, in `[0, 1)`.
#[must_use]
pub fn encode_pixel(logc4: [f64; 3]) -> [f64; 3] {
    let rec709 = LogC4(logc4).to_linear().to_rec709().0;
    rec709.map(|x| {
        let x = x.max(0.0);
        let sx = REINHARD_SCALE * x;
        srgb_encode(sx / (1.0 + sx))
    })
}

/// `E⁻¹` of one pixel: the network's display codes back to LogC4 codes. A code outside `[0, 1)` is clamped first.
#[must_use]
pub fn decode_pixel(display: [f64; 3]) -> [f64; 3] {
    let linear = display.map(|c| {
        let c = if c.is_nan() { 0.0 } else { c.clamp(0.0, 1.0) };
        let y = srgb_decode(c).min(Y_MAX);
        y / (REINHARD_SCALE * (1.0 - y))
    });
    let awg4 = LinearAwg4(linalg::mul_vec(&REC709_TO_AWG4, linear));
    awg4.to_logc4().0
}

/// `E` of an image: `[pixel][r, g, b]` LogC4 codes in `f32` to display codes in `f32`. The length is a multiple of 3.
#[must_use]
pub fn encode_image(logc4: &[f32]) -> Vec<f32> {
    debug_assert_eq!(logc4.len() % 3, 0);
    let mut out = vec![0.0f32; logc4.len()];
    out.par_chunks_mut(3 * 1024)
        .zip(logc4.par_chunks(3 * 1024))
        .for_each(|(dst, src)| {
            for (d, s) in dst.chunks_exact_mut(3).zip(src.chunks_exact(3)) {
                let e = encode_pixel([f64::from(s[0]), f64::from(s[1]), f64::from(s[2])]);
                for (d, e) in d.iter_mut().zip(e) {
                    *d = e as f32;
                }
            }
        });
    out
}

/// `E⁻¹` of an image: `[pixel][r, g, b]` display codes in `f32` to LogC4 codes in `f32`.
#[must_use]
pub fn decode_image(display: &[f32]) -> Vec<f32> {
    debug_assert_eq!(display.len() % 3, 0);
    let mut out = vec![0.0f32; display.len()];
    out.par_chunks_mut(3 * 1024)
        .zip(display.par_chunks(3 * 1024))
        .for_each(|(dst, src)| {
            for (d, s) in dst.chunks_exact_mut(3).zip(src.chunks_exact(3)) {
                let v = decode_pixel([f64::from(s[0]), f64::from(s[1]), f64::from(s[2])]);
                for (d, v) in d.iter_mut().zip(v) {
                    *d = v as f32;
                }
            }
        });
    out
}

/// Linear Rec.709 to linear AWG4 (the matrix `E⁻¹` uses), for tests and callers that build pictures in Rec.709.
#[must_use]
pub fn rec709_to_awg4(rec709: LinearRec709) -> LinearAwg4 {
    LinearAwg4(linalg::mul_vec(&REC709_TO_AWG4, rec709.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ym_color::consts::{LOGC4, MIDDLE_GRAY};
    use ym_color::logc::logc4_encode;

    /// A deterministic spread of in-gamut colours: Rec.709 values from black to far above white, on a log scale, with the
    /// channels independent, then the three primaries and the greys at every stop.
    fn colours() -> Vec<[f64; 3]> {
        let mut v = Vec::new();
        let mut s = 12345u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..4000 {
            // 2^-12 .. 2^8 per channel
            let ch = |u: f64| 2f64.powf(-12.0 + 20.0 * u);
            let rec709 = [ch(next()), ch(next()), ch(next())];
            v.push(rec709_to_awg4(LinearRec709(rec709)).to_logc4().0);
        }
        for stop in -10..=8 {
            let g = 0.18 * 2f64.powi(stop);
            v.push(rec709_to_awg4(LinearRec709([g, g, g])).to_logc4().0);
        }
        // LogC4's code of linear 0 (about 0.0929) is the darkest code of the encodable range.
        v.push([LOGC4.c; 3]);
        v.push(rec709_to_awg4(LinearRec709([1.0, 0.0, 0.0])).to_logc4().0);
        v.push(rec709_to_awg4(LinearRec709([0.0, 1.0, 0.0])).to_logc4().0);
        v.push(rec709_to_awg4(LinearRec709([0.0, 0.0, 1.0])).to_logc4().0);
        v
    }

    #[test]
    fn the_inverse_of_the_encoding_gives_the_codes_back_within_1e_6() {
        let mut worst = 0.0f64;
        for v in colours() {
            // Only colours inside LogC4's own range of codes are Input pictures.
            if v.iter().any(|&c| !(-0.0..=1.0).contains(&c)) {
                continue;
            }
            let back = decode_pixel(encode_pixel(v));
            for k in 0..3 {
                worst = worst.max((back[k] - v[k]).abs());
            }
        }
        println!("E-inverse of E, f64, worst difference {worst:.2e} LogC4 codes");
        assert!(worst < 1e-6, "{worst}");
    }

    #[test]
    fn the_round_trip_through_f32_storage_is_reported() {
        // The network's input is f32, so the picture `E` makes is rounded to f32 once. That costs codes near white,
        // where the Reinhard curve is flat.
        let mut worst_all = 0.0f64;
        let mut worst_below_white = 0.0f64;
        for v in colours() {
            if v.iter().any(|&c| !(-0.0..=1.0).contains(&c)) {
                continue;
            }
            let e = encode_pixel(v).map(|c| f64::from(c as f32));
            let back = decode_pixel(e);
            for k in 0..3 {
                let d = (back[k] - v[k]).abs();
                worst_all = worst_all.max(d);
                // Rec.709 scene-linear 16 (four stops over white) is LogC4 code 0.62 or so.
                if v.iter().all(|&c| c <= logc4_encode(16.0)) {
                    worst_below_white = worst_below_white.max(d);
                }
            }
        }
        println!(
            "E-inverse of E through f32, worst {worst_all:.2e} codes, up to four stops over white {worst_below_white:.2e}"
        );
        // Four stops over white is 4 * 0.0648 codes above the code of white; the f32 spacing of `y` costs well under 1e-5.
        assert!(worst_below_white < 1e-5, "{worst_below_white}");
    }

    #[test]
    fn middle_grey_is_near_0_46_and_the_encoding_is_monotonic_and_bounded() {
        let grey = rec709_to_awg4(LinearRec709([MIDDLE_GRAY; 3])).to_logc4().0;
        let e = encode_pixel(grey);
        assert!((e[0] - 0.4614).abs() < 1e-3, "{e:?}");
        assert!((e[0] - e[1]).abs() < 1e-9 && (e[1] - e[2]).abs() < 1e-9);
        let mut last = -1.0;
        for i in 0..=1000 {
            let code = f64::from(i) / 1000.0;
            let c = encode_pixel([code; 3])[1];
            assert!((0.0..1.0).contains(&c), "{c}");
            assert!(c >= last);
            last = c;
        }
    }

    #[test]
    fn negatives_are_clipped_and_the_inverse_never_returns_a_non_finite_code() {
        // A code of LogC4 below zero is a negative linear value: black.
        assert_eq!(encode_pixel([-0.02, -0.02, -0.02]), [0.0, 0.0, 0.0]);
        for c in [0.0, 1.0, 0.999_999_9, 2.0, -1.0, f64::NAN] {
            let v = decode_pixel([c; 3]);
            assert!(v.iter().all(|x| x.is_finite()), "{c}: {v:?}");
        }
        // The saturated network output is a big finite code.
        assert!(decode_pixel([1.0; 3])[0] > 1.0);
    }

    #[test]
    fn an_image_goes_through_the_pixel_functions() {
        let src: Vec<f32> = [0.30, 0.32, 0.34, 0.50, 0.52, 0.48]
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let e = encode_image(&src);
        let want = encode_pixel([0.50f32 as f64, 0.52f32 as f64, 0.48f32 as f64]);
        for k in 0..3 {
            assert_eq!(e[3 + k], want[k] as f32);
        }
        let back = decode_image(&e);
        for (b, s) in back.iter().zip(&src) {
            assert!((b - s).abs() < 1e-5, "{b} {s}");
        }
    }
}
