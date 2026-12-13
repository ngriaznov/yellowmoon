//! Show spots (`docs/37-object-removal.md` section 2.6, OR-18): the picture's local contrast stretched so that dust and marks
//! stand out, the CPU reference of the device's `spots` kernel (`ym_gpu::kernels::spots`).
//!
//! With `Y` the picture's LogC4 luma code ([`crate::logc::LogC4::luma`], the code of `encode(Y(decode(rgb)))`) and `G_sigma` a
//! Gaussian of `sigma = 0.006 L` (`L` the photo's long edge, in the pixels the picture is drawn in):
//!
//! ```text
//! d     = Y - G_sigma(Y)                       a high-pass, in LogC4 codes
//! shown = clamp(0.5 + d / (2 T), 0, 1)         T the Threshold, in codes
//! ```
//!
//! drawn as grey. `T = 0.0065 * 2^((50 - slider) / 25)` codes: 0.1 stop at the default slider of 50 (`docs/02` C9: one stop is
//! 0.0648 codes), halved or doubled every 25 steps.
//!
//! # The filter
//!
//! `G_sigma` is **normalised over the pixels that exist**: the pixels outside the photo (the letterbox of a turned or cropped
//! picture, the edge of the frame) have no weight, and the sum is divided by the weights that were there, so a speck at the
//! photo's edge is not painted by the black beyond it. The kernel is cut at `R = ceil(3 sigma)` pixels
//! ([`radius_px`]) and runs rows first, then columns, each tap in ascending order, `f64` sums over `f32` planes, so a pixel's
//! value is made from the pixels within `R` of it in a fixed order and **does not depend on how the picture was cut**: a tile read
//! with a margin of `R` pixels is the whole frame's pixels, bit for bit.

use rayon::prelude::*;

use crate::logc::LogC4;

/// `sigma` as a fraction of the photo's long edge.
pub const SIGMA_FRACTION: f64 = 0.006;

/// The Threshold at the slider's default, in LogC4 codes (0.1 stop).
pub const THRESHOLD_BASE_CODES: f64 = 0.0065;

/// The Threshold slider's default.
pub const THRESHOLD_DEFAULT: u8 = 50;

/// The Threshold slider's largest value (the smallest is 0).
pub const THRESHOLD_MAX: u8 = 100;

/// The kernel is cut at this many `sigma`.
pub const REACH_SIGMAS: f64 = 3.0;

/// The Threshold `T` in LogC4 codes for a slider value (clamped to 0 to 100): `0.0065 * 2^((50 - slider) / 25)`. A larger
/// slider is a smaller `T`, so a fainter spot reaches the ends of the grey scale.
#[must_use]
pub fn threshold_codes(slider: f64) -> f64 {
    let s = if slider.is_finite() {
        slider.clamp(0.0, f64::from(THRESHOLD_MAX))
    } else {
        f64::from(THRESHOLD_DEFAULT)
    };
    THRESHOLD_BASE_CODES * ((f64::from(THRESHOLD_DEFAULT) - s) / 25.0).exp2()
}

/// `sigma` in pixels for a picture whose photo has `long_px` pixels on its long edge.
#[must_use]
pub fn sigma_px(long_px: f64) -> f64 {
    (SIGMA_FRACTION * long_px).max(0.5)
}

/// The kernel's reach in pixels: `ceil(3 sigma)`, at least 1. A picture read with this margin round the pixels it shows gives
/// the pixels the whole frame gives.
#[must_use]
pub fn radius_px(sigma: f64) -> usize {
    (REACH_SIGMAS * sigma).ceil().max(1.0) as usize
}

/// The kernel's weights `g[0..=R]` (`g[k] = exp(-k^2 / (2 sigma^2))`, not normalised: the filter divides by the weights it used).
#[must_use]
pub fn kernel(sigma: f64) -> Vec<f64> {
    let r = radius_px(sigma);
    (0..=r)
        .map(|k| (-((k * k) as f64) / (2.0 * sigma * sigma)).exp())
        .collect()
}

/// The LogC4 luma code of a LogC4 picture's pixel.
#[must_use]
pub fn luma_code(rgb: [f32; 3]) -> f64 {
    LogC4([f64::from(rgb[0]), f64::from(rgb[1]), f64::from(rgb[2])]).luma()
}

/// `shown` for a high-pass value `d` (codes) at the Threshold `t` (codes).
#[must_use]
pub fn shown_of(d: f64, t: f64) -> f64 {
    (0.5 + d / (2.0 * t)).clamp(0.0, 1.0)
}

/// The 8-bit grey code of a `shown` value: `floor(255 shown + 0.5)` in `f32`, the device's rounding (not round half to even).
#[must_use]
pub fn quantise(shown: f32) -> u8 {
    (shown * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8
}

/// The picture the filter reads: LogC4 triples (interleaved, `3 * width * height`) and which pixels are outside the photo.
#[derive(Debug, Clone, Copy)]
pub struct SpotsFrame<'a> {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// LogC4 RGB, interleaved.
    pub rgb: &'a [f32],
    /// One byte a pixel, non-zero for a pixel outside the photo; `None` when every pixel is inside.
    pub outside: Option<&'a [u8]>,
}

/// The pixels of a frame that are shown: `x`, `y`, `w` and `h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Core {
    /// First column.
    pub x: usize,
    /// First row.
    pub y: usize,
    /// Width.
    pub w: usize,
    /// Height.
    pub h: usize,
}

/// `shown` for every pixel of `core` (row-major, `core.w * core.h` values): 0.5 for a pixel outside the photo (the caller paints
/// the paper there) and for a pixel with no usable neighbour. The frame must reach [`radius_px`] pixels beyond the core on every
/// side where the photo goes on, for the core to equal the whole frame's pixels.
///
/// # Panics
///
/// Never for a frame whose `rgb` has `3 * width * height` samples and a core inside it; a core that is not is cut to the frame.
#[must_use]
pub fn shown_plane(frame: &SpotsFrame<'_>, core: Core, sigma: f64, t_codes: f64) -> Vec<f32> {
    let (w, h) = (frame.width, frame.height);
    let x1 = (core.x + core.w).min(w);
    let y1 = (core.y + core.h).min(h);
    let (cx, cy) = (core.x.min(x1), core.y.min(y1));
    let (cw, ch) = (x1 - cx, y1 - cy);
    if cw == 0 || ch == 0 || frame.rgb.len() < 3 * w * h {
        return vec![0.5; core.w * core.h];
    }
    let g = kernel(sigma);
    let r = g.len() - 1;
    let inside = |i: usize| {
        frame.outside.is_none_or(|o| o[i] == 0)
            && frame.rgb[3 * i..3 * i + 3].iter().all(|v| v.is_finite())
    };
    // The rows the vertical pass reads: the core's, with the reach above and below, cut to the frame.
    let (ry0, ry1) = (cy.saturating_sub(r), (y1 + r).min(h));
    let rows = ry1 - ry0;
    // Y and the weight of every pixel of those rows, and then their row sums over the core's columns.
    let mut hy = vec![0.0f32; rows * cw];
    let mut ha = vec![0.0f32; rows * cw];
    hy.par_chunks_mut(cw)
        .zip(ha.par_chunks_mut(cw))
        .enumerate()
        .for_each(|(row, (ry, ra))| {
            let y = ry0 + row;
            let base = y * w;
            // The row's own Y and weights.
            let mut ys = vec![0.0f32; w];
            let mut a = vec![0.0f32; w];
            for x in 0..w {
                let i = base + x;
                if inside(i) {
                    ys[x] =
                        luma_code([frame.rgb[3 * i], frame.rgb[3 * i + 1], frame.rgb[3 * i + 2]])
                            as f32;
                    a[x] = 1.0;
                }
            }
            for x in cx..x1 {
                let (lo, hi) = (x.saturating_sub(r), (x + r).min(w - 1));
                let (mut sy, mut sa) = (0.0f64, 0.0f64);
                for xx in lo..=hi {
                    let wgt = g[xx.abs_diff(x)];
                    sy += wgt * f64::from(ys[xx]);
                    sa += wgt * f64::from(a[xx]);
                }
                ry[x - cx] = sy as f32;
                ra[x - cx] = sa as f32;
            }
        });
    let mut out = vec![0.5f32; core.w * core.h];
    out.par_chunks_mut(core.w.max(1))
        .enumerate()
        .for_each(|(row, line)| {
            let y = cy + row;
            if row >= ch {
                return;
            }
            let (lo, hi) = (y.saturating_sub(r), (y + r).min(h - 1));
            for x in cx..x1 {
                let i = y * w + x;
                if !inside(i) {
                    continue;
                }
                let (mut sy, mut sa) = (0.0f64, 0.0f64);
                for yy in lo..=hi {
                    let wgt = g[yy.abs_diff(y)];
                    let at = (yy - ry0) * cw + (x - cx);
                    sy += wgt * f64::from(hy[at]);
                    sa += wgt * f64::from(ha[at]);
                }
                if sa <= 0.0 {
                    continue;
                }
                let own = f64::from(luma_code([
                    frame.rgb[3 * i],
                    frame.rgb[3 * i + 1],
                    frame.rgb[3 * i + 2],
                ]) as f32);
                line[x - core.x] = shown_of(own - sy / sa, t_codes) as f32;
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logc::logc4_encode_rgb;

    /// A flat picture of `code` (LogC4) with an optional speck.
    fn flat(w: usize, h: usize, code: f32) -> Vec<f32> {
        vec![code; 3 * w * h]
    }

    #[test]
    fn the_threshold_is_a_tenth_of_a_stop_at_50_and_halves_every_25() {
        assert!((threshold_codes(50.0) - 0.0065).abs() < 1e-15);
        assert!((threshold_codes(75.0) - 0.00325).abs() < 1e-12);
        assert!((threshold_codes(25.0) - 0.013).abs() < 1e-12);
        assert!((threshold_codes(0.0) - 0.026).abs() < 1e-12);
        assert!((threshold_codes(100.0) - 0.0065 / 4.0).abs() < 1e-12);
        // Out of range and NaN are held.
        assert_eq!(threshold_codes(-5.0), threshold_codes(0.0));
        assert_eq!(threshold_codes(500.0), threshold_codes(100.0));
        assert_eq!(threshold_codes(f64::NAN), threshold_codes(50.0));
    }

    #[test]
    fn sigma_and_reach_follow_the_long_edge() {
        assert!((sigma_px(6000.0) - 36.0).abs() < 1e-12);
        assert_eq!(radius_px(36.0), 108);
        assert_eq!(kernel(2.0).len(), radius_px(2.0) + 1);
        assert_eq!(kernel(2.0)[0], 1.0);
    }

    #[test]
    fn a_flat_picture_is_mid_grey() {
        let (w, h) = (40, 30);
        let rgb = flat(w, h, 0.4);
        let f = SpotsFrame {
            width: w,
            height: h,
            rgb: &rgb,
            outside: None,
        };
        let out = shown_plane(&f, Core { x: 0, y: 0, w, h }, 3.0, 0.0065);
        assert!(
            out.iter().all(|&v| (v - 0.5).abs() < 1e-4),
            "{:?}",
            &out[..4]
        );
    }

    #[test]
    fn a_speck_stands_out_both_ways() {
        let (w, h) = (60, 40);
        let mut rgb = flat(w, h, 0.4);
        // A dark speck: 0.02 codes down, about three times the Threshold.
        let dark = 0.4 - 0.02;
        let at = (20 * w + 30) * 3;
        rgb[at..at + 3].fill(dark);
        let light = (10 * w + 10) * 3;
        rgb[light..light + 3].fill(0.4 + 0.02);
        let f = SpotsFrame {
            width: w,
            height: h,
            rgb: &rgb,
            outside: None,
        };
        let out = shown_plane(&f, Core { x: 0, y: 0, w, h }, 4.0, 0.0065);
        assert!(out[20 * w + 30] < 0.05, "dark {}", out[20 * w + 30]);
        assert!(out[10 * w + 10] > 0.95, "light {}", out[10 * w + 10]);
        assert!((out[5 * w + 50] - 0.5).abs() < 0.02);
    }

    #[test]
    fn a_core_with_a_margin_equals_the_whole_frame_bit_for_bit() {
        let (w, h) = (90, 70);
        let mut rgb = vec![0.0f32; 3 * w * h];
        for (i, px) in rgb.chunks_exact_mut(3).enumerate() {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let v = 0.35
                + 0.1 * (x * 0.07).sin() * (y * 0.05).cos()
                + if (i * 7) % 53 == 0 { 0.03 } else { 0.0 };
            px.fill(v);
        }
        // A slanted edge: the pixels above the diagonal are outside the photo.
        let outside: Vec<u8> = (0..w * h)
            .map(|i| u8::from((i % w) as isize + (i / w) as isize > 150))
            .collect();
        let whole = SpotsFrame {
            width: w,
            height: h,
            rgb: &rgb,
            outside: Some(&outside),
        };
        let sigma = 3.0;
        let r = radius_px(sigma);
        let all = shown_plane(&whole, Core { x: 0, y: 0, w, h }, sigma, 0.0065);
        // A tile at (30, 20), 25 by 20, read with the reach round it.
        let (tx, ty, tw, th) = (30usize, 20usize, 25usize, 20usize);
        let (x0, y0) = (tx - r, ty - r);
        let (x1, y1) = ((tx + tw + r).min(w), (ty + th + r).min(h));
        let (fw, fh) = (x1 - x0, y1 - y0);
        let mut trgb = Vec::new();
        let mut tout = Vec::new();
        for y in y0..y1 {
            for x in x0..x1 {
                let i = y * w + x;
                trgb.extend_from_slice(&rgb[3 * i..3 * i + 3]);
                tout.push(outside[i]);
            }
        }
        let tile = SpotsFrame {
            width: fw,
            height: fh,
            rgb: &trgb,
            outside: Some(&tout),
        };
        let got = shown_plane(
            &tile,
            Core {
                x: tx - x0,
                y: ty - y0,
                w: tw,
                h: th,
            },
            sigma,
            0.0065,
        );
        for y in 0..th {
            for x in 0..tw {
                assert_eq!(
                    got[y * tw + x].to_bits(),
                    all[(ty + y) * w + tx + x].to_bits(),
                    "({x}, {y})"
                );
            }
        }
    }

    #[test]
    fn the_edge_of_the_photo_does_not_paint_a_flat_picture() {
        // Half the frame is outside; the inside is flat and must stay mid grey right up to the edge.
        let (w, h) = (50, 30);
        let rgb = flat(w, h, 0.3);
        let outside: Vec<u8> = (0..w * h).map(|i| u8::from(i % w >= 25)).collect();
        let f = SpotsFrame {
            width: w,
            height: h,
            rgb: &rgb,
            outside: Some(&outside),
        };
        let out = shown_plane(&f, Core { x: 0, y: 0, w, h }, 5.0, 0.0065);
        for y in 0..h {
            for x in 0..25 {
                assert!(
                    (out[y * w + x] - 0.5).abs() < 1e-5,
                    "({x}, {y}) {}",
                    out[y * w + x]
                );
            }
        }
    }

    #[test]
    fn luma_is_the_logc4_code_of_the_decoded_luminance() {
        let lin = [0.18, 0.18, 0.18];
        let code = logc4_encode_rgb(lin);
        let y = luma_code([code[0] as f32, code[1] as f32, code[2] as f32]);
        assert!((y - crate::logc::logc4_encode(0.18)).abs() < 1e-6);
    }
}
