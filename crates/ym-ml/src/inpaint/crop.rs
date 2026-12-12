//! The crop the fill model sees (`docs/37-object-removal.md` section 3.6 step 1): the window round a hole, resampled to
//! 512 x 512, the hole mask on the same grid, and the composite back.
//!
//! * [`crop_window`]: the hole's box grown by its own size on each side, clipped to the photo, made square (the short side
//!   grows about the box's centre, the window is moved back into the photo) and, when the photo is smaller than that, cut to
//!   the photo's short side.
//! * [`resample_square`]: the window's pixels to the crop's grid. Reducing uses **area** weights (the overlap of the source
//!   pixels with the target pixel, exact in integers); enlarging a window smaller than 512 px uses bilinear weights at the
//!   pixel centres.
//! * [`resample_mask`]: the hole on the crop's grid; a target pixel is a hole when **any** source pixel under it is.
//! * [`composite`] and [`composite_into_window`]: the known pixels are kept bit for bit, the hole takes the model's picture.
//!
//! Everything is a function of its inputs in a fixed order (rows are independent tasks), so the bits do not depend on the
//! threads.

use rayon::prelude::*;

use crate::model::{MlError, Result};

/// The side of the crop the network sees, in pixels.
pub const CROP_PX: usize = 512;

/// A square window of the photo, in photo pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CropWindow {
    /// Left edge.
    pub x0: usize,
    /// Top edge.
    pub y0: usize,
    /// Width and height.
    pub side: usize,
    /// Whether the window holds the whole box it was made for (false when the box is longer than the photo's short side).
    pub covers_box: bool,
}

impl CropWindow {
    /// The photo pixels per crop pixel, `side / 512` (the factor `σ` of the spec; below 1 the window is enlarged).
    #[must_use]
    pub fn scale(&self) -> f64 {
        self.side as f64 / CROP_PX as f64
    }
}

/// The window for a hole whose bounding box is `hole_box = [x0, y0, x1, y1]` (`x1` and `y1` exclusive) in a photo of
/// `width` x `height` pixels.
///
/// # Errors
///
/// [`MlError::Input`] for an empty box, a box outside the photo or a photo with a side of 0.
pub fn crop_window(width: usize, height: usize, hole_box: [usize; 4]) -> Result<CropWindow> {
    let [bx0, by0, bx1, by1] = hole_box;
    if width == 0 || height == 0 || bx0 >= bx1 || by0 >= by1 || bx1 > width || by1 > height {
        return Err(MlError::Input(format!(
            "the hole's box {hole_box:?} is empty or outside the {width} x {height} photo"
        )));
    }
    let (bw, bh) = (bx1 - bx0, by1 - by0);
    // Grown by its own size on each side, clipped.
    let gx0 = bx0.saturating_sub(bw);
    let gy0 = by0.saturating_sub(bh);
    let gx1 = (bx1 + bw).min(width);
    let gy1 = (by1 + bh).min(height);
    // Squared: the longer side, no longer than the photo's short side.
    let side = (gx1 - gx0).max(gy1 - gy0).min(width).min(height);
    let place = |lo: usize, hi: usize, limit: usize| {
        let centre = (lo + hi) / 2;
        centre.saturating_sub(side / 2).min(limit - side)
    };
    let x0 = place(gx0, gx1, width);
    let y0 = place(gy0, gy1, height);
    Ok(CropWindow {
        x0,
        y0,
        side,
        covers_box: x0 <= bx0 && y0 <= by0 && x0 + side >= bx1 && y0 + side >= by1,
    })
}

/// For each target index of an axis (`n_out` of them), the first source index and the weights of the sources from there.
fn taps(n_in: usize, n_out: usize) -> Vec<(usize, Vec<f64>)> {
    (0..n_out)
        .map(|o| {
            if n_out < n_in {
                // Area: the overlap of the source pixel [i, i + 1) n_out with the target [o, o + 1) n_in, in units of
                // 1 / (n_in n_out), over n_in. Integers, so the weights are exact and sum to 1.
                let (lo, hi) = (o * n_in, (o + 1) * n_in);
                let first = lo / n_out;
                let mut weights = Vec::new();
                let mut i = first;
                while i * n_out < hi {
                    let overlap = hi.min((i + 1) * n_out) - lo.max(i * n_out);
                    weights.push(overlap as f64 / n_in as f64);
                    i += 1;
                }
                (first, weights)
            } else if n_out == n_in {
                (o, vec![1.0])
            } else {
                // Bilinear at the pixel centres: source coordinate (o + 0.5) n_in / n_out - 0.5, clamped.
                let s = ((o as f64 + 0.5) * n_in as f64 / n_out as f64 - 0.5).max(0.0);
                let i0 = (s.floor() as usize).min(n_in - 1);
                let i1 = (i0 + 1).min(n_in - 1);
                let f = s - i0 as f64;
                if i1 == i0 {
                    (i0, vec![1.0])
                } else {
                    (i0, vec![1.0 - f, f])
                }
            }
        })
        .collect()
}

/// Resamples a square picture `[n_in][n_in][channels]` to `[n_out][n_out][channels]`: area weights when reducing, bilinear
/// when enlarging.
///
/// # Errors
///
/// [`MlError::Shape`] when `src` is not `n_in * n_in * channels` values or a size is 0.
pub fn resample_square(
    src: &[f32],
    n_in: usize,
    channels: usize,
    n_out: usize,
) -> Result<Vec<f32>> {
    if n_in == 0 || n_out == 0 || channels == 0 || src.len() != n_in * n_in * channels {
        return Err(MlError::Shape(format!(
            "a {n_in} x {n_in} x {channels} picture needs {} values, got {}",
            n_in * n_in * channels,
            src.len()
        )));
    }
    let tx = taps(n_in, n_out);
    // Horizontal pass: [n_in][n_out][channels] in f32.
    let mut mid = vec![0.0f32; n_in * n_out * channels];
    mid.par_chunks_mut(n_out * channels)
        .enumerate()
        .for_each(|(y, row)| {
            let line = &src[y * n_in * channels..(y + 1) * n_in * channels];
            for (o, (first, weights)) in tx.iter().enumerate() {
                for c in 0..channels {
                    let mut acc = 0.0f64;
                    for (k, w) in weights.iter().enumerate() {
                        acc += w * f64::from(line[(first + k) * channels + c]);
                    }
                    row[o * channels + c] = acc as f32;
                }
            }
        });
    // Vertical pass.
    let mut out = vec![0.0f32; n_out * n_out * channels];
    out.par_chunks_mut(n_out * channels)
        .enumerate()
        .for_each(|(oy, row)| {
            let (first, weights) = &tx[oy];
            for x in 0..n_out * channels {
                let mut acc = 0.0f64;
                for (k, w) in weights.iter().enumerate() {
                    acc += w * f64::from(mid[(first + k) * n_out * channels + x]);
                }
                row[x] = acc as f32;
            }
        });
    Ok(out)
}

/// The hole on the crop's grid: a target pixel is a hole when **any** source pixel that overlaps it is (exact integer
/// comparison of the pixel extents, so there is no rounding at the borders).
///
/// # Errors
///
/// [`MlError::Shape`] when `hole` is not `n_in * n_in` values or a size is 0.
pub fn resample_mask(hole: &[bool], n_in: usize, n_out: usize) -> Result<Vec<bool>> {
    if n_in == 0 || n_out == 0 || hole.len() != n_in * n_in {
        return Err(MlError::Shape(format!(
            "a {n_in} x {n_in} mask needs {} values, got {}",
            n_in * n_in,
            hole.len()
        )));
    }
    // The source pixels i with i n_out < (o + 1) n_in and (i + 1) n_out > o n_in.
    let span = |o: usize| {
        let first = (o * n_in) / n_out;
        let last = ((o + 1) * n_in).div_ceil(n_out); // exclusive
        first..last.min(n_in)
    };
    // Rows first: any hole in the target row's source rows, per source column.
    let mut out = vec![false; n_out * n_out];
    out.par_chunks_mut(n_out).enumerate().for_each(|(oy, row)| {
        let mut columns = vec![false; n_in];
        for y in span(oy) {
            for (c, &h) in columns.iter_mut().zip(&hole[y * n_in..(y + 1) * n_in]) {
                *c |= h;
            }
        }
        for (ox, d) in row.iter_mut().enumerate() {
            *d = columns[span(ox)].iter().any(|&h| h);
        }
    });
    Ok(out)
}

/// The composite on one grid: the pixels outside the hole are `image`'s, bit for bit, the pixels of the hole are `output`'s.
/// `image` and `output` are `[pixel][channels]`, `hole` one flag per pixel.
///
/// # Errors
///
/// [`MlError::Shape`] when the three do not describe the same number of pixels.
pub fn composite(
    image: &[f32],
    hole: &[bool],
    output: &[f32],
    channels: usize,
) -> Result<Vec<f32>> {
    if channels == 0 || image.len() != hole.len() * channels || output.len() != image.len() {
        return Err(MlError::Shape(format!(
            "{} pixels of {channels} channels, {} and {} values",
            hole.len(),
            image.len(),
            output.len()
        )));
    }
    let mut out = image.to_vec();
    for (p, _) in hole.iter().enumerate().filter(|(_, h)| **h) {
        out[p * channels..(p + 1) * channels]
            .copy_from_slice(&output[p * channels..(p + 1) * channels]);
    }
    Ok(out)
}

/// The model's crop `c` (`[512][512][channels]`) laid back over the window it was cut from: every pixel of `hole` (one flag per
/// pixel of the `side` x `side` window, at the photo's resolution) in `window` (`[side][side][channels]`) becomes the bilinear
/// sample of `c` at the pixel's centre; every other pixel stays as it was, bit for bit.
///
/// # Errors
///
/// [`MlError::Shape`] when the sizes do not fit.
pub fn composite_into_window(
    window: &mut [f32],
    hole: &[bool],
    side: usize,
    c: &[f32],
    channels: usize,
) -> Result<()> {
    if side == 0
        || channels == 0
        || window.len() != side * side * channels
        || hole.len() != side * side
        || c.len() != CROP_PX * CROP_PX * channels
    {
        return Err(MlError::Shape(format!(
            "a {side} x {side} window of {channels} channels, {} mask values and a crop of {} values do not fit",
            hole.len(),
            c.len()
        )));
    }
    let tx = taps_for_samples(side);
    window
        .par_chunks_mut(side * channels)
        .zip(hole.par_chunks(side))
        .enumerate()
        .for_each(|(y, (row, flags))| {
            let (y0, y1, fy) = tx[y];
            for (x, &flag) in flags.iter().enumerate() {
                if !flag {
                    continue;
                }
                let (x0, x1, fx) = tx[x];
                for k in 0..channels {
                    let at =
                        |yy: usize, xx: usize| f64::from(c[(yy * CROP_PX + xx) * channels + k]);
                    let top = (1.0 - fx) * at(y0, x0) + fx * at(y0, x1);
                    let bottom = (1.0 - fx) * at(y1, x0) + fx * at(y1, x1);
                    row[x * channels + k] = ((1.0 - fy) * top + fy * bottom) as f32;
                }
            }
        });
    Ok(())
}

/// For each pixel of a `side` window: the two crop indices and the weight of the second (bilinear at the centres).
fn taps_for_samples(side: usize) -> Vec<(usize, usize, f64)> {
    (0..side)
        .map(|p| {
            let s = ((p as f64 + 0.5) * CROP_PX as f64 / side as f64 - 0.5)
                .clamp(0.0, (CROP_PX - 1) as f64);
            let i0 = (s.floor() as usize).min(CROP_PX - 1);
            let i1 = (i0 + 1).min(CROP_PX - 1);
            (i0, i1, s - i0 as f64)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_is_the_box_grown_by_its_size_squared_and_inside_the_photo() {
        // 100 x 50 at (1000, 1000): grown to x 900..1200 and y 950..1100, squared to 300 about the centre (1050, 1025).
        let w = crop_window(4000, 3000, [1000, 1000, 1100, 1050]).expect("window");
        assert_eq!((w.x0, w.y0, w.side, w.covers_box), (900, 875, 300, true));
        assert!((w.scale() - 300.0 / 512.0).abs() < 1e-12);
        // A box in the corner: clipped, then squared and moved back inside.
        let w = crop_window(4000, 3000, [0, 0, 40, 40]).expect("window");
        assert_eq!((w.x0, w.y0, w.side), (0, 0, 80));
        let w = crop_window(4000, 3000, [3960, 2960, 4000, 3000]).expect("window");
        assert_eq!((w.x0, w.y0, w.side), (3920, 2920, 80));
        // A tall thin box: the window is as wide as the grown height.
        let w = crop_window(4000, 3000, [2000, 500, 2010, 900]).expect("window");
        assert_eq!(w.side, 1200);
        assert!(w.x0 + w.side <= 4000 && w.y0 + w.side <= 3000 && w.covers_box);
        // A box longer than the photo's short side cannot be squared inside the photo.
        let w = crop_window(4000, 1000, [500, 100, 3500, 900]).expect("window");
        assert_eq!((w.side, w.covers_box), (1000, false));
        // A box as wide as most of a small photo: the window is the photo's short side.
        let w = crop_window(300, 200, [50, 50, 250, 150]).expect("window");
        assert_eq!((w.x0, w.y0, w.side, w.covers_box), (50, 0, 200, true));
        // A small box in a small photo: a window of 60 px, which the crop enlarges.
        let w = crop_window(300, 200, [100, 80, 120, 100]).expect("window");
        assert_eq!((w.x0, w.y0, w.side), (80, 60, 60));
    }

    #[test]
    fn a_box_that_is_empty_or_outside_the_photo_is_refused() {
        for b in [
            [5, 5, 5, 9],
            [0, 0, 10, 0],
            [0, 0, 101, 10],
            [90, 90, 80, 95],
        ] {
            assert!(
                matches!(crop_window(100, 100, b), Err(MlError::Input(_))),
                "{b:?}"
            );
        }
        assert!(crop_window(0, 100, [0, 0, 1, 1]).is_err());
    }

    #[test]
    fn area_resampling_is_the_mean_of_the_pixels_under_a_target_pixel() {
        // 4 -> 2: the mean of 2 x 2.
        let src: Vec<f32> = (0..16).map(|v| v as f32).collect();
        let out = resample_square(&src, 4, 1, 2).expect("resamples");
        assert_eq!(out, [2.5, 4.5, 10.5, 12.5]);
        // 3 -> 2: target 0 is pixel 0 and half of pixel 1, target 1 is the other half of 1 and pixel 2 (each over 1.5).
        let row = [1.0f32, 2.0, 4.0];
        let src: Vec<f32> = (0..9).map(|i| row[i % 3]).collect();
        let out = resample_square(&src, 3, 1, 2).expect("resamples");
        let (a, b) = ((1.0 + 0.5 * 2.0) / 1.5, (0.5 * 2.0 + 4.0) / 1.5);
        assert!((f64::from(out[0]) - a).abs() < 1e-6 && (f64::from(out[1]) - b).abs() < 1e-6);
        // A constant picture stays constant at any ratio, and three channels do not mix.
        for (n_in, n_out) in [(7usize, 3usize), (1000, 512), (5, 5), (3, 8)] {
            let src: Vec<f32> = (0..n_in * n_in * 3)
                .map(|i| [0.25, 0.5, 0.75][i % 3])
                .collect();
            let out = resample_square(&src, n_in, 3, n_out).expect("resamples");
            for (i, v) in out.iter().enumerate() {
                assert!(
                    (v - [0.25, 0.5, 0.75][i % 3]).abs() < 1e-6,
                    "{n_in} -> {n_out}"
                );
            }
        }
        assert_eq!(
            resample_square(&[0.5; 4], 2, 1, 2).expect("same size"),
            [0.5; 4]
        );
        assert!(resample_square(&[0.0; 5], 2, 1, 2).is_err());
    }

    #[test]
    fn enlarging_is_bilinear_at_the_pixel_centres() {
        // A horizontal ramp 0, 1 enlarged to 4: 0, 0.25, 0.75, 1 (the end pixels clamp).
        let src = [0.0f32, 1.0, 0.0, 1.0];
        let out = resample_square(&src, 2, 1, 4).expect("resamples");
        for y in 0..4 {
            let row = &out[y * 4..(y + 1) * 4];
            for (v, w) in row.iter().zip([0.0, 0.25, 0.75, 1.0]) {
                assert!((v - w).abs() < 1e-6, "{row:?}");
            }
        }
    }

    #[test]
    fn a_target_pixel_is_a_hole_when_any_source_pixel_under_it_is() {
        // 3 -> 2: target 0 covers [0, 1.5) (pixels 0 and 1), target 1 covers [1.5, 3) (pixels 1 and 2).
        let mut hole = vec![false; 9];
        hole[0] = true; // pixel (0, 0)
        assert_eq!(
            resample_mask(&hole, 3, 2).expect("mask"),
            [true, false, false, false]
        );
        let mut hole = vec![false; 9];
        hole[4] = true; // the middle pixel touches all four targets
        assert_eq!(resample_mask(&hole, 3, 2).expect("mask"), [true; 4]);
        let mut hole = vec![false; 9];
        hole[8] = true;
        assert_eq!(
            resample_mask(&hole, 3, 2).expect("mask"),
            [false, false, false, true]
        );
        // Enlarging: a hole pixel of a 2 x 2 mask covers the 2 x 2 targets of a 4 x 4 one.
        let hole = [true, false, false, false];
        let out = resample_mask(&hole, 2, 4).expect("mask");
        assert_eq!(out.iter().filter(|h| **h).count(), 4);
        assert!(out[0] && out[1] && out[4] && out[5]);
        assert!(resample_mask(&[true; 3], 2, 2).is_err());
    }

    #[test]
    fn the_composite_keeps_the_known_pixels_bit_for_bit() {
        let image = vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6];
        let output = vec![9.0f32; 6];
        let out = composite(&image, &[false, true], &output, 3).expect("composite");
        assert_eq!(out, [0.1, 0.2, 0.3, 9.0, 9.0, 9.0]);
        assert!(composite(&image, &[true], &output, 3).is_err());
    }

    #[test]
    fn the_crop_laid_back_over_a_window_changes_only_the_hole() {
        let channels = 3;
        let c: Vec<f32> = (0..CROP_PX * CROP_PX * channels)
            .map(|i| ((i / channels) % CROP_PX) as f32 / CROP_PX as f32)
            .collect();
        // A window the size of the crop: the hole's pixels are the crop's, exactly.
        let side = CROP_PX;
        let mut window = vec![-1.0f32; side * side * channels];
        let mut hole = vec![false; side * side];
        for y in 100..140 {
            for x in 200..260 {
                hole[y * side + x] = true;
            }
        }
        composite_into_window(&mut window, &hole, side, &c, channels).expect("composite");
        for (p, &h) in hole.iter().enumerate() {
            for k in 0..channels {
                let v = window[p * channels + k];
                if h {
                    assert_eq!(v, c[p * channels + k]);
                } else {
                    assert_eq!(v, -1.0);
                }
            }
        }
        // A window of 256 px: a hole pixel reads between two crop pixels, and the others are still untouched.
        let side = 256;
        let mut window = vec![-1.0f32; side * side * channels];
        let mut hole = vec![false; side * side];
        hole[10 * side + 20] = true;
        composite_into_window(&mut window, &hole, side, &c, channels).expect("composite");
        // Pixel 20 of 256 is at crop x = (20.5 * 2) - 0.5 = 40.5: the mean of the crop's pixels 40 and 41.
        let want = (40.0 + 41.0) / 2.0 / CROP_PX as f32;
        assert!((window[(10 * side + 20) * channels] - want).abs() < 1e-6);
        assert_eq!(
            window.iter().filter(|v| **v == -1.0).count(),
            side * side * channels - channels
        );
        assert!(composite_into_window(&mut window, &hole, 255, &c, channels).is_err());
    }
}
