//! The photo's own noise by level, and the bound it puts on a filled area's grain (`docs/37` section 4.3, OR-F12).
//!
//! The noise round a hole is measured in calm blocks. Where the ring holds none (a hole among fine branches, on a fabric)
//! texture is measured as noise and the grain becomes a speckle. **The added grain is never stronger than the noise the photo
//! itself has at that brightness.** The photo's noise is measured with the same estimator ([`noise::covariance`]) on windows
//! spread over the whole photo, one table entry per level and channel; the ring's expected noise is the table read at each
//! ring pixel's own level. The share of the ring's noise that the photo's noise explains scales the ring's covariance.
//!
//! Both sides are pixels of the Input's analysis picture with the lens's vignetting gain taken out, so that a level means the
//! same raw signal in the centre and in a corner. A level alone does not say the noise, though: a camera may have brightened
//! its corners before it wrote the raw file, and no table tells. So the table is also by the distance from the centre. The
//! share is a ratio, so what the nodes before the removal do to the noise cancels.
//!
//! **Continuous in the pixels**, like the measure it uses: every weight is a ramp, nothing is sorted or dropped.

use super::noise::{self, Pixel};

/// The half-width of the triangle that weights a pixel by its level, in LogC4 code: about one stop in the curve's
/// logarithmic range.
pub const LEVEL_HALF: f64 = 0.065;
/// The distance between the levels the table holds.
pub const LEVEL_STEP: f64 = LEVEL_HALF / 2.0;
/// The level of the table's first entry. Codes under it read as it.
pub const LEVEL_FIRST: f64 = -0.1;
/// The entries of the table: up to a code of 1.1.
pub const LEVELS: usize = 38;
/// The distances from the centre the table holds, as shares of the half-diagonal: the centre, halfway and a corner. A pixel
/// counts towards the two round it in proportion.
pub const RADII: usize = 3;
/// The weighted pixels from which a level of the table is trusted in full. Below, the ring's own measure takes its place
/// in proportion, so that a level the photo's windows did not meet bounds nothing. A sixteenth of one window.
pub const LEVEL_SUPPORT: f64 = 256.0;

/// A high-passed pixel with the level it lies at: the mean of its 5 by 5 box, per channel (not the pixel itself, whose own
/// noise would choose its level).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Leveled {
    /// The pixel as [`noise::Measure`] makes it.
    pub pixel: Pixel,
    /// The level per channel.
    pub level: [f64; 3],
    /// The distance from the photo's centre, 0 to 1 (a corner).
    pub radius: f64,
}

/// The share of a pixel at `radius` in entry `k` of the table's distances.
fn radius_weight(radius: f64, k: usize) -> f64 {
    let last = (RADII - 1) as f64;
    (1.0 - (radius.clamp(0.0, 1.0) * last - k as f64).abs()).max(0.0)
}

/// The variance of the photo's noise per channel by distance from the centre and level, with how far each entry is trusted.
#[derive(Debug, Clone, PartialEq)]
pub struct PhotoNoise {
    entries: [Vec<[(f64, f64); 3]>; RADII],
}

impl PhotoNoise {
    /// The table from the pixels of the photo's windows, in a fixed order.
    #[must_use]
    pub fn build(pixels: &[Leveled]) -> Self {
        // Each entry takes the pixels whose triangle reaches it, in the order given; the others are not visited for it.
        let entries = std::array::from_fn(|r| {
            let mut levels = vec![[(0.0, 0.0); 3]; LEVELS];
            let mut near: Vec<(Vec<Pixel>, f64)> = vec![(Vec::new(), 0.0); LEVELS];
            for c in 0..3 {
                for (pixels, support) in &mut near {
                    pixels.clear();
                    *support = 0.0;
                }
                for p in pixels {
                    let radial = radius_weight(p.radius, r);
                    if radial <= 0.0 {
                        continue;
                    }
                    let (pos, hp, held) = p.pixel;
                    let entry = |l: f64| (l - LEVEL_FIRST) / LEVEL_STEP;
                    // A level that is not a number casts to 0 and weighs nothing below.
                    let first = entry(p.level[c] - LEVEL_HALF).floor().max(0.0) as usize;
                    let end =
                        (entry(p.level[c] + LEVEL_HALF).ceil().max(0.0) as usize + 1).min(LEVELS);
                    for (k, (taken, support)) in near.iter_mut().enumerate().take(end).skip(first) {
                        let at = LEVEL_FIRST + k as f64 * LEVEL_STEP;
                        let w = (1.0 - (p.level[c] - at).abs() / LEVEL_HALF).max(0.0) * radial;
                        if w > 0.0 {
                            *support += held * w;
                            taken.push((pos, hp, held * w));
                        }
                    }
                }
                for (entry, (taken, support)) in levels.iter_mut().zip(&near) {
                    if *support > 0.0 {
                        entry[c] = (
                            noise::covariance(taken)[c][c],
                            (support / LEVEL_SUPPORT).min(1.0),
                        );
                    }
                }
            }
            levels
        });
        Self { entries }
    }

    /// The variance and the trust of channel `c` at `level` and `radius`, linear between the entries.
    #[must_use]
    pub fn at(&self, c: usize, level: f64, radius: f64) -> (f64, f64) {
        let last = LEVELS - 1;
        let t = ((level - LEVEL_FIRST) / LEVEL_STEP).clamp(0.0, last as f64);
        // A level that is not a number casts to entry 0.
        let k = (t as usize).min(last);
        let f = t - k as f64;
        // The variance is the mean of the entries round the place, weighted by their trust, so that an entry with no pixel
        // does not pull it to 0.
        let (mut sum, mut trust) = (0.0, 0.0);
        for (r, levels) in self.entries.iter().enumerate() {
            let near = radius_weight(radius, r);
            for (entry, part) in [(levels[k][c], 1.0 - f), (levels[(k + 1).min(last)][c], f)] {
                let w = near * part * entry.1;
                sum += w * entry.0;
                trust += w;
            }
        }
        if trust > 0.0 {
            (sum / trust, trust.min(1.0))
        } else {
            (0.0, 0.0)
        }
    }

    /// The share, 0 to 1, of the ring's noise covariance that the photo's noise at the ring's levels explains. 1 (no bound)
    /// where the ring measures no noise or the table knows none of its levels.
    #[must_use]
    pub fn share(&self, ring: &[Leveled]) -> f64 {
        let pixels: Vec<Pixel> = ring.iter().map(|p| p.pixel).collect();
        let own = noise::covariance(&pixels);
        let measured = own[0][0] + own[1][1] + own[2][2];
        let mut expected = 0.0;
        let mut held = 0.0;
        for p in ring {
            let m = p.pixel.2;
            held += m;
            for (c, row) in own.iter().enumerate() {
                let (var, trust) = self.at(c, p.level[c], p.radius);
                expected += m * (trust * var + (1.0 - trust) * row[c]);
            }
        }
        if held > 0.0 && measured > 0.0 {
            let share = expected / held / measured;
            if share.is_finite() {
                return share.clamp(0.0, 1.0);
            }
        }
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::removal::Window;
    use crate::removal::noise::Measure;

    /// Unit noise of a place and channel: the sum of twelve hashed values, the same on every run.
    fn unit(x: i64, y: i64, c: usize) -> f64 {
        let mut h = (x as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
            .wrapping_add(c as u64 + 1);
        (0..12)
            .map(|_| {
                h ^= h >> 31;
                h = h.wrapping_mul(0xD6E8_FEB8_6659_FD93);
                (h >> 40) as f64 / f64::from(1u32 << 24)
            })
            .sum::<f64>()
            - 6.0
    }

    /// The noise of the test camera: less in code the higher the level.
    fn sigma(level: f64) -> f64 {
        0.006 - 0.01 * (level - 0.2)
    }

    /// A `side` by `side` patch at `level` per channel with the camera's noise, plus `extra`.
    fn patch(
        at: i64,
        side: usize,
        level: [f64; 3],
        extra: impl Fn(i64, i64) -> f64,
    ) -> Vec<Leveled> {
        let read = |x: i64, y: i64| {
            Some(std::array::from_fn(|c| {
                level[c] + sigma(level[c]) * unit(x, y, c) + extra(x, y)
            }))
        };
        let mut measure = Measure::new(Window::new(at - 3, -3, side + 6, side + 6), read);
        let mut out = Vec::new();
        for y in 0..side as i64 {
            for x in at..at + side as i64 {
                if let (Some(pixel), Some(v)) = (measure.pixel(x, y), read(x, y)) {
                    let level = std::array::from_fn(|c| v[c] - pixel.1[c]);
                    out.push(Leveled {
                        pixel,
                        level,
                        radius: 0.0,
                    });
                }
            }
        }
        out
    }

    fn photo() -> PhotoNoise {
        let mut pixels = patch(0, 96, [0.2; 3], |_, _| 0.0);
        pixels.extend(patch(200, 96, [0.45; 3], |_, _| 0.0));
        PhotoNoise::build(&pixels)
    }

    #[test]
    fn the_table_holds_the_noise_of_each_level() {
        let noise = photo();
        for level in [0.2, 0.45] {
            let (var, trust) = noise.at(1, level, 0.0);
            assert_eq!(trust, 1.0);
            let truth = sigma(level) * sigma(level);
            assert!((var / truth - 1.0).abs() < 0.15, "{level}: {var} {truth}");
        }
    }

    #[test]
    fn a_ring_of_noise_alone_keeps_its_grain_at_each_channels_own_level() {
        let noise = photo();
        // The second is a saturated colour: two channels dark and noisy, one bright and quiet.
        for level in [[0.2; 3], [0.45, 0.2, 0.2]] {
            let share = noise.share(&patch(500, 48, level, |_, _| 0.0));
            assert!(share > 0.9, "{level:?}: {share}");
        }
    }

    #[test]
    fn a_ring_of_fine_texture_is_bounded_by_the_photos_noise() {
        let noise = photo();
        // Strokes a pixel wide, three times the noise, everywhere: there is no calm block.
        let texture = |x: i64, y: i64| 0.02 * unit(x / 2, y / 2 + 7000, 0);
        let share = noise.share(&patch(500, 48, [0.2; 3], texture));
        assert!(share < 0.3, "{share}");
        assert!(share > 0.0);
    }

    #[test]
    fn a_level_the_photo_has_not_met_bounds_nothing() {
        let texture = |x: i64, y: i64| 0.02 * unit(x / 2, y / 2 + 7000, 0);
        let ring = patch(500, 48, [0.8; 3], texture);
        assert_eq!(photo().share(&ring), 1.0);
        assert_eq!(PhotoNoise::build(&[]).share(&ring), 1.0);
        assert_eq!(photo().share(&[]), 1.0);
    }
}
