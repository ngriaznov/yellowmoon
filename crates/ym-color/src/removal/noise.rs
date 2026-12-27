//! The photo's noise, measured round a removal, for the grain of its filled area (`docs/37` section 4.3).
//!
//! The pixels are high-passed (`v - box5(v)`) and put into blocks of [`BLOCK`] by [`BLOCK`] on a lattice fixed to the photo
//! frame. Each block's pixels are split in two interleaved halves (2 by 2 squares, as a chequerboard). The calmest blocks by
//! one half's energy are measured on the **other** half, then the halves change places: the pixels that choose a block are not
//! the pixels that are measured, so on pure noise the choice does not pull the answer down.
//!
//! **Every step is a continuous function of the pixels**, so the device's `f32` cannot reach another answer by putting two
//! nearly equal numbers in another order:
//!
//! * a pixel counts only if nothing in its 5 by 5 window is **flat** (looked at in nine places of it) ([`liveliness`]): a pixel equal to two of its four
//!   neighbours lies in an area that holds no measurement of noise (clipped to white or black), and its high-pass, or that of a
//!   pixel beside it, would be nothing or the step at the area's edge. Such pixels are not calm; they are left out;
//! * a block counts by how much it holds ([`validity`]) times a ramp over its energy ([`calm_weight`]), and the ramp is placed
//!   so that the weights add to a quarter of the blocks' validity ([`ramp_place`]). No block is in or out, and nothing is sorted;
//! * a measured half many times stronger than the calm energy is left out again ([`gate`]).
//!
//! All sums run in a fixed order (blocks in reading order, pixels in reading order within a block).

use std::collections::BTreeMap;

use super::Window;

/// The side of a block in pixels.
pub const BLOCK: i64 = 8;
/// The pixels a half of a block holds to count in full.
pub const FULL_HALF: f64 = 8.0;
/// The weighted pixels under which the covariance fades to nothing instead of being their mean. Without it the answer would
/// stay what the last pixels say, however little they count, and fall to 0 only when they are gone.
pub const FEW_HELD: f64 = 4.0;
/// The share of the blocks' validity that the weights add to.
pub const CALM_SHARE: f64 = 0.25;
/// Where the ramp of [`calm_weight`] reaches 0, in units of its place; it is 1 up to this less 1.
pub const RAMP_END: f64 = 1.5;
/// The measured half of a block counts in full up to this many times the calm energy (the weighted mean of the choosing
/// halves' energies), and not at all from [`GATE_END`]: a half that is calm to choose by and many times stronger where it is
/// measured holds something that is not noise (the corner of an edge). Noise alone does not come near it.
pub const GATE_START: f64 = 5.0;
/// Where the gate of [`GATE_START`] reaches 0.
pub const GATE_END: f64 = 10.0;
/// The squared difference between neighbours below which they are equal: one step of a 16-bit code, squared. It is the
/// resolution of the numbers, not a level of the picture: `f32` rounding of a flat area is far below it, and the faintest
/// noise a raw holds is far above.
pub const FLAT_DIFFERENCE: f64 = 1.0 / (65_536.0 * 65_536.0);
/// `var(v - box5(v)) = 24/25 var(v)` on white noise.
pub const HIGH_PASS_GAIN: f64 = 25.0 / 24.0;

/// A symmetric 3 by 3 matrix, row by row.
pub type Matrix = [[f64; 3]; 3];

/// A high-passed pixel: its place in the photo, `v - box5(v)`, and how much of a measurement it is (0 to 1).
pub type Pixel = ([i64; 2], [f64; 3], f64);

/// The side of the neighbourhood a pixel is measured in: the 5 by 5 box of the high-pass and a pixel round it.
pub const REACH: usize = 7;

/// How lively a pixel is from the squared differences to its four neighbours (a missing one counts as different): 0 where two
/// of them are equal to it, 1 where the second smallest difference is twice [`FLAT_DIFFERENCE`] or more.
#[must_use]
pub fn liveliness([a, b, c, d]: [f64; 4]) -> f64 {
    // The second smallest of the four, without a sort.
    let second = a.min(b).max(c.min(d)).min(a.max(b).min(c.max(d)));
    (second / FLAT_DIFFERENCE - 1.0).clamp(0.0, 1.0)
}

/// A picture being measured: each of its pixels is read, and judged flat or not, once, however many windows it lies in.
pub struct Measure<F> {
    read: F,
    area: Window,
    values: Vec<Option<Option<[f64; 3]>>>,
    lively: Vec<f64>,
}

impl<F: Fn(i64, i64) -> Option<[f64; 3]>> Measure<F> {
    /// Over `read`, keeping what it finds inside `area` (a pixel outside it is read each time).
    pub fn new(area: Window, read: F) -> Self {
        Self {
            read,
            area,
            values: vec![None; area.len()],
            lively: vec![-1.0; area.len()],
        }
    }

    fn value(&mut self, x: i64, y: i64) -> Option<[f64; 3]> {
        match self.area.index(x, y) {
            Some(i) => *self.values[i].get_or_insert_with(|| (self.read)(x, y)),
            None => (self.read)(x, y),
        }
    }

    fn liveliness_at(&mut self, x: i64, y: i64, v: [f64; 3]) -> f64 {
        let at = self.area.index(x, y);
        if let Some(i) = at
            && self.lively[i] >= 0.0
        {
            return self.lively[i];
        }
        let squared = [(x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)].map(|(a, b)| {
            self.value(a, b).map_or(f64::INFINITY, |n| {
                (n[0] - v[0]) * (n[0] - v[0])
                    + (n[1] - v[1]) * (n[1] - v[1])
                    + (n[2] - v[2]) * (n[2] - v[2])
            })
        });
        let out = liveliness(squared);
        if let Some(i) = at {
            self.lively[i] = out;
        }
        out
    }

    /// The pixel `(x, y)`: none where the 5 by 5 box is not entirely inside the picture or holds a value that is not finite.
    pub fn pixel(&mut self, x: i64, y: i64) -> Option<Pixel> {
        let mut sum = [0.0f64; 3];
        for j in -2..=2 {
            for i in -2..=2 {
                let p = self.value(x + i, y + j)?;
                sum[0] += p[0];
                sum[1] += p[1];
                sum[2] += p[2];
            }
        }
        let centre = self.value(x, y)?;
        let hp = [
            centre[0] - sum[0] / 25.0,
            centre[1] - sum[1] / 25.0,
            centre[2] - sum[2] / 25.0,
        ];
        if !hp.iter().all(|e| e.is_finite()) {
            return None;
        }
        // The window is looked at in nine places, two pixels apart: an area of two pixels or more that reaches into it is met.
        let mut held = 1.0f64;
        for j in [-2, 0, 2] {
            for i in [-2, 0, 2] {
                let v = self.value(x + i, y + j)?;
                held = held.min(self.liveliness_at(x + i, y + j, v));
            }
        }
        Some(([x, y], hp, held))
    }
}

/// [`Measure::pixel`] of one pixel.
#[must_use]
pub fn pixel(read: &dyn Fn(i64, i64) -> Option<[f64; 3]>, x: i64, y: i64) -> Option<Pixel> {
    Measure::new(Window::new(x - 3, y - 3, REACH, REACH), read).pixel(x, y)
}

/// How much a block counts, from the presence its poorer half holds: a block with little in either half cannot choose or be
/// measured.
#[must_use]
pub fn validity(held: f64) -> f64 {
    (held / FULL_HALF).clamp(0.0, 1.0)
}

/// The weight of a block of energy `energy` when the ramp is at `place` (above 0): 1 up to half of it, 0 from one and a half.
#[must_use]
pub fn calm_weight(energy: f64, place: f64) -> f64 {
    (RAMP_END - energy / place).clamp(0.0, 1.0)
}

/// The share of a measured half of energy `energy` that is kept when the calm energy is `calm` (above 0). It takes the calm
/// energy and not the ramp's place, which is not settled where the weights of a few blocks add to the quarter exactly.
#[must_use]
pub fn gate(energy: f64, calm: f64) -> f64 {
    ((GATE_END - energy / calm) / (GATE_END - GATE_START)).clamp(0.0, 1.0)
}

/// The place of the ramp for blocks given as `(energy, validity)`: where the weighted validity reaches [`CALM_SHARE`] of all of
/// it. The sum grows with the place, so it is found by halving the range of the floating-point numbers themselves.
#[must_use]
pub fn ramp_place(blocks: &[(f64, f64)]) -> Option<f64> {
    let total: f64 = blocks.iter().map(|b| b.1).sum();
    let top = blocks
        .iter()
        .filter(|b| b.1 > 0.0)
        .map(|b| b.0)
        .fold(0.0, f64::max);
    if total <= 0.0 || top <= 0.0 || !top.is_finite() {
        return None;
    }
    let target = CALM_SHARE * total;
    let (mut low, mut high) = (0.0f64.to_bits(), (2.0 * top).to_bits());
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        let place = f64::from_bits(middle);
        let sum: f64 = blocks.iter().map(|b| b.1 * calm_weight(b.0, place)).sum();
        if sum < target {
            low = middle;
        } else {
            high = middle;
        }
    }
    Some(f64::from_bits(high))
}

/// The weighted second moments of one half of one block.
#[derive(Clone, Copy, Default)]
struct Half {
    held: f64,
    moments: Matrix,
}

impl Half {
    fn add(&mut self, hp: [f64; 3], m: f64) {
        if m > 0.0 {
            self.held += m;
            for (row, a) in self.moments.iter_mut().zip(hp) {
                for (e, b) in row.iter_mut().zip(hp) {
                    *e += m * a * b;
                }
            }
        }
    }

    fn energy(&self) -> f64 {
        if self.held > 0.0 {
            (self.moments[0][0] + self.moments[1][1] + self.moments[2][2]) / self.held
        } else {
            0.0
        }
    }
}

/// The covariance of the noise in high-passed pixels given in reading order: 0 where none holds a measurement.
#[must_use]
pub fn covariance(pixels: &[Pixel]) -> Matrix {
    let mut blocks: BTreeMap<(i64, i64), [Half; 2]> = BTreeMap::new();
    for &([x, y], hp, m) in pixels {
        let half = (x.div_euclid(2) + y.div_euclid(2)).rem_euclid(2) as usize;
        blocks
            .entry((y.div_euclid(BLOCK), x.div_euclid(BLOCK)))
            .or_default()[half]
            .add(hp, m);
    }
    let blocks: Vec<[Half; 2]> = blocks.into_values().collect();
    let valid: Vec<f64> = blocks
        .iter()
        .map(|b| validity(b[0].held.min(b[1].held)))
        .collect();
    let mut held = 0.0;
    let mut sum = [[0.0; 3]; 3];
    for chooser in 0..2 {
        let chosen: Vec<(f64, f64)> = blocks
            .iter()
            .zip(&valid)
            .map(|(b, &valid)| (b[chooser].energy(), valid))
            .collect();
        let Some(place) = ramp_place(&chosen) else {
            continue;
        };
        let (mut weights, mut calm) = (0.0, 0.0);
        for &(energy, valid) in &chosen {
            let w = valid * calm_weight(energy, place);
            weights += w;
            calm += w * energy;
        }
        if weights <= 0.0 || calm <= 0.0 {
            continue;
        }
        let calm = calm / weights;
        for (block, &(energy, valid)) in blocks.iter().zip(&chosen) {
            let other = &block[1 - chooser];
            let w = valid * calm_weight(energy, place) * gate(other.energy(), calm);
            if w > 0.0 {
                held += w * other.held;
                for (row, o) in sum.iter_mut().zip(other.moments) {
                    for (e, v) in row.iter_mut().zip(o) {
                        *e += w * v;
                    }
                }
            }
        }
    }
    // With nothing measured the sum is 0, and it fades there: below [`FEW_HELD`] pixels the mean is not a mean any more.
    sum.map(|row| row.map(|e| e * HIGH_PASS_GAIN / held.max(FEW_HELD)))
}

/// The symmetric square root of the positive part of a symmetric matrix (negative eigenvalues count as 0), by Jacobi rotations.
/// It is continuous in the matrix, so `root * z` is noise with that covariance for unit noise `z`. A matrix that is not finite
/// gives 0.
#[must_use]
pub fn positive_root(m: Matrix) -> Matrix {
    let scale = m.iter().flatten().fold(0.0f64, |s, e| s.max(e.abs()));
    if scale <= 0.0 || m.iter().flatten().any(|e| !e.is_finite()) {
        return [[0.0; 3]; 3];
    }
    let mut a = m.map(|row| row.map(|e| e / scale));
    let mut v: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..ROOT_SWEEPS {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let (apq, d) = (a[p][q], a[q][q] - a[p][p]);
            let den = d.abs() + (d * d + 4.0 * apq * apq).sqrt();
            if apq == 0.0 || den <= 0.0 {
                continue;
            }
            let t = if d < 0.0 { -2.0 * apq } else { 2.0 * apq } / den;
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in a.iter_mut().chain(&mut v) {
                let (x, y) = (row[p], row[q]);
                row[p] = c * x - s * y;
                row[q] = s * x + c * y;
            }
            let (rp, rq) = (a[p], a[q]);
            for k in 0..3 {
                a[p][k] = c * rp[k] - s * rq[k];
                a[q][k] = s * rp[k] + c * rq[k];
            }
        }
    }
    let root: [f64; 3] = std::array::from_fn(|k| (a[k][k].max(0.0) * scale).sqrt());
    std::array::from_fn(|i| {
        std::array::from_fn(|j| (0..3).map(|k| v[i][k] * root[k] * v[j][k]).sum())
    })
}

/// The Jacobi sweeps of [`positive_root`]: a 3 by 3 matrix is diagonal to rounding well before.
pub const ROOT_SWEEPS: usize = 8;

#[cfg(test)]
mod tests;
