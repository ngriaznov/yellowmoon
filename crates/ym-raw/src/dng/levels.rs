//! Black and white levels of a DNG, per phase of the mosaic (`docs/38-dng-input.md` section 7.5).
//!
//! `BlackLevel` has a repeat of its own (`BlackLevelRepeatDim`, any size) and one value per plane;
//! the mosaic has its repeat (`CFARepeatPatternDim`). A level for a pixel is found by the position
//! in each repeat, so the two combine over the least common multiple of the repeats
//! ([`Levels::per_phase`]). The file anchors the repeat at the top-left corner of the `ActiveArea`, as it
//! does the colour filter pattern; the reader moves both to the stored image's corner once
//! ([`Levels::from_active_corner`]), and a crop to the `ActiveArea` or the default crop moves the phase with
//! its corner ([`PhaseLevels::shifted`]).

use serde::{Deserialize, Serialize};

use super::probe::RawLayout;

/// The levels as the file states them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Levels {
    /// `BlackLevelRepeatDim`: rows and columns of the black level repeat (default 1 by 1).
    pub black_repeat: [u8; 2],
    /// `BlackLevel`: `rows * cols * planes` values, ordered row, column, plane. Zero when the file
    /// has none. Fractional values (Pixel files) are kept.
    pub black: Vec<f32>,
    /// `BlackLevelDeltaH`: one value per column of the active area, added to the black level; empty
    /// when absent.
    pub black_delta_h: Vec<f32>,
    /// `BlackLevelDeltaV`: one value per row of the active area; empty when absent.
    pub black_delta_v: Vec<f32>,
    /// `WhiteLevel`: one value per plane (a single value is repeated).
    pub white: Vec<f32>,
    /// True when the file has a `BlackLevel` tag (otherwise the black level is the default, 0).
    pub black_stated: bool,
    /// True when the file has a `WhiteLevel` tag (otherwise the default for the bit depth).
    pub white_stated: bool,
    /// `LinearizationTable`: an index table from the stored value to a 16-bit linear value, applied
    /// while decoding. The white level is the table's output.
    #[serde(skip)]
    pub linearization: Option<Vec<u16>>,
}

/// The levels laid out for a mosaic or a set of planes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhaseLevels {
    /// Rows of the repeat (the least common multiple of the mosaic's and the black level's).
    pub rows: u16,
    /// Columns of the repeat.
    pub cols: u16,
    /// Planes: 1 for a mosaic (one sample per pixel), the sample count of a LinearRaw file.
    pub planes: u8,
    /// Black level per `(row, column, plane)`, index `(row * cols + col) * planes + plane`.
    pub black: Vec<f32>,
    /// White level per colour plane of the file (a mosaic's planes are the values of
    /// [`CfaLayout::plane_of`](super::cfa::CfaLayout::plane_of)).
    pub white: Vec<f32>,
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn lcm(a: u32, b: u32) -> u32 {
    a / gcd(a, b) * b
}

impl Levels {
    /// The levels with the black level repeat moved from the top-left corner `(left, top)` of the `ActiveArea`,
    /// where the file anchors it, to the stored image's own corner (as [`super::cfa::CfaLayout::from_active_corner`] does for
    /// the mosaic). `planes` is the number of values of one cell: 1 for a mosaic, the plane count for LinearRaw.
    pub fn from_active_corner(&self, left: u32, top: u32, planes: usize, mosaic: bool) -> Self {
        let (rows, cols) = (
            u32::from(self.black_repeat[0]),
            u32::from(self.black_repeat[1]),
        );
        let per_cell = if mosaic { 1 } else { planes };
        let (dy, dx) = ((rows - top % rows) % rows, (cols - left % cols) % cols);
        if (dx == 0 && dy == 0) || self.black.len() != (rows * cols) as usize * per_cell {
            return self.clone();
        }
        let mut black = Vec::with_capacity(self.black.len());
        for y in 0..rows {
            for x in 0..cols {
                let at = (((y + dy) % rows) * cols + (x + dx) % cols) as usize * per_cell;
                black.extend_from_slice(&self.black[at..at + per_cell]);
            }
        }
        Self {
            black,
            ..self.clone()
        }
    }

    /// The levels for `layout`, with the repeat of the mosaic and of the black level combined. For
    /// a mosaic the result has one plane and a repeat of the least common multiple; for LinearRaw
    /// it has the file's repeat and one entry per plane.
    pub fn per_phase(&self, layout: &RawLayout) -> PhaseLevels {
        let planes = layout.planes();
        let (br, bc) = (
            u32::from(self.black_repeat[0]),
            u32::from(self.black_repeat[1]),
        );
        let (rows, cols) = match layout {
            RawLayout::Cfa(cfa) => (lcm(br, u32::from(cfa.rows)), lcm(bc, u32::from(cfa.cols))),
            RawLayout::Linear { .. } => (br, bc),
        };
        let stored_planes = if matches!(layout, RawLayout::Cfa(_)) {
            1
        } else {
            usize::from(planes)
        };
        let mut black = Vec::with_capacity(rows as usize * cols as usize * stored_planes);
        for y in 0..rows {
            for x in 0..cols {
                for plane in 0..stored_planes {
                    let at = ((y % br) * bc + (x % bc)) as usize * stored_planes + plane;
                    black.push(self.black.get(at).copied().unwrap_or(0.0));
                }
            }
        }
        let white = (0..usize::from(planes))
            .map(|p| {
                self.white
                    .get(p)
                    .or_else(|| self.white.first())
                    .copied()
                    .unwrap_or(0.0)
            })
            .collect();
        PhaseLevels {
            rows: rows as u16,
            cols: cols as u16,
            planes: stored_planes as u8,
            black,
            white,
        }
    }
}

impl PhaseLevels {
    /// The black level of pixel `(x, y)` (plane 0 for a mosaic), without the per-row and per-column
    /// deltas.
    pub fn black_at(&self, x: u32, y: u32, plane: usize) -> f32 {
        let (rows, cols) = (u32::from(self.rows), u32::from(self.cols));
        let at = ((y % rows) * cols + (x % cols)) as usize * usize::from(self.planes) + plane;
        self.black.get(at).copied().unwrap_or(0.0)
    }

    /// The white level of a plane.
    pub fn white_of(&self, plane: usize) -> f32 {
        self.white
            .get(plane)
            .or_else(|| self.white.first())
            .copied()
            .unwrap_or(0.0)
    }

    /// The same levels seen from a corner moved to `(left, top)`: the phase moves with it.
    pub fn shifted(&self, left: u32, top: u32) -> Self {
        let (rows, cols) = (u32::from(self.rows), u32::from(self.cols));
        let mut black = Vec::with_capacity(self.black.len());
        for y in 0..rows {
            for x in 0..cols {
                for plane in 0..usize::from(self.planes) {
                    black.push(self.black_at(x + left, y + top, plane));
                }
            }
        }
        Self {
            black,
            ..self.clone()
        }
    }

    /// The levels of the mosaic after each `m` by `m` block is averaged into one photosite: the
    /// black level of a binned photosite is the mean of the black levels of its block (the mean of
    /// the samples then has exactly that black level). The repeat is `m` times smaller on each
    /// side; the white levels are per plane and unchanged. Levels whose repeat `m` does not divide
    /// are returned as they are.
    pub fn binned(&self, m: u8) -> Self {
        let m = u32::from(m);
        let (rows, cols) = (u32::from(self.rows), u32::from(self.cols));
        if m < 2 || rows % m != 0 || cols % m != 0 || self.planes != 1 {
            return self.clone();
        }
        let (nr, nc) = (rows / m, cols / m);
        let mut black = Vec::with_capacity((nr * nc) as usize);
        for cy in 0..nr {
            for cx in 0..nc {
                let mut sum = 0.0f64;
                for dy in 0..m {
                    for dx in 0..m {
                        sum += f64::from(self.black_at(cx * m + dx, cy * m + dy, 0));
                    }
                }
                black.push((sum / f64::from(m * m)) as f32);
            }
        }
        Self {
            rows: nr as u16,
            cols: nc as u16,
            black,
            ..self.clone()
        }
    }

    /// True when every pixel has the same black level in every plane.
    pub fn black_is_uniform(&self) -> bool {
        self.black.windows(2).all(|w| w[0] == w[1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dng::cfa::CfaLayout;

    fn rggb() -> RawLayout {
        RawLayout::Cfa(
            CfaLayout::parse(Some(&[2, 2]), Some(&[0, 1, 1, 2]), None, None).expect("rggb"),
        )
    }

    fn levels(repeat: [u8; 2], black: Vec<f32>) -> Levels {
        Levels {
            black_repeat: repeat,
            black,
            black_delta_h: Vec::new(),
            black_delta_v: Vec::new(),
            white: vec![16383.0],
            black_stated: true,
            white_stated: true,
            linearization: None,
        }
    }

    #[test]
    fn a_two_by_two_black_level_maps_onto_a_two_by_two_mosaic() {
        let phase = levels([2, 2], vec![510.0, 511.0, 512.0, 513.0]).per_phase(&rggb());
        assert_eq!((phase.rows, phase.cols, phase.planes), (2, 2, 1));
        assert_eq!(phase.black, vec![510.0, 511.0, 512.0, 513.0]);
        assert_eq!(phase.black_at(3, 1, 0), 513.0);
        assert_eq!(phase.white, vec![16383.0; 3]);
    }

    #[test]
    fn a_single_black_level_fills_every_phase_of_a_larger_repeat() {
        let six: Vec<u64> = (0..36).map(|i| (i % 3) as u64).collect();
        let cfa = CfaLayout::parse(Some(&[6, 6]), Some(&six), None, None).expect("six");
        let phase = levels([1, 1], vec![64.0]).per_phase(&RawLayout::Cfa(cfa));
        assert_eq!((phase.rows, phase.cols), (6, 6));
        assert!(phase.black.iter().all(|b| *b == 64.0));
    }

    #[test]
    fn different_repeats_combine_over_their_least_common_multiple() {
        // A 2 by 2 black level over a 3 by 3 mosaic repeats every 6 pixels.
        let nine: Vec<u64> = (0..9).map(|i| (i % 3) as u64).collect();
        let cfa = CfaLayout::parse(Some(&[3, 3]), Some(&nine), None, None).expect("three");
        let phase = levels([2, 2], vec![1.0, 2.0, 3.0, 4.0]).per_phase(&RawLayout::Cfa(cfa));
        assert_eq!((phase.rows, phase.cols), (6, 6));
        assert_eq!(phase.black_at(0, 0, 0), 1.0);
        assert_eq!(phase.black_at(5, 5, 0), 4.0);
        assert_eq!(phase.black_at(2, 1, 0), 3.0);
    }

    #[test]
    fn the_phase_moves_with_the_active_area_corner() {
        let phase = levels([2, 2], vec![1.0, 2.0, 3.0, 4.0]).per_phase(&rggb());
        let shifted = phase.shifted(1, 0);
        assert_eq!(shifted.black, vec![2.0, 1.0, 4.0, 3.0]);
        assert_eq!(phase.shifted(0, 1).black, vec![3.0, 4.0, 1.0, 2.0]);
        assert_eq!(phase.shifted(2, 2), phase);
    }

    #[test]
    fn linear_raw_has_one_black_and_white_level_per_plane() {
        let layout = RawLayout::Linear {
            planes: 3,
            plane_colors: vec![
                crate::dng::cfa::PlaneColor::Red,
                crate::dng::cfa::PlaneColor::Green,
                crate::dng::cfa::PlaneColor::Blue,
            ],
        };
        let mut l = levels([1, 1], vec![10.0, 20.0, 30.0]);
        l.white = vec![100.0, 200.0, 300.0];
        let phase = l.per_phase(&layout);
        assert_eq!((phase.rows, phase.cols, phase.planes), (1, 1, 3));
        assert_eq!(phase.black_at(5, 5, 2), 30.0);
        assert_eq!(phase.white_of(1), 200.0);
        assert!(!phase.black_is_uniform());
    }
}
