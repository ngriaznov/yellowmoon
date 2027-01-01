//! The perspective correction as the crop keeps it (`docs/40-perspective.md` section 4): the four
//! sliders and the lines drawn on the photo. Rendering reads the sliders and never the lines.

use serde::{Deserialize, Serialize};

use super::SettingsError;
use crate::pipeline::perspective::{Correction, MAX_AMOUNT_PCT, MAX_ANGLE_DEG, MAX_ASPECT};
/// A line drawn on the photo: its kind and two points as fractions of the photo as the camera
/// oriented it, after the lens corrections.
pub use crate::pipeline::perspective::{GuideLine as Line, LineKind};

/// Most lines of one kind.
const LINES_OF_A_KIND: usize = 2;

/// The drawn lines: at most two of each kind, in the order they were drawn.
///
/// It is `Copy`, so that [`Crop`](super::Crop) stays `Copy`. JSON: an array of lines. A longer array
/// is read as the newest two of each kind, as a third line replaces the older one in the panel.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(from = "Vec<Line>", into = "Vec<Line>")]
pub struct Lines([Option<Line>; 2 * LINES_OF_A_KIND]);

impl Lines {
    /// The lines, oldest first.
    pub fn iter(&self) -> impl Iterator<Item = Line> {
        self.0.into_iter().flatten()
    }

    /// Whether there is no line.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0[0].is_none()
    }
}

impl From<Vec<Line>> for Lines {
    fn from(lines: Vec<Line>) -> Self {
        let (mut vertical, mut level) = (0, 0);
        let mut kept: Vec<Line> = lines
            .into_iter()
            .rev()
            .filter(|line| {
                let count = match line.kind {
                    LineKind::Vertical => &mut vertical,
                    LineKind::Level => &mut level,
                };
                *count += 1;
                *count <= LINES_OF_A_KIND
            })
            .collect();
        kept.reverse();
        let mut kept = kept.into_iter();
        Self(std::array::from_fn(|_| kept.next()))
    }
}

impl From<Lines> for Vec<Line> {
    fn from(lines: Lines) -> Self {
        lines.iter().collect()
    }
}

fn full_amount() -> f64 {
    100.0
}

/// The perspective correction of a crop.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Perspective {
    /// Vertical, -30 to 30 degrees.
    #[serde(default)]
    pub vertical_deg: f64,
    /// Horizontal, -30 to 30 degrees.
    #[serde(default)]
    pub horizontal_deg: f64,
    /// How much of the two angles is applied, 0 to 120 percent; 100 when left out.
    #[serde(default = "full_amount")]
    pub amount: f64,
    /// Aspect, -50 to 50.
    #[serde(default)]
    pub aspect: f64,
    /// The drawn lines.
    #[serde(default)]
    pub lines: Lines,
}

impl Perspective {
    /// Whether there is nothing to keep: both angles and Aspect at 0 and no line, whatever Amount
    /// says.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.vertical_deg == 0.0
            && self.horizontal_deg == 0.0
            && self.aspect == 0.0
            && self.lines.is_empty()
    }

    /// The correction the renderer makes, for a focal length in canvas diagonals.
    #[must_use]
    pub fn correction(&self, focal_diagonals: f64) -> Correction {
        Correction::new(
            self.vertical_deg,
            self.horizontal_deg,
            self.amount,
            self.aspect,
            focal_diagonals,
        )
    }

    /// Holds every number to its range.
    ///
    /// # Errors
    ///
    /// [`SettingsError::NotFinite`] for a value that is not a number.
    pub(super) fn normalise(&mut self, prefix: &str) -> Result<(), SettingsError> {
        let mut finite = true;
        let mut hold = |v: &mut f64, lo: f64, hi: f64| {
            finite &= v.is_finite();
            *v = v.clamp(lo, hi) + 0.0;
        };
        hold(&mut self.vertical_deg, -MAX_ANGLE_DEG, MAX_ANGLE_DEG);
        hold(&mut self.horizontal_deg, -MAX_ANGLE_DEG, MAX_ANGLE_DEG);
        hold(&mut self.amount, 0.0, MAX_AMOUNT_PCT);
        hold(&mut self.aspect, -MAX_ASPECT, MAX_ASPECT);
        for line in self.lines.0.iter_mut().flatten() {
            for v in line.from.iter_mut().chain(&mut line.to) {
                hold(v, 0.0, 1.0);
            }
        }
        if finite {
            Ok(())
        } else {
            Err(SettingsError::NotFinite(format!(
                "{prefix}.crop.perspective"
            )))
        }
    }
}
