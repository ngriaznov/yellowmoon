//! The matrix from scene XYZ to camera values of a profile, as a function of the light: what a DNG carries
//! as its colour matrices and a RAF does not (`docs/39-fuji-raf.md` section 3, the mosaic path).
//!
//! `training/sensor_map/fujifilm.py` fits it to the profile's curves and writes `xyz_to_camera.json` beside
//! `profile.json`: least squares over the training reflectances under the light, the white held exact.
//! XYZ has `Y = 1` and camera values have green `= 1` for the light's white.

use std::path::Path;

use serde::{Deserialize, Serialize};
use ym_color::consts::Mat3;

use crate::profile::{ProfileError, ProfileId};

/// `profiles/<id>/xyz_to_camera.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraMatrixTable {
    /// The profile the matrices belong to.
    pub profile: ProfileId,
    /// The profile version.
    pub version: semver::Version,
    /// What the matrices are.
    pub note: String,
    /// SHA-256 of the curve file they were fitted to.
    pub curves_sha256: String,
    /// Mired of the first matrix.
    pub start_mired: f64,
    /// Mired between matrices.
    pub step_mired: f64,
    /// Rows red, green, blue; columns X, Y, Z.
    pub matrices: Vec<Mat3>,
}

impl CameraMatrixTable {
    /// Reads and checks a table.
    ///
    /// # Errors
    ///
    /// [`ProfileError::Io`], [`ProfileError::Json`], or [`ProfileError::CameraMatrix`] for an empty table, a
    /// grid that does not rise or a value that is not finite.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, ProfileError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|source| ProfileError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let table: Self = serde_json::from_str(&text).map_err(|source| ProfileError::Json {
            path: path.to_path_buf(),
            source,
        })?;
        let grid = table.start_mired > 0.0 && table.step_mired > 0.0;
        let finite = table
            .matrices
            .iter()
            .flatten()
            .flatten()
            .all(|v| v.is_finite());
        if !grid || table.matrices.is_empty() || !finite {
            return Err(ProfileError::CameraMatrix {
                path: path.to_path_buf(),
            });
        }
        Ok(table)
    }

    /// The matrix for a light of `mired` (`1e6 / CCT`): linear between the entries, clamped at the ends.
    /// `None` when `mired` is not a number.
    #[must_use]
    pub fn at(&self, mired: f64) -> Option<Mat3> {
        if mired.is_nan() {
            return None;
        }
        let last = self.matrices.len().checked_sub(1)?;
        let x = ((mired - self.start_mired) / self.step_mired).clamp(0.0, last as f64);
        let lo = x.floor() as usize;
        let t = x - lo as f64;
        let (a, b) = (&self.matrices[lo], &self.matrices[(lo + 1).min(last)]);
        Some(std::array::from_fn(|r| {
            std::array::from_fn(|c| a[r][c] + t * (b[r][c] - a[r][c]))
        }))
    }
}
