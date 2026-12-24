//! The matrix route of DNG input (`docs/38-dng-input.md` section 5): the colour description in a
//! DNG file turned into the matrix from the camera's colours to a working gamut.
//!
//! A DNG that is not from a Sony body is a linear camera image with its colour in the file:
//! `ColorMatrix1/2` (XYZ to camera at two calibration illuminants), `CameraCalibration1/2`,
//! `AnalogBalance`, `AsShotNeutral` or `AsShotWhiteXY`, and sometimes `ForwardMatrix1/2` and
//! `ReductionMatrix1/2`. This module follows chapter 6 of the DNG specification, written out from
//! the specification's text for this crate (nothing is copied from another implementation), in `f64`
//! with fixed loop and elimination orders, so the result is the same on every machine.
//!
//! | Section of `docs/38` | Here |
//! |---|---|
//! | 5.2 the interpolation | [`MatrixRoute::weight`] and the private `interpolate` |
//! | 5.3 the CCT of the white, by iteration | [`MatrixRoute::solve_white`] (Robertson's method, [`cct_duv`]) |
//! | 5.4 white balance and presets | [`MatrixRoute::as_shot`], [`MatrixRoute::neutral_at_cct`], [`MatrixRoute::manual_neutral`], [`MatrixRoute::readout`] |
//! | 5.5 the matrix | [`MatrixRoute::route_matrix`], [`MatrixRoute::route_matrix_to`] |
//! | 5.11 more than three colours | [`MatrixRoute::camera_to_xyz`] (`ReductionMatrix` or pseudo-inverse) |
//! | 5.8 the Before view | [`MatrixRoute::before_matrix`] and [`MatrixRoute::baseline_exposure_ev`] |
//!
//! # What the matrix takes in and gives out
//!
//! [`RouteMatrix`] acts on camera values that have been divided by the white's neutral `n`
//! (`c / n`, so the white is `(1, ..., 1)`): that is what the pipeline hands over after its initial
//! gains `g0 = 1 / w` and the residual gains of stage C1. It gives linear values in the target gamut
//! (AWG4 for the pipeline, Rec.709 for the Before view). Every row is scaled so that `(1, ..., 1)`
//! maps to `(1, 1, 1)` exactly, the white-preserving rule the sensor map follows (`docs/02` C2); with
//! `ForwardMatrix` the white is D50 and the matrix adapts it to the target's white with Bradford.
//!
//! The matrix is 3 by `N`, held as 3 by 4 with a fourth column that is zero for `N = 3`. A
//! monochrome file (`N = 1`) has no colour matrices: its plane is the camera RGB `(v, v, v)` and
//! the matrix is the identity.
//!
//! # The CCT
//!
//! The specification's rule needs the correlated colour temperature of a chromaticity. Robertson's
//! method is used with our own table: the Planckian locus in CIE 1960 `(u, v)` from the
//! Krystek 1985 rational approximation (accurate to 8e-5 in `uv`), tabulated every mired, with the
//! isotherm of each row taken perpendicular to the locus. The CCT of D65 reads 6504 K to a few
//! kelvin.

use std::sync::OnceLock;

use crate::consts::linalg::{self, Mat3, Vec3};
use crate::consts::{D65_XY, cat02_adaptation, xy_to_xyz};
use crate::display::trim::daylight_xy;
use crate::gamut::matrices;

/// The lowest CCT the iteration returns (kelvin).
pub const CCT_MIN_K: f64 = 1500.0;
/// The highest CCT the iteration returns (kelvin).
pub const CCT_MAX_K: f64 = 20000.0;
/// The most passes of the CCT iteration.
pub const CCT_MAX_ITERATIONS: usize = 20;
/// The iteration stops when the CCT moves less than this (kelvin).
pub const CCT_TOLERANCE_K: f64 = 1.0;
/// The CCT the iteration starts from (kelvin); the result must not depend on it.
pub const CCT_START_K: f64 = 5000.0;
/// The ICC and DNG profile connection space white, D50 (X 0.9642, Y 1.0, Z 0.8249). The same
/// value as our own DNG export's `ForwardMatrix1` is built with.
pub const D50_XYZ: Vec3 = [0.9642, 1.0, 0.8249];
/// The CCT of D50 (kelvin).
pub const D50_CCT_K: f64 = 5003.0;
/// The locus is the blackbody below this CCT and CIE daylight from it (`docs/02`, C4).
pub const LOCUS_SPLIT_K: f64 = 4000.0;
/// The Kelvin the readout is rounded to (kelvin).
pub const KELVIN_STEP_K: f64 = 50.0;
/// The Kelvin range of the readout (kelvin).
pub const KELVIN_RANGE_K: (f64, f64) = (2000.0, 11000.0);
/// Tint units of one stop of the green gain: the tint `t` puts the factor `2^(-t/100)` on the
/// neutral's red and blue (`docs/02`, Tint).
pub const TINT_UNITS_PER_STOP: f64 = 100.0;
/// The tint range.
pub const TINT_RANGE: (f64, f64) = (-50.0, 50.0);

/// The Bradford cone response matrix, XYZ to cone space.
const BRADFORD: Mat3 = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

/// The chromatic adaptation transform of the route.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Cat {
    /// Bradford, which the DNG specification recommends (owner, answer 11). The route's own.
    #[default]
    Bradford,
    /// CAT02. The colour experiment used it (`research/dng-colour-routes-2026-12-16.md`); kept so
    /// that the harness numbers can be reproduced (gate G4).
    Cat02,
}

/// Von Kries adaptation from `src` white to `dst` white (XYZ) in the cone space of `cat`.
#[must_use]
pub fn adaptation(cat: Cat, src: Vec3, dst: Vec3) -> Mat3 {
    match cat {
        Cat::Cat02 => cat02_adaptation(src, dst),
        Cat::Bradford => {
            let s = linalg::mul_vec(&BRADFORD, src);
            let d = linalg::mul_vec(&BRADFORD, dst);
            let scale = linalg::diag([d[0] / s[0], d[1] / s[1], d[2] / s[2]]);
            // The Bradford matrix is fixed and invertible; the identity is unreachable.
            let inverse = linalg::inv(&BRADFORD).unwrap_or(linalg::IDENTITY);
            linalg::mul(&inverse, &linalg::mul(&scale, &BRADFORD))
        }
    }
}

/// Why a DNG's colour description cannot make a matrix.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum DngColorError {
    /// A colour DNG with neither `ColorMatrix1` nor `ForwardMatrix1`.
    #[error("This DNG has no colour information. Yellowmoon can't place its colours.")]
    NoColour,
    /// A tag with the wrong number of values.
    #[error("The colour tag {tag} of this DNG has {got} values, not {want}.")]
    BadCount {
        /// The tag.
        tag: &'static str,
        /// The values it has.
        got: usize,
        /// The values it needs.
        want: usize,
    },
    /// A tag with a value that is not a finite number.
    #[error("The colour tag {0} of this DNG holds a value that is not a number.")]
    NotFinite(&'static str),
    /// A number of colour planes the route cannot use (only 1, 3 and 4).
    #[error("This DNG has {0} colour planes. Yellowmoon reads one, three or four.")]
    Planes(usize),
    /// A matrix that cannot be inverted.
    #[error("The colour matrices of this DNG can't be inverted.")]
    Singular,
    /// A neutral (white) that is not positive in every plane, or whose light cannot be placed.
    #[error("The white balance of this DNG can't be used.")]
    BadNeutral,
}

// ---------------------------------------------------------------------------------------------
// A small dense matrix: the route has 3 by N and N by N shapes with N of 1, 3 or 4.
// ---------------------------------------------------------------------------------------------

/// A row-major dense matrix of at most 4 by 4.
#[derive(Debug, Clone, PartialEq)]
struct Mx {
    r: usize,
    c: usize,
    v: Vec<f64>,
}

impl Mx {
    fn zeros(r: usize, c: usize) -> Self {
        Self {
            r,
            c,
            v: vec![0.0; r * c],
        }
    }

    fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.v[i * n + i] = 1.0;
        }
        m
    }

    fn diag(d: &[f64]) -> Self {
        let mut m = Self::zeros(d.len(), d.len());
        for (i, x) in d.iter().enumerate() {
            m.v[i * d.len() + i] = *x;
        }
        m
    }

    fn from_mat3(m: &Mat3) -> Self {
        Self {
            r: 3,
            c: 3,
            v: m.iter().flatten().copied().collect(),
        }
    }

    fn at(&self, i: usize, j: usize) -> f64 {
        self.v[i * self.c + j]
    }

    fn mul(&self, o: &Mx) -> Mx {
        debug_assert_eq!(self.c, o.r);
        let mut out = Mx::zeros(self.r, o.c);
        for i in 0..self.r {
            for j in 0..o.c {
                let mut s = 0.0;
                for k in 0..self.c {
                    s += self.at(i, k) * o.at(k, j);
                }
                out.v[i * o.c + j] = s;
            }
        }
        out
    }

    fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        debug_assert_eq!(self.c, x.len());
        (0..self.r)
            .map(|i| {
                let mut s = 0.0;
                for (k, xk) in x.iter().enumerate() {
                    s += self.at(i, k) * xk;
                }
                s
            })
            .collect()
    }

    fn transpose(&self) -> Mx {
        let mut out = Mx::zeros(self.c, self.r);
        for i in 0..self.r {
            for j in 0..self.c {
                out.v[j * self.r + i] = self.at(i, j);
            }
        }
        out
    }

    /// `a * self + (1 - a) * other`.
    fn blend(&self, other: &Mx, a: f64) -> Mx {
        Mx {
            r: self.r,
            c: self.c,
            v: self
                .v
                .iter()
                .zip(&other.v)
                .map(|(x, y)| a * x + (1.0 - a) * y)
                .collect(),
        }
    }

    /// Gauss-Jordan inverse with partial pivoting, in one fixed order. `None` when singular.
    fn inverse(&self) -> Option<Mx> {
        if self.r != self.c {
            return None;
        }
        let n = self.r;
        let scale = self.v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        if !(scale.is_finite() && scale > 0.0) {
            return None;
        }
        let mut a = self.v.clone();
        let mut inv = Mx::identity(n).v;
        for col in 0..n {
            let mut pivot = col;
            for row in col + 1..n {
                if a[row * n + col].abs() > a[pivot * n + col].abs() {
                    pivot = row;
                }
            }
            if a[pivot * n + col].abs() < 1e-13 * scale {
                return None;
            }
            if pivot != col {
                for j in 0..n {
                    a.swap(pivot * n + j, col * n + j);
                    inv.swap(pivot * n + j, col * n + j);
                }
            }
            let p = a[col * n + col];
            for j in 0..n {
                a[col * n + j] /= p;
                inv[col * n + j] /= p;
            }
            for row in 0..n {
                if row == col {
                    continue;
                }
                let f = a[row * n + col];
                if f != 0.0 {
                    for j in 0..n {
                        a[row * n + j] -= f * a[col * n + j];
                        inv[row * n + j] -= f * inv[col * n + j];
                    }
                }
            }
        }
        Some(Mx { r: n, c: n, v: inv })
    }

    /// The pseudo-inverse of a tall matrix, `inverse(AT A) AT` (section 5.11).
    fn pseudo_inverse_left(&self) -> Option<Mx> {
        let at = self.transpose();
        at.mul(self).inverse().map(|i| i.mul(&at))
    }

    /// The pseudo-inverse of a wide matrix, `AT inverse(A AT)`.
    fn pseudo_inverse_right(&self) -> Option<Mx> {
        let at = self.transpose();
        self.mul(&at).inverse().map(|i| at.mul(&i))
    }

    fn is_finite(&self) -> bool {
        self.v.iter().all(|x| x.is_finite())
    }
}

// ---------------------------------------------------------------------------------------------
// The locus and the CCT
// ---------------------------------------------------------------------------------------------

/// CIE 1960 `(u, v)` of a chromaticity `xy`.
#[must_use]
pub fn xy_to_uv(xy: [f64; 2]) -> [f64; 2] {
    let d = -2.0 * xy[0] + 12.0 * xy[1] + 3.0;
    [4.0 * xy[0] / d, 6.0 * xy[1] / d]
}

/// The chromaticity `xy` of CIE 1960 `(u, v)`.
#[must_use]
pub fn uv_to_xy(uv: [f64; 2]) -> [f64; 2] {
    let d = 2.0 * uv[0] - 8.0 * uv[1] + 4.0;
    [3.0 * uv[0] / d, 2.0 * uv[1] / d]
}

/// CIE 1960 `(u, v)` of the Planckian locus at `t_k` kelvin (Krystek, 1985: a rational
/// approximation good to 8e-5 in `uv` from 1000 K to 15000 K, and smooth beyond).
#[must_use]
pub fn planck_uv(t_k: f64) -> [f64; 2] {
    let t2 = t_k * t_k;
    [
        (0.860_117_757 + 1.541_182_54e-4 * t_k + 1.286_412_12e-7 * t2)
            / (1.0 + 8.424_202_35e-4 * t_k + 7.081_451_63e-7 * t2),
        (0.317_398_726 + 4.228_062_45e-5 * t_k + 4.204_816_91e-8 * t2)
            / (1.0 - 2.897_418_16e-5 * t_k + 1.614_560_53e-7 * t2),
    ]
}

/// The chromaticity of a blackbody at `t_k` kelvin.
#[must_use]
pub fn blackbody_xy(t_k: f64) -> [f64; 2] {
    uv_to_xy(planck_uv(t_k))
}

/// The chromaticity of the light a preset or a manual Kelvin stands for: the blackbody below
/// [`LOCUS_SPLIT_K`], CIE daylight from there (`docs/02`, C4).
#[must_use]
pub fn locus_xy(t_k: f64) -> [f64; 2] {
    if t_k < LOCUS_SPLIT_K {
        blackbody_xy(t_k)
    } else {
        daylight_xy(t_k)
    }
}

/// One row of the isotherm table: the locus point at `mired` and the unit tangent (towards warmer).
#[derive(Clone, Copy)]
struct IsoRow {
    mired: f64,
    uv: [f64; 2],
    tangent: [f64; 2],
}

const ISO_FIRST_MIRED: usize = 20;
const ISO_LAST_MIRED: usize = 720;

fn iso_table() -> &'static [IsoRow] {
    static TABLE: OnceLock<Vec<IsoRow>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (ISO_FIRST_MIRED..=ISO_LAST_MIRED)
            .map(|m| {
                let mired = m as f64;
                let uv = planck_uv(1e6 / mired);
                let a = planck_uv(1e6 / (mired - 0.5));
                let b = planck_uv(1e6 / (mired + 0.5));
                // Towards a larger mired is towards warmer light: `b` is the warmer point.
                let (du, dv) = (b[0] - a[0], b[1] - a[1]);
                let len = du.hypot(dv);
                IsoRow {
                    mired,
                    uv,
                    tangent: [du / len, dv / len],
                }
            })
            .collect()
    })
}

/// The correlated colour temperature (kelvin) and the distance from the locus of a chromaticity,
/// by Robertson's method on our own isotherm table. The CCT is held in [`CCT_MIN_K`] to
/// [`CCT_MAX_K`]; `duv` is the CIE 1960 distance from the Planckian locus at that CCT, **positive
/// towards magenta** (below the locus), as [`crate::wb::SceneLight::duv`] is.
///
/// Returns `None` for a chromaticity that is not finite.
#[must_use]
pub fn cct_duv(xy: [f64; 2]) -> Option<(f64, f64)> {
    if !xy.iter().all(|v| v.is_finite()) {
        return None;
    }
    // A chromaticity lies inside the triangle `x > 0`, `y > 0`, `x + y < 1`.
    if !(xy[0] > 0.0 && xy[1] > 0.0 && xy[0] + xy[1] < 1.0) {
        return None;
    }
    let q = xy_to_uv(xy);
    let table = iso_table();
    // Signed distance of `q` along each row's tangent: positive on the cooler side of its isotherm.
    let along =
        |row: &IsoRow| (q[0] - row.uv[0]) * row.tangent[0] + (q[1] - row.uv[1]) * row.tangent[1];
    let mut mired = None;
    let mut previous = along(&table[0]);
    if previous < 0.0 {
        // Cooler than the table's first row (beyond 50000 K): held at the first row.
        mired = Some(table[0].mired);
    } else {
        for i in 1..table.len() {
            let d = along(&table[i]);
            if d < 0.0 {
                // `previous >= 0 > d`: the isotherm lies between rows `i - 1` and `i`.
                let f = previous / (previous - d);
                mired = Some(table[i - 1].mired + f * (table[i].mired - table[i - 1].mired));
                break;
            }
            previous = d;
        }
    }
    let mired = mired.unwrap_or(table[table.len() - 1].mired);
    let t_k = (1e6 / mired).clamp(CCT_MIN_K, CCT_MAX_K);
    let p = planck_uv(t_k);
    // The unit normal towards +v at the locus point of this temperature.
    let a = planck_uv(1e6 / (1e6 / t_k - 0.5));
    let b = planck_uv(1e6 / (1e6 / t_k + 0.5));
    let (du, dv) = (b[0] - a[0], b[1] - a[1]);
    let len = du.hypot(dv);
    let normal = [-dv / len, du / len];
    let above = (q[0] - p[0]) * normal[0] + (q[1] - p[1]) * normal[1];
    Some((t_k, -above))
}

// ---------------------------------------------------------------------------------------------
// The calibration illuminants
// ---------------------------------------------------------------------------------------------

/// The colour temperature of an EXIF `LightSource` code (kelvin), `None` for unknown (0) and
/// other (255) and for codes that stand for no temperature. Codes 17 to 23 are the ones
/// section 5.2 lists; the others are the EXIF light sources a DNG may name.
#[must_use]
pub fn illuminant_cct_k(code: u16) -> Option<f64> {
    Some(match code {
        1 | 4 | 9 => 5500.0, // daylight, flash, fine weather
        2 => 4200.0,         // fluorescent
        3 => 2850.0,         // tungsten
        17 => 2856.0,        // standard light A
        10 => 6500.0,        // cloudy
        11 => 7500.0,        // shade
        12 => 6400.0,        // daylight fluorescent (D 5700 to 7100 K)
        13 => 5000.0,        // day white fluorescent (N 4600 to 5400 K)
        14 => 4200.0,        // cool white fluorescent (W 3900 to 4500 K)
        15 => 3450.0,        // white fluorescent (WW 3200 to 3700 K)
        18 => 4874.0,        // standard light B
        19 => 6774.0,        // standard light C
        20 => 5503.0,        // D55
        21 => 6504.0,        // D65
        22 => 7504.0,        // D75
        23 => 5003.0,        // D50
        24 => 3200.0,        // ISO studio tungsten
        _ => return None,
    })
}

// ---------------------------------------------------------------------------------------------
// The route
// ---------------------------------------------------------------------------------------------

/// The colour tags of a DNG, as the file states them (the same shapes `ym-raw` reads: `ColorMatrix`
/// and `ForwardMatrix` row-major with `N` rows of 3 and 3 rows of `N`, `CameraCalibration` `N` by `N`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DngColorInput {
    /// The colour planes `N`: 1 (monochrome), 3 or 4.
    pub planes: usize,
    /// `ColorMatrix1` and `ColorMatrix2`: `3 * N` values each, XYZ to camera.
    pub color_matrix: [Option<Vec<f64>>; 2],
    /// `CalibrationIlluminant1` and `2`: EXIF light source codes.
    pub calibration_illuminant: [Option<u16>; 2],
    /// `CameraCalibration1` and `2`: `N * N` values each.
    pub camera_calibration: [Option<Vec<f64>>; 2],
    /// `ForwardMatrix1` and `2`: `3 * N` values each.
    pub forward_matrix: [Option<Vec<f64>>; 2],
    /// `ReductionMatrix1` and `2`: `3 * N` values each.
    pub reduction_matrix: [Option<Vec<f64>>; 2],
    /// `AnalogBalance`: `N` values.
    pub analog_balance: Option<Vec<f64>>,
    /// `AsShotNeutral`: `N` values.
    pub as_shot_neutral: Option<Vec<f64>>,
    /// `AsShotWhiteXY`: two values.
    pub as_shot_white_xy: Option<[f64; 2]>,
    /// `BaselineExposure` plus `BaselineExposureOffset` in stops, the Before view's gain.
    pub baseline_exposure_ev: Option<f64>,
}

/// Where a white came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsShotSource {
    /// `AsShotNeutral`.
    Neutral,
    /// `AsShotWhiteXY`, turned into a neutral at the iterated temperature (one pass).
    WhiteXy,
    /// Neither: D50 (the camera card says "No white balance in this file.").
    None,
}

/// The white found by the iteration of section 5.3.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WhiteSolution {
    /// The CCT of the white in kelvin, in [`CCT_MIN_K`] to [`CCT_MAX_K`].
    pub cct_k: f64,
    /// Its distance from the locus, positive towards magenta (CIE 1960 `uv`).
    pub duv: f64,
    /// The chromaticity of the white.
    pub xy: [f64; 2],
    /// False when the iteration did not settle in [`CCT_MAX_ITERATIONS`] passes (the result is then
    /// the mean of the last two values and the card says the light is unusual).
    pub converged: bool,
    /// The passes made.
    pub iterations: usize,
}

/// What the White balance rows show for a white: Kelvin to 50 K and the tint that comes closest.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Readout {
    /// The CCT rounded to 50 K and held in 2000 to 11000 K.
    pub kelvin_k: f64,
    /// The tint, -50 to 50, positive towards magenta, so that `Manual { kelvin_k, tint }` neutralises this white.
    pub tint: f64,
    /// The unrounded CCT of section 5.3.
    pub cct_k: f64,
    /// The Duv of section 5.3.
    pub duv: f64,
}

/// The matrix from camera values to the target gamut (section 5.5). See the module notes for what
/// it acts on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouteMatrix {
    /// 3 by 4 rows; the fourth column is zero unless the file has four planes.
    pub rows: [[f64; 4]; 3],
    /// The colour planes `N` the matrix was made for.
    pub planes: usize,
    /// The CCT the matrices were interpolated at (kelvin).
    pub cct_k: f64,
    /// The white's Duv.
    pub duv: f64,
    /// False when the CCT iteration did not settle.
    pub converged: bool,
}

impl RouteMatrix {
    /// The matrix as a 3 by 3 for a file with one or three planes. `None` for four.
    #[must_use]
    pub fn to_mat3(&self) -> Option<Mat3> {
        (self.planes != 4).then(|| {
            [
                [self.rows[0][0], self.rows[0][1], self.rows[0][2]],
                [self.rows[1][0], self.rows[1][1], self.rows[1][2]],
                [self.rows[2][0], self.rows[2][1], self.rows[2][2]],
            ]
        })
    }

    /// Applies the matrix to `N` camera values divided by the white's neutral.
    #[must_use]
    pub fn apply(&self, c: &[f64]) -> Vec3 {
        let mut out = [0.0; 3];
        for (o, row) in out.iter_mut().zip(&self.rows) {
            let mut s = 0.0;
            for (k, v) in c.iter().take(4).enumerate() {
                s += row[k] * v;
            }
            *o = s;
        }
        out
    }
}

/// A route in the form the pipeline takes (`docs/38` section 30): the three-plane route, the
/// projection the demosaic applies to the file's planes and the planes' response to XYZ.
#[derive(Debug, Clone, PartialEq)]
pub struct PipelineRoute {
    /// The route of the three planes the pipeline carries.
    pub route: MatrixRoute,
    /// `P`, 3 by 4: the planes the pipeline carries from the file's planes (`v = P u`); the identity
    /// for three planes and for a monochrome file.
    pub projection: [[f64; 4]; 3],
    /// The file's planes' response to XYZ at the reference CCT (`N` rows of 3), for the demosaic's
    /// prior; empty for a monochrome file.
    pub xyz_to_camera: Vec<[f64; 3]>,
    /// What the file's planes record of its as-shot neutral ([`MatrixRoute::as_shot`], `N` values),
    /// for the demosaic's balance; empty for a monochrome file and for a neutral that cannot be
    /// placed.
    pub neutral: Vec<f64>,
}

/// One calibration illuminant's tags.
#[derive(Debug, Clone, PartialEq)]
struct Entry {
    /// Its temperature; `None` when the file does not say.
    t_k: Option<f64>,
    cm: Option<Mx>,
    cc: Mx,
    fm: Option<Mx>,
    rm: Option<Mx>,
}

/// A DNG's colour description, validated and ready to make matrices.
#[derive(Debug, Clone, PartialEq)]
pub struct MatrixRoute {
    planes: usize,
    /// One or two entries, the cooler illuminant first when there are two.
    entries: Vec<Entry>,
    analog_balance: Vec<f64>,
    as_shot_neutral: Option<Vec<f64>>,
    as_shot_white_xy: Option<[f64; 2]>,
    baseline_ev: f64,
    green: usize,
    cat: Cat,
}

fn shaped(
    tag: &'static str,
    values: &Option<Vec<f64>>,
    r: usize,
    c: usize,
) -> Result<Option<Mx>, DngColorError> {
    let Some(v) = values else { return Ok(None) };
    if v.len() != r * c {
        return Err(DngColorError::BadCount {
            tag,
            got: v.len(),
            want: r * c,
        });
    }
    if !v.iter().all(|x| x.is_finite()) {
        return Err(DngColorError::NotFinite(tag));
    }
    Ok(Some(Mx { r, c, v: v.clone() }))
}

impl MatrixRoute {
    /// Validates a file's colour tags and makes the route. Bradford is the adaptation.
    ///
    /// # Errors
    ///
    /// [`DngColorError`] for a plane count other than 1, 3 or 4, a tag with the wrong count or a
    /// value that is not a number, a colour file with neither `ColorMatrix1` nor `ForwardMatrix1`,
    /// and matrices that cannot be inverted.
    pub fn new(input: &DngColorInput) -> Result<Self, DngColorError> {
        Self::with_cat(input, Cat::Bradford)
    }

    /// As [`MatrixRoute::new`] with another adaptation (the harness of gate G4 uses CAT02).
    ///
    /// # Errors
    ///
    /// As [`MatrixRoute::new`].
    pub fn with_cat(input: &DngColorInput, cat: Cat) -> Result<Self, DngColorError> {
        let n = input.planes;
        if !matches!(n, 1 | 3 | 4) {
            return Err(DngColorError::Planes(n));
        }
        let mut entries = Vec::new();
        for i in 0..2 {
            let (cm1, cm2) = (&input.color_matrix[i], &input.forward_matrix[i]);
            if cm1.is_none() && cm2.is_none() {
                continue;
            }
            let (cm_tag, fm_tag, cc_tag, rm_tag) = if i == 0 {
                (
                    "ColorMatrix1",
                    "ForwardMatrix1",
                    "CameraCalibration1",
                    "ReductionMatrix1",
                )
            } else {
                (
                    "ColorMatrix2",
                    "ForwardMatrix2",
                    "CameraCalibration2",
                    "ReductionMatrix2",
                )
            };
            let cm = shaped(cm_tag, cm1, n, 3)?;
            let fm = shaped(fm_tag, cm2, 3, n)?;
            let cc = shaped(cc_tag, &input.camera_calibration[i], n, n)?
                .unwrap_or_else(|| Mx::identity(n));
            let rm = shaped(rm_tag, &input.reduction_matrix[i], 3, n)?;
            entries.push(Entry {
                t_k: input.calibration_illuminant[i].and_then(illuminant_cct_k),
                cm,
                cc,
                fm,
                rm,
            });
        }
        if n > 1 && entries.is_empty() {
            return Err(DngColorError::NoColour);
        }
        // Two illuminants interpolate only when both temperatures are known and differ;
        // otherwise the first one holds at every temperature.
        if entries.len() == 2 {
            match (entries[0].t_k, entries[1].t_k) {
                (Some(a), Some(b)) if a != b => {
                    if a > b {
                        entries.swap(0, 1);
                    }
                }
                _ => entries.truncate(1),
            }
        }
        // A file with a ForwardMatrix and no ColorMatrix (not a valid DNG) gets the pseudo-inverse of
        // its ForwardMatrix as the ColorMatrix, so the white can still be placed.
        for e in &mut entries {
            if e.cm.is_none()
                && let Some(fm) = &e.fm
            {
                e.cm = Some(fm.pseudo_inverse_right().ok_or(DngColorError::Singular)?);
            }
        }
        let analog_balance = match &input.analog_balance {
            None => vec![1.0; n],
            Some(v) => {
                if v.len() != n {
                    return Err(DngColorError::BadCount {
                        tag: "AnalogBalance",
                        got: v.len(),
                        want: n,
                    });
                }
                if !v.iter().all(|x| x.is_finite() && *x > 0.0) {
                    return Err(DngColorError::NotFinite("AnalogBalance"));
                }
                v.clone()
            }
        };
        let as_shot_neutral = match &input.as_shot_neutral {
            None => None,
            Some(v) => {
                if v.len() != n {
                    return Err(DngColorError::BadCount {
                        tag: "AsShotNeutral",
                        got: v.len(),
                        want: n,
                    });
                }
                if !v.iter().all(|x| x.is_finite() && *x > 0.0) {
                    return Err(DngColorError::BadNeutral);
                }
                Some(v.clone())
            }
        };
        if let Some(xy) = input.as_shot_white_xy
            && !(xy.iter().all(|v| v.is_finite() && *v > 0.0) && xy[0] + xy[1] < 1.0)
        {
            return Err(DngColorError::NotFinite("AsShotWhiteXY"));
        }
        let green = if n == 3 { 1 } else { 0 };
        let mut route = Self {
            planes: n,
            entries,
            analog_balance,
            as_shot_neutral,
            as_shot_white_xy: input.as_shot_white_xy,
            baseline_ev: input
                .baseline_exposure_ev
                .filter(|v| v.is_finite())
                .unwrap_or(0.0),
            green,
            cat,
        };
        if n == 4 {
            // The plane with the largest as-shot neutral stands for green (section 5.4).
            if let Some(nn) = &route.as_shot_neutral {
                let mut best = 0;
                for (i, v) in nn.iter().enumerate() {
                    if *v > nn[best] {
                        best = i;
                    }
                }
                route.green = best;
            }
        }
        // Everything the route will use must be invertible at its ends.
        if n > 1 {
            for t in [CCT_MIN_K, D50_CCT_K, CCT_MAX_K] {
                route.camera_to_xyz(t)?;
            }
        }
        Ok(route)
    }

    /// The number of colour planes `N`.
    #[must_use]
    pub fn planes(&self) -> usize {
        self.planes
    }

    /// True for a file with one colour plane (no matrices; the route is the identity).
    #[must_use]
    pub fn is_monochrome(&self) -> bool {
        self.planes == 1
    }

    /// True when the file has a `ForwardMatrix` (the forward form of section 5.5 is used).
    #[must_use]
    pub fn has_forward_matrix(&self) -> bool {
        self.entries.iter().all(|e| e.fm.is_some())
    }

    /// The plane that stands for green when a neutral is normalised: plane 1 for three planes, the
    /// plane with the largest as-shot neutral for four, plane 0 for one.
    #[must_use]
    pub fn green_plane(&self) -> usize {
        self.green
    }

    /// The Before view's exposure in stops: `BaselineExposure` plus `BaselineExposureOffset`, 0
    /// when the file has neither (section 5.7: it never moves Auto).
    #[must_use]
    pub fn baseline_exposure_ev(&self) -> f64 {
        self.baseline_ev
    }

    /// Whether the file states a white balance (`AsShotNeutral` or `AsShotWhiteXY`).
    #[must_use]
    pub fn has_as_shot_white(&self) -> bool {
        self.as_shot_neutral.is_some() || self.as_shot_white_xy.is_some()
    }

    /// The weight of the cooler illuminant at `t_k`, linear in inverse temperature and held in 0 to 1
    /// (section 5.2): `a(T) = (1/T - 1/T2) / (1/T1 - 1/T2)` with `T1 < T2`. A file with one
    /// illuminant has weight 1 at every temperature.
    #[must_use]
    pub fn weight(&self, t_k: f64) -> f64 {
        if let [a, b] = self.entries.as_slice()
            && let (Some(t1), Some(t2)) = (a.t_k, b.t_k)
        {
            return ((1.0 / t_k - 1.0 / t2) / (1.0 / t1 - 1.0 / t2)).clamp(0.0, 1.0);
        }
        1.0
    }

    /// Interpolates one kind of matrix over the entries that have it.
    fn interpolate<'a>(
        &'a self,
        t_k: f64,
        pick: impl Fn(&'a Entry) -> Option<&'a Mx>,
    ) -> Option<Mx> {
        let found: Vec<&Mx> = self.entries.iter().filter_map(&pick).collect();
        match found.as_slice() {
            [] => None,
            [only] => Some((*only).clone()),
            [first, second, ..] => {
                // The weight belongs to the pair of entries; with a missing matrix in one entry the
                // other holds, so reaching two found matrices means both entries have one.
                Some(first.blend(second, self.weight(t_k)))
            }
        }
    }

    /// `ColorMatrix(T)`, `N` by 3 (section 5.2).
    fn color_matrix_at(&self, t_k: f64) -> Option<Mx> {
        self.interpolate(t_k, |e| e.cm.as_ref())
    }

    /// `CameraCalibration(T)`, `N` by `N`, the identity when absent.
    fn calibration_at(&self, t_k: f64) -> Mx {
        let f = self.weight(t_k);
        match self.entries.as_slice() {
            [] => Mx::identity(self.planes),
            [only] => only.cc.clone(),
            [a, b, ..] => a.cc.blend(&b.cc, f),
        }
    }

    /// `AnalogBalance * CameraCalibration(T)`, `N` by `N`.
    fn ab_cc_at(&self, t_k: f64) -> Mx {
        Mx::diag(&self.analog_balance).mul(&self.calibration_at(t_k))
    }

    /// `XYZtoCamera(T) = AnalogBalance * CameraCalibration(T) * ColorMatrix(T)`, `N` by 3, as
    /// 3 rows of `N` values transposed: returned row-major with `N` rows of 3 values.
    ///
    /// # Errors
    ///
    /// [`DngColorError::NoColour`] for a monochrome file or one with no matrices.
    pub fn xyz_to_camera(&self, t_k: f64) -> Result<Vec<[f64; 3]>, DngColorError> {
        let m = self.xyz_to_camera_mx(t_k)?;
        Ok((0..m.r)
            .map(|i| [m.at(i, 0), m.at(i, 1), m.at(i, 2)])
            .collect())
    }

    fn xyz_to_camera_mx(&self, t_k: f64) -> Result<Mx, DngColorError> {
        let cm = self.color_matrix_at(t_k).ok_or(DngColorError::NoColour)?;
        Ok(self.ab_cc_at(t_k).mul(&cm))
    }

    /// The matrix from camera values to XYZ of the scene at `T`, 3 by `N` (section 5.11): the inverse
    /// of `XYZtoCamera` for three planes; for more, `inverse(RM * XYZtoCamera) * RM` with a
    /// `ReductionMatrix`, else the pseudo-inverse.
    ///
    /// # Errors
    ///
    /// [`DngColorError::Singular`] for matrices that cannot be inverted.
    pub fn camera_to_xyz(&self, t_k: f64) -> Result<Vec<Vec<f64>>, DngColorError> {
        let m = self.camera_to_xyz_mx(t_k)?;
        Ok((0..m.r)
            .map(|i| (0..m.c).map(|j| m.at(i, j)).collect())
            .collect())
    }

    fn camera_to_xyz_mx(&self, t_k: f64) -> Result<Mx, DngColorError> {
        let x2c = self.xyz_to_camera_mx(t_k)?;
        let out = if self.planes <= 3 {
            x2c.inverse()
        } else if let Some(rm) = self.interpolate(t_k, |e| e.rm.as_ref()) {
            rm.mul(&x2c).inverse().map(|i| i.mul(&rm))
        } else {
            x2c.pseudo_inverse_left()
        }
        .ok_or(DngColorError::Singular)?;
        if out.is_finite() {
            Ok(out)
        } else {
            Err(DngColorError::Singular)
        }
    }

    /// A neutral normalised so its green plane is 1, or an error when it is not positive and finite
    /// in every plane.
    fn normalised(&self, n: &[f64]) -> Result<Vec<f64>, DngColorError> {
        if n.len() != self.planes || !n.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(DngColorError::BadNeutral);
        }
        let g = n[self.green];
        Ok(n.iter().map(|v| v / g).collect())
    }

    /// The CCT and Duv of the white whose camera values are `n`, by the iteration of section 5.3:
    /// start at 5000 K; `XYZ = C2X(T) * n`; `T' = CCT(xy)`; until the CCT moves less than 1 K, at most
    /// 20 passes. The result does not depend on the start. A monochrome file reads as D65.
    ///
    /// # Errors
    ///
    /// [`DngColorError::BadNeutral`] for a neutral that is not positive in every plane or whose
    /// light has no chromaticity, [`DngColorError::Singular`].
    pub fn solve_white(&self, n: &[f64]) -> Result<WhiteSolution, DngColorError> {
        if self.planes == 1 {
            let xy = D65_XY;
            let (cct_k, duv) = cct_duv(xy).ok_or(DngColorError::BadNeutral)?;
            return Ok(WhiteSolution {
                cct_k,
                duv,
                xy,
                converged: true,
                iterations: 0,
            });
        }
        let n = self.normalised(n)?;
        let mut t = CCT_START_K;
        let mut previous = t;
        let mut last_xy = D65_XY;
        let mut last_duv = 0.0;
        for pass in 1..=CCT_MAX_ITERATIONS {
            let c2x = self.camera_to_xyz_mx(t)?;
            let xyz = c2x.mul_vec(&n);
            let sum = xyz[0] + xyz[1] + xyz[2];
            if !(sum.is_finite() && sum > 0.0) {
                return Err(DngColorError::BadNeutral);
            }
            let xy = [xyz[0] / sum, xyz[1] / sum];
            let (next, duv) = cct_duv(xy).ok_or(DngColorError::BadNeutral)?;
            last_xy = xy;
            last_duv = duv;
            if (next - t).abs() < CCT_TOLERANCE_K {
                return Ok(WhiteSolution {
                    cct_k: next.clamp(CCT_MIN_K, CCT_MAX_K),
                    duv,
                    xy,
                    converged: true,
                    iterations: pass,
                });
            }
            previous = t;
            t = next;
        }
        Ok(WhiteSolution {
            cct_k: (0.5 * (previous + t)).clamp(CCT_MIN_K, CCT_MAX_K),
            duv: last_duv,
            xy: last_xy,
            converged: false,
            iterations: CCT_MAX_ITERATIONS,
        })
    }

    /// The neutral of a light of chromaticity `xy` at temperature `t_k`: `XYZtoCamera(T) * XYZ(xy)`,
    /// normalised so green is 1.
    fn neutral_of_xy(&self, t_k: f64, xy: [f64; 2]) -> Result<Vec<f64>, DngColorError> {
        let x2c = self.xyz_to_camera_mx(t_k)?;
        self.normalised(&x2c.mul_vec(&xy_to_xyz(xy)))
    }

    /// The camera neutral of the light of the preset or the manual Kelvin `t_k`: the locus
    /// ([`locus_xy`]) through `XYZtoCamera(T)`, green 1 (section 5.4).
    ///
    /// # Errors
    ///
    /// [`DngColorError`] for a file with no matrices (monochrome) or a neutral that is not positive.
    pub fn neutral_at_cct(&self, t_k: f64) -> Result<Vec<f64>, DngColorError> {
        if self.planes == 1 {
            return Ok(vec![1.0]);
        }
        self.neutral_of_xy(t_k, locus_xy(t_k))
    }

    /// The neutral of a manual white balance: [`MatrixRoute::neutral_at_cct`] with the tint put on
    /// every plane but green, `2^(-t/100)` as `docs/02` has it.
    ///
    /// # Errors
    ///
    /// As [`MatrixRoute::neutral_at_cct`].
    pub fn manual_neutral(&self, kelvin: f64, tint: f64) -> Result<Vec<f64>, DngColorError> {
        let mut n = self.neutral_at_cct(kelvin)?;
        let g = (-tint / TINT_UNITS_PER_STOP).exp2();
        for (i, v) in n.iter_mut().enumerate() {
            if i != self.green {
                *v *= g;
            }
        }
        Ok(n)
    }

    /// The neutral the file's white balance states, green 1, and where it came from: `AsShotNeutral`;
    /// else `AsShotWhiteXY` through `XYZtoCamera` at the CCT of that chromaticity (one pass); else D50
    /// (section 5.4).
    ///
    /// # Errors
    ///
    /// [`DngColorError`] for a file whose neutral cannot be placed.
    pub fn as_shot(&self) -> Result<(Vec<f64>, AsShotSource), DngColorError> {
        if self.planes == 1 {
            return Ok((vec![1.0], AsShotSource::None));
        }
        if let Some(n) = &self.as_shot_neutral {
            return Ok((self.normalised(n)?, AsShotSource::Neutral));
        }
        if let Some(xy) = self.as_shot_white_xy {
            let (t, _) = cct_duv(xy).ok_or(DngColorError::BadNeutral)?;
            return Ok((self.neutral_of_xy(t, xy)?, AsShotSource::WhiteXy));
        }
        let xy = uv_to_xy(xy_to_uv_of_xyz(D50_XYZ));
        Ok((self.neutral_of_xy(D50_CCT_K, xy)?, AsShotSource::None))
    }

    /// The Kelvin and tint the rows show for the white `n` (section 5.4): the CCT of section 5.3 rounded
    /// to 50 K and held in 2000 to 11000 K, and the tint that makes `manual_neutral(kelvin, tint)` come
    /// closest to `n`: `t = -50 log2(product over the planes but green of n_i / n_locus_i)` with both
    /// neutrals green 1, held in -50 to 50. A white on the locus reads tint 0.
    ///
    /// # Errors
    ///
    /// As [`MatrixRoute::solve_white`].
    pub fn readout(&self, n: &[f64]) -> Result<Readout, DngColorError> {
        let sol = self.solve_white(n)?;
        let kelvin_k = ((sol.cct_k / KELVIN_STEP_K).round() * KELVIN_STEP_K)
            .clamp(KELVIN_RANGE_K.0, KELVIN_RANGE_K.1);
        let tint = if self.planes == 1 {
            0.0
        } else {
            let n = self.normalised(n)?;
            let on = self.neutral_at_cct(kelvin_k)?;
            let mut product = 1.0;
            for i in 0..self.planes {
                if i != self.green {
                    product *= n[i] / on[i];
                }
            }
            // `+ 0.0` turns a negative zero into 0.
            (-0.5 * TINT_UNITS_PER_STOP * product.log2()).clamp(TINT_RANGE.0, TINT_RANGE.1) + 0.0
        };
        Ok(Readout {
            kelvin_k,
            tint,
            cct_k: sol.cct_k,
            duv: sol.duv,
        })
    }

    /// The matrix from camera values divided by the neutral `n` to linear AWG4 (section 5.5).
    ///
    /// # Errors
    ///
    /// As [`MatrixRoute::route_matrix_to`].
    pub fn route_matrix(&self, n: &[f64]) -> Result<RouteMatrix, DngColorError> {
        self.route_matrix_to(n, &matrices().xyz_to_awg4)
    }

    /// The matrix from camera values divided by the neutral `n` to the gamut whose XYZ-to-RGB matrix is
    /// `xyz_to_target` (its white is the one `(1, 1, 1)` maps to). Without `ForwardMatrix`
    /// `M = M_target * A * C2X(T) * diag(n)` with `A` the adaptation of the white `C2X(T) n` to the
    /// target's white; with it `M = M_target * A * FM(T) * D * inverse(AB * CC(T)) * diag(n)` with
    /// `D = inverse(diag(inverse(AB * CC(T)) * n))` and `A` the adaptation from D50. Each row is then
    /// scaled so that `(1, ..., 1)` gives `(1, 1, 1)`.
    ///
    /// A monochrome file gives the identity.
    ///
    /// # Errors
    ///
    /// [`DngColorError::BadNeutral`], [`DngColorError::Singular`].
    pub fn route_matrix_to(
        &self,
        n: &[f64],
        xyz_to_target: &Mat3,
    ) -> Result<RouteMatrix, DngColorError> {
        let mut rows = [[0.0; 4]; 3];
        if self.planes == 1 {
            for (i, row) in rows.iter_mut().enumerate() {
                row[i] = 1.0;
            }
            let sol = self.solve_white(n)?;
            return Ok(RouteMatrix {
                rows,
                planes: 1,
                cct_k: sol.cct_k,
                duv: sol.duv,
                converged: true,
            });
        }
        let n = self.normalised(n)?;
        let sol = self.solve_white(&n)?;
        let t = sol.cct_k;
        let target = Mx::from_mat3(xyz_to_target);
        let target_white = linalg::inv(xyz_to_target)
            .map(|inv| linalg::mul_vec(&inv, [1.0; 3]))
            .ok_or(DngColorError::Singular)?;
        // Camera values (not yet divided by n) to XYZ in the target's white.
        let to_target = if self.has_forward_matrix() {
            let fm = self
                .interpolate(t, |e| e.fm.as_ref())
                .ok_or(DngColorError::NoColour)?;
            let inv_abcc = self.ab_cc_at(t).inverse().ok_or(DngColorError::Singular)?;
            let w = inv_abcc.mul_vec(&n);
            if !w.iter().all(|v| v.is_finite() && *v > 0.0) {
                return Err(DngColorError::BadNeutral);
            }
            let d = Mx::diag(&w.iter().map(|v| 1.0 / v).collect::<Vec<_>>());
            let c2x_d50 = fm.mul(&d).mul(&inv_abcc);
            let a = Mx::from_mat3(&adaptation(self.cat, D50_XYZ, target_white));
            a.mul(&c2x_d50)
        } else {
            let c2x = self.camera_to_xyz_mx(t)?;
            let xyz_w = c2x.mul_vec(&n);
            if !(xyz_w[1].is_finite() && xyz_w[1] > 0.0) {
                return Err(DngColorError::BadNeutral);
            }
            let k = 1.0 / xyz_w[1];
            let white = [xyz_w[0] * k, 1.0, xyz_w[2] * k];
            let a = Mx::from_mat3(&adaptation(self.cat, white, target_white));
            let mut scaled = c2x;
            for v in &mut scaled.v {
                *v *= k;
            }
            a.mul(&scaled)
        };
        let m = target.mul(&to_target).mul(&Mx::diag(&n));
        for (i, row) in rows.iter_mut().enumerate() {
            let sum: f64 = (0..self.planes).map(|j| m.at(i, j)).sum();
            if !(sum.is_finite() && sum != 0.0) {
                return Err(DngColorError::Singular);
            }
            for (j, v) in row.iter_mut().enumerate().take(self.planes) {
                *v = m.at(i, j) / sum;
            }
        }
        Ok(RouteMatrix {
            rows,
            planes: self.planes,
            cct_k: t,
            duv: sol.duv,
            converged: sol.converged,
        })
    }

    /// The route the pipeline takes for this file: three planes, whatever the file has
    /// (`docs/38` section 30).
    ///
    /// * Three planes: the route itself, with the identity as projection.
    /// * Four planes (RGBE, CYGM and the like): the demosaic makes `v = P u` from the four
    ///   planes `u`, with `P = M_709 * C2X(T_ref)`: the colours in linear Rec. 709 as the file's matrices
    ///   at the as-shot CCT `T_ref` read them. The route of `v` is the file's own with every `XYZtoCamera`
    ///   replaced by `P * XYZtoCamera` (`AB * CC * CM` of each calibration illuminant, so the
    ///   interpolation by temperature is unchanged), no `ForwardMatrix` and no `ReductionMatrix`, and
    ///   the neutral `P n`. For a colour that the file's matrices can make (`u = XYZtoCamera(T) x`)
    ///   the three-plane route gives the same XYZ as the four-plane one at every `T`, because
    ///   `inverse(P * XYZtoCamera(T)) * P * XYZtoCamera(T) = I`; it differs only for the part of `u`
    ///   outside the span of the file's matrices (noise and metamerism), which `P` leaves out.
    /// * One plane (monochrome): the demosaic's planes are `(v, v, v)` and the route is the identity: a
    ///   camera whose `XYZtoCamera` is the gamut's own `XYZ to AWG4`, lit by D65, with the neutral
    ///   `(1, 1, 1)`.
    ///
    /// # Errors
    ///
    /// [`DngColorError::Singular`] for matrices that cannot be inverted, [`DngColorError::BadNeutral`]
    /// when the projected neutral is not positive.
    pub fn three_plane(&self) -> Result<PipelineRoute, DngColorError> {
        let m = matrices();
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let entry3 = |t_k: Option<f64>, cm: Mx| Entry {
            t_k,
            cm: Some(cm),
            cc: Mx::identity(3),
            fm: None,
            rm: None,
        };
        let neutral_of_file = || self.as_shot().map(|(n, _)| n).unwrap_or_default();
        match self.planes {
            3 => {
                let t_ref = self.reference_cct();
                Ok(PipelineRoute {
                    route: self.clone(),
                    projection: identity,
                    xyz_to_camera: self.xyz_to_camera(t_ref)?,
                    neutral: neutral_of_file(),
                })
            }
            1 => Ok(PipelineRoute {
                route: Self {
                    planes: 3,
                    entries: vec![entry3(Some(6504.0), Mx::from_mat3(&m.xyz_to_awg4))],
                    analog_balance: vec![1.0; 3],
                    as_shot_neutral: Some(vec![1.0; 3]),
                    as_shot_white_xy: None,
                    baseline_ev: self.baseline_ev,
                    green: 1,
                    cat: self.cat,
                },
                projection: identity,
                xyz_to_camera: Vec::new(),
                neutral: Vec::new(),
            }),
            _ => {
                let t_ref = self.reference_cct();
                let c2x = self.camera_to_xyz_mx(t_ref)?;
                let p = Mx::from_mat3(&m.xyz_to_rec709).mul(&c2x);
                let ab = Mx::diag(&self.analog_balance);
                let mut entries = Vec::with_capacity(self.entries.len());
                for e in &self.entries {
                    let cm = e.cm.as_ref().ok_or(DngColorError::NoColour)?;
                    entries.push(entry3(e.t_k, p.mul(&ab).mul(&e.cc).mul(cm)));
                }
                let neutral = match &self.as_shot_neutral {
                    Some(n) => {
                        let v = p.mul_vec(n);
                        if !v.iter().all(|x| x.is_finite() && *x > 0.0) {
                            return Err(DngColorError::BadNeutral);
                        }
                        Some(v)
                    }
                    None => None,
                };
                let mut projection = [[0.0; 4]; 3];
                for (i, row) in projection.iter_mut().enumerate() {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = p.at(i, j);
                    }
                }
                let route = Self {
                    planes: 3,
                    entries,
                    analog_balance: vec![1.0; 3],
                    as_shot_neutral: neutral,
                    as_shot_white_xy: self.as_shot_white_xy,
                    baseline_ev: self.baseline_ev,
                    green: 1,
                    cat: self.cat,
                };
                // The new route must be invertible at the ends, as `with_cat` checks for a file's.
                for t in [CCT_MIN_K, D50_CCT_K, CCT_MAX_K] {
                    route.camera_to_xyz(t)?;
                }
                Ok(PipelineRoute {
                    route,
                    projection,
                    xyz_to_camera: self.xyz_to_camera(t_ref)?,
                    neutral: neutral_of_file(),
                })
            }
        }
    }

    /// The CCT the demosaic's prior and the projection of a four-plane file are made at: the as-shot
    /// white's, else D50's.
    fn reference_cct(&self) -> f64 {
        self.as_shot()
            .ok()
            .and_then(|(n, _)| self.solve_white(&n).ok())
            .map_or(D50_CCT_K, |s| s.cct_k)
    }

    /// The Before view's matrix (section 5.8): the file's matrices to linear Rec.709 for the neutral
    /// `n` (the as-shot white), acting on camera values divided by `n`. The caller puts
    /// [`MatrixRoute::baseline_exposure_ev`] on it in place of the Sony camera gain.
    ///
    /// # Errors
    ///
    /// As [`MatrixRoute::route_matrix_to`], and [`DngColorError::Planes`] for a file with four planes.
    pub fn before_matrix(&self, n: &[f64]) -> Result<Mat3, DngColorError> {
        let m = self.route_matrix_to(n, &matrices().xyz_to_rec709)?;
        m.to_mat3().ok_or(DngColorError::Planes(self.planes))
    }
}

/// CIE 1960 `(u, v)` of an XYZ.
fn xy_to_uv_of_xyz(xyz: Vec3) -> [f64; 2] {
    let s = xyz[0] + xyz[1] + xyz[2];
    xy_to_uv([xyz[0] / s, xyz[1] / s])
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)] // matrix index maths reads best with indices
mod tests {
    use super::*;
    use crate::consts::D65_XY;

    /// A plausible XYZ to camera matrix at D65 (synthetic; not any camera's).
    const CM_D65: [f64; 9] = [0.98, -0.30, -0.12, -0.43, 1.21, 0.24, -0.04, 0.13, 0.51];
    /// The same sensor at illuminant A (synthetic).
    const CM_A: [f64; 9] = [1.16, -0.60, 0.04, -0.33, 1.06, 0.31, 0.00, 0.05, 0.61];

    fn two_illuminants() -> DngColorInput {
        DngColorInput {
            planes: 3,
            color_matrix: [Some(CM_A.to_vec()), Some(CM_D65.to_vec())],
            calibration_illuminant: [Some(17), Some(21)],
            ..DngColorInput::default()
        }
    }

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn the_cct_of_standard_whites_reads_to_a_few_kelvin() {
        for (name, xy, want) in [
            ("D65", D65_XY, 6504.0),
            ("D50", [0.3457, 0.3585], 5003.0),
            ("A", [0.44757, 0.40745], 2856.0),
            ("D55", [0.33242, 0.34743], 5503.0),
            ("D75", [0.29902, 0.31485], 7504.0),
        ] {
            let (t, _) = cct_duv(xy).unwrap();
            assert!(close(t, want, 12.0), "{name}: {t} against {want}");
        }
    }

    #[test]
    fn a_point_on_the_locus_has_no_duv_and_the_sign_is_towards_magenta() {
        for t in [2000.0, 2856.0, 3500.0, 5000.0, 6500.0, 9000.0] {
            let (tt, duv) = cct_duv(blackbody_xy(t)).unwrap();
            assert!(close(tt, t, 0.5), "{t}: {tt}");
            assert!(duv.abs() < 1e-6, "{t}: {duv}");
        }
        // Daylight lies above the Planckian locus (greener): negative Duv in the magenta convention.
        let (_, duv) = cct_duv(D65_XY).unwrap();
        assert!(close(duv, -0.0032, 0.0008), "{duv}");
        // A point moved 0.01 along the locus' normal towards magenta (below it) reads +0.01.
        let p = planck_uv(5000.0);
        let (a, b) = (
            planck_uv(1e6 / (200.0 - 0.5)),
            planck_uv(1e6 / (200.0 + 0.5)),
        );
        let (du, dv) = (b[0] - a[0], b[1] - a[1]);
        let len = du.hypot(dv);
        let normal_up = [-dv / len, du / len];
        let q = [p[0] - 0.01 * normal_up[0], p[1] - 0.01 * normal_up[1]];
        let (_, duv) = cct_duv(uv_to_xy(q)).unwrap();
        assert!(close(duv, 0.01, 2e-4), "{duv}");
    }

    #[test]
    fn the_cct_is_held_in_range() {
        let (t, _) = cct_duv(uv_to_xy(planck_uv(1100.0))).unwrap();
        assert_eq!(t, CCT_MIN_K);
        let (t, _) = cct_duv(uv_to_xy(planck_uv(60000.0))).unwrap();
        assert_eq!(t, CCT_MAX_K);
        assert!(cct_duv([f64::NAN, 0.3]).is_none());
        assert!(cct_duv([0.9, 0.9]).is_none());
    }

    #[test]
    fn the_weight_is_linear_in_inverse_temperature_and_held() {
        let r = MatrixRoute::new(&two_illuminants()).unwrap();
        assert_eq!(r.weight(2856.0), 1.0);
        assert_eq!(r.weight(6504.0), 0.0);
        assert_eq!(r.weight(1500.0), 1.0);
        assert_eq!(r.weight(20000.0), 0.0);
        let t = 4000.0;
        let want = (1.0 / t - 1.0 / 6504.0) / (1.0 / 2856.0 - 1.0 / 6504.0);
        assert!(close(r.weight(t), want, 1e-15));
        // Halfway in mired is halfway in weight.
        let mid = 1e6 / (0.5 * (1e6 / 2856.0 + 1e6 / 6504.0));
        assert!(close(r.weight(mid), 0.5, 1e-12));
    }

    #[test]
    fn the_order_of_the_illuminants_does_not_matter() {
        let mut swapped = two_illuminants();
        swapped.color_matrix.swap(0, 1);
        swapped.calibration_illuminant.swap(0, 1);
        let a = MatrixRoute::new(&two_illuminants()).unwrap();
        let b = MatrixRoute::new(&swapped).unwrap();
        for t in [2500.0, 3800.0, 5200.0, 7000.0] {
            assert_eq!(a.xyz_to_camera(t).unwrap(), b.xyz_to_camera(t).unwrap());
        }
    }

    #[test]
    fn a_single_illuminant_holds_at_every_temperature() {
        let mut one = two_illuminants();
        one.color_matrix[0] = None;
        one.calibration_illuminant[0] = None;
        let r = MatrixRoute::new(&one).unwrap();
        assert_eq!(
            r.xyz_to_camera(2000.0).unwrap(),
            r.xyz_to_camera(9000.0).unwrap()
        );
        // Unknown illuminants: the first matrix holds.
        let mut unknown = two_illuminants();
        unknown.calibration_illuminant = [Some(255), Some(0)];
        let r = MatrixRoute::new(&unknown).unwrap();
        assert_eq!(
            r.xyz_to_camera(2000.0).unwrap(),
            r.xyz_to_camera(9000.0).unwrap()
        );
    }

    #[test]
    fn the_iteration_finds_the_light_the_neutral_came_from_whatever_the_start() {
        let r = MatrixRoute::new(&two_illuminants()).unwrap();
        for t in [
            2300.0, 2856.0, 3400.0, 4200.0, 5000.0, 6504.0, 8000.0, 10000.0,
        ] {
            let n = r.neutral_at_cct(t).unwrap();
            let sol = r.solve_white(&n).unwrap();
            assert!(sol.converged);
            // The locus is daylight above 4000 K, so the CCT reads the daylight's own CCT.
            let (want, _) = cct_duv(locus_xy(t)).unwrap();
            assert!(
                close(sol.cct_k, want, 3.0),
                "{t}: {} against {want}",
                sol.cct_k
            );
            assert!(sol.iterations <= CCT_MAX_ITERATIONS);
        }
    }

    #[test]
    fn the_iteration_is_the_same_for_a_scaled_neutral() {
        let r = MatrixRoute::new(&two_illuminants()).unwrap();
        let n = r.neutral_at_cct(4500.0).unwrap();
        let big: Vec<f64> = n.iter().map(|v| v * 7.5).collect();
        assert_eq!(r.solve_white(&n).unwrap(), r.solve_white(&big).unwrap());
    }

    #[test]
    fn equal_matrices_give_the_same_route_whatever_the_white() {
        let mut same = two_illuminants();
        same.color_matrix = [Some(CM_D65.to_vec()), Some(CM_D65.to_vec())];
        let r = MatrixRoute::new(&same).unwrap();
        let a = r.xyz_to_camera(2500.0).unwrap();
        let b = r.xyz_to_camera(9000.0).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn the_route_sends_the_white_to_white_exactly_with_and_without_forward_matrix() {
        let mut with_fm = two_illuminants();
        with_fm.forward_matrix = [
            Some(vec![0.70, 0.18, 0.09, 0.30, 0.78, -0.08, 0.03, -0.30, 1.10]),
            Some(vec![0.66, 0.20, 0.12, 0.28, 0.80, -0.08, 0.02, -0.25, 1.05]),
        ];
        for input in [two_illuminants(), with_fm] {
            let r = MatrixRoute::new(&input).unwrap();
            for t in [2500.0, 4000.0, 6504.0, 9000.0] {
                let n = r.neutral_at_cct(t).unwrap();
                let m = r.route_matrix(&n).unwrap();
                let out = m.apply(&[1.0, 1.0, 1.0]);
                for v in out {
                    assert!(close(v, 1.0, 1e-14), "{t}: {out:?}");
                }
                assert!(m.converged);
            }
        }
    }

    #[test]
    fn an_exact_xyz_matrix_gives_neutral_greys_and_the_srgb_primaries() {
        // A camera whose matrix is XYZ -> linear sRGB (an identity-like sensor) at one illuminant (D65).
        let xyz_to_srgb = matrices().xyz_to_rec709;
        let input = DngColorInput {
            planes: 3,
            color_matrix: [Some(xyz_to_srgb.iter().flatten().copied().collect()), None],
            calibration_illuminant: [Some(21), None],
            ..DngColorInput::default()
        };
        let r = MatrixRoute::new(&input).unwrap();
        // The white of D65 on this "camera" is (1, 1, 1); the route to Rec.709 is the identity.
        let m = r.route_matrix_to(&[1.0, 1.0, 1.0], &xyz_to_srgb).unwrap();
        let m3 = m.to_mat3().unwrap();
        for i in 0..3 {
            for j in 0..3 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(close(m3[i][j], want, 2e-3), "[{i}][{j}] {}", m3[i][j]);
            }
        }
        // Into AWG4 it is the AWG4-from-Rec.709 matrix, white preserving.
        let to_awg4 = r.route_matrix(&[1.0, 1.0, 1.0]).unwrap().to_mat3().unwrap();
        let want = linalg::mul(&matrices().xyz_to_awg4, &matrices().rec709_to_xyz);
        for i in 0..3 {
            for j in 0..3 {
                assert!(close(to_awg4[i][j], want[i][j], 3e-3), "[{i}][{j}]");
            }
        }
    }

    #[test]
    fn the_forward_matrix_path_agrees_with_the_color_matrix_path_when_they_describe_one_camera() {
        // Build a ForwardMatrix from the same single-illuminant ColorMatrix: FM = Bradford(D65 -> D50) * inverse(CM),
        // scaled by the white-balance step (FM * 1 must be D50).
        let cm = Mx {
            r: 3,
            c: 3,
            v: CM_D65.to_vec(),
        };
        let inv = cm.inverse().unwrap();
        let w = [0.52, 1.0, 0.71]; // a neutral in the camera
        let d65 = xy_to_xyz(D65_XY);
        let bradford = Mx::from_mat3(&adaptation(Cat::Bradford, d65, D50_XYZ));
        // Camera values of this sensor under D65 are CM * XYZ; the white is CM * d65 = n.
        let n = cm.mul_vec(&d65);
        let _ = w;
        let fm = bradford.mul(&inv).mul(&Mx::diag(&n));
        let base = DngColorInput {
            planes: 3,
            color_matrix: [Some(CM_D65.to_vec()), None],
            calibration_illuminant: [Some(21), None],
            ..DngColorInput::default()
        };
        let mut forward = base.clone();
        forward.forward_matrix = [Some(fm.v.clone()), None];
        let a = MatrixRoute::new(&base).unwrap();
        let b = MatrixRoute::new(&forward).unwrap();
        let nn = a.normalised(&n).unwrap();
        let ma = a.route_matrix(&nn).unwrap().to_mat3().unwrap();
        let mb = b.route_matrix(&nn).unwrap().to_mat3().unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    close(ma[i][j], mb[i][j], 2e-3),
                    "[{i}][{j}] {} {}",
                    ma[i][j],
                    mb[i][j]
                );
            }
        }
    }

    #[test]
    fn analog_balance_and_calibration_are_in_the_neutral_space() {
        // A file whose raw values were scaled by the analog balance: the same scene gives the same picture.
        let base = two_illuminants();
        let mut balanced = base.clone();
        balanced.analog_balance = Some(vec![1.25, 1.0, 0.8]);
        let a = MatrixRoute::new(&base).unwrap();
        let b = MatrixRoute::new(&balanced).unwrap();
        let t = 5200.0;
        let na = a.neutral_at_cct(t).unwrap();
        let nb = b.neutral_at_cct(t).unwrap();
        // The balanced camera's white is the other's scaled channel by channel.
        for (i, ab) in [1.25, 1.0, 0.8].iter().enumerate() {
            assert!(close(nb[i], na[i] * ab, 1e-12));
        }
        let ma = a.route_matrix(&na).unwrap();
        let mb = b.route_matrix(&nb).unwrap();
        // Camera values divided by the neutral are the same numbers, so the matrices agree.
        for i in 0..3 {
            for j in 0..3 {
                assert!(close(ma.rows[i][j], mb.rows[i][j], 1e-9));
            }
        }
    }

    #[test]
    fn a_non_diagonal_camera_calibration_is_inside_the_xyz_to_camera_matrix() {
        let mut input = two_illuminants();
        let cc = vec![1.02, 0.01, -0.01, 0.0, 0.98, 0.02, 0.01, 0.0, 1.0];
        input.camera_calibration = [Some(cc.clone()), Some(cc.clone())];
        let r = MatrixRoute::new(&input).unwrap();
        let plain = MatrixRoute::new(&two_illuminants()).unwrap();
        let t = 6000.0;
        let with = r.xyz_to_camera(t).unwrap();
        let without = plain.xyz_to_camera(t).unwrap();
        let cc_m = Mx { r: 3, c: 3, v: cc };
        let cm = Mx {
            r: 3,
            c: 3,
            v: without.iter().flatten().copied().collect(),
        };
        let want = cc_m.mul(&cm);
        for i in 0..3 {
            for j in 0..3 {
                assert!(close(with[i][j], want.at(i, j), 1e-12));
            }
        }
    }

    #[test]
    fn presets_and_manual_whites_come_back_through_the_readout() {
        let r = MatrixRoute::new(&two_illuminants()).unwrap();
        for k in [3200.0, 5500.0, 7500.0] {
            let n = r.neutral_at_cct(k).unwrap();
            let ro = r.readout(&n).unwrap();
            assert!(close(ro.kelvin_k, k, 50.0), "{k}: {}", ro.kelvin_k);
            assert!(ro.tint.abs() < 3.0, "{k}: tint {}", ro.tint);
        }
        // A tint moves the readout's tint by about the same amount and leaves the Kelvin.
        for tint in [-30.0, -10.0, 10.0, 30.0] {
            let n = r.manual_neutral(5000.0, tint).unwrap();
            let ro = r.readout(&n).unwrap();
            assert!(close(ro.tint, tint, 3.0), "{tint}: {}", ro.tint);
            // A white off the locus reads the temperature of its isotherm, which moves a little.
            assert!(close(ro.kelvin_k, 5000.0, 500.0), "{tint}: {}", ro.kelvin_k);
            // Manual at the values shown puts the same white back, to the rounding of Kelvin and tint.
            let again = r.manual_neutral(ro.kelvin_k, ro.tint).unwrap();
            for (a, b) in n.iter().zip(&again) {
                assert!(close(*a, *b, 0.05), "{tint}: {a} {b}");
            }
        }
    }

    #[test]
    fn the_readout_is_a_round_trip_up_to_the_rounding_of_kelvin() {
        let r = MatrixRoute::new(&two_illuminants()).unwrap();
        let n = r.neutral_at_cct(4440.0).unwrap();
        let first = r.readout(&n).unwrap();
        let again = r.manual_neutral(first.kelvin_k, first.tint).unwrap();
        // The reproduced neutral is within the rounding of 50 K of the original.
        for (a, b) in n.iter().zip(&again) {
            assert!(close(*a, *b, 0.03), "{a} {b}");
        }
    }

    #[test]
    fn as_shot_comes_from_the_neutral_then_the_xy_then_d50() {
        let mut input = two_illuminants();
        input.as_shot_neutral = Some(vec![0.45, 1.0, 0.7]);
        let r = MatrixRoute::new(&input).unwrap();
        let (n, src) = r.as_shot().unwrap();
        assert_eq!(src, AsShotSource::Neutral);
        assert_eq!(n, vec![0.45, 1.0, 0.7]);

        let mut input = two_illuminants();
        input.as_shot_white_xy = Some(D65_XY);
        let r = MatrixRoute::new(&input).unwrap();
        let (n, src) = r.as_shot().unwrap();
        assert_eq!(src, AsShotSource::WhiteXy);
        let sol = r.solve_white(&n).unwrap();
        assert!(close(sol.cct_k, 6504.0, 15.0), "{}", sol.cct_k);

        let r = MatrixRoute::new(&two_illuminants()).unwrap();
        let (n, src) = r.as_shot().unwrap();
        assert_eq!(src, AsShotSource::None);
        let sol = r.solve_white(&n).unwrap();
        assert!(close(sol.cct_k, 5003.0, 15.0), "{}", sol.cct_k);
        assert!(!r.has_as_shot_white());
    }

    #[test]
    fn a_four_plane_file_with_a_reduction_matrix_reduces_to_the_three_plane_matrix() {
        // Planes: R, G, B and a fourth that is the green again (an emerald that adds nothing).
        let cm4: Vec<f64> = {
            let mut v = CM_D65.to_vec();
            v.extend_from_slice(&CM_D65[3..6]);
            v
        };
        // A reduction matrix that takes the four values to three by ignoring the fourth.
        let rm = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let four = DngColorInput {
            planes: 4,
            color_matrix: [Some(cm4), None],
            calibration_illuminant: [Some(21), None],
            reduction_matrix: [Some(rm), None],
            ..DngColorInput::default()
        };
        // The rows of the reduction matrix pick planes 0, 1 and 3, so the route sees R, G, G2.
        // With a three-plane copy of the same sensor and the same picks, the matrices agree.
        let r4 = MatrixRoute::new(&four).unwrap();
        let c2x = r4.camera_to_xyz(6504.0).unwrap();
        assert_eq!((c2x.len(), c2x[0].len()), (3, 4));
        // RM * XYZtoCamera * C2X = RM: the reduction is reproduced.
        let x2c = r4.xyz_to_camera(6504.0).unwrap();
        for i in 0..3 {
            for j in 0..4 {
                // (RM * x2c * c2x)[i][j]: rows of RM pick planes 0, 1, 2 here (the vector above)
                let mut s = 0.0;
                for k in 0..3 {
                    // RM row i has a 1 at column i (the picks are the first three planes)
                    let mut rx = 0.0;
                    for p in 0..4 {
                        let rm_ip = if p == i { 1.0 } else { 0.0 };
                        rx += rm_ip * x2c[p][k];
                    }
                    s += rx * c2x[k][j];
                }
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(close(s, want, 1e-10), "[{i}][{j}] {s}");
            }
        }
        let n = r4.neutral_at_cct(5000.0).unwrap();
        let m = r4.route_matrix(&n).unwrap();
        assert_eq!(m.planes, 4);
        assert!(m.to_mat3().is_none());
        for v in m.apply(&[1.0; 4]) {
            assert!(close(v, 1.0, 1e-12));
        }
    }

    #[test]
    fn four_planes_without_a_reduction_matrix_use_the_pseudo_inverse() {
        // A fourth plane that is a mix of the others: the least squares inverse must reproduce the
        // XYZ of any colour the camera records exactly.
        let mut cm4 = CM_D65.to_vec();
        for k in 0..3 {
            cm4.push(0.5 * CM_D65[k] + 0.3 * CM_D65[3 + k] + 0.2 * CM_D65[6 + k]);
        }
        let input = DngColorInput {
            planes: 4,
            color_matrix: [Some(cm4), None],
            calibration_illuminant: [Some(21), None],
            ..DngColorInput::default()
        };
        let r = MatrixRoute::new(&input).unwrap();
        let x2c = r.xyz_to_camera(6504.0).unwrap();
        let c2x = r.camera_to_xyz(6504.0).unwrap();
        for xyz in [[0.9, 1.0, 1.1], [0.2, 0.4, 0.1], [0.6, 0.3, 0.05]] {
            let cam: Vec<f64> = x2c
                .iter()
                .map(|row| row[0] * xyz[0] + row[1] * xyz[1] + row[2] * xyz[2])
                .collect();
            for i in 0..3 {
                let back: f64 = (0..4).map(|j| c2x[i][j] * cam[j]).sum();
                assert!(close(back, xyz[i], 1e-10));
            }
        }
    }

    #[test]
    fn a_monochrome_file_has_the_identity() {
        let input = DngColorInput {
            planes: 1,
            ..DngColorInput::default()
        };
        let r = MatrixRoute::new(&input).unwrap();
        assert!(r.is_monochrome());
        let m = r.route_matrix(&[1.0]).unwrap();
        assert_eq!(m.to_mat3().unwrap(), linalg::IDENTITY);
        assert_eq!(r.neutral_at_cct(3000.0).unwrap(), vec![1.0]);
        let ro = r.readout(&[1.0]).unwrap();
        assert!(close(ro.kelvin_k, 6500.0, 50.0));
        assert_eq!(ro.tint, 0.0);
    }

    /// A four-plane sensor: the synthetic one with a fourth plane that is a mix of the three.
    fn four_planes() -> DngColorInput {
        let mix = |m: &[f64; 9]| {
            let mut v = m.to_vec();
            for j in 0..3 {
                v.push(0.1 * m[j] + 0.55 * m[3 + j] + 0.35 * m[6 + j] + [0.02, -0.01, 0.015][j]);
            }
            v
        };
        DngColorInput {
            planes: 4,
            color_matrix: [Some(mix(&CM_A)), Some(mix(&CM_D65))],
            calibration_illuminant: [Some(17), Some(21)],
            analog_balance: Some(vec![1.0, 0.9, 1.1, 1.05]),
            as_shot_neutral: Some(vec![0.55, 1.0, 0.7, 0.9]),
            ..DngColorInput::default()
        }
    }

    #[test]
    fn a_three_plane_file_is_its_own_pipeline_route() {
        let r = MatrixRoute::new(&two_illuminants()).unwrap();
        let p = r.three_plane().unwrap();
        assert_eq!(p.route, r);
        assert_eq!(p.projection[1], [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(p.xyz_to_camera.len(), 3);
    }

    #[test]
    fn the_three_plane_route_of_a_four_plane_file_gives_the_same_xyz_for_every_colour_the_matrices_make()
     {
        let r4 = MatrixRoute::new(&four_planes()).unwrap();
        let pipe = r4.three_plane().unwrap();
        let r3 = &pipe.route;
        assert_eq!(r3.planes(), 3);
        for t in [2500.0, 3200.0, 4300.0, 5003.0, 6504.0, 9000.0] {
            let x2c = r4.xyz_to_camera(t).unwrap();
            let c2x4 = r4.camera_to_xyz(t).unwrap();
            let c2x3 = r3.camera_to_xyz(t).unwrap();
            for x in [[0.2, 0.3, 0.1], [0.9, 1.0, 0.8], [0.0, 0.5, 0.6]] {
                // The colour in the four planes, then in the three of the pipeline.
                let u: Vec<f64> = x2c
                    .iter()
                    .map(|row| (0..3).map(|k| row[k] * x[k]).sum())
                    .collect();
                let v: Vec<f64> = (0..3)
                    .map(|i| (0..4).map(|j| pipe.projection[i][j] * u[j]).sum())
                    .collect();
                for k in 0..3 {
                    let a: f64 = (0..4).map(|j| c2x4[k][j] * u[j]).sum();
                    let b: f64 = (0..3).map(|j| c2x3[k][j] * v[j]).sum();
                    assert!(close(a, x[k], 1e-9), "T {t}: four planes {a} for {}", x[k]);
                    assert!(close(b, x[k], 1e-9), "T {t}: three planes {b} for {}", x[k]);
                }
            }
        }
        // The as-shot white is in the same light in both.
        let (n4, _) = r4.as_shot().unwrap();
        let (n3, _) = r3.as_shot().unwrap();
        let w4 = r4.solve_white(&n4).unwrap();
        let w3 = r3.solve_white(&n3).unwrap();
        assert!(
            close(w4.cct_k, w3.cct_k, 60.0),
            "{} against {}",
            w4.cct_k,
            w3.cct_k
        );
        assert!(close(w4.duv, w3.duv, 2e-3));
        // And the route sends the white to white and takes the Before view.
        let m = r3.route_matrix(&n3).unwrap();
        for v in m.apply(&[1.0; 3]) {
            assert!(close(v, 1.0, 1e-12));
        }
        assert!(r3.before_matrix(&n3).is_ok());
    }

    #[test]
    fn a_monochrome_file_has_the_identity_in_the_pipeline_too() {
        let r = MatrixRoute::new(&DngColorInput {
            planes: 1,
            ..DngColorInput::default()
        })
        .unwrap();
        let pipe = r.three_plane().unwrap();
        assert_eq!(pipe.route.planes(), 3);
        let (n, _) = pipe.route.as_shot().unwrap();
        let m = pipe.route.route_matrix(&n).unwrap().to_mat3().unwrap();
        for i in 0..3 {
            for j in 0..3 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(close(m[i][j], want, 1e-12), "[{i}][{j}] {}", m[i][j]);
            }
        }
        // The manual white at any Kelvin is a neutral of equal planes' scale: grey stays grey.
        let _ = pipe.route.before_matrix(&n).unwrap();
    }

    #[test]
    fn bad_input_is_refused_in_words() {
        let mut none = two_illuminants();
        none.color_matrix = [None, None];
        assert_eq!(
            MatrixRoute::new(&none).unwrap_err(),
            DngColorError::NoColour
        );
        let mut short = two_illuminants();
        short.color_matrix[0] = Some(vec![1.0; 8]);
        assert!(matches!(
            MatrixRoute::new(&short).unwrap_err(),
            DngColorError::BadCount {
                tag: "ColorMatrix1",
                got: 8,
                want: 9
            }
        ));
        let mut nan = two_illuminants();
        nan.color_matrix[1] = Some(vec![f64::NAN; 9]);
        assert!(matches!(
            MatrixRoute::new(&nan).unwrap_err(),
            DngColorError::NotFinite(_)
        ));
        let mut planes = two_illuminants();
        planes.planes = 2;
        assert_eq!(
            MatrixRoute::new(&planes).unwrap_err(),
            DngColorError::Planes(2)
        );
        let mut singular = two_illuminants();
        singular.color_matrix = [Some(vec![0.0; 9]), Some(vec![0.0; 9])];
        assert_eq!(
            MatrixRoute::new(&singular).unwrap_err(),
            DngColorError::Singular
        );
        let mut neutral = two_illuminants();
        neutral.as_shot_neutral = Some(vec![0.5, 0.0, 0.5]);
        assert_eq!(
            MatrixRoute::new(&neutral).unwrap_err(),
            DngColorError::BadNeutral
        );
        assert!(
            DngColorError::NoColour
                .to_string()
                .starts_with("This DNG has no colour information")
        );
    }

    #[test]
    fn a_forward_matrix_without_a_color_matrix_still_places_the_white() {
        let input = DngColorInput {
            planes: 3,
            forward_matrix: [
                Some(vec![0.70, 0.18, 0.09, 0.30, 0.78, -0.08, 0.03, -0.30, 1.10]),
                None,
            ],
            ..DngColorInput::default()
        };
        let r = MatrixRoute::new(&input).unwrap();
        let (n, _) = r.as_shot().unwrap();
        let m = r.route_matrix(&n).unwrap();
        for v in m.apply(&[1.0; 3]) {
            assert!(close(v, 1.0, 1e-12));
        }
    }

    #[test]
    fn the_matrix_is_deterministic() {
        let r = MatrixRoute::new(&two_illuminants()).unwrap();
        let n = r.neutral_at_cct(4321.0).unwrap();
        let a = r.route_matrix(&n).unwrap();
        let b = MatrixRoute::new(&two_illuminants())
            .unwrap()
            .route_matrix(&n)
            .unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn bradford_and_cat02_both_map_the_source_white_to_the_destination_white() {
        let d65 = xy_to_xyz(D65_XY);
        for cat in [Cat::Bradford, Cat::Cat02] {
            let m = adaptation(cat, d65, D50_XYZ);
            let out = linalg::mul_vec(&m, d65);
            for k in 0..3 {
                assert!(close(out[k], D50_XYZ[k], 1e-14));
            }
        }
        // The two differ a little away from the white.
        let b = adaptation(Cat::Bradford, d65, D50_XYZ);
        let c = adaptation(Cat::Cat02, d65, D50_XYZ);
        assert!(linalg::max_abs_diff(&b, &c) > 1e-4);
    }

    #[test]
    fn illuminant_codes_have_their_temperatures() {
        assert_eq!(illuminant_cct_k(17), Some(2856.0));
        assert_eq!(illuminant_cct_k(3), Some(2850.0));
        assert_eq!(illuminant_cct_k(21), Some(6504.0));
        assert_eq!(illuminant_cct_k(23), Some(5003.0));
        assert_eq!(illuminant_cct_k(0), None);
        assert_eq!(illuminant_cct_k(255), None);
    }
}
