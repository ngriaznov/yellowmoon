//! The perspective correction of the Crop panel (`docs/40-perspective.md` sections 2 and 3): the camera
//! turned to point straight, as a projective map of the canvas; the crop canvas that holds the corrected
//! photo; the limits; lines drawn on the photo to angles; and the two frame functions.
//!
//! Where it sits in the chain is `pipeline::geometry`'s business ([`Geometry::with_correction`]): this
//! module knows only the canvas (the photo after the camera's orientation and the person's quarter turns)
//! and plain numbers. Nothing here depends on the resolution: the focal length is in canvas diagonals,
//! and the crop canvas and the outline scale with the canvas, so a reduced view and the full export agree.
//!
//! Signs (canvas `x` right, `y` down): a positive Vertical widens the top of the photo (it undoes tilting
//! the camera up), a positive Horizontal widens the right side (it undoes turning the camera to the
//! right), and a positive Aspect makes the photo narrower and taller.
//!
//! [`Geometry::with_correction`]: super::geometry::Geometry::with_correction

use serde::{Deserialize, Serialize};
use ym_gpu::cpu::sampler::Projective;
use ym_profiles::registry::SensorGeometry;
use ym_raw::layout::DecodeKind;
use ym_raw::metadata::RawMetadata;

use crate::auto::{default_scale, image_area_of, meta_image_size, oriented_size};
use crate::settings::NormRect;

/// The diagonal of a 36 x 24 mm frame, millimetres: what a 35 mm equivalent focal length refers to.
pub const DIAGONAL_35MM_MM: f64 = 43.27;
/// The 35 mm equivalent focal length of a file that says nothing usable.
pub const DEFAULT_FOCAL_35MM: f64 = 35.0;
/// The 35 mm equivalent focal lengths that are believed, millimetres.
const FOCAL_35MM_RANGE: std::ops::RangeInclusive<f64> = 4.0..=4000.0;
/// Largest Vertical or Horizontal slider, degrees.
pub const MAX_ANGLE_DEG: f64 = 30.0;
/// Largest Amount, percent.
pub const MAX_AMOUNT_PCT: f64 = 120.0;
/// Largest Aspect, either way.
pub const MAX_ASPECT: f64 = 50.0;
/// Largest Straighten angle, degrees.
pub const MAX_STRAIGHTEN_DEG: f64 = 45.0;
/// The least third coordinate of a corner of the photo, as a part of the centre's (`docs/40` section 2.5).
pub const MIN_CORNER_W: f64 = 0.5;
/// The largest crop canvas, as a factor of the photo's canvas (`docs/40` section 2.5).
pub const MAX_FACTOR: f64 = 2.0;
/// Bisection steps that find how far the angles can go.
const LIMIT_STEPS: usize = 60;
/// Steps of each descent of the solve from lines to angles.
const SOLVE_STEPS: usize = 200;
/// The longest step of one angle in the solve, radians.
const MAX_STEP: f64 = 0.05;
/// Where the further descents of the solve start: this part of Vertical's and Horizontal's ranges.
const START: f64 = 0.4;
/// The pull towards zero of the solve (`docs/40` section 2.3).
const SOLVE_PULL: f64 = 1e-6;
/// A line shorter than this part of the canvas diagonal says nothing: its direction is that of the pointer's
/// slip (about 70 px of a 24 MP photo).
const MIN_LINE: f64 = 1e-2;

/// The 35 mm equivalent focal length of a photo, millimetres (`docs/40` section 2.2): the file's
/// `FocalLengthIn35mmFilm`; else its focal length times the crop factor, which is found from
/// `sensor_width_mm` (the registry's width of a 3:2 sensor) or else given as `crop_factor`, or else from
/// the sensor's diagonal that the file's `FocalPlane` tags give ([`RawMetadata::sensor_diagonal_mm`]); else
/// 35 mm.
/// A value outside 4 to 4000 mm counts as not there (manual lenses often write 0).
#[must_use]
pub fn focal_length_35mm(
    meta: &RawMetadata,
    sensor_width_mm: Option<f64>,
    crop_factor: Option<f64>,
) -> f64 {
    equivalent_focal(
        meta.focal_length_35mm,
        meta.focal_length_mm,
        sensor_width_mm,
        crop_factor,
        meta.sensor_diagonal_mm,
    )
}

/// [`focal_length_35mm`] from the EXIF numbers.
fn equivalent_focal(
    stated_35mm: Option<u16>,
    focal_mm: Option<f64>,
    sensor_width_mm: Option<f64>,
    crop_factor: Option<f64>,
    sensor_diagonal_mm: Option<f64>,
) -> f64 {
    let believed = |f: &f64| FOCAL_35MM_RANGE.contains(f);
    stated_35mm
        .map(f64::from)
        .filter(believed)
        .or_else(|| {
            let mm = focal_mm.filter(|f| f.is_finite() && *f > 0.0)?;
            let crop = sensor_width_mm
                .filter(|w| w.is_finite() && *w > 0.0)
                .map(|w| DIAGONAL_35MM_MM / (w * (1.0 + 4.0 / 9.0_f64).sqrt()))
                .or_else(|| crop_factor.filter(|c| c.is_finite() && *c > 0.0))
                .or_else(|| {
                    sensor_diagonal_mm
                        .filter(|d| d.is_finite() && *d > 0.0)
                        .map(|d| DIAGONAL_35MM_MM / d)
                })?;
            Some(mm * crop).filter(believed)
        })
        .unwrap_or(DEFAULT_FOCAL_35MM)
}

/// The focal length in units of the canvas diagonal, as a [`Correction`] holds it. `focal_35mm` refers to
/// the whole picture of the sensor, `sensor_picture` pixels; `image` is the size of the picture the
/// geometry samples (after the lens's auto crop and an in-camera aspect crop), at the same scale. Pass
/// `image` twice when the sensor's picture is not known.
#[must_use]
pub fn focal_in_diagonals(
    focal_35mm: f64,
    sensor_picture: (usize, usize),
    image: (usize, usize),
) -> f64 {
    let diagonal = |(w, h): (usize, usize)| (w as f64).hypot(h as f64);
    let ratio = diagonal(sensor_picture) / diagonal(image);
    let ratio = if ratio.is_finite() && ratio > 0.0 {
        ratio
    } else {
        1.0
    };
    focal_35mm / DIAGONAL_35MM_MM * ratio
}

/// The focal length of a photo in diagonals of its canvas: what the renderer corrects with, and what
/// `PhotoSummary.focal_diagonals` tells the page (`docs/40` section 2.2).
///
/// The picture whose 35 mm equivalent the file states is the camera's whole image area (its active
/// area); the canvas is the camera's image ([`meta_image_size`]), which is
/// smaller by an in-camera aspect crop. The number depends on the file alone, not on the lens switches:
/// the few percent of the lens's auto crop are not counted, so that the page knows it before anything is
/// rendered.
#[must_use]
pub fn focal_diagonals(meta: &RawMetadata, sensor: Option<&SensorGeometry>) -> f64 {
    let image = meta_image_size(meta);
    let reduced = matches!(meta.decode, DecodeKind::LosslessMS { .. });
    let picture = meta.active_area.filter(|_| !reduced).map_or(image, |area| {
        let area = image_area_of(meta.width as usize, meta.height as usize, Some(area), None);
        let [sx, sy] = default_scale(meta);
        oriented_size(
            sx.extent(area.width),
            sy.extent(area.height),
            meta.orientation,
        )
    });
    let focal = focal_length_35mm(meta, sensor.map(|s| s.sensor_width_mm), None);
    focal_in_diagonals(focal, picture, image)
}

/// The correction a photo asks for, as plain numbers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Correction {
    /// The Vertical slider, degrees.
    pub vertical_deg: f64,
    /// The Horizontal slider, degrees.
    pub horizontal_deg: f64,
    /// The Amount slider, percent: how much of the two angles is applied.
    pub amount_pct: f64,
    /// The Aspect slider, -50 to 50: width times `2^(-aspect/100)`, height times `2^(aspect/100)`, applied
    /// to the picture after Straighten, so that lines stay upright and level.
    pub aspect: f64,
    /// The focal length in canvas diagonals ([`focal_in_diagonals`]).
    pub focal_diagonals: f64,
    /// The map from the canvas this correction is asked about to the canvas its angles are meant for (a
    /// signed permutation of centred positions). The identity, except for the upright geometry of a DNG.
    frame: [[f64; 2]; 2],
}

const UPRIGHT_FRAME: [[f64; 2]; 2] = [[1.0, 0.0], [0.0, 1.0]];

/// A number held to `-max..=max`; not a number is 0.
fn bounded(v: f64, max: f64) -> f64 {
    if v.is_nan() { 0.0 } else { v.clamp(-max, max) }
}

impl Correction {
    /// A correction from the four sliders and the focal length. Values outside the sliders' ranges are
    /// held to them, and a number that is not one counts as the slider at rest.
    #[must_use]
    pub fn new(
        vertical_deg: f64,
        horizontal_deg: f64,
        amount_pct: f64,
        aspect: f64,
        focal_diagonals: f64,
    ) -> Self {
        Self {
            vertical_deg: bounded(vertical_deg, MAX_ANGLE_DEG),
            horizontal_deg: bounded(horizontal_deg, MAX_ANGLE_DEG),
            amount_pct: if amount_pct.is_nan() {
                100.0
            } else {
                amount_pct.clamp(0.0, MAX_AMOUNT_PCT)
            },
            aspect: bounded(aspect, MAX_ASPECT),
            focal_diagonals: if focal_diagonals.is_finite() && focal_diagonals > 0.0 {
                focal_diagonals.clamp(0.05, 200.0)
            } else {
                DEFAULT_FOCAL_35MM / DIAGONAL_35MM_MM
            },
            frame: UPRIGHT_FRAME,
        }
    }

    /// The applied angles before the limits, radians.
    fn angles(&self) -> (f64, f64) {
        let a = self.amount_pct / 100.0;
        (
            (a * self.vertical_deg).to_radians(),
            (a * self.horizontal_deg).to_radians(),
        )
    }

    /// Whether the correction leaves the photo as it is: no applied angle and no Aspect.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        let (v, h) = self.angles();
        let still = |x: f64| x.is_nan() || x.abs() < 1e-11;
        still(v) && still(h) && still(self.aspect)
    }

    /// The same correction asked about a canvas whose centred positions `m` takes to this one's (a signed
    /// permutation).
    pub(crate) fn transformed(mut self, m: [[f64; 2]; 2]) -> Self {
        let f = self.frame;
        self.frame =
            std::array::from_fn(|r| std::array::from_fn(|c| f[r][0] * m[0][c] + f[r][1] * m[1][c]));
        self
    }

    /// The Aspect's two factors along this canvas's axes.
    fn stretch(&self) -> (f64, f64) {
        let (ax, ay) = stretch(self.aspect);
        if self.frame[0][0] == 0.0 {
            (ay, ax)
        } else {
            (ax, ay)
        }
    }

    /// The maps `H` and `H^-1` of the turned camera (`K Rx Ry K^-1`, without the Aspect) between the canvas
    /// and the corrected plane, at the part `t` of the angles.
    fn maps(&self, (w, h): (f64, f64), t: f64) -> (Projective, Projective) {
        let m = self.frame;
        let f = self.focal_diagonals * w.hypot(h);
        let (v, u) = self.angles();
        let r = rotation(t * v, t * u);
        let affine = |a: f64, b: f64, c: f64, d: f64, tx: f64, ty: f64| Projective {
            m: [[a, b, tx], [c, d, ty], [0.0, 0.0, 1.0]],
        };
        let shift = |x: f64, y: f64| affine(1.0, 0.0, 0.0, 1.0, x, y);
        let scale = |x: f64, y: f64| affine(x, 0.0, 0.0, y, 0.0, 0.0);
        // This canvas, centred, to the correction's own canvas, centred, and back (the transpose).
        let turn = affine(m[0][0], m[0][1], m[1][0], m[1][1], 0.0, 0.0);
        let back = affine(m[0][0], m[1][0], m[0][1], m[1][1], 0.0, 0.0);
        let rotate = Projective { m: r };
        let unrotate = Projective {
            m: std::array::from_fn(|i| std::array::from_fn(|j| r[j][i])),
        };
        let forward = shift(-0.5 * w, -0.5 * h)
            .then(&turn)
            .then(&scale(1.0 / f, 1.0 / f))
            .then(&rotate)
            .then(&scale(f, f))
            .then(&back)
            .then(&shift(0.5 * w, 0.5 * h));
        let inverse = shift(-0.5 * w, -0.5 * h)
            .then(&turn)
            .then(&scale(1.0 / f, 1.0 / f))
            .then(&unrotate)
            .then(&scale(f, f))
            .then(&back)
            .then(&shift(0.5 * w, 0.5 * h));
        (forward, inverse)
    }

    /// The corrected photo at the part `t` of the angles, and whether it is within the limits.
    fn at(&self, canvas: (f64, f64), t: f64) -> (CorrectionPlan, bool) {
        let (w, h) = canvas;
        let (forward, inverse) = self.maps(canvas, t);
        let centre_w = forward.homogeneous(0.5 * w, 0.5 * h)[2];
        let mut within = true;
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        let corners = [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]].map(|[x, y]| {
            let [px, py, pw] = forward.homogeneous(x, y);
            within &= pw >= MIN_CORNER_W * centre_w;
            let q = [px / pw, py / pw];
            for k in 0..2 {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
            q
        });
        let (ax, ay) = self.stretch();
        let factor = (ax * (hi[0] - lo[0]) / w)
            .max(ay * (hi[1] - lo[1]) / h)
            .max(1.0);
        within &= factor <= MAX_FACTOR;
        let centre = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]));
        let (v, u) = self.angles();
        let plan = CorrectionPlan {
            forward,
            inverse,
            centre,
            stretch: (ax, ay),
            size: (factor * w, factor * h),
            factor,
            corners: corners.map(|[x, y]| [x - centre.0, y - centre.1]),
            vertical_deg: (t * v).to_degrees(),
            horizontal_deg: (t * u).to_degrees(),
            limited: false,
        };
        (plan, within)
    }

    /// The corrected photo on a canvas of `canvas` pixels, within the limits of `docs/40` section 2.5:
    /// where an angle is too large, both are scaled back together (and [`CorrectionPlan::limited`] says
    /// so). `None` for an empty canvas.
    #[must_use]
    pub fn plan(&self, canvas: (f64, f64)) -> Option<CorrectionPlan> {
        if !(canvas.0.is_finite() && canvas.1.is_finite() && canvas.0 > 0.0 && canvas.1 > 0.0) {
            return None;
        }
        let (full, within) = self.at(canvas, 1.0);
        if within {
            return Some(full);
        }
        // Without the angles the Aspect alone is within: its factor is at most 2^0.5.
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..LIMIT_STEPS {
            let mid = 0.5 * (lo + hi);
            if self.at(canvas, mid).1 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (mut plan, _) = self.at(canvas, lo);
        plan.limited = true;
        Some(plan)
    }
}

/// `Rx(v) Ry(h)`.
fn rotation(v: f64, h: f64) -> [[f64; 3]; 3] {
    let (sv, cv) = v.sin_cos();
    let (sh, ch) = h.sin_cos();
    [
        [ch, 0.0, sh],
        [sv * sh, cv, -sv * ch],
        [-cv * sh, sv, cv * ch],
    ]
}

/// The Aspect slider's two factors.
fn stretch(aspect: f64) -> (f64, f64) {
    let e = aspect / 100.0;
    ((-e).exp2(), e.exp2())
}

/// A correction on one canvas: the maps and the crop canvas.
///
/// The chain from the photo's canvas to the crop canvas is: [`forward`](CorrectionPlan::forward) (the turned
/// camera) into the corrected plane; Straighten about [`centre`](CorrectionPlan::centre) there; the Aspect's
/// [`stretch`](CorrectionPlan::stretch), which takes `centre` to the middle of the crop canvas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorrectionPlan {
    /// `H = K Rx Ry K^-1`: canvas pixels to pixels of the corrected plane.
    pub forward: Projective,
    /// `H^-1`.
    pub inverse: Projective,
    /// The centre of the corrected photo's bounding box in the corrected plane: where Straighten turns.
    pub centre: (f64, f64),
    /// The Aspect's factors of width and height.
    pub stretch: (f64, f64),
    /// The size of the crop canvas, pixels: `factor` times the canvas. Straighten does not change it.
    pub size: (f64, f64),
    /// `g`, 1 or more.
    pub factor: f64,
    /// The corrected corners of the canvas (top left, top right, bottom right, bottom left) from `centre`,
    /// in the corrected plane, before Straighten and the Aspect.
    pub corners: [[f64; 2]; 4],
    /// The Vertical angle applied (Amount and limits included), degrees.
    pub vertical_deg: f64,
    /// The Horizontal angle applied, degrees.
    pub horizontal_deg: f64,
    /// The limits were reached: the angles were scaled back.
    pub limited: bool,
}

impl CorrectionPlan {
    /// Where the point `(x, y)` of the canvas as it was (pixels) lies on the crop canvas, after the correction,
    /// Straighten by `angle_deg` and the Aspect: the map [`CorrectionPlan::outline`] puts the corners through.
    pub(crate) fn place(&self, angle_deg: f64, x: f64, y: f64) -> (f64, f64) {
        let [px, py, pw] = self.forward.homogeneous(x, y);
        let (dx, dy) = (px / pw - self.centre.0, py / pw - self.centre.1);
        let (s, c) = bounded(angle_deg, 360.0).to_radians().sin_cos();
        let (ax, ay) = self.stretch;
        (
            0.5 * self.size.0 + ax * (c * dx - s * dy),
            0.5 * self.size.1 + ay * (s * dx + c * dy),
        )
    }

    /// The outline of the corrected photo on the crop canvas, after Straighten by `angle_deg` (clockwise)
    /// and the Aspect: what the frame has to stay inside.
    #[must_use]
    pub fn outline(&self, angle_deg: f64) -> Outline {
        let (s, c) = bounded(angle_deg, 360.0).to_radians().sin_cos();
        let (ax, ay) = self.stretch;
        let (mx, my) = (0.5 * self.size.0, 0.5 * self.size.1);
        Outline {
            corners: self
                .corners
                .map(|[x, y]| [mx + ax * (c * x - s * y), my + ay * (s * x + c * y)]),
            size: self.size,
        }
    }
}

/// `corners` turned clockwise by `angle_deg` about the centre of a canvas of `size`.
pub(crate) fn turned(corners: [[f64; 2]; 4], size: (f64, f64), angle_deg: f64) -> [[f64; 2]; 4] {
    let (s, c) = bounded(angle_deg, 360.0).to_radians().sin_cos();
    let (cx, cy) = (0.5 * size.0, 0.5 * size.1);
    corners.map(|[x, y]| {
        let (dx, dy) = (x - cx, y - cy);
        [cx + c * dx - s * dy, cy + s * dx + c * dy]
    })
}

/// The shape a frame must stay inside: the photo as a convex four-sided outline on the crop canvas, and
/// the crop canvas itself, which a frame is a fraction of.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outline {
    /// The photo's corners, pixels of the crop canvas, in order around it (either way).
    pub corners: [[f64; 2]; 4],
    /// The crop canvas, pixels.
    pub size: (f64, f64),
}

/// `n . p <= d`, `n` a unit vector.
#[derive(Clone, Copy)]
struct HalfPlane {
    nx: f64,
    ny: f64,
    d: f64,
}

impl Outline {
    /// The eight half planes of a frame: the photo's four edges moved in by the margin, then the crop
    /// canvas's four. `None` for a shape or a canvas with nothing in it.
    fn half_planes(&self, margin_px: f64) -> Option<[HalfPlane; 8]> {
        let (w, h) = self.size;
        let finite = self.corners.iter().flatten().all(|v| v.is_finite());
        if !(finite && w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0) {
            return None;
        }
        let m = if margin_px.is_nan() {
            0.0
        } else {
            margin_px.clamp(0.0, 0.25 * w.min(h))
        };
        let c = &self.corners;
        let area: f64 = (0..4)
            .map(|k| c[k][0] * c[(k + 1) % 4][1] - c[(k + 1) % 4][0] * c[k][1])
            .sum();
        if area == 0.0 {
            return None;
        }
        let sign = if area < 0.0 { -1.0 } else { 1.0 };
        let plane = |nx: f64, ny: f64, d: f64| HalfPlane { nx, ny, d };
        let mut out = [
            plane(0.0, 0.0, 0.0),
            plane(0.0, 0.0, 0.0),
            plane(0.0, 0.0, 0.0),
            plane(0.0, 0.0, 0.0),
            plane(-1.0, 0.0, 0.0),
            plane(1.0, 0.0, w),
            plane(0.0, -1.0, 0.0),
            plane(0.0, 1.0, h),
        ];
        for k in 0..4 {
            let (a, b) = (c[k], c[(k + 1) % 4]);
            let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
            let len = (ex * ex + ey * ey).sqrt();
            if len <= 0.0 {
                return None;
            }
            let (nx, ny) = (sign * ey / len, -sign * ex / len);
            out[k] = plane(nx, ny, nx * a[0] + ny * a[1] - m);
        }
        Some(out)
    }
}

fn clamped(r: NormRect) -> NormRect {
    let unit = |v: f64| if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
    let (x, y) = (unit(r.x), unit(r.y));
    NormRect {
        x,
        y,
        width: unit(r.width).min(1.0 - x),
        height: unit(r.height).min(1.0 - y),
    }
}

/// `rect` (a frame as fractions of the crop canvas) shrunk about its own centre, keeping its shape in
/// pixels, by as little as puts it inside the outline (at least `margin_px` from the photo's edge) and the
/// crop canvas. A frame whose centre is outside becomes the frame of its shape that fills the canvas,
/// centred and shrunk the same way, and where even the canvas's centre is outside, the largest of its
/// shape ([`largest_in_outline`]). The rule of [`fit_inside`](super::geometry::fit_inside), which stays
/// what a photo without a correction uses, for a four-sided photo.
#[must_use]
pub fn fit_in_outline(rect: NormRect, outline: &Outline, margin_px: f64) -> NormRect {
    let rect = clamped(rect);
    let Some(planes) = outline.half_planes(margin_px) else {
        return rect;
    };
    if rect.width <= 0.0 || rect.height <= 0.0 {
        return rect;
    }
    let (w, h) = outline.size;
    let scale = |cx: f64, cy: f64, a: f64, b: f64| -> Option<f64> {
        let mut s: f64 = 1.0;
        for (k, p) in planes.iter().enumerate() {
            let room = p.d - (p.nx * cx + p.ny * cy);
            // The centre must be inside the photo; it is on the canvas already.
            if k < 4 && room < 0.0 {
                return None;
            }
            let reach = p.nx.abs() * a + p.ny.abs() * b;
            if reach > 0.0 {
                s = s.min(room / reach);
            }
        }
        Some(s.max(0.0))
    };
    let frame = |cx: f64, cy: f64, a: f64, b: f64, s: f64| {
        clamped(NormRect {
            x: (cx - s * a) / w,
            y: (cy - s * b) / h,
            width: 2.0 * s * a / w,
            height: 2.0 * s * b / h,
        })
    };
    let (a, b) = (0.5 * rect.width * w, 0.5 * rect.height * h);
    let (cx, cy) = (
        (rect.x + 0.5 * rect.width) * w,
        (rect.y + 0.5 * rect.height) * h,
    );
    if let Some(s) = scale(cx, cy, a, b) {
        // A hair under 1 is the rounding of a frame that fits exactly.
        return if s >= 1.0 - 1e-12 {
            rect
        } else {
            frame(cx, cy, a, b, s)
        };
    }
    let ratio = a / b;
    let (a, b) = if ratio >= w / h {
        (0.5 * w, 0.5 * w / ratio)
    } else {
        (0.5 * h * ratio, 0.5 * h)
    };
    match scale(0.5 * w, 0.5 * h, a, b) {
        Some(s) => frame(0.5 * w, 0.5 * h, a, b, s),
        None => largest_in_outline(ratio, outline, margin_px),
    }
}

/// The largest frame of `aspect` (width over height, in pixels) inside the outline (at least `margin_px`
/// from the photo's edge) and the crop canvas, as fractions of the canvas. Three unknowns (the centre and
/// half the height) and eight edges: every triple of edges is tried. Where several frames are equally
/// large (the frame can slide), the middle one. An aspect that is not a positive number is the canvas's;
/// an outline with nothing inside gives an empty frame at the centre.
#[must_use]
pub fn largest_in_outline(aspect: f64, outline: &Outline, margin_px: f64) -> NormRect {
    let empty = NormRect {
        x: 0.5,
        y: 0.5,
        width: 0.0,
        height: 0.0,
    };
    let Some(planes) = outline.half_planes(margin_px) else {
        return empty;
    };
    let (w, h) = outline.size;
    let r = if aspect.is_finite() && aspect > 0.0 {
        aspect.clamp(1e-3, 1e3)
    } else {
        w / h
    };
    // g . (cx, cy, k) <= d, k half the frame's height.
    let g = planes.map(|p| [p.nx, p.ny, p.nx.abs() * r + p.ny.abs()]);
    let tolerance = 1e-9 * w.max(h);
    let det3 = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
        a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
    };
    let mut found: Vec<[f64; 3]> = Vec::new();
    for i in 0..8 {
        for j in i + 1..8 {
            for k in j + 1..8 {
                let rows = [g[i], g[j], g[k]];
                let det = det3(rows[0], rows[1], rows[2]);
                if det.abs() < 1e-9 {
                    continue;
                }
                let d = [planes[i].d, planes[j].d, planes[k].d];
                let s: [f64; 3] = std::array::from_fn(|column| {
                    let m: [[f64; 3]; 3] = std::array::from_fn(|row| {
                        let mut v = rows[row];
                        v[column] = d[row];
                        v
                    });
                    det3(m[0], m[1], m[2]) / det
                });
                let feasible = s[2] >= 0.0
                    && g.iter()
                        .zip(&planes)
                        .all(|(g, p)| g[0] * s[0] + g[1] * s[1] + g[2] * s[2] <= p.d + tolerance);
                if feasible {
                    found.push(s);
                }
            }
        }
    }
    let best = found.iter().map(|s| s[2]).fold(0.0, f64::max);
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for s in found.iter().filter(|s| s[2] >= best - tolerance) {
        for k in 0..2 {
            lo[k] = lo[k].min(s[k]);
            hi[k] = hi[k].max(s[k]);
        }
    }
    if !(lo[0].is_finite() && lo[1].is_finite()) {
        return empty;
    }
    let (cx, cy) = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]));
    clamped(NormRect {
        x: (cx - best * r) / w,
        y: (cy - best) / h,
        width: 2.0 * best * r / w,
        height: 2.0 * best / h,
    })
}

// ---------------------------------------------------------------------------------------------
// Lines to angles
// ---------------------------------------------------------------------------------------------

/// What a drawn line should become.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LineKind {
    /// Upright.
    Vertical,
    /// Level.
    Level,
}

/// A line drawn along an edge: its kind and two points as fractions of the photo as the camera oriented
/// it, after the lens corrections (the space of `white_pick`). The kind is meant on the canvas, as the
/// person sees the photo.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuideLine {
    /// Upright or level.
    pub kind: LineKind,
    /// One end.
    pub from: [f64; 2],
    /// The other end.
    pub to: [f64; 2],
}

/// What the lines set the sliders to (degrees, at Amount 100).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolvedAngles {
    /// Vertical.
    pub vertical_deg: f64,
    /// Horizontal.
    pub horizontal_deg: f64,
    /// Straighten.
    pub straighten_deg: f64,
    /// A limit was reached (a slider's range, or the limits of `docs/40` section 2.5): Vertical and
    /// Horizontal are where they stop, and the lines are not all upright and level.
    pub limited: bool,
}

/// Why lines cannot be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LineError {
    /// None, more than four, or more than two of a kind.
    #[error("draw one to four lines, at most two of each kind")]
    Count,
    /// A line has no length, or an end that is not a point.
    #[error("this line is too short; draw a longer one")]
    TooShort,
    /// Two lines of a kind, or their extensions, meet inside the photo.
    #[error("These two lines cross. Draw them along edges that run the same way.")]
    Crossing,
}

/// A line in canvas pixels.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CanvasLine {
    pub(crate) kind: LineKind,
    pub(crate) from: (f64, f64),
    pub(crate) to: (f64, f64),
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// The angles that make `lines` upright and level, or as nearly as they can be (`docs/40` section 2.3), by
/// `minimise` from all angles at 0, with a pull towards zero. An angle the mix of lines does not set stays at 0: one
/// line solves Straighten only, two vertical lines Vertical and Straighten, two level lines Horizontal and
/// Straighten, any mix of both kinds all three. Where Vertical or Horizontal stops at a limit, they are
/// held there and Straighten is solved once more. The Aspect does not enter the angles (it is applied after
/// them), only the limits.
pub(crate) fn solve(
    lines: &[CanvasLine],
    canvas: (f64, f64),
    focal_diagonals: f64,
    aspect: f64,
) -> Result<SolvedAngles, LineError> {
    let count = |k: LineKind| lines.iter().filter(|l| l.kind == k).count();
    let (verticals, levels) = (count(LineKind::Vertical), count(LineKind::Level));
    if lines.is_empty() || verticals > 2 || levels > 2 {
        return Err(LineError::Count);
    }
    let (w, h) = canvas;
    let diagonal = w.hypot(h);
    for l in lines {
        let len = (l.to.0 - l.from.0).hypot(l.to.1 - l.from.1);
        // A length that is not a number fails the test too.
        if !len.is_finite() || len <= MIN_LINE * diagonal {
            return Err(LineError::TooShort);
        }
    }
    for (i, a) in lines.iter().enumerate() {
        for b in lines[i + 1..].iter().filter(|b| b.kind == a.kind) {
            let line = |l: &CanvasLine| cross([l.from.0, l.from.1, 1.0], [l.to.0, l.to.1, 1.0]);
            let [x, y, z] = cross(line(a), line(b));
            if z != 0.0 {
                let (px, py) = (x / z, y / z);
                if (0.0..=w).contains(&px) && (0.0..=h).contains(&py) {
                    return Err(LineError::Crossing);
                }
            }
        }
    }

    let focal = Correction::new(0.0, 0.0, 100.0, 0.0, focal_diagonals).focal_diagonals;
    let f = focal * diagonal;
    let normals: Vec<(LineKind, [f64; 3])> = lines
        .iter()
        .map(|l| {
            let ray = |(x, y): (f64, f64)| [(x - 0.5 * w) / f, (y - 0.5 * h) / f, 1.0];
            let n = cross(ray(l.from), ray(l.to));
            let len = norm(n);
            (l.kind, n.map(|v| v / len))
        })
        .collect();
    // One line says nothing about Vertical and Horizontal.
    let free = [
        lines.len() > 1 && verticals > 0,
        lines.len() > 1 && levels > 0,
        true,
    ];
    let range = [MAX_ANGLE_DEG, MAX_ANGLE_DEG, MAX_STRAIGHTEN_DEG].map(f64::to_radians);
    let (mut x, mut limited) = minimise(&normals, free, range, &|x| x);

    // Vertical and Horizontal within the limits of the picture; the solve has kept them on their sliders.
    let mut angles = [x[0].to_degrees(), x[1].to_degrees()];
    let plan = Correction::new(angles[0], angles[1], 100.0, aspect, focal).plan(canvas);
    if let Some(p) = plan.filter(|p| p.limited) {
        limited = true;
        // Vertical and Horizontal stop where they meet the limits, and Straighten is solved again. Should the
        // lines be better off short of there (never worse than with no correction), they stop short.
        let stop = [p.vertical_deg.to_radians(), p.horizontal_deg.to_radians()];
        let along = |y: [f64; 3]| [y[0] * stop[0], y[0] * stop[1], y[2]];
        let y = minimise(&normals, [true, false, true], [1.0, 0.0, range[2]], &along).0;
        x = along(y);
        angles = [x[0].to_degrees(), x[1].to_degrees()];
    }
    Ok(SolvedAngles {
        vertical_deg: angles[0],
        horizontal_deg: angles[1],
        straighten_deg: x[2]
            .to_degrees()
            .clamp(-MAX_STRAIGHTEN_DEG, MAX_STRAIGHTEN_DEG),
        limited,
    })
}

/// The unknowns `x`, from 0, moving those that are `free`, each kept within `+-range`, that bring the
/// residual of every line normal towards zero under `Rz(roll) . Rx(v) . Ry(h)`, `(v, h, roll) = angles(x)`
/// in radians: a damped Newton's method that takes a step only when the cost falls (so the point it ends on is
/// the best it has seen, and never worse than where it started), a fixed number of times. An unknown that
/// stands at the end of its range and would go further is held there while the others move; the flag says
/// that the answer has such a one.
fn minimise(
    normals: &[(LineKind, [f64; 3])],
    free: [bool; 3],
    range: [f64; 3],
    angles: &dyn Fn([f64; 3]) -> [f64; 3],
) -> ([f64; 3], bool) {
    // One residual per line, then the pull.
    let residuals = |x: [f64; 3]| -> [f64; 7] {
        let a = angles(x);
        let r = rotation(a[0], a[1]);
        let (s, c) = a[2].sin_cos();
        let mut out = [0.0; 7];
        for (slot, (kind, n)) in out.iter_mut().zip(normals) {
            let t = r.map(|row| row[0] * n[0] + row[1] * n[1] + row[2] * n[2]);
            *slot = match kind {
                LineKind::Vertical => s * t[0] + c * t[1],
                LineKind::Level => c * t[0] - s * t[1],
            };
        }
        for k in 0..3 {
            out[4 + k] = SOLVE_PULL.sqrt() * a[k];
        }
        out
    };
    let cost = |r: &[f64; 7]| r.iter().map(|v| v * v).sum::<f64>();
    let dot = |a: &[f64; 7], b: &[f64; 7]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    // `J^T r`, half the gradient of the cost.
    let gradient = |x: [f64; 3]| -> [f64; 3] {
        let r = residuals(x);
        std::array::from_fn(|k| {
            if !free[k] {
                return 0.0;
            }
            let step = 1e-6;
            let (mut a, mut b) = (x, x);
            a[k] += step;
            b[k] -= step;
            let (ra, rb) = (residuals(a), residuals(b));
            let column: [f64; 7] = std::array::from_fn(|i| (ra[i] - rb[i]) / (2.0 * step));
            dot(&column, &r)
        })
    };
    // An unknown at the end of its range that the cost would push further.
    let pinned = |x: [f64; 3], g: [f64; 3]| -> [bool; 3] {
        std::array::from_fn(|k| free[k] && x[k].abs() >= range[k] && g[k] * x[k] < 0.0)
    };
    let descend = |mut x: [f64; 3]| {
        let mut best = cost(&residuals(x));
        let mut damping = 1e-3;
        for _ in 0..SOLVE_STEPS {
            if damping >= 1e12 {
                break;
            }
            let g = gradient(x);
            let held = pinned(x, g);
            let moving: [bool; 3] = std::array::from_fn(|k| free[k] && !held[k]);
            // Newton's step, with the whole curvature: lines that contradict each other leave large residuals,
            // and Gauss-Newton alone then creeps along the valley between them.
            let columns: [[f64; 3]; 3] = std::array::from_fn(|k| {
                if !moving[k] {
                    return [0.0; 3];
                }
                let step = 1e-5;
                let (mut a, mut b) = (x, x);
                a[k] += step;
                b[k] -= step;
                let (ga, gb) = (gradient(a), gradient(b));
                std::array::from_fn(|i| (ga[i] - gb[i]) / (2.0 * step))
            });
            let curvature: [[f64; 3]; 3] = std::array::from_fn(|i| {
                std::array::from_fn(|j| match (moving[i] && moving[j], i == j) {
                    (true, true) => columns[i][i] + damping,
                    (true, false) => 0.5 * (columns[i][j] + columns[j][i]),
                    (false, true) => 1.0,
                    (false, false) => 0.0,
                })
            });
            // A step from a curvature that is not positive definite need not go downhill: damp it more.
            let [a, b, c] = curvature;
            let minor = a[0] * b[1] - a[1] * b[0];
            let det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]);
            let inverse = (a[0] > 0.0 && minor > 0.0 && det > 0.0)
                .then(|| Projective { m: curvature }.inverse())
                .flatten();
            let Some(inverse) = inverse else {
                damping = (damping * 10.0).min(1e12);
                continue;
            };
            let downhill: [f64; 3] = std::array::from_fn(|k| if moving[k] { -g[k] } else { 0.0 });
            let step = inverse
                .m
                .map(|row| row[0] * downhill[0] + row[1] * downhill[1] + row[2] * downhill[2]);
            // Short steps, so that the answer is the one nearest to no correction and not one a long step
            // happens to land in.
            let longest = step.iter().fold(0.0f64, |m, s| m.max(s.abs()));
            let step = step.map(|s| s * (MAX_STEP / longest.max(MAX_STEP)));
            let next: [f64; 3] =
                std::array::from_fn(|k| (x[k] + step[k]).clamp(-range[k], range[k]));
            let value = cost(&residuals(next));
            // A cost that is not a number fails the comparison.
            if value < best {
                (x, best) = (next, value);
                damping = (damping * 0.1).max(1e-9);
            } else {
                damping = (damping * 10.0).min(1e12);
            }
        }
        (x, best)
    };
    // From no correction and from eight starts about it: a single descent can run into the end of a range
    // beside a far better answer (at long focal lengths Vertical and Horizontal only act together). The
    // lowest cost wins, which among answers that meet the lines is the smallest angles; a tie goes to the
    // earlier start.
    let (mut x, mut best) = descend([0.0; 3]);
    for (i, j) in [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ] {
        let start = [
            if free[0] {
                f64::from(i) * START * range[0]
            } else {
                0.0
            },
            if free[1] {
                f64::from(j) * START * range[1]
            } else {
                0.0
            },
            0.0,
        ];
        let (other, value) = descend(start);
        if value < best {
            (x, best) = (other, value);
        }
    }
    (x, pinned(x, gradient(x)).contains(&true))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_focal_length_comes_from_the_best_the_file_says() {
        let f = equivalent_focal;
        assert_eq!(f(Some(36), Some(24.0), Some(23.5), Some(1.5), None), 36.0);
        // A 23.5 mm wide 3:2 sensor has a crop factor of 1.53.
        let from_width = f(None, Some(24.0), Some(23.5), Some(2.0), None);
        assert!((from_width - 24.0 * 43.27 / (23.5 * 13f64.sqrt() / 3.0)).abs() < 1e-9);
        assert!((from_width - 36.8).abs() < 0.1, "{from_width}");
        assert_eq!(f(Some(0), Some(24.0), None, Some(1.5), None), 36.0);
        // A manual lens, a file without a sensor, nonsense.
        assert_eq!(f(None, None, Some(35.7), None, None), 35.0);
        assert_eq!(f(None, Some(24.0), None, None, None), 35.0);
        assert_eq!(f(Some(60000), Some(0.0), None, Some(1.5), None), 35.0);
        assert_eq!(
            f(None, Some(f64::NAN), Some(f64::NAN), Some(-1.0), None),
            35.0
        );
    }

    /// The order of `docs/40` section 2.2: the file's 35 mm value, the registry's width or a crop factor,
    /// the sensor's size from the `FocalPlane` tags, 35 mm.
    #[test]
    fn a_missing_35mm_value_is_made_from_what_the_file_says_of_its_sensor() {
        // A 23.4 x 15.6 mm sensor behind an 18.5 mm lens.
        let diagonal = Some(23.41_f64.hypot(15.61));
        let from_tags = equivalent_focal(None, Some(18.5), None, None, diagonal);
        assert!((from_tags - 28.45).abs() < 0.05, "{from_tags}");
        assert_eq!(
            equivalent_focal(Some(28), Some(18.5), None, None, diagonal),
            28.0
        );
        let width = equivalent_focal(None, Some(18.5), Some(36.0), None, diagonal);
        assert!((width - 18.5).abs() < 0.01, "{width}");
        assert_eq!(
            equivalent_focal(None, Some(18.5), None, Some(2.0), diagonal),
            37.0
        );
        for none in [None, Some(0.0), Some(f64::NAN)] {
            assert_eq!(
                equivalent_focal(None, Some(18.5), None, None, none),
                DEFAULT_FOCAL_35MM
            );
        }
        // No focal length, or a product no lens has.
        assert_eq!(
            equivalent_focal(None, None, None, None, diagonal),
            DEFAULT_FOCAL_35MM
        );
        assert_eq!(
            equivalent_focal(None, Some(9000.0), None, None, diagonal),
            DEFAULT_FOCAL_35MM
        );
    }
}
