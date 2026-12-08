//! The surface planes of the Relight node on the CPU reference (`docs/36-relight.md` sections 3.1 to 3.7):
//! from a surface model's output (normals, points, a validity mask and the focal length) to the quantised planes
//! `nx`, `ny` and `rho`, the sky plane and `f~`, with the rules that make them (`SURFACE_RULES_VERSION`), the hook
//! of the face prior, the planes' keys, and the refined planes' rules (the raster pass of `docs/36` section 3.6).
//!
//! # The planes
//!
//! Every plane is a grid of u16 codes, **in the convention of the raster pass** ([`crate::mask_raster`]): the plane's
//! value is `code / 65535`, so the planes go through resampling and the guided filter as any mask plane does.
//!
//! | Plane | Holds | Code |
//! |---|---|---|
//! | `nx`, `ny` | the normal's x and y (x right, y down) | `32768 + round(32767 n)`: 32768 is exactly 0 |
//! | `rho` | the depth over the median depth | `32768 + round(32767 log2(rho) / 6)`: 32768 is exactly 1, the ends are 1/64 and 64 |
//! | `sky` | 1 where the model has no surface (the sky and what it cannot place) | 0 or 65535 on the grid |
//! | `v` (Fill only, `crate::relight_occlusion`) | the visibility | `quantise(v)` |
//!
//! `nz` is not stored: it is `sqrt(1 - nx^2 - ny^2)` (a normal faces the camera or is square to it).
//!
//! # The unit
//!
//! A place is `P = rho (a, b, -f~)`: `(a, b)` is the pixel's place in long edges of the picture from the centre of the
//! frame, `f~` the focal length in long edges and `rho` the depth over the median depth of the valid pixels. A point at the
//! median distance has `(x, y) = (a, b)`. The model's metric scale cancels in `rho`.

use std::sync::Arc;

use rayon::prelude::*;

use crate::mask_raster::{
    CpuPlanes, PLANE_ONE, RasterRow, RasterSet, RasterSource, SourcePlane, quantise,
};

/// The version of the rules that make the planes from a model's output: the median's rank, the codes, the sky and invalid
/// rules, the conversion of the axes and the face blend. It is part of the surface's key (`docs/36` section 3.7); a change of
/// any of them moves it (and `PIPELINE_VERSION` by a patch step, section 8).
///
/// * 1: the planes of RL-05 (no face prior).
/// * 2: the face prior of RL-11 (`docs/36` section 3.4): the mesh normals blended into skin by [`FACE_BLEND_WEIGHT`], and the
///   eyes' and mouth's reduction carried in the sky plane.
pub const SURFACE_RULES_VERSION: u32 = 2;

/// Where the sky plane counts as sky for the geometry (the visibility pass, a handle's place): above this. A plane value is
/// 0 on a surface, 1 on the sky and the pixels the model cannot place, and `1 - EYE_MOUTH_LIGHT_SHARE` at most on the eyes and the
/// inside of a mouth, which the light map reads as the factor `1 - sky` (`docs/36` section 3.4): those are surfaces still.
pub const SKY_SOLID: f64 = 0.9;

/// The centre of a signed code: exactly 0 for a normal's component and exactly 1 for `rho`.
pub const CODE_ZERO: u16 = 32768;

/// The codes per unit of a normal's component, and per six stops of `rho`.
pub const CODE_SCALE: f64 = 32767.0;

/// `rho` is held between `2^-6` and `2^6` (a point farther than 64 or nearer than 1/64 of the median is held at the end).
pub const RHO_LOG2_LIMIT: f64 = 6.0;

/// The weight of the face mesh's normal where the skin mask is 1 (`docs/36` section 3.4, *starting*).
pub const FACE_BLEND_WEIGHT: f64 = 0.5;

/// The share of the light eyes and the inside of a mouth keep at most (`docs/36` section 3.4, *starting*).
pub const EYE_MOUTH_LIGHT_SHARE: f64 = 0.2;

/// Refine edges for the planes: the fixed 0.5 of `docs/36` section 3.6 (a radius of 0.4 % of the long edge, `eps` 3.2e-4).
pub const REFINE: f64 = 0.5;

/// The Input's fields that depend on its exposure alone, and so are left out of the surface's key (`docs/36` section 3.7):
/// the network's picture is made exposure-normalised, so the same photo gives the same surface whatever these say.
///
/// * `input.exposure`, the setting (Auto or an absolute value), and
/// * `estimates.color.ev_auto`, the automatic exposure that the setting resolves against.
///
/// Every other field of the Input's colour (Kelvin and tint, the white pick, the range, the camera profile, the noise model,
/// the decode options, sharpening and noise reduction) is in the key. Crop, orientation and lens character are stripped
/// from the picture the network reads and from the key alike.
pub const EXPOSURE_ONLY_INPUT_FIELDS: [&str; 2] = ["input.exposure", "estimates.color.ev_auto"];

/// Why a surface could not be made.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SurfaceError {
    /// The model's grid is empty or an array does not hold one value per pixel.
    #[error("the surface model's output has {got} values for a grid of {width} x {height} pixels")]
    BadGrid {
        /// Values supplied by the array that is wrong.
        got: usize,
        /// Grid width in pixels.
        width: usize,
        /// Grid height in pixels.
        height: usize,
    },
    /// The focal length is not a positive finite number.
    #[error("the surface model's focal length is not a positive number")]
    BadIntrinsics,
    /// The face raster is not of the grid's size.
    #[error("the face raster is {got:?} pixels and the surface grid {want:?}")]
    BadFaces {
        /// The raster's size.
        got: (usize, usize),
        /// The grid's size.
        want: (usize, usize),
    },
    /// The run was cancelled.
    #[error("the surface run was cancelled")]
    Cancelled,
    /// The model failed, with its sentence.
    #[error("{0}")]
    Model(String),
}

/// What a surface model gives for a picture, on its own grid, in the model's own axes and scale
/// (`docs/36` section 3.2): the authors' OpenCV camera axes, x right, y down, z forward, a normal facing the camera having
/// a negative z.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelOutput {
    /// Grid width in pixels.
    pub width: usize,
    /// Grid height in pixels.
    pub height: usize,
    /// The normals, row-major, in the model's axes (z forward).
    pub normals: Vec<[f32; 3]>,
    /// The camera-space points, row-major, in the model's axes and in its own scale (z forward: the depth).
    pub points: Vec<[f32; 3]>,
    /// The validity mask in 0 to 1 (0 for the sky and what the model cannot place), row-major.
    pub mask: Vec<f32>,
    /// The focal length in pixels of the grid (the intrinsics the model's points solve to).
    pub focal_px: f64,
}

impl ModelOutput {
    fn check(&self) -> Result<(), SurfaceError> {
        let n = self.width.checked_mul(self.height).unwrap_or(0);
        for got in [self.normals.len(), self.points.len(), self.mask.len()] {
            if n == 0 || got != n {
                return Err(SurfaceError::BadGrid {
                    got,
                    width: self.width,
                    height: self.height,
                });
            }
        }
        if !(self.focal_px.is_finite() && self.focal_px > 0.0) {
            return Err(SurfaceError::BadIntrinsics);
        }
        Ok(())
    }

    /// Whether pixel `i` is a surface: the mask keeps it, and its normal and point are finite numbers with a positive depth.
    fn is_valid(&self, i: usize) -> bool {
        let p = self.points[i];
        let n = self.normals[i];
        self.mask[i] >= 0.5
            && p.iter().all(|v| v.is_finite())
            && p[2] > 0.0
            && n.iter().all(|v| v.is_finite())
    }
}

/// The picture a surface model reads: the Input's exposure-normalised neutral picture, 8 bits, `[y][x][rgb]`.
#[derive(Debug, Clone, Copy)]
pub struct SurfacePicture<'a> {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// The samples, three a pixel.
    pub rgb: &'a [u8],
}

/// A surface model: MoGe-2 in the product (`ym_ml::normal`, RL-B2) and an analytic stand-in in tests
/// (`SurfaceModel::fake`, [`crate::relight_scene`]).
pub trait SurfaceModel: Send + Sync {
    /// Names the weights in the surface's key (their SHA-256, or the fake's name).
    fn weights_id(&self) -> String;

    /// Runs the model. `cancelled` is asked between blocks of work; a model that sees `true` answers
    /// [`SurfaceError::Cancelled`].
    ///
    /// # Errors
    ///
    /// The model's own failure.
    fn run(
        &self,
        picture: &SurfacePicture<'_>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<ModelOutput, SurfaceError>;
}

/// The face prior's hook (`docs/36` section 3.4), on the surface grid: RL-11 rasterises the face mesh into it. Where `skin` is
/// 0 the model's normal stays.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceRaster {
    /// Grid width in pixels.
    pub width: usize,
    /// Grid height in pixels.
    pub height: usize,
    /// The mesh's normal in the planes' axes (x right, y down, z toward the camera), row-major; a zero vector where there is no face.
    pub normal: Vec<[f32; 3]>,
    /// The soft SkinWithoutEars mask in 0 to 1, row-major.
    pub skin: Vec<f32>,
    /// The soft mask of the eyes and the inside of the mouth in 0 to 1, row-major (`docs/36` section 3.4 step 3): the light there
    /// is scaled by [`eyes_mouth_scale`], carried in the sky plane.
    pub part: Vec<f32>,
}

/// The factor eyes and the inside of a mouth scale the light by: `1 - (1 - EYE_MOUTH_LIGHT_SHARE) part`, with `part` the
/// soft mask of those parts in 0 to 1 (`docs/36` section 3.4).
#[must_use]
pub fn eyes_mouth_scale(part: f64) -> f64 {
    1.0 - (1.0 - EYE_MOUTH_LIGHT_SHARE) * part.clamp(0.0, 1.0)
}

// ---- the codes ------------------------------------------------------------------------------

/// The code of a signed value in `[-1, 1]` (a normal's component); the value is held to the range, NaN is 0.
#[must_use]
pub fn encode_signed(x: f64) -> u16 {
    if x.is_nan() {
        return CODE_ZERO;
    }
    // In 1..=65535: the cast cannot wrap.
    (f64::from(CODE_ZERO) + (x.clamp(-1.0, 1.0) * CODE_SCALE).round()) as u16
}

/// The value of a signed code, in `[-1, 1]`.
#[must_use]
pub fn decode_signed(code: u16) -> f64 {
    ((f64::from(code) - f64::from(CODE_ZERO)) / CODE_SCALE).max(-1.0)
}

/// The code of `rho`: `32768 + round(32767 log2(rho) / 6)`, held between 1/64 and 64. A depth that is 0 or negative is held at
/// the near end and NaN reads as 1.
#[must_use]
pub fn encode_rho(rho: f64) -> u16 {
    if rho.is_nan() {
        return CODE_ZERO;
    }
    let l = if rho > 0.0 {
        rho.log2().clamp(-RHO_LOG2_LIMIT, RHO_LOG2_LIMIT)
    } else {
        -RHO_LOG2_LIMIT
    };
    (f64::from(CODE_ZERO) + (l / RHO_LOG2_LIMIT * CODE_SCALE).round()) as u16
}

/// The value of a `rho` code.
#[must_use]
pub fn decode_rho(code: u16) -> f64 {
    ((f64::from(code) - f64::from(CODE_ZERO)) / CODE_SCALE * RHO_LOG2_LIMIT)
        .max(-RHO_LOG2_LIMIT)
        .exp2()
}

/// The unit normal of two codes: `nz` is rebuilt, and a pair outside the unit circle (the guided filter can make one) is scaled
/// back onto it first.
#[must_use]
pub fn normal_of(nx: u16, ny: u16) -> [f64; 3] {
    let (x, y) = (decode_signed(nx), decode_signed(ny));
    let s = x * x + y * y;
    if s > 1.0 {
        let k = s.sqrt().recip();
        return [x * k, y * k, 0.0];
    }
    [x, y, (1.0 - s).sqrt()]
}

// ---- the frame -------------------------------------------------------------------------------

/// Where the pixels of a plane are in the picture, in long edges from the centre of the frame (`docs/36` section 3.2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frame {
    /// The place of the centre of pixel `(0, 0)`: `a`, along x.
    pub a0: f64,
    /// The place of the centre of pixel `(0, 0)`: `b`, along y.
    pub b0: f64,
    /// Long edges of the picture to a pixel.
    pub step: f64,
}

impl Frame {
    /// A plane that is the whole frame: `u` is its long side in pixels.
    #[must_use]
    pub fn whole(width: usize, height: usize) -> Self {
        let u = width.max(height).max(1) as f64;
        Self {
            a0: (0.5 - width as f64 / 2.0) / u,
            b0: (0.5 - height as f64 / 2.0) / u,
            step: 1.0 / u,
        }
    }

    /// The place `(a, b)` of the centre of pixel `(x, y)`; `x` and `y` may be fractions (a point between pixels).
    #[must_use]
    pub fn place(&self, x: f64, y: f64) -> (f64, f64) {
        (self.a0 + x * self.step, self.b0 + y * self.step)
    }
}

// ---- a view of planes ----------------------------------------------------------------------------

/// The planes of a surface at one size, read by the light map ([`crate::relight`]) and the visibility pass
/// ([`crate::relight_occlusion`]): the grid's planes, or the refined planes of a render.
#[derive(Debug, Clone, Copy)]
pub struct PlaneView<'a> {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// The `nx` plane's codes.
    pub nx: &'a [u16],
    /// The `ny` plane's codes.
    pub ny: &'a [u16],
    /// The `rho` plane's codes.
    pub rho: &'a [u16],
    /// The sky plane's codes.
    pub sky: &'a [u16],
    /// The visibility plane's codes (Fill with Occlusion above 0), when there is one.
    pub vis: Option<&'a [u16]>,
    /// The focal length in long edges.
    pub f_tilde: f64,
    /// Where the pixels are.
    pub frame: Frame,
}

impl PlaneView<'_> {
    /// The unit normal of pixel `i`.
    #[must_use]
    pub fn normal(&self, i: usize) -> [f64; 3] {
        normal_of(self.nx[i], self.ny[i])
    }

    /// The value of the sky plane at pixel `i`, in 0 to 1.
    #[must_use]
    pub fn sky_at(&self, i: usize) -> f64 {
        f64::from(self.sky[i]) / PLANE_ONE
    }

    /// Whether pixel `i` is sky for the geometry: the plane is above [`SKY_SOLID`]. A pixel the face prior only dims (an eye, the
    /// inside of a mouth) is a surface.
    #[must_use]
    pub fn is_sky(&self, i: usize) -> bool {
        self.sky_at(i) > SKY_SOLID
    }

    /// The visibility at pixel `i` (1 where there is no plane).
    #[must_use]
    pub fn visibility_at(&self, i: usize) -> f64 {
        self.vis.map_or(1.0, |v| f64::from(v[i]) / PLANE_ONE)
    }

    /// The place `P` of pixel `(x, y)`: `rho (a, b, -f~)`.
    #[must_use]
    pub fn place(&self, x: usize, y: usize) -> [f64; 3] {
        let (a, b) = self.frame.place(x as f64, y as f64);
        let r = decode_rho(self.rho[y * self.width + x]);
        [r * a, r * b, -r * self.f_tilde]
    }

    /// The pixel a handle (a point of the frame, each way 0 to 1) is over.
    fn handle_pixel(&self, share: [f64; 2]) -> (usize, usize) {
        let pick = |s: f64, n: usize| ((s.clamp(0.0, 1.0) * n as f64).floor() as usize).min(n - 1);
        (pick(share[0], self.width), pick(share[1], self.height))
    }

    /// The place a handle (a point of the frame, each way 0 to 1) is at: the surface under it, or the median distance
    /// (`rho = 1`) where that pixel is sky or invalid (`docs/36` section 4.2).
    #[must_use]
    pub fn handle(&self, share: [f64; 2]) -> [f64; 3] {
        let (x, y) = self.handle_pixel(share);
        if self.is_sky(y * self.width + x) {
            let (a, b) = self.frame.place(x as f64, y as f64);
            return [a, b, -self.f_tilde];
        }
        self.place(x, y)
    }

    /// `rho`, the distance of the surface under a handle in units of the median distance (`Z / Z_med`, in `1/64` to `64`), or
    /// `None` where that pixel is sky or invalid. The page draws Reach and the beam at this depth (`docs/36` section 2.4); the
    /// light itself reads [`PlaneView::handle`].
    #[must_use]
    pub fn rho_at(&self, share: [f64; 2]) -> Option<f64> {
        let (x, y) = self.handle_pixel(share);
        let i = y * self.width + x;
        (!self.is_sky(i)).then(|| decode_rho(self.rho[i]))
    }

    /// The planes of a render, as the raster pass left them (`nx`, `ny`, `rho`, the sky and, for a Fill with Occlusion, `v`).
    ///
    /// # Panics
    ///
    /// When `planes` has fewer than four planes: a mistake of the caller.
    #[must_use]
    pub fn of_refined(planes: &CpuPlanes, f_tilde: f64, frame: Frame) -> PlaneView<'_> {
        assert!(
            planes.planes.len() >= 4,
            "the refined surface has four planes"
        );
        PlaneView {
            width: planes.width,
            height: planes.height,
            nx: &planes.planes[0],
            ny: &planes.planes[1],
            rho: &planes.planes[2],
            sky: &planes.planes[3],
            vis: planes.planes.get(4).map(Vec::as_slice),
            f_tilde,
            frame,
        }
    }
}

// ---- the planes on the grid --------------------------------------------------------------------------

/// The surface planes on the model's grid (`docs/36` sections 3.2 and 3.7): what the surface worker keeps in the photo's graph
/// under the surface's key, never on disk.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfacePlanes {
    /// What the planes were made from (the surface key's hash): the source planes of the raster pass carry it.
    pub key: u64,
    /// Grid width in pixels.
    pub width: usize,
    /// Grid height in pixels.
    pub height: usize,
    /// `nx`, as signed codes.
    pub nx: Vec<u16>,
    /// `ny`, as signed codes.
    pub ny: Vec<u16>,
    /// `rho`, as log2 codes.
    pub rho: Vec<u16>,
    /// The sky and invalid pixels: 65535 there, 0 elsewhere.
    pub sky: Vec<u16>,
    /// `f~`, the focal length in long edges of the grid.
    pub f_tilde: f64,
    /// The median depth, in the model's own scale (information; nothing reads it back).
    pub median_depth: f64,
    /// How many pixels the model placed.
    pub valid: usize,
}

impl SurfacePlanes {
    /// The planes from a model's output (`docs/36` section 3.2): the axes converted, the median depth taken over the valid pixels,
    /// the codes and the sky; with the face prior (`docs/36` section 3.4) when `faces` is given. `key` is the surface key's hash.
    ///
    /// The conversion: the normal's z is negated (the model's forward is our toward-the-camera); a normal of length 0 reads as
    /// `(0, 0, 1)` and one that points away from the camera is held square to it; `rho = Z / Z_med`, `Z_med` the lower
    /// median (the element of rank `(n - 1) / 2`) of the valid pixels' depths, 1 when there is none; an invalid pixel (the
    /// mask below 0.5, a value that is not finite, a depth that is not positive) is sky: the normal `(0, 0, 1)`, `rho = 1`.
    /// The result is the same for any number of threads.
    ///
    /// # Errors
    ///
    /// [`SurfaceError::BadGrid`] and [`SurfaceError::BadIntrinsics`] for output that cannot be read, [`SurfaceError::BadFaces`]
    /// for a face raster of another size.
    pub fn from_model(
        out: &ModelOutput,
        faces: Option<&FaceRaster>,
        key: u64,
    ) -> Result<Self, SurfaceError> {
        out.check()?;
        let (w, h) = (out.width, out.height);
        let n = w * h;
        if let Some(f) = faces
            && ((f.width, f.height) != (w, h)
                || f.normal.len() != n
                || f.skin.len() != n
                || f.part.len() != n)
        {
            return Err(SurfaceError::BadFaces {
                got: (f.width, f.height),
                want: (w, h),
            });
        }
        let valid: Vec<bool> = (0..n).into_par_iter().map(|i| out.is_valid(i)).collect();
        let mut depths: Vec<f64> = (0..n)
            .filter(|&i| valid[i])
            .map(|i| f64::from(out.points[i][2]))
            .collect();
        depths.par_sort_unstable_by(f64::total_cmp);
        let count = depths.len();
        let median = if count == 0 {
            1.0
        } else {
            depths[(count - 1) / 2]
        };
        let rows: Vec<[u16; 4]> = (0..n)
            .into_par_iter()
            .map(|i| {
                if !valid[i] {
                    return [CODE_ZERO, CODE_ZERO, CODE_ZERO, 65535];
                }
                let [mut x, mut y, mut z] = convert_normal(out.normals[i]);
                if let Some(f) = faces {
                    let w_f = FACE_BLEND_WEIGHT * f64::from(f.skin[i]).clamp(0.0, 1.0);
                    let m = f.normal[i].map(f64::from);
                    let len = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
                    if w_f > 0.0 && len.is_finite() && len > 1e-12 {
                        let b = [
                            (1.0 - w_f) * x + w_f * m[0] / len,
                            (1.0 - w_f) * y + w_f * m[1] / len,
                            (1.0 - w_f) * z + w_f * m[2] / len,
                        ];
                        let l = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
                        if l > 1e-12 {
                            (x, y, z) = (b[0] / l, b[1] / l, b[2] / l);
                        }
                    }
                }
                if z < 0.0 {
                    // Facing away from the camera: held square to it, on the unit circle.
                    let s = (x * x + y * y).sqrt();
                    if s > 0.0 {
                        (x, y) = (x / s, y / s);
                    }
                }
                // The eyes and the inside of a mouth keep `eyes_mouth_scale(part)` of the light: the light map reads `1 - sky`, so
                // the plane holds the rest. 0 where there is no face prior or no part, so no face is the model's bits.
                let sky = faces.map_or(0, |f| {
                    quantise(1.0 - eyes_mouth_scale(f64::from(f.part[i])))
                });
                [
                    encode_signed(x),
                    encode_signed(y),
                    encode_rho(f64::from(out.points[i][2]) / median),
                    sky,
                ]
            })
            .collect();
        let plane = |k: usize| rows.iter().map(|r| r[k]).collect::<Vec<u16>>();
        let u = w.max(h) as f64;
        Ok(Self {
            key,
            width: w,
            height: h,
            nx: plane(0),
            ny: plane(1),
            rho: plane(2),
            sky: plane(3),
            f_tilde: out.focal_px / u,
            median_depth: median,
            valid: count,
        })
    }

    /// The planes as a view, on the grid.
    #[must_use]
    pub fn view(&self) -> PlaneView<'_> {
        PlaneView {
            width: self.width,
            height: self.height,
            nx: &self.nx,
            ny: &self.ny,
            rho: &self.rho,
            sky: &self.sky,
            vis: None,
            f_tilde: self.f_tilde,
            frame: Frame::whole(self.width, self.height),
        }
    }

    /// The raster pass's rows for the planes: `nx`, `ny`, `rho` and the sky, then `visibility` (the codes of Fill's `v`, with the
    /// key it was made under) when there is one, each with Refine edges at the fixed [`REFINE`] and no Grow or Feather
    /// (`docs/36` section 3.6). The pass is `RasterSet::planes` with the Input's luma as the guide; RL-07 wires it to the render.
    #[must_use]
    pub fn raster_set(&self, visibility: Option<(u64, &[u16])>) -> RasterSet {
        let source = |key: u64, data: &[u16]| {
            RasterSource::Plane(Arc::new(SourcePlane {
                key,
                width: self.width,
                height: self.height,
                data: data.to_vec(),
            }))
        };
        let row = |source: RasterSource| RasterRow {
            source,
            grow: 0.0,
            feather: 0.0,
            refine: REFINE,
        };
        let mut rows = vec![
            row(source(plane_key(self.key, 0), &self.nx)),
            row(source(plane_key(self.key, 1), &self.ny)),
            row(source(plane_key(self.key, 2), &self.rho)),
            row(source(plane_key(self.key, 3), &self.sky)),
        ];
        if let Some((key, v)) = visibility {
            rows.push(row(source(key, v)));
        }
        RasterSet { rows }
    }
}

/// The normal of the model's axes in ours (z toward the camera), unit length, `(0, 0, 1)` for a vector of length 0 or one that
/// is not a number.
fn convert_normal(n: [f32; 3]) -> [f64; 3] {
    let v = [f64::from(n[0]), f64::from(n[1]), -f64::from(n[2])];
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len.is_finite() && len > 1e-12 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

// ---- keys -----------------------------------------------------------------------------------------

/// The FNV-1a of a key's text (the hash the planes' source keys are made from).
#[must_use]
pub fn fnv1a(text: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in text.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The text of the surface's key (`docs/36` section 3.7): `picture_key` names the file, the raw group's numbers and the Input's
/// colour **with the exposure left out** ([`EXPOSURE_ONLY_INPUT_FIELDS`]) and with crop, orientation and lens character
/// stripped; `faces_key` the face worker's key when the face prior is on; `weights_id` the model's weights. A different photo,
/// Kelvin, tint, range, sharpening, noise reduction, decode option, camera profile or weights file gives different text; the
/// Input's exposure, a light's value, a mask, the trims, the grade, the look, the crop and the lens sliders do not.
#[must_use]
pub fn surface_key_text(picture_key: &str, faces_key: Option<&str>, weights_id: &str) -> String {
    format!(
        "{picture_key}|surface|{weights_id}|faces:{}|r{SURFACE_RULES_VERSION}",
        faces_key.unwrap_or("-")
    )
}

/// The text of the visibility plane's key: the surface's key and the Radius (a Fill's, 0 to 100).
#[must_use]
pub fn visibility_key_text(surface_key: &str, radius: f64) -> String {
    format!("{surface_key}|visibility|radius:{radius:?}")
}

/// The key of plane `index` of a surface (`0` `nx`, `1` `ny`, `2` `rho`, `3` sky), made from the surface key's hash.
#[must_use]
pub fn plane_key(surface_key: u64, index: u8) -> u64 {
    fnv1a(&format!("{surface_key:016x}|plane|{index}"))
}

// ---- the refined planes -----------------------------------------------------------------------------

/// A pixel's refined normal from the raster pass's codes: `nx` and `ny` scaled back to the unit circle when the filter took them
/// outside it, `nz` rebuilt as `sqrt(1 - nx^2 - ny^2)` (`docs/36` section 3.6). The same as [`normal_of`].
#[must_use]
pub fn refined_normal(nx: u16, ny: u16) -> [f64; 3] {
    normal_of(nx, ny)
}

/// A refined visibility plane's code: `v` held to 0 to 1 and quantised as every plane is.
#[must_use]
pub fn visibility_code(v: f64) -> u16 {
    quantise(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_codes_are_exact_at_the_centre_and_round_trip() {
        assert_eq!(encode_signed(0.0), CODE_ZERO);
        assert_eq!(decode_signed(CODE_ZERO), 0.0);
        assert_eq!(decode_signed(encode_signed(1.0)), 1.0);
        assert_eq!(decode_signed(encode_signed(-1.0)), -1.0);
        assert_eq!(encode_rho(1.0), CODE_ZERO);
        assert_eq!(decode_rho(CODE_ZERO), 1.0);
        assert_eq!(encode_rho(64.0), 65535);
        assert_eq!(encode_rho(1.0 / 64.0), 1);
        assert_eq!(encode_rho(1e9), 65535);
        assert_eq!(encode_rho(-3.0), 1);
        assert_eq!(encode_rho(f64::NAN), CODE_ZERO);
        for k in 0..=200 {
            let x = -1.0 + 0.01 * f64::from(k);
            assert!((decode_signed(encode_signed(x)) - x).abs() <= 0.5 / CODE_SCALE + 1e-15);
            let r = 0.05 * (1.0 + f64::from(k) * 0.3);
            let back = decode_rho(encode_rho(r));
            // Half a code is 6 / 32767 / 2 stops: 6.3e-5 relative.
            assert!((back / r - 1.0).abs() < 7e-5, "{r} -> {back}");
        }
    }

    #[test]
    fn a_pair_outside_the_unit_circle_is_scaled_back_and_nz_is_never_negative() {
        let n = normal_of(65535, 65535);
        assert!((n[0] * n[0] + n[1] * n[1] + n[2] * n[2] - 1.0).abs() < 1e-12);
        assert_eq!(n[2], 0.0);
        let flat = normal_of(CODE_ZERO, CODE_ZERO);
        assert_eq!(flat, [0.0, 0.0, 1.0]);
    }

    #[test]
    fn the_frame_places_pixels_in_long_edges() {
        let f = Frame::whole(300, 200);
        let (a, b) = f.place(0.0, 0.0);
        assert!((a - (0.5 - 150.0) / 300.0).abs() < 1e-15);
        assert!((b - (0.5 - 100.0) / 300.0).abs() < 1e-15);
        let (a, _) = f.place(299.0, 0.0);
        assert!(
            (a + (0.5 - 150.0) / 300.0).abs() < 1e-12,
            "symmetric about the centre"
        );
    }

    #[test]
    fn the_keys_leave_the_exposure_out_and_name_the_rest() {
        let a = surface_key_text("photo|kelvin 5500", None, "w1");
        assert_eq!(a, surface_key_text("photo|kelvin 5500", None, "w1"));
        assert_ne!(a, surface_key_text("photo|kelvin 6500", None, "w1"));
        assert_ne!(a, surface_key_text("photo|kelvin 5500", None, "w2"));
        assert_ne!(
            a,
            surface_key_text("photo|kelvin 5500", Some("faces"), "w1")
        );
        assert_ne!(visibility_key_text(&a, 20.0), visibility_key_text(&a, 30.0));
        assert_ne!(plane_key(1, 0), plane_key(1, 1));
        assert_eq!(EXPOSURE_ONLY_INPUT_FIELDS.len(), 2);
    }

    #[test]
    fn eyes_and_mouths_keep_a_fifth_of_the_light_at_most() {
        assert_eq!(eyes_mouth_scale(0.0), 1.0);
        assert!((eyes_mouth_scale(1.0) - 0.2).abs() < 1e-15);
        assert!((eyes_mouth_scale(7.0) - 0.2).abs() < 1e-15);
    }
}
