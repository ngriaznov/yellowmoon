//! R9 lens geometry: distortion (0x7037) and lateral chromatic aberration (0x7035) displacement maps (`docs/05-raw-processing.md` section R9).
//!
//! Sony stores up to 16 signed 16-bit knots per tag. Knot `i` of `n` sits at the normalised radius
//! `(i + 0.5) / (n - 1)`, where `r = 1` is the half-diagonal of the active area, and the factors
//! are read by linear interpolation (held at the end values), exactly as darktable 4.6.1 does
//! (`tools/lens/` measures that against `darktable-cli`, see [`LinearKnots`]):
//!
//! * **Distortion** (0x7037): `F_i = d_i * 2^-14 + 1`. The output pixel at radius `r` is taken from
//!   the source at radius `r_s = r * F(r)`.
//! * **Lateral CA** (0x7035): 2n values, red first then blue. `K_c,i = ca_i * 2^-21 + 1`. Red and
//!   blue sample at `r_s * K_c(r)`, green at `r_s`. `K_c` is a function of the output radius `r`.
//!
//! Coordinates: continuous, pixel `i` covers `[i, i + 1)` and its centre is `i + 0.5`; the centre of
//! the frame is `(width / 2, height / 2)`; `r` is the distance from it over half the diagonal of
//! the *source* frame. A source position `s` is *valid* when it lies inside the hull of the pixel
//! centres, `0.5 <= s <= size - 0.5` (taps beyond the edge replicate the edge pixel).
//!
//! The output of the stage is cropped to the largest centred rectangle of valid pixels with the
//! source's aspect ratio ([`LensGeometry::auto_crop`]); output coordinates in this module are those
//! of the cropped image, origin at the crop's top-left. (darktable instead zooms the corrected
//! image up by the largest factor in its table so that it fills the frame; `tools/lens/` fits that
//! zoom out before comparing.)
//!
//! **The CA can be corrected on the mosaic instead of in the R9 resample**
//! ([`LensGeometry::with_ca_on_mosaic`], [`correct_mosaic_ca`], stage R5b of the chain). The render
//! does: a green-guided demosaic pulls red and blue towards green, about half of a real lens's CA
//! is gone after it, and the full table then over-corrects what is left (`docs/05` section R9,
//! "Real files"). The reading of the tables below is unchanged by that.
//!
//! The factors come from public reverse-engineering, not a Sony document, and were checked
//! against real files (`docs/05` sections R3 and R9, `tools/lens/real_eval.py`): the sign and the
//! knot radii of the CA tag agree with the lateral CA measured in the raw data of seven bodies
//! (the measured amplitude is 0.27 to 1.21 of the table's, depending on body and colour; the
//! estimator reads low, see `docs/05`), the distortion tag with the camera's own corrected JPEGs
//! (amplitude 0.998 and 1.03), and the vignetting tag with the brightness profile of sky bands on
//! three bodies.

use std::sync::Arc;

use rayon::prelude::*;

use super::demosaic::{CaCurveError, CaCurves, RadialCurve};
use super::grid::PixelGrid;
use super::resample::sample_catmull_rom;
use super::spline::LinearKnots;
use super::warp::WarpModel;
use super::{CfaColor, CpuError, Mosaic, Placement, Rect};

/// Spacing in pixels of output radius between the knots of the curves
/// [`LensGeometry::ca_curves`] samples (`docs/algorithms/01-adaptive-ratio-demosaic.md`
/// section 3.6).
pub const CA_CURVE_STEP_PX: f64 = 8.0;

/// The raw knots of the three Sony lens tags. An empty vector means the tag is absent.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LensTags {
    /// Tag 0x7032, vignetting knots.
    pub vignetting: Vec<i16>,
    /// Tag 0x7035, chromatic aberration: `2n` values, `n` for red then `n` for blue.
    pub ca: Vec<i16>,
    /// Tag 0x7037, distortion knots.
    pub distortion: Vec<i16>,
}

impl LensTags {
    /// Builds the tags from the three tables exactly as the file stores them: the count first, then
    /// the knots (`ym_raw::LensTable::raw`). Tags 0x7032 and 0x7037 start with `n`, the number of
    /// knots; tag 0x7035 starts with `2n` (red knots, then blue). Values beyond the stated count are
    /// ignored. A missing tag (`None`) gives an empty vector; a table that is empty, shorter than its
    /// count, has an odd CA count or fewer than two knots per curve is an error (darktable, which
    /// reads the same tags, silently drops all three corrections in that case).
    pub fn from_stored(
        vignetting: Option<&[i16]>,
        ca: Option<&[i16]>,
        distortion: Option<&[i16]>,
    ) -> Result<LensTags, CpuError> {
        Ok(LensTags {
            vignetting: stored_knots("0x7032 vignetting", vignetting, 1)?,
            ca: stored_knots("0x7035 chromatic aberration", ca, 2)?,
            distortion: stored_knots("0x7037 distortion", distortion, 1)?,
        })
    }
}

/// The knots of one stored table whose count is `curves` times the number of knots per curve.
fn stored_knots(
    tag: &'static str,
    stored: Option<&[i16]>,
    curves: usize,
) -> Result<Vec<i16>, CpuError> {
    let Some(stored) = stored else {
        return Ok(Vec::new());
    };
    let count = usize::try_from(stored.first().copied().unwrap_or(-1))
        .map_err(|_| CpuError::Mismatch(format!("lens tag {tag} has no valid count")))?;
    if count % curves != 0 || stored.len() < 1 + count {
        return Err(CpuError::Mismatch(format!(
            "lens tag {tag}: count {count} does not fit the {} stored values",
            stored.len()
        )));
    }
    if count / curves < 2 {
        return Err(CpuError::TooFewKnots {
            tag,
            got: count / curves,
            min: 2,
        });
    }
    Ok(stored[1..=count].to_vec())
}

/// The two RAW-tab switches that affect the lens stages (`decode.lens_corrections`,
/// `decode.chromatic_aberration`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LensSwitches {
    /// Distortion and vignetting.
    pub lens_corrections: bool,
    /// Lateral chromatic aberration only.
    pub chromatic_aberration: bool,
}

impl Default for LensSwitches {
    fn default() -> Self {
        LensSwitches {
            lens_corrections: true,
            chromatic_aberration: true,
        }
    }
}

/// The distortion factor `F_i` of one raw knot.
pub fn distortion_factor(d: i16) -> f64 {
    f64::from(d) * 2f64.powi(-14) + 1.0
}

/// The CA factor `K_i` of one raw knot.
pub fn ca_factor(c: i16) -> f64 {
    f64::from(c) * 2f64.powi(-21) + 1.0
}

/// The geometry of R9 for one frame: distortion, CA and the crop.
#[derive(Clone, Debug)]
pub struct LensGeometry {
    frame_w: usize,
    frame_h: usize,
    distortion: Option<LinearKnots>,
    ca_red: Option<LinearKnots>,
    ca_blue: Option<LinearKnots>,
    /// Whether the R9 resample applies the CA (the default) or the chain has already applied it to
    /// the mosaic ([`LensGeometry::with_ca_on_mosaic`], [`correct_mosaic_ca`]).
    ca_in_r9: bool,
    crop: Rect,
    /// The warp of a DNG's `OpcodeList3` ([`LensGeometry::from_warp`]); `None` for the Sony tables.
    warp: Option<Arc<WarpModel>>,
    /// The warp's green plane is the distortion (otherwise the Sony table is).
    warp_dist: bool,
    /// The warp's red and blue planes against its green one are the lateral CA (otherwise the Sony
    /// table is).
    warp_ca: bool,
    /// `DefaultScale` and the staggered layout of a DNG ([`LensGeometry::with_grid`]); `None` for
    /// square pixels on a rectangular layout (every ARW).
    grid: Option<PixelGrid>,
}

impl LensGeometry {
    /// Builds the maps for a `frame_w x frame_h` source from the tags and switches. The crop is the
    /// whole frame; call [`with_auto_crop`](Self::with_auto_crop) for the R9 crop.
    ///
    /// `lens_corrections = false` ignores the distortion tag; `chromatic_aberration = false`
    /// ignores the CA tag. A CA tag with an odd number of values is rejected.
    pub fn new(
        frame_w: usize,
        frame_h: usize,
        tags: &LensTags,
        switches: LensSwitches,
    ) -> Result<LensGeometry, CpuError> {
        let distortion = if switches.lens_corrections && !tags.distortion.is_empty() {
            if tags.distortion.len() < 2 {
                return Err(CpuError::TooFewKnots {
                    tag: "0x7037 distortion",
                    got: tags.distortion.len(),
                    min: 2,
                });
            }
            let ys: Vec<f64> = tags
                .distortion
                .iter()
                .map(|&d| distortion_factor(d))
                .collect();
            Some(LinearKnots::sony(&ys)?)
        } else {
            None
        };
        let (mut ca_red, mut ca_blue) = (None, None);
        if switches.chromatic_aberration && !tags.ca.is_empty() {
            if !tags.ca.len().is_multiple_of(2) || tags.ca.len() < 4 {
                return Err(CpuError::TooFewKnots {
                    tag: "0x7035 chromatic aberration (2n values, n >= 2)",
                    got: tags.ca.len(),
                    min: 4,
                });
            }
            let n = tags.ca.len() / 2;
            let red: Vec<f64> = tags.ca[..n].iter().map(|&c| ca_factor(c)).collect();
            let blue: Vec<f64> = tags.ca[n..].iter().map(|&c| ca_factor(c)).collect();
            ca_red = Some(LinearKnots::sony(&red)?);
            ca_blue = Some(LinearKnots::sony(&blue)?);
        }
        Ok(LensGeometry {
            frame_w,
            frame_h,
            distortion,
            ca_red,
            ca_blue,
            ca_in_r9: true,
            crop: Rect::whole(frame_w, frame_h),
            warp: None,
            warp_dist: false,
            warp_ca: false,
            grid: None,
        })
    }

    /// A geometry from tables of factors over the output radius: `distortion` is `F`, `ca` is
    /// `[K_red, K_blue]`. For makers whose knots are not Sony's (`docs/39-fuji-raf.md` section
    /// 4.3); the switches are the caller's, who leaves a table out. The crop is the whole frame.
    pub fn from_knots(
        frame_w: usize,
        frame_h: usize,
        distortion: Option<LinearKnots>,
        ca: Option<[LinearKnots; 2]>,
    ) -> LensGeometry {
        let (ca_red, ca_blue) = ca.map(|[r, b]| (r, b)).unzip();
        LensGeometry {
            distortion,
            ca_red,
            ca_blue,
            ..LensGeometry::identity(frame_w, frame_h)
        }
    }

    /// The geometry of a file whose opcodes carry a lens warp (`docs/38` section 8.3, the one-source
    /// rule). `use_distortion` takes the distortion from the warp's green plane and `use_ca` takes
    /// the lateral CA from the difference of its red and blue planes to the green one; a kind the
    /// warp does not carry comes from the Sony tables of `tags`, if there are any. The switches
    /// work as for [`new`](Self::new): `lens_corrections = false` drops the distortion and
    /// `chromatic_aberration = false` the CA, whatever their source. The crop is the whole frame.
    ///
    /// # Errors
    ///
    /// [`CpuError`] for a Sony table that [`new`](Self::new) rejects.
    pub fn from_warp(
        frame_w: usize,
        frame_h: usize,
        warp: WarpModel,
        use_distortion: bool,
        use_ca: bool,
        tags: &LensTags,
        switches: LensSwitches,
    ) -> Result<LensGeometry, CpuError> {
        let mut sony = tags.clone();
        if use_distortion {
            sony.distortion.clear();
        }
        if use_ca {
            sony.ca.clear();
        }
        let mut geo = LensGeometry::new(frame_w, frame_h, &sony, switches)?;
        let warp_dist = use_distortion && switches.lens_corrections;
        let warp_ca = use_ca && switches.chromatic_aberration && warp.has_ca();
        if warp_dist || warp_ca {
            geo.warp = Some(Arc::new(warp));
            geo.warp_dist = warp_dist;
            geo.warp_ca = warp_ca;
        }
        Ok(geo)
    }

    /// The warp of the opcodes, when the geometry has one that moves pixels.
    pub fn warp(&self) -> Option<&WarpModel> {
        self.warp.as_deref()
    }

    /// Whether the R9 resample of this geometry follows the warp anywhere: its distortion is the
    /// warp's, or its CA is the warp's and still in R9. False for a geometry whose warp only
    /// supplies the CA that the chain has moved to the mosaic (R5b): R9 is then Sony's distortion
    /// table alone.
    pub fn warp_in_r9(&self) -> bool {
        self.warp.is_some() && (self.warp_dist || (self.warp_ca && self.ca_in_r9))
    }

    /// The warp and, for each colour, the plane of it that colour is sampled with, when the whole
    /// geometry is the warp (the distortion is the warp's and the CA is the warp's or off):
    /// what the device's warp kernel takes. `None` for a geometry of Sony tables or a mixed one.
    pub fn warp_for_device(&self) -> Option<(&WarpModel, [usize; 3])> {
        let w = self.warp.as_deref()?;
        if !self.warp_dist || self.distortion.is_some() {
            return None;
        }
        // A Sony CA table beside the warp is a mixed geometry too.
        if self.ca_red.is_some() && self.ca_in_r9 {
            return None;
        }
        let planes = if self.warp_ca && self.ca_in_r9 {
            [0, 1, 2]
        } else {
            [1, 1, 1]
        };
        Some((w, planes))
    }

    /// The warp's green plane for the destination at continuous position `(px, py)`, or the
    /// Sony distortion's.
    #[inline]
    fn green_source(&self, px: f64, py: f64) -> (f64, f64) {
        self.warp_source(1, px, py)
    }

    /// Continuous source position of plane `c` of the warp for the destination `(px, py)`.
    #[inline]
    fn warp_source(&self, c: usize, px: f64, py: f64) -> (f64, f64) {
        match &self.warp {
            Some(w) => {
                let (sx, sy) = w.source_index(c, px - 0.5, py - 0.5);
                (sx + 0.5, sy + 0.5)
            }
            None => (px, py),
        }
    }

    /// Whether the geometry has a lateral CA from either source.
    fn has_ca(&self) -> bool {
        self.ca_red.is_some() || self.warp_ca
    }

    /// Source position when the geometry has a warp: the distortion is the warp's green plane or
    /// the Sony table, the CA is the warp's colour difference or the Sony table.
    fn warped_position(&self, c: usize, px: f64, py: f64) -> (f64, f64) {
        let place = self.placement();
        let (cx, cy) = place.centre();
        let (dx, dy) = (px - cx, py - cy);
        let r = dx.hypot(dy) / place.half_diagonal();
        let g = if self.warp_dist {
            self.green_source(px, py)
        } else {
            let f = self.distortion.as_ref().map_or(1.0, |t| t.eval(r));
            (cx + dx * f, cy + dy * f)
        };
        if c == 1 || !self.ca_in_r9 {
            return g;
        }
        if self.warp_ca {
            let own = self.warp_source(c, px, py);
            let green = self.warp_source(1, px, py);
            return (g.0 + own.0 - green.0, g.1 + own.1 - green.1);
        }
        let k = match c {
            0 => self.ca_red.as_ref(),
            _ => self.ca_blue.as_ref(),
        }
        .map_or(1.0, |t| t.eval(r));
        (cx + (g.0 - cx) * k, cy + (g.1 - cy) * k)
    }

    /// A geometry with no correction at all (identity map, whole-frame crop).
    pub fn identity(frame_w: usize, frame_h: usize) -> LensGeometry {
        LensGeometry {
            frame_w,
            frame_h,
            distortion: None,
            ca_red: None,
            ca_blue: None,
            ca_in_r9: true,
            crop: Rect::whole(frame_w, frame_h),
            warp: None,
            warp_dist: false,
            warp_ca: false,
            grid: None,
        }
    }

    /// Whether the R9 resample of this geometry moves any pixel. With the CA moved to the mosaic
    /// ([`with_ca_on_mosaic`](Self::with_ca_on_mosaic)) only the distortion counts.
    pub fn is_identity(&self) -> bool {
        self.lens_is_identity() && self.grid.is_none()
    }

    /// [`is_identity`](Self::is_identity) for the lens maps alone: the scale and the stagger of
    /// the pixel grid move no pixel of the crop, so the auto crop ignores them.
    fn lens_is_identity(&self) -> bool {
        self.distortion.is_none() && !self.warp_dist && (!self.has_ca() || !self.ca_in_r9)
    }

    /// The pixel grid of a DNG: `DefaultScale` and the staggered layout (`docs/38` section 31).
    /// A trivial grid (square pixels, rectangular layout) is dropped, so a geometry without one
    /// is bit for bit what it was. Call it before [`with_auto_crop`](Self::with_auto_crop): the
    /// crop is the lens's, in stored pixels, and the scale then sizes the output.
    pub fn with_grid(mut self, grid: PixelGrid) -> LensGeometry {
        self.grid = (!grid.is_trivial()).then_some(grid);
        self
    }

    /// The pixel grid, when the file has a scale or a staggered layout.
    pub fn grid(&self) -> Option<&PixelGrid> {
        self.grid.as_ref()
    }

    /// Moves the lateral CA out of the R9 resample: the chain corrects it on the mosaic before the
    /// demosaic ([`correct_mosaic_ca`]) and R9 then moves the three colours by the distortion
    /// alone. Call it *after* [`with_auto_crop`](Self::with_auto_crop) so that the crop still
    /// leaves out the output pixels whose red or blue source lies outside the frame (the crop and
    /// the size of the output do not change). Has no effect on a geometry without usable CA
    /// ([`ca_curves`](Self::ca_curves) is not `Ok(Some(_))`): the CA then stays where it is.
    ///
    /// Why: a green-guided demosaic pulls red and blue towards green, so about half of a lens's CA
    /// is gone by the time R9 runs and the full table then over-corrects it (`docs/05` section R9,
    /// "Real files"). On the mosaic the red and blue photosites are still where the lens put them.
    pub fn with_ca_on_mosaic(mut self) -> LensGeometry {
        if matches!(self.ca_curves(), Ok(Some(_))) {
            self.ca_in_r9 = false;
        }
        self
    }

    /// Whether the CA of this geometry is corrected on the mosaic instead of in R9: the lens has CA
    /// and [`with_ca_on_mosaic`](Self::with_ca_on_mosaic) took it out of the R9 resample.
    pub fn ca_on_mosaic(&self) -> bool {
        !self.ca_in_r9 && self.has_ca()
    }

    /// The curves of [`correct_mosaic_ca`] when this geometry corrects its CA on the mosaic, else
    /// `None`.
    pub fn mosaic_ca_curves(&self) -> Option<CaCurves> {
        if self.ca_on_mosaic() {
            self.ca_curves().ok().flatten()
        } else {
            None
        }
    }

    /// The distortion factors `F_i` at the knots (knot `i` of `n` at the normalised radius
    /// `(i + 0.5) / (n - 1)`), or `None` without a distortion table. What a device copy of the
    /// geometry uploads (`ym_gpu::kernels::lens`).
    pub fn distortion_knots(&self) -> Option<&[f64]> {
        self.distortion.as_ref().map(LinearKnots::ys)
    }

    /// The CA factors `K_i` of the red and the blue plane at the knots, or `None` without a CA
    /// table (a geometry from [`LensGeometry::new`] holds either both or neither).
    pub fn ca_knots(&self) -> Option<(&[f64], &[f64])> {
        match (&self.ca_red, &self.ca_blue) {
            (Some(r), Some(b)) => Some((r.ys(), b.ys())),
            _ => None,
        }
    }

    /// The distortion table, knots and all.
    pub fn distortion_table(&self) -> Option<&LinearKnots> {
        self.distortion.as_ref()
    }

    /// The red and blue CA tables, knots and all.
    pub fn ca_tables(&self) -> Option<(&LinearKnots, &LinearKnots)> {
        self.ca_red.as_ref().zip(self.ca_blue.as_ref())
    }

    /// Whether the R9 resample applies the lateral CA (`true`, the default) or the chain has taken
    /// it out of R9 ([`with_ca_on_mosaic`](Self::with_ca_on_mosaic)).
    pub fn ca_in_r9(&self) -> bool {
        self.ca_in_r9
    }

    /// Source frame width in pixels.
    pub fn frame_width(&self) -> usize {
        self.frame_w
    }

    /// Source frame height in pixels.
    pub fn frame_height(&self) -> usize {
        self.frame_h
    }

    /// The crop rectangle in uncropped output coordinates (the source frame's pixel grid).
    pub fn crop(&self) -> Rect {
        self.crop
    }

    /// Sets the crop (uncropped output coordinates).
    pub fn with_crop(mut self, crop: Rect) -> LensGeometry {
        self.crop = crop;
        self
    }

    /// Size of the cropped output.
    pub fn output_size(&self) -> (usize, usize) {
        match &self.grid {
            Some(g) => g.out_extent(self.crop.w, self.crop.h),
            None => (self.crop.w, self.crop.h),
        }
    }

    /// Applies [`auto_crop`](Self::auto_crop).
    pub fn with_auto_crop(mut self) -> LensGeometry {
        self.crop = self.auto_crop();
        self
    }

    fn placement(&self) -> Placement {
        Placement::whole(self.frame_w, self.frame_h)
    }

    /// Source position (continuous) for colour channel `c` of the output pixel at *uncropped*
    /// output pixel centre `(px, py)` (continuous coordinates, e.g. `x + 0.5`).
    #[inline]
    pub fn source_position(&self, c: usize, px: f64, py: f64) -> (f64, f64) {
        if self.warp.is_some() {
            return self.warped_position(c, px, py);
        }
        let place = self.placement();
        let (cx, cy) = place.centre();
        let (dx, dy) = (px - cx, py - cy);
        let r = dx.hypot(dy) / place.half_diagonal();
        let mut scale = self.distortion.as_ref().map_or(1.0, |t| t.eval(r));
        if self.ca_in_r9 {
            match c {
                0 => scale *= self.ca_red.as_ref().map_or(1.0, |t| t.eval(r)),
                2 => scale *= self.ca_blue.as_ref().map_or(1.0, |t| t.eval(r)),
                _ => {}
            }
        }
        (cx + dx * scale, cy + dy * scale)
    }

    /// Source positions of the three colour channels (red, green, blue) for the output pixel
    /// centre `(px, py)`, sharing one radius computation.
    #[inline]
    pub fn source_positions(&self, px: f64, py: f64) -> [(f64, f64); 3] {
        if self.warp.is_some() {
            return [
                self.warped_position(0, px, py),
                self.warped_position(1, px, py),
                self.warped_position(2, px, py),
            ];
        }
        let place = self.placement();
        let (cx, cy) = place.centre();
        let (dx, dy) = (px - cx, py - cy);
        let r = dx.hypot(dy) / place.half_diagonal();
        let f = self.distortion.as_ref().map_or(1.0, |t| t.eval(r));
        let (kr, kb) = if self.ca_in_r9 {
            (
                self.ca_red.as_ref().map_or(1.0, |t| t.eval(r)),
                self.ca_blue.as_ref().map_or(1.0, |t| t.eval(r)),
            )
        } else {
            (1.0, 1.0)
        };
        [
            (cx + dx * f * kr, cy + dy * f * kr),
            (cx + dx * f, cy + dy * f),
            (cx + dx * f * kb, cy + dy * f * kb),
        ]
    }

    /// The lateral CA of this geometry as the two radial curves of the CA-aware green refinement of
    /// the adaptive ratio demosaic (`docs/algorithms/01-adaptive-ratio-demosaic.md` section 3.6,
    /// `INTEGRATION.md` section 6) and of the mosaic correction [`correct_mosaic_ca`], or `None`
    /// when the geometry has no CA: no 0x7035 table,
    /// `decode.chromatic_aberration` off, or a table whose knots are all zero (a neutral table moves
    /// no pixel in R9, and the CA path would only smooth pass 2 for nothing: spec section 7, note 4).
    ///
    /// R9 samples colour `c` at the source radius `r * F(r) * K_c(r)` and green at `r * F(r)`, with
    /// `r` the output radius, `F` the distortion factor (1 when there is no 0x7037 table or
    /// `decode.lens_corrections` is off) and `K_c` the CA factor. At the *source* (mosaic) radius
    /// `r_src = r * F(r)` plane `c` is therefore displaced by `r_src * (K_c(r) - 1)`. The curve of a
    /// colour has a knot every [`CA_CURVE_STEP_PX`] of output radius, from 0 past the corner of the
    /// frame: knot `j` is `(r_src, r_src * (K_c(r) - 1))` at `r = j * step / hd`, where `hd` is half
    /// the frame diagonal. Red and blue share the radii. The optical centre is the middle of the
    /// frame, the R9 centre. The curves are in pixels of the full-resolution mosaic.
    ///
    /// The radii are `f64` and computed as the oracle does (`hd` from `sqrt`, not `hypot`), so the
    /// curves equal the vector `ca_weighting`'s bit for bit.
    ///
    /// # Errors
    ///
    /// [`CaCurveError::NotIncreasing`] when the distortion table makes the source radius fall
    /// somewhere (a table that folds the image over itself); the CA path is then off.
    pub fn ca_curves(&self) -> Result<Option<CaCurves>, CaCurveError> {
        if self.warp_ca {
            return self.warp_ca_curves();
        }
        let (Some(red), Some(blue)) = (&self.ca_red, &self.ca_blue) else {
            return Ok(None);
        };
        let (fw, fh) = (self.frame_w as f64, self.frame_h as f64);
        let hd = 0.5 * (fw * fw + fh * fh).sqrt();
        let step = CA_CURVE_STEP_PX;
        let count = ((hd + 2.0 * step) / step).ceil() as usize + 1;
        let mut radius_px = Vec::with_capacity(count);
        let mut red_px = Vec::with_capacity(count);
        let mut blue_px = Vec::with_capacity(count);
        for j in 0..count {
            let r_out = j as f64 * step / hd;
            let f = self.distortion.as_ref().map_or(1.0, |t| t.eval(r_out));
            let r_src = hd * r_out * f;
            radius_px.push(r_src);
            red_px.push(r_src * (red.eval(r_out) - 1.0));
            blue_px.push(r_src * (blue.eval(r_out) - 1.0));
        }
        if red_px.iter().chain(&blue_px).all(|&shift| shift == 0.0) {
            return Ok(None);
        }
        CaCurves::new(
            0.5 * fw,
            0.5 * fh,
            RadialCurve::new(radius_px.clone(), red_px)?,
            RadialCurve::new(radius_px, blue_px)?,
        )
        .map(Some)
    }

    /// The curves of a warp's CA: along the horizontal through the frame centre, for the output
    /// radius `r`, the green source is at `r_g` from the centre and the red or blue one at `r_c`;
    /// the curve of a colour is `(r_g, r_c - r_g)`. The warp is read as radial (its tangential
    /// terms and an optical centre off the frame centre are left to the R9 resample alone).
    fn warp_ca_curves(&self) -> Result<Option<CaCurves>, CaCurveError> {
        let (fw, fh) = (self.frame_w as f64, self.frame_h as f64);
        let (cx, cy) = (0.5 * fw, 0.5 * fh);
        let hd = 0.5 * (fw * fw + fh * fh).sqrt();
        let step = CA_CURVE_STEP_PX;
        let count = ((hd + 2.0 * step) / step).ceil() as usize + 1;
        let mut radius_px = Vec::with_capacity(count);
        let mut red_px = Vec::with_capacity(count);
        let mut blue_px = Vec::with_capacity(count);
        for j in 0..count {
            let r_out = j as f64 * step;
            let at = |c: usize| {
                let (sx, sy) = self.warped_position_base(c, cx + r_out, cy);
                (sx - cx).hypot(sy - cy)
            };
            let r_g = at(1);
            radius_px.push(r_g);
            red_px.push(at(0) - r_g);
            blue_px.push(at(2) - r_g);
        }
        if red_px.iter().chain(&blue_px).all(|&shift| shift == 0.0) {
            return Ok(None);
        }
        CaCurves::new(
            cx,
            cy,
            RadialCurve::new(radius_px.clone(), red_px)?,
            RadialCurve::new(radius_px, blue_px)?,
        )
        .map(Some)
    }

    /// [`warped_position`](Self::warped_position) with the CA applied whatever `ca_in_r9` says.
    fn warped_position_base(&self, c: usize, px: f64, py: f64) -> (f64, f64) {
        let mut with = self.clone();
        with.ca_in_r9 = true;
        with.warped_position(c, px, py)
    }

    /// Source position for the pixel `(x, y)` of the cropped output.
    #[inline]
    pub fn source_position_cropped(&self, c: usize, x: usize, y: usize) -> (f64, f64) {
        self.output_positions(x, y)[c]
    }

    /// The source positions of the three colour channels for the pixel `(x, y)` of the cropped
    /// output, in the stored array's coordinates (centre convention, physical for a staggered
    /// layout, see [`grid`](Self::grid)). The maps in order: the output's `DefaultScale` back to
    /// stored pixels, the lens maps, the mean offset of a binned staggered layout.
    #[inline]
    pub fn output_positions(&self, x: usize, y: usize) -> [(f64, f64); 3] {
        let Some(g) = &self.grid else {
            return self.source_positions(
                (self.crop.x + x) as f64 + 0.5,
                (self.crop.y + y) as f64 + 0.5,
            );
        };
        let px = self.crop.x as f64 + g.scale[0].position(x);
        let py = self.crop.y as f64 + g.scale[1].position(y);
        self.shifted(g, self.source_positions(px, py))
    }

    /// The source position of channel `c` for the continuous output coordinate `(x, y)` (0 at the
    /// cropped output's left and top edge; no half pixel): where a point of the finished image
    /// lies in the stored array.
    pub fn output_point(&self, c: usize, x: f64, y: f64) -> (f64, f64) {
        let (px, py) = match &self.grid {
            Some(g) => (
                self.crop.x as f64 + g.scale[0].unscale(x),
                self.crop.y as f64 + g.scale[1].unscale(y),
            ),
            None => (self.crop.x as f64 + x, self.crop.y as f64 + y),
        };
        let at = self.source_position(c, px, py);
        match &self.grid {
            Some(g) => {
                let m = g.mean_shift();
                (at.0 - m[0], at.1 - m[1])
            }
            None => at,
        }
    }

    fn shifted(&self, g: &PixelGrid, mut p: [(f64, f64); 3]) -> [(f64, f64); 3] {
        let m = g.mean_shift();
        if m != [0.0, 0.0] {
            for q in &mut p {
                *q = (q.0 - m[0], q.1 - m[1]);
            }
        }
        p
    }

    fn valid(&self, sx: f64, sy: f64) -> bool {
        sx >= 0.5 && sy >= 0.5 && sx <= self.frame_w as f64 - 0.5 && sy <= self.frame_h as f64 - 0.5
    }

    /// Whether every pixel on the border of the uncropped-output rectangle `rect` samples a valid
    /// source position in all three channels (the interior is covered because the maps are radial
    /// and monotone in the output radius).
    fn rect_is_valid(&self, rect: Rect) -> bool {
        let check = |x: usize, y: usize| {
            (0..3).all(|c| {
                let (sx, sy) = self.source_position(c, x as f64 + 0.5, y as f64 + 0.5);
                self.valid(sx, sy)
            })
        };
        for x in rect.x..rect.x1() {
            if !check(x, rect.y) || !check(x, rect.y1() - 1) {
                return false;
            }
        }
        for y in rect.y..rect.y1() {
            if !check(rect.x, y) || !check(rect.x1() - 1, y) {
                return false;
            }
        }
        true
    }

    /// Whether every output pixel of the whole, uncropped frame samples inside the source in all
    /// three channels: then [`auto_crop`](Self::auto_crop) takes nothing away.
    pub fn frame_is_valid(&self) -> bool {
        // The maps are radial about the frame's centre, so a border pixel and its mirror images
        // are valid together: one quarter of the border answers for all of it.
        let valid = |x: usize, y: usize| {
            (0..3).all(|c| {
                let (sx, sy) = self.source_position(c, x as f64 + 0.5, y as f64 + 0.5);
                self.valid(sx, sy)
            })
        };
        if self.warp.is_some() {
            return self.rect_is_valid(Rect::whole(self.frame_w, self.frame_h));
        }
        (0..self.frame_w.div_ceil(2)).all(|x| valid(x, 0))
            && (0..self.frame_h.div_ceil(2)).all(|y| valid(0, y))
    }

    /// The largest centred rectangle of valid output pixels with the aspect ratio of the frame
    /// (width and height rounded to even numbers, in uncropped output coordinates).
    pub fn auto_crop(&self) -> Rect {
        let whole = Rect::whole(self.frame_w, self.frame_h);
        if self.lens_is_identity() || self.rect_is_valid(whole) {
            return whole;
        }
        let (w, h) = (self.frame_w, self.frame_h);
        let make = |k: usize| {
            // k is the crop width in units of two pixels.
            let cw = (2 * k).min(w);
            let ch = ((cw as f64 * h as f64 / w as f64 / 2.0).round() as usize * 2).clamp(2, h);
            let x = (w - cw) / 2;
            let y = (h - ch) / 2;
            Rect::new(x, y, cw, ch)
        };
        let (mut lo, mut hi) = (1usize, w / 2); // lo is always valid (tiny rectangle at the centre)
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if self.rect_is_valid(make(mid)) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        make(lo)
    }

    /// The source rectangle (source frame coordinates, clamped to the frame) that must be
    /// available to resample the cropped-output rectangle `out`: the bounding box of every source
    /// position of every channel, widened by the Catmull-Rom support (two pixels each side) and one
    /// pixel of safety.
    pub fn source_rect(&self, out: Rect) -> Rect {
        if out.is_empty() {
            return Rect::new(0, 0, 0, 0);
        }
        let (mut x_lo, mut x_hi, mut y_lo, mut y_hi) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        let mut take = |x: usize, y: usize| {
            for c in 0..3 {
                let (sx, sy) = self.source_position_cropped(c, x, y);
                x_lo = x_lo.min(sx);
                x_hi = x_hi.max(sx);
                y_lo = y_lo.min(sy);
                y_hi = y_hi.max(sy);
            }
        };
        for x in out.x..out.x1() {
            take(x, out.y);
            take(x, out.y1() - 1);
        }
        for y in out.y..out.y1() {
            take(out.x, y);
            take(out.x1() - 1, y);
        }
        let mut y = out.y;
        while y < out.y1() {
            let mut x = out.x;
            while x < out.x1() {
                take(x, y);
                x += 8;
            }
            y += 8;
        }
        // Taps: floor(s - 0.5) - 1 ..= floor(s - 0.5) + 2.
        let x0 = (x_lo - 0.5).floor() - 1.0 - 1.0;
        let y0 = (y_lo - 0.5).floor() - 1.0 - 1.0;
        let x1 = (x_hi - 0.5).floor() + 2.0 + 1.0;
        let y1 = (y_hi - 0.5).floor() + 2.0 + 1.0;
        let clamp = |v: f64, n: usize| v.clamp(0.0, n as f64 - 1.0) as usize;
        let (xa, xb) = (clamp(x0, self.frame_w), clamp(x1, self.frame_w));
        let (ya, yb) = (clamp(y0, self.frame_h), clamp(y1, self.frame_h));
        Rect::new(xa, ya, xb - xa + 1, yb - ya + 1)
    }

    /// The largest displacement (pixels) of any channel over the whole cropped output: the number
    /// the scheduler quotes as "max displacement" (`docs/05` tiling table).
    pub fn max_displacement_px(&self) -> f64 {
        let mut worst = 0.0f64;
        let step = 16usize;
        let (ow, oh) = self.output_size();
        let mut y = 0;
        while y < oh {
            let mut x = 0;
            while x < ow {
                for c in 0..3 {
                    let (sx, sy) = self.source_position_cropped(c, x, y);
                    let (ox, oy) = match &self.grid {
                        Some(g) => (
                            self.crop.x as f64 + g.scale[0].position(x),
                            self.crop.y as f64 + g.scale[1].position(y),
                        ),
                        None => (
                            (self.crop.x + x) as f64 + 0.5,
                            (self.crop.y + y) as f64 + 0.5,
                        ),
                    };
                    worst = worst.max((sx - ox).hypot(sy - oy));
                }
                x += step;
            }
            y += step;
        }
        worst
    }
}

/// The context, in pixels, that [`correct_mosaic_ca`] needs around a part of the mosaic: the
/// largest shift of either colour, rounded up, plus the Catmull-Rom support of the lattice of one
/// colour (two lattice steps, i.e. four pixels, on each side) and one more lattice step for the
/// phase, made even so that tiles stay aligned to the 2 x 2 pattern.
pub fn mosaic_ca_halo_px(curves: &CaCurves) -> usize {
    let max_shift = curves
        .red
        .shift_px()
        .iter()
        .chain(curves.blue.shift_px())
        .fold(0.0f64, |a, s| a.max(s.abs()));
    let px = max_shift.ceil() as usize + 4 + 2;
    px + (px % 2)
}

/// Lateral chromatic aberration corrected on the mosaic (stage R5b, `docs/05` section R9): every
/// red and every blue photosite takes the value its colour has at the position where the lens put
/// the feature that green shows at the photosite, interpolated (Catmull-Rom, the weights of R9)
/// from the photosites of its own colour. Green is the reference and is not touched.
///
/// `curves` give, per colour, the shift (pixels, outward positive) of the colour's image against
/// green at a *source* radius from the optical centre ([`LensGeometry::ca_curves`]; the centre is
/// in frame pixels, and the position of `m` in the frame comes from its placement). A site at
/// frame position `p` with radius `r` from the centre takes its colour from
/// `p + shift(r) * (p - centre) / r`: the red (blue) feature that sits `shift` further out than the
/// green one comes back to where green has it. Sites at the centre are left alone.
///
/// Red and blue are sparse (one photosite per 2 x 2 cell), so each colour is interpolated on its own
/// lattice, never from green: nothing here can pull one colour towards another, which is the point
/// (a demosaic that follows green's edges removes part of the CA by itself and a correction after
/// it over-corrects). The price is that the resampled colour is a little smoother than the
/// photosites it came from, which a colour-difference demosaic does not use for detail anyway.
///
/// `m` must contain the context [`mosaic_ca_halo_px`] asks for around the part the caller keeps;
/// the values within that distance of the buffer's edge are not reliable (they read lattice sites
/// beyond the buffer, which are replicated). A tile with the halo gives the whole-frame result for
/// its core, bit for bit; the rows are independent, so the result does not depend on the thread
/// count.
///
/// # Errors
///
/// [`CpuError::Mismatch`] when the pattern of `m` has no red or no blue photosite in its first 2 x 2
/// cell.
pub fn correct_mosaic_ca(m: &mut Mosaic, curves: &CaCurves) -> Result<(), CpuError> {
    let (w, h) = (m.width, m.height);
    if w == 0 || h == 0 {
        return Ok(());
    }
    // The lattice of each colour: its phase in the buffer and its own plane.
    struct Lattice<'a> {
        ox: usize,
        oy: usize,
        nx: usize,
        ny: usize,
        plane: Vec<f32>,
        curve: &'a RadialCurve,
    }
    let mut lattices: Vec<Lattice<'_>> = Vec::with_capacity(2);
    for (colour, curve) in [(CfaColor::Red, &curves.red), (CfaColor::Blue, &curves.blue)] {
        let phase = (0..2usize)
            .flat_map(|dy| (0..2usize).map(move |dx| (dx, dy)))
            .find(|&(dx, dy)| m.cfa.color_at(dx, dy) == colour);
        let Some((ox, oy)) = phase else {
            return Err(CpuError::Mismatch(format!(
                "the colour filter pattern has no {colour:?} photosite"
            )));
        };
        let (nx, ny) = (
            (w.saturating_sub(ox)).div_ceil(2),
            (h.saturating_sub(oy)).div_ceil(2),
        );
        if nx == 0 || ny == 0 {
            continue;
        }
        let mut plane = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            let row = &m.data[(oy + 2 * j) * w..(oy + 2 * j + 1) * w];
            plane.extend((0..nx).map(|i| row[ox + 2 * i]));
        }
        lattices.push(Lattice {
            ox,
            oy,
            nx,
            ny,
            plane,
            curve,
        });
    }
    let (x0, y0) = (m.place.x0 as f64, m.place.y0 as f64);
    let (cx, cy) = (curves.centre_x, curves.centre_y);
    m.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let Some(l) = lattices.iter().find(|l| y >= l.oy && (y - l.oy) % 2 == 0) else {
            return;
        };
        let py = y0 + y as f64 + 0.5;
        for x in (l.ox..w).step_by(2) {
            let px = x0 + x as f64 + 0.5;
            let (dx, dy) = (px - cx, py - cy);
            let r = dx.hypot(dy);
            if r < 1e-9 {
                continue;
            }
            let s = l.curve.shift_at(r);
            // The source position in buffer coordinates, then in the lattice's own plane, where
            // site i sits at index i (centre i + 0.5 for `sample_catmull_rom`).
            let bx = x as f64 + 0.5 + s * dx / r;
            let by = y as f64 + 0.5 + s * dy / r;
            let sx = (bx - 0.5 - l.ox as f64) / 2.0 + 0.5;
            let sy = (by - 0.5 - l.oy as f64) / 2.0 + 0.5;
            row[x] = sample_catmull_rom(&l.plane, l.nx, l.ny, sx, sy);
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn barrel_tags() -> LensTags {
        // Source radius 1% larger than the output radius at the corner: the correction of barrel
        // distortion (the lens pulled the corners in).
        LensTags {
            distortion: vec![0, 20, 60, 120, 200, 300, 420, 560, 740],
            ca: vec![],
            vignetting: vec![],
        }
    }

    #[test]
    fn stored_tables_are_trimmed_to_their_count() {
        // 0x7032 and 0x7037 lead with n, 0x7035 with 2n; padding after the knots is ignored.
        let vig = [4i16, 0, 100, 300, 600, 0, 0];
        let ca = [8i16, 0, 10, 30, 60, 0, -10, -30, -60, 99];
        let dist = [3i16, 0, 50, 120];
        let t = LensTags::from_stored(Some(&vig), Some(&ca), Some(&dist)).unwrap();
        assert_eq!(t.vignetting, vec![0, 100, 300, 600]);
        assert_eq!(t.ca, vec![0, 10, 30, 60, 0, -10, -30, -60]);
        assert_eq!(t.distortion, vec![0, 50, 120]);
        // Missing tags are empty, not an error.
        assert_eq!(
            LensTags::from_stored(None, None, None).unwrap(),
            LensTags::default()
        );
        // The CA count is 2n: a file that leads with n (the mistake `lensgen` once made) is refused.
        assert!(LensTags::from_stored(None, Some(&[3, 0, 1, 2, 3]), None).is_err());
        // Too short for its count, empty, negative count, one knot only.
        assert!(LensTags::from_stored(Some(&[16, 0, 1]), None, None).is_err());
        assert!(LensTags::from_stored(None, None, Some(&[])).is_err());
        assert!(LensTags::from_stored(None, None, Some(&[-3, 0, 1, 2])).is_err());
        assert!(LensTags::from_stored(Some(&[1, 5]), None, None).is_err());
        // The tables of the fixtures in tools/lens (16 knots; the CA tag leads with 32) make a geometry.
        let mut ca32 = vec![32i16];
        ca32.extend((0..32).map(|i| i as i16));
        let mut d16 = vec![16i16];
        d16.extend((0..16).map(|i| 10 * i as i16));
        let t = LensTags::from_stored(None, Some(&ca32), Some(&d16)).unwrap();
        assert_eq!((t.ca.len(), t.distortion.len()), (32, 16));
        LensGeometry::new(300, 200, &t, LensSwitches::default()).unwrap();
    }

    #[test]
    fn knot_factors_follow_the_documented_scaling() {
        assert_eq!(distortion_factor(0), 1.0);
        assert!((distortion_factor(16384) - 2.0).abs() < 1e-12);
        assert!((distortion_factor(-1638) - (1.0 - 1638.0 / 16384.0)).abs() < 1e-12);
        assert!((ca_factor(2097) - (1.0 + 2097.0 / 2097152.0)).abs() < 1e-15);
    }

    #[test]
    fn identity_maps_pixel_centres_to_themselves() {
        let geo = LensGeometry::identity(100, 60);
        for c in 0..3 {
            assert_eq!(geo.source_position(c, 12.5, 40.5), (12.5, 40.5));
        }
        assert_eq!(geo.auto_crop(), Rect::whole(100, 60));
    }

    #[test]
    fn distortion_scales_the_radius_by_f() {
        let geo = LensGeometry::new(400, 300, &barrel_tags(), LensSwitches::default()).unwrap();
        let place = Placement::whole(400, 300);
        let (cx, cy) = place.centre();
        // A point on the diagonal at r = 0.5.
        let hd = place.half_diagonal();
        let (px, py) = (cx + 0.5 * hd * 0.8, cy + 0.5 * hd * 0.6);
        let (sx, sy) = geo.source_position(1, px, py);
        let rs = (sx - cx).hypot(sy - cy) / hd;
        let f = geo.distortion.as_ref().unwrap().eval(0.5);
        assert!((rs - 0.5 * f).abs() < 1e-9);
        // Direction preserved.
        assert!(((sy - cy) / (sx - cx) - 0.75).abs() < 1e-9);
    }

    #[test]
    fn ca_moves_red_and_blue_relative_to_green() {
        let tags = LensTags {
            ca: vec![0, 100, 300, 600, 0, -100, -300, -600],
            ..Default::default()
        };
        let geo = LensGeometry::new(400, 300, &tags, LensSwitches::default()).unwrap();
        let (px, py) = (400.0, 300.0); // the exact corner: r = 1
        let g = geo.source_position(1, px, py);
        let r = geo.source_position(0, px, py);
        let b = geo.source_position(2, px, py);
        assert_eq!(g, (px, py));
        assert!(r.0 > g.0 && b.0 < g.0, "red outward, blue inward");
        let (cx, cy) = (200.0, 150.0);
        let k = (r.0 - cx) / (px - cx);
        // Four knots sit at 1/6, 1/2, 5/6 and 7/6: the corner (r = 1) is halfway between the last two.
        let want = 0.5 * (ca_factor(300) + ca_factor(600));
        assert!(
            (k - want).abs() < 1e-12,
            "K_red at the corner {k} vs {want}"
        );
        assert!((k - ((r.1 - cy) / (py - cy))).abs() < 1e-12);
        let kb = (b.0 - cx) / (px - cx);
        assert!((kb - 0.5 * (ca_factor(-300) + ca_factor(-600))).abs() < 1e-12);
    }

    #[test]
    fn switches_disable_their_part() {
        let tags = LensTags {
            distortion: vec![0, 500, 1000],
            ca: vec![0, 500, 0, -500],
            vignetting: vec![],
        };
        let off = LensGeometry::new(
            100,
            80,
            &tags,
            LensSwitches {
                lens_corrections: false,
                chromatic_aberration: false,
            },
        )
        .unwrap();
        assert!(off.is_identity());
        let ca_only = LensGeometry::new(
            100,
            80,
            &tags,
            LensSwitches {
                lens_corrections: false,
                chromatic_aberration: true,
            },
        )
        .unwrap();
        assert!(ca_only.distortion.is_none() && ca_only.ca_red.is_some());
        let dist_only = LensGeometry::new(
            100,
            80,
            &tags,
            LensSwitches {
                lens_corrections: true,
                chromatic_aberration: false,
            },
        )
        .unwrap();
        assert!(dist_only.distortion.is_some() && dist_only.ca_red.is_none());
        assert!(
            LensGeometry::new(
                100,
                80,
                &LensTags {
                    ca: vec![1, 2, 3],
                    ..Default::default()
                },
                LensSwitches::default()
            )
            .is_err()
        );
    }

    #[test]
    fn auto_crop_is_valid_maximal_and_keeps_the_aspect_ratio() {
        let geo = LensGeometry::new(600, 400, &barrel_tags(), LensSwitches::default()).unwrap();
        let crop = geo.auto_crop();
        assert!(crop.w < 600 && crop.h < 400);
        assert!(geo.rect_is_valid(crop));
        assert!((crop.w as f64 / crop.h as f64 - 1.5).abs() < 0.01);
        // Centred.
        assert!((crop.x as isize * 2 + crop.w as isize - 600).abs() <= 1);
        // One step (two pixels) larger must be invalid.
        let bigger = Rect::new(crop.x - 1, crop.y - 1, crop.w + 2, crop.h + 2);
        assert!(!geo.rect_is_valid(bigger), "crop {crop:?} is not maximal");
        // Pincushion correction (F < 1) needs no crop.
        let pin = LensTags {
            distortion: vec![0, -20, -60, -120, -200],
            ..Default::default()
        };
        let geo = LensGeometry::new(600, 400, &pin, LensSwitches::default()).unwrap();
        assert_eq!(geo.auto_crop(), Rect::whole(600, 400));
    }

    #[test]
    fn source_rect_contains_every_sample_footprint() {
        let tags = LensTags {
            distortion: vec![0, 20, 60, 120, 200, 300, 420, 560, 740],
            ca: vec![0, 40, 90, 160, 250, 0, -40, -90, -160, -250],
            vignetting: vec![],
        };
        let geo = LensGeometry::new(300, 200, &tags, LensSwitches::default())
            .unwrap()
            .with_auto_crop();
        let (cw, ch) = geo.output_size();
        let out = Rect::new(cw / 3, ch / 4, cw / 3, ch / 2);
        let need = geo.source_rect(out);
        for y in out.y..out.y1() {
            for x in out.x..out.x1() {
                for c in 0..3 {
                    let (sx, sy) = geo.source_position_cropped(c, x, y);
                    let (i0, j0) = (
                        (sx - 0.5).floor() as isize - 1,
                        (sy - 0.5).floor() as isize - 1,
                    );
                    assert!(
                        i0 >= need.x as isize && (i0 + 3) < need.x1() as isize,
                        "x footprint at ({x},{y}) c{c}"
                    );
                    assert!(
                        j0 >= need.y as isize && (j0 + 3) < need.y1() as isize,
                        "y footprint at ({x},{y}) c{c}"
                    );
                }
            }
        }
    }
}
