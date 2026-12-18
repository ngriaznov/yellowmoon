//! The lens warps of a DNG's `OpcodeList3` (`docs/38-dng-input.md` section 8): `WarpRectilinear`,
//! `WarpRectilinear2` and `WarpFisheye`, as the displacement map R9 resamples by
//! ([`LensGeometry::from_warp`](super::lens::LensGeometry::from_warp)).
//!
//! The conventions are those the DNG SDK 1.7.1 renders with (checked against `dng_validate` on
//! synthetic files, `crates/ym-raw/tests/dng_opcodes_sdk.rs`): positions are pixel *indices* (the
//! first pixel is at 0, not 0.5), measured in the image the opcode list acts on (the active area);
//! the optical centre is `centre * (width, height)` of that image; the radius is normalised by the
//! distance from the centre to the farthest corner of the rectangle `[0, width] x [0, height]`. For
//! the destination pixel at `p`, with `d = (p - centre) / max_dist` and `r = |d|`:
//!
//! * rectilinear: the source is `centre + max_dist * (d * f(r) + t)` where `f` is the radial
//!   polynomial `sum k_i r^i` (or its reciprocal, for the flag of `WarpRectilinear2`) at `r` clamped
//!   to the valid range, and `t = (2 k_t0 dx dy + k_t1 (r^2 + 2 dx^2), 2 k_t1 dx dy + k_t0 (r^2 + 2
//!   dy^2))` is the tangential term;
//! * fisheye: the source is `centre + max_dist * d * g(r) / r` with `g = k0 a + k1 a^3 + k2 a^5 +
//!   k3 a^7` and `a = atan r`.
//!
//! The list's planes are the colour planes (red, green, blue); a list of one plane applies it to
//! all three.

/// One plane of a rectilinear warp.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RectilinearPlane {
    /// The coefficient of `r^i`, `i = 0..15` (`WarpRectilinear`'s `k_r0..k_r3` sit at `r^0, r^2, r^4,
    /// r^6`).
    pub radial: [f64; 15],
    /// The tangential coefficients.
    pub tangential: [f64; 2],
    /// The range of `r` the polynomial is evaluated over (`r` outside it is clamped).
    pub valid_range: [f64; 2],
}

/// What the warp does to a plane.
#[derive(Clone, Debug, PartialEq)]
pub enum WarpKind {
    /// `WarpRectilinear` or `WarpRectilinear2`, one entry per plane (1 or 3).
    Rectilinear {
        /// The planes.
        planes: Vec<RectilinearPlane>,
        /// The polynomial is the reciprocal of the radial factor.
        reciprocal: bool,
    },
    /// `WarpFisheye`, `k0..k3` per plane (1 or 3).
    Fisheye {
        /// The planes.
        planes: Vec<[f64; 4]>,
    },
}

/// A lens warp and the image it acts on.
#[derive(Clone, Debug, PartialEq)]
pub struct WarpModel {
    kind: WarpKind,
    centre: [f64; 2],
    /// The size of the image the list acts on (the active area) at full resolution.
    space: [f64; 2],
    /// Where the frame's `(0, 0)` pixel sits in that image.
    offset: [f64; 2],
    /// Source pixels per pixel of the grid positions are given on (1 for the full frame, `k` for a
    /// frame binned by `k`).
    scale: f64,
}

impl WarpModel {
    /// A warp of `kind` with the normalised optical centre `centre`, acting on an image of
    /// `space_w x space_h` pixels of which the frame starts at `offset` (zero when the frame is the
    /// whole image). `None` for a warp without planes or with a non-finite size.
    #[must_use]
    pub fn new(
        kind: WarpKind,
        centre: [f64; 2],
        space_w: usize,
        space_h: usize,
        offset: (usize, usize),
    ) -> Option<WarpModel> {
        let planes = match &kind {
            WarpKind::Rectilinear { planes, .. } => planes.len(),
            WarpKind::Fisheye { planes } => planes.len(),
        };
        if (planes != 1 && planes != 3) || space_w == 0 || space_h == 0 {
            return None;
        }
        Some(WarpModel {
            kind,
            centre,
            space: [space_w as f64, space_h as f64],
            offset: [offset.0 as f64, offset.1 as f64],
            scale: 1.0,
        })
    }

    /// The same warp on a grid binned by `k` (a pixel of the new grid covers `k` pixels of the
    /// frame): positions in and out are in the binned grid's pixel indices.
    #[must_use]
    pub fn binned(&self, k: usize) -> WarpModel {
        WarpModel {
            scale: self.scale * k.max(1) as f64,
            ..self.clone()
        }
    }

    /// Whether the planes differ from each other (a lateral colour correction).
    #[must_use]
    pub fn has_ca(&self) -> bool {
        match &self.kind {
            WarpKind::Rectilinear { planes, .. } => planes.windows(2).any(|p| p[0] != p[1]),
            WarpKind::Fisheye { planes } => planes.windows(2).any(|p| p[0] != p[1]),
        }
    }

    /// What the warp does to its planes.
    #[must_use]
    pub fn kind(&self) -> &WarpKind {
        &self.kind
    }

    /// The optical centre as a fraction of the image.
    #[must_use]
    pub fn centre(&self) -> [f64; 2] {
        self.centre
    }

    /// The size of the image the list acts on.
    #[must_use]
    pub fn space(&self) -> [f64; 2] {
        self.space
    }

    /// The position of the frame in that image.
    #[must_use]
    pub fn offset(&self) -> [f64; 2] {
        self.offset
    }

    /// Source pixels per pixel of the grid positions are given on (1, or `k` after
    /// [`binned`](Self::binned)).
    #[must_use]
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// The distance the radius is normalised by: from the optical centre to the farthest corner of
    /// the image the list acts on.
    #[must_use]
    pub fn max_dist(&self) -> f64 {
        let (cx, cy) = (
            self.centre[0] * self.space[0],
            self.centre[1] * self.space[1],
        );
        let far = |c: f64, n: f64| c.max(n - c);
        far(cx, self.space[0]).hypot(far(cy, self.space[1]))
    }

    /// The source position, in pixel indices, for plane `plane` (0 red, 1 green, 2 blue) of the
    /// destination pixel at index position `(ix, iy)` (the frame's, or the binned grid's).
    #[must_use]
    pub fn source_index(&self, plane: usize, ix: f64, iy: f64) -> (f64, f64) {
        // Frame index at full resolution, then the index in the list's image.
        let fx = (ix + 0.5) * self.scale - 0.5;
        let fy = (iy + 0.5) * self.scale - 0.5;
        let (px, py) = (fx + self.offset[0], fy + self.offset[1]);
        let (cx, cy) = (
            self.centre[0] * self.space[0],
            self.centre[1] * self.space[1],
        );
        let max_dist = self.max_dist();
        if max_dist <= 0.0 {
            return (ix, iy);
        }
        let (dx, dy) = ((px - cx) / max_dist, (py - cy) / max_dist);
        let r2 = dx * dx + dy * dy;
        let r = r2.sqrt();
        let (ox, oy) = match &self.kind {
            WarpKind::Rectilinear { planes, reciprocal } => {
                let p = &planes[plane.min(planes.len() - 1)];
                let rc = r.min(1.0).clamp(p.valid_range[0], p.valid_range[1]);
                let poly = p.radial.iter().rev().fold(0.0, |acc, k| acc * rc + k);
                let f = if *reciprocal { 1.0 / poly } else { poly };
                let tx = 2.0 * p.tangential[0] * dx * dy + p.tangential[1] * (r2 + 2.0 * dx * dx);
                let ty = 2.0 * p.tangential[1] * dx * dy + p.tangential[0] * (r2 + 2.0 * dy * dy);
                (dx * f + tx, dy * f + ty)
            }
            WarpKind::Fisheye { planes } => {
                let k = &planes[plane.min(planes.len() - 1)];
                let ratio = if r < 1e-12 {
                    k[0]
                } else {
                    let a = r.atan();
                    let a2 = a * a;
                    a * (k[0] + a2 * (k[1] + a2 * (k[2] + a2 * k[3]))) / r
                };
                (dx * ratio, dy * ratio)
            }
        };
        let (sx, sy) = (
            cx + ox * max_dist - self.offset[0],
            cy + oy * max_dist - self.offset[1],
        );
        // Back to this grid's indices.
        ((sx + 0.5) / self.scale - 0.5, (sy + 0.5) / self.scale - 0.5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_plane() -> RectilinearPlane {
        let mut radial = [0.0; 15];
        radial[0] = 1.0;
        RectilinearPlane {
            radial,
            tangential: [0.0, 0.0],
            valid_range: [0.0, 1.0],
        }
    }

    fn rect(planes: Vec<RectilinearPlane>) -> WarpModel {
        WarpModel::new(
            WarpKind::Rectilinear {
                planes,
                reciprocal: false,
            },
            [0.5, 0.5],
            400,
            300,
            (0, 0),
        )
        .expect("a valid model")
    }

    #[test]
    fn identity_polynomial_moves_nothing() {
        let w = rect(vec![identity_plane()]);
        for (x, y) in [(0.0, 0.0), (123.0, 77.0), (399.0, 299.0)] {
            let (sx, sy) = w.source_index(1, x, y);
            assert!((sx - x).abs() < 1e-9 && (sy - y).abs() < 1e-9);
        }
    }

    #[test]
    fn radial_terms_scale_the_distance_from_the_centre() {
        let mut p = identity_plane();
        p.radial[2] = 0.1; // f = 1 + 0.1 r^2
        let w = rect(vec![p]);
        let max_dist = 250.0; // hypot(200, 150)
        let (x, y) = (300.0, 150.0);
        let r = 100.0 / max_dist;
        let (sx, sy) = w.source_index(0, x, y);
        assert!((sx - (200.0 + 100.0 * (1.0 + 0.1 * r * r))).abs() < 1e-9);
        assert!((sy - 150.0).abs() < 1e-9);
    }

    #[test]
    fn reciprocal_flag_divides() {
        let mut p = identity_plane();
        p.radial[2] = 0.2;
        let a = WarpModel::new(
            WarpKind::Rectilinear {
                planes: vec![p],
                reciprocal: true,
            },
            [0.5, 0.5],
            400,
            300,
            (0, 0),
        )
        .expect("model");
        let b = rect(vec![p]);
        let (xa, _) = a.source_index(0, 380.0, 150.0);
        let (xb, _) = b.source_index(0, 380.0, 150.0);
        let r = 180.0 / 250.0;
        assert!((xa - (200.0 + 180.0 / (1.0 + 0.2 * r * r))).abs() < 1e-9);
        assert!(xa < xb);
    }

    #[test]
    fn tangential_terms_follow_the_formula() {
        let mut p = identity_plane();
        p.tangential = [0.01, 0.02];
        let w = rect(vec![p]);
        let (x, y) = (320.0, 210.0);
        let (dx, dy) = ((x - 200.0) / 250.0, (y - 150.0) / 250.0);
        let r2 = dx * dx + dy * dy;
        let tx = 2.0 * 0.01 * dx * dy + 0.02 * (r2 + 2.0 * dx * dx);
        let ty = 2.0 * 0.02 * dx * dy + 0.01 * (r2 + 2.0 * dy * dy);
        let (sx, sy) = w.source_index(1, x, y);
        assert!((sx - (x + tx * 250.0)).abs() < 1e-9);
        assert!((sy - (y + ty * 250.0)).abs() < 1e-9);
    }

    #[test]
    fn valid_range_clamps_the_radius() {
        let mut p = identity_plane();
        p.radial[1] = 0.5;
        p.valid_range = [0.0, 0.4];
        let w = rect(vec![p]);
        // r = 0.8 evaluates the polynomial at 0.4.
        let (sx, _) = w.source_index(0, 400.0 - 0.0 - 0.0, 150.0);
        let r = 200.0 / 250.0;
        assert!(
            (sx - (200.0 + 200.0 * (1.0 + 0.5 * 0.4))).abs() < 1e-9,
            "{r}"
        );
    }

    #[test]
    fn fisheye_is_the_identity_for_the_equidistant_angle() {
        // k0 = 1 and the others 0 gives g(r) = atan(r): a rectilinear destination for an
        // equidistant source.
        let w = WarpModel::new(
            WarpKind::Fisheye {
                planes: vec![[1.0, 0.0, 0.0, 0.0]],
            },
            [0.5, 0.5],
            400,
            300,
            (0, 0),
        )
        .expect("model");
        let (sx, _) = w.source_index(1, 300.0, 150.0);
        let r: f64 = 100.0 / 250.0;
        assert!((sx - (200.0 + 250.0 * r.atan())).abs() < 1e-9);
        // The centre does not move.
        let (cx, cy) = w.source_index(1, 200.0, 150.0);
        assert!((cx - 200.0).abs() < 1e-9 && (cy - 150.0).abs() < 1e-9);
    }

    #[test]
    fn binned_grid_matches_the_full_grid() {
        let mut p = identity_plane();
        p.radial[2] = 0.05;
        let full = rect(vec![p]);
        let binned = full.binned(2);
        // Binned pixel (49, 30) is centred on full position (99.5 + 0.5 - 0.5...) = 2*49.5 - 0.5.
        let (fx, fy) = (2.0 * 49.5 - 0.5, 2.0 * 30.5 - 0.5);
        let (sxf, syf) = full.source_index(2, fx, fy);
        let (sxb, syb) = binned.source_index(2, 49.0, 30.0);
        assert!(((sxf + 0.5) / 2.0 - 0.5 - sxb).abs() < 1e-9);
        assert!(((syf + 0.5) / 2.0 - 0.5 - syb).abs() < 1e-9);
    }

    #[test]
    fn frame_offset_is_in_the_image_of_the_list() {
        let mut p = identity_plane();
        p.radial[2] = 0.05;
        let whole = rect(vec![p]);
        let shifted = WarpModel::new(
            WarpKind::Rectilinear {
                planes: vec![p],
                reciprocal: false,
            },
            [0.5, 0.5],
            400,
            300,
            (10, 6),
        )
        .expect("model");
        // Frame pixel (90, 44) is image pixel (100, 50).
        let (a, b) = whole.source_index(1, 100.0, 50.0);
        let (c, d) = shifted.source_index(1, 90.0, 44.0);
        assert!((a - 10.0 - c).abs() < 1e-9 && (b - 6.0 - d).abs() < 1e-9);
    }

    #[test]
    fn differing_planes_are_ca() {
        let mut p = identity_plane();
        let a = rect(vec![p, p, p]);
        assert!(!a.has_ca());
        p.radial[2] = 0.001;
        let b = rect(vec![identity_plane(), identity_plane(), p]);
        assert!(b.has_ca());
    }

    #[test]
    fn models_need_one_or_three_planes() {
        let k = WarpKind::Rectilinear {
            planes: vec![identity_plane(), identity_plane()],
            reciprocal: false,
        };
        assert!(WarpModel::new(k, [0.5, 0.5], 10, 10, (0, 0)).is_none());
    }
}
