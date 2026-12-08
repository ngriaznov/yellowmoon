//! Analytic surfaces for the Relight node's tests (`docs/36-relight.md` section 9): a plane, a hemisphere, a ramp, a step, a
//! groove and a head, each with its **true normals and places**, and the surface model that answers them
//! ([`SurfaceModel::fake`], `YELLOWMOON_TEST_SURFACE`), as `DepthModel::fake` does for depth. The golden pictures pin our maths
//! with them, not a network.
//!
//! A scene is a pinhole camera of focal length [`SCENE_F_TILDE`] long edges looking along +z (the model's axes: x right, y down,
//! z forward) at a few shapes, each hit by the ray through the pixel's place `(a, b)`. The fake answers in the model's axes and in
//! a metric scale of its own (`scale`), so the planes' cancellation of the scale is exercised.

use std::sync::Arc;

use crate::relight_surface::{ModelOutput, SurfaceError, SurfaceModel, SurfacePicture};

/// The focal length of every analytic scene, in long edges (a 50 mm lens on a 36 mm long edge is 1.39).
pub const SCENE_F_TILDE: f64 = 1.4;

/// The environment variable that puts an analytic surface in place of MoGe-2, for `ym` and the app alike (`plane`,
/// `hemisphere`, `ramp`, `step`, `groove` or `head`, optionally `name:long_edge_px`).
pub const TEST_SURFACE_ENV: &str = "YELLOWMOON_TEST_SURFACE";

/// The grid's long side the fake uses when the variable gives none.
pub const DEFAULT_GRID_LONG_PX: usize = 192;

/// An analytic scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnalyticScene {
    /// A wall square to the camera, 2 units away: `N = (0, 0, 1)` everywhere, `rho = 1`.
    Plane,
    /// A hemisphere of radius 0.3 on that wall, its foot on the wall (about a fifth of the picture).
    Hemisphere,
    /// A plane tilted 25 degrees about the x axis, so a constant normal that is not square to the camera and a depth that runs.
    Ramp,
    /// Two walls square to the camera, 1.6 and 2.4 units away, meeting at the picture's vertical centre line.
    Step,
    /// A V-groove down the picture's centre: two planes, each tilted 45 degrees, rising toward the camera by 1 unit for every unit
    /// away from the line (its farthest depth is 2.3).
    Groove,
    /// A head and shoulders stand-in: an ellipsoid, a nose on it and a wall behind; its nearest part is the nose bridge.
    Head,
}

/// What a ray finds: the unit normal in our axes (x right, y down, z toward the camera) and the depth along the camera's axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// The surface's unit normal, facing the camera.
    pub normal: [f64; 3],
    /// The depth `Z` (along z, forward), in the scene's own units.
    pub depth: f64,
}

struct Ellipsoid {
    centre: [f64; 3],
    radii: [f64; 3],
}

impl Ellipsoid {
    /// The nearest hit of the ray `t (a, b, f)` with `t > 0`: `(t, outward normal)`.
    fn hit(&self, d: [f64; 3]) -> Option<(f64, [f64; 3])> {
        let (c, r) = (self.centre, self.radii);
        // Scaled space: p = ((x - c) / r). The ray is t d from the origin.
        let o = [-c[0] / r[0], -c[1] / r[1], -c[2] / r[2]];
        let e = [d[0] / r[0], d[1] / r[1], d[2] / r[2]];
        let qa = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
        let qb = 2.0 * (o[0] * e[0] + o[1] * e[1] + o[2] * e[2]);
        let qc = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] - 1.0;
        let disc = qb * qb - 4.0 * qa * qc;
        if disc < 0.0 {
            return None;
        }
        let t = (-qb - disc.sqrt()) / (2.0 * qa);
        if t <= 0.0 {
            return None;
        }
        let p = [t * d[0], t * d[1], t * d[2]];
        let g = [
            (p[0] - c[0]) / (r[0] * r[0]),
            (p[1] - c[1]) / (r[1] * r[1]),
            (p[2] - c[2]) / (r[2] * r[2]),
        ];
        let l = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        Some((t, [g[0] / l, g[1] / l, g[2] / l]))
    }
}

/// The hit of the ray `t d` with the plane `n . x = k`, with `t > 0`.
fn plane_hit(d: [f64; 3], n: [f64; 3], k: f64) -> Option<(f64, [f64; 3])> {
    let nd = n[0] * d[0] + n[1] * d[1] + n[2] * d[2];
    if nd.abs() < 1e-12 {
        return None;
    }
    let t = k / nd;
    (t > 0.0).then_some((t, n))
}

/// Our axes from the model's: z toward the camera.
fn ours(n: [f64; 3]) -> [f64; 3] {
    [n[0], n[1], -n[2]]
}

impl AnalyticScene {
    /// The scene's name as the environment variable spells it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Plane => "plane",
            Self::Hemisphere => "hemisphere",
            Self::Ramp => "ramp",
            Self::Step => "step",
            Self::Groove => "groove",
            Self::Head => "head",
        }
    }

    /// The scene named `name`.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        [
            Self::Plane,
            Self::Hemisphere,
            Self::Ramp,
            Self::Step,
            Self::Groove,
            Self::Head,
        ]
        .into_iter()
        .find(|s| s.name() == name)
    }

    /// What the ray through the place `(a, b)` (in long edges from the frame's centre) finds, with the truth in our axes.
    #[must_use]
    pub fn hit(self, a: f64, b: f64) -> Option<Hit> {
        let d = [a, b, SCENE_F_TILDE];
        // The surface facing the camera has the model's normal pointing back along the ray: negative z.
        let wall = |z: f64| plane_hit(d, [0.0, 0.0, -1.0], -z);
        let best = |hits: &[Option<(f64, [f64; 3])>]| {
            hits.iter()
                .flatten()
                .min_by(|x, y| x.0.total_cmp(&y.0))
                .copied()
        };
        let (t, n) = match self {
            Self::Plane => wall(2.0)?,
            Self::Hemisphere => best(&[
                wall(2.0),
                Ellipsoid {
                    centre: [0.0, 0.0, 2.0],
                    radii: [0.3; 3],
                }
                .hit(d),
            ])?,
            Self::Ramp => {
                let th = 25.0_f64.to_radians();
                let n = [0.0, -th.sin(), -th.cos()];
                plane_hit(d, n, -2.0 * th.cos())?
            }
            Self::Step => {
                if a >= 0.0 {
                    wall(1.6)?
                } else {
                    wall(2.4)?
                }
            }
            Self::Groove => {
                // The line is at depth 2.3; the planes rise toward the camera by 1 for every 1 away from it.
                let s = std::f64::consts::FRAC_1_SQRT_2;
                let right = plane_hit(d, [-s, 0.0, -s], -s * 2.3);
                let left = plane_hit(d, [s, 0.0, -s], -s * 2.3);
                // The V is the nearer of the two planes' far side: take the hit whose x is on its own side of the line.
                let pick = |h: Option<(f64, [f64; 3])>, side: f64| {
                    h.filter(|(t, _)| (t * d[0]) * side >= 0.0)
                };
                best(&[pick(right, 1.0), pick(left, -1.0)])?
            }
            Self::Head => best(&[
                wall(2.6),
                Ellipsoid {
                    centre: [0.0, 0.0, 1.55],
                    radii: [0.16, 0.22, 0.19],
                }
                .hit(d),
                Ellipsoid {
                    centre: [0.0, 0.03, 1.36],
                    radii: [0.025, 0.07, 0.05],
                }
                .hit(d),
            ])?,
        };
        // The ellipsoid's outward normal faces the camera for the first hit; a plane's is as written.
        let depth = t * SCENE_F_TILDE;
        Some(Hit {
            normal: ours(n),
            depth,
        })
    }
}

/// The surface model that answers an analytic scene.
#[derive(Debug, Clone, Copy)]
pub struct FakeSurface {
    scene: AnalyticScene,
    long_px: usize,
    scale: f64,
}

impl FakeSurface {
    /// A fake of `scene` on a grid whose long side is `long_px` pixels (the other side keeps the picture's aspect), answering in a
    /// metric scale of `scale` (every length multiplied by it).
    #[must_use]
    pub fn new(scene: AnalyticScene, long_px: usize, scale: f64) -> Self {
        Self {
            scene,
            long_px: long_px.max(2),
            scale,
        }
    }

    /// The model's answer for a grid of `width x height` pixels: the scene's truth in the model's axes and scale.
    #[must_use]
    pub fn output(&self, width: usize, height: usize) -> ModelOutput {
        let u = width.max(height) as f64;
        let n = width * height;
        let mut normals = Vec::with_capacity(n);
        let mut points = Vec::with_capacity(n);
        let mut mask = Vec::with_capacity(n);
        for y in 0..height {
            for x in 0..width {
                let a = (x as f64 + 0.5 - width as f64 / 2.0) / u;
                let b = (y as f64 + 0.5 - height as f64 / 2.0) / u;
                match self.scene.hit(a, b) {
                    Some(h) => {
                        let z = h.depth;
                        let m = [h.normal[0], h.normal[1], -h.normal[2]];
                        normals.push([m[0] as f32, m[1] as f32, m[2] as f32]);
                        points.push([
                            (a * z / SCENE_F_TILDE * self.scale) as f32,
                            (b * z / SCENE_F_TILDE * self.scale) as f32,
                            (z * self.scale) as f32,
                        ]);
                        mask.push(1.0);
                    }
                    None => {
                        normals.push([0.0, 0.0, -1.0]);
                        points.push([0.0, 0.0, 0.0]);
                        mask.push(0.0);
                    }
                }
            }
        }
        ModelOutput {
            width,
            height,
            normals,
            points,
            mask,
            focal_px: SCENE_F_TILDE * u,
        }
    }
}

impl SurfaceModel for FakeSurface {
    fn weights_id(&self) -> String {
        format!("fake:{}:{}", self.scene.name(), self.long_px)
    }

    fn run(
        &self,
        picture: &SurfacePicture<'_>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<ModelOutput, SurfaceError> {
        if cancelled() {
            return Err(SurfaceError::Cancelled);
        }
        let (pw, ph) = (picture.width.max(1), picture.height.max(1));
        let long = self.long_px;
        let (w, h) = if pw >= ph {
            (
                long,
                ((long * ph) as f64 / pw as f64).round().max(1.0) as usize,
            )
        } else {
            (
                ((long * pw) as f64 / ph as f64).round().max(1.0) as usize,
                long,
            )
        };
        Ok(self.output(w, h))
    }
}

impl dyn SurfaceModel {
    /// A model that is an analytic scene (tests, and `ym` and the app under [`TEST_SURFACE_ENV`]): the true normals and places of
    /// `scene` on a grid of `long_px` pixels on the long side, in a metric scale of 3.7 (so that the planes' cancellation of the
    /// scale is always at work).
    #[must_use]
    pub fn fake(scene: AnalyticScene, long_px: usize) -> Arc<dyn SurfaceModel> {
        Arc::new(FakeSurface::new(scene, long_px, 3.7))
    }

    /// The fake that [`TEST_SURFACE_ENV`] names, or `None` when the variable is not set.
    ///
    /// # Errors
    ///
    /// [`SurfaceError::Model`] when the variable names no scene.
    pub fn fake_from_env() -> Result<Option<Arc<dyn SurfaceModel>>, SurfaceError> {
        let Ok(text) = std::env::var(TEST_SURFACE_ENV) else {
            return Ok(None);
        };
        let (name, px) = match text.split_once(':') {
            Some((n, p)) => (n, p.parse::<usize>().ok()),
            None => (text.as_str(), None),
        };
        let scene = AnalyticScene::from_name(name).ok_or_else(|| {
            SurfaceError::Model(format!(
                "{TEST_SURFACE_ENV} names no scene: {name:?} (plane, hemisphere, ramp, step, groove or head)"
            ))
        })?;
        Ok(Some(<dyn SurfaceModel>::fake(
            scene,
            px.unwrap_or(DEFAULT_GRID_LONG_PX),
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scenes_answer_unit_normals_that_face_the_camera() {
        for scene in [
            AnalyticScene::Plane,
            AnalyticScene::Hemisphere,
            AnalyticScene::Ramp,
            AnalyticScene::Step,
            AnalyticScene::Groove,
            AnalyticScene::Head,
        ] {
            let mut hits = 0;
            for yi in 0..24 {
                for xi in 0..36 {
                    let (a, b) = (
                        (xi as f64 + 0.5) / 36.0 - 0.5,
                        ((yi as f64 + 0.5) / 36.0) - 1.0 / 3.0,
                    );
                    if let Some(h) = scene.hit(a, b) {
                        hits += 1;
                        let l = (h.normal[0].powi(2) + h.normal[1].powi(2) + h.normal[2].powi(2))
                            .sqrt();
                        assert!((l - 1.0).abs() < 1e-12, "{scene:?}");
                        assert!(h.normal[2] > 0.0, "{scene:?} {a} {b}: faces the camera");
                        assert!(h.depth > 0.0);
                    }
                }
            }
            assert_eq!(hits, 24 * 36, "{scene:?} covers the picture");
        }
    }

    #[test]
    fn the_scene_names_round_trip() {
        for n in ["plane", "hemisphere", "ramp", "step", "groove", "head"] {
            assert_eq!(
                AnalyticScene::from_name(n).map(AnalyticScene::name),
                Some(n)
            );
        }
        assert!(AnalyticScene::from_name("cube").is_none());
    }
}
