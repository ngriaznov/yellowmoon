//! The Relight node's oracle on the CPU (`docs/36-relight.md` section 4): the light map `L` of the four light types, the key
//! `kappa = m L` and the node's step as the corrector's own blend with `kappa` for `m`. Every kernel is held to this.
//!
//! * **The light map** (section 4.2) is a closed form in f64 from the surface planes ([`crate::relight_surface`]) and the light.
//!   Positions are points of the photo frame (0 to 1 each way); lengths (Height, Reach) are shares of the long edge at the picture's
//!   median distance, the unit of the planes. The functions take the node's numbers as the panel shows them (Softness 0 to 100,
//!   angles in degrees, Reach and Height 0 to 100) and do the conversion once, here.
//! * **The key and the step** (section 4.1): `v_out = v + kappa (G(v) - v)`, with `G` the corrector's own steps
//!   ([`crate::display::CorrectorStep`], the chain's own `PreparedNode`) and the blend the chain's own
//!   ([`crate::display::key_blend`]): no colour maths here. A key of exactly 0 gives the input's bits and one of exactly 1 gives `G(v)`;
//!   a step at its identity runs no code.
//! * **No picture goes into `L`**: nothing here reads a pixel of the photo, so the key is the same for any trim, grade or exposure.
//!
//! The parameter structs hold **no product defaults** (the format's, in `ym-core`, are the node's own); [`spec_defaults`] lists
//! what `docs/36` section 2.2 said when this module was written, for the tests and the cross-check against the design sketch.

use rayon::prelude::*;

use crate::consts::Vec3;
use crate::display::CorrectorStep;
use crate::logc::LogC4;
use crate::relight_surface::PlaneView;

/// What `docs/36` sections 2.2 and 6.1 said when RL-06 was written (Point Height 25 and Spot Reach 15 are the values the format
/// task may still change). The oracle takes every number as a parameter; nothing in the maths reads these.
pub mod spec_defaults {
    /// Softness, 0 to 100.
    pub const SOFTNESS: f64 = 20.0;
    /// Directional azimuth in degrees (from the top, clockwise).
    pub const DIRECTIONAL_AZIMUTH_DEG: f64 = 315.0;
    /// Directional elevation in degrees.
    pub const DIRECTIONAL_ELEVATION_DEG: f64 = 45.0;
    /// Point and Spot position, as shares of the photo frame.
    pub const POSITION: [f64; 2] = [0.30, 0.30];
    /// Spot's target, as shares of the photo frame.
    pub const TARGET: [f64; 2] = [0.60, 0.60];
    /// Height, 0 to 100.
    pub const HEIGHT: f64 = 25.0;
    /// Reach, 0 to 100 (the owner's RL-H2 answer: 15).
    pub const REACH: f64 = 15.0;
    /// Spot's beam angle in degrees.
    pub const BEAM_DEG: f64 = 50.0;
    /// Spot's Beam edge, 0 to 100.
    pub const BEAM_EDGE: f64 = 40.0;
    /// Fill's azimuth in degrees: the picture's top.
    pub const FILL_AZIMUTH_DEG: f64 = 0.0;
    /// Fill's elevation in degrees.
    pub const FILL_ELEVATION_DEG: f64 = 0.0;
    /// Fill's Spread, 0 to 100.
    pub const SPREAD: f64 = 0.0;
    /// Fill's Occlusion, 0 to 100.
    pub const OCCLUSION: f64 = 60.0;
    /// Fill's Radius, 0 to 100.
    pub const RADIUS: f64 = 20.0;
}

/// The smallest distance `r` the Point and Spot law divides by: a hair's breadth (`docs/36` section 4.4).
pub const MIN_DISTANCE: f64 = 1e-9;

/// The floor of the window's reach `R`, in long edges (`docs/36` section 4.2).
pub const MIN_REACH: f64 = 0.02;

/// The breadth, in radians, over which the cone's smoothstep is taken at Beam edge 0: the edge is never a step.
pub const HAIRS_BREADTH_RAD: f64 = 1e-3;

/// A Directional light.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Directional {
    /// The direction the light comes from, clockwise from the picture's top, in degrees (read modulo 360).
    pub azimuth_deg: f64,
    /// 0 is grazing, 90 is from the camera, in degrees.
    pub elevation_deg: f64,
    /// How far the light wraps round a surface, 0 to 100 (`w = Softness / 100`).
    pub softness: f64,
}

/// A Point light.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    /// Where the light is on the photo, as shares of the frame.
    pub position: [f64; 2],
    /// How far in front of the surface under the handle the light is, 0 to 100 (shares of a long edge at the median distance).
    pub height: f64,
    /// How far the light carries, 0 to 100 (`R = max(0.02, Reach / 100 * 2)` long edges).
    pub reach: f64,
    /// Softness, 0 to 100.
    pub softness: f64,
}

/// A Spot light.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spot {
    /// Where the light is on the photo, as shares of the frame.
    pub position: [f64; 2],
    /// Where the beam points, as shares of the frame.
    pub target: [f64; 2],
    /// As [`Point::height`].
    pub height: f64,
    /// As [`Point::reach`].
    pub reach: f64,
    /// The full opening of the cone in degrees.
    pub beam_deg: f64,
    /// How soft the beam's edge is, 0 to 100: the inner cone is `1 - Beam edge / 100` of the outer one.
    pub beam_edge: f64,
    /// Softness, 0 to 100.
    pub softness: f64,
}

/// A Fill light: soft light from a whole side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fill {
    /// The direction the light comes from, as [`Directional::azimuth_deg`].
    pub azimuth_deg: f64,
    /// As [`Directional::elevation_deg`].
    pub elevation_deg: f64,
    /// How far the light wraps round to surfaces that face away, 0 to 100 (`a = Spread / 100`).
    pub spread: f64,
    /// How much less of the light reaches crevices, 0 to 100 (`o = Occlusion / 100`).
    pub occlusion: f64,
    /// How far a crevice looks for things above it, 0 to 100: it sets the visibility plane
    /// ([`crate::relight_occlusion`]), not the light map.
    pub radius: f64,
}

/// One light.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Light {
    /// A light from a direction.
    Directional(Directional),
    /// A light at a point of the scene.
    Point(Point),
    /// A beam from one point to another.
    Spot(Spot),
    /// Soft light from a whole side.
    Fill(Fill),
}

impl Light {
    /// Whether the light reads the surface's places (Point and Spot).
    #[must_use]
    pub fn needs_places(&self) -> bool {
        matches!(self, Self::Point(_) | Self::Spot(_))
    }

    /// Whether the light multiplies by the visibility plane: a Fill with Occlusion above 0.
    #[must_use]
    pub fn uses_visibility(&self) -> bool {
        matches!(self, Self::Fill(f) if f.occlusion > 0.0)
    }
}

// ---- the laws ----------------------------------------------------------------------------------------

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// The unit vector **to** a directional light: `(sin phi cos eps, -cos phi cos eps, sin eps)` for azimuth `phi` (from the top,
/// clockwise) and elevation `eps`, both in degrees; x right, y down, z toward the camera.
#[must_use]
pub fn light_direction(azimuth_deg: f64, elevation_deg: f64) -> [f64; 3] {
    let (p, e) = (azimuth_deg.to_radians(), elevation_deg.to_radians());
    [p.sin() * e.cos(), -p.cos() * e.cos(), e.sin()]
}

/// The wrapped Lambert term `D = max(0, (N . Lv + w) / (1 + w))`, held to at most 1 (`docs/36` section 4.2); `w` is the wrap as a
/// fraction (Softness / 100). `D = 1` when the surface faces the light.
#[must_use]
pub fn wrapped_lambert(n: [f64; 3], lv: [f64; 3], w: f64) -> f64 {
    ((dot(n, lv) + w) / (1.0 + w)).clamp(0.0, 1.0)
}

/// Fill's law `L = (N . Lv + 1 + 2a) / (2 + 2a)`, `a` the Spread as a fraction (`docs/36` section 4.2): in 0 to 1 for every `N . Lv` with
/// no clamp needed, 1 at the light's direction for every Spread, and Directional's wrap with `w = 1 + 2a`.
#[must_use]
pub fn fill_law(n: [f64; 3], lv: [f64; 3], a: f64) -> f64 {
    ((dot(n, lv) + 1.0 + 2.0 * a) / (2.0 + 2.0 * a)).clamp(0.0, 1.0)
}

/// The window `F(r) = (1 - (r / R)^2)^2`, 0 from `r = R` on.
#[must_use]
pub fn window(r: f64, big_r: f64) -> f64 {
    let t = (1.0 - (r / big_r) * (r / big_r)).max(0.0);
    t * t
}

/// The window's reach `R` in long edges: `max(0.02, Reach / 100 * 2)`.
#[must_use]
pub fn reach_length(reach: f64) -> f64 {
    (reach / 100.0 * 2.0).max(MIN_REACH)
}

/// `smoothstep(a, b, x)` with `a != b`: 0 at `a`, 1 at `b`, held outside.
#[must_use]
pub fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The cone's two cosines for a Spot: the outer angle is half the Beam angle and the inner is `1 - Beam edge / 100` of it, taken
/// no closer than [`HAIRS_BREADTH_RAD`] to the outer one so that Beam edge 0 is a continuous edge. `(cos outer, cos inner)`.
#[must_use]
pub fn cone_cosines(beam_deg: f64, beam_edge: f64) -> (f64, f64) {
    let outer = (beam_deg / 2.0).to_radians();
    let inner = (outer * (1.0 - beam_edge / 100.0))
        .min(outer - HAIRS_BREADTH_RAD)
        .max(0.0);
    (outer.cos(), inner.cos())
}

// ---- the light map -----------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Directional {
        lv: [f64; 3],
        w: f64,
    },
    Point {
        pl: [f64; 3],
        w: f64,
        big_r: f64,
    },
    Spot {
        pl: [f64; 3],
        w: f64,
        big_r: f64,
        axis: [f64; 3],
        cos_outer: f64,
        cos_inner: f64,
    },
    Fill {
        lv: [f64; 3],
        a: f64,
        o: f64,
    },
}

/// A light ready to be read at pixels: its direction or its place, worked out once.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightMap {
    kind: Kind,
}

/// The place a Point or a Spot light stands at: `P_l = P_h + (Height / 100) c`, `c = -P_h / |P_h|` the unit vector from the surface
/// under the handle toward the camera (`docs/36` section 4.2).
#[must_use]
pub fn light_place(p_h: [f64; 3], height: f64) -> [f64; 3] {
    let len = norm(p_h);
    let c = if len > 0.0 {
        [-p_h[0] / len, -p_h[1] / len, -p_h[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    };
    let h = height / 100.0;
    [p_h[0] + h * c[0], p_h[1] + h * c[1], p_h[2] + h * c[2]]
}

/// What a kernel needs of a [`LightMap`], by type: the numbers the type's law is made of, in f64 (the kernel narrows them to f32).
/// Only the types a kernel has are listed; the others are [`LightMap::kernel_light`]'s `Err` with their name.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KernelLight {
    /// A Directional light: the unit vector to the light and the wrap `w = Softness / 100`.
    Directional {
        /// `Lv`.
        lv: [f64; 3],
        /// `w`.
        w: f64,
    },
    /// A Point light: the light's place, the wrap and the window's reach.
    Point {
        /// `P_l`, the light's place in the planes' unit.
        pl: [f64; 3],
        /// `w`.
        w: f64,
        /// `R`, the window's reach in long edges.
        big_r: f64,
    },
    /// A Spot light: a Point's numbers and the cone.
    Spot {
        /// `P_l`.
        pl: [f64; 3],
        /// `w`.
        w: f64,
        /// `R`.
        big_r: f64,
        /// `A`, the unit axis from `P_l` toward the target.
        axis: [f64; 3],
        /// `cos` of the outer angle.
        cos_outer: f64,
        /// `cos` of the inner angle.
        cos_inner: f64,
    },
    /// A Fill light: the unit vector to the light, the wrap `w = 1 + 2a` (`a` the Spread as a fraction; Fill's law is Directional's
    /// wrapped Lambert with this wrap) and the Occlusion `o` as a fraction.
    Fill {
        /// `Lv`.
        lv: [f64; 3],
        /// `w = 1 + 2a`.
        w: f64,
        /// `o`.
        o: f64,
    },
}

impl LightMap {
    /// The light's numbers for a kernel, or the light's type name when no kernel has it yet (none now: every type has one).
    ///
    /// # Errors
    ///
    /// The name of a type that is not on the device yet.
    pub fn kernel_light(&self) -> Result<KernelLight, &'static str> {
        match self.kind {
            Kind::Directional { lv, w } => Ok(KernelLight::Directional { lv, w }),
            Kind::Point { pl, w, big_r } => Ok(KernelLight::Point { pl, w, big_r }),
            Kind::Spot {
                pl,
                w,
                big_r,
                axis,
                cos_outer,
                cos_inner,
            } => Ok(KernelLight::Spot {
                pl,
                w,
                big_r,
                axis,
                cos_outer,
                cos_inner,
            }),
            Kind::Fill { lv, a, o } => Ok(KernelLight::Fill {
                lv,
                w: 1.0 + 2.0 * a,
                o,
            }),
        }
    }

    /// The light, with the places its handles stand at read from `view` (the surface under a handle, or `rho = 1` where that pixel
    /// is sky or invalid).
    #[must_use]
    pub fn new(light: &Light, view: &PlaneView<'_>) -> Self {
        match light {
            Light::Point(p) => Self::from_handles(light, view.handle(p.position), [0.0; 3]),
            Light::Spot(s) => {
                Self::from_handles(light, view.handle(s.position), view.handle(s.target))
            }
            _ => Self::from_handles(light, [0.0; 3], [0.0; 3]),
        }
    }

    /// The light with the places of its handles given: `p_h` the surface under Position, `p_t` the surface under Spot's Target.
    #[must_use]
    pub fn from_handles(light: &Light, p_h: [f64; 3], p_t: [f64; 3]) -> Self {
        let kind = match *light {
            Light::Directional(d) => Kind::Directional {
                lv: light_direction(d.azimuth_deg, d.elevation_deg),
                w: d.softness / 100.0,
            },
            Light::Fill(f) => Kind::Fill {
                lv: light_direction(f.azimuth_deg, f.elevation_deg),
                a: f.spread / 100.0,
                o: f.occlusion / 100.0,
            },
            Light::Point(p) => Kind::Point {
                pl: light_place(p_h, p.height),
                w: p.softness / 100.0,
                big_r: reach_length(p.reach),
            },
            Light::Spot(s) => {
                let pl = light_place(p_h, s.height);
                let d = [p_t[0] - pl[0], p_t[1] - pl[1], p_t[2] - pl[2]];
                let len = norm(d);
                // A target on the light itself has no direction: the beam points into the picture.
                let axis = if len > 1e-12 {
                    [d[0] / len, d[1] / len, d[2] / len]
                } else {
                    [0.0, 0.0, -1.0]
                };
                let (cos_outer, cos_inner) = cone_cosines(s.beam_deg, s.beam_edge);
                Kind::Spot {
                    pl,
                    w: s.softness / 100.0,
                    big_r: reach_length(s.reach),
                    axis,
                    cos_outer,
                    cos_inner,
                }
            }
        };
        Self { kind }
    }

    /// `L`, 0 to 1, at a surface point: `n` its unit normal, `p` its place, `sky` the sky plane's value (the light is 0 where it is 1),
    /// `vis` the visibility plane's value when the pixel has one (Fill with Occlusion above 0 reads it; the others do not).
    #[must_use]
    pub fn at(&self, n: [f64; 3], p: [f64; 3], sky: f64, vis: Option<f64>) -> f64 {
        let l = match self.kind {
            Kind::Directional { lv, w } => wrapped_lambert(n, lv, w),
            Kind::Fill { lv, a, o } => {
                let l = fill_law(n, lv, a);
                match vis {
                    // Occlusion 0 is exactly the hemisphere law: no multiplication.
                    Some(v) if o > 0.0 => l * (1.0 - o + o * v),
                    _ => l,
                }
            }
            Kind::Point { pl, w, big_r } => {
                let (lv, r) = toward(pl, p);
                wrapped_lambert(n, lv, w) * window(r, big_r)
            }
            Kind::Spot {
                pl,
                w,
                big_r,
                axis,
                cos_outer,
                cos_inner,
            } => {
                let (lv, r) = toward(pl, p);
                let cone = smoothstep(cos_outer, cos_inner, -dot(lv, axis));
                wrapped_lambert(n, lv, w) * window(r, big_r) * cone
            }
        };
        if l.is_nan() {
            return 0.0;
        }
        (l * (1.0 - sky)).clamp(0.0, 1.0)
    }
}

/// The unit vector from the surface point `p` to the light at `pl`, and the distance, held to a hair's breadth.
fn toward(pl: [f64; 3], p: [f64; 3]) -> ([f64; 3], f64) {
    let d = [pl[0] - p[0], pl[1] - p[1], pl[2] - p[2]];
    let r = norm(d).max(MIN_DISTANCE);
    ([d[0] / r, d[1] / r, d[2] / r], r)
}

/// The light map `L` of a whole plane view, row-major, in f64. The rows run on several threads; every value is made from its own
/// pixel's planes, so the result is the same for any thread count.
#[must_use]
pub fn light_map(light: &Light, view: &PlaneView<'_>) -> Vec<f64> {
    let map = LightMap::new(light, view);
    let mut out = vec![0.0; view.width * view.height];
    if out.is_empty() {
        return out;
    }
    out.par_chunks_mut(view.width)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, o) in row.iter_mut().enumerate() {
                let i = y * view.width + x;
                let p = if light.needs_places() {
                    view.place(x, y)
                } else {
                    [0.0; 3]
                };
                let vis = view
                    .vis
                    .map(|v| f64::from(v[i]) / crate::mask_raster::PLANE_ONE);
                *o = map.at(view.normal(i), p, view.sky_at(i), vis);
            }
        });
    out
}

// ---- the key and the step ------------------------------------------------------------------------------

/// The node's key `kappa = m L`, held to 0 to 1; a value that is not a number is 0. `kappa` is exactly `L` where `m = 1` and exactly 0
/// where either is 0.
#[must_use]
pub fn key(m: f64, l: f64) -> f64 {
    let k = m * l;
    if k.is_nan() { 0.0 } else { k.clamp(0.0, 1.0) }
}

/// The node's step on one pixel (`docs/36` section 4.1): `v_in` the picture it reads (LogC4), `linear` that picture as linear AWG4
/// when it is known exactly, `m` the node's mask and `l` the light map. It is the corrector's own step with `kappa = m L` for its mask:
/// `v + kappa (G(v) - v)`, with `kappa = 0` giving `v_in`'s bits and `kappa = 1` giving `G(v)`.
#[must_use]
pub fn node_pixel(
    step: &CorrectorStep,
    v_in: LogC4,
    linear: Option<Vec3>,
    m: f64,
    l: f64,
) -> LogC4 {
    step.through_key(v_in, linear, key(m, l))
}
