//! A corrector node on the CPU reference (`docs/23-nodes.md` section 1.3, `docs/algorithms/06-masks.md`
//! section 1.1): the trims, C9, C9b and C11 of one node, with each step that is at its identity left
//! out.
//!
//! [`NodeParams`] is what the settings give a node; [`NodeSet`] is what a chain needs beyond Main's
//! fields of [`ChainParams`](super::ChainParams): the compiled [`Plan`], Main's trim, bypass and masks and
//! the other correctors. `PreparedNode` is a node ready to run on a pixel, with its mask rows
//! ([`crate::mask`]) prepared: the chain blends by the node's mask `m` after the four steps.

use std::collections::BTreeMap;

use super::trim::Trim;
use crate::consts::Vec3;
use crate::curve::{BakedCurves, CurveSet};
use crate::gamut::LinearAwg4;
use crate::grade::{Grade, GradeParams, grade_luma};
use crate::logc::LogC4;
use crate::mask::{NodeMasks, PixelAt, PreparedMasks};
use crate::plan::Plan;
use crate::uniform::{self, Amounts, Target};
use crate::warp::{Warp, WarpParams};

/// One corrector's parameters: its trims, its grade (C9), its colour warp (C9b) and its curves (C11).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NodeParams {
    /// A bypassed node passes its picture through.
    pub bypass: bool,
    /// The trims, in linear AWG4, before the grade.
    pub trim: Trim,
    /// C9: the primary grade. All zero is the identity.
    pub grade: GradeParams,
    /// C9b: the colour warp's pins. No pins is the identity.
    pub warp: WarpParams,
    /// C11: the four curves. The identity by default.
    pub curves: CurveSet,
    /// The mask rows (the enabled ones) and the node's Invert. None: `m = 1`.
    pub masks: NodeMasks,
    /// A Colour Uniform node's step (`docs/32`): `Some` for a node of that kind, whatever its values (a node with no
    /// target or no amount is the identity and is skipped), `None` for a corrector.
    pub uniform: Option<UniformStep>,
}

/// A Colour Uniform node's target and amounts (`docs/32` section 3): what [`uniform::apply`] reads.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UniformStep {
    /// The colour pulled toward; `None` does nothing.
    pub target: Option<Target>,
    /// How far each axis is pulled; all zero does nothing.
    pub amounts: Amounts,
}

impl UniformStep {
    /// Whether the step leaves its input as it is: no target, or no amount.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.target.is_none() || self.amounts.is_zero()
    }
}

/// A Film node in the plan (`docs/24-film.md`). Its spatial passes cannot run per pixel, so the render makes them
/// before the colour pass and hands the result to the chain ([`RasterPlanes::film`](crate::mask::RasterPlanes)); the
/// node's [`NodeParams`] hold its masks and are otherwise the identity. The chain blends
/// `out = in + m * (film - in)` with `m` the mask times `strength`, like a corrector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilmStep {
    /// The node's Strength, 0 to 1.
    pub strength: f64,
    /// A bypassed node passes its picture through (its key output still carries `m`).
    pub bypass: bool,
    /// A Face Refinement node's step (`docs/27` S-13): its picture covers only the regions around the faces, and a pixel it
    /// holds as all zeros is "no picture here" and keeps the node's input, as the CPU's `NaN` marker does. A Film node's
    /// picture covers everything it is asked for.
    pub face: bool,
    /// A Blur node's step (`docs/33` section 6): its picture is the node's finished output (the blend in linear light is
    /// done by the render's pass, with the node's mask), so the chain takes it as it is where the node's mask is above 0 and
    /// does not blend it again. `strength` is 1.
    pub blur: bool,
    /// An Object Removal node's step (`docs/37` section 7, OR-07b): the render makes, over the pieces' clusters, the fill `F` and the
    /// weight `w` ([`RasterPlanes::removal`](crate::mask::RasterPlanes::removal)), and the chain blends `out = in + m (F - in)`
    /// with the key `m = w k`, `k` the node's mask. A pixel with no weight is the input and its key output is 0; a node that does
    /// nothing (bypassed, or with no live removal) has `strength` 0 and the same. The device refuses a live node.
    pub removal: bool,
}

/// A Relight node in the plan (`docs/36` section 7): the corrector's own steps (its [`NodeParams`] in
/// [`NodeSet::others`], with its masks) go through the key `kappa = m L`, where `L` is the light map the chain works out
/// at the pixel from the surface planes the render made ([`RasterPlanes::value`](crate::mask::RasterPlanes)).
#[derive(Debug, Clone, PartialEq)]
pub struct RelightStep {
    /// The light ready to be read at pixels: its direction, or its place and its cone. The places of Point's and Spot's handles are
    /// read from the surface on its grid by whoever built it, so a tile cannot change them.
    pub map: std::sync::Arc<crate::relight::LightMap>,
    /// The focal length in long edges (`f~`).
    pub f_tilde: f64,
    /// The raster rows of `nx`, `ny`, `rho` and the sky among the chain's rows.
    pub rows: [usize; 4],
    /// The raster row of `v` (a Fill with Occlusion above 0).
    pub vis: Option<usize>,
    /// The view of the plan that ends at this node's mask (RL-17), `None` for an ordinary step.
    pub show: Option<RelightShow>,
}

/// What the plan that ends at a Relight node's mask shows instead of the node's `m` (`docs/36` section 2.5). The plan then runs the
/// node whatever its trims and grade are, because the view is of the light, not of the picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RelightShow {
    /// Show light: the node's key `kappa = m L` as grey, a Fill's occlusion included.
    Light,
    /// Show surface map: the refined surface as colour, `rgb = (n + 1) / 2`. The light map is not made.
    SurfaceMap,
}

/// What Main has beyond the grade, warp and curves that [`ChainParams`](super::ChainParams) holds.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MainNode {
    /// Main passes its picture through.
    pub bypass: bool,
    /// Main's trims.
    pub trim: Trim,
    /// Main's mask rows and Invert.
    pub masks: NodeMasks,
}

/// The nodes of a chain: the plan and the parameters of the nodes it runs.
///
/// Main's grade, warp and curves are [`ChainParams::grade`](super::ChainParams), `warp` and `curves`
/// (the fields they have always been); its trim and bypass are [`NodeSet::main`]; every other
/// corrector is in [`NodeSet::others`].
#[derive(Debug, Clone, PartialEq)]
pub struct NodeSet {
    /// The compiled graph. [`Plan::main_only`] for the default graph.
    pub plan: Plan,
    /// Main's trim and bypass.
    pub main: MainNode,
    /// The correctors other than Main, by id.
    pub others: BTreeMap<u32, NodeParams>,
}

impl Default for NodeSet {
    /// The default graph: Main alone, no trim, not bypassed.
    fn default() -> Self {
        Self {
            plan: Plan::main_only(),
            main: MainNode::default(),
            others: BTreeMap::new(),
        }
    }
}

/// Main's values after each of its steps, for [`StageTrace`](super::StageTrace).
#[derive(Debug, Clone, Copy)]
pub(super) struct MainStages {
    pub c9: LogC4,
    pub c9b: LogC4,
    pub c11: LogC4,
}

/// The mask blend of a node (`docs/algorithms/06` section 1.1): `in + m (made - in)`, exactly `made` at `m = 1` and exactly
/// `input` at `m = 0`. The chain blends with it, and so does a Relight node with its key `kappa` for `m` (`docs/36` section 4.1).
#[must_use]
pub fn key_blend(input: LogC4, made: LogC4, m: f64) -> LogC4 {
    if m == 1.0 {
        made
    } else if m == 0.0 {
        input
    } else {
        LogC4([
            input.0[0] + m * (made.0[0] - input.0[0]),
            input.0[1] + m * (made.0[1] - input.0[1]),
            input.0[2] + m * (made.0[2] - input.0[2]),
        ])
    }
}

/// A corrector's own steps (the trims, C9, C9b and C11) ready to run on a pixel, for a caller that supplies the key itself:
/// a Relight node's grade is this step and its key is `kappa = m L` (`docs/36` section 4.1). It is the chain's `PreparedNode`
/// without the mask rows, so what it makes is the chain's bits.
#[derive(Debug, Clone)]
pub struct CorrectorStep {
    node: PreparedNode,
}

impl CorrectorStep {
    /// The step of a corrector's parameters. The mask rows, the Colour Uniform step and `bypass` are the node's own business:
    /// the rows are not read, and a bypassed node is a step at its identity.
    #[must_use]
    pub fn new(n: &NodeParams) -> Self {
        Self {
            node: PreparedNode::new(
                n.bypass,
                &n.trim,
                &n.grade,
                &n.warp,
                &n.curves,
                n.uniform.as_ref(),
                &NodeMasks::default(),
            ),
        }
    }

    /// Whether the step leaves its input as it is: bypassed, or every step at its identity.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.node.skips()
    }

    /// What the node makes of `v_in` before any blend (`linear` is the picture as linear AWG4 when it is known exactly).
    #[must_use]
    pub fn graded(&self, v_in: LogC4, linear: Option<Vec3>) -> LogC4 {
        self.node.apply(v_in, linear, None)
    }

    /// The step through a key: `v + kappa (G(v) - v)`, with the exact branches. A step at its identity and a key of exactly 0 give
    /// `v_in` without running anything; a key of exactly 1 gives `G(v)`.
    #[must_use]
    pub fn through_key(&self, v_in: LogC4, linear: Option<Vec3>, kappa: f64) -> LogC4 {
        if self.node.skips() || kappa == 0.0 {
            return v_in;
        }
        key_blend(v_in, self.graded(v_in, linear), kappa)
    }
}

/// A node ready to run: the gain, and the grade, warp and curves that are not the identity, and the mask
/// rows.
#[derive(Debug, Clone)]
pub(super) struct PreparedNode {
    /// Nothing to do: bypassed, or every step at its identity.
    skip: bool,
    gain: Option<Vec3>,
    grade: Option<Grade>,
    warp: Option<Warp>,
    curves: Option<BakedCurves>,
    /// A Colour Uniform node's live step; `None` for a corrector and for a node at its identity.
    uniform: Option<(Target, Amounts)>,
    /// Whether the node is a Colour Uniform node (live or not): its step kind is `ColorUniform`.
    is_uniform: bool,
    masks: PreparedMasks,
}

impl PreparedNode {
    pub(super) fn new(
        bypass: bool,
        trim: &Trim,
        grade: &GradeParams,
        warp: &WarpParams,
        curves: &CurveSet,
        uniform: Option<&UniformStep>,
        masks: &NodeMasks,
    ) -> Self {
        let gain = trim.gain();
        let grade = (!grade.is_identity()).then(|| Grade::new(grade));
        let warp = Some(Warp::new(warp)).filter(|w| !w.is_identity());
        let curves = (!curves.is_identity()).then(|| curves.bake());
        let live = uniform
            .filter(|u| !u.is_identity())
            .and_then(|u| u.target.map(|t| (t, u.amounts)));
        let skip = bypass
            || (gain.is_none()
                && grade.is_none()
                && warp.is_none()
                && curves.is_none()
                && live.is_none());
        Self {
            skip,
            uniform: live,
            is_uniform: uniform.is_some(),
            gain,
            grade,
            warp,
            curves,
            masks: masks.prepare(),
        }
    }

    /// Whether the node's picture is its input as it is: bypassed, or every step at its identity.
    pub(super) fn skips(&self) -> bool {
        self.skip
    }

    /// Whether the node is a Colour Uniform node (`StepKind::ColorUniform`).
    pub(super) fn is_uniform(&self) -> bool {
        self.is_uniform
    }

    /// The node's prepared mask rows.
    pub(super) fn masks(&self) -> &PreparedMasks {
        &self.masks
    }

    /// The node's mask `m` at a pixel (`docs/algorithms/06` section 3): `key` is the linked key's value,
    /// `v_in` the picture the node reads and `linear` that picture as linear AWG4 when it is known
    /// exactly (the Input's). The mask reads the node's input, never what the node made of it.
    pub(super) fn mask(
        &self,
        key: Option<f64>,
        v_in: LogC4,
        linear: Option<Vec3>,
        at: PixelAt<'_>,
    ) -> f64 {
        let l_in = if self.masks.needs_luma() {
            PreparedMasks::luma_of(v_in, linear)
        } else {
            0.0
        };
        self.masks.mask(key, v_in, l_in, at)
    }

    /// The node on one pixel: `v_in` is the picture it reads and `linear` that picture as linear
    /// AWG4 when it is known exactly (the Input's, which C7 made: no decode of an encode); the
    /// result is the node's LogC4 value before the mask blend. `main` receives the values after C9,
    /// C9b and C11.
    pub(super) fn apply(
        &self,
        v_in: LogC4,
        linear: Option<Vec3>,
        main: Option<&mut MainStages>,
    ) -> LogC4 {
        if self.skip {
            return v_in;
        }
        let mut linear = linear;
        let mut v = v_in;
        // 0. A Colour Uniform node's pull (`docs/32` sections 3 and 12a.1), in f64: first, on the node's input, so that the
        // target the person picked there is a fixed point of it. The corrector's steps then run on its result, whose exact
        // linear values are no longer known: they are decoded from it.
        if let Some((target, amounts)) = &self.uniform {
            v = LogC4(uniform::apply(v.0, Some(target), *amounts));
            linear = None;
        }
        // 1. The trims, in linear AWG4.
        if let Some(g) = self.gain {
            let lin = linear.unwrap_or_else(|| v.to_linear().0);
            let scaled = [lin[0] * g[0], lin[1] * g[1], lin[2] * g[2]];
            v = LinearAwg4(scaled).to_logc4();
            linear = Some(scaled);
        }
        // 2. C9, with the luma of the linear values entering it.
        if let Some(grade) = &self.grade {
            let lin = linear.unwrap_or_else(|| v.to_linear().0);
            v = grade.apply(v, grade_luma(LinearAwg4(lin)));
        }
        let c9 = v;
        // 3. C9b.
        if let Some(warp) = &self.warp {
            v = warp.apply(v);
        }
        let c9b = v;
        // 4. C11.
        if let Some(curves) = &self.curves {
            v = curves.apply(v);
        }
        if let Some(stages) = main {
            *stages = MainStages { c9, c9b, c11: v };
        }
        v
    }
}
