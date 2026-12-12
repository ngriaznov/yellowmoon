//! The patch of the node graph (`docs/23-nodes.md` section 3.7): a node-level patch, what Copy
//! settings takes, what a paste applies, the patch that undoes one and Reset.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Deserializer, Serialize};
use ym_color::wb::LightSource;
use ym_looks::library::LookId;

use super::agent::AgentGradeNode;
use super::blur::{BlurNode, BlurType};
use super::face::{FaceRefinementNode, FaceSettings};
use super::film::FilmNode;
use super::graph::Sanitiser;
use super::graph::{
    CorrectorNode, GraphError, InputNode, MAIN_ID, NodeGrade, NodeGraph, NodeId, NodeKind,
    NodeLink, NodePos, NodeTrim, OutputNode, node_fields,
};
use super::masks::{BrushMask, BrushStroke, MasksPatch};
use super::mixers::{BlendMode, MixerNode};
use super::relight::{LightType, RelightNode};
use super::removal::{RemovalNode, RemovalsPatch};
use super::uniform::{ColorUniformNode, TargetValue};
use super::{
    AutoOr, AutoSeeds, ColorBalancePatch, ColorWarp, ContrastSetting, Crop, CurvesPatch,
    DecodePatch, DevelopSettings, ExposureSetting, FieldRef, LensPatch, NoiseReductionManualPatch,
    NoiseReductionValue, OLD_FORM_KEYS, Orientation, PercentSetting, ResolvedSettings,
    RolloffPatch, SaturationSetting, SettingsError, SettingsField, SharpenManualPatch,
    SharpenValue, StageGroup, WhiteBalanceManualPatch, WhiteBalanceValue, double_option,
    percent_patch,
};

// ---------------------------------------------------------------------------------------------
// The patch types
// ---------------------------------------------------------------------------------------------

/// A corrector's trims to change.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrimPatch {
    /// New exposure trim in stops.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure_ev: Option<f64>,
    /// New temperature trim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// New tint trim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tint: Option<f64>,
}

/// A corrector's grade to change: the old patch's grade fields, under the same names.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GradePatch {
    /// New contrast: Auto (Reset), or Manual with its value. A plain number reads as Manual with
    /// that value, and 0 as Auto.
    #[serde(
        default,
        deserialize_with = "percent_patch",
        skip_serializing_if = "Option::is_none"
    )]
    pub contrast: Option<ContrastSetting>,
    /// New brightness.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brightness: Option<f64>,
    /// New highlights, read like `contrast`.
    #[serde(
        default,
        deserialize_with = "percent_patch",
        skip_serializing_if = "Option::is_none"
    )]
    pub highlights: Option<PercentSetting>,
    /// New shadows, read like `contrast`.
    #[serde(
        default,
        deserialize_with = "percent_patch",
        skip_serializing_if = "Option::is_none"
    )]
    pub shadows: Option<PercentSetting>,
    /// New white.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub white: Option<f64>,
    /// New black, read like `contrast`.
    #[serde(
        default,
        deserialize_with = "percent_patch",
        skip_serializing_if = "Option::is_none"
    )]
    pub black: Option<PercentSetting>,
    /// Colour-balance wheels to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_balance: Option<ColorBalancePatch>,
    /// New saturation, read like `contrast`.
    #[serde(
        default,
        deserialize_with = "percent_patch",
        skip_serializing_if = "Option::is_none"
    )]
    pub saturation: Option<SaturationSetting>,
    /// New colour warp: the whole list of pins.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_warp: Option<ColorWarp>,
    /// Curves to replace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curve: Option<CurvesPatch>,
}

impl GradePatch {
    /// The names of the fields the patch carries.
    fn names(&self) -> Vec<SettingsField> {
        let mut v = Vec::new();
        macro_rules! has {
            ($($f:ident => $n:expr),* $(,)?) => { $(if self.$f.is_some() { v.push($n); })* };
        }
        has!(
            contrast => SettingsField::Contrast, brightness => SettingsField::Brightness,
            highlights => SettingsField::Highlights, shadows => SettingsField::Shadows,
            white => SettingsField::White, black => SettingsField::Black,
            color_balance => SettingsField::ColorBalance, saturation => SettingsField::Saturation,
            color_warp => SettingsField::ColorWarp, curve => SettingsField::Curve,
        );
        v
    }

    /// Takes over the fields `other` sets.
    fn absorb(&mut self, other: Self) {
        macro_rules! take {
            ($($field:ident),* $(,)?) => {
                $(if other.$field.is_some() { self.$field = other.$field; })*
            };
        }
        take!(
            contrast,
            brightness,
            highlights,
            shadows,
            white,
            black,
            color_balance,
            saturation,
            color_warp,
            curve,
        );
    }

    /// Applies the patch to a grade.
    fn apply(&self, g: &mut super::graph::NodeGrade) {
        if let Some(v) = self.contrast {
            g.contrast = v;
        }
        if let Some(v) = self.brightness {
            g.brightness = v;
        }
        if let Some(v) = self.highlights {
            g.highlights = v;
        }
        if let Some(v) = self.shadows {
            g.shadows = v;
        }
        if let Some(v) = self.white {
            g.white = v;
        }
        if let Some(v) = self.black {
            g.black = v;
        }
        if let Some(cb) = &self.color_balance {
            if let Some(v) = cb.shadows {
                g.color_balance.shadows = v;
            }
            if let Some(v) = cb.midtones {
                g.color_balance.midtones = v;
            }
            if let Some(v) = cb.highlights {
                g.color_balance.highlights = v;
            }
        }
        if let Some(v) = self.saturation {
            g.saturation = v;
        }
        if let Some(v) = &self.color_warp {
            g.color_warp = v.clone();
        }
        if let Some(c) = &self.curve {
            if let Some(v) = &c.luma {
                g.curve.luma = v.clone();
            }
            if let Some(v) = &c.red {
                g.curve.red = v.clone();
            }
            if let Some(v) = &c.green {
                g.curve.green = v.clone();
            }
            if let Some(v) = &c.blue {
                g.curve.blue = v.clone();
            }
        }
    }
}

/// A Film node's `film` to change.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FilmStockPatch {
    /// New stock (a profile id).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stock: Option<String>,
    /// New film exposure in stops.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure_ev: Option<f64>,
}

/// A Film node's enlarger lights to change.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightsPatch {
    /// New cyan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c: Option<f64>,
    /// New magenta.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub m: Option<f64>,
    /// New yellow.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<f64>,
}

/// A Film node's `print` to change.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrintPatch {
    /// New paper; `null` is the stock's matching paper.
    #[serde(
        default,
        deserialize_with = "double_option",
        skip_serializing_if = "Option::is_none"
    )]
    pub paper: Option<Option<String>>,
    /// New print exposure in stops.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure_ev: Option<f64>,
    /// Lights to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lights: Option<LightsPatch>,
}

/// A Film node's `halation` to change.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HalationPatch {
    /// New amount, percent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amount: Option<f64>,
    /// New size, percent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<f64>,
}

/// A Film node's `grain` to change.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrainPatch {
    /// New amount, percent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amount: Option<f64>,
    /// New size, percent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<f64>,
    /// New seed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u32>,
}

/// A Colour Uniform node's `compress` to change: a partial object, each part read over what the node has.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UniformAmountsPatch {
    /// New Hue amount, percent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hue: Option<f64>,
    /// New Saturation amount, percent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saturation: Option<f64>,
    /// New Lightness amount, percent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lightness: Option<f64>,
}

/// A Blur node's `soft` group to change: a partial object, each part read over what the node has.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlurSoftPatch {
    /// New Radius, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<f64>,
}

/// A Blur node's `motion` group to change.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlurMotionPatch {
    /// New Length, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length: Option<f64>,
    /// New Angle, in degrees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub angle_deg: Option<f64>,
}

/// A Blur node's `zoom` group to change. Pick centre and a drag of the handle are one patch of `center`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlurZoomPatch {
    /// New Amount, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amount: Option<f64>,
    /// New centre, `[x, y]` in the photo frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub center: Option<[f64; 2]>,
}

/// A Relight node's `directional` group to change: a partial object, each part read over what the node has.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightDirectionalPatch {
    /// New Azimuth, in degrees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub azimuth_deg: Option<f64>,
    /// New Elevation, 0 to 90 degrees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elevation_deg: Option<f64>,
}

/// A Relight node's `point` group to change. Pick position and a drag of the handle are one patch of `position`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightPointPatch {
    /// New position, `[x, y]` in the photo frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<[f64; 2]>,
    /// New Height, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<f64>,
    /// New Reach, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reach: Option<f64>,
}

/// A Relight node's `spot` group to change.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightSpotPatch {
    /// New position, `[x, y]` in the photo frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<[f64; 2]>,
    /// New target, `[x, y]` in the photo frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<[f64; 2]>,
    /// New Height, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<f64>,
    /// New Reach, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reach: Option<f64>,
    /// New Beam angle, 10 to 120 degrees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beam_deg: Option<f64>,
    /// New Beam edge, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beam_edge: Option<f64>,
}

/// A Relight node's `fill` group to change.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightFillPatch {
    /// New Azimuth, in degrees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub azimuth_deg: Option<f64>,
    /// New Elevation, 0 to 90 degrees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elevation_deg: Option<f64>,
    /// New Spread, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spread: Option<f64>,
    /// New Occlusion, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occlusion: Option<f64>,
    /// New Radius, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<f64>,
}

/// A Relight node's `light` group to change: a partial group over what the node has (`docs/36` section 6.3). A drag of a slider
/// is one of these per frame; a pick or a drag of a handle is one patch of a position or a target.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightPatch {
    /// The new type.
    #[serde(default, rename = "type", skip_serializing_if = "Option::is_none")]
    pub light_type: Option<LightType>,
    /// New Softness, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub softness: Option<f64>,
    /// Directional's values to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub directional: Option<LightDirectionalPatch>,
    /// Point's values to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point: Option<LightPointPatch>,
    /// Spot's values to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spot: Option<LightSpotPatch>,
    /// Fill's values to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fill: Option<LightFillPatch>,
}

impl LightPatch {
    /// Whether the patch changes nothing: no part, or only empty groups.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.light_type.is_none()
            && self.softness.is_none()
            && self
                .directional
                .is_none_or(|g| g == LightDirectionalPatch::default())
            && self.point.is_none_or(|g| g == LightPointPatch::default())
            && self.spot.is_none_or(|g| g == LightSpotPatch::default())
            && self.fill.is_none_or(|g| g == LightFillPatch::default())
    }

    /// Takes over the parts `other` sets, group by group and value by value.
    fn absorb(&mut self, other: Self) {
        if other.light_type.is_some() {
            self.light_type = other.light_type;
        }
        if other.softness.is_some() {
            self.softness = other.softness;
        }
        macro_rules! merge {
            ($group:ident, $ty:ident { $($f:ident),* }) => {
                if let Some(o) = other.$group {
                    let mine = self.$group.get_or_insert_with($ty::default);
                    $(if o.$f.is_some() { mine.$f = o.$f; })*
                }
            };
        }
        merge!(
            directional,
            LightDirectionalPatch {
                azimuth_deg,
                elevation_deg
            }
        );
        merge!(
            point,
            LightPointPatch {
                position,
                height,
                reach
            }
        );
        merge!(
            spot,
            LightSpotPatch {
                position,
                target,
                height,
                reach,
                beam_deg,
                beam_edge
            }
        );
        merge!(
            fill,
            LightFillPatch {
                azimuth_deg,
                elevation_deg,
                spread,
                occlusion,
                radius
            }
        );
    }

    /// Every value of `light`, so that the patch sets the whole group.
    #[must_use]
    pub fn whole(l: &super::relight::RelightLight) -> Self {
        Self {
            light_type: Some(l.light_type),
            softness: Some(l.softness),
            directional: Some(LightDirectionalPatch {
                azimuth_deg: Some(l.directional.azimuth_deg),
                elevation_deg: Some(l.directional.elevation_deg),
            }),
            point: Some(LightPointPatch {
                position: Some(l.point.position),
                height: Some(l.point.height),
                reach: Some(l.point.reach),
            }),
            spot: Some(LightSpotPatch {
                position: Some(l.spot.position),
                target: Some(l.spot.target),
                height: Some(l.spot.height),
                reach: Some(l.spot.reach),
                beam_deg: Some(l.spot.beam_deg),
                beam_edge: Some(l.spot.beam_edge),
            }),
            fill: Some(LightFillPatch {
                azimuth_deg: Some(l.fill.azimuth_deg),
                elevation_deg: Some(l.fill.elevation_deg),
                spread: Some(l.fill.spread),
                occlusion: Some(l.fill.occlusion),
                radius: Some(l.fill.radius),
            }),
        }
    }

    /// Applies the parts the patch sets to `l`.
    fn apply(&self, l: &mut super::relight::RelightLight) {
        if let Some(v) = self.light_type {
            l.light_type = v;
        }
        if let Some(v) = self.softness {
            l.softness = v;
        }
        macro_rules! set {
            ($dst:expr, $src:expr, $($f:ident),*) => { $(if let Some(v) = $src.$f { $dst.$f = v; })* };
        }
        if let Some(g) = &self.directional {
            set!(l.directional, g, azimuth_deg, elevation_deg);
        }
        if let Some(g) = &self.point {
            set!(l.point, g, position, height, reach);
        }
        if let Some(g) = &self.spot {
            set!(
                l.spot, g, position, target, height, reach, beam_deg, beam_edge
            );
        }
        if let Some(g) = &self.fill {
            set!(
                l.fill,
                g,
                azimuth_deg,
                elevation_deg,
                spread,
                occlusion,
                radius
            );
        }
    }
}

/// A Face Refinement node's `all` to change: the amounts every face takes while "Same for all faces" is on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaceSettingsPatch {
    /// New Blemish, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blemish: Option<f64>,
    /// New Dark circles, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dark_circles: Option<f64>,
    /// New Even skin, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub even_skin: Option<f64>,
    /// New Texture, -100 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texture: Option<f64>,
    /// New Skin contrast, -100 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skin_contrast: Option<f64>,
    /// New Shadow desaturation, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shadow_desaturation: Option<f64>,
    /// New Shine removal, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shine_removal: Option<f64>,
    /// New Teeth whitening, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teeth_whitening: Option<f64>,
    /// New Teeth desaturation, 0 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teeth_desaturation: Option<f64>,
    /// New Teeth gamma, -100 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teeth_gamma: Option<f64>,
}

impl FaceSettingsPatch {
    /// A patch that carries every value of `s`.
    #[must_use]
    pub fn whole(s: &FaceSettings) -> Self {
        Self {
            blemish: Some(s.blemish),
            dark_circles: Some(s.dark_circles),
            even_skin: Some(s.even_skin),
            texture: Some(s.texture),
            skin_contrast: Some(s.skin_contrast),
            shadow_desaturation: Some(s.shadow_desaturation),
            shine_removal: Some(s.shine_removal),
            teeth_whitening: Some(s.teeth_whitening),
            teeth_desaturation: Some(s.teeth_desaturation),
            teeth_gamma: Some(s.teeth_gamma),
        }
    }

    fn apply(&self, s: &mut FaceSettings) {
        macro_rules! set {
            ($($f:ident),*) => { $(if let Some(v) = self.$f { s.$f = v; })* };
        }
        set!(
            blemish,
            dark_circles,
            even_skin,
            texture,
            skin_contrast,
            shadow_desaturation,
            shine_removal,
            teeth_whitening,
            teeth_desaturation,
            teeth_gamma
        );
    }
}

/// A Face Refinement node's `protect` to change: the strokes of a Brush row, under the same names
/// (`strokes`, `strokes_append`, `strokes_keep`) and the three edge amounts.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProtectPatch {
    /// The strokes, replaced whole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strokes: Option<Vec<BrushStroke>>,
    /// Strokes added after the existing ones.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strokes_append: Option<Vec<BrushStroke>>,
    /// Keep only the first n strokes (the inverse of an append).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strokes_keep: Option<usize>,
    /// Feather, 0 to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feather: Option<f64>,
    /// Grow, -1 to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grow: Option<f64>,
    /// Refine edges, 0 to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refine: Option<f64>,
}

impl ProtectPatch {
    /// A patch that carries the whole plane.
    #[must_use]
    pub fn whole(b: &BrushMask) -> Self {
        Self {
            strokes: Some(b.strokes.clone()),
            strokes_append: None,
            strokes_keep: None,
            feather: Some(b.feather),
            grow: Some(b.grow),
            refine: Some(b.refine),
        }
    }

    fn apply(&self, b: &mut BrushMask) {
        if let Some(v) = self.feather {
            b.feather = v;
        }
        if let Some(v) = self.grow {
            b.grow = v;
        }
        if let Some(v) = self.refine {
            b.refine = v;
        }
        if let Some(v) = &self.strokes {
            b.strokes.clone_from(v);
        }
        // Keep first, then append: an undo of an append is a keep, and a redo an append (as a Brush row).
        if let Some(n) = self.strokes_keep {
            b.strokes.truncate(n);
        }
        if let Some(v) = &self.strokes_append {
            b.strokes.extend(v.iter().cloned());
        }
    }
}

/// A partial of one node's fields (`docs/23` section 3.7). It is one flat object whatever the kind:
/// the fields of every kind are here, and a field the node's kind does not have is refused when the
/// patch is applied ("A corrector has no field called “exposure”."). A node the graph does not have
/// is added when `kind` is given.
///
/// Nested objects (`decode`, `rolloff`, `lens`, `trim`, `grade`, `color_balance` and `curve`) may
/// carry only the parts to change, and a manual `white_balance`, `sharpen` or `noise_reduction` may
/// leave out a part, which keeps its current resolved value. `crop: null` and `white_pick: null`
/// clear the Input's field.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodePatch {
    /// The node's kind: needed to add a node, and refused when it is not the node's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<NodeKind>,
    /// The card's place.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pos: Option<NodePos>,

    // The Input.
    /// New exposure (Manual to set it, Auto to reset it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure: Option<ExposureSetting>,
    /// New light preset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light_source: Option<LightSource>,
    /// New white balance; a manual one may leave out Kelvin or tint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub white_balance: Option<AutoOr<WhiteBalanceManualPatch>>,
    /// New white pick; `Some(None)` (JSON `null`) clears it. A pick also sets `light_source` and
    /// `white_balance` to Auto unless the same patch says otherwise: the picked spot then renders
    /// neutral, and the Kelvin and tint rows show the picked light (`docs/11` section Pick white).
    #[serde(
        default,
        deserialize_with = "double_option",
        skip_serializing_if = "Option::is_none"
    )]
    pub white_pick: Option<Option<[f64; 2]>>,
    /// RAW › Range amounts to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rolloff: Option<RolloffPatch>,
    /// Decode switches to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode: Option<DecodePatch>,
    /// New noise reduction; a manual one may leave out a part.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_reduction: Option<AutoOr<NoiseReductionManualPatch>>,
    /// New sharpening; a manual one may leave out a part.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sharpen: Option<AutoOr<SharpenManualPatch>>,
    /// Lens parts to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lens: Option<LensPatch>,
    /// New crop; `Some(None)` (JSON `null`) removes it.
    #[serde(
        default,
        deserialize_with = "double_option",
        skip_serializing_if = "Option::is_none"
    )]
    pub crop: Option<Option<Crop>>,
    /// New orientation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orientation: Option<Orientation>,

    // The Output.
    /// New look.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub look: Option<LookId>,
    /// New look intensity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub look_intensity: Option<f64>,
    /// New output sharpening amount, percent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_sharpening: Option<f64>,

    // A corrector.
    /// New name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Bypass on or off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bypass: Option<bool>,
    /// Trims to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trim: Option<TrimPatch>,
    /// Grade fields to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grade: Option<GradePatch>,
    /// Masks to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub masks: Option<MasksPatch>,

    // A Film node (`docs/24` section 4.5); `name`, `bypass` and `masks` above are its too.
    /// The negative to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub film: Option<FilmStockPatch>,
    /// The enlarger and the paper to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub print: Option<PrintPatch>,
    /// Halation to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub halation: Option<HalationPatch>,
    /// Grain to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grain: Option<GrainPatch>,
    /// New Strength, percent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strength: Option<f64>,

    // A Face Refinement node (`docs/27` section 10); `name`, `bypass` and `masks` above are its too.
    /// "Same for all faces" on or off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub same_for_all: Option<bool>,
    /// The amounts every face takes while "Same for all faces" is on, to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub all: Option<FaceSettingsPatch>,
    /// The settings per face, replaced whole (index = face number - 1). An entry that leaves out an amount takes
    /// its default, so a patch of the list carries every value it means.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub faces: Option<Vec<FaceSettings>>,
    /// The protection plane to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protect: Option<ProtectPatch>,

    // A Colour Uniform node (`docs/32` section 5.3); `name`, `bypass` and `masks` above are its too.
    /// The target colour, replaced whole (all three numbers); `null` clears it.
    #[serde(
        default,
        deserialize_with = "double_option",
        skip_serializing_if = "Option::is_none"
    )]
    pub target: Option<Option<TargetValue>>,
    /// The amounts to change; a part left out keeps the node's value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compress: Option<UniformAmountsPatch>,

    // A Blur node (`docs/33` section 5.3); `name`, `bypass` and `masks` above are its too, and so is `lens` (its own parts).
    /// The Blur node's new type.
    #[serde(default, rename = "type", skip_serializing_if = "Option::is_none")]
    pub blur_type: Option<BlurType>,
    /// Soft's values to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soft: Option<BlurSoftPatch>,
    /// Motion's values to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion: Option<BlurMotionPatch>,
    /// Zoom's values to change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zoom: Option<BlurZoomPatch>,
    /// Respect mask edges on or off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub respect_mask_edges: Option<bool>,

    // A Relight node (`docs/36` section 6.3); `name`, `bypass`, `trim`, `grade` and `masks` above are its too.
    /// The light to change: a partial group over what the node has.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light: Option<LightPatch>,

    // An Object Removal node (`docs/37` section 6.3); `name` and `bypass` above are its too.
    /// The removals to change: a list patch (add, change by id, remove, reorder, or the whole list).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub removals: Option<RemovalsPatch>,

    // A Layer (`docs/25` section 2.1); `name` and `bypass` above are the four mixer kinds' too.
    /// New blend mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<BlendMode>,
    /// New opacity, 0 to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opacity: Option<f64>,

    // Every numbered node: its note (`docs/35` section 2.1).
    /// The node's new note, at most 240 characters; an empty one clears it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,

    // A Reference Grade node (`docs/35` section 11); `name`, `bypass`, `strength` (0 to 1 here) and `note` above are its too.
    /// The agent's sentence for the look, at most 240 characters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// A patch of the inner graph, with the shape of a [`SettingsPatch`]: the inner nodes by their own ids, the inner nodes to
    /// remove and the inner links.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<Box<SettingsPatch>>,
}

/// A node-level patch of a photo's settings (`update_settings(photo_id, patch)`), `docs/23`
/// section 3.7: `nodes` maps ids to node patches, `remove` lists nodes to delete (their links go
/// with them) and `links`, when present, replaces the links whole. A patch is atomic.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct SettingsPatch {
    /// Node patches by id (`"input"`, `"output"`, `"1"`, `"2"`, …).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub nodes: BTreeMap<NodeId, NodePatch>,
    /// The corrector nodes to delete.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remove: Vec<NodeId>,
    /// The links, replacing the photo's whole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub links: Option<Vec<NodeLink>>,
}

/// The JSON of a [`SettingsPatch`], as serde reads it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PatchDocument {
    #[serde(default)]
    nodes: BTreeMap<NodeId, NodePatch>,
    #[serde(default)]
    remove: Vec<NodeId>,
    #[serde(default)]
    links: Option<Vec<NodeLink>>,
}

impl<'de> Deserialize<'de> for SettingsPatch {
    /// A patch is `{ nodes, remove, links }`. A flat patch in the form of Yellowmoon 0.1 (every key a
    /// field of it) is refused with the sentence of [`SettingsError::OldForm`].
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        if let serde_json::Value::Object(map) = &value
            && !map.is_empty()
            && map.keys().all(|k| OLD_FORM_KEYS.contains(&k.as_str()))
        {
            return Err(serde::de::Error::custom(SettingsError::OldForm));
        }
        if let Some(nodes) = value.get("nodes").and_then(serde_json::Value::as_object) {
            for (key, node) in nodes {
                let name = match key.parse::<u32>() {
                    Ok(n) => format!("Node {n}"),
                    Err(_) => format!("The {key}"),
                };
                super::masks::check_combine(node.get("masks"), &name)
                    .map_err(serde::de::Error::custom)?;
            }
        }
        let doc: PatchDocument = serde_json::from_value(value).map_err(serde::de::Error::custom)?;
        Ok(Self {
            nodes: doc.nodes,
            remove: doc.remove,
            links: doc.links,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Which fields a node patch names
// ---------------------------------------------------------------------------------------------

impl NodePatch {
    /// The fields the patch carries, as the names the unknown-field rule uses (`kind` and `pos`
    /// are common to every kind and are not listed).
    fn field_names(&self) -> Vec<&'static str> {
        let mut v = Vec::new();
        macro_rules! has {
            ($($f:ident => $n:expr),* $(,)?) => { $(if self.$f.is_some() { v.push($n); })* };
        }
        has!(
            exposure => "exposure", light_source => "light_source",
            white_balance => "white_balance", white_pick => "white_pick", rolloff => "rolloff",
            decode => "decode", noise_reduction => "noise_reduction", sharpen => "sharpen",
            lens => "lens", crop => "crop", orientation => "orientation", look => "look",
            look_intensity => "look_intensity", output_sharpening => "output_sharpening",
            name => "name", bypass => "bypass", trim => "trim", grade => "grade", masks => "masks",
            film => "film", print => "print", halation => "halation", grain => "grain",
            strength => "strength", same_for_all => "same_for_all", all => "all", faces => "faces",
            protect => "protect", target => "target", compress => "compress", mode => "mode",
            opacity => "opacity", blur_type => "type", soft => "soft", motion => "motion",
            zoom => "zoom", respect_mask_edges => "respect_mask_edges", light => "light",
            removals => "removals", note => "note",
            summary => "summary", graph => "graph",
        );
        v
    }

    /// Whether the patch names this field of its node (`grade.*` fields are named through
    /// `grade`).
    fn touches(&self, field: SettingsField) -> bool {
        match field {
            SettingsField::Exposure => self.exposure.is_some(),
            SettingsField::LightSource => self.light_source.is_some(),
            SettingsField::WhiteBalance => self.white_balance.is_some(),
            SettingsField::WhitePick => self.white_pick.is_some(),
            SettingsField::Rolloff => self.rolloff.is_some(),
            SettingsField::Decode => self.decode.is_some(),
            SettingsField::NoiseReduction => self.noise_reduction.is_some(),
            SettingsField::Sharpen => self.sharpen.is_some(),
            SettingsField::Lens => self.lens.as_ref().is_some_and(LensPatch::has_input_parts),
            SettingsField::Crop => self.crop.is_some(),
            SettingsField::Orientation => self.orientation.is_some(),
            SettingsField::Look => self.look.is_some(),
            SettingsField::LookIntensity => self.look_intensity.is_some(),
            SettingsField::OutputSharpening => self.output_sharpening.is_some(),
            SettingsField::Name => self.name.is_some(),
            SettingsField::Bypass => self.bypass.is_some(),
            SettingsField::Pos => self.pos.is_some(),
            SettingsField::Trim => self.trim.is_some(),
            SettingsField::Masks => self.masks.is_some(),
            SettingsField::Film => self.film.is_some(),
            SettingsField::Print => self.print.is_some(),
            SettingsField::Halation => self.halation.is_some(),
            SettingsField::Grain => self.grain.is_some(),
            SettingsField::Strength => self.strength.is_some(),
            SettingsField::SameForAll => self.same_for_all.is_some(),
            SettingsField::AllFaces => self.all.is_some(),
            SettingsField::Faces => self.faces.is_some(),
            SettingsField::Protect => self.protect.is_some(),
            SettingsField::Target => self.target.is_some(),
            SettingsField::Compress => self.compress.is_some(),
            SettingsField::BlurType => self.blur_type.is_some(),
            SettingsField::Soft => self.soft.is_some(),
            SettingsField::BlurLens => self.lens.as_ref().is_some_and(LensPatch::has_blur_parts),
            SettingsField::Motion => self.motion.is_some(),
            SettingsField::Zoom => self.zoom.is_some(),
            SettingsField::RespectMaskEdges => self.respect_mask_edges.is_some(),
            SettingsField::Light => self.light.is_some(),
            SettingsField::Removals => self.removals.is_some(),
            SettingsField::Mode => self.mode.is_some(),
            SettingsField::Opacity => self.opacity.is_some(),
            SettingsField::Note => self.note.is_some(),
            SettingsField::Summary => self.summary.is_some(),
            SettingsField::Graph => self.graph.is_some(),
            grade_field => self
                .grade
                .as_ref()
                .is_some_and(|g| g.names().contains(&grade_field)),
        }
    }

    /// True when the patch changes nothing: it has no field, or only empty nested patches.
    fn says_nothing(&self) -> bool {
        let mut p = self.clone();
        if p.grade
            .as_ref()
            .is_some_and(|g| *g == GradePatch::default())
        {
            p.grade = None;
        }
        if p.trim.as_ref().is_some_and(|t| *t == TrimPatch::default()) {
            p.trim = None;
        }
        if p.masks
            .as_ref()
            .is_some_and(|m| *m == MasksPatch::default())
        {
            p.masks = None;
        }
        if p.film
            .as_ref()
            .is_some_and(|m| *m == FilmStockPatch::default())
        {
            p.film = None;
        }
        if p.print
            .as_ref()
            .is_some_and(|m| *m == PrintPatch::default())
        {
            p.print = None;
        }
        if p.halation
            .as_ref()
            .is_some_and(|m| *m == HalationPatch::default())
        {
            p.halation = None;
        }
        if p.grain
            .as_ref()
            .is_some_and(|m| *m == GrainPatch::default())
        {
            p.grain = None;
        }
        if p.all
            .as_ref()
            .is_some_and(|m| *m == FaceSettingsPatch::default())
        {
            p.all = None;
        }
        if p.protect
            .as_ref()
            .is_some_and(|m| *m == ProtectPatch::default())
        {
            p.protect = None;
        }
        if p.compress
            .as_ref()
            .is_some_and(|m| *m == UniformAmountsPatch::default())
        {
            p.compress = None;
        }
        if p.soft
            .as_ref()
            .is_some_and(|m| *m == BlurSoftPatch::default())
        {
            p.soft = None;
        }
        if p.motion
            .as_ref()
            .is_some_and(|m| *m == BlurMotionPatch::default())
        {
            p.motion = None;
        }
        if p.zoom
            .as_ref()
            .is_some_and(|m| *m == BlurZoomPatch::default())
        {
            p.zoom = None;
        }
        if p.light.as_ref().is_some_and(LightPatch::is_empty) {
            p.light = None;
        }
        if p.removals.as_ref().is_some_and(RemovalsPatch::is_empty) {
            p.removals = None;
        }
        if p.graph.as_ref().is_some_and(|g| g.is_empty()) {
            p.graph = None;
        }

        p == NodePatch::default()
    }

    /// Takes over the fields `other` sets (grade fields merge one by one).
    fn absorb(&mut self, other: Self) {
        macro_rules! take {
            ($($field:ident),* $(,)?) => {
                $(if other.$field.is_some() { self.$field = other.$field; })*
            };
        }
        take!(
            kind,
            pos,
            exposure,
            light_source,
            white_balance,
            white_pick,
            rolloff,
            decode,
            noise_reduction,
            sharpen,
            lens,
            crop,
            orientation,
            look,
            look_intensity,
            output_sharpening,
            name,
            bypass,
            trim,
            masks,
            film,
            print,
            halation,
            grain,
            strength,
            same_for_all,
            all,
            faces,
            protect,
            target,
            compress,
            mode,
            opacity,
            blur_type,
            soft,
            motion,
            zoom,
            respect_mask_edges,
            note,
            summary,
            graph,
        );
        if let Some(r) = other.removals {
            match &mut self.removals {
                Some(mine) => mine.absorb(r),
                None => self.removals = Some(r),
            }
        }
        if let Some(l) = other.light {
            match &mut self.light {
                Some(mine) => mine.absorb(l),
                None => self.light = Some(l),
            }
        }
        if let Some(g) = other.grade {
            match &mut self.grade {
                Some(mine) => mine.absorb(g),
                None => self.grade = Some(g),
            }
        }
    }

    /// The patch that carries one field of an Input.
    fn of_input_field(n: &InputNode, field: SettingsField) -> Option<Self> {
        let mut p = Self::default();
        match field {
            SettingsField::Exposure => p.exposure = Some(n.exposure),
            SettingsField::LightSource => p.light_source = Some(n.light_source),
            SettingsField::WhiteBalance => {
                p.white_balance = Some(match n.white_balance {
                    AutoOr::Auto => AutoOr::Auto,
                    AutoOr::Manual(m) => AutoOr::Manual(WhiteBalanceManualPatch {
                        kelvin: Some(m.kelvin),
                        tint: Some(m.tint),
                    }),
                });
            }
            SettingsField::WhitePick => p.white_pick = Some(n.white_pick),
            SettingsField::Rolloff => {
                p.rolloff = Some(RolloffPatch {
                    highlights: Some(n.rolloff.highlights),
                    low_light: Some(n.rolloff.low_light),
                });
            }
            SettingsField::Decode => {
                p.decode = Some(DecodePatch {
                    neural_demosaic: Some(n.decode.neural_demosaic),
                    highlight_recovery: Some(n.decode.highlight_recovery),
                    lens_corrections: Some(n.decode.lens_corrections),
                    chromatic_aberration: Some(n.decode.chromatic_aberration),
                });
            }
            SettingsField::NoiseReduction => {
                p.noise_reduction = Some(match n.noise_reduction {
                    AutoOr::Auto => AutoOr::Auto,
                    AutoOr::Manual(m) => AutoOr::Manual(NoiseReductionManualPatch {
                        luminance: Some(m.luminance),
                        color: Some(m.color),
                        detail: Some(m.detail),
                    }),
                });
            }
            SettingsField::Sharpen => {
                p.sharpen = Some(match n.sharpen {
                    AutoOr::Auto => AutoOr::Auto,
                    AutoOr::Manual(m) => AutoOr::Manual(SharpenManualPatch {
                        amount: Some(m.amount),
                        radius_px: Some(m.radius_px),
                    }),
                });
            }
            SettingsField::Lens => {
                p.lens = Some(LensPatch {
                    kind: Some(n.lens.kind),
                    flares: Some(n.lens.flares),
                    edges: Some(n.lens.edges),
                    anamorphic: Some(n.lens.anamorphic),
                    ..LensPatch::default()
                });
            }
            SettingsField::Crop => p.crop = Some(n.crop),
            SettingsField::Orientation => p.orientation = Some(n.orientation),
            SettingsField::Pos => p.pos = Some(n.pos),
            _ => return None,
        }
        Some(p)
    }

    /// The patch that carries one field of an Output.
    fn of_output_field(n: &OutputNode, field: SettingsField) -> Option<Self> {
        let mut p = Self::default();
        match field {
            SettingsField::Look => p.look = Some(n.look.clone()),
            SettingsField::LookIntensity => p.look_intensity = Some(n.look_intensity),
            SettingsField::OutputSharpening => p.output_sharpening = Some(n.output_sharpening),
            SettingsField::Pos => p.pos = Some(n.pos),
            _ => return None,
        }
        Some(p)
    }

    /// The patch that carries one field of a corrector.
    fn of_corrector_field(n: &CorrectorNode, field: SettingsField) -> Option<Self> {
        let mut p = Self::default();
        match field {
            SettingsField::Name => p.name = Some(n.name.clone()),
            SettingsField::Bypass => p.bypass = Some(n.bypass),
            SettingsField::Pos => p.pos = Some(n.pos),
            SettingsField::Note => p.note = Some(n.note.clone()),
            SettingsField::Masks => {
                p.masks = Some(MasksPatch {
                    invert: Some(n.masks.invert),
                    combine: Some(n.masks.combine),
                    items: Some(n.masks.items.clone()),
                    edit: None,
                });
            }
            _ => return Self::of_graded_field(&n.trim, &n.grade, field),
        }
        Some(p)
    }

    /// The patch that carries one trim or grade field: the one place that turns them into a patch, for a corrector and for a
    /// Colour Uniform node (`docs/32` section 12a.3).
    fn of_graded_field(trim: &NodeTrim, grade: &NodeGrade, field: SettingsField) -> Option<Self> {
        let mut p = Self::default();
        let mut g = GradePatch::default();
        let g_ = grade;
        match field {
            SettingsField::Trim => {
                p.trim = Some(TrimPatch {
                    exposure_ev: Some(trim.exposure_ev),
                    temperature: Some(trim.temperature),
                    tint: Some(trim.tint),
                });
            }
            SettingsField::Contrast => g.contrast = Some(g_.contrast),
            SettingsField::Brightness => g.brightness = Some(g_.brightness),
            SettingsField::Highlights => g.highlights = Some(g_.highlights),
            SettingsField::Shadows => g.shadows = Some(g_.shadows),
            SettingsField::White => g.white = Some(g_.white),
            SettingsField::Black => g.black = Some(g_.black),
            SettingsField::ColorBalance => {
                g.color_balance = Some(ColorBalancePatch {
                    shadows: Some(g_.color_balance.shadows),
                    midtones: Some(g_.color_balance.midtones),
                    highlights: Some(g_.color_balance.highlights),
                });
            }
            SettingsField::Saturation => g.saturation = Some(g_.saturation),
            SettingsField::ColorWarp => g.color_warp = Some(g_.color_warp.clone()),
            SettingsField::Curve => {
                g.curve = Some(CurvesPatch {
                    luma: Some(g_.curve.luma.clone()),
                    red: Some(g_.curve.red.clone()),
                    green: Some(g_.curve.green.clone()),
                    blue: Some(g_.curve.blue.clone()),
                });
            }
            _ => return None,
        }
        if g != GradePatch::default() {
            p.grade = Some(g);
        }
        Some(p)
    }

    /// The patch that carries one field of a Film node.
    fn of_film_field(n: &FilmNode, field: SettingsField) -> Option<Self> {
        let mut p = Self::default();
        match field {
            SettingsField::Name => p.name = Some(n.name.clone()),
            SettingsField::Bypass => p.bypass = Some(n.bypass),
            SettingsField::Pos => p.pos = Some(n.pos),
            SettingsField::Note => p.note = Some(n.note.clone()),
            SettingsField::Masks => {
                p.masks = Some(MasksPatch {
                    invert: Some(n.masks.invert),
                    combine: Some(n.masks.combine),
                    items: Some(n.masks.items.clone()),
                    edit: None,
                });
            }
            SettingsField::Film => {
                p.film = Some(FilmStockPatch {
                    stock: Some(n.film.stock.clone()),
                    exposure_ev: Some(n.film.exposure_ev),
                });
            }
            SettingsField::Print => {
                p.print = Some(PrintPatch {
                    paper: Some(n.print.paper.clone()),
                    exposure_ev: Some(n.print.exposure_ev),
                    lights: Some(LightsPatch {
                        c: Some(n.print.lights.c),
                        m: Some(n.print.lights.m),
                        y: Some(n.print.lights.y),
                    }),
                });
            }
            SettingsField::Halation => {
                p.halation = Some(HalationPatch {
                    amount: Some(n.halation.amount),
                    size: Some(n.halation.size),
                });
            }
            SettingsField::Grain => {
                p.grain = Some(GrainPatch {
                    amount: Some(n.grain.amount),
                    size: Some(n.grain.size),
                    seed: Some(n.grain.seed),
                });
            }
            SettingsField::Strength => p.strength = Some(n.strength),
            _ => return None,
        }
        Some(p)
    }

    /// The patch that carries one field of a Face Refinement node.
    fn of_face_field(n: &FaceRefinementNode, field: SettingsField) -> Option<Self> {
        let mut p = Self::default();
        match field {
            SettingsField::Name => p.name = Some(n.name.clone()),
            SettingsField::Bypass => p.bypass = Some(n.bypass),
            SettingsField::Pos => p.pos = Some(n.pos),
            SettingsField::Note => p.note = Some(n.note.clone()),
            SettingsField::Masks => {
                p.masks = Some(MasksPatch {
                    invert: Some(n.masks.invert),
                    combine: Some(n.masks.combine),
                    items: Some(n.masks.items.clone()),
                    edit: None,
                });
            }
            SettingsField::SameForAll => p.same_for_all = Some(n.same_for_all),
            SettingsField::AllFaces => p.all = Some(FaceSettingsPatch::whole(&n.all)),
            SettingsField::Faces => p.faces = Some(n.faces.clone()),
            SettingsField::Protect => p.protect = Some(ProtectPatch::whole(&n.protect)),
            _ => return None,
        }
        Some(p)
    }

    /// A patch that holds every field of a Face Refinement node, with its `kind`, so that it adds the node when the
    /// photo does not have it.
    #[must_use]
    pub fn whole_face_refinement(n: &FaceRefinementNode) -> Self {
        let mut p = Self {
            kind: Some(NodeKind::FaceRefinement),
            ..Self::default()
        };
        for f in SettingsField::ALL {
            if f.belongs_to(NodeKind::FaceRefinement)
                && let Some(one) = Self::of_face_field(n, f)
            {
                p.absorb(one);
            }
        }
        p
    }

    /// The patch that carries one field of a Colour Uniform node.
    fn of_color_uniform_field(n: &ColorUniformNode, field: SettingsField) -> Option<Self> {
        let mut p = Self::default();
        match field {
            SettingsField::Name => p.name = Some(n.name.clone()),
            SettingsField::Bypass => p.bypass = Some(n.bypass),
            SettingsField::Pos => p.pos = Some(n.pos),
            SettingsField::Note => p.note = Some(n.note.clone()),
            SettingsField::Masks => {
                p.masks = Some(MasksPatch {
                    invert: Some(n.masks.invert),
                    combine: Some(n.masks.combine),
                    items: Some(n.masks.items.clone()),
                    edit: None,
                });
            }
            SettingsField::Target => p.target = Some(n.target),
            SettingsField::Compress => {
                p.compress = Some(UniformAmountsPatch {
                    hue: Some(n.compress.hue),
                    saturation: Some(n.compress.saturation),
                    lightness: Some(n.compress.lightness),
                });
            }
            _ => return Self::of_graded_field(&n.trim, &n.grade, field),
        }
        Some(p)
    }

    /// A patch that holds every field of a Colour Uniform node, with its `kind`, so that it adds the node when the photo
    /// does not have it.
    #[must_use]
    pub fn whole_color_uniform(n: &ColorUniformNode) -> Self {
        let mut p = Self {
            kind: Some(NodeKind::ColorUniform),
            ..Self::default()
        };
        for f in SettingsField::ALL {
            if f.belongs_to(NodeKind::ColorUniform)
                && let Some(one) = Self::of_color_uniform_field(n, f)
            {
                p.absorb(one);
            }
        }
        p
    }

    /// The patch that carries one field of a Blur node.
    fn of_blur_field(n: &BlurNode, field: SettingsField) -> Option<Self> {
        let mut p = Self::default();
        match field {
            SettingsField::Name => p.name = Some(n.name.clone()),
            SettingsField::Bypass => p.bypass = Some(n.bypass),
            SettingsField::Pos => p.pos = Some(n.pos),
            SettingsField::Note => p.note = Some(n.note.clone()),
            SettingsField::Masks => {
                p.masks = Some(MasksPatch {
                    invert: Some(n.masks.invert),
                    combine: Some(n.masks.combine),
                    items: Some(n.masks.items.clone()),
                    edit: None,
                });
            }
            SettingsField::BlurType => p.blur_type = Some(n.blur_type),
            SettingsField::Soft => {
                p.soft = Some(BlurSoftPatch {
                    radius: Some(n.soft.radius),
                });
            }
            SettingsField::BlurLens => {
                p.lens = Some(LensPatch {
                    radius: Some(n.lens.radius),
                    blades: Some(n.lens.blades),
                    rotation_deg: Some(n.lens.rotation_deg),
                    highlights: Some(n.lens.highlights),
                    ..LensPatch::default()
                });
            }
            SettingsField::Motion => {
                p.motion = Some(BlurMotionPatch {
                    length: Some(n.motion.length),
                    angle_deg: Some(n.motion.angle_deg),
                });
            }
            SettingsField::Zoom => {
                p.zoom = Some(BlurZoomPatch {
                    amount: Some(n.zoom.amount),
                    center: Some(n.zoom.center),
                });
            }
            SettingsField::RespectMaskEdges => p.respect_mask_edges = Some(n.respect_mask_edges),
            _ => return None,
        }
        Some(p)
    }

    /// A patch that holds every field of a Blur node, with its `kind`, so that it adds the node when the photo does not
    /// have it.
    #[must_use]
    pub fn whole_blur(n: &BlurNode) -> Self {
        let mut p = Self {
            kind: Some(NodeKind::Blur),
            ..Self::default()
        };
        for f in SettingsField::ALL {
            if f.belongs_to(NodeKind::Blur)
                && let Some(one) = Self::of_blur_field(n, f)
            {
                p.absorb(one);
            }
        }
        p
    }

    /// The patch that carries one field of a Relight node.
    fn of_relight_field(n: &RelightNode, field: SettingsField) -> Option<Self> {
        let mut p = Self::default();
        match field {
            SettingsField::Name => p.name = Some(n.name.clone()),
            SettingsField::Bypass => p.bypass = Some(n.bypass),
            SettingsField::Pos => p.pos = Some(n.pos),
            SettingsField::Note => p.note = Some(n.note.clone()),
            SettingsField::Masks => {
                p.masks = Some(MasksPatch {
                    invert: Some(n.masks.invert),
                    combine: Some(n.masks.combine),
                    items: Some(n.masks.items.clone()),
                    edit: None,
                });
            }
            SettingsField::Light => p.light = Some(LightPatch::whole(&n.light)),
            _ => return Self::of_graded_field(&n.trim, &n.grade, field),
        }
        Some(p)
    }

    /// A patch that holds every field of a Relight node, with its `kind`, so that it adds the node when the photo does not
    /// have it.
    #[must_use]
    pub fn whole_relight(n: &RelightNode) -> Self {
        let mut p = Self {
            kind: Some(NodeKind::Relight),
            ..Self::default()
        };
        for f in SettingsField::ALL {
            if f.belongs_to(NodeKind::Relight)
                && let Some(one) = Self::of_relight_field(n, f)
            {
                p.absorb(one);
            }
        }
        p
    }

    /// The patch that carries one field of an Object Removal node. `removals` is the whole list (`set`).
    fn of_removal_field(n: &RemovalNode, field: SettingsField) -> Option<Self> {
        let mut p = Self::default();
        match field {
            SettingsField::Name => p.name = Some(n.name.clone()),
            SettingsField::Bypass => p.bypass = Some(n.bypass),
            SettingsField::Pos => p.pos = Some(n.pos),
            SettingsField::Note => p.note = Some(n.note.clone()),
            SettingsField::Removals => p.removals = Some(RemovalsPatch::whole(&n.removals)),
            _ => return None,
        }
        Some(p)
    }

    /// A patch that holds every field of an Object Removal node, with its `kind`, so that it adds the node when the photo does
    /// not have it.
    #[must_use]
    pub fn whole_removal(n: &RemovalNode) -> Self {
        let mut p = Self {
            kind: Some(NodeKind::Removal),
            ..Self::default()
        };
        for f in SettingsField::ALL {
            if f.belongs_to(NodeKind::Removal)
                && let Some(one) = Self::of_removal_field(n, f)
            {
                p.absorb(one);
            }
        }
        p
    }

    /// The patch that carries one field of a Reference Grade node. Its `graph` is the whole inner graph as a patch
    /// ([`SettingsPatch::whole_inner`]).
    fn of_agent_grade_field(n: &AgentGradeNode, field: SettingsField) -> Option<Self> {
        let mut p = Self::default();
        match field {
            SettingsField::Name => p.name = Some(n.name.clone()),
            SettingsField::Bypass => p.bypass = Some(n.bypass),
            SettingsField::Pos => p.pos = Some(n.pos),
            SettingsField::Strength => p.strength = Some(n.strength),
            SettingsField::Summary => p.summary = Some(n.summary.clone()),
            SettingsField::Note => p.note = Some(n.note.clone()),
            SettingsField::Graph => p.graph = Some(Box::new(SettingsPatch::whole_inner(&n.graph))),
            _ => return None,
        }
        Some(p)
    }

    /// A patch that holds every field of a Reference Grade node, with its `kind` and its whole inner graph, so that it adds the
    /// node when the photo does not have it.
    #[must_use]
    pub fn whole_agent_grade(n: &AgentGradeNode) -> Self {
        let mut p = Self {
            kind: Some(NodeKind::AgentGrade),
            ..Self::default()
        };
        for f in SettingsField::ALL {
            if f.belongs_to(NodeKind::AgentGrade)
                && let Some(one) = Self::of_agent_grade_field(n, f)
            {
                p.absorb(one);
            }
        }
        p
    }

    /// The patch that carries one field of a node of `docs/25`.
    fn of_mixer_field(n: &MixerNode, field: SettingsField) -> Option<Self> {
        let mut p = Self::default();
        match (n, field) {
            (_, SettingsField::Name) => p.name = Some(n.name().to_owned()),
            (_, SettingsField::Pos) => p.pos = Some(n.pos()),
            (_, SettingsField::Note) => p.note = Some(n.note().to_owned()),
            (MixerNode::Parallel(m), SettingsField::Bypass) => p.bypass = Some(m.bypass),
            (MixerNode::Layer(m), SettingsField::Bypass) => p.bypass = Some(m.bypass),
            (MixerNode::Layer(m), SettingsField::Mode) => p.mode = Some(m.mode),
            (MixerNode::Layer(m), SettingsField::Opacity) => p.opacity = Some(m.opacity),
            _ => return None,
        }
        Some(p)
    }

    /// A patch that holds every field of a node of `docs/25`, with its `kind`, so that it adds the node when the photo
    /// does not have it.
    #[must_use]
    pub fn whole_mixer(n: &MixerNode) -> Self {
        let mut p = Self {
            kind: Some(n.kind()),
            ..Self::default()
        };
        for f in SettingsField::ALL {
            if f.belongs_to(n.kind())
                && let Some(one) = Self::of_mixer_field(n, f)
            {
                p.absorb(one);
            }
        }
        p
    }

    /// A patch that holds every field of a Film node, with its `kind`, so that it adds the node when the photo
    /// does not have it.
    #[must_use]
    pub fn whole_film(n: &FilmNode) -> Self {
        let mut p = Self {
            kind: Some(NodeKind::Film),
            ..Self::default()
        };
        for f in SettingsField::ALL {
            if f.belongs_to(NodeKind::Film)
                && let Some(one) = Self::of_film_field(n, f)
            {
                p.absorb(one);
            }
        }
        p
    }

    /// A patch that holds every field of an Input.
    #[must_use]
    pub fn whole_input(n: &InputNode) -> Self {
        let mut p = Self::default();
        for f in SettingsField::ALL {
            if f.belongs_to(NodeKind::Input)
                && let Some(one) = Self::of_input_field(n, f)
            {
                p.absorb(one);
            }
        }
        p
    }

    /// A patch that holds every field of an Output.
    #[must_use]
    pub fn whole_output(n: &OutputNode) -> Self {
        let mut p = Self::default();
        for f in SettingsField::ALL {
            if f.belongs_to(NodeKind::Output)
                && let Some(one) = Self::of_output_field(n, f)
            {
                p.absorb(one);
            }
        }
        p
    }

    /// A patch that holds every field of a corrector, with its `kind`, so that it adds the node when
    /// the photo does not have it.
    #[must_use]
    pub fn whole_corrector(n: &CorrectorNode) -> Self {
        let mut p = Self {
            kind: Some(NodeKind::Corrector),
            ..Self::default()
        };
        for f in SettingsField::ALL {
            if f.belongs_to(NodeKind::Corrector)
                && let Some(one) = Self::of_corrector_field(n, f)
            {
                p.absorb(one);
            }
        }
        p
    }

    /// Applies the Input's fields. `base` is the Input as it was before the patch (a partial manual
    /// value is filled from it, else from the seeds).
    fn apply_input(
        &self,
        next: &mut InputNode,
        base: &InputNode,
        seeds: Option<&AutoSeeds>,
    ) -> Result<(), SettingsError> {
        if let Some(v) = self.exposure {
            next.exposure = v;
        }
        if let Some(v) = self.light_source {
            next.light_source = v;
        }
        if let Some(wb) = &self.white_balance {
            next.white_balance = match wb {
                AutoOr::Auto => AutoOr::Auto,
                AutoOr::Manual(p) => {
                    let b = match base.white_balance {
                        AutoOr::Manual(m) => m,
                        AutoOr::Auto => match (seeds, p.kelvin, p.tint) {
                            (_, Some(k), Some(t)) => WhiteBalanceValue { kelvin: k, tint: t },
                            (Some(s), _, _) => WhiteBalanceValue {
                                kelvin: s.kelvin,
                                tint: s.tint,
                            },
                            (None, _, _) => {
                                return Err(SettingsError::NeedsEstimates("white_balance"));
                            }
                        },
                    };
                    AutoOr::Manual(WhiteBalanceValue {
                        kelvin: p.kelvin.unwrap_or(b.kelvin),
                        tint: p.tint.unwrap_or(b.tint),
                    })
                }
            };
        }
        if let Some(r) = &self.rolloff {
            if let Some(v) = r.highlights {
                next.rolloff.highlights = v;
            }
            if let Some(v) = r.low_light {
                next.rolloff.low_light = v;
            }
        }
        if let Some(d) = &self.decode {
            if let Some(v) = d.neural_demosaic {
                next.decode.neural_demosaic = v;
            }
            if let Some(v) = d.highlight_recovery {
                next.decode.highlight_recovery = v;
            }
            if let Some(v) = d.lens_corrections {
                next.decode.lens_corrections = v;
            }
            if let Some(v) = d.chromatic_aberration {
                next.decode.chromatic_aberration = v;
            }
        }
        if let Some(n) = &self.noise_reduction {
            next.noise_reduction = match n {
                AutoOr::Auto => AutoOr::Auto,
                AutoOr::Manual(p) => {
                    let b = match base.noise_reduction {
                        AutoOr::Manual(m) => m,
                        AutoOr::Auto => match (seeds, p.luminance, p.color, p.detail) {
                            (_, Some(l), Some(c), Some(d)) => NoiseReductionValue {
                                luminance: l,
                                color: c,
                                detail: d,
                            },
                            (Some(s), _, _, _) => s.noise_reduction,
                            (None, ..) => {
                                return Err(SettingsError::NeedsEstimates("noise_reduction"));
                            }
                        },
                    };
                    AutoOr::Manual(NoiseReductionValue {
                        luminance: p.luminance.unwrap_or(b.luminance),
                        color: p.color.unwrap_or(b.color),
                        detail: p.detail.unwrap_or(b.detail),
                    })
                }
            };
        }
        if let Some(s) = &self.sharpen {
            next.sharpen = match s {
                AutoOr::Auto => AutoOr::Auto,
                AutoOr::Manual(p) => {
                    let b = match base.sharpen {
                        AutoOr::Manual(m) => m,
                        AutoOr::Auto => match (seeds, p.amount, p.radius_px) {
                            (_, Some(a), Some(r)) => SharpenValue {
                                amount: a,
                                radius_px: r,
                            },
                            (Some(s), _, _) => s.sharpen,
                            (None, _, _) => return Err(SettingsError::NeedsEstimates("sharpen")),
                        },
                    };
                    AutoOr::Manual(SharpenValue {
                        amount: p.amount.unwrap_or(b.amount),
                        radius_px: p.radius_px.unwrap_or(b.radius_px),
                    })
                }
            };
        }
        if let Some(l) = &self.lens {
            if let Some(v) = l.kind {
                next.lens.kind = v;
            }
            if let Some(v) = l.flares {
                next.lens.flares = v;
            }
            if let Some(v) = l.edges {
                next.lens.edges = v;
            }
            if let Some(v) = l.anamorphic {
                next.lens.anamorphic = v;
            }
        }
        if let Some(v) = self.crop {
            next.crop = v;
        }
        if let Some(v) = self.orientation {
            next.orientation = v;
        }
        if let Some(v) = self.white_pick {
            next.white_pick = v;
            if v.is_some() {
                // A picked white sets the white balance: the spot renders neutral and the Kelvin
                // and tint rows show the picked light.
                if self.light_source.is_none() {
                    next.light_source = LightSource::Auto;
                }
                if self.white_balance.is_none() {
                    next.white_balance = AutoOr::Auto;
                }
            }
        }
        Ok(())
    }

    fn apply_output(&self, next: &mut OutputNode) {
        if let Some(v) = &self.look {
            next.look = v.clone();
        }
        if let Some(v) = self.look_intensity {
            next.look_intensity = v;
        }
        if let Some(v) = self.output_sharpening {
            next.output_sharpening = v;
        }
    }

    fn apply_corrector(&self, next: &mut CorrectorNode, id: u32) -> Result<(), SettingsError> {
        if let Some(v) = &self.name {
            next.name.clone_from(v);
        }
        if let Some(v) = self.bypass {
            next.bypass = v;
        }
        self.apply_graded(&mut next.trim, &mut next.grade);
        if let Some(m) = &self.masks {
            m.apply(&mut next.masks, &NodeId::Corrector(id).to_string())?;
        }
        Ok(())
    }

    /// Applies the patch's trim and grade: shared by a corrector and a Colour Uniform node.
    fn apply_graded(&self, trim: &mut NodeTrim, grade: &mut NodeGrade) {
        if let Some(t) = &self.trim {
            if let Some(v) = t.exposure_ev {
                trim.exposure_ev = v;
            }
            if let Some(v) = t.temperature {
                trim.temperature = v;
            }
            if let Some(v) = t.tint {
                trim.tint = v;
            }
        }
        if let Some(g) = &self.grade {
            g.apply(grade);
        }
    }

    fn apply_film(&self, next: &mut FilmNode, id: u32) -> Result<(), SettingsError> {
        if let Some(v) = &self.name {
            next.name.clone_from(v);
        }
        if let Some(v) = self.bypass {
            next.bypass = v;
        }
        if let Some(f) = &self.film {
            if let Some(v) = &f.stock {
                next.film.stock.clone_from(v);
            }
            if let Some(v) = f.exposure_ev {
                next.film.exposure_ev = v;
            }
        }
        if let Some(pr) = &self.print {
            if let Some(v) = &pr.paper {
                next.print.paper.clone_from(v);
            }
            if let Some(v) = pr.exposure_ev {
                next.print.exposure_ev = v;
            }
            if let Some(l) = &pr.lights {
                if let Some(v) = l.c {
                    next.print.lights.c = v;
                }
                if let Some(v) = l.m {
                    next.print.lights.m = v;
                }
                if let Some(v) = l.y {
                    next.print.lights.y = v;
                }
            }
        }
        if let Some(h) = &self.halation {
            if let Some(v) = h.amount {
                next.halation.amount = v;
            }
            if let Some(v) = h.size {
                next.halation.size = v;
            }
        }
        if let Some(g) = &self.grain {
            if let Some(v) = g.amount {
                next.grain.amount = v;
            }
            if let Some(v) = g.size {
                next.grain.size = v;
            }
            if let Some(v) = g.seed {
                next.grain.seed = v;
            }
        }
        if let Some(v) = self.strength {
            next.strength = v;
        }
        if let Some(m) = &self.masks {
            m.apply(&mut next.masks, &NodeId::Corrector(id).to_string())?;
        }
        Ok(())
    }

    fn apply_face_refinement(
        &self,
        next: &mut FaceRefinementNode,
        id: u32,
    ) -> Result<(), SettingsError> {
        if let Some(v) = &self.name {
            next.name.clone_from(v);
        }
        if let Some(v) = self.bypass {
            next.bypass = v;
        }
        if let Some(v) = self.same_for_all {
            next.same_for_all = v;
        }
        if let Some(a) = &self.all {
            a.apply(&mut next.all);
        }
        if let Some(v) = &self.faces {
            next.faces.clone_from(v);
        }
        if let Some(p) = &self.protect {
            p.apply(&mut next.protect);
        }
        if let Some(m) = &self.masks {
            m.apply(&mut next.masks, &NodeId::Corrector(id).to_string())?;
        }
        Ok(())
    }

    fn apply_color_uniform(
        &self,
        next: &mut ColorUniformNode,
        id: u32,
    ) -> Result<(), SettingsError> {
        if let Some(v) = &self.name {
            next.name.clone_from(v);
        }
        if let Some(v) = self.bypass {
            next.bypass = v;
        }
        if let Some(v) = self.target {
            next.target = v;
        }
        if let Some(c) = &self.compress {
            if let Some(v) = c.hue {
                next.compress.hue = v;
            }
            if let Some(v) = c.saturation {
                next.compress.saturation = v;
            }
            if let Some(v) = c.lightness {
                next.compress.lightness = v;
            }
        }
        self.apply_graded(&mut next.trim, &mut next.grade);
        // Auto belongs to Main (`docs/23` section 3.2): in this node's grade it reads as a manual 0.
        next.grade.make_manual();
        if let Some(m) = &self.masks {
            m.apply(&mut next.masks, &NodeId::Corrector(id).to_string())?;
        }
        Ok(())
    }

    fn apply_blur(&self, next: &mut BlurNode, id: u32) -> Result<(), SettingsError> {
        if let Some(v) = &self.name {
            next.name.clone_from(v);
        }
        if let Some(v) = self.bypass {
            next.bypass = v;
        }
        if let Some(v) = self.blur_type {
            next.blur_type = v;
        }
        if let Some(g) = &self.soft
            && let Some(v) = g.radius
        {
            next.soft.radius = v;
        }
        if let Some(g) = &self.lens {
            if let Some(v) = g.radius {
                next.lens.radius = v;
            }
            if let Some(v) = g.blades {
                next.lens.blades = v;
            }
            if let Some(v) = g.rotation_deg {
                next.lens.rotation_deg = v;
            }
            if let Some(v) = g.highlights {
                next.lens.highlights = v;
            }
        }
        if let Some(g) = &self.motion {
            if let Some(v) = g.length {
                next.motion.length = v;
            }
            if let Some(v) = g.angle_deg {
                next.motion.angle_deg = v;
            }
        }
        if let Some(g) = &self.zoom {
            if let Some(v) = g.amount {
                next.zoom.amount = v;
            }
            if let Some(v) = g.center {
                next.zoom.center = v;
            }
        }
        if let Some(v) = self.respect_mask_edges {
            next.respect_mask_edges = v;
        }
        if let Some(m) = &self.masks {
            m.apply(&mut next.masks, &NodeId::Corrector(id).to_string())?;
        }
        Ok(())
    }

    fn apply_relight(&self, next: &mut RelightNode, id: u32) -> Result<(), SettingsError> {
        if let Some(v) = &self.name {
            next.name.clone_from(v);
        }
        if let Some(v) = self.bypass {
            next.bypass = v;
        }
        if let Some(l) = &self.light {
            l.apply(&mut next.light);
        }
        self.apply_graded(&mut next.trim, &mut next.grade);
        // Auto belongs to Main (`docs/23` section 3.2): in this node's grade it reads as a manual 0.
        next.grade.make_manual();
        if let Some(m) = &self.masks {
            m.apply(&mut next.masks, &NodeId::Corrector(id).to_string())?;
        }
        Ok(())
    }

    fn apply_removal(&self, next: &mut RemovalNode) -> Result<(), SettingsError> {
        if let Some(v) = &self.name {
            next.name.clone_from(v);
        }
        if let Some(v) = self.bypass {
            next.bypass = v;
        }
        if let Some(r) = &self.removals {
            if let Some(id) = r.unknown_id(&next.removals) {
                return Err(GraphError::PatchUnknownRemoval(id).into());
            }
            r.apply_to(&mut next.removals);
        }
        Ok(())
    }

    fn apply_agent_grade(&self, next: &mut AgentGradeNode) -> Result<(), SettingsError> {
        if let Some(v) = &self.name {
            next.name.clone_from(v);
        }
        if let Some(v) = self.bypass {
            next.bypass = v;
        }
        if let Some(v) = self.strength {
            next.strength = v;
        }
        if let Some(v) = &self.summary {
            next.summary.clone_from(v);
        }
        if let Some(g) = &self.graph {
            next.graph.apply_inner_patch(g)?;
        }
        Ok(())
    }

    fn apply_mixer(&self, next: &mut MixerNode) {
        if let Some(v) = &self.name {
            next.name_mut().clone_from(v);
        }
        match next {
            MixerNode::Parallel(m) => {
                if let Some(v) = self.bypass {
                    m.bypass = v;
                }
            }
            MixerNode::Layer(m) => {
                if let Some(v) = self.bypass {
                    m.bypass = v;
                }
                if let Some(v) = self.mode {
                    m.mode = v;
                }
                if let Some(v) = self.opacity {
                    m.opacity = v;
                }
            }
            MixerNode::Splitter(_) | MixerNode::Combiner(_) => {}
        }
    }

    /// Checks that every field the patch carries belongs to `kind`.
    fn check_kind(&self, kind: NodeKind) -> Result<(), GraphError> {
        let own = node_fields(kind);
        for name in self.field_names() {
            if !own.contains(&name) {
                return Err(GraphError::UnknownField {
                    kind: kind.sentence(),
                    field: name.to_owned(),
                });
            }
        }
        // `lens` is a field of the Input and of a Blur node, with parts of its own on each: a part of the other's is unknown.
        if let Some(l) = &self.lens {
            let foreign = match kind {
                NodeKind::Blur => l.has_input_parts().then_some("lens.kind"),
                _ => l.has_blur_parts().then_some("lens.radius"),
            };
            if let Some(name) = foreign {
                return Err(GraphError::UnknownField {
                    kind: kind.sentence(),
                    field: name.to_owned(),
                });
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Fields
// ---------------------------------------------------------------------------------------------

impl DevelopSettings {
    /// The fields that differ from `other`, node by node (nodes that only one of the two has are
    /// not listed: [`DevelopSettings::diff_nodes`]).
    #[must_use]
    pub fn diff(&self, other: &DevelopSettings) -> Vec<FieldRef> {
        let mut out = Vec::new();
        for id in self.nodes.ids() {
            if !other.nodes.has(id) {
                continue;
            }
            for field in SettingsField::ALL {
                let kind = self.nodes.kind_of(id).unwrap_or_else(|| id.kind());
                if field.belongs_to(kind) && !self.field_equals(other, id, field) {
                    out.push(FieldRef { node: id, field });
                }
            }
        }
        out
    }

    /// The nodes `other` has that `self` has not, and the nodes `self` has that `other` has not.
    #[must_use]
    pub fn diff_nodes(&self, other: &DevelopSettings) -> (Vec<NodeId>, Vec<NodeId>) {
        let added = other
            .nodes
            .ids()
            .into_iter()
            .filter(|id| !self.nodes.has(*id))
            .collect();
        let removed = self
            .nodes
            .ids()
            .into_iter()
            .filter(|id| !other.nodes.has(*id))
            .collect();
        (added, removed)
    }

    fn field_equals(&self, o: &DevelopSettings, node: NodeId, field: SettingsField) -> bool {
        let (a, b) = (&self.nodes, &o.nodes);
        // A note is every numbered node's.
        if field == SettingsField::Note {
            return match node {
                NodeId::Corrector(n) => a.note_of(n) == b.note_of(n),
                NodeId::Input | NodeId::Output => true,
            };
        }
        match node {
            NodeId::Corrector(n)
                if a.agent_grades.contains_key(&n) || b.agent_grades.contains_key(&n) =>
            {
                let (Some(a), Some(b)) = (a.agent_grade(n), b.agent_grade(n)) else {
                    return true;
                };
                match field {
                    SettingsField::Name => a.name == b.name,
                    SettingsField::Bypass => a.bypass == b.bypass,
                    SettingsField::Pos => a.pos == b.pos,
                    SettingsField::Strength => a.strength.to_bits() == b.strength.to_bits(),
                    SettingsField::Summary => a.summary == b.summary,
                    SettingsField::Graph => a.graph == b.graph,
                    _ => true,
                }
            }
            NodeId::Input => {
                let (a, b) = (&a.input, &b.input);
                match field {
                    SettingsField::Exposure => a.exposure == b.exposure,
                    SettingsField::LightSource => a.light_source == b.light_source,
                    SettingsField::WhiteBalance => a.white_balance == b.white_balance,
                    SettingsField::WhitePick => a.white_pick == b.white_pick,
                    SettingsField::Rolloff => a.rolloff == b.rolloff,
                    SettingsField::Decode => a.decode == b.decode,
                    SettingsField::NoiseReduction => a.noise_reduction == b.noise_reduction,
                    SettingsField::Sharpen => a.sharpen == b.sharpen,
                    SettingsField::Lens => a.lens == b.lens,
                    SettingsField::Crop => a.crop == b.crop,
                    SettingsField::Orientation => a.orientation == b.orientation,
                    SettingsField::Pos => a.pos == b.pos,
                    _ => true,
                }
            }
            NodeId::Output => {
                let (a, b) = (&a.output, &b.output);
                match field {
                    SettingsField::Look => a.look == b.look,
                    SettingsField::LookIntensity => a.look_intensity == b.look_intensity,
                    SettingsField::OutputSharpening => a.output_sharpening == b.output_sharpening,
                    SettingsField::Pos => a.pos == b.pos,
                    _ => true,
                }
            }
            NodeId::Corrector(n) if a.mixers.contains_key(&n) || b.mixers.contains_key(&n) => {
                let (Some(a), Some(b)) = (a.mixer(n), b.mixer(n)) else {
                    return true;
                };
                match field {
                    SettingsField::Name => a.name() == b.name(),
                    SettingsField::Pos => a.pos() == b.pos(),
                    SettingsField::Bypass => a.bypass() == b.bypass(),
                    SettingsField::Mode | SettingsField::Opacity => match (a, b) {
                        (MixerNode::Layer(a), MixerNode::Layer(b)) => match field {
                            SettingsField::Mode => a.mode == b.mode,
                            _ => a.opacity.to_bits() == b.opacity.to_bits(),
                        },
                        _ => true,
                    },
                    _ => true,
                }
            }
            NodeId::Corrector(n) if a.faces.contains_key(&n) || b.faces.contains_key(&n) => {
                let (Some(a), Some(b)) = (a.face_refinement(n), b.face_refinement(n)) else {
                    return true;
                };
                match field {
                    SettingsField::Name => a.name == b.name,
                    SettingsField::Bypass => a.bypass == b.bypass,
                    SettingsField::Pos => a.pos == b.pos,
                    SettingsField::Masks => a.masks == b.masks,
                    SettingsField::SameForAll => a.same_for_all == b.same_for_all,
                    SettingsField::AllFaces => a.all == b.all,
                    SettingsField::Faces => a.faces == b.faces,
                    SettingsField::Protect => a.protect == b.protect,
                    _ => true,
                }
            }
            NodeId::Corrector(n) if a.blurs.contains_key(&n) || b.blurs.contains_key(&n) => {
                let (Some(a), Some(b)) = (a.blur(n), b.blur(n)) else {
                    return true;
                };
                // Numbers compare as bits, so -0.0 and 0.0 are two values and a NaN cannot be equal to anything.
                let same = |x: f64, y: f64| x.to_bits() == y.to_bits();
                match field {
                    SettingsField::Name => a.name == b.name,
                    SettingsField::Bypass => a.bypass == b.bypass,
                    SettingsField::Pos => a.pos == b.pos,
                    SettingsField::Masks => a.masks == b.masks,
                    SettingsField::BlurType => a.blur_type == b.blur_type,
                    SettingsField::Soft => same(a.soft.radius, b.soft.radius),
                    SettingsField::BlurLens => {
                        same(a.lens.radius, b.lens.radius)
                            && a.lens.blades == b.lens.blades
                            && same(a.lens.rotation_deg, b.lens.rotation_deg)
                            && same(a.lens.highlights, b.lens.highlights)
                    }
                    SettingsField::Motion => {
                        same(a.motion.length, b.motion.length)
                            && same(a.motion.angle_deg, b.motion.angle_deg)
                    }
                    SettingsField::Zoom => {
                        same(a.zoom.amount, b.zoom.amount)
                            && same(a.zoom.center[0], b.zoom.center[0])
                            && same(a.zoom.center[1], b.zoom.center[1])
                    }
                    SettingsField::RespectMaskEdges => a.respect_mask_edges == b.respect_mask_edges,
                    _ => true,
                }
            }
            NodeId::Corrector(n) if a.relights.contains_key(&n) || b.relights.contains_key(&n) => {
                let (Some(a), Some(b)) = (a.relight(n), b.relight(n)) else {
                    return true;
                };
                match field {
                    SettingsField::Name => a.name == b.name,
                    SettingsField::Bypass => a.bypass == b.bypass,
                    SettingsField::Pos => a.pos == b.pos,
                    SettingsField::Masks => a.masks == b.masks,
                    SettingsField::Light => light_same(&a.light, &b.light),
                    _ => graded_same(&a.trim, &a.grade, &b.trim, &b.grade, field),
                }
            }
            NodeId::Corrector(n) if a.removals.contains_key(&n) || b.removals.contains_key(&n) => {
                let (Some(a), Some(b)) = (a.removal(n), b.removal(n)) else {
                    return true;
                };
                match field {
                    SettingsField::Name => a.name == b.name,
                    SettingsField::Bypass => a.bypass == b.bypass,
                    SettingsField::Pos => a.pos == b.pos,
                    SettingsField::Removals => a.removals == b.removals,
                    _ => true,
                }
            }
            NodeId::Corrector(n) if a.uniforms.contains_key(&n) || b.uniforms.contains_key(&n) => {
                let (Some(a), Some(b)) = (a.color_uniform(n), b.color_uniform(n)) else {
                    return true;
                };
                match field {
                    SettingsField::Name => a.name == b.name,
                    SettingsField::Bypass => a.bypass == b.bypass,
                    SettingsField::Pos => a.pos == b.pos,
                    SettingsField::Masks => a.masks == b.masks,
                    SettingsField::Target => match (a.target, b.target) {
                        (None, None) => true,
                        (Some(x), Some(y)) => {
                            x.hue_deg.to_bits() == y.hue_deg.to_bits()
                                && x.saturation.to_bits() == y.saturation.to_bits()
                                && x.lightness_ev.to_bits() == y.lightness_ev.to_bits()
                        }
                        _ => false,
                    },
                    SettingsField::Compress => {
                        a.compress.hue.to_bits() == b.compress.hue.to_bits()
                            && a.compress.saturation.to_bits() == b.compress.saturation.to_bits()
                            && a.compress.lightness.to_bits() == b.compress.lightness.to_bits()
                    }
                    _ => graded_same(&a.trim, &a.grade, &b.trim, &b.grade, field),
                }
            }
            NodeId::Corrector(n) if a.films.contains_key(&n) || b.films.contains_key(&n) => {
                let (Some(a), Some(b)) = (a.film(n), b.film(n)) else {
                    return true;
                };
                match field {
                    SettingsField::Name => a.name == b.name,
                    SettingsField::Bypass => a.bypass == b.bypass,
                    SettingsField::Pos => a.pos == b.pos,
                    SettingsField::Masks => a.masks == b.masks,
                    SettingsField::Film => a.film == b.film,
                    SettingsField::Print => a.print == b.print,
                    SettingsField::Halation => a.halation == b.halation,
                    SettingsField::Grain => a.grain == b.grain,
                    SettingsField::Strength => a.strength.to_bits() == b.strength.to_bits(),
                    _ => true,
                }
            }
            NodeId::Corrector(n) => {
                let (Some(a), Some(b)) = (a.corrector(n), b.corrector(n)) else {
                    return true;
                };
                match field {
                    SettingsField::Name => a.name == b.name,
                    SettingsField::Bypass => a.bypass == b.bypass,
                    SettingsField::Pos => a.pos == b.pos,
                    SettingsField::Masks => a.masks == b.masks,
                    _ => graded_same(&a.trim, &a.grade, &b.trim, &b.grade, field),
                }
            }
        }
    }
}

/// Whether two `light` groups are the same, number by number as bits (so -0.0 and 0.0 are two values and a NaN cannot be equal
/// to anything).
fn light_same(a: &super::relight::RelightLight, b: &super::relight::RelightLight) -> bool {
    let same = |x: f64, y: f64| x.to_bits() == y.to_bits();
    let pair = |x: [f64; 2], y: [f64; 2]| same(x[0], y[0]) && same(x[1], y[1]);
    a.light_type == b.light_type
        && same(a.softness, b.softness)
        && same(a.directional.azimuth_deg, b.directional.azimuth_deg)
        && same(a.directional.elevation_deg, b.directional.elevation_deg)
        && pair(a.point.position, b.point.position)
        && same(a.point.height, b.point.height)
        && same(a.point.reach, b.point.reach)
        && pair(a.spot.position, b.spot.position)
        && pair(a.spot.target, b.spot.target)
        && same(a.spot.height, b.spot.height)
        && same(a.spot.reach, b.spot.reach)
        && same(a.spot.beam_deg, b.spot.beam_deg)
        && same(a.spot.beam_edge, b.spot.beam_edge)
        && same(a.fill.azimuth_deg, b.fill.azimuth_deg)
        && same(a.fill.elevation_deg, b.fill.elevation_deg)
        && same(a.fill.spread, b.fill.spread)
        && same(a.fill.occlusion, b.fill.occlusion)
        && same(a.fill.radius, b.fill.radius)
}

/// Whether a trim or grade field is the same in two nodes (a corrector's or a Colour Uniform node's); any other field is
/// the same here.
fn graded_same(
    ta: &NodeTrim,
    ga: &NodeGrade,
    tb: &NodeTrim,
    gb: &NodeGrade,
    field: SettingsField,
) -> bool {
    match field {
        SettingsField::Trim => ta == tb,
        SettingsField::Contrast => ga.contrast == gb.contrast,
        SettingsField::Brightness => ga.brightness == gb.brightness,
        SettingsField::Highlights => ga.highlights == gb.highlights,
        SettingsField::Shadows => ga.shadows == gb.shadows,
        SettingsField::White => ga.white == gb.white,
        SettingsField::Black => ga.black == gb.black,
        SettingsField::ColorBalance => ga.color_balance == gb.color_balance,
        SettingsField::Saturation => ga.saturation == gb.saturation,
        SettingsField::ColorWarp => ga.color_warp == gb.color_warp,
        SettingsField::Curve => ga.curve == gb.curve,
        _ => true,
    }
}

/// What [`DevelopSettings::apply_patch`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PatchReport {
    /// The fields whose value changed, by node (including `light_source` and `white_balance` when
    /// a white pick reset them, and every field of a node the patch added).
    pub changed: Vec<FieldRef>,
    /// The fields in which a number was out of range and was clamped.
    pub clamped: Vec<FieldRef>,
    /// The nodes the patch added.
    pub added: Vec<NodeId>,
    /// The nodes the patch removed.
    pub removed: Vec<NodeId>,
    /// The links changed.
    pub links_changed: bool,
}

impl PatchReport {
    /// The first render stage group any change affects, if anything that renders changed. `name` and
    /// `pos` re-run nothing; nodes added or removed and links are the nodes' group.
    #[must_use]
    pub fn first_group(&self) -> Option<StageGroup> {
        let structural = (!self.added.is_empty() || !self.removed.is_empty() || self.links_changed)
            .then_some(StageGroup::Grade);
        self.changed
            .iter()
            .filter_map(|f| f.field.group())
            .chain(structural)
            .min()
    }

    /// True when nothing changed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.changed.is_empty()
            && self.added.is_empty()
            && self.removed.is_empty()
            && !self.links_changed
    }
}

// ---------------------------------------------------------------------------------------------
// Applying a patch
// ---------------------------------------------------------------------------------------------

impl DevelopSettings {
    /// Applies a patch with the rules of `docs/23` section 3.7.
    ///
    /// The patch is applied atomically: on `Err` the settings are untouched. Numbers out of range
    /// are clamped and reported in [`PatchReport::clamped`]. `seeds` are the photo's resolved
    /// automatic values; they fill the missing part of a partial manual `white_balance`,
    /// `sharpen` or `noise_reduction` of the Input while the setting is `Auto` (a patch with only
    /// `kelvin` on an Auto white balance is Manual at that Kelvin and the automatic tint).
    ///
    /// # Errors
    ///
    /// [`SettingsError`] for a value that is not a number, an unusable curve or crop, a partial
    /// manual patch that needs `seeds` when there are none, and any rule of the graph
    /// ([`GraphError`]) the result breaks.
    pub fn apply_patch(
        &mut self,
        patch: &SettingsPatch,
        seeds: Option<&AutoSeeds>,
    ) -> Result<PatchReport, SettingsError> {
        let mut next = self.clone();
        let mut removed = Vec::new();
        for id in &patch.remove {
            match id {
                NodeId::Input | NodeId::Output => return Err(GraphError::CannotRemove.into()),
                NodeId::Corrector(n) if *n == MAIN_ID => {
                    return Err(GraphError::CannotRemove.into());
                }
                NodeId::Corrector(n) => {
                    if !next.nodes.remove_numbered(*n) {
                        return Err(GraphError::PatchUnknownNode(id.to_string()).into());
                    }
                    next.nodes
                        .links
                        .retain(|l| l.from.node != *id && l.to.node != *id);
                    removed.push(*id);
                }
            }
        }
        let mut added = Vec::new();
        for (id, np) in &patch.nodes {
            let exists = next.nodes.has(*id);
            // The kind the node is, or the kind a new numbered node is given.
            let actual = next.nodes.kind_of(*id).unwrap_or_else(|| match np.kind {
                Some(k) if k.is_numbered_extra() && matches!(id, NodeId::Corrector(_)) => k,
                _ => id.kind(),
            });
            if let Some(k) = np.kind
                && k != actual
            {
                return Err(GraphError::PatchWrongKind {
                    node: id.sentence(),
                    actual: actual.with_article(),
                    given: k.with_article(),
                }
                .into());
            }
            if !exists {
                // Only a numbered node can be new, and it must say what it is.
                let NodeId::Corrector(n) = *id else {
                    return Err(GraphError::PatchUnknownNode(id.to_string()).into());
                };
                if np.kind.is_none() {
                    return Err(GraphError::PatchUnknownNode(id.to_string()).into());
                }
                next.nodes.insert_new(n, actual);
                added.push(*id);
            }
            np.check_kind(actual)?;
            match *id {
                NodeId::Input => {
                    let base = self.nodes.input.clone();
                    np.apply_input(&mut next.nodes.input, &base, seeds)?;
                    if let Some(p) = np.pos {
                        next.nodes.input.pos = p;
                    }
                }
                NodeId::Output => {
                    np.apply_output(&mut next.nodes.output);
                    if let Some(p) = np.pos {
                        next.nodes.output.pos = p;
                    }
                }
                NodeId::Corrector(n) => next.nodes.apply_numbered(n, np)?,
            }
        }
        if let Some(links) = &patch.links {
            next.nodes.links.clone_from(links);
        }
        let mut s = Sanitiser::default();
        next.nodes.sanitise(&mut s)?;
        let mut changed = self.diff(&next);
        // The fields of a node the patch added are all new.
        for id in &added {
            let kind = next.nodes.kind_of(*id).unwrap_or(NodeKind::Corrector);
            for field in SettingsField::ALL {
                if field.belongs_to(kind) {
                    let r = FieldRef { node: *id, field };
                    if !changed.contains(&r) {
                        changed.push(r);
                    }
                }
            }
        }
        // Only report clamping in fields the patch touched: a stored value is always in range.
        let mut clamped = s.clamped;
        clamped.retain(|r| {
            changed.contains(r)
                || patch
                    .nodes
                    .get(&r.node)
                    .is_some_and(|np| np.touches(r.field))
        });
        let links_changed = self.nodes.links != next.nodes.links;
        *self = next;
        Ok(PatchReport {
            changed,
            clamped,
            added,
            removed,
            links_changed,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Patching the nodes of a graph, the photo's or a container's
// ---------------------------------------------------------------------------------------------

impl NodeGraph {
    /// The note of a numbered node, whatever its kind.
    #[must_use]
    pub fn note_of(&self, id: u32) -> Option<&str> {
        self.corrector(id)
            .map(|n| n.note.as_str())
            .or_else(|| self.films.get(&id).map(|n| n.note.as_str()))
            .or_else(|| self.faces.get(&id).map(|n| n.note.as_str()))
            .or_else(|| self.uniforms.get(&id).map(|n| n.note.as_str()))
            .or_else(|| self.blurs.get(&id).map(|n| n.note.as_str()))
            .or_else(|| self.relights.get(&id).map(|n| n.note.as_str()))
            .or_else(|| self.removals.get(&id).map(|n| n.note.as_str()))
            .or_else(|| self.agent_grades.get(&id).map(|n| n.note.as_str()))
            .or_else(|| self.mixers.get(&id).map(MixerNode::note))
    }

    /// The note of a numbered node, to change.
    pub fn note_mut(&mut self, id: u32) -> Option<&mut String> {
        if self.corrector(id).is_some() {
            return self.corrector_mut(id).map(|n| &mut n.note);
        }
        if self.films.contains_key(&id) {
            return self.films.get_mut(&id).map(|n| &mut n.note);
        }
        if self.faces.contains_key(&id) {
            return self.faces.get_mut(&id).map(|n| &mut n.note);
        }
        if self.uniforms.contains_key(&id) {
            return self.uniforms.get_mut(&id).map(|n| &mut n.note);
        }
        if self.blurs.contains_key(&id) {
            return self.blurs.get_mut(&id).map(|n| &mut n.note);
        }
        if self.relights.contains_key(&id) {
            return self.relights.get_mut(&id).map(|n| &mut n.note);
        }
        if self.removals.contains_key(&id) {
            return self.removals.get_mut(&id).map(|n| &mut n.note);
        }
        if self.agent_grades.contains_key(&id) {
            return self.agent_grades.get_mut(&id).map(|n| &mut n.note);
        }
        self.mixers.get_mut(&id).map(MixerNode::note_mut)
    }

    /// Removes the numbered node `id` (not Main of the photo's graph); false when there is none. Its links are the caller's.
    pub(crate) fn remove_numbered(&mut self, id: u32) -> bool {
        let extra = self.is_inner() || id != MAIN_ID;
        (extra && self.extra.remove(&id).is_some())
            | self.films.remove(&id).is_some()
            | self.faces.remove(&id).is_some()
            | self.uniforms.remove(&id).is_some()
            | self.blurs.remove(&id).is_some()
            | self.relights.remove(&id).is_some()
            | self.removals.remove(&id).is_some()
            | self.agent_grades.remove(&id).is_some()
            | self.mixers.remove(&id).is_some()
    }

    /// Adds a new numbered node of `kind` at its defaults, at the end of the row.
    pub(crate) fn insert_new(&mut self, id: u32, kind: NodeKind) {
        let pos = [self.node_count() as f64, 0.0];
        if let Some(mut m) = MixerNode::new_of(kind) {
            *m.pos_mut() = pos;
            self.mixers.insert(id, m);
        } else if kind == NodeKind::FaceRefinement {
            self.faces.insert(
                id,
                FaceRefinementNode {
                    pos,
                    ..FaceRefinementNode::default()
                },
            );
        } else if kind == NodeKind::ColorUniform {
            self.uniforms.insert(
                id,
                ColorUniformNode {
                    pos,
                    ..ColorUniformNode::default()
                },
            );
        } else if kind == NodeKind::Blur {
            self.blurs.insert(
                id,
                BlurNode {
                    pos,
                    ..BlurNode::default()
                },
            );
        } else if kind == NodeKind::Relight {
            self.relights.insert(
                id,
                RelightNode {
                    pos,
                    ..RelightNode::default()
                },
            );
        } else if kind == NodeKind::Removal {
            self.removals.insert(
                id,
                RemovalNode {
                    pos,
                    ..RemovalNode::default()
                },
            );
        } else if kind == NodeKind::AgentGrade {
            self.agent_grades.insert(
                id,
                AgentGradeNode {
                    pos,
                    ..AgentGradeNode::default()
                },
            );
        } else if kind == NodeKind::Film {
            self.films.insert(
                id,
                FilmNode {
                    pos,
                    ..FilmNode::default()
                },
            );
        } else {
            self.extra.insert(
                id,
                CorrectorNode {
                    pos,
                    ..CorrectorNode::default()
                },
            );
        }
    }

    /// Applies a node patch to the numbered node `id`, whatever its kind: its own fields, its place and its note.
    pub(crate) fn apply_numbered(&mut self, id: u32, np: &NodePatch) -> Result<(), SettingsError> {
        if let Some(c) = self.corrector_mut(id) {
            np.apply_corrector(c, id)?;
            if let Some(p) = np.pos {
                c.pos = p;
            }
        } else if let Some(f) = self.film_mut(id) {
            np.apply_film(f, id)?;
            if let Some(p) = np.pos {
                f.pos = p;
            }
        } else if let Some(f) = self.face_refinement_mut(id) {
            np.apply_face_refinement(f, id)?;
            if let Some(p) = np.pos {
                f.pos = p;
            }
        } else if let Some(u) = self.color_uniform_mut(id) {
            np.apply_color_uniform(u, id)?;
            if let Some(p) = np.pos {
                u.pos = p;
            }
        } else if let Some(b) = self.blur_mut(id) {
            np.apply_blur(b, id)?;
            if let Some(p) = np.pos {
                b.pos = p;
            }
        } else if let Some(r) = self.relight_mut(id) {
            np.apply_relight(r, id)?;
            if let Some(p) = np.pos {
                r.pos = p;
            }
        } else if let Some(f) = self.removal_mut(id) {
            np.apply_removal(f)?;
            if let Some(p) = np.pos {
                f.pos = p;
            }
        } else if let Some(f) = self.agent_grade_mut(id) {
            np.apply_agent_grade(f)?;
            if let Some(p) = np.pos {
                f.pos = p;
            }
        } else if let Some(m) = self.mixer_mut(id) {
            np.apply_mixer(m);
            if let Some(p) = np.pos {
                *m.pos_mut() = p;
            }
        }
        if let Some(v) = &np.note
            && let Some(t) = self.note_mut(id)
        {
            t.clone_from(v);
        }
        Ok(())
    }

    /// Applies a patch of a container's inner graph (`docs/35` section 11): the same shape as a patch of the photo, with the
    /// inner ids. The inner Input and Output take only a `pos`; nothing in an inner graph is Main; a container cannot be added.
    /// The caller checks the result and keeps the old graph when it breaks a rule.
    ///
    /// # Errors
    ///
    /// [`SettingsError`] for a node that is not there, a kind that is not the node's, a field its kind does not have, an inner
    /// Input or Output asked to change a setting, and [`GraphError::ContainerInContainer`].
    pub(crate) fn apply_inner_patch(&mut self, patch: &SettingsPatch) -> Result<(), SettingsError> {
        for id in &patch.remove {
            match id {
                NodeId::Input | NodeId::Output => return Err(GraphError::CannotRemove.into()),
                NodeId::Corrector(n) => {
                    if !self.remove_numbered(*n) {
                        return Err(GraphError::PatchUnknownNode(id.to_string()).into());
                    }
                    self.links
                        .retain(|l| l.from.node != *id && l.to.node != *id);
                }
            }
        }
        for (id, np) in &patch.nodes {
            let exists = self.has(*id);
            let actual = self.kind_of(*id).unwrap_or_else(|| match np.kind {
                Some(k) if k.is_numbered_extra() && matches!(id, NodeId::Corrector(_)) => k,
                _ => id.kind(),
            });
            if actual == NodeKind::AgentGrade {
                return Err(GraphError::ContainerInContainer.into());
            }
            if let Some(k) = np.kind
                && k != actual
            {
                return Err(GraphError::PatchWrongKind {
                    node: id.sentence(),
                    actual: actual.with_article(),
                    given: k.with_article(),
                }
                .into());
            }
            if !exists {
                let NodeId::Corrector(n) = *id else {
                    return Err(GraphError::PatchUnknownNode(id.to_string()).into());
                };
                if np.kind.is_none() {
                    return Err(GraphError::PatchUnknownNode(id.to_string()).into());
                }
                self.insert_new(n, actual);
            }
            match *id {
                NodeId::Input | NodeId::Output => {
                    // Fixed, with no settings: only the place.
                    if let Some(field) = np.field_names().first() {
                        return Err(GraphError::UnknownField {
                            kind: actual.sentence(),
                            field: (*field).to_owned(),
                        }
                        .into());
                    }
                    if let Some(p) = np.pos {
                        if *id == NodeId::Input {
                            self.input.pos = p;
                        } else {
                            self.output.pos = p;
                        }
                    }
                }
                NodeId::Corrector(n) => {
                    np.check_kind(actual)?;
                    self.apply_numbered(n, np)?;
                }
            }
        }
        if let Some(links) = &patch.links {
            self.links.clone_from(links);
        }
        Ok(())
    }

    /// Empties the Object clicks and Brush strokes of every node's rows, as Copy settings and presets leave them behind
    /// (`MaskItem::emptied`).
    pub(crate) fn empty_object_rows(&mut self) {
        let ids: Vec<u32> = self.numbered().into_iter().map(|(id, _)| id).collect();
        for id in ids {
            if let Some(m) = self.masks_of_mut(id) {
                for row in &mut m.items {
                    *row = row.emptied();
                }
            }
            if let Some(r) = self.removals.get_mut(&id) {
                *r = r.emptied_for_copy();
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Building patches
// ---------------------------------------------------------------------------------------------

impl SettingsPatch {
    /// True when the patch carries no change: no node patch that says anything (an empty grade or
    /// trim says nothing), nothing to remove and no links.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.remove.is_empty()
            && self.links.is_none()
            && self.nodes.values().all(NodePatch::says_nothing)
    }

    /// A patch of one node.
    #[must_use]
    pub fn node(id: NodeId, patch: NodePatch) -> Self {
        Self {
            nodes: BTreeMap::from([(id, patch)]),
            ..Self::default()
        }
    }

    /// A patch of the Input.
    #[must_use]
    pub fn input(patch: NodePatch) -> Self {
        Self::node(NodeId::Input, patch)
    }

    /// A patch of Main (node 1).
    #[must_use]
    pub fn main(patch: NodePatch) -> Self {
        Self::node(NodeId::MAIN, patch)
    }

    /// A patch of Main's grade.
    #[must_use]
    pub fn main_grade(grade: GradePatch) -> Self {
        Self::main(NodePatch {
            grade: Some(grade),
            ..NodePatch::default()
        })
    }

    /// A patch of the Output.
    #[must_use]
    pub fn output(patch: NodePatch) -> Self {
        Self::node(NodeId::Output, patch)
    }

    /// This patch with `patch` added for the node `id`: fields the node already has in this patch
    /// are replaced.
    #[must_use]
    pub fn and(mut self, id: NodeId, patch: NodePatch) -> Self {
        match self.nodes.get_mut(&id) {
            Some(mine) => mine.absorb(patch),
            None => {
                self.nodes.insert(id, patch);
            }
        }
        self
    }

    /// The Input's patch, if the patch has one.
    #[must_use]
    pub fn input_patch(&self) -> Option<&NodePatch> {
        self.nodes.get(&NodeId::Input)
    }

    /// Main's patch, if the patch has one.
    #[must_use]
    pub fn main_patch(&self) -> Option<&NodePatch> {
        self.nodes.get(&NodeId::MAIN)
    }

    /// The Output's patch, if the patch has one.
    #[must_use]
    pub fn output_patch(&self) -> Option<&NodePatch> {
        self.nodes.get(&NodeId::Output)
    }

    /// The look the patch sets on the Output, if any.
    #[must_use]
    pub fn look(&self) -> Option<&LookId> {
        self.output_patch().and_then(|p| p.look.as_ref())
    }

    /// A patch that moves the exposure slider: the Input's exposure, Manual at `ev`.
    #[must_use]
    pub fn exposure_ev(ev: f64) -> Self {
        Self::input(NodePatch {
            exposure: Some(ExposureSetting::manual_ev(ev)),
            ..NodePatch::default()
        })
    }

    /// A patch that sets the Input's Kelvin and tint by hand.
    #[must_use]
    pub fn white_balance(kelvin: f64, tint: f64) -> Self {
        Self::input(NodePatch {
            white_balance: Some(AutoOr::Manual(WhiteBalanceManualPatch {
                kelvin: Some(kelvin),
                tint: Some(tint),
            })),
            ..NodePatch::default()
        })
    }

    /// A patch that moves only the Kelvin slider (the tint keeps its current value).
    #[must_use]
    pub fn kelvin(kelvin: f64) -> Self {
        Self::input(NodePatch {
            white_balance: Some(AutoOr::Manual(WhiteBalanceManualPatch {
                kelvin: Some(kelvin),
                tint: None,
            })),
            ..NodePatch::default()
        })
    }

    /// A patch that sets the Input's sharpening by hand.
    #[must_use]
    pub fn sharpen(amount: f64, radius_px: f64) -> Self {
        Self::input(NodePatch {
            sharpen: Some(AutoOr::Manual(SharpenManualPatch {
                amount: Some(amount),
                radius_px: Some(radius_px),
            })),
            ..NodePatch::default()
        })
    }

    /// A patch that sets the Input's noise reduction by hand.
    #[must_use]
    pub fn noise_reduction(luminance: f64, color: f64, detail: f64) -> Self {
        Self::input(NodePatch {
            noise_reduction: Some(AutoOr::Manual(NoiseReductionManualPatch {
                luminance: Some(luminance),
                color: Some(color),
                detail: Some(detail),
            })),
            ..NodePatch::default()
        })
    }

    /// A patch that sets Main's contrast by hand.
    #[must_use]
    pub fn contrast(value: f64) -> Self {
        Self::main_grade(GradePatch {
            contrast: Some(PercentSetting::manual_value(value)),
            ..GradePatch::default()
        })
    }

    /// A patch that sets the Output's look and intensity.
    #[must_use]
    pub fn look_at(look: LookId, intensity: f64) -> Self {
        Self::output(NodePatch {
            look: Some(look),
            look_intensity: Some(intensity),
            ..NodePatch::default()
        })
    }

    /// The patch that builds `inner`, a container's inner graph, from the default inner graph: every node whole with its kind,
    /// the places of the Input and the Output, and the links.
    #[must_use]
    pub fn whole_inner(inner: &NodeGraph) -> Self {
        let mut patch = Self::default();
        for (id, kind) in inner.numbered() {
            let node = NodeId::Corrector(id);
            let np = match kind {
                NodeKind::Corrector => inner.corrector(id).map(NodePatch::whole_corrector),
                NodeKind::Film => inner.film(id).map(NodePatch::whole_film),
                NodeKind::FaceRefinement => inner
                    .face_refinement(id)
                    .map(NodePatch::whole_face_refinement),
                NodeKind::ColorUniform => {
                    inner.color_uniform(id).map(NodePatch::whole_color_uniform)
                }
                NodeKind::Blur => inner.blur(id).map(NodePatch::whole_blur),
                NodeKind::Relight => inner.relight(id).map(NodePatch::whole_relight),
                NodeKind::Removal => inner.removal(id).map(NodePatch::whole_removal),
                NodeKind::AgentGrade => inner.agent_grade(id).map(NodePatch::whole_agent_grade),
                NodeKind::Parallel | NodeKind::Layer | NodeKind::Splitter | NodeKind::Combiner => {
                    inner.mixer(id).map(NodePatch::whole_mixer)
                }
                NodeKind::Input | NodeKind::Output => None,
            };
            if let Some(np) = np {
                patch.nodes.insert(node, np);
            }
        }
        for (id, pos) in [
            (NodeId::Input, inner.input.pos),
            (NodeId::Output, inner.output.pos),
        ] {
            patch.nodes.insert(
                id,
                NodePatch {
                    pos: Some(pos),
                    ..NodePatch::default()
                },
            );
        }
        patch.links = Some(inner.links.clone());
        patch
    }

    /// The patch that turns the inner graph `from` into `to`, as [`SettingsPatch::between`] does for a photo: what an undo entry
    /// holds for a change inside a container.
    #[must_use]
    pub fn between_inner(from: &NodeGraph, to: &NodeGraph) -> Self {
        let wrap = |g: &NodeGraph| DevelopSettings { nodes: g.clone() };
        Self::between(&wrap(from), &wrap(to))
    }

    /// The patch that takes `field` of `node` in `from` (every part of it).
    #[must_use]
    pub fn of_field(from: &DevelopSettings, node: NodeId, field: SettingsField) -> Self {
        Self::of_fields(from, node, &[field])
    }

    /// The patch that takes the fields of `node` in `from` (every part of each). A field the node's
    /// kind does not have, or a node `from` does not have, is left out.
    #[must_use]
    pub fn of_fields(from: &DevelopSettings, node: NodeId, fields: &[SettingsField]) -> Self {
        let mut np = NodePatch::default();
        for field in fields {
            // A note is every numbered node's.
            if *field == SettingsField::Note {
                if let NodeId::Corrector(n) = node
                    && let Some(t) = from.nodes.note_of(n)
                {
                    np.note = Some(t.to_owned());
                }
                continue;
            }
            let one = match node {
                NodeId::Input => NodePatch::of_input_field(&from.nodes.input, *field),
                NodeId::Corrector(n) if from.nodes.agent_grades.contains_key(&n) => from
                    .nodes
                    .agent_grade(n)
                    .and_then(|f| NodePatch::of_agent_grade_field(f, *field)),
                NodeId::Output => NodePatch::of_output_field(&from.nodes.output, *field),
                NodeId::Corrector(n) if from.nodes.mixers.contains_key(&n) => from
                    .nodes
                    .mixer(n)
                    .and_then(|m| NodePatch::of_mixer_field(m, *field)),
                NodeId::Corrector(n) if from.nodes.faces.contains_key(&n) => from
                    .nodes
                    .face_refinement(n)
                    .and_then(|f| NodePatch::of_face_field(f, *field)),
                NodeId::Corrector(n) if from.nodes.uniforms.contains_key(&n) => from
                    .nodes
                    .color_uniform(n)
                    .and_then(|f| NodePatch::of_color_uniform_field(f, *field)),
                NodeId::Corrector(n) if from.nodes.blurs.contains_key(&n) => from
                    .nodes
                    .blur(n)
                    .and_then(|f| NodePatch::of_blur_field(f, *field)),
                NodeId::Corrector(n) if from.nodes.relights.contains_key(&n) => from
                    .nodes
                    .relight(n)
                    .and_then(|f| NodePatch::of_relight_field(f, *field)),
                NodeId::Corrector(n) if from.nodes.removals.contains_key(&n) => from
                    .nodes
                    .removal(n)
                    .and_then(|f| NodePatch::of_removal_field(f, *field)),
                NodeId::Corrector(n) if from.nodes.films.contains_key(&n) => from
                    .nodes
                    .film(n)
                    .and_then(|f| NodePatch::of_film_field(f, *field)),
                NodeId::Corrector(n) => from
                    .nodes
                    .corrector(n)
                    .and_then(|c| NodePatch::of_corrector_field(c, *field)),
            };
            if let Some(one) = one {
                np.absorb(one);
            }
        }
        if np == NodePatch::default() {
            Self::default()
        } else {
            Self::node(node, np)
        }
    }

    /// The patch that turns `from` into `to`: per node the fields that differ, a node `to` has and
    /// `from` has not whole and with its kind, `remove` for the correctors only `from` has, and
    /// `links` when they differ. This is what an undo entry holds (`docs/23` section 3.7); applying
    /// it to `from` gives `to`.
    #[must_use]
    pub fn between(from: &DevelopSettings, to: &DevelopSettings) -> Self {
        let mut patch = Self::default();
        let (added, removed) = from.diff_nodes(to);
        patch.remove = removed;
        for id in added {
            if let NodeId::Corrector(n) = id {
                if let Some(c) = to.nodes.corrector(n) {
                    patch.nodes.insert(id, NodePatch::whole_corrector(c));
                } else if let Some(f) = to.nodes.film(n) {
                    patch.nodes.insert(id, NodePatch::whole_film(f));
                } else if let Some(f) = to.nodes.face_refinement(n) {
                    patch.nodes.insert(id, NodePatch::whole_face_refinement(f));
                } else if let Some(f) = to.nodes.color_uniform(n) {
                    patch.nodes.insert(id, NodePatch::whole_color_uniform(f));
                } else if let Some(f) = to.nodes.blur(n) {
                    patch.nodes.insert(id, NodePatch::whole_blur(f));
                } else if let Some(f) = to.nodes.relight(n) {
                    patch.nodes.insert(id, NodePatch::whole_relight(f));
                } else if let Some(f) = to.nodes.removal(n) {
                    patch.nodes.insert(id, NodePatch::whole_removal(f));
                } else if let Some(f) = to.nodes.agent_grade(n) {
                    patch.nodes.insert(id, NodePatch::whole_agent_grade(f));
                } else if let Some(m) = to.nodes.mixer(n) {
                    patch.nodes.insert(id, NodePatch::whole_mixer(m));
                }
            }
        }
        let mut by_node: BTreeMap<NodeId, Vec<SettingsField>> = BTreeMap::new();
        for r in from.diff(to) {
            by_node.entry(r.node).or_default().push(r.field);
        }
        for (id, fields) in by_node {
            for (id, mut np) in Self::of_fields(to, id, &fields).nodes {
                // The inner graph is patched from the one `from` has (`remove` and the links of the inner patch), not whole.
                if np.graph.is_some()
                    && let NodeId::Corrector(n) = id
                    && let (Some(a), Some(b)) = (from.nodes.agent_grade(n), to.nodes.agent_grade(n))
                {
                    np.graph = Some(Box::new(SettingsPatch::between_inner(&a.graph, &b.graph)));
                }
                patch.nodes.insert(id, np);
            }
        }
        if from.nodes.links != to.nodes.links {
            patch.links = Some(to.nodes.links.clone());
        }
        patch
    }

    /// The Reset patch for a field of a node: restores its default (Auto for the automatic ones of
    /// the Input and Main, a manual 0 in another corrector, `default_look` on the Output).
    #[must_use]
    pub fn reset(node: NodeId, field: SettingsField, default_look: &LookId) -> Self {
        Self::of_field(
            &defaults_for(node, default_look, NodeKind::Corrector),
            node,
            field,
        )
    }

    /// [`SettingsPatch::reset`] for a node of `settings`, which may be a Film node (it is told from a corrector
    /// by the graph).
    #[must_use]
    pub fn reset_in(
        settings: &DevelopSettings,
        node: NodeId,
        field: SettingsField,
        default_look: &LookId,
    ) -> Self {
        let kind = settings.nodes.kind_of(node).unwrap_or(NodeKind::Corrector);
        Self::of_field(&defaults_for(node, default_look, kind), node, field)
    }

    /// The Reset patch of a node as its head's Reset has it: a corrector's trim and grade (not its
    /// name, bypass, position or masks), every field of the Input and of the Output.
    #[must_use]
    pub fn reset_node(node: NodeId, default_look: &LookId) -> Self {
        Self::reset_node_of(node, node.kind(), default_look)
    }

    /// [`SettingsPatch::reset_node`] for a node of `settings`, which may be a Film node: its Reset puts the
    /// stock, the print, halation, grain and Strength at their defaults.
    #[must_use]
    pub fn reset_node_in(settings: &DevelopSettings, node: NodeId, default_look: &LookId) -> Self {
        let kind = settings.nodes.kind_of(node).unwrap_or_else(|| node.kind());
        Self::reset_node_of(node, kind, default_look)
    }

    fn reset_node_of(node: NodeId, kind: NodeKind, default_look: &LookId) -> Self {
        let fields: Vec<SettingsField> = SettingsField::ALL
            .into_iter()
            .filter(|f| {
                f.belongs_to(kind)
                    && !matches!(
                        f,
                        SettingsField::Name
                            | SettingsField::Bypass
                            | SettingsField::Pos
                            | SettingsField::Note
                            | SettingsField::Masks
                            | SettingsField::Protect
                    )
            })
            .collect();
        Self::of_fields(&defaults_for(node, default_look, kind), node, &fields)
    }

    /// What Copy settings takes from a photo, to paste onto others (`docs/23` section 3.8): the
    /// whole graph, every node and every link, but [`COPY_LEAVES_OUT`] (the Input's `crop`,
    /// `orientation` and `white_pick`, which belong to the photo's own geometry and pixels).
    ///
    /// * Auto stays Auto in the Input and Main: each photo gets its own automatic values (with Apple
    ///   Auto, its own answer). Manual values are taken as they are.
    /// * A white balance that came from a picked white (a white picked, the light preset and the
    ///   white balance both Auto) becomes a manual white balance at the Kelvin and tint the pick
    ///   resolved to: the point is not meaningful on another photo, the light it found is.
    /// * Object masks arrive empty (their clicks are not copied); the other rows are copied as they
    ///   are, and Subject, People, Background and Depth are worked out again on the new photo (a Depth row keeps its `near`, `far`
    ///   and `softness`, which are shares of the photo, and the new photo's own depth map decides what they select).
    ///
    /// Every part of every manual value is in the patch, so it applies to a photo that has no
    /// automatic estimates yet.
    #[must_use]
    pub fn copied_from(source: &ResolvedSettings) -> Self {
        let g = &source.settings.nodes;
        let mut input = NodePatch::whole_input(&g.input);
        input.crop = None;
        input.orientation = None;
        input.white_pick = None;
        let white_came_from_pick = g.input.white_pick.is_some()
            && g.input.light_source == LightSource::Auto
            && g.input.white_balance.is_auto();
        if white_came_from_pick {
            input.white_balance = Some(AutoOr::Manual(WhiteBalanceManualPatch {
                kelvin: Some(source.values.input.kelvin),
                tint: Some(source.values.input.tint),
            }));
        }
        let mut patch = Self::input(input);
        for (id, c) in g.correctors() {
            let mut c = c.clone();
            for row in &mut c.masks.items {
                *row = row.emptied();
            }
            patch
                .nodes
                .insert(NodeId::Corrector(id), NodePatch::whole_corrector(&c));
        }
        for (id, f) in &g.films {
            let mut f = f.clone();
            for row in &mut f.masks.items {
                *row = row.emptied();
            }
            patch
                .nodes
                .insert(NodeId::Corrector(*id), NodePatch::whole_film(&f));
        }
        for (id, f) in &g.faces {
            let mut f = f.clone();
            for row in &mut f.masks.items {
                *row = row.emptied();
            }
            patch
                .nodes
                .insert(NodeId::Corrector(*id), NodePatch::whole_face_refinement(&f));
        }
        for (id, f) in &g.uniforms {
            let mut f = f.clone();
            for row in &mut f.masks.items {
                *row = row.emptied();
            }
            patch
                .nodes
                .insert(NodeId::Corrector(*id), NodePatch::whole_color_uniform(&f));
        }
        for (id, f) in &g.blurs {
            let mut f = f.clone();
            for row in &mut f.masks.items {
                *row = row.emptied();
            }
            patch
                .nodes
                .insert(NodeId::Corrector(*id), NodePatch::whole_blur(&f));
        }
        for (id, f) in &g.relights {
            let mut f = f.clone();
            for row in &mut f.masks.items {
                *row = row.emptied();
            }
            patch
                .nodes
                .insert(NodeId::Corrector(*id), NodePatch::whole_relight(&f));
        }
        for (id, f) in &g.removals {
            // The removals travel whole (sensor dust sits at the same place in every frame of a shoot); the clicks of an Object
            // removal stay behind (`docs/37` section 6.3).
            patch.nodes.insert(
                NodeId::Corrector(*id),
                NodePatch::whole_removal(&f.emptied_for_copy()),
            );
        }
        for (id, f) in &g.agent_grades {
            // A container travels whole; the clicks of its Object rows stay behind like any other node's.
            let mut f = f.clone();
            f.graph.empty_object_rows();
            patch
                .nodes
                .insert(NodeId::Corrector(*id), NodePatch::whole_agent_grade(&f));
        }
        for (id, m) in &g.mixers {
            patch
                .nodes
                .insert(NodeId::Corrector(*id), NodePatch::whole_mixer(m));
        }
        patch
            .nodes
            .insert(NodeId::Output, NodePatch::whole_output(&g.output));
        patch.links = Some(g.links.clone());
        patch
    }

    /// The patch a paste applies to `target`: this patch without the fields of
    /// [`COPY_LEAVES_OUT`] (a paste never touches the photo's own geometry, pick or sample), and,
    /// when it carries the links, a graph that replaces the target's: `remove` lists the target's
    /// correctors that the patch does not give.
    #[must_use]
    pub fn pasted_onto(&self, target: &DevelopSettings) -> Self {
        let mut patch = self.clone();
        if let Some(input) = patch.nodes.get_mut(&NodeId::Input) {
            input.crop = None;
            input.orientation = None;
            input.white_pick = None;
        }
        if patch.links.is_some() {
            let given: BTreeSet<NodeId> = patch.nodes.keys().copied().collect();
            for (id, _) in target.nodes.numbered() {
                let node = NodeId::Corrector(id);
                if id != MAIN_ID && !given.contains(&node) && !patch.remove.contains(&node) {
                    patch.remove.push(node);
                }
            }
        }
        patch
    }
}

/// The settings a node's defaults are taken from: the default graph, with the node added as a new node of its `kind`
/// (a corrector with a manual 0 everywhere, a Film node, a node of `docs/25`) and `default_look` on the Output.
fn defaults_for(node: NodeId, default_look: &LookId, kind: NodeKind) -> DevelopSettings {
    let mut d = DevelopSettings::with_look(default_look.clone());
    if let NodeId::Corrector(n) = node
        && n != MAIN_ID
    {
        match kind {
            NodeKind::Film => {
                d.nodes.films.insert(n, FilmNode::default());
            }
            NodeKind::FaceRefinement => {
                d.nodes.faces.insert(n, FaceRefinementNode::default());
            }
            NodeKind::ColorUniform => {
                d.nodes.uniforms.insert(n, ColorUniformNode::default());
            }
            NodeKind::Blur => {
                d.nodes.blurs.insert(n, BlurNode::default());
            }
            NodeKind::Relight => {
                d.nodes.relights.insert(n, RelightNode::default());
            }
            NodeKind::Removal => {
                d.nodes.removals.insert(n, RemovalNode::default());
            }
            NodeKind::AgentGrade => {
                d.nodes.agent_grades.insert(n, AgentGradeNode::default());
            }
            NodeKind::Parallel | NodeKind::Layer | NodeKind::Splitter | NodeKind::Combiner => {
                if let Some(m) = MixerNode::new_of(kind) {
                    d.nodes.mixers.insert(n, m);
                }
            }
            NodeKind::Corrector | NodeKind::Input | NodeKind::Output => {
                d.nodes.extra.insert(n, CorrectorNode::default());
            }
        }
    }
    d
}

/// The fields Copy settings leaves out: the Input's crop and orientation (the photo's own geometry)
/// and the Pick white point (a spot of that photo's pixels). See [`SettingsPatch::copied_from`].
pub const COPY_LEAVES_OUT: [FieldRef; 3] = [
    FieldRef {
        node: NodeId::Input,
        field: SettingsField::Crop,
    },
    FieldRef {
        node: NodeId::Input,
        field: SettingsField::Orientation,
    },
    FieldRef {
        node: NodeId::Input,
        field: SettingsField::WhitePick,
    },
];
