//! The patch of the node graph (`docs/23-nodes.md` section 3.7): a node-level patch, what Copy
//! settings takes, what a paste applies, the patch that undoes one and Reset.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Deserializer, Serialize};
use ym_color::wb::LightSource;
use ym_looks::library::LookId;

use super::blur::{BlurNode, BlurType};
use super::face::{FaceRefinementNode, FaceSettings};
use super::film::FilmNode;
use super::graph::Sanitiser;
use super::graph::{
    CorrectorNode, GraphError, InputNode, MAIN_ID, NodeGrade, NodeId, NodeKind, NodeLink, NodePos,
    NodeTrim, OutputNode, node_fields,
};
use super::masks::{BrushMask, BrushStroke, MasksPatch};
use super::mixers::{BlendMode, MixerNode};
use super::reference::{
    ElementValues, Elements, HueCurves, HuePoint, ReferenceGradeNode, check_patch_shape,
};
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

/// A Reference Grade node's `hue_curves` to change: a curve given replaces that curve whole, a curve left out stays.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HueCurvesPatch {
    /// The new `hue_vs_hue` curve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hue_vs_hue: Option<Vec<HuePoint>>,
    /// The new `hue_vs_sat` curve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hue_vs_sat: Option<Vec<HuePoint>>,
}

impl HueCurvesPatch {
    /// The patch that carries both curves of `c`.
    #[must_use]
    pub fn whole(c: &HueCurves) -> Self {
        Self {
            hue_vs_hue: Some(c.hue_vs_hue.clone()),
            hue_vs_sat: Some(c.hue_vs_sat.clone()),
        }
    }

    fn apply(&self, to: &mut HueCurves) {
        if let Some(v) = &self.hue_vs_hue {
            to.hue_vs_hue.clone_from(v);
        }
        if let Some(v) = &self.hue_vs_sat {
            to.hue_vs_sat.clone_from(v);
        }
    }

    fn absorb(&mut self, other: Self) {
        if other.hue_vs_hue.is_some() {
            self.hue_vs_hue = other.hue_vs_hue;
        }
        if other.hue_vs_sat.is_some() {
            self.hue_vs_sat = other.hue_vs_sat;
        }
    }
}

/// One element's values to change: a part left out keeps the node's value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ElementPatch {
    /// The new exposure offset, in stops.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure_ev: Option<f64>,
    /// The new hue turn, in degrees (not for the subject).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hue_deg: Option<f64>,
    /// The new chroma ratio (not for the subject).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chroma: Option<f64>,
}

impl ElementPatch {
    /// The patch that carries all three values of `e`.
    #[must_use]
    pub fn whole(e: &ElementValues) -> Self {
        Self {
            exposure_ev: Some(e.exposure_ev),
            hue_deg: Some(e.hue_deg),
            chroma: Some(e.chroma),
        }
    }

    fn apply(&self, to: &mut ElementValues) {
        if let Some(v) = self.exposure_ev {
            to.exposure_ev = v;
        }
        if let Some(v) = self.hue_deg {
            to.hue_deg = v;
        }
        if let Some(v) = self.chroma {
            to.chroma = v;
        }
    }

    fn absorb(&mut self, other: Self) {
        if other.exposure_ev.is_some() {
            self.exposure_ev = other.exposure_ev;
        }
        if other.hue_deg.is_some() {
            self.hue_deg = other.hue_deg;
        }
        if other.chroma.is_some() {
            self.chroma = other.chroma;
        }
    }
}

/// The subject's values to change.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SubjectPatch {
    /// The new exposure offset, in stops.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure_ev: Option<f64>,
}

/// A Reference Grade node's `elements` to change, member by member: a member given takes the values it names, a member left
/// out stays.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ElementsPatch {
    /// The sky.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sky: Option<ElementPatch>,
    /// Vegetation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vegetation: Option<ElementPatch>,
    /// Water.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub water: Option<ElementPatch>,
    /// Ground.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ground: Option<ElementPatch>,
    /// Built surfaces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub built: Option<ElementPatch>,
    /// Skin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skin: Option<ElementPatch>,
    /// The subject.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<SubjectPatch>,
}

impl ElementsPatch {
    /// The patch that carries every value of `e`.
    #[must_use]
    pub fn whole(e: &Elements) -> Self {
        Self {
            sky: Some(ElementPatch::whole(&e.sky)),
            vegetation: Some(ElementPatch::whole(&e.vegetation)),
            water: Some(ElementPatch::whole(&e.water)),
            ground: Some(ElementPatch::whole(&e.ground)),
            built: Some(ElementPatch::whole(&e.built)),
            skin: Some(ElementPatch::whole(&e.skin)),
            subject: Some(SubjectPatch {
                exposure_ev: Some(e.subject.exposure_ev),
            }),
        }
    }

    fn members(&self) -> [&Option<ElementPatch>; 6] {
        [
            &self.sky,
            &self.vegetation,
            &self.water,
            &self.ground,
            &self.built,
            &self.skin,
        ]
    }

    fn members_mut(&mut self) -> [&mut Option<ElementPatch>; 6] {
        [
            &mut self.sky,
            &mut self.vegetation,
            &mut self.water,
            &mut self.ground,
            &mut self.built,
            &mut self.skin,
        ]
    }

    fn apply(&self, to: &mut Elements) {
        for (p, e) in self.members().into_iter().zip(to.six_mut()) {
            if let Some(p) = p {
                p.apply(e);
            }
        }
        if let Some(v) = self.subject.and_then(|s| s.exposure_ev) {
            to.subject.exposure_ev = v;
        }
    }

    fn absorb(&mut self, other: Self) {
        let theirs = other.members().map(|m| *m);
        for (mine, theirs) in self.members_mut().into_iter().zip(theirs) {
            match (mine.as_mut(), theirs) {
                (Some(m), Some(t)) => m.absorb(t),
                (None, Some(t)) => *mine = Some(t),
                _ => {}
            }
        }
        if let Some(t) = other.subject {
            let mine = self.subject.get_or_insert_with(SubjectPatch::default);
            if t.exposure_ev.is_some() {
                mine.exposure_ev = t.exposure_ev;
            }
        }
    }

    /// Whether the patch names no member, or only members that say nothing.
    fn says_nothing(&self) -> bool {
        self.members()
            .into_iter()
            .all(|m| m.is_none_or(|p| p == ElementPatch::default()))
            && self.subject.is_none_or(|s| s == SubjectPatch::default())
    }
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

    // A Reference Grade node (`docs/34` section 3.5); `name`, `bypass`, `trim`, `grade`, `strength` and `masks` above are its
    // too.
    /// The hue curves to change: a curve given replaces that curve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hue_curves: Option<HueCurvesPatch>,
    /// The element grades to change, member by member.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elements: Option<ElementsPatch>,
    /// Skin protection on or off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skin_protection: Option<bool>,
    /// New Match brightness, percent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub match_brightness: Option<f64>,
    /// New skin hold, 0 to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skin_hold: Option<f64>,

    // A Layer (`docs/25` section 2.1); `name` and `bypass` above are the four mixer kinds' too.
    /// New blend mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<BlendMode>,
    /// New opacity, 0 to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opacity: Option<f64>,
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
                if let Some(elements) = node.get("elements") {
                    check_patch_shape(elements).map_err(serde::de::Error::custom)?;
                }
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
            zoom => "zoom", respect_mask_edges => "respect_mask_edges",
            hue_curves => "hue_curves", elements => "elements", skin_protection => "skin_protection",
            match_brightness => "match_brightness", skin_hold => "skin_hold",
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
            SettingsField::Mode => self.mode.is_some(),
            SettingsField::Opacity => self.opacity.is_some(),
            SettingsField::HueCurves => self.hue_curves.is_some(),
            SettingsField::Elements => self.elements.is_some(),
            SettingsField::SkinProtection => self.skin_protection.is_some(),
            SettingsField::MatchBrightness => self.match_brightness.is_some(),
            SettingsField::SkinHold => self.skin_hold.is_some(),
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

        if p.hue_curves
            .as_ref()
            .is_some_and(|m| *m == HueCurvesPatch::default())
        {
            p.hue_curves = None;
        }
        if p.elements.as_ref().is_some_and(ElementsPatch::says_nothing) {
            p.elements = None;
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
            skin_protection,
            match_brightness,
            skin_hold,
        );
        if let Some(h) = other.hue_curves {
            match &mut self.hue_curves {
                Some(mine) => mine.absorb(h),
                None => self.hue_curves = Some(h),
            }
        }
        if let Some(e) = other.elements {
            match &mut self.elements {
                Some(mine) => mine.absorb(e),
                None => self.elements = Some(e),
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

    /// The patch that carries one field of a Reference Grade node.
    fn of_reference_grade_field(n: &ReferenceGradeNode, field: SettingsField) -> Option<Self> {
        let mut p = Self::default();
        match field {
            SettingsField::Name => p.name = Some(n.name.clone()),
            SettingsField::Bypass => p.bypass = Some(n.bypass),
            SettingsField::Pos => p.pos = Some(n.pos),
            SettingsField::Masks => {
                p.masks = Some(MasksPatch {
                    invert: Some(n.masks.invert),
                    combine: Some(n.masks.combine),
                    items: Some(n.masks.items.clone()),
                    edit: None,
                });
            }
            SettingsField::HueCurves => p.hue_curves = Some(HueCurvesPatch::whole(&n.hue_curves)),
            SettingsField::Elements => p.elements = Some(ElementsPatch::whole(&n.elements)),
            SettingsField::Strength => p.strength = Some(n.strength),
            SettingsField::SkinProtection => p.skin_protection = Some(n.skin_protection),
            SettingsField::MatchBrightness => p.match_brightness = Some(n.match_brightness),
            SettingsField::SkinHold => p.skin_hold = Some(n.skin_hold),
            _ => return Self::of_graded_field(&n.trim, &n.grade, field),
        }
        Some(p)
    }

    /// A patch that holds every field of a Reference Grade node, with its `kind`, so that it adds the node when the photo does
    /// not have it. A fit is one patch of this kind: its curves, saturation, hue curves and elements (`docs/34` section 3.5).
    #[must_use]
    pub fn whole_reference_grade(n: &ReferenceGradeNode) -> Self {
        let mut p = Self {
            kind: Some(NodeKind::ReferenceGrade),
            ..Self::default()
        };
        for f in SettingsField::ALL {
            if f.belongs_to(NodeKind::ReferenceGrade)
                && let Some(one) = Self::of_reference_grade_field(n, f)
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

    /// The patch that carries one field of a node of `docs/25`.
    fn of_mixer_field(n: &MixerNode, field: SettingsField) -> Option<Self> {
        let mut p = Self::default();
        match (n, field) {
            (_, SettingsField::Name) => p.name = Some(n.name().to_owned()),
            (_, SettingsField::Pos) => p.pos = Some(n.pos()),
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

    fn apply_reference_grade(
        &self,
        next: &mut ReferenceGradeNode,
        id: u32,
    ) -> Result<(), SettingsError> {
        if let Some(v) = &self.name {
            next.name.clone_from(v);
        }
        if let Some(v) = self.bypass {
            next.bypass = v;
        }
        self.apply_graded(&mut next.trim, &mut next.grade);
        // Auto belongs to Main (`docs/23` section 3.2): in this node's grade it reads as a manual 0.
        next.grade.make_manual();
        if let Some(h) = &self.hue_curves {
            h.apply(&mut next.hue_curves);
        }
        if let Some(e) = &self.elements {
            e.apply(&mut next.elements);
        }
        if let Some(v) = self.strength {
            next.strength = v;
        }
        if let Some(v) = self.skin_protection {
            next.skin_protection = v;
        }
        if let Some(v) = self.match_brightness {
            next.match_brightness = v;
        }
        if let Some(v) = self.skin_hold {
            next.skin_hold = v;
        }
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
        match node {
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
            NodeId::Corrector(n)
                if a.references.contains_key(&n) || b.references.contains_key(&n) =>
            {
                let (Some(a), Some(b)) = (a.reference_grade(n), b.reference_grade(n)) else {
                    return true;
                };
                match field {
                    SettingsField::Name => a.name == b.name,
                    SettingsField::Bypass => a.bypass == b.bypass,
                    SettingsField::Pos => a.pos == b.pos,
                    SettingsField::Masks => a.masks == b.masks,
                    SettingsField::HueCurves => a.hue_curves == b.hue_curves,
                    SettingsField::Elements => a.elements == b.elements,
                    SettingsField::Strength => a.strength.to_bits() == b.strength.to_bits(),
                    SettingsField::SkinProtection => a.skin_protection == b.skin_protection,
                    SettingsField::MatchBrightness => {
                        a.match_brightness.to_bits() == b.match_brightness.to_bits()
                    }
                    SettingsField::SkinHold => a.skin_hold.to_bits() == b.skin_hold.to_bits(),
                    _ => graded_same(&a.trim, &a.grade, &b.trim, &b.grade, field),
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
                    if next.nodes.extra.remove(n).is_none()
                        && next.nodes.films.remove(n).is_none()
                        && next.nodes.faces.remove(n).is_none()
                        && next.nodes.uniforms.remove(n).is_none()
                        && next.nodes.blurs.remove(n).is_none()
                        && next.nodes.references.remove(n).is_none()
                        && next.nodes.mixers.remove(n).is_none()
                    {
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
                let pos = [next.nodes.node_count() as f64, 0.0];
                if let Some(mut m) = MixerNode::new_of(actual) {
                    *m.pos_mut() = pos;
                    next.nodes.mixers.insert(n, m);
                } else if actual == NodeKind::FaceRefinement {
                    next.nodes.faces.insert(
                        n,
                        FaceRefinementNode {
                            pos,
                            ..FaceRefinementNode::default()
                        },
                    );
                } else if actual == NodeKind::ColorUniform {
                    next.nodes.uniforms.insert(
                        n,
                        ColorUniformNode {
                            pos,
                            ..ColorUniformNode::default()
                        },
                    );
                } else if actual == NodeKind::ReferenceGrade {
                    next.nodes.references.insert(
                        n,
                        ReferenceGradeNode {
                            pos,
                            ..ReferenceGradeNode::default()
                        },
                    );
                } else if actual == NodeKind::Blur {
                    next.nodes.blurs.insert(
                        n,
                        BlurNode {
                            pos,
                            ..BlurNode::default()
                        },
                    );
                } else if actual == NodeKind::Film {
                    next.nodes.films.insert(
                        n,
                        FilmNode {
                            pos,
                            ..FilmNode::default()
                        },
                    );
                } else {
                    next.nodes.extra.insert(
                        n,
                        CorrectorNode {
                            pos,
                            ..CorrectorNode::default()
                        },
                    );
                }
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
                NodeId::Corrector(n) => {
                    if let Some(c) = next.nodes.corrector_mut(n) {
                        np.apply_corrector(c, n)?;
                        if let Some(p) = np.pos {
                            c.pos = p;
                        }
                    } else if let Some(f) = next.nodes.film_mut(n) {
                        np.apply_film(f, n)?;
                        if let Some(p) = np.pos {
                            f.pos = p;
                        }
                    } else if let Some(f) = next.nodes.face_refinement_mut(n) {
                        np.apply_face_refinement(f, n)?;
                        if let Some(p) = np.pos {
                            f.pos = p;
                        }
                    } else if let Some(u) = next.nodes.color_uniform_mut(n) {
                        np.apply_color_uniform(u, n)?;
                        if let Some(p) = np.pos {
                            u.pos = p;
                        }
                    } else if let Some(b) = next.nodes.blur_mut(n) {
                        np.apply_blur(b, n)?;
                        if let Some(p) = np.pos {
                            b.pos = p;
                        }
                    } else if let Some(r) = next.nodes.reference_grade_mut(n) {
                        np.apply_reference_grade(r, n)?;
                        if let Some(p) = np.pos {
                            r.pos = p;
                        }
                    } else if let Some(m) = next.nodes.mixer_mut(n) {
                        np.apply_mixer(m);
                        if let Some(p) = np.pos {
                            *m.pos_mut() = p;
                        }
                    }
                }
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
            let one = match node {
                NodeId::Input => NodePatch::of_input_field(&from.nodes.input, *field),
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
                NodeId::Corrector(n) if from.nodes.references.contains_key(&n) => from
                    .nodes
                    .reference_grade(n)
                    .and_then(|f| NodePatch::of_reference_grade_field(f, *field)),
                NodeId::Corrector(n) if from.nodes.blurs.contains_key(&n) => from
                    .nodes
                    .blur(n)
                    .and_then(|f| NodePatch::of_blur_field(f, *field)),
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
                } else if let Some(f) = to.nodes.reference_grade(n) {
                    patch.nodes.insert(id, NodePatch::whole_reference_grade(f));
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
            for (id, np) in Self::of_fields(to, id, &fields).nodes {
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
        for (id, f) in &g.references {
            let mut f = f.clone();
            for row in &mut f.masks.items {
                *row = row.emptied();
            }
            patch
                .nodes
                .insert(NodeId::Corrector(*id), NodePatch::whole_reference_grade(&f));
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
            NodeKind::ReferenceGrade => {
                d.nodes.references.insert(n, ReferenceGradeNode::default());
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
