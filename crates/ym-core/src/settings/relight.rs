//! The Relight node's settings (`docs/36-relight.md` section 6.1): a corrector's `trim` and `grade` that go through a light
//! map, and a `light` group with a Type (Directional, Point, Spot or Fill), a group of values for each type and Softness, as
//! plain numbers in the units the panel shows.
//!
//! A Relight node is a numbered node of the graph, like a corrector: `picture` and `key` ports, masks, Bypass. Its ids share the
//! number space of the correctors. Every type's group is always present in a stored node, so switching the type keeps the
//! values (`docs/36` section 2.1). Until RL-07 the render treats the node as the identity; the core converts the units to long
//! edges once, in the light maths (`docs/36` section 2.2).
//!
//! The Exposure trim's default is +1.0 EV for this kind only (`docs/36` section 2.7): a node with no `trim`, or a partial one,
//! reads +1.0, and a hand-written node that wants no light writes 0.

use serde::de::{self, DeserializeOwned, Deserializer};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::NodePos;
use super::graph::{DEFAULT_RELIGHT_NAME, NodeGrade, NodeTrim};
use super::masks::MaskSettings;

/// The Exposure trim a new Relight node has and a missing one reads as, in stops (`docs/36` section 2.7).
pub const RELIGHT_DEFAULT_EXPOSURE_EV: f64 = 1.0;
/// Range of Softness, Height, Reach, Beam edge, Spread, Occlusion and Radius, as the panel shows them.
pub const RELIGHT_AMOUNT_RANGE: (f64, f64) = (0.0, 100.0);
/// Range of an elevation, in degrees: 0 grazing, 90 from the camera.
pub const RELIGHT_ELEVATION_RANGE_DEG: (f64, f64) = (0.0, 90.0);
/// Range of a Spot's Beam angle, in degrees: the full opening of the cone.
pub const RELIGHT_BEAM_RANGE_DEG: (f64, f64) = (10.0, 120.0);
/// Range of each coordinate of a position or a target, a point of the photo frame.
pub const RELIGHT_POINT_RANGE: (f64, f64) = (0.0, 1.0);

/// The kind of light (`docs/36` section 2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LightType {
    /// The same light from one direction across the photo.
    #[default]
    Directional,
    /// A light at a point, fading with distance.
    Point,
    /// A beam from one point to another.
    Spot,
    /// Soft light from a whole side, like the sky.
    Fill,
}

impl LightType {
    /// Every type, in the order of the Type control.
    pub const ALL: [LightType; 4] = [Self::Directional, Self::Point, Self::Spot, Self::Fill];

    /// The JSON word of the type.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Directional => "directional",
            Self::Point => "point",
            Self::Spot => "spot",
            Self::Fill => "fill",
        }
    }

    /// Reads the JSON word of a type.
    ///
    /// # Errors
    ///
    /// The sentence of an unknown type ("A Relight node has no type called “x”.").
    pub fn parse(word: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|t| t.name() == word)
            .ok_or_else(|| format!("A Relight node has no type called “{word}”."))
    }
}

impl<'de> Deserialize<'de> for LightType {
    /// A word; any other string is refused with the sentence of [`LightType::parse`], and anything but a string with a plain
    /// one.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match Value::deserialize(deserializer)? {
            Value::String(s) => Self::parse(&s).map_err(de::Error::custom),
            other => Err(de::Error::custom(format!(
                "a Relight node's type must be a word, not {other}"
            ))),
        }
    }
}

/// Reads a group that must be a JSON object: serde alone would read a list as the group's fields in order, and `null` as the
/// defaults.
fn read_group<'de, D, T>(deserializer: D, name: &str) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: DeserializeOwned,
{
    let v = Value::deserialize(deserializer)?;
    if !v.is_object() {
        return Err(de::Error::custom(format!(
            "a Relight node's `{name}` must be an object"
        )));
    }
    serde_json::from_value(v).map_err(de::Error::custom)
}

macro_rules! group_reader {
    ($fn_name:ident, $name:literal) => {
        fn $fn_name<'de, D, T>(deserializer: D) -> Result<T, D::Error>
        where
            D: Deserializer<'de>,
            T: DeserializeOwned,
        {
            read_group(deserializer, $name)
        }
    };
}

group_reader!(read_light, "light");
group_reader!(read_directional, "directional");
group_reader!(read_point, "point");
group_reader!(read_spot, "spot");
group_reader!(read_fill, "fill");

/// What the Relight node's `trim` is read from: every part optional, so that a part left out reads the node's own default
/// (Exposure +1.0), not the corrector's 0.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrimRaw {
    #[serde(default)]
    exposure_ev: Option<f64>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    tint: Option<f64>,
}

/// The trim a new Relight node has: Exposure +1.0 EV, Temperature and Tint 0.
#[must_use]
pub fn relight_default_trim() -> NodeTrim {
    NodeTrim {
        exposure_ev: RELIGHT_DEFAULT_EXPOSURE_EV,
        temperature: 0.0,
        tint: 0.0,
    }
}

fn read_trim<'de, D: Deserializer<'de>>(deserializer: D) -> Result<NodeTrim, D::Error> {
    let v = Value::deserialize(deserializer)?;
    if !v.is_object() {
        return Err(de::Error::custom(
            "a Relight node's `trim` must be an object",
        ));
    }
    let raw: TrimRaw = serde_json::from_value(v).map_err(de::Error::custom)?;
    let d = relight_default_trim();
    Ok(NodeTrim {
        exposure_ev: raw.exposure_ev.unwrap_or(d.exposure_ev),
        temperature: raw.temperature.unwrap_or(d.temperature),
        tint: raw.tint.unwrap_or(d.tint),
    })
}

/// Directional's values (`docs/36` section 2.2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct LightDirectional {
    /// The direction the light comes from, clockwise from the top of the picture, in degrees. Any finite number, read
    /// modulo 360 and never reported.
    pub azimuth_deg: f64,
    /// 0 is grazing, 90 is from the camera, in degrees.
    pub elevation_deg: f64,
}

impl Default for LightDirectional {
    /// From the upper left: azimuth 315, elevation 45.
    fn default() -> Self {
        Self {
            azimuth_deg: 315.0,
            elevation_deg: 45.0,
        }
    }
}

/// Point's values.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct LightPoint {
    /// Where the light is on the photo, `[x, y]` in the photo frame (0 to 1 each way).
    pub position: [f64; 2],
    /// How far in front of the surface under the position the light is, 0 to 100.
    pub height: f64,
    /// How far the light carries, 0 to 100.
    pub reach: f64,
}

impl Default for LightPoint {
    /// Position (0.30, 0.30), Height 5, Reach 15 (`docs/36` section 12 item 59).
    fn default() -> Self {
        Self {
            position: [0.30, 0.30],
            height: 5.0,
            reach: 15.0,
        }
    }
}

/// Spot's values.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct LightSpot {
    /// Where the light is on the photo, `[x, y]` in the photo frame.
    pub position: [f64; 2],
    /// Where the beam points, `[x, y]` in the photo frame.
    pub target: [f64; 2],
    /// How far in front of the surface under the position the light is, 0 to 100.
    pub height: f64,
    /// How far the light carries, 0 to 100.
    pub reach: f64,
    /// The full opening of the cone, 10 to 120 degrees.
    pub beam_deg: f64,
    /// How soft the edge of the beam is, 0 to 100.
    pub beam_edge: f64,
}

impl Default for LightSpot {
    /// Position (0.30, 0.30), Target (0.60, 0.60), Height 25, Reach 60, Beam angle 50, Beam edge 40 (`docs/36` section 12
    /// item 59).
    fn default() -> Self {
        Self {
            position: [0.30, 0.30],
            target: [0.60, 0.60],
            height: 25.0,
            reach: 60.0,
            beam_deg: 50.0,
            beam_edge: 40.0,
        }
    }
}

/// Fill's values.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct LightFill {
    /// The direction the light comes from, as Directional's. Any finite number, read modulo 360 and never reported.
    pub azimuth_deg: f64,
    /// 0 to 90 degrees.
    pub elevation_deg: f64,
    /// How far the light wraps round to surfaces that face away, 0 to 100.
    pub spread: f64,
    /// How much less of the light reaches crevices, 0 to 100.
    pub occlusion: f64,
    /// How far a crevice looks for things above it, 0 to 100.
    pub radius: f64,
}

impl Default for LightFill {
    /// From the top of the picture, Spread 0, Occlusion 60, Radius 20.
    fn default() -> Self {
        Self {
            azimuth_deg: 0.0,
            elevation_deg: 0.0,
            spread: 0.0,
            occlusion: 60.0,
            radius: 20.0,
        }
    }
}

/// The `light` group: the chosen type, Softness and a group of values for each type (`docs/36` section 6.1).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct RelightLight {
    /// The chosen type.
    #[serde(rename = "type")]
    pub light_type: LightType,
    /// How softly the light wraps round surfaces, 0 to 100 (Directional, Point and Spot; Fill has Spread).
    pub softness: f64,
    /// Directional's values.
    #[serde(deserialize_with = "read_directional")]
    pub directional: LightDirectional,
    /// Point's values.
    #[serde(deserialize_with = "read_point")]
    pub point: LightPoint,
    /// Spot's values.
    #[serde(deserialize_with = "read_spot")]
    pub spot: LightSpot,
    /// Fill's values.
    #[serde(deserialize_with = "read_fill")]
    pub fill: LightFill,
}

impl Default for RelightLight {
    /// Directional from the upper left, Softness 20, every type's group at its defaults.
    fn default() -> Self {
        Self {
            light_type: LightType::Directional,
            softness: 20.0,
            directional: LightDirectional::default(),
            point: LightPoint::default(),
            spot: LightSpot::default(),
            fill: LightFill::default(),
        }
    }
}

/// A Relight node (`docs/36` section 6.1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct RelightNode {
    /// The card's name, 1 to 32 characters after trimming.
    pub name: String,
    /// A bypassed node passes its picture through; its masks still exist.
    pub bypass: bool,
    /// The card's place.
    pub pos: NodePos,
    /// The corrector's trims, which go through the light: the Exposure trim is the light's strength in stops, Temperature and
    /// Tint its colour. Always written, since its default is not 0; a part left out reads Exposure +1.0.
    #[serde(deserialize_with = "read_trim")]
    pub trim: NodeTrim,
    /// The corrector's grade, colour warp and curves, which go through the light. Written only when it differs from the neutral
    /// grade (Auto reads as a manual 0: this node is not Main).
    #[serde(skip_serializing_if = "grade_is_neutral")]
    pub grade: NodeGrade,
    /// The light.
    #[serde(deserialize_with = "read_light")]
    pub light: RelightLight,
    /// The masks, as a corrector's: the node's whole selection `m`, which the light map multiplies.
    pub masks: MaskSettings,
    /// The reason for the node, plain text, at most 240 characters; renders nothing (`docs/35` section 2.1). Written only
    /// when it is not empty.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub note: String,
}

fn grade_is_neutral(g: &NodeGrade) -> bool {
    *g == NodeGrade::neutral()
}

impl Default for RelightNode {
    /// Directional from the upper left at Exposure +1.0 EV, every other trim and grade control at its identity, no masks, not
    /// bypassed: it lights the whole photo at once (`docs/36` section 2.7).
    fn default() -> Self {
        Self {
            name: DEFAULT_RELIGHT_NAME.to_owned(),
            bypass: false,
            pos: [0.0, 0.0],
            trim: relight_default_trim(),
            grade: NodeGrade::neutral(),
            light: RelightLight::default(),
            masks: MaskSettings::default(),
            note: String::new(),
        }
    }
}

impl RelightNode {
    /// Whether the trim is the identity: every part 0 (the node's default is Exposure +1.0, which is not).
    #[must_use]
    pub fn trim_is_identity(&self) -> bool {
        self.trim == NodeTrim::default()
    }

    /// Whether the node does nothing to the picture: bypassed, or the trim and grade at their identity, so that no light
    /// changes anything (`docs/36` section 4.4). Exposure 0 with every other control at its identity is the exact identity.
    #[must_use]
    pub fn is_inert(&self) -> bool {
        self.bypass || (self.trim_is_identity() && grade_is_neutral(&self.grade))
    }
}
