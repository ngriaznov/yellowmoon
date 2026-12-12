//! The node graph a photo's settings are (`docs/23-nodes.md` section 3): the Input, the Output and
//! the correctors with their fields, the typed links between them, the rules a graph must keep
//! and the reading of a document over the default graph.
//!
//! N-02 makes the settings node-first without changing a pixel: the render still uses the Input,
//! Main (corrector 1) and the Output as it used the flat fields before. The other correctors,
//! their masks and the links are read, checked, patched, copied and written, and rendered from
//! N-03 on.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

use serde::de::{self, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};
use ym_color::wb::LightSource;
use ym_looks::library::LookId;

use super::agent::{
    AGENT_STRENGTH_RANGE, AgentGradeNode, DEFAULT_AGENT_GRADE_NAME, MAX_INNER_NODES,
    MAX_NOTE_CHARS, MAX_SUMMARY_CHARS, cut_chars,
};
use super::blur::{
    BLUR_AMOUNT_RANGE, BLUR_BLADES_MAX, BLUR_BLADES_MIN, BLUR_CENTER_RANGE, BlurNode, wrap_deg,
};
use super::face::{FaceRefinementNode, MAX_FACES};
use super::film::{
    FILM_EXPOSURE_RANGE_EV, FilmNode, GRAIN_AMOUNT_RANGE, HALATION_AMOUNT_RANGE, LIGHTS_RANGE,
    PRINT_EXPOSURE_RANGE_EV, SIZE_RANGE, STRENGTH_RANGE,
};
use super::inline::InlineMap;
use super::masks::MaskSettings;
use super::mixers::{MIXER_INPUTS, MixerNode, OPACITY_RANGE};
use super::relight::{
    RELIGHT_AMOUNT_RANGE, RELIGHT_BEAM_RANGE_DEG, RELIGHT_ELEVATION_RANGE_DEG, RELIGHT_POINT_RANGE,
    RelightNode,
};
use super::removal::{
    MAX_REMOVALS, REMOVAL_EDGE_RANGE, REMOVAL_GROW_RANGE, REMOVAL_OFFSET_RANGE,
    REMOVAL_POINT_RANGE, REMOVAL_RADIUS_RANGE, REMOVAL_STROKE_SIZE_RANGE, REMOVAL_VARIANT_RANGE,
    RemovalNode, RemovalSelect, RemovalSource,
};
use super::uniform::{
    ColorUniformNode, TARGET_LIGHTNESS_RANGE_EV, TARGET_SATURATION_RANGE, UNIFORM_AMOUNT_RANGE,
    wrap_hue_deg,
};
use super::{
    AutoOr, BalanceSetting, ColorBalance, ColorBalancePoint, ColorWarp, ContrastSetting, Crop,
    Curves, DecodeOptions, ExposureSetting, FieldRef, LensSettings, NoiseReductionSetting,
    OUTPUT_SHARPENING_DEFAULT, Orientation, PercentSetting, PercentValue, Rolloff,
    SaturationSetting, SettingsError, SettingsField, SharpenSetting, WhiteBalanceSetting,
    percent_document,
};

/// The most corrector nodes a photo may hold, Main included (the Input and the Output do not
/// count).
pub const MAX_CORRECTORS: usize = 64;
/// The id of Main, the corrector every photo has.
pub const MAIN_ID: u32 = 1;
/// The longest name a node may have, in characters.
pub const MAX_NAME_CHARS: usize = 32;
/// The range of a card's `pos` on the canvas, in grid units.
pub const POS_RANGE: (f64, f64) = (-1000.0, 1000.0);
/// Range of a node's exposure trim (stops).
pub const TRIM_EXPOSURE_RANGE_EV: (f64, f64) = (-4.0, 4.0);
/// Range of a node's temperature and tint trims.
pub const TRIM_RANGE: (f64, f64) = (-100.0, 100.0);
/// The name of Main.
pub const MAIN_NAME: &str = "Main";
/// The name a new corrector has.
pub const DEFAULT_NAME: &str = "Corrector";
/// The name a new Film node has.
pub const DEFAULT_FILM_NAME: &str = "Film";
/// The name a new Face Refinement node has.
pub const DEFAULT_FACE_REFINEMENT_NAME: &str = "Face Refinement";
/// The name a new Colour Uniform node has (seven letters, so the card does not cut it).
pub const DEFAULT_UNIFORM_NAME: &str = "Uniform";
/// The name a new Blur node has (four letters, so the card does not cut it).
pub const DEFAULT_BLUR_NAME: &str = "Blur";
/// The name a new Relight node has (seven letters, so the card does not cut it).
pub const DEFAULT_RELIGHT_NAME: &str = "Relight";
/// The name a new Object Removal node has (`docs/37` section 5).
pub const DEFAULT_REMOVAL_NAME: &str = "Object Removal";

// ---------------------------------------------------------------------------------------------
// Rules
// ---------------------------------------------------------------------------------------------

/// A rule of the graph that was broken (`docs/23` section 3.5). The texts are the plain sentences
/// of the spec.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GraphError {
    /// The Input, the Output and Main are not what they must be.
    #[error("A photo needs its input, its output and node 1, Main.")]
    MissingFixed,
    /// A node has a field its kind does not have.
    #[error("{kind} has no field called “{field}”.")]
    UnknownField {
        /// "An input", "An output" or "A corrector".
        kind: &'static str,
        /// The field.
        field: String,
    },
    /// A node's `masks.combine` is neither `"add"` nor `"intersect"`.
    #[error("The masks of {} combine as “add” or “intersect”, not “{value}”.", .node.to_lowercase())]
    MaskCombine {
        /// "Node 3".
        node: String,
        /// The value found.
        value: String,
    },
    /// A link goes from an input port or to an output port.
    #[error("A link goes from the output of one node to the input of another.")]
    LinkDirection,
    /// A link joins a picture to a key.
    #[error("A link joins a picture to a picture, or a key to a key.")]
    LinkPortTypes,
    /// A link names a node the photo does not have.
    #[error("A link names node {0}, which this photo does not have.")]
    UnknownNode(String),
    /// A link names a port the node does not have.
    #[error("{node} has no port called “{port}”.")]
    UnknownPort {
        /// "Node 7", "The input" or "The output".
        node: String,
        /// The port.
        port: String,
    },
    /// An input has two links.
    #[error("An input can have one link. {node} has two on its {port} input.")]
    TwoLinks {
        /// "Node 3", "The output".
        node: String,
        /// The port.
        port: String,
    },
    /// The Output's picture is not linked exactly once.
    #[error("The output needs one picture link.")]
    OutputLink,
    /// Main does not take its picture from the Input.
    #[error("Node 1, Main, must take its picture from the input.")]
    MainInput,
    /// The links make a circle.
    #[error("The nodes of this photo are linked in a circle. Remove a link.")]
    Cycle,
    /// Two nodes have one id.
    #[error("Two nodes have the id {0}.")]
    DuplicateId(String),
    /// A node of a kind this version does not know.
    #[error(
        "This settings file has a node of a kind (“{0}”) that this version of Yellowmoon does not have. Update Yellowmoon."
    )]
    UnknownKind(String),
    /// A new node gave no kind.
    #[error("Node {0} is not in the default graph, so it needs its “kind”.")]
    NeedsKind(String),
    /// More correctors than the limit.
    #[error("A photo can have up to 64 nodes.")]
    TooManyNodes,
    /// Ungroup was asked of a node that is not a Reference Grade (`docs/35` section 4.5).
    #[error("Node {0} is not a Reference Grade, so there is nothing to ungroup.")]
    NotAContainer(String),
    /// A Reference Grade node inside a Reference Grade node (`docs/35` section 2.2).
    #[error("A Reference Grade can't hold another Reference Grade.")]
    ContainerInContainer,
    /// More nodes inside a Reference Grade node than the limit.
    #[error("A Reference Grade can hold up to 32 nodes.")]
    TooManyInnerNodes,
    /// A mixer's input is numbered past the last (`picture.9` and above).
    #[error("A mixer can have up to 8 inputs.")]
    TooManyMixerInputs,
    /// A mixer's linked inputs leave a gap.
    #[error(
        "{node} has a link on input {linked} and none on input {missing}. A mixer's inputs are numbered from 1 with no gap."
    )]
    MixerInputGap {
        /// "Node 7".
        node: String,
        /// The first linked input after the gap.
        linked: u8,
        /// The first input with no link.
        missing: u8,
    },
    /// More masks in a node than the limit.
    #[error("A node can have up to 64 masks.")]
    TooManyMasks,
    /// More per-face settings in a Face Refinement node than the limit.
    #[error("A Face Refinement node can hold settings for up to 32 faces.")]
    TooManyFaces,
    /// More brush points than the limit.
    #[error("A brush mask can have up to 100,000 points.")]
    TooManyBrushPoints,
    /// More Object points than the limit.
    #[error("An Object mask can have up to 256 points.")]
    TooManyObjectPoints,
    /// More removals in a node than the limit (`docs/37` section 6.2).
    #[error("A node can have up to 200 removals.")]
    TooManyRemovals,
    /// Two removals of a node have one id (`docs/37` section 6.2).
    #[error("Two removals have the id {0}.")]
    DuplicateRemovalId(u32),
    /// A patch names a removal the node does not have.
    #[error("The patch names removal {0}, which this node does not have.")]
    PatchUnknownRemoval(u32),
    /// A patch removes a node that cannot be removed.
    #[error("The input, the output and node 1, Main, can't be removed.")]
    CannotRemove,
    /// A patch names a node the photo does not have and gives no kind.
    #[error("The patch names node {0}, which this photo does not have.")]
    PatchUnknownNode(String),
    /// A patch gives a kind other than the node's.
    #[error("{node} is {actual}, not {given}.")]
    PatchWrongKind {
        /// "Node 7", "The input", "The output".
        node: String,
        /// "a corrector", "an input" or "an output".
        actual: &'static str,
        /// The same for the kind the patch gave.
        given: &'static str,
    },
}

// ---------------------------------------------------------------------------------------------
// Ids, kinds, ports and links
// ---------------------------------------------------------------------------------------------

/// A node's id: `"input"`, `"output"` or an integer 1 to 2³¹ − 1 (Main is 1). The order is the
/// order a graph is written in: the Input, the correctors by id, the Output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NodeId {
    /// The fixed Input.
    Input,
    /// A corrector.
    Corrector(u32),
    /// The fixed Output.
    Output,
}

impl NodeId {
    /// Main, corrector 1.
    pub const MAIN: NodeId = NodeId::Corrector(MAIN_ID);

    /// The kind a node with this id is **when the graph is not at hand**: a numbered node reads as a corrector.
    /// A Film node, a Face Refinement node and the nodes of `docs/25` have a number too, and [`NodeGraph::kind_of`]
    /// tells them apart.
    #[must_use]
    pub fn kind(self) -> NodeKind {
        match self {
            Self::Input => NodeKind::Input,
            Self::Corrector(_) => NodeKind::Corrector,
            Self::Output => NodeKind::Output,
        }
    }

    /// The node as a sentence starts with it: "Node 7", "The input", "The output".
    #[must_use]
    pub fn sentence(self) -> String {
        match self {
            Self::Input => "The input".to_owned(),
            Self::Output => "The output".to_owned(),
            Self::Corrector(n) => format!("Node {n}"),
        }
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input => f.write_str("input"),
            Self::Output => f.write_str("output"),
            Self::Corrector(n) => write!(f, "{n}"),
        }
    }
}

impl FromStr for NodeId {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "input" => Ok(Self::Input),
            "output" => Ok(Self::Output),
            digits if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) => digits
                .parse::<u32>()
                .ok()
                .filter(|n| (1..=i32::MAX as u32).contains(n))
                .map(Self::Corrector)
                .ok_or_else(|| format!("a node id must be 1 to {}, not {s}", i32::MAX)),
            other => Err(format!(
                "a node id is “input”, “output” or a number, not “{other}”"
            )),
        }
    }
}

impl Serialize for NodeId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Input => serializer.serialize_str("input"),
            Self::Output => serializer.serialize_str("output"),
            Self::Corrector(n) => serializer.serialize_u32(*n),
        }
    }
}

impl<'de> Deserialize<'de> for NodeId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl Visitor<'_> for V {
            type Value = NodeId;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("“input”, “output” or a node number")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<NodeId, E> {
                v.parse().map_err(E::custom)
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<NodeId, E> {
                u32::try_from(v)
                    .ok()
                    .filter(|n| (1..=i32::MAX as u32).contains(n))
                    .map(NodeId::Corrector)
                    .ok_or_else(|| {
                        E::custom(format!("a node id must be 1 to {}, not {v}", i32::MAX))
                    })
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<NodeId, E> {
                u64::try_from(v)
                    .map_err(|_| E::custom(format!("a node id must be 1 to {}, not {v}", i32::MAX)))
                    .and_then(|v| self.visit_u64(v))
            }
        }
        deserializer.deserialize_any(V)
    }
}

/// What a node is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    /// The fixed Input.
    Input,
    /// The fixed Output.
    Output,
    /// A corrector.
    Corrector,
    /// A Film node (`docs/24`).
    Film,
    /// A Face Refinement node (`docs/27`).
    FaceRefinement,
    /// A Colour Uniform node (`docs/32`).
    ColorUniform,
    /// A Blur node (`docs/33`).
    Blur,
    /// A Relight node (`docs/36`).
    Relight,
    /// An Object Removal node (`docs/37`).
    Removal,
    /// A Parallel mixer (`docs/25`).
    Parallel,
    /// A Layer mixer (`docs/25`).
    Layer,
    /// A Splitter (`docs/25`).
    Splitter,
    /// A Combiner (`docs/25`).
    Combiner,
    /// A Reference Grade container (`docs/35`).
    AgentGrade,
}

impl NodeKind {
    /// Every kind. The scheduler's footprint list (`pipeline::schedule::step_kind`) is an exhaustive `match` over the same
    /// kinds, and the random-graph test draws from this list (`docs/23` section 5.12).
    pub const ALL: [NodeKind; 14] = [
        NodeKind::Input,
        NodeKind::Output,
        NodeKind::Corrector,
        NodeKind::Film,
        NodeKind::FaceRefinement,
        NodeKind::ColorUniform,
        NodeKind::Blur,
        NodeKind::Relight,
        NodeKind::Removal,
        NodeKind::Parallel,
        NodeKind::Layer,
        NodeKind::Splitter,
        NodeKind::Combiner,
        NodeKind::AgentGrade,
    ];

    /// "an input", "an output", "a corrector", "a film node", "a parallel mixer", "a layer mixer", "a splitter",
    /// "a combiner".
    #[must_use]
    pub fn with_article(self) -> &'static str {
        match self {
            Self::Input => "an input",
            Self::Output => "an output",
            Self::Corrector => "a corrector",
            Self::Film => "a film node",
            Self::FaceRefinement => "a face refinement node",
            Self::ColorUniform => "a Colour Uniform node",
            Self::Blur => "a Blur node",
            Self::Relight => "a Relight node",
            Self::Removal => "an Object Removal node",
            Self::Parallel => "a parallel mixer",
            Self::Layer => "a layer mixer",
            Self::Splitter => "a splitter",
            Self::Combiner => "a combiner",
            Self::AgentGrade => "a Reference Grade node",
        }
    }

    /// "An input", "An output", "A corrector".
    #[must_use]
    pub fn sentence(self) -> &'static str {
        match self {
            Self::Input => "An input",
            Self::Output => "An output",
            Self::Corrector => "A corrector",
            Self::Film => "A film node",
            Self::FaceRefinement => "A face refinement node",
            Self::ColorUniform => "A Colour Uniform node",
            Self::Blur => "A Blur node",
            Self::Relight => "A Relight node",
            Self::Removal => "An Object Removal node",
            Self::Parallel => "A parallel mixer",
            Self::Layer => "A layer mixer",
            Self::Splitter => "A splitter",
            Self::Combiner => "A combiner",
            Self::AgentGrade => "A Reference Grade node",
        }
    }

    /// The kind's JSON name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Output => "output",
            Self::Corrector => "corrector",
            Self::Film => "film",
            Self::FaceRefinement => "face_refinement",
            Self::ColorUniform => "color_uniform",
            Self::Blur => "blur",
            Self::Relight => "relight",
            Self::Removal => "removal",
            Self::Parallel => "parallel",
            Self::Layer => "layer",
            Self::Splitter => "splitter",
            Self::Combiner => "combiner",
            Self::AgentGrade => "agent_grade",
        }
    }

    /// Whether a node of this kind is one of `docs/25`'s four (Parallel, Layer, Splitter, Combiner).
    #[must_use]
    pub fn is_mixer_family(self) -> bool {
        match self {
            Self::Parallel | Self::Layer | Self::Splitter | Self::Combiner => true,
            Self::Input
            | Self::Output
            | Self::Corrector
            | Self::Film
            | Self::FaceRefinement
            | Self::ColorUniform
            | Self::Blur
            | Self::Relight
            | Self::Removal
            | Self::AgentGrade => false,
        }
    }

    /// Whether this is a numbered kind other than a corrector (a Film node, a Face Refinement node, a Colour Uniform
    /// node, a Blur node, a Reference Grade node or one of `docs/25`'s four): the kinds a patch names to add such a node.
    #[must_use]
    pub fn is_numbered_extra(self) -> bool {
        matches!(
            self,
            Self::Film
                | Self::FaceRefinement
                | Self::ColorUniform
                | Self::Blur
                | Self::Relight
                | Self::Removal
                | Self::AgentGrade
        ) || self.is_mixer_family()
    }

    /// Whether a node of this kind is a mixer proper (Parallel or Layer): numbered picture inputs, one output.
    #[must_use]
    pub fn is_mixer(self) -> bool {
        matches!(self, Self::Parallel | Self::Layer)
    }

    /// The kind with this JSON name.
    ///
    /// # Errors
    ///
    /// [`GraphError::UnknownKind`] for a kind this version does not have.
    pub fn parse(name: &str) -> Result<Self, GraphError> {
        match name {
            "input" => Ok(Self::Input),
            "output" => Ok(Self::Output),
            "corrector" => Ok(Self::Corrector),
            "film" => Ok(Self::Film),
            "face_refinement" => Ok(Self::FaceRefinement),
            "color_uniform" => Ok(Self::ColorUniform),
            "blur" => Ok(Self::Blur),
            "relight" => Ok(Self::Relight),
            "removal" => Ok(Self::Removal),
            "parallel" => Ok(Self::Parallel),
            "layer" => Ok(Self::Layer),
            "splitter" => Ok(Self::Splitter),
            "combiner" => Ok(Self::Combiner),
            "agent_grade" => Ok(Self::AgentGrade),
            other => Err(GraphError::UnknownKind(other.to_owned())),
        }
    }
}

/// A port of a node: a picture or a key (a mask). The variants are in the written order of ports: `picture`, `key`,
/// `picture.1` to `picture.8` by number, then `red`, `green`, `blue` (`docs/25` section 2.2).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Port {
    /// The LogC4 picture.
    Picture,
    /// A mask.
    Key,
    /// A mixer's numbered picture input, `picture.1` to `picture.8`.
    PictureN(u8),
    /// A Splitter's red output or a Combiner's red input: a picture.
    Red,
    /// A Splitter's green output or a Combiner's green input: a picture.
    Green,
    /// A Splitter's blue output or a Combiner's blue input: a picture.
    Blue,
    /// A port name no node has (the validator refuses it).
    Other(String),
}

/// What a port carries (`docs/23` section 3.5): a link joins two ports of one type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortType {
    /// A picture.
    Picture,
    /// A key (a mask).
    Key,
}

impl Port {
    /// The port's JSON name.
    #[must_use]
    pub fn name(&self) -> String {
        match self {
            Self::Picture => "picture".to_owned(),
            Self::Key => "key".to_owned(),
            Self::PictureN(k) => format!("picture.{k}"),
            Self::Red => "red".to_owned(),
            Self::Green => "green".to_owned(),
            Self::Blue => "blue".to_owned(),
            Self::Other(s) => s.clone(),
        }
    }

    /// The port with this JSON name (`picture.1` to `picture.8` are numbered inputs; anything else that is not a
    /// port name is [`Port::Other`]).
    #[must_use]
    pub fn parse(name: &str) -> Self {
        match name {
            "picture" => Self::Picture,
            "key" => Self::Key,
            "red" => Self::Red,
            "green" => Self::Green,
            "blue" => Self::Blue,
            other => match other.strip_prefix("picture.") {
                Some(digits)
                    if !digits.starts_with('0')
                        && digits.len() == 1
                        && digits.bytes().all(|b| b.is_ascii_digit()) =>
                {
                    match digits.parse::<u8>() {
                        Ok(k) if (1..=MIXER_INPUTS).contains(&k) => Self::PictureN(k),
                        _ => Self::Other(other.to_owned()),
                    }
                }
                _ => Self::Other(other.to_owned()),
            },
        }
    }

    /// What the port carries, or `None` for a name no node has.
    #[must_use]
    pub fn port_type(&self) -> Option<PortType> {
        match self {
            Self::Picture | Self::PictureN(_) | Self::Red | Self::Green | Self::Blue => {
                Some(PortType::Picture)
            }
            Self::Key => Some(PortType::Key),
            Self::Other(_) => None,
        }
    }

    /// Whether the name is `picture.k` with k from 9 up: a ninth input or past it, which a mixer refuses with its own
    /// sentence.
    #[must_use]
    pub fn is_past_last_input(&self) -> bool {
        match self {
            Self::Other(s) => s.strip_prefix("picture.").is_some_and(|d| {
                !d.is_empty()
                    && !d.starts_with('0')
                    && d.bytes().all(|b| b.is_ascii_digit())
                    && d.parse::<u64>()
                        .ok()
                        .is_none_or(|k| k > u64::from(MIXER_INPUTS))
            }),
            _ => false,
        }
    }
}

impl fmt::Display for Port {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name())
    }
}

impl Serialize for Port {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.name())
    }
}

impl<'de> Deserialize<'de> for Port {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Ok(Self::parse(&s))
    }
}

/// One end of a link: a node and one of its ports.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeRef {
    /// The node.
    pub node: NodeId,
    /// The port.
    pub port: Port,
}

impl NodeRef {
    /// The picture port of a node.
    #[must_use]
    pub fn picture(node: NodeId) -> Self {
        Self {
            node,
            port: Port::Picture,
        }
    }

    /// The key port of a node.
    #[must_use]
    pub fn key(node: NodeId) -> Self {
        Self {
            node,
            port: Port::Key,
        }
    }
}

/// A link from an output port to an input port (`docs/23` section 3.4).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeLink {
    /// The output port the link starts at.
    pub from: NodeRef,
    /// The input port it ends at.
    pub to: NodeRef,
}

impl NodeLink {
    /// A picture link from one node to another.
    #[must_use]
    pub fn picture(from: NodeId, to: NodeId) -> Self {
        Self {
            from: NodeRef::picture(from),
            to: NodeRef::picture(to),
        }
    }

    /// A key link from one node's key output to another's key input.
    #[must_use]
    pub fn key(from: NodeId, to: NodeId) -> Self {
        Self {
            from: NodeRef::key(from),
            to: NodeRef::key(to),
        }
    }
}

/// The mixer inputs in order: `picture.1` to `picture.8`.
fn mixer_inputs() -> &'static [Port] {
    const INPUTS: [Port; MIXER_INPUTS as usize] = [
        Port::PictureN(1),
        Port::PictureN(2),
        Port::PictureN(3),
        Port::PictureN(4),
        Port::PictureN(5),
        Port::PictureN(6),
        Port::PictureN(7),
        Port::PictureN(8),
    ];
    &INPUTS
}

/// The output ports a node of this kind has (`docs/23` section 3.5, `docs/25` section 2.2), in written order.
#[must_use]
pub fn ports_out(kind: NodeKind) -> &'static [Port] {
    match kind {
        NodeKind::Input | NodeKind::Parallel | NodeKind::Layer | NodeKind::Combiner => {
            &[Port::Picture]
        }
        NodeKind::Corrector
        | NodeKind::Film
        | NodeKind::FaceRefinement
        | NodeKind::ColorUniform
        | NodeKind::Blur
        | NodeKind::Relight
        | NodeKind::Removal
        | NodeKind::AgentGrade => &[Port::Picture, Port::Key],
        NodeKind::Splitter => &[Port::Red, Port::Green, Port::Blue],
        NodeKind::Output => &[],
    }
}

/// The input ports a node of this kind has, in written order. A mixer's are `picture.1` to `picture.8`.
#[must_use]
pub fn ports_in(kind: NodeKind) -> &'static [Port] {
    match kind {
        NodeKind::Input => &[],
        NodeKind::Corrector
        | NodeKind::Film
        | NodeKind::FaceRefinement
        | NodeKind::ColorUniform
        | NodeKind::Blur
        | NodeKind::Relight
        | NodeKind::Removal
        | NodeKind::AgentGrade => &[Port::Picture, Port::Key],
        NodeKind::Output | NodeKind::Splitter => &[Port::Picture],
        NodeKind::Parallel | NodeKind::Layer => mixer_inputs(),
        NodeKind::Combiner => &[Port::Red, Port::Green, Port::Blue],
    }
}

// ---------------------------------------------------------------------------------------------
// Nodes
// ---------------------------------------------------------------------------------------------

/// A card's place on the canvas, `[x, y]` in grid units (`docs/23` section 3.2).
pub type NodePos = [f64; 2];

/// The Input (`docs/23` section 3.2): the raw, light and framing settings of the photo. Every field
/// has the name and the type it had when the settings were flat.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct InputNode {
    /// The card's place.
    pub pos: NodePos,
    /// Light › Exposure: Auto or an absolute value, -4 to +4 EV.
    pub exposure: ExposureSetting,
    /// Colour › White balance, the light presets.
    pub light_source: LightSource,
    /// Colour › White balance: Auto or Kelvin and tint.
    pub white_balance: WhiteBalanceSetting,
    /// Pick white: the sampled point `[x, y]` in [0, 1]², measured on the photo as the camera
    /// oriented it (EXIF orientation applied, before the user's crop, straighten and
    /// `orientation`), so it keeps pointing at the same spot when those change. See
    /// [`crate::auto::display_to_sensor`].
    pub white_pick: Option<[f64; 2]>,
    /// RAW › Range: the highlight range and the low-light toe (C7).
    pub rolloff: Rolloff,
    /// RAW › Decode switches.
    pub decode: DecodeOptions,
    /// Detail › Noise reduction: Auto or luminance, colour and detail.
    pub noise_reduction: NoiseReductionSetting,
    /// Detail › Sharpening: Auto or amount and radius.
    pub sharpen: SharpenSetting,
    /// Look › Lens: the lens and its three amounts (`docs/21`); no lens by default.
    pub lens: LensSettings,
    /// Crop; `null` when the photo is not cropped.
    pub crop: Option<Crop>,
    /// Orientation after the camera's EXIF orientation.
    pub orientation: Orientation,
}

/// The place the Input has in the default graph.
pub const INPUT_POS: NodePos = [-1.0, 0.0];

impl Default for InputNode {
    fn default() -> Self {
        Self {
            pos: INPUT_POS,
            exposure: AutoOr::Auto,
            light_source: LightSource::Auto,
            white_balance: AutoOr::Auto,
            white_pick: None,
            rolloff: Rolloff::default(),
            decode: DecodeOptions::default(),
            noise_reduction: AutoOr::Auto,
            sharpen: AutoOr::Auto,
            lens: LensSettings::default(),
            crop: None,
            orientation: Orientation::Deg0,
        }
    }
}

/// The Output (`docs/23` section 3.2): the look and the display, and the sharpening at the size
/// the picture is shown or written.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct OutputNode {
    /// The card's place.
    pub pos: NodePos,
    /// Look tab. The user's default look (Signature out of the box; a photo a session opens gets it
    /// through [`DevelopSettings::with_look`](super::DevelopSettings::with_look)).
    pub look: LookId,
    /// 0 to 100 percent.
    pub look_intensity: f64,
    /// Detail › Sharpening › Output: the strength of the output sharpening in percent, 0 to 200,
    /// default 100 (a plain number, not Auto; 0 is off).
    pub output_sharpening: f64,
}

/// The place the Output has in the default graph.
pub const OUTPUT_POS: NodePos = [1.0, 0.0];

impl OutputNode {
    /// An Output at its defaults with this look.
    #[must_use]
    pub fn with_look(look: LookId) -> Self {
        Self {
            pos: OUTPUT_POS,
            look,
            look_intensity: 100.0,
            output_sharpening: OUTPUT_SHARPENING_DEFAULT,
        }
    }
}

impl Default for OutputNode {
    fn default() -> Self {
        Self::with_look(LookId::neutral())
    }
}

/// A corrector's trim (`docs/algorithms/06` section 2): an exposure trim in stops and a
/// temperature and tint trim. Rendered from N-03.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct NodeTrim {
    /// Stops, -4 to 4.
    pub exposure_ev: f64,
    /// -100 to 100.
    pub temperature: f64,
    /// -100 to 100.
    pub tint: f64,
}

/// A corrector's grade: the settings that were top-level fields before the settings became a graph,
/// under the same names and with the same types. Auto belongs to Main: in another corrector Auto
/// reads as a manual 0 ([`NodeGrade::neutral`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct NodeGrade {
    /// Light › Exposure and Look › Tone: Auto (0, or Apple Auto's contrast, `docs/19` section 5) or a
    /// manual value, -100 to 100: a tone curve on the luma about mid grey that keeps black and the
    /// top code value (docs/02 C9). A plain number reads as Manual with that value, and 0 as Auto.
    #[serde(deserialize_with = "percent_document")]
    pub contrast: ContrastSetting,
    /// -100 to 100.
    pub brightness: f64,
    /// Light › High dynamic range: Auto (0, or Apple Auto's highlights) or a manual value, -100 to
    /// 100. Read like `contrast`.
    #[serde(deserialize_with = "percent_document")]
    pub highlights: PercentSetting,
    /// Auto (0, or Apple Auto's shadows) or a manual value, -100 to 100. Read like `contrast`.
    #[serde(deserialize_with = "percent_document")]
    pub shadows: PercentSetting,
    /// -100 to 100.
    pub white: f64,
    /// Auto (0, or Apple Auto's black level) or a manual value, -100 to 100. Read like `contrast`.
    #[serde(deserialize_with = "percent_document")]
    pub black: PercentSetting,
    /// The three colour-balance wheels; the shadows and highlights wheels are Auto (`[0, 0]`, or the
    /// colour Apple Auto gave that zone) or a point.
    pub color_balance: ColorBalance,
    /// Colour › Colour balance and Look › Tone: Auto (0, or Apple Auto's saturation) or a manual
    /// value, -100 to 100; the chroma scaled about the luminance, which stays (docs/02 C9). Read like
    /// `contrast`.
    #[serde(deserialize_with = "percent_document")]
    pub saturation: SaturationSetting,
    /// Colour › Colour warp: the pins of stage C9b (docs/02); none by default.
    pub color_warp: ColorWarp,
    /// Luma, red, green and blue curves.
    pub curve: Curves,
}

impl Default for NodeGrade {
    /// Main's grade: Auto where there is Auto.
    fn default() -> Self {
        Self {
            contrast: AutoOr::Auto,
            brightness: 0.0,
            highlights: AutoOr::Auto,
            shadows: AutoOr::Auto,
            white: 0.0,
            black: AutoOr::Auto,
            color_balance: ColorBalance::default(),
            saturation: AutoOr::Auto,
            color_warp: ColorWarp::default(),
            curve: Curves::default(),
        }
    }
}

impl NodeGrade {
    /// The grade of a corrector that is not Main: a manual 0 everywhere there could be Auto.
    #[must_use]
    pub fn neutral() -> Self {
        let mut g = Self::default();
        g.make_manual();
        g
    }

    /// Reads Auto as the neutral value (a manual 0, a wheel at the centre): the rule for every
    /// corrector but Main (`docs/23` section 3.2). Not clamping, so nothing reports it.
    pub fn make_manual(&mut self) {
        let zero = || AutoOr::Manual(PercentValue { value: 0.0 });
        for setting in [
            &mut self.contrast,
            &mut self.highlights,
            &mut self.shadows,
            &mut self.black,
            &mut self.saturation,
        ] {
            if setting.is_auto() {
                *setting = zero();
            }
        }
        for wheel in [
            &mut self.color_balance.shadows,
            &mut self.color_balance.highlights,
        ] {
            if wheel.is_auto() {
                *wheel = BalanceSetting::manual_point([0.0, 0.0]);
            }
        }
    }
}

/// A corrector node, Main included (`docs/23` section 3.2). Rendered from N-03; N-02 reads, checks,
/// patches, copies and writes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CorrectorNode {
    /// The card's name, 1 to 32 characters after trimming.
    pub name: String,
    /// A bypassed node passes its picture through; its masks still exist.
    pub bypass: bool,
    /// The card's place.
    pub pos: NodePos,
    /// The trims.
    pub trim: NodeTrim,
    /// The grade.
    pub grade: NodeGrade,
    /// The masks.
    pub masks: MaskSettings,
    /// The reason for the node, plain text, at most 240 characters; renders nothing (`docs/35` section 2.1). Written only
    /// when it is not empty.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub note: String,
}

impl Default for CorrectorNode {
    /// A new corrector other than Main: manual 0 everywhere, no trim, no masks.
    fn default() -> Self {
        Self {
            name: DEFAULT_NAME.to_owned(),
            bypass: false,
            pos: [0.0, 0.0],
            trim: NodeTrim::default(),
            grade: NodeGrade::neutral(),
            masks: MaskSettings::default(),
            note: String::new(),
        }
    }
}

impl CorrectorNode {
    /// Main as the default graph has it: Auto where there is Auto.
    #[must_use]
    pub fn main() -> Self {
        Self {
            name: MAIN_NAME.to_owned(),
            grade: NodeGrade::default(),
            ..Self::default()
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The graph
// ---------------------------------------------------------------------------------------------

/// The graph a photo's settings are (`docs/23` section 3.1): the Input, Main, the other correctors,
/// the Output and the links. The three fixed nodes always exist; `validated` checks the rest.
///
/// JSON: `{ "items": [ … ], "links": [ … ] }`, the items in the order Input, correctors by id,
/// Output, the links in the order of their ends.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeGraph {
    /// The Input.
    pub input: InputNode,
    /// Main, corrector 1.
    pub main: CorrectorNode,
    /// Every other corrector by id.
    pub extra: BTreeMap<u32, CorrectorNode>,
    /// The Film nodes by id. They share the number space of the correctors (an id is one or the other).
    pub films: BTreeMap<u32, FilmNode>,
    /// The Face Refinement nodes by id (`docs/27`). They share the number space of the correctors and the Film nodes.
    pub faces: BTreeMap<u32, FaceRefinementNode>,
    /// The Colour Uniform nodes by id (`docs/32`). They share the number space of the correctors, the Film nodes and the
    /// Face Refinement nodes.
    pub uniforms: BTreeMap<u32, ColorUniformNode>,
    /// The Blur nodes by id (`docs/33`). They share the number space of the correctors, the Film nodes, the Face Refinement
    /// nodes and the Colour Uniform nodes.
    pub blurs: BTreeMap<u32, BlurNode>,
    /// The Relight nodes by id (`docs/36`). They share the number space of every other numbered node.
    pub relights: BTreeMap<u32, RelightNode>,
    /// The Object Removal nodes by id (`docs/37`). They share the number space of every other numbered node.
    pub removals: BTreeMap<u32, RemovalNode>,
    /// The nodes of `docs/25` (Parallel, Layer, Splitter, Combiner) by id. They share the number space of the
    /// correctors and the Film nodes, and count toward the 64.
    pub mixers: BTreeMap<u32, MixerNode>,
    /// The Reference Grade containers by id (`docs/35`). They share the number space of every other numbered node and count as
    /// one node each toward the 64. An inner graph has none.
    pub agent_grades: BTreeMap<u32, AgentGradeNode>,
    /// The Output.
    pub output: OutputNode,
    /// The links.
    pub links: Vec<NodeLink>,
    /// Whether this is a container's inner graph (`docs/35` section 2.2): its own id space with no Main, a fixed Input and Output
    /// with no settings, at most 32 nodes and no container.
    pub(crate) inner: bool,
    /// What [`NodeGraph::inlined`] did, for a graph it made: empty for every graph read from a document.
    pub(crate) inlined: InlineMap,
}

impl NodeGraph {
    /// The default graph: Input → Main → Output with every field at its default and `look` on the
    /// Output.
    #[must_use]
    pub fn with_look(look: LookId) -> Self {
        Self {
            input: InputNode::default(),
            main: CorrectorNode::main(),
            extra: BTreeMap::new(),
            films: BTreeMap::new(),
            faces: BTreeMap::new(),
            uniforms: BTreeMap::new(),
            blurs: BTreeMap::new(),
            relights: BTreeMap::new(),
            removals: BTreeMap::new(),
            mixers: BTreeMap::new(),
            agent_grades: BTreeMap::new(),
            output: OutputNode::with_look(look),
            links: Self::default_links(),
            inner: false,
            inlined: InlineMap::default(),
        }
    }

    /// The default inner graph of a Reference Grade node: Input → Output, nothing inside (`docs/35` section 2.1).
    #[must_use]
    pub fn new_inner() -> Self {
        let mut g = Self::with_look(LookId::neutral());
        g.inner = true;
        g.links = vec![NodeLink::picture(NodeId::Input, NodeId::Output)];
        g.output.pos = [0.0, 0.0];
        g
    }

    /// Whether this is a container's inner graph.
    #[must_use]
    pub fn is_inner(&self) -> bool {
        self.inner
    }

    /// Whether this inner graph is the default one (nothing inside, Input → Output), which is not written.
    #[must_use]
    pub fn is_default_inner(&self) -> bool {
        *self == Self::new_inner()
    }

    /// Whether this inner graph passes its picture through: nothing but Input → Output as far as the render goes (the Output's
    /// picture link comes from the Input). A container with such a graph inlines nothing.
    #[must_use]
    pub fn is_pass_through(&self) -> bool {
        self.links.iter().any(|l| {
            l.to == NodeRef::picture(NodeId::Output) && l.from == NodeRef::picture(NodeId::Input)
        })
    }

    /// Whether id 1 is Main here: in the photo's graph it is, in an inner graph it is an ordinary node.
    fn is_main(&self, id: u32) -> bool {
        id == MAIN_ID && !self.inner
    }

    /// The links of the default graph: Input → Main → Output, pictures.
    #[must_use]
    pub fn default_links() -> Vec<NodeLink> {
        vec![
            NodeLink::picture(NodeId::Input, NodeId::MAIN),
            NodeLink::picture(NodeId::MAIN, NodeId::Output),
        ]
    }

    /// The corrector with this id (Main is 1).
    #[must_use]
    pub fn corrector(&self, id: u32) -> Option<&CorrectorNode> {
        if self.is_main(id) {
            Some(&self.main)
        } else {
            self.extra.get(&id)
        }
    }

    /// The corrector with this id, to change.
    pub fn corrector_mut(&mut self, id: u32) -> Option<&mut CorrectorNode> {
        if self.is_main(id) {
            Some(&mut self.main)
        } else {
            self.extra.get_mut(&id)
        }
    }

    /// Every corrector by id, Main first.
    pub fn correctors(&self) -> impl Iterator<Item = (u32, &CorrectorNode)> {
        (!self.inner)
            .then_some((MAIN_ID, &self.main))
            .into_iter()
            .chain(self.extra.iter().map(|(id, n)| (*id, n)))
    }

    /// The number of correctors, Main included (an inner graph has no Main).
    #[must_use]
    pub fn corrector_count(&self) -> usize {
        usize::from(!self.inner) + self.extra.len()
    }

    /// The Film node with this id.
    #[must_use]
    pub fn film(&self, id: u32) -> Option<&FilmNode> {
        self.films.get(&id)
    }

    /// The Film node with this id, to change.
    pub fn film_mut(&mut self, id: u32) -> Option<&mut FilmNode> {
        self.films.get_mut(&id)
    }

    /// The Face Refinement node with this id.
    #[must_use]
    pub fn face_refinement(&self, id: u32) -> Option<&FaceRefinementNode> {
        self.faces.get(&id)
    }

    /// The Face Refinement node with this id, to change.
    pub fn face_refinement_mut(&mut self, id: u32) -> Option<&mut FaceRefinementNode> {
        self.faces.get_mut(&id)
    }

    /// The Colour Uniform node with this id.
    #[must_use]
    pub fn color_uniform(&self, id: u32) -> Option<&ColorUniformNode> {
        self.uniforms.get(&id)
    }

    /// The Colour Uniform node with this id, to change.
    pub fn color_uniform_mut(&mut self, id: u32) -> Option<&mut ColorUniformNode> {
        self.uniforms.get_mut(&id)
    }

    /// The Blur node with this id.
    #[must_use]
    pub fn blur(&self, id: u32) -> Option<&BlurNode> {
        self.blurs.get(&id)
    }

    /// The Blur node with this id, to change.
    pub fn blur_mut(&mut self, id: u32) -> Option<&mut BlurNode> {
        self.blurs.get_mut(&id)
    }

    /// The Relight node with this id.
    #[must_use]
    pub fn relight(&self, id: u32) -> Option<&RelightNode> {
        self.relights.get(&id)
    }

    /// The Relight node with this id, to change.
    pub fn relight_mut(&mut self, id: u32) -> Option<&mut RelightNode> {
        self.relights.get_mut(&id)
    }

    /// The Object Removal node with this id.
    #[must_use]
    pub fn removal(&self, id: u32) -> Option<&RemovalNode> {
        self.removals.get(&id)
    }

    /// The Object Removal node with this id, to change.
    pub fn removal_mut(&mut self, id: u32) -> Option<&mut RemovalNode> {
        self.removals.get_mut(&id)
    }

    /// The Reference Grade container with this id.
    #[must_use]
    pub fn agent_grade(&self, id: u32) -> Option<&AgentGradeNode> {
        self.agent_grades.get(&id)
    }

    /// The Reference Grade container with this id, to change.
    pub fn agent_grade_mut(&mut self, id: u32) -> Option<&mut AgentGradeNode> {
        self.agent_grades.get_mut(&id)
    }

    /// The node of `docs/25` with this id.
    #[must_use]
    pub fn mixer(&self, id: u32) -> Option<&MixerNode> {
        self.mixers.get(&id)
    }

    /// The node of `docs/25` with this id, to change.
    pub fn mixer_mut(&mut self, id: u32) -> Option<&mut MixerNode> {
        self.mixers.get_mut(&id)
    }

    /// The mask rows of a numbered node, whatever its kind (a corrector's, a Film node's or a Face Refinement node's).
    /// The nodes of `docs/25` have none.
    #[must_use]
    pub fn masks_of(&self, id: u32) -> Option<&MaskSettings> {
        self.corrector(id)
            .map(|c| &c.masks)
            .or_else(|| self.films.get(&id).map(|f| &f.masks))
            .or_else(|| self.faces.get(&id).map(|f| &f.masks))
            .or_else(|| self.uniforms.get(&id).map(|f| &f.masks))
            .or_else(|| self.blurs.get(&id).map(|f| &f.masks))
            .or_else(|| self.relights.get(&id).map(|f| &f.masks))
    }

    /// The mask rows of a numbered node, to change.
    pub fn masks_of_mut(&mut self, id: u32) -> Option<&mut MaskSettings> {
        if self.is_main(id) {
            return Some(&mut self.main.masks);
        }
        if self.extra.contains_key(&id) {
            return self.extra.get_mut(&id).map(|c| &mut c.masks);
        }
        if self.films.contains_key(&id) {
            return self.films.get_mut(&id).map(|f| &mut f.masks);
        }
        if self.uniforms.contains_key(&id) {
            return self.uniforms.get_mut(&id).map(|f| &mut f.masks);
        }
        if self.blurs.contains_key(&id) {
            return self.blurs.get_mut(&id).map(|f| &mut f.masks);
        }
        if self.relights.contains_key(&id) {
            return self.relights.get_mut(&id).map(|f| &mut f.masks);
        }
        self.faces.get_mut(&id).map(|f| &mut f.masks)
    }

    /// The masks of every numbered node, by id.
    pub fn all_masks(&self) -> impl Iterator<Item = (u32, &MaskSettings)> {
        self.correctors()
            .map(|(id, c)| (id, &c.masks))
            .chain(self.films.iter().map(|(id, f)| (*id, &f.masks)))
            .chain(self.faces.iter().map(|(id, f)| (*id, &f.masks)))
            .chain(self.uniforms.iter().map(|(id, f)| (*id, &f.masks)))
            .chain(self.blurs.iter().map(|(id, f)| (*id, &f.masks)))
            .chain(self.relights.iter().map(|(id, f)| (*id, &f.masks)))
    }

    /// The number of numbered nodes: the correctors (Main included), the Film nodes, the Face Refinement nodes and the
    /// nodes of `docs/25`.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.corrector_count()
            + self.films.len()
            + self.faces.len()
            + self.uniforms.len()
            + self.blurs.len()
            + self.relights.len()
            + self.removals.len()
            + self.mixers.len()
            + self.agent_grades.len()
    }

    /// The numbered nodes with their kinds, by id.
    #[must_use]
    pub fn numbered(&self) -> Vec<(u32, NodeKind)> {
        let mut v: Vec<(u32, NodeKind)> = self
            .correctors()
            .map(|(id, _)| (id, NodeKind::Corrector))
            .chain(self.films.keys().map(|id| (*id, NodeKind::Film)))
            .chain(self.faces.keys().map(|id| (*id, NodeKind::FaceRefinement)))
            .chain(self.uniforms.keys().map(|id| (*id, NodeKind::ColorUniform)))
            .chain(self.blurs.keys().map(|id| (*id, NodeKind::Blur)))
            .chain(self.relights.keys().map(|id| (*id, NodeKind::Relight)))
            .chain(self.removals.keys().map(|id| (*id, NodeKind::Removal)))
            .chain(self.mixers.iter().map(|(id, m)| (*id, m.kind())))
            .chain(
                self.agent_grades
                    .keys()
                    .map(|id| (*id, NodeKind::AgentGrade)),
            )
            .collect();
        v.sort_by_key(|(id, _)| *id);
        v
    }

    /// What kind of node `id` is in this graph, or `None` when the graph has no such node.
    #[must_use]
    pub fn kind_of(&self, id: NodeId) -> Option<NodeKind> {
        match id {
            NodeId::Input => Some(NodeKind::Input),
            NodeId::Output => Some(NodeKind::Output),
            NodeId::Corrector(n) if self.films.contains_key(&n) => Some(NodeKind::Film),
            NodeId::Corrector(n) if self.faces.contains_key(&n) => Some(NodeKind::FaceRefinement),
            NodeId::Corrector(n) if self.uniforms.contains_key(&n) => Some(NodeKind::ColorUniform),
            NodeId::Corrector(n) if self.blurs.contains_key(&n) => Some(NodeKind::Blur),
            NodeId::Corrector(n) if self.relights.contains_key(&n) => Some(NodeKind::Relight),
            NodeId::Corrector(n) if self.removals.contains_key(&n) => Some(NodeKind::Removal),
            NodeId::Corrector(n) if self.mixers.contains_key(&n) => {
                self.mixers.get(&n).map(MixerNode::kind)
            }
            NodeId::Corrector(n) if self.agent_grades.contains_key(&n) => {
                Some(NodeKind::AgentGrade)
            }
            NodeId::Corrector(n) => self.corrector(n).map(|_| NodeKind::Corrector),
        }
    }

    /// The ids of every node in written order: the Input, the numbered nodes by id, the Output.
    #[must_use]
    pub fn ids(&self) -> Vec<NodeId> {
        std::iter::once(NodeId::Input)
            .chain(
                self.numbered()
                    .into_iter()
                    .map(|(id, _)| NodeId::Corrector(id)),
            )
            .chain(std::iter::once(NodeId::Output))
            .collect()
    }

    /// Whether the graph has this node.
    #[must_use]
    pub fn has(&self, id: NodeId) -> bool {
        self.kind_of(id).is_some()
    }

    /// A node's place in the written order (its index in `items`).
    #[must_use]
    pub fn item_index(&self, id: NodeId) -> usize {
        match id {
            NodeId::Input => 0,
            NodeId::Corrector(n) => {
                1 + self
                    .numbered()
                    .into_iter()
                    .take_while(|(i, _)| *i < n)
                    .count()
            }
            NodeId::Output => 1 + self.node_count(),
        }
    }

    /// The position of a node.
    #[must_use]
    pub fn pos(&self, id: NodeId) -> Option<NodePos> {
        match id {
            NodeId::Input => Some(self.input.pos),
            NodeId::Output => Some(self.output.pos),
            NodeId::Corrector(n) => self
                .corrector(n)
                .map(|c| c.pos)
                .or_else(|| self.film(n).map(|f| f.pos))
                .or_else(|| self.face_refinement(n).map(|f| f.pos))
                .or_else(|| self.color_uniform(n).map(|f| f.pos))
                .or_else(|| self.blur(n).map(|f| f.pos))
                .or_else(|| self.relight(n).map(|f| f.pos))
                .or_else(|| self.removal(n).map(|f| f.pos))
                .or_else(|| self.agent_grade(n).map(|f| f.pos))
                .or_else(|| self.mixer(n).map(MixerNode::pos)),
        }
    }

    /// The position of a numbered node, to change.
    pub fn pos_mut(&mut self, id: u32) -> Option<&mut NodePos> {
        if self.is_main(id) {
            return Some(&mut self.main.pos);
        }
        if self.extra.contains_key(&id) {
            return self.extra.get_mut(&id).map(|c| &mut c.pos);
        }
        if self.films.contains_key(&id) {
            return self.films.get_mut(&id).map(|f| &mut f.pos);
        }
        if self.faces.contains_key(&id) {
            return self.faces.get_mut(&id).map(|f| &mut f.pos);
        }
        if self.uniforms.contains_key(&id) {
            return self.uniforms.get_mut(&id).map(|f| &mut f.pos);
        }
        if self.blurs.contains_key(&id) {
            return self.blurs.get_mut(&id).map(|f| &mut f.pos);
        }
        if self.relights.contains_key(&id) {
            return self.relights.get_mut(&id).map(|f| &mut f.pos);
        }
        if self.removals.contains_key(&id) {
            return self.removals.get_mut(&id).map(|f| &mut f.pos);
        }
        if self.agent_grades.contains_key(&id) {
            return self.agent_grades.get_mut(&id).map(|f| &mut f.pos);
        }
        self.mixers.get_mut(&id).map(MixerNode::pos_mut)
    }

    /// Puts the nodes whose place was not given (`unplaced`) in a row by their number, at y = 0:
    /// the Input first, the correctors in id order from x = 0, the Output last.
    pub(crate) fn place(&mut self, unplaced: &BTreeSet<NodeId>) {
        if unplaced.contains(&NodeId::Input) {
            self.input.pos = INPUT_POS;
        }
        let count = self.node_count();
        for (k, (id, _)) in self.numbered().into_iter().enumerate() {
            if !unplaced.contains(&NodeId::Corrector(id)) {
                continue;
            }
            if let Some(p) = self.pos_mut(id) {
                *p = [k as f64, 0.0];
            }
        }
        if unplaced.contains(&NodeId::Output) {
            self.output.pos = [count as f64, 0.0];
        }
    }

    /// Sorts the links into the written order: by the ends of each, the from-node in the order of
    /// ids, then its port, then the to-node and its port.
    pub(crate) fn sort_links(&mut self) {
        self.links.sort();
    }

    // -----------------------------------------------------------------------------------------
    // Rules
    // -----------------------------------------------------------------------------------------

    /// Checks the rules of `docs/23` section 3.5 that concern the links and the number of nodes.
    ///
    /// # Errors
    ///
    /// The first rule that is broken, as a [`GraphError`].
    pub fn check(&self) -> Result<(), GraphError> {
        if self.inner {
            // An inner graph (`docs/35` section 2.2): no container inside, at most 32 nodes.
            if !self.agent_grades.is_empty() {
                return Err(GraphError::ContainerInContainer);
            }
            if self.node_count() > MAX_INNER_NODES {
                return Err(GraphError::TooManyInnerNodes);
            }
        } else if self.node_count() > MAX_CORRECTORS {
            return Err(GraphError::TooManyNodes);
        }
        // The inner Input also offers the key arriving at the container, and the inner Output also takes the key that goes on.
        let out_ports = |kind: NodeKind| -> &'static [Port] {
            if self.inner && kind == NodeKind::Input {
                &[Port::Picture, Port::Key]
            } else {
                ports_out(kind)
            }
        };
        let in_ports = |kind: NodeKind| -> &'static [Port] {
            if self.inner && kind == NodeKind::Output {
                &[Port::Picture, Port::Key]
            } else {
                ports_in(kind)
            }
        };
        for link in &self.links {
            for end in [&link.from, &link.to] {
                if !self.has(end.node) {
                    return Err(GraphError::UnknownNode(end.node.to_string()));
                }
            }
            if matches!(link.from.node, NodeId::Output) || matches!(link.to.node, NodeId::Input) {
                return Err(GraphError::LinkDirection);
            }
            let from_kind = self.kind_of(link.from.node).unwrap_or(NodeKind::Corrector);
            let to_kind = self.kind_of(link.to.node).unwrap_or(NodeKind::Corrector);
            if !out_ports(from_kind).contains(&link.from.port) {
                return Err(GraphError::UnknownPort {
                    node: link.from.node.sentence(),
                    port: link.from.port.to_string(),
                });
            }
            if to_kind.is_mixer() && link.to.port.is_past_last_input() {
                return Err(GraphError::TooManyMixerInputs);
            }
            if !in_ports(to_kind).contains(&link.to.port) {
                return Err(GraphError::UnknownPort {
                    node: link.to.node.sentence(),
                    port: link.to.port.to_string(),
                });
            }
            if link.from.port.port_type() != link.to.port.port_type() {
                return Err(GraphError::LinkPortTypes);
            }
        }
        let mut into: BTreeMap<(NodeId, &Port), usize> = BTreeMap::new();
        for link in &self.links {
            let n = into.entry((link.to.node, &link.to.port)).or_insert(0);
            *n += 1;
            if *n > 1 {
                return Err(GraphError::TwoLinks {
                    node: link.to.node.sentence(),
                    port: link.to.port.to_string(),
                });
            }
        }
        for (id, kind) in self.numbered() {
            if !kind.is_mixer() {
                continue;
            }
            let linked: BTreeSet<u8> = (1..=MIXER_INPUTS)
                .filter(|k| into.contains_key(&(NodeId::Corrector(id), &Port::PictureN(*k))))
                .collect();
            let Some(missing) = (1..=MIXER_INPUTS).find(|k| !linked.contains(k)) else {
                continue;
            };
            if let Some(after) = linked.iter().find(|k| **k > missing) {
                return Err(GraphError::MixerInputGap {
                    node: NodeId::Corrector(id).sentence(),
                    linked: *after,
                    missing,
                });
            }
        }
        if !into.contains_key(&(NodeId::Output, &Port::Picture)) {
            return Err(GraphError::OutputLink);
        }
        let main_from_input = self.inner
            || self.links.iter().any(|l| {
                l.to == NodeRef::picture(NodeId::MAIN) && l.from == NodeRef::picture(NodeId::Input)
            });
        if !main_from_input {
            return Err(GraphError::MainInput);
        }
        if self.has_cycle() {
            return Err(GraphError::Cycle);
        }
        Ok(())
    }

    /// Whether the links, picture and key together, make a circle.
    fn has_cycle(&self) -> bool {
        let mut next: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
        for link in &self.links {
            next.entry(link.from.node).or_default().push(link.to.node);
        }
        // Kahn's algorithm: peel the nodes that nothing points at; what is left is on a circle.
        let mut indegree: BTreeMap<NodeId, usize> =
            self.ids().into_iter().map(|n| (n, 0)).collect();
        for to in next.values().flatten() {
            *indegree.entry(*to).or_insert(0) += 1;
        }
        let mut ready: Vec<NodeId> = indegree
            .iter()
            .filter(|(_, d)| **d == 0)
            .map(|(n, _)| *n)
            .collect();
        let mut seen = 0;
        while let Some(n) = ready.pop() {
            seen += 1;
            for to in next.get(&n).into_iter().flatten() {
                if let Some(d) = indegree.get_mut(to) {
                    *d -= 1;
                    if *d == 0 {
                        ready.push(*to);
                    }
                }
            }
        }
        seen < indegree.len()
    }
}

impl Serialize for NodeGraph {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        fn item<T: Serialize, E: serde::ser::Error>(
            id: NodeId,
            kind: NodeKind,
            node: &T,
        ) -> Result<Value, E> {
            let mut v = serde_json::to_value(node).map_err(E::custom)?;
            if let Value::Object(map) = &mut v {
                map.insert(
                    "id".to_owned(),
                    serde_json::to_value(id).map_err(E::custom)?,
                );
                map.insert("kind".to_owned(), Value::String(kind.name().to_owned()));
            }
            Ok(v)
        }
        let mut items = Vec::with_capacity(self.node_count() + 2);
        // An inner graph's Input and Output have no settings: they are written with their place when it is not the default.
        let fixed = |id: NodeId, pos: NodePos, default: NodePos| -> Value {
            let mut map = Map::new();
            map.insert("id".to_owned(), Value::String(id.to_string()));
            if pos != default {
                map.insert("pos".to_owned(), serde_json::json!(pos));
            }
            Value::Object(map)
        };
        if self.inner {
            items.push(fixed(NodeId::Input, self.input.pos, INPUT_POS));
        } else {
            items.push(item(NodeId::Input, NodeKind::Input, &self.input)?);
        }
        for (id, kind) in self.numbered() {
            let node = NodeId::Corrector(id);
            match kind {
                NodeKind::Film => {
                    if let Some(f) = self.film(id) {
                        items.push(item(node, kind, f)?);
                    }
                }
                NodeKind::FaceRefinement => {
                    if let Some(f) = self.face_refinement(id) {
                        items.push(item(node, kind, f)?);
                    }
                }
                NodeKind::ColorUniform => {
                    if let Some(f) = self.color_uniform(id) {
                        items.push(item(node, kind, f)?);
                    }
                }
                NodeKind::Blur => {
                    if let Some(f) = self.blur(id) {
                        items.push(item(node, kind, f)?);
                    }
                }
                NodeKind::Relight => {
                    if let Some(f) = self.relight(id) {
                        items.push(item(node, kind, f)?);
                    }
                }
                NodeKind::Removal => {
                    if let Some(f) = self.removal(id) {
                        items.push(item(node, kind, f)?);
                    }
                }
                NodeKind::Corrector => {
                    if let Some(c) = self.corrector(id) {
                        items.push(item(node, kind, c)?);
                    }
                }
                NodeKind::AgentGrade => {
                    if let Some(f) = self.agent_grade(id) {
                        items.push(item(node, kind, f)?);
                    }
                }
                NodeKind::Parallel | NodeKind::Layer | NodeKind::Splitter | NodeKind::Combiner => {
                    if let Some(m) = self.mixer(id) {
                        match m {
                            MixerNode::Parallel(n) => items.push(item(node, kind, n)?),
                            MixerNode::Layer(n) => items.push(item(node, kind, n)?),
                            MixerNode::Splitter(n) => items.push(item(node, kind, n)?),
                            MixerNode::Combiner(n) => items.push(item(node, kind, n)?),
                        }
                    }
                }
                // `numbered` lists only numbered nodes.
                NodeKind::Input | NodeKind::Output => {}
            }
        }
        if self.inner {
            items.push(fixed(
                NodeId::Output,
                self.output.pos,
                [self.node_count() as f64, 0.0],
            ));
        } else {
            items.push(item(NodeId::Output, NodeKind::Output, &self.output)?);
        }
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry("items", &items)?;
        map.serialize_entry("links", &self.links)?;
        map.end()
    }
}

// ---------------------------------------------------------------------------------------------
// Reading a document over the default graph
// ---------------------------------------------------------------------------------------------

/// The fields every node has besides its kind's own.
const COMMON_FIELDS: [&str; 3] = ["id", "kind", "pos"];

/// The fields of each kind, for the unknown-field rule.
pub(crate) fn node_fields(kind: NodeKind) -> &'static [&'static str] {
    match kind {
        NodeKind::Input => &[
            "exposure",
            "light_source",
            "white_balance",
            "white_pick",
            "rolloff",
            "decode",
            "noise_reduction",
            "sharpen",
            "lens",
            "crop",
            "orientation",
        ],
        NodeKind::Output => &["look", "look_intensity", "output_sharpening"],
        NodeKind::Corrector => &["name", "bypass", "trim", "grade", "masks", "note"],
        NodeKind::Film => &[
            "name", "bypass", "film", "print", "halation", "grain", "strength", "masks", "note",
        ],
        NodeKind::FaceRefinement => &[
            "name",
            "bypass",
            "same_for_all",
            "all",
            "faces",
            "protect",
            "masks",
            "note",
        ],
        NodeKind::ColorUniform => &[
            "name", "bypass", "target", "compress", "trim", "grade", "masks", "note",
        ],
        NodeKind::Blur => &[
            "name",
            "bypass",
            "type",
            "soft",
            "lens",
            "motion",
            "zoom",
            "respect_mask_edges",
            "masks",
            "note",
        ],
        NodeKind::Relight => &["name", "bypass", "trim", "grade", "light", "masks", "note"],
        NodeKind::Removal => &["name", "bypass", "removals", "note"],
        NodeKind::Parallel => &["name", "bypass", "note"],
        NodeKind::Layer => &["name", "bypass", "mode", "opacity", "note"],
        NodeKind::Splitter | NodeKind::Combiner => &["name", "note"],
        NodeKind::AgentGrade => &["name", "bypass", "strength", "summary", "graph", "note"],
    }
}

fn parse_error(e: serde_json::Error) -> SettingsError {
    SettingsError::Parse(e.to_string())
}

impl NodeGraph {
    /// Reads a graph document (`{ "items": […], "links": […] }`) over the default graph that has
    /// `default_look` on its Output. A listed node's missing fields take their defaults, the fixed
    /// three need not be listed, and `links` left out are the default links.
    ///
    /// # Errors
    ///
    /// [`SettingsError::Graph`] for a node of a kind this version does not know, two nodes with
    /// one id, a field the node's kind does not have or a new node without a `kind`;
    /// [`SettingsError::Parse`] for anything serde refuses.
    pub fn read(value: Value, default_look: &LookId) -> Result<Self, SettingsError> {
        Self::read_with(value, default_look, false)
    }

    /// Reads the inner graph of a Reference Grade node (`docs/35` section 2.2) over the default inner graph (Input → Output): the
    /// same document shape as [`NodeGraph::read`], with ids of its own, no Main, an Input and Output that carry only a `pos`, and
    /// no container.
    ///
    /// # Errors
    ///
    /// As [`NodeGraph::read`], and [`GraphError::ContainerInContainer`] for an `agent_grade` node.
    pub fn read_inner(value: Value) -> Result<Self, SettingsError> {
        Self::read_with(value, &LookId::neutral(), true)
    }

    fn read_with(value: Value, default_look: &LookId, inner: bool) -> Result<Self, SettingsError> {
        let Value::Object(mut doc) = value else {
            return Err(SettingsError::Parse(
                "`nodes` must be an object with `items` and `links`".to_owned(),
            ));
        };
        let items = doc.remove("items");
        let links = doc.remove("links");
        if let Some(key) = doc.keys().next() {
            return Err(SettingsError::Parse(format!(
                "unknown field `{key}` in `nodes`, expected `items` or `links`"
            )));
        }
        let mut graph = if inner {
            Self::new_inner()
        } else {
            Self::with_look(default_look.clone())
        };
        // The fixed three keep the default graph's places unless the document lists them.
        let mut unplaced: BTreeSet<NodeId> = BTreeSet::new();
        let mut placed: BTreeSet<NodeId> = BTreeSet::new();
        let mut seen = BTreeSet::new();
        let mut removed: Vec<NodeId> = Vec::new();
        let items = match items {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(a)) => a,
            Some(_) => {
                return Err(SettingsError::Parse(
                    "`items` must be a list of nodes".to_owned(),
                ));
            }
        };
        for item in items {
            let Value::Object(mut map) = item else {
                return Err(SettingsError::Parse("a node must be an object".to_owned()));
            };
            let id: NodeId = match map.remove("id") {
                Some(v) => serde_json::from_value(v).map_err(parse_error)?,
                None => {
                    return Err(SettingsError::Parse(
                        "a node needs an `id` (“input”, “output” or a number)".to_owned(),
                    ));
                }
            };
            if !seen.insert(id) {
                return Err(GraphError::DuplicateId(id.to_string()).into());
            }
            // A Reference Grade node of the 0.2.5 test versions (`docs/35` section 12): not read, and its place in the picture
            // path is bridged below.
            if matches!(map.get("kind"), Some(Value::String(k)) if k == REMOVED_KIND) {
                removed.push(id);
                continue;
            }
            let given = match map.remove("kind") {
                Some(Value::String(k)) => Some(NodeKind::parse(&k)?),
                Some(other) => {
                    return Err(SettingsError::Parse(format!(
                        "a node's kind must be a word, not {other}"
                    )));
                }
                None => None,
            };
            if inner && given == Some(NodeKind::AgentGrade) {
                return Err(GraphError::ContainerInContainer.into());
            }
            let kind = match (id, given) {
                (NodeId::Input, None | Some(NodeKind::Input)) => NodeKind::Input,
                (NodeId::Output, None | Some(NodeKind::Output)) => NodeKind::Output,
                (NodeId::Corrector(_), Some(NodeKind::Corrector)) => NodeKind::Corrector,
                (
                    NodeId::Corrector(n),
                    Some(
                        k @ (NodeKind::Film
                        | NodeKind::FaceRefinement
                        | NodeKind::ColorUniform
                        | NodeKind::Blur
                        | NodeKind::Relight
                        | NodeKind::Removal
                        | NodeKind::Parallel
                        | NodeKind::Layer
                        | NodeKind::Splitter
                        | NodeKind::Combiner
                        | NodeKind::AgentGrade),
                    ),
                ) if inner || n != MAIN_ID => k,
                (NodeId::Corrector(n), None) if n == MAIN_ID && !inner => NodeKind::Corrector,
                (NodeId::Corrector(_), None) => {
                    return Err(GraphError::NeedsKind(id.to_string()).into());
                }
                _ => return Err(GraphError::MissingFixed.into()),
            };
            for key in map.keys() {
                // An inner Input and Output have no settings: only their place.
                if inner
                    && matches!(kind, NodeKind::Input | NodeKind::Output)
                    && !COMMON_FIELDS.contains(&key.as_str())
                {
                    return Err(GraphError::UnknownField {
                        kind: kind.sentence(),
                        field: key.clone(),
                    }
                    .into());
                }
                if !COMMON_FIELDS.contains(&key.as_str())
                    && !node_fields(kind).contains(&key.as_str())
                    && is_field_of_some_kind(key)
                {
                    return Err(GraphError::UnknownField {
                        kind: kind.sentence(),
                        field: key.clone(),
                    }
                    .into());
                }
            }
            super::masks::check_combine(
                map.get("masks"),
                &match id {
                    NodeId::Corrector(n) => format!("Node {n}"),
                    NodeId::Input => "The input".to_owned(),
                    NodeId::Output => "The output".to_owned(),
                },
            )?;
            if map.contains_key("pos") {
                placed.insert(id);
            } else {
                unplaced.insert(id);
            }
            match id {
                NodeId::Input if inner => {
                    if let Some(p) = map.get("pos") {
                        graph.input.pos = serde_json::from_value(p.clone()).map_err(parse_error)?;
                    }
                }
                NodeId::Output if inner => {
                    if let Some(p) = map.get("pos") {
                        graph.output.pos =
                            serde_json::from_value(p.clone()).map_err(parse_error)?;
                    }
                }
                NodeId::Input => graph.input = read_node(map)?,
                NodeId::Output => {
                    let named = map.contains_key("look");
                    let mut out: OutputNode = read_node(map)?;
                    if !named {
                        out.look = default_look.clone();
                    }
                    graph.output = out;
                }
                NodeId::Corrector(n) if kind.is_mixer_family() => {
                    let node = MixerNode::from_value(kind, Value::Object(map))
                        .map_err(parse_error)?
                        .ok_or_else(|| GraphError::UnknownKind(kind.name().to_owned()))?;
                    graph.mixers.insert(n, node);
                }
                NodeId::Corrector(n) if kind == NodeKind::AgentGrade => {
                    // The inner graph is read by the inner rules, so that its own sentences reach the caller.
                    let inner_graph = map.remove("graph");
                    let named = map.contains_key("name");
                    let mut node: AgentGradeNode = read_node(map)?;
                    if !named {
                        node.name = DEFAULT_AGENT_GRADE_NAME.to_owned();
                    }
                    if let Some(v) = inner_graph {
                        node.graph = Self::read_inner(v)?;
                    }
                    graph.agent_grades.insert(n, node);
                }
                NodeId::Corrector(n) if kind == NodeKind::FaceRefinement => {
                    let named = map.contains_key("name");
                    let mut node: FaceRefinementNode = read_node(map)?;
                    if !named {
                        node.name = DEFAULT_FACE_REFINEMENT_NAME.to_owned();
                    }
                    graph.faces.insert(n, node);
                }
                NodeId::Corrector(n) if kind == NodeKind::Blur => {
                    let named = map.contains_key("name");
                    // A group that is not an object is a parse error (serde alone would read a list as a group's fields).
                    for group in ["soft", "lens", "motion", "zoom"] {
                        if map.get(group).is_some_and(|v| !v.is_object()) {
                            return Err(SettingsError::Parse(format!(
                                "a Blur node's `{group}` must be an object"
                            )));
                        }
                    }
                    let mut node: BlurNode = read_node(map)?;
                    if !named {
                        node.name = DEFAULT_BLUR_NAME.to_owned();
                    }
                    graph.blurs.insert(n, node);
                }
                NodeId::Corrector(n) if kind == NodeKind::Removal => {
                    let named = map.contains_key("name");
                    if map.get("removals").is_some_and(|v| !v.is_array()) {
                        return Err(SettingsError::Parse(
                            "an Object Removal node's `removals` must be a list".to_owned(),
                        ));
                    }
                    let mut node: RemovalNode = read_node(map)?;
                    if !named {
                        node.name = DEFAULT_REMOVAL_NAME.to_owned();
                    }
                    graph.removals.insert(n, node);
                }
                NodeId::Corrector(n) if kind == NodeKind::Relight => {
                    let named = map.contains_key("name");
                    let mut node: RelightNode = read_node(map)?;
                    if !named {
                        node.name = DEFAULT_RELIGHT_NAME.to_owned();
                    }
                    graph.relights.insert(n, node);
                }
                NodeId::Corrector(n) if kind == NodeKind::ColorUniform => {
                    let named = map.contains_key("name");
                    let mut node: ColorUniformNode = read_node(map)?;
                    if !named {
                        node.name = DEFAULT_UNIFORM_NAME.to_owned();
                    }
                    graph.uniforms.insert(n, node);
                }
                NodeId::Corrector(n) if kind == NodeKind::Film => {
                    let named = map.contains_key("name");
                    let mut node: FilmNode = read_node(map)?;
                    if !named {
                        node.name = DEFAULT_FILM_NAME.to_owned();
                    }
                    graph.films.insert(n, node);
                }
                NodeId::Corrector(n) => {
                    let named = map.contains_key("name");
                    let graded = map.contains_key("grade");
                    let mut node: CorrectorNode = read_node(map)?;
                    if n == MAIN_ID && !inner && !graded {
                        // Main's missing grade is Auto where there is Auto (a new corrector's own
                        // default is a manual 0, `docs/23` section 3.2).
                        node.grade = NodeGrade::default();
                    }
                    if !named {
                        node.name = if n == MAIN_ID && !inner {
                            MAIN_NAME
                        } else {
                            DEFAULT_NAME
                        }
                        .to_owned();
                    }
                    if n == MAIN_ID && !inner {
                        graph.main = node;
                    } else {
                        graph.extra.insert(n, node);
                    }
                }
            }
        }
        if let Some(v) = links {
            graph.links = serde_json::from_value(v).map_err(parse_error)?;
            bridge_removed(&mut graph.links, &removed);
        }
        if (!graph.extra.is_empty()
            || !graph.films.is_empty()
            || !graph.faces.is_empty()
            || !graph.uniforms.is_empty()
            || !graph.blurs.is_empty()
            || !graph.relights.is_empty()
            || !graph.removals.is_empty()
            || !graph.agent_grades.is_empty()
            || !graph.mixers.is_empty())
            && !placed.contains(&NodeId::Output)
        {
            // Correctors were added: the Output goes to the end of the row.
            unplaced.insert(NodeId::Output);
        }
        graph.place(&unplaced);
        Ok(graph)
    }
}

/// The kind name of the numeric Reference Grade node of the 0.2.5 test versions, which this version no longer has. A document
/// that holds one is read without it (`docs/35` section 12): [`NodeGraph::read`] leaves the node out and bridges its place in the
/// picture path.
pub(crate) const REMOVED_KIND: &str = "reference_grade";

/// The notice for a document that held a Reference Grade node of the test versions (`docs/35` section 12). It is shown where the
/// document is opened: an album, a preset being applied, `--settings` of `ym`.
pub const REMOVED_REFERENCE_GRADE_NOTICE: &str = "This photo had a Reference Grade from a test version. It was removed; add Reference Grade to grade it again.";

/// Whether a settings document (the `ym:Settings` JSON) holds a node of the removed `reference_grade` kind, which
/// [`NodeGraph::read`] leaves out. Callers that open documents ask this of the raw document to say
/// [`REMOVED_REFERENCE_GRADE_NOTICE`].
#[must_use]
pub fn has_removed_reference_grade(settings: &Value) -> bool {
    settings
        .get("nodes")
        .and_then(|n| n.get("items"))
        .and_then(Value::as_array)
        .is_some_and(|items| {
            items
                .iter()
                .any(|i| matches!(i.get("kind"), Some(Value::String(k)) if k == REMOVED_KIND))
        })
}

/// Takes the `removed` nodes out of `links`: the picture link into a removed node is joined to whatever the node's picture output
/// fed, so the photo renders as if the node were bypassed; its key links, in and out, are dropped.
fn bridge_removed(links: &mut Vec<NodeLink>, removed: &[NodeId]) {
    for id in removed {
        let source = links
            .iter()
            .find(|l| l.to.node == *id && l.to.port == Port::Picture)
            .map(|l| l.from.clone());
        let targets: Vec<NodeRef> = links
            .iter()
            .filter(|l| l.from.node == *id && l.from.port == Port::Picture)
            .map(|l| l.to.clone())
            .collect();
        links.retain(|l| l.from.node != *id && l.to.node != *id);
        if let Some(from) = source {
            for to in targets {
                links.push(NodeLink {
                    from: from.clone(),
                    to,
                });
            }
        }
    }
}

/// Whether `key` is a field of some node kind (so that a known field on the wrong kind is told
/// from a typo, which serde reports with its own words).
fn is_field_of_some_kind(key: &str) -> bool {
    NodeKind::ALL.iter().any(|k| node_fields(*k).contains(&key)) || RETIRED_FIELDS.contains(&key)
}

/// Field names no kind has but a person may well write: the Colour Uniform node has no `range` (its masks are its
/// selection, `docs/32` section 2.3), and the refusal says so in the plain unknown-field sentence.
const RETIRED_FIELDS: [&str; 4] = ["range", "strength_ev", "color", "relief"];

/// Reads the fields of one node (everything but `id` and `kind`) over its defaults.
fn read_node<T: serde::de::DeserializeOwned>(map: Map<String, Value>) -> Result<T, SettingsError> {
    serde_json::from_value(Value::Object(map)).map_err(parse_error)
}

impl<'de> Deserialize<'de> for NodeGraph {
    /// A graph read over the default graph with Neutral on the Output; sessions and `ym` read
    /// documents through [`DevelopSettings::from_value`](super::DevelopSettings::from_value), which
    /// has the user's default look.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        // A `Parse` error already says "The settings can't be read:" where the document is read; the inner text
        // alone goes up, so the sentence is not said twice.
        Self::read(value, &LookId::neutral()).map_err(|e| match e {
            SettingsError::Parse(text) => de::Error::custom(text),
            other => de::Error::custom(other),
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Checking and clamping (`docs/23` section 3.5)
// ---------------------------------------------------------------------------------------------

/// Collects what clamping changed.
#[derive(Default)]
pub(crate) struct Sanitiser {
    pub(crate) clamped: Vec<FieldRef>,
}

impl Sanitiser {
    pub(crate) fn note(&mut self, node: NodeId, field: SettingsField, changed: bool) {
        let r = FieldRef { node, field };
        if changed && !self.clamped.contains(&r) {
            self.clamped.push(r);
        }
    }
}

use super::{
    BalanceValue, EXPOSURE_RANGE_EV, KELVIN_RANGE_K, LENS_AMOUNT_RANGE, LOOK_INTENSITY_RANGE,
    NOISE_REDUCTION_RANGE, OUTPUT_SHARPENING_RANGE, PERCENT_RANGE, ROLLOFF_RANGE,
    SHARPEN_AMOUNT_RANGE, SHARPEN_RADIUS_RANGE_PX, TINT_RANGE, clamp_to, clamp_to_disc,
    normalise_crop, normalise_curve, normalise_warp,
};

fn clamp_pos(
    s: &mut Sanitiser,
    node: NodeId,
    prefix: &str,
    pos: &mut NodePos,
) -> Result<(), SettingsError> {
    let mut changed = false;
    for (i, v) in pos.iter_mut().enumerate() {
        let (x, c) = clamp_to(&format!("{prefix}.pos[{i}]"), *v, POS_RANGE)?;
        *v = x;
        changed |= c;
    }
    // A card moved off the canvas is clamped to its edge; that is not a setting in range.
    s.note(node, SettingsField::Pos, changed);
    Ok(())
}

impl InputNode {
    fn sanitise(&mut self, s: &mut Sanitiser, prefix: &str) -> Result<(), SettingsError> {
        let node = NodeId::Input;
        clamp_pos(s, node, prefix, &mut self.pos)?;
        if let AutoOr::Manual(m) = &mut self.exposure {
            let (v, c) = clamp_to(&format!("{prefix}.exposure"), m.ev, EXPOSURE_RANGE_EV)?;
            m.ev = v;
            s.note(node, SettingsField::Exposure, c);
        }
        if let AutoOr::Manual(m) = &mut self.white_balance {
            let (k, ck) = clamp_to(
                &format!("{prefix}.white_balance.kelvin"),
                m.kelvin,
                KELVIN_RANGE_K,
            )?;
            let (t, ct) = clamp_to(&format!("{prefix}.white_balance.tint"), m.tint, TINT_RANGE)?;
            (m.kelvin, m.tint) = (k, t);
            s.note(node, SettingsField::WhiteBalance, ck || ct);
        }
        if let AutoOr::Manual(m) = &mut self.sharpen {
            let (a, ca) = clamp_to(
                &format!("{prefix}.sharpen.amount"),
                m.amount,
                SHARPEN_AMOUNT_RANGE,
            )?;
            let (r, cr) = clamp_to(
                &format!("{prefix}.sharpen.radius_px"),
                m.radius_px,
                SHARPEN_RADIUS_RANGE_PX,
            )?;
            (m.amount, m.radius_px) = (a, r);
            s.note(node, SettingsField::Sharpen, ca || cr);
        }
        if let AutoOr::Manual(m) = &mut self.noise_reduction {
            let mut changed = false;
            for (name, v) in [
                ("luminance", &mut m.luminance),
                ("color", &mut m.color),
                ("detail", &mut m.detail),
            ] {
                let (x, c) = clamp_to(
                    &format!("{prefix}.noise_reduction.{name}"),
                    *v,
                    NOISE_REDUCTION_RANGE,
                )?;
                *v = x;
                changed |= c;
            }
            s.note(node, SettingsField::NoiseReduction, changed);
        }
        let mut changed = false;
        for (name, v) in [
            ("highlights", &mut self.rolloff.highlights),
            ("low_light", &mut self.rolloff.low_light),
        ] {
            let (x, c) = clamp_to(&format!("{prefix}.rolloff.{name}"), *v, ROLLOFF_RANGE)?;
            *v = x;
            changed |= c;
        }
        s.note(node, SettingsField::Rolloff, changed);
        let mut changed = false;
        for (name, v) in [
            ("flares", &mut self.lens.flares),
            ("edges", &mut self.lens.edges),
            ("anamorphic", &mut self.lens.anamorphic),
        ] {
            let (x, c) = clamp_to(&format!("{prefix}.lens.{name}"), *v, LENS_AMOUNT_RANGE)?;
            *v = x;
            changed |= c;
        }
        s.note(node, SettingsField::Lens, changed);
        if let Some(crop) = &mut self.crop {
            s.note(node, SettingsField::Crop, normalise_crop(crop, prefix)?);
        }
        if let Some(p) = &mut self.white_pick {
            let mut changed = false;
            for v in p.iter_mut() {
                let (x, c) = clamp_to(&format!("{prefix}.white_pick"), *v, (0.0, 1.0))?;
                *v = x;
                changed |= c;
            }
            s.note(node, SettingsField::WhitePick, changed);
        }
        Ok(())
    }
}

impl OutputNode {
    fn sanitise(&mut self, s: &mut Sanitiser, prefix: &str) -> Result<(), SettingsError> {
        let node = NodeId::Output;
        clamp_pos(s, node, prefix, &mut self.pos)?;
        let (v, c) = clamp_to(
            &format!("{prefix}.look_intensity"),
            self.look_intensity,
            LOOK_INTENSITY_RANGE,
        )?;
        self.look_intensity = v;
        s.note(node, SettingsField::LookIntensity, c);
        let (v, c) = clamp_to(
            &format!("{prefix}.output_sharpening"),
            self.output_sharpening,
            OUTPUT_SHARPENING_RANGE,
        )?;
        self.output_sharpening = v;
        s.note(node, SettingsField::OutputSharpening, c);
        Ok(())
    }
}

impl NodeTrim {
    fn sanitise(
        &mut self,
        s: &mut Sanitiser,
        node: NodeId,
        prefix: &str,
    ) -> Result<(), SettingsError> {
        let mut changed = false;
        for (name, v, range) in [
            ("exposure_ev", &mut self.exposure_ev, TRIM_EXPOSURE_RANGE_EV),
            ("temperature", &mut self.temperature, TRIM_RANGE),
            ("tint", &mut self.tint, TRIM_RANGE),
        ] {
            let (x, c) = clamp_to(&format!("{prefix}.trim.{name}"), *v, range)?;
            *v = x;
            changed |= c;
        }
        s.note(node, SettingsField::Trim, changed);
        Ok(())
    }
}

impl NodeGrade {
    fn sanitise(
        &mut self,
        s: &mut Sanitiser,
        node: NodeId,
        prefix: &str,
    ) -> Result<(), SettingsError> {
        let prefix = format!("{prefix}.grade");
        for (name, field, setting) in [
            ("contrast", SettingsField::Contrast, &mut self.contrast),
            (
                "saturation",
                SettingsField::Saturation,
                &mut self.saturation,
            ),
            (
                "highlights",
                SettingsField::Highlights,
                &mut self.highlights,
            ),
            ("shadows", SettingsField::Shadows, &mut self.shadows),
            ("black", SettingsField::Black, &mut self.black),
        ] {
            if let AutoOr::Manual(m) = setting {
                let (v, c) = clamp_to(&format!("{prefix}.{name}"), m.value, PERCENT_RANGE)?;
                m.value = v;
                s.note(node, field, c);
            }
        }
        for (name, field, value) in [
            (
                "brightness",
                SettingsField::Brightness,
                &mut self.brightness,
            ),
            ("white", SettingsField::White, &mut self.white),
        ] {
            let (v, c) = clamp_to(&format!("{prefix}.{name}"), *value, PERCENT_RANGE)?;
            *value = v;
            s.note(node, field, c);
        }
        let mut changed = false;
        let cb = &mut self.color_balance;
        let mut points: Vec<(&'static str, &mut ColorBalancePoint)> =
            vec![("midtones", &mut cb.midtones)];
        if let AutoOr::Manual(BalanceValue { point }) = &mut cb.shadows {
            points.push(("shadows", point));
        }
        if let AutoOr::Manual(BalanceValue { point }) = &mut cb.highlights {
            points.push(("highlights", point));
        }
        for (name, point) in points {
            let (p, c) = clamp_to_disc(&format!("{prefix}.color_balance.{name}"), *point)?;
            *point = p;
            changed |= c;
        }
        s.note(node, SettingsField::ColorBalance, changed);
        s.note(
            node,
            SettingsField::ColorWarp,
            normalise_warp(&mut self.color_warp, &prefix)?,
        );
        let mut changed = false;
        for (channel, points) in [
            ("luma", &mut self.curve.luma),
            ("red", &mut self.curve.red),
            ("green", &mut self.curve.green),
            ("blue", &mut self.curve.blue),
        ] {
            changed |= normalise_curve(channel, points, &prefix)?;
        }
        s.note(node, SettingsField::Curve, changed);
        Ok(())
    }
}

impl CorrectorNode {
    fn sanitise(
        &mut self,
        s: &mut Sanitiser,
        id: u32,
        is_main: bool,
        prefix: &str,
    ) -> Result<(), SettingsError> {
        let node = NodeId::Corrector(id);
        // The name is trimmed and cut, and an empty one reads as the default.
        let trimmed: String = self.name.trim().chars().take(MAX_NAME_CHARS).collect();
        let trimmed = trimmed.trim().to_owned();
        self.name = if trimmed.is_empty() {
            if is_main { MAIN_NAME } else { DEFAULT_NAME }.to_owned()
        } else {
            trimmed
        };
        clamp_pos(s, node, prefix, &mut self.pos)?;
        cut_chars(&mut self.note, MAX_NOTE_CHARS);
        self.trim.sanitise(s, node, prefix)?;
        if !is_main {
            // Auto belongs to Main (`docs/23` section 3.2): here it is a manual 0, silently.
            self.grade.make_manual();
        }
        self.grade.sanitise(s, node, prefix)?;
        let changed = self.masks.sanitise(&format!("{prefix}.masks"))?;
        s.note(node, SettingsField::Masks, changed);
        Ok(())
    }
}

impl FilmNode {
    fn sanitise(&mut self, s: &mut Sanitiser, id: u32, prefix: &str) -> Result<(), SettingsError> {
        let node = NodeId::Corrector(id);
        let trimmed: String = self.name.trim().chars().take(MAX_NAME_CHARS).collect();
        let trimmed = trimmed.trim().to_owned();
        self.name = if trimmed.is_empty() {
            DEFAULT_FILM_NAME.to_owned()
        } else {
            trimmed
        };
        clamp_pos(s, node, prefix, &mut self.pos)?;
        cut_chars(&mut self.note, MAX_NOTE_CHARS);
        // The stock and the paper must be in the data (`docs/24` section 4.5). A slide takes no paper: it reads
        // as `null`, silently, like an Auto in a corrector other than Main.
        if let Some(c) = crate::film::catalogue() {
            c.check_stock(&self.film.stock)
                .map_err(SettingsError::Film)?;
            if c.is_slide(&self.film.stock) {
                self.print.paper = None;
            } else if let Some(p) = &self.print.paper {
                c.check_paper(p).map_err(SettingsError::Film)?;
            }
        }
        let (v, c) = clamp_to(
            &format!("{prefix}.film.exposure_ev"),
            self.film.exposure_ev,
            FILM_EXPOSURE_RANGE_EV,
        )?;
        self.film.exposure_ev = v;
        s.note(node, SettingsField::Film, c);
        let mut changed = false;
        for (name, v, range) in [
            (
                "exposure_ev",
                &mut self.print.exposure_ev,
                PRINT_EXPOSURE_RANGE_EV,
            ),
            ("lights.c", &mut self.print.lights.c, LIGHTS_RANGE),
            ("lights.m", &mut self.print.lights.m, LIGHTS_RANGE),
            ("lights.y", &mut self.print.lights.y, LIGHTS_RANGE),
        ] {
            let (x, c) = clamp_to(&format!("{prefix}.print.{name}"), *v, range)?;
            *v = x;
            changed |= c;
        }
        s.note(node, SettingsField::Print, changed);
        let mut changed = false;
        for (name, v, range) in [
            ("amount", &mut self.halation.amount, HALATION_AMOUNT_RANGE),
            ("size", &mut self.halation.size, SIZE_RANGE),
        ] {
            let (x, c) = clamp_to(&format!("{prefix}.halation.{name}"), *v, range)?;
            *v = x;
            changed |= c;
        }
        s.note(node, SettingsField::Halation, changed);
        let mut changed = false;
        for (name, v, range) in [
            ("amount", &mut self.grain.amount, GRAIN_AMOUNT_RANGE),
            ("size", &mut self.grain.size, SIZE_RANGE),
        ] {
            let (x, c) = clamp_to(&format!("{prefix}.grain.{name}"), *v, range)?;
            *v = x;
            changed |= c;
        }
        s.note(node, SettingsField::Grain, changed);
        let (v, c) = clamp_to(&format!("{prefix}.strength"), self.strength, STRENGTH_RANGE)?;
        self.strength = v;
        s.note(node, SettingsField::Strength, c);
        let changed = self.masks.sanitise(&format!("{prefix}.masks"))?;
        s.note(node, SettingsField::Masks, changed);
        Ok(())
    }
}

impl FaceRefinementNode {
    fn sanitise(&mut self, s: &mut Sanitiser, id: u32, prefix: &str) -> Result<(), SettingsError> {
        let node = NodeId::Corrector(id);
        let trimmed: String = self.name.trim().chars().take(MAX_NAME_CHARS).collect();
        let trimmed = trimmed.trim().to_owned();
        self.name = if trimmed.is_empty() {
            DEFAULT_FACE_REFINEMENT_NAME.to_owned()
        } else {
            trimmed
        };
        clamp_pos(s, node, prefix, &mut self.pos)?;
        cut_chars(&mut self.note, MAX_NOTE_CHARS);
        if self.faces.len() > MAX_FACES {
            return Err(GraphError::TooManyFaces.into());
        }
        let changed = self.all.clamp(&format!("{prefix}.all"))?;
        s.note(node, SettingsField::AllFaces, changed);
        let mut changed = false;
        for (i, f) in self.faces.iter_mut().enumerate() {
            changed |= f.clamp(&format!("{prefix}.faces[{i}]"))?;
        }
        s.note(node, SettingsField::Faces, changed);
        let changed = self.protect.sanitise(&format!("{prefix}.protect"))?;
        s.note(node, SettingsField::Protect, changed);
        let changed = self.masks.sanitise(&format!("{prefix}.masks"))?;
        s.note(node, SettingsField::Masks, changed);
        Ok(())
    }
}

impl ColorUniformNode {
    fn sanitise(&mut self, s: &mut Sanitiser, id: u32, prefix: &str) -> Result<(), SettingsError> {
        let node = NodeId::Corrector(id);
        let trimmed: String = self.name.trim().chars().take(MAX_NAME_CHARS).collect();
        let trimmed = trimmed.trim().to_owned();
        self.name = if trimmed.is_empty() {
            DEFAULT_UNIFORM_NAME.to_owned()
        } else {
            trimmed
        };
        clamp_pos(s, node, prefix, &mut self.pos)?;
        cut_chars(&mut self.note, MAX_NOTE_CHARS);
        if let Some(t) = &mut self.target {
            // The hue is any finite number, read modulo 360: not clamped, not reported.
            if !t.hue_deg.is_finite() {
                return Err(SettingsError::NotFinite(format!("{prefix}.target.hue_deg")));
            }
            t.hue_deg = wrap_hue_deg(t.hue_deg);
            let (sat, cs) = clamp_to(
                &format!("{prefix}.target.saturation"),
                t.saturation,
                TARGET_SATURATION_RANGE,
            )?;
            let (l, cl) = clamp_to(
                &format!("{prefix}.target.lightness_ev"),
                t.lightness_ev,
                TARGET_LIGHTNESS_RANGE_EV,
            )?;
            (t.saturation, t.lightness_ev) = (sat, l);
            s.note(node, SettingsField::Target, cs || cl);
        }
        let mut changed = false;
        for (name, v) in [
            ("hue", &mut self.compress.hue),
            ("saturation", &mut self.compress.saturation),
            ("lightness", &mut self.compress.lightness),
        ] {
            let (x, c) = clamp_to(
                &format!("{prefix}.compress.{name}"),
                *v,
                UNIFORM_AMOUNT_RANGE,
            )?;
            *v = x;
            changed |= c;
        }
        s.note(node, SettingsField::Compress, changed);
        // Auto belongs to Main (`docs/23` section 3.2): in this node's grade it is a manual 0, silently.
        self.grade.make_manual();
        self.trim.sanitise(s, node, prefix)?;
        self.grade.sanitise(s, node, prefix)?;
        let changed = self.masks.sanitise(&format!("{prefix}.masks"))?;
        s.note(node, SettingsField::Masks, changed);
        Ok(())
    }
}

impl BlurNode {
    fn sanitise(&mut self, s: &mut Sanitiser, id: u32, prefix: &str) -> Result<(), SettingsError> {
        let node = NodeId::Corrector(id);
        let trimmed: String = self.name.trim().chars().take(MAX_NAME_CHARS).collect();
        let trimmed = trimmed.trim().to_owned();
        self.name = if trimmed.is_empty() {
            DEFAULT_BLUR_NAME.to_owned()
        } else {
            trimmed
        };
        clamp_pos(s, node, prefix, &mut self.pos)?;
        cut_chars(&mut self.note, MAX_NOTE_CHARS);
        let (r, c) = clamp_to(
            &format!("{prefix}.soft.radius"),
            self.soft.radius,
            BLUR_AMOUNT_RANGE,
        )?;
        self.soft.radius = r;
        s.note(node, SettingsField::Soft, c);
        // Lens: the amounts are clamped and reported; the blades 1 and 2 are held at 3 and reported; the rotation is any
        // finite number, read modulo 360, never reported.
        let (r, c1) = clamp_to(
            &format!("{prefix}.lens.radius"),
            self.lens.radius,
            BLUR_AMOUNT_RANGE,
        )?;
        let (h, c2) = clamp_to(
            &format!("{prefix}.lens.highlights"),
            self.lens.highlights,
            BLUR_AMOUNT_RANGE,
        )?;
        (self.lens.radius, self.lens.highlights) = (r, h);
        let blades = match self.lens.blades {
            0 => 0,
            b => b.clamp(BLUR_BLADES_MIN, BLUR_BLADES_MAX),
        };
        let c3 = blades != self.lens.blades;
        self.lens.blades = blades;
        if !self.lens.rotation_deg.is_finite() {
            return Err(SettingsError::NotFinite(format!(
                "{prefix}.lens.rotation_deg"
            )));
        }
        self.lens.rotation_deg = wrap_deg(self.lens.rotation_deg, 360.0);
        s.note(node, SettingsField::BlurLens, c1 || c2 || c3);
        // Motion: Length clamped and reported; the angle read modulo 180, never reported.
        let (l, c) = clamp_to(
            &format!("{prefix}.motion.length"),
            self.motion.length,
            BLUR_AMOUNT_RANGE,
        )?;
        self.motion.length = l;
        if !self.motion.angle_deg.is_finite() {
            return Err(SettingsError::NotFinite(format!(
                "{prefix}.motion.angle_deg"
            )));
        }
        self.motion.angle_deg = wrap_deg(self.motion.angle_deg, 180.0);
        s.note(node, SettingsField::Motion, c);
        // Zoom: Amount and each coordinate of the centre clamped and reported.
        let (a, mut c) = clamp_to(
            &format!("{prefix}.zoom.amount"),
            self.zoom.amount,
            BLUR_AMOUNT_RANGE,
        )?;
        self.zoom.amount = a;
        for (i, v) in self.zoom.center.iter_mut().enumerate() {
            let (x, cc) = clamp_to(&format!("{prefix}.zoom.center[{i}]"), *v, BLUR_CENTER_RANGE)?;
            *v = x;
            c |= cc;
        }
        s.note(node, SettingsField::Zoom, c);
        let changed = self.masks.sanitise(&format!("{prefix}.masks"))?;
        s.note(node, SettingsField::Masks, changed);
        Ok(())
    }
}

impl RelightNode {
    fn sanitise(&mut self, s: &mut Sanitiser, id: u32, prefix: &str) -> Result<(), SettingsError> {
        let node = NodeId::Corrector(id);
        let trimmed: String = self.name.trim().chars().take(MAX_NAME_CHARS).collect();
        let trimmed = trimmed.trim().to_owned();
        self.name = if trimmed.is_empty() {
            DEFAULT_RELIGHT_NAME.to_owned()
        } else {
            trimmed
        };
        clamp_pos(s, node, prefix, &mut self.pos)?;
        cut_chars(&mut self.note, MAX_NOTE_CHARS);
        // Auto belongs to Main (`docs/23` section 3.2): in this node's grade it is a manual 0, silently.
        self.grade.make_manual();
        self.trim.sanitise(s, node, prefix)?;
        self.grade.sanitise(s, node, prefix)?;
        // The light: every number is clamped and reported under `light`; an azimuth is any finite number, read modulo 360 and
        // never reported (`docs/36` section 6.2).
        let l = &mut self.light;
        let p = format!("{prefix}.light");
        let mut changed = false;
        let mut amount =
            |path: String, v: &mut f64, range: (f64, f64)| -> Result<(), SettingsError> {
                let (x, c) = clamp_to(&path, *v, range)?;
                *v = x;
                changed |= c;
                Ok(())
            };
        amount(
            format!("{p}.softness"),
            &mut l.softness,
            RELIGHT_AMOUNT_RANGE,
        )?;
        amount(
            format!("{p}.directional.elevation_deg"),
            &mut l.directional.elevation_deg,
            RELIGHT_ELEVATION_RANGE_DEG,
        )?;
        for (group, position) in [
            ("point", &mut l.point.position),
            ("spot", &mut l.spot.position),
        ] {
            for (i, v) in position.iter_mut().enumerate() {
                amount(format!("{p}.{group}.position[{i}]"), v, RELIGHT_POINT_RANGE)?;
            }
        }
        for (i, v) in l.spot.target.iter_mut().enumerate() {
            amount(format!("{p}.spot.target[{i}]"), v, RELIGHT_POINT_RANGE)?;
        }
        amount(
            format!("{p}.point.height"),
            &mut l.point.height,
            RELIGHT_AMOUNT_RANGE,
        )?;
        amount(
            format!("{p}.point.reach"),
            &mut l.point.reach,
            RELIGHT_AMOUNT_RANGE,
        )?;
        amount(
            format!("{p}.spot.height"),
            &mut l.spot.height,
            RELIGHT_AMOUNT_RANGE,
        )?;
        amount(
            format!("{p}.spot.reach"),
            &mut l.spot.reach,
            RELIGHT_AMOUNT_RANGE,
        )?;
        amount(
            format!("{p}.spot.beam_deg"),
            &mut l.spot.beam_deg,
            RELIGHT_BEAM_RANGE_DEG,
        )?;
        amount(
            format!("{p}.spot.beam_edge"),
            &mut l.spot.beam_edge,
            RELIGHT_AMOUNT_RANGE,
        )?;
        amount(
            format!("{p}.fill.elevation_deg"),
            &mut l.fill.elevation_deg,
            RELIGHT_ELEVATION_RANGE_DEG,
        )?;
        amount(
            format!("{p}.fill.spread"),
            &mut l.fill.spread,
            RELIGHT_AMOUNT_RANGE,
        )?;
        amount(
            format!("{p}.fill.occlusion"),
            &mut l.fill.occlusion,
            RELIGHT_AMOUNT_RANGE,
        )?;
        amount(
            format!("{p}.fill.radius"),
            &mut l.fill.radius,
            RELIGHT_AMOUNT_RANGE,
        )?;
        for (path, v) in [
            (
                format!("{p}.directional.azimuth_deg"),
                &mut l.directional.azimuth_deg,
            ),
            (format!("{p}.fill.azimuth_deg"), &mut l.fill.azimuth_deg),
        ] {
            if !v.is_finite() {
                return Err(SettingsError::NotFinite(path));
            }
            *v = wrap_deg(*v, 360.0);
        }
        s.note(node, SettingsField::Light, changed);
        let changed = self.masks.sanitise(&format!("{prefix}.masks"))?;
        s.note(node, SettingsField::Masks, changed);
        Ok(())
    }
}

impl RemovalNode {
    /// Clamps every number of every removal and reports it as a change of `removals`; checks the limits, the ids and the points
    /// (`docs/37` section 6.2). A removal with no id (0) takes the next free one, in list order.
    fn sanitise(&mut self, s: &mut Sanitiser, id: u32, prefix: &str) -> Result<(), SettingsError> {
        let node = NodeId::Corrector(id);
        let trimmed: String = self.name.trim().chars().take(MAX_NAME_CHARS).collect();
        let trimmed = trimmed.trim().to_owned();
        self.name = if trimmed.is_empty() {
            DEFAULT_REMOVAL_NAME.to_owned()
        } else {
            trimmed
        };
        clamp_pos(s, node, prefix, &mut self.pos)?;
        cut_chars(&mut self.note, MAX_NOTE_CHARS);
        if self.removals.len() > MAX_REMOVALS {
            return Err(GraphError::TooManyRemovals.into());
        }
        let mut seen = BTreeSet::new();
        for r in &self.removals {
            if r.id != 0 && !seen.insert(r.id) {
                return Err(GraphError::DuplicateRemovalId(r.id).into());
            }
        }
        let mut next = seen.iter().next_back().map_or(1, |m| m.saturating_add(1));
        for r in &mut self.removals {
            if r.id == 0 {
                r.id = next;
                next = next.saturating_add(1);
            }
        }
        let mut changed = false;
        let num = |changed: &mut bool,
                   path: String,
                   v: &mut f64,
                   range: (f64, f64)|
         -> Result<(), SettingsError> {
            let (x, c) = clamp_to(&path, *v, range)?;
            *v = x;
            *changed |= c;
            Ok(())
        };
        for (i, r) in self.removals.iter_mut().enumerate() {
            let p = format!("{prefix}.removals[{i}]");
            num(
                &mut changed,
                format!("{p}.edge"),
                &mut r.edge,
                REMOVAL_EDGE_RANGE,
            )?;
            let v = r
                .variant
                .clamp(REMOVAL_VARIANT_RANGE.0, REMOVAL_VARIANT_RANGE.1);
            if v != r.variant {
                r.variant = v;
                changed = true;
            }
            if let RemovalSource::Offset(o) = &mut r.source {
                for (k, x) in o.iter_mut().enumerate() {
                    num(
                        &mut changed,
                        format!("{p}.source.offset[{k}]"),
                        x,
                        REMOVAL_OFFSET_RANGE,
                    )?;
                }
            }
            let sp = format!("{p}.select");
            match &mut r.select {
                RemovalSelect::Brush(b) => {
                    if b.point_count() > super::masks::MAX_BRUSH_POINTS {
                        return Err(GraphError::TooManyBrushPoints.into());
                    }
                    for (j, st) in b.strokes.iter_mut().enumerate() {
                        let stp = format!("{sp}.strokes[{j}]");
                        num(
                            &mut changed,
                            format!("{stp}.size"),
                            &mut st.size,
                            REMOVAL_STROKE_SIZE_RANGE,
                        )?;
                        num(
                            &mut changed,
                            format!("{stp}.hardness"),
                            &mut st.hardness,
                            REMOVAL_POINT_RANGE,
                        )?;
                        for (k, pt) in st.points.iter_mut().enumerate() {
                            for (m, x) in pt.iter_mut().enumerate() {
                                num(
                                    &mut changed,
                                    format!("{stp}.points[{k}][{m}]"),
                                    x,
                                    REMOVAL_POINT_RANGE,
                                )?;
                            }
                        }
                    }
                    num(
                        &mut changed,
                        format!("{sp}.grow"),
                        &mut b.grow,
                        REMOVAL_GROW_RANGE,
                    )?;
                    num(
                        &mut changed,
                        format!("{sp}.refine"),
                        &mut b.refine,
                        REMOVAL_POINT_RANGE,
                    )?;
                }
                RemovalSelect::Object(o) => {
                    if o.points.len() > super::masks::MAX_OBJECT_POINTS {
                        return Err(GraphError::TooManyObjectPoints.into());
                    }
                    for (k, pt) in o.points.iter_mut().enumerate() {
                        num(
                            &mut changed,
                            format!("{sp}.points[{k}][0]"),
                            &mut pt.0,
                            REMOVAL_POINT_RANGE,
                        )?;
                        num(
                            &mut changed,
                            format!("{sp}.points[{k}][1]"),
                            &mut pt.1,
                            REMOVAL_POINT_RANGE,
                        )?;
                    }
                    if let Some(b) = &mut o.box_ {
                        for (k, x) in b.iter_mut().enumerate() {
                            num(
                                &mut changed,
                                format!("{sp}.box[{k}]"),
                                x,
                                REMOVAL_POINT_RANGE,
                            )?;
                        }
                        // A box is read corner to corner, whichever corner came first.
                        let ordered = [
                            b[0].min(b[2]),
                            b[1].min(b[3]),
                            b[0].max(b[2]),
                            b[1].max(b[3]),
                        ];
                        changed |= ordered != *b;
                        *b = ordered;
                    }
                    num(
                        &mut changed,
                        format!("{sp}.grow"),
                        &mut o.grow,
                        REMOVAL_GROW_RANGE,
                    )?;
                    num(
                        &mut changed,
                        format!("{sp}.refine"),
                        &mut o.refine,
                        REMOVAL_POINT_RANGE,
                    )?;
                }
                RemovalSelect::Spot(sp_) => {
                    for (k, x) in sp_.center.iter_mut().enumerate() {
                        num(
                            &mut changed,
                            format!("{sp}.center[{k}]"),
                            x,
                            REMOVAL_POINT_RANGE,
                        )?;
                    }
                    num(
                        &mut changed,
                        format!("{sp}.radius"),
                        &mut sp_.radius,
                        REMOVAL_RADIUS_RANGE,
                    )?;
                    num(
                        &mut changed,
                        format!("{sp}.grow"),
                        &mut sp_.grow,
                        REMOVAL_GROW_RANGE,
                    )?;
                }
            }
        }
        s.note(node, SettingsField::Removals, changed);
        Ok(())
    }
}

impl MixerNode {
    fn sanitise(&mut self, s: &mut Sanitiser, id: u32, prefix: &str) -> Result<(), SettingsError> {
        let node = NodeId::Corrector(id);
        let trimmed: String = self.name().trim().chars().take(MAX_NAME_CHARS).collect();
        let trimmed = trimmed.trim().to_owned();
        *self.name_mut() = if trimmed.is_empty() {
            self.default_name().to_owned()
        } else {
            trimmed
        };
        clamp_pos(s, node, prefix, self.pos_mut())?;
        cut_chars(self.note_mut(), MAX_NOTE_CHARS);
        if let MixerNode::Layer(layer) = self {
            let (v, c) = clamp_to(&format!("{prefix}.opacity"), layer.opacity, OPACITY_RANGE)?;
            layer.opacity = v;
            s.note(node, SettingsField::Opacity, c);
        }
        Ok(())
    }
}

impl AgentGradeNode {
    fn sanitise(&mut self, s: &mut Sanitiser, id: u32, prefix: &str) -> Result<(), SettingsError> {
        let node = NodeId::Corrector(id);
        let trimmed: String = self.name.trim().chars().take(MAX_NAME_CHARS).collect();
        let trimmed = trimmed.trim().to_owned();
        self.name = if trimmed.is_empty() {
            DEFAULT_AGENT_GRADE_NAME.to_owned()
        } else {
            trimmed
        };
        clamp_pos(s, node, prefix, &mut self.pos)?;
        cut_chars(&mut self.note, MAX_NOTE_CHARS);
        cut_chars(&mut self.summary, MAX_SUMMARY_CHARS);
        let (v, c) = clamp_to(
            &format!("{prefix}.strength"),
            self.strength,
            AGENT_STRENGTH_RANGE,
        )?;
        self.strength = v;
        s.note(node, SettingsField::Strength, c);
        // The inner graph keeps its own rules; what it clamps is reported as a change of the graph.
        let mut inner = Sanitiser::default();
        self.graph
            .sanitise_at(&mut inner, &format!("{prefix}.graph"))?;
        s.note(node, SettingsField::Graph, !inner.clamped.is_empty());
        Ok(())
    }
}

impl NodeGraph {
    /// Clamps and normalises every node in place, checks the limits and the rules of the links and
    /// puts the links in written order. `clamped` collects what was changed.
    ///
    /// # Errors
    ///
    /// [`SettingsError::NotFinite`] for a number that is not a number, the errors of the curves,
    /// the crop and the masks, and [`SettingsError::Graph`] for a broken rule.
    pub(crate) fn sanitise(&mut self, s: &mut Sanitiser) -> Result<(), SettingsError> {
        self.sanitise_at(s, "nodes")
    }

    /// [`NodeGraph::sanitise`] for the graph at `root` in the document (`nodes`, or `nodes.items[4].graph` for the inner graph
    /// of node 4), so that an error names the field it is in.
    fn sanitise_at(&mut self, s: &mut Sanitiser, root: &str) -> Result<(), SettingsError> {
        if self.inner {
            if !self.agent_grades.is_empty() {
                return Err(GraphError::ContainerInContainer.into());
            }
            if self.node_count() > MAX_INNER_NODES {
                return Err(GraphError::TooManyInnerNodes.into());
            }
        } else if self.node_count() > MAX_CORRECTORS {
            return Err(GraphError::TooManyNodes.into());
        }
        // An id is a corrector's, a Film node's, a Face Refinement node's or a node of `docs/25`, never two of them.
        let owners = |id: &u32| {
            usize::from(self.extra.contains_key(id))
                + usize::from(self.films.contains_key(id))
                + usize::from(self.faces.contains_key(id))
                + usize::from(self.uniforms.contains_key(id))
                + usize::from(self.blurs.contains_key(id))
                + usize::from(self.relights.contains_key(id))
                + usize::from(self.removals.contains_key(id))
                + usize::from(self.mixers.contains_key(id))
                + usize::from(self.agent_grades.contains_key(id))
        };
        if let Some(id) = self
            .films
            .keys()
            .chain(self.faces.keys())
            .chain(self.uniforms.keys())
            .chain(self.blurs.keys())
            .chain(self.relights.keys())
            .chain(self.removals.keys())
            .chain(self.mixers.keys())
            .chain(self.agent_grades.keys())
            .find(|id| (!self.inner && **id == MAIN_ID) || owners(id) > 1)
        {
            return Err(GraphError::DuplicateId(id.to_string()).into());
        }
        if !self.inner {
            self.input.sanitise(s, &format!("{root}.items[{}]", 0))?;
        }
        for (id, _) in self.numbered() {
            let index = self.item_index(NodeId::Corrector(id));
            let prefix = format!("{root}.items[{index}]");
            let is_main = self.is_main(id);
            if let Some(c) = self.corrector_mut(id) {
                c.sanitise(s, id, is_main, &prefix)?;
            } else if let Some(f) = self.film_mut(id) {
                f.sanitise(s, id, &prefix)?;
            } else if let Some(f) = self.face_refinement_mut(id) {
                f.sanitise(s, id, &prefix)?;
            } else if let Some(f) = self.color_uniform_mut(id) {
                f.sanitise(s, id, &prefix)?;
            } else if let Some(f) = self.blur_mut(id) {
                f.sanitise(s, id, &prefix)?;
            } else if let Some(f) = self.relight_mut(id) {
                f.sanitise(s, id, &prefix)?;
            } else if let Some(f) = self.removal_mut(id) {
                f.sanitise(s, id, &prefix)?;
            } else if let Some(f) = self.agent_grade_mut(id) {
                f.sanitise(s, id, &prefix)?;
            } else if let Some(m) = self.mixer_mut(id) {
                m.sanitise(s, id, &prefix)?;
            }
        }
        if !self.inner {
            let index = self.item_index(NodeId::Output);
            self.output.sanitise(s, &format!("{root}.items[{index}]"))?;
        }
        self.sort_links();
        self.check()?;
        Ok(())
    }
}
