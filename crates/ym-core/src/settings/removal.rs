//! The Object Removal node's settings (`docs/37-object-removal.md` section 6.1): a list of removals, each with a selection (a
//! brush, an object or a spot), a method, a source, a variant, an edge and an eye.
//!
//! A Removal node is a numbered node of the graph with `picture` and `key` ports, and **no trims, no grade, no curve and no
//! masks**: its removals are its selections (`docs/37` section 5). It holds the common fields (`name`, `bypass`, `pos`, `note`)
//! and `removals`, and no others. Every removal is written whole (the defaults are written), so a file written by hand reads
//! like the panel; a field left out reads its default, and the Object selection's Grow default is 0.2 for this node only
//! (`docs/37` section 6.1). Until OR-07 the render treats the node as the identity.
//!
//! Every position is a point of the photo frame and every size a fraction of its long edge (`docs/23` section 3.6), so the file
//! says the same on a preview and on a full export.

use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use serde_json::{Map, Value};

use super::NodePos;
use super::graph::DEFAULT_REMOVAL_NAME;

/// The most removals a node may hold (`docs/37` section 6.2).
pub const MAX_REMOVALS: usize = 200;
/// Range of a removal's Edge, as the panel shows it (`docs/37` section 2.4).
pub const REMOVAL_EDGE_RANGE: (f64, f64) = (0.0, 100.0);
/// Range of a removal's `variant` (`docs/37` section 6.1): which of the best 8 candidates, or part of a Fill's seed.
pub const REMOVAL_VARIANT_RANGE: (i32, i32) = (0, 99);
/// Range of each part of a manual source's offset, in fractions of the long edge (`docs/37` section 6.1).
pub const REMOVAL_OFFSET_RANGE: (f64, f64) = (-0.30, 0.30);
/// Range of a stroke's size, a fraction of the long edge.
pub const REMOVAL_STROKE_SIZE_RANGE: (f64, f64) = (0.001, 0.25);
/// Range of a spot's radius, a fraction of the long edge.
pub const REMOVAL_RADIUS_RANGE: (f64, f64) = (0.0005, 0.1);
/// Range of a point's coordinate, a point of the photo frame.
pub const REMOVAL_POINT_RANGE: (f64, f64) = (0.0, 1.0);
/// Range of a selection's Grow, a fraction of the long edge (as the mask Grow: 1 is 100).
pub const REMOVAL_GROW_RANGE: (f64, f64) = (-1.0, 1.0);
/// The size a new removal's brush stroke starts at: 0.008 of the long edge, a Heal under the Auto rule (`docs/37` section 2.2).
pub const REMOVAL_STROKE_SIZE_DEFAULT: f64 = 0.008;
/// The Grow an Object removal starts at (`docs/37` section 2.2): 0.2, which reads as 20 in the panel. The mask row's own is 0.
pub const REMOVAL_OBJECT_GROW_DEFAULT: f64 = 0.2;
/// The radius a new spot starts at: 0.004 of the long edge (`docs/37` section 2.2).
pub const REMOVAL_SPOT_RADIUS_DEFAULT: f64 = 0.004;
/// The Edge a new removal starts at.
pub const REMOVAL_EDGE_DEFAULT: f64 = 30.0;

/// The words a selection's `kind` may be.
pub const REMOVAL_SELECT_KINDS: [&str; 3] = ["brush", "object", "spot"];

/// The sentence of a removal that can't be made, which stops an export (`docs/37` section 6.2, the `removal` error kind): "Removal 3 can't
/// be made. Nothing to copy from here. Mark a smaller area, or delete the removal, and export again." `reason` is the removal's own
/// sentence without its closing full stop and without what to do, as its row shows it.
#[must_use]
pub fn removal_cant_be_made_sentence(id: u32, reason: &str) -> String {
    format!("Removal {id} can't be made. {reason}, or delete the removal, and export again.")
}

/// The sentence of a Fill on a copy of Yellowmoon that has no fill model (`docs/37` section 3.6, as for the Object and Surface
/// models): what went wrong and what to do.
pub const NO_FILL_MODEL_SENTENCE: &str =
    "This copy of Yellowmoon has no Fill model. Reinstall the app.";

/// The sentence for a selection of another kind, or none (`docs/37` section 6.1).
pub const SELECT_KIND_SENTENCE: &str = "A removal is selected with a brush, an object or a spot.";

/// The method a removal uses (`docs/37` section 2.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RemovalMethod {
    /// The node chooses, piece by piece, by the Auto rule.
    #[default]
    Auto,
    /// Copy a nearby patch and match its tone.
    Heal,
    /// Build new content from the rest of the photo.
    Fill,
}

impl RemovalMethod {
    /// Every method, in the order of the Method control.
    pub const ALL: [RemovalMethod; 3] = [Self::Auto, Self::Heal, Self::Fill];

    /// The JSON word of the method.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Heal => "heal",
            Self::Fill => "fill",
        }
    }

    /// Reads the JSON word of a method.
    ///
    /// # Errors
    ///
    /// The sentence of an unknown method ("A removal has no method called “clone”.").
    pub fn parse(word: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|m| m.name() == word)
            .ok_or_else(|| format!("A removal has no method called “{word}”."))
    }
}

impl<'de> Deserialize<'de> for RemovalMethod {
    /// A word; any other string is refused with the sentence of [`RemovalMethod::parse`], and anything but a string with a plain
    /// one.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match Value::deserialize(deserializer)? {
            Value::String(s) => Self::parse(&s).map_err(de::Error::custom),
            other => Err(de::Error::custom(format!(
                "a removal's method must be a word, not {other}"
            ))),
        }
    }
}

/// Where a Heal copies from (`docs/37` section 2.3): found by the node, or set by hand as an offset of the hole.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RemovalSource {
    /// The node finds the source. JSON: `{ "mode": "auto" }`.
    #[default]
    Auto,
    /// The hole moved by `[dx, dy]`, fractions of the long edge in the photo frame, each -0.30 to 0.30. JSON:
    /// `{ "mode": "offset", "offset": [dx, dy] }`.
    Offset([f64; 2]),
}

impl Serialize for RemovalSource {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Auto => {
                let mut m = serializer.serialize_map(Some(1))?;
                m.serialize_entry("mode", "auto")?;
                m.end()
            }
            Self::Offset(o) => {
                let mut m = serializer.serialize_map(Some(2))?;
                m.serialize_entry("mode", "offset")?;
                m.serialize_entry("offset", o)?;
                m.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for RemovalSource {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let Value::Object(mut map) = Value::deserialize(deserializer)? else {
            return Err(de::Error::custom("a removal's `source` must be an object"));
        };
        let mode = match map.remove("mode") {
            None => "auto".to_owned(),
            Some(Value::String(s)) => s,
            Some(other) => {
                return Err(de::Error::custom(format!(
                    "a source's mode must be a word, not {other}"
                )));
            }
        };
        let offset = map.remove("offset");
        if let Some(k) = map.keys().next() {
            return Err(de::Error::custom(format!(
                "A removal's source has no field called “{k}”."
            )));
        }
        match (mode.as_str(), offset) {
            ("auto", None) => Ok(Self::Auto),
            ("auto", Some(_)) => Err(de::Error::custom(
                "A removal's source has no field called “offset” unless its mode is “offset”.",
            )),
            ("offset", Some(v)) => {
                let o: [f64; 2] = serde_json::from_value(v).map_err(de::Error::custom)?;
                Ok(Self::Offset(o))
            }
            ("offset", None) => Err(de::Error::custom(
                "A source at an offset needs its “offset”, `[dx, dy]`.",
            )),
            (other, _) => Err(de::Error::custom(format!(
                "A removal's source has no mode called “{other}”."
            ))),
        }
    }
}

/// One stroke of a Brush selection. The size starts at 0.008 of the long edge, not the mask Brush's 0.03 (`docs/37` section 2.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct RemovalStroke {
    /// The brush's size, 0.001 to 0.25 of the long edge.
    pub size: f64,
    /// The brush's hardness, 0 to 1.
    pub hardness: f64,
    /// An eraser stroke.
    pub erase: bool,
    /// The stroke's points in the photo frame.
    pub points: Vec<[f64; 2]>,
}

impl Default for RemovalStroke {
    fn default() -> Self {
        Self {
            size: REMOVAL_STROKE_SIZE_DEFAULT,
            hardness: 0.5,
            erase: false,
            points: Vec::new(),
        }
    }
}

/// A Brush selection: strokes, drawn at the analysis resolution (`docs/37` section 2.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct BrushSelect {
    /// The strokes in the order they were drawn, at most 100,000 points in all.
    pub strokes: Vec<RemovalStroke>,
    /// Grow, -1 to 1 (the mask Grow's units: 1 is 100 in the panel).
    pub grow: f64,
    /// Refine edges, 0 to 1.
    pub refine: f64,
}

impl Default for BrushSelect {
    fn default() -> Self {
        Self {
            strokes: Vec::new(),
            grow: 0.0,
            refine: 0.0,
        }
    }
}

impl BrushSelect {
    /// The number of points in all the strokes.
    #[must_use]
    pub fn point_count(&self) -> usize {
        self.strokes.iter().map(|s| s.points.len()).sum()
    }
}

/// An Object selection: SAM 2.1 from clicks or a box. With no point and no box it selects nothing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ObjectSelect {
    /// Clicks `[x, y, positive]` in the photo frame, at most 256.
    pub points: Vec<(f64, f64, bool)>,
    /// A box `[x0, y0, x1, y1]` in the photo frame, or `None`.
    #[serde(rename = "box")]
    pub box_: Option<[f64; 4]>,
    /// Grow, -1 to 1. **0.2 for this node** (the mask row's is 0).
    pub grow: f64,
    /// Refine edges, 0 to 1.
    pub refine: f64,
}

impl Default for ObjectSelect {
    fn default() -> Self {
        Self {
            points: Vec::new(),
            box_: None,
            grow: REMOVAL_OBJECT_GROW_DEFAULT,
            refine: 0.5,
        }
    }
}

/// A Spot selection: a circle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct SpotSelect {
    /// The centre in the photo frame.
    pub center: [f64; 2],
    /// The radius, 0.0005 to 0.1 of the long edge.
    pub radius: f64,
    /// Grow, -1 to 1.
    pub grow: f64,
}

impl Default for SpotSelect {
    fn default() -> Self {
        Self {
            center: [0.5, 0.5],
            radius: REMOVAL_SPOT_RADIUS_DEFAULT,
            grow: 0.0,
        }
    }
}

/// What a removal selects (`docs/37` section 2.2). JSON: one flat object with `kind` and the kind's own fields.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RemovalSelect {
    /// Paint over it.
    Brush(BrushSelect),
    /// Click it.
    Object(ObjectSelect),
    /// Place a circle.
    Spot(SpotSelect),
}

impl RemovalSelect {
    /// The JSON word of the selection's kind.
    #[must_use]
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Brush(_) => "brush",
            Self::Object(_) => "object",
            Self::Spot(_) => "spot",
        }
    }

    /// The fields a selection of this kind has, besides `kind`.
    #[must_use]
    pub fn own_fields(kind: &str) -> &'static [&'static str] {
        match kind {
            "brush" => &["strokes", "grow", "refine"],
            "object" => &["points", "box", "grow", "refine"],
            _ => &["center", "radius", "grow"],
        }
    }

    /// A selection of this kind with every field at its default, or `None` for a word that is not a kind.
    #[must_use]
    pub fn default_of(kind: &str) -> Option<Self> {
        match kind {
            "brush" => Some(Self::Brush(BrushSelect::default())),
            "object" => Some(Self::Object(ObjectSelect::default())),
            "spot" => Some(Self::Spot(SpotSelect::default())),
            _ => None,
        }
    }

    /// Whether the selection has nothing in it: an Object with no point and no box, a Brush with no point. A spot always selects.
    #[must_use]
    pub fn selects_nothing(&self) -> bool {
        selects_nothing(self)
    }

    /// An Object selection with no point and no box: it selects nothing. Every other kind is returned as it is.
    #[must_use]
    pub fn emptied(&self) -> Self {
        match self {
            Self::Object(o) => {
                let mut o = o.clone();
                o.points.clear();
                o.box_ = None;
                Self::Object(o)
            }
            other => other.clone(),
        }
    }

    fn from_map(mut map: Map<String, Value>) -> Result<Self, String> {
        let kind = match map.remove("kind") {
            Some(Value::String(k)) if REMOVAL_SELECT_KINDS.contains(&k.as_str()) => k,
            _ => return Err(SELECT_KIND_SENTENCE.to_owned()),
        };
        let own = Self::own_fields(&kind);
        if let Some(k) = map.keys().find(|k| !own.contains(&k.as_str())) {
            let article = if kind == "object" { "An" } else { "A" };
            return Err(format!(
                "{article} {kind} selection has no field called “{k}”."
            ));
        }
        // Serde reads a list as a struct's fields in order; a stroke and the selection must be objects.
        if let Some(Value::Array(strokes)) = map.get("strokes")
            && strokes.iter().any(|s| !s.is_object())
        {
            return Err("a stroke must be an object".to_owned());
        }
        let v = Value::Object(map);
        let parse = |e: serde_json::Error| e.to_string();
        Ok(match kind.as_str() {
            "brush" => Self::Brush(serde_json::from_value(v).map_err(parse)?),
            "object" => Self::Object(serde_json::from_value(v).map_err(parse)?),
            _ => Self::Spot(serde_json::from_value(v).map_err(parse)?),
        })
    }
}

impl<'de> Deserialize<'de> for RemovalSelect {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match Value::deserialize(deserializer)? {
            Value::Object(map) => Self::from_map(map).map_err(de::Error::custom),
            _ => Err(de::Error::custom(SELECT_KIND_SENTENCE)),
        }
    }
}

/// One removal (`docs/37` section 6.1).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Removal {
    /// Numbers the row, unique in the node; the seed uses it. 0 (or a left-out `id`) reads as the next free id.
    pub id: u32,
    /// What it selects.
    pub select: RemovalSelect,
    /// How it is filled.
    pub method: RemovalMethod,
    /// Where a Heal copies from.
    pub source: RemovalSource,
    /// Heal: which of the best 8 candidates (Refresh adds one, wrapping at 8); Fill: part of the seed. 0 to 99.
    pub variant: i32,
    /// How softly the fix blends in at its edge, 0 to 100.
    pub edge: f64,
    /// Off (the eye) counts as absent.
    pub enabled: bool,
}

impl Removal {
    /// Whether the removal does something: its eye is on and it selects something (`docs/37` section 2.7).
    #[must_use]
    pub fn is_live(&self) -> bool {
        self.enabled && !self.select.selects_nothing()
    }

    /// A removal of this selection with the other fields at their defaults and the id still to be given.
    #[must_use]
    pub fn new(select: RemovalSelect) -> Self {
        Self {
            id: 0,
            select,
            method: RemovalMethod::Auto,
            source: RemovalSource::Auto,
            variant: 0,
            edge: REMOVAL_EDGE_DEFAULT,
            enabled: true,
        }
    }

    /// The removal as Copy settings keeps it: an Object removal arrives with no click and no box, so its row reads "Click the
    /// object on this photo." (`docs/37` section 6.3). Brush strokes, spots and a manual offset are kept as they are.
    #[must_use]
    pub fn emptied(&self) -> Self {
        Self {
            select: self.select.emptied(),
            ..self.clone()
        }
    }

    /// The fields a removal has.
    pub const FIELDS: [&'static str; 7] = [
        "id", "select", "method", "source", "variant", "edge", "enabled",
    ];

    fn from_map(mut map: Map<String, Value>) -> Result<Self, String> {
        if let Some(k) = map.keys().find(|k| !Self::FIELDS.contains(&k.as_str())) {
            return Err(format!("A removal has no field called “{k}”."));
        }
        let whole = |v: Value, what: &str| -> Result<i64, String> {
            match &v {
                Value::Number(n) => n
                    .as_i64()
                    .or_else(|| {
                        n.as_f64()
                            .filter(|f| f.is_finite() && f.fract() == 0.0 && f.abs() < 9.0e15)
                            .map(|f| f as i64)
                    })
                    .ok_or_else(|| format!("a removal's {what} must be a whole number")),
                other => Err(format!("a removal's {what} must be a number, not {other}")),
            }
        };
        let id = match map.remove("id") {
            None | Some(Value::Null) => 0,
            Some(v) => {
                let n = whole(v, "id")?;
                u32::try_from(n)
                    .map_err(|_| "a removal's id must be a whole number from 1 up".to_owned())?
            }
        };
        let select = match map.remove("select") {
            Some(v) => serde_json::from_value(v).map_err(|e| e.to_string())?,
            None => return Err(SELECT_KIND_SENTENCE.to_owned()),
        };
        let method = match map.remove("method") {
            Some(v) => serde_json::from_value(v).map_err(|e| e.to_string())?,
            None => RemovalMethod::Auto,
        };
        let source = match map.remove("source") {
            Some(v) => serde_json::from_value(v).map_err(|e| e.to_string())?,
            None => RemovalSource::Auto,
        };
        let variant = match map.remove("variant") {
            // A number past the range of an `i32` is read at its edge, which the node clamps to 0 or 99 and reports.
            Some(v) => {
                i32::try_from(whole(v, "variant")?.clamp(i64::from(i32::MIN), i64::from(i32::MAX)))
                    .unwrap_or_default()
            }
            None => 0,
        };
        let edge = match map.remove("edge") {
            Some(v) => serde_json::from_value(v).map_err(|e| e.to_string())?,
            None => REMOVAL_EDGE_DEFAULT,
        };
        let enabled = match map.remove("enabled") {
            Some(v) => serde_json::from_value(v).map_err(|e| e.to_string())?,
            None => true,
        };
        Ok(Self {
            id,
            select,
            method,
            source,
            variant,
            edge,
            enabled,
        })
    }
}

impl<'de> Deserialize<'de> for Removal {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match Value::deserialize(deserializer)? {
            Value::Object(map) => Self::from_map(map).map_err(de::Error::custom),
            other => Err(de::Error::custom(format!(
                "a removal must be an object, not {other}"
            ))),
        }
    }
}

/// An Object Removal node (`docs/37` section 6.1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct RemovalNode {
    /// The card's name, 1 to 32 characters after trimming.
    pub name: String,
    /// A bypassed node passes its picture through; its key output still carries the holes.
    pub bypass: bool,
    /// The card's place.
    pub pos: NodePos,
    /// The removals, at most [`MAX_REMOVALS`]. Always written.
    pub removals: Vec<Removal>,
    /// The reason for the node, plain text, at most 240 characters; renders nothing. Written only when it is not empty.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub note: String,
}

impl Default for RemovalNode {
    /// No removals, not bypassed: the identity (`docs/37` section 2.7).
    fn default() -> Self {
        Self {
            name: DEFAULT_REMOVAL_NAME.to_owned(),
            bypass: false,
            pos: [0.0, 0.0],
            removals: Vec::new(),
            note: String::new(),
        }
    }
}

impl RemovalNode {
    /// The removal with this id.
    #[must_use]
    pub fn removal(&self, id: u32) -> Option<&Removal> {
        self.removals.iter().find(|r| r.id == id)
    }

    /// The next free id: one past the largest.
    #[must_use]
    pub fn next_id(&self) -> u32 {
        self.removals
            .iter()
            .map(|r| r.id)
            .max()
            .map_or(1, |m| m.saturating_add(1))
    }

    /// The node as Copy settings keeps it: every removal, with the Object ones emptied (`docs/37` section 6.3).
    #[must_use]
    pub fn emptied_for_copy(&self) -> Self {
        Self {
            removals: self.removals.iter().map(Removal::emptied).collect(),
            ..self.clone()
        }
    }

    /// The node as a preset keeps it: **no removals** (`docs/37` section 6.4). A removal is a place on one photo, and a spot
    /// carried to another photo would erase whatever is there.
    #[must_use]
    pub fn emptied_for_preset(&self) -> Self {
        Self {
            removals: Vec::new(),
            ..self.clone()
        }
    }

    /// Whether the node does nothing to the picture: bypassed, or no removal that selects anything (`docs/37` section 4.4).
    #[must_use]
    pub fn is_inert(&self) -> bool {
        self.bypass
            || self
                .removals
                .iter()
                .all(|r| !r.enabled || selects_nothing(&r.select))
    }
}

/// Whether a selection has nothing in it: an Object with no point and no box, a Brush with no point. A spot always selects.
fn selects_nothing(s: &RemovalSelect) -> bool {
    match s {
        RemovalSelect::Brush(b) => b.point_count() == 0,
        RemovalSelect::Object(o) => o.points.is_empty() && o.box_.is_none(),
        RemovalSelect::Spot(_) => false,
    }
}

// ---------------------------------------------------------------------------------------------
// The list patch
// ---------------------------------------------------------------------------------------------

/// A removal's fields to change (`docs/37` section 6.3): a partial of a [`Removal`], by `id`. A part left out keeps the
/// removal's value. `select` is replaced whole (a stroke being drawn is one patch of the selection).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemovalChange {
    /// The removal to change.
    pub id: u32,
    /// A new selection, whole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub select: Option<RemovalSelect>,
    /// A new method.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<RemovalMethod>,
    /// A new source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<RemovalSource>,
    /// A new variant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<i32>,
    /// A new Edge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge: Option<f64>,
    /// The eye.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
}

/// A node's `removals` to change (`docs/37` section 6.3): a list patch. The parts apply in this order: `set`, `remove`,
/// `change`, `add`, `order`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemovalsPatch {
    /// The whole list, replacing the node's (what an undo, a Reset and a paste carry).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub set: Option<Vec<Removal>>,
    /// The ids to remove.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remove: Vec<u32>,
    /// The removals to change, by id.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub change: Vec<RemovalChange>,
    /// The removals to add at the end, in order. An `id` of 0 (or none) is the next free one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub add: Vec<Removal>,
    /// The ids in their new order. Ids it leaves out keep their order after the listed ones.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<Vec<u32>>,
}

impl RemovalsPatch {
    /// A patch that replaces the whole list.
    #[must_use]
    pub fn whole(removals: &[Removal]) -> Self {
        Self {
            set: Some(removals.to_vec()),
            ..Self::default()
        }
    }

    /// Whether the patch changes nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Takes over what `other` says, after this patch: a `set` of `other` replaces this whole patch; otherwise the parts are
    /// joined in order (a `set`, `add` or `change` of this patch that `other` removes is dropped).
    pub(crate) fn absorb(&mut self, other: Self) {
        if other.set.is_some() {
            *self = other;
            return;
        }
        let mut next = self.clone();
        // The two patches apply one after the other, so they are joined by applying them to a list and keeping a `set` only
        // when this one had it; otherwise the ops are appended.
        if next.set.is_some() {
            if let Some(list) = &mut next.set {
                other.apply_to(list);
            }
        } else {
            // Without a base list the ops cannot be merged exactly: keep both in sequence by making the later one win per id.
            next.remove.extend(other.remove.iter().copied());
            next.change.extend(other.change);
            next.add.extend(other.add);
            if other.order.is_some() {
                next.order = other.order;
            }
        }
        *self = next;
    }

    /// Applies the patch to a list of removals (the ids of added ones are given by the caller's sanitiser).
    pub(crate) fn apply_to(&self, list: &mut Vec<Removal>) {
        if let Some(set) = &self.set {
            list.clone_from(set);
        }
        if !self.remove.is_empty() {
            list.retain(|r| !self.remove.contains(&r.id));
        }
        for c in &self.change {
            let Some(r) = list.iter_mut().find(|r| r.id == c.id) else {
                continue;
            };
            if let Some(v) = &c.select {
                r.select = v.clone();
            }
            if let Some(v) = c.method {
                r.method = v;
            }
            if let Some(v) = c.source {
                r.source = v;
            }
            if let Some(v) = c.variant {
                r.variant = v;
            }
            if let Some(v) = c.edge {
                r.edge = v;
            }
            if let Some(v) = c.enabled {
                r.enabled = v;
            }
        }
        list.extend(self.add.iter().cloned());
        if let Some(order) = &self.order {
            let mut sorted: Vec<Removal> = Vec::with_capacity(list.len());
            for id in order {
                if let Some(at) = list.iter().position(|r| r.id == *id) {
                    sorted.push(list.remove(at));
                }
            }
            sorted.append(list);
            *list = sorted;
        }
    }

    /// Whether the patch names a removal that the list lacks: a `change` or a `remove` of an id that is not there.
    pub(crate) fn unknown_id(&self, list: &[Removal]) -> Option<u32> {
        let mut known: Vec<u32> = match &self.set {
            Some(s) => s.iter().map(|r| r.id).collect(),
            None => list.iter().map(|r| r.id).collect(),
        };
        for id in &self.remove {
            if !known.contains(id) {
                return Some(*id);
            }
            known.retain(|k| k != id);
        }
        self.change
            .iter()
            .map(|c| c.id)
            .find(|id| !known.contains(id))
    }
}
