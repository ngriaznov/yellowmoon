//! The Reference Grade container (`docs/35-agent-reference-grade.md` section 2): a numbered node that holds a graph of its own,
//! the nodes a coding agent built to match the photo to a reference picture.
//!
//! It has the ports of a corrector (picture and key in, picture and key out), a Bypass and a Strength, a one-sentence
//! `summary` and an inner graph in the same JSON shape as the photo's `nodes`. The core renders it by **inlining**: at plan
//! time the inner nodes are put in its place ([`NodeGraph::inlined`](super::NodeGraph::inlined)), so nothing new runs on the
//! device. The inner graph has its own id space, a fixed inner Input and Output, no Main and no container.

use serde::{Deserialize, Serialize};

use super::NodePos;
use super::graph::NodeGraph;

/// The name a new Reference Grade node has.
pub const DEFAULT_AGENT_GRADE_NAME: &str = "Reference Grade";
/// The most characters a node's `note` has (`docs/35` section 2.1).
pub const MAX_NOTE_CHARS: usize = 240;
/// The most characters a container's `summary` has.
pub const MAX_SUMMARY_CHARS: usize = 240;
/// The most nodes an inner graph holds, Input and Output not counted.
pub const MAX_INNER_NODES: usize = 32;
/// Range of a container's `strength`: 0 is its input picture, 1 is the inner graph's result.
pub const AGENT_STRENGTH_RANGE: (f64, f64) = (0.0, 1.0);

/// A Reference Grade node (`docs/35` section 2.1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct AgentGradeNode {
    /// The card's name, 1 to 32 characters after trimming.
    pub name: String,
    /// A bypassed container passes its picture and key through.
    pub bypass: bool,
    /// The card's place.
    pub pos: NodePos,
    /// How much of the inner graph's result is mixed over the container's input, 0 to 1: the Layer node's Normal mode at that
    /// opacity (`docs/25`), so 0 is the input and 1 the inner result.
    pub strength: f64,
    /// The agent's sentence for the look, at most 240 characters; empty until graded. Written only when not empty.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub summary: String,
    /// The inner graph. Written only when it is not the default (Input → Output). It is read by
    /// [`NodeGraph::read`], which gives the inner rules its own sentences, so serde never reads it.
    #[serde(
        skip_deserializing,
        skip_serializing_if = "NodeGraph::is_default_inner"
    )]
    pub graph: NodeGraph,
    /// The reason for the node, plain text, at most 240 characters; renders nothing. Written only when not empty.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub note: String,
}

impl Default for AgentGradeNode {
    /// Strength 100 %, no summary and nothing inside: a container with nothing inside passes its picture through.
    fn default() -> Self {
        Self {
            name: DEFAULT_AGENT_GRADE_NAME.to_owned(),
            bypass: false,
            pos: [0.0, 0.0],
            strength: 1.0,
            summary: String::new(),
            graph: NodeGraph::new_inner(),
            note: String::new(),
        }
    }
}

impl AgentGradeNode {
    /// Whether the container inlines nothing: bypassed, or nothing inside but Input → Output (`docs/35` section 3.1).
    #[must_use]
    pub fn is_inert(&self) -> bool {
        self.bypass || self.graph.is_pass_through()
    }
}

/// Cuts a note or a summary to `max` characters.
pub(crate) fn cut_chars(text: &mut String, max: usize) {
    if let Some((i, _)) = text.char_indices().nth(max) {
        text.truncate(i);
    }
}
