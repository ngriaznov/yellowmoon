//! The inner graph of an answer: put into the container, checked with this machine's availability, and turned into one patch
//! (`docs/35` sections 5.4, 5.8 and 11), and the person's edits between two graphs in words.

use serde_json::{Map, Value, json};
use ym_core::agent_grade::{Availability, is_not_offered};
use ym_core::settings::{DevelopSettings, SettingsPatch};

/// The longest note of a node and the longest summary of a container, in characters (`docs/35` section 2.1).
pub(super) const NOTE_MAX: usize = 240;

/// The inner graph of a container that holds nothing: Input to Output.
pub(super) fn empty_graph() -> Value {
    json!({
        "items": [ { "id": "input" }, { "id": "output" } ],
        "links": [ { "from": { "node": "input", "port": "picture" }, "to": { "node": "output", "port": "picture" } } ]
    })
}

/// `text` cut to `max` characters, at a space when there is one in the last fifth, with an ellipsis when it was cut.
pub(super) fn clip(text: &str, max: usize) -> String {
    let text = text.trim();
    if text.chars().count() <= max {
        return text.to_owned();
    }
    let cut: String = text.chars().take(max.saturating_sub(1)).collect();
    let at = cut
        .rfind(' ')
        .filter(|&i| i >= cut.len() * 4 / 5)
        .unwrap_or(cut.len());
    format!("{}…", cut[..at].trim_end())
}

fn container_item(doc: &mut Value, node: u32) -> Option<&mut Map<String, Value>> {
    doc.get_mut("nodes")?
        .get_mut("items")?
        .as_array_mut()?
        .iter_mut()
        .filter_map(Value::as_object_mut)
        .find(|o| {
            o.get("id").and_then(Value::as_u64) == Some(u64::from(node))
                && o.get("kind").and_then(Value::as_str) == Some("agent_grade")
        })
}

/// The inner graph of container `node` as the settings hold it (notes included), or `None` when `node` is not a container.
pub(super) fn container_graph(settings: &DevelopSettings, node: u32) -> Option<Value> {
    let mut doc = serde_json::to_value(settings).ok()?;
    let item = container_item(&mut doc, node)?;
    Some(item.get("graph").cloned().unwrap_or_else(empty_graph))
}

/// The answer's graph with its notes written on its nodes: `notes` by node id, else the note the node came with, each cut to
/// [`NOTE_MAX`] characters.
pub(super) fn with_notes(
    graph: &Value,
    notes: &std::collections::BTreeMap<String, String>,
) -> Value {
    let mut graph = graph.clone();
    if let Some(items) = graph.get_mut("items").and_then(Value::as_array_mut) {
        for item in items.iter_mut().filter_map(Value::as_object_mut) {
            let Some(id) = item.get("id").and_then(Value::as_u64) else {
                continue;
            };
            let note = notes
                .get(&id.to_string())
                .cloned()
                .or_else(|| item.get("note").and_then(Value::as_str).map(str::to_owned));
            match note.map(|n| clip(&n, NOTE_MAX)) {
                Some(n) if !n.is_empty() => {
                    item.insert("note".to_owned(), Value::String(n));
                }
                _ => {
                    item.remove("note");
                }
            }
        }
    }
    graph
}

/// "Subject", "Colour range": a mask kind as the person reads it.
fn mask_label(kind: &str) -> String {
    match kind {
        "color_range" => "Colour range".to_owned(),
        "brightness_range" => "Brightness range".to_owned(),
        other => title(other),
    }
}

fn title(kind: &str) -> String {
    let mut out = String::new();
    for (i, word) in kind.split('_').enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let mut chars = word.chars();
        if let Some(c) = chars.next() {
            out.extend(c.to_uppercase());
            out.push_str(chars.as_str());
        }
    }
    out
}

/// The kinds of node and of mask in `graph` that this machine cannot make, each as a sentence ("Node 3 has a Subject mask, and this
/// computer cannot make one.").
pub(super) fn unavailable(graph: &Value, available: &Availability) -> Vec<String> {
    let mut out = Vec::new();
    let Some(items) = graph.get("items").and_then(Value::as_array) else {
        return out;
    };
    for item in items {
        let Some(id) = item.get("id").and_then(Value::as_u64) else {
            continue;
        };
        if let Some(kind) = item.get("kind").and_then(Value::as_str)
            && is_not_offered(kind)
        {
            // A kind the agent is not given on any machine (Relight, `docs/36` section 6.6; Object Removal, `docs/37` section
            // 12 item 29), named as the graph names it ("a Relight node", "an Object Removal node").
            let named = ym_core::settings::NodeKind::parse(kind).map_or_else(
                |_| format!("a {} node", title(kind)),
                |k| k.with_article().to_owned(),
            );
            out.push(format!(
                "Node {id} is {named}, and a Reference Grade does not use one."
            ));
        } else if let Some(kind) = item.get("kind").and_then(Value::as_str)
            && !available.has_node_kind(kind)
        {
            let label = title(kind);
            let article = if label.starts_with(['A', 'E', 'I', 'O', 'U']) {
                "an"
            } else {
                "a"
            };
            out.push(format!(
                "Node {id} is {article} {label} node, and this computer cannot make one."
            ));
        }
        let rows = item
            .get("masks")
            .and_then(|m| m.get("items"))
            .and_then(Value::as_array);
        for row in rows.into_iter().flatten() {
            if let Some(kind) = row.get("kind").and_then(Value::as_str)
                && !available.has_mask_kind(kind)
            {
                let label = mask_label(kind);
                let article = if label.starts_with(['A', 'E', 'I', 'O', 'U']) {
                    "an"
                } else {
                    "a"
                };
                out.push(format!(
                    "Node {id} has {article} {label} mask, and this computer cannot make one."
                ));
            }
        }
    }
    out
}

/// The settings with the inner graph (and the summary, when given) of container `node` replaced, checked by the core's own rules
/// (`docs/35` section 2.2): the problems in plain words when the graph cannot be used. Nothing outside the container changes.
pub(super) fn with_inner(
    now: &DevelopSettings,
    node: u32,
    graph: &Value,
    summary: Option<&str>,
    available: &Availability,
) -> Result<DevelopSettings, Vec<String>> {
    let missing = unavailable(graph, available);
    if !missing.is_empty() {
        return Err(missing);
    }
    let mut doc = serde_json::to_value(now)
        .map_err(|e| vec![format!("The photo's settings could not be read: {e}")])?;
    let Some(item) = container_item(&mut doc, node) else {
        return Err(vec![format!("Node {node} is not a Reference Grade.")]);
    };
    item.insert("graph".to_owned(), graph.clone());
    if let Some(s) = summary {
        let s = clip(s, NOTE_MAX);
        if s.is_empty() {
            item.remove("summary");
        } else {
            item.insert("summary".to_owned(), Value::String(s));
        }
    }
    let parsed = serde_json::from_value::<DevelopSettings>(doc)
        .map_err(|e| vec![format!("The graph can't be read: {e}")])?;
    parsed
        .validated()
        .map(|(settings, _)| settings)
        .map_err(|e| vec![e.to_string()])
}

/// The patch from `now` to `next`: one undo step.
pub(super) fn patch_between(now: &DevelopSettings, next: &DevelopSettings) -> SettingsPatch {
    SettingsPatch::between(now, next)
}

// ---------------------------------------------------------------------------------------------------------------------------
// The person's edits
// ---------------------------------------------------------------------------------------------------------------------------

/// The most edits the history names; the rest are counted.
const MAX_EDITS: usize = 12;

fn items_by_id(graph: &Value) -> std::collections::BTreeMap<u64, &Map<String, Value>> {
    graph
        .get("items")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
        .filter_map(|o| Some((o.get("id")?.as_u64()?, o)))
        .collect()
}

/// A number as the person reads it: signed, at most two decimals ("+0.4", "-12").
fn number(v: f64) -> String {
    let text = format!("{v:+.2}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text == "+0" || text == "-0" {
        "0".to_owned()
    } else {
        text.to_owned()
    }
}

fn scalar(v: &Value) -> String {
    match v {
        Value::Number(n) => n.as_f64().map_or_else(|| n.to_string(), number),
        Value::Bool(true) => "on".to_owned(),
        Value::Bool(false) => "off".to_owned(),
        Value::String(s) => format!("\"{s}\""),
        other => other.to_string(),
    }
}

/// "exposure" for `exposure_ev`: the field's name without its unit.
fn field_words(name: &str) -> String {
    let mut name = name;
    for unit in ["_ev", "_k", "_mired", "_px", "_deg"] {
        if let Some(s) = name.strip_suffix(unit) {
            name = s;
        }
    }
    name.replace('_', " ")
}

fn walk(id: u64, path: &[String], was: &Value, is: &Value, out: &mut Vec<String>) {
    match (was, is) {
        (Value::Object(a), Value::Object(b)) => {
            let keys: std::collections::BTreeSet<&String> = a.keys().chain(b.keys()).collect();
            for key in keys {
                if matches!(key.as_str(), "id" | "pos" | "name" | "note" | "summary")
                    && path.is_empty()
                {
                    continue;
                }
                let mut deeper = path.to_vec();
                deeper.push(key.clone());
                match (a.get(key), b.get(key)) {
                    (Some(x), Some(y)) if x != y => walk(id, &deeper, x, y, out),
                    (None, Some(y)) => out.push(match y {
                        Value::Object(_) | Value::Array(_) => {
                            format!("You added {} to node {id}", field_words(key))
                        }
                        v => format!("You set node {id}'s {} to {}", field_words(key), scalar(v)),
                    }),
                    (Some(_), None) => {
                        out.push(format!("You removed {} from node {id}", field_words(key)));
                    }
                    _ => {}
                }
            }
        }
        (x, y) if x == y => {}
        (_, y) if y.is_array() || y.is_object() || was.is_array() || was.is_object() => {
            let name = path.first().map_or("a setting", String::as_str);
            out.push(format!("You changed {} of node {id}", field_words(name)));
        }
        (_, y) => {
            let name = match path.last().map(String::as_str) {
                Some("value" | "kind") if path.len() > 1 => &path[path.len() - 2],
                Some(last) => last,
                None => "a setting",
            };
            out.push(format!(
                "You set node {id}'s {} to {}",
                field_words(name),
                scalar(y)
            ));
        }
    }
}

/// What the person changed between the graph the agent last wrote (`was`) and the graph now (`is`), as sentences for the history
/// ("You set node 2's exposure to +0.4", "Node 5 was deleted"). Positions, names, notes and summaries are not settings and are
/// left out. Empty when nothing changed.
pub(super) fn edits_between(was: &Value, is: &Value) -> Vec<String> {
    let (a, b) = (items_by_id(was), items_by_id(is));
    let mut out = Vec::new();
    for (&id, was_item) in &a {
        match b.get(&id) {
            None => out.push(format!("Node {id} was deleted")),
            Some(is_item) => walk(
                id,
                &[],
                &Value::Object((*was_item).clone()),
                &Value::Object((*is_item).clone()),
                &mut out,
            ),
        }
    }
    for (&id, item) in &b {
        if !a.contains_key(&id) {
            let kind = item.get("kind").and_then(Value::as_str).unwrap_or("node");
            out.push(format!("You added node {id}, a {} node", field_words(kind)));
        }
    }
    let links = |g: &Value| {
        let mut v: Vec<String> = g
            .get("links")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(Value::to_string)
            .collect();
        v.sort();
        v
    };
    if links(was) != links(is) {
        out.push("You changed how the nodes are linked".to_owned());
    }
    if out.len() > MAX_EDITS {
        let more = out.len() - MAX_EDITS;
        out.truncate(MAX_EDITS);
        out.push(format!("and {more} more changes"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edits_are_named_in_words() {
        let was = json!({ "items": [
            { "id": "input" },
            { "id": 2, "kind": "corrector", "trim": { "exposure_ev": 0.1 } },
            { "id": 5, "kind": "corrector" },
            { "id": "output" } ], "links": [] });
        let is = json!({ "items": [
            { "id": "input" },
            { "id": 2, "kind": "corrector", "pos": [3, 1], "trim": { "exposure_ev": 0.4 } },
            { "id": "output" } ], "links": [] });
        assert_eq!(
            edits_between(&was, &is),
            vec![
                "You set node 2's exposure to +0.4".to_owned(),
                "Node 5 was deleted".to_owned()
            ]
        );
        assert!(edits_between(&was, &was).is_empty());
    }

    #[test]
    fn a_long_sentence_is_cut_to_the_limit() {
        let text = "word ".repeat(100);
        let cut = clip(&text, NOTE_MAX);
        assert!(cut.chars().count() <= NOTE_MAX && cut.ends_with('…'));
        assert_eq!(clip("short", NOTE_MAX), "short");
    }

    #[test]
    fn a_machine_without_a_kind_gets_the_sentence() {
        let graph = json!({ "items": [
            { "id": "input" },
            { "id": 3, "kind": "corrector", "masks": { "items": [ { "kind": "subject" } ] } },
            { "id": "output" } ], "links": [] });
        let a = Availability::everything().without_mask_kind("subject");
        assert_eq!(
            unavailable(&graph, &a),
            vec!["Node 3 has a Subject mask, and this computer cannot make one.".to_owned()]
        );
        assert!(unavailable(&graph, &Availability::everything()).is_empty());
    }

    #[test]
    fn a_relight_node_is_refused_on_every_machine() {
        let graph = json!({ "items": [
            { "id": "input" },
            { "id": 3, "kind": "relight" },
            { "id": "output" } ], "links": [] });
        let said =
            vec!["Node 3 is a Relight node, and a Reference Grade does not use one.".to_owned()];
        assert_eq!(unavailable(&graph, &Availability::everything()), said);
        let bare = Availability::everything().without_node_kind("relight");
        assert_eq!(unavailable(&graph, &bare), said);
    }

    #[test]
    fn an_object_removal_node_is_refused_on_every_machine() {
        let graph = json!({ "items": [
            { "id": "input" },
            { "id": 3, "kind": "removal" },
            { "id": "output" } ], "links": [] });
        let said = vec![
            "Node 3 is an Object Removal node, and a Reference Grade does not use one.".to_owned(),
        ];
        assert_eq!(unavailable(&graph, &Availability::everything()), said);
        let bare = Availability::everything().without_node_kind("removal");
        assert_eq!(unavailable(&graph, &bare), said);
    }
}
