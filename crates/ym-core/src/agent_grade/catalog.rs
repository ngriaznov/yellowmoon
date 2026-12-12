//! The node catalogue the grading agent reads (`docs/35` section 6.5): every node kind and mask kind this
//! computer can make, with each field's range, default and description, a JSON example of every kind, and the
//! additions (the facts the schema does not carry).
//!
//! It is the proof of concept's `catalog.py` in Rust, and it is a function of the settings schema value, so a
//! kind added to the schema appears in it with no other change ([`generate`]). Only the kinds that are numbered
//! nodes of the photo's graph appear, minus `agent_grade` (no nesting) and minus what the machine cannot make
//! ([`Availability`]): the Input and the Output are the container's own fixed ends, not nodes to build.
//!
//! The examples are written as the inner graph the agent answers (`{ "items": [...], "links": [...] }`, with
//! the inner Input and Output and ids from 1), so each one can be put into a container and checked by the
//! core's own checks (`tests/agent_grade_catalogue.rs`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde_json::{Map, Value, json};
use thiserror::Error;

use crate::settings::{MaskKind, MaskSupport};

/// What this computer can make, so that the catalogue lists only what a grade may use (`docs/35` section 2.2).
///
/// It names what is **missing**, so a kind the schema learns later is available until a machine says it is not.
/// The film stocks and papers are the ids the Film node accepts (the agent has no `ym film list`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Availability {
    missing_nodes: BTreeSet<String>,
    missing_masks: BTreeSet<String>,
    film_stocks: Vec<String>,
    film_papers: Vec<String>,
}

impl Availability {
    /// A machine that can make everything, with the film stocks and papers of the catalogue built into the
    /// program.
    #[must_use]
    pub fn everything() -> Self {
        let mut a = Self::default();
        if let Some(c) = crate::film::catalogue() {
            for row in c.rows() {
                if c.is_film(&row.id) {
                    a.film_stocks.push(row.id.clone());
                } else if c.is_paper(&row.id) {
                    a.film_papers.push(row.id.clone());
                }
            }
        }
        a
    }

    /// What a real machine can make: Face Refinement only where its models are (`Renderer::faces_available`),
    /// and the mask kinds `ym doctor` lists (`MaskSupport`).
    #[must_use]
    pub fn of_machine(faces_available: bool, masks: MaskSupport) -> Self {
        let mut a = Self::everything();
        if !faces_available {
            a = a.without_node_kind("face_refinement");
        }
        for kind in MaskKind::ALL {
            if !masks.can_make(kind) {
                a = a.without_mask_kind(kind.name());
            }
        }
        a
    }

    /// The same, without a node kind (its wire name, `face_refinement`).
    #[must_use]
    pub fn without_node_kind(mut self, kind: &str) -> Self {
        self.missing_nodes.insert(kind.to_owned());
        self
    }

    /// The same, without a mask kind (its wire name, `subject`).
    #[must_use]
    pub fn without_mask_kind(mut self, kind: &str) -> Self {
        self.missing_masks.insert(kind.to_owned());
        self
    }

    /// The same, with these film stock ids and paper ids in place of the built-in ones.
    #[must_use]
    pub fn with_film(mut self, stocks: Vec<String>, papers: Vec<String>) -> Self {
        self.film_stocks = stocks;
        self.film_papers = papers;
        self
    }

    /// Whether a node kind may be used.
    #[must_use]
    pub fn has_node_kind(&self, kind: &str) -> bool {
        !self.missing_nodes.contains(kind)
    }

    /// Whether a mask kind may be used.
    #[must_use]
    pub fn has_mask_kind(&self, kind: &str) -> bool {
        !self.missing_masks.contains(kind)
    }
}

/// The schema cannot be read as a settings schema.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum CatalogueError {
    /// A part the generator needs is missing or the wrong shape.
    #[error("the settings schema has no {0}")]
    Schema(&'static str),
}

/// One example of the catalogue: a graph the core accepts as the inner graph of a container.
#[derive(Debug, Clone, PartialEq)]
pub struct Example {
    /// What it shows: `node:corrector`, `mask:object`, `shape:Curves (RGB and luma)`.
    pub name: String,
    /// One line for the reader.
    pub note: String,
    /// The inner graph: `{ "items": [Input, nodes, Output], "links": [...] }`, ids from 1.
    pub graph: Value,
}

/// The generated catalogue.
#[derive(Debug, Clone)]
pub struct Catalogue {
    /// The text the agent reads: the generated part, then the additions.
    pub text: String,
    /// Every example, which the tests put into a container and check.
    pub examples: Vec<Example>,
    /// The node kinds that appear, by wire name, in schema order.
    pub node_kinds: Vec<String>,
    /// The mask kinds that appear, by wire name, in schema order.
    pub mask_kinds: Vec<String>,
}

/// The settings schema compiled into the core.
pub const SETTINGS_SCHEMA: &str = include_str!("../../schema/settings.schema.json");

/// The additions with the parts that depend on the machine chosen.
///
/// A part is written `<!--if people subject-->` (kept when this machine can make every mask kind named), then
/// optionally `<!--else if people-->` parts and one `<!--else-->`, and `<!--end-->`. The first part whose kinds are all
/// available is kept; the marker lines never reach the agent. Text outside the markers is always kept. Parts do not nest.
fn additions_for(text: &str, available: &Availability) -> String {
    let mut out = String::new();
    // None outside a part; otherwise whether a branch has been kept already, and whether this one is.
    let mut part: Option<(bool, bool)> = None;
    for line in text.lines() {
        let marker = line
            .trim()
            .strip_prefix("<!--")
            .and_then(|l| l.strip_suffix("-->"))
            .map(str::trim);
        let holds = |kinds: &str| kinds.split_whitespace().all(|k| available.has_mask_kind(k));
        match marker {
            Some(m) if m.starts_with("if ") => {
                let on = holds(&m[3..]);
                part = Some((on, on));
            }
            Some(m) if m.starts_with("else if ") => {
                if let Some((done, _)) = part {
                    let on = !done && holds(&m[8..]);
                    part = Some((done || on, on));
                }
            }
            Some("else") => {
                if let Some((done, _)) = part {
                    part = Some((true, !done));
                }
            }
            Some("end") => part = None,
            _ => {
                if part.is_none_or(|(_, keep)| keep) {
                    out.push_str(line);
                    out.push('\n');
                }
            }
        }
    }
    out
}

/// The catalogue of this computer: [`SETTINGS_SCHEMA`] and the shipped additions, restricted to `available`.
///
/// # Errors
///
/// [`CatalogueError`] when the compiled schema is not what the generator reads (a build error that a test
/// catches).
pub fn catalogue_for(available: &Availability) -> Result<Catalogue, CatalogueError> {
    let schema: Value = serde_json::from_str(SETTINGS_SCHEMA)
        .map_err(|_| CatalogueError::Schema("valid JSON text"))?;
    generate(&schema, super::CATALOG_ADDITIONS, available)
}

/// Builds the catalogue from a settings schema value, the additions text and what the machine can make.
///
/// The kinds are read from the schema (`nodes.items`, `mask`), so a kind added there appears with its fields,
/// its example and its row in the list with no other change.
///
/// # Errors
///
/// [`CatalogueError`] when the schema lacks `$defs`, `nodes` or `mask`.
pub fn generate(
    schema: &Value,
    additions: &str,
    available: &Availability,
) -> Result<Catalogue, CatalogueError> {
    let schema = pruned(schema, available)?;
    let defs = schema
        .get("$defs")
        .and_then(Value::as_object)
        .ok_or(CatalogueError::Schema("$defs"))?;
    let kinds = node_kinds(defs)?;
    let masks = mask_kinds(defs)?;
    let cx = Cx {
        defs,
        stock: available
            .film_stocks
            .first()
            .cloned()
            .or_else(|| film_default(defs, "stock")),
    };
    let mut examples = Vec::new();
    for (kind, def) in &kinds {
        examples.extend(node_examples(&cx, kind, def));
    }
    for (kind, def) in &masks {
        examples.push(mask_example(&cx, kind, def));
    }
    let has = |k: &str| kinds.iter().any(|(kind, _)| kind == k);
    let has_mask = |k: &str| masks.iter().any(|(kind, _)| kind == k);
    let shapes = shapes(&cx, &has, &has_mask);

    let mut out = String::new();
    let node_names: Vec<&str> = kinds.iter().map(|(k, _)| k.as_str()).collect();
    let _ = writeln!(
        out,
        "# Node catalogue (generated from the settings schema, with examples)\n"
    );
    let _ = writeln!(
        out,
        "Node kinds you can use on this computer: {}.\n",
        node_names.join(", ")
    );
    let _ = writeln!(
        out,
        "You answer the inner graph `{{\"items\":[...],\"links\":[...]}}`. Types below are spelt out: `{{\"kind\":\"manual\",\"value\": number}}` means exactly that object. \
         Example values show the SHAPE of a field, not a recommended value.\n"
    );
    let _ = writeln!(out, "## Node kinds\n");
    let mut said = Said::default();
    let common = common_fields(defs, &kinds);
    if !common.is_empty() {
        let _ = writeln!(
            out,
            "Every node kind below also has these fields (id and `pos` are not yours to set; you give each node an `id`):"
        );
        for (k, v) in &common {
            let _ = writeln!(
                out,
                "{}",
                field_line(k, v, defs, &cx, "every node", &mut said)
            );
        }
        out.push('\n');
        said.common = common.iter().map(|(k, _)| (*k).clone()).collect();
    }
    for (kind, def) in &kinds {
        block(&mut out, kind, kind, &defs[def], defs, &cx, &mut said);
        for e in examples.iter().filter(|e| {
            e.name == format!("node:{kind}")
                || e.name == "node:splitter + combiner" && (kind == "splitter")
        }) {
            let _ = writeln!(out, "**Example** ({}):\n", e.note);
            let _ = writeln!(
                out,
                "```json\n{}\n```",
                compact(&Value::Array(shown_nodes(&e.graph)))
            );
            if let Some(links) = e
                .graph
                .get("links")
                .filter(|_| matches!(kind.as_str(), "parallel" | "layer" | "splitter"))
            {
                let _ = writeln!(out, "with `links`:\n\n```json\n{}\n```", compact(links));
            }
            out.push('\n');
        }
        if kind == "combiner" {
            let _ = writeln!(
                out,
                "Example: see the Splitter above (a Splitter and a Combiner are used together).\n"
            );
        }
    }
    let _ = writeln!(out, "## Mask rows: one example of each kind\n");
    let _ = writeln!(
        out,
        "Each is one item of a node's `masks.items`. Kinds on this computer: {}.\n",
        masks
            .iter()
            .map(|(k, _)| k.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    );
    let common = common_fields(defs, &masks);
    if !common.is_empty() {
        let _ = writeln!(out, "Every mask row also has these fields:");
        for (k, v) in &common {
            let _ = writeln!(
                out,
                "{}",
                field_line(k, v, defs, &cx, "every mask row", &mut said)
            );
        }
        out.push('\n');
    }
    said.common = common.iter().map(|(k, _)| (*k).clone()).collect();
    for (kind, def) in &masks {
        block(
            &mut out,
            &format!("mask row `{kind}`"),
            &format!("mask row `{kind}`"),
            &defs[def],
            defs,
            &cx,
            &mut said,
        );
        if let Some(row) = examples
            .iter()
            .find(|e| e.name == format!("mask:{kind}"))
            .and_then(mask_row_of)
        {
            let _ = writeln!(out, "**Example**: `{}`\n", compact(&row));
        }
    }
    let _ = writeln!(out, "## Field shapes that are easy to get wrong\n");
    for s in &shapes {
        let _ = writeln!(out, "### {}\n_Where:_ {}\n", s.title, s.where_);
        let _ = writeln!(out, "```json\n{}\n```", compact(&s.value));
        if !s.note.is_empty() {
            let _ = writeln!(out, "{}", s.note);
        }
        out.push('\n');
    }
    let _ = writeln!(out, "## Shared types\n");
    let shared = shared_types(defs, &kinds, &masks);
    said.common.clear();
    for name in &shared {
        block(&mut out, name, name, &defs[name], defs, &cx, &mut said);
    }
    if has("film") && !available.film_stocks.is_empty() {
        let _ = writeln!(out, "## Film stocks and papers for a Film node\n");
        let _ = writeln!(
            out,
            "Stocks (`film.stock`): {}.\n",
            available.film_stocks.join(", ")
        );
        if !available.film_papers.is_empty() {
            let _ = writeln!(
                out,
                "Papers (`print.paper`; null is the stock's own): {}.\n",
                available.film_papers.join(", ")
            );
        }
    }
    out.push_str(additions_for(additions, available).trim_end());
    out.push('\n');

    examples.extend(shapes.into_iter().map(|s| Example {
        name: format!("shape:{}", s.title),
        note: s.where_,
        graph: s.graph,
    }));
    Ok(Catalogue {
        text: out,
        examples,
        node_kinds: kinds.into_iter().map(|(k, _)| k).collect(),
        mask_kinds: masks.into_iter().map(|(k, _)| k).collect(),
    })
}

// ---------------------------------------------------------------------------------------------------------
// What the schema lists
// ---------------------------------------------------------------------------------------------------------

type Defs = Map<String, Value>;

/// The name a `$ref` points at.
fn ref_name(v: &Value) -> Option<&str> {
    v.get("$ref")?.as_str()?.rsplit('/').next()
}

fn const_kind(def: &Value) -> Option<&str> {
    def.get("properties")?.get("kind")?.get("const")?.as_str()
}

/// The numbered node kinds the schema offers, as `(kind, def name)`, in schema order: `nodes.items`' options
/// without the Input, the Output and the container itself, and without the kinds the machine lacks.
fn node_kinds(defs: &Defs) -> Result<Vec<(String, String)>, CatalogueError> {
    let options = defs
        .get("nodes")
        .and_then(|n| n.pointer("/properties/items/items/oneOf"))
        .and_then(Value::as_array)
        .ok_or(CatalogueError::Schema("nodes.items options"))?;
    Ok(options
        .iter()
        .filter_map(ref_name)
        .filter_map(|name| Some((const_kind(defs.get(name)?)?.to_owned(), name.to_owned())))
        .filter(|(kind, _)| !matches!(kind.as_str(), "input" | "output" | "agent_grade"))
        .collect())
}

/// The mask kinds the schema offers, as `(kind, def name)`.
fn mask_kinds(defs: &Defs) -> Result<Vec<(String, String)>, CatalogueError> {
    let options = defs
        .get("mask")
        .and_then(|n| n.get("oneOf"))
        .and_then(Value::as_array)
        .ok_or(CatalogueError::Schema("mask options"))?;
    Ok(options
        .iter()
        .filter_map(ref_name)
        .filter_map(|name| Some((const_kind(defs.get(name)?)?.to_owned(), name.to_owned())))
        .collect())
}

/// A copy of the schema without the kinds this machine cannot make: they are taken out of the options of
/// `nodes.items` and of `mask`, so nothing that is reached from the rest names them either.
fn pruned(schema: &Value, a: &Availability) -> Result<Value, CatalogueError> {
    let mut s = schema.clone();
    let defs = s
        .get_mut("$defs")
        .and_then(Value::as_object_mut)
        .ok_or(CatalogueError::Schema("$defs"))?;
    let kind_of = |defs: &Defs, option: &Value| -> Option<String> {
        defs.get(ref_name(option)?)
            .and_then(const_kind)
            .map(str::to_owned)
    };
    let snapshot = defs.clone();
    let nodes = defs
        .get_mut("nodes")
        .and_then(|n| n.pointer_mut("/properties/items/items/oneOf"))
        .and_then(Value::as_array_mut)
        .ok_or(CatalogueError::Schema("nodes.items options"))?;
    nodes.retain(|o| {
        kind_of(&snapshot, o).is_none_or(|k| a.has_node_kind(&k) && !is_not_offered(&k))
    });
    let masks = defs
        .get_mut("mask")
        .and_then(|m| m.get_mut("oneOf"))
        .and_then(Value::as_array_mut)
        .ok_or(CatalogueError::Schema("mask options"))?;
    masks.retain(|o| kind_of(&snapshot, o).is_none_or(|k| a.has_mask_kind(&k)));
    Ok(s)
}

/// The node kinds the schema has and the agent is not given (`docs/36` section 6.6, the owner, 2026-12-08: "Not until we develop the
/// node"): Relight changes how a face is lit, which the agent must not do until the owner has seen the node on real photos
/// (RL-H3). Taking it out is one line, here.
///
/// Object Removal (`docs/37` section 12 item 29, the spec's own decision: "Agent Grade does not get the node") takes things out of
/// the photo, which a look must not do; the catalogue does not list it and the service refuses an answer that has it
/// (`docs/35` section 2.2).
const NOT_OFFERED: [&str; 2] = ["relight", "removal"];

/// Whether the agent is not given a node kind whatever the machine can make (its wire name, `relight` or `removal`). The catalogue leaves the
/// kind out and the service refuses an answer that has it (`docs/36` section 6.6).
#[must_use]
pub fn is_not_offered(kind: &str) -> bool {
    NOT_OFFERED.contains(&kind)
}

fn film_default(defs: &Defs, field: &str) -> Option<String> {
    defs.get("film_node")?
        .pointer(&format!("/properties/film/properties/{field}/default"))?
        .as_str()
        .map(str::to_owned)
}

/// The shared types the listed kinds reach, by name: everything their fields refer to, minus the types written
/// inline, the card's place and the kinds themselves (they have their own sections).
fn shared_types(
    defs: &Defs,
    kinds: &[(String, String)],
    masks: &[(String, String)],
) -> Vec<String> {
    let own: BTreeSet<&str> = kinds
        .iter()
        .chain(masks.iter())
        .map(|(_, d)| d.as_str())
        .collect();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut stack: Vec<String> = own.iter().map(|s| (*s).to_owned()).collect();
    while let Some(name) = stack.pop() {
        let Some(def) = defs.get(&name) else { continue };
        let mut refs = Vec::new();
        collect_refs(def, &mut refs);
        for r in refs {
            if r != "pos" && seen.insert(r.clone()) {
                stack.push(r);
            }
        }
    }
    seen.into_iter()
        .filter(|n| !own.contains(n.as_str()) && !INLINE.contains(&n.as_str()) && n != "mask")
        .collect()
}

/// Every `$ref` below a schema fragment, except under a property called `pos`.
fn collect_refs(v: &Value, out: &mut Vec<String>) {
    match v {
        Value::Object(m) => {
            if let Some(r) = ref_name(v) {
                out.push(r.to_owned());
            }
            for (k, x) in m {
                if k == "properties" {
                    if let Some(props) = x.as_object() {
                        for (pk, pv) in props {
                            if pk != "pos" {
                                collect_refs(pv, out);
                            }
                        }
                    }
                } else if k != "$ref" {
                    collect_refs(x, out);
                }
            }
        }
        Value::Array(a) => a.iter().for_each(|x| collect_refs(x, out)),
        _ => {}
    }
}

// ---------------------------------------------------------------------------------------------------------
// Types and blocks
// ---------------------------------------------------------------------------------------------------------

/// Types written where they are used (no block of their own).
const INLINE: [&str; 11] = [
    "exposure",
    "white_balance",
    "auto_percent",
    "auto_disc_point",
    "noise_reduction",
    "sharpen",
    "disc_point",
    "chroma_point",
    "curve",
    "auto",
    "percent",
];

fn num(p: &Value) -> String {
    let r: Vec<String> = ["minimum", "maximum"]
        .iter()
        .filter_map(|k| p.get(*k).map(ToString::to_string))
        .collect();
    if r.is_empty() {
        String::new()
    } else {
        format!(" {}", r.join(".."))
    }
}

/// A field's type in a few words, with the shapes of the Auto and Manual unions spelt out.
fn typ(defs: &Defs, p: &Value, depth: usize) -> String {
    if let Some(r) = ref_name(p) {
        return match defs.get(r) {
            Some(d) if INLINE.contains(&r) => typ(defs, d, depth),
            _ if r == "mask" => mask_row_type_name().to_owned(),
            _ => r.to_owned(),
        };
    }
    if let Some(c) = p.get("const") {
        return c.to_string();
    }
    if let Some(e) = p.get("enum").and_then(Value::as_array) {
        return e
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("|");
    }
    if let Some(options) = p
        .get("oneOf")
        .or_else(|| p.get("anyOf"))
        .and_then(Value::as_array)
    {
        // `{"kind":"auto"}` reads as 0 outside Main and a plain number is an older form: neither is offered.
        let shown: Vec<&Value> = options
            .iter()
            .filter(|q| ref_name(q) != Some("auto"))
            .collect();
        let has_object = shown.iter().any(|q| q.get("properties").is_some());
        return shown
            .iter()
            .filter(|q| !(has_object && q.get("type").and_then(Value::as_str) == Some("number")))
            .map(|q| typ(defs, q, depth))
            .collect::<Vec<_>>()
            .join(" | ");
    }
    let t = match p.get("type") {
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join("/"),
        Some(Value::String(s)) => s.clone(),
        _ => "?".to_owned(),
    };
    match t.as_str() {
        "number" => format!("number{}", num(p)),
        "integer" => format!("integer{}", num(p)),
        "array" => {
            if let Some(items) = p.get("prefixItems").and_then(Value::as_array) {
                let parts: Vec<String> = items.iter().map(|q| typ(defs, q, depth + 1)).collect();
                format!("[{}]", parts.join(", "))
            } else {
                let item = p
                    .get("items")
                    .map_or("?".to_owned(), |i| typ(defs, i, depth + 1));
                let max = p
                    .get("maxItems")
                    .map_or(String::new(), |m| format!(" (max {m})"));
                format!("[{item}, ...]{max}")
            }
        }
        "object" if p.get("properties").is_some() && depth < 2 => {
            let props = p["properties"].as_object().map_or(Vec::new(), |m| {
                m.iter()
                    .filter(|(k, _)| !matches!(k.as_str(), "id" | "pos"))
                    .map(|(k, v)| format!("{k}: {}", typ(defs, v, depth + 1)))
                    .collect()
            });
            format!("{{{}}}", props.join(", "))
        }
        _ => t,
    }
}

/// A parenthesis with one of these (lower case) is left out of a description: it is about the program's own
/// documents, files or panel, not about the field.
const PAREN_DROP: [&str; 6] = [
    "docs/",
    "\"main\"",
    "not clamped",
    "the core cuts",
    "the panel",
    "the ui ",
];

/// A sentence with one of these (lower case) is left out of a description, for the same reason.
const SENTENCE_DROP: [&str; 14] = [
    "docs/",
    "default graph does not have",
    "main (id 1)",
    "apple auto",
    "ids are unique",
    "ym film list",
    "data/film",
    "needs yellowmoon",
    "before they were nodes",
    "a patch replaces",
    "the ui steps",
    "an older document",
    "the panel",
    "written only when",
];

/// The description as the agent reads it: what is about the program's own files and tasks is left out.
fn clean(text: &str) -> String {
    // Parentheses that point at a spec, or that give the default name of Main.
    let mut s = String::new();
    let mut rest = text;
    while let Some(open) = rest.find('(') {
        let Some(len) = rest[open..].find(')') else {
            break;
        };
        let inner = &rest[open + 1..open + len];
        let low = inner.to_ascii_lowercase();
        if PAREN_DROP.iter().any(|w| low.contains(w)) {
            s.push_str(rest[..open].trim_end());
            rest = &rest[open + len + 1..];
        } else {
            s.push_str(&rest[..=open + len]);
            rest = &rest[open + len + 1..];
        }
    }
    s.push_str(rest);
    // Sentences about the program's documents or about ids and Main.
    let mut out: Vec<&str> = Vec::new();
    for sentence in s.split_inclusive(". ") {
        let low = sentence.to_ascii_lowercase();
        if SENTENCE_DROP.iter().any(|w| low.contains(w)) {
            continue;
        }
        out.push(sentence);
    }
    out.concat().trim().to_owned()
}

/// What a block leaves out and what it has said before.
#[derive(Default)]
struct Said {
    /// Fields every block of the section has, said once above them.
    common: BTreeSet<String>,
    /// A long description already written, and where.
    seen: BTreeMap<String, String>,
}

/// The fields every def has with the same shape, but `kind`, in the order of the first.
fn common_fields<'a>(defs: &'a Defs, members: &[(String, String)]) -> Vec<(&'a String, &'a Value)> {
    let props = |d: &str| {
        defs.get(d)
            .and_then(|d| d.get("properties"))
            .and_then(Value::as_object)
    };
    let Some(first) = members.first().and_then(|(_, d)| props(d)) else {
        return Vec::new();
    };
    if members.len() < 2 {
        return Vec::new();
    }
    first
        .iter()
        .filter(|(k, v)| {
            !matches!(k.as_str(), "id" | "pos" | "kind")
                && members[1..]
                    .iter()
                    .all(|(_, d)| props(d).and_then(|p| p.get(*k)) == Some(*v))
        })
        .collect()
}

/// One field's line: `- `name`: type (default d) — description`.
fn field_line(k: &str, v: &Value, defs: &Defs, cx: &Cx, title: &str, said: &mut Said) -> String {
    let mut line = format!("- `{k}`: {}", typ(defs, v, 0));
    if k == "stock"
        && let Some(s) = &cx.stock
    {
        let _ = write!(line, " (an id of the list below, for example \"{s}\")");
    }
    if let Some(d) = v.get("default")
        && k != "kind"
    {
        let _ = write!(line, " (default {})", compact(d));
    }
    if let Some(d) = v.get("description").and_then(Value::as_str) {
        let d = clean(d);
        if d.len() > 60 {
            if let Some(first) = said.seen.get(&d) {
                let _ = write!(line, " — as in {first}");
                return line;
            }
            said.seen.insert(d.clone(), title.to_owned());
        }
        if !d.is_empty() {
            let _ = write!(line, " — {d}");
        }
    }
    line
}

/// A block: the heading, the description and a line for each field. `kind`, `name` and `bypass` come first
/// and `note` last (`serde_json` keeps the others in alphabetical order, not the schema's).
fn block(
    out: &mut String,
    heading: &str,
    title: &str,
    def: &Value,
    defs: &Defs,
    cx: &Cx,
    said: &mut Said,
) {
    let _ = writeln!(out, "### {heading}");
    if let Some(d) = def.get("description").and_then(Value::as_str) {
        let d = clean(d);
        if !d.is_empty() {
            let _ = writeln!(out, "{d}");
        }
    }
    if let Some(props) = def.get("properties").and_then(Value::as_object) {
        let rank = |k: &str| match k {
            "kind" => 0,
            "name" => 1,
            "bypass" => 2,
            "note" => 9,
            _ => 5,
        };
        let mut keys: Vec<&String> = props
            .keys()
            .filter(|k| !matches!(k.as_str(), "id" | "pos") && !said.common.contains(*k))
            .collect();
        keys.sort_by_key(|k| (rank(k), (*k).clone()));
        for k in keys {
            let _ = writeln!(out, "{}", field_line(k, &props[k], defs, cx, title, said));
        }
    }
    out.push('\n');
}

/// The shared type that has no fields: a plain line for the reader.
fn mask_row_type_name() -> &'static str {
    "mask row"
}

// ---------------------------------------------------------------------------------------------------------
// Compact JSON
// ---------------------------------------------------------------------------------------------------------

/// Keys that read first in an object, then the rest in alphabetical order.
const FIRST_KEYS: [&str; 7] = ["id", "kind", "name", "from", "to", "node", "port"];

/// JSON on one line with `", "` and `": "`, the keys of a node first (`serde_json` sorts the others).
#[must_use]
pub fn compact(v: &Value) -> String {
    let mut s = String::new();
    write_compact(v, &mut s);
    s
}

fn write_compact(v: &Value, out: &mut String) {
    match v {
        Value::Object(m) => {
            out.push('{');
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort_by_key(|k| {
                (
                    FIRST_KEYS
                        .iter()
                        .position(|f| f == &k.as_str())
                        .unwrap_or(FIRST_KEYS.len()),
                    (*k).clone(),
                )
            });
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&Value::String(k.clone()).to_string());
                out.push_str(": ");
                write_compact(&m[k], out);
            }
            out.push('}');
        }
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_compact(x, out);
            }
            out.push(']');
        }
        other => out.push_str(&other.to_string()),
    }
}

// ---------------------------------------------------------------------------------------------------------
// Examples generated from the schema
// ---------------------------------------------------------------------------------------------------------

struct Cx<'a> {
    defs: &'a Defs,
    /// The film stock an example uses.
    stock: Option<String>,
}

/// Keys shown under "Field shapes" instead of in a node's example.
const SKIP_KEYS: [&str; 8] = [
    "color_warp",
    "curve",
    "protect",
    "faces",
    "crop",
    "white_pick",
    "orientation",
    "graph",
];

/// A number inside the range, a quarter of the way in, or the default when it is not 0.
fn pick_num(p: &Value) -> Value {
    let lo = p.get("minimum").and_then(Value::as_f64);
    let hi = p.get("maximum").and_then(Value::as_f64);
    if let Some(d) = p
        .get("default")
        .filter(|d| d.as_f64().is_some_and(|x| x != 0.0))
    {
        return d.clone();
    }
    let (Some(lo), Some(hi)) = (lo, hi) else {
        return json!(0);
    };
    let v = if lo < 0.0 && hi > 0.0 {
        hi * 0.25
    } else if lo >= 0.0 {
        lo + (hi - lo) * 0.25
    } else {
        hi + (lo - hi) * 0.25
    };
    if (v - v.round()).abs() < 1e-9 && hi > 5.0 {
        json!(v.round() as i64)
    } else {
        json!((v * 1000.0).round() / 1000.0)
    }
}

impl Cx<'_> {
    fn resolve<'v>(&'v self, p: &'v Value) -> &'v Value {
        ref_name(p).and_then(|r| self.defs.get(r)).unwrap_or(p)
    }

    /// A valid, non-default example value of a schema fragment.
    fn gen_value(&self, p: &Value, path: &[&str], depth: usize) -> Value {
        if let Some(def) = ref_name(p).and_then(|r| self.defs.get(r)) {
            return self.gen_value(def, path, depth);
        }
        if let Some(c) = p.get("const") {
            return c.clone();
        }
        if let Some(e) = p.get("enum").and_then(Value::as_array) {
            let first = e.first().cloned().unwrap_or(Value::Null);
            return if first == json!("auto") && e.len() > 1 {
                e[1].clone()
            } else {
                first
            };
        }
        for key in ["oneOf", "anyOf"] {
            if let Some(options) = p.get(key).and_then(Value::as_array) {
                let rank = |q: &Value| {
                    let r = self.resolve(q);
                    if r.get("type").and_then(Value::as_str) == Some("null") {
                        9
                    } else if ref_name(q) == Some("auto") {
                        8
                    } else if r.get("type").and_then(Value::as_str) == Some("number") {
                        7
                    } else {
                        0
                    }
                };
                if let Some(best) = options.iter().min_by_key(|q| rank(q)) {
                    return self.gen_value(best, path, depth);
                }
            }
        }
        let t = match p.get("type") {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).find(|x| *x != "null"),
            Some(Value::String(s)) => Some(s.as_str()),
            _ => None,
        };
        let last = path.last().copied().unwrap_or("");
        match t {
            Some("number") => {
                let d = p.get("default").and_then(Value::as_f64);
                if matches!(last, "feather" | "grow") && d.is_none_or(|x| x == 0.0) {
                    return if last == "feather" {
                        json!(0.01)
                    } else {
                        json!(0)
                    };
                }
                pick_num(p)
            }
            Some("integer") => p
                .get("default")
                .or_else(|| p.get("minimum"))
                .cloned()
                .unwrap_or(json!(0)),
            Some("boolean") => p.get("default").cloned().unwrap_or(json!(false)),
            Some("string") => {
                if path.ends_with(&["film", "stock"])
                    && let Some(s) = &self.stock
                {
                    return json!(s);
                }
                p.get("default").cloned().unwrap_or(json!("x"))
            }
            Some("array") => {
                if let Some(items) = p.get("prefixItems").and_then(Value::as_array) {
                    return Value::Array(
                        items
                            .iter()
                            .map(|q| self.gen_value(q, path, depth + 1))
                            .collect(),
                    );
                }
                if p.get("default")
                    .and_then(Value::as_array)
                    .is_some_and(|a| !a.is_empty())
                {
                    return p["default"].clone();
                }
                if path.ends_with(&["masks", "items"]) {
                    return json!([]);
                }
                match p.get("items") {
                    Some(item) => json!([self.gen_value(item, path, depth + 1)]),
                    None => p.get("default").cloned().unwrap_or(json!([])),
                }
            }
            Some("object") => {
                let mut out = Map::new();
                let required: Vec<&str> = p
                    .get("required")
                    .and_then(Value::as_array)
                    .map_or(Vec::new(), |r| r.iter().filter_map(Value::as_str).collect());
                if let Some(props) = p.get("properties").and_then(Value::as_object) {
                    for (k, v) in props {
                        let kind_const = k == "kind" && v.get("const").is_some();
                        if matches!(k.as_str(), "id" | "pos" | "kind") && !kind_const {
                            continue;
                        }
                        if SKIP_KEYS.contains(&k.as_str()) && depth > 0 {
                            continue;
                        }
                        if k == "graph" || k == "note" || k == "summary" {
                            continue;
                        }
                        if required.contains(&k.as_str()) || depth < 3 {
                            let mut sub = path.to_vec();
                            sub.push(k);
                            let value = self.gen_value(v, &sub, depth + 1);
                            // A switch or a choice left at its default says nothing: leave it out of the example.
                            let plain = value.is_boolean() || v.get("enum").is_some();
                            if plain
                                && v.get("default") == Some(&value)
                                && !required.contains(&k.as_str())
                            {
                                continue;
                            }
                            out.insert(k.clone(), value);
                        }
                    }
                }
                Value::Object(out)
            }
            _ => Value::Null,
        }
    }

    /// The example of a node def with `id`.
    fn node(&self, def: &str, id: u64) -> Value {
        let mut n = self
            .defs
            .get(def)
            .map_or_else(|| json!({}), |d| self.gen_value(d, &[], 0));
        if let Some(m) = n.as_object_mut() {
            m.insert("id".to_owned(), json!(id));
        }
        n
    }
}

fn link(a: impl Into<Value>, ap: &str, b: impl Into<Value>, bp: &str) -> Value {
    json!({ "from": { "node": a.into(), "port": ap }, "to": { "node": b.into(), "port": bp } })
}

/// Input → nodes in a line → Output.
fn chain(ids: &[u64]) -> Vec<Value> {
    let mut v = Vec::new();
    let mut prev: Value = json!("input");
    for &id in ids {
        v.push(link(prev, "picture", id, "picture"));
        prev = json!(id);
    }
    v.push(link(prev, "picture", "output", "picture"));
    v
}

/// The inner graph of these nodes and links, with the inner Input and Output around them.
fn graph(nodes: Vec<Value>, links: Vec<Value>) -> Value {
    let mut items = vec![json!({ "id": "input" })];
    items.extend(nodes);
    items.push(json!({ "id": "output" }));
    json!({ "items": items, "links": links })
}

/// The nodes of an example's graph that are the point of it (not the inner Input and Output, nor the helpers
/// with a name that starts `Branch`, `Combiner` or `Red only`).
fn shown_nodes(graph: &Value) -> Vec<Value> {
    let items = graph["items"].as_array().cloned().unwrap_or_default();
    let nodes: Vec<Value> = items
        .into_iter()
        .filter(|n| !matches!(n["id"].as_str(), Some("input" | "output")))
        .collect();
    let helpers = |n: &Value| {
        n["name"]
            .as_str()
            .is_some_and(|s| s.starts_with("Branch") || s == "Combiner" || s == "Red only")
    };
    let main: Vec<Value> = nodes.iter().filter(|n| !helpers(n)).cloned().collect();
    if main.is_empty() { nodes } else { main }
}

fn node_examples(cx: &Cx, kind: &str, def: &str) -> Vec<Example> {
    match kind {
        "parallel" | "layer" => {
            let a = json!({ "id": 1, "kind": "corrector", "name": "Branch A", "trim": { "exposure_ev": 0.5 } });
            let b = json!({ "id": 2, "kind": "corrector", "name": "Branch B",
                           "grade": { "saturation": { "kind": "manual", "value": 30 } } });
            let n = cx.node(def, 3);
            let links = vec![
                link("input", "picture", 1, "picture"),
                link("input", "picture", 2, "picture"),
                link(1, "picture", 3, "picture.1"),
                link(2, "picture", 3, "picture.2"),
                link(3, "picture", "output", "picture"),
            ];
            vec![Example {
                name: format!("node:{kind}"),
                note:
                    "two branches from the Input into the mixer (inputs `picture.1`, `picture.2`)"
                        .to_owned(),
                graph: graph(vec![a, b, n], links),
            }]
        }
        "splitter" => {
            let n = cx.node(def, 1);
            let comb = json!({ "id": 2, "kind": "combiner", "name": "Combiner" });
            let red = json!({ "id": 3, "kind": "corrector", "name": "Red only",
                              "grade": { "contrast": { "kind": "manual", "value": 20 } } });
            let links = vec![
                link("input", "picture", 1, "picture"),
                link(1, "red", 3, "picture"),
                link(3, "picture", 2, "red"),
                link(1, "green", 2, "green"),
                link(1, "blue", 2, "blue"),
                link(2, "picture", "output", "picture"),
            ];
            vec![Example {
                name: "node:splitter + combiner".to_owned(),
                note: "split the picture into channels, grade the red one, join again".to_owned(),
                graph: graph(vec![n, comb, red], links),
            }]
        }
        "combiner" => Vec::new(),
        _ => {
            let mut n = cx.node(def, 1);
            if let Some(m) = n.as_object_mut() {
                for k in ["faces", "protect"] {
                    m.remove(k);
                }
            }
            vec![Example {
                name: format!("node:{kind}"),
                note: "node 1 of the inner graph".to_owned(),
                graph: graph(vec![n], chain(&[1])),
            }]
        }
    }
}

fn mask_example(cx: &Cx, kind: &str, def: &str) -> Example {
    let mut row = cx
        .defs
        .get(def)
        .map_or_else(|| json!({}), |d| cx.gen_value(d, &[], 0));
    if kind == "object"
        && let Some(m) = row.as_object_mut()
    {
        m.insert("points".to_owned(), json!([[0.3, 0.4, true]]));
        m.remove("box");
    }
    Example {
        name: format!("mask:{kind}"),
        note: "a row of node 1 `masks.items`".to_owned(),
        graph: graph(
            vec![json!({ "id": 1, "kind": "corrector", "masks": { "items": [row] } })],
            chain(&[1]),
        ),
    }
}

fn mask_row_of(e: &Example) -> Option<Value> {
    e.graph["items"]
        .as_array()?
        .iter()
        .find_map(|n| n.pointer("/masks/items/0").cloned())
}

// ---------------------------------------------------------------------------------------------------------
// Field shapes
// ---------------------------------------------------------------------------------------------------------

struct Shape {
    title: String,
    where_: String,
    value: Value,
    note: String,
    graph: Value,
}

/// The shapes that are easy to get wrong, written as the JSON a person writes. Each is wrapped in a graph so
/// that the tests can check it. A shape of a kind or a mask kind the machine lacks is left out.
fn shapes(cx: &Cx, has: &dyn Fn(&str) -> bool, has_mask: &dyn Fn(&str) -> bool) -> Vec<Shape> {
    let mut out: Vec<Shape> = Vec::new();
    let one = |extra: Value| -> Value {
        let mut n = json!({ "id": 1, "kind": "corrector" });
        if let (Some(m), Some(e)) = (n.as_object_mut(), extra.as_object()) {
            m.extend(e.clone());
        }
        graph(vec![n], chain(&[1]))
    };
    let mut add = |title: &str, where_: &str, value: Value, note: &str, g: Value| {
        out.push(Shape {
            title: title.to_owned(),
            where_: where_.to_owned(),
            value,
            note: note.to_owned(),
            graph: g,
        });
    };
    let v = json!({ "trim": { "exposure_ev": -0.5, "temperature": 20, "tint": -10 } });
    add(
        "Corrector trim (plain numbers)",
        "corrector `trim`",
        v.clone(),
        "Trims are plain numbers, never Auto/Manual objects. `exposure_ev` is stops; `temperature` and `tint` are weak: tens of units for a visible change.",
        one(v),
    );
    let v = json!({ "grade": {
        "contrast": { "kind": "manual", "value": 20 }, "highlights": { "kind": "manual", "value": -30 },
        "shadows": { "kind": "manual", "value": 15 }, "black": { "kind": "manual", "value": 10 },
        "saturation": { "kind": "manual", "value": -20 }, "brightness": 5, "white": -10 } });
    add(
        "Grade: Auto/Manual fields",
        "corrector `grade`",
        v.clone(),
        "`contrast`, `highlights`, `shadows`, `black` and `saturation` are `{\"kind\":\"manual\",\"value\":n}`; `brightness` and `white` are plain numbers. A field left out is 0: every node in a grade starts at 0 and adds to what came before.",
        one(v),
    );
    let v = json!({ "grade": { "color_balance": {
        "shadows": { "kind": "manual", "point": [-0.3, 0.2] }, "midtones": [0.1, 0],
        "highlights": { "kind": "manual", "point": [0.2, -0.1] } } } });
    add(
        "Colour balance wheels",
        "corrector `grade.color_balance`",
        v.clone(),
        "`[a, b]` in the unit disc: a is red (+) against cyan (-), b is green (+) against blue (-). Shadows and highlights take `{\"kind\":\"manual\",\"point\":[a,b]}`, midtones the bare point. The wheels are weak.",
        one(v),
    );
    let v = json!({ "grade": { "curve": { "red": [[0, 0], [0.5, 0.53], [1, 1]], "blue": [[0, 0], [0.5, 0.47], [1, 1]] } } });
    add(
        "Curves (RGB and luma)",
        "corrector `grade.curve`",
        v.clone(),
        "x and y are LogC4 code values in 0..1 (middle grey is x = 0.28; x = 0.5 is about 3.4 stops above it). Points are [x, y] with x increasing; give the ends. A channel you leave out stays the identity. A point moved by 0.01 is already visible and 0.06 is a heavy cast.",
        one(v),
    );
    let v = json!({ "grade": { "color_warp": { "pins": [ { "source": [0.08, 0.04], "target": [0.09, 0.02], "range": 0.05 } ] } } });
    add(
        "Colour warp pin",
        "corrector `grade.color_warp`",
        v.clone(),
        "`source` and `target` are chroma-plane points [a, b] (length at most 0.5; skin is about 0.05 to 0.10). Their angle is the node hue (red 0, yellow 60, green 120, cyan 180, blue 240, magenta 300), not the displayed hue.",
        one(v),
    );
    if has("color_uniform") {
        let v = json!({ "target": { "hue_deg": 60, "saturation": 8, "lightness_ev": 0 },
                        "compress": { "hue": 100, "saturation": 40, "lightness": 0 } });
        let mut n = json!({ "id": 1, "kind": "color_uniform" });
        if let (Some(m), Some(e)) = (n.as_object_mut(), v.as_object()) {
            m.extend(e.clone());
        }
        add(
            "Colour Uniform target and compress",
            "color_uniform node",
            v,
            "`hue_deg` is the NODE hue (see the hue map); `saturation` is 100 x the chroma length, 2 to 50; `lightness_ev` is stops from middle grey. It does nothing without a target and at least one compress amount above 0.",
            graph(vec![n], chain(&[1])),
        );
    }
    let v = json!({ "masks": { "invert": false, "combine": "add", "items": [
        { "kind": "linear", "center": [0.5, 0.3], "angle_deg": 90, "feather": 0.3 },
        { "kind": "radial", "mode": "subtract", "center": [0.7, 0.6], "radii": [0.2, 0.3] } ] } });
    if has_mask("linear") && has_mask("radial") {
        add(
            "Masks object",
            "any node with masks",
            v.clone(),
            "Rows add up; a `subtract` row cuts its selection out of the rows before it. `combine: \"intersect\"` keeps only where every row overlaps. `invert` flips the whole mask.",
            one(v),
        );
    }
    if has_mask("object") {
        let v = json!({ "kind": "object", "points": [[0.3, 0.4, true], [0.35, 0.6, true], [0.8, 0.2, false]], "refine": 0.5 });
        add(
            "Object mask (points need a boolean)",
            "masks.items row",
            v.clone(),
            "Each point is `[x, y, positive]`: x and y in 0..1 of the photo, `positive` is `true` (inside the object) or `false` (outside), not 1 and 0.",
            one(json!({ "masks": { "items": [v] } })),
        );
        let v = json!({ "kind": "object", "box": [0.1, 0.2, 0.5, 0.9] });
        add(
            "Object mask by box",
            "masks.items row",
            v.clone(),
            "A box `[x0, y0, x1, y1]` (fractions of the photo) can replace or add to the points. For a person give the box around the whole person as well as points.",
            one(json!({ "masks": { "items": [v] } })),
        );
    }
    if has_mask("color_range") {
        let v = json!({ "kind": "color_range", "center": [0.06, 0.03], "width": 0.03, "softness": 0.4 });
        add(
            "Colour range mask",
            "masks.items row",
            v.clone(),
            "`center` is a chroma-plane point [a, b]: its angle is the NODE hue and its length the saturation / 100. It reads chroma only, not tone. Use the hue map to turn a displayed hue into a centre.",
            one(json!({ "masks": { "items": [v] } })),
        );
    }
    if has_mask("brightness_range") {
        let v = json!({ "kind": "brightness_range", "low": 0.35, "high": 1.0, "softness": 0.5 });
        add(
            "Brightness range mask",
            "masks.items row",
            v.clone(),
            "`low` and `high` are LogC4 code values of the node's INPUT luma (middle grey 0.2784), not display brightness.",
            one(json!({ "masks": { "items": [v] } })),
        );
    }
    let v = link(1, "picture", 2, "picture");
    add(
        "Link",
        "graph links",
        v,
        "`node` is a number, or \"input\" / \"output\". `links` replaces the whole default chain, so list every link from Input to Output.",
        graph(
            vec![
                json!({ "id": 1, "kind": "corrector" }),
                json!({ "id": 2, "kind": "corrector" }),
            ],
            chain(&[1, 2]),
        ),
    );
    if has("parallel") {
        let v = json!([
            link(1, "picture", 3, "picture.1"),
            link(2, "picture", 3, "picture.2")
        ]);
        add(
            "Mixer links",
            "graph links",
            v,
            "Parallel and Layer inputs are `picture.1` .. `picture.8`, numbered from 1 with no gap.",
            graph(
                vec![
                    json!({ "id": 1, "kind": "corrector" }),
                    json!({ "id": 2, "kind": "corrector" }),
                    json!({ "id": 3, "kind": "parallel" }),
                ],
                vec![
                    link("input", "picture", 1, "picture"),
                    link("input", "picture", 2, "picture"),
                    link(1, "picture", 3, "picture.1"),
                    link(2, "picture", 3, "picture.2"),
                    link(3, "picture", "output", "picture"),
                ],
            ),
        );
    }
    let v = link(1, "key", 2, "key");
    add(
        "Key link (a mask from another node)",
        "graph links",
        v,
        "A node's `key` output carries its mask; linked to another node's `key` input it becomes one more region of that node's mask.",
        graph(
            vec![
                json!({ "id": 1, "kind": "corrector", "masks": { "items": [ { "kind": "linear" } ] } }),
                json!({ "id": 2, "kind": "corrector", "grade": { "saturation": { "kind": "manual", "value": -30 } } }),
            ],
            vec![
                link("input", "picture", 1, "picture"),
                link(1, "picture", 2, "picture"),
                link(1, "key", 2, "key"),
                link(2, "picture", "output", "picture"),
            ],
        ),
    );
    if has("film") {
        let stock = cx.stock.clone().unwrap_or_else(|| "x".to_owned());
        let v = json!({ "kind": "film", "film": { "stock": stock, "exposure_ev": 0 },
                        "print": { "paper": null, "exposure_ev": 0, "lights": { "c": 0, "m": 0, "y": 0 } }, "strength": 60 });
        let mut n = v.clone();
        n["id"] = json!(1);
        add(
            "Film node",
            "film node",
            v,
            "`strength` is the percent of the film look applied. Stock and paper ids are listed after the shared types.",
            graph(vec![n], chain(&[1])),
        );
    }
    out
}
