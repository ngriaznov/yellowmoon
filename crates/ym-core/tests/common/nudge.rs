//! The nudge helpers of `any_graph.rs` (`nudge_leaves`, `set_number`, the schema walk), copied for the real-file tests:
//! every continuous setting of a settings document, moved by plus or minus 1e-5 of its range, to see which values of a
//! CPU render are unstable (the owner's rule of 2026-11-18 and 2026-11-21, `docs/13`).
#![allow(dead_code)]

use std::collections::BTreeSet;

use serde_json::{Value, json};

/// The settings schema: the range and default of every real number of a settings document, read by [`nudge_leaves`].
pub const SETTINGS_SCHEMA: &str = include_str!("../../schema/settings.schema.json");
/// How far each continuous setting is nudged to see whether a value of the CPU's own export is stable: this fraction of the
/// setting's own range (1e-5 absolute where the schema gives no range).
pub const NUDGE: f64 = 1e-5;
/// How many renders nudge every continuous setting at once, each by plus or minus its step with signs from [`NUDGE_SEED`].
pub const COMBINED_NUDGES: usize = 8;
/// The seed of the signs of the combined nudges: fixed, so a verdict is the same on every run.
pub const NUDGE_SEED: u64 = 0x756e_7374_6162_6c65;
/// The most unstable values a thin edge can account for: more than this (or 0.01 % of the export's values, if larger) fails.
pub const MOST_UNSTABLE: usize = 60;

/// One continuous setting of a settings document: where it is, its value, how far it is nudged and the range it is clamped to.
#[derive(Clone, Debug)]
pub struct Leaf {
    /// The JSON pointer of the number.
    pub at: String,
    /// Its value (the schema's default when the document leaves it out).
    pub value: f64,
    /// The size of a nudge.
    pub step: f64,
    /// The range of the setting (infinite where the schema gives none).
    pub lo: f64,
    pub hi: f64,
}

impl Leaf {
    /// The value moved by `sign` steps, kept in the setting's range.
    pub fn nudged(&self, sign: f64) -> f64 {
        (self.value + sign * self.step).clamp(self.lo, self.hi)
    }
}

/// The schema a `$ref` names (the schema itself without one).
pub fn resolve<'a>(root: &'a Value, schema: &'a Value) -> &'a Value {
    static NULL: Value = Value::Null;
    let mut s = schema;
    for _ in 0..8 {
        let Some(r) = s.get("$ref").and_then(Value::as_str) else {
            break;
        };
        s = root.pointer(r.trim_start_matches('#')).unwrap_or(&NULL);
    }
    s
}

/// Whether `v` is a value of the `oneOf` variant `variant`: its type, its constants (`kind`, `id`) and its required properties agree.
pub fn variant_fits(root: &Value, variant: &Value, v: &Value) -> bool {
    let s = resolve(root, variant);
    match s.get("type").and_then(Value::as_str) {
        Some("null") => v.is_null(),
        Some("array") => v.is_array(),
        Some("number" | "integer") => v.is_number(),
        Some("string") => v.is_string(),
        Some("boolean") => v.is_boolean(),
        Some("object") => {
            let required = s.get("required").and_then(Value::as_array);
            let props = s.get("properties").and_then(Value::as_object);
            v.is_object()
                && required.is_none_or(|r| {
                    r.iter()
                        .all(|k| k.as_str().is_some_and(|k| v.get(k).is_some()))
                })
                && props.is_none_or(|p| {
                    p.iter()
                        .all(|(k, ps)| match (resolve(root, ps).get("const"), v.get(k)) {
                            (Some(c), Some(x)) => c == x,
                            _ => true,
                        })
                })
        }
        _ => true,
    }
}

/// The real numbers of `value` under `schema` (and the ones the document leaves out where the schema has a number for them).
pub fn schema_leaves(
    root: &Value,
    schema: &Value,
    value: Option<&Value>,
    at: &str,
    out: &mut Vec<Leaf>,
) {
    let s = resolve(root, schema);
    if let Some(variants) = s
        .get("oneOf")
        .or_else(|| s.get("anyOf"))
        .and_then(Value::as_array)
    {
        if let Some(v) = value
            && let Some(variant) = variants.iter().find(|x| variant_fits(root, x, v))
        {
            schema_leaves(root, variant, Some(v), at, out);
        }
        return;
    }
    match s.get("type").and_then(Value::as_str) {
        Some("number") => {
            let value = match value {
                Some(v) => v.as_f64(),
                None => s.get("default").and_then(Value::as_f64),
            };
            let Some(value) = value else { return };
            let lo = s.get("minimum").and_then(Value::as_f64);
            let hi = s.get("maximum").and_then(Value::as_f64);
            let step = match (lo, hi) {
                (Some(lo), Some(hi)) if hi > lo => NUDGE * (hi - lo),
                _ => NUDGE,
            };
            out.push(Leaf {
                at: at.to_owned(),
                value,
                step,
                lo: lo.unwrap_or(f64::NEG_INFINITY),
                hi: hi.unwrap_or(f64::INFINITY),
            });
        }
        Some("object") => {
            if let Some(props) = s.get("properties").and_then(Value::as_object) {
                for (k, ps) in props {
                    schema_leaves(
                        root,
                        ps,
                        value.and_then(|v| v.get(k)),
                        &format!("{at}/{k}"),
                        out,
                    );
                }
            }
        }
        Some("array") => {
            if let Some(items) = value.and_then(Value::as_array) {
                let prefix = s.get("prefixItems").and_then(Value::as_array);
                for (i, x) in items.iter().enumerate() {
                    let item = prefix
                        .and_then(|p| p.get(i))
                        .or_else(|| s.get("items").filter(|x| x.is_object()));
                    if let Some(item) = item {
                        schema_leaves(root, item, Some(x), &format!("{at}/{i}"), out);
                    }
                }
            }
        }
        _ => {}
    }
}

/// Every continuous setting of a settings document, whatever node it belongs to: the numbers the schema types as `number` (those the
/// document gives and those it leaves at a numeric default), then any other real number the document holds (1e-5 absolute). Integers,
/// enums, booleans, seeds and ids are not among them. Nothing here names a node kind or a setting.
pub fn nudge_leaves(doc: &Value) -> Vec<Leaf> {
    let mut out = Vec::new();
    if let Ok(root) = serde_json::from_str::<Value>(SETTINGS_SCHEMA) {
        schema_leaves(&root, &root, Some(doc), "", &mut out);
    }
    fn others(v: &Value, at: String, known: &BTreeSet<String>, out: &mut Vec<Leaf>) {
        match v {
            Value::Number(n) if n.is_f64() && !known.contains(&at) => out.push(Leaf {
                value: n.as_f64().unwrap_or_default(),
                at,
                step: NUDGE,
                lo: f64::NEG_INFINITY,
                hi: f64::INFINITY,
            }),
            Value::Array(a) => a
                .iter()
                .enumerate()
                .for_each(|(i, x)| others(x, format!("{at}/{i}"), known, out)),
            Value::Object(o) => o
                .iter()
                .for_each(|(k, x)| others(x, format!("{at}/{k}"), known, out)),
            _ => {}
        }
    }
    let known: BTreeSet<String> = out.iter().map(|l| l.at.clone()).collect();
    others(doc, String::new(), &known, &mut out);
    out
}

/// Sets the number at a JSON pointer, making the objects on the way when the document leaves them out.
pub fn set_number(doc: &mut Value, at: &str, to: f64) {
    let mut cur = doc;
    for tok in at.split('/').skip(1) {
        cur = match cur {
            Value::Array(a) => match tok.parse::<usize>().ok().and_then(|i| a.get_mut(i)) {
                Some(x) => x,
                None => return,
            },
            other => {
                if !other.is_object() {
                    *other = json!({});
                }
                match other.as_object_mut() {
                    Some(o) => o.entry(tok.to_owned()).or_insert(Value::Null),
                    None => return,
                }
            }
        };
    }
    *cur = json!(to);
}
