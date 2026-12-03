//! The answer's form (`docs/22` section 6.2) and what comes back (section 6.3).
//!
//! The form is `docs/19` section 4's: the same fields, cases and guides, given to the programs as a JSON
//! Schema with every numeric step and colour as a string enum with Apple's case names (the model reads
//! names, not numbers). The text is built by hand, in the order the model should think in (the order of
//! [`FIELDS`]), because a `serde_json` map would sort its keys.

use std::sync::OnceLock;

use serde_json::{Map, Value};
use ym_core::apple_auto::{AutoSteps, HighlightColor, ShadowColor};

use crate::process::clip;

/// Where a field's value goes in the answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// `AdvisorAnswer::scene`.
    Scene,
    /// `AdvisorAnswer::plan`.
    Plan,
    /// `AutoSteps::exposure`.
    Exposure,
    /// `AutoSteps::highlights`.
    Highlights,
    /// `AutoSteps::shadows`.
    Shadows,
    /// `AutoSteps::blacks`.
    Blacks,
    /// `AutoSteps::contrast`.
    Contrast,
    /// `AutoSteps::white`: the model's warmth.
    White,
    /// `AutoSteps::tint`.
    Tint,
    /// `AutoSteps::saturation`.
    Saturation,
    /// `AutoSteps::shadow_color`, by code.
    ShadowColor,
    /// `AutoSteps::shadow_color_strength`.
    ShadowStrength,
    /// `AutoSteps::highlight_color`, by code.
    HighlightColor,
    /// `AutoSteps::highlight_color_strength`.
    HighlightStrength,
}

/// One field of the answer's form.
#[derive(Debug, Clone, Copy)]
pub struct Field {
    /// The name in the JSON object (the British spelling of `docs/19`).
    pub json: &'static str,
    /// Where its value goes.
    pub target: Target,
    /// The case names with their codes, in order; empty for the two strings.
    pub cases: &'static [(&'static str, i8)],
    /// The guide the model reads (`docs/19` section 4, verbatim).
    pub description: &'static str,
}

const EXPOSURE: &[(&str, i8)] = &[
    ("muchDarker", -3),
    ("darker", -2),
    ("slightlyDarker", -1),
    ("keep", 0),
    ("slightlyBrighter", 1),
    ("brighter", 2),
    ("muchBrighter", 3),
];
const TONES: &[(&str, i8)] = &[
    ("muchDarker", -2),
    ("darker", -1),
    ("keep", 0),
    ("brighter", 1),
    ("muchBrighter", 2),
];
const BLACKS: &[(&str, i8)] = &[
    ("muchDeeper", -2),
    ("deeper", -1),
    ("keep", 0),
    ("lifted", 1),
    ("muchLifted", 2),
];
const AMOUNT: &[(&str, i8)] = &[
    ("muchLess", -2),
    ("less", -1),
    ("keep", 0),
    ("more", 1),
    ("muchMore", 2),
];
const WARMTH: &[(&str, i8)] = &[
    ("muchCooler", -2),
    ("cooler", -1),
    ("keep", 0),
    ("warmer", 1),
    ("muchWarmer", 2),
];
const TINT: &[(&str, i8)] = &[
    ("muchGreener", -2),
    ("greener", -1),
    ("keep", 0),
    ("moreMagenta", 1),
    ("muchMoreMagenta", 2),
];
const SHADOW_COLOURS: &[(&str, i8)] = &[
    ("none", 0),
    ("teal", 1),
    ("blue", 2),
    ("green", 3),
    ("amber", 4),
    ("magenta", 5),
];
const HIGHLIGHT_COLOURS: &[(&str, i8)] = &[
    ("none", 0),
    ("warm", 1),
    ("gold", 2),
    ("cool", 3),
    ("pink", 4),
];
const STRENGTHS: &[(&str, i8)] = &[("subtle", 1), ("medium", 2), ("strong", 3)];

/// The fields in the order the model should think in (`docs/22` section 6.2).
pub const FIELDS: [Field; 14] = [
    Field {
        json: "scene",
        target: Target::Scene,
        cases: &[],
        description: "What the photo shows and how it is lit, in at most eight words.",
    },
    Field {
        json: "plan",
        target: Target::Plan,
        cases: &[],
        description: "The look you will give this photo and how you will get it, in at most fifteen words.",
    },
    Field {
        json: "exposure",
        target: Target::Exposure,
        cases: EXPOSURE,
        description: "Brightness of the main subject.",
    },
    Field {
        json: "highlights",
        target: Target::Highlights,
        cases: TONES,
        description: "The brightest tones: darker to bring back sky and bright detail, brighter for an airy, luminous look.",
    },
    Field {
        json: "shadows",
        target: Target::Shadows,
        cases: TONES,
        description: "The dark tones: brighter to open up detail in the shadows, darker for depth and mood.",
    },
    Field {
        json: "blacks",
        target: Target::Blacks,
        cases: BLACKS,
        description: "The black level: deeper for rich, solid blacks, lifted for a soft, faded, filmic black.",
    },
    Field {
        json: "contrast",
        target: Target::Contrast,
        cases: AMOUNT,
        description: "Overall contrast: more for punch and depth, less for a soft, gentle look.",
    },
    Field {
        json: "warmth",
        target: Target::White,
        cases: WARMTH,
        description: "Colour of the light: warmer for golden, cosy or sunny light, cooler for blue hour, night or a cold mood; also to remove an unwanted cast.",
    },
    Field {
        json: "tint",
        target: Target::Tint,
        cases: TINT,
        description: "Green against magenta: more magenta to remove a green cast from fluorescent light or foliage, greener to remove a magenta cast.",
    },
    Field {
        json: "saturation",
        target: Target::Saturation,
        cases: AMOUNT,
        description: "Strength of the colours: more for vivid, rich colour, less for a muted, restrained or moody look; keep skin natural.",
    },
    Field {
        json: "shadowColour",
        target: Target::ShadowColor,
        cases: SHADOW_COLOURS,
        description: "A colour for the shadows, as colourists do: teal or blue for a cinematic or cool mood, amber for warmth, none for a neutral grade.",
    },
    Field {
        json: "shadowColourStrength",
        target: Target::ShadowStrength,
        cases: STRENGTHS,
        description: "How strongly the shadows are coloured.",
    },
    Field {
        json: "highlightColour",
        target: Target::HighlightColor,
        cases: HIGHLIGHT_COLOURS,
        description: "A colour for the highlights: warm or gold for sunlit, golden or nostalgic light (with teal shadows this gives the classic cinematic look), cool for a cold, clean feel, none for neutral.",
    },
    Field {
        json: "highlightColourStrength",
        target: Target::HighlightStrength,
        cases: STRENGTHS,
        description: "How strongly the highlights are coloured.",
    },
];

/// The schema as one compact JSON string, properties in [`FIELDS`]' order, `scene` and `plan` required.
/// ASCII only, no double quote or backslash inside a description, about 3 KB.
#[must_use]
pub fn schema_text() -> &'static str {
    static TEXT: OnceLock<String> = OnceLock::new();
    TEXT.get_or_init(|| {
        let mut text = String::from(
            "{\"type\":\"object\",\"title\":\"Answer\",\"additionalProperties\":false,\
             \"required\":[\"scene\",\"plan\"],\"properties\":{",
        );
        for (i, field) in FIELDS.iter().enumerate() {
            if i > 0 {
                text.push(',');
            }
            text.push_str(&format!("\"{}\":{{\"type\":\"string\"", field.json));
            if !field.cases.is_empty() {
                text.push_str(",\"enum\":[");
                for (n, (name, _)) in field.cases.iter().enumerate() {
                    if n > 0 {
                        text.push(',');
                    }
                    text.push_str(&format!("\"{name}\""));
                }
                text.push(']');
            }
            text.push_str(&format!(",\"description\":\"{}\"}}", field.description));
        }
        text.push_str("}}");
        text
    })
}

/// What an answer holds once it is read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parsed {
    /// The steps; a field the model left out is `None`.
    pub steps: AutoSteps,
    /// What the photo shows.
    pub scene: String,
    /// The look the model gives it.
    pub plan: String,
}

/// The compiled schema, built once.
fn validator() -> Result<&'static jsonschema::Validator, String> {
    static VALIDATOR: OnceLock<Result<jsonschema::Validator, String>> = OnceLock::new();
    VALIDATOR
        .get_or_init(|| {
            let schema: Value = serde_json::from_str(schema_text()).map_err(|e| e.to_string())?;
            jsonschema::draft202012::new(&schema).map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Reads the program's `structured_output` (`docs/22` section 6.3): a JSON string is parsed once; every
/// key whose value is `null` and every key that is not in the schema is dropped; the rest is validated
/// against the schema; each name is mapped to its step. The error is the validator's first message,
/// cut to 300 characters.
pub fn parse_answer(output: &Value) -> Result<Parsed, String> {
    let parsed_text;
    let object = match output {
        Value::Object(map) => map,
        Value::String(text) => {
            parsed_text = serde_json::from_str::<Value>(text)
                .map_err(|e| clip(&format!("the answer is not JSON: {e}"), 300))?;
            parsed_text
                .as_object()
                .ok_or_else(|| "the answer is not an object".to_owned())?
        }
        _ => return Err("the answer is not an object".to_owned()),
    };

    let mut kept = Map::new();
    for field in &FIELDS {
        if let Some(value) = object.get(field.json)
            && !value.is_null()
        {
            kept.insert(field.json.to_owned(), value.clone());
        }
    }
    let kept = Value::Object(kept);

    let validator = validator()?;
    if let Some(error) = validator.iter_errors(&kept).next() {
        return Err(clip(&error.to_string(), 300));
    }

    let mut steps = AutoSteps::default();
    let (mut scene, mut plan) = (String::new(), String::new());
    for field in &FIELDS {
        let Some(text) = kept.get(field.json).and_then(Value::as_str) else {
            continue;
        };
        if matches!(field.target, Target::Scene) {
            scene = text.to_owned();
            continue;
        }
        if matches!(field.target, Target::Plan) {
            plan = text.to_owned();
            continue;
        }
        let Some(&(_, code)) = field.cases.iter().find(|(name, _)| *name == text) else {
            // The validator has checked the enum; this cannot happen, but it must not be trusted.
            return Err(clip(&format!("{text:?} is not a case of {}", field.json), 300));
        };
        match field.target {
            Target::Exposure => steps.exposure = Some(code),
            Target::Highlights => steps.highlights = Some(code),
            Target::Shadows => steps.shadows = Some(code),
            Target::Blacks => steps.blacks = Some(code),
            Target::Contrast => steps.contrast = Some(code),
            Target::White => steps.white = Some(code),
            Target::Tint => steps.tint = Some(code),
            Target::Saturation => steps.saturation = Some(code),
            Target::ShadowColor => steps.shadow_color = ShadowColor::from_code(i32::from(code)),
            Target::ShadowStrength => steps.shadow_color_strength = Some(code),
            Target::HighlightColor => {
                steps.highlight_color = HighlightColor::from_code(i32::from(code));
            }
            Target::HighlightStrength => steps.highlight_color_strength = Some(code),
            Target::Scene | Target::Plan => {}
        }
    }
    Ok(Parsed { steps, scene, plan })
}

// ---------------------------------------------------------------------------------------------
// A grading round's answer (docs/35 section 5.3)
// ---------------------------------------------------------------------------------------------

/// The longest `note` of a node (`docs/35` section 2.1).
pub const NOTE_MAX_CHARS: usize = 240;

/// The form of a grading round's answer as one compact JSON string (`docs/35` section 5.3), the default
/// when the caller brings none (AG-07 builds one with the catalogue). The inner graph is checked only as
/// an object with `items` and `links`: the core's own checks run on it afterwards (AG-09). Everything is
/// plain types, required and descriptions, ASCII only and with no double quote or backslash inside a
/// description, so that both programs take it as given. Like Auto's form it asks `done`'s reasons in
/// words, not with `if`/`then`: [`parse_grade`] checks that.
#[must_use]
pub fn grade_schema_text() -> &'static str {
    concat!(
        "{\"type\":\"object\",\"title\":\"GradeAnswer\",\"additionalProperties\":false,",
        "\"required\":[\"look\",\"changed\",\"graph\",\"notes\",\"done\"],\"properties\":{",
        "\"look\":{\"type\":\"string\",\"maxLength\":600,\"description\":\"Your reading of the look of the reference and how this photo will get it, in at most three sentences.\"},",
        "\"changed\":{\"type\":\"string\",\"maxLength\":400,\"description\":\"One sentence on what you changed since the last round, or what the first graph does.\"},",
        "\"graph\":{\"type\":\"object\",\"required\":[\"items\",\"links\"],\"properties\":{",
        "\"items\":{\"type\":\"array\",\"items\":{\"type\":\"object\"}},",
        "\"links\":{\"type\":\"array\",\"items\":{\"type\":\"object\"}}},",
        "\"description\":\"The whole inner graph, never a partial edit: the input and output items, every node with its kind, settings and masks, and every link.\"},",
        "\"notes\":{\"type\":\"object\",\"additionalProperties\":{\"type\":\"string\",\"maxLength\":240},",
        "\"description\":\"One note per node: the node id as text, for example 1, and your reason for the node in at most 240 characters.\"},",
        "\"regions\":{\"type\":\"array\",\"items\":{\"type\":\"object\",\"additionalProperties\":false,",
        "\"required\":[\"name\",\"box\"],\"properties\":{\"name\":{\"type\":\"string\"},",
        "\"box\":{\"type\":\"array\",\"minItems\":4,\"maxItems\":4,\"items\":{\"type\":\"number\",\"minimum\":0,\"maximum\":1}},",
        "\"pair\":{\"type\":\"string\"}}},",
        "\"description\":\"Objects you want measured by box from the next round: left, top, right and bottom as fractions of the picture.\"},",
        "\"done\":{\"type\":\"boolean\",\"description\":\"True when the grade is finished; then reasons must have one line for every flagged row of the tables.\"},",
        "\"reasons\":{\"type\":\"array\",\"items\":{\"type\":\"string\"},",
        "\"description\":\"Why each flagged row stays, when done is true.\"}}}"
    )
}

/// One object the agent wants measured by box (`docs/35` section 5.3).
#[derive(Debug, Clone, PartialEq)]
pub struct GradeRegion {
    /// What it is called.
    pub name: String,
    /// Left, top, right, bottom as fractions of the picture.
    pub bounds: [f64; 4],
    /// The element of the other picture it pairs with, when named.
    pub pair: Option<String>,
}

/// A grading answer that passed its schema and the checks of [`parse_grade`].
#[derive(Debug, Clone, PartialEq)]
pub struct GradeBody {
    /// The agent's reading of the look.
    pub look: String,
    /// What it changed.
    pub changed: String,
    /// The whole inner graph, as the agent wrote it (an object with `items` and `links`).
    pub graph: Value,
    /// A note per node id.
    pub notes: std::collections::BTreeMap<String, String>,
    /// The objects it wants measured.
    pub regions: Vec<GradeRegion>,
    /// Whether the grade is finished.
    pub done: bool,
    /// Why flagged rows stay.
    pub reasons: Vec<String>,
}

/// The most problems [`parse_grade`] lists: enough to repair an answer, short enough to quote.
pub const MAX_PROBLEMS: usize = 10;

fn default_grade_validator() -> Result<&'static jsonschema::Validator, String> {
    static VALIDATOR: OnceLock<Result<jsonschema::Validator, String>> = OnceLock::new();
    VALIDATOR
        .get_or_init(|| compile(grade_schema_text()))
        .as_ref()
        .map_err(Clone::clone)
}

fn compile(text: &str) -> Result<jsonschema::Validator, String> {
    let schema: Value = serde_json::from_str(text).map_err(|e| format!("the schema is not JSON: {e}"))?;
    jsonschema::draft202012::new(&schema).map_err(|e| format!("the schema cannot be used: {e}"))
}

/// Whether `text` is a JSON Schema that can be used to read a grading answer.
pub fn check_grade_schema(text: &str) -> Result<(), String> {
    compile(text).map(|_| ())
}

/// Reads a grading round's `structured_output` against `schema` (the caller's, else
/// [`grade_schema_text`]). A JSON string is parsed once; keys with a `null` value and keys that are not
/// in the form are dropped. On failure the error is the list of problems in plain words, each saying
/// where (`graph.links`) and what, at most [`MAX_PROBLEMS`], so that the repair try can quote them back
/// to the agent.
pub fn parse_grade(output: &Value, schema: Option<&str>) -> Result<GradeBody, Vec<String>> {
    let parsed_text;
    let object = match output {
        Value::Object(map) => map,
        Value::String(text) => {
            parsed_text = serde_json::from_str::<Value>(text)
                .map_err(|e| vec![clip(&format!("the answer is not JSON: {e}"), 300)])?;
            parsed_text
                .as_object()
                .ok_or_else(|| vec!["the answer is not a JSON object".to_owned()])?
        }
        _ => return Err(vec!["the answer is not a JSON object".to_owned()]),
    };
    const KEYS: [&str; 7] = ["look", "changed", "graph", "notes", "regions", "done", "reasons"];
    let kept: Map<String, Value> = object
        .iter()
        .filter(|(k, v)| KEYS.contains(&k.as_str()) && !v.is_null())
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let kept = Value::Object(kept);

    let custom;
    let validator = match schema {
        Some(text) => {
            custom = compile(text).map_err(|e| vec![e])?;
            &custom
        }
        None => default_grade_validator().map_err(|e| vec![e])?,
    };
    let mut problems: Vec<String> = validator
        .iter_errors(&kept)
        .map(|error| {
            let at = error.instance_path().to_string();
            let text = if at.is_empty() {
                error.to_string()
            } else {
                format!("at {}: {error}", at.trim_start_matches('/').replace('/', "."))
            };
            clip(&text, 300)
        })
        .collect();
    problems.truncate(MAX_PROBLEMS);
    if !problems.is_empty() {
        return Err(problems);
    }

    let text_of = |key: &str| kept.get(key).and_then(Value::as_str).unwrap_or("").to_owned();
    let notes: std::collections::BTreeMap<String, String> = kept
        .get("notes")
        .and_then(Value::as_object)
        .map(|n| {
            n.iter()
                .filter_map(|(k, v)| v.as_str().map(|v| (k.clone(), v.to_owned())))
                .collect()
        })
        .unwrap_or_default();
    let regions: Vec<GradeRegion> = kept
        .get("regions")
        .and_then(Value::as_array)
        .map(|rs| {
            rs.iter()
                .filter_map(|r| {
                    let b: Vec<f64> = r.get("box")?.as_array()?.iter().filter_map(Value::as_f64).collect();
                    Some(GradeRegion {
                        name: r.get("name")?.as_str()?.to_owned(),
                        bounds: [*b.first()?, *b.get(1)?, *b.get(2)?, *b.get(3)?],
                        pair: r.get("pair").and_then(Value::as_str).map(str::to_owned),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let reasons: Vec<String> = kept
        .get("reasons")
        .and_then(Value::as_array)
        .map(|rs| rs.iter().filter_map(|r| r.as_str().map(str::to_owned)).collect())
        .unwrap_or_default();
    let done = kept.get("done").and_then(Value::as_bool).unwrap_or(false);

    // What a schema without `if` cannot say.
    let mut more = Vec::new();
    for key in notes.keys() {
        if key.parse::<u32>().is_err() {
            more.push(format!(
                "at notes.{key}: a note is named by a node id as text, such as \"1\""
            ));
        }
        if more.len() >= MAX_PROBLEMS {
            break;
        }
    }
    if done && reasons.iter().all(|r| r.trim().is_empty()) {
        more.push(
            "at reasons: done is true, so reasons needs one line for every flagged row of the tables"
                .to_owned(),
        );
    }
    if !more.is_empty() {
        more.truncate(MAX_PROBLEMS);
        return Err(more);
    }
    Ok(GradeBody {
        look: text_of("look"),
        changed: text_of("changed"),
        graph: kept.get("graph").cloned().unwrap_or(Value::Null),
        notes,
        regions,
        done,
        reasons,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_schema_is_compact_ascii_valid_json_with_the_fields_in_order() {
        let text = schema_text();
        assert!(text.is_ascii());
        assert!(text.len() < 4096, "{} bytes", text.len());
        assert!(!text.contains('\\'));
        let value: Value = serde_json::from_str(text).unwrap();
        assert_eq!(value["required"], json!(["scene", "plan"]));
        assert_eq!(value["additionalProperties"], json!(false));
        // Properties in the table's order: the text has them in that order.
        let mut at = 0;
        for field in &FIELDS {
            let found = text[at..].find(&format!("\"{}\":{{", field.json));
            assert!(found.is_some(), "{} is out of order", field.json);
            at += found.unwrap();
        }
        assert!(jsonschema::draft202012::new(&value).is_ok());
    }

    #[test]
    fn a_full_answer_maps_to_its_steps() {
        let answer = json!({
            "scene": "Harbour in morning light", "plan": "Cool, crisp morning",
            "exposure": "slightlyBrighter", "highlights": "darker", "shadows": "muchBrighter",
            "blacks": "lifted", "contrast": "more", "warmth": "muchCooler", "tint": "moreMagenta",
            "saturation": "less", "shadowColour": "teal", "shadowColourStrength": "medium",
            "highlightColour": "gold", "highlightColourStrength": "strong"
        });
        let parsed = parse_answer(&answer).unwrap();
        assert_eq!(parsed.scene, "Harbour in morning light");
        assert_eq!(
            parsed.steps,
            AutoSteps {
                exposure: Some(1),
                highlights: Some(-1),
                shadows: Some(2),
                blacks: Some(1),
                contrast: Some(1),
                white: Some(-2),
                tint: Some(1),
                saturation: Some(-1),
                shadow_color: Some(ShadowColor::Teal),
                shadow_color_strength: Some(2),
                highlight_color: Some(HighlightColor::Gold),
                highlight_color_strength: Some(3),
            }
        );
    }

    #[test]
    fn nulls_and_unknown_keys_are_dropped_and_a_string_answer_is_parsed() {
        let answer = json!({"scene": "s", "plan": "p", "exposure": null, "note": "extra", "keepers": 1});
        let parsed = parse_answer(&answer).unwrap();
        assert_eq!(parsed.steps, AutoSteps::default());
        let as_text = Value::String(r#"{"scene":"s","plan":"p","contrast":"less"}"#.to_owned());
        assert_eq!(parse_answer(&as_text).unwrap().steps.contrast, Some(-1));
    }

    #[test]
    fn bad_answers_are_refused_with_the_validators_words() {
        for bad in [
            json!({"scene": "s", "plan": "p", "exposure": "muchBrightest"}),
            json!({"scene": "s", "plan": "p", "exposure": 2}),
            json!({"plan": "p"}),
            json!({"scene": "s"}),
            json!({"scene": 5, "plan": "p"}),
            json!([1, 2]),
            Value::String("not json".into()),
        ] {
            let error = parse_answer(&bad).unwrap_err();
            assert!(!error.is_empty() && error.chars().count() <= 300, "{bad}: {error}");
        }
    }

    #[test]
    fn a_strength_without_a_colour_is_ignored_by_the_checked_answer() {
        use ym_core::apple_auto::AdvisorAnswer;
        let answer = json!({
            "scene": format!("{}x", "s".repeat(200)), "plan": "p", "exposure": "keep",
            "shadowColour": "none", "shadowColourStrength": "strong",
            "highlightColourStrength": "subtle"
        });
        let parsed = parse_answer(&answer).unwrap();
        assert_eq!(parsed.steps.shadow_color_strength, Some(3));
        let checked = AdvisorAnswer {
            steps: parsed.steps,
            scene: parsed.scene,
            plan: parsed.plan,
            served_model: None,
        }
        .checked()
        .unwrap();
        assert_eq!(checked.steps.shadow_color_strength, None);
        assert_eq!(checked.steps.highlight_color_strength, None);
        assert_eq!(checked.scene.chars().count(), 80, "scene is cut to 80 characters");
    }

    #[test]
    fn every_case_name_maps_to_its_code_and_back() {
        for field in FIELDS.iter().filter(|f| !f.cases.is_empty()) {
            for (name, code) in field.cases {
                let mut answer = json!({"scene": "s", "plan": "p"});
                answer[field.json] = json!(name);
                let parsed = parse_answer(&answer).unwrap();
                let got = match field.target {
                    Target::Exposure => parsed.steps.exposure,
                    Target::Highlights => parsed.steps.highlights,
                    Target::Shadows => parsed.steps.shadows,
                    Target::Blacks => parsed.steps.blacks,
                    Target::Contrast => parsed.steps.contrast,
                    Target::White => parsed.steps.white,
                    Target::Tint => parsed.steps.tint,
                    Target::Saturation => parsed.steps.saturation,
                    Target::ShadowColor => parsed.steps.shadow_color.map(|c| c.code() as i8),
                    Target::ShadowStrength => parsed.steps.shadow_color_strength,
                    Target::HighlightColor => parsed.steps.highlight_color.map(|c| c.code() as i8),
                    Target::HighlightStrength => parsed.steps.highlight_color_strength,
                    Target::Scene | Target::Plan => unreachable!(),
                };
                assert_eq!(got, Some(*code), "{} {name}", field.json);
            }
        }
    }

    fn grade_answer() -> Value {
        json!({
            "look": "Warm and low.", "changed": "First graph.",
            "graph": {"items": [{"id": "input"}, {"id": "output"}], "links": []},
            "notes": {"1": "why"}, "done": false
        })
    }

    #[test]
    fn the_grade_schema_is_compact_ascii_valid_json() {
        let text = grade_schema_text();
        assert!(text.is_ascii() && !text.contains('\\'), "ASCII, no backslash");
        assert!(text.len() < 4096, "{} bytes", text.len());
        let value: Value = serde_json::from_str(text).unwrap();
        assert_eq!(value["required"], json!(["look", "changed", "graph", "notes", "done"]));
        assert!(jsonschema::draft202012::new(&value).is_ok());
        assert!(!text.contains("\"if\""), "no if/then: Claude Code and agy take plain forms");
        assert!(check_grade_schema(text).is_ok());
        assert!(check_grade_schema("{\"type\":\"nope\"}").is_err());
    }

    #[test]
    fn a_grade_answer_is_read_as_an_object_or_as_json_text() {
        let body = parse_grade(&grade_answer(), None).unwrap();
        assert_eq!(body.look, "Warm and low.");
        assert_eq!(body.graph["items"].as_array().unwrap().len(), 2);
        assert!(!body.done && body.reasons.is_empty() && body.regions.is_empty());
        let as_text = Value::String(grade_answer().to_string());
        assert_eq!(parse_grade(&as_text, None).unwrap(), body);
        // Nulls and keys outside the form are dropped, as Auto's are.
        let mut noisy = grade_answer();
        noisy["regions"] = Value::Null;
        noisy["thoughts"] = json!("hmm");
        assert_eq!(parse_grade(&noisy, None).unwrap(), body);
        assert_eq!(parse_grade(&json!(3), None).unwrap_err(), ["the answer is not a JSON object"]);
        assert!(parse_grade(&Value::String("{".into()), None).unwrap_err()[0].starts_with("the answer is not JSON"));
    }

    #[test]
    fn problems_say_where_and_are_capped() {
        let mut bad = grade_answer();
        bad["graph"] = json!({"items": 3});
        bad["notes"] = json!({"1": 4});
        let problems = parse_grade(&bad, None).unwrap_err();
        assert!(problems.iter().any(|p| p.starts_with("at graph.items:")), "{problems:?}");
        assert!(problems.iter().any(|p| p.starts_with("at graph:") && p.contains("links")), "{problems:?}");
        assert!(problems.iter().any(|p| p.starts_with("at notes.1:")), "{problems:?}");
        let missing = parse_grade(&json!({}), None).unwrap_err();
        assert_eq!(missing.len(), 5, "one per required key: {missing:?}");
        let many = json!({"look": 1, "changed": 1, "graph": 1, "notes": 1, "done": 1, "regions": [1,2,3,4,5,6,7,8,9,10,11,12]});
        assert!(parse_grade(&many, None).unwrap_err().len() <= MAX_PROBLEMS);
    }

    #[test]
    fn done_needs_reasons_and_notes_need_node_ids() {
        let mut done = grade_answer();
        done["done"] = json!(true);
        let problems = parse_grade(&done, None).unwrap_err();
        assert!(problems[0].starts_with("at reasons:"), "{problems:?}");
        done["reasons"] = json!(["  "]);
        assert!(parse_grade(&done, None).is_err(), "a blank line is no reason");
        done["reasons"] = json!(["Row 2 stays: the sky is lifted in the reference too."]);
        assert!(parse_grade(&done, None).unwrap().done);
        let mut named = grade_answer();
        named["notes"] = json!({"Global look": "x"});
        assert!(parse_grade(&named, None).unwrap_err()[0].starts_with("at notes.Global look:"));
        let mut regions = grade_answer();
        regions["regions"] = json!([{"name": "bus", "box": [0.1, 0.2, 0.3, 1.4]}]);
        assert!(parse_grade(&regions, None).is_err(), "a box is inside the picture");
        regions["regions"] = json!([{"name": "bus", "box": [0.1, 0.2, 0.3, 0.4]}]);
        assert_eq!(parse_grade(&regions, None).unwrap().regions[0].bounds, [0.1, 0.2, 0.3, 0.4]);
    }
}
