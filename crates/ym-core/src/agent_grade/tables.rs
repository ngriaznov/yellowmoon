//! The two measured tables the grading agent reads each round (`docs/35` section 6.5): what one step of each
//! control does to a neutral and to skin (`effects.json`), and the node hue that gives a displayed hue
//! (`hue_map.json`). `tools/agent-grade/calibrate` makes them; they carry the `PIPELINE_VERSION` they were
//! made at, and a test fails when they are older than the pipeline.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::version::PIPELINE_VERSION;

/// What one step of a control does to a colour, measured on the displayed picture (sRGB, CIELAB, D65).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Effect {
    /// The change of L*.
    pub dl: f64,
    /// The change of chroma, C* = sqrt(a*^2 + b*^2) of the region's mean colour.
    pub dc: f64,
    /// The change of the hue angle in degrees, positive towards yellow and green. For the neutral, which has no
    /// hue of its own, the hue of the cast the step adds; `null` when the step adds none.
    pub dhue: Option<f64>,
}

/// A colour in display CIELAB.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lab {
    /// L*.
    pub l: f64,
    /// a*.
    pub a: f64,
    /// b*.
    pub b: f64,
}

impl Lab {
    /// C*.
    #[must_use]
    pub fn chroma(&self) -> f64 {
        self.a.hypot(self.b)
    }

    /// The hue angle in degrees, 0 to 360.
    #[must_use]
    pub fn hue(&self) -> f64 {
        self.b.atan2(self.a).to_degrees().rem_euclid(360.0)
    }
}

/// One control of the table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControlEffect {
    /// Where the control is: `trim.exposure_ev`, `grade.contrast`, `grade.curve.red@0.5`.
    pub control: String,
    /// What one step is, in words: `0.1 EV`, `10 units`, `0.1 of radius`, `+0.01`.
    pub step: String,
    /// One step on a neutral.
    pub neutral: Effect,
    /// One step on skin.
    pub skin: Effect,
    /// What the control does, in a few words.
    pub what: String,
}

/// `effects.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Effects {
    /// The `PIPELINE_VERSION` the table was made at.
    pub pipeline_version: String,
    /// How it was made, in a sentence.
    pub made_with: String,
    /// The neutral patch before any step.
    pub neutral_base: Lab,
    /// The skin patches (their mean colour) before any step.
    pub skin_base: Lab,
    /// The controls, in the order they are read.
    pub controls: Vec<ControlEffect>,
}

/// `hue_map.json`: a Colour Uniform target's node hue against the displayed hue it gives.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HueMap {
    /// The `PIPELINE_VERSION` the table was made at.
    pub pipeline_version: String,
    /// How it was made, in a sentence.
    pub made_with: String,
    /// The node hues of the table in degrees, increasing from 0 round the circle.
    pub node_hue: Vec<f64>,
    /// The CIELAB hue of the displayed picture for each, in degrees.
    pub display_hue: Vec<f64>,
    /// The displayed chroma of each.
    pub chroma: Vec<f64>,
    /// The displayed L* of each.
    pub lightness: Vec<f64>,
}

/// The two tables as shipped.
#[derive(Debug, Clone, PartialEq)]
pub struct Tables {
    /// What one step does.
    pub effects: Effects,
    /// Displayed hue against node hue.
    pub hue_map: HueMap,
}

/// A table cannot be read.
#[derive(Debug, Error)]
pub enum TablesError {
    /// The JSON does not have the shape of the table.
    #[error("{which} is not a valid table: {why}")]
    Invalid {
        /// The file.
        which: &'static str,
        /// What serde said.
        why: String,
    },
    /// The hue map has columns of different lengths, fewer than three points, or hues out of order.
    #[error("the hue map is not a table of one turn round the circle")]
    HueMap,
}

impl Tables {
    /// The tables built into the program (`data/agent-grade/`).
    ///
    /// # Errors
    ///
    /// [`TablesError`] when a file does not parse (a build error that a test catches).
    pub fn builtin() -> Result<Self, TablesError> {
        Self::parse(super::EFFECTS_JSON, super::HUE_MAP_JSON)
    }

    /// Reads the two files' text.
    ///
    /// # Errors
    ///
    /// [`TablesError`] for a text that is not a table.
    pub fn parse(effects: &str, hue_map: &str) -> Result<Self, TablesError> {
        let effects: Effects = serde_json::from_str(effects).map_err(|e| TablesError::Invalid {
            which: "effects.json",
            why: e.to_string(),
        })?;
        let hue_map: HueMap = serde_json::from_str(hue_map).map_err(|e| TablesError::Invalid {
            which: "hue_map.json",
            why: e.to_string(),
        })?;
        hue_map.check()?;
        Ok(Self { effects, hue_map })
    }

    /// Whether both tables were made at this pipeline version or a later one (`false` for a table of an
    /// earlier pipeline: the renders have changed since, and the numbers may no longer hold).
    #[must_use]
    pub fn is_current(&self) -> bool {
        !version_older(&self.effects.pipeline_version, PIPELINE_VERSION)
            && !version_older(&self.hue_map.pipeline_version, PIPELINE_VERSION)
    }

    /// The text the agent reads each round: "Control strengths and hue map" (`docs/35` section 5.2).
    #[must_use]
    pub fn text(&self) -> String {
        let mut s = String::new();
        let e = &self.effects;
        let _ = writeln!(s, "# Control strengths and hue map\n");
        let _ = writeln!(
            s,
            "Measured at pipeline {} on {}. Every number is the change one step of the control makes to the DISPLAYED picture (sRGB, CIELAB), \
             for a node placed after the global look. Read it before you choose a number; do not guess.\n",
            e.pipeline_version, e.made_with
        );
        let _ = writeln!(
            s,
            "Columns: dL is the change of L*, dC the change of chroma, dhue the change in degrees of the hue angle (positive towards yellow and green). \
             For the neutral, which has no hue of its own, dhue is the hue of the cast the step adds. A dash means the step adds none. \
             The neutral starts at L* {:.0}, chroma {:.1}; skin at L* {:.0}, chroma {:.1}, hue {:.0}. \
             Steps are small-change slopes: a large move is not exactly proportional, and two controls together are roughly additive only for small moves.\n",
            e.neutral_base.l,
            e.neutral_base.chroma(),
            e.skin_base.l,
            e.skin_base.chroma(),
            e.skin_base.hue()
        );
        let _ = writeln!(
            s,
            "| control | one step | neutral dL | dC | dhue | skin dL | dC | dhue | what it does |"
        );
        let _ = writeln!(s, "|---|---|---|---|---|---|---|---|---|");
        for c in &e.controls {
            let _ = writeln!(
                s,
                "| {} | {} | {:+.2} | {:+.2} | {} | {:+.2} | {:+.2} | {} | {} |",
                c.control,
                c.step,
                c.neutral.dl,
                c.neutral.dc,
                hue_cell(c.neutral.dhue),
                c.skin.dl,
                c.skin.dc,
                hue_cell(c.skin.dhue),
                c.what
            );
        }
        let h = &self.hue_map;
        let _ = writeln!(s, "\n## Hue map: displayed hue and node hue\n");
        let _ = writeln!(
            s,
            "The CIELAB hue you measure on a picture is not the node hue that Colour Uniform targets, Colour range centres and colour warp pins use. \
             Never type a measured hue into one of them: find it in this table, between the two nearest rows (a straight line on the angles is close enough), \
             then render, measure and correct once. Measured at pipeline {} on {}; the displayed hue also moves a few degrees with a colour's lightness and chroma.\n",
            h.pipeline_version, h.made_with
        );
        let _ = writeln!(
            s,
            "| node hue | displayed hue | displayed chroma | displayed L* |"
        );
        let _ = writeln!(s, "|---|---|---|---|");
        for i in 0..h.node_hue.len() {
            let _ = writeln!(
                s,
                "| {:.0} | {:.0} | {:.0} | {:.0} |",
                h.node_hue[i], h.display_hue[i], h.chroma[i], h.lightness[i]
            );
        }
        s
    }
}

fn hue_cell(h: Option<f64>) -> String {
    h.map_or_else(|| "-".to_owned(), |v| format!("{v:+.0}"))
}

/// Whether `a` is an earlier version than `b` (both `major.minor.patch`; a text that is not one is older).
#[must_use]
pub fn version_older(a: &str, b: &str) -> bool {
    fn parts(v: &str) -> Option<(u64, u64, u64)> {
        let mut it = v.split('.');
        let p = (
            it.next()?.parse().ok()?,
            it.next()?.parse().ok()?,
            it.next()?.parse().ok()?,
        );
        it.next().is_none().then_some(p)
    }
    match (parts(a), parts(b)) {
        (Some(x), Some(y)) => x < y,
        (None, _) => true,
        (Some(_), None) => false,
    }
}

impl HueMap {
    fn check(&self) -> Result<(), TablesError> {
        let n = self.node_hue.len();
        let ok = n >= 3
            && self.display_hue.len() == n
            && self.chroma.len() == n
            && self.lightness.len() == n
            && self.node_hue.windows(2).all(|w| w[0] < w[1])
            && self.node_hue.iter().all(|h| (0.0..360.0).contains(h));
        if ok { Ok(()) } else { Err(TablesError::HueMap) }
    }

    /// The displayed hue that a node hue gives, by a straight line between the two nearest rows of the table
    /// (round the circle).
    #[must_use]
    pub fn node_to_display(&self, node_hue: f64) -> f64 {
        interpolate(&self.node_hue, &self.display_hue, node_hue)
    }

    /// The node hue to type for a wanted displayed hue.
    #[must_use]
    pub fn display_to_node(&self, display_hue: f64) -> f64 {
        let mut order: Vec<usize> = (0..self.display_hue.len()).collect();
        order.sort_by(|&a, &b| self.display_hue[a].total_cmp(&self.display_hue[b]));
        let xs: Vec<f64> = order.iter().map(|&i| self.display_hue[i]).collect();
        let ys: Vec<f64> = order.iter().map(|&i| self.node_hue[i]).collect();
        interpolate(&xs, &ys, display_hue)
    }
}

/// Piecewise-linear interpolation round the circle: `xs` increase over one turn and `ys` go round once in the
/// same direction (unwrapped along the way).
fn interpolate(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let n = xs.len();
    if n == 0 {
        return x.rem_euclid(360.0);
    }
    let x = x.rem_euclid(360.0);
    let mut un: Vec<f64> = ys.to_vec();
    for i in 1..n {
        while un[i] < un[i - 1] {
            un[i] += 360.0;
        }
    }
    for i in 0..n {
        let x0 = xs[i];
        let (x1, y1) = if i + 1 < n {
            (xs[i + 1], un[i + 1])
        } else {
            (xs[0] + 360.0, un[0] + 360.0)
        };
        let y0 = un[i];
        let xx = if x >= x0 { x } else { x + 360.0 };
        if (x0..=x1).contains(&xx) {
            let t = if x1 > x0 { (xx - x0) / (x1 - x0) } else { 0.0 };
            return (y0 + (y1 - y0) * t).rem_euclid(360.0);
        }
    }
    un[0].rem_euclid(360.0)
}
