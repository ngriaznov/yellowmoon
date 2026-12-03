//! `effects.json`: what one step of each control does to a neutral and to skin, measured on the displayed
//! picture.
//!
//! Each control is set to plus and minus a few steps on a corrector placed after the photo's own node, the scene
//! is developed both ways, and the slope is the difference of the two displayed colours over the steps between
//! them (a central difference, so the small curvature of the pipeline cancels to first order).

use anyhow::Result;
use serde_json::{Value, json};
use ym_core::agent_grade::{ControlEffect, Effect, Effects, Lab};
use ym_core::version::PIPELINE_VERSION;

use crate::lab::mean_lab;
use crate::probe::Probe;
use crate::scene;

/// A control the table measures.
pub struct Control {
    /// Where the control is.
    pub control: String,
    /// What one step is.
    pub step: &'static str,
    /// What it does, in a few words.
    pub what: &'static str,
    /// Steps either side of the start the slope is taken over.
    pub reach: f64,
    /// The corrector body for `k` steps from the start.
    pub at: Box<dyn Fn(f64) -> Value>,
}

fn grade(field: &str, v: Value) -> Value {
    json!({ "grade": { field: v } })
}

fn manual(v: f64) -> Value {
    json!({ "kind": "manual", "value": v })
}

/// The controls of the table, in the order they are read.
#[must_use]
pub fn controls() -> Vec<Control> {
    let mut v: Vec<Control> = Vec::new();
    let mut add = |control: &str,
                   step: &'static str,
                   what: &'static str,
                   reach: f64,
                   at: Box<dyn Fn(f64) -> Value>| {
        v.push(Control {
            control: control.to_owned(),
            step,
            what,
            reach,
            at,
        });
    };
    add(
        "trim.exposure_ev",
        "0.1 EV",
        "brightness of the whole range, like opening the lens",
        4.0,
        Box::new(|k| json!({ "trim": { "exposure_ev": 0.1 * k } })),
    );
    add(
        "trim.temperature",
        "10 units",
        "warmer (+) or cooler (-) white balance",
        4.0,
        Box::new(|k| json!({ "trim": { "temperature": 10.0 * k } })),
    );
    add(
        "trim.tint",
        "10 units",
        "magenta (+) or green (-) white balance",
        4.0,
        Box::new(|k| json!({ "trim": { "tint": 10.0 * k } })),
    );
    add(
        "grade.contrast",
        "10 units",
        "steepens the tones about mid grey",
        4.0,
        Box::new(|k| grade("contrast", manual(10.0 * k))),
    );
    add(
        "grade.brightness",
        "10 units",
        "lifts or lowers every tone",
        4.0,
        Box::new(|k| grade("brightness", json!(10.0 * k))),
    );
    add(
        "grade.highlights",
        "10 units",
        "the bright tones only",
        4.0,
        Box::new(|k| grade("highlights", manual(10.0 * k))),
    );
    add(
        "grade.shadows",
        "10 units",
        "the dark tones only",
        4.0,
        Box::new(|k| grade("shadows", manual(10.0 * k))),
    );
    add(
        "grade.white",
        "10 units",
        "where white sits",
        4.0,
        Box::new(|k| grade("white", json!(10.0 * k))),
    );
    add(
        "grade.black",
        "10 units",
        "where black sits",
        4.0,
        Box::new(|k| grade("black", manual(10.0 * k))),
    );
    add(
        "grade.saturation",
        "10 units",
        "strength of every colour",
        4.0,
        Box::new(|k| grade("saturation", manual(10.0 * k))),
    );
    for (name, wheel) in [("shadows", 0), ("midtones", 1), ("highlights", 2)] {
        for (axis, ax) in [("a", 0), ("b", 1)] {
            let what = match axis {
                "a" => "red (+) against cyan (-) in this range",
                _ => "green (+) against blue (-) in this range",
            };
            add(
                &format!("grade.color_balance.{name}.{axis}"),
                "0.1 of radius",
                what,
                4.0,
                Box::new(move |k| {
                    let p = if ax == 0 {
                        json!([0.1 * k, 0.0])
                    } else {
                        json!([0.0, 0.1 * k])
                    };
                    let value = if wheel == 1 {
                        p
                    } else {
                        json!({ "kind": "manual", "point": p })
                    };
                    json!({ "grade": { "color_balance": { name: value } } })
                }),
            );
        }
    }
    for channel in ["red", "green", "blue"] {
        for x in [0.5, 0.28] {
            let what = if x > 0.4 {
                "one channel's output at upper mid tones"
            } else {
                "one channel's output at mid grey"
            };
            add(
                &format!("grade.curve.{channel}@{x}"),
                "+0.01 of output",
                what,
                1.0,
                Box::new(
                    move |k| json!({ "grade": { "curve": { channel: [[0.0, 0.0], [x, x + 0.01 * k], [1.0, 1.0]] } } }),
                ),
            );
        }
    }
    v
}

/// How the effect is read off a colour change: `dv` is the change of (a*, b*) per step, `dl` that of L*, `base`
/// the colour before the step.
///
/// For a neutral (which has no hue of its own) the chroma change is the length of the cast the step adds and
/// the hue change is the hue angle of that cast, or none when the cast is under 0.02. For skin the chroma
/// change is the part of the change along the skin's own hue, and the hue change the part across it, in degrees.
#[must_use]
pub fn effect(base: Lab, dl: f64, dv: (f64, f64), neutral: bool) -> Effect {
    if neutral {
        let c = dv.0.hypot(dv.1);
        let hue = (c >= 0.02).then(|| dv.1.atan2(dv.0).to_degrees().rem_euclid(360.0));
        return Effect {
            dl,
            dc: c,
            dhue: hue,
        };
    }
    let c0 = base.chroma().max(1e-9);
    let (ux, uy) = (base.a / c0, base.b / c0);
    let along = dv.0 * ux + dv.1 * uy;
    let across = -dv.0 * uy + dv.1 * ux;
    Effect {
        dl,
        dc: along,
        dhue: Some((across / c0).to_degrees()),
    }
}

fn round3(x: f64) -> f64 {
    ((x * 1000.0).round() / 1000.0) + 0.0
}

fn rounded(e: Effect) -> Effect {
    Effect {
        dl: round3(e.dl),
        dc: round3(e.dc),
        dhue: e.dhue.map(|h| ((h * 100.0).round() / 100.0) + 0.0),
    }
}

/// The mean colour of the skin patches, and of the neutral, in a picture.
fn regions(p: &golden::image::Rgb16) -> (Lab, Lab) {
    let neutral = mean_lab(&p.data, p.width, scene::region(scene::NEUTRAL));
    let skins: Vec<Lab> = scene::SKIN
        .iter()
        .map(|&i| mean_lab(&p.data, p.width, scene::region(i)))
        .collect();
    let n = skins.len() as f64;
    let skin = Lab {
        l: skins.iter().map(|c| c.l).sum::<f64>() / n,
        a: skins.iter().map(|c| c.a).sum::<f64>() / n,
        b: skins.iter().map(|c| c.b).sum::<f64>() / n,
    };
    (neutral, skin)
}

fn rounded_lab(c: Lab) -> Lab {
    let r = |x: f64| ((x * 100.0).round() / 100.0) + 0.0;
    Lab {
        l: r(c.l),
        a: r(c.a),
        b: r(c.b),
    }
}

/// Measures every control and returns the table.
///
/// # Errors
///
/// When a render fails.
pub fn measure(probe: &mut Probe) -> Result<Effects> {
    let base = probe.render(&[])?;
    let (neutral_base, skin_base) = regions(&base);
    let mut controls_out = Vec::new();
    for c in controls() {
        let plus = probe.render(&[{
            let mut n = (c.at)(c.reach);
            n["kind"] = json!("corrector");
            n
        }])?;
        let minus = probe.render(&[{
            let mut n = (c.at)(-c.reach);
            n["kind"] = json!("corrector");
            n
        }])?;
        let (np, sp) = regions(&plus);
        let (nm, sm) = regions(&minus);
        let steps = 2.0 * c.reach;
        let slope = |p: Lab, m: Lab| {
            (
                (p.l - m.l) / steps,
                ((p.a - m.a) / steps, (p.b - m.b) / steps),
            )
        };
        let (dln, dvn) = slope(np, nm);
        let (dls, dvs) = slope(sp, sm);
        controls_out.push(ControlEffect {
            control: c.control,
            step: c.step.to_owned(),
            neutral: rounded(effect(neutral_base, dln, dvn, true)),
            skin: rounded(effect(skin_base, dls, dvs, false)),
            what: c.what.to_owned(),
        });
    }
    Ok(Effects {
        pipeline_version: PIPELINE_VERSION.to_owned(),
        made_with: "a synthetic scene of 24 flat patches, developed with the default look and no sharpening on the CPU path, \
                    each control measured by a central difference over a few steps either side".to_owned(),
        neutral_base: rounded_lab(neutral_base),
        skin_base: rounded_lab(skin_base),
        controls: controls_out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SKIN: Lab = Lab {
        l: 60.0,
        a: 15.0,
        b: 15.0,
    };

    #[test]
    fn a_neutral_cast_is_its_length_and_its_hue() {
        let e = effect(
            Lab {
                l: 50.0,
                a: 0.0,
                b: 0.0,
            },
            1.0,
            (0.0, 2.0),
            true,
        );
        assert!((e.dc - 2.0).abs() < 1e-12 && (e.dhue.unwrap() - 90.0).abs() < 1e-9 && e.dl == 1.0);
        assert_eq!(
            effect(
                Lab {
                    l: 50.0,
                    a: 0.0,
                    b: 0.0
                },
                0.0,
                (0.01, 0.0),
                true
            )
            .dhue,
            None
        );
    }

    #[test]
    fn skin_chroma_is_along_its_hue_and_hue_is_across() {
        // Skin at 45 degrees: a step along (1,1)/sqrt2 is chroma only.
        let d = 3.0 / 2f64.sqrt();
        let along = effect(SKIN, 0.0, (d, d), false);
        assert!((along.dc - 3.0).abs() < 1e-9 && along.dhue.unwrap().abs() < 1e-9);
        // A step across (counter-clockwise, towards yellow) of 1 unit on chroma 15*sqrt2 is atan(1/21.2) degrees.
        let across = effect(SKIN, 0.0, (-d / 3.0, d / 3.0), false);
        assert!(across.dc.abs() < 1e-9);
        let expect = (1.0 / (15.0 * 2f64.sqrt())).to_degrees();
        assert!((across.dhue.unwrap() - expect).abs() < 1e-9, "{across:?}");
    }

    #[test]
    fn the_control_list_is_the_documented_set() {
        let c = controls();
        assert_eq!(c.len(), 10 + 6 + 6);
        let names: Vec<&str> = c.iter().map(|c| c.control.as_str()).collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len(), "no control twice");
        assert!(names.contains(&"trim.exposure_ev") && names.contains(&"grade.curve.blue@0.28"));
    }

    #[test]
    fn every_control_at_every_end_passes_the_cores_checks() {
        for c in controls() {
            for k in [-c.reach, 0.0, c.reach] {
                let mut n = (c.at)(k);
                n["kind"] = json!("corrector");
                let doc = crate::probe::settings_of(&[n]);
                ym_core::settings::DevelopSettings::from_value(
                    doc,
                    &ym_looks::library::LookId::neutral(),
                )
                .unwrap_or_else(|e| panic!("{} at {k}: {e}", c.control));
            }
        }
    }

    #[test]
    fn rounding_leaves_no_negative_zero() {
        assert_eq!(format!("{}", round3(-0.0001)), "0");
    }
}
