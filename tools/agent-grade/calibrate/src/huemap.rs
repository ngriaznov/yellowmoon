//! `hue_map.json`: the node hue that gives a displayed hue.
//!
//! A Colour Uniform node pulls the colours of the scene towards its target. Its target hue is a hue in the
//! pipeline's chroma plane, not the CIELAB hue of the displayed picture, and the two differ by tens of degrees.
//! The table is made by putting a target at each of 12 node hues and measuring where the pulled colours land on
//! the display.
//!
//! One node pulls only colours within 150 degrees of its target, so a far target is reached by a chain of
//! nodes that start at the seed hue and each move the target up to 60 degrees on. The pulled colours are then
//! all of the scene's colours that changed; their colour is the densest cluster of the changed pixels.

use std::collections::BTreeMap;

use anyhow::{Result, bail};
use golden::image::Rgb16;
use serde_json::{Value, json};
use ym_core::agent_grade::{HueMap, Lab};
use ym_core::version::PIPELINE_VERSION;

use crate::lab::srgb16_to_lab;
use crate::probe::Probe;

/// The node hue of the first node of every chain.
pub const SEED_HUE: f64 = 60.0;
/// The most a chain's target moves between two nodes, in degrees.
pub const HOP_DEG: f64 = 60.0;
/// The target saturation of every node (100 x chroma of the pipeline's plane).
pub const TARGET_SATURATION: f64 = 4.0;
/// The node hues of the table.
pub const NODE_HUES: [f64; 12] = [
    0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0,
];

/// The target hues of the chain that ends at `hue`: the seed, then equal hops of at most [`HOP_DEG`].
#[must_use]
pub fn chain(hue: f64) -> Vec<f64> {
    let d = (hue - SEED_HUE + 180.0).rem_euclid(360.0) - 180.0;
    let hops = (d.abs() / HOP_DEG).ceil() as usize;
    let mut out = vec![SEED_HUE];
    for k in 1..=hops {
        out.push((SEED_HUE + d * k as f64 / hops as f64).rem_euclid(360.0));
    }
    out
}

/// The nodes of a chain: Colour Uniform nodes that pull the hue, the lightness and the chroma completely.
#[must_use]
pub fn nodes(hue: f64) -> Vec<Value> {
    chain(hue)
        .into_iter()
        .map(|h| {
            json!({
                "kind": "color_uniform",
                "target": { "hue_deg": h, "lightness_ev": 0, "saturation": TARGET_SATURATION },
                "compress": { "hue": 100, "lightness": 100, "saturation": 100 }
            })
        })
        .collect()
}

/// The colour the changed pixels were pulled to: among the pixels that differ from `base` by more than 6 in
/// CIELAB and have a chroma of at least 5, the densest 2-unit bin of (a*, b*), and the mean colour of the
/// pixels within 5 units of that bin's centre. `None` when no pixel qualifies.
#[must_use]
pub fn cluster(base: &Rgb16, picture: &Rgb16) -> Option<Lab> {
    let mut selected: Vec<Lab> = Vec::new();
    for (b, p) in base.data.chunks_exact(3).zip(picture.data.chunks_exact(3)) {
        let (lb, lp) = (
            srgb16_to_lab([b[0], b[1], b[2]]),
            srgb16_to_lab([p[0], p[1], p[2]]),
        );
        let de = ((lb.l - lp.l).powi(2) + (lb.a - lp.a).powi(2) + (lb.b - lp.b).powi(2)).sqrt();
        if de > 6.0 && lp.chroma() >= 5.0 {
            selected.push(lp);
        }
    }
    densest(&selected)
}

/// The densest 2-unit bin of (a*, b*) of `colours` and the mean of those within 5 units of its centre.
#[must_use]
pub fn densest(colours: &[Lab]) -> Option<Lab> {
    let mut bins: BTreeMap<(i64, i64), usize> = BTreeMap::new();
    for c in colours {
        *bins
            .entry(((c.a / 2.0).floor() as i64, (c.b / 2.0).floor() as i64))
            .or_insert(0) += 1;
    }
    let mut best: Option<((i64, i64), usize)> = None;
    for (&k, &n) in &bins {
        if best.is_none_or(|(_, m)| n > m) {
            best = Some((k, n));
        }
    }
    let ((ba, bb), _) = best?;
    let (ca, cb) = (ba as f64 * 2.0 + 1.0, bb as f64 * 2.0 + 1.0);
    let near: Vec<&Lab> = colours
        .iter()
        .filter(|c| (c.a - ca).hypot(c.b - cb) <= 5.0)
        .collect();
    let n = near.len() as f64;
    Some(Lab {
        l: near.iter().map(|c| c.l).sum::<f64>() / n,
        a: near.iter().map(|c| c.a).sum::<f64>() / n,
        b: near.iter().map(|c| c.b).sum::<f64>() / n,
    })
}

fn r2(x: f64) -> f64 {
    ((x * 100.0).round() / 100.0) + 0.0
}

/// Measures the table.
///
/// # Errors
///
/// When a render fails, a chain moves no pixel, or the displayed hues do not go once round the circle in the
/// direction of the node hues (the table could not be turned back).
pub fn measure(probe: &mut Probe) -> Result<HueMap> {
    let base = probe.render(&[])?;
    let mut map = HueMap {
        pipeline_version: PIPELINE_VERSION.to_owned(),
        made_with: "a synthetic scene of 24 flat patches, a chain of Colour Uniform nodes with target saturation 4 and all three \
                    compressions at 100, developed with the default look on the CPU path"
            .to_owned(),
        node_hue: Vec::new(),
        display_hue: Vec::new(),
        chroma: Vec::new(),
        lightness: Vec::new(),
    };
    for hue in NODE_HUES {
        let picture = probe.render(&nodes(hue))?;
        let Some(c) = cluster(&base, &picture) else {
            bail!("node hue {hue}: no pixel moved")
        };
        map.node_hue.push(hue);
        map.display_hue.push(r2(c.hue()));
        map.chroma.push(r2(c.chroma()));
        map.lightness.push(r2(c.l));
    }
    if !goes_round_once(&map.display_hue) {
        bail!(
            "the displayed hues {:?} do not go once round the circle",
            map.display_hue
        );
    }
    Ok(map)
}

/// Whether the hues, taken in order, advance (counter-clockwise) and complete one turn: the steps between
/// neighbours, round the end, are all between 0 and 180 degrees and add up to 360.
#[must_use]
pub fn goes_round_once(hues: &[f64]) -> bool {
    let n = hues.len();
    if n < 3 {
        return false;
    }
    let steps: Vec<f64> = (0..n)
        .map(|i| (hues[(i + 1) % n] - hues[i]).rem_euclid(360.0))
        .collect();
    steps.iter().all(|&s| s > 0.0 && s < 180.0) && (steps.iter().sum::<f64>() - 360.0).abs() < 1e-6
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chain_hops_from_the_seed_by_at_most_60_degrees() {
        assert_eq!(chain(60.0), vec![60.0]);
        assert_eq!(chain(90.0), vec![60.0, 90.0]);
        assert_eq!(chain(120.0), vec![60.0, 120.0]);
        assert_eq!(chain(150.0), vec![60.0, 105.0, 150.0]);
        // The short way round: 330 is 90 degrees back from 60 ... (330 - 60 = 270, which is -90).
        assert_eq!(chain(330.0), vec![60.0, 15.0, 330.0]);
        for h in NODE_HUES {
            let c = chain(h);
            assert!(
                c.windows(2)
                    .all(|w| ((w[1] - w[0] + 180.0).rem_euclid(360.0) - 180.0).abs()
                        <= HOP_DEG + 1e-9),
                "{h}: {c:?}"
            );
            assert!(
                (c.last().unwrap() - h).rem_euclid(360.0) < 1e-9
                    || (h - c.last().unwrap()).rem_euclid(360.0) < 1e-9
            );
        }
    }

    #[test]
    fn a_node_is_a_full_pull_to_the_target() {
        let n = nodes(0.0);
        // The seed, then one hop of 60 degrees back to 0.
        assert_eq!(n.len(), 2);
        assert_eq!(n[0]["target"]["hue_deg"], json!(60.0));
        assert_eq!(n[1]["target"]["hue_deg"], json!(0.0));
        assert_eq!(
            n[0]["compress"],
            json!({ "hue": 100, "lightness": 100, "saturation": 100 })
        );
        let doc = crate::probe::settings_of(&n);
        ym_core::settings::DevelopSettings::from_value(doc, &ym_looks::library::LookId::neutral())
            .unwrap();
    }

    #[test]
    fn the_cluster_is_the_densest_bin_not_the_mean() {
        let mut v = vec![
            Lab {
                l: 50.0,
                a: 20.0,
                b: 10.0
            };
            50
        ];
        v.extend((0..10).map(|i| Lab {
            l: 70.0,
            a: -30.0 + f64::from(i) * 8.0,
            b: 40.0,
        }));
        let c = densest(&v).unwrap();
        assert!(
            (c.a - 20.0).abs() < 1e-9 && (c.b - 10.0).abs() < 1e-9 && (c.l - 50.0).abs() < 1e-9,
            "{c:?}"
        );
        assert!(densest(&[]).is_none());
    }

    #[test]
    fn only_changed_coloured_pixels_count() {
        // Four pixels: unchanged grey, changed but grey, changed and coloured (x2).
        let grey = [30000, 30000, 30000];
        let red = [60000, 20000, 20000];
        let base = Rgb16 {
            width: 4,
            height: 1,
            data: [grey, grey, grey, grey].concat(),
        };
        let pic = Rgb16 {
            width: 4,
            height: 1,
            data: [grey, [50000; 3], red, red].concat(),
        };
        let c = cluster(&base, &pic).unwrap();
        assert!((c.hue() - srgb16_to_lab(red).hue()).abs() < 1e-9);
        assert!(cluster(&base, &base).is_none());
    }

    #[test]
    fn a_table_goes_round_once_or_it_is_refused() {
        assert!(goes_round_once(&[10.0, 100.0, 200.0, 300.0]));
        assert!(goes_round_once(&[350.0, 80.0, 170.0, 260.0]));
        assert!(!goes_round_once(&[10.0, 100.0, 90.0, 300.0]));
        assert!(!goes_round_once(&[10.0, 20.0]));
    }
}
