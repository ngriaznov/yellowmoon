//! What the fit does inside objects (`docs/34` section 5.10.5, RG-23) and the calibration of the structure term's constants (section
//! 5.10.4).
//!
//! * [`object_record`] is the per-fit record: the structure term and the object part of the clip term as `Terms::named` gives them, and,
//!   **on the full analysis picture with the object map at full resolution**, per object its size, its brightness slope and colour
//!   move, its skin share, its clipped and crushed shares in the photo and in the fit and its chroma ratio; per fit the skin's hue and
//!   L\* spread ratios, the largest per-object clip change and the neon check of RG-24.
//! * [`bands`] measures the statistics of the structure term on the dev photos under the harmless moves of section 5.10.4, rule 1, and
//!   [`merge_bands`] takes their 98th percentiles. Test tooling; nothing shipped does either.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow};
use serde_json::{Value, json};
use ym_color::refgrade::measure::{PixelScene, Px};
use ym_color::refgrade::objective::Terms;
use ym_color::refgrade::params::{
    HUE_VS_HUE_START, HUE_VS_SAT_START, Params, RGB_START, SATURATION_INDEX,
};
use ym_color::refgrade::search::CandidateRenderer;
use ym_color::refgrade::structure::{STRUCTURE_BANDS, SetNumbers, Structure};
use ym_color::refgrade::{N_PARAMS, SAMPLE_GRID};
use ym_core::pipeline::PhotoSource;
use ym_core::reference_fit::ChainCandidates;
use ym_core::settings::ReferenceGradeNode;
use ym_gpu::queue::CancelToken;

use crate::run::{NODE, RunOpts, add_node_patch, open_core, open_photo, selected};

/// The share of the frame an object needs for the per-object statistics of RG-24's gates (c) and the neon check.
pub const REPORTED_SHARE: f64 = 0.003;
/// The share of the frame skin needs for the skin's two ratios (RG-24 gates (a) and (b)).
pub const SKIN_MIN_SHARE: f64 = 0.01;
/// The neon check lists an object whose chroma ratio over the frame's is above this.
pub const NEON_LINE: f64 = 1.3;

/// The linear-interpolated percentile `q` (0 to 1) of `v`, sorted in place.
fn percentile(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    let pos = (v.len().saturating_sub(1)) as f64 * q;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    v[lo] + (v[hi] - v[lo]) * (pos - lo as f64)
}

/// `p90 - p10` of the Oklab hue of the pixels at `idx`, in degrees, around their circular mean, **unweighted**: the value of RG-23's
/// first rule, still reported (`docs/34` section 5.10.4, rule 3).
fn hue_spread(px: &[Px], idx: &[usize]) -> f64 {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for &i in idx {
        let h = px[i].ok_hue_deg.to_radians();
        s += h.sin();
        c += h.cos();
    }
    let mean = s.atan2(c).to_degrees();
    let mut d: Vec<f64> = idx
        .iter()
        .map(|&i| ym_color::refgrade::measure::wrap_deg(px[i].ok_hue_deg - mean))
        .collect();
    percentile(&mut d, 0.9) - percentile(&mut d, 0.1)
}

/// The weighted quantile `q` (0 to 1) of `d` with weights `w`: the values sorted, the weights summed in that order and divided by their
/// total, and the value read at `q` of that cumulative share, linearly between the two values around it (the value of the first at or
/// below the first share and of the last at or above the last).
fn weighted_percentile(d: &[f64], w: &[f64], q: f64) -> f64 {
    let mut order: Vec<usize> = (0..d.len()).collect();
    order.sort_by(|&a, &b| d[a].total_cmp(&d[b]));
    let total: f64 = w.iter().sum();
    let mut cum = 0.0;
    let mut prev: Option<(f64, f64)> = None;
    for &i in &order {
        cum += w[i];
        let share = cum / total;
        if share >= q {
            return match prev {
                Some((ps, pd)) if share > ps => pd + (d[i] - pd) * (q - ps) / (share - ps),
                _ => d[i],
            };
        }
        prev = Some((share, d[i]));
    }
    order.last().map_or(0.0, |&i| d[i])
}

/// `p90 - p10` of the Oklab hue of the pixels of `px` at `idx`, in degrees, **weighted** by the photo's Oklab chroma `weights[k]` of
/// `idx[k]` and taken around the weighted circular mean (`docs/34` section 5.10.4, rule 3, as agreed by the owner on 2026-11-29).
/// The weights are the photo's for the photo's spread and the fit's alike: near-black pixels, whose hue is noise, count by their
/// colour and not by their number.
fn hue_spread_weighted(px: &[Px], idx: &[usize], weights: &[f64]) -> f64 {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for (k, &i) in idx.iter().enumerate() {
        let h = px[i].ok_hue_deg.to_radians();
        s += weights[k] * h.sin();
        c += weights[k] * h.cos();
    }
    let mean = s.atan2(c).to_degrees();
    let d: Vec<f64> = idx
        .iter()
        .map(|&i| ym_color::refgrade::measure::wrap_deg(px[i].ok_hue_deg - mean))
        .collect();
    weighted_percentile(&d, weights, 0.9) - weighted_percentile(&d, weights, 0.1)
}

/// `p90 - p10` of L\* over the pixels at `idx`.
fn l_spread(px: &[Px], idx: &[usize]) -> f64 {
    let mut l: Vec<f64> = idx.iter().map(|&i| px[i].lab[0]).collect();
    percentile(&mut l, 0.9) - percentile(&mut l, 0.1)
}

fn ratio(a: f64, b: f64) -> Value {
    if b > 1e-9 { json!(a / b) } else { Value::Null }
}

fn set_json(n: &SetNumbers) -> Value {
    json!({ "s": n.s, "s_frame": n.s_frame, "z_abs": n.z_abs, "z_frame_abs": n.z_frame_abs, "z_turn_deg": n.z_turn_deg, "u": n.u, "h_deg": n.h_deg })
}

/// What one object does to the pixels: counts and sums over its pixels.
#[derive(Default, Clone)]
struct Acc {
    n: usize,
    skin: usize,
    hi: [usize; 2],
    lo: [usize; 2],
    chroma: [f64; 2],
}

/// The per-fit record of section 5.10.5: `p0` the photo and `fit` the fit's picture, both on every pixel of the analysis picture,
/// `scene` the photo's scene on the same pixels (with the object map at full resolution), `terms` the fit's terms.
#[must_use]
pub fn object_record(p0: &[Px], fit: &[Px], scene: &PixelScene, terms: &Terms) -> Value {
    let named: serde_json::Map<String, Value> = terms
        .named()
        .into_iter()
        .filter(|(k, _)| matches!(*k, "structure" | "clip_objects" | "clip"))
        .map(|(k, v)| (k.to_owned(), json!(v)))
        .collect();
    let n = p0.len();
    let mut out = json!({ "terms": named });
    // The skin's two ratios, fit over photo (the L* one divided by the frame's), from 1 % of the frame: they do not need an object map.
    if n > 0 {
        let skin: Vec<usize> = (0..n).filter(|&i| scene.skin[i]).collect();
        let all: Vec<usize> = (0..n).collect();
        out["skin"] = if skin.len() as f64 / n as f64 >= SKIN_MIN_SHARE {
            // The photo's Oklab chroma of each skin pixel: the weight of both the photo's and the fit's hue spread.
            let weights: Vec<f64> = skin
                .iter()
                .map(|&i| p0[i].ok[0].hypot(p0[i].ok[1]))
                .collect();
            let (wp, wf) = (
                hue_spread_weighted(p0, &skin, &weights),
                hue_spread_weighted(fit, &skin, &weights),
            );
            let frame_l = ratio(l_spread(fit, &all), l_spread(p0, &all));
            let skin_l = ratio(l_spread(fit, &skin), l_spread(p0, &skin));
            json!({
                "share": skin.len() as f64 / n as f64,
                // The rule reads the weighted ratio; the unweighted one is reported.
                "hue_spread_photo_deg": wp, "hue_spread_fit_deg": wf, "hue_ratio": ratio(wf, wp),
                "hue_spread_photo_unweighted_deg": hue_spread(p0, &skin), "hue_spread_fit_unweighted_deg": hue_spread(fit, &skin),
                "hue_ratio_unweighted": ratio(hue_spread(fit, &skin), hue_spread(p0, &skin)),
                "l_ratio": skin_l, "frame_l_ratio": frame_l,
                "l_ratio_over_frame": match (skin_l.as_f64(), frame_l.as_f64()) { (Some(a), Some(b)) if b > 1e-9 => json!(a / b), _ => Value::Null },
            })
        } else {
            Value::Null
        };
    }
    if scene.object.len() != n || n == 0 {
        out["objects"] = json!(0);
        return out;
    }
    let top = usize::from(scene.object.iter().copied().max().unwrap_or(0));
    let mut acc = vec![Acc::default(); top + 1];
    let mut frame_chroma = [0.0f64; 2];
    for i in 0..n {
        let a = &mut acc[usize::from(scene.object[i])];
        a.n += 1;
        a.skin += usize::from(scene.skin[i]);
        for (k, q) in [&p0[i], &fit[i]].into_iter().enumerate() {
            a.hi[k] += usize::from(q.hi);
            a.lo[k] += usize::from(q.lo25);
            let c = q.ok[0].hypot(q.ok[1]);
            a.chroma[k] += c;
            frame_chroma[k] += c;
        }
    }
    let frame_ratio = frame_chroma[1] / frame_chroma[0].max(1e-12);
    // The brightness slope, colour move and unevenness of every object (the spread set, the full picture).
    let st = Structure::new(p0, scene);
    let stats = st.stats(fit, &STRUCTURE_BANDS);
    let mut objects = Vec::new();
    let (mut worst_clip, mut worst_crush) = ((f64::NEG_INFINITY, 0u16), (f64::NEG_INFINITY, 0u16));
    let mut neon = Vec::new();
    for (id, a) in acc.iter().enumerate().skip(1) {
        if a.n == 0 {
            continue;
        }
        let share = a.n as f64 / n as f64;
        let f = |c: usize| c as f64 / a.n as f64;
        let hi = [f(a.hi[0]), f(a.hi[1])];
        let lo = [f(a.lo[0]), f(a.lo[1])];
        let chroma_over_frame =
            (a.chroma[0] > 0.0).then(|| (a.chroma[1] / a.chroma[0]) / frame_ratio);
        let stat = stats.iter().find(|s| usize::from(s.id) == id);
        if share >= REPORTED_SHARE {
            if hi[1] - hi[0] > worst_clip.0 {
                worst_clip = (hi[1] - hi[0], id as u16);
            }
            if lo[1] - lo[0] > worst_crush.0 {
                worst_crush = (lo[1] - lo[0], id as u16);
            }
            if let Some(r) = chroma_over_frame.filter(|&r| r > NEON_LINE) {
                neon.push(json!({ "id": id, "share": share, "chroma_ratio_over_frame": r }));
            }
        }
        objects.push(json!({
            "id": id, "pixels": a.n, "share": share, "skin_share": a.skin as f64 / a.n as f64,
            "hi_photo": hi[0], "hi_fit": hi[1], "lo_photo": lo[0], "lo_fit": lo[1],
            "chroma_ratio_over_frame": chroma_over_frame,
            "spread": stat.and_then(|s| s.spread.as_ref()).map(set_json),
            "texture": stat.and_then(|s| s.texture.as_ref()).map(set_json),
            "cost": stat.map(|s| s.cost),
        }));
    }
    out["objects"] = json!(objects.len());
    out["per_object"] = json!(objects);
    out["clip_change"] = json!({
        "hi_max": worst_clip.0.is_finite().then_some(worst_clip.0), "hi_object": worst_clip.1,
        "lo_max": worst_crush.0.is_finite().then_some(worst_crush.0), "lo_object": worst_crush.1,
        "min_share": REPORTED_SHARE,
    });
    out["neon"] = json!({ "frame_chroma_ratio": frame_ratio, "line": NEON_LINE, "above": neon });
    out
}

// ---------------------------------------------------------------------------------------------
// The bands (docs/34 section 5.10.4, rule 1)
// ---------------------------------------------------------------------------------------------

/// What `bands` does.
#[derive(Debug, Clone)]
pub struct BandsOpts {
    /// The set, shard, threads and data folder (the references are not used).
    pub run: RunOpts,
    /// A folder to write each photo's full object map to (`<photo>.map`: width and height as `u32`, then the ids as `u16`, little
    /// endian): for a before and after comparison of the map. The scene is made first and timed on its own.
    pub dump_maps: Option<PathBuf>,
}

/// The harmless moves of `docs/34` section 5.10.4, rule 1: (name, exposure shift in stops, the numbers). Each is alone from the identity.
#[must_use]
pub fn harmless_moves() -> Vec<(String, f64, Params)> {
    let mut moves = Vec::new();
    for ev in [-1.0, -0.5, 0.5, 1.0] {
        moves.push((format!("exposure {ev:+}"), ev, [0.0; N_PARAMS]));
    }
    for sign in [-1.0, 1.0] {
        // Saturation +-30 %: 60 % at x = 1.
        let mut x = [0.0; N_PARAMS];
        x[SATURATION_INDEX] = 0.5 * sign;
        moves.push((format!("saturation {:+}", 30.0 * sign), 0.0, x));
    }
    for k in 0..6 {
        for sign in [-1.0, 1.0] {
            // One hue_vs_hue knot +-15 degrees: 30 degrees at x = 1.
            let mut x = [0.0; N_PARAMS];
            x[HUE_VS_HUE_START + k] = 0.5 * sign;
            moves.push((format!("hue_vs_hue[{k}] {:+}", 15.0 * sign), 0.0, x));
            // One hue_vs_sat knot at 1 +- 0.35: 0.7 at x = 1.
            let mut x = [0.0; N_PARAMS];
            x[HUE_VS_SAT_START + k] = 0.5 * sign;
            moves.push((format!("hue_vs_sat[{k}] {:+}", 0.35 * sign), 0.0, x));
        }
    }
    // White balance and tint (RG-23 rework): the same shift at all three knots of a channel's curve (no split tone), 0.1 and 0.2
    // stops. The curve's parameter is the shift in stops itself (`RGB_STOPS_RANGE` is 1).
    for delta in [0.1, 0.2] {
        for (name, red, green, blue) in [
            ("warm", 1.0, 0.0, -1.0),
            ("cool", -1.0, 0.0, 1.0),
            ("green", 0.0, 1.0, 0.0),
            ("magenta", 0.0, -1.0, 0.0),
        ] {
            let mut x = [0.0; N_PARAMS];
            for knot in 0..3 {
                x[RGB_START + knot] = red * delta;
                x[RGB_START + 3 + knot] = green * delta;
                x[RGB_START + 6 + knot] = blue * delta;
            }
            moves.push((format!("{name} {delta}"), 0.0, x));
        }
    }
    moves
}

/// The four statistics of an object under one move (`s`, `z`, `U`, `H`): the larger of the two sets' values of each.
fn dev_of(spread: Option<&SetNumbers>, texture: Option<&SetNumbers>) -> Option<[f64; 4]> {
    let sets: Vec<&SetNumbers> = [spread, texture].into_iter().flatten().collect();
    if sets.is_empty() {
        return None;
    }
    let max = |f: &dyn Fn(&SetNumbers) -> f64| sets.iter().map(|s| f(s)).fold(0.0, f64::max);
    Some([
        max(&|s| s.s_dev()),
        max(&|s| s.z_dev()),
        max(&|s| s.u),
        max(&|s| s.h_deg),
    ])
}

/// Measures every selected photo's statistics under the harmless moves and writes `<out>/<photo>.json` (a photo whose file exists is
/// skipped: the run can be resumed).
///
/// # Errors
///
/// A split that cannot be read, a core that will not open.
pub fn bands(opts: &BandsOpts) -> Result<()> {
    fs::create_dir_all(&opts.run.out)?;
    let photos = selected(&opts.run)?;
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(opts.run.threads.max(1))
        .build_global();
    let app = tempfile::tempdir()?;
    let core = open_core(&opts.run, app.path())?;
    let cancel = CancelToken::new();
    let moves = harmless_moves();
    for (pi, entry) in photos.iter().enumerate() {
        let name = entry.name();
        let file = opts.run.out.join(format!("{name}.json"));
        if file.is_file() {
            continue;
        }
        eprintln!("== {name} [{}/{}]", pi + 1, photos.len());
        let id = open_photo(&core, &entry.raw)?;
        let result = (|| -> Result<Value> {
            let now = core.session.view(id)?.settings;
            core.update_settings(id, &add_node_patch(&now)?)?;
            let src = PhotoSource::from_session(&core.session, id).map_err(|e| anyhow!("{e}"))?;
            let mut scene_of_seconds = None;
            if let Some(dir) = &opts.dump_maps {
                fs::create_dir_all(dir)?;
                let t = std::time::Instant::now();
                let scene = core
                    .renderer
                    .scene_of(&src, &cancel)
                    .map_err(|e| anyhow!("{e}"))?;
                scene_of_seconds = Some(t.elapsed().as_secs_f64());
                let m = &scene.objects;
                let mut bytes = Vec::with_capacity(8 + 2 * m.ids.len());
                bytes.extend_from_slice(&(m.width as u32).to_le_bytes());
                bytes.extend_from_slice(&(m.height as u32).to_le_bytes());
                for id in &m.ids {
                    bytes.extend_from_slice(&id.to_le_bytes());
                }
                fs::write(dir.join(format!("{name}.map")), bytes)?;
            }
            let started = std::time::Instant::now();
            let photo = core
                .renderer
                .reference_fit_photo(&src, NODE, &cancel)
                .map_err(|e| anyhow!("{e}"))?;
            let scene_seconds = started.elapsed().as_secs_f64();
            let base: ReferenceGradeNode = core
                .session
                .view(id)?
                .settings
                .nodes
                .reference_grade(NODE)
                .ok_or_else(|| anyhow!("the node is gone"))?
                .clone();
            let mut cands = ChainCandidates::new(&photo, &base);
            let mut p0 = vec![Px::default(); cands.sample_len()];
            cands
                .render(&[0.0; N_PARAMS], &mut p0)
                .map_err(|_| anyhow!("the photo could not be rendered"))?;
            let st = Structure::new(&p0, &photo.scene);
            let objects = photo.scene.object.iter().copied().max().unwrap_or(0);
            let mut rows: Vec<Value> = Vec::new();
            let mut px = vec![Px::default(); p0.len()];
            for (label, ev, x) in &moves {
                cands
                    .render_shifted(x, *ev, &mut px)
                    .map_err(|_| anyhow!("a move could not be rendered"))?;
                for s in st.stats(&px, &STRUCTURE_BANDS) {
                    if let Some(d) = dev_of(s.spread.as_ref(), s.texture.as_ref()) {
                        rows.push(json!([label, s.id, s.n, d[0], d[1], d[2], d[3]]));
                    }
                }
            }
            Ok(json!({
                "photo": name, "grid": SAMPLE_GRID, "objects": objects,
                "scene_seconds": scene_seconds, "scene_of_seconds": scene_of_seconds, "rows": rows,
            }))
        })();
        core.remove_photos(&[id]);
        match result {
            Ok(v) => fs::write(&file, serde_json::to_string(&v)?)?,
            Err(e) => eprintln!("   FAILED: {e:#}"),
        }
    }
    Ok(())
}

/// The bands from the per-photo files of [`bands`]: each statistic's 98th percentile over every (photo, object, move) of the folders,
/// and what it is made of.
///
/// # Errors
///
/// A folder that cannot be read.
pub fn merge_bands(dirs: &[PathBuf]) -> Result<Value> {
    let mut stats: [Vec<f64>; 4] = Default::default();
    let mut photos = 0usize;
    let mut with_objects = 0usize;
    let mut objects = 0usize;
    let mut seen = std::collections::BTreeSet::new();
    // The same statistics by family of move (the label up to its first space or bracket).
    let mut families: std::collections::BTreeMap<String, [Vec<f64>; 4]> = Default::default();
    for dir in dirs {
        let mut files: Vec<PathBuf> = fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "json"))
            .collect();
        files.sort();
        for f in files {
            let v: Value = serde_json::from_str(&fs::read_to_string(&f)?)?;
            photos += 1;
            let rows = v["rows"].as_array().map_or(&[][..], Vec::as_slice);
            if !rows.is_empty() {
                with_objects += 1;
            }
            for r in rows {
                if let Some(id) = r[1].as_u64() {
                    seen.insert((v["photo"].as_str().unwrap_or("").to_owned(), id));
                }
                let family = r[0]
                    .as_str()
                    .and_then(|l| l.split([' ', '[']).next())
                    .unwrap_or("")
                    .to_owned();
                let fam = families.entry(family).or_default();
                for k in 0..4 {
                    if let Some(x) = r[3 + k].as_f64() {
                        stats[k].push(x);
                        fam[k].push(x);
                    }
                }
            }
        }
    }
    objects += seen.len();
    let names = ["B_s", "B_z", "B_U", "B_H"];
    let mut out = serde_json::Map::new();
    for k in 0..4 {
        let mut v = stats[k].clone();
        out.insert(
            names[k].to_owned(),
            if v.is_empty() {
                Value::Null
            } else {
                json!({
                    "p98": percentile(&mut v, 0.98), "p90": percentile(&mut v, 0.90), "p50": percentile(&mut v, 0.5),
                    "max": v.last().copied(), "values": v.len(),
                })
            },
        );
    }
    let mut by_family = serde_json::Map::new();
    for (name, mut v) in families {
        let mut row = serde_json::Map::new();
        for k in 0..4 {
            if !v[k].is_empty() {
                row.insert(
                    names[k].to_owned(),
                    json!({ "p98": percentile(&mut v[k], 0.98), "p50": percentile(&mut v[k], 0.5), "max": v[k].last().copied() }),
                );
            }
        }
        by_family.insert(name, Value::Object(row));
    }
    out.insert("families".into(), Value::Object(by_family));
    out.insert("photos".into(), json!(photos));
    out.insert("photos_with_objects".into(), json!(with_objects));
    out.insert("objects".into(), json!(objects));
    out.insert("moves".into(), json!(harmless_moves().len()));
    Ok(Value::Object(out))
}

/// Reads the folder `dir` as [`merge_bands`] does and writes `bands.json` there.
///
/// # Errors
///
/// A folder that cannot be read or written.
pub fn write_bands(dirs: &[PathBuf], out: &Path) -> Result<Value> {
    let v = merge_bands(dirs)?;
    fs::write(out, serde_json::to_string_pretty(&v)?)?;
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 64;
    const H: usize = 64;

    fn px(lab: [f64; 3], hi: bool) -> Px {
        Px::new(lab, [lab[1] * 0.004, lab[2] * 0.004], hi, false)
    }

    /// A picture whose object 1 (the left half) is skin of varied lightness and hue, object 2 (the lower right quarter) a saturated patch
    /// and the rest no object.
    fn photo() -> (Vec<Px>, PixelScene) {
        let mut scene = PixelScene::blank(W * H);
        scene.object = vec![0; W * H];
        scene.grid_width = W;
        let mut v = Vec::new();
        for y in 0..H {
            for x in 0..W {
                let i = y * W + x;
                let hue = (35.0 + 10.0 * ((x * 7 + y * 3) % 11) as f64 / 11.0).to_radians();
                let l = 30.0 + 40.0 * (y as f64 / H as f64);
                let (c, id, skin) = if x < W / 2 {
                    (25.0, 1u16, true)
                } else if y >= H / 2 && x >= 3 * W / 4 {
                    (50.0, 2, false)
                } else {
                    (10.0, 0, false)
                };
                scene.object[i] = id;
                scene.skin[i] = skin;
                v.push(px([l, c * hue.cos(), c * hue.sin()], false));
            }
        }
        (v, scene)
    }

    #[test]
    fn a_fit_that_does_nothing_records_ratios_of_one_and_no_clip_change_and_no_neon() {
        let (p0, scene) = photo();
        let rec = object_record(&p0, &p0, &scene, &Terms::default());
        assert_eq!(rec["objects"], 2);
        let skin = &rec["skin"];
        assert_eq!(skin["hue_ratio"], 1.0);
        assert_eq!(skin["l_ratio_over_frame"], 1.0);
        assert!(skin["share"].as_f64().unwrap() > 0.4);
        assert_eq!(rec["clip_change"]["hi_max"], 0.0);
        assert_eq!(rec["neon"]["above"].as_array().unwrap().len(), 0);
        assert_eq!(rec["terms"]["structure"], 0.0);
        // The object's own numbers are the identity's: slope 1, colour move 1, unevenness 0.
        let first = &rec["per_object"][0];
        assert_eq!(first["spread"]["s"], 1.0);
        assert_eq!(first["spread"]["u"], 0.0);
    }

    #[test]
    fn a_fit_that_clips_and_over_saturates_an_object_is_recorded_per_object_and_by_the_neon_check()
    {
        let (p0, scene) = photo();
        let fit: Vec<Px> = p0
            .iter()
            .enumerate()
            .map(|(i, q)| {
                if scene.object[i] == 2 {
                    px([q.lab[0], 1.8 * q.lab[1], 1.8 * q.lab[2]], true)
                } else {
                    *q
                }
            })
            .collect();
        let rec = object_record(&p0, &fit, &scene, &Terms::default());
        assert_eq!(rec["clip_change"]["hi_object"], 2);
        assert!((rec["clip_change"]["hi_max"].as_f64().unwrap() - 1.0).abs() < 1e-12);
        let neon = rec["neon"]["above"].as_array().unwrap();
        assert_eq!(neon.len(), 1);
        assert_eq!(neon[0]["id"], 2);
        assert!(neon[0]["chroma_ratio_over_frame"].as_f64().unwrap() > NEON_LINE);
        // Object 2 is an eighth of the frame.
        let two = rec["per_object"]
            .as_array()
            .unwrap()
            .iter()
            .find(|o| o["id"] == 2)
            .unwrap();
        assert!((two["share"].as_f64().unwrap() - 1.0 / 8.0).abs() < 1e-12);
        assert_eq!(two["hi_photo"], 0.0);
        assert_eq!(two["hi_fit"], 1.0);
    }

    #[test]
    fn the_skins_hue_and_lightness_ratios_follow_the_spreads_of_the_fit() {
        let (p0, scene) = photo();
        // The fit doubles the skin's lightness spread about 50 and turns its hue by an amount that grows with the lightness.
        let fit: Vec<Px> = p0
            .iter()
            .enumerate()
            .map(|(i, q)| {
                if scene.skin[i] {
                    let a = (q.lab[0] - 50.0) * 1.2f64.to_radians();
                    let (s, c) = a.sin_cos();
                    px(
                        [
                            50.0 + 2.0 * (q.lab[0] - 50.0),
                            q.lab[1] * c - q.lab[2] * s,
                            q.lab[1] * s + q.lab[2] * c,
                        ],
                        false,
                    )
                } else {
                    *q
                }
            })
            .collect();
        let rec = object_record(&p0, &fit, &scene, &Terms::default());
        let skin = &rec["skin"];
        assert!(skin["hue_ratio"].as_f64().unwrap() > 2.0, "{skin}");
        assert!(skin["l_ratio"].as_f64().unwrap() > 1.9);
        // Divided by the frame's own L* ratio (the skin is half the frame), the skin's is larger than the frame's.
        assert!(skin["l_ratio_over_frame"].as_f64().unwrap() > 1.0);
        assert!(skin["frame_l_ratio"].as_f64().unwrap() > 1.0);
    }

    #[test]
    fn the_weighted_percentile_reads_the_cumulative_share_as_numpys_interp_does() {
        let d = [3.0, 0.0, 2.0, 1.0];
        let w = [1.0; 4];
        // Shares 0.25, 0.5, 0.75, 1 at 0, 1, 2, 3: q = 0.1 is under the first share (the first value), q = 0.9 is 0.6 of the way from 2 to 3.
        assert_eq!(weighted_percentile(&d, &w, 0.1), 0.0);
        assert!((weighted_percentile(&d, &w, 0.9) - 2.6).abs() < 1e-12);
        // A heavy value takes the share: 0 with weight 8, 10 with weight 1, 20 with weight 1 -> p90 reads between 10 and 20 only at 0.9..1.
        let d = [0.0, 10.0, 20.0];
        let w = [8.0, 1.0, 1.0];
        assert_eq!(weighted_percentile(&d, &w, 0.5), 0.0);
        assert!((weighted_percentile(&d, &w, 0.95) - 15.0).abs() < 1e-12);
    }

    #[test]
    fn near_black_pixels_whose_hue_is_noise_do_not_decide_the_weighted_skin_ratio() {
        let (p0, scene) = photo();
        // A skin region with a third near-black pixels: tiny chroma, in the photo at the skin's own hue.
        let mut dark = 0;
        let p0: Vec<Px> = p0
            .iter()
            .enumerate()
            .map(|(i, q)| {
                if scene.skin[i] && i % 3 == 0 {
                    dark += 1;
                    let h = 40f64.to_radians();
                    px([1.0, 0.05 * h.cos(), 0.05 * h.sin()], false)
                } else {
                    *q
                }
            })
            .collect();
        assert!(dark > 100);
        // The fit gives those pixels any hue (their colour stays as tiny as it was: the hue of a near-black pixel is noise) and leaves
        // the rest.
        let fit: Vec<Px> = p0
            .iter()
            .enumerate()
            .map(|(i, q)| {
                if scene.skin[i] && q.lab[0] < 5.0 {
                    let h = (i as f64 * 2.399).rem_euclid(std::f64::consts::TAU);
                    px([q.lab[0], 0.05 * h.cos(), 0.05 * h.sin()], false)
                } else {
                    *q
                }
            })
            .collect();
        let rec = object_record(&p0, &fit, &scene, &Terms::default());
        let skin = &rec["skin"];
        let (weighted, unweighted) = (
            skin["hue_ratio"].as_f64().unwrap(),
            skin["hue_ratio_unweighted"].as_f64().unwrap(),
        );
        assert!(unweighted > 1.6, "unweighted {unweighted}");
        assert!(weighted < 1.1, "weighted {weighted}");
    }

    #[test]
    fn the_bands_are_the_98th_percentile_of_the_files_values() {
        let dir = tempfile::tempdir().unwrap();
        // 100 rows: s from 0.01 to 1.00, z and U the same scaled; the 98th percentile of 0.01..1.00 (nearest rank, interpolated) is 0.98.
        let rows: Vec<Value> = (1..=100)
            .map(|k| {
                json!([
                    "move",
                    1,
                    50,
                    k as f64 / 100.0,
                    2.0 * k as f64 / 100.0,
                    10.0 * k as f64 / 100.0,
                    20.0 * k as f64 / 100.0
                ])
            })
            .collect();
        std::fs::write(
            dir.path().join("a.json"),
            json!({ "photo": "a", "rows": rows }).to_string(),
        )
        .unwrap();
        let v = merge_bands(&[dir.path().to_path_buf()]).unwrap();
        let near = |x: &Value, want: f64| (x["p98"].as_f64().unwrap() - want).abs() < 0.02;
        assert!(
            near(&v["B_s"], 0.98)
                && near(&v["B_z"], 1.96)
                && near(&v["B_U"], 9.8)
                && near(&v["B_H"], 19.6),
            "{v}"
        );
        assert_eq!(v["objects"], 1);
        assert_eq!(v["B_s"]["values"], 100);
        // 38 harmless moves: 4 exposures, 2 saturations, 12 hue_vs_hue, 12 hue_vs_sat and 8 white balance and tint moves.
        assert_eq!(harmless_moves().len(), 38);
    }
}
