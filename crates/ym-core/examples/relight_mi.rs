//! The shading law on real photographs with **the shipped surface** (`docs/36-relight.md` section 9.1, task RL-19). Local and
//! evaluation-only: it reads the MIT Multi-Illumination test split (`tools/fetch/multi-illumination.sh`), writes numbers to a
//! folder, and ships nothing. It is `relight_bench.rs`'s fit (RL-02) with the surface and the light taken from the node itself:
//!
//! * the surface is the app's: `ym_ml::normal` (MoGe-2 at the default 2500 tokens) on the base picture shrunk to 1024 px, the face
//!   prior where a face is found, `SurfacePlanes::from_model`, then the raster pass (`raster_set`, the guided filter with the
//!   picture's LogC4 luma as the guide) at 768 px on the long edge;
//! * the light map is `LightMap::at` of a Directional light on those planes, and the Exposure trim goes through the key: the
//!   oracle (`node_pixel` of a corrector step at +1 EV) is run on a mid grey at 1025 keys and its `log2(out / in)` is the
//!   prediction's shape (the key blends in LogC4, so it departs a little from `L`); the fit scales it by `s` and adds the offset
//!   `a` by least squares, and the worst departure from `L` is printed.
//!
//! ```text
//! cargo run --release -p ym-core --example relight_mi -- --mi DIR --bases FILE --data DIR --out DIR [--scenes a,b]
//! ```
//!
//! `--mi` holds the scenes, `--bases` the base picture of each scene (one path per line, `.../SCENE/dir_N_mip2.jpg`; RL-02's file
//! `bases.txt`, so the pairs are the same), `--data` the data root with `models/normal` and `models/mediapipe`.

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;
use ym_color::display::{CorrectorStep, NodeParams, Trim};
use ym_color::gamut::LinearAwg4;
use ym_color::logc::logc4_encode;
use ym_color::mask::PhotoFrame;
use ym_color::mask_raster::{Area, PlaneJob};
use ym_color::relight::{Directional, Light, LightMap, node_pixel};
use ym_color::relight_face::face_raster;
use ym_color::relight_surface::{PlaneView, SurfaceModel, SurfacePicture, SurfacePlanes};
use ym_core::pipeline::FaceModel;
use ym_ml::normal::NormalNet;
use ym_retouch::face_topology::TRIANGLES;

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

const RENDER_LONG: usize = 768;
const FIT_LONG: usize = 160;
const NET_LONG: usize = 1024;
const AZIMUTHS: usize = 24;
const ELEVATIONS: [f64; 8] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
const SOFTNESS: [f64; 4] = [0.0, 20.0, 50.0, 100.0];
const MIN_VALID: f64 = 400.0;

struct Pic {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}

fn read_jpeg(path: &Path) -> Fallible<Pic> {
    use zune_jpeg::JpegDecoder;
    use zune_jpeg::zune_core::bytestream::ZCursor;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    let bytes = fs::read(path)?;
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut dec = JpegDecoder::new_with_options(ZCursor::new(&bytes), options);
    let rgb = dec
        .decode()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let info = dec.info().ok_or("no JPEG info")?;
    Ok(Pic {
        w: usize::from(info.width),
        h: usize::from(info.height),
        rgb,
    })
}

fn srgb_decode(v: u8) -> f64 {
    let c = f64::from(v) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn luma(p: [f64; 3]) -> f64 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}

fn fit_size(w: usize, h: usize, long: usize) -> (usize, usize) {
    let s = long as f64 / w.max(h) as f64;
    (
        ((w as f64 * s).round() as usize).max(1),
        ((h as f64 * s).round() as usize).max(1),
    )
}

/// Area average, in sRGB codes, to `tw x th` (the network's picture).
fn shrink(p: &Pic, tw: usize, th: usize) -> Vec<u8> {
    let mut out = vec![0u8; tw * th * 3];
    for y in 0..th {
        let (y0, y1) = (
            y * p.h / th,
            ((y + 1) * p.h / th).max(y * p.h / th + 1).min(p.h),
        );
        for x in 0..tw {
            let (x0, x1) = (
                x * p.w / tw,
                ((x + 1) * p.w / tw).max(x * p.w / tw + 1).min(p.w),
            );
            for c in 0..3 {
                let (mut s, mut n) = (0u32, 0u32);
                for yy in y0..y1 {
                    for xx in x0..x1 {
                        s += u32::from(p.rgb[(yy * p.w + xx) * 3 + c]);
                        n += 1;
                    }
                }
                out[(y * tw + x) * 3 + c] = (s / n.max(1)) as u8;
            }
        }
    }
    out
}

/// The mean linear luma of each cell of a `tw x th` grid, and whether any pixel of the cell is clipped.
fn grid_of(p: &Pic, tw: usize, th: usize) -> (Vec<f64>, Vec<bool>) {
    let lut: Vec<f64> = (0..=255u8).map(srgb_decode).collect();
    let mut y_out = vec![0.0; tw * th];
    let mut clip = vec![false; tw * th];
    for y in 0..th {
        let (y0, y1) = (
            y * p.h / th,
            ((y + 1) * p.h / th).max(y * p.h / th + 1).min(p.h),
        );
        for x in 0..tw {
            let (x0, x1) = (
                x * p.w / tw,
                ((x + 1) * p.w / tw).max(x * p.w / tw + 1).min(p.w),
            );
            let (mut s, mut n, mut c) = (0f64, 0f64, false);
            for yy in y0..y1 {
                for xx in x0..x1 {
                    let i = (yy * p.w + xx) * 3;
                    s += luma([
                        lut[usize::from(p.rgb[i])],
                        lut[usize::from(p.rgb[i + 1])],
                        lut[usize::from(p.rgb[i + 2])],
                    ]);
                    n += 1.0;
                    c |= p.rgb[i].max(p.rgb[i + 1]).max(p.rgb[i + 2]) >= 252;
                }
            }
            y_out[y * tw + x] = s / n;
            clip[y * tw + x] = c;
        }
    }
    (y_out, clip)
}

fn probe_boxes(scene: &Path) -> Vec<[f64; 4]> {
    let Ok(text) = fs::read_to_string(scene.join("meta.json")) else {
        return Vec::new();
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return Vec::new();
    };
    ["chrome", "gray"]
        .iter()
        .filter_map(|k| {
            let b = &v[*k]["bounding_box"];
            let (x, y, w, h) = (
                b["x"].as_f64()?,
                b["y"].as_f64()?,
                b["w"].as_f64()?,
                b["h"].as_f64()?,
            );
            let g = 0.06;
            Some([
                (x - g * w) / 4.0,
                (y - g * h) / 4.0,
                (x + w + g * w) / 4.0,
                (y + h + g * h) / 4.0,
            ])
        })
        .collect()
}

// ---- the surface, as the app makes it ---------------------------------------------------------------------

struct Scene {
    name: String,
    base: usize,
    faces: usize,
    net_ms: f64,
    /// `(nx, ny, nz, 1 - sky)` of the refined planes at the render size, per pixel.
    n: Vec<[f32; 4]>,
}

fn make_scene(
    net: &NormalNet,
    faces: Option<&FaceModel>,
    scene_dir: &Path,
    base: usize,
) -> Fallible<Scene> {
    let name = scene_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("?")
        .to_owned();
    let pic = read_jpeg(&scene_dir.join(format!("dir_{base}_mip2.jpg")))?;
    let (nw, nh) = fit_size(pic.w, pic.h, NET_LONG);
    let rgb = shrink(&pic, nw, nh);
    let t = Instant::now();
    let out = net.run(
        &SurfacePicture {
            width: nw,
            height: nh,
            rgb: &rgb,
        },
        &|| false,
    )?;
    let net_ms = t.elapsed().as_secs_f64() * 1000.0;
    let list = match faces {
        Some(f) => f.prior_faces(&rgb, nw, nh, (pic.w, pic.h))?,
        None => Vec::new(),
    };
    let raster = face_raster((out.width, out.height), (nw, nh), &TRIANGLES, &list);
    let planes = SurfacePlanes::from_model(&out, raster.as_ref(), 1)?;
    let (rw, rh) = fit_size(pic.w, pic.h, RENDER_LONG);
    let (yl, _) = grid_of(&pic, rw, rh);
    let guide: Vec<f64> = yl.iter().map(|&l| logc4_encode(l.max(0.0))).collect();
    let set = planes.raster_set(None);
    let whole = Area::whole(rw, rh);
    let pos = move |x: usize, y: usize| {
        Some([(x as f64 + 0.5) / rw as f64, (y as f64 + 0.5) / rh as f64])
    };
    let refined = set.planes(&PlaneJob {
        photo: PhotoFrame::new(rw as f64, rh as f64, 1.0),
        grown: whole,
        frame: whole,
        window: whole,
        position: &pos,
        guide: Some(&guide),
    });
    let view = PlaneView::of_refined(&refined, planes.f_tilde, planes.view().frame);
    let n = (0..rw * rh)
        .map(|i| {
            let v = view.normal(i);
            [
                v[0] as f32,
                v[1] as f32,
                v[2] as f32,
                (1.0 - view.sky_at(i)) as f32,
            ]
        })
        .collect();
    Ok(Scene {
        name,
        base,
        faces: list.len(),
        net_ms,
        n,
    })
}

// ---- the fit ----------------------------------------------------------------------------------------------

struct Target {
    name: String,
    w: Vec<f64>,
    we: Vec<f64>,
    sw: f64,
    swe: f64,
    swee: f64,
    ramp_rmse: f64,
    flat_rmse: f64,
    wx: Vec<f64>,
    wy: Vec<f64>,
    wre: Vec<f64>,
    gram_inv: [[f64; 3]; 3],
}

fn inv3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c = |a: usize, b: usize, c: usize, d: usize| m[a][b] * m[c][d] - m[a][d] * m[c][b];
    let det = m[0][0] * c(1, 1, 2, 2) - m[0][1] * c(1, 0, 2, 2) + m[0][2] * c(1, 0, 2, 1);
    if det.abs() < 1e-12 {
        return None;
    }
    Some([
        [
            c(1, 1, 2, 2) / det,
            -c(0, 1, 2, 2) / det,
            c(0, 1, 1, 2) / det,
        ],
        [
            -c(1, 0, 2, 2) / det,
            c(0, 0, 2, 2) / det,
            -c(0, 0, 1, 2) / det,
        ],
        [
            c(1, 0, 2, 1) / det,
            -c(0, 0, 2, 1) / det,
            c(0, 0, 1, 1) / det,
        ],
    ])
}

fn make_target(name: String, w: Vec<f64>, e: Vec<f64>, fw: usize, fh: usize) -> Option<Target> {
    let sw: f64 = w.iter().sum();
    if sw < MIN_VALID {
        return None;
    }
    let we: Vec<f64> = w.iter().zip(&e).map(|(a, b)| a * b).collect();
    let swe: f64 = we.iter().sum();
    let swee: f64 = we.iter().zip(&e).map(|(a, b)| a * b).sum();
    let flat_rmse = (swee / sw - (swe / sw).powi(2)).max(0.0).sqrt();
    let basis = |i: usize| {
        [
            1.0,
            (i % fw) as f64 / fw as f64,
            (i / fw) as f64 / fh as f64,
        ]
    };
    let (mut gram, mut rhs) = ([[0f64; 3]; 3], [0f64; 3]);
    for i in 0..fw * fh {
        if w[i] == 0.0 {
            continue;
        }
        let b = basis(i);
        for r in 0..3 {
            for c in 0..3 {
                gram[r][c] += w[i] * b[r] * b[c];
            }
            rhs[r] += w[i] * b[r] * e[i];
        }
    }
    let gram_inv = inv3(&gram)?;
    let ramp = [0, 1, 2].map(|r| (0..3).map(|c| gram_inv[r][c] * rhs[c]).sum::<f64>());
    let mut wre = vec![0.0; fw * fh];
    let mut ss = 0.0;
    for i in 0..fw * fh {
        if w[i] > 0.0 {
            let b = basis(i);
            let r = e[i] - (ramp[0] * b[0] + ramp[1] * b[1] + ramp[2] * b[2]);
            wre[i] = w[i] * r;
            ss += w[i] * r * r;
        }
    }
    let wx = (0..fw * fh).map(|i| w[i] * basis(i)[1]).collect();
    let wy = (0..fw * fh).map(|i| w[i] * basis(i)[2]).collect();
    Some(Target {
        name,
        w,
        we,
        sw,
        swe,
        swee,
        ramp_rmse: (ss / sw).sqrt(),
        flat_rmse,
        wx,
        wy,
        wre,
        gram_inv,
    })
}

#[derive(Clone, Copy)]
struct Cand {
    az: f64,
    el: f64,
    soft: f64,
}

fn candidates() -> Vec<Cand> {
    let mut v = Vec::new();
    for &soft in &SOFTNESS {
        for &el in &ELEVATIONS {
            for i in 0..AZIMUTHS {
                v.push(Cand {
                    az: i as f64 * 15.0,
                    el,
                    soft,
                });
            }
        }
    }
    v
}

/// `L` of the node's Directional light over a scene's refined planes, averaged to the fit grid.
fn light_on_fit(
    scene: &Scene,
    table: &[f64],
    c: Cand,
    rw: usize,
    rh: usize,
    fw: usize,
    fh: usize,
    cells: &[(usize, usize, usize, usize)],
) -> Vec<f64> {
    let light = Light::Directional(Directional {
        azimuth_deg: c.az,
        elevation_deg: c.el,
        softness: c.soft,
    });
    // Directional reads no place and no surface point, so no plane view is needed to build the map.
    let map = LightMap::from_handles(&light, [0.0; 3], [0.0; 3]);
    let full: Vec<f64> = scene
        .n
        .iter()
        .map(|p| {
            let n = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
            stops_of(table, map.at(n, [0.0; 3], 1.0 - f64::from(p[3]), None))
        })
        .collect();
    let _ = (rh, fh, fw);
    cells
        .iter()
        .map(|&(x0, x1, y0, y1)| {
            let mut s = 0.0;
            for y in y0..y1 {
                for x in x0..x1 {
                    s += full[y * rw + x];
                }
            }
            s / ((x1 - x0) * (y1 - y0)) as f64
        })
        .collect()
}

struct Fit {
    best: Vec<f64>,
    best20: Vec<f64>,
    with_ramp: Vec<f64>,
    pick: Vec<(f64, f64, f64)>,
    s: Vec<f64>,
}

fn fit_scene(
    scene: &Scene,
    table: &[f64],
    targets: &[Target],
    cands: &[Cand],
    rw: usize,
    rh: usize,
    fw: usize,
    fh: usize,
) -> Fit {
    let cells: Vec<(usize, usize, usize, usize)> = (0..fh)
        .flat_map(|y| (0..fw).map(move |x| (x, y)))
        .map(|(x, y)| {
            let (x0, y0) = (x * rw / fw, y * rh / fh);
            (
                x0,
                ((x + 1) * rw / fw).max(x0 + 1).min(rw),
                y0,
                ((y + 1) * rh / fh).max(y0 + 1).min(rh),
            )
        })
        .collect();
    let nt = targets.len();
    let rows: Vec<Vec<[f64; 3]>> = cands
        .par_iter()
        .map(|&c| {
            let x = light_on_fit(scene, table, c, rw, rh, fw, fh, &cells);
            targets
                .iter()
                .map(|t| {
                    let (mut swx, mut swxx, mut swxe, mut sx, mut sy, mut sre) =
                        (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
                    for i in 0..x.len() {
                        swx += x[i] * t.w[i];
                        swxx += x[i] * x[i] * t.w[i];
                        swxe += x[i] * t.we[i];
                        sx += x[i] * t.wx[i];
                        sy += x[i] * t.wy[i];
                        sre += x[i] * t.wre[i];
                    }
                    let (mx, me) = (swx / t.sw, t.swe / t.sw);
                    let cov = swxe / t.sw - mx * me;
                    let varx = swxx / t.sw - mx * mx;
                    let vare = t.swee / t.sw - me * me;
                    let (res, s) = if varx > 1e-10 {
                        (vare - cov * cov / varx, cov / varx)
                    } else {
                        (vare, 0.0)
                    };
                    let b = [swx, sx, sy];
                    let mut quad = 0.0;
                    for r in 0..3 {
                        for c2 in 0..3 {
                            quad += b[r] * t.gram_inv[r][c2] * b[c2];
                        }
                    }
                    let var_rx = swxx - quad;
                    let ss0 = t.ramp_rmse * t.ramp_rmse * t.sw;
                    let ss = if var_rx > 1e-9 * t.sw {
                        ss0 - sre * sre / var_rx
                    } else {
                        ss0
                    };
                    [res.max(0.0).sqrt(), (ss.max(0.0) / t.sw).sqrt(), s]
                })
                .collect()
        })
        .collect();
    let mut f = Fit {
        best: vec![f64::INFINITY; nt],
        best20: vec![f64::INFINITY; nt],
        with_ramp: vec![f64::INFINITY; nt],
        pick: vec![(0.0, 0.0, 0.0); nt],
        s: vec![0.0; nt],
    };
    for (c, row) in cands.iter().zip(&rows) {
        for t in 0..nt {
            if row[t][0] < f.best[t] {
                f.best[t] = row[t][0];
                f.pick[t] = (c.az, c.el, c.soft);
                f.s[t] = row[t][2];
            }
            if (c.soft - 20.0).abs() < 1e-9 {
                f.best20[t] = f.best20[t].min(row[t][0]);
            }
            f.with_ramp[t] = f.with_ramp[t].min(row[t][1]);
        }
    }
    f
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn quantile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// The oracle's reading of the Exposure trim through the key, on a mid grey: `log2(out / in)` of a corrector step at Exposure +1 EV
/// for the keys `k / 1024`, `k = 0..=1024`. The key blends in LogC4 (`in + kappa (G - in)`), so a half key is not exactly half a stop;
/// the fit uses this table (`s` scales it), and the worst departure from `L` itself is reported.
fn oracle_table() -> Vec<f64> {
    let step = CorrectorStep::new(&NodeParams {
        trim: Trim {
            exposure_ev: 1.0,
            ..Trim::default()
        },
        ..NodeParams::default()
    });
    let v = LinearAwg4([0.18; 3]).to_logc4();
    (0..=1024)
        .map(|k| {
            let l = f64::from(k) / 1024.0;
            (node_pixel(&step, v, None, 1.0, l).to_linear().0[0] / 0.18).log2()
        })
        .collect()
}

/// The table at a light value `l` in 0 to 1, by linear interpolation.
fn stops_of(table: &[f64], l: f64) -> f64 {
    let t = l.clamp(0.0, 1.0) * 1024.0;
    let i = (t as usize).min(1023);
    table[i] + (table[i + 1] - table[i]) * (t - i as f64)
}

fn main() -> Fallible<()> {
    let mut kv = std::collections::BTreeMap::new();
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        kv.insert(
            k.trim_start_matches("--").to_owned(),
            it.next().ok_or("a value is missing")?,
        );
    }
    let get = |k: &str| {
        kv.get(k)
            .map(PathBuf::from)
            .ok_or(format!("--{k} is required"))
    };
    let (mi, bases, data, out) = (get("mi")?, get("bases")?, get("data")?, get("out")?);
    fs::create_dir_all(&out)?;
    let only: Option<Vec<String>> = kv
        .get("scenes")
        .map(|s| s.split(',').map(str::to_owned).collect());
    let net = NormalNet::load(&data.join("models/normal"))?;
    let faces = FaceModel::probe_with(&data, 60);
    eprintln!(
        "face models: {}",
        if faces.is_some() {
            "found"
        } else {
            "missing, no prior"
        }
    );
    let table = oracle_table();
    let worst = (0..=1024)
        .map(|k| (table[k] - k as f64 / 1024.0).abs())
        .fold(0.0, f64::max);
    eprintln!(
        "the oracle's Exposure +1 EV through the key on a grey: log2(out/in) departs from L by at most {worst:.2e} stops (the key blends in LogC4)"
    );
    let mut list: Vec<(PathBuf, usize)> = Vec::new();
    for line in fs::read_to_string(&bases)?
        .lines()
        .filter(|l| !l.trim().is_empty())
    {
        let p = Path::new(line.trim());
        let file = p.file_name().and_then(|f| f.to_str()).unwrap_or("");
        let idx: usize = file
            .trim_start_matches("dir_")
            .split('_')
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or("bad base name")?;
        let scene = mi.join(
            p.parent()
                .and_then(|d| d.file_name())
                .ok_or("bad base path")?,
        );
        let name = scene.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if only.as_ref().is_none_or(|o| o.iter().any(|s| s == name)) {
            list.push((scene, idx));
        }
    }
    let scenes: Vec<Scene> = list
        .iter()
        .map(|(d, b)| {
            let s = make_scene(&net, faces.as_deref(), d, *b)?;
            eprintln!(
                "{}: base dir_{}, surface network {:.0} ms, {} face(s)",
                s.name, s.base, s.net_ms, s.faces
            );
            Ok(s)
        })
        .collect::<Fallible<_>>()?;
    let cands = candidates();
    let mut csv = String::from(
        "scene,target,valid_px,ramp,flat,shipped,shipped_soft20,control,shipped_plus_ramp,az,el,soft,s_ev\n",
    );
    // (ramp, flat, shipped, soft20, control, skill, skill_control, plus_ramp_skill, s)
    let mut all: Vec<[f64; 9]> = Vec::new();
    for (si, (dir, base)) in list.iter().enumerate() {
        let img = read_jpeg(&dir.join(format!("dir_{base}_mip2.jpg")))?;
        let (fw, fh) = fit_size(img.w, img.h, FIT_LONG);
        let (rw, rh) = fit_size(img.w, img.h, RENDER_LONG);
        let n = fw * fh;
        let (yb, clip_b) = grid_of(&img, fw, fh);
        let probes = probe_boxes(dir);
        let mut targets = Vec::new();
        for i in (0..25).filter(|i| i != base) {
            let tp = read_jpeg(&dir.join(format!("dir_{i}_mip2.jpg")))?;
            let (yt, clip_t) = grid_of(&tp, fw, fh);
            let (mut w, mut e) = (vec![0.0; n], vec![0.0; n]);
            for y in 0..fh {
                for x in 0..fw {
                    let k = y * fw + x;
                    let (px, py) = (
                        (x as f64 + 0.5) / fw as f64 * img.w as f64,
                        (y as f64 + 0.5) / fh as f64 * img.h as f64,
                    );
                    let in_probe = probes
                        .iter()
                        .any(|b| px >= b[0] && px <= b[2] && py >= b[1] && py <= b[3]);
                    let border = x < fw / 50 + 1
                        || y < fh / 50 + 1
                        || x + fw / 50 + 1 >= fw
                        || y + fh / 50 + 1 >= fh;
                    if !in_probe
                        && !border
                        && !clip_b[k]
                        && !clip_t[k]
                        && yb[k] > 0.004
                        && yt[k] > 0.004
                    {
                        w[k] = 1.0;
                        e[k] = (yt[k] / yb[k]).log2();
                    }
                }
            }
            if let Some(t) = make_target(format!("dir_{i}"), w, e, fw, fh) {
                targets.push(t);
            }
        }
        if targets.is_empty() {
            eprintln!("{}: no usable pair", scenes[si].name);
            continue;
        }
        let shipped = fit_scene(&scenes[si], &table, &targets, &cands, rw, rh, fw, fh);
        let control = fit_scene(
            &scenes[(si + 1) % scenes.len()],
            &table,
            &targets,
            &cands,
            rw,
            rh,
            fw,
            fh,
        );
        for (ti, t) in targets.iter().enumerate() {
            let skill = 1.0 - shipped.best[ti] / t.ramp_rmse.max(1e-9);
            let skill_c = 1.0 - control.best[ti] / t.ramp_rmse.max(1e-9);
            let plus = 1.0 - shipped.with_ramp[ti] / t.ramp_rmse.max(1e-9);
            all.push([
                t.ramp_rmse,
                t.flat_rmse,
                shipped.best[ti],
                shipped.best20[ti],
                control.best[ti],
                skill,
                skill_c,
                plus,
                shipped.s[ti],
            ]);
            let (az, el, soft) = shipped.pick[ti];
            let _ = writeln!(
                csv,
                "{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{az},{el},{soft},{:.3}",
                scenes[si].name,
                t.name,
                t.sw,
                t.ramp_rmse,
                t.flat_rmse,
                shipped.best[ti],
                shipped.best20[ti],
                control.best[ti],
                shipped.with_ramp[ti],
                shipped.s[ti]
            );
        }
        eprintln!("{}: fitted {} pairs", scenes[si].name, targets.len());
    }
    fs::write(out.join("mi_pairs.csv"), csv)?;
    let col = |k: usize| all.iter().map(|r| r[k]).collect::<Vec<f64>>();
    let m = |k: usize| median(&mut col(k));
    let share = |k: usize| all.iter().filter(|r| r[k] > 0.0).count() as f64 / all.len() as f64;
    let mut abs_s: Vec<f64> = col(8).iter().map(|v| v.abs()).collect();
    let mut net_ms: Vec<f64> = scenes.iter().map(|s| s.net_ms).collect();
    let mut summary = String::new();
    let _ = writeln!(
        summary,
        "RL-19 section 9.1 with the shipped surface: {} scenes, {} pairs",
        scenes.len(),
        all.len()
    );
    let _ = writeln!(
        summary,
        "median RMSE (stops): ramp {:.3}, flat {:.3}, other-scene control {:.3}, shipped surface {:.3} (Softness 20 alone {:.3})",
        m(0),
        m(1),
        m(4),
        m(2),
        m(3)
    );
    let _ = writeln!(
        summary,
        "skill against the ramp, 1 - RMSE/RMSE_ramp per pair: shipped median {:.3} (p25 {:.3}, p75 {:.3}), above 0 on {:.0} % of pairs; control median {:.3}",
        m(5),
        quantile(&mut col(5), 0.25),
        quantile(&mut col(5), 0.75),
        100.0 * share(5),
        m(6)
    );
    let _ = writeln!(
        summary,
        "skill of the medians (1 - {:.3}/{:.3}) = {:.3}",
        m(2),
        m(0),
        1.0 - m(2) / m(0)
    );
    let _ = writeln!(
        summary,
        "skill against flat: median {:.3}; shipped beats flat on {:.0} % of pairs and the control on {:.0} % of pairs",
        median(
            &mut all
                .iter()
                .map(|r| 1.0 - r[2] / r[1].max(1e-9))
                .collect::<Vec<_>>()
        ),
        100.0 * all.iter().filter(|r| r[2] < r[1]).count() as f64 / all.len() as f64,
        100.0 * all.iter().filter(|r| r[2] < r[4]).count() as f64 / all.len() as f64
    );
    let _ = writeln!(summary, "added to the ramp: median skill {:.3}", m(7));
    let _ = writeln!(
        summary,
        "fitted Exposure trim s (EV): median |s| {:.2}, p90 |s| {:.2}",
        median(&mut abs_s),
        quantile(&mut abs_s, 0.9)
    );
    let _ = writeln!(
        summary,
        "surface network per photo (1024 px, 2500 tokens, this machine's load): median {:.0} ms, min {:.0} ms",
        median(&mut net_ms),
        net_ms.iter().copied().fold(f64::INFINITY, f64::min)
    );
    print!("{summary}");
    fs::write(out.join("mi_summary.txt"), summary)?;
    Ok(())
}
