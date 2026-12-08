//! The MoGe-2 ViT-S normal runtime against the authors' PyTorch code (`docs/36-relight.md` section 9, the surface-network row;
//! RL-B2).
//!
//! Three sets of fixtures, each skipped with a plain "SKIPPED" line when absent (`YM_REQUIRE_NORMAL=1` makes an absent set a
//! failure; CI sets it):
//!
//! * the small synthetic set committed in `tests/data/normal/` (three 64-px scenes at 48 tokens with the encoder's embedded
//!   tokens, its features and class token, and the outputs): always there, needs the weights;
//! * the oracle set of `training/normal/oracle.py`, fetched by `tools/fetch/normal.sh --fixtures` into
//!   `testdata/normal/oracle-1/` (20 public photos at 512 px, 3600 and 1200 tokens, 1800 on three, stage traces at 150 tokens
//!   on three); `YM_NORMAL_ORACLE_DIR=/path` points at another folder of the same `.npz` files (a partial local set);
//! * the weights `data/models/normal/` (`tools/fetch/normal.sh`).
//!
//! `YM_NORMAL_TOKENS=1200,3600` limits the token counts run on the oracle photos and `YM_NORMAL_PHOTOS=a,b` the photos.
//! The gates are the *starting* values of `docs/36` section 9; they are reported (`--nocapture`) and never loosened here.
//! Run them with `cargo test -p ym-ml --release --test normal -- --nocapture`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use ym_ml::normal::{NormalMaps, NormalNet, WEIGHTS_FILE};

// ---- the gates ------------------------------------------------------------------------------------------------------

/// Mean angle between our normals and the oracle's over the pixels the oracle's mask keeps, in degrees.
const NORMAL_MEAN_DEG: f64 = 0.5;
/// The 99th percentile of the same angles.
const NORMAL_P99_DEG: f64 = 3.0;
/// The focal length, relative.
const FOCAL_REL: f64 = 1e-3;
/// `rho` (the depth over the median depth of the valid pixels): the 99th percentile of the relative difference.
const RHO_REL: f64 = 1e-3;
/// The intersection over union of the two binary masks.
const MASK_IOU: f64 = 0.99;
/// The small fixture's stages, relative RMS.
const EMBEDDED_REL_RMS: f64 = 2e-5;
const FEATURES_REL_RMS: f64 = 5e-4;

// ---- files ------------------------------------------------------------------------------------------------------

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn require() -> bool {
    std::env::var_os("YM_REQUIRE_NORMAL").is_some_and(|v| v != "0" && !v.is_empty())
}

fn skip(msg: &str) {
    assert!(!require(), "{msg}");
    println!("SKIPPED: {msg}");
}

fn weights_dir() -> PathBuf {
    repo().join("data/models/normal")
}

fn oracle_dir() -> PathBuf {
    std::env::var_os("YM_NORMAL_ORACLE_DIR")
        .map_or_else(|| repo().join("testdata/normal/oracle-1"), PathBuf::from)
}

fn model() -> Option<&'static NormalNet> {
    static MODEL: OnceLock<Option<NormalNet>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            if !weights_dir().join(WEIGHTS_FILE).exists() {
                skip(&format!(
                    "no MoGe-2 weights in {} (run tools/fetch/normal.sh)",
                    weights_dir().display()
                ));
                return None;
            }
            Some(NormalNet::load(&weights_dir()).expect("the weights load and match SHA256SUMS"))
        })
        .as_ref()
}

struct Npy {
    shape: Vec<usize>,
    data: Vec<f32>,
}

fn u16_at(b: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([b[at], b[at + 1]]))
}

fn u32_at(b: &[u8], at: usize) -> usize {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as usize
}

/// Reads an uncompressed `.npz` of float32 arrays.
fn read_npz(path: &Path) -> HashMap<String, Npy> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let eocd = (0..=bytes.len() - 22)
        .rev()
        .find(|&i| bytes[i..i + 4] == [0x50, 0x4b, 0x05, 0x06])
        .expect("zip end record");
    let count = u16_at(&bytes, eocd + 10);
    let mut at = u32_at(&bytes, eocd + 16);
    let mut out = HashMap::new();
    for _ in 0..count {
        assert_eq!(
            bytes[at..at + 4],
            [0x50, 0x4b, 0x01, 0x02],
            "zip central header"
        );
        let (method, size) = (u16_at(&bytes, at + 10), u32_at(&bytes, at + 20));
        let (nlen, elen, clen) = (
            u16_at(&bytes, at + 28),
            u16_at(&bytes, at + 30),
            u16_at(&bytes, at + 32),
        );
        let local = u32_at(&bytes, at + 42);
        let name = String::from_utf8(bytes[at + 46..at + 46 + nlen].to_vec()).expect("utf-8 name");
        assert_eq!(method, 0, "{name} is stored, not compressed");
        let (lnlen, lelen) = (u16_at(&bytes, local + 26), u16_at(&bytes, local + 28));
        let body = &bytes[local + 30 + lnlen + lelen..][..size];
        out.insert(name.trim_end_matches(".npy").to_owned(), parse_npy(body));
        at += 46 + nlen + elen + clen;
    }
    out
}

fn parse_npy(b: &[u8]) -> Npy {
    assert_eq!(&b[..6], b"\x93NUMPY", "npy magic");
    let (hlen, start) = if b[6] == 1 {
        (u16_at(b, 8), 10)
    } else {
        (u32_at(b, 8), 12)
    };
    let header = std::str::from_utf8(&b[start..start + hlen]).expect("npy header");
    let descr = header
        .split("'descr':")
        .nth(1)
        .and_then(|s| s.split('\'').nth(1))
        .expect("descr");
    assert_eq!(descr, "<f4", "float32 array");
    assert!(header.contains("'fortran_order': False"), "C order");
    let shape = header
        .split("'shape':")
        .nth(1)
        .and_then(|s| s.split(['(', ')']).nth(1))
        .expect("shape")
        .split(',')
        .filter_map(|t| t.trim().parse().ok())
        .collect();
    let data = b[start + hlen..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Npy { shape, data }
}

/// `(1, C, H, W)` to `[y][x][channel]`.
fn nchw_to_hwc(a: &Npy) -> Vec<f32> {
    assert_eq!(a.shape.len(), 4, "{:?}", a.shape);
    let (c, h, w) = (a.shape[1], a.shape[2], a.shape[3]);
    let mut out = vec![0.0f32; a.data.len()];
    for ch in 0..c {
        for y in 0..h {
            for x in 0..w {
                out[(y * w + x) * c + ch] = a.data[(ch * h + y) * w + x];
            }
        }
    }
    out
}

// ---- measurements ------------------------------------------------------------------------------------------------

fn rel_rms(ours: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(ours.len(), reference.len(), "same number of values");
    let (mut sq, mut r) = (0.0f64, 0.0f64);
    for (&a, &b) in ours.iter().zip(reference) {
        let d = f64::from(a) - f64::from(b);
        sq += d * d;
        r += f64::from(b) * f64::from(b);
    }
    (sq / r.max(1e-30)).sqrt()
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// What a run measures against the oracle at the same token count.
#[derive(Debug, Default, Clone)]
struct Gate {
    mean_deg: f64,
    p99_deg: f64,
    max_deg: f64,
    focal_rel: f64,
    shift_abs: f64,
    rho_p99_rel: f64,
    rho_max_rel: f64,
    mask_iou: f64,
}

/// The oracle's arrays for one run (`prefix` is `t3600_` or empty).
struct Reference<'a> {
    points_raw: &'a [f32],
    normal: &'a [f32],
    mask_prob: &'a [f32],
    scalars: &'a [f32],
}

fn compare(ours: &NormalMaps, want: &Reference<'_>) -> Gate {
    let n = ours.width * ours.height;
    let (focal, shift) = (f64::from(want.scalars[0]), f64::from(want.scalars[1]));
    let valid_ref =
        |i: usize| want.mask_prob[i] > 0.5 && f64::from(want.points_raw[i * 3 + 2]) + shift > 0.0;
    let mut angles = Vec::new();
    for i in 0..n {
        if !valid_ref(i) {
            continue;
        }
        let a = ours.normals[i];
        let b = &want.normal[i * 3..i * 3 + 3];
        let dot = (f64::from(a[0]) * f64::from(b[0])
            + f64::from(a[1]) * f64::from(b[1])
            + f64::from(a[2]) * f64::from(b[2]))
        .clamp(-1.0, 1.0);
        angles.push(dot.acos().to_degrees());
    }
    angles.sort_by(f64::total_cmp);
    let mean = angles.iter().sum::<f64>() / angles.len().max(1) as f64;
    // rho = depth over the lower median of the valid pixels, ours and the oracle's.
    let med = |depth: &dyn Fn(usize) -> f64, valid: &dyn Fn(usize) -> bool| {
        let mut d: Vec<f64> = (0..n).filter(|&i| valid(i)).map(depth).collect();
        d.sort_by(f64::total_cmp);
        d.get((d.len().max(1) - 1) / 2).copied().unwrap_or(1.0)
    };
    let our_depth = |i: usize| ours.depth(i);
    let ref_depth = |i: usize| f64::from(want.points_raw[i * 3 + 2]) + shift;
    let (m_ours, m_ref) = (
        med(&our_depth, &|i| ours.is_valid(i)),
        med(&ref_depth, &valid_ref),
    );
    let mut rho: Vec<f64> = (0..n)
        .filter(|&i| valid_ref(i) && ours.is_valid(i))
        .map(|i| ((our_depth(i) / m_ours) / (ref_depth(i) / m_ref) - 1.0).abs())
        .collect();
    rho.sort_by(f64::total_cmp);
    let (mut inter, mut union) = (0usize, 0usize);
    for i in 0..n {
        let (a, b) = (ours.is_valid(i), valid_ref(i));
        inter += usize::from(a && b);
        union += usize::from(a || b);
    }
    Gate {
        mean_deg: mean,
        p99_deg: percentile(&angles, 0.99),
        max_deg: angles.last().copied().unwrap_or(0.0),
        focal_rel: (ours.focal / focal - 1.0).abs(),
        shift_abs: (ours.shift - shift).abs(),
        rho_p99_rel: percentile(&rho, 0.99),
        rho_max_rel: rho.last().copied().unwrap_or(0.0),
        mask_iou: if union == 0 {
            1.0
        } else {
            inter as f64 / union as f64
        },
    }
}

fn check(name: &str, g: &Gate) {
    println!(
        "{name}: normal mean {:.4} deg, p99 {:.4}, max {:.3}; focal {:.2e} rel; shift {:.2e}; rho p99 {:.2e}, max {:.2e}; mask IoU {:.6}",
        g.mean_deg,
        g.p99_deg,
        g.max_deg,
        g.focal_rel,
        g.shift_abs,
        g.rho_p99_rel,
        g.rho_max_rel,
        g.mask_iou
    );
    assert!(
        g.mean_deg <= NORMAL_MEAN_DEG,
        "{name}: mean angle {}",
        g.mean_deg
    );
    assert!(
        g.p99_deg <= NORMAL_P99_DEG,
        "{name}: p99 angle {}",
        g.p99_deg
    );
    assert!(g.focal_rel <= FOCAL_REL, "{name}: focal {}", g.focal_rel);
    assert!(
        g.rho_p99_rel <= RHO_REL,
        "{name}: rho p99 {}",
        g.rho_p99_rel
    );
    assert!(g.mask_iou >= MASK_IOU, "{name}: mask IoU {}", g.mask_iou);
}

// ---- the small committed set -------------------------------------------------------------------------------------

fn small_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/normal")
}

#[test]
fn the_small_fixtures_match_stage_by_stage() {
    let Some(net) = model() else { return };
    for id in ["meadow", "shore", "street"] {
        let z = read_npz(&small_dir().join(format!("{id}.npz")));
        let pic = &z["picture"];
        let (h, w) = (pic.shape[0], pic.shape[1]);
        let tokens = z["scalars"].data[7] as usize;
        let (maps, trace) = net.infer_traced(&pic.data, w, h, tokens).expect("runs");
        let embedded = rel_rms(&trace.encoder.embedded, &z["embedded"].data);
        let features_want = nchw_to_hwc(&z["features"]);
        let features = rel_rms(&trace.features, &features_want);
        let cls = rel_rms(&trace.encoder.class_token, &z["cls_token"].data);
        println!("{id}: embedded {embedded:.2e}, features {features:.2e}, class token {cls:.2e}");
        assert!(embedded <= EMBEDDED_REL_RMS, "{id}: embedded {embedded}");
        assert!(features <= FEATURES_REL_RMS, "{id}: features {features}");
        assert!(cls <= FEATURES_REL_RMS, "{id}: class token {cls}");
        let want = Reference {
            points_raw: &z["points_raw"].data,
            normal: &z["normal"].data,
            mask_prob: &z["mask_prob"].data,
            scalars: &z["scalars"].data,
        };
        let g = compare(&maps, &want);
        check(id, &g);
    }
}

// ---- the oracle photos ---------------------------------------------------------------------------------------------

fn oracle_files() -> Option<Vec<PathBuf>> {
    let dir = oracle_dir();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "npz"))
        .collect();
    if files.is_empty() {
        skip(&format!(
            "no MoGe-2 oracle fixtures in {} (run tools/fetch/normal.sh --fixtures)",
            dir.display()
        ));
        return None;
    }
    files.sort();
    if let Ok(only) = std::env::var("YM_NORMAL_PHOTOS") {
        let want: Vec<&str> = only.split(',').collect();
        files.retain(|p| {
            p.file_stem()
                .is_some_and(|s| want.contains(&s.to_string_lossy().as_ref()))
        });
    }
    Some(files)
}

fn token_filter() -> Option<Vec<usize>> {
    std::env::var("YM_NORMAL_TOKENS")
        .ok()
        .map(|s| s.split(',').filter_map(|t| t.trim().parse().ok()).collect())
}

/// The token counts a photo's fixture holds.
fn counts(z: &HashMap<String, Npy>) -> Vec<usize> {
    let mut c: Vec<usize> = z
        .keys()
        .filter_map(|k| k.strip_prefix('t')?.strip_suffix("_scalars")?.parse().ok())
        .collect();
    c.sort_unstable();
    c
}

#[test]
fn the_oracle_photos_pass_the_surface_network_gates() {
    let Some(net) = model() else { return };
    let Some(files) = oracle_files() else { return };
    let filter = token_filter();
    let mut worst = Gate {
        mask_iou: 1.0,
        ..Gate::default()
    };
    for file in files {
        let id = file
            .file_stem()
            .expect("stem")
            .to_string_lossy()
            .into_owned();
        let z = read_npz(&file);
        let pic = &z["picture"];
        let (h, w) = (pic.shape[0], pic.shape[1]);
        for t in counts(&z) {
            if filter.as_ref().is_some_and(|f| !f.contains(&t)) {
                continue;
            }
            let started = std::time::Instant::now();
            let maps = net.infer(&pic.data, w, h, t, &|| false).expect("runs");
            let secs = started.elapsed().as_secs_f64();
            let want = Reference {
                points_raw: &z[&format!("t{t}_points_raw")].data,
                normal: &z[&format!("t{t}_normal")].data,
                mask_prob: &z[&format!("t{t}_mask_prob")].data,
                scalars: &z[&format!("t{t}_scalars")].data,
            };
            let g = compare(&maps, &want);
            check(&format!("{id} t{t} ({secs:.1} s)"), &g);
            worst.mean_deg = worst.mean_deg.max(g.mean_deg);
            worst.p99_deg = worst.p99_deg.max(g.p99_deg);
            worst.max_deg = worst.max_deg.max(g.max_deg);
            worst.focal_rel = worst.focal_rel.max(g.focal_rel);
            worst.shift_abs = worst.shift_abs.max(g.shift_abs);
            worst.rho_p99_rel = worst.rho_p99_rel.max(g.rho_p99_rel);
            worst.rho_max_rel = worst.rho_max_rel.max(g.rho_max_rel);
            worst.mask_iou = worst.mask_iou.min(g.mask_iou);
        }
    }
    println!("worst over the set: {worst:?}");
}

/// The stage traces of the photos that have them (`trace_*`, 150 tokens): every stage of ours against the authors'.
#[test]
fn the_traced_photos_match_stage_by_stage() {
    let Some(net) = model() else { return };
    let Some(files) = oracle_files() else { return };
    let mut any = false;
    for file in files {
        let id = file
            .file_stem()
            .expect("stem")
            .to_string_lossy()
            .into_owned();
        let z = read_npz(&file);
        if !z.contains_key("trace_input14") {
            continue;
        }
        any = true;
        let pic = &z["picture"];
        let (h, w) = (pic.shape[0], pic.shape[1]);
        let (_, trace) = net.infer_traced(&pic.data, w, h, 150).expect("runs");
        let report = |what: &str, ours: &[f32], want: &[f32], bound: f64| {
            let r = rel_rms(ours, want);
            println!("{id} {what}: relative RMS {r:.2e}");
            assert!(r <= bound, "{id} {what}: {r}");
        };
        report(
            "input",
            &trace.input,
            &nchw_to_hwc(&z["trace_input14"]),
            1e-5,
        );
        report(
            "embedded",
            &trace.encoder.embedded,
            &z["trace_embedded"].data,
            2e-5,
        );
        for (k, tap) in trace.encoder.taps.iter().enumerate() {
            report(
                &format!("tap_{k}"),
                tap,
                &z[&format!("trace_tap_{k}")].data,
                1e-3,
            );
        }
        report(
            "class token",
            &trace.encoder.class_token,
            &z["trace_cls_token"].data,
            1e-3,
        );
        report(
            "features",
            &trace.features,
            &nchw_to_hwc(&z["trace_features"]),
            1e-3,
        );
        for (k, neck) in trace.neck.iter().enumerate() {
            report(
                &format!("neck_{k}"),
                neck,
                &nchw_to_hwc(&z[&format!("trace_neck_{k}")]),
                1e-4,
            );
        }
        for (k, name) in ["points_head", "normal_head", "mask_head"]
            .iter()
            .enumerate()
        {
            report(
                name,
                &trace.heads[k],
                &nchw_to_hwc(&z[&format!("trace_{name}")]),
                1e-3,
            );
        }
    }
    if !any {
        println!("SKIPPED: the fixtures hold no stage traces");
    }
}

/// The cost of a lower token count: the angle between our normals at 2500, 1800 and 1200 tokens and the oracle's at 3600
/// (reported, not gated; `docs/36` decision 59). Runs on the first `YM_NORMAL_TABLE_PHOTOS` (default 5) photos.
#[test]
fn the_angle_of_lower_token_counts_to_the_default_is_reported() {
    let Some(net) = model() else { return };
    let Some(files) = oracle_files() else { return };
    let limit: usize = std::env::var("YM_NORMAL_TABLE_PHOTOS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let mut sums: HashMap<usize, (f64, f64, usize)> = HashMap::new();
    for file in files.into_iter().take(limit) {
        let z = read_npz(&file);
        let Some(full) = z.get("t3600_normal") else {
            continue;
        };
        let pic = &z["picture"];
        let (h, w) = (pic.shape[0], pic.shape[1]);
        let mask = &z["t3600_mask_prob"].data;
        let shift = f64::from(z["t3600_scalars"].data[1]);
        let pts = &z["t3600_points_raw"].data;
        for t in [2500usize, 1800, 1200] {
            let maps = net.infer(&pic.data, w, h, t, &|| false).expect("runs");
            let mut angles = Vec::new();
            for i in 0..w * h {
                if mask[i] > 0.5 && f64::from(pts[i * 3 + 2]) + shift > 0.0 {
                    let a = maps.normals[i];
                    let b = &full.data[i * 3..i * 3 + 3];
                    let d = (f64::from(a[0]) * f64::from(b[0])
                        + f64::from(a[1]) * f64::from(b[1])
                        + f64::from(a[2]) * f64::from(b[2]))
                    .clamp(-1.0, 1.0);
                    angles.push(d.acos().to_degrees());
                }
            }
            angles.sort_by(f64::total_cmp);
            let mean = angles.iter().sum::<f64>() / angles.len().max(1) as f64;
            let p99 = percentile(&angles, 0.99);
            println!(
                "{} t{t} against t3600: mean {mean:.2} deg, p99 {p99:.1}",
                file.file_stem().expect("stem").to_string_lossy()
            );
            let e = sums.entry(t).or_default();
            *e = (e.0 + mean, e.1 + p99, e.2 + 1);
        }
    }
    for (t, (m, p, n)) in &sums {
        println!(
            "t{t}: mean of means {:.2} deg, mean p99 {:.1} over {n} photos",
            m / *n as f64,
            p / *n as f64
        );
    }
}

fn ranks(v: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..v.len()).collect();
    order.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut r = vec![0.0; v.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j + 1 < order.len() && v[order[j + 1]] == v[order[i]] {
            j += 1;
        }
        for &k in &order[i..=j] {
            r[k] = (i + j) as f64 / 2.0;
        }
        i = j + 1;
    }
    r
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma).powi(2);
        sbb += (y - mb).powi(2);
    }
    sab / (saa * sbb).sqrt().max(1e-300)
}

/// Ordering against the depth map (reported; `docs/36` section 3.2): the Spearman correlation of our depth with Depth Anything
/// V2-Small's map (which is inverse depth, so a strong negative number is agreement) over the pixels the mask keeps.
#[test]
fn the_ordering_against_the_depth_map_is_reported() {
    let Some(net) = model() else { return };
    let depth_dir = repo().join("data/models/depth");
    if !depth_dir.join(ym_ml::depth::WEIGHTS_FILE).exists() {
        skip("no Depth Anything weights (tools/fetch/depth.sh)");
        return;
    }
    let depth = ym_ml::depth::DepthAnything::load(&depth_dir).expect("depth weights");
    let Some(files) = oracle_files() else { return };
    let limit: usize = std::env::var("YM_NORMAL_TABLE_PHOTOS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let mut all = Vec::new();
    for file in files.into_iter().take(limit) {
        let z = read_npz(&file);
        let pic = &z["picture"];
        let (h, w) = (pic.shape[0], pic.shape[1]);
        let maps = net
            .infer(&pic.data, w, h, net.tokens(), &|| false)
            .expect("runs");
        let prepared = ym_ml::depth::prepare_input(&pic.data, w, h).expect("prepared");
        let dm = depth
            .infer(&prepared.data, prepared.width, prepared.height)
            .expect("depth");
        let (mut ours, mut theirs) = (Vec::new(), Vec::new());
        for y in (0..h).step_by(3) {
            for x in (0..w).step_by(3) {
                let i = y * w + x;
                if maps.is_valid(i) {
                    ours.push(maps.depth(i));
                    let (dx, dy) = (x * dm.width / w, y * dm.height / h);
                    theirs.push(f64::from(dm.data[dy * dm.width + dx]));
                }
            }
        }
        if ours.len() < 100 {
            println!("{}: too few valid pixels", file.display());
            continue;
        }
        let rho = pearson(&ranks(&ours), &ranks(&theirs));
        println!(
            "{}: Spearman of our depth against Depth Anything's map {rho:.3} over {} pixels",
            file.file_stem().expect("stem").to_string_lossy(),
            ours.len()
        );
        all.push(rho);
    }
    if !all.is_empty() {
        println!("mean {:.3}", all.iter().sum::<f64>() / all.len() as f64);
        assert!(
            all.iter().all(|r| *r < -0.3),
            "the two maps disagree on order: {all:?}"
        );
    }
}

// ---- determinism ---------------------------------------------------------------------------------------------------

fn bits(m: &NormalMaps) -> Vec<u32> {
    let mut v: Vec<u32> = Vec::new();
    for p in &m.points_raw {
        v.extend(p.iter().map(|x| x.to_bits()));
    }
    for p in &m.normals {
        v.extend(p.iter().map(|x| x.to_bits()));
    }
    v.extend(m.mask_prob.iter().map(|x| x.to_bits()));
    v.push((m.focal as f32).to_bits());
    v.push((m.shift as f32).to_bits());
    v
}

#[test]
fn the_same_bits_on_one_two_and_eight_threads_and_on_a_repeat() {
    let Some(net) = model() else { return };
    // A picture that is no multiple of anything, with tails in every loop: 97 x 71 px, 150 tokens (a 10 x 14 grid).
    let (w, h) = (97usize, 71usize);
    let rgb: Vec<f32> = (0..w * h * 3)
        .map(|i| {
            let (x, y) = ((i / 3) % w, (i / 3) / w);
            let base = (x as f32 / w as f32) * 0.6 + (y as f32 / h as f32) * 0.3;
            (base + 0.1 * ((i % 3) as f32) + 0.05 * (((x * 7 + y * 13) % 11) as f32 / 11.0))
                .clamp(0.0, 1.0)
        })
        .collect();
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        pool.install(|| net.infer(&rgb, w, h, 150, &|| false).expect("runs"))
    };
    let first = bits(&run(1));
    for threads in [2, 8, 3] {
        assert_eq!(bits(&run(threads)), first, "{threads} threads");
    }
    assert_eq!(bits(&run(1)), first, "a repeat");
    println!(
        "the same bits on 1, 2, 3 and 8 threads and on a repeat ({} values)",
        first.len()
    );
}

#[test]
fn a_cancelled_run_stops_and_bad_inputs_are_refused() {
    let Some(net) = model() else { return };
    let rgb = vec![0.5f32; 64 * 48 * 3];
    assert!(matches!(
        net.infer(&rgb, 64, 48, 48, &|| true),
        Err(ym_ml::model::MlError::Cancelled)
    ));
    assert!(net.infer(&rgb[..10], 64, 48, 48, &|| false).is_err());
    assert!(net.infer(&rgb, 8, 48, 48, &|| false).is_err());
    let mut bad = rgb.clone();
    bad[5] = f32::NAN;
    assert!(net.infer(&bad, 64, 48, 48, &|| false).is_err());
}
