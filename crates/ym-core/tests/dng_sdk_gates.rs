//! G3 and G14 of `docs/38-dng-input.md`: the matrix route against Adobe's own rendering of the same file.
//!
//! The DNG SDK's `dng_validate` (a CI test tool; `tools/dng/build_dng_validate.sh`; its source and binary are
//! never committed or shipped) renders a synthetic linear DNG to sRGB. We render the same camera values through
//! `M_route` to linear sRGB primaries and compare in CIELAB (D65) with CIEDE2000. The files carry synthetic
//! matrices, a flat tone curve and no black render, so the SDK's rendering is the colour mapping alone.
//!
//! * G3: three planes, with and without `ForwardMatrix`: median CIEDE2000 of the neutral ramp under 0.5.
//! * G14: four planes (`ColorMatrix` only, then with `ForwardMatrix`): the same number.
//!
//! The coloured patches are reported, not gated. The tests skip with a message when `dng_validate` is not found
//! (`YM_DNG_VALIDATE`, or `testdata/dng_sdk/dng_validate`); `YM_REQUIRE_EXTERNAL_TOOLS` turns the skip into a
//! failure.

use std::path::{Path, PathBuf};
use std::process::Command;

use ym_color::consts::linalg::Mat3;
use ym_color::deltae::{d65_white_xyz, delta_e_2000, xyz_to_lab};
use ym_color::dng_matrix::{D50_XYZ, DngColorInput, MatrixRoute};

const CM_D65: [f64; 9] = [0.98, -0.30, -0.12, -0.43, 1.21, 0.24, -0.04, 0.13, 0.51];
const CM_A: [f64; 9] = [1.16, -0.60, 0.04, -0.33, 1.06, 0.31, 0.00, 0.05, 0.61];
const FM_A: [f64; 9] = [0.70, 0.18, 0.09, 0.30, 0.78, -0.08, 0.03, -0.30, 1.10];
const FM_D65: [f64; 9] = [0.66, 0.20, 0.12, 0.28, 0.80, -0.08, 0.02, -0.25, 1.05];
/// XYZ (D65) to linear sRGB (IEC 61966-2-1).
const XYZ_TO_SRGB: Mat3 = [
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
];

fn validate_tool() -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut candidates = Vec::new();
    if let Some(p) = std::env::var_os("YM_DNG_VALIDATE") {
        candidates.push(PathBuf::from(p));
    }
    candidates.push(root.join("testdata/dng_sdk/dng_validate"));
    candidates.push(root.join("testdata/dng_sdk/build/dng_validate"));
    let found = candidates.into_iter().find(|p| p.is_file());
    if found.is_none() {
        assert!(
            std::env::var_os("YM_REQUIRE_EXTERNAL_TOOLS").is_none(),
            "dng_validate is required but missing"
        );
        eprintln!(
            "SKIPPED: dng_validate not found (tools/dng/build_dng_validate.sh, or YM_DNG_VALIDATE)"
        );
    }
    found
}

// ---- a minimal little-endian TIFF writer ----------------------------------------------------------

struct Entry {
    tag: u16,
    ty: u16,
    count: u32,
    data: Vec<u8>,
}

fn shorts(tag: u16, v: &[u16]) -> Entry {
    Entry {
        tag,
        ty: 3,
        count: v.len() as u32,
        data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}
fn longs(tag: u16, v: &[u32]) -> Entry {
    Entry {
        tag,
        ty: 4,
        count: v.len() as u32,
        data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}
fn bytes(tag: u16, v: &[u8]) -> Entry {
    Entry {
        tag,
        ty: 1,
        count: v.len() as u32,
        data: v.to_vec(),
    }
}
fn ascii(tag: u16, s: &str) -> Entry {
    let mut d = s.as_bytes().to_vec();
    d.push(0);
    Entry {
        tag,
        ty: 2,
        count: d.len() as u32,
        data: d,
    }
}
fn srationals(tag: u16, v: &[f64]) -> Entry {
    Entry {
        tag,
        ty: 10,
        count: v.len() as u32,
        data: v
            .iter()
            .flat_map(|x| {
                let mut b = ((x * 1e6).round() as i32).to_le_bytes().to_vec();
                b.extend(1_000_000i32.to_le_bytes());
                b
            })
            .collect(),
    }
}
fn rationals(tag: u16, v: &[f64]) -> Entry {
    Entry {
        tag,
        ty: 5,
        count: v.len() as u32,
        data: v
            .iter()
            .flat_map(|x| {
                let mut b = ((x * 1e6).round() as u32).to_le_bytes().to_vec();
                b.extend(1_000_000u32.to_le_bytes());
                b
            })
            .collect(),
    }
}
fn floats(tag: u16, v: &[f32]) -> Entry {
    Entry {
        tag,
        ty: 11,
        count: v.len() as u32,
        data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}

fn tiff(mut entries: Vec<Entry>, pixels: &[u8]) -> Vec<u8> {
    entries.push(longs(273, &[0]));
    entries.push(longs(279, &[pixels.len() as u32]));
    entries.sort_by_key(|e| e.tag);
    let ifd_len = 2 + 12 * entries.len() + 4;
    let px_off = 8 + ifd_len;
    let mut extra: Vec<u8> = Vec::new();
    let mut extra_base = px_off + pixels.len();
    let mut ifd = (entries.len() as u16).to_le_bytes().to_vec();
    for e in &entries {
        ifd.extend(e.tag.to_le_bytes());
        ifd.extend(e.ty.to_le_bytes());
        ifd.extend(e.count.to_le_bytes());
        let data = if e.tag == 273 {
            (px_off as u32).to_le_bytes().to_vec()
        } else {
            e.data.clone()
        };
        if data.len() <= 4 {
            let mut d = data;
            d.resize(4, 0);
            ifd.extend(d);
        } else {
            if (extra_base + extra.len()) % 2 == 1 {
                extra.push(0);
            }
            ifd.extend(((extra_base + extra.len()) as u32).to_le_bytes());
            extra.extend(data);
        }
    }
    ifd.extend(0u32.to_le_bytes());
    let _ = &mut extra_base;
    let mut out = b"II*\0".to_vec();
    out.extend(8u32.to_le_bytes());
    out.extend(ifd);
    out.extend(pixels);
    out.extend(extra);
    out
}

// ---- the synthetic camera ---------------------------------------------------------------------------

struct Camera {
    planes: usize,
    cm: [Vec<f64>; 2],
    fm: Option<[Vec<f64>; 2]>,
}

fn camera(planes: usize, forward: bool) -> Camera {
    let widen = |cm: &[f64; 9], mix: [f64; 3]| -> Vec<f64> {
        let mut v = cm.to_vec();
        if planes == 4 {
            v.extend(mix);
        }
        v
    };
    // The fourth plane of a four-colour sensor: a band between green and blue (an "emerald").
    let cm_a = widen(&CM_A, [-0.20, 0.55, 0.30]);
    let cm_d = widen(&CM_D65, [-0.25, 0.62, 0.25]);
    // ForwardMatrix is 3 by N: the fourth column takes a share of the emerald.
    // The specification requires a ForwardMatrix to map equal camera values to D50: each row is scaled to it.
    let fwiden = |fm: &[f64; 9], col: [f64; 3]| -> Vec<f64> {
        let n = planes;
        (0..3)
            .flat_map(|r| {
                let mut row = fm[r * 3..r * 3 + 3].to_vec();
                if planes == 4 {
                    row.push(col[r]);
                }
                let k = D50_XYZ[r] / row.iter().sum::<f64>();
                let _ = n;
                row.into_iter().map(move |v| v * k)
            })
            .collect()
    };
    Camera {
        planes,
        cm: [cm_a, cm_d],
        fm: forward.then(|| {
            [
                fwiden(&FM_A, [0.04, 0.05, -0.02]),
                fwiden(&FM_D65, [0.03, 0.04, -0.02]),
            ]
        }),
    }
}

fn color_input(cam: &Camera, neutral: &[f64]) -> DngColorInput {
    DngColorInput {
        planes: cam.planes,
        color_matrix: [Some(cam.cm[0].clone()), Some(cam.cm[1].clone())],
        calibration_illuminant: [Some(17), Some(21)],
        forward_matrix: match &cam.fm {
            Some(f) => [Some(f[0].clone()), Some(f[1].clone())],
            None => [None, None],
        },
        as_shot_neutral: Some(neutral.to_vec()),
        ..DngColorInput::default()
    }
}

/// Patches as D50-relative XYZ: a neutral ramp then colours inside the sRGB gamut.
fn patches() -> (Vec<[f64; 3]>, usize) {
    let mut v = Vec::new();
    for s in [0.04, 0.09, 0.18, 0.30, 0.45, 0.70] {
        v.push(D50_XYZ.map(|x| x * s));
    }
    let neutrals = v.len();
    // Colours: D50 XYZ of moderately saturated surfaces at about 0.1 to 0.4 luminance.
    for xyz in [
        [0.20, 0.15, 0.06],
        [0.08, 0.12, 0.05],
        [0.07, 0.07, 0.22],
        [0.35, 0.37, 0.07],
        [0.22, 0.26, 0.25],
        [0.40, 0.32, 0.21],
        [0.12, 0.10, 0.09],
        [0.30, 0.20, 0.15],
    ] {
        v.push(xyz);
    }
    (v, neutrals)
}

fn mul(m: &[Vec<f64>], v: &[f64; 3]) -> Vec<f64> {
    m.iter()
        .map(|r| r.iter().zip(v).map(|(a, b)| a * b).sum())
        .collect()
}

fn srgb_decode(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

struct Outcome {
    neutral_median: f64,
    neutral_max: f64,
    colour_median: f64,
    colour_max: f64,
}

fn compare(tool: &Path, name: &str, input: &DngColorInput, fixed_neutral: bool) -> Outcome {
    let dir = std::env::temp_dir().join(format!("ym-dn07-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let n_planes = input.planes;
    // The camera values: XYZtoCamera at 5000 K applied to each patch; the as-shot neutral is the white's.
    let mut seed_input = input.clone();
    seed_input.as_shot_neutral = None;
    let seed = MatrixRoute::new(&seed_input).expect("seed route");
    // A synthetic camera is lit at 5000 K; a real file keeps its own as-shot white.
    let neutral: Vec<f64> = if fixed_neutral {
        input.as_shot_neutral.clone().expect("a neutral")
    } else {
        let rows5: Vec<Vec<f64>> = seed
            .xyz_to_camera(5000.0)
            .expect("xyz to camera")
            .iter()
            .map(|r| r.to_vec())
            .collect();
        let white = mul(&rows5, &D50_XYZ);
        let max = white.iter().cloned().fold(0.0, f64::max);
        white.iter().map(|w| w / max).collect()
    };
    // The patches are what this light records: a neutral surface of reflectance s gives s times the white's
    // neutral; a colour gives XYZtoCamera at the light's temperature, balanced so that the white is the neutral.
    let mut with_white = input.clone();
    with_white.as_shot_neutral = Some(neutral.clone());
    let t_k = MatrixRoute::new(&with_white)
        .expect("route")
        .solve_white(&neutral)
        .expect("white")
        .cct_k;
    let rows: Vec<Vec<f64>> = seed
        .xyz_to_camera(t_k)
        .expect("xyz to camera")
        .iter()
        .map(|r| r.to_vec())
        .collect();
    let white_cam = mul(&rows, &D50_XYZ);
    let balance: Vec<f64> = neutral.iter().zip(&white_cam).map(|(n, w)| n / w).collect();
    let max = neutral.iter().cloned().fold(0.0, f64::max);
    let (xyz, n_neutral) = patches();
    let (w, h) = (xyz.len() as u32, 4u32);
    // Camera values scaled so the white patch of 0.70 stays under the clip, stored on 16 bits.
    let scale = 1.0 / (0.70 * max) * 0.95;
    let _ = max;
    let mut pixels = Vec::new();
    let mut cams: Vec<Vec<f64>> = Vec::new();
    for (i, p) in xyz.iter().enumerate() {
        let c: Vec<f64> = if i < n_neutral {
            let s = p[1] / D50_XYZ[1];
            neutral.iter().map(|n| n * s * scale).collect()
        } else {
            mul(&rows, p)
                .iter()
                .zip(&balance)
                .map(|(v, b)| v * b * scale)
                .collect()
        };
        cams.push(c);
    }
    for _ in 0..h {
        for c in &cams {
            for v in c {
                pixels.extend(((v * 65535.0).round().clamp(0.0, 65535.0) as u16).to_le_bytes());
            }
        }
    }
    // The values as stored, for our side.
    let stored: Vec<Vec<f64>> = cams
        .iter()
        .map(|c| {
            c.iter()
                .map(|v| (v * 65535.0).round().clamp(0.0, 65535.0) / 65535.0)
                .collect()
        })
        .collect();
    let mut entries = vec![
        longs(254, &[0]),
        longs(256, &[w]),
        longs(257, &[h]),
        shorts(258, &vec![16; n_planes]),
        shorts(259, &[1]),
        shorts(262, &[34892]),
        shorts(274, &[1]),
        shorts(277, &[n_planes as u16]),
        longs(278, &[h]),
        shorts(284, &[1]),
        bytes(50706, &[1, 4, 0, 0]),
        bytes(50707, &[1, 1, 0, 0]),
        ascii(50708, "Yellowmoon test camera"),
        rationals(50728, &neutral),
        longs(50717, &[65535]),
        longs(51110, &[1]),
        floats(50940, &[0.0, 0.0, 1.0, 1.0]),
    ];
    for (k, tag) in [(0usize, 50721u16), (1, 50722)] {
        if let Some(v) = &input.color_matrix[k] {
            entries.push(srationals(tag, v));
        }
    }
    for (k, tag) in [(0usize, 50778u16), (1, 50779)] {
        if let Some(v) = input.calibration_illuminant[k] {
            entries.push(shorts(tag, &[v]));
        }
    }
    for (k, tag) in [(0usize, 50723u16), (1, 50724)] {
        if let Some(v) = &input.camera_calibration[k] {
            entries.push(srationals(tag, v));
        }
    }
    for (k, tag) in [(0usize, 50964u16), (1, 50965)] {
        if let Some(v) = &input.forward_matrix[k] {
            entries.push(srationals(tag, v));
        }
    }
    if let Some(v) = &input.analog_balance {
        entries.push(rationals(50727, v));
    }
    let file = dir.join("t.dng");
    std::fs::write(&file, tiff(entries, &pixels)).expect("write dng");
    let out = Command::new(tool)
        .current_dir(&dir)
        .args(["-16", "-tif", "out", "t.dng"])
        .output()
        .expect("run dng_validate");
    let log =
        String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && !log.contains("*** Error"),
        "dng_validate:\n{log}"
    );
    let mut dec =
        tiff::decoder::Decoder::new(std::fs::File::open(dir.join("out.tif")).expect("out.tif"))
            .expect("tiff");
    let (ow, _oh) = dec.dimensions().expect("dims");
    assert_eq!(ow, w);
    let img = match dec.read_image().expect("read") {
        tiff::decoder::DecodingResult::U16(v) => v,
        other => panic!(
            "expected 16 bit output, got {:?}",
            std::mem::discriminant(&other)
        ),
    };

    // Our side: M_route acts on the camera values divided by the neutral.
    let mut route_input = input.clone();
    route_input.as_shot_neutral = Some(neutral.clone());
    let route = MatrixRoute::new(&route_input).expect("route");
    let rm = route
        .route_matrix_to(&neutral, &XYZ_TO_SRGB)
        .expect("M_route");
    let d65 = d65_white_xyz();
    let to_lab = |rgb: [f64; 3]| -> [f64; 3] {
        // linear sRGB to XYZ (D65)
        let m = [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ];
        let xyz = [0, 1, 2].map(|r| (0..3).map(|c| m[r][c] * rgb[c]).sum::<f64>());
        xyz_to_lab(xyz, d65)
    };
    let mut neutral_de = Vec::new();
    let mut colour_de = Vec::new();
    for (i, c) in stored.iter().enumerate() {
        // The SDK reads the as-shot neutral scaled to its largest plane; the route divides by green 1 (as the
        // Sony route's white does), so a file whose neutral peaks under 1 is brighter by that factor on our side
        // (3 percent for the Pentax K-x). The scale is the exposure convention, not colour: both sides use it here.
        let peak = neutral.iter().cloned().fold(0.0, f64::max);
        let divided: Vec<f64> = c
            .iter()
            .zip(&neutral)
            .map(|(v, n)| v / (n / peak))
            .collect();
        let ours = rm.apply(&divided);
        let theirs = [0, 1, 2].map(|k| srgb_decode(f64::from(img[i * 3 + k]) / 65535.0));
        let de = delta_e_2000(to_lab(ours), to_lab(theirs));
        if i < n_neutral {
            neutral_de.push(de);
        } else {
            colour_de.push(de);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    Outcome {
        neutral_median: median(neutral_de.clone()),
        neutral_max: neutral_de.iter().cloned().fold(0.0, f64::max),
        colour_median: median(colour_de.clone()),
        colour_max: colour_de.iter().cloned().fold(0.0, f64::max),
    }
}

fn run(gate: &str, name: &str, planes: usize, forward: bool) {
    let Some(tool) = validate_tool() else { return };
    let cam = camera(planes, forward);
    let o = compare(&tool, name, &color_input(&cam, &[1.0; 4][..planes]), false);
    eprintln!(
        "{gate} {name}: neutral median CIEDE2000 {:.4} (max {:.4}); colours median {:.3} (max {:.3}), reported",
        o.neutral_median, o.neutral_max, o.colour_median, o.colour_max
    );
    assert!(o.neutral_median < 0.5, "{name}: {}", o.neutral_median);
}

#[test]
fn g3_three_planes_with_color_matrices_only() {
    run("G3", "three-planes-cm", 3, false);
}

#[test]
fn g3_three_planes_with_forward_matrices() {
    run("G3", "three-planes-fm", 3, true);
}

#[test]
fn g14_four_planes_with_color_matrices_only() {
    run("G14", "four-planes-cm", 4, false);
}

#[test]
fn g14_four_planes_with_forward_matrices() {
    run("G14", "four-planes-fm", 4, true);
}

/// G3 on real cameras: the colour tags of the public non-Sony DNGs (`tools/fetch/dng-samples.sh`) in a linear
/// DNG of neutral and coloured patches, SDK against `M_route`. Skipped when the files are absent.
#[test]
fn g3_the_colour_tags_of_public_dngs() {
    let Some(tool) = validate_tool() else { return };
    let mut files = Vec::new();
    walk(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/dng"),
        &mut files,
    );
    files.sort();
    if files.is_empty() {
        eprintln!("SKIPPED: testdata/dng is empty (run tools/fetch/dng-samples.sh)");
        return;
    }
    let (mut all, mut n_files) = (Vec::new(), 0);
    for f in files {
        let Ok(meta) = ym_raw::metadata::probe(&f) else {
            continue;
        };
        let Some(info) = meta.dng.as_deref() else {
            continue;
        };
        if !ym_core::dng_route::uses_matrix_route(info) {
            continue;
        }
        let input = ym_core::dng_route::color_input(info);
        if input.planes != 3 || input.as_shot_neutral.is_none() || input.color_matrix[0].is_none() {
            continue;
        }
        let name = f
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("file")
            .replace(' ', "_");
        let o = compare(&tool, &name, &input, true);
        eprintln!(
            "G3 {name}: neutral median {:.4} (max {:.4}); colours median {:.3} (max {:.3})",
            o.neutral_median, o.neutral_max, o.colour_median, o.colour_max
        );
        all.push(o.neutral_median);
        n_files += 1;
    }
    if n_files > 0 {
        let worst = all.iter().cloned().fold(0.0, f64::max);
        eprintln!("G3 public files: {n_files} files, worst neutral median {worst:.4}");
        assert!(worst < 0.5, "worst neutral median {worst}");
    }
}

/// G14 on real four-plane files: the colour tags of the LinearRaw files Adobe DNG Converter made for four-colour
/// cameras (`testdata/dng-converter-4c/linear`, see `dng_linear_planes_real.rs`) in a linear DNG of neutral and
/// coloured patches, SDK against `M_route`; the same measure and threshold as G14 on synthetic matrices (median
/// CIEDE2000 of the neutral ramp under 0.5). A file with no `AsShotNeutral` is lit at 5000 K, as the synthetic
/// cameras are. Skipped when the files are absent.
#[test]
fn g14_the_colour_tags_of_converter_four_plane_files() {
    let Some(tool) = validate_tool() else { return };
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/dng-converter-4c/linear");
    let mut files = Vec::new();
    walk(&dir, &mut files);
    files.sort();
    if files.is_empty() {
        assert!(
            std::env::var_os("YM_REQUIRE_DNG_CONVERTER").is_none(),
            "testdata/dng-converter-4c is required (YM_REQUIRE_DNG_CONVERTER) and missing"
        );
        eprintln!("SKIPPED: testdata/dng-converter-4c/linear is empty (dng_linear_planes_real.rs)");
        return;
    }
    let mut worst = 0.0f64;
    for f in &files {
        let meta = ym_raw::metadata::probe(f).expect("probe");
        let info = meta.dng.as_deref().expect("a DNG");
        let input = ym_core::dng_route::color_input(info);
        assert_eq!(input.planes, 4, "{}", f.display());
        let has_neutral = input.as_shot_neutral.is_some();
        let name = format!(
            "converter-{}",
            f.file_stem().and_then(|s| s.to_str()).unwrap_or("file")
        );
        let o = compare(&tool, &name, &input, has_neutral);
        eprintln!(
            "G14 {name} ({}): neutral median {:.4} (max {:.4}); colours median {:.3} (max {:.3})",
            if has_neutral {
                "the file's as-shot neutral"
            } else {
                "lit at 5000 K"
            },
            o.neutral_median,
            o.neutral_max,
            o.colour_median,
            o.colour_max
        );
        worst = worst.max(o.neutral_median);
        assert!(o.neutral_median < 0.5, "{name}: {}", o.neutral_median);
    }
    eprintln!(
        "G14 converter files: {} files, worst neutral median {worst:.4}",
        files.len()
    );
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.filter_map(Result::ok) {
        let p = e.path();
        if p.is_dir() {
            walk(&p, out);
        } else if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("dng")) {
            out.push(p);
        }
    }
}
