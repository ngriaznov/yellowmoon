//! DN-14b (`docs/38-dng-input.md` section 35): four-plane LinearRaw DNGs made by Adobe DNG Converter, and the
//! same photos as the converter's four-colour mosaic DNGs, checked with real files.
//!
//! The files are not public. Remake them with `.github/workflows/dng-convert.yml` (by hand: Actions, "DNG convert
//! (test files)", Run workflow; set `inputs_file` to `tools/dng-convert/inputs-four-colour.json` and `only_sets`
//! to `default;linear`), download the `dng-files` artifact with `gh api repos/<owner>/<repo>/actions/artifacts/<id>/zip`
//! and unpack it into `testdata/dng-converter-4c/` so that `default/<id>.dng` and `linear/<id>.dng` exist for the
//! ids `f828` (Sony DSC-F828, RGBE), `e5700` (Nikon E5700, CYGM), `g1` (Canon PowerShot G1, CYGM) and `pro70`
//! (Canon PowerShot Pro70, CYGM; an 8 by 2 repeat). The raw files are CC0 from RawDB. Nothing is committed. The
//! tests print why and pass when the folder is absent, unless `YM_REQUIRE_DNG_CONVERTER=1`.
//!
//! * Opening: every `linear` file opens, its card says it has four colour planes and that no demosaic runs.
//! * R1 against the SDK: our per-plane normalised values before the projection against `dng_validate -2` (stage 2,
//!   linearised: black subtracted and scaled to white). Needs `YM_DNG_VALIDATE` (or `testdata/dng_sdk/dng_validate`).
//! * Rendering: each file renders on the CPU and, strictly, on the device, with no fallback.
//! * One scene by two routes: the converter's `default` file (a four-colour mosaic, method G) against its
//!   `linear` file (the projection of `planes_image`), in linear Rec. 709, on block means.
//!
//! The colour against the SDK (G14 on the colour tags of these files) is in `dng_sdk_gates.rs`; the app against
//! the binary is in `crates/ym-cli/tests/parity.rs`.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::{base_env, profiles, settle};
use ym_color::deltae::{d65_white_xyz, delta_e_2000, xyz_to_lab};
use ym_color::display::OutputTarget;
use ym_color::gamut::matrices;
use ym_core::app::gpu::GpuStages;
use ym_core::camera::PhotoCamera;
use ym_core::pipeline::raw::{Beyond, FrameData, LinearPlanes, beyond_group, planes_image};
use ym_core::pipeline::{
    FullImage, FullRequest, FullTarget, NeutralOnly, PhotoSource, RenderOptions, Renderer,
};
use ym_core::session::{OpenOptions, Session};
use ym_gpu::cpu::RgbImage;
use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
use ym_gpu::queue::CancelToken;
use ym_raw::decode::{DecodeOptions, RawImage, decode_bytes};
use ym_raw::dng::{PlaneColor, RawLayout};

/// The cameras: id, what the file is.
const CAMERAS: [(&str, &str); 4] = [
    ("f828", "Sony DSC-F828 (RGBE)"),
    ("e5700", "Nikon E5700 (CYGM)"),
    ("g1", "Canon PowerShot G1 (CYGM)"),
    ("pro70", "Canon PowerShot Pro70 (CYGM, 8 by 2 repeat)"),
];

fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/dng-converter-4c")
}

/// The files of one option set, as `(id, path)`; `None` (with a notice) when the folder is not there.
fn files(set: &str) -> Option<Vec<(&'static str, PathBuf)>> {
    let found: Vec<(&'static str, PathBuf)> = CAMERAS
        .iter()
        .map(|(id, _)| (*id, folder().join(set).join(format!("{id}.dng"))))
        .filter(|(_, p)| p.is_file())
        .collect();
    if found.is_empty() {
        assert!(
            std::env::var_os("YM_REQUIRE_DNG_CONVERTER").is_none(),
            "testdata/dng-converter-4c is required (YM_REQUIRE_DNG_CONVERTER) and missing"
        );
        eprintln!(
            "SKIPPED: testdata/dng-converter-4c/{set} is empty (see the top of dng_linear_planes_real.rs)"
        );
        return None;
    }
    Some(found)
}

fn decode(path: &Path) -> Arc<RawImage> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    Arc::new(
        decode_bytes(&bytes, &DecodeOptions::default())
            .unwrap_or_else(|e| panic!("{}: {e}", path.display())),
    )
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let at = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[at]
}

fn sorted(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(f64::total_cmp);
    v
}

// ---------------------------------------------------------------------------------------------
// Opening
// ---------------------------------------------------------------------------------------------

#[test]
fn the_converter_files_open_and_the_card_says_four_colour_planes() {
    let Some(files) = files("linear") else { return };
    for (id, path) in files {
        let meta = ym_raw::metadata::probe(&path).unwrap_or_else(|e| panic!("{id}: {e}"));
        let info = meta.dng.as_deref().expect("a DNG");
        // What the converter wrote: four unnamed planes of LinearRaw.
        let RawLayout::Linear {
            planes,
            plane_colors,
        } = &info.layout
        else {
            panic!("{id}: {:?}", info.layout)
        };
        assert_eq!(*planes, 4, "{id}");
        assert_eq!(plane_colors, &vec![PlaneColor::Unstated; 4], "{id}");
        let meta = ym_core::dng_route::require_built(meta)
            .unwrap_or_else(|e| panic!("{id} is refused: {e}"));
        let card = PhotoCamera::new(&profiles(), &meta, None).card();
        let note = card.note.as_deref().unwrap_or("");
        assert!(
            note.contains(ym_core::dng_route::FOUR_COLOUR_NOTE),
            "{id}: {note:?}"
        );
        assert_eq!(
            card.layout_note.as_deref(),
            Some("Four colour planes, already demosaiced: no demosaic runs."),
            "{id}"
        );
        eprintln!(
            "[DN-14b] {id}: opens; card {:?}; layout line {:?}",
            card.detected, card.layout_note
        );
    }
}

#[test]
fn the_converter_four_colour_mosaics_open_on_the_matrix_route() {
    let Some(files) = files("default") else {
        return;
    };
    for (id, path) in files {
        let meta = ym_raw::metadata::probe(&path).unwrap_or_else(|e| panic!("{id}: {e}"));
        let info = meta.dng.as_deref().expect("a DNG");
        let RawLayout::Cfa(cfa) = info.layout.clone() else {
            panic!("{id}: {:?}", info.layout)
        };
        assert_eq!(cfa.planes, 4, "{id}");
        // A Sony body's mosaic of four colours is not the Sony route (the Sony pipeline reads Bayer mosaics).
        assert!(ym_core::dng_route::uses_matrix_route(info), "{id}");
        let meta = ym_core::dng_route::require_built(meta)
            .unwrap_or_else(|e| panic!("{id} is refused: {e}"));
        let card = PhotoCamera::new(&profiles(), &meta, None).card();
        assert!(
            card.note
                .as_deref()
                .unwrap_or("")
                .contains(ym_core::dng_route::FOUR_COLOUR_NOTE),
            "{id}"
        );
        eprintln!(
            "[DN-14b] {id}: mosaic {} by {}, planes {:?}, layout line {:?}",
            cfa.rows, cfa.cols, cfa.plane_colors, card.layout_note
        );
    }
}

// ---------------------------------------------------------------------------------------------
// R1 against the SDK's stage 2
// ---------------------------------------------------------------------------------------------

fn dng_validate() -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut candidates = Vec::new();
    if let Some(p) = std::env::var_os("YM_DNG_VALIDATE") {
        candidates.push(PathBuf::from(p));
    }
    candidates.push(root.join("testdata/dng_sdk/dng_validate"));
    let found = candidates.into_iter().find(|p| p.is_file());
    if found.is_none() {
        assert!(
            std::env::var_os("YM_REQUIRE_EXTERNAL_TOOLS").is_none(),
            "dng_validate is required but missing"
        );
        eprintln!("SKIPPED: dng_validate not found (YM_DNG_VALIDATE)");
    }
    found
}

/// The SDK's stage 2 of a file: `(width, height, samples per pixel, samples)`.
fn sdk_stage_2(tool: &Path, path: &Path) -> (usize, usize, usize, Vec<u16>) {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let base = dir.path().join("stage");
    let out = std::process::Command::new(tool)
        .arg("-2")
        .arg(&base)
        .arg(path)
        .output()
        .expect("run dng_validate");
    let log =
        String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && !log.contains("*** Error"),
        "dng_validate:\n{log}"
    );
    let file = std::fs::File::open(base.with_extension("tif")).expect("the stage's tif");
    let mut dec = tiff::decoder::Decoder::new(std::io::BufReader::new(file)).expect("a tiff");
    let (w, h) = dec.dimensions().expect("dimensions");
    let spp = dec
        .find_tag_unsigned::<u32>(tiff::tags::Tag::SamplesPerPixel)
        .expect("samples per pixel tag")
        .expect("samples per pixel") as usize;
    // The tiff crate drops the fourth sample of a four-sample RGB image, so the single uncompressed strip is
    // read by its offset.
    let offset = dec
        .find_tag_unsigned::<u64>(tiff::tags::Tag::StripOffsets)
        .expect("strip offsets tag")
        .expect("strip offsets");
    let bytes = std::fs::read(base.with_extension("tif")).expect("the stage's tif");
    let start = usize::try_from(offset).expect("offset");
    let count = w as usize * h as usize * spp;
    let samples: Vec<u16> = bytes[start..start + count * 2]
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    (w as usize, h as usize, spp, samples)
}

/// A copy of the frame's four planes, normalised by R1 with no opcodes and no projection: the planes through
/// `planes_image` with the projection set to pick one plane per channel.
fn plane_values(frame: &mut FrameData, which: [usize; 3]) -> RgbImage {
    let Some(Beyond::Planes(planes)) = &frame.beyond else {
        panic!("not a four-plane frame")
    };
    let original = Arc::clone(planes);
    let pick = |q: usize| {
        let mut row = [0.0; 4];
        row[q] = 1.0;
        row
    };
    frame.beyond = Some(Beyond::Planes(Arc::new(LinearPlanes {
        levels: original.levels.clone(),
        projection: [pick(which[0]), pick(which[1]), pick(which[2])],
    })));
    let img = planes_image(frame, None, None, &CancelToken::new()).expect("planes");
    frame.beyond = Some(Beyond::Planes(original));
    img
}

#[test]
fn r1_per_plane_equals_the_sdk_stage_2() {
    let Some(files) = files("linear") else { return };
    let Some(tool) = dng_validate() else { return };
    for (id, path) in files {
        let raw = decode(&path);
        let mut frame = FrameData::new(&raw).expect("frame");
        let first = plane_values(&mut frame, [0, 1, 2]);
        let last = plane_values(&mut frame, [3, 3, 3]);
        let (sw, sh, spp, sdk) = sdk_stage_2(&tool, &path);
        assert_eq!(spp, 4, "{id}: stage 2 has four planes");
        let (fw, fh) = (frame.width, frame.height);
        let (ax, ay) = (frame.area.x, frame.area.y);
        assert!(ax + fw <= sw && ay + fh <= sh, "{id}: {sw}x{sh}");
        let n = fw * fh;
        let (mut differing, mut max_abs, mut total) = (0usize, 0.0f64, 0usize);
        let mut worst_code = 0u32;
        for y in 0..fh {
            for x in 0..fw {
                for q in 0..4 {
                    let ours = if q < 3 {
                        first.data[q * n + y * fw + x]
                    } else {
                        last.data[y * fw + x]
                    };
                    let theirs = sdk[((ay + y) * sw + ax + x) * 4 + q];
                    let code = (f64::from(ours) * 65535.0).round().clamp(0.0, 65535.0) as u32;
                    total += 1;
                    if code != u32::from(theirs) {
                        differing += 1;
                        worst_code = worst_code.max(code.abs_diff(u32::from(theirs)));
                    }
                    max_abs = max_abs.max((f64::from(ours) - f64::from(theirs) / 65535.0).abs());
                }
            }
        }
        eprintln!(
            "[DN-14b] R1 against the SDK's stage 2, {id} ({fw}x{fh} inside {sw}x{sh}): {differing} of {total} samples differ (largest {worst_code} codes); max |d| = {max_abs:.3e} of white"
        );
        assert_eq!(differing, 0, "{id}");
    }
}

// ---------------------------------------------------------------------------------------------
// Rendering on the CPU and on the device
// ---------------------------------------------------------------------------------------------

fn open_and_render(path: &Path, gpu: Option<&Arc<Gpu>>) -> FullImage {
    let session = Session::new(base_env());
    let out = session.open(&[path.to_path_buf()], OpenOptions::default());
    assert_eq!(out.added.len(), 1, "{} opens", path.display());
    settle(&session);
    let id = out.added[0];
    let view = session.view(id).expect("view");
    let raw = session.raw_image(id).expect("raw");
    let source = PhotoSource::from_view(&view, raw);
    let renderer = Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            gpu: gpu.map(Arc::clone),
            gpu_stages: GpuStages::ALL,
            gpu_strict: gpu.is_some(),
            full_tile_px: 1024,
            ..RenderOptions::default()
        },
    )
    .expect("render thread");
    renderer
        .render_full(
            &source,
            &FullRequest {
                target: FullTarget::DisplayLinear(OutputTarget::Srgb),
            },
            &CancelToken::new(),
        )
        .expect("render")
}

fn gpu() -> Option<Arc<Gpu>> {
    match Gpu::start(GpuConfig::default()) {
        Ok(g) => Some(Arc::new(g)),
        Err(e) => {
            assert!(
                !gpu_required_by_env(),
                "YM_REQUIRE_GPU is set but no GPU adapter could be opened: {e}"
            );
            eprintln!("\n* GPU TESTS SKIPPED in dng_linear_planes_real: {e}\n");
            None
        }
    }
}

/// Renders every file of `set` on the CPU and on the device; no fallback, same size, and the device picture within
/// `bound` of the CPU's (the bound of DN-14's synthetic files; the golden gates are run by `golden device-check`).
fn render_set(set: &str) {
    let Some(files) = files(set) else { return };
    let gpu = gpu();
    for (id, path) in files {
        let host = open_and_render(&path, None);
        assert!(host.rgb.iter().all(|v| v.is_finite()), "{set}/{id}");
        assert!(host.rgb.iter().any(|v| *v > 0.0), "{set}/{id}");
        let mean: Vec<f64> = (0..3)
            .map(|c| {
                host.rgb
                    .iter()
                    .skip(c)
                    .step_by(3)
                    .map(|v| f64::from(*v))
                    .sum::<f64>()
                    / (host.width * host.height) as f64
            })
            .collect();
        eprintln!(
            "[DN-14b] {set}/{id}: CPU render {}x{}, mean display-linear sRGB {:.4} {:.4} {:.4}",
            host.width, host.height, mean[0], mean[1], mean[2]
        );
        let Some(gpu) = &gpu else { continue };
        let device = open_and_render(&path, Some(gpu));
        assert!(
            !device.fell_back_to_cpu,
            "{set}/{id}: {:?}",
            device.report.notes
        );
        assert_eq!((device.width, device.height), (host.width, host.height));
        let d = host
            .rgb
            .iter()
            .zip(&device.rgb)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[DN-14b] {set}/{id}: device against CPU, max |d| = {d:.3e}; raw groups {}, device groups {}, fell back {}",
            device.report.runs.raw_groups,
            device.report.runs.device_groups,
            device.fell_back_to_cpu
        );
        assert!(d < 2e-3, "{set}/{id}: {d}");
    }
}

#[test]
fn the_converter_linear_files_render_on_the_cpu_and_on_the_device() {
    render_set("linear");
}

#[test]
fn the_converter_four_colour_mosaics_render_on_the_cpu_and_on_the_device() {
    render_set("default");
}

// ---------------------------------------------------------------------------------------------
// One scene, two routes
// ---------------------------------------------------------------------------------------------

/// Linear Rec. 709 to CIELAB (D65).
fn lab_of(rgb: [f64; 3]) -> [f64; 3] {
    let m = matrices().rec709_to_xyz;
    let xyz = [0, 1, 2].map(|r| (0..3).map(|c| m[r][c] * rgb[c]).sum::<f64>());
    xyz_to_lab(xyz, d65_white_xyz())
}

/// Mean colour of each `block` by `block` block of the common area, `(columns, rows, means)`.
fn block_means(img: &RgbImage, block: usize, w: usize, h: usize) -> (usize, usize, Vec<[f64; 3]>) {
    let (bw, bh) = (w / block, h / block);
    let n = img.width * img.height;
    let mut out = Vec::with_capacity(bw * bh);
    for by in 0..bh {
        for bx in 0..bw {
            let mut s = [0.0f64; 3];
            for y in by * block..(by + 1) * block {
                for x in bx * block..(bx + 1) * block {
                    for (c, sc) in s.iter_mut().enumerate() {
                        *sc += f64::from(img.data[c * n + y * img.width + x]);
                    }
                }
            }
            let k = (block * block) as f64;
            out.push(s.map(|v| v / k));
        }
    }
    (bw, bh, out)
}

#[test]
fn one_scene_gives_one_colour_by_the_mosaic_route_and_the_linear_route() {
    let (Some(lin), Some(def)) = (files("linear"), files("default")) else {
        return;
    };
    const BLOCK: usize = 16;
    for (id, lin_path) in lin {
        let Some((_, def_path)) = def.iter().find(|(d, _)| *d == id) else {
            continue;
        };
        let (lin_raw, def_raw) = (decode(&lin_path), decode(def_path));
        let (lin_frame, def_frame) = (
            FrameData::new(&lin_raw).expect("linear frame"),
            FrameData::new(&def_raw).expect("mosaic frame"),
        );
        assert!(matches!(lin_frame.beyond, Some(Beyond::Planes(_))), "{id}");
        assert!(
            matches!(def_frame.beyond, Some(Beyond::Mosaic { .. })),
            "{id}"
        );
        let (a, b) = (
            beyond_group(&lin_frame).expect("planes"),
            beyond_group(&def_frame).expect("method G"),
        );
        // The two files cover the same photo: the crop is the same region of the sensor.
        let (w, h) = (a.width.min(b.width), a.height.min(b.height));
        eprintln!(
            "[DN-14b] {id}: linear frame {}x{} at {},{}; mosaic frame {}x{} at {},{}",
            a.width,
            a.height,
            lin_frame.area.x,
            lin_frame.area.y,
            b.width,
            b.height,
            def_frame.area.x,
            def_frame.area.y
        );
        let (_, _, ma) = block_means(&a, BLOCK, w, h);
        let (_, _, mb) = block_means(&b, BLOCK, w, h);
        let mut diffs = Vec::new();
        let mut de = Vec::new();
        let mut sum_a = [0.0f64; 3];
        let mut sum_b = [0.0f64; 3];
        for (p, q) in ma.iter().zip(&mb) {
            for c in 0..3 {
                diffs.push((p[c] - q[c]).abs());
                sum_a[c] += p[c];
                sum_b[c] += q[c];
            }
            de.push(delta_e_2000(lab_of(*p), lab_of(*q)));
        }
        let (diffs, de) = (sorted(diffs), sorted(de));
        let ratio = [0, 1, 2].map(|c| sum_a[c] / sum_b[c]);
        eprintln!(
            "[DN-14b] {id}: {} blocks of {BLOCK}x{BLOCK}: |d| linear Rec. 709 median {:.3e}, p99 {:.3e}, max {:.3e}; CIEDE2000 median {:.4}, p99 {:.4}, max {:.4}; mean linear / mosaic per channel {:.4} {:.4} {:.4}",
            ma.len(),
            percentile(&diffs, 0.5),
            percentile(&diffs, 0.99),
            diffs.last().copied().unwrap_or(f64::NAN),
            percentile(&de, 0.5),
            percentile(&de, 0.99),
            de.last().copied().unwrap_or(f64::NAN),
            ratio[0],
            ratio[1],
            ratio[2]
        );
    }
}
