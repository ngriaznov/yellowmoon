//! App and CLI parity with the raw chain on the device (`docs/17-gpu.md` section 12): the same
//! job exported through the app's path (`Core::export_start`, the device attached the way the
//! application attaches it) and through the `ym` binary with `YELLOWMOON_GPU=on` gives
//! byte-identical files, whatever the number of photos in flight.
//!
//! The device is Mesa lavapipe in CI (`WGPU_BACKEND=vulkan`, `YM_REQUIRE_GPU=1`); without an adapter
//! the tests skip with a notice, unless `YM_REQUIRE_GPU=1` turns that into a failure. A GPU export is
//! not the CPU export (the kernels agree with the CPU within their tolerances, not bit for bit,
//! `docs/05`), so the CPU path is not compared here: `parity.rs` does that with `--cpu` semantics.
//! Apple Auto is off on both sides (no advisor in the app's core, `--apple-auto off` for the
//! binary), so a Mac with Apple Intelligence compares the same pictures (`docs/19` section 7).

mod common;

use std::path::{Path, PathBuf};
use std::time::Duration;

use common::{Sandbox, data_dir, names_in};
use ym_core::app::gpu::{GpuPolicy, GpuSlot};
use ym_core::app::{Core, CoreOptions};
use ym_core::export_queue::ExportJob;
use ym_core::scheduler::MemoryBudget;
use ym_core::session::{ApplyScope, OpenOptions};
use ym_core::settings::DevelopSettings;
use ym_core::settings::{Crop, CropAspect, NormRect, Perspective};
use ym_core::settings::{LensKind, LensPatch, SettingsPatch};
use ym_core::settings::{NodeId, NodePatch};
use ym_export::{BitDepth, ExportOptions, FormatKind};
use ym_gpu::device::gpu_required_by_env;

/// The tests of this file run one at a time: they share a software rasteriser on a CI runner, and a lens export is
/// heavy enough to push the others past the device's hang limit when they run beside it (a render that fell back
/// to the CPU is a different file).
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Whether the slot holds a device; says so, loudly, when it does not (and fails when the environment
/// demands one).
fn slot_has_device(slot: &GpuSlot) -> bool {
    if slot.gpu().is_some() {
        return true;
    }
    assert!(
        !gpu_required_by_env(),
        "YM_REQUIRE_GPU is set but no device opened: {:?}",
        slot.missing_device_reason()
    );
    eprintln!("\n* GPU TESTS SKIPPED in parity_gpu: no adapter\n");
    false
}

/// Whether a device opens under the `On` policy.
fn device_opens() -> bool {
    slot_has_device(&ym_apple::gpu_opener(GpuPolicy::On, MemoryBudget::detect()).open())
}

/// The app's side: a core over its own app folder with the device attached.
struct App {
    core: Core,
    photo: ym_core::session::PhotoId,
    slot: GpuSlot,
    _home: tempfile::TempDir,
}

impl App {
    /// Opens `files` with the device of the `On` policy attached, or `None` (with a notice) when
    /// there is no adapter.
    fn open(files: &[&Path]) -> Option<Self> {
        Self::open_with(files, data_dir())
    }

    /// [`App::open`] over the data folder `data`.
    fn open_with(files: &[&Path], data: PathBuf) -> Option<Self> {
        Self::open_with_surface(files, data, false)
    }

    /// [`App::open_with`], with `surface` giving the core the analytic surface of a Relight node (the hemisphere, what
    /// `YELLOWMOON_TEST_SURFACE=hemisphere` gives the binary), so that no weights are needed.
    fn open_with_surface(files: &[&Path], data: PathBuf, surface: bool) -> Option<Self> {
        let slot = ym_apple::gpu_opener(GpuPolicy::On, MemoryBudget::detect()).open();
        if !slot_has_device(&slot) {
            return None;
        }
        let home = tempfile::tempdir().expect("tempdir");
        let mut options = CoreOptions::new(data, home.path().to_path_buf());
        // What the CLI does: no thumbnail renders competing with the export.
        options.thumbnails = false;
        options.render.surface_model = surface.then(|| {
            ym_core::pipeline::SurfaceEngine::fake(
                <dyn ym_color::relight_surface::SurfaceModel>::fake(
                    ym_color::relight_scene::AnalyticScene::Hemisphere,
                    ym_color::relight_scene::DEFAULT_GRID_LONG_PX,
                ),
            )
        });
        let core = Core::open(options).expect("core");
        core.attach_gpu(&slot);
        let paths: Vec<PathBuf> = files.iter().map(|p| p.to_path_buf()).collect();
        let outcome = core.session.open(&paths, OpenOptions::default());
        assert_eq!(outcome.added.len(), files.len(), "{outcome:?}");
        assert!(
            core.session.wait_idle(Duration::from_secs(120)),
            "the photos develop"
        );
        let photo = outcome.added[0];
        Some(Self {
            core,
            photo,
            slot,
            _home: home,
        })
    }

    /// Exports every photo with `options` to `dir` and returns the files, in job order.
    fn export(&self, options: ExportOptions, dir: &Path) -> Vec<PathBuf> {
        let job = ExportJob {
            scope: ApplyScope::All,
            options: ExportOptions {
                destination: Some(dir.to_path_buf()),
                ..options
            },
        };
        let id = self.core.export_start(&job).expect("export starts");
        assert!(
            self.core.exports.wait_idle(Duration::from_secs(600)),
            "the export finishes"
        );
        let summary = self.core.export_summary(id).expect("summary");
        assert_eq!(summary.failed, 0, "{:?}", summary.errors);
        summary.files
    }
}

fn bytes(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Runs the binary on `inputs` with the device switched on, `flags` extra, writing to `dir`.
fn cli_export(sb: &Sandbox, inputs: &[&Path], flags: &[&str], dir: &Path) -> Vec<PathBuf> {
    cli_export_in(sb, &data_dir(), inputs, flags, dir)
}

/// [`cli_export`] reading the data folder `data`.
fn cli_export_in(
    sb: &Sandbox,
    data: &Path,
    inputs: &[&Path],
    flags: &[&str],
    dir: &Path,
) -> Vec<PathBuf> {
    let out = sb
        .ym_data(data)
        .env("YELLOWMOON_GPU", "on")
        .args(["render", "--apple-auto", "off"])
        .args(inputs)
        .args(flags)
        .arg("--out")
        .arg(dir)
        .assert()
        .success();
    String::from_utf8_lossy(&out.get_output().stdout)
        .lines()
        .map(PathBuf::from)
        .collect()
}

fn assert_same_files(a: &[PathBuf], b: &[PathBuf], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: the same number of files");
    assert!(!a.is_empty(), "{what}");
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.file_name(), y.file_name(), "{what}: the same file name");
        let (bx, by) = (bytes(x), bytes(y));
        assert!(!bx.is_empty(), "{what}");
        assert!(
            bx == by,
            "{what}: {} ({} bytes) and {} ({} bytes) differ",
            x.display(),
            bx.len(),
            y.display(),
            by.len()
        );
    }
}

/// A photo of several export tiles (three wide, two high), so that an export is several device
/// jobs and the tile seams are part of the comparison.
#[test]
fn a_jpeg_of_several_tiles_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    let _serial = serial();
    let sb = Sandbox::new();
    let arw = sb.arw_sized("big.ARW", 2100, 1100, 9);
    let Some(app) = App::open(&[&arw]) else {
        return;
    };
    let device = app.slot.gpu().expect("a device").clone();
    let before = device.counters();
    let from_app = app.export(ExportOptions::default(), &sb.root().join("app"));
    let used = device.counters().since(before);
    assert!(
        used.dispatches > 0,
        "the app's export used the device: {used:?}"
    );
    let from_cli = cli_export(&sb, &[&arw], &["--format", "jpeg"], &sb.root().join("cli"));
    assert_same_files(&from_app, &from_cli, "jpeg on the device");
    assert_eq!(names_in(&sb.root().join("app")).len(), 1);
    assert_eq!(names_in(&sb.root().join("cli")).len(), 1);
}

/// A photo under a perspective correction (`docs/40`, PC-G7) on the device: six export tiles through the export
/// tail, the device's sampler making the correction, as a JPEG, a 16-bit TIFF and a linear DNG. The app and the
/// binary write the same bytes, and the picture is not the one without the correction.
#[test]
fn a_corrected_photo_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    let _serial = serial();
    let sb = Sandbox::new();
    let arw = sb.arw_sized("tilted.ARW", 2100, 1100, 9);
    let Some(app) = App::open(&[&arw]) else {
        return;
    };
    let mut corrected = DevelopSettings::default();
    corrected.input_mut().crop = Some(Crop {
        rect: NormRect {
            x: 0.1,
            y: 0.1,
            width: 0.8,
            height: 0.8,
        },
        angle_deg: -2.5,
        aspect: CropAspect::Free,
        auto: false,
        perspective: Some(Perspective {
            vertical_deg: 14.5,
            horizontal_deg: -6.0,
            amount: 90.0,
            aspect: 7.0,
            lines: Vec::new().into(),
        }),
    });
    let document = serde_json::to_string(&corrected).expect("settings as JSON");
    let file = sb.root().join("settings.json");
    std::fs::write(&file, document).expect("write the settings");
    let file = file.to_str().expect("a UTF-8 path");
    let tiff = ExportOptions {
        format: FormatKind::Tiff,
        bit_depth: BitDepth::Sixteen,
        ..ExportOptions::default()
    };
    let dng = ExportOptions {
        format: FormatKind::Dng,
        ..ExportOptions::default()
    };
    let cases: [(&str, ExportOptions, &[&str]); 3] = [
        ("jpeg", ExportOptions::default(), &["--format", "jpeg"]),
        ("tiff", tiff, &["--format", "tiff", "--bits", "16"]),
        ("dng", dng, &["--format", "dng"]),
    ];
    let uncorrected = app.export(ExportOptions::default(), &sb.root().join("plain"));
    app.core
        .session
        .replace_settings(app.photo, corrected)
        .expect("settings given");
    let device = app.slot.gpu().expect("a device").clone();
    for (name, options, flags) in cases {
        let before = device.counters();
        let from_app = app.export(options, &sb.root().join(format!("app-{name}")));
        let used = device.counters().since(before);
        assert!(
            used.dispatches > 0,
            "{name}: the export used the device: {used:?}"
        );
        let mut flags = flags.to_vec();
        flags.extend(["--settings", file]);
        let from_cli = cli_export(&sb, &[&arw], &flags, &sb.root().join(format!("cli-{name}")));
        assert_same_files(&from_app, &from_cli, &format!("corrected {name}"));
        if name == "jpeg" {
            assert!(bytes(&from_app[0]) != bytes(&uncorrected[0]), "corrected");
        }
    }
}

/// A Brush row with Grow, Feather and Refine edges beside a Radial (N-13, `docs/10`), on a photo of six export tiles:
/// each tile is coloured over itself grown by the raster planes' halo, and the app and the binary write the same
/// bytes in a JPEG and a 16-bit TIFF, which are not the files of the same graph without the brush.
#[test]
fn a_brush_with_grow_feather_and_refine_edges_is_byte_identical_through_the_app_path_and_the_binary_on_the_device()
 {
    let _serial = serial();
    let sb = Sandbox::new();
    let arw = sb.arw_sized("brush.ARW", 2100, 1100, 9);
    let Some(app) = App::open(&[&arw]) else {
        return;
    };
    let doc = |brush: bool| {
        let mut rows = vec![serde_json::json!({
            "kind": "radial", "mode": "add", "center": [0.7, 0.45], "radii": [0.2, 0.12],
            "angle_deg": 15, "feather": 0.4
        })];
        if brush {
            rows.push(serde_json::json!({
                "kind": "brush", "mode": "add", "grow": 0.3, "feather": 0.35, "refine": 0.7,
                "strokes": [
                    { "size": 0.12, "hardness": 0.3, "erase": false,
                      "points": [[0.1, 0.3], [0.35, 0.6], [0.6, 0.35], [0.9, 0.65]] },
                    { "size": 0.04, "hardness": 1, "erase": true, "points": [[0.35, 0.6]] }
                ]
            }));
        }
        serde_json::json!({ "nodes": { "items": [
            { "id": 2, "kind": "corrector", "pos": [1, 0], "trim": { "exposure_ev": 0.8 },
              "masks": { "invert": false, "items": rows } }
        ], "links": [
            { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
            { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
            { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
        ] } })
    };
    let settings_of = |doc: serde_json::Value| {
        DevelopSettings::from_value(doc, &app.core.looks.effective_default())
            .expect("settings")
            .0
    };
    let file = sb.root().join("brush.json");
    std::fs::write(&file, doc(true).to_string()).expect("write");
    let tiff = || ExportOptions {
        format: FormatKind::Tiff,
        bit_depth: BitDepth::Sixteen,
        ..ExportOptions::default()
    };
    app.core
        .session
        .replace_settings(app.photo, settings_of(doc(false)))
        .expect("replace");
    let without = app.export(tiff(), &sb.root().join("app-without"));
    app.core
        .session
        .replace_settings(app.photo, settings_of(doc(true)))
        .expect("replace");
    for (name, options, flags) in [
        ("jpeg", ExportOptions::default(), vec!["--format", "jpeg"]),
        ("tiff16", tiff(), vec!["--format", "tiff", "--bits", "16"]),
    ] {
        let from_app = app.export(options, &sb.root().join(format!("app-{name}")));
        let mut args = flags;
        args.extend(["--settings", file.to_str().expect("utf-8")]);
        let from_cli = cli_export(&sb, &[&arw], &args, &sb.root().join(format!("cli-{name}")));
        assert_same_files(&from_app, &from_cli, &format!("a brush, {name}"));
        if name == "tiff16" {
            assert!(
                bytes(&from_app[0]) != bytes(&without[0]),
                "the brush changed no pixel"
            );
        }
    }
}

/// A Colour Uniform node (`docs/32`, CU-06) with a Colour range row and another mask (a Linear) on a photo of six export tiles:
/// the node's step runs in the colour pass of every tile on the device, and the app and the binary write the same bytes in a JPEG,
/// a 16-bit TIFF, a 16-bit PNG and a DNG, which are not the files of the same graph without the node.
#[test]
fn a_color_uniform_node_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    uniform_device_case(false);
}

/// The same with the node's trim, grade and a luma curve after the pull (`docs/32` section 12a, CG-05).
#[test]
fn a_graded_color_uniform_node_is_byte_identical_through_the_app_path_and_the_binary_on_the_device()
{
    uniform_device_case(true);
}

fn uniform_device_case(graded: bool) {
    let _serial = serial();
    let sb = Sandbox::new();
    let arw = sb.arw_sized("uniform.ARW", 2100, 1100, 9);
    let Some(app) = App::open(&[&arw]) else {
        return;
    };
    let doc = |node: bool| {
        let items = if node {
            serde_json::json!([
              { "id": 2, "kind": "color_uniform", "pos": [1, 0],
                "target": { "hue_deg": 26.0, "saturation": 9.7, "lightness_ev": -0.03 },
                "compress": { "hue": 60.0, "saturation": 60.0, "lightness": 25.0 },
                "masks": { "invert": false, "items": [
                  { "kind": "color_range", "mode": "add", "center": [0.0875, 0.0423], "width": 0.08, "softness": 0.5 },
                  { "kind": "linear", "mode": "subtract", "center": [0.5, 0.8], "angle_deg": 10, "feather": 0.3 } ] } }
            ])
        } else {
            serde_json::json!([{ "id": 2, "kind": "corrector", "pos": [1, 0] }])
        };
        let mut items = items;
        if node && graded {
            items[0]["trim"] =
                serde_json::json!({ "exposure_ev": 0.5, "temperature": 8.0, "tint": 0.0 });
            items[0]["grade"] = serde_json::json!({
                "contrast": { "kind": "manual", "value": 15 },
                "saturation": { "kind": "manual", "value": -20 },
                "color_warp": { "pins": [ { "source": [0.05, 0.0], "target": [0.05, 0.08], "range": 0.25 } ] },
                "curve": { "luma": [[0, 0], [0.5, 0.55], [1, 1]] } });
        }
        serde_json::json!({ "nodes": { "items": items, "links": [
            { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
            { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
            { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
        ] } })
    };
    let settings_of = |doc: serde_json::Value| {
        DevelopSettings::from_value(doc, &app.core.looks.effective_default())
            .expect("settings")
            .0
    };
    let file = sb.root().join("uniform.json");
    std::fs::write(&file, doc(true).to_string()).expect("write");
    let tiff = || ExportOptions {
        format: FormatKind::Tiff,
        bit_depth: BitDepth::Sixteen,
        ..ExportOptions::default()
    };
    app.core
        .session
        .replace_settings(app.photo, settings_of(doc(false)))
        .expect("replace");
    let without = app.export(tiff(), &sb.root().join("app-without"));
    app.core
        .session
        .replace_settings(app.photo, settings_of(doc(true)))
        .expect("replace");
    for (name, options, flags) in [
        ("jpeg", ExportOptions::default(), vec!["--format", "jpeg"]),
        ("tiff16", tiff(), vec!["--format", "tiff", "--bits", "16"]),
        (
            "png16",
            ExportOptions {
                format: FormatKind::Png,
                bit_depth: BitDepth::Sixteen,
                ..ExportOptions::default()
            },
            vec!["--format", "png", "--bits", "16"],
        ),
        (
            "dng",
            ExportOptions {
                format: FormatKind::Dng,
                ..ExportOptions::default()
            },
            vec!["--format", "dng"],
        ),
    ] {
        let from_app = app.export(options, &sb.root().join(format!("app-{name}")));
        let mut args = flags;
        args.extend(["--settings", file.to_str().expect("utf-8")]);
        let from_cli = cli_export(&sb, &[&arw], &args, &sb.root().join(format!("cli-{name}")));
        assert_same_files(
            &from_app,
            &from_cli,
            &format!("a Colour Uniform node, {name}"),
        );
        if name == "tiff16" {
            assert!(
                bytes(&from_app[0]) != bytes(&without[0]),
                "the node changed no pixel"
            );
        }
    }
}

/// A Blur node (`docs/33`, BL-10) with a Radial row and another mask (a Linear) on a photo of six export tiles: the app (its core has
/// the device) and the binary (`YELLOWMOON_GPU=on`) write the same bytes in a JPEG, a 16-bit TIFF, a 16-bit PNG and a DNG, which are
/// not the files of the same graph without the node. **A type whose task has not landed is refused by the device and the CPU makes
/// every frame, with its reason, on both sides**; a type that runs on the device (Soft, BL-06; Zoom, BL-09; Lens, BL-07b, R = 10 px as row segments)
/// is run there, the six tiles of an export each cut with the node's reach, and the binary's report names no node (no
/// fallback). Each type task adds its own type's node.
#[test]
fn a_blur_node_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    let lens = serde_json::json!({ "id": 2, "kind": "blur", "pos": [1, 0], "type": "lens",
        "lens": { "radius": 12, "blades": 6, "rotation_deg": 15, "highlights": 60 } });
    blur_device_case("lens", lens);
}

/// The same for a Soft node (BL-06), which the device runs: a radius wide enough for the coarse grid on the photo of 2100 px.
#[test]
fn a_soft_blur_node_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    let soft = serde_json::json!({ "id": 2, "kind": "blur", "pos": [1, 0], "type": "soft",
        "soft": { "radius": 55 } });
    blur_device_case("soft", soft);
}

/// The same for a Zoom node (BL-09): Amount 100 with a centre off the middle, on the photo of 2100 px (a line of up to 180 px read
/// from cells of up to 8 px: the pyramid's levels 0 to 3), each of the six export tiles cut with the node's reach.
#[test]
fn a_zoom_blur_node_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    let zoom = serde_json::json!({ "id": 2, "kind": "blur", "pos": [1, 0], "type": "zoom",
        "zoom": { "amount": 100, "center": [0.3, 0.6] } });
    blur_device_case("zoom", zoom);
}

/// The same with a Zoom node whose centre is in the corner of the photo (the largest reach), Respect mask edges off.
#[test]
fn a_zoom_blur_node_with_its_centre_in_the_corner_is_byte_identical_on_the_device() {
    let zoom = serde_json::json!({ "id": 2, "kind": "blur", "pos": [1, 0], "type": "zoom",
        "zoom": { "amount": 70, "center": [0.0, 0.0] }, "respect_mask_edges": false });
    blur_device_case("corner zoom", zoom);
}

/// The same for a Motion node (BL-08), which the device runs: a line of 30 px at 20 degrees on the photo of 2100 px.
#[test]
fn a_motion_blur_node_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    let motion = serde_json::json!({ "id": 2, "kind": "blur", "pos": [1, 0], "type": "motion",
        "motion": { "length": 45, "angle_deg": 20 } });
    blur_device_case("motion", motion);
}

/// The same with a wide round Lens (BL-07b: `R` = 84 px as row segments, the largest the photo allows), Respect mask edges off.
#[test]
fn a_wide_round_lens_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    let lens = serde_json::json!({ "id": 2, "kind": "blur", "pos": [1, 0], "type": "lens",
        "lens": { "radius": 100, "blades": 0, "rotation_deg": 0, "highlights": 0 },
        "respect_mask_edges": false });
    blur_device_case("wide lens", lens);
}

fn blur_device_case(type_name: &str, body: serde_json::Value) {
    let _serial = serial();
    let sb = Sandbox::new();
    let arw = sb.arw_sized("blur.ARW", 2100, 1100, 9);
    let Some(app) = App::open(&[&arw]) else {
        return;
    };
    let doc = |node: bool| {
        let items = if node {
            let mut node = body.clone();
            node["masks"] = serde_json::json!({ "invert": false, "items": [
                  { "kind": "radial", "mode": "add", "invert": true, "feather": 0.1 },
                  { "kind": "linear", "mode": "subtract", "center": [0.5, 0.8], "angle_deg": 10, "feather": 0.3 } ] });
            serde_json::json!([node])
        } else {
            serde_json::json!([{ "id": 2, "kind": "corrector", "pos": [1, 0] }])
        };
        serde_json::json!({ "nodes": { "items": items, "links": [
            { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
            { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
            { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
        ] } })
    };
    let settings_of = |doc: serde_json::Value| {
        DevelopSettings::from_value(doc, &app.core.looks.effective_default())
            .expect("settings")
            .0
    };
    let file = sb.root().join("blur.json");
    std::fs::write(&file, doc(true).to_string()).expect("write");
    let tiff = || ExportOptions {
        format: FormatKind::Tiff,
        bit_depth: BitDepth::Sixteen,
        ..ExportOptions::default()
    };
    app.core
        .session
        .replace_settings(app.photo, settings_of(doc(false)))
        .expect("replace");
    let without = app.export(tiff(), &sb.root().join("app-without"));
    app.core
        .session
        .replace_settings(app.photo, settings_of(doc(true)))
        .expect("replace");
    for (name, options, flags) in [
        ("jpeg", ExportOptions::default(), vec!["--format", "jpeg"]),
        ("tiff16", tiff(), vec!["--format", "tiff", "--bits", "16"]),
        (
            "png16",
            ExportOptions {
                format: FormatKind::Png,
                bit_depth: BitDepth::Sixteen,
                ..ExportOptions::default()
            },
            vec!["--format", "png", "--bits", "16"],
        ),
        (
            "dng",
            ExportOptions {
                format: FormatKind::Dng,
                ..ExportOptions::default()
            },
            vec!["--format", "dng"],
        ),
    ] {
        let from_app = app.export(options, &sb.root().join(format!("app-{name}")));
        let mut args = flags;
        args.extend(["--settings", file.to_str().expect("utf-8")]);
        let from_cli = cli_export(&sb, &[&arw], &args, &sb.root().join(format!("cli-{name}")));
        assert_same_files(
            &from_app,
            &from_cli,
            &format!("a {type_name} Blur node, {name}"),
        );
        if name == "tiff16" {
            assert!(
                bytes(&from_app[0]) != bytes(&without[0]),
                "the node changed no pixel"
            );
        }
    }
    // Every type has a device kernel: the binary's report names no node (a refused node says "a Motion Blur node is not on the
    // device yet" and the CPU makes the frame).
    {
        let out = sb
            .ym_data(&data_dir())
            .env("YELLOWMOON_GPU", "on")
            .args([
                "render",
                "--json",
                "--format",
                "jpeg",
                "--apple-auto",
                "off",
            ])
            .arg(&arw)
            .args(["--settings", file.to_str().expect("utf-8")])
            .arg("--out")
            .arg(sb.root().join("cli-json"))
            .assert()
            .success();
        let line = String::from_utf8_lossy(&out.get_output().stdout).into_owned();
        let v: serde_json::Value = serde_json::from_str(line.trim_end()).expect("JSON");
        let notes: Vec<&str> = v["notes"]
            .as_array()
            .expect("notes")
            .iter()
            .filter_map(|n| n.as_str())
            .collect();
        assert!(
            !notes.iter().any(|n| n.to_lowercase().contains("node")),
            "{type_name}: {notes:?}"
        );
    }
}

/// An Object row (N-18, `docs/10`) on a photo of six export tiles, on the device: SAM's plane is made on the CPU from the photo's picture
/// (the CPU reference path, whatever the device), taken to each tile through the raster planes with their halos, and the app (which found
/// the object with a click) and the binary (which makes the features itself at export time from the stored points) write the same
/// bytes in a JPEG and a 16-bit TIFF, which are not the files of the same graph without the row.
#[test]
fn an_object_mask_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    use ym_core::pipeline::{MaskFound, ObjectModel, ObjectPrompt};
    let _serial = serial();
    if !ObjectModel::probe(&data_dir()).is_some_and(|m| m.sam().is_ok()) {
        assert!(
            std::env::var_os("YM_REQUIRE_SAM2").is_none(),
            "YM_REQUIRE_SAM2 is set and data/models/sam2 is missing"
        );
        eprintln!("\n* OBJECT TESTS SKIPPED in parity_gpu: no SAM weights (tools/fetch/sam2.sh)\n");
        return;
    }
    let sb = Sandbox::new();
    let arw = sb.arw_sized("object.ARW", 2100, 1100, 9);
    let Some(app) = App::open(&[&arw]) else {
        return;
    };
    let doc = |object: bool| {
        let mut rows = vec![serde_json::json!({
            "kind": "radial", "mode": "add", "center": [0.7, 0.45], "radii": [0.2, 0.12],
            "angle_deg": 15, "feather": 0.4
        })];
        if object {
            rows.push(serde_json::json!({
                "kind": "object", "mode": "add", "grow": 0.1, "feather": 0.25, "refine": 0.6,
                "points": [[0.5, 0.5, true], [0.9, 0.9, false]], "box": [0.1, 0.1, 0.9, 0.9]
            }));
        }
        serde_json::json!({ "nodes": { "items": [
            { "id": 2, "kind": "corrector", "pos": [1, 0], "trim": { "exposure_ev": 0.8 },
              "masks": { "invert": false, "items": rows } }
        ], "links": [
            { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
            { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
            { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
        ] } })
    };
    let settings_of = |doc: serde_json::Value| {
        DevelopSettings::from_value(doc, &app.core.looks.effective_default())
            .expect("settings")
            .0
    };
    let file = sb.root().join("object.json");
    std::fs::write(&file, doc(true).to_string()).expect("write");
    let tiff = || ExportOptions {
        format: FormatKind::Tiff,
        bit_depth: BitDepth::Sixteen,
        ..ExportOptions::default()
    };
    app.core
        .session
        .replace_settings(app.photo, settings_of(doc(false)))
        .expect("replace");
    let without = app.export(tiff(), &sb.root().join("app-without"));
    app.core
        .session
        .replace_settings(app.photo, settings_of(doc(true)))
        .expect("replace");
    // The click the person would have made: the model finds an object there on this photo (a row that found nothing would change no pixel).
    let found = app
        .core
        .mask_find(
            app.photo,
            2,
            None,
            1,
            ObjectPrompt::Point {
                x: 0.5,
                y: 0.5,
                positive: true,
            },
            &ym_gpu::queue::CancelToken::new(),
        )
        .expect("mask_find");
    assert!(matches!(found, MaskFound::Found { .. }), "{found:?}");
    for (name, options, flags) in [
        ("jpeg", ExportOptions::default(), vec!["--format", "jpeg"]),
        ("tiff16", tiff(), vec!["--format", "tiff", "--bits", "16"]),
    ] {
        let from_app = app.export(options, &sb.root().join(format!("app-{name}")));
        let mut args = flags;
        args.extend(["--settings", file.to_str().expect("utf-8")]);
        let from_cli = cli_export(&sb, &[&arw], &args, &sb.root().join(format!("cli-{name}")));
        assert_same_files(&from_app, &from_cli, &format!("an object, {name}"));
        if name == "tiff16" {
            assert!(
                bytes(&from_app[0]) != bytes(&without[0]),
                "the object row changed no pixel"
            );
        }
    }
}

/// Not a gate, and slow (minutes on lavapipe): the time of a 24 MP export (6000 x 4000) through the binary with no
/// mask, and with two Brush rows (Grow, Feather and Refine edges at 40 %, and Feather and Refine edges at 100 %).
/// Run it with `--ignored --nocapture`; the numbers are in `docs/23` section 15.
#[test]
#[ignore = "a 24 MP export on lavapipe takes minutes; run by hand for the timings"]
fn a_24_mp_export_with_two_raster_rows_is_timed_on_the_device() {
    time_24_mp_exports("on", "the device");
}

/// The same export on the CPU reference path (`YELLOWMOON_GPU=off`): not a gate, and slower still.
#[test]
#[ignore = "a 24 MP export on the CPU takes minutes; run by hand for the timings"]
fn a_24_mp_export_with_two_raster_rows_is_timed_on_the_cpu() {
    time_24_mp_exports("off", "the CPU");
}

fn time_24_mp_exports(gpu: &str, where_: &str) {
    use std::time::Instant;
    let _serial = serial();
    let sb = Sandbox::new();
    let arw = sb.arw_sized("big.ARW", 6000, 4000, 9);
    let row = |grow: f64, feather: f64, refine: f64, y: f64| {
        serde_json::json!({
            "kind": "brush", "mode": "add", "grow": grow, "feather": feather, "refine": refine,
            "strokes": [ { "size": 0.2, "hardness": 0.5, "erase": false,
                           "points": [[0.15, y], [0.5, y + 0.15], [0.85, y]] } ]
        })
    };
    let doc = |rows: Vec<serde_json::Value>| {
        serde_json::json!({ "nodes": { "items": [
            { "id": 2, "kind": "corrector", "pos": [1, 0], "trim": { "exposure_ev": 0.8 },
              "masks": { "invert": false, "items": rows } }
        ], "links": [
            { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
            { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
            { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
        ] } })
    };
    for (what, rows) in [
        ("no mask rows", vec![]),
        (
            "two Brush rows",
            vec![row(0.4, 0.4, 0.4, 0.3), row(0.0, 1.0, 1.0, 0.6)],
        ),
    ] {
        let file = sb.root().join("timing.json");
        std::fs::write(&file, doc(rows).to_string()).expect("write");
        let dir = sb.root().join(what.replace(' ', "-"));
        let t = Instant::now();
        let out = sb
            .ym()
            .env("YELLOWMOON_GPU", gpu)
            .args([
                "render",
                "--apple-auto",
                "off",
                "--format",
                "jpeg",
                "--settings",
            ])
            .arg(&file)
            .arg(&arw)
            .arg("--out")
            .arg(&dir)
            .assert()
            .success();
        let _ = out;
        eprintln!(
            "TIMING 24 MP export on {where_}, {what}: {:.1} s",
            t.elapsed().as_secs_f64()
        );
    }
}

#[test]
fn the_binary_gives_the_same_bytes_twice_and_with_one_and_several_photos_in_flight() {
    let _serial = serial();
    let sb = Sandbox::new();
    sb.arw_sized("a.ARW", 2100, 1100, 9);
    sb.arw_sized("b.ARW", 1300, 900, 5);
    if !device_opens() {
        return;
    }
    let png = ["--format", "png", "--bits", "16"];
    let run = |name: &str, jobs: &str| {
        let mut flags: Vec<&str> = png.to_vec();
        flags.extend(["--jobs", jobs]);
        cli_export(&sb, &[&sb.photos()], &flags, &sb.root().join(name))
    };
    let first = run("first", "1");
    let second = run("second", "1");
    let several = run("several", "4");
    assert_eq!(first.len(), 2, "{first:?}");
    assert_same_files(&first, &second, "twice");
    assert_same_files(&first, &several, "--jobs 1 and --jobs 4");
}

/// The comparison above would also pass if the binary had quietly rendered on the CPU (a JPEG hides
/// the kernels' last digits), so the binary's own report is checked: the pictures were made on the
/// device and no fall-back note was written.
#[test]
fn the_binary_really_renders_the_raw_chain_on_the_device_under_the_on_policy() {
    let _serial = serial();
    let sb = Sandbox::new();
    let arw = sb.arw_sized("a.ARW", 1300, 900, 5);
    if !device_opens() {
        return;
    }
    let out = sb
        .ym()
        .env("YELLOWMOON_GPU", "on")
        .args(["render", "--json", "--quiet", "--apple-auto", "off"])
        .arg(&arw)
        .arg("--out")
        .arg(sb.root().join("json"))
        .assert()
        .success();
    let text = String::from_utf8(out.get_output().stdout.clone()).expect("utf-8");
    let v: serde_json::Value = serde_json::from_str(text.trim()).expect("one JSON object");
    assert_eq!(v["device"], "gpu", "{text}");
    let notes = v["notes"].to_string();
    assert!(
        !notes.contains("graphics card"),
        "the binary fell back to the CPU: {notes}"
    );
}

/// A 16-bit TIFF keeps the pixels the JPEG quantises: the two front ends agree on every one.
#[test]
fn a_sixteen_bit_tiff_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    let _serial = serial();
    let sb = Sandbox::new();
    let arw = sb.arw_sized("big.ARW", 1500, 1100, 3);
    let Some(app) = App::open(&[&arw]) else {
        return;
    };
    let tiff = ExportOptions {
        format: FormatKind::Tiff,
        bit_depth: BitDepth::Sixteen,
        ..ExportOptions::default()
    };
    let from_app = app.export(tiff, &sb.root().join("app"));
    let from_cli = cli_export(
        &sb,
        &[&arw],
        &["--format", "tiff", "--bits", "16"],
        &sb.root().join("cli"),
    );
    assert_same_files(&from_app, &from_cli, "tiff-16 on the device");
}

/// A DNG (no R8 capture sharpening, `docs/09` "What a DNG carries"; the raw chain on the device): the
/// two front ends agree on every byte, the XMP, the preview and the 16-bit pixels included.
#[test]
fn a_dng_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    let _serial = serial();
    let sb = Sandbox::new();
    let arw = sb.arw_sized("big.ARW", 1500, 1100, 3);
    let Some(app) = App::open(&[&arw]) else {
        return;
    };
    let device = app.slot.gpu().expect("a device").clone();
    let before = device.counters();
    let dng = ExportOptions {
        format: FormatKind::Dng,
        ..ExportOptions::default()
    };
    let from_app = app.export(dng, &sb.root().join("app"));
    let used = device.counters().since(before);
    assert!(
        used.dispatches > 0,
        "the app's export used the device: {used:?}"
    );
    let from_cli = cli_export(&sb, &[&arw], &["--format", "dng"], &sb.root().join("cli"));
    assert_same_files(&from_app, &from_cli, "dng on the device");
}

/// The renders of a DNG run with R8 capture sharpening off and the other formats with it on, in one session and on
/// one device (the device caches what it builds by the chain's parameters, the capture sharpening among them): a TIFF
/// exported after a DNG is the TIFF exported before it, and a DNG exported after a TIFF is the DNG the binary writes
/// alone. Nothing of R8 leaks from one into the other (`docs/09`, "What a DNG carries").
#[test]
fn a_dng_and_a_tiff_exported_one_after_the_other_on_the_device_do_not_share_r8() {
    let _serial = serial();
    let sb = Sandbox::new();
    let arw = sb.arw_sized("big.ARW", 1500, 1100, 3);
    let Some(app) = App::open(&[&arw]) else {
        return;
    };
    let tiff = || ExportOptions {
        format: FormatKind::Tiff,
        bit_depth: BitDepth::Sixteen,
        ..ExportOptions::default()
    };
    let dng = || ExportOptions {
        format: FormatKind::Dng,
        ..ExportOptions::default()
    };
    let tiff_first = app.export(tiff(), &sb.root().join("tiff1"));
    let dng_after_tiff = app.export(dng(), &sb.root().join("dng1"));
    let tiff_after_dng = app.export(tiff(), &sb.root().join("tiff2"));
    let dng_again = app.export(dng(), &sb.root().join("dng2"));
    assert_same_files(
        &tiff_first,
        &tiff_after_dng,
        "a TIFF before and after a DNG",
    );
    assert_same_files(&dng_after_tiff, &dng_again, "a DNG before and after a TIFF");
    let dng_alone = cli_export(&sb, &[&arw], &["--format", "dng"], &sb.root().join("cli"));
    assert_same_files(
        &dng_after_tiff,
        &dng_alone,
        "a DNG after a TIFF and a DNG alone",
    );
}

/// The lens on the device (`docs/21` section 9): L1, L2 and L3 as kernels, from the raw tiles where the raw chain
/// left them, into the export tail. The app's export and `ym render --lens vintage ...` with the device on
/// write the same bytes (a JPEG and a 16-bit TIFF), the binary's report says the pictures were made on the
/// device without a fall-back note, and the lens changed the file. Two photos: a gradient (L2 and L3 act) and a
/// night scene of defocused lights (the bokeh is reshaped too: L1's kernels run, which the dispatch count shows).
#[test]
fn a_lens_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    let _serial = serial();
    let sb = Sandbox::new();
    let gradient = sb.arw_sized("big.ARW", 1500, 1100, 3);
    let lights = sb.arw_bokeh("lights.ARW", 1500, 1100, 4);
    // The classical detector decides which photos have bokeh: the learned map's verdict on a synthetic scene is
    // its own business (`docs/21` section 7).
    let data = sb.data_without_the_bokeh_model();
    let mut dispatches = Vec::new();
    for (name, arw) in [("gradient", &gradient), ("defocused lights", &lights)] {
        let Some(d) = lens_parity(&sb, &data, name, arw) else {
            return;
        };
        dispatches.push(d);
    }
    eprintln!(
        "[parity_gpu] lens export dispatches: gradient {}, defocused lights {}",
        dispatches[0], dispatches[1]
    );
    // The reshaping's kernels ran on the second photo and not on the first: twelve dispatches a tile at least.
    assert!(
        dispatches[1] >= dispatches[0] + 12,
        "L1 did not run on the device for the defocused lights: {dispatches:?} dispatches"
    );
}

/// The checks of the test above for one photo; the number of dispatches of the app's lens export, or `None` when
/// there is no adapter.
fn lens_parity(sb: &Sandbox, data: &Path, name: &str, arw: &Path) -> Option<u64> {
    let app = App::open_with(&[arw], data.to_path_buf())?;
    let out = |what: &str| sb.root().join(format!("{name}-{what}"));
    let plain = app.export(ExportOptions::default(), &out("plain"));
    app.core
        .session
        .update_settings(
            app.photo,
            &SettingsPatch::default().and(
                NodeId::Input,
                NodePatch {
                    lens: Some(LensPatch {
                        kind: Some(LensKind::Vintage),
                        flares: Some(60.0),
                        edges: Some(50.0),
                        anamorphic: Some(50.0),
                        ..LensPatch::default()
                    }),
                    ..NodePatch::default()
                },
            ),
        )
        .expect("patch");
    let flags = [
        "--lens",
        "vintage",
        "--flares",
        "60",
        "--edges",
        "50",
        "--anamorphic",
        "50",
    ];
    let device = app.slot.gpu().expect("a device").clone();
    let before = device.counters();
    let from_app = app.export(ExportOptions::default(), &out("app"));
    let dispatches = device.counters().since(before).dispatches;
    assert!(dispatches > 0);
    let mut jpeg_flags = vec!["--format", "jpeg"];
    jpeg_flags.extend(flags);
    let from_cli = cli_export_in(sb, data, &[arw], &jpeg_flags, &out("cli"));
    assert_same_files(
        &from_app,
        &from_cli,
        &format!("{name}: a lens on the device, jpeg"),
    );
    assert!(
        bytes(&from_app[0]) != bytes(&plain[0]),
        "{name}: the lens changed nothing in the file"
    );
    let tiff = ExportOptions {
        format: FormatKind::Tiff,
        bit_depth: BitDepth::Sixteen,
        ..ExportOptions::default()
    };
    let from_app = app.export(tiff, &out("app-tiff"));
    let mut tiff_flags = vec!["--format", "tiff", "--bits", "16"];
    tiff_flags.extend(flags);
    let from_cli = cli_export_in(sb, data, &[arw], &tiff_flags, &out("cli-tiff"));
    assert_same_files(
        &from_app,
        &from_cli,
        &format!("{name}: a lens on the device, tiff-16"),
    );
    // The binary really made the pictures on the device.
    let json = sb
        .ym_data(data)
        .env("YELLOWMOON_GPU", "on")
        .args(["render", "--json", "--quiet", "--apple-auto", "off"])
        .arg(arw)
        .args(flags)
        .arg("--out")
        .arg(out("json"))
        .assert()
        .success();
    let text = String::from_utf8(json.get_output().stdout.clone()).expect("utf-8");
    let v: serde_json::Value = serde_json::from_str(text.trim()).expect("one JSON object");
    assert_eq!(v["device"], "gpu", "{name}: {text}");
    assert!(
        !v["notes"].to_string().contains("graphics card"),
        "{name}: the binary fell back to the CPU: {text}"
    );
    Some(dispatches)
}

/// A Relight node (`docs/36` section 9, RL-12) on a photo of six export tiles, with the analytic surface on both sides: the app (its
/// core has the device) and the binary (`YELLOWMOON_GPU=on`) write the same bytes in a JPEG, a 16-bit TIFF, a 16-bit PNG and a DNG, which
/// are not the files of the same graph without the node. The binary's report names no node when the device ran the type.
#[test]
fn a_relight_directional_node_is_byte_identical_through_the_app_path_and_the_binary_on_the_device()
{
    relight_device_case(
        "directional",
        serde_json::json!({ "type": "directional", "softness": 40,
            "directional": { "azimuth_deg": 270, "elevation_deg": 35 } }),
        true,
    );
}

/// The example of `docs/36` section 6.1 (a Point light).
#[test]
fn a_relight_point_node_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    relight_device_case(
        "point",
        serde_json::json!({ "type": "point", "softness": 20,
            "point": { "position": [0.30, 0.45], "height": 5, "reach": 15 } }),
        true,
    );
}

/// The same with a Spot.
#[test]
fn a_relight_spot_node_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    relight_device_case(
        "spot",
        serde_json::json!({ "type": "spot", "softness": 30,
            "spot": { "position": [0.25, 0.2], "target": [0.6, 0.6], "height": 25, "reach": 60, "beam_deg": 50, "beam_edge": 40 } }),
        true,
    );
}

/// Fill (RL-27 and RL-22), Occlusion above 0 so that the visibility plane `v` is part of the comparison: the device runs it.
#[test]
fn a_relight_fill_node_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    relight_device_case(
        "fill",
        serde_json::json!({ "type": "fill",
            "fill": { "azimuth_deg": 0, "elevation_deg": 0, "spread": 40, "occlusion": 60, "radius": 20 } }),
        true,
    );
}

/// `on_device` says whether the type runs on the device (the report names no node) or is refused (the report names a Relight node and
/// the CPU makes the frames); every type runs there now.
fn relight_device_case(type_name: &str, light: serde_json::Value, on_device: bool) {
    let _serial = serial();
    let sb = Sandbox::new();
    let arw = sb.arw_sized("relight.ARW", 2100, 1100, 9);
    let Some(app) = App::open_with_surface(&[&arw], data_dir(), true) else {
        return;
    };
    let doc = |node: bool| {
        let items = if node {
            serde_json::json!([{ "id": 2, "kind": "relight", "pos": [3, 0],
                "trim": { "exposure_ev": 1.5, "temperature": 40, "tint": 0 }, "light": light,
                "masks": { "invert": false, "items": [
                    { "kind": "radial", "mode": "add", "invert": false, "feather": 0.3 } ] } }])
        } else {
            serde_json::json!([{ "id": 2, "kind": "corrector", "pos": [3, 0] }])
        };
        serde_json::json!({ "nodes": { "items": items, "links": [
            { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
            { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
            { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
        ] } })
    };
    let settings_of = |doc: serde_json::Value| {
        DevelopSettings::from_value(doc, &app.core.looks.effective_default())
            .expect("settings")
            .0
    };
    let file = sb.root().join("relight.json");
    std::fs::write(&file, doc(true).to_string()).expect("write");
    let tiff = || ExportOptions {
        format: FormatKind::Tiff,
        bit_depth: BitDepth::Sixteen,
        ..ExportOptions::default()
    };
    app.core
        .session
        .replace_settings(app.photo, settings_of(doc(false)))
        .expect("replace");
    let without = app.export(tiff(), &sb.root().join("app-without"));
    app.core
        .session
        .replace_settings(app.photo, settings_of(doc(true)))
        .expect("replace");
    let cli = |args: &[&str], dir: &Path| {
        let out = sb
            .ym_data(&data_dir())
            .env("YELLOWMOON_GPU", "on")
            .env(common::FAKE_SURFACE.0, common::FAKE_SURFACE.1)
            .args(["render", "--apple-auto", "off"])
            .arg(&arw)
            .args(args)
            .args(["--settings", file.to_str().expect("utf-8")])
            .arg("--out")
            .arg(dir)
            .assert()
            .success();
        String::from_utf8_lossy(&out.get_output().stdout)
            .lines()
            .map(PathBuf::from)
            .collect::<Vec<_>>()
    };
    for (name, options, flags) in [
        ("jpeg", ExportOptions::default(), vec!["--format", "jpeg"]),
        ("tiff16", tiff(), vec!["--format", "tiff", "--bits", "16"]),
        (
            "png16",
            ExportOptions {
                format: FormatKind::Png,
                bit_depth: BitDepth::Sixteen,
                ..ExportOptions::default()
            },
            vec!["--format", "png", "--bits", "16"],
        ),
        (
            "dng",
            ExportOptions {
                format: FormatKind::Dng,
                ..ExportOptions::default()
            },
            vec!["--format", "dng"],
        ),
    ] {
        let from_app = app.export(options, &sb.root().join(format!("app-{name}")));
        let from_cli = cli(&flags, &sb.root().join(format!("cli-{name}")));
        assert_same_files(
            &from_app,
            &from_cli,
            &format!("a {type_name} Relight node, {name}"),
        );
        if name == "tiff16" {
            assert!(
                bytes(&from_app[0]) != bytes(&without[0]),
                "{type_name}: the node changed no pixel"
            );
        }
    }
    // The report: a type the device runs names no node; a refused one names the Relight node, and the CPU made the frame.
    let out = sb
        .ym_data(&data_dir())
        .env("YELLOWMOON_GPU", "on")
        .env(common::FAKE_SURFACE.0, common::FAKE_SURFACE.1)
        .args([
            "render",
            "--json",
            "--format",
            "jpeg",
            "--apple-auto",
            "off",
        ])
        .arg(&arw)
        .args(["--settings", file.to_str().expect("utf-8")])
        .arg("--out")
        .arg(sb.root().join("cli-json"))
        .assert()
        .success();
    let line = String::from_utf8_lossy(&out.get_output().stdout).into_owned();
    let v: serde_json::Value = serde_json::from_str(line.trim_end()).expect("JSON");
    let notes: Vec<String> = v["notes"]
        .as_array()
        .expect("notes")
        .iter()
        .filter_map(|n| n.as_str().map(str::to_lowercase))
        .collect();
    let names_node = notes.iter().any(|n| n.contains("node"));
    assert_eq!(
        names_node, !on_device,
        "{type_name}: the report's notes are {notes:?}"
    );
}
