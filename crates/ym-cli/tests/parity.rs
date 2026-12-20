//! App and CLI parity (`docs/09`, `docs/13`, M3-14): the same job exported through the app's path
//! (`ym_core::app::Core::export_start`, what the Tauri commands call) and through the `ym` binary
//! gives byte-identical files, for every format and option.
//!
//! The app side runs in this process; the CLI side is a separate process. Each side has its own
//! app folder, its own renderer and its own thread layout, so the test also stands for "different
//! machines of the same build".
//!
//! Two legs (`docs/17-gpu.md` section 12). The CPU leg gives the binary `--cpu` and the app no
//! device: both are the CPU reference whatever graphics card the machine has (without the flag `ym`
//! would run `auto`, which on a Mac puts every stage on the device while this process's core has none,
//! and the comparison would be CPU against GPU). The GPU leg opens the device the way the app does
//! (`open_gpu(On)`, attached to the core) and starts the binary with `YELLOWMOON_GPU=on`: the same
//! eleven cases, byte for byte. `parity_gpu.rs` goes further on the device (tiles, thread layouts, a
//! DNG after a TIFF); the GPU leg here is the whole matrix of formats. Without an adapter the GPU leg
//! skips with a notice, unless `YM_REQUIRE_GPU=1` makes that a failure.
//!
//! Auto providers (`docs/19` section 7, `docs/22` section 14.4). The app's side here has no advisor
//! (Default Auto) and the binary is given `--auto-provider yellowmoon`, so a Mac with Apple
//! Intelligence compares today's bytes too. The Apple Auto leg gives both sides the test advisor
//! (`FakeAdvisor` in the core, the binary `YELLOWMOON_TEST_APPLE_AUTO=fake` and no option, so the
//! app's setting decides as in the app): the same answers, the same files. The Claude Code leg gives
//! both sides the in-process fake of the program (`FakeProvider` in the core, the binary
//! `YELLOWMOON_TEST_AUTO_PROVIDERS=claude=available` and `--auto-provider claude`): the same answers,
//! the same files, which record `ym:Auto` `claude`.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use common::{Sandbox, data_dir, names_in};
use ym_core::app::gpu::{GpuPolicy, GpuSlot};
use ym_core::app::{Core, CoreOptions};
use ym_core::apple_auto::FakeAdvisor;
use ym_core::auto_provider::{AutoChoice, AutoProvider, FakeProvider, ProviderAdvisors};
use ym_core::export_queue::ExportJob;
use ym_core::scheduler::MemoryBudget;
use ym_core::session::{ApplyScope, OpenOptions, PhotoId};
use ym_core::settings::{AutoOr, DevelopSettings, SettingsPatch};
use ym_core::settings::{NodeId, NodePatch};
use ym_export::{BitDepth, ColorSpace, ExportOptions, FormatKind, Size, TiffCompression};
use ym_gpu::cpu::demosaic::{DEFAULT_METHOD, Method};
use ym_gpu::device::gpu_required_by_env;

/// What the app's core is given to grade with.
#[derive(Clone, Copy)]
enum Auto {
    /// No advisor: Default Auto.
    None,
    /// Apple Intelligence's test advisor, the saved choice deciding.
    AppleFake,
    /// The in-process fake of Claude Code, named for the run.
    ClaudeFake,
}

/// How Subject and People are made on both sides of a parity leg (`docs/23` section 4.5).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Vision {
    /// The deterministic fake, on every platform: `FakeVision` for the app, `YELLOWMOON_TEST_VISION=fake` for the binary.
    Fake,
    /// This computer's own Vision framework on both sides (a Mac; `ym_apple::system_vision()` for the app,
    /// `YELLOWMOON_TEST_VISION=system` for the binary).
    System,
}

impl Vision {
    /// The environment of the binary.
    fn env(self) -> (&'static str, &'static str) {
        match self {
            Self::Fake => common::FAKE_VISION,
            Self::System => common::SYSTEM_VISION,
        }
    }

    /// The provider of the app's core.
    fn provider(self) -> Arc<dyn ym_core::vision::VisionProvider> {
        match self {
            Self::Fake => Arc::new(ym_core::vision::FakeVision::new()),
            Self::System => Arc::new(ym_apple::AppleVision),
        }
    }
}

/// Where the Depth mask's map comes from on both sides (D-04).
#[derive(Clone, Copy, PartialEq)]
enum Depth {
    /// No depth model on either side beyond what the data folder holds (the other legs).
    Data,
    /// The deterministic fake: `DepthModel::fake_default()` for the app, `YELLOWMOON_TEST_DEPTH=fake` for the binary.
    Fake,
    /// The deterministic fake face finder (S-11b): `FaceModel::fake_default()` for the app, `YELLOWMOON_TEST_FACES=fake` for the
    /// binary.
    FakeFaces,
    /// The analytic surface of a Relight node (`docs/36` section 9): `SurfaceModel::fake(Hemisphere)` for the app,
    /// `YELLOWMOON_TEST_SURFACE=hemisphere` for the binary. No weights are needed, so the legs run in CI.
    Surface,
    /// The analytic double of the Object Removal node's search (`docs/37` section 9): `RemovalAnalyser::from_text` for the app,
    /// `YELLOWMOON_TEST_REMOVAL` for the binary, the same text on both sides ([`REMOVAL_DOUBLE`]). No weights are needed, so the
    /// legs run everywhere, Fill's content included (a constant).
    Removal,
    /// The real Object Removal analyser on both sides: Heal's search, and Big-LaMa's content for Fill where its weights are in
    /// `data/models/inpaint` (the app's `built_in_at` and the binary's own, over the same data folder).
    RemovalReal,
}

/// The text of the removal double both sides are given: a constant Heal offset (in analysis pixels) and a constant Fill content.
const REMOVAL_DOUBLE: &str = "const:14,-9;fill:0.45,0.40,0.35";

/// The app's side: a core over its own app folder with one photo open.
struct App {
    core: Core,
    photo: PhotoId,
    /// The device of the GPU leg, kept open as long as the core.
    _slot: Option<GpuSlot>,
    _home: tempfile::TempDir,
}

impl App {
    fn open(files: &[&Path]) -> Self {
        Self::open_with(files, DEFAULT_METHOD)
    }

    /// Like [`App::open`] with the R6 demosaic method of the full-resolution renders set the way
    /// the app's code would (`RenderOptions::demosaic`, an internal switch with no UI).
    fn open_with(files: &[&Path], method: Method) -> Self {
        Self::open_on(files, method, None)
    }

    /// Like [`App::open`] with Apple Auto's test advisor, as the app has it with
    /// `YELLOWMOON_TEST_APPLE_AUTO=fake`: the `apple_auto` preference (on in a new app folder)
    /// decides, and the photos are answered before they count as developed.
    fn open_with_fake_advisor(files: &[&Path]) -> Self {
        Self::open_full(files, DEFAULT_METHOD, None, Auto::AppleFake)
    }

    /// Like [`App::open`] with the in-process fake of Claude Code, as the app has it with
    /// `YELLOWMOON_TEST_AUTO_PROVIDERS=claude=available` and the run naming the provider.
    fn open_with_fake_claude(files: &[&Path]) -> Self {
        Self::open_full(files, DEFAULT_METHOD, None, Auto::ClaudeFake)
    }

    /// The GPU leg's app: the device of the `On` policy attached to the core the way the application
    /// attaches it. `None` (with a notice) when no adapter opens; a failure when `YM_REQUIRE_GPU` is set.
    fn open_on_device(files: &[&Path]) -> Option<Self> {
        let slot = ym_apple::gpu_opener(GpuPolicy::On, MemoryBudget::detect()).open();
        if slot.gpu().is_none() {
            assert!(
                !gpu_required_by_env(),
                "YM_REQUIRE_GPU is set but no device opened: {:?}",
                slot.missing_device_reason()
            );
            eprintln!("\n* GPU LEG SKIPPED in parity: no adapter\n");
            return None;
        }
        Some(Self::open_on(files, DEFAULT_METHOD, Some(slot)))
    }

    fn open_on(files: &[&Path], method: Method, slot: Option<GpuSlot>) -> Self {
        Self::open_full(files, method, slot, Auto::None)
    }

    /// Like [`App::open`] over another data folder (one with synthetic lenses, `Sandbox::data_with_lenses`).
    fn open_in(files: &[&Path], data: &Path) -> Self {
        Self::open_full_in(data, files, DEFAULT_METHOD, None, Auto::None)
    }

    fn open_full(files: &[&Path], method: Method, slot: Option<GpuSlot>, auto: Auto) -> Self {
        Self::open_full_in(&data_dir(), files, method, slot, auto)
    }

    fn open_full_in(
        data: &Path,
        files: &[&Path],
        method: Method,
        slot: Option<GpuSlot>,
        auto: Auto,
    ) -> Self {
        Self::open_complete(data, files, method, slot, auto, None, Depth::Data)
    }

    fn open_complete(
        data: &Path,
        files: &[&Path],
        method: Method,
        slot: Option<GpuSlot>,
        auto: Auto,
        vision: Option<Vision>,
        depth: Depth,
    ) -> Self {
        let home = tempfile::tempdir().expect("tempdir");
        let mut options = CoreOptions::new(data.to_path_buf(), home.path().to_path_buf());
        // What the CLI does: no thumbnail renders competing with the export.
        options.thumbnails = false;
        options.render.demosaic = method;
        options.render.vision = vision.map(|v| ym_core::vision::VisionMasks::new(v.provider()));
        options.render.depth_model =
            (depth == Depth::Fake).then(ym_core::pipeline::DepthModel::fake_default);
        options.render.face_model =
            (depth == Depth::FakeFaces).then(ym_core::pipeline::FaceModel::fake_default);
        options.render.surface_model = (depth == Depth::Surface).then(|| {
            ym_core::pipeline::SurfaceEngine::fake(
                <dyn ym_color::relight_surface::SurfaceModel>::fake(
                    ym_color::relight_scene::AnalyticScene::Hemisphere,
                    ym_color::relight_scene::DEFAULT_GRID_LONG_PX,
                ),
            )
        });
        options.render.removal_analyser = (depth == Depth::Removal).then(|| {
            ym_core::pipeline::RemovalAnalyser::from_text(REMOVAL_DOUBLE).expect("the double")
        });
        match auto {
            Auto::None => {}
            Auto::AppleFake => {
                options.advisors =
                    ProviderAdvisors::default().with(AutoProvider::Apple, Arc::new(FakeAdvisor));
            }
            Auto::ClaudeFake => {
                options.advisors = ProviderAdvisors::default().with(
                    AutoProvider::Claude,
                    Arc::new(FakeProvider::available(AutoProvider::Claude).with_details(
                        ym_core::auto_provider::AdvisorDetails {
                            tool_version: Some("0.0.0-test".to_owned()),
                            ..Default::default()
                        },
                    )),
                );
                // Naming the provider is the consent for the run, as `--auto-provider claude` is.
                options.auto_choice = AutoChoice::Provider(AutoProvider::Claude);
            }
        }
        let core = Core::open(options).expect("core");
        if let Some(slot) = &slot {
            core.attach_gpu(slot);
        }
        let paths: Vec<PathBuf> = files.iter().map(|p| p.to_path_buf()).collect();
        let outcome = core.session.open(&paths, OpenOptions::default());
        assert_eq!(outcome.added.len(), files.len(), "{outcome:?}");
        assert!(
            core.session.wait_idle(Duration::from_secs(120)),
            "the photos develop"
        );
        let photo = outcome.added[0];
        Self {
            core,
            photo,
            _slot: slot,
            _home: home,
        }
    }

    /// The app with an album open (`Core::album_open`, what File > Open does), instead of photos.
    fn open_album(album: &Path) -> Self {
        let home = tempfile::tempdir().expect("tempdir");
        let mut options = CoreOptions::new(data_dir(), home.path().to_path_buf());
        options.thumbnails = false;
        let core = Core::open(options).expect("core");
        let outcome = core
            .album_open(album, OpenOptions::default())
            .expect("the album opens");
        assert!(
            core.session.wait_idle(Duration::from_secs(120)),
            "the photos develop"
        );
        let photo = outcome.photos[0].0;
        Self {
            core,
            photo,
            _slot: None,
            _home: home,
        }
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
            self.core.exports.wait_idle(Duration::from_secs(300)),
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

/// Runs the binary on `inputs` with `flags`, writing to `dir`.
fn cli_export(sb: &Sandbox, inputs: &[&Path], flags: &[&str], dir: &Path) -> Vec<PathBuf> {
    cli_export_env(sb, inputs, flags, dir, &[])
}

/// [`cli_export`] with extra environment variables for the child process.
fn cli_export_env(
    sb: &Sandbox,
    inputs: &[&Path],
    flags: &[&str],
    dir: &Path,
    env: &[(&str, &str)],
) -> Vec<PathBuf> {
    // The CPU leg asks for the CPU reference by name; a test that names the policy itself
    // (`YELLOWMOON_GPU=on`) is the GPU leg and is not given `--cpu`, which would beat it.
    let device: &[&str] = if env.iter().any(|(k, _)| *k == "YELLOWMOON_GPU") {
        &[]
    } else {
        &["--cpu"]
    };
    // Default Auto, as on the app's side, unless the test gives both sides a provider.
    let apple_auto: &[&str] = if env
        .iter()
        .any(|(k, _)| *k == common::FAKE_APPLE_AUTO.0 || *k == common::AUTO_PROVIDERS_ENV)
    {
        &[]
    } else {
        &["--auto-provider", "yellowmoon"]
    };
    let out = sb
        .ym()
        .envs(env.iter().copied())
        .arg("render")
        .args(device)
        .args(apple_auto)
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

fn assert_same_files(app: &[PathBuf], cli: &[PathBuf], what: &str) {
    assert_eq!(app.len(), cli.len(), "{what}: the same number of files");
    assert!(!app.is_empty(), "{what}");
    for (a, c) in app.iter().zip(cli) {
        assert_eq!(a.file_name(), c.file_name(), "{what}: the same file name");
        let (ba, bc) = (bytes(a), bytes(c));
        assert!(!ba.is_empty(), "{what}");
        assert!(
            ba == bc,
            "{what}: {} ({} bytes) and {} ({} bytes) differ",
            a.display(),
            ba.len(),
            c.display(),
            bc.len()
        );
    }
}

/// One format with the options of the app and the flags of the CLI that mean the same.
struct Case {
    name: &'static str,
    options: ExportOptions,
    flags: &'static [&'static str],
}

fn cases() -> Vec<Case> {
    let tiff = |bits: BitDepth, compression: TiffCompression| ExportOptions {
        format: FormatKind::Tiff,
        bit_depth: bits,
        tiff_compression: compression,
        ..ExportOptions::default()
    };
    let png = |bits: BitDepth| ExportOptions {
        format: FormatKind::Png,
        bit_depth: bits,
        ..ExportOptions::default()
    };
    vec![
        Case {
            name: "jpeg",
            options: ExportOptions::default(),
            flags: &["--format", "jpeg"],
        },
        Case {
            name: "jpeg-q70-p3",
            options: ExportOptions {
                jpeg_quality: ym_export::JpegQuality::new(70).expect("quality"),
                color_space: ColorSpace::DisplayP3,
                ..ExportOptions::default()
            },
            flags: &[
                "--format",
                "jpeg",
                "--quality",
                "70",
                "--colour-space",
                "p3",
            ],
        },
        Case {
            name: "tiff-8-lzw",
            options: tiff(BitDepth::Eight, TiffCompression::Lzw),
            flags: &["--format", "tiff", "--bits", "8", "--compression", "lzw"],
        },
        Case {
            name: "tiff-8-zip",
            options: tiff(BitDepth::Eight, TiffCompression::Zip),
            flags: &["--format", "tiff", "--bits", "8", "--compression", "zip"],
        },
        Case {
            name: "tiff-16-lzw",
            options: tiff(BitDepth::Sixteen, TiffCompression::Lzw),
            flags: &["--format", "tiff", "--bits", "16", "--compression", "lzw"],
        },
        Case {
            name: "tiff-16-zip",
            options: tiff(BitDepth::Sixteen, TiffCompression::Zip),
            flags: &["--format", "tiff", "--bits", "16", "--compression", "zip"],
        },
        Case {
            name: "tiff-16-none",
            options: tiff(BitDepth::Sixteen, TiffCompression::None),
            flags: &["--format", "tiff", "--bits", "16", "--compression", "none"],
        },
        Case {
            // No `--compression`: both paths take the default, ZIP.
            name: "tiff-default-compression",
            options: ExportOptions {
                format: FormatKind::Tiff,
                ..ExportOptions::default()
            },
            flags: &["--format", "tiff"],
        },
        Case {
            name: "png-8",
            options: png(BitDepth::Eight),
            flags: &["--format", "png", "--bits", "8"],
        },
        Case {
            name: "png-16",
            options: png(BitDepth::Sixteen),
            flags: &["--format", "png", "--bits", "16"],
        },
        Case {
            name: "png-16-rec2020-long-edge",
            options: ExportOptions {
                color_space: ColorSpace::Rec2020,
                size: Size::LongEdge { px: 100 },
                ..png(BitDepth::Sixteen)
            },
            flags: &[
                "--format",
                "png",
                "--bits",
                "16",
                "--colour-space",
                "rec2020",
                "--long-edge",
                "100",
            ],
        },
        Case {
            name: "dng",
            options: ExportOptions {
                format: FormatKind::Dng,
                ..ExportOptions::default()
            },
            flags: &["--format", "dng"],
        },
    ]
}

#[test]
fn every_format_is_byte_identical_through_the_app_path_and_the_binary() {
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    let app = App::open(&[&arw]);
    for case in cases() {
        let app_dir = sb.root().join("app").join(case.name);
        let cli_dir = sb.root().join("cli").join(case.name);
        let from_app = app.export(case.options.clone(), &app_dir);
        let from_cli = cli_export(&sb, &[&arw], case.flags, &cli_dir);
        assert_same_files(&from_app, &from_cli, case.name);
        // Nothing but the file in either folder.
        assert_eq!(names_in(&app_dir).len(), 1, "{}", case.name);
        assert_eq!(names_in(&cli_dir).len(), 1, "{}", case.name);
    }
}

/// The GPU leg: the same eleven cases with the device attached to the app's core and `YELLOWMOON_GPU=on` for the binary.
#[test]
fn every_format_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    let Some(app) = App::open_on_device(&[&arw]) else {
        return;
    };
    for case in cases() {
        let app_dir = sb.root().join("app").join(case.name);
        let cli_dir = sb.root().join("cli").join(case.name);
        let from_app = app.export(case.options.clone(), &app_dir);
        let from_cli = cli_export_env(
            &sb,
            &[&arw],
            case.flags,
            &cli_dir,
            &[("YELLOWMOON_GPU", "on")],
        );
        assert_same_files(&from_app, &from_cli, case.name);
        assert_eq!(names_in(&app_dir).len(), 1, "{}", case.name);
        assert_eq!(names_in(&cli_dir).len(), 1, "{}", case.name);
    }
}

/// A floating-point DNG (`docs/38` section 32): 32-bit samples in file units, white level 1, with
/// values above white in the left third. A small noisy scene, so the render is a real picture.
fn float_dng(sb: &Sandbox, name: &str) -> PathBuf {
    use ym_raw::testgen::{DngBuilder, DngCfa};
    let (w, h) = (96u32, 72u32);
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut noise = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let mut samples = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (f64::from(x) / f64::from(w), f64::from(y) / f64::from(h));
            let c = [0.55, 0.8, 0.45][((x & 1) + (y & 1)) as usize];
            let lum = c * (1.5 - 1.3 * fx) * (0.85 + 0.15 * (fy * 9.0).sin());
            samples.push(lum * (1.0 + 0.004 * noise()) + 1e-4 * noise());
        }
    }
    let bytes = DngBuilder::cfa(w, h, DngCfa::bayer("RGGB"))
        .sample_type(32, true)
        .white_level(vec![1.0])
        .samples(samples)
        .build();
    let path = sb.photos().join(name);
    std::fs::create_dir_all(sb.photos()).expect("photos folder");
    std::fs::write(&path, bytes).expect("write the float DNG");
    path
}

/// A DNG with floating-point samples is the same file through the app path and the binary (JPEG, a
/// 16-bit TIFF and a DNG; the CPU leg and the device leg).
fn float_dng_leg(device: bool) {
    let sb = Sandbox::new();
    let dng = float_dng(&sb, "float.dng");
    let app = if device {
        let Some(app) = App::open_on_device(&[&dng]) else {
            return;
        };
        app
    } else {
        App::open(&[&dng])
    };
    let env: &[(&str, &str)] = if device {
        &[("YELLOWMOON_GPU", "on")]
    } else {
        &[]
    };
    for case in cases()
        .into_iter()
        .filter(|c| matches!(c.name, "jpeg" | "tiff-16-lzw" | "dng"))
    {
        let app_dir = sb.root().join("app").join(case.name);
        let cli_dir = sb.root().join("cli").join(case.name);
        let from_app = app.export(case.options.clone(), &app_dir);
        let from_cli = if device {
            cli_export_env(&sb, &[&dng], case.flags, &cli_dir, env)
        } else {
            cli_export(&sb, &[&dng], case.flags, &cli_dir)
        };
        assert_same_files(&from_app, &from_cli, &format!("float DNG, {}", case.name));
        assert!(
            bytes(&from_cli[0]).len() > 1000,
            "{} is a picture",
            case.name
        );
    }
}

#[test]
fn a_float_dng_is_byte_identical_through_the_app_path_and_the_binary() {
    float_dng_leg(false);
}

#[test]
fn a_float_dng_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    float_dng_leg(true);
}

/// A four-plane LinearRaw DNG (`docs/38` section 35): an RGBE-like sensor, one black and one white
/// level per plane, a smooth scene with a little noise. `float` writes 32-bit samples in file units.
fn linear4_dng(sb: &Sandbox, name: &str, float: bool) -> PathBuf {
    use ym_raw::testgen::DngBuilder;
    use ym_raw::testgen::dng::{DngColour, DngShape};
    let (w, h) = (96u32, 72u32);
    let cm: [[f64; 3]; 4] = [
        [1.00, -0.25, -0.10],
        [-0.30, 1.05, 0.10],
        [0.02, -0.15, 0.90],
        [-0.20, 0.60, 0.45],
    ];
    let d65 = [0.9505, 1.0, 1.089];
    let neutral: Vec<f64> = cm
        .iter()
        .map(|r| r.iter().zip(d65).map(|(a, b)| a * b).sum())
        .collect();
    let top = neutral.iter().copied().fold(0.0, f64::max);
    let colour = DngColour {
        color_matrix: [Some(cm.iter().flatten().copied().collect()), None],
        illuminant: [Some(21), None],
        as_shot_neutral: Some(neutral.iter().map(|n| n / top).collect()),
        ..DngColour::default()
    };
    let (black, white) = if float {
        ([0.0; 4], [1.0; 4])
    } else {
        (
            [256.0, 260.0, 264.0, 268.0],
            [4000.0, 4020.0, 4040.0, 4060.0],
        )
    };
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut noise = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let mut samples = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (f64::from(x) / f64::from(w), f64::from(y) / f64::from(h));
            for p in 0..4 {
                let v = (0.1 + 0.6 * fx * (1.0 - 0.3 * p as f64 * fy) + 0.05 * (fy * 7.0).sin())
                    * (1.0 + 0.004 * noise());
                let v = black[p] + v * (white[p] - black[p]);
                samples.push(if float { v } else { v.round() });
            }
        }
    }
    let mut b = DngBuilder::linear(w, h, 4)
        .samples(samples)
        .black_level([1, 1], black.to_vec())
        .white_level(white.to_vec())
        .colour(Some(colour));
    b.shape = DngShape::Linear {
        colors: vec![0, 1, 2, 3],
    };
    if float {
        b = b.sample_type(32, true);
    }
    let path = sb.photos().join(name);
    std::fs::create_dir_all(sb.photos()).expect("photos folder");
    std::fs::write(&path, b.build()).expect("write the four-plane DNG");
    path
}

/// A four-plane LinearRaw DNG is the same file through the app path and the binary (JPEG, a 16-bit
/// TIFF and a DNG; u16 and f32 samples; the CPU leg and the device leg).
fn linear4_leg(device: bool, float: bool) {
    let sb = Sandbox::new();
    let dng = linear4_dng(&sb, "linear4.dng", float);
    dng_leg(
        &sb,
        &dng,
        device,
        &format!("four-plane DNG (float {float})"),
    );
}

/// The three formats of one DNG through the app path and the binary, on the CPU or on the device.
fn dng_leg(sb: &Sandbox, dng: &Path, device: bool, what: &str) {
    let app = if device {
        let Some(app) = App::open_on_device(&[dng]) else {
            return;
        };
        app
    } else {
        App::open(&[dng])
    };
    let env: &[(&str, &str)] = if device {
        &[("YELLOWMOON_GPU", "on")]
    } else {
        &[]
    };
    for case in cases()
        .into_iter()
        .filter(|c| matches!(c.name, "jpeg" | "tiff-16-lzw" | "dng"))
    {
        let app_dir = sb.root().join("app").join(case.name);
        let cli_dir = sb.root().join("cli").join(case.name);
        let from_app = app.export(case.options.clone(), &app_dir);
        let from_cli = if device {
            cli_export_env(sb, &[dng], case.flags, &cli_dir, env)
        } else {
            cli_export(sb, &[dng], case.flags, &cli_dir)
        };
        assert_same_files(&from_app, &from_cli, &format!("{what}, {}", case.name));
        assert!(
            bytes(&from_cli[0]).len() > 1000,
            "{} is a picture",
            case.name
        );
    }
}

/// The converter's real files (`testdata/dng-converter-4c`, `crates/ym-core/tests/dng_linear_planes_real.rs`): a
/// four-plane LinearRaw DNG and a four-colour mosaic DNG of the same photo, through the app path and the binary.
/// Skipped when the files are absent.
fn real_leg(device: bool) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/dng-converter-4c");
    for (set, id) in [("linear", "pro70"), ("default", "pro70")] {
        let dng = dir.join(set).join(format!("{id}.dng"));
        if !dng.is_file() {
            assert!(
                std::env::var_os("YM_REQUIRE_DNG_CONVERTER").is_none(),
                "{} is required (YM_REQUIRE_DNG_CONVERTER)",
                dng.display()
            );
            eprintln!("SKIPPED: {} is absent", dng.display());
            return;
        }
        let sb = Sandbox::new();
        dng_leg(&sb, &dng, device, &format!("converter {set}/{id}"));
    }
}

#[test]
fn a_four_plane_dng_is_byte_identical_through_the_app_path_and_the_binary() {
    linear4_leg(false, false);
    linear4_leg(false, true);
}

#[test]
fn a_four_plane_dng_is_byte_identical_through_the_app_path_and_the_binary_on_the_device() {
    linear4_leg(true, false);
    linear4_leg(true, true);
}

#[test]
fn a_real_converter_four_colour_dng_is_byte_identical_through_the_app_path_and_the_binary() {
    real_leg(false);
}

#[test]
fn a_real_converter_four_colour_dng_is_byte_identical_through_the_app_path_and_the_binary_on_the_device()
 {
    real_leg(true);
}

/// The Apple Auto leg (`docs/19` section 7): the app's core with the test advisor and the binary with
/// `YELLOWMOON_TEST_APPLE_AUTO=fake` ask the same question about the same picture, get the same
/// answer and write the same bytes, for a finished picture, a 16-bit TIFF and a DNG, one photo and a
/// folder of two (a burst shares its answers). The files record Apple Auto (`ym:Auto` `apple`), so
/// this is not today's picture with another name.
#[test]
fn apple_auto_gives_the_same_files_through_the_app_path_and_the_binary() {
    let sb = Sandbox::new();
    let a = sb.arw("a.ARW");
    let b = sb.arw_sized("b.ARW", 128, 96, 7);
    let app = App::open_with_fake_advisor(&[&a, &b]);
    assert!(app.core.auto_status().active, "the app's Apple Auto acts");
    assert!(
        app.core.session.apple_auto_asks() >= 2,
        "both photos were asked"
    );
    let fake = [common::FAKE_APPLE_AUTO];
    for case in cases()
        .into_iter()
        .filter(|c| matches!(c.name, "jpeg" | "tiff-16-lzw" | "dng"))
    {
        let app_dir = sb.root().join("app").join(case.name);
        let cli_dir = sb.root().join("cli").join(case.name);
        let from_app = app.export(case.options.clone(), &app_dir);
        let from_cli = cli_export_env(&sb, &[&sb.photos()], case.flags, &cli_dir, &fake);
        assert_same_files(&from_app, &from_cli, &format!("Apple Auto, {}", case.name));
        for file in &from_cli {
            let text = String::from_utf8_lossy(&bytes(file)).into_owned();
            assert!(
                text.contains("<ym:Auto>apple</ym:Auto>") && text.contains("<ym:AutoAdvisor>"),
                "{} records Apple Auto",
                file.display()
            );
        }
    }
    // And the answer changed the picture: the same photo without Apple Auto is another file.
    let plain = cli_export(&sb, &[&a], &["--format", "jpeg"], &sb.root().join("plain"));
    let with = sb.root().join("cli").join("jpeg").join("a_signature.jpg");
    assert_ne!(bytes(&plain[0]), bytes(&with));
}

/// The Claude Code leg (`docs/22` section 14.4): the app's core with the in-process fake of the program
/// and the binary with `YELLOWMOON_TEST_AUTO_PROVIDERS=claude=available` and `--auto-provider claude`
/// ask the same question about the same picture, get the same answer and write the same bytes, for a
/// finished picture, a 16-bit TIFF and a DNG, one photo and a folder of two. The files record
/// `ym:Auto` `claude` and a `ym:AutoAdvisor` that says the answer is not reproducible.
#[test]
fn claude_code_gives_the_same_files_through_the_app_path_and_the_binary() {
    let sb = Sandbox::new();
    let a = sb.arw("a.ARW");
    let b = sb.arw_sized("b.ARW", 128, 96, 7);
    let app = App::open_with_fake_claude(&[&a, &b]);
    let status = app.core.auto_status();
    assert!(status.active, "the app's Claude Code acts");
    assert_eq!(status.effective, AutoProvider::Claude);
    assert!(
        app.core.session.apple_auto_asks() >= 2,
        "both photos were asked"
    );
    let hook = [(common::AUTO_PROVIDERS_ENV, "claude=available")];
    for case in cases()
        .into_iter()
        .filter(|c| matches!(c.name, "jpeg" | "tiff-16-lzw" | "dng"))
    {
        let app_dir = sb.root().join("app").join(case.name);
        let cli_dir = sb.root().join("cli").join(case.name);
        let from_app = app.export(case.options.clone(), &app_dir);
        let mut flags = vec!["--auto-provider", "claude"];
        flags.extend_from_slice(case.flags);
        let from_cli = cli_export_env(&sb, &[&sb.photos()], &flags, &cli_dir, &hook);
        assert_same_files(&from_app, &from_cli, &format!("Claude Code, {}", case.name));
        for file in &from_cli {
            let text = String::from_utf8_lossy(&bytes(file)).into_owned();
            assert!(
                text.contains("<ym:Auto>claude</ym:Auto>")
                    && text.contains("<ym:AutoAdvisor>")
                    && text.contains("&quot;provider&quot;:&quot;claude&quot;")
                    && text.contains("&quot;reproducible&quot;:false"),
                "{} records Claude Code",
                file.display()
            );
        }
    }
}

/// Both sides see the same policy result: with `--cpu` neither side touches a device, so the CPU leg is the CPU
/// reference even where `auto` would pick a graphics card.
#[test]
fn the_cpu_leg_asks_for_no_device_on_either_side() {
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    let out = sb
        .ym()
        .env("YELLOWMOON_GPU", "on")
        .args([
            "render",
            "--cpu",
            "--json",
            "--quiet",
            "--auto-provider",
            "yellowmoon",
        ])
        .arg(&arw)
        .arg("--out")
        .arg(sb.root().join("json"))
        .assert()
        .success();
    let text = String::from_utf8(out.get_output().stdout.clone()).expect("utf-8");
    let v: serde_json::Value = serde_json::from_str(text.trim()).expect("one JSON object");
    assert_eq!(v["device"], "cpu", "--cpu beats YELLOWMOON_GPU=on: {text}");
    let app = App::open(&[&arw]);
    assert!(
        app.core.renderer.options().gpu.is_none(),
        "the app side of the CPU leg has no device"
    );
}

#[test]
fn a_folder_of_photos_with_the_name_template_and_seq_is_identical_too() {
    let sb = Sandbox::new();
    let a = sb.arw("a.ARW");
    let b = sb.arw_sized("b.ARW", 128, 96, 7);
    let app = App::open(&[&a, &b]);
    let options = ExportOptions {
        name_template: "{seq}-{name}-{camera}".to_owned(),
        ..ExportOptions::default()
    };
    let from_app = app.export(options, &sb.root().join("app"));
    let from_cli = cli_export(
        &sb,
        &[&sb.photos()],
        &["--name", "{seq}-{name}-{camera}"],
        &sb.root().join("cli"),
    );
    assert_same_files(&from_app, &from_cli, "folder");
    let names = names_in(&sb.root().join("cli"));
    assert_eq!(names, ["001-a-sony-a7r-iv.jpg", "002-b-sony-a7r-iv.jpg"]);
}

/// The synthetic photos of the other cases are one export tile (1024 px) each. This one is three
/// tiles wide and two high, with a lens crop and a different number of decode threads on the CLI
/// side: the tile seams and the thread layout are part of the bit-identity contract
/// (`docs/01`, "the app and the CLI must both keep the defaults").
#[test]
fn a_photo_of_several_export_tiles_is_identical_whatever_the_thread_layout() {
    let sb = Sandbox::new();
    let arw = sb.arw_sized("big.ARW", 2100, 1100, 9);
    let app = App::open(&[&arw]);
    let png = ExportOptions {
        format: FormatKind::Png,
        bit_depth: BitDepth::Sixteen,
        ..ExportOptions::default()
    };
    let from_app = app.export(png, &sb.root().join("app"));
    let from_cli = cli_export(
        &sb,
        &[&arw],
        &["--format", "png", "--bits", "16", "--jobs", "1"],
        &sb.root().join("cli"),
    );
    assert_same_files(&from_app, &from_cli, "several tiles");
    let again = cli_export(
        &sb,
        &[&arw],
        &["--format", "png", "--bits", "16", "--jobs", "3"],
        &sb.root().join("again"),
    );
    assert_same_files(&from_cli, &again, "jobs 1 and 3");
}

#[test]
fn settings_given_as_options_are_the_settings_of_the_app() {
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    let app = App::open(&[&arw]);
    let patch: SettingsPatch = serde_json::from_value(common::field_patch(serde_json::json!({
        "look_intensity": 80.0,
        "exposure": { "kind": "manual", "ev": 0.5 },
        "contrast": 20.0,
        "saturation": -10.0,
        "white_balance": { "kind": "manual", "kelvin": 5200.0, "tint": 3.0 },
        "sharpen": { "kind": "manual", "amount": 90.0, "radius_px": 1.0 },
        "noise_reduction": { "kind": "manual", "luminance": 10.0, "color": 20.0, "detail": 30.0 },
        "rolloff": { "highlights": 0.3, "low_light": 0.6 },
        "decode": { "chromatic_aberration": false },
        "highlights": 15.0,
        "black": -5.0
    })))
    .expect("patch");
    app.core
        .session
        .update_settings(app.photo, &patch)
        .expect("settings");
    let png = ExportOptions {
        format: FormatKind::Png,
        bit_depth: BitDepth::Sixteen,
        ..ExportOptions::default()
    };
    let from_app = app.export(png, &sb.root().join("app"));
    let from_cli = cli_export(
        &sb,
        &[&arw],
        &[
            "--format",
            "png",
            "--intensity",
            "80",
            "--exposure",
            "0.5",
            "--contrast",
            "20",
            "--saturation",
            "-10",
            "--wb",
            "5200,3",
            "--sharpen",
            "90,1.0",
            "--nr",
            "10,20,30",
            "--rolloff",
            "0.3,0.6",
            "--no-ca",
            "--highlights",
            "15",
            "--black",
            "-5",
        ],
        &sb.root().join("cli"),
    );
    assert_same_files(&from_app, &from_cli, "settings as options");
    // And the options really changed the picture: the same photo with its defaults differs.
    let plain = cli_export(&sb, &[&arw], &["--format", "png"], &sb.root().join("plain"));
    assert_ne!(bytes(&plain[0]), bytes(&from_cli[0]));
}

/// Output sharpening (Detail › Sharpening › Output) is part of the bit-identity contract: the app
/// and the CLI write the same bytes with a non-default amount and with none, at full size and
/// after a resize, whatever the thread layout. The default (100) is what every other case of this
/// file already runs.
#[test]
fn output_sharpening_is_byte_identical_through_the_app_path_and_the_binary() {
    let sb = Sandbox::new();
    let arw = sb.arw_sized("big.ARW", 1300, 900, 5);
    let app = App::open(&[&arw]);
    for (amount, long_edge) in [
        (35.0_f64, None),
        (0.0, None),
        (150.0, Some(500_u32)),
        (0.0, Some(500)),
    ] {
        app.core
            .session
            .update_settings(
                app.photo,
                &SettingsPatch::default().and(
                    NodeId::Output,
                    NodePatch {
                        output_sharpening: Some(amount),
                        ..NodePatch::default()
                    },
                ),
            )
            .expect("settings");
        let png = ExportOptions {
            format: FormatKind::Png,
            bit_depth: BitDepth::Sixteen,
            size: long_edge.map_or(Size::Full, |px| Size::LongEdge { px }),
            ..ExportOptions::default()
        };
        let name = format!("{amount}-{long_edge:?}");
        let from_app = app.export(png, &sb.root().join("app").join(&name));
        let amount_text = amount.to_string();
        let edge_text = long_edge.map(|px| px.to_string());
        let mut flags = vec![
            "--format",
            "png",
            "--bits",
            "16",
            "--output-sharpening",
            &amount_text,
        ];
        if let Some(px) = &edge_text {
            flags.extend(["--long-edge", px]);
        }
        let mut one = flags.clone();
        one.extend(["--jobs", "1"]);
        let from_cli = cli_export(&sb, &[&arw], &one, &sb.root().join("cli").join(&name));
        assert_same_files(&from_app, &from_cli, &format!("output sharpening {name}"));
        let mut four = flags;
        four.extend(["--jobs", "4"]);
        let again = cli_export(&sb, &[&arw], &four, &sb.root().join("again").join(&name));
        assert_same_files(&from_cli, &again, &format!("jobs 1 and 4, {name}"));
    }
    // And the amount changes the picture: the same photo at 0 and at 35 differ.
    let at = |name: &str| bytes(&sb.root().join("cli").join(name).join("big_signature.png"));
    assert_ne!(at("35-None"), at("0-None"));
    // A DNG is the same bytes whatever the amount, apart from the settings the XMP records.
    let dng = |amount: &str, dir: &str| {
        cli_export(
            &sb,
            &[&arw],
            &["--format", "dng", "--output-sharpening", amount],
            &sb.root().join(dir),
        )
    };
    let (d100, d200) = (dng("100", "dng100"), dng("200", "dng200"));
    let (a, b) = (bytes(&d100[0]), bytes(&d200[0]));
    assert_eq!(a.len(), b.len(), "the XMP text has the same length");
    let differing = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    assert!(
        differing < 8,
        "only the recorded number differs, not the pixels ({differing} bytes)"
    );
}

#[test]
fn a_settings_file_is_the_same_settings_as_the_apps() {
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    let app = App::open(&[&arw]);
    // A settings document with curves, colour balance and a crop: things no option can say.
    let doc = common::field_doc(serde_json::json!({
        "exposure": { "kind": "manual", "ev": -0.25 },
        "color_balance": { "shadows": [0.1, -0.1], "midtones": [0.0, 0.0], "highlights": [-0.2, 0.15] },
        "curve": { "luma": [[0.0, 0.0], [0.25, 0.2], [0.75, 0.8], [1.0, 1.0]] },
        "crop": { "rect": { "x": 0.1, "y": 0.1, "width": 0.6, "height": 0.7 }, "angle_deg": 2.0, "aspect": "free" },
        "orientation": 90
    }));
    let (settings, clamped) =
        DevelopSettings::from_value(doc.clone(), &app.core.looks.effective_default())
            .expect("settings");
    assert!(clamped.is_empty(), "{clamped:?}");
    app.core
        .session
        .replace_settings(app.photo, settings)
        .expect("replace");
    let tiff = ExportOptions {
        format: FormatKind::Tiff,
        bit_depth: BitDepth::Eight,
        ..ExportOptions::default()
    };
    let from_app = app.export(tiff, &sb.root().join("app"));
    let file = sb.root().join("settings.json");
    std::fs::write(&file, doc.to_string()).expect("write");
    let from_cli = cli_export(
        &sb,
        &[&arw],
        &[
            "--format",
            "tiff",
            "--bits",
            "8",
            "--settings",
            file.to_str().expect("utf-8"),
        ],
        &sb.root().join("cli"),
    );
    assert_same_files(&from_app, &from_cli, "settings file");
}

/// A hand-written graph of three correctors beside Main, in the form of `docs/10`: a trim in the
/// first, a curve and a saturation in the second, a bypassed node and a grade in the third, and a dead
/// branch (node 7 reads Main and goes nowhere).
fn three_correctors() -> serde_json::Value {
    let picture = |from: serde_json::Value, to: serde_json::Value| {
        serde_json::json!({
            "from": { "node": from, "port": "picture" },
            "to": { "node": to, "port": "picture" }
        })
    };
    serde_json::json!({ "nodes": {
        "items": [
            { "id": "input", "exposure": { "kind": "manual", "ev": -0.25 } },
            { "id": 1, "grade": { "contrast": { "kind": "manual", "value": 10 } } },
            { "id": 2, "kind": "corrector", "pos": [1, 0], "name": "Warm",
              "trim": { "exposure_ev": 0.4, "temperature": 25, "tint": -8 } },
            { "id": 3, "kind": "corrector", "pos": [2, 0], "name": "Curve",
              "grade": { "curve": { "luma": [[0, 0], [0.25, 0.18], [0.6, 0.66], [1, 1]] },
                         "saturation": { "kind": "manual", "value": -15 } } },
            { "id": 4, "kind": "corrector", "pos": [3, 0], "bypass": true,
              "trim": { "exposure_ev": 3 } },
            { "id": 5, "kind": "corrector", "pos": [4, 0], "trim": { "exposure_ev": -0.2 },
              "grade": { "highlights": { "kind": "manual", "value": -20 } } },
            { "id": 7, "kind": "corrector", "pos": [1, 1], "trim": { "exposure_ev": -2 } }
        ],
        "links": [
            picture("input".into(), 1.into()),
            picture(1.into(), 2.into()),
            picture(2.into(), 3.into()),
            picture(3.into(), 4.into()),
            picture(4.into(), 5.into()),
            picture(5.into(), "output".into()),
            picture(1.into(), 7.into())
        ]
    } })
}

/// A hand-written graph of masked nodes, in the form of `docs/10` (N-10, N-13): node 2 has a Linear and a Radial
/// subtracted from it, node 3 a Colour range and a Brightness range (with the node's Invert off), node 4 reads
/// Main and goes nowhere with its picture but has a Radial, and its key output feeds node 5's key input (node 5
/// has a Linear subtracted of its own), and node 6 has a Brush row with Grow, Feather and Refine edges (a raster
/// mask, drawn into a plane and put through the raster pass). Node 4's mask, which feeds node 5's key input, is
/// a Radial added to a Background row (the photo's blur map cut at a level, the same raster pass after it).
fn masked_nodes() -> serde_json::Value {
    let picture = |from: serde_json::Value, to: serde_json::Value| {
        serde_json::json!({
            "from": { "node": from, "port": "picture" },
            "to": { "node": to, "port": "picture" }
        })
    };
    serde_json::json!({ "nodes": {
        "items": [
            { "id": 2, "kind": "corrector", "pos": [1, 0], "trim": { "exposure_ev": 0.6 },
              "masks": { "invert": false, "items": [
                  { "kind": "linear", "mode": "add", "center": [0.5, 0.45], "angle_deg": 20, "feather": 0.3 },
                  { "kind": "radial", "mode": "subtract", "center": [0.6, 0.5], "radii": [0.15, 0.1],
                    "angle_deg": -30, "feather": 0.4, "opacity": 0.8 }
              ] } },
            { "id": 3, "kind": "corrector", "pos": [2, 0],
              "grade": { "saturation": { "kind": "manual", "value": -40 },
                         "contrast": { "kind": "manual", "value": 25 } },
              "masks": { "invert": false, "items": [
                  { "kind": "color_range", "mode": "add", "center": [0, 0], "width": 0.12, "softness": 0.6 },
                  { "kind": "brightness_range", "mode": "add", "low": 0.15, "high": 0.8, "softness": 0.4 }
              ] } },
            { "id": 4, "kind": "corrector", "pos": [1, 1], "trim": { "exposure_ev": 1 },
              "masks": { "invert": false, "items": [
                  { "kind": "radial", "mode": "add", "center": [0.4, 0.5], "radii": [0.3, 0.2],
                    "angle_deg": 10, "feather": 0.5 },
                  { "kind": "background", "mode": "add", "level": 0.8, "softness": 0.4,
                    "feather": 0.15, "grow": 0.1, "refine": 0.5 }
              ] } },
            { "id": 5, "kind": "corrector", "pos": [3, 0], "trim": { "temperature": 40 },
              "grade": { "saturation": { "kind": "manual", "value": 35 } },
              "masks": { "invert": false, "items": [
                  { "kind": "linear", "mode": "subtract", "center": [0.5, 0.7], "angle_deg": -15, "feather": 0.25 }
              ] } },
            { "id": 6, "kind": "corrector", "pos": [4, 0], "trim": { "exposure_ev": -0.3 },
              "masks": { "invert": false, "items": [
                  { "kind": "brush", "mode": "add", "feather": 0.25, "grow": 0.3, "refine": 0.5,
                    "strokes": [
                        { "size": 0.14, "hardness": 0.4, "erase": false,
                          "points": [[0.25, 0.4], [0.5, 0.55], [0.75, 0.45]] },
                        { "size": 0.05, "hardness": 1, "erase": true, "points": [[0.5, 0.55]] }
                    ] }
              ] } }
        ],
        "links": [
            picture("input".into(), 1.into()),
            picture(1.into(), 2.into()),
            picture(2.into(), 3.into()),
            picture(3.into(), 5.into()),
            picture(5.into(), 6.into()),
            picture(6.into(), "output".into()),
            picture(1.into(), 4.into()),
            { "from": { "node": 4, "port": "key" }, "to": { "node": 5, "port": "key" } }
        ]
    } })
}

/// The same document without its masks and its key links: what the masks are compared with.
fn without_masks(doc: &serde_json::Value) -> serde_json::Value {
    let mut doc = doc.clone();
    if let Some(items) = doc["nodes"]["items"].as_array_mut() {
        for item in items {
            if let Some(o) = item.as_object_mut() {
                o.remove("masks");
            }
        }
    }
    if let Some(links) = doc["nodes"]["links"].as_array_mut() {
        links.retain(|l| l["from"]["port"] != "key");
    }
    doc
}

/// What `three_correctors` is exported as through the app, then through the binary with the same
/// document as a `--settings` file: the same bytes, a picture that is not the default graph's, and
/// (with a device) a report that says nothing about nodes: the device runs them (N-04). `device` runs
/// the binary with `YELLOWMOON_GPU=on` and gives the app's core the device.
fn three_correctors_leg(device: bool) {
    graph_leg("three correctors", three_correctors(), 6, device);
}

/// A graph of nodes exported through the app and through the binary: the same bytes in every format, a
/// picture that is not the default graph's, and with masks a picture that is not the graph without them.
fn graph_leg(what: &str, doc: serde_json::Value, correctors: usize, device: bool) {
    graph_leg_with(what, doc, correctors, device, |_| {});
}

/// [`graph_leg`] that also hands the app, once it holds the graph, to `check` (a test that has to ask the core something about the
/// photo before the files are compared).
fn graph_leg_with(
    what: &str,
    doc: serde_json::Value,
    correctors: usize,
    device: bool,
    check: impl FnOnce(&App),
) {
    graph_leg_full(
        what,
        doc,
        correctors,
        device,
        None,
        true,
        Depth::Data,
        check,
    );
}

/// [`graph_leg_with`] with Subject and People made by `vision` on both sides (`None`: neither side can make them), and
/// `acts` saying whether the masks must change a pixel: a leg that asks this computer's own Vision about a synthetic gradient
/// may be told "nothing found", which is the same file as no row.
#[allow(
    clippy::too_many_arguments,
    reason = "one leg: the graph, its size, the device, the masks' sources and what to check"
)]
fn graph_leg_full(
    what: &str,
    doc: serde_json::Value,
    correctors: usize,
    device: bool,
    vision: Option<Vision>,
    acts: bool,
    depth: Depth,
    check: impl FnOnce(&App),
) {
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    let slot = if device {
        let slot = ym_apple::gpu_opener(GpuPolicy::On, MemoryBudget::detect()).open();
        if slot.gpu().is_none() {
            assert!(
                !gpu_required_by_env(),
                "YM_REQUIRE_GPU is set but no device opened: {:?}",
                slot.missing_device_reason()
            );
            eprintln!("\n* GPU LEG SKIPPED in parity: no adapter\n");
            return;
        }
        Some(slot)
    } else {
        None
    };
    let app = App::open_complete(
        &data_dir(),
        &[&arw],
        DEFAULT_METHOD,
        slot,
        Auto::None,
        vision,
        depth,
    );
    let (settings, clamped) =
        DevelopSettings::from_value(doc.clone(), &app.core.looks.effective_default())
            .expect("settings");
    assert!(clamped.is_empty(), "{clamped:?}");
    assert_eq!(settings.nodes.corrector_count(), correctors);
    let (unmasked, _) =
        DevelopSettings::from_value(without_masks(&doc), &app.core.looks.effective_default())
            .expect("settings without masks");
    let file = sb.root().join("nodes.json");
    std::fs::write(&file, doc.to_string()).expect("write");
    let mut env_pairs: Vec<(&str, &str)> = Vec::new();
    if device {
        env_pairs.push(("YELLOWMOON_GPU", "on"));
    }
    if let Some(v) = vision {
        env_pairs.push(v.env());
    }
    if depth == Depth::Fake {
        env_pairs.push(common::FAKE_DEPTH);
    }
    if depth == Depth::FakeFaces {
        env_pairs.push(common::FAKE_FACES);
    }
    if depth == Depth::Surface {
        env_pairs.push(common::FAKE_SURFACE);
    }
    if depth == Depth::Removal {
        env_pairs.push((ym_core::pipeline::TEST_REMOVAL_ENV, REMOVAL_DOUBLE));
    }
    let env: &[(&str, &str)] = &env_pairs;
    let default_graph = app.export(
        ExportOptions {
            format: FormatKind::Tiff,
            bit_depth: BitDepth::Sixteen,
            ..ExportOptions::default()
        },
        &sb.root().join("app-default"),
    );
    let without = if doc.to_string().contains("\"masks\"") {
        app.core
            .session
            .replace_settings(app.photo, unmasked)
            .expect("replace");
        Some(app.export(
            ExportOptions {
                format: FormatKind::Tiff,
                bit_depth: BitDepth::Sixteen,
                ..ExportOptions::default()
            },
            &sb.root().join("app-unmasked"),
        ))
    } else {
        None
    };
    app.core
        .session
        .replace_settings(app.photo, settings)
        .expect("replace");
    check(&app);
    let mut cases = vec![
        ("jpeg", ExportOptions::default(), vec!["--format", "jpeg"]),
        (
            "tiff16",
            ExportOptions {
                format: FormatKind::Tiff,
                bit_depth: BitDepth::Sixteen,
                ..ExportOptions::default()
            },
            vec!["--format", "tiff", "--bits", "16"],
        ),
        (
            "dng",
            ExportOptions {
                format: FormatKind::Dng,
                ..ExportOptions::default()
            },
            vec!["--format", "dng"],
        ),
    ];
    if matches!(depth, Depth::Surface | Depth::Removal | Depth::RemovalReal) {
        // The Relight and Object Removal nodes are checked in the four formats of `docs/36` and `docs/37` section 9.
        cases.push((
            "png16",
            ExportOptions {
                format: FormatKind::Png,
                bit_depth: BitDepth::Sixteen,
                ..ExportOptions::default()
            },
            vec!["--format", "png", "--bits", "16"],
        ));
    }
    for (name, options, flags) in cases {
        let from_app = app.export(options, &sb.root().join(format!("app-{name}")));
        let mut args = flags;
        args.extend(["--settings", file.to_str().expect("utf-8")]);
        let from_cli = cli_export_env(
            &sb,
            &[&arw],
            &args,
            &sb.root().join(format!("cli-{name}")),
            env,
        );
        assert_same_files(&from_app, &from_cli, &format!("{what}, {name}"));
        if name == "tiff16" {
            // The nodes did something: not the default graph's picture.
            assert!(
                bytes(&from_app[0]) != bytes(&default_graph[0]),
                "the nodes changed no pixel"
            );
            // And the masks did something: not the graph without them.
            if let Some(without) = &without {
                if acts {
                    assert!(
                        bytes(&from_app[0]) != bytes(&without[0]),
                        "the masks changed no pixel"
                    );
                } else {
                    eprintln!(
                        "[vision] {what}: the masks {} a pixel",
                        if bytes(&from_app[0]) == bytes(&without[0]) {
                            "changed no"
                        } else {
                            "changed"
                        }
                    );
                }
            }
        }
    }
    if device {
        // The binary's report says nothing about the nodes: the device rendered them.
        let out = sb
            .ym()
            .envs(env.iter().copied())
            .args([
                "render",
                "--json",
                "--format",
                "jpeg",
                "--auto-provider",
                "yellowmoon",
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
            "{notes:?}"
        );
    }
}

#[test]
fn three_correctors_are_the_same_files_through_the_app_path_and_the_binary() {
    three_correctors_leg(false);
}

/// A Reference Grade container (`docs/35`, AG-04): Main, then a container at Strength 60 % holding two correctors in a line, one
/// with a trim and one with a curve and a saturation. Through the app and through the binary the same bytes, and a picture that is
/// not the default graph's.
fn container_graph() -> serde_json::Value {
    let picture = |from: serde_json::Value, to: serde_json::Value| {
        serde_json::json!({
            "from": { "node": from, "port": "picture" },
            "to": { "node": to, "port": "picture" }
        })
    };
    serde_json::json!({ "nodes": {
        "items": [
            { "id": 1 },
            { "id": 2, "kind": "agent_grade", "pos": [1, 0], "name": "Matched", "strength": 0.6,
              "summary": "Warmer, with a softer curve.",
              "graph": {
                "items": [
                    { "id": "input" },
                    { "id": 1, "kind": "corrector", "pos": [0, 0], "name": "Warm", "note": "Warm it.",
                      "trim": { "exposure_ev": 0.4, "temperature": 25, "tint": -8 } },
                    { "id": 2, "kind": "corrector", "pos": [1, 0], "name": "Curve",
                      "grade": { "curve": { "luma": [[0, 0], [0.25, 0.18], [0.6, 0.66], [1, 1]] },
                                 "saturation": { "kind": "manual", "value": -15 } } },
                    { "id": "output" }
                ],
                "links": [
                    picture("input".into(), 1.into()),
                    picture(1.into(), 2.into()),
                    picture(2.into(), "output".into())
                ]
              } }
        ],
        "links": [
            picture("input".into(), 1.into()),
            picture(1.into(), 2.into()),
            picture(2.into(), "output".into())
        ]
    } })
}

#[test]
fn a_reference_grade_container_is_the_same_files_through_the_app_path_and_the_binary() {
    graph_leg("a container", container_graph(), 1, false);
}

/// Masks (N-10, N-13): a Linear and a Radial, a Colour range and a Brightness range, a node that only makes a mask
/// whose key feeds another (with a Background row cut from the photo's blur map, N-15), and a Brush row with Grow,
/// Feather and Refine edges: the app and the binary write the same bytes.
#[test]
fn masked_nodes_are_the_same_files_through_the_app_path_and_the_binary() {
    graph_leg("masked nodes", masked_nodes(), 6, false);
}

/// The first example of `docs/25` section 2.4: Main feeds Skin (more saturation in a Colour range) and Sky (a cooler trim under a
/// Linear mask), and both feed a Parallel that feeds the Output. The base is Main's picture.
fn parallel_example() -> serde_json::Value {
    serde_json::json!({ "nodes": {
      "items": [
        { "id": 2, "kind": "corrector", "name": "Skin", "pos": [1, -0.5],
          "grade": { "saturation": { "kind": "manual", "value": 15 } },
          "masks": { "invert": false, "items": [
            { "kind": "color_range", "center": [0.06, 0.04], "width": 0.05, "softness": 0.5 } ] } },
        { "id": 3, "kind": "corrector", "name": "Sky", "pos": [1, 0.5],
          "trim": { "temperature": -18 },
          "masks": { "invert": false, "items": [
            { "kind": "linear", "center": [0.5, 0.2], "angle_deg": 4, "feather": 0.25 } ] } },
        { "id": 4, "kind": "parallel", "pos": [2, 0] }
      ],
      "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 3, "port": "picture" } },
        { "from": { "node": 2, "port": "picture" }, "to": { "node": 4, "port": "picture.1" } },
        { "from": { "node": 3, "port": "picture" }, "to": { "node": 4, "port": "picture.2" } },
        { "from": { "node": 4, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
      ] } })
}

/// The second example of `docs/25` section 2.4: a Splitter, three correctors (Red lifted by 0.2 EV, Green untouched, Blue
/// lowered by 0.2 EV) and a Combiner.
fn splitter_example() -> serde_json::Value {
    serde_json::json!({ "nodes": {
      "items": [
        { "id": 2, "kind": "splitter", "pos": [1, 0] },
        { "id": 3, "kind": "corrector", "name": "Red", "pos": [2, -1], "trim": { "exposure_ev": 0.2 } },
        { "id": 4, "kind": "corrector", "name": "Green", "pos": [2, 0] },
        { "id": 5, "kind": "corrector", "name": "Blue", "pos": [2, 1], "trim": { "exposure_ev": -0.2 } },
        { "id": 6, "kind": "combiner", "pos": [3, 0] }
      ],
      "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 2, "port": "red" },     "to": { "node": 3, "port": "picture" } },
        { "from": { "node": 2, "port": "green" },   "to": { "node": 4, "port": "picture" } },
        { "from": { "node": 2, "port": "blue" },    "to": { "node": 5, "port": "picture" } },
        { "from": { "node": 3, "port": "picture" }, "to": { "node": 6, "port": "red" } },
        { "from": { "node": 4, "port": "picture" }, "to": { "node": 6, "port": "green" } },
        { "from": { "node": 5, "port": "picture" }, "to": { "node": 6, "port": "blue" } },
        { "from": { "node": 6, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
      ] } })
}

/// A Layer (Add at 80 %) of Warmth, a whole-photo corrector, under Glow, a corrector with a feathered Linear and a Radial mask
/// (screen 12 of `design/nodes/`): the Layer shows Glow's picture through Glow's mask, once.
fn layer_with_masked_inputs() -> serde_json::Value {
    serde_json::json!({ "nodes": {
      "items": [
        { "id": 2, "kind": "corrector", "name": "Warmth", "pos": [1, -0.5],
          "trim": { "temperature": 25, "exposure_ev": -0.1 } },
        { "id": 3, "kind": "corrector", "name": "Glow", "pos": [1, 0.5], "trim": { "exposure_ev": 0.9 },
          "masks": { "invert": false, "items": [
            { "kind": "linear", "mode": "add", "center": [0.5, 0.5], "angle_deg": 15, "feather": 0.5 },
            { "kind": "radial", "mode": "subtract", "center": [0.7, 0.5], "radii": [0.1, 0.1],
              "angle_deg": 0, "feather": 0.4 } ] } },
        { "id": 4, "kind": "layer", "name": "Layer", "pos": [2, 0], "mode": "add", "opacity": 0.8 }
      ],
      "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 3, "port": "picture" } },
        { "from": { "node": 2, "port": "picture" }, "to": { "node": 4, "port": "picture.1" } },
        { "from": { "node": 3, "port": "picture" }, "to": { "node": 4, "port": "picture.2" } },
        { "from": { "node": 4, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
      ] } })
}

/// The PNG 16 export of a graph through the app and through the binary: the same file (`graph_leg` covers JPEG, TIFF 16 and DNG).
fn png16_leg(what: &str, doc: &serde_json::Value, device: bool) {
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    let app = if device {
        let Some(app) = App::open_on_device(&[&arw]) else {
            return;
        };
        app
    } else {
        App::open(&[&arw])
    };
    let (settings, clamped) =
        DevelopSettings::from_value(doc.clone(), &app.core.looks.effective_default())
            .expect("settings");
    assert!(clamped.is_empty(), "{clamped:?}");
    app.core
        .session
        .replace_settings(app.photo, settings)
        .expect("replace");
    let file = sb.root().join("graph.json");
    std::fs::write(&file, doc.to_string()).expect("write");
    let options = ExportOptions {
        format: FormatKind::Png,
        bit_depth: BitDepth::Sixteen,
        ..ExportOptions::default()
    };
    let from_app = app.export(options, &sb.root().join("app-png"));
    let env: &[(&str, &str)] = if device {
        &[("YELLOWMOON_GPU", "on")]
    } else {
        &[]
    };
    let from_cli = cli_export_env(
        &sb,
        &[&arw],
        &[
            "--format",
            "png",
            "--bits",
            "16",
            "--settings",
            file.to_str().expect("utf-8"),
        ],
        &sb.root().join("cli-png"),
        env,
    );
    assert_same_files(&from_app, &from_cli, &format!("{what}, png16"));
}

/// Mixers, Splitters and Combiners (`docs/25` tasks X-04 and X-05): the two example files of section 2.4 and a Layer with
/// masked inputs are the same files through the app path and the binary, in JPEG, TIFF 16, PNG 16 and DNG.
#[test]
fn mixers_are_the_same_files_through_the_app_path_and_the_binary() {
    mixers_leg(false);
}

/// The device leg (X-05): the app's core has the device and the binary `YELLOWMOON_GPU=on`; the colour pass runs the mixers on
/// it on both sides, and the files are the same byte for byte.
#[test]
fn mixers_are_the_same_files_through_the_app_path_and_the_binary_on_the_device() {
    mixers_leg(true);
}

fn mixers_leg(device: bool) {
    for (what, doc, correctors) in [
        ("a parallel", parallel_example(), 3),
        ("a splitter and a combiner", splitter_example(), 4),
        ("a layer with masked inputs", layer_with_masked_inputs(), 3),
    ] {
        graph_leg(what, doc.clone(), correctors, device);
        png16_leg(what, &doc, device);
    }
}

/// A Film node (`docs/24` section 4.5) with a mask, halation and grain on, after Main (`docs/24` section 8, *App
/// against `ym`*).
fn film_node() -> serde_json::Value {
    serde_json::json!({ "nodes": { "items": [
        { "id": 2, "kind": "film", "pos": [1, 0], "film": { "stock": "kodak_portra_400", "exposure_ev": 0.3 },
          "print": { "lights": { "y": 4 } },
          "halation": { "amount": 200, "size": 110 }, "grain": { "amount": 150, "seed": 5 }, "strength": 90,
          "masks": { "invert": false, "items": [
              { "kind": "linear", "center": [0.5, 0.5], "angle_deg": 20, "feather": 0.4 } ] } }
    ], "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
    ] } })
}

/// The Film node's pictures are the app's and the binary's alike, in JPEG, TIFF 16 and DNG (`graph_leg`) and in PNG 16:
/// the CPU makes them on both sides (`docs/24` section 3.9).
#[test]
fn a_film_node_is_the_same_files_through_the_app_path_and_the_binary() {
    film_leg(false);
}

/// The device leg of the Film node (F-08b, `docs/24` section 3.9c): the app's core has the device and the binary
/// `YELLOWMOON_GPU=on`; the Film passes run on it on both sides, and the files are the same byte for byte.
#[test]
fn a_film_node_is_the_same_files_through_the_app_path_and_the_binary_on_the_device() {
    film_leg(true);
}

fn film_leg(device: bool) {
    graph_leg("a film node", film_node(), 1, device);
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    let app = if device {
        let Some(app) = App::open_on_device(&[&arw]) else {
            return;
        };
        app
    } else {
        App::open(&[&arw])
    };
    let (settings, clamped) =
        DevelopSettings::from_value(film_node(), &app.core.looks.effective_default())
            .expect("settings");
    assert!(clamped.is_empty(), "{clamped:?}");
    app.core
        .session
        .replace_settings(app.photo, settings)
        .expect("replace");
    let file = sb.root().join("film.json");
    std::fs::write(&file, film_node().to_string()).expect("write");
    let options = ExportOptions {
        format: FormatKind::Png,
        bit_depth: BitDepth::Sixteen,
        ..ExportOptions::default()
    };
    let from_app = app.export(options.clone(), &sb.root().join("app-png"));
    let env: &[(&str, &str)] = if device {
        &[("YELLOWMOON_GPU", "on")]
    } else {
        &[]
    };
    let from_cli = cli_export_env(
        &sb,
        &[&arw],
        &[
            "--format",
            "png",
            "--bits",
            "16",
            "--settings",
            file.to_str().expect("utf-8"),
        ],
        &sb.root().join("cli-png"),
        env,
    );
    assert_same_files(&from_app, &from_cli, "a film node, png16");
    // The file says which film data made it, and a repeat export is the same file.
    let xmp = String::from_utf8_lossy(&bytes(&from_app[0])).into_owned();
    assert!(
        xmp.contains(
            "<ym:FilmData>kodak_portra_400 on kodak_portra_endura; profiles 0.3.2; engine "
        )
    );
    let again = app.export(options, &sb.root().join("app-png-again"));
    assert_eq!(
        bytes(&again[0]),
        bytes(&from_app[0]),
        "a repeat export is the same file"
    );
}

/// The example file of `docs/32` section 5.1 as a graph (`docs/10`): skin pulled halfway to one orange, with the Colour range row
/// the first pick adds. Node 2, after Main.
fn uniform_example() -> serde_json::Value {
    serde_json::json!({ "nodes": {
      "items": [
        { "id": 2, "kind": "color_uniform", "name": "Uniform", "bypass": false, "pos": [1, 0],
          "target": { "hue_deg": 26.0, "saturation": 9.7, "lightness_ev": -0.03 },
          "compress": { "hue": 60.0, "saturation": 60.0, "lightness": 0.0 },
          "masks": { "invert": false, "items": [
            { "kind": "color_range", "mode": "add", "invert": false, "enabled": true, "opacity": 1,
              "center": [0.0875, 0.0423], "width": 0.05, "softness": 0.5 } ] } }
      ],
      "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
      ] } })
}

/// A Colour Uniform node with another mask on it, a feathered Linear and a brightness range, and all three amounts on, after a
/// corrector. The node's picture and key go on as for any node.
fn uniform_other_mask() -> serde_json::Value {
    serde_json::json!({ "nodes": {
      "items": [
        { "id": 2, "kind": "corrector", "pos": [1, 0], "grade": { "saturation": { "kind": "manual", "value": 30 } } },
        { "id": 3, "kind": "color_uniform", "name": "Cool", "pos": [2, 0],
          "target": { "hue_deg": 215.0, "saturation": 12.0, "lightness_ev": 0.4 },
          "compress": { "hue": 80.0, "saturation": 70.0, "lightness": 50.0 },
          "masks": { "invert": false, "items": [
            { "kind": "linear", "mode": "add", "center": [0.5, 0.45], "angle_deg": 20, "feather": 0.4 },
            { "kind": "brightness_range", "mode": "subtract", "low": 0.8, "high": 1.0, "softness": 0.4 } ] } }
      ],
      "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 2, "port": "picture" }, "to": { "node": 3, "port": "picture" } },
        { "from": { "node": 3, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
      ] } })
}

/// The example file of `docs/32` section 5.1 with the node's trim, grade and a luma curve (`docs/32` section 12a.3): the same
/// node, graded after the pull.
fn uniform_graded_example() -> serde_json::Value {
    let mut doc = uniform_example();
    doc["nodes"]["items"][0]["trim"] =
        serde_json::json!({ "exposure_ev": 0.5, "temperature": 0.0, "tint": 0.0 });
    doc["nodes"]["items"][0]["grade"] = serde_json::json!({
        "contrast": { "kind": "manual", "value": 15 },
        "saturation": { "kind": "manual", "value": -20 },
        "curve": { "luma": [[0, 0], [0.5, 0.55], [1, 1]] } });
    doc
}

/// Colour Uniform (`docs/32` section 8, *App against `ym`*, CU-06): the example file of section 5.1 and a node with another mask
/// are the same files through the app path and the binary, in JPEG, TIFF 16, DNG (`graph_leg`) and PNG 16.
#[test]
fn a_color_uniform_node_is_the_same_files_through_the_app_path_and_the_binary() {
    uniform_leg(false);
}

/// The device leg of Colour Uniform (CU-06): the app's core has the device and the binary `YELLOWMOON_GPU=on`; the colour pass
/// runs the node on it on both sides, and the files are the same byte for byte.
#[test]
fn a_color_uniform_node_is_the_same_files_through_the_app_path_and_the_binary_on_the_device() {
    uniform_leg(true);
}

fn uniform_leg(device: bool) {
    for (what, doc, correctors) in [
        ("the example file of docs/32", uniform_example(), 1),
        ("a node with another mask", uniform_other_mask(), 2),
        (
            "the example file graded (CG-05)",
            uniform_graded_example(),
            1,
        ),
    ] {
        graph_leg(what, doc.clone(), correctors, device);
        png16_leg(what, &doc, device);
    }
}

/// The `ym:Settings` round trip of a Colour Uniform node (CU-06): each format's file holds the node in its XMP, the settings the
/// file holds are a settings file `ym` reads, and rendering with them gives the same file again.
#[test]
fn the_settings_of_a_color_uniform_export_read_back_and_render_the_same_file() {
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    for (what, doc) in [
        ("the example file", uniform_example()),
        ("another mask", uniform_other_mask()),
    ] {
        let file = sb.root().join("graph.json");
        std::fs::write(&file, doc.to_string()).expect("write");
        for (name, flags) in [
            ("jpeg", vec!["--format", "jpeg"]),
            ("tiff16", vec!["--format", "tiff", "--bits", "16"]),
            ("png16", vec!["--format", "png", "--bits", "16"]),
            ("dng", vec!["--format", "dng"]),
        ] {
            let mut args = flags.clone();
            args.extend(["--settings", file.to_str().expect("utf-8")]);
            let first = cli_export(
                &sb,
                &[&arw],
                &args,
                &sb.root().join(format!("first-{name}")),
            );
            let read = ym_export::xmp::read_ym(&first[0])
                .expect("read")
                .unwrap_or_else(|| panic!("{what}, {name}: no ym:Settings"));
            let items = read.settings["nodes"]["items"].as_array().expect("items");
            let node = items
                .iter()
                .find(|i| i["kind"] == "color_uniform")
                .unwrap_or_else(|| panic!("{what}, {name}: the node is not in ym:Settings"));
            let want = doc["nodes"]["items"]
                .as_array()
                .expect("items")
                .iter()
                .find(|i| i["kind"] == "color_uniform")
                .expect("node");
            assert_eq!(node["target"], want["target"], "{what}, {name}");
            assert_eq!(node["compress"], want["compress"], "{what}, {name}");
            assert_eq!(
                node["masks"]["items"].as_array().map(Vec::len),
                want["masks"]["items"].as_array().map(Vec::len),
                "{what}, {name}"
            );
            let back = sb.root().join(format!("back-{name}.json"));
            std::fs::write(&back, read.settings.to_string()).expect("write");
            let mut args = flags;
            args.extend(["--settings", back.to_str().expect("utf-8")]);
            let again = cli_export(
                &sb,
                &[&arw],
                &args,
                &sb.root().join(format!("again-{name}")),
            );
            // The files differ in `ym:AutoFields` only (the first one's Auto fields are pinned numbers in the second), so the
            // settings the second file holds are the first's, and a PNG's pixels (from the first IDAT on) are the same bytes.
            let read_again = ym_export::xmp::read_ym(&again[0])
                .expect("read")
                .expect("ym:Settings");
            assert_eq!(read_again.settings, read.settings, "{what}, {name}");
            if name == "png16" {
                let pixels = |file: &Path| {
                    let all = bytes(file);
                    let at = all
                        .windows(4)
                        .position(|w| w == b"IDAT")
                        .expect("the image data");
                    all[at..].to_vec()
                };
                assert_eq!(pixels(&first[0]), pixels(&again[0]), "{what}, {name}");
            }
        }
    }
}

/// The example file of `docs/33` section 5.1 as a graph (`docs/10`): a 6-blade lens blur of everything but what a Radial row holds
/// (`invert`, with a feather), Respect mask edges on. Node 2, after Main.
fn blur_example() -> serde_json::Value {
    serde_json::json!({ "nodes": {
      "items": [
        { "id": 2, "kind": "blur", "name": "Blur", "bypass": false, "pos": [1, 0],
          "type": "lens",
          "soft": { "radius": 20 },
          "lens": { "radius": 50, "blades": 6, "rotation_deg": 15, "highlights": 60 },
          "motion": { "length": 20, "angle_deg": 0 },
          "zoom": { "amount": 20, "center": [0.5, 0.5] },
          "respect_mask_edges": true,
          "masks": { "invert": false, "items": [
            { "kind": "radial", "mode": "add", "invert": true, "enabled": true, "opacity": 1, "feather": 0.08 } ] } }
      ],
      "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
      ] } })
}

/// A Zoom Blur node with another mask on it, a feathered Linear and a brightness range taken away, a centre that is not the
/// middle and Respect mask edges off, after a corrector. The other types' groups are in the file with values of their own.
fn blur_other_mask() -> serde_json::Value {
    serde_json::json!({ "nodes": {
      "items": [
        { "id": 2, "kind": "corrector", "pos": [1, 0], "grade": { "saturation": { "kind": "manual", "value": 30 } } },
        { "id": 3, "kind": "blur", "name": "Rush", "pos": [2, 0],
          "type": "zoom",
          "soft": { "radius": 35 },
          "lens": { "radius": 10, "blades": 0, "rotation_deg": 0, "highlights": 0 },
          "motion": { "length": 45, "angle_deg": 30 },
          "zoom": { "amount": 60, "center": [0.3, 0.6] },
          "respect_mask_edges": false,
          "masks": { "invert": false, "items": [
            { "kind": "linear", "mode": "add", "center": [0.5, 0.45], "angle_deg": 20, "feather": 0.4 },
            { "kind": "brightness_range", "mode": "subtract", "low": 0.8, "high": 1.0, "softness": 0.4 } ] } }
      ],
      "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 2, "port": "picture" }, "to": { "node": 3, "port": "picture" } },
        { "from": { "node": 3, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
      ] } })
}

/// A Soft Blur node (BL-06) on a Radial row and a Linear row, Respect mask edges on, after Main: the type that runs on the device.
/// The radius is wide enough for the coarse grid on the test photo.
fn blur_soft_example() -> serde_json::Value {
    serde_json::json!({ "nodes": {
      "items": [
        { "id": 2, "kind": "blur", "name": "Soft", "pos": [1, 0],
          "type": "soft",
          "soft": { "radius": 70 },
          "lens": { "radius": 20, "blades": 0, "rotation_deg": 0, "highlights": 0 },
          "motion": { "length": 20, "angle_deg": 0 },
          "zoom": { "amount": 20, "center": [0.5, 0.5] },
          "respect_mask_edges": true,
          "masks": { "invert": false, "items": [
            { "kind": "radial", "mode": "add", "invert": true, "enabled": true, "opacity": 1, "feather": 0.1 },
            { "kind": "linear", "mode": "subtract", "center": [0.5, 0.8], "angle_deg": 10, "feather": 0.3 } ] } }
      ],
      "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
      ] } })
}

/// A Motion Blur node (BL-08) on a Radial row and a Linear row, Respect mask edges on, after Main: a line of 40 px at 20 degrees on
/// the test photo, a type that runs on the device.
fn blur_motion_example() -> serde_json::Value {
    serde_json::json!({ "nodes": {
      "items": [
        { "id": 2, "kind": "blur", "name": "Motion", "pos": [1, 0],
          "type": "motion",
          "soft": { "radius": 20 },
          "lens": { "radius": 20, "blades": 0, "rotation_deg": 0, "highlights": 0 },
          "motion": { "length": 70, "angle_deg": 20 },
          "zoom": { "amount": 20, "center": [0.5, 0.5] },
          "respect_mask_edges": true,
          "masks": { "invert": false, "items": [
            { "kind": "radial", "mode": "add", "invert": true, "enabled": true, "opacity": 1, "feather": 0.1 },
            { "kind": "linear", "mode": "subtract", "center": [0.5, 0.8], "angle_deg": 10, "feather": 0.3 } ] } }
      ],
      "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
      ] } })
}

/// Blur (`docs/33` section 8, *App against `ym`*, BL-10): the example file of section 5.1 (with a Radial row) and a Zoom node with
/// another mask are the same files through the app path and the binary, in JPEG, TIFF 16, DNG (`graph_leg`) and PNG 16, on the
/// CPU. Soft, Lens, Motion and Zoom run on the exact kernels since BL-04; each type's own task adds its case here.
#[test]
fn a_blur_node_is_the_same_files_through_the_app_path_and_the_binary() {
    blur_leg(false);
}

/// The device leg of Blur (BL-10). **Soft (BL-06), Lens (BL-07) and Zoom (BL-09) run on the device**: their cases go through
/// `graph_leg` on the device, which holds the same bytes on both sides, the picture to differ from the graph without the node and
/// the binary's report to name no fallback. A type whose task has not landed is refused by the device and the frame is the CPU's,
/// with its reason (`RenderReport::cpu_reason`), on both sides.
#[test]
fn a_blur_node_is_the_same_files_through_the_app_path_and_the_binary_on_the_device() {
    blur_leg(true);
}

fn blur_leg(device: bool) {
    for (what, doc, correctors) in [
        ("the example file of docs/33", blur_example(), 1),
        ("a Zoom node with another mask", blur_other_mask(), 2),
        ("a Soft node with two mask rows", blur_soft_example(), 1),
        ("a Motion node with two mask rows", blur_motion_example(), 1),
        ("a round Lens with another mask", blur_lens_other(), 2),
    ] {
        // The example file is a Lens, `blur_other_mask` a Zoom, `blur_lens_other` a round Lens, `blur_soft_example` a Soft: the
        // device runs them all.
        graph_leg(what, doc.clone(), correctors, device);
        png16_leg(what, &doc, device);
    }
}

/// A round Lens Blur node with no Highlights, Respect mask edges off, a Linear row and a brightness range taken away, after a
/// corrector: the other branch of the Lens settings than the example file's (6 blades, Highlights 60, Respect on).
fn blur_lens_other() -> serde_json::Value {
    serde_json::json!({ "nodes": {
      "items": [
        { "id": 2, "kind": "corrector", "pos": [1, 0], "grade": { "saturation": { "kind": "manual", "value": 20 } } },
        { "id": 3, "kind": "blur", "name": "Bokeh", "pos": [2, 0],
          "type": "lens",
          "lens": { "radius": 100, "blades": 0, "rotation_deg": 0, "highlights": 0 },
          "respect_mask_edges": false,
          "masks": { "invert": false, "items": [
            { "kind": "linear", "mode": "add", "center": [0.5, 0.5], "angle_deg": 80, "feather": 0.5 },
            { "kind": "brightness_range", "mode": "subtract", "low": 0.9, "high": 1.0, "softness": 0.3 } ] } }
      ],
      "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 2, "port": "picture" }, "to": { "node": 3, "port": "picture" } },
        { "from": { "node": 3, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
      ] } })
}

/// A JSON value with every number as a float, so that `20` in a file and `20.0` in the settings it was read into are equal.
fn as_floats(value: &serde_json::Value) -> serde_json::Value {
    use serde_json::Value;
    match value {
        Value::Number(n) => n
            .as_f64()
            .and_then(serde_json::Number::from_f64)
            .map_or(Value::Null, Value::Number),
        Value::Array(a) => Value::Array(a.iter().map(as_floats).collect()),
        Value::Object(o) => {
            Value::Object(o.iter().map(|(k, v)| (k.clone(), as_floats(v))).collect())
        }
        other => other.clone(),
    }
}

/// The `ym:Settings` round trip of a Blur node (BL-10): each format's file holds the node in its XMP, with every type's group, the
/// settings the file holds are a settings file `ym` reads, and rendering with them gives the same file again. The DNG bakes the
/// node into its pixels and holds the settings all the same.
#[test]
fn the_settings_of_a_blur_export_read_back_and_render_the_same_file() {
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    for (what, doc) in [
        ("the example file", blur_example()),
        ("a Zoom node", blur_other_mask()),
        ("a Soft node", blur_soft_example()),
        ("a Motion node", blur_motion_example()),
    ] {
        let file = sb.root().join("graph.json");
        std::fs::write(&file, doc.to_string()).expect("write");
        for (name, flags) in [
            ("jpeg", vec!["--format", "jpeg"]),
            ("tiff16", vec!["--format", "tiff", "--bits", "16"]),
            ("png16", vec!["--format", "png", "--bits", "16"]),
            ("dng", vec!["--format", "dng"]),
        ] {
            let mut args = flags.clone();
            args.extend(["--settings", file.to_str().expect("utf-8")]);
            let first = cli_export(
                &sb,
                &[&arw],
                &args,
                &sb.root().join(format!("first-{name}")),
            );
            let read = ym_export::xmp::read_ym(&first[0])
                .expect("read")
                .unwrap_or_else(|| panic!("{what}, {name}: no ym:Settings"));
            let find = |doc: &serde_json::Value| {
                doc["nodes"]["items"]
                    .as_array()
                    .expect("items")
                    .iter()
                    .find(|i| i["kind"] == "blur")
                    .cloned()
            };
            let node = find(&read.settings)
                .unwrap_or_else(|| panic!("{what}, {name}: the node is not in ym:Settings"));
            let want = find(&doc).expect("node");
            for field in [
                "type",
                "soft",
                "lens",
                "motion",
                "zoom",
                "respect_mask_edges",
            ] {
                assert_eq!(
                    as_floats(&node[field]),
                    as_floats(&want[field]),
                    "{what}, {name}, {field}"
                );
            }
            assert_eq!(
                node["masks"]["items"].as_array().map(Vec::len),
                want["masks"]["items"].as_array().map(Vec::len),
                "{what}, {name}"
            );
            let back = sb.root().join(format!("back-{name}.json"));
            std::fs::write(&back, read.settings.to_string()).expect("write");
            let mut args = flags;
            args.extend(["--settings", back.to_str().expect("utf-8")]);
            let again = cli_export(
                &sb,
                &[&arw],
                &args,
                &sb.root().join(format!("again-{name}")),
            );
            let read_again = ym_export::xmp::read_ym(&again[0])
                .expect("read")
                .expect("ym:Settings");
            assert_eq!(read_again.settings, read.settings, "{what}, {name}");
            if name == "png16" {
                let pixels = |file: &Path| {
                    let all = bytes(file);
                    let at = all
                        .windows(4)
                        .position(|w| w == b"IDAT")
                        .expect("the image data");
                    all[at..].to_vec()
                };
                assert_eq!(pixels(&first[0]), pixels(&again[0]), "{what}, {name}");
            }
        }
    }
}

/// Whether this machine has SAM's weights (`data/models/sam2`, `tools/fetch/sam2.sh`): the Object tests need them and say so and pass without
/// them, unless `YM_REQUIRE_SAM2` makes that a failure (CI's other jobs fetch none).
fn sam_weights() -> bool {
    let there = ym_core::pipeline::ObjectModel::probe(&data_dir()).is_some_and(|m| m.sam().is_ok());
    if !there {
        assert!(
            std::env::var_os("YM_REQUIRE_SAM2").is_none(),
            "YM_REQUIRE_SAM2 is set and data/models/sam2 is missing"
        );
        eprintln!("\n* OBJECT TESTS SKIPPED in parity: no SAM weights (tools/fetch/sam2.sh)\n");
    }
    there
}

/// Node 2 with this Object row (an exposure trim of a stop, so the mask shows in the picture), the graph of `docs/10`.
fn object_doc(row: serde_json::Value) -> serde_json::Value {
    node_2_doc(vec![row])
}

/// Node 2 with these mask rows (an exposure trim of a stop, so the masks show in the picture).
fn node_2_doc(rows: Vec<serde_json::Value>) -> serde_json::Value {
    serde_json::json!({ "nodes": { "items": [
        { "id": 2, "kind": "corrector", "pos": [1, 0], "trim": { "exposure_ev": 1.0 },
          "masks": { "invert": false, "items": rows } }
    ], "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
    ] } })
}

/// The Object row of the parity tests: a click on the photo, a click taking a part away, Grow, Feather and Refine edges, and the box that
/// holds them. On the synthetic gradient the model finds an object at these places (the test asks the core before it compares anything:
/// a row that found nothing would be the same file as no row).
fn object_row() -> serde_json::Value {
    serde_json::json!({
        "kind": "object", "mode": "add", "grow": 0.1, "feather": 0.2, "refine": 0.5,
        "points": [[0.5, 0.5, true], [0.85, 0.85, false]], "box": [0.1, 0.1, 0.9, 0.9]
    })
}

/// The app's click is the same row `ym` reads: asks the core of the app (`mask_find`) for the row's own prompt and says what it found.
fn object_is_found(app: &App) {
    use ym_core::pipeline::{MaskFound, ObjectPrompt};
    let found = app
        .core
        .mask_find(
            app.photo,
            2,
            None,
            0,
            ObjectPrompt::Point {
                x: 0.5,
                y: 0.5,
                positive: true,
            },
            &ym_gpu::queue::CancelToken::new(),
        )
        .expect("mask_find");
    assert!(
        matches!(found, MaskFound::Found { .. }),
        "the model finds an object at the middle of the synthetic photo: {found:?}"
    );
}

/// Object masks (N-18): an Object row with points, a negative point, a box, Grow, Feather and Refine edges is the same files through the app
/// path (which has found the object with a click, `mask_find`, and holds the encoder's features of the viewer) and through the binary (which
/// makes its own picture and features at export time from the stored points): the CPU leg.
#[test]
fn an_object_mask_is_the_same_files_through_the_app_path_and_the_binary() {
    if !sam_weights() {
        return;
    }
    graph_leg_with(
        "an object mask",
        object_doc(object_row()),
        2,
        false,
        object_is_found,
    );
}

/// The device leg of the Object mask.
#[test]
fn an_object_mask_is_the_same_files_through_the_app_path_and_the_binary_on_the_device() {
    if !sam_weights() {
        return;
    }
    graph_leg_with(
        "an object mask",
        object_doc(object_row()),
        2,
        true,
        object_is_found,
    );
}

/// The device leg of the masks.
/// A Subject row with Grow, Feather and Refine edges, and a People row taken away from it: the rows of the Vision legs.
fn vision_rows() -> Vec<serde_json::Value> {
    vec![
        serde_json::json!({ "kind": "subject", "mode": "add", "grow": 0.1, "feather": 0.2, "refine": 0.5 }),
        serde_json::json!({ "kind": "people", "mode": "subtract", "feather": 0.1, "refine": 0.3 }),
    ]
}

/// Subject and People masks (N-19) with the deterministic fake on both sides (`FakeVision` for the app, `YELLOWMOON_TEST_VISION=fake`
/// for the binary): the same files in JPEG, 16-bit TIFF and DNG, the rows change pixels, and the app, which makes its own masks at export
/// time as `ym` does, agrees with it. The CPU leg; runs on every platform.
#[test]
fn subject_and_people_masks_are_the_same_files_through_the_app_path_and_the_binary() {
    graph_leg_full(
        "subject and people",
        node_2_doc(vision_rows()),
        2,
        false,
        Some(Vision::Fake),
        true,
        Depth::Data,
        |_| {},
    );
}

/// The device leg of the Subject and People masks.
#[test]
fn subject_and_people_masks_are_the_same_files_through_the_app_path_and_the_binary_on_the_device() {
    graph_leg_full(
        "subject and people",
        node_2_doc(vision_rows()),
        2,
        true,
        Some(Vision::Fake),
        true,
        Depth::Data,
        |_| {},
    );
}

/// Whether this machine has the depth weights (`data/models/depth`, `tools/fetch/depth.sh`): the legs that run the real network need
/// them and say so and pass without them, unless `YM_REQUIRE_DEPTH` makes that a failure (CI's other jobs fetch none).
fn depth_weights() -> bool {
    let there = ym_core::pipeline::DepthModel::probe(&data_dir())
        .is_some_and(|m| m.checked_sha256().is_some());
    if !there {
        assert!(
            std::env::var_os("YM_REQUIRE_DEPTH").is_none(),
            "YM_REQUIRE_DEPTH is set and data/models/depth is missing"
        );
        eprintln!("\n* DEPTH LEG SKIPPED in parity: no depth weights (tools/fetch/depth.sh)\n");
    }
    there
}

/// Two Depth rows, the second taken away from the first with Grow and Feather, and a Depth row with Invert on another node: the rows
/// of the Depth legs.
fn depth_doc() -> serde_json::Value {
    let picture = |from: serde_json::Value, to: serde_json::Value| {
        serde_json::json!({
            "from": { "node": from, "port": "picture" },
            "to": { "node": to, "port": "picture" }
        })
    };
    serde_json::json!({ "nodes": {
        "items": [
            { "id": 2, "kind": "corrector", "pos": [1, 0], "trim": { "exposure_ev": 1.0 },
              "masks": { "invert": false, "items": [
                  { "kind": "depth", "mode": "add", "far": 0.6,
                    "feather": 0.2, "refine": 0.5 },
                  { "kind": "depth", "mode": "subtract", "far": 0.3, "grow": 0.1 }
              ] } },
            { "id": 3, "kind": "corrector", "pos": [2, 0], "trim": { "exposure_ev": -0.8 },
              "masks": { "invert": false, "items": [
                  { "kind": "depth", "mode": "add", "invert": true, "far": 0.8, "opacity": 0.8 }
              ] } }
        ],
        "links": [
            picture("input".into(), 1.into()),
            picture(1.into(), 2.into()),
            picture(2.into(), 3.into()),
            picture(3.into(), "output".into())
        ]
    } })
}

/// Depth masks (D-04) with the deterministic fake model on both sides (`DepthModel::fake_default` for the app, `YELLOWMOON_TEST_DEPTH=fake`
/// for the binary): the same files in JPEG, 16-bit TIFF and DNG, the rows change pixels, and the app, which makes its own map at export
/// time as `ym` does (from the CPU reference picture, whatever the viewer's device made), agrees with it. The CPU leg; runs on every
/// platform.
#[test]
fn depth_masks_are_the_same_files_through_the_app_path_and_the_binary() {
    graph_leg_full(
        "depth",
        depth_doc(),
        3,
        false,
        None,
        true,
        Depth::Fake,
        |_| {},
    );
}

/// The device leg of the Depth masks: the colour pass and the raster pass run on the device, the map is the CPU's.
#[test]
fn depth_masks_are_the_same_files_through_the_app_path_and_the_binary_on_the_device() {
    graph_leg_full(
        "depth",
        depth_doc(),
        3,
        true,
        None,
        true,
        Depth::Fake,
        |_| {},
    );
}

/// A Face Refinement node after Main with strong amounts, per-face settings and a stroke of protection.
fn face_doc() -> serde_json::Value {
    serde_json::json!({ "nodes": { "items": [
        { "id": 2, "kind": "face_refinement", "pos": [1, 0], "same_for_all": false,
          "faces": [ { "blemish": 60, "dark_circles": 90, "even_skin": 90, "skin_contrast": 40 },
                     { "dark_circles": 70, "even_skin": 60, "shadow_desaturation": 50, "teeth_whitening": 50,
                       "teeth_desaturation": 60, "teeth_gamma": 40 } ],
          "protect": { "strokes": [ { "size": 0.03, "points": [[0.55, 0.4], [0.6, 0.45]] } ], "feather": 0.2 } }
    ], "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
    ] } })
}

/// The Face Refinement node (S-11b) with the deterministic fake finder on both sides (`FaceModel::fake_default` for the app,
/// `YELLOWMOON_TEST_FACES=fake` for the binary): the same files in JPEG, 16-bit TIFF and DNG, the node changes pixels, and the app,
/// which finds the faces itself at export time as `ym` does and keeps nothing, agrees with it. Runs on every platform (the node is
/// the CPU's here: no device is asked for).
#[test]
fn a_face_refinement_node_is_the_same_files_through_the_app_path_and_the_binary() {
    graph_leg_full(
        "face refinement",
        face_doc(),
        1,
        false,
        None,
        true,
        Depth::FakeFaces,
        |_| {},
    );
}

/// The device leg of the Face Refinement node (S-13): both sides have a device and the face kernels run on it, so the files are the
/// same byte for byte in JPEG, 16-bit TIFF and DNG (the DNG's colour stage is the device's too).
#[test]
fn a_face_refinement_node_is_the_same_files_through_the_app_path_and_the_binary_on_the_device() {
    graph_leg_full(
        "face refinement",
        face_doc(),
        1,
        true,
        None,
        true,
        Depth::FakeFaces,
        |_| {},
    );
}

/// The real network on both sides, where the weights are (`data/models/depth`): the app and `ym` run Depth Anything V2-Small on the same
/// picture and write the same files. Says so plainly and passes without the weights (`YM_REQUIRE_DEPTH=1` makes that a failure).
#[test]
fn depth_masks_are_the_same_files_through_the_app_path_and_the_binary_with_the_real_weights() {
    if !depth_weights() {
        return;
    }
    graph_leg_full(
        "depth, the real network",
        depth_doc(),
        3,
        false,
        None,
        true,
        Depth::Data,
        |_| {},
    );
}

/// This Mac's own Vision framework on both sides: the app and `ym` ask Vision for the same picture and write the same files. Where
/// Vision does not run the requests (a virtual Mac, a computer that is not a Mac) the test says so plainly and passes; set
/// `YM_REQUIRE_VISION=1` to make that a failure. Vision may find nothing in the synthetic gradient, which is the same file as no row
/// (the legs print which); `ym-apple`'s own tests check what Vision makes.
#[test]
fn subject_and_people_masks_are_the_same_files_through_the_app_path_and_the_binary_with_this_computers_vision()
 {
    let support = ym_apple::vision::probe();
    println!("[vision] this computer: {support:?}");
    if !(support.subject.is_supported() && support.people.is_supported()) {
        assert!(
            std::env::var_os("YM_REQUIRE_VISION").is_none(),
            "YM_REQUIRE_VISION is set and this computer does not support Subject and People: {support:?}"
        );
        println!(
            "\n* VISION LEG SKIPPED in parity: this computer does not support the Vision requests ({support:?})\n"
        );
        return;
    }
    graph_leg_full(
        "subject and people, this computer's Vision",
        node_2_doc(vision_rows()),
        2,
        false,
        Some(Vision::System),
        false,
        Depth::Data,
        |_| {},
    );
}

#[test]
fn masked_nodes_are_the_same_files_through_the_app_path_and_the_binary_on_the_device() {
    graph_leg("masked nodes", masked_nodes(), 6, true);
}

/// The device leg: both sides have a device and both render the nodes on it, so the files are the same.
#[test]
fn three_correctors_are_the_same_files_through_the_app_path_and_the_binary_on_the_device() {
    three_correctors_leg(true);
}

#[test]
fn a_reference_grade_container_is_the_same_files_through_the_app_path_and_the_binary_on_the_device()
{
    graph_leg("a container", container_graph(), 1, true);
}

#[test]
fn a_colour_warp_is_the_same_picture_through_the_app_and_the_binary() {
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    let app = App::open(&[&arw]);
    // A white balance far from the light gives the photo colours for the pins to move: a moving
    // pin on the neutral axis with the largest range (it reaches every colour of the photo), a
    // second one with tonal weights, a pivot, an exposure and a saturation, a third that only
    // changes saturation, and a lock. Pins written short, as a settings file may.
    let doc = common::field_doc(serde_json::json!({
        "white_balance": { "kind": "manual", "kelvin": 2500, "tint": 30 },
        "color_warp": { "pins": [
            { "source": [0.0, 0.0], "target": [0.06, 0.04], "range": 0.25 },
            { "source": [-0.1, -0.1], "target": [-0.05, -0.12], "range": 0.1, "shadows": 0.3,
              "highlights": 0.9, "pivot_ev": -1.0, "exposure_ev": 0.4, "saturation": -0.6 },
            { "source": [0.05, 0.1], "range": 0.2, "saturation": 0.5 },
            { "source": [0.15, -0.05], "locked": true }
        ] }
    }));
    let (settings, clamped) =
        DevelopSettings::from_value(doc.clone(), &app.core.looks.effective_default())
            .expect("settings");
    assert!(clamped.is_empty(), "{clamped:?}");
    assert_eq!(settings.main_grade().color_warp.pins.len(), 4);
    app.core
        .session
        .replace_settings(app.photo, settings)
        .expect("replace");
    // The JPEG (the finished picture) and the DNG (the warp travels in the LogC4 grade into it).
    let file = sb.root().join("warp.json");
    std::fs::write(&file, doc.to_string()).expect("write");
    for (name, format) in [("jpeg", FormatKind::Jpeg), ("dng", FormatKind::Dng)] {
        let options = ExportOptions {
            format,
            ..ExportOptions::default()
        };
        let from_app = app.export(options, &sb.root().join(format!("app-{name}")));
        let from_cli = cli_export(
            &sb,
            &[&arw],
            &[
                "--format",
                name,
                "--settings",
                file.to_str().expect("utf-8"),
            ],
            &sb.root().join(format!("cli-{name}")),
        );
        assert_same_files(&from_app, &from_cli, &format!("colour warp, {name}"));
        // The pins, saturation included, are in the file's `ym:Settings`, as every setting is.
        if name == "jpeg" {
            let xmp = String::from_utf8_lossy(&bytes(&from_app[0])).replace("&quot;", "\"");
            for saturation in ["\"saturation\":-0.6", "\"saturation\":0.5"] {
                assert!(xmp.contains(saturation), "ym:Settings holds {saturation}");
            }
        }
    }
}

#[test]
fn a_lens_is_the_same_file_through_the_app_the_options_and_a_settings_file() {
    // `docs/21` section 14: `ym render --lens vintage --flares 60 --anamorphic 50` equals the same
    // settings through `--settings` and the app's export, byte for byte. The settings travel in the
    // file's `ym:Settings`, so the three agree on every part of the lens; the pixels follow when
    // the stages arrive (the lens is deterministic, so the bytes will keep agreeing).
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    let data = sb.data_with_lenses(true);
    let library = ym_lens::LensLibrary::from_dir(&data.join("lenses")).expect("lenses");
    let start_edges = library
        .lenses()
        .iter()
        .find(|l| l.kind == ym_core::settings::LensKind::Vintage)
        .expect("vintage")
        .start_edges;
    let app = App::open_in(&[&arw], &data);
    let patch = SettingsPatch::default().and(
        NodeId::Input,
        NodePatch {
            lens: Some(ym_core::settings::LensPatch {
                kind: Some(ym_core::settings::LensKind::Vintage),
                flares: Some(60.0),
                edges: Some(start_edges),
                anamorphic: Some(50.0),
                ..ym_core::settings::LensPatch::default()
            }),
            ..NodePatch::default()
        },
    );
    app.core
        .session
        .update_settings(app.photo, &patch)
        .expect("patch");
    let data_env = data.to_str().expect("utf-8");
    let from_app = app.export(ExportOptions::default(), &sb.root().join("app"));
    let from_options = cli_export_env(
        &sb,
        &[&arw],
        &["--lens", "vintage", "--flares", "60", "--anamorphic", "50"],
        &sb.root().join("options"),
        &[("YELLOWMOON_DATA", data_env)],
    );
    assert_same_files(&from_app, &from_options, "lens as options");
    let file = sb.root().join("lens.json");
    std::fs::write(
        &file,
        common::field_doc(serde_json::json!({ "lens": { "kind": "vintage", "flares": 60, "edges": start_edges, "anamorphic": 50 } }))
            .to_string(),
    )
    .expect("write");
    let from_file = cli_export_env(
        &sb,
        &[&arw],
        &["--settings", file.to_str().expect("utf-8")],
        &sb.root().join("file"),
        &[("YELLOWMOON_DATA", data_env)],
    );
    assert_same_files(&from_app, &from_file, "lens as a settings file");
    // And the file says which lens it was made with.
    let xmp = String::from_utf8_lossy(&bytes(&from_app[0])).into_owned();
    assert!(xmp.contains("vintage"), "ym:Settings holds the lens");
}

#[test]
fn a_lens_is_the_same_picture_through_the_app_and_the_binary() {
    // `docs/21` sections 9 and 14: the lens is deterministic, so the app's export and `ym render
    // --lens vintage --flares 60 --edges 50 --anamorphic 50` write the same bytes, with the shipped
    // lens data. A 640 x 480 photo is a frame whose long edge is under 1024 px (its lens plane is the
    // frame) and whose tiles cross the 512 px line. The JPEG is the finished picture, the DNG carries
    // the lens in its raw pixels and in its preview; both must also differ from the same export
    // without a lens, or the test would pass for a lens that does nothing.
    let sb = Sandbox::new();
    let arw = sb.arw_sized("DSC00001.ARW", 640, 480, 11);
    let app = App::open(&[&arw]);
    let vintage = ym_core::settings::LensPatch {
        kind: Some(ym_core::settings::LensKind::Vintage),
        flares: Some(60.0),
        edges: Some(50.0),
        anamorphic: Some(50.0),
        ..ym_core::settings::LensPatch::default()
    };
    let off: Vec<(&str, Vec<u8>)> = ["jpeg", "dng"]
        .into_iter()
        .map(|name| {
            let format = if name == "dng" {
                FormatKind::Dng
            } else {
                FormatKind::Jpeg
            };
            let options = ExportOptions {
                format,
                ..ExportOptions::default()
            };
            let files = app.export(options, &sb.root().join(format!("off-{name}")));
            (name, bytes(&files[0]))
        })
        .collect();
    app.core
        .session
        .update_settings(
            app.photo,
            &SettingsPatch::default().and(
                NodeId::Input,
                NodePatch {
                    lens: Some(vintage),
                    ..NodePatch::default()
                },
            ),
        )
        .expect("patch");
    for (name, plain) in off {
        let format = if name == "dng" {
            FormatKind::Dng
        } else {
            FormatKind::Jpeg
        };
        let options = ExportOptions {
            format,
            ..ExportOptions::default()
        };
        let from_app = app.export(options, &sb.root().join(format!("app-{name}")));
        let from_cli = cli_export(
            &sb,
            &[&arw],
            &[
                "--format",
                name,
                "--lens",
                "vintage",
                "--flares",
                "60",
                "--edges",
                "50",
                "--anamorphic",
                "50",
            ],
            &sb.root().join(format!("cli-{name}")),
        );
        assert_same_files(&from_app, &from_cli, &format!("lens, {name}"));
        assert!(
            bytes(&from_app[0]) != plain,
            "{name}: the lens changed nothing in the file"
        );
    }
    // The file says which lens data made it (`ym:Models`, `docs/09`).
    let jpeg = app.export(ExportOptions::default(), &sb.root().join("app-models"));
    let text = String::from_utf8_lossy(&bytes(&jpeg[0])).into_owned();
    assert!(
        text.contains("lens vintage ") && text.contains(", anamorphic "),
        "ym:Models names the lens data"
    );
}

#[test]
fn a_full_anamorphic_bend_is_the_same_picture_through_the_app_and_the_binary() {
    // `docs/21` sections 4 and 14 (L4): the bend, the lens's distortion and the zoom are geometry,
    // applied while the export samples its tiles. At Anamorphic 100 (the strongest bend and zoom), with
    // a quarter turn and a straighten angle (the bend acts on the turned canvas and the straightening
    // acts on the bent one), the app's export and `ym` write the same bytes: the JPEG (the baked
    // picture) and the DNG (the bend travels in `Geometry::upright`, in the buffer's own orientation,
    // for the raw pixels and the preview). A 640 x 480 photo is a frame whose tiles cross the 512 px
    // line. Both must differ from the same export without the bend, or the test would pass for a bend
    // that does nothing.
    let sb = Sandbox::new();
    let arw = sb.arw_sized("DSC00001.ARW", 640, 480, 11);
    let app = App::open(&[&arw]);
    let doc = |anamorphic: f64, edges: f64| {
        common::field_doc(serde_json::json!({
            "lens": { "kind": "vintage", "flares": 0, "edges": edges, "anamorphic": anamorphic },
            "crop": { "rect": { "x": 0.04, "y": 0.06, "width": 0.84, "height": 0.86 }, "angle_deg": 3.0, "aspect": "free" },
            "orientation": 90
        }))
    };
    let apply = |value: serde_json::Value| {
        let (settings, clamped) =
            DevelopSettings::from_value(value, &app.core.looks.effective_default())
                .expect("settings");
        assert!(clamped.is_empty(), "{clamped:?}");
        app.core
            .session
            .replace_settings(app.photo, settings)
            .expect("replace");
    };
    let file_of = |name: &str, value: serde_json::Value| {
        let file = sb.root().join(name);
        std::fs::write(&file, value.to_string()).expect("write");
        file
    };
    let straight = file_of("straight.json", doc(0.0, 0.0));
    let bent = file_of("bent.json", doc(100.0, 50.0));
    for (name, format) in [("jpeg", FormatKind::Jpeg), ("dng", FormatKind::Dng)] {
        let options = || ExportOptions {
            format,
            ..ExportOptions::default()
        };
        apply(doc(0.0, 0.0));
        let without = cli_export(
            &sb,
            &[&arw],
            &[
                "--format",
                name,
                "--settings",
                straight.to_str().expect("utf-8"),
            ],
            &sb.root().join(format!("without-{name}")),
        );
        apply(doc(100.0, 50.0));
        let from_app = app.export(options(), &sb.root().join(format!("app-{name}")));
        let from_cli = cli_export(
            &sb,
            &[&arw],
            &[
                "--format",
                name,
                "--settings",
                bent.to_str().expect("utf-8"),
            ],
            &sb.root().join(format!("cli-{name}")),
        );
        assert_same_files(&from_app, &from_cli, &format!("anamorphic bend, {name}"));
        assert!(
            bytes(&from_app[0]) != bytes(&without[0]),
            "{name}: the bend changed nothing in the file"
        );
        // And with the options instead of the file, for the JPEG: the same picture.
        if name == "jpeg" {
            apply(common::field_doc(serde_json::json!({
                "lens": { "kind": "vintage", "flares": 0, "edges": 50, "anamorphic": 100 },
            })));
            let plain_app = app.export(options(), &sb.root().join("app-options"));
            let plain_cli = cli_export(
                &sb,
                &[&arw],
                &[
                    "--format",
                    "jpeg",
                    "--lens",
                    "vintage",
                    "--flares",
                    "0",
                    "--edges",
                    "50",
                    "--anamorphic",
                    "100",
                ],
                &sb.root().join("cli-options"),
            );
            assert_same_files(&plain_app, &plain_cli, "anamorphic bend as options");
        }
    }
}

#[test]
fn the_settings_an_export_records_reproduce_the_file() {
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    let out = sb
        .ym()
        .args([
            "render",
            "--json",
            "--auto-provider",
            "yellowmoon",
            "--format",
            "png",
            "--bits",
            "8",
            "--contrast",
            "25",
            "--out",
        ])
        .arg(sb.root().join("second"))
        .arg(&arw)
        .assert()
        .success();
    let reported = common::json_lines(&out.get_output().stdout).remove(0);
    let settings_file = sb.root().join("again.json");
    std::fs::write(&settings_file, reported["settings"].to_string()).expect("write");
    let again = sb
        .ym()
        .args([
            "render",
            "--json",
            "--auto-provider",
            "yellowmoon",
            "--format",
            "png",
            "--bits",
            "8",
            "--out",
        ])
        .arg(sb.root().join("third"))
        .arg("--settings")
        .arg(&settings_file)
        .arg(&arw)
        .assert()
        .success();
    let again = common::json_lines(&again.get_output().stdout).remove(0);
    // The pinned settings (exposure as a number, white balance still Auto) render the same bytes.
    assert_eq!(again["settings"], reported["settings"]);
    // The files differ in `ym:AutoFields` only (the first one's exposure was Auto, the second's is the pinned number) and in the
    // chunk length and checksum that go with it: the pixels are the same bytes.
    let after_packet = |record: &serde_json::Value| -> Vec<u8> {
        let file = bytes(Path::new(record["output"].as_str().expect("output")));
        // A PNG's chunk checksum follows the packet and goes with it; the image data starts at the first IDAT.
        let at = file
            .windows(4)
            .position(|w| w == b"IDAT")
            .expect("the image data");
        file[at..].to_vec()
    };
    assert_eq!(after_packet(&again), after_packet(&reported));
    // The auto exposure is pinned as the number it resolved to.
    assert!(matches!(
        serde_json::from_value::<DevelopSettings>(reported["settings"].clone())
            .expect("settings")
            .input()
            .exposure,
        AutoOr::Manual(_)
    ));
}

// ---------------------------------------------------------------------------------------------
// The R6 method forced for the whole render (the default is the adaptive ratio demosaic)
// ---------------------------------------------------------------------------------------------

/// The test-only switch: the `ym` binary of this test run reads it (the `force-demosaic` feature of
/// `ym-core`, enabled by this crate's dev-dependency), and the app's side sets the same method on
/// `RenderOptions::demosaic`. The default method is the adaptive ratio demosaic, which every other
/// test of this file runs; these tests keep the methods that are no longer the default honest.
const FORCE_MENON: [(&str, &str); 1] = [("YM_FORCE_DEMOSAIC", "menon")];
/// The default method forced by name.
const FORCE_ADAPTIVE_RATIO: [(&str, &str); 1] = [("YM_FORCE_DEMOSAIC", "adaptive_ratio")];

#[test]
fn every_format_is_byte_identical_with_menon_forced() {
    assert_eq!(
        DEFAULT_METHOD,
        Method::AdaptiveRatio,
        "Menon is not the default"
    );
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    let app = App::open_with(&[&arw], Method::Menon);
    for case in cases() {
        let app_dir = sb.root().join("app").join(case.name);
        let cli_dir = sb.root().join("cli").join(case.name);
        let from_app = app.export(case.options.clone(), &app_dir);
        let from_cli = cli_export_env(&sb, &[&arw], case.flags, &cli_dir, &FORCE_MENON);
        assert_same_files(&from_app, &from_cli, case.name);
        assert_eq!(names_in(&app_dir).len(), 1, "{}", case.name);
        assert_eq!(names_in(&cli_dir).len(), 1, "{}", case.name);
    }
}

/// The default of R6 is the adaptive ratio demosaic: the binary without the switch gives the bytes
/// of `YM_FORCE_DEMOSAIC=adaptive_ratio`, and Menon, forced, gives other bytes for the same photo
/// (so the switch does something).
#[test]
fn the_default_export_is_the_adaptive_ratio_demosaic_and_menon_is_another_picture() {
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    let png = ["--format", "png", "--bits", "16"];
    let default = cli_export(&sb, &[&arw], &png, &sb.root().join("default"));
    let forced_ar = cli_export_env(
        &sb,
        &[&arw],
        &png,
        &sb.root().join("adaptive_ratio"),
        &FORCE_ADAPTIVE_RATIO,
    );
    let forced_menon = cli_export_env(&sb, &[&arw], &png, &sb.root().join("menon"), &FORCE_MENON);
    assert_eq!(
        bytes(&forced_ar[0]),
        bytes(&default[0]),
        "the adaptive ratio demosaic is the default"
    );
    assert_ne!(
        bytes(&forced_menon[0]),
        bytes(&default[0]),
        "forced Menon = default?"
    );
}

/// The tile seams and the thread layout are part of the contract for every method: with Menon
/// forced a photo of 3 x 2 export tiles is the same bytes through the app and through the binary
/// at `--jobs 1` and `--jobs 3`. (`a_photo_of_several_export_tiles_is_identical_whatever_the_thread_layout`
/// above is the same photo with the default method, the adaptive ratio demosaic with its halo of 13.)
#[test]
fn a_photo_of_several_export_tiles_is_identical_with_menon_forced() {
    let sb = Sandbox::new();
    let arw = sb.arw_sized("big.ARW", 2100, 1100, 9);
    let app = App::open_with(&[&arw], Method::Menon);
    let png = ExportOptions {
        format: FormatKind::Png,
        bit_depth: BitDepth::Sixteen,
        ..ExportOptions::default()
    };
    let from_app = app.export(png, &sb.root().join("app"));
    let flags = |jobs: &'static str| ["--format", "png", "--bits", "16", "--jobs", jobs];
    let one = cli_export_env(
        &sb,
        &[&arw],
        &flags("1"),
        &sb.root().join("one"),
        &FORCE_MENON,
    );
    assert_same_files(&from_app, &one, "several tiles, Menon");
    let three = cli_export_env(
        &sb,
        &[&arw],
        &flags("3"),
        &sb.root().join("three"),
        &FORCE_MENON,
    );
    assert_same_files(&one, &three, "jobs 1 and 3, Menon");
}

/// A bad value in the switch is an error, not a silent default (the switch exists only in test
/// builds, where a typo must show).
#[test]
fn the_test_switch_refuses_a_name_that_is_not_a_method() {
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    sb.ym()
        .env("YM_FORCE_DEMOSAIC", "adaptive-ratio")
        .arg("render")
        .arg(&arw)
        .arg("--out")
        .arg(sb.root().join("out"))
        .assert()
        .failure();
}

// ---------------------------------------------------------------------------------------------
// Presets and albums (docs/30 section 11, docs/31 section 8)
// ---------------------------------------------------------------------------------------------

/// A preset of `groups` made from `doc`, written to `file`, and the same preset saved in the app's own presets folder.
fn preset_of(
    app: &App,
    file: &Path,
    doc: serde_json::Value,
    groups: &[ym_core::presets::PresetGroup],
) {
    let (settings, _) =
        DevelopSettings::from_value(doc, &app.core.looks.effective_default()).expect("settings");
    let preset =
        ym_core::presets::Preset::from_settings("Parity", &settings, groups, None).expect("preset");
    std::fs::write(file, preset.to_json().expect("json")).expect("write");
    app.core
        .presets
        .store()
        .save(&preset, false)
        .expect("saved in the app's folder");
}

/// `preset_apply` in the app and `--preset FILE` in the binary give the same bytes, for a preset with and without `nodes`.
#[test]
fn a_preset_is_the_same_files_through_the_app_path_and_the_binary() {
    use ym_core::presets::PresetGroup;
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    let png = ExportOptions {
        format: FormatKind::Png,
        bit_depth: BitDepth::Eight,
        ..ExportOptions::default()
    };
    let plain = cli_export(
        &sb,
        &[&arw],
        &["--format", "png", "--bits", "8"],
        &sb.root().join("plain"),
    );
    let cases = [
        ("light", vec![PresetGroup::Light, PresetGroup::Color], false),
        ("nodes", vec![PresetGroup::Light, PresetGroup::Nodes], true),
    ];
    for (name, groups, with_nodes) in cases {
        let app = App::open(&[&arw]);
        let file = sb.root().join(format!("{name}.ympreset"));
        preset_of(&app, &file, three_correctors(), &groups);
        let report = app
            .core
            .preset_apply("Parity", &[app.photo])
            .expect("applied");
        assert_eq!(report.pasted.len(), 1);
        assert_eq!(report.missing_look, None);
        let from_app = app.export(png.clone(), &sb.root().join("app").join(name));
        let from_cli = cli_export(
            &sb,
            &[&arw],
            &[
                "--format",
                "png",
                "--bits",
                "8",
                "--preset",
                file.to_str().expect("utf-8"),
            ],
            &sb.root().join("cli").join(name),
        );
        assert_same_files(&from_app, &from_cli, &format!("preset {name}"));
        assert_ne!(
            bytes(&plain[0]),
            bytes(&from_cli[0]),
            "the preset changed the picture ({with_nodes})"
        );
    }
}

/// An album the core saved, exported through `Core::album_open` and through `ym render <album>`: the same bytes, with a
/// preset over it too.
#[test]
fn an_album_is_the_same_files_through_the_app_path_and_the_binary() {
    let sb = Sandbox::new();
    let a = sb.arw("a.ARW");
    let b = sb.arw_sized("b.ARW", 128, 96, 7);
    let album = sb.root().join("trip.ymalbum");
    {
        let saving = App::open(&[&a, &b]);
        let ids = saving.core.session.scope_ids(ApplyScope::All);
        let patch: SettingsPatch = serde_json::from_value(common::field_patch(serde_json::json!({
            "exposure": { "kind": "manual", "ev": 0.5 },
            "contrast": 20.0
        })))
        .expect("patch");
        saving
            .core
            .session
            .update_settings(ids[1], &patch)
            .expect("settings");
        saving.core.album_save(&album).expect("saved");
    }
    let png = ExportOptions {
        format: FormatKind::Png,
        bit_depth: BitDepth::Eight,
        ..ExportOptions::default()
    };
    let app = App::open_album(&album);
    let from_app = app.export(png.clone(), &sb.root().join("app"));
    let from_cli = cli_export(
        &sb,
        &[&album],
        &["--format", "png", "--bits", "8"],
        &sb.root().join("cli"),
    );
    assert_same_files(&from_app, &from_cli, "album");
    assert_eq!(from_app.len(), 2);
    // The stored settings are in the pictures: the album is not the same as the photos with their defaults.
    let plain = cli_export(
        &sb,
        &[&a, &b],
        &["--format", "png", "--bits", "8"],
        &sb.root().join("plain"),
    );
    assert_ne!(bytes(&plain[1]), bytes(&from_cli[1]));
    assert_eq!(
        bytes(&plain[0]),
        bytes(&from_cli[0]),
        "the photo that was not edited is as it was"
    );
}

/// A graph with Main and one Relight node after it: `light` is the node's `light` group, `trim` its Exposure trim, and `masks`
/// the rows (a Radial row needs no depth map).
fn relight_doc(name: &str, trim: serde_json::Value, light: serde_json::Value) -> serde_json::Value {
    let picture = |from: serde_json::Value, to: serde_json::Value| {
        serde_json::json!({
            "from": { "node": from, "port": "picture" },
            "to": { "node": to, "port": "picture" }
        })
    };
    serde_json::json!({ "nodes": {
        "items": [
            { "id": 2, "kind": "relight", "name": name, "bypass": false, "pos": [3, 0],
              "trim": trim, "light": light,
              "masks": { "invert": false, "items": [
                  { "kind": "radial", "mode": "add", "invert": false, "enabled": true, "opacity": 1, "feather": 0.3 } ] } }
        ],
        "links": [
            picture("input".into(), 1.into()),
            picture(1.into(), 2.into()),
            picture(2.into(), "output".into())
        ]
    } })
}

/// The example of `docs/36` section 6.1 (a Point light, with a Radial row in place of the Depth row) and `docs/10`'s.
fn relight_point_doc() -> serde_json::Value {
    relight_doc(
        "Relight",
        serde_json::json!({ "exposure_ev": 1.5, "temperature": 40, "tint": 0 }),
        serde_json::json!({ "type": "point", "softness": 20,
            "directional": { "azimuth_deg": 315, "elevation_deg": 45 },
            "point": { "position": [0.30, 0.45], "height": 5, "reach": 15 },
            "spot": { "position": [0.3, 0.3], "target": [0.6, 0.6], "height": 25, "reach": 60, "beam_deg": 50, "beam_edge": 40 },
            "fill": { "azimuth_deg": 0, "elevation_deg": 0, "spread": 0, "occlusion": 60, "radius": 20 } }),
    )
}

/// The same node with a Spot (`docs/10`'s Spot example).
fn relight_spot_doc() -> serde_json::Value {
    relight_doc(
        "Spot",
        serde_json::json!({ "exposure_ev": 1.5, "temperature": 0, "tint": 0 }),
        serde_json::json!({ "type": "spot", "softness": 30,
            "spot": { "position": [0.25, 0.2], "target": [0.6, 0.6], "height": 25, "reach": 60, "beam_deg": 50, "beam_edge": 40 } }),
    )
}

/// The same node with a Directional light.
fn relight_directional_doc() -> serde_json::Value {
    relight_doc(
        "Directional",
        serde_json::json!({ "exposure_ev": 1.0, "temperature": 0, "tint": 0 }),
        serde_json::json!({ "type": "directional", "softness": 40,
            "directional": { "azimuth_deg": 270, "elevation_deg": 35 } }),
    )
}

/// The same node with a Fill.
fn relight_fill_doc() -> serde_json::Value {
    relight_doc(
        "Fill",
        serde_json::json!({ "exposure_ev": 1.0, "temperature": 0, "tint": 0 }),
        serde_json::json!({ "type": "fill",
            "fill": { "azimuth_deg": 0, "elevation_deg": 0, "spread": 40, "occlusion": 60, "radius": 20 } }),
    )
}

/// The Relight node (`docs/36` section 9, RL-12), the CPU leg, with the analytic surface on both sides: the example of section 6.1
/// and one with a Spot, a Directional and a Fill, through the app's path and through the binary in JPEG, 16-bit TIFF, 16-bit PNG and
/// DNG: the same bytes, and a picture that is not the default graph's nor the node's absence. The app and the binary each make their own
/// surface from the CPU reference picture; the analytic double answers the same on both. Runs on every platform, without weights.
#[test]
fn a_relight_node_is_the_same_files_through_the_app_path_and_the_binary() {
    for (what, doc) in [
        ("relight point", relight_point_doc()),
        ("relight spot", relight_spot_doc()),
        ("relight directional", relight_directional_doc()),
        ("relight fill", relight_fill_doc()),
    ] {
        graph_leg_full(what, doc, 1, false, None, true, Depth::Surface, |_| {});
    }
}

/// The device leg of the Relight node: both sides have the device, and all four types run on it (RL-08 to RL-10, RL-27 with RL-22's
/// occlusion; Fill's Occlusion is above 0 here, so `v` is in the comparison). The binary's report names no node.
#[test]
fn a_relight_node_is_the_same_files_through_the_app_path_and_the_binary_on_the_device() {
    for (what, doc) in [
        ("relight point", relight_point_doc()),
        ("relight spot", relight_spot_doc()),
        ("relight directional", relight_directional_doc()),
        ("relight fill", relight_fill_doc()),
    ] {
        graph_leg_full(what, doc, 1, true, None, true, Depth::Surface, |_| {});
    }
}

// ---- The Object Removal node (`docs/37` section 9, OR-14) ----------------------------------------------------------------------------

/// The graph of `docs/37` section 6.1 (and `docs/10`'s example): Main, then node 2, an Object Removal node with a Spot that heals by the
/// Auto rule and a thin Brush stroke that heals from a manual offset. **The offset is -0.05 here, not the example's -0.02**: the synthetic
/// photo is 640 px wide, and the stroke's hole (its width plus the margins of the analysis, a few pixels each) is wider than the 13 px a
/// fraction of 0.02 comes to, so the source falls inside the hole and the removal "can't be made" (OR-14's note in `docs/37` section 15). `fill` adds a third removal, a Spot that is filled.
fn removal_doc(fill: bool) -> serde_json::Value {
    let mut removals = vec![
        serde_json::json!({ "id": 1,
            "select": { "kind": "spot", "center": [0.31, 0.12], "radius": 0.004, "grow": 0 },
            "method": "auto", "source": { "mode": "auto" }, "variant": 0, "edge": 30, "enabled": true }),
        serde_json::json!({ "id": 2,
            "select": { "kind": "brush", "grow": 0, "refine": 0,
                "strokes": [ { "size": 0.012, "hardness": 0.6, "erase": false,
                               "points": [[0.10, 0.84], [0.48, 0.80], [0.91, 0.77]] } ] },
            "method": "heal", "source": { "mode": "offset", "offset": [0.0, -0.05] },
            "variant": 0, "edge": 30, "enabled": true }),
    ];
    if fill {
        removals.push(serde_json::json!({ "id": 3,
            "select": { "kind": "spot", "center": [0.62, 0.42], "radius": 0.03, "grow": 0 },
            "method": "fill", "source": { "mode": "auto" }, "variant": 0, "edge": 30, "enabled": true }));
    }
    serde_json::json!({ "nodes": {
        "items": [ { "id": 2, "kind": "removal", "name": "Object Removal", "bypass": false, "pos": [1, 0], "removals": removals } ],
        "links": [
            { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
            { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
            { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
        ] } })
}

/// The files of the graph are the same through the app and the binary and are not the photo without the node (`graph_leg_full`); an
/// export refuses a removal that can't be made, so both sides having written files means every removal was made.
fn removal_leg(what: &str, fill: bool, depth: Depth, device: bool) {
    graph_leg_full(
        what,
        removal_doc(fill),
        1, // Main is the one corrector
        device,
        None,
        true,
        depth,
        |_| {},
    );
}

/// Whether Big-LaMa's weights are in `data/models/inpaint` and this build can run the network in a test's time: Fill's real legs say
/// so and pass without them, unless `YM_REQUIRE_INPAINT` makes that a failure (the `inpaint` job of CI runs them in release with the
/// weights fetched). A debug build is too slow for the network (`YM_INPAINT_FULL=1` runs it anyway), as `ym-core`'s `fill` tests.
fn inpaint_weights() -> bool {
    let truthy = |name: &str| std::env::var_os(name).is_some_and(|v| v != "0" && !v.is_empty());
    let required = truthy("YM_REQUIRE_INPAINT");
    let file = data_dir().join("models/inpaint/big_lama.f16.safetensors");
    if !file.is_file() {
        assert!(
            !required,
            "YM_REQUIRE_INPAINT is set and {} is missing",
            file.display()
        );
        eprintln!("\n* FILL LEG SKIPPED in parity: no Big-LaMa weights (tools/fetch/inpaint.sh)\n");
        return false;
    }
    if cfg!(debug_assertions) && !(required || truthy("YM_INPAINT_FULL")) {
        eprintln!(
            "\n* FILL LEG SKIPPED in parity: Big-LaMa needs an optimised build (cargo test -p ym-cli --release --test parity); YM_INPAINT_FULL=1 runs it anyway\n"
        );
        return false;
    }
    true
}

/// Heal, the §6.1 example with the real search on both sides (no weights needed): the Spot by the Auto rule, the Brush from its offset.
/// JPEG, TIFF 16, PNG 16 and DNG, the same bytes, and not the photo without the node.
#[test]
fn an_object_removal_node_that_heals_is_the_same_files_through_the_app_path_and_the_binary() {
    removal_leg("removal heal", false, Depth::RemovalReal, false);
}

/// The device leg of Heal: both sides have the device (the search itself runs on the CPU, the node's picture on the device).
#[test]
fn an_object_removal_node_that_heals_is_the_same_files_through_the_app_path_and_the_binary_on_the_device()
 {
    removal_leg("removal heal", false, Depth::RemovalReal, true);
}

/// The §6.1 example and a Fill, with the analytic double of the search on both sides (a constant offset and a constant content): every
/// path of the node (the offsets, the content, the tone correction, the grain, the blend) is compared through the whole export, with
/// no weights, so this runs everywhere.
#[test]
fn an_object_removal_node_with_a_fill_is_the_same_files_through_the_app_path_and_the_binary() {
    removal_leg("removal with a fill (double)", true, Depth::Removal, false);
}

/// The device leg of the same graph.
#[test]
fn an_object_removal_node_with_a_fill_is_the_same_files_through_the_app_path_and_the_binary_on_the_device()
 {
    removal_leg("removal with a fill (double)", true, Depth::Removal, true);
}

/// The §6.1 example and a Fill with Big-LaMa's own content on both sides, the CPU leg. Skips with a notice without the weights or in a
/// debug build, unless `YM_REQUIRE_INPAINT` makes that a failure.
#[test]
fn an_object_removal_node_with_a_fill_is_the_same_files_through_the_app_path_and_the_binary_with_the_real_weights()
 {
    if !inpaint_weights() {
        return;
    }
    removal_leg("removal with a fill", true, Depth::RemovalReal, false);
}

/// The device leg of the same graph with the real content (the network runs on the CPU, as it does in the app).
#[test]
fn an_object_removal_node_with_a_fill_is_the_same_files_through_the_app_path_and_the_binary_with_the_real_weights_on_the_device()
 {
    if !inpaint_weights() {
        return;
    }
    removal_leg("removal with a fill", true, Depth::RemovalReal, true);
}

/// The removals of an Object Removal node written to the `ym:Settings` of an export (XMP in a JPEG, a TIFF and a PNG, the DNG's own packet)
/// are read back equal (`docs/37` section 6.3): a node with a Spot that heals, a Brush that heals from an offset and a Spot that is
/// filled, in the four formats. Settings written back are the same settings, and rendering them again gives the same picture (a PNG's
/// pixels are the same bytes). The analytic double of the search stands in for Heal's search and Big-LaMa, as the double legs above.
#[test]
fn the_settings_of_an_object_removal_export_read_back_equal_and_render_the_same_file() {
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    let doc = removal_doc(true);
    let (want, clamped) =
        DevelopSettings::from_value(doc.clone(), &ym_looks::library::LookId::neutral())
            .expect("the graph reads");
    assert!(clamped.is_empty(), "{clamped:?}");
    let want = want.nodes.removal(2).expect("node 2").clone();
    assert_eq!(want.removals.len(), 3);
    let file = sb.root().join("graph.json");
    std::fs::write(&file, doc.to_string()).expect("write");
    let env = [(ym_core::pipeline::TEST_REMOVAL_ENV, REMOVAL_DOUBLE)];
    for (name, flags) in [
        ("jpeg", vec!["--format", "jpeg"]),
        ("tiff16", vec!["--format", "tiff", "--bits", "16"]),
        ("png16", vec!["--format", "png", "--bits", "16"]),
        ("dng", vec!["--format", "dng"]),
    ] {
        let mut args = flags.clone();
        args.extend(["--settings", file.to_str().expect("utf-8")]);
        let first = cli_export_env(
            &sb,
            &[&arw],
            &args,
            &sb.root().join(format!("first-{name}")),
            &env,
        );
        let read = ym_export::xmp::read_ym(&first[0])
            .expect("read")
            .unwrap_or_else(|| panic!("{name}: no ym:Settings"));
        let (settings, clamped) = DevelopSettings::from_value(
            read.settings.clone(),
            &ym_looks::library::LookId::neutral(),
        )
        .unwrap_or_else(|e| panic!("{name}: ym:Settings reads: {e:?}"));
        assert!(clamped.is_empty(), "{name}: {clamped:?}");
        assert_eq!(
            settings.nodes.removal(2),
            Some(&want),
            "{name}: the removals read back equal"
        );
        let back = sb.root().join(format!("back-{name}.json"));
        std::fs::write(&back, read.settings.to_string()).expect("write");
        let mut args = flags;
        args.extend(["--settings", back.to_str().expect("utf-8")]);
        let again = cli_export_env(
            &sb,
            &[&arw],
            &args,
            &sb.root().join(format!("again-{name}")),
            &env,
        );
        let read_again = ym_export::xmp::read_ym(&again[0])
            .expect("read")
            .expect("ym:Settings");
        assert_eq!(read_again.settings, read.settings, "{name}");
        if name == "png16" {
            let pixels = |file: &Path| {
                let all = bytes(file);
                let at = all
                    .windows(4)
                    .position(|w| w == b"IDAT")
                    .expect("the image data");
                all[at..].to_vec()
            };
            assert_eq!(pixels(&first[0]), pixels(&again[0]), "{name}");
        }
    }
}
