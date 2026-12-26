//! DN-15 (`docs/38-dng-input.md` section 36): real DNG files of the edge cases, of two kinds.
//!
//! * **Open files**, fetched by `tools/fetch/dng-open.sh` (CC0, CC BY and CC BY-SA, each with its author and page in
//!   `tools/fetch/dng-open.json`): a GoPro `.GPR`, an Insta360, two Olympus, a Fujifilm X-Pro2 HDR merge (X-Trans, 32-bit
//!   float), two Sony. The folder is `$YM_DNG_OPEN_DIR` (`testdata/dng-open`), laid out `<maker>/<name>`.
//! * **Converter files**, made in CI by Adobe DNG Converter from the CC0 RawDB raws of
//!   `tools/dng-convert/inputs-layouts.json` and `inputs-four-colour.json` (`default` is `-c`, `linear` is `-l`) and
//!   never published (`tools/dng-convert/ci-files.sh`, pixel hashes in `tools/dng-convert/pixel-hashes.json`). The folder is
//!   `$YM_DNG_CONVERTED_DIR` (`testdata/dng-converted`), laid out `<set>/<id>.dng`.
//!
//! **Skip or fail.** With the variable unset a kind is skipped with a notice (a developer without the files); with it set
//! (CI sets both) a missing folder or file fails the test. `tools/ci` jobs set them.
//!
//! What is checked, per file of the tables below:
//!
//! * `opens_*`: the reader's account of the file (kind, route, mosaic repeat, colours, stagger, samples per pixel, bits,
//!   compression, size, `DefaultScale`), or the exact sentence of a refusal (the `.GPR`).
//! * `cpu_*`: the file renders on the CPU, every value finite, the mean display-linear level inside a stated range.
//! * `device_*` (the lavapipe job): the device renders it with no fallback, and fewer than 2e-5 of the values differ from the
//!   CPU picture by more than 2e-3 in display-linear light (`DEVICE_SHARE_BOUND`; why a share and not a largest difference:
//!   its doc comment and `docs/38` section 36). The established real-photo device gate is `golden device-check`.
//! * `mosaic_against_linear`: for each converter raw, our render of the `default` file against our render of its `linear`
//!   file, block means on a 16 by 16 grid in linear light after one exposure scale, the median and the 95th percentile of
//!   the relative difference. A new check: the numbers are printed and the bounds below guard against regressions.
//!
//! G1 against LibRaw is `tools/oracle/dng_real_g1.py` (the oracle job); the golden entries are `tools/golden` (sets
//! `dng-open` and `dng-converted`).

mod common;

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::{base_env, profiles, settle};
use ym_color::display::OutputTarget;
use ym_core::app::gpu::GpuStages;
use ym_core::camera::PhotoCamera;
use ym_core::dng_route::{require_built, route_name};
use ym_core::pipeline::opcode_source::OpcodeSource;
use ym_core::pipeline::{
    FullImage, FullRequest, FullTarget, NeutralOnly, PhotoSource, RenderOptions, Renderer,
};
use ym_core::session::{OpenOptions, Session};
use ym_core::settings::{AutoOr, NoiseReductionValue};
use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
use ym_gpu::queue::CancelToken;
use ym_raw::dng::samples::SampleFormat;
use ym_raw::dng::{DngKind, RawLayout, Stagger};

/// Where a file lives.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Src {
    /// `$YM_DNG_OPEN_DIR/<path>`.
    Open,
    /// `$YM_DNG_CONVERTED_DIR/<path>`.
    Converted,
}

/// The mosaic or the planes of a file.
#[derive(Clone, Copy, Debug)]
enum Shape {
    /// `rows` by `cols` repeat, `planes` colours, the `CFALayout`.
    Cfa(u8, u8, u8, Stagger),
    /// LinearRaw with this many planes.
    Linear(u8),
}

/// What a file must be.
#[derive(Clone, Copy, Debug)]
enum Expect {
    /// Refused with exactly this sentence.
    Refused(&'static str),
    /// Opens as described, and renders with a mean display-linear level in `mean`.
    Opens {
        kind: DngKind,
        /// `matrix`, `sony_registry`, `sony_stand_in` or `fujifilm_stand_in` (`ym info`'s route id).
        route: &'static str,
        shape: Shape,
        /// `SamplesPerPixel` of the stored image.
        spp: u16,
        bits: u16,
        float: bool,
        compression: u16,
        /// The whole stored image.
        size: (u32, u32),
        scale: Option<[f64; 2]>,
        mean: (f64, f64),
    },
}

#[derive(Clone, Copy, Debug)]
struct Row {
    src: Src,
    path: &'static str,
    expect: Expect,
}

const CFA22: Shape = Shape::Cfa(2, 2, 3, Stagger::Rectangular);
const NOT_READ: &str = "This DNG uses a compression Yellowmoon can't read.";
const U: Option<[f64; 2]> = Some([1.0, 1.0]);

/// Shorthand for the many rows that differ in a few fields.
#[allow(clippy::too_many_arguments)]
const fn opens(
    kind: DngKind,
    route: &'static str,
    shape: Shape,
    spp: u16,
    bits: u16,
    float: bool,
    compression: u16,
    size: (u32, u32),
    scale: Option<[f64; 2]>,
    mean: (f64, f64),
) -> Expect {
    Expect::Opens {
        kind,
        route,
        shape,
        spp,
        bits,
        float,
        compression,
        size,
        scale,
        mean,
    }
}

const fn open(path: &'static str, expect: Expect) -> Row {
    Row {
        src: Src::Open,
        path,
        expect,
    }
}

const fn conv(path: &'static str, expect: Expect) -> Row {
    Row {
        src: Src::Converted,
        path,
        expect,
    }
}

use DngKind::{Other, Sony};
use Stagger::{A, Rectangular};

/// Every file of both kinds. The `mean` ranges are the measured mean display-linear level (all three channels) widened
/// to a factor of 0.6 below and 1.6 above: they fail a black, white or non-finite picture, not a small change.
///
/// Four ranges were set before the reader fixes of DN-15 were merged and were narrowed to the first run after the merge:
/// the X-Pro2 HDR merge (0.0060, as measured on a patched copy before the merge) and the `default` files of `s3pro`
/// (0.3089), `s5pro` (0.1360) and `f550` (0.1904). The HDR merge and `default/x20` were measured again on the profile
/// route (RF-06, 2026-12-25).
const ROWS: &[Row] = &[
    // ---- open files -----------------------------------------------------------------------------------------------
    open("GoPro/HERO6 Black_16bit_4x3.GPR", Expect::Refused(NOT_READ)),
    open(
        "Insta360/IMG_20230306_130259_00_105.dng",
        opens(
            Other,
            "matrix",
            Shape::Cfa(2, 2, 3, Rectangular),
            1,
            16,
            false,
            1,
            (3040, 6080),
            None,
            (0.017, 0.046),
        ),
    ),
    open(
        "Olympus/2018-11-23_B230142.dng",
        opens(
            Other,
            "matrix",
            CFA22,
            1,
            16,
            false,
            1,
            (4608, 3456),
            None,
            (0.14, 0.38),
        ),
    ),
    open(
        "Olympus/2017-12-29_10.33.16.dng",
        opens(
            Other,
            "matrix",
            CFA22,
            1,
            16,
            false,
            7,
            (4640, 3472),
            U,
            (0.082, 0.22),
        ),
    ),
    // A Fujifilm X mosaic takes the profiles (`docs/39` section 3.1); this X-Pro2 has none of its own.
    open(
        "Fujifilm/danyelle-north-vancouver-20200815-9376-hdr.dng",
        opens(
            Other,
            "fujifilm_stand_in",
            Shape::Cfa(6, 6, 3, Rectangular),
            1,
            32,
            true,
            1,
            (6032, 4032),
            None,
            // 0.0095 on the profile route (0.0060 by its matrices).
            (0.0057, 0.0152),
        ),
    ),
    open(
        "Sony/ASG09672.dng",
        opens(
            Sony,
            "sony_stand_in",
            CFA22,
            1,
            16,
            false,
            7,
            (5504, 3672),
            U,
            (0.042, 0.112),
        ),
    ),
    open(
        "Sony/DSC02357.dng",
        opens(
            Sony,
            "sony_stand_in",
            CFA22,
            1,
            16,
            false,
            7,
            (4288, 2856),
            U,
            (0.21, 0.556),
        ),
    ),
    // ---- converter files (Adobe DNG Converter 19.0; `default` is -c, `linear` is -l) ---------------------------------
    // A Fujifilm X mosaic takes the profiles (`docs/39` section 3.1); its `linear` file keeps the matrices.
    conv(
        "default/xpro1.dng",
        opens(
            Other,
            "fujifilm_stand_in",
            Shape::Cfa(6, 6, 3, Rectangular),
            1,
            16,
            false,
            7,
            (4952, 3288),
            // Not scaled: the RAF's record and its crop (`docs/39` section 3.2).
            None,
            (0.15, 0.41),
        ),
    ),
    // A Fujifilm X mosaic takes the profiles, as `xpro1`. The FinePix files below keep the matrices.
    conv(
        "default/x20.dng",
        opens(
            Other,
            "fujifilm_stand_in",
            Shape::Cfa(6, 6, 3, Rectangular),
            1,
            16,
            false,
            7,
            (4032, 3012),
            // Not scaled: the RAF's record and its crop (`docs/39` section 3.2).
            None,
            // 0.1986 on the profile route, with its exposure offset (0.136 by its matrices, as the linear file).
            (0.119, 0.317),
        ),
    ),
    conv(
        "default/s2pro.dng",
        opens(
            Other,
            "matrix",
            Shape::Cfa(2, 4, 3, A),
            1,
            16,
            false,
            7,
            (2880, 2144),
            Some([0.7105263157894737, 1.4210526315789473]),
            (0.187, 0.5),
        ),
    ),
    conv(
        "default/s3pro.dng",
        opens(
            Other,
            "matrix",
            Shape::Cfa(2, 4, 3, A),
            2,
            16,
            false,
            7,
            (4288, 1440),
            Some([0.7148936170212766, 1.4297872340425532]),
            (0.185, 0.494),
        ),
    ),
    conv(
        "default/s5pro.dng",
        opens(
            Other,
            "matrix",
            Shape::Cfa(2, 4, 3, A),
            2,
            16,
            false,
            7,
            (4288, 1440),
            Some([0.7148936170212766, 1.4297872340425532]),
            (0.082, 0.218),
        ),
    ),
    conv(
        "default/f550.dng",
        opens(
            Other,
            "matrix",
            Shape::Cfa(2, 2, 3, Rectangular),
            2,
            16,
            false,
            7,
            (3262, 2464),
            Some([1.4187192118226601, 1.4187192118226601]),
            (0.114, 0.305),
        ),
    ),
    conv(
        "default/d1x.dng",
        opens(
            Other,
            "matrix",
            Shape::Cfa(2, 2, 3, Rectangular),
            1,
            16,
            false,
            7,
            (4024, 1324),
            Some([0.75, 1.5]),
            (0.084, 0.224),
        ),
    ),
    conv(
        "default/d1xlossy.dng",
        opens(
            Other,
            "matrix",
            Shape::Cfa(2, 2, 3, Rectangular),
            1,
            16,
            false,
            7,
            (4024, 1324),
            Some([0.75, 1.5]),
            (0.087, 0.233),
        ),
    ),
    conv(
        "default/f828.dng",
        opens(
            Sony,
            "matrix",
            Shape::Cfa(2, 2, 4, Rectangular),
            1,
            16,
            false,
            7,
            (3360, 2460),
            Some([1.0, 1.0]),
            (0.109, 0.291),
        ),
    ),
    conv(
        "default/e5700.dng",
        opens(
            Other,
            "matrix",
            Shape::Cfa(2, 2, 4, Rectangular),
            1,
            16,
            false,
            7,
            (2576, 1924),
            Some([1.0, 1.0]),
            (0.133, 0.355),
        ),
    ),
    conv(
        "default/g1.dng",
        opens(
            Other,
            "matrix",
            Shape::Cfa(2, 2, 4, Rectangular),
            1,
            16,
            false,
            7,
            (2144, 1560),
            Some([1.0, 1.0]),
            (0.148, 0.396),
        ),
    ),
    conv(
        "default/pro70.dng",
        opens(
            Other,
            "matrix",
            Shape::Cfa(8, 2, 4, Rectangular),
            1,
            16,
            false,
            7,
            (1552, 1024),
            Some([1.0, 1.0]),
            (0.207, 0.551),
        ),
    ),
    conv(
        "linear/xpro1.dng",
        opens(
            Other,
            "matrix",
            Shape::Linear(3),
            3,
            16,
            false,
            7,
            (4952, 3288),
            Some([1.0, 1.0]),
            (0.155, 0.414),
        ),
    ),
    conv(
        "linear/x20.dng",
        opens(
            Other,
            "matrix",
            Shape::Linear(3),
            3,
            16,
            false,
            7,
            (4032, 3012),
            Some([1.0, 1.0]),
            (0.082, 0.218),
        ),
    ),
    conv(
        "linear/s2pro.dng",
        opens(
            Other,
            "matrix",
            Shape::Linear(3),
            3,
            16,
            false,
            7,
            (2880, 4288),
            Some([0.7105263157894737, 0.7105263157894737]),
            (0.187, 0.5),
        ),
    ),
    conv(
        "linear/s3pro.dng",
        opens(
            Other,
            "matrix",
            Shape::Linear(3),
            3,
            16,
            false,
            7,
            (4287, 2880),
            Some([0.7148936170212766, 0.7148936170212766]),
            (0.012, 0.032),
        ),
    ),
    conv(
        "linear/s5pro.dng",
        opens(
            Other,
            "matrix",
            Shape::Linear(3),
            3,
            16,
            false,
            7,
            (4287, 2880),
            Some([0.7148936170212766, 0.7148936170212766]),
            (0.0025, 0.0067),
        ),
    ),
    conv(
        "linear/f550.dng",
        opens(
            Other,
            "matrix",
            Shape::Linear(3),
            3,
            16,
            false,
            7,
            (6524, 4928),
            Some([0.7093596059113301, 0.7093596059113301]),
            (0.11, 0.294),
        ),
    ),
    conv(
        "linear/d1x.dng",
        opens(
            Other,
            "matrix",
            Shape::Linear(3),
            3,
            16,
            false,
            7,
            (4024, 2648),
            Some([0.75, 0.75]),
            (0.084, 0.224),
        ),
    ),
    conv(
        "linear/d1xlossy.dng",
        opens(
            Other,
            "matrix",
            Shape::Linear(3),
            3,
            16,
            false,
            7,
            (4024, 2648),
            Some([0.75, 0.75]),
            (0.088, 0.233),
        ),
    ),
    conv(
        "linear/f828.dng",
        opens(
            Sony,
            "matrix",
            Shape::Linear(4),
            4,
            16,
            false,
            7,
            (3288, 2460),
            Some([1.0, 1.0]),
            (0.109, 0.292),
        ),
    ),
    conv(
        "linear/e5700.dng",
        opens(
            Other,
            "matrix",
            Shape::Linear(4),
            4,
            16,
            false,
            7,
            (2576, 1924),
            Some([1.0, 1.0]),
            (0.133, 0.356),
        ),
    ),
    conv(
        "linear/g1.dng",
        opens(
            Other,
            "matrix",
            Shape::Linear(4),
            4,
            16,
            false,
            7,
            (2088, 1550),
            Some([1.0, 1.0]),
            (0.148, 0.396),
        ),
    ),
    conv(
        "linear/pro70.dng",
        opens(
            Other,
            "matrix",
            Shape::Linear(4),
            4,
            16,
            false,
            7,
            (1552, 1024),
            Some([1.0, 1.0]),
            (0.207, 0.551),
        ),
    ),
];

fn dir_of(src: Src) -> Option<PathBuf> {
    let (var, hint) = match src {
        Src::Open => ("YM_DNG_OPEN_DIR", "tools/fetch/dng-open.sh"),
        Src::Converted => (
            "YM_DNG_CONVERTED_DIR",
            "the dng-converted job of ci.yml (tools/dng-convert/ci-files.sh)",
        ),
    };
    match std::env::var_os(var) {
        None => {
            let _ = writeln!(
                std::io::stderr(),
                "\n* SKIPPED in dng_real_files: {var} is not set ({hint} makes the files; CI sets it)\n"
            );
            None
        }
        Some(dir) => {
            let dir = PathBuf::from(dir);
            assert!(
                dir.is_dir(),
                "{var} is set to {} but that is not a folder",
                dir.display()
            );
            Some(dir)
        }
    }
}

/// `YM_DNG_REAL_ONLY=text` runs only the files whose table path contains `text` (to look at one file; unset in CI).
fn only(path: &str) -> bool {
    std::env::var("YM_DNG_REAL_ONLY").map_or(true, |t| path.contains(&t))
}

/// The rows of a source whose folder is set, with their full paths; a missing file fails here.
fn rows_of(src: Src) -> Vec<(Row, PathBuf)> {
    let Some(dir) = dir_of(src) else {
        return Vec::new();
    };
    ROWS.iter()
        .filter(|r| r.src == src && only(r.path))
        .map(|r| {
            let path = dir.join(r.path);
            assert!(
                path.is_file(),
                "{} is missing: the set variable says the files are there",
                path.display()
            );
            (*r, path)
        })
        .collect()
}

fn mean_rgb(img: &FullImage) -> f64 {
    img.rgb.iter().map(|v| f64::from(*v)).sum::<f64>() / img.rgb.len().max(1) as f64
}

// ---------------------------------------------------------------------------------------------
// Opening
// ---------------------------------------------------------------------------------------------

fn check_opens(src: Src) {
    for (row, path) in rows_of(src) {
        let name = row.path;
        let probed = ym_raw::metadata::probe(&path);
        match row.expect {
            Expect::Refused(sentence) => {
                let err = probed.expect_err(&format!("{name} must be refused"));
                assert_eq!(err.to_string(), sentence, "{name}");
                let _ = writeln!(std::io::stderr(), "[DN-15] {name}: refused, \"{err}\"");
            }
            Expect::Opens {
                kind,
                route,
                shape,
                spp,
                bits,
                float,
                compression,
                size,
                scale,
                ..
            } => {
                let meta = probed.unwrap_or_else(|e| panic!("{name}: {e} {:?}", e.detail()));
                let info = meta.dng.as_deref().expect("a DNG");
                assert_eq!(info.kind, kind, "{name}");
                match (&info.layout, shape) {
                    (RawLayout::Cfa(cfa), Shape::Cfa(rows, cols, planes, stagger)) => {
                        assert_eq!(
                            (cfa.rows, cfa.cols, cfa.planes, cfa.stagger),
                            (rows, cols, planes, stagger),
                            "{name}: repeat, planes, CFALayout"
                        );
                    }
                    (RawLayout::Linear { planes, .. }, Shape::Linear(want)) => {
                        assert_eq!(*planes, want, "{name}");
                    }
                    (got, want) => panic!("{name}: layout {got:?}, expected {want:?}"),
                }
                assert_eq!(info.samples_per_pixel, spp, "{name}: samples per pixel");
                assert_eq!(info.bits_per_sample, bits, "{name}: bits");
                assert_eq!(
                    info.sample_format == SampleFormat::Float,
                    float,
                    "{name}: float"
                );
                assert_eq!(info.compression, compression, "{name}: compression");
                assert_eq!((info.width, info.height), size, "{name}: size");
                match (info.default_scale, scale) {
                    (None, None) => {}
                    (Some(g), Some(w)) => assert!(
                        (g[0] - w[0]).abs() < 1e-9 && (g[1] - w[1]).abs() < 1e-9,
                        "{name}: DefaultScale {g:?}, expected {w:?}"
                    ),
                    (g, w) => panic!("{name}: DefaultScale {g:?}, expected {w:?}"),
                }
                let meta = require_built(meta).unwrap_or_else(|e| panic!("{name} refused: {e}"));
                let stand_in = PhotoCamera::new(&profiles(), &meta, None).card().stand_in;
                let got = route_name(&meta, stand_in).expect("a DNG has a route").id;
                assert_eq!(got, route, "{name}: route");
                let _ = writeln!(
                    std::io::stderr(),
                    "[DN-15] {name}: {kind:?}, route {got}, {shape:?}, spp {spp}, {bits} bits, compression {compression}, {}x{}",
                    size.0,
                    size.1
                );
            }
        }
    }
}

#[test]
fn opens_the_open_files() {
    check_opens(Src::Open);
}

#[test]
fn opens_the_converter_files() {
    check_opens(Src::Converted);
}

// ---------------------------------------------------------------------------------------------
// Rendering on the CPU and on the device
// ---------------------------------------------------------------------------------------------

fn render(path: &Path, gpu: Option<&Arc<Gpu>>) -> FullImage {
    render_at(path, gpu, None)
}

/// [`render`] with the exposure set to `ev` stops (absolute, Auto off) when given.
fn render_at(path: &Path, gpu: Option<&Arc<Gpu>>, ev: Option<f64>) -> FullImage {
    render_with(path, gpu, ev, Edit::default())
}

/// What [`render_with`] changes from the photo's own settings, apart from the exposure.
#[derive(Debug, Default, Clone, Copy)]
struct Edit {
    /// Luminance, Colour and Detail all at 0: no noise reduction.
    nr_off: bool,
    /// Highlight recovery off: a blown cell keeps the clipped samples' colour.
    recovery_off: bool,
}

/// [`render_at`] with the changes of `edit`.
fn render_with(path: &Path, gpu: Option<&Arc<Gpu>>, ev: Option<f64>, edit: Edit) -> FullImage {
    let session = Session::new(base_env());
    let out = session.open(&[path.to_path_buf()], OpenOptions::default());
    assert_eq!(out.added.len(), 1, "{} opens", path.display());
    settle(&session);
    let id = out.added[0];
    let view = session.view(id).expect("view");
    let raw = session.raw_image(id).expect("raw");
    let mut source = PhotoSource::from_view(&view, raw);
    if let Some(ev) = ev {
        let mut settings = source.settings.clone();
        settings.input_mut().exposure = ym_core::settings::ExposureSetting::manual_ev(ev);
        source = source.with_settings(settings);
    }
    if edit.recovery_off {
        let mut settings = source.settings.clone();
        settings.input_mut().decode.highlight_recovery = false;
        source = source.with_settings(settings);
    }
    if edit.nr_off {
        let mut settings = source.settings.clone();
        settings.input_mut().noise_reduction = AutoOr::Manual(NoiseReductionValue {
            luminance: 0.0,
            color: 0.0,
            detail: 0.0,
        });
        source = source.with_settings(settings);
    }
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
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn gpu() -> Option<Arc<Gpu>> {
    match Gpu::start(GpuConfig::default()) {
        Ok(g) => Some(Arc::new(g)),
        Err(e) => {
            assert!(
                !gpu_required_by_env(),
                "YM_REQUIRE_GPU is set but no GPU adapter could be opened: {e}"
            );
            let _ = writeln!(
                std::io::stderr(),
                "\n* GPU TESTS SKIPPED in dng_real_files: {e}\n"
            );
            None
        }
    }
}

fn mean_range_of(row: &Row) -> Option<(f64, f64)> {
    match row.expect {
        Expect::Opens { mean, .. } => Some(mean),
        Expect::Refused(_) => None,
    }
}

fn check_cpu(src: Src) {
    for (row, path) in rows_of(src) {
        let Some((lo, hi)) = mean_range_of(&row) else {
            continue;
        };
        let img = render(&path, None);
        assert!(
            img.rgb.iter().all(|v| v.is_finite()),
            "{}: a value is not finite",
            row.path
        );
        let mean = mean_rgb(&img);
        let _ = writeln!(
            std::io::stderr(),
            "[DN-15] {}: CPU render {}x{}, mean display-linear {:.4} (range {lo} to {hi})",
            row.path,
            img.width,
            img.height,
            mean
        );
        assert!(
            (lo..=hi).contains(&mean),
            "{}: the mean level {mean:.4} is outside {lo} to {hi}",
            row.path
        );
    }
}

#[test]
fn cpu_renders_the_open_files() {
    check_cpu(Src::Open);
}

#[test]
fn cpu_renders_the_converter_files() {
    check_cpu(Src::Converted);
}

/// The share of values (r, g, b of every pixel) on which the device picture differs from the CPU picture by more than
/// [`DEVICE_STEP`] (display-linear). A real photograph has a few such values at sharp edges on the ordinary mosaic path, for
/// an ARW as for a DNG (lavapipe, measured 2026-12-21, docs/38 section 36): ARW 1.9e-6 (A7 III), 1.6e-6 (A9 III), 1.2e-5
/// (RX100 VII, the worst), 0 (A6000); the DNGs in this test 3e-8 to 7.4e-7. A largest-difference bound would only
/// restate the worst edge pixel (0.091 on the RX100 VII ARW), so the bound is on the share. 2e-5 is 1.7 times the worst ARW.
///
/// **The device tests render with noise reduction at 0 on both sides, for every row** (Luminance, Colour and Detail 0), so
/// that they check the DNG-specific stages (the reader, the matrix route, the mosaic layouts, R9's `DefaultScale`) at this
/// bound. Why not the default settings: method A's hard DCT thresholds flip between f32 on the device and f64 on the CPU on
/// noisy content, and the same map of flips appears on the CPU alone under an input perturbation of one f32 ulp
/// (`docs/38` section 36.7, DN-15c: F550EXR, 723 values over 2e-3 on its stored grid, no border fault). Method A is checked
/// on its own (`gpu_bm_dct`, `gpu_bm_dct_borders`, with their documented bounds), and the whole pipeline at the default
/// settings is gated by `golden device-check` (`GpuGate::CALIBRATED`) in the `golden-gpu` CI job on these same files. The
/// default-settings comparison is `golden device-check`'s; the shares measured at the defaults on 2026-12-21 are in
/// `docs/38` section 36.7.
const DEVICE_SHARE_BOUND: f64 = 2e-5;
/// The step of [`DEVICE_SHARE_BOUND`]: the largest difference of the other DNG device tests, which render generated scenes.
const DEVICE_STEP: f32 = 2e-3;

fn check_device(src: Src) {
    let rows = rows_of(src);
    if rows.is_empty() {
        return;
    }
    let Some(gpu) = gpu() else { return };
    for (row, path) in rows {
        if mean_range_of(&row).is_none() {
            continue;
        }
        let host = render_with(
            &path,
            None,
            None,
            Edit {
                nr_off: true,
                ..Edit::default()
            },
        );
        let device = render_with(
            &path,
            Some(&gpu),
            None,
            Edit {
                nr_off: true,
                ..Edit::default()
            },
        );
        assert!(
            !device.fell_back_to_cpu,
            "{}: {:?}",
            row.path, device.report.notes
        );
        assert_eq!(
            (device.width, device.height),
            (host.width, host.height),
            "{}",
            row.path
        );
        let worst = host
            .rgb
            .iter()
            .zip(&device.rgb)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let over = host
            .rgb
            .iter()
            .zip(&device.rgb)
            .filter(|(a, b)| (**a - **b).abs() > DEVICE_STEP)
            .count();
        let _ = writeln!(
            std::io::stderr(),
            "[DN-15] {}: noise reduction 0, device against CPU, max |d| = {worst:.3e}; device groups {}",
            row.path,
            device.report.runs.device_groups
        );
        let share = over as f64 / host.rgb.len() as f64;
        let _ = writeln!(
            std::io::stderr(),
            "[DN-15] {}: {over} values over {DEVICE_STEP:e}, share {share:.2e} (bound {DEVICE_SHARE_BOUND:e})",
            row.path
        );
        assert!(
            share < DEVICE_SHARE_BOUND,
            "{}: {over} values differ by more than {DEVICE_STEP:e}",
            row.path
        );
    }
}

#[test]
fn device_renders_the_open_files_like_the_cpu() {
    check_device(Src::Open);
}

#[test]
fn device_renders_the_converter_files_like_the_cpu() {
    check_device(Src::Converted);
}

// ---------------------------------------------------------------------------------------------
// The converter's mosaic against the converter's own linear rendering of the same raw
// ---------------------------------------------------------------------------------------------

/// Cells per side of the grid the two pictures are compared on.
const GRID: usize = 16;

/// Mean colour of each cell of a `GRID` by `GRID` grid laid over the whole picture, row by row.
fn grid_means(img: &FullImage) -> Vec<[f64; 3]> {
    let mut out = Vec::with_capacity(GRID * GRID);
    for gy in 0..GRID {
        for gx in 0..GRID {
            let (x0, x1) = (gx * img.width / GRID, (gx + 1) * img.width / GRID);
            let (y0, y1) = (gy * img.height / GRID, (gy + 1) * img.height / GRID);
            let mut sum = [0.0f64; 3];
            for y in y0..y1 {
                for x in x0..x1 {
                    let at = 3 * (y * img.width + x);
                    for (c, v) in sum.iter_mut().enumerate() {
                        *v += f64::from(img.rgb[at + c]);
                    }
                }
            }
            let n = ((x1 - x0) * (y1 - y0)).max(1) as f64;
            out.push(sum.map(|v| v / n));
        }
    }
    out
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// `(median, 95th percentile, scale)` of the relative difference of the cell means of `a` and `b` after the one exposure
/// scale that makes their total equal: `|a - s b| / max(a, s b, FLOOR)` over every cell and channel, leaving out the
/// cells marked in `excluded` (row by row, `GRID` by `GRID`).
fn mosaic_against_linear_numbers(
    a: &FullImage,
    b: &FullImage,
    excluded: &[bool],
) -> (f64, f64, f64) {
    /// Display-linear light below which a relative difference means nothing (deep shadow).
    const FLOOR: f64 = 0.02;
    let (ma, mb) = (grid_means(a), grid_means(b));
    let kept = |i: &usize| !excluded[*i];
    let total_a: f64 = (0..ma.len()).filter(kept).flat_map(|i| ma[i]).sum();
    let total_b: f64 = (0..mb.len()).filter(kept).flat_map(|i| mb[i]).sum();
    let scale = total_a / total_b;
    let mut rel: Vec<f64> = ma
        .iter()
        .zip(&mb)
        .enumerate()
        .filter(|(i, _)| !excluded[*i])
        .map(|(_, pq)| pq)
        .flat_map(|(p, q)| (0..3).map(move |c| (p[c], scale * q[c])))
        .map(|(x, y)| (x - y).abs() / x.max(y).max(FLOOR))
        .collect();
    rel.sort_by(f64::total_cmp);
    (percentile(&rel, 0.5), percentile(&rel, 0.95), scale)
}

/// The gain of a converter pair and the cells to leave out, from the decoded samples (no per-file number).
///
/// The gain is the median, over the blocks of a 16 by 16 grid of the stored array, of the sum of the block means of the
/// LinearRaw channels over the sum of the block means of the CFA planes, each normalised by its own black and white level.
/// The sums do not depend on which plane is which colour. The mosaic's samples first take the file's own gain opcodes
/// (`GainMap`, `FixVignetteRadial` of `OpcodeList2`), through the code the renderer uses: Adobe's linear file has them
/// baked in, and a render applies them, so a gain read without them would count them twice. Only blocks below the knee
/// count (below). It is 1 within a few percent for a file whose two renderings Adobe made alike, and `2^-3.7` to `2^-3.9` for the S3 Pro and S5 Pro, whose
/// LinearRaw is darker by their `BaselineExposure`, which Yellowmoon does not apply (`docs/38` section 36.6).
///
/// **The knee.** A file with a second sample per pixel (S3 Pro, S5 Pro, F550EXR) is merged by Adobe above the knee of the
/// main photodiode: the highlight comes from sample 1 scaled by the ratio of the two photodiodes, which is not linear in
/// sample 0, and reading sample 0 alone does not reproduce it (section 36.6: S5 Pro from about 30 % of white, S3 Pro from
/// about 60 %). The cells whose block holds a sample 0 above [`KNEE`] of white are left out of the comparison (`true` in the
/// second value) for such a file; a file with one sample per pixel has no merge and leaves nothing out.
fn gain_and_knee(default: &Path, linear: &Path) -> (f64, Vec<bool>) {
    /// The level of sample 0, in white, from which a block counts as above the knee.
    const KNEE: f64 = 0.2;
    let info = ym_raw::dng::probe(default).expect("probe default");
    let cfa = info.layout.cfa().cloned().expect("a mosaic");
    let two_samples = info.samples_per_pixel > 1;
    let (d, l) = (
        ym_raw::dng::decode(default).expect("decode default"),
        ym_raw::dng::decode(linear).expect("decode linear"),
    );
    let (dw, dh) = (d.info.width as usize, d.info.height as usize);
    let (lw, lh) = (l.info.width as usize, l.info.height as usize);
    let (db, dwh) = (
        f64::from(d.info.levels.black[0]),
        f64::from(d.info.levels.white[0]),
    );
    let (lb, lwh) = (
        f64::from(l.info.levels.black[0]),
        f64::from(l.info.levels.white[0]),
    );
    let (dd, ld) = (
        d.data.as_u16().expect("16-bit default"),
        l.data.as_u16().expect("16-bit linear"),
    );
    // The gain opcodes of `OpcodeList2`, on the active area they act on.
    let active = d.info.active_area;
    let gains = OpcodeSource::from_lists(
        &d.info.opcodes,
        (active.width as usize, active.height as usize),
        (0, 0),
        true,
        true,
    )
    .list2
    .and_then(|stage| stage.without_non_vignetting());
    let with_gains = |v: f64, x: usize, y: usize| {
        let (col, row) = (
            (x as u32).checked_sub(active.x),
            (y as u32).checked_sub(active.y),
        );
        match (&gains, col, row) {
            (Some(stage), Some(col), Some(row)) if col < active.width && row < active.height => {
                f64::from(stage.apply_one(v as f32, row, col, 0))
            }
            _ => v,
        }
    };
    let planes = usize::from(cfa.planes);
    let (rows, cols) = (usize::from(cfa.rows), usize::from(cfa.cols));
    let lin_planes = usize::from(l.info.samples_per_pixel);
    let mut ratios = Vec::new();
    let mut excluded = vec![false; GRID * GRID];
    for by in 0..GRID {
        for bx in 0..GRID {
            let (x0, x1) = (bx * dw / GRID, (bx + 1) * dw / GRID);
            let (y0, y1) = (by * dh / GRID, (by + 1) * dh / GRID);
            let mut sum = vec![0.0f64; planes];
            let mut count = vec![0usize; planes];
            let mut top = 0.0f64;
            for y in y0..y1 {
                for x in x0..x1 {
                    let v = (f64::from(dd[y * dw + x]) - db) / (dwh - db);
                    let p = usize::from(cfa.plane_of[(y % rows) * cols + x % cols]);
                    sum[p] += with_gains(v, x, y);
                    count[p] += 1;
                    top = top.max(v);
                }
            }
            let cfa_sum: f64 = sum
                .iter()
                .zip(&count)
                .map(|(s, n)| s / (*n).max(1) as f64)
                .sum();
            let (lx0, lx1) = (bx * lw / GRID, (bx + 1) * lw / GRID);
            let (ly0, ly1) = (by * lh / GRID, (by + 1) * lh / GRID);
            let mut lsum = 0.0f64;
            for y in ly0..ly1 {
                for x in lx0..lx1 {
                    for c in 0..lin_planes {
                        lsum += (f64::from(ld[(y * lw + x) * lin_planes + c]) - lb) / (lwh - lb);
                    }
                }
            }
            let lin_sum = lsum / ((lx1 - lx0) * (ly1 - ly0)).max(1) as f64;
            let above = two_samples && top >= KNEE;
            excluded[by * GRID + bx] = above;
            if !above && cfa_sum > 0.002 * planes as f64 && lin_sum > 1e-4 {
                ratios.push(lin_sum / cfa_sum);
            }
        }
    }
    assert!(
        ratios.len() >= 12,
        "{}: only {} blocks to take the gain from",
        default.display(),
        ratios.len()
    );
    ratios.sort_by(f64::total_cmp);
    (ratios[ratios.len() / 2], excluded)
}

/// The converter inputs and the bound each is held to: the median and the 95th percentile of the relative difference.
/// The bounds are 1.5 times the measured median and 1.3 times the measured 95th percentile (DN-15, `docs/38` section 36.7);
/// they guard against regressions and are not loosened without the owner. Measured with highlight recovery off
/// (2026-12-25; median, p95): X-Pro1 0.0025 and 0.0206, X20 0.0010 and 0.0063, S2 Pro 0.0005 and 0.0045, S3 Pro 0.0021
/// and 0.0087, S5 Pro 0.0074 and 0.0212, F550EXR 0.0488 and 0.2232, D1X 0.0015 and 0.0154, D1X lossy 0.0010 and 0.0087,
/// F828 0.0039 and 0.0366, E5700 0.0023 and 0.0209, G1 0.0007 and 0.0030, Pro70 0.0005 and 0.0088. The X-Pro1's 95th
/// percentile bound stays at 0.0267: 1.3 times 0.0206 would be 0.0268.
///
/// The two renders are tone-mapped from the same level (`gain_and_knee`): the mosaic at 0 EV, the linear file at minus the
/// log of its gain from the samples (3.69 and 3.89 EV for the S3 Pro and S5 Pro, about 0 for the
/// rest), and the cells above the knee of a two-sample file are left out (Adobe's merge of the second sample). The
/// F550EXR's linear file is twice the size and demosaiced by Adobe, which is what its 95th percentile shows.
///
/// **Both renders have highlight recovery off.** The pair compares the reader, the levels, the demosaic and the colour. R5
/// runs on a mosaic and not on a LinearRaw file, so in a blown cell it would compare the recovery with Adobe's clipped
/// samples (the E5700's blown snow is neutral with R5 and pink without, as in Adobe's linear file, seen at -2 EV). R5 has
/// its own tests in `tests/cfa_layouts/highlights.rs`.
///
/// **Fujifilm pairs (`xpro1`, `x20`): both sides by the matrices.** A Fujifilm X mosaic takes a camera profile and its
/// linear file the file's matrices (`docs/39` section 3.1), so the two differ in colour by design. The mosaic side is
/// therefore rendered from a copy whose make names no maker ([`without_maker`]), which takes the matrix route as its linear
/// file does; the bounds measure what they did before. The routes of the files as they are stay in [`ROWS`].
///
/// The X-Pro1's `default` file is the one of the set with a gain opcode (`FixVignetteRadial`). Until 2026-12-24 the gain
/// was read from the samples before that opcode and came out as 0.14 EV: the vignetting correction, counted twice
/// (the render applies it and Adobe's linear file has it baked in). The 0.0162 measured then was that error against a
/// second one in the shadows, which the noise estimate of DN-18 removed.
const PAIRS: &[(&str, f64, f64)] = &[
    ("xpro1", 0.0038, 0.0267),
    ("x20", 0.0015, 0.0082),
    ("s2pro", 0.0008, 0.0059),
    ("s3pro", 0.0032, 0.0114),
    ("s5pro", 0.0111, 0.0276),
    ("f550", 0.0732, 0.29),
    ("d1x", 0.0023, 0.0201),
    ("d1xlossy", 0.0015, 0.0113),
    ("f828", 0.0059, 0.0476),
    ("e5700", 0.0035, 0.0272),
    ("g1", 0.0011, 0.0039),
    ("pro70", 0.0008, 0.0115),
];

/// A copy of a Fujifilm DNG in `dir` whose `Make` is one nobody has, the same length, so that every offset stays. A
/// file of another maker is returned as it is.
fn without_maker(dng: &Path, dir: &Path) -> PathBuf {
    const MAKE: &[u8] = b"FUJIFILM\0";
    const OTHER: &[u8] = b"NOMAKER-\0";
    let info = ym_raw::dng::probe(dng).expect("probe");
    if !ym_raw::dng::fuji::takes_fuji_route(&info) {
        return dng.to_path_buf();
    }
    let mut bytes = std::fs::read(dng).expect("read");
    let found: Vec<usize> = bytes
        .windows(MAKE.len())
        .enumerate()
        .filter_map(|(at, w)| (w == MAKE).then_some(at))
        .collect();
    for at in found {
        bytes[at..at + OTHER.len()].copy_from_slice(OTHER);
    }
    let copy = dir.join(dng.file_name().expect("a file"));
    std::fs::write(&copy, bytes).expect("write");
    let info = ym_raw::dng::probe(&copy).expect("probe the copy");
    assert!(
        !ym_raw::dng::fuji::takes_fuji_route(&info),
        "{}: the copy still takes the profiles",
        dng.display()
    );
    copy
}

#[test]
fn mosaic_against_linear() {
    let Some(dir) = dir_of(Src::Converted) else {
        return;
    };
    let mut seen = BTreeMap::new();
    let copies = tempfile::tempdir().expect("a temporary folder");
    let recovery_off = Edit {
        recovery_off: true,
        ..Edit::default()
    };
    for (id, median_bound, p95_bound) in PAIRS {
        if !only(id) {
            continue;
        }
        let (d, l) = (
            dir.join(format!("default/{id}.dng")),
            dir.join(format!("linear/{id}.dng")),
        );
        assert!(
            d.is_file() && l.is_file(),
            "{id}: default or linear missing"
        );
        // Both are tone-mapped from the same level: the mosaic at 0 EV, the linear file at the EV that undoes its gain.
        // The levels are read from the file that is rendered: a Fujifilm DNG takes its black level and lens tables from the
        // camera's block in place of the file's opcodes, which its copy does not.
        let mosaic = without_maker(&d, copies.path());
        let (gain, excluded) = gain_and_knee(&mosaic, &l);
        let ev = -gain.log2();
        let (a, b) = (
            render_with(&mosaic, None, Some(0.0), recovery_off),
            render_with(&l, None, Some(ev), recovery_off),
        );
        let (median, p95, scale) = mosaic_against_linear_numbers(&a, &b, &excluded);
        let _ = writeln!(
            std::io::stderr(),
            "[DN-15] {id}: mosaic {}x{} against linear {}x{}: gain {:.3} EV, {} of 256 cells left out above the knee, exposure scale {scale:.4}, median relative difference {median:.4}, p95 {p95:.4} (bounds {median_bound} and {p95_bound})",
            a.width,
            a.height,
            b.width,
            b.height,
            gain.log2(),
            excluded.iter().filter(|e| **e).count()
        );
        seen.insert(*id, (median, p95));
        assert!(
            median <= *median_bound,
            "{id}: median {median:.4} over {median_bound}"
        );
        assert!(p95 <= *p95_bound, "{id}: p95 {p95:.4} over {p95_bound}");
    }
    assert!(!seen.is_empty(), "no pair was checked");
}

/// Every row of the converter set is in the table (the 12 inputs in both option sets) and nothing else is.
#[test]
fn the_tables_cover_the_converter_inputs() {
    let have: Vec<&str> = ROWS
        .iter()
        .filter(|r| r.src == Src::Converted)
        .map(|r| r.path)
        .collect();
    for (id, _, _) in PAIRS {
        for set in ["default", "linear"] {
            let want = format!("{set}/{id}.dng");
            assert!(have.iter().any(|p| *p == want), "{want} has no row");
        }
    }
    assert_eq!(have.len(), PAIRS.len() * 2);
    let open_rows = ROWS.iter().filter(|r| r.src == Src::Open).count();
    assert_eq!(open_rows, 7, "the seven files of tools/fetch/dng-open.json");
}
