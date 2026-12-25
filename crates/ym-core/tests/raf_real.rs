//! Real Fujifilm files (`tools/fetch/raf-samples.sh`) through the session and the views: the Fit view,
//! a binned zoom, the 100 % view and the Before view. Skips, loudly, when the files are absent.
//!
//! By default a file of each kind of camera runs; `YM_RAF_ALL=1` runs every file there. With
//! `YM_RAF_DUMP=<folder>` the pictures are written there as PPM files, and `YM_RAF_GPU=1` renders on
//! the graphics device.
mod common;

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::*;
use ym_core::pipeline::{
    FrameOptions, NeutralOnly, PhotoSource, RenderOptions, RenderedFrame, Renderer, ViewportMode,
    ViewportRect, ViewportState,
};
use ym_gpu::device::{Gpu, GpuConfig};
use ym_gpu::queue::CancelToken;

/// X-Trans and Bayer, the oldest to the newest, small sensors and medium format.
const REPRESENTATIVE: [&str; 7] = [
    "X10_uncompressed_12",
    "X-A1_uncompressed_12",
    "X-Pro1_uncompressed_12",
    "X-T10_uncompressed_14",
    "X-T100_uncompressed_14",
    "X-T3_lossless_14",
    "GFX_50S_lossless_14",
];

fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/raf")
}

fn write_ppm(dir: &Path, name: &str, frame: &RenderedFrame) {
    let mut out = format!("P6\n{} {}\n255\n", frame.width, frame.height).into_bytes();
    out.extend(frame.rgba.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
    std::fs::write(dir.join(format!("{name}.ppm")), out).expect("write the dump");
}

#[test]
fn real_files_render_in_every_view() {
    let mut files: Vec<PathBuf> = std::fs::read_dir(folder())
        .map(|d| {
            d.filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("raf")))
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    if std::env::var_os("YM_RAF_ALL").is_none() {
        files.retain(|p| {
            p.file_stem()
                .is_some_and(|s| REPRESENTATIVE.iter().any(|r| *r == s))
        });
    }
    if files.is_empty() {
        let _ = writeln!(
            std::io::stderr(),
            "\n* REAL RAF TESTS SKIPPED: run tools/fetch/raf-samples.sh\n"
        );
        return;
    }
    let gpu = std::env::var_os("YM_RAF_GPU")
        .map(|_| Arc::new(Gpu::start(GpuConfig::default()).expect("a graphics device")));
    let renderer = Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            gpu_stages: ym_core::app::gpu::GpuStages::ALL,
            gpu_strict: gpu.is_some(),
            gpu,
            data_root: Some(data_root()),
            ..RenderOptions::default()
        },
    )
    .expect("render thread");
    let dump = std::env::var_os("YM_RAF_DUMP").map(PathBuf::from);
    if let Some(d) = &dump {
        std::fs::create_dir_all(d).expect("the dump folder");
    }
    for path in files {
        let name = path
            .file_stem()
            .expect("a name")
            .to_string_lossy()
            .into_owned();
        let dir = tempfile::tempdir().expect("temp dir");
        let link = dir.path().join("DSCF0001.RAF");
        std::os::unix::fs::symlink(path.canonicalize().expect("the file"), &link).expect("link");
        let d = Developed::open(dir);
        let view = d.session.view(d.id).expect("view");
        let src = d.source();
        let estimates = &view.estimates;
        assert!(
            (-4.0..=4.0).contains(&estimates.color.ev_auto),
            "{name}: {}",
            estimates.color.ev_auto
        );
        assert!(
            view.camera
                .matched
                .profile
                .as_str()
                .starts_with("fujifilm-")
        );

        let mut state = ViewportState::new(ViewportRect::cell(1200.0, 900.0, 1.0));
        let render = |src: &PhotoSource, state: &ViewportState| {
            let f = renderer
                .viewport_frame(src, state, &FrameOptions::default(), &CancelToken::new())
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(f.rgba.chunks(4).any(|p| p[1] > 0), "{name}: a black frame");
            f
        };
        let fit = render(&src, &state);
        // The renderer makes the Before view's own source when the state asks for that view.
        state.before = true;
        let before = render(&src, &state);
        state.before = false;
        let full = src.raw.meta.raf.as_ref().map(|r| r.crop).expect("a RAF");
        let image = if fit.width >= fit.height {
            (full.width as usize, full.height as usize)
        } else {
            (full.height as usize, full.width as usize)
        };
        state.set_mode(ViewportMode::Percent { value: 25.0 }, image);
        let binned = render(&src, &state);
        state.set_mode(ViewportMode::Percent { value: 100.0 }, image);
        let actual = render(&src, &state);
        if let Some(dump) = &dump {
            write_ppm(dump, &format!("{name}.fit"), &fit);
            write_ppm(dump, &format!("{name}.before"), &before);
            write_ppm(dump, &format!("{name}.25"), &binned);
            write_ppm(dump, &format!("{name}.100"), &actual);
        }
        let _ = writeln!(
            std::io::stderr(),
            "{name}: ev {:.2}, noise a {:.3e} b {:.3e}, {:?}",
            estimates.color.ev_auto,
            estimates.noise.model.a,
            estimates.noise.model.b,
            actual.report.device
        );
    }
}
