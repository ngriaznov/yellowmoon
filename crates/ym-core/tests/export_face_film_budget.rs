//! An export of a graph with a Face Refinement node, a Film node and a little Anamorphic stays on the device when the
//! photo's own working set fits the memory budget (`docs/27-skin-retouch.md` S-13 (h), `docs/STATUS.md` 2026-12-12).
//!
//! **Why it falls to the CPU today.** A tile that meets a face region is widened to hold the region whole
//! (`FilmStack::widen`), and `fit_tile` plans the tile without that growth. The raw chain, the lens, the Film nodes and the
//! sampler then run over the whole widened window at once, about 300 bytes of the budget for every pixel of it. The same
//! photo without the face needs 565 MiB at its peak; with a face covering 0.5 x 0.8 of a 3000 x 2000 frame (a window of
//! 2605 x 2000 px) it needs 1576 MiB, and a pool with less than that refuses an allocation (`OutOfBudget`) and the whole
//! photo is made again on the CPU. On the 4 GiB budget of the owner's Mac the same happens at a window of about 13 million
//! pixels (a face of 1,100 to 2,000 px on a 24 to 61 MP photo, depending on the lens halo); the test scales the budget to the
//! small photo instead of using a large one, which a software device would take hours to render.
//!
//! The test is `#[ignore]`d until the widened window's working set is bounded: run it with
//! `cargo test -p ym-core --release --test export_face_film_budget -- --ignored --nocapture`. Skipped, loudly, when no
//! adapter opens, unless `YM_REQUIRE_GPU=1` turns that into a failure.
mod common;

use std::io::Write as _;
use std::sync::Arc;
use std::time::Duration;

use common::*;
use serde_json::{Value, json};
use ym_core::app::gpu::GpuStages;
use ym_core::export::{ExportContext, ExportControl, ExportParams, ExportPhoto, export_photo};
use ym_core::pipeline::{ComputeDevice, FaceModel, FakeFace, NeutralOnly, RenderOptions, Renderer};
use ym_core::settings::{DevelopSettings, LensKind, LensSettings};
use ym_export::{ExportOptions, FormatKind, IfExists};
use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
use ym_lens::LensLibrary;

const MODEL: &str = "ILCE-7RM4";

/// The settings: Main, a Face Refinement node, a Film node, in a line, and Vintage with Anamorphic 15.
fn settings() -> DevelopSettings {
    let link = |a: Value, b: Value| json!({ "from": { "node": a, "port": "picture" }, "to": { "node": b, "port": "picture" } });
    let mut s = serde_json::from_value::<DevelopSettings>(json!({ "nodes": {
        "items": [
            { "id": 1 },
            { "id": 2, "kind": "face_refinement", "pos": [1.0, 0.0] },
            { "id": 3, "kind": "film", "pos": [2.0, 0.0] }
        ],
        "links": [
            link(json!("input"), json!(1)), link(json!(1), json!(2)),
            link(json!(2), json!(3)), link(json!(3), json!("output"))
        ] } }))
    .expect("a document")
    .validated()
    .expect("a valid graph")
    .0;
    s.input_mut().lens = LensSettings {
        kind: LensKind::Vintage,
        flares: 0.0,
        edges: 0.0,
        anamorphic: 15.0,
    };
    s
}

#[test]
#[ignore = "fails until a face region's window is bounded (docs/STATUS.md, 2026-12-12)"]
fn a_face_a_film_and_a_little_anamorphic_export_on_the_device_within_a_budget_that_holds_the_photo()
{
    // 1.1 GiB: the photo without the face needs 565 MiB at its peak, a tile-sized working set is far below this, and the
    // widened window of the face needs 1576 MiB today.
    let budget = 1100u64 << 20;
    let gpu = match Gpu::start(GpuConfig {
        memory_budget_bytes: Some(budget),
        readback_timeout: Duration::from_secs(3000),
        ..GpuConfig::default()
    }) {
        Ok(g) => Arc::new(g),
        Err(e) => {
            assert!(
                !gpu_required_by_env(),
                "YM_REQUIRE_GPU is set but no adapter opened: {e}"
            );
            let _ = writeln!(
                std::io::stderr(),
                "\n* GPU TESTS SKIPPED in export_face_film_budget: {e}\n"
            );
            return;
        }
    };
    let faces = FaceModel::fake(
        "face-film-budget",
        24,
        Arc::new(|_, _, _| {
            vec![FakeFace {
                x: 0.25,
                y: 0.1,
                width: 0.5,
                height: 0.8,
                score: 0.9,
            }]
        }),
    );
    let renderer = Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            gpu: Some(Arc::clone(&gpu)),
            gpu_stages: GpuStages::USED_BY_EXPORTS.union(GpuStages::LENS),
            lens: Some(Arc::new(
                LensLibrary::load(&data_root()).expect("the shipped lens data"),
            )),
            data_root: Some(data_root()),
            face_model: Some(faces),
            ..RenderOptions::default()
        },
    )
    .expect("render thread");
    let scene = Scene::new(
        3000,
        2000,
        light("sony-ilce-7rm4", 4500.0),
        Layout::Patchwork,
        0.5,
    )
    .noise(2e-4, 2e-6);
    let d = Developed::new(&scene, MODEL);
    let mut photo = ExportPhoto::from_session(&d.session, d.id).expect("export photo");
    photo.source = photo.source.with_settings(settings());
    let out = tempfile::tempdir().expect("dir");
    let ctx = ExportContext::new(renderer).with_home(Some(out.path().to_path_buf()));
    let report = export_photo(
        &ctx,
        &photo,
        &ExportParams::new(ExportOptions {
            format: FormatKind::Jpeg,
            destination: Some(out.path().to_path_buf()),
            if_exists: IfExists::Replace,
            ..ExportOptions::default()
        }),
        &ExportControl::none(),
    )
    .expect("the export");
    assert_eq!(
        report.device,
        ComputeDevice::Gpu,
        "the export fell back to the CPU: {:?}",
        report.notes
    );
}
