//! The region pass of an export on the device (`docs/27-skin-retouch.md` S-13, `docs/01-architecture.md` *Regions*).
//!
//! A Face Refinement node makes its picture over **whole regions**. An export on the device makes each region whole *before*
//! the tiles that meet it, in bands cut like a tile, into one resident picture, and the tiles copy the node's picture from it:
//! no tile is widened to hold a region, so the working set of every device job is a tile's, not the region's. What is checked
//! here, on the device (Mesa lavapipe in CI; skipped, loudly, when no adapter opens, unless `YM_REQUIRE_GPU=1`):
//!
//! * **The bits are the widened tile's.** For every graph order that matters (Face before Film, Film before Face, Film, Face,
//!   Film, two Face nodes, and a painted protection stroke) a 16-bit PNG export with the region pass, at two tile sizes (so
//!   bands of a few rows to one band), is the same file, byte for byte, as the export made the way it was before the pass (each
//!   tile that meets a region widened to hold it, `RenderOptions::region_pass` off).
//! * **The same with the anamorphic lens acting.** A photo of defocused lights (the blur map the detector finds, so the bokeh
//!   reshaping reaches beyond the band) with Vintage and Anamorphic, a Face Refinement node and a Film node: the same bytes.
//! * **The working set is bounded.** Under a memory budget that the photo's tile-sized working set fits and a region-sized one
//!   does not, the export stays on the device with the pass and goes to the CPU without it.
mod common;

use std::io::Write as _;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use common::*;
use serde_json::{Value, json};
use ym_core::app::gpu::GpuStages;
use ym_core::export::{ExportContext, ExportControl, ExportParams, ExportPhoto, export_photo};
use ym_core::pipeline::{ComputeDevice, FaceModel, FakeFace, NeutralOnly, RenderOptions, Renderer};
use ym_core::settings::{DevelopSettings, LensKind, LensSettings};
use ym_export::{BitDepth, ColorSpace, ExportOptions, FormatKind, IfExists};
use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
use ym_gpu::queue::{JobSpec, Priority};
use ym_lens::LensLibrary;

const MODEL: &str = "ILCE-7RM4";
const PROFILE: &str = "sony-ilce-7rm4";
/// The fake finder's two faces, as shares of the picture.
const FACE_A: [f64; 4] = [0.12, 0.18, 0.26, 0.46];
const FACE_B: [f64; 4] = [0.60, 0.26, 0.20, 0.36];

fn gpu(budget: Option<u64>) -> Option<Arc<Gpu>> {
    match Gpu::start(GpuConfig {
        poison: true,
        memory_budget_bytes: budget,
        readback_timeout: Duration::from_secs(900),
        ..GpuConfig::default()
    }) {
        Ok(g) => Some(Arc::new(g)),
        Err(e) => {
            assert!(
                !gpu_required_by_env(),
                "YM_REQUIRE_GPU is set but no GPU adapter could be opened: {e}"
            );
            let _ = writeln!(
                std::io::stderr(),
                "\n* GPU TESTS SKIPPED in export_regions: {e}\n"
            );
            None
        }
    }
}

fn faces(list: Vec<[f64; 4]>) -> Arc<FaceModel> {
    let calls = Arc::new(AtomicUsize::new(0));
    FaceModel::fake(
        &format!("regions{list:?}"),
        24,
        Arc::new(move |_, _, _| {
            calls.fetch_add(1, Ordering::SeqCst);
            list.iter()
                .enumerate()
                .map(|(i, f)| FakeFace {
                    x: f[0],
                    y: f[1],
                    width: f[2],
                    height: f[3],
                    score: 0.9 - 0.1 * i as f32,
                })
                .collect()
        }),
    )
}

fn renderer(
    gpu: &Arc<Gpu>,
    list: Vec<[f64; 4]>,
    tile: usize,
    region_pass: bool,
    lens: bool,
) -> Renderer {
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            gpu: Some(Arc::clone(gpu)),
            gpu_stages: GpuStages::USED_BY_EXPORTS.union(GpuStages::LENS),
            lens: lens
                .then(|| Arc::new(LensLibrary::load(&data_root()).expect("the shipped lens data"))),
            data_root: Some(data_root()),
            face_model: Some(faces(list)),
            full_tile_px: tile,
            region_pass,
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

/// A ramp from dark to light with a darker patch in each face (the photo of `face_render.rs`).
fn photo(w: u32, h: u32) -> Developed {
    let scene = Scene::new(w, h, light(PROFILE, 5500.0), Layout::Ramp, 0.4).noise(0.0, 0.0);
    let mut mosaic = scene.mosaic();
    for (face, (px, py)) in [(FACE_A, (0.3, 0.5)), (FACE_B, (0.4, 0.5))] {
        let (cx, cy) = (
            (face[0] + px * face[2]) * f64::from(w),
            (face[1] + py * face[3]) * f64::from(h),
        );
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = (f64::from(x) - cx, f64::from(y) - cy);
                let d = (dx * dx + dy * dy).sqrt() / (0.06 * f64::from(w));
                if d < 2.0 {
                    let m = &mut mosaic[(y * w + x) as usize];
                    let v = f64::from(*m) - scene.black;
                    *m = (scene.black + v * (1.0 - 0.45 * (-d * d).exp())) as u16;
                }
            }
        }
    }
    let dir = tempfile::tempdir().expect("temp dir");
    scene
        .builder(MODEL)
        .write_to(&dir.path().join("DSC00001.ARW"), &mosaic)
        .expect("write the synthetic ARW");
    Developed::open(dir)
}

fn doc_of(nodes: Vec<Value>, ids: &[u32]) -> DevelopSettings {
    let link = |from: Value, to: Value| json!({ "from": { "node": from, "port": "picture" }, "to": { "node": to, "port": "picture" } });
    let mut items = vec![json!({ "id": 1 })];
    items.extend(nodes);
    let mut links = Vec::new();
    let mut from = json!("input");
    for id in ids {
        links.push(link(from, json!(id)));
        from = json!(id);
    }
    links.push(link(from, json!("output")));
    serde_json::from_value::<DevelopSettings>(
        json!({ "nodes": { "items": items, "links": links } }),
    )
    .expect("a document")
    .validated()
    .expect("a valid graph")
    .0
}

fn face_node(id: u32, body: Value) -> Value {
    let mut node = json!({ "id": id, "kind": "face_refinement", "pos": [f64::from(id), 0.0] });
    node.as_object_mut()
        .expect("an object")
        .extend(body.as_object().expect("an object").clone());
    node
}

fn film_node(id: u32) -> Value {
    json!({ "id": id, "kind": "film", "pos": [f64::from(id), 0.0],
            "film": { "exposure_ev": 0.3 }, "halation": { "amount": 200, "size": 200 }, "strength": 90 })
}

fn strong() -> Value {
    json!({ "all": { "blemish": 0, "dark_circles": 100, "even_skin": 100, "texture": 0,
                     "skin_contrast": 60, "shadow_desaturation": 0, "shine_removal": 0, "teeth_whitening": 0 } })
}

fn gentle() -> Value {
    json!({ "all": { "blemish": 0, "dark_circles": 60, "even_skin": 0, "texture": 0,
                     "skin_contrast": 0, "shadow_desaturation": 0, "shine_removal": 50, "teeth_whitening": 0 } })
}

/// Strong, with a painted protection over face A (the first one).
fn protected() -> Value {
    let (cx, cy) = (FACE_A[0] + FACE_A[2] / 2.0, FACE_A[1] + FACE_A[3] / 2.0);
    let mut body = strong();
    body["protect"] = json!({ "strokes": [
        { "size": 0.25, "hardness": 1.0, "erase": false, "points": [[cx - 0.05, cy - 0.25], [cx - 0.05, cy + 0.25]] },
    ] });
    body
}

fn orders() -> Vec<(&'static str, DevelopSettings)> {
    vec![
        (
            "Face then Film",
            doc_of(vec![face_node(2, strong()), film_node(3)], &[1, 2, 3]),
        ),
        (
            "Film then Face",
            doc_of(vec![film_node(2), face_node(3, strong())], &[1, 2, 3]),
        ),
        (
            "Film, Face, Film",
            doc_of(
                vec![film_node(2), face_node(3, strong()), film_node(4)],
                &[1, 2, 3, 4],
            ),
        ),
        (
            "two Face nodes with a Film between",
            doc_of(
                vec![face_node(2, strong()), film_node(3), face_node(4, gentle())],
                &[1, 2, 3, 4],
            ),
        ),
        (
            "Film then Face with painted protection",
            doc_of(vec![film_node(2), face_node(3, protected())], &[1, 2, 3]),
        ),
    ]
}

/// The bytes of a 16-bit sRGB PNG export of `photo` with `settings`, and what the report says.
fn export(
    d: &Developed,
    settings: &DevelopSettings,
    r: Renderer,
    out: &Path,
) -> (ComputeDevice, Vec<String>, Vec<u8>) {
    let ctx = ExportContext::new(r).with_home(Some(out.to_path_buf()));
    let mut photo = ExportPhoto::from_session(&d.session, d.id).expect("export photo");
    photo.source = photo.source.with_settings(settings.clone());
    let report = export_photo(
        &ctx,
        &photo,
        &ExportParams::new(ExportOptions {
            format: FormatKind::Png,
            bit_depth: BitDepth::Sixteen,
            color_space: ColorSpace::Srgb,
            destination: Some(out.to_path_buf()),
            if_exists: IfExists::Replace,
            ..ExportOptions::default()
        }),
        &ExportControl::none(),
    )
    .expect("export");
    let bytes = std::fs::read(&report.path).expect("read the export");
    (report.device, report.notes, bytes)
}

fn on_device(device: ComputeDevice, notes: &[String], what: &str) {
    assert_eq!(device, ComputeDevice::Gpu, "{what}: {notes:?}");
    assert!(
        !notes.iter().any(|n| n.contains("graphics card")),
        "{what}: {notes:?}"
    );
}

fn with_lens(s: &DevelopSettings, anamorphic: f64) -> DevelopSettings {
    let mut s = s.clone();
    s.input_mut().lens = LensSettings {
        kind: LensKind::Vintage,
        flares: 0.0,
        edges: 40.0,
        anamorphic,
    };
    s
}

#[test]
fn a_region_made_in_bands_gives_the_bits_of_the_widened_tile_in_every_graph_order() {
    let Some(gpu) = gpu(None) else { return };
    let d = photo(480, 320);
    let out = tempfile::tempdir().expect("out");
    for (name, graph) in orders() {
        let (device, notes, reference) = export(
            &d,
            &graph,
            renderer(&gpu, vec![FACE_A, FACE_B], 160, false, false),
            out.path(),
        );
        on_device(device, &notes, &format!("{name}, widened"));
        // The graph does something: the photo without the nodes is another picture.
        let (_, _, plain) = export(
            &d,
            &DevelopSettings::default(),
            renderer(&gpu, vec![FACE_A, FACE_B], 160, false, false),
            out.path(),
        );
        assert_ne!(reference, plain, "{name}: the graph does something");
        // 97 px: bands of 20 rows; 4096 px: the region in one band.
        for tile in [97usize, 4096] {
            let (device, notes, bytes) = export(
                &d,
                &graph,
                renderer(&gpu, vec![FACE_A, FACE_B], tile, true, false),
                out.path(),
            );
            on_device(device, &notes, &format!("{name}, tiles of {tile} px"));
            assert!(
                bytes == reference,
                "{name}: the export with the region pass at tiles of {tile} px is not the widened export"
            );
        }
    }
}

#[test]
fn a_region_made_in_bands_gives_the_widened_bits_with_the_anamorphic_lens_reshaping_the_bokeh() {
    let Some(gpu) = gpu(None) else { return };
    // A night scene of defocused lights: the detector finds the blur, so L1 reshapes beyond the band and L2 reads its halo.
    let d = common::bokeh_developed(640, 480, MODEL, PROFILE);
    let out = tempfile::tempdir().expect("out");
    let graph = with_lens(
        &doc_of(vec![film_node(2), face_node(3, strong())], &[1, 2, 3]),
        60.0,
    );
    let list = vec![[0.2, 0.15, 0.5, 0.7]];
    let (device, notes, reference) = export(
        &d,
        &graph,
        renderer(&gpu, list.clone(), 160, false, true),
        out.path(),
    );
    on_device(device, &notes, "bokeh, widened");
    // The lens does something: without it the export is another picture.
    let (_, _, without) = export(
        &d,
        &doc_of(vec![film_node(2), face_node(3, strong())], &[1, 2, 3]),
        renderer(&gpu, list.clone(), 160, false, true),
        out.path(),
    );
    assert_ne!(reference, without, "the lens does something");
    // 97 px: bands of 20 rows, so the lens halo reaches beyond a band.
    let tile = 97usize;
    let (device, notes, bytes) = export(
        &d,
        &graph,
        renderer(&gpu, list.clone(), tile, true, true),
        out.path(),
    );
    on_device(device, &notes, &format!("bokeh, tiles of {tile} px"));
    assert!(
        bytes == reference,
        "with the lens: the export with the region pass at tiles of {tile} px is not the widened export"
    );
    // And the picture it is made from has bokeh to reshape: the frame's lens report says so.
    let lensed = d.source().with_settings(graph);
    let frame = renderer(&gpu, list, 160, true, true)
        .viewport_frame(
            &lensed,
            &ym_core::pipeline::ViewportState::new(ym_core::pipeline::ViewportRect::cell(
                320.0, 240.0, 1.0,
            )),
            &ym_core::pipeline::FrameOptions::default(),
            &ym_gpu::queue::CancelToken::new(),
        )
        .expect("frame");
    assert!(
        frame.report.lens.is_some_and(|l| l.reshaped),
        "the scene must have bokeh for the detector: {:?}",
        frame.report.lens
    );
}

/// The photo's own working set is a tile's; a region-sized one is far above it. At a budget between the two the export stays on
/// the device with the region pass and goes to the CPU without it (the widened tile of a face needs more than the budget).
#[test]
fn a_face_a_film_and_a_little_anamorphic_export_on_the_device_within_a_budget_that_holds_a_tile() {
    let w = 1500u32;
    let h = 1000u32;
    let face = [0.25, 0.1, 0.5, 0.8];
    let scene = Scene::new(w, h, light(PROFILE, 4500.0), Layout::Patchwork, 0.5).noise(2e-4, 2e-6);
    let d = Developed::new(&scene, MODEL);
    let graph = with_lens(
        &doc_of(vec![face_node(2, strong()), film_node(3)], &[1, 2, 3]),
        15.0,
    );
    let out = tempfile::tempdir().expect("out");
    // 256 px tiles; the widened window of the face is 750 x 800 px grown by the Film node's halo.
    let budget = 240u64 << 20;
    let Some(gpu) = gpu(Some(budget)) else { return };
    let with_pass = renderer(&gpu, vec![face], 256, true, true);
    let (device, notes, _) = export(&d, &graph, with_pass, out.path());
    on_device(device, &notes, "the region pass");
    let peak = gpu
        .run(JobSpec::new(Priority::Viewport), |c, _| {
            Ok(c.pool().stats())
        })
        .expect("pool stats");
    assert!(
        peak.peak_in_use_bytes <= budget,
        "the peak is within the budget"
    );
    let _ = writeln!(
        std::io::stderr(),
        "[regions] budget {} MiB: with the region pass the peak in use is {} MiB",
        budget >> 20,
        peak.peak_in_use_bytes >> 20
    );
    // The same export without the pass does not fit the budget (the test would pass for any budget otherwise).
    let widened = renderer(&gpu, vec![face], 256, false, true);
    let (device, notes, _) = export(&d, &graph, widened, out.path());
    assert_eq!(device, ComputeDevice::Cpu, "{notes:?}");
    assert!(
        notes.iter().any(|n| n.contains("memory budget")),
        "the CPU took over for the budget: {notes:?}"
    );
}
