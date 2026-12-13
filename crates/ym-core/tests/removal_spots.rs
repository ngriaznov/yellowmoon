//! Show spots of an Object Removal node (`docs/37-object-removal.md` section 2.6, task OR-18): the node's output as a high-pass grey, so that a speck stands out
//! and is gone once it is removed; a view and nothing else (never in the Before view, the pixel readout, an export or a thumbnail); the same bytes on any thread
//! count; and the device draws it as the CPU does.
//!
//! Every picture is made here: a raw from the test-only ARW writer (`Scene`) with a speck painted into its mosaic.
mod common;

use std::io::Write as _;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use serde_json::{Value, json};
use ym_color::display::OutputTarget;
use ym_core::app::gpu::GpuStages;
use ym_core::pipeline::{
    ComputeDevice, FrameOptions, FullRequest, FullTarget, MaskStyle, MaskView, NeutralOnly,
    PhotoSource, RenderOptions, RenderedFrame, Renderer, ViewportMode, ViewportRect, ViewportState,
};
use ym_core::settings::DevelopSettings;
use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
use ym_gpu::queue::CancelToken;

const MODEL: &str = "ILCE-7RM4";
const W: u32 = 800;
const H: u32 = 540;
const PAPER: [u8; 3] = [40, 60, 90];

fn photo_with(paint: impl Fn(&mut [u16])) -> Developed {
    let scene = Scene::new(W, H, light("sony-ilce-7rm4", 4800.0), Layout::Uniform, 0.08)
        .noise(2e-4, 2e-6)
        .seed(5);
    let mut mosaic = scene.mosaic();
    paint(&mut mosaic);
    let dir = tempfile::tempdir().expect("temp dir");
    scene
        .builder(MODEL)
        .write_to(&dir.path().join("DSC00001.ARW"), &mosaic)
        .expect("write the raw");
    Developed::open(dir)
}

fn paint_square(m: &mut [u16], cx: u32, cy: u32, half: u32, value: u16) {
    for y in cy - half..=cy + half {
        for x in cx - half..=cx + half {
            m[(y * W + x) as usize] = value;
        }
    }
}

/// The photo with a bright speck at (400, 270).
fn speck_photo() -> Developed {
    photo_with(|m| paint_square(m, 400, 270, 1, 16000))
}

fn options(gpu: Option<&Arc<Gpu>>, threads: usize) -> RenderOptions {
    RenderOptions {
        data_root: Some(data_root()),
        gpu: gpu.cloned(),
        gpu_stages: if gpu.is_some() {
            GpuStages::ALL
        } else {
            GpuStages::NONE
        },
        background: PAPER,
        threads,
        ..RenderOptions::default()
    }
}

fn renderer(gpu: Option<&Arc<Gpu>>, threads: usize) -> Renderer {
    Renderer::new(Arc::new(NeutralOnly), options(gpu, threads)).expect("render thread")
}

fn gpu() -> Option<Arc<Gpu>> {
    match Gpu::start(GpuConfig {
        poison: true,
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
                "\n* GPU TESTS SKIPPED in removal_spots: {e}\n"
            );
            None
        }
    }
}

fn picture(from: Value, to: Value) -> Value {
    json!({ "from": { "node": from, "port": "picture" }, "to": { "node": to, "port": "picture" } })
}

fn graph(nodes: Vec<Value>, links: Vec<Value>) -> DevelopSettings {
    let mut items = vec![json!({ "id": 1 })];
    items.extend(nodes);
    let doc = json!({ "nodes": { "items": items, "links": links } });
    serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a valid graph")
        .0
}

/// A Spot removal on raw pixel `(x, y)`; `enabled` is the row's eye.
fn spot_at(id: u32, x: u32, y: u32, enabled: bool) -> Value {
    json!({
        "id": id,
        "select": { "kind": "spot", "center": [(f64::from(x) + 0.5) / f64::from(W), (f64::from(y) + 0.5) / f64::from(H)], "radius": 0.004 },
        "enabled": enabled,
    })
}

/// The photo with one Removal node (2) after Main.
fn with_removals(src: &PhotoSource, removals: Vec<Value>) -> PhotoSource {
    let node = json!({ "id": 2, "kind": "removal", "pos": [2, 0.0], "removals": removals });
    src.with_settings(graph(
        vec![node],
        vec![
            picture(json!("input"), json!(1)),
            picture(json!(1), json!(2)),
            picture(json!(2), json!("output")),
        ],
    ))
}

fn wait_until(what: &str, secs: u64, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(secs);
    while !done() {
        assert!(Instant::now() < end, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn settle(r: &Renderer, src: &PhotoSource) {
    let _ = r.removals_viewer(src).expect("views");
    wait_until("the removal worker", 120, || {
        !r.removal_worker_alive(src.id)
    });
}

fn spots(threshold: Option<u8>) -> ViewportState {
    let mut st = ViewportState::new(ViewportRect::cell(f64::from(W), f64::from(H), 1.0));
    st.mode = ViewportMode::Percent { value: 100.0 };
    st.mask_view = Some(MaskView {
        inner: None,
        node: 2,
        style: MaskStyle::Spots,
        row: None,
        depth: false,
        face: None,
        spots: threshold,
    });
    st
}

fn plain() -> ViewportState {
    let mut st = spots(None);
    st.mask_view = None;
    st
}

fn frame(r: &Renderer, src: &PhotoSource, st: &ViewportState) -> RenderedFrame {
    r.viewport_frame(
        src,
        st,
        &FrameOptions {
            no_cache: true,
            ..FrameOptions::default()
        },
        &CancelToken::new(),
    )
    .expect("frame")
}

fn grey(f: &RenderedFrame, x: u32, y: u32) -> u8 {
    f.rgba[((y as usize * f.width) + x as usize) * 4 + 1]
}

fn differ(a: &RenderedFrame, b: &RenderedFrame) -> (u8, f64, f64) {
    assert_eq!(a.rgba.len(), b.rgba.len());
    let (mut worst, mut sum, mut over) = (0u8, 0u64, 0u64);
    for (x, y) in a.rgba.iter().zip(&b.rgba) {
        let d = x.abs_diff(*y);
        worst = worst.max(d);
        sum += u64::from(d);
        over += u64::from(d > 2);
    }
    let n = a.rgba.len() as f64;
    (worst, sum as f64 / n, over as f64 / n)
}

/// A speck stands out in Show spots, is gone once the removal has healed it, and a removal whose eye is off counts as absent.
#[test]
fn a_speck_stands_out_and_is_gone_once_it_is_removed() {
    let d = speck_photo();
    let r = renderer(None, 2);
    r.navigate(d.id);
    let removed = with_removals(&d.source(), vec![spot_at(1, 400, 270, true)]);
    let eye_off = with_removals(&d.source(), vec![spot_at(1, 400, 270, false)]);
    let empty = with_removals(&d.source(), vec![]);
    settle(&r, &removed);

    let before = frame(&r, &eye_off, &spots(None));
    let after = frame(&r, &removed, &spots(None));
    // The speck is a bright spot on a flat field: far above the mid grey, and the same view of a node with no removal at all.
    assert!(
        grey(&before, 400, 270) > 200,
        "the speck stands out: {}",
        grey(&before, 400, 270)
    );
    assert_eq!(before.rgba, frame(&r, &empty, &spots(None)).rgba);
    // Healed: the field's own noise, near the mid grey.
    let g = grey(&after, 400, 270);
    assert!(g.abs_diff(128) < 40, "the speck is gone: {g}");
    // A flat field is the mid grey, 127 or 128, away from the speck and its reach.
    for (x, y) in [(60, 60), (700, 100), (150, 450)] {
        assert!(
            grey(&after, x, y).abs_diff(128) <= 20,
            "({x}, {y}): {}",
            grey(&after, x, y)
        );
    }
    // The frame is grey: three equal channels.
    for px in after.rgba.chunks(4).step_by(997) {
        assert!(px[0] == px[1] && px[1] == px[2] && px[3] == 255);
    }
    assert_ne!(before.rgba, after.rgba);
    // The Threshold runs the way the slider reads: T = 0.0065 * 2^((50 - slider) / 25) codes, so 100 shows the field's own texture four times as strong as 50 does and 0 a quarter.
    let strong = frame(&r, &eye_off, &spots(Some(100)));
    let weak = frame(&r, &eye_off, &spots(Some(0)));
    assert_eq!(
        frame(&r, &eye_off, &spots(Some(50))).rgba,
        before.rgba,
        "None is 50"
    );
    let near = |f: &RenderedFrame| {
        (0..W)
            .step_by(7)
            .map(|x| f64::from(grey(f, x, 100)) - 128.0)
            .map(f64::abs)
            .sum::<f64>()
    };
    assert!(
        near(&strong) > near(&weak),
        "Threshold 100 shows more than 0: {} against {}",
        near(&strong),
        near(&weak)
    );
}

/// The view is the same bytes on 1 and on 4 threads.
#[test]
fn show_spots_is_the_same_on_any_thread_count() {
    let d = speck_photo();
    let src = with_removals(&d.source(), vec![spot_at(1, 400, 270, true)]);
    let frames: Vec<Vec<u8>> = [1usize, 4]
        .into_iter()
        .map(|threads| {
            let r = renderer(None, threads);
            r.navigate(d.id);
            settle(&r, &src);
            frame(&r, &src, &spots(None)).rgba
        })
        .collect();
    assert_eq!(frames[0], frames[1], "Show spots on 1 and on 4 threads");
}

/// A view and nothing else: never in the Before view, the pixel readout, an export or a thumbnail.
#[test]
fn show_spots_is_never_in_the_before_view_the_readout_an_export_or_a_thumbnail() {
    let d = speck_photo();
    let src = with_removals(&d.source(), vec![spot_at(1, 400, 270, true)]);
    let r = renderer(None, 2);
    r.navigate(d.id);
    settle(&r, &src);
    let mut with_view = spots(None);
    with_view.before = true;
    let mut without = plain();
    without.before = true;
    assert_eq!(
        frame(&r, &src, &with_view).rgba,
        frame(&r, &src, &without).rgba,
        "the Before view"
    );
    for css in [(400.0, 270.0), (60.0, 80.0)] {
        let a = r
            .sample_pixel(&src, &spots(None), css, &CancelToken::new())
            .expect("a reading");
        let b = r
            .sample_pixel(&src, &plain(), css, &CancelToken::new())
            .expect("a reading");
        assert_eq!(a, b, "the readout at {css:?}");
    }
    let export = |r: &Renderer| {
        r.render_full(
            &src,
            &FullRequest {
                target: FullTarget::DisplayLinear(OutputTarget::Srgb),
            },
            &CancelToken::new(),
        )
        .expect("render")
        .rgb
    };
    let exported = export(&r);
    let spotted = frame(&r, &src, &spots(None));
    assert_eq!(export(&r), exported, "the export is unchanged");
    let thumb = r
        .thumbnail_png(&src, &CancelToken::new())
        .expect("thumbnail");
    let _ = frame(&r, &src, &spots(None));
    assert_eq!(
        r.thumbnail_png(&src, &CancelToken::new())
            .expect("thumbnail"),
        thumb,
        "the thumbnail is unchanged"
    );
    // And the view is a different picture from the photo's own frame.
    assert_ne!(spotted.rgba, frame(&r, &src, &plain()).rgba);
}

/// Show spots of a node that is not a Removal node is Show mask's Mask only (the view has nothing to show there).
#[test]
fn show_spots_of_another_node_is_mask_only() {
    let d = speck_photo();
    let src = d.source();
    let r = renderer(None, 2);
    r.navigate(d.id);
    let mut st = spots(None);
    if let Some(v) = st.mask_view.as_mut() {
        v.node = 1;
    }
    let mut mask = st.clone();
    if let Some(v) = mask.mask_view.as_mut() {
        v.style = MaskStyle::MaskOnly;
        v.spots = None;
    }
    assert_eq!(frame(&r, &src, &st).rgba, frame(&r, &src, &mask).rgba);
}

/// The device draws Show spots as the CPU does, on a graph where the device route is taken (a Removal node with nothing live in it), and a live removal, which OR-13 made on the device too.
#[test]
fn the_device_draws_show_spots_as_the_cpu_does() {
    let Some(gpu) = gpu() else { return };
    let d = speck_photo();
    let cpu = renderer(None, 2);
    let dev = renderer(Some(&gpu), 2);
    cpu.navigate(d.id);
    dev.navigate(d.id);

    // Nothing live: the device takes the route.
    let idle = with_removals(&d.source(), vec![spot_at(1, 400, 270, false)]);
    for threshold in [None, Some(20), Some(80)] {
        let a = frame(&cpu, &idle, &spots(threshold));
        let b = frame(&dev, &idle, &spots(threshold));
        assert_eq!(
            b.report.device,
            ComputeDevice::Gpu,
            "the view is made on the device"
        );
        let (worst, mean, over) = differ(&a, &b);
        // The plain photo's own distance (the device's raw group is not the CPU's to the bit, `docs/17`) is amplified by the high-pass: 1 / (2 T) is 77 codes of grey for one code of LogC4.
        let (pw, pm, _) = differ(&frame(&cpu, &idle, &plain()), &frame(&dev, &idle, &plain()));
        eprintln!(
            "Show spots {threshold:?}, device against CPU: largest {worst} codes, mean {mean:.4}, share over 2 codes {over:.5} (the photo alone: largest {pw}, mean {pm:.4})"
        );
        assert!(
            mean < 1.0 && over < 0.05,
            "mean {mean}, share over 2 codes {over}"
        );
        assert!(
            grey(&b, 400, 270) > 200,
            "the speck stands out on the device"
        );
        assert!(grey(&a, 400, 270).abs_diff(grey(&b, 400, 270)) <= 6);
    }

    // A live removal (OR-13 put the node on the device): the removal is made on the device too, the speck is gone and the view is the CPU's within the same bound.
    let live = with_removals(&d.source(), vec![spot_at(1, 400, 270, true)]);
    settle(&cpu, &live);
    settle(&dev, &live);
    let a = frame(&cpu, &live, &spots(None));
    let b = frame(&dev, &live, &spots(None));
    assert_eq!(
        b.report.device,
        ComputeDevice::Gpu,
        "a live removal is made on the device: {:?}",
        b.report.notes
    );
    let (worst, mean, over) = differ(&a, &b);
    eprintln!(
        "Show spots of a live removal, device against CPU: largest {worst} codes, mean {mean:.4}, share over 2 codes {over:.5}"
    );
    assert!(
        grey(&b, 400, 270).abs_diff(128) < 40,
        "the speck is gone on the device"
    );
    assert!(
        mean < 1.0 && over < 0.05,
        "mean {mean}, share over 2 codes {over}"
    );
}
