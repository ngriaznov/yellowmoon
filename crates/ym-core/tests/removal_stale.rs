//! What the viewer draws for the removals is never older than what the worker has made (`docs/37` section 15, "Stale pictures"), and
//! one analysis that panics ends neither the photo's removals nor its "Finding" state.
mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use common::*;
use serde_json::{Value, json};
use ym_core::pipeline::RemovalAnalyser;
use ym_core::pipeline::{
    FrameOptions, NeutralOnly, PhotoSource, RenderOptions, Renderer, ViewportMode, ViewportRect,
    ViewportState,
};
use ym_core::settings::DevelopSettings;
use ym_gpu::queue::CancelToken;
use ym_removal::analysis::{FieldError, FieldSource, PieceField, PieceRequest, TestField};
use ym_removal::holes::Resolved;

/// A field source that answers like `TestField::constant` once its gate is open: the analysis is "Running" until then, so a test
/// decides what the viewer draws meanwhile.
struct Gated {
    inner: TestField,
    open: Arc<AtomicBool>,
}

impl FieldSource for Gated {
    fn id(&self) -> String {
        format!("gated:{}", self.inner.id())
    }
    fn builds(&self, resolved: Resolved) -> bool {
        self.inner.builds(resolved)
    }
    fn make(&self, req: &PieceRequest<'_>) -> Result<PieceField, FieldError> {
        while !self.open.load(Ordering::SeqCst) {
            if (req.cancelled)() {
                return Err(FieldError::Cancelled);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        self.inner.make(req)
    }
}

fn gated() -> (Arc<RemovalAnalyser>, Arc<AtomicBool>) {
    let open = Arc::new(AtomicBool::new(false));
    let source = Gated {
        inner: TestField::constant([60, 0]),
        open: Arc::clone(&open),
    };
    (RemovalAnalyser::fake(Arc::new(source)), open)
}

const MODEL: &str = "ILCE-7RM4";
const W: u32 = 800;
const H: u32 = 540;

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

fn renderer(analyser: Arc<RemovalAnalyser>) -> Renderer {
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            data_root: Some(data_root()),
            removal_analyser: Some(analyser),
            gpu: None,
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

fn picture(from: Value, to: Value) -> Value {
    json!({ "from": { "node": from, "port": "picture" }, "to": { "node": to, "port": "picture" } })
}

fn with_spot(src: &PhotoSource, x: u32, y: u32) -> PhotoSource {
    let (fx, fy) = (
        (f64::from(x) + 0.5) / f64::from(W),
        (f64::from(y) + 0.5) / f64::from(H),
    );
    let doc = json!({ "nodes": { "items": [ { "id": 1 },
        { "id": 2, "kind": "removal", "pos": [2.0, 0.0], "removals": [
            { "id": 1, "select": { "kind": "spot", "center": [fx, fy], "radius": 0.004 } } ] } ],
        "links": [ picture(json!("input"), json!(1)), picture(json!(1), json!(2)), picture(json!(2), json!("output")) ] } });
    src.with_settings(
        serde_json::from_value::<DevelopSettings>(doc)
            .expect("a document")
            .validated()
            .expect("a valid graph")
            .0,
    )
}

fn wait_until(what: &str, secs: u64, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(secs);
    while !done() {
        assert!(Instant::now() < end, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The green code of the frame at `(x, y)`.
fn green(rgba: &[u8], w: usize, x: usize, y: usize) -> u8 {
    rgba[(y * w + x) * 4 + 1]
}

fn state() -> ViewportState {
    let mut st = ViewportState::new(ViewportRect::cell(f64::from(W), f64::from(H), 1.0));
    st.mode = ViewportMode::Fit;
    st
}

/// The viewer draws a frame while the removal is Waiting (the identity) and the frame cache keeps it under a key that does not
/// know the analysis. When the worker ends and the viewport asks for a frame again (`estimates_changed`), the same key is a hit and the
/// picture is the original again.
#[test]
fn the_frame_drawn_while_the_removal_waits_is_not_served_once_it_is_ready() {
    let d = photo_with(|m| paint_square(m, 400, 270, 1, 16000));
    let plain = d.source();
    let (analyser, gate) = gated();
    let r = renderer(analyser);
    r.navigate(d.id);
    let src = with_spot(&plain, 400, 270);
    let cache = FrameOptions::default();
    let nocache = FrameOptions {
        no_cache: true,
        ..FrameOptions::default()
    };
    // The viewer's first frame after the settings changed: no analysis yet, the removal is the identity.
    let first = r
        .viewport_frame(&src, &state(), &cache, &CancelToken::new())
        .expect("first frame");
    let speck_first = green(&first.rgba, W as usize, 400, 270);
    // The worker runs after its 150 ms and ends once the gate is open.
    wait_until("the worker to start", 5, || r.removal_worker_alive(src.id));
    gate.store(true, Ordering::SeqCst);
    wait_until("the worker to end", 60, || !r.removal_worker_alive(src.id));
    // The viewport's next round, as `estimates_changed` asks for it: the same state, the cache on.
    let after = r
        .viewport_frame(&src, &state(), &cache, &CancelToken::new())
        .expect("frame after");
    let truth = r
        .viewport_frame(&src, &state(), &nocache, &CancelToken::new())
        .expect("frame without the cache");
    let (a, t) = (
        green(&after.rgba, W as usize, 400, 270),
        green(&truth.rgba, W as usize, 400, 270),
    );
    assert!(
        speck_first > t + 20,
        "the first frame must show the speck ({speck_first}) and the fix not ({t})"
    );
    assert_eq!(
        a, t,
        "the frame after the analysis is the stale one from the cache ({a}), not the fixed one ({t})"
    );
}

// ---- the native viewport: whole-image levels -------------------------------------------------------------------------------------

use ym_core::app::gpu::GpuStages;
use ym_core::pipeline::{FrameOutput, LevelStatus, ViewportInput};
use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};

fn device_renderer(gpu: &Arc<Gpu>, levels: bool, analyser: Arc<RemovalAnalyser>) -> Renderer {
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            gpu: Some(Arc::clone(gpu)),
            gpu_stages: GpuStages::ALL,
            data_root: Some(data_root()),
            removal_analyser: Some(analyser),
            levels,
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

fn device_frame(
    r: &Renderer,
    src: &PhotoSource,
    st: &ViewportState,
    no_cache: bool,
) -> ym_core::pipeline::RenderedFrame {
    r.viewport_frame_to(
        src,
        st,
        &FrameOptions {
            no_cache,
            ..FrameOptions::default()
        },
        FrameOutput::Device,
        &CancelToken::new(),
    )
    .expect("frame")
}

/// On the native viewport (a Mac): a whole-image level filled while the removal waits is the pan's picture after the
/// analysis is ready too: "when I pan the picture I see what was there before the heal".
#[test]
fn a_pan_shows_the_heal_not_the_level_made_before_it_was_ready() {
    let gpu = match Gpu::start(GpuConfig::default()) {
        Ok(g) => Arc::new(g),
        Err(e) => {
            assert!(
                !gpu_required_by_env(),
                "YM_REQUIRE_GPU is set but no GPU adapter could be opened: {e}"
            );
            eprintln!("\n* GPU TEST SKIPPED in removal_stale: {e}\n");
            return;
        }
    };
    let d = photo_with(|m| paint_square(m, 400, 270, 1, 16000));
    let plain = d.source();
    let (analyser, gate) = gated();
    let r = device_renderer(&gpu, true, analyser);
    r.navigate(d.id);
    let src = with_spot(&plain, 400, 270);
    let image = r.final_size(&src, &CancelToken::new()).expect("size");
    let mut st = ViewportState::new(ViewportRect::cell(500.0, 400.0, 1.0));
    st.set_mode(ViewportMode::Percent { value: 100.0 }, image);
    // The level the viewer fills after 300 ms of the same settings: the analysis is not in yet (it needs the worker's 150 ms and the search).
    let status = r
        .fill_level(&src, &st, &CancelToken::new())
        .expect("the fill");
    assert_eq!(status, LevelStatus::Ready);
    wait_until("the worker to start", 5, || r.removal_worker_alive(src.id));
    gate.store(true, Ordering::SeqCst);
    wait_until("the worker to end", 60, || !r.removal_worker_alive(src.id));
    // A pan that keeps the speck (400, 270) in the cell.
    st.input(
        &ViewportInput::Pan {
            dx: -20.0,
            dy: -10.0,
        },
        image,
    );
    let served = device_frame(&r, &src, &st, false);
    let truth = device_frame(&r, &src, &st, true);
    let (a, b) = (
        served.host_rgba().expect("read").into_owned(),
        truth.host_rgba().expect("read").into_owned(),
    );
    let differing = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    assert_eq!(
        differing, 0,
        "the level kept the picture from before the heal"
    );
}
/// An analysis that panics once (a bug in any model or kernel the analysis calls) and answers after.
struct PanicsOnce {
    inner: TestField,
    armed: AtomicBool,
}

impl FieldSource for PanicsOnce {
    fn id(&self) -> String {
        format!("panics:{}", self.inner.id())
    }
    fn builds(&self, resolved: Resolved) -> bool {
        self.inner.builds(resolved)
    }
    fn make(&self, req: &PieceRequest<'_>) -> Result<PieceField, FieldError> {
        if self.armed.swap(false, Ordering::SeqCst) {
            panic!("a bug in an analysis");
        }
        self.inner.make(req)
    }
}

/// A panic in one pass: the worker ends, the listener hears the end (the viewport stops being "finding"), the removal says it failed, and
/// the next edit starts a new worker that makes its analysis.
#[test]
fn a_panic_in_one_analysis_does_not_end_the_removals_of_the_photo() {
    let d = photo_with(|m| paint_square(m, 400, 270, 1, 16000));
    let plain = d.source();
    let source = PanicsOnce {
        inner: TestField::constant([60, 0]),
        armed: AtomicBool::new(true),
    };
    let r = renderer(RemovalAnalyser::fake(Arc::new(source)));
    r.navigate(d.id);
    let heard = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    {
        let heard = Arc::clone(&heard);
        r.set_removal_listener(Arc::new(move |_, phase| {
            heard.lock().expect("lock").push(format!("{phase:?}"));
        }));
    }
    let nocache = FrameOptions {
        no_cache: true,
        ..FrameOptions::default()
    };
    let src = with_spot(&plain, 400, 270);
    r.viewport_frame(&src, &state(), &nocache, &CancelToken::new())
        .expect("frame");
    // The first good pass makes the photo's noise table besides the analysis: in a debug build on a loaded machine that takes
    // seconds, so the test waits for what happens and not for a time.
    let finished = || {
        let heard = heard.lock().expect("lock");
        heard.iter().filter(|p| p.starts_with("Finished")).count()
    };
    wait_until("the end of the failed pass", 120, || {
        finished() == 1 && !r.removal_worker_alive(src.id)
    });
    assert_eq!(
        heard.lock().expect("lock").len(),
        2,
        "the listener hears the start and the end of the failed pass"
    );
    // The person edits the spot: a new wish, and the analysis would answer now.
    let src2 = with_spot(&plain, 401, 270);
    let speck = || {
        green(
            &r.viewport_frame(&src2, &state(), &nocache, &CancelToken::new())
                .expect("frame")
                .rgba,
            W as usize,
            401,
            270,
        )
    };
    speck();
    wait_until("a new worker to end its pass", 120, || finished() == 2);
    let last = heard.lock().expect("lock").last().cloned();
    assert_eq!(last.as_deref(), Some("Finished { failed: None }"));
    assert!(speck() < 200, "the spot is still not healed after an edit");
}
