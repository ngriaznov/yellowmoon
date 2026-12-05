//! The pictures of the Reference Grade by a coding agent wait for the detector masks their rows need (`docs/35` decision 94, AG-14).
//!
//! A viewer never waits for Vision or SAM: the row selects nothing until the background worker has made the mask. A grade
//! picture that did the same would show the agent a black mask picture on the first round a row exists, and what the agent saw
//! would depend on timing. These tests play the Mac with a `FakeVision` provider, and SAM with the shipped weights when they
//! are there (`YM_REQUIRE_SAM2=1` makes their absence a failure).
mod common;

use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

use common::*;
use serde_json::{Value, json};
use ym_core::pipeline::{
    GRADE_PICTURE_PX, GradePicture, MASK_PICTURE_PX, NeutralOnly, NodePath, ObjectModel,
    PhotoSource, RenderError, RenderOptions, Renderer,
};
use ym_core::settings::DevelopSettings;
use ym_core::vision::{
    FakeAnswer, FakeVision, VisionError, VisionKind, VisionMask, VisionMasks, VisionPicture,
    VisionProvider, VisionSupport,
};
use ym_gpu::queue::CancelToken;

const MODEL: &str = "ILCE-7RM4";
const PROFILE: &str = "sony-ilce-7rm4";

/// A provider that counts what it was asked and can be held shut: a request blocks inside it until `open` is called.
#[derive(Debug)]
struct Gate {
    inner: FakeVision,
    open: Mutex<bool>,
    cv: Condvar,
    asked: Mutex<Vec<VisionKind>>,
}

impl Gate {
    fn new(inner: FakeVision) -> Arc<Self> {
        Arc::new(Self {
            inner,
            open: Mutex::new(true),
            cv: Condvar::new(),
            asked: Mutex::new(Vec::new()),
        })
    }

    fn shut(&self) {
        *self.open.lock().unwrap() = false;
    }

    fn open(&self) {
        *self.open.lock().unwrap() = true;
        self.cv.notify_all();
    }

    fn asked(&self) -> Vec<VisionKind> {
        self.asked.lock().unwrap().clone()
    }
}

impl VisionProvider for Gate {
    fn probe(&self) -> VisionSupport {
        self.inner.probe()
    }

    fn mask(&self, kind: VisionKind, picture: &VisionPicture) -> Result<VisionMask, VisionError> {
        self.asked.lock().unwrap().push(kind);
        let mut open = self.open.lock().unwrap();
        while !*open {
            open = self.cv.wait(open).unwrap();
        }
        drop(open);
        self.inner.mask(kind, picture)
    }
}

fn renderer(provider: Arc<dyn VisionProvider>) -> Renderer {
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            vision: Some(VisionMasks::new(provider)),
            data_root: Some(data_root()),
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

/// Input, Main, node 2 (an exposure trim of a stop behind these rows), Output.
fn graph(rows: Vec<Value>) -> DevelopSettings {
    let doc = json!({ "nodes": { "items": [
        { "id": 1 },
        { "id": 2, "kind": "corrector", "name": "People", "pos": [1.0, 0.0], "trim": { "exposure_ev": 1.0 },
          "masks": { "invert": false, "items": rows } },
    ], "links": [
        { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
        { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
        { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } },
    ] } });
    serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a valid graph")
        .0
}

fn row(kind: &str, extra: Value) -> Value {
    let mut row = json!({ "kind": kind, "mode": "add" });
    if let (Some(r), Some(e)) = (row.as_object_mut(), extra.as_object()) {
        r.extend(e.clone());
    }
    row
}

fn with_rows(src: &PhotoSource, rows: Vec<Value>) -> PhotoSource {
    src.with_settings(graph(rows))
}

/// A photo with a bright disc on a darker ground (the fake Subject is centred on it; so is a box around it).
fn disc_photo() -> Developed {
    let (w, h) = (1200u32, 800u32);
    let scene = Scene::new(w, h, light(PROFILE, 5500.0), Layout::Uniform, 0.08).noise(2e-4, 1e-6);
    let mut mosaic = scene.mosaic();
    let code = (scene.black + 0.6 * (scene.white_level - scene.black)) as u16;
    let (cx, cy, r) = (0.45 * f64::from(w), 0.5 * f64::from(h), 0.2 * f64::from(h));
    for y in 0..h {
        for x in 0..w {
            if (f64::from(x) + 0.5 - cx).hypot(f64::from(y) + 0.5 - cy) <= r {
                mosaic[(y * w + x) as usize] = code;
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

const NODE: NodePath = NodePath {
    node: 2,
    inner: None,
};

/// The mean of the mask half of a mask picture, 0 to 1.
fn mask_mean(r: &Renderer, src: &PhotoSource) -> (f64, GradePicture) {
    let m = r
        .mask_picture(src, NODE, &CancelToken::new())
        .expect("a mask picture")
        .expect("the node has a mask");
    let sum: u64 = m.mask.rgb.iter().map(|&b| u64::from(b)).sum();
    (sum as f64 / (255.0 * m.mask.rgb.len() as f64), m.mask)
}

fn picture(r: &Renderer, src: &PhotoSource) -> GradePicture {
    r.grade_picture(src, GRADE_PICTURE_PX, &CancelToken::new())
        .expect("a picture")
}

#[test]
fn the_first_people_picture_shows_the_mask_and_is_the_same_as_with_a_warm_cache() {
    let provider = Gate::new(FakeVision::new());
    let r = renderer(provider.clone());
    let d = disc_photo();
    let none = with_rows(&d.source(), vec![]);
    let src = with_rows(&d.source(), vec![row("people", json!({}))]);

    // The very first call, on a photo whose mask was never prepared: the row acts and the mask picture is not black.
    let plain = picture(&r, &none);
    let (first_mean, first_mask) = mask_mean(&r, &src);
    assert!(
        first_mean > 0.01 && first_mean < 0.7,
        "the mask covers {first_mean}"
    );
    assert_eq!(
        provider.asked(),
        [VisionKind::People],
        "one People request, made by the picture"
    );
    assert_eq!(
        r.vision_workers(src.id),
        0,
        "no background worker was needed"
    );
    let first = picture(&r, &src);
    assert_ne!(first.rgb, plain.rgb, "the row acts on the render");
    assert_eq!(provider.asked().len(), 1, "the picture used the made mask");

    // The same bytes again, and the same as on a renderer whose cache was warmed by the viewer's worker.
    assert_eq!(picture(&r, &src), first);
    assert_eq!(mask_mean(&r, &src).1, first_mask);
    let warm = renderer(Gate::new(FakeVision::new()));
    warm.vision_prepare(&src);
    while warm.vision_worker_alive(src.id) {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(warm.vision_makes(src.id), 1);
    assert_eq!(picture(&warm, &src), first);
    assert_eq!(mask_mean(&warm, &src).1, first_mask);
    assert_eq!(warm.vision_makes(src.id), 1, "the warm cache was used");
    let size = MASK_PICTURE_PX;
    assert!(first_mask.width.max(first_mask.height) <= size);
}

#[test]
fn a_picture_leaves_its_masks_in_the_photos_graph_for_the_next_one() {
    let provider = Gate::new(FakeVision::new());
    let r = renderer(provider.clone());
    let d = disc_photo();
    let src = with_rows(
        &d.source(),
        vec![row("people", json!({})), row("subject", json!({}))],
    );
    picture(&r, &src);
    assert_eq!(r.vision_makes(src.id), 2);
    // A later picture (another grade of node 2) and a frame of the viewer ask for nothing more.
    let other = src.with_settings(graph(vec![
        row("people", json!({ "feather": 0.02 })),
        row("subject", json!({})),
    ]));
    picture(&r, &other);
    picture(&r, &src);
    assert_eq!(r.vision_makes(src.id), 2);
    assert_eq!(provider.asked().len(), 2);
}

#[test]
fn a_cancelled_token_stops_the_wait() {
    let provider = Gate::new(FakeVision::new());
    let r = renderer(provider.clone());
    let d = disc_photo();
    let src = with_rows(
        &d.source(),
        vec![row("people", json!({})), row("subject", json!({}))],
    );
    // Cancelled before it starts: nothing reaches Vision.
    let token = CancelToken::new();
    token.cancel();
    assert!(matches!(
        r.grade_picture(&src, GRADE_PICTURE_PX, &token),
        Err(RenderError::Cancelled)
    ));
    assert!(provider.asked().is_empty());

    // Cancelled while Vision is busy with the first request: the second is never asked for.
    provider.shut();
    let token = CancelToken::new();
    let (r2, src2, t2) = (r.clone(), src.clone(), token.clone());
    let worker = std::thread::spawn(move || r2.grade_picture(&src2, GRADE_PICTURE_PX, &t2));
    while provider.asked().is_empty() {
        std::thread::sleep(Duration::from_millis(10));
    }
    token.cancel();
    provider.open();
    let result = worker.join().expect("the thread");
    assert!(matches!(result, Err(RenderError::Cancelled)), "{result:?}");
    assert_eq!(provider.asked().len(), 1, "the second request was not made");
}

#[test]
fn the_viewer_still_never_waits_for_a_mask() {
    let provider = Gate::new(FakeVision::new());
    let r = renderer(provider.clone());
    provider.shut();
    let d = disc_photo();
    let src = with_rows(&d.source(), vec![row("people", json!({}))]);
    let _ = r.vision_support();
    // A frame of the viewer comes back at once with the row selecting nothing; the worker is the one asking.
    let frame = r
        .viewport_frame(
            &src,
            &ym_core::pipeline::ViewportState::new(ym_core::pipeline::ViewportRect::cell(
                300.0, 200.0, 1.0,
            )),
            &ym_core::pipeline::FrameOptions::default(),
            &CancelToken::new(),
        )
        .expect("a frame");
    assert!(!frame.rgba.is_empty());
    assert!(r.vision_workers(src.id) >= 1, "the worker was asked");
    provider.open();
}

#[test]
fn a_detector_that_found_nothing_or_failed_is_a_finding_and_not_an_error() {
    let d = disc_photo();
    let src = with_rows(
        &d.source(),
        vec![row("people", json!({})), row("subject", json!({}))],
    );
    // People finds no one; Subject fails.
    let fake = FakeVision::new()
        .answering(VisionKind::People, FakeAnswer::NothingFound)
        .answering(VisionKind::Subject, FakeAnswer::Fail);
    let r = renderer(Arc::new(fake));
    assert!(r.mask_findings(&src, &[NODE]).is_empty());
    let pic = picture(&r, &src);
    assert_eq!(
        pic.rgb.len(),
        pic.width * pic.height * 3,
        "the picture was made"
    );
    let found = r.mask_findings(&src, &[NODE]);
    let sentences: Vec<String> = found.iter().map(|f| f.sentence()).collect();
    assert_eq!(
        sentences,
        [
            "Node 2 'People', row 1 (People): Vision found no person in this photo.",
            "Node 2 'People', row 2 (Subject): the Subject request failed on this computer, so the row selects nothing.",
        ]
    );
}

fn sam() -> Option<Arc<ObjectModel>> {
    static CELL: OnceLock<Option<Arc<ObjectModel>>> = OnceLock::new();
    let found = CELL
        .get_or_init(|| ObjectModel::probe(&data_root()))
        .clone();
    if found.is_none() {
        assert!(
            std::env::var_os("YM_REQUIRE_SAM2").is_none(),
            "YM_REQUIRE_SAM2 is set and data/models/sam2 is missing"
        );
        eprintln!("[grade_waits] data/models/sam2 is absent: skipped");
    }
    found
}

#[test]
fn the_first_object_picture_shows_the_mask_too() {
    let Some(model) = sam() else { return };
    let r = Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            object_model: Some(model),
            data_root: Some(data_root()),
            ..RenderOptions::default()
        },
    )
    .expect("render thread");
    let d = disc_photo();
    // One row with the box and its points together.
    let src = with_rows(
        &d.source(),
        vec![row(
            "object",
            json!({ "points": [[0.45, 0.5, true]], "box": [0.27, 0.28, 0.63, 0.72] }),
        )],
    );
    let (mean, mask) = mask_mean(&r, &src);
    assert!(mean > 0.01 && mean < 0.7, "the mask covers {mean}");
    assert_eq!(mask_mean(&r, &src).1, mask, "the same bytes again");
    assert!(
        r.mask_findings(&src, &[NODE]).is_empty(),
        "the row selected something"
    );
}
