//! The pictures and elements of the Reference Grade by a coding agent (`docs/35` section 6.1 and 6.2, AG-06):
//!
//! * a headless whole-photo render at a long edge, on the CPU and (lavapipe in CI) on the device, within the device tolerance;
//! * the before picture is the whole graph with one container bypassed;
//! * a mask picture is the mask view of an inner node in Mask only style beside the node's input, equal to the same node's outside
//!   a container;
//! * crops are the render and the before picture over the person's box grown by a quarter;
//! * the elements of a picture, with the scene model and Vision as fakes, and with neither.
mod common;

use std::sync::Arc;

use common::*;
use serde_json::{Value, json};
use ym_color::grade_check::ElementClass;
use ym_core::app::gpu::GpuStages;
use ym_core::pipeline::{
    ComputeDevice, GRADE_PICTURE_PX, GradePicture, MASK_PICTURE_PX, MAX_CROPS, NeutralOnly,
    NodePath, PeopleSource, PhotoSource, RenderOptions, Renderer, SceneModel, before_source,
    grown_box, inner_nodes_with_masks,
};
use ym_core::settings::DevelopSettings;
use ym_core::vision::{FakeVision, VisionMasks};
use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
use ym_gpu::queue::CancelToken;

const MODEL: &str = "ILCE-7RM4";

fn photo() -> Developed {
    let white = light("sony-ilce-7rm4", 4800.0);
    let scene = Scene::new(480, 320, white, Layout::Patchwork, 0.4)
        .noise(2e-4, 2e-6)
        .seed(5);
    Developed::new(&scene, MODEL)
}

fn renderer() -> Renderer {
    Renderer::neutral_only().expect("render thread")
}

fn settings(doc: Value) -> DevelopSettings {
    serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a valid graph")
        .0
}

fn pic(from: Value, to: Value) -> Value {
    json!({ "from": { "node": from, "port": "picture" }, "to": { "node": to, "port": "picture" } })
}

fn pic_to(from: Value, to: Value, port: &str) -> Value {
    json!({ "from": { "node": from, "port": "picture" }, "to": { "node": to, "port": port } })
}

/// The three nodes inside: a trim, a curve behind a Linear mask, and a warm trim with a contrast.
fn inner_nodes(first: u32) -> Vec<Value> {
    vec![
        json!({ "id": first, "kind": "corrector", "pos": [1.0, 0.0], "trim": { "exposure_ev": 0.5 } }),
        json!({ "id": first + 1, "kind": "corrector", "pos": [2.0, 0.0],
            "grade": { "curve": { "luma": [[0.0, 0.0], [0.25, 0.18], [0.6, 0.66], [1.0, 1.0]] } },
            "masks": { "items": [ { "kind": "linear", "mode": "subtract", "center": [0.55, 0.5], "angle_deg": 35.0, "feather": 0.2 } ] } }),
        json!({ "id": first + 2, "kind": "corrector", "pos": [3.0, 0.0],
            "trim": { "temperature": 60.0, "tint": -25.0 },
            "grade": { "contrast": { "kind": "manual", "value": 30.0 } } }),
    ]
}

/// Input → Main → container 2 (the three nodes, inner ids 1 to 3) → Output.
fn with_container(strength: f64, extra: Value) -> DevelopSettings {
    let mut inner = vec![json!({ "id": "input" })];
    inner.extend(inner_nodes(1));
    inner.push(json!({ "id": "output" }));
    let mut node = json!({ "id": 2, "kind": "agent_grade", "pos": [1.0, 0.0], "strength": strength,
        "graph": { "items": inner, "links": [
            pic(json!("input"), json!(1)), pic(json!(1), json!(2)), pic(json!(2), json!(3)), pic(json!(3), json!("output"))
        ] } });
    if let (Some(n), Some(e)) = (node.as_object_mut(), extra.as_object()) {
        n.extend(e.clone());
    }
    settings(json!({ "nodes": {
        "items": [ { "id": 1 }, node ],
        "links": [ pic(json!("input"), json!(1)), pic(json!(1), json!(2)), pic(json!(2), json!("output")) ] } }))
}

/// The same three nodes in the photo's graph, ids 12 to 14, after Main; with a Layer (id 20) at `opacity` over Main's picture when
/// given.
fn by_hand(opacity: Option<f64>) -> DevelopSettings {
    let mut items = vec![json!({ "id": 1 })];
    items.extend(inner_nodes(12));
    let mut links = vec![
        pic(json!("input"), json!(1)),
        pic(json!(1), json!(12)),
        pic(json!(12), json!(13)),
        pic(json!(13), json!(14)),
    ];
    match opacity {
        None => links.push(pic(json!(14), json!("output"))),
        Some(o) => {
            items.push(json!({ "id": 20, "kind": "layer", "mode": "normal", "opacity": o, "pos": [4.0, 0.0] }));
            links.push(pic_to(json!(1), json!(20), "picture.1"));
            links.push(pic_to(json!(14), json!(20), "picture.2"));
            links.push(pic(json!(20), json!("output")));
        }
    }
    settings(json!({ "nodes": { "items": items, "links": links } }))
}

/// Main alone: Input → Main → Output.
fn main_only() -> DevelopSettings {
    settings(json!({}))
}

fn renderer_with(options: RenderOptions) -> Renderer {
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            data_root: Some(data_root()),
            ..options
        },
    )
    .expect("render thread")
}

fn cancel() -> CancelToken {
    CancelToken::new()
}

fn max_diff(a: &GradePicture, b: &GradePicture) -> u8 {
    assert_eq!((a.width, a.height), (b.width, b.height));
    a.rgb
        .iter()
        .zip(&b.rgb)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

#[test]
fn a_picture_is_the_whole_photo_at_the_long_edge_on_the_cpu() {
    let d = photo();
    let src = d.source().with_settings(with_container(0.7, json!({})));
    let r = renderer();
    let p = r
        .grade_picture(&src, GRADE_PICTURE_PX, &cancel())
        .expect("picture");
    assert_eq!(
        (p.width, p.height),
        (480, 320),
        "a photo smaller than the long edge is not enlarged"
    );
    assert_eq!(p.rgb.len(), 480 * 320 * 3);
    assert_eq!(p.device, ComputeDevice::Cpu);
    let small = r.grade_picture(&src, 240, &cancel()).expect("picture");
    assert_eq!((small.width, small.height), (240, 160));
    // Auto without a device and Cpu are the same bytes, and the picture is the one the render makes: the same nodes by hand.
    let cpu = r.grade_picture(&src, 240, &cancel()).expect("picture");
    assert_eq!(small, cpu);
    let hand = r
        .grade_picture(
            &d.source().with_settings(by_hand(Some(0.7))),
            240,
            &cancel(),
        )
        .expect("picture");
    assert_eq!(small.rgb, hand.rgb);
    // Asked again, the same bytes.
    assert_eq!(
        small,
        r.grade_picture(&src, 240, &cancel()).expect("picture")
    );
}

#[test]
fn the_before_picture_is_the_whole_graph_with_the_container_bypassed() {
    let d = photo();
    let base = d.source();
    let settings = with_container(1.0, json!({}));
    let src = base.with_settings(settings.clone());
    let r = renderer();
    let before_src = before_source(&src, &settings, 2);
    let before = r
        .grade_picture(&before_src, 240, &cancel())
        .expect("picture");
    let none = r
        .grade_picture(&base.with_settings(main_only()), 240, &cancel())
        .expect("picture");
    assert_eq!(
        before.rgb, none.rgb,
        "the graph without the container's work"
    );
    let graded = r.grade_picture(&src, 240, &cancel()).expect("picture");
    assert_ne!(before.rgb, graded.rgb);
    // The settings given are not changed and a container that is not there changes nothing.
    assert!(!settings.nodes.agent_grades[&2].bypass);
    assert_eq!(before_source(&src, &settings, 9).settings, src.settings);
}

#[test]
fn a_mask_picture_is_the_mask_view_beside_the_nodes_input() {
    let d = photo();
    let base = d.source();
    let r = renderer();
    let inside = base.with_settings(with_container(0.7, json!({})));
    let outside = base.with_settings(by_hand(Some(0.7)));
    // Only inner node 2 has a mask.
    assert_eq!(
        inner_nodes_with_masks(&inside, 2),
        vec![NodePath {
            node: 2,
            inner: Some(2)
        }]
    );
    assert!(
        r.mask_picture(
            &inside,
            NodePath {
                node: 2,
                inner: Some(1)
            },
            &cancel()
        )
        .expect("ok")
        .is_none()
    );
    assert!(
        r.mask_picture(
            &inside,
            NodePath {
                node: 2,
                inner: Some(9)
            },
            &cancel()
        )
        .expect("ok")
        .is_none()
    );
    let m = r
        .mask_picture(
            &inside,
            NodePath {
                node: 2,
                inner: Some(2),
            },
            &cancel(),
        )
        .expect("picture")
        .expect("a node with a mask");
    assert_eq!(
        (m.mask.width, m.mask.height),
        (
            MASK_PICTURE_PX.min(480),
            (MASK_PICTURE_PX.min(480) * 320).div_ceil(480)
        )
    );
    assert_eq!(
        (m.input.width, m.input.height),
        (m.mask.width, m.mask.height)
    );
    // Mask only: grey, from black to white (a Linear mask with a feather has both).
    assert!(m.mask.rgb.chunks(3).all(|p| p[0] == p[1] && p[1] == p[2]));
    let (lo, hi) = m
        .mask
        .rgb
        .chunks(3)
        .fold((255u8, 0u8), |(l, h), p| (l.min(p[0]), h.max(p[0])));
    assert!(lo < 20 && hi > 235, "a mask from {lo} to {hi}");
    // The same node by hand (13) outside the container: the same pictures.
    let by = r
        .mask_picture(
            &outside,
            NodePath {
                node: 13,
                inner: None,
            },
            &cancel(),
        )
        .expect("picture")
        .expect("a node with a mask");
    assert_eq!(m.mask.rgb, by.mask.rgb);
    assert_eq!(m.input.rgb, by.input.rgb);
    // The input is the picture the node reads: the output of inner node 1, through the Output; it is not the final render.
    let final_render = r
        .grade_picture(&inside, MASK_PICTURE_PX, &cancel())
        .expect("picture");
    assert_ne!(m.input.rgb, final_render.rgb);
    // Side by side: two pictures and a gap.
    let both = m.beside();
    assert_eq!(
        (both.width, both.height),
        (m.input.width + 6 + m.mask.width, m.input.height)
    );
    assert_eq!(
        &both.rgb[..m.input.width * 3],
        &m.input.rgb[..m.input.width * 3]
    );
}

#[test]
fn crops_are_the_render_and_the_before_picture_over_the_grown_box() {
    let d = photo();
    let base = d.source();
    let settings = with_container(1.0, json!({}));
    let src = base.with_settings(settings.clone());
    let before_src = before_source(&src, &settings, 2);
    let r = renderer();
    assert!(
        r.person_crops(&src, &before_src, &[], &cancel())
            .expect("crops")
            .is_empty()
    );
    let boxes = [
        [0.2, 0.2, 0.6, 0.8],
        [0.0, 0.0, 0.1, 0.1],
        [0.7, 0.5, 0.9, 0.9],
        [0.4, 0.4, 0.5, 0.5],
        [0.1, 0.1, 0.2, 0.2],
    ];
    let crops = r
        .person_crops(&src, &before_src, &boxes, &cancel())
        .expect("crops");
    assert_eq!(crops.len(), MAX_CROPS);
    // The first box, 0.4 by 0.6 of the frame, grows by a quarter of its size round its centre.
    let g = grown_box(boxes[0]);
    for (got, want) in g.iter().zip([0.15, 0.125, 0.65, 0.875]) {
        assert!((got - want).abs() < 1e-12, "{g:?}");
    }
    assert_eq!(crops[0].region, g);
    let full = r.grade_picture(&src, 1536, &cancel()).expect("picture");
    assert_eq!(crops[0].render, full.crop(g));
    assert_ne!(
        crops[0].render.rgb, crops[0].before.rgb,
        "the container did something there"
    );
    assert_eq!(
        (crops[0].render.width, crops[0].render.height),
        (crops[0].before.width, crops[0].before.height)
    );
    // A box in the corner is cut to the frame.
    assert_eq!(&crops[1].region[..2], &[0.0, 0.0]);
    let beside = crops[0].beside();
    assert_eq!(beside.height, crops[0].render.height);
}

/// The bound on a device picture against the CPU's, in 8-bit codes: the device tolerance of `docs/17` D8 (f32 kernels against the
/// CPU's f64) for an 8-bit sRGB picture. Measured on lavapipe: 1 code.
const DEVICE_TOLERANCE_CODES: u8 = 2;

#[test]
fn a_device_picture_is_within_the_device_tolerance_of_the_cpus() {
    let Some(gpu) = gpu() else { return };
    let d = photo();
    let src = d.source().with_settings(with_container(0.7, json!({})));
    let cpu = renderer()
        .grade_picture(&src, 240, &cancel())
        .expect("picture");
    let device = renderer_with(RenderOptions {
        gpu: Some(gpu),
        gpu_stages: GpuStages::ALL,
        ..RenderOptions::default()
    });
    let on = device.grade_picture(&src, 240, &cancel()).expect("picture");
    assert_eq!(
        on.device,
        ComputeDevice::Gpu,
        "the session's device makes it"
    );
    let worst = max_diff(&cpu, &on);
    println!("device against CPU: max {worst} codes");
    assert!(
        worst <= DEVICE_TOLERANCE_CODES,
        "a device picture is within {DEVICE_TOLERANCE_CODES} codes of the CPU's: {worst}"
    );
    // And so is a mask picture within a code or two.
    let path = NodePath {
        node: 2,
        inner: Some(2),
    };
    let a = renderer()
        .mask_picture(&src, path, &cancel())
        .expect("ok")
        .expect("some");
    let b = device
        .mask_picture(&src, path, &cancel())
        .expect("ok")
        .expect("some");
    assert_eq!(b.mask.device, ComputeDevice::Gpu);
    let worst = max_diff(&a.mask, &b.mask).max(max_diff(&a.input, &b.input));
    println!("mask picture device against CPU: max {worst} codes");
    assert!(worst <= DEVICE_TOLERANCE_CODES, "{worst}");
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
            eprintln!("\n* GPU TESTS SKIPPED in grade_pictures: {e}\n");
            None
        }
    }
}

// ---- elements -------------------------------------------------------------------------------------------------------

fn picture_of(src: &PhotoSource, r: &Renderer) -> GradePicture {
    r.grade_picture(src, 240, &cancel()).expect("picture")
}

#[test]
fn a_picture_with_no_models_has_no_elements_and_no_error() {
    let d = photo();
    let r = renderer_with(RenderOptions::default());
    let p = picture_of(&d.source(), &r);
    let found = r.find_elements(&p, &cancel()).expect("not an error");
    assert!(found.elements.is_empty() && found.people.is_empty());
    assert!(!found.sources.segmenter && !found.sources.skin_hair);
    assert_eq!(found.sources.people, PeopleSource::None);
}

#[test]
fn the_scene_model_gives_the_classes_skin_and_people_as_instances() {
    let d = photo();
    let r = renderer_with(RenderOptions {
        scene_model: Some(SceneModel::fake_default()),
        ..RenderOptions::default()
    });
    let p = picture_of(&d.source(), &r);
    let found = r.find_elements(&p, &cancel()).expect("elements");
    assert_eq!((found.width, found.height), (p.width, p.height));
    let classes: Vec<ElementClass> = found.elements.iter().map(|e| e.class).collect();
    for c in [
        ElementClass::Sky,
        ElementClass::Vegetation,
        ElementClass::Water,
        ElementClass::Ground,
        ElementClass::Built,
        ElementClass::Skin,
    ] {
        assert!(classes.contains(&c), "{c:?} in {classes:?}");
    }
    assert!(
        !classes.contains(&ElementClass::Hair),
        "a fake scene has no hair"
    );
    assert!(found.sources.segmenter && found.sources.skin_hair);
    assert_eq!(found.sources.people, PeopleSource::Segmenter);
    // The fake's skin is the upper half of a disc: one person, a box inside the frame round it.
    assert_eq!(found.people.len(), 1);
    let b = found.people[0].region;
    assert!(
        0.0 <= b[0] && b[0] < b[2] && b[2] <= 1.0 && 0.0 <= b[1] && b[1] < b[3] && b[3] <= 1.0,
        "{b:?}"
    );
    let person = found
        .elements
        .iter()
        .find(|e| e.class == ElementClass::Person)
        .expect("a person");
    assert_eq!(person.name, "person 1");
    assert_eq!(person.mask.width(), p.width);
    assert_eq!(person.mask.weights().len(), p.width * p.height);
    // The sky is the top third.
    let sky = found
        .elements
        .iter()
        .find(|e| e.class == ElementClass::Sky)
        .expect("sky");
    let top = sky.mask.weights()[..p.width * (p.height / 4)]
        .iter()
        .all(|&w| w == 255);
    assert!(top, "the top quarter is sky");
    // Deterministic.
    assert_eq!(found, r.find_elements(&p, &cancel()).expect("elements"));
}

#[test]
fn vision_people_make_the_person_mask_on_a_mac() {
    let d = photo();
    let r = renderer_with(RenderOptions {
        scene_model: Some(SceneModel::fake_default()),
        vision: Some(VisionMasks::new(Arc::new(FakeVision::new()))),
        ..RenderOptions::default()
    });
    let p = picture_of(&d.source(), &r);
    let found = r.find_elements(&p, &cancel()).expect("elements");
    assert_eq!(found.sources.people, PeopleSource::Vision);
    // The fake's People mask is an ellipse in the lower left third.
    assert_eq!(found.people.len(), 1);
    let b = found.people[0].region;
    assert!(b[2] < 0.6 && b[1] > 0.3, "{b:?}");
    // Vision's people without the scene model: the person and nothing else.
    let only = renderer_with(RenderOptions {
        vision: Some(VisionMasks::new(Arc::new(FakeVision::new()))),
        ..RenderOptions::default()
    });
    let found = only.find_elements(&p, &cancel()).expect("elements");
    assert_eq!(found.sources.people, PeopleSource::Vision);
    assert!(!found.sources.segmenter);
    assert_eq!(found.elements.len(), 1);
    assert_eq!(found.elements[0].class, ElementClass::Person);
}

#[test]
fn a_cancelled_job_is_the_only_error() {
    let d = photo();
    let r = renderer_with(RenderOptions {
        scene_model: Some(SceneModel::fake_default()),
        ..RenderOptions::default()
    });
    let p = picture_of(&d.source(), &r);
    let c = cancel();
    c.cancel();
    assert!(matches!(
        r.find_elements(&p, &c),
        Err(ym_core::pipeline::RenderError::Cancelled)
    ));
}

#[test]
fn settings_documents_are_not_touched() {
    // `before_source` and the pictures read the settings and leave them as they were.
    let s: DevelopSettings = with_container(0.5, json!({ "note": "kept" }));
    let before = serde_json::to_value(&s).expect("json");
    let d = photo();
    let src = d.source().with_settings(s.clone());
    let _ = before_source(&src, &s, 2);
    assert_eq!(serde_json::to_value(&s).expect("json"), before);
    let _: Value = before;
}
