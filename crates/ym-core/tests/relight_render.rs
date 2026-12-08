//! The Relight node on the render (`docs/36-relight.md` sections 7 and 9, task RL-04): until RL-07 gives it a step it renders as the
//! identity, whatever its settings, every existing render stays what it was, its key output is still the node's mask `m`, and the
//! grade cache key sees the node's light, trim, grade and masks.
mod common;

use common::*;
use serde_json::{Value, json};
use ym_color::display::OutputTarget;
use ym_core::pipeline::color::{GradeRequest, color_plan, grade_key};
use ym_core::pipeline::{
    FrameOptions, FullImage, FullRequest, FullTarget, NeutralOnly, PhotoSource, Renderer,
    ViewportRect, ViewportState,
};
use ym_core::settings::DevelopSettings;
use ym_gpu::queue::CancelToken;

fn photo() -> Developed {
    let scene = Scene::new(
        480,
        320,
        light("sony-ilce-7rm4", 4800.0),
        Layout::Patchwork,
        0.5,
    )
    .noise(2e-4, 2e-6)
    .seed(5);
    Developed::new(&scene, "ILCE-7RM4")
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

fn picture(from: Value, to: Value) -> Value {
    json!({ "from": { "node": from, "port": "picture" }, "to": { "node": to, "port": "picture" } })
}

fn line(ids: &[u32]) -> Vec<Value> {
    let mut links = Vec::new();
    let mut from = json!("input");
    for id in ids {
        links.push(picture(from, json!(id)));
        from = json!(id);
    }
    links.push(picture(from, json!("output")));
    links
}

fn corrector(id: u32, ev: f64) -> Value {
    json!({ "id": id, "kind": "corrector", "pos": [id, 0.0], "trim": { "exposure_ev": ev } })
}

fn relight(id: u32, body: Value) -> Value {
    let mut node = json!({ "id": id, "kind": "relight", "pos": [id, 0.0] });
    if let (Some(n), Some(b)) = (node.as_object_mut(), body.as_object()) {
        n.extend(b.clone());
    }
    node
}

fn display(r: &Renderer, src: &PhotoSource) -> FullImage {
    r.render_full(
        src,
        &FullRequest {
            target: FullTarget::DisplayLinear(OutputTarget::Srgb),
        },
        &CancelToken::new(),
    )
    .expect("render")
}

fn frame(r: &Renderer, src: &PhotoSource) -> Vec<u8> {
    let st = ViewportState::new(ViewportRect::cell(300.0, 200.0, 1.0));
    r.viewport_frame(src, &st, &FrameOptions::default(), &CancelToken::new())
        .expect("frame")
        .rgba
}

#[test]
fn a_relight_node_renders_as_the_identity_whatever_its_settings() {
    let d = photo();
    let src = d.source();
    let r = Renderer::neutral_only().expect("render thread");
    let plain = src.with_settings(graph(vec![corrector(2, 0.5)], line(&[1, 2])));
    let reference = display(&r, &plain);
    let reference_frame = frame(&r, &plain);
    let reference_dng = r
        .render_full(
            &plain,
            &FullRequest {
                target: FullTarget::DngLinearAwg4,
            },
            &CancelToken::new(),
        )
        .expect("dng");
    for (name, body) in [
        ("defaults", json!({})),
        ("bypassed", json!({ "bypass": true })),
        (
            "point",
            json!({ "light": { "type": "point", "point": { "position": [0.5, 0.5] } },
                "trim": { "exposure_ev": 2.0, "temperature": 40 } }),
        ),
        (
            "spot with a mask and a grade",
            json!({ "light": { "type": "spot" }, "grade": { "contrast": { "kind": "manual", "value": 30.0 } },
                "masks": { "invert": false, "items": [ { "kind": "radial", "center": [0.5, 0.5], "radii": [0.2, 0.2], "feather": 0.3 } ] } }),
        ),
        ("fill", json!({ "light": { "type": "fill" } })),
        ("exposure 0", json!({ "trim": { "exposure_ev": 0 } })),
    ] {
        let s = src.with_settings(graph(
            vec![corrector(2, 0.5), relight(3, body)],
            line(&[1, 2, 3]),
        ));
        assert_eq!(display(&r, &s).rgb, reference.rgb, "{name}");
        assert_eq!(frame(&r, &s), reference_frame, "{name}");
        let dng = r
            .render_full(
                &s,
                &FullRequest {
                    target: FullTarget::DngLinearAwg4,
                },
                &CancelToken::new(),
            )
            .expect("dng");
        assert_eq!(dng.rgb, reference_dng.rgb, "{name}");
    }
}

#[test]
fn a_relight_nodes_key_output_is_its_mask_and_a_corrector_linked_to_it_is_graded_through_it() {
    let d = photo();
    let src = d.source();
    let r = Renderer::neutral_only().expect("render thread");
    let row =
        json!({ "kind": "radial", "center": [0.5, 0.5], "radii": [0.2, 0.15], "feather": 0.4 });
    // Node 5 is a Relight node off to the side (its picture goes nowhere), with the Radial; its key feeds node 3.
    let mut links = line(&[1, 3]);
    links.push(picture(json!(1), json!(5)));
    links.push(json!({ "from": { "node": 5, "port": "key" }, "to": { "node": 3, "port": "key" } }));
    let keyed = src.with_settings(graph(
        vec![
            corrector(3, 1.0),
            relight(
                5,
                json!({ "masks": { "invert": false, "items": [ row.clone() ] } }),
            ),
        ],
        links,
    ));
    let own = src.with_settings(graph(
        vec![
            json!({ "id": 3, "kind": "corrector", "pos": [3, 0.0], "trim": { "exposure_ev": 1.0 },
            "masks": { "invert": false, "items": [ row ] } }),
        ],
        line(&[1, 3]),
    ));
    assert_eq!(display(&r, &keyed).rgb, display(&r, &own).rgb);
    let plain = src.with_settings(graph(vec![corrector(3, 1.0)], line(&[1, 3])));
    assert_ne!(display(&r, &keyed).rgb, display(&r, &plain).rgb);
}

#[test]
fn the_grade_key_sees_the_light_the_trim_the_grade_and_the_masks() {
    let d = photo();
    let src = d.source();
    let color = color_plan(&src).unwrap();
    let req = GradeRequest {
        target: OutputTarget::Srgb,
        dither: false,
        looks: &NeutralOnly,
        background: None,
        objects: None,
    };
    let key_of = |body: Value| {
        let s = src.with_settings(graph(
            vec![corrector(2, 0.5), relight(3, body)],
            line(&[1, 2, 3]),
        ));
        grade_key(&s, &color, &req)
    };
    let base = key_of(json!({}));
    assert_eq!(base, key_of(json!({})));
    assert_ne!(base, key_of(json!({ "bypass": true })));
    assert_ne!(base, key_of(json!({ "trim": { "exposure_ev": 0.5 } })));
    assert_ne!(base, key_of(json!({ "trim": { "temperature": 10 } })));
    assert_ne!(
        base,
        key_of(json!({ "grade": { "saturation": { "kind": "manual", "value": 20.0 } } }))
    );
    assert_ne!(base, key_of(json!({ "light": { "type": "point" } })));
    assert_ne!(base, key_of(json!({ "light": { "softness": 21 } })));
    assert_ne!(
        base,
        key_of(json!({ "light": { "spot": { "beam_edge": 41 } } })),
        "a type's values are kept when another is chosen, and the key names them all"
    );
    assert_ne!(
        base,
        key_of(
            json!({ "masks": { "invert": false, "items": [ { "kind": "radial", "center": [0.5, 0.5] } ] } })
        )
    );
    // Its name and its place are not in the key.
    assert_eq!(base, key_of(json!({ "name": "Daylight", "note": "x" })));
}
