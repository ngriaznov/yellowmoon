//! The Object Removal node on the render (`docs/37-object-removal.md` sections 5 and 7, task OR-04): until OR-07 gives it a step it
//! renders as the identity, whatever its removals, every existing render stays what it was, its key output is 0 (the union of no
//! holes), and the grade cache key sees its removals and its bypass.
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

fn removal(id: u32, body: Value) -> Value {
    let mut node = json!({ "id": id, "kind": "removal", "pos": [id, 0.0] });
    if let (Some(n), Some(b)) = (node.as_object_mut(), body.as_object()) {
        n.extend(b.clone());
    }
    node
}

fn spot(x: f64, y: f64) -> Value {
    json!({ "select": { "kind": "spot", "center": [x, y], "radius": 0.02 } })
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
fn a_removal_node_renders_as_the_identity_whatever_its_removals() {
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
        ("no removals", json!({})),
        (
            "bypassed",
            json!({ "bypass": true, "removals": [spot(0.5, 0.5)] }),
        ),
        ("a spot", json!({ "removals": [spot(0.5, 0.5)] })),
        (
            "a brush and a fill",
            json!({ "removals": [
                { "select": { "kind": "brush", "strokes": [ { "size": 0.05, "points": [[0.2, 0.2], [0.8, 0.7]] } ] },
                  "method": "fill" },
                { "select": { "kind": "object", "points": [[0.4, 0.4, true]] }, "method": "heal",
                  "source": { "mode": "offset", "offset": [0.1, 0.0] } } ] }),
        ),
        (
            "a removal that is off",
            json!({ "removals": [ { "select": { "kind": "spot" }, "enabled": false } ] }),
        ),
    ] {
        let s = src.with_settings(graph(
            vec![corrector(2, 0.5), removal(3, body)],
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
fn a_removal_nodes_key_output_is_zero_so_a_corrector_keyed_from_it_changes_nothing() {
    let d = photo();
    let src = d.source();
    let r = Renderer::neutral_only().expect("render thread");
    // Node 5 is a Removal node off to the side (its picture goes nowhere); its key feeds node 3.
    let mut links = line(&[1, 3]);
    links.push(picture(json!(1), json!(5)));
    links.push(json!({ "from": { "node": 5, "port": "key" }, "to": { "node": 3, "port": "key" } }));
    let keyed = src.with_settings(graph(
        vec![
            corrector(3, 1.0),
            removal(5, json!({ "removals": [spot(0.5, 0.5)] })),
        ],
        links,
    ));
    let none = src.with_settings(graph(vec![corrector(3, 0.0)], line(&[1, 3])));
    assert_eq!(display(&r, &keyed).rgb, display(&r, &none).rgb);
    let plain = src.with_settings(graph(vec![corrector(3, 1.0)], line(&[1, 3])));
    assert_ne!(display(&r, &keyed).rgb, display(&r, &plain).rgb);
}

#[test]
fn the_grade_key_sees_the_removals_and_the_bypass_but_not_the_name_or_the_place() {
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
            vec![corrector(2, 0.5), removal(3, body)],
            line(&[1, 2, 3]),
        ));
        grade_key(&s, &color, &req)
    };
    let base = key_of(json!({ "removals": [spot(0.5, 0.5)] }));
    assert_eq!(base, key_of(json!({ "removals": [spot(0.5, 0.5)] })));
    assert_ne!(base, key_of(json!({})));
    assert_ne!(
        base,
        key_of(json!({ "bypass": true, "removals": [spot(0.5, 0.5)] }))
    );
    assert_ne!(base, key_of(json!({ "removals": [spot(0.5, 0.51)] })));
    assert_ne!(
        base,
        key_of(
            json!({ "removals": [ { "select": { "kind": "spot", "center": [0.5, 0.5], "radius": 0.02 }, "edge": 31 } ] })
        )
    );
    assert_ne!(
        base,
        key_of(
            json!({ "removals": [ { "select": { "kind": "spot", "center": [0.5, 0.5], "radius": 0.02 }, "enabled": false } ] })
        )
    );
    assert_eq!(
        base,
        key_of(json!({ "name": "Dust", "note": "x", "removals": [spot(0.5, 0.5)] }))
    );
}
