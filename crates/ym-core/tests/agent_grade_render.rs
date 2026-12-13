//! A Reference Grade container renders as the same nodes placed in the photo's graph by hand (`docs/35` sections 3.1 to 3.4, AG-04):
//!
//! * on the CPU reference path the render is bit-identical to the hand-placed nodes at Strength 1, and at Strength 0.7 to the same
//!   nodes with a Layer in Normal mode at opacity 0.7 over the container's input; at Strength 0 it is the input, bit for bit;
//! * a bypassed container and one with nothing inside change no bit;
//! * the grade key sees the inner graph and Strength, and nothing of `name`, `note`, `summary` or `pos`, inside or out;
//! * every inner node has a thumbnail, by path, equal to that of the same node placed by hand, and the container's own is the
//!   picture at its output;
//! * the mask view of an inner node is the mask view of the same node outside a container;
//! * the tools that name a node (the histogram, the chroma scatter, Pick colour at both taps and a Film stock tile, AG-05b) read an inner
//!   node by its path as they read the same node outside a container, and refuse a path that names nothing.
mod common;

use common::*;
use serde_json::{Value, json};
use ym_color::display::OutputTarget;
use ym_core::pipeline::color::{GradeRequest, color_plan, grade_key};
use ym_core::pipeline::{
    ChromaTap, FrameOptions, FullImage, FullRequest, FullTarget, MaskStyle, MaskView, PhotoSource,
    Renderer, ViewportRect, ViewportState,
};
use ym_core::settings::{DevelopSettings, NodeId};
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

fn full(r: &Renderer, src: &PhotoSource, target: FullTarget) -> FullImage {
    r.render_full(src, &FullRequest { target }, &CancelToken::new())
        .expect("render")
}

fn same_pixels(r: &Renderer, a: &PhotoSource, b: &PhotoSource, what: &str) {
    for target in [
        FullTarget::DisplayLinear(OutputTarget::Srgb),
        FullTarget::DngLinearAwg4,
    ] {
        let (x, y) = (full(r, a, target), full(r, b, target));
        assert_eq!((x.width, x.height), (y.width, y.height), "{what}");
        assert!(
            x.rgb
                .iter()
                .zip(&y.rgb)
                .all(|(p, q)| p.to_bits() == q.to_bits()),
            "{what}: {target:?} differs"
        );
    }
}

#[test]
fn a_container_renders_as_the_same_nodes_placed_by_hand() {
    let d = photo();
    let base = d.source();
    let r = renderer();
    let at = |s: DevelopSettings| base.with_settings(s);
    // Strength 1 is the inner result.
    same_pixels(
        &r,
        &at(with_container(1.0, json!({}))),
        &at(by_hand(None)),
        "strength 1",
    );
    // Strength 0.7 is the Layer's Normal mode at that opacity over the container's input.
    same_pixels(
        &r,
        &at(with_container(0.7, json!({}))),
        &at(by_hand(Some(0.7))),
        "strength 0.7",
    );
    // Strength 0 is the input.
    same_pixels(
        &r,
        &at(with_container(0.0, json!({}))),
        &at(main_only()),
        "strength 0",
    );
    // The nodes really do something, and Strength is in between.
    let (none, one, mid) = (
        full(&r, &at(main_only()), FullTarget::DngLinearAwg4),
        full(
            &r,
            &at(with_container(1.0, json!({}))),
            FullTarget::DngLinearAwg4,
        ),
        full(
            &r,
            &at(with_container(0.7, json!({}))),
            FullTarget::DngLinearAwg4,
        ),
    );
    assert_ne!(none.rgb, one.rgb);
    assert_ne!(mid.rgb, one.rgb);
    assert_ne!(mid.rgb, none.rgb);
}

#[test]
fn a_bypassed_container_and_an_empty_one_change_no_bit() {
    let d = photo();
    let base = d.source();
    let r = renderer();
    let at = |s: DevelopSettings| base.with_settings(s);
    same_pixels(
        &r,
        &at(with_container(1.0, json!({ "bypass": true }))),
        &at(main_only()),
        "bypassed",
    );
    let empty = settings(json!({ "nodes": {
        "items": [ { "id": 1 }, { "id": 2, "kind": "agent_grade", "strength": 0.4 } ],
        "links": [ pic(json!("input"), json!(1)), pic(json!(1), json!(2)), pic(json!(2), json!("output")) ] } }));
    same_pixels(&r, &at(empty), &at(main_only()), "empty");
}

#[test]
fn the_grade_key_sees_the_inner_graph_and_strength_and_not_names_notes_or_places() {
    let d = photo();
    let base = d.source();
    let r = renderer();
    let color = color_plan(&base).unwrap();
    let req = GradeRequest {
        target: OutputTarget::Srgb,
        dither: false,
        looks: r.looks().as_ref(),
        background: None,
        objects: None,
    };
    let key_of = |s: DevelopSettings| grade_key(&base.with_settings(s), &color, &req);
    let key = key_of(with_container(0.7, json!({})));
    assert_eq!(key, key_of(with_container(0.7, json!({}))));
    // Nothing that is not a setting re-runs the render.
    let edits = [
        json!({ "name": "Moody", "note": "why", "summary": "a sentence", "pos": [9.0, 9.0] }),
        json!({ "name": "Other" }),
    ];
    for e in edits {
        assert_eq!(key, key_of(with_container(0.7, e.clone())), "{e}");
    }
    // Inside: a node's name, note and place.
    let mut s = with_container(0.7, json!({}));
    let mut doc = serde_json::to_value(&s).unwrap();
    let inner = &mut doc["nodes"]["items"].as_array_mut().unwrap();
    let container = inner.iter_mut().find(|n| n["id"] == json!(2)).unwrap();
    let node = container["graph"]["items"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|n| n["id"] == json!(1))
        .unwrap();
    node["name"] = json!("Renamed");
    node["note"] = json!("a reason");
    node["pos"] = json!([7.0, 7.0]);
    s = settings(doc);
    assert_eq!(key, key_of(s), "inner name, note and place");
    // A setting does.
    assert_ne!(key, key_of(with_container(0.71, json!({}))));
    assert_ne!(key, key_of(with_container(0.7, json!({ "bypass": true }))));
    let mut doc = serde_json::to_value(with_container(0.7, json!({}))).unwrap();
    let container = doc["nodes"]["items"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|n| n["id"] == json!(2))
        .unwrap();
    let node = container["graph"]["items"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|n| n["id"] == json!(1))
        .unwrap();
    node["trim"]["exposure_ev"] = json!(0.6);
    assert_ne!(key, key_of(settings(doc)), "an inner setting");
}

#[test]
fn every_inner_node_has_a_thumbnail_by_path_equal_to_the_same_node_placed_by_hand() {
    let d = photo();
    let base = d.source();
    let r = renderer();
    let cancel = CancelToken::new();
    let container = r
        .node_thumbnails(&base.with_settings(with_container(1.0, json!({}))), &cancel)
        .expect("thumbnails");
    let hand = r
        .node_thumbnails(&base.with_settings(by_hand(None)), &cancel)
        .expect("thumbnails");
    let hand_of = |id: u32| {
        hand.iter()
            .find(|t| t.node == id && t.inner.is_none())
            .unwrap_or_else(|| panic!("hand node {id}"))
    };
    // Main, the three inner nodes (by path) and the container: five pictures.
    let got: Vec<_> = container
        .iter()
        .map(|t| (t.node, t.inner, t.slot))
        .collect();
    assert_eq!(container.len(), 5, "{got:?}");
    let main = container.iter().find(|t| t.node == 1).unwrap();
    assert_eq!(main.png, hand_of(1).png);
    for inner in 1..=3u32 {
        let t = container
            .iter()
            .find(|t| t.node == 2 && t.inner == Some(inner))
            .unwrap_or_else(|| panic!("inner {inner}"));
        assert_eq!(t.png, hand_of(11 + inner).png, "inner node {inner}");
        // The slots are distinct from every id of the photo's graph.
        assert!(t.slot & 0x8000_0000 != 0);
    }
    // The container's own picture is the picture at its output: at Strength 1, the last inner node's.
    let own = container
        .iter()
        .find(|t| t.node == 2 && t.inner.is_none())
        .expect("the container's own");
    assert_eq!(own.slot, 2);
    assert_eq!(own.png, hand_of(14).png);
    // At Strength 0.7 the container's picture is the mix, and the inner ones are what they were.
    let mixed = r
        .node_thumbnails(&base.with_settings(with_container(0.7, json!({}))), &cancel)
        .expect("thumbnails");
    let own = mixed
        .iter()
        .find(|t| t.node == 2 && t.inner.is_none())
        .unwrap();
    assert_ne!(own.png, hand_of(14).png);
    let last = mixed
        .iter()
        .find(|t| t.node == 2 && t.inner == Some(3))
        .unwrap();
    assert_eq!(last.png, hand_of(14).png);
    // Asked again, nothing is made again; the pictures are the same bytes.
    let again = r
        .node_thumbnails(&base.with_settings(with_container(0.7, json!({}))), &cancel)
        .expect("thumbnails");
    assert!(again.iter().all(|t| !t.fresh));
    for (a, b) in mixed.iter().zip(&again) {
        assert_eq!((a.node, a.inner, a.version), (b.node, b.inner, b.version));
    }
}

fn view_of(node: u32, inner: Option<u32>, style: MaskStyle) -> ViewportState {
    let mut st = ViewportState::new(ViewportRect::cell(300.0, 200.0, 1.0));
    st.mask_view = Some(MaskView {
        node,
        inner,
        style,
        row: None,
        depth: false,
        face: None,
        spots: None,
    });
    st
}

fn frame(r: &Renderer, src: &PhotoSource, st: &ViewportState) -> Vec<u8> {
    r.viewport_frame(src, st, &FrameOptions::default(), &CancelToken::new())
        .expect("frame")
        .rgba
}

#[test]
fn the_mask_view_of_an_inner_node_is_the_same_nodes_mask_outside_a_container() {
    let d = photo();
    let base = d.source();
    let r = renderer();
    let inside = base.with_settings(with_container(0.7, json!({})));
    let outside = base.with_settings(by_hand(Some(0.7)));
    for style in [MaskStyle::MaskOnly, MaskStyle::Overlay] {
        // Inner node 2 has the Linear mask; node 13 is the same node by hand.
        let a = frame(&r, &inside, &view_of(2, Some(2), style));
        let b = frame(&r, &outside, &view_of(13, None, style));
        assert_eq!(a, b, "{style:?}");
        // The mask is there: the view is not the photo.
        let plain = frame(
            &r,
            &inside,
            &ViewportState::new(ViewportRect::cell(300.0, 200.0, 1.0)),
        );
        assert_ne!(a, plain, "{style:?}");
    }
    // An inner node the container does not have, and an inner id with no container, leave the photo.
    let plain = frame(
        &r,
        &inside,
        &ViewportState::new(ViewportRect::cell(300.0, 200.0, 1.0)),
    );
    assert_eq!(
        frame(&r, &inside, &view_of(2, Some(9), MaskStyle::Overlay)),
        plain
    );
    assert_eq!(
        frame(&r, &inside, &view_of(1, Some(1), MaskStyle::Overlay)),
        plain
    );
}

// ---- Tools that name a node (AG-05b) ----------------------------------------------------------------------------------

#[test]
fn an_inner_node_is_named_by_its_path_and_a_path_that_names_nothing_is_refused() {
    let d = photo();
    let base = d.source();
    let inside = base.with_settings(with_container(0.7, json!({})));
    // Without a path the node is itself; with one, the plan id the render gives it (the top bit, no id of the photo's graph).
    assert_eq!(inside.plan_node(5, None).unwrap(), 5);
    let ids: Vec<u32> = (1..=3)
        .map(|i| inside.plan_node(2, Some(i)).expect("an inner node"))
        .collect();
    assert!(ids.iter().all(|id| id & 0x8000_0000 != 0));
    assert!(ids[0] != ids[1] && ids[1] != ids[2]);
    assert_eq!(
        inside.plan_at(Some(NodeId::Corrector(2)), Some(2)).unwrap(),
        Some(NodeId::Corrector(ids[1]))
    );
    assert_eq!(
        inside.plan_at(Some(NodeId::Input), None).unwrap(),
        Some(NodeId::Input)
    );
    assert_eq!(inside.plan_at(None, None).unwrap(), None);
    // No such inner node, a node that is no container, a container that inlined nothing, and a path beside the Input or Main's none.
    let refused = "That node is not inside this Reference Grade.";
    for result in [
        inside.plan_node(2, Some(9)).map(|_| ()),
        inside.plan_node(1, Some(1)).map(|_| ()),
        inside.plan_node(7, Some(1)).map(|_| ()),
        base.with_settings(with_container(1.0, json!({ "bypass": true })))
            .plan_node(2, Some(1))
            .map(|_| ()),
        inside.plan_at(Some(NodeId::Input), Some(1)).map(|_| ()),
        inside.plan_at(None, Some(1)).map(|_| ()),
    ] {
        assert_eq!(result.unwrap_err().to_string(), refused);
    }
}

#[test]
fn the_readings_at_an_inner_node_are_the_readings_at_the_same_node_outside_a_container() {
    let d = photo();
    let base = d.source();
    let r = renderer();
    let cancel = CancelToken::new();
    // Strength 0.7: the Layer after the container changes nothing that comes into the inner nodes.
    let inside = base.with_settings(with_container(0.7, json!({})));
    let outside = base.with_settings(by_hand(Some(0.7)));
    let state = ViewportState::new(ViewportRect::cell(300.0, 200.0, 1.0));
    for inner in 1..=3u32 {
        let at_in = inside
            .plan_at(Some(NodeId::Corrector(2)), Some(inner))
            .expect("a path");
        let at_out = Some(NodeId::Corrector(11 + inner));
        let what = format!("inner node {inner}");
        assert_eq!(
            r.histogram_at(&inside, at_in, &cancel).unwrap(),
            r.histogram_at(&outside, at_out, &cancel).unwrap(),
            "{what}: the histogram"
        );
        assert_eq!(
            r.chroma_scatter_at(&inside, at_in, &cancel).unwrap(),
            r.chroma_scatter_at(&outside, at_out, &cancel).unwrap(),
            "{what}: the scatter"
        );
        for (tap, radius) in [
            (ChromaTap::WarpInput, 0),
            (ChromaTap::NodeInput, 0),
            (ChromaTap::NodeInput, 3),
        ] {
            let read = |src: &PhotoSource, at| {
                r.sample_chroma_square(src, at, tap, radius, &state, (150.0, 100.0), &cancel)
                    .unwrap()
                    .expect("a point of the photo")
            };
            assert_eq!(
                read(&inside, at_in),
                read(&outside, at_out),
                "{what}: Pick colour at {tap:?} over {radius}"
            );
        }
    }
    // The readings differ from node to node, so equal answers are not the same answer asked for the wrong node.
    let at = |inner| {
        inside
            .plan_at(Some(NodeId::Corrector(2)), Some(inner))
            .unwrap()
    };
    assert_ne!(
        r.histogram_at(&inside, at(1), &cancel).unwrap(),
        r.histogram_at(&inside, at(3), &cancel).unwrap()
    );
}

#[test]
fn a_film_stock_tile_of_an_inner_film_node_is_the_tile_of_the_same_node_outside() {
    let d = photo();
    let base = d.source();
    let r = renderer();
    let film =
        json!({ "kind": "film", "pos": [1.0, 0.0], "film": { "stock": "kodak_portra_400" } });
    let with = |mut node: Value, id: u32| {
        node["id"] = json!(id);
        node
    };
    let inside = base.with_settings(settings(json!({ "nodes": {
        "items": [ { "id": 1 }, { "id": 2, "kind": "agent_grade", "graph": { "items": [
            { "id": "input" }, with(film.clone(), 1), { "id": "output" } ],
            "links": [ pic(json!("input"), json!(1)), pic(json!(1), json!("output")) ] } } ],
        "links": [ pic(json!("input"), json!(1)), pic(json!(1), json!(2)), pic(json!(2), json!("output")) ] } })));
    let outside = base.with_settings(settings(json!({ "nodes": {
        "items": [ { "id": 1 }, with(film, 12) ],
        "links": [ pic(json!("input"), json!(1)), pic(json!(1), json!(12)), pic(json!(12), json!("output")) ] } })));
    let cancel = CancelToken::new();
    for stock in ["kodak_portra_400", "fujifilm_velvia_100"] {
        let node = inside.plan_node(2, Some(1)).expect("the film node");
        let tile = ym_core::film_tiles::film_tile_png(&r, &inside, node, stock, &cancel).unwrap();
        let hand = ym_core::film_tiles::film_tile_png(&r, &outside, 12, stock, &cancel).unwrap();
        assert_eq!(tile, hand, "{stock}");
    }
}

// ---- Ungroup ----------------------------------------------------------------------------------------------------------

/// The container of `with_container`, with a Linear mask on its last inner node (so that the Strength join has to read the
/// result as it is linked in and not through that mask).
fn with_masked_last(strength: f64) -> DevelopSettings {
    let mut doc = serde_json::to_value(with_container(strength, json!({}))).unwrap();
    let container = doc["nodes"]["items"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|n| n["id"] == json!(2))
        .unwrap();
    let last = container["graph"]["items"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|n| n["id"] == json!(3))
        .unwrap();
    last["masks"] = json!({ "items": [ { "kind": "radial", "mode": "add", "center": [0.4, 0.5], "radii": [0.3, 0.3], "feather": 0.3 } ] });
    last["note"] = json!("Only the middle.");
    settings(doc)
}

#[test]
fn ungroup_renders_bit_identically_at_every_strength() {
    let d = photo();
    let base = d.source();
    let r = renderer();
    for (name, make) in [
        ("plain", with_container as fn(f64, Value) -> DevelopSettings),
        ("masked last node", |s, _| with_masked_last(s)),
    ] {
        for strength in [1.0, 0.7, 0.0] {
            let before = with_container_of(name, make, strength);
            let un = before.ungrouped(2).expect("ungroups");
            assert!(un.settings.nodes.agent_grades.is_empty());
            same_pixels(
                &r,
                &base.with_settings(before.clone()),
                &base.with_settings(un.settings.clone()),
                &format!("{name} at {strength}"),
            );
            // The patch does it, and the patch between the two settings undoes it.
            let mut applied = before.clone();
            applied.apply_patch(&un.patch, None).expect("applies");
            assert_eq!(applied, un.settings, "{name} at {strength}");
            let mut back = applied.clone();
            back.apply_patch(
                &ym_core::settings::SettingsPatch::between(&applied, &before),
                None,
            )
            .expect("undoes");
            assert_eq!(back, before, "{name} at {strength}");
            // A Strength below 1 is a Layer "Strength" and a Parallel "Pass"; 1 is neither.
            assert_eq!(
                un.strength.is_some(),
                strength < 1.0,
                "{name} at {strength}"
            );
        }
    }
}

fn with_container_of(
    name: &str,
    make: fn(f64, Value) -> DevelopSettings,
    strength: f64,
) -> DevelopSettings {
    let _ = name;
    make(strength, json!({}))
}

#[test]
fn ungroup_makes_new_ids_keeps_names_and_notes_and_puts_a_layer_and_a_pass_for_strength() {
    let s = with_masked_last(0.7);
    let un = s.ungrouped(2).expect("ungroups");
    // Three inner nodes, the next free ids in the order of their places; the Pass, then the Strength layer.
    assert_eq!(un.ids.len(), 3);
    let ids: Vec<u32> = un.ids.values().copied().collect();
    assert!(ids.windows(2).all(|w| w[0] < w[1]));
    assert!(ids.iter().all(|i| *i > 2));
    let (layer, pass) = un.strength.expect("a layer and a pass");
    let g = &un.settings.nodes;
    let layer_node = g.mixers.get(&layer).expect("the layer");
    assert_eq!(layer_node.name(), "Strength");
    assert_eq!(g.mixers.get(&pass).expect("the pass").name(), "Pass");
    // The note of the last node and its mask went with it.
    let last = g.corrector(un.ids[&3]).expect("the last node");
    assert_eq!(last.note, "Only the middle.");
    assert_eq!(last.masks.items.len(), 1);
    // Nothing reads the container's id any more.
    assert!(g.links.iter().all(|l| {
        l.from.node != ym_core::settings::NodeId::Corrector(2)
            && l.to.node != ym_core::settings::NodeId::Corrector(2)
    }));
    // The photo's nodes are not touched: Main is where it was.
    assert_eq!(g.main, s.nodes.main);
}

#[test]
fn ungroup_refuses_what_is_not_a_container_and_what_would_be_too_many_nodes() {
    let plain = main_only();
    let err = plain.ungrouped(1).unwrap_err().to_string();
    assert_eq!(
        err,
        "Node 1 is not a Reference Grade, so there is nothing to ungroup."
    );
    let err = with_container(1.0, json!({}))
        .ungrouped(7)
        .unwrap_err()
        .to_string();
    assert!(err.contains("not a Reference Grade"), "{err}");
    // Main, 61 correctors and a container of three nodes make 63; ungrouped they are 61 + Main + 3 = 65.
    let mut items = vec![json!({ "id": 1 })];
    for id in 3..64 {
        items.push(json!({ "id": id, "kind": "corrector" }));
    }
    let mut inner = vec![json!({ "id": "input" })];
    inner.extend(inner_nodes(1));
    inner.push(json!({ "id": "output" }));
    items.push(json!({ "id": 2, "kind": "agent_grade", "graph": { "items": inner, "links": [
        pic(json!("input"), json!(1)), pic(json!(1), json!(2)), pic(json!(2), json!(3)), pic(json!(3), json!("output")) ] } }));
    let full = settings(json!({ "nodes": { "items": items, "links": [
        pic(json!("input"), json!(1)), pic(json!(1), json!(2)), pic(json!(2), json!("output")) ] } }));
    let err = full.ungrouped(2).unwrap_err().to_string();
    assert_eq!(err, "A photo can have up to 64 nodes.");
}
