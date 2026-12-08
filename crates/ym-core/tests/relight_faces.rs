//! The face prior of the Relight node (`docs/36-relight.md` section 3.4, task RL-11): the mesh blended into the skin's normals, the
//! eyes and the inside of the mouth given a fifth of the light, the faces found once with the surface, no error without the face
//! models. On analytic surfaces and the mock face (`ym_retouch::mock`), so no weights are needed.
mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use common::*;
use serde_json::{Value, json};
use ym_color::relight_scene::AnalyticScene;
use ym_color::relight_surface::{SurfaceModel, SurfacePlanes};
use ym_core::pipeline::{
    FaceModel, FakeFace, FrameOptions, NeutralOnly, PhotoSource, RenderOptions, Renderer,
    SurfaceEngine, ViewportRect, ViewportState,
};
use ym_core::settings::{DevelopSettings, ExposureSetting};
use ym_gpu::queue::CancelToken;

const MODEL: &str = "ILCE-7RM4";

/// One face in the middle-left of the picture; counts the finder's runs.
fn faces(runs: Arc<AtomicUsize>) -> Arc<FaceModel> {
    FaceModel::fake(
        "relight",
        24,
        Arc::new(move |_, _, _| {
            runs.fetch_add(1, Ordering::SeqCst);
            vec![FakeFace {
                x: 0.15,
                y: 0.2,
                width: 0.4,
                height: 0.6,
                score: 0.9,
            }]
        }),
    )
}

fn renderer(face: Option<Arc<FaceModel>>, threads: usize) -> Renderer {
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            surface_model: Some(SurfaceEngine::fake(<dyn SurfaceModel>::fake(
                AnalyticScene::Hemisphere,
                96,
            ))),
            face_model: face,
            data_root: Some(data_root()),
            threads,
            gpu: None,
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

fn photo() -> Developed {
    let scene = Scene::new(
        640,
        420,
        light("sony-ilce-7rm4", 4800.0),
        Layout::Patchwork,
        0.5,
    )
    .noise(2e-4, 2e-6)
    .seed(5);
    Developed::new(&scene, MODEL)
}

fn graph(node: Value) -> DevelopSettings {
    let doc = json!({ "nodes": { "items": [ { "id": 1 }, node ], "links": [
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

fn node(ev: f64) -> Value {
    json!({ "id": 2, "kind": "relight", "pos": [1.0, 0.0], "trim": { "exposure_ev": ev },
        "light": { "type": "fill", "softness": 25,
            "directional": { "azimuth_deg": 300, "elevation_deg": 40 },
            "fill": { "azimuth_deg": 20, "elevation_deg": 10, "spread": 20, "occlusion": 60, "radius": 30 } } })
}

fn source(d: &Developed) -> PhotoSource {
    d.source().with_settings(graph(node(1.0)))
}

fn planes(r: &Renderer, src: &PhotoSource) -> Arc<SurfacePlanes> {
    r.surface_planes(src, &CancelToken::new())
        .expect("a surface")
}

fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(60);
    while !done() {
        assert!(Instant::now() < end, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn frame(r: &Renderer, src: &PhotoSource) -> Vec<u8> {
    r.viewport_frame(
        src,
        &ViewportState::new(ViewportRect::cell(240.0, 240.0, 1.0)),
        &FrameOptions::default(),
        &CancelToken::new(),
    )
    .expect("frame")
    .rgba
}

/// The mock face changes the planes inside its skin and eyes, and nowhere else: the model's planes are kept bit for bit outside.
#[test]
fn the_prior_changes_the_planes_inside_the_face_and_nowhere_else() {
    let d = photo();
    let src = source(&d);
    let with = planes(&renderer(Some(faces(Arc::default())), 3), &src);
    let without = planes(&renderer(None, 3), &src);
    assert_eq!((with.width, with.height), (without.width, without.height));
    let (w, h) = (with.width, with.height);
    let (mut changed_n, mut dimmed) = (0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let (fx, fy) = ((x as f64 + 0.5) / w as f64, (y as f64 + 0.5) / h as f64);
            // The mock skin is the ellipse in the box (0.15, 0.2, 0.4, 0.6); a margin for the feather.
            let (ex, ey) = ((fx - 0.35) / 0.2, (fy - 0.5) / 0.3);
            if ex * ex + ey * ey > 1.15 * 1.15 {
                assert_eq!(
                    (with.nx[i], with.ny[i], with.sky[i], with.rho[i]),
                    (without.nx[i], without.ny[i], without.sky[i], without.rho[i]),
                    "outside the face at ({x}, {y})"
                );
            }
            changed_n += usize::from((with.nx[i], with.ny[i]) != (without.nx[i], without.ny[i]));
            dimmed += usize::from(with.sky[i] > 0 && with.sky[i] < 65535);
        }
    }
    assert!(changed_n > 20, "the mesh moved {changed_n} normals");
    assert!(
        dimmed > 3,
        "the eyes and the mouth were dimmed on {dimmed} pixels"
    );
    assert_eq!(with.rho, without.rho, "the places are the model's");
}

/// Models missing: no error, the surface is the model's alone, and the node still renders.
#[test]
fn without_the_face_models_the_surface_is_the_models_alone_and_the_node_renders() {
    let d = photo();
    let r = renderer(None, 3);
    let src = source(&d);
    let plain = d.source().with_settings(graph(node(0.0)));
    let lit = {
        let _ = frame(&r, &src);
        wait_until("the surface", || {
            !r.surface_worker_alive(src.id) && r.surface_ready(&src)
        });
        frame(&r, &src)
    };
    assert_ne!(lit, frame(&r, &plain), "the node did not light the photo");
    assert_eq!(r.surface_faces_found(src.id), None);
    assert_eq!(r.surface_face_runs(src.id), 0);
    let p = planes(&r, &src);
    assert!(p.sky.iter().all(|&c| c == 0), "no prior, no dimming");
}

/// A photo with no face in it: the same planes as a copy without the face models (the key differs, the bits do not).
#[test]
fn a_photo_with_no_face_is_the_models_planes_bit_for_bit() {
    let d = photo();
    let src = source(&d);
    let none = FaceModel::fake("none", 24, Arc::new(|_, _, _| Vec::new()));
    let with = planes(&renderer(Some(none), 3), &src);
    let without = planes(&renderer(None, 3), &src);
    assert_eq!(
        (&with.nx, &with.ny, &with.rho, &with.sky),
        (&without.nx, &without.ny, &without.rho, &without.sky)
    );
}

/// Analysis once: the finder and the prior run once for the photo across light drags, trims, Radius changes and the Input's exposure.
#[test]
fn the_faces_are_found_once_across_light_trim_radius_and_exposure() {
    let d = photo();
    let finder = Arc::new(AtomicUsize::new(0));
    let r = renderer(Some(faces(Arc::clone(&finder))), 3);
    let id = d.id;
    r.navigate(id);
    let mut cur = source(&d);
    let _ = frame(&r, &cur);
    wait_until("the surface", || {
        !r.surface_worker_alive(id) && r.surface_ready(&cur)
    });
    assert_eq!(
        (
            r.surface_face_runs(id),
            r.surface_faces_found(id),
            finder.load(Ordering::SeqCst)
        ),
        (1, Some(1), 1)
    );
    for step in 0..6 {
        let mut s = cur.settings.clone();
        {
            let n = s.nodes.relight_mut(2).expect("node 2");
            match step % 3 {
                0 => n.light.fill.azimuth_deg = 30.0 + f64::from(step) * 7.0,
                1 => n.trim.exposure_ev = 0.2 + f64::from(step) * 0.1,
                _ => n.light.fill.radius = 20.0 + f64::from(step) * 5.0,
            }
        }
        cur = cur.with_settings(s);
        let _ = frame(&r, &cur);
    }
    for ev in [-1.0, 0.5] {
        let mut s = cur.settings.clone();
        s.input_mut().exposure = ExposureSetting::manual_ev(ev);
        let _ = frame(&r, &cur.with_settings(s));
    }
    std::thread::sleep(Duration::from_millis(400));
    wait_until("the worker", || !r.surface_worker_alive(id));
    assert_eq!(
        (
            r.surface_networks(id),
            r.surface_face_runs(id),
            finder.load(Ordering::SeqCst)
        ),
        (1, 1, 1),
        "a light, a trim, the Radius or the Input's exposure ran the faces again"
    );
}

/// The same planes on 1, 3 and 4 threads.
#[test]
fn the_planes_are_the_same_bits_on_one_three_and_four_threads() {
    let d = photo();
    let src = source(&d);
    let one = planes(&renderer(Some(faces(Arc::default())), 1), &src);
    for threads in [3, 4] {
        let again = planes(&renderer(Some(faces(Arc::default())), threads), &src);
        assert_eq!(*one, *again, "{threads} threads");
    }
}
