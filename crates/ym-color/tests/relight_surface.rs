//! RL-05 (`docs/36-relight.md` sections 3.2 to 3.7 and 9, "Surface (CPU)"): the surface planes from a model's output, on the analytic
//! scenes of `ym_color::relight_scene` (a plane, a hemisphere, a ramp, a step, a groove and a head, each with its true normals and
//! places).

use ym_color::mask::PhotoFrame;
use ym_color::mask_raster::{Area, PlaneJob};
use ym_color::relight_scene::{AnalyticScene, FakeSurface, SCENE_F_TILDE};
use ym_color::relight_surface::{
    CODE_ZERO, FACE_BLEND_WEIGHT, FaceRaster, ModelOutput, PlaneView, SURFACE_RULES_VERSION,
    SurfaceError, SurfaceModel, SurfacePicture, SurfacePlanes, decode_rho, decode_signed,
    normal_of, surface_key_text,
};

fn planes_of(scene: AnalyticScene, w: usize, h: usize, scale: f64) -> (ModelOutput, SurfacePlanes) {
    let out = FakeSurface::new(scene, w.max(h), scale).output(w, h);
    let planes = SurfacePlanes::from_model(&out, None, 7).unwrap();
    (out, planes)
}

/// The scene's truth per pixel: the normal and `rho` against the lower median depth.
fn truth(scene: AnalyticScene, w: usize, h: usize) -> Vec<([f64; 3], f64)> {
    let u = w.max(h) as f64;
    let hits: Vec<_> = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f64, (i / w) as f64);
            scene
                .hit(
                    (x + 0.5 - w as f64 / 2.0) / u,
                    (y + 0.5 - h as f64 / 2.0) / u,
                )
                .unwrap()
        })
        .collect();
    let mut z: Vec<f64> = hits.iter().map(|h| h.depth).collect();
    z.sort_by(f64::total_cmp);
    let med = z[(z.len() - 1) / 2];
    hits.iter().map(|h| (h.normal, h.depth / med)).collect()
}

fn angle_deg(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees()
}

#[test]
fn a_plane_gives_the_flat_normal_and_rho_one_everywhere() {
    let (_, p) = planes_of(AnalyticScene::Plane, 96, 64, 3.7);
    assert!(p.nx.iter().chain(&p.ny).all(|&c| c == CODE_ZERO));
    assert!(p.rho.iter().all(|&c| c == CODE_ZERO));
    assert!(p.sky.iter().all(|&c| c == 0));
    let v = p.view();
    for i in [0, 100, 3000, 96 * 64 - 1] {
        assert_eq!(v.normal(i), [0.0, 0.0, 1.0]);
    }
    assert_eq!(p.valid, 96 * 64);
    assert!((p.f_tilde - SCENE_F_TILDE).abs() < 1e-6, "f~ {}", p.f_tilde);
}

#[test]
fn a_hemisphere_has_the_analytic_normals_and_places() {
    let (w, h) = (192, 128);
    let (_, p) = planes_of(AnalyticScene::Hemisphere, w, h, 3.7);
    let t = truth(AnalyticScene::Hemisphere, w, h);
    let (mut sum, mut worst, mut rho_worst) = (0.0_f64, 0.0_f64, 0.0_f64);
    let view = p.view();
    for (i, (n, rho)) in t.iter().enumerate() {
        let a = angle_deg(view.normal(i), *n);
        sum += a;
        worst = worst.max(a);
        rho_worst = rho_worst.max((decode_rho(p.rho[i]) / rho - 1.0).abs());
    }
    let mean = sum / t.len() as f64;
    eprintln!("hemisphere: mean {mean:.4} deg, worst {worst:.4} deg, rho worst {rho_worst:.2e}");
    assert!(mean < 0.5, "mean angular error {mean}");
    assert!(worst < 0.5, "worst angular error {worst}");
    // Half a code is 6.3e-5 relative, and the f32 points add a few 1e-7.
    assert!(rho_worst < 7e-5, "rho {rho_worst}");
}

#[test]
fn rho_is_one_at_the_median_and_the_unit_is_a_long_edge_at_that_distance() {
    // The wall is the median of a hemisphere on it (the hemisphere covers a small share of the picture).
    let (w, h) = (96, 64);
    let (_, p) = planes_of(AnalyticScene::Hemisphere, w, h, 3.7);
    let v = p.view();
    let wall = (0..w * h).filter(|&i| p.rho[i] == CODE_ZERO).count();
    assert!(
        wall > w * h / 2,
        "most of the picture is at the median distance"
    );
    for (x, y) in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)] {
        // A point at the median distance has (x, y) = (a, b) and z = -f~.
        let (a, b) = v.frame.place(x as f64, y as f64);
        let pt = v.place(x, y);
        assert_eq!(p.rho[y * w + x], CODE_ZERO);
        assert!((pt[0] - a).abs() < 1e-15 && (pt[1] - b).abs() < 1e-15);
        assert!((pt[2] + p.f_tilde).abs() < 1e-15);
    }
    // A nearer point is smaller in the unit: the top of the hemisphere is 1.7 against the wall at 2.
    let top = v.place(w / 2, h / 2);
    let (a, b) = v.frame.place((w / 2) as f64, (h / 2) as f64);
    let r = decode_rho(p.rho[(h / 2) * w + w / 2]);
    assert!((r - 0.85).abs() < 1e-3, "rho at the top {r}");
    assert!((top[0] - r * a).abs() < 1e-15 && (top[1] - r * b).abs() < 1e-15);
}

#[test]
fn the_models_metric_scale_cancels() {
    for scene in [
        AnalyticScene::Hemisphere,
        AnalyticScene::Head,
        AnalyticScene::Ramp,
    ] {
        let (_, a) = planes_of(scene, 96, 64, 1.0);
        let (_, b) = planes_of(scene, 96, 64, 41.3);
        for plane in 0..4 {
            let (pa, pb) = match plane {
                0 => (&a.nx, &b.nx),
                1 => (&a.ny, &b.ny),
                2 => (&a.rho, &b.rho),
                _ => (&a.sky, &b.sky),
            };
            let worst = pa
                .iter()
                .zip(pb)
                .map(|(x, y)| i64::from(*x).abs_diff(i64::from(*y)))
                .max()
                .unwrap();
            // f32 points of another scale round differently: a code, never more.
            assert!(worst <= 1, "{scene:?} plane {plane}: {worst} codes apart");
        }
        assert!((a.f_tilde - b.f_tilde).abs() < 1e-12);
    }
}

#[test]
fn a_ramp_keeps_its_constant_normal_and_a_running_rho() {
    let (w, h) = (96, 64);
    let (_, p) = planes_of(AnalyticScene::Ramp, w, h, 3.7);
    let t = truth(AnalyticScene::Ramp, w, h);
    let v = p.view();
    let worst = (0..w * h)
        .map(|i| angle_deg(v.normal(i), t[i].0))
        .fold(0.0, f64::max);
    assert!(worst < 0.01, "{worst}");
    let (top, bottom) = (decode_rho(p.rho[0]), decode_rho(p.rho[(h - 1) * w]));
    assert!(
        top > bottom,
        "the ramp runs toward the camera down the picture"
    );
}

#[test]
fn a_step_keeps_both_walls_flat_with_the_two_places() {
    let (w, h) = (96, 64);
    let (_, p) = planes_of(AnalyticScene::Step, w, h, 3.7);
    let v = p.view();
    assert_eq!(v.normal(5), [0.0, 0.0, 1.0]);
    assert_eq!(v.normal(w - 5), [0.0, 0.0, 1.0]);
    let (far, near) = (decode_rho(p.rho[5]), decode_rho(p.rho[w - 5]));
    // The lower median is the nearer wall's or the farther's by one pixel: the two walls are 2.4 and 1.6.
    let ratio = far / near;
    assert!((ratio - 1.5).abs() < 1e-3, "ratio {ratio}");
}

#[test]
fn the_sky_is_unlit_and_leaves_the_median_alone() {
    let (w, h) = (96, 64);
    let (mut out, base) = planes_of(AnalyticScene::Hemisphere, w, h, 3.7);
    // The top 16 rows are sky: the model's mask is 0 and its points and normals there are garbage.
    for i in 0..16 * w {
        out.mask[i] = 0.0;
        out.points[i] = [1e6, -1e6, 1e-3];
        out.normals[i] = [0.3, 0.3, 0.3];
    }
    let p = SurfacePlanes::from_model(&out, None, 7).unwrap();
    assert_eq!(p.valid, w * h - 16 * w);
    for i in 0..16 * w {
        assert_eq!(p.sky[i], 65535);
        assert_eq!(p.nx[i], CODE_ZERO);
        assert_eq!(p.ny[i], CODE_ZERO);
        assert_eq!(p.rho[i], CODE_ZERO);
        assert_eq!(p.view().normal(i), [0.0, 0.0, 1.0]);
        assert_eq!(p.view().sky_at(i), 1.0);
    }
    // The median is of the valid pixels, so the wall below is still at rho 1 (to a code: the median moved by a pixel).
    for i in 16 * w..h * w {
        assert_eq!(p.sky[i], 0);
        let d = i64::from(p.rho[i]).abs_diff(i64::from(base.rho[i]));
        assert!(d <= 1, "pixel {i}: {d} codes");
    }
    // A handle on the sky reads rho = 1, the median distance.
    let at_sky = p.view().handle([0.5, 0.05]);
    let (a, b) = p
        .view()
        .frame
        .place((0.5 * w as f64).floor(), (0.05 * h as f64).floor());
    assert_eq!(at_sky, [a, b, -p.f_tilde]);
}

#[test]
fn the_nearest_part_of_an_analytic_head_is_not_clipped() {
    // The mock-ups' finding 12: a 98 % rank flattened the forehead and the nose bridge. Here the normals come from the model and the
    // only normalised thing is the median depth, so the nearest pixels keep their normals and their places.
    let (w, h) = (192, 128);
    let (_, p) = planes_of(AnalyticScene::Head, w, h, 3.7);
    let t = truth(AnalyticScene::Head, w, h);
    let v = p.view();
    let mut order: Vec<usize> = (0..w * h).collect();
    order.sort_by(|&a, &b| t[a].1.total_cmp(&t[b].1));
    let nearest = &order[..(w * h) / 50]; // the nearest 2 %
    let mut worst_angle = 0.0_f64;
    let mut worst_rho = 0.0_f64;
    let mut distinct = std::collections::BTreeSet::new();
    for &i in nearest {
        worst_angle = worst_angle.max(angle_deg(v.normal(i), t[i].0));
        worst_rho = worst_rho.max((decode_rho(p.rho[i]) / t[i].1 - 1.0).abs());
        distinct.insert(p.rho[i]);
    }
    eprintln!(
        "head, nearest 2 %: worst angle {worst_angle:.4} deg, rho worst {worst_rho:.2e}, {} distinct rho codes",
        distinct.len()
    );
    assert!(worst_angle < 0.5);
    assert!(worst_rho < 7e-5);
    // Not one height: the nearest 2 % cover many codes, and the nose is nearer than the forehead.
    assert!(distinct.len() > 20, "{} codes", distinct.len());
    // The nose bridge faces forward and sideways on its sides: normals are not all (0, 0, 1) there.
    let tilted = nearest
        .iter()
        .filter(|&&i| angle_deg(v.normal(i), [0.0, 0.0, 1.0]) > 5.0)
        .count();
    assert!(
        tilted > 0,
        "the nearest part has surface normals, not a flat top"
    );
    // The model's grid values stay inside the code range: nothing is held at an end.
    assert!(p.rho.iter().all(|&c| c > 1 && c < 65535));
}

#[test]
fn the_planes_are_the_same_on_any_thread_count_and_on_a_second_run() {
    let out = FakeSurface::new(AnalyticScene::Head, 192, 3.7).output(192, 128);
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| SurfacePlanes::from_model(&out, None, 7).unwrap())
    };
    let one = run(1);
    for t in [1, 3, 4, 8] {
        assert_eq!(one, run(t), "{t} threads");
    }
}

#[test]
fn no_nan_and_a_plane_for_any_odd_map() {
    let (w, h) = (24, 16);
    let base = FakeSurface::new(AnalyticScene::Hemisphere, 24, 1.0).output(w, h);
    // A flat map and a one-value map.
    let mut flat = base.clone();
    for p in &mut flat.points {
        p[2] = 5.0;
    }
    let f = SurfacePlanes::from_model(&flat, None, 1).unwrap();
    assert!(f.rho.iter().all(|&c| c == CODE_ZERO));
    // No valid pixel at all.
    let mut none = base.clone();
    none.mask.fill(0.0);
    let n = SurfacePlanes::from_model(&none, None, 1).unwrap();
    assert_eq!(n.valid, 0);
    assert!(n.sky.iter().all(|&c| c == 65535));
    assert_eq!(n.median_depth, 1.0);
    // Huge, negative, zero, NaN and infinite values.
    let mut odd = base.clone();
    let specials = [
        [1e30_f32, 1e30, 1e30],
        [-1.0, -1.0, -1.0],
        [0.0, 0.0, 0.0],
        [f32::NAN, 0.0, 1.0],
        [f32::INFINITY, 0.0, 1.0],
        [1e-30, 1e-30, 1e-30],
        [3e38, -3e38, 3e38],
    ];
    for (i, s) in specials.iter().enumerate() {
        odd.normals[i] = *s;
        odd.points[w + i] = *s;
        odd.points[2 * w + i][2] = s[0];
    }
    let o = SurfacePlanes::from_model(&odd, None, 1).unwrap();
    let v = o.view();
    for i in 0..w * h {
        let n = v.normal(i);
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!(
            n.iter().all(|c| c.is_finite()) && (len - 1.0).abs() < 1e-12,
            "pixel {i}: {n:?}"
        );
        assert!(n[2] >= 0.0);
        assert!(decode_rho(o.rho[i]).is_finite());
    }
    // A normal that points away from the camera is held square to it.
    let mut back = base;
    back.normals[3] = [0.6, 0.0, 0.8];
    let b = SurfacePlanes::from_model(&back, None, 1).unwrap();
    let n = b.view().normal(3);
    assert!(n[2].abs() < 1e-12 && (n[0] - 1.0).abs() < 1e-4, "{n:?}");
}

#[test]
fn output_that_cannot_be_read_is_refused_with_its_text() {
    let mut out = FakeSurface::new(AnalyticScene::Plane, 16, 1.0).output(16, 8);
    out.mask.pop();
    assert!(matches!(
        SurfacePlanes::from_model(&out, None, 1),
        Err(SurfaceError::BadGrid { .. })
    ));
    let mut out = FakeSurface::new(AnalyticScene::Plane, 16, 1.0).output(16, 8);
    out.focal_px = f64::NAN;
    let e = SurfacePlanes::from_model(&out, None, 1).unwrap_err();
    assert_eq!(e, SurfaceError::BadIntrinsics);
    assert!(e.to_string().contains("focal length"));
    let ok = FakeSurface::new(AnalyticScene::Plane, 16, 1.0).output(16, 8);
    let faces = FaceRaster {
        width: 3,
        height: 3,
        normal: vec![[0.0; 3]; 9],
        skin: vec![0.0; 9],
        part: vec![0.0; 9],
    };
    assert!(matches!(
        SurfacePlanes::from_model(&ok, Some(&faces), 1),
        Err(SurfaceError::BadFaces { .. })
    ));
}

#[test]
fn the_face_prior_blends_toward_the_mesh_by_half_the_skin_and_weight_zero_leaves_the_normals() {
    let (w, h) = (24, 16);
    let out = FakeSurface::new(AnalyticScene::Plane, 24, 1.0).output(w, h);
    // The mesh says the surface faces right (x = 1, z = 0) on skin 1, and nothing in the left half.
    let mut faces = FaceRaster {
        width: w,
        height: h,
        normal: vec![[1.0, 0.0, 0.0]; w * h],
        skin: vec![1.0; w * h],
        part: vec![0.0; w * h],
    };
    for y in 0..h {
        for x in 0..w / 2 {
            faces.skin[y * w + x] = 0.0;
            faces.normal[y * w + x] = [0.0; 3];
        }
    }
    let p = SurfacePlanes::from_model(&out, Some(&faces), 1).unwrap();
    let plain = SurfacePlanes::from_model(&out, None, 1).unwrap();
    let v = p.view();
    for y in 0..h {
        for x in 0..w / 2 {
            assert_eq!(
                p.nx[y * w + x],
                plain.nx[y * w + x],
                "no skin: the model's normal stays"
            );
        }
        let n = v.normal(y * w + w - 1);
        let want = {
            let b = [FACE_BLEND_WEIGHT, 0.0, 1.0 - FACE_BLEND_WEIGHT];
            let l = (b[0] * b[0] + b[2] * b[2]).sqrt();
            [b[0] / l, 0.0, b[2] / l]
        };
        assert!(angle_deg(n, want) < 0.01, "{n:?} against {want:?}");
    }
    // Weight 0 (the skin mask 0 everywhere) leaves every code as it was.
    faces.skin.fill(0.0);
    let zero = SurfacePlanes::from_model(&out, Some(&faces), 1).unwrap();
    assert_eq!(zero, plain);
}

#[test]
fn eyes_and_mouth_keep_a_fifth_of_the_light_through_the_sky_plane_and_the_normals_stay() {
    let (w, h) = (24, 16);
    let out = FakeSurface::new(AnalyticScene::Plane, 24, 1.0).output(w, h);
    let plain = SurfacePlanes::from_model(&out, None, 1).unwrap();
    let mut faces = FaceRaster {
        width: w,
        height: h,
        normal: vec![[0.0; 3]; w * h],
        skin: vec![0.0; w * h],
        part: vec![0.0; w * h],
    };
    // An eye of share 1, a soft edge of 0.5, and the rest 0.
    faces.part[4 * w + 4] = 1.0;
    faces.part[4 * w + 5] = 0.5;
    let p = SurfacePlanes::from_model(&out, Some(&faces), 1).unwrap();
    let v = p.view();
    // The light map multiplies by `1 - sky`: the share the light keeps is 0.2 and 0.6.
    assert!(((1.0 - v.sky_at(4 * w + 4)) - 0.2).abs() < 1e-4);
    assert!(((1.0 - v.sky_at(4 * w + 5)) - 0.6).abs() < 1e-4);
    // It is a surface still: not sky for the geometry, and its normal and place are the model's.
    assert!(!v.is_sky(4 * w + 4));
    assert_eq!(
        (p.nx[4 * w + 4], p.ny[4 * w + 4]),
        (plain.nx[4 * w + 4], plain.ny[4 * w + 4])
    );
    assert_eq!(p.rho, plain.rho);
    // Everywhere else the planes are the model's, bit for bit.
    for i in 0..w * h {
        if i != 4 * w + 4 && i != 4 * w + 5 {
            assert_eq!(p.sky[i], plain.sky[i]);
        }
    }
    // Weight 0 of the blend (no skin) keeps the reduction and leaves the normals.
    assert_eq!((&p.nx, &p.ny), (&plain.nx, &plain.ny));
    // A real sky stays sky whatever the part says.
    let mut sky = out.clone();
    sky.mask[10 * w + 10] = 0.0;
    faces.part[10 * w + 10] = 1.0;
    let q = SurfacePlanes::from_model(&sky, Some(&faces), 1).unwrap();
    assert_eq!(q.sky[10 * w + 10], 65535);
    assert!(q.view().is_sky(10 * w + 10));
}

#[test]
fn a_face_raster_that_covers_nothing_is_the_models_planes_bit_for_bit() {
    let (w, h) = (24, 16);
    for scene in [AnalyticScene::Head, AnalyticScene::Plane] {
        let out = FakeSurface::new(scene, 24, 1.0).output(w, h);
        let plain = SurfacePlanes::from_model(&out, None, 1).unwrap();
        let none = FaceRaster {
            width: w,
            height: h,
            normal: vec![[0.0; 3]; w * h],
            skin: vec![0.0; w * h],
            part: vec![0.0; w * h],
        };
        assert_eq!(
            SurfacePlanes::from_model(&out, Some(&none), 1).unwrap(),
            plain
        );
    }
}

#[test]
fn the_fake_model_is_a_surface_model_and_the_environment_names_it() {
    let m = <dyn SurfaceModel>::fake(AnalyticScene::Head, 96);
    assert_eq!(m.weights_id(), "fake:head:96");
    let rgb = vec![0u8; 30 * 20 * 3];
    let pic = SurfacePicture {
        width: 30,
        height: 20,
        rgb: &rgb,
    };
    let out = m.run(&pic, &|| false).unwrap();
    assert_eq!(
        (out.width, out.height),
        (96, 64),
        "the picture's aspect, the long side as given"
    );
    assert_eq!(m.run(&pic, &|| true).unwrap_err(), SurfaceError::Cancelled);
    // The text of the key names the weights and the rules.
    let k = surface_key_text("photo", None, &m.weights_id());
    assert!(k.contains("fake:head:96") && k.ends_with(&format!("r{SURFACE_RULES_VERSION}")));
}

#[test]
fn the_refined_planes_keep_nz_positive_and_unit_length_and_are_the_same_on_any_run() {
    let (w, h) = (192, 128);
    let (_, p) = planes_of(AnalyticScene::Head, w, h, 3.7);
    let set = p.raster_set(None);
    assert_eq!(set.rows.len(), 4);
    let u_px = w as f64;
    // The fixed 0.5: a radius of 0.4 % of the long edge, rounded to whole pixels, and eps 10^-3.5.
    let steps = set.steps(u_px);
    let g = steps[0].guided.unwrap();
    assert_eq!(g.radius, (0.5 * 0.008 * u_px).round() as usize);
    assert!((g.eps - 10f64.powf(-3.5)).abs() < 1e-12);
    // The Input's luma as the guide: a picture with edges where the head is.
    let t = truth(AnalyticScene::Head, w, h);
    let guide: Vec<f64> = t
        .iter()
        .map(|(n, rho)| (0.5 * rho + 0.3 * n[2]).clamp(0.0, 1.0))
        .collect();
    let pos = |x: usize, y: usize| Some([(x as f64 + 0.5) / w as f64, (y as f64 + 0.5) / h as f64]);
    let whole = Area::whole(w, h);
    let job = PlaneJob {
        photo: PhotoFrame::new(w as f64, h as f64, 1.0),
        grown: whole,
        frame: whole,
        window: whole,
        position: &pos,
        guide: Some(&guide),
    };
    let refined = set.planes(&job);
    assert_eq!(set.planes(&job), refined, "a second run is the same bytes");
    let v = PlaneView::of_refined(&refined, p.f_tilde, p.view().frame);
    let mut worst_angle = 0.0_f64;
    for (i, (truth_n, _)) in t.iter().enumerate() {
        let n = v.normal(i);
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!(n[2] >= 0.0 && (len - 1.0).abs() < 1e-12, "pixel {i}: {n:?}");
        worst_angle = worst_angle.max(angle_deg(n, *truth_n));
    }
    // The guided filter moves the normals only where the guide asks it to; on this scene it stays close.
    eprintln!("refined head: worst angle against the truth {worst_angle:.2} deg");
    assert!(worst_angle < 45.0);
    let mean: f64 = (0..w * h)
        .map(|i| angle_deg(v.normal(i), t[i].0))
        .sum::<f64>()
        / (w * h) as f64;
    assert!(mean < 1.0, "mean angular error after the filter {mean}");
    // The same planes in a tile with the halo equal the whole frame (the raster pass's own gate).
    let halo = set.halo(u_px);
    assert!(halo > 0 && halo < 8);
    let window = Area {
        x: 40,
        y: 30,
        w: 97,
        h: 60,
    };
    let grown = window.grown(halo, &whole);
    let gw = grown.w;
    let sub_guide: Vec<f64> = (0..grown.h)
        .flat_map(|y| (0..gw).map(move |x| (x, y)))
        .map(|(x, y)| guide[(y + grown.y as usize) * w + x + grown.x as usize])
        .collect();
    let pos_g =
        |x: usize, y: usize| pos((x as i64 + grown.x) as usize, (y as i64 + grown.y) as usize);
    let tile = set.planes(&PlaneJob {
        photo: PhotoFrame::new(w as f64, h as f64, 1.0),
        grown,
        frame: whole,
        window,
        position: &pos_g,
        guide: Some(&sub_guide),
    });
    for (plane, full) in tile.planes.iter().zip(&refined.planes) {
        for y in 0..window.h {
            for x in 0..window.w {
                let f = full[(y + window.y as usize) * w + x + window.x as usize];
                assert_eq!(
                    plane[y * window.w + x],
                    f,
                    "tile equals frame at ({x}, {y})"
                );
            }
        }
    }
    let _ = (decode_signed(0), normal_of(0, 0));
}

/// RL-16b: `rho_at` is what the page draws Reach and the beam at: 1 on a plane at the median, the walls' ratio on a step, none on
/// the sky, and the code's own range at the ends.
#[test]
fn rho_at_answers_the_surface_under_a_handle_and_none_for_the_sky() {
    let (w, h) = (96, 64);
    let (_, plane) = planes_of(AnalyticScene::Plane, w, h, 3.7);
    let at = plane.view().rho_at([0.5, 0.5]).expect("a surface");
    assert!((at - 1.0).abs() < 1e-3, "rho {at} at the median");
    // A step: the right wall is 1.6 and the left 2.4, the ratio 1.5 as above; the median is one of the two.
    let (_, step) = planes_of(AnalyticScene::Step, w, h, 3.7);
    let (far, near) = (
        step.view().rho_at([0.1, 0.5]).unwrap(),
        step.view().rho_at([0.9, 0.5]).unwrap(),
    );
    assert!(near < far, "near {near} far {far}");
    assert!((far / near - 1.5).abs() < 1e-3);
    assert!(
        [near, far].iter().any(|r| (r - 1.0).abs() < 1e-3),
        "one wall is the median"
    );
    // The rho the page reads is the rho the light reads: the place of the handle is `rho (a, b, -f)`.
    let p = step.view().handle([0.9, 0.5]);
    assert!((-p[2] / step.f_tilde - near).abs() < 1e-9);
    // The sky: none, and a share outside the frame is held to its edge.
    let (mut out, _) = planes_of(AnalyticScene::Plane, w, h, 3.7);
    for i in 0..16 * w {
        out.mask[i] = 0.0;
    }
    let skyed = SurfacePlanes::from_model(&out, None, 7).unwrap();
    assert_eq!(skyed.view().rho_at([0.5, 0.05]), None);
    assert!(skyed.view().rho_at([0.5, 0.9]).is_some());
    assert_eq!(skyed.view().rho_at([-3.0, -3.0]), None);
    assert!(skyed.view().rho_at([9.0, 9.0]).is_some());
}
