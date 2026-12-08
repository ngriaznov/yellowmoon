//! RL-08 (`docs/36-relight.md` sections 4.5, 7 and 9: "Device parity"): the Relight node's light-map kernel
//! (`shaders/relight.wgsl`, `kernels::relight`) against its CPU twin (`cpu::relight::light_plane`, the oracle
//! `ym_color::relight::LightMap::at` in f64), and the picture after the node in the colour kernel against the CPU chain.
//!
//! What is asserted (the bounds are the spec's; the measured numbers are printed and written into `docs/STATUS.md`):
//!
//! | Case | Asserted |
//! |---|---|
//! | the `L` plane of Directional lights (azimuths, elevations, Softness 0 to 100) on a hemisphere, a plane, a ramp and random codes (normals outside the unit circle included), with a sky plane, windows of 97, 160 and 256 px | max `abs(gpu - cpu)` at most [`L_BOUND`] (1e-5) |
//! | a surface facing the light with Softness 0, one facing away, and the sky | `L` exactly 1, exactly 0, exactly 0 (K8) |
//! | the picture after the node (C10, LogC4), with and without a raster mask, windows of 97, 160 and 256 px | at most [`LOGC4_GATE`] (2e-4) from the CPU chain, over codes up to [`SANE_CODE`] |
//! | a node whose `L` is 1 everywhere | bit for bit a corrector with the same trims and grade, on the device |
//! | the sky (`L` = 0) and a mask of 0 | bit for bit the input's picture, on the device |
//! | bands of rows (the plan buffer cut to 7 rows) | bit for bit the whole window |
//! | the `L` plane of Fill lights (directions, Spread 0 to 100, Occlusion 0 to 100) on a hemisphere, a plane, a ramp, a groove and random codes, with the visibility plane `v`, windows of 97, 160 and 256 px | at most [`L_BOUND`] (1e-5) from the twin |
//! | the picture after a Fill node, with Occlusion 0, 60 and 100, the CPU on 1, 3 and 4 threads | at most [`LOGC4_GATE`] (2e-4) |
//! | `v` and the light | the device's `L(o = 1) / L(o = 0)` is `v` for any light, so `v` does not move with the light; Directional ignores a `v` row |
//! | the `L` plane of Point lights (places inside and outside the window and the frame, Heights 0 to 100, Reaches 1 to 100, Softness 0 to 100) on a hemisphere and a plane, whole and cut to a window of a larger photo, windows of 97, 160 and 256 px | max `abs(gpu - cpu)` at most [`L_BOUND`] (1e-5), and within [`NEAR_BOUND`] (1e-3) of a Height 0 light closer than [`R_FLOOR`] |
//! | the `L` plane of Spot lights (the same, Beam angles 10 to 120, Beam edge 0 to 100, targets in and out of the frame) | as Point |
//! | a Point or Spot light with a source that has no position planes | `L` exactly 0 (the CPU's frame with no photo map) |
//! | the picture after a Point or Spot node (C10, LogC4), windows of 97, 160 and 256 px, with and without a raster mask | at most [`LOGC4_GATE`] (2e-4) from the CPU chain |
//! | Show surface map (RL-17) of the analytic scenes: the mask stop's colour `(n + 1) / 2` | the CPU chain within [`VIEW_TRUTH`] (1e-4) of the scene's true normals; the device at most [`L_BOUND`] (1e-5) from the CPU chain; the same whatever the light is |
//! | Show light (RL-17) of Directional, Fill (with occlusion), Point and Spot lights, with a raster mask, a node at its identity | the CPU chain is `m L` of the twin to [`VIEW_TRUTH`]; the device at most [`L_BOUND`] from the CPU chain |
//!
//! The device is the lavapipe software Vulkan adapter in CI (`WGPU_BACKEND=vulkan`, `YM_REQUIRE_GPU=1`); the Metal runners run the same
//! file (`mac-gpu.yml`).

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use common::chains;
use common::exact::assert_bit_equal;
use common::{Rng, gpus};
use ym_color::display::{
    ChainParams, ColorChain, Frame, Layout, MainNode, NodeParams, NodeSet, OutputTarget,
    RelightShow, RelightStep, Trim, View,
};
use ym_color::grade::GradeParams;
use ym_color::mask::{MaskKind, MaskRow, NodeMasks, PhotoFrame, PhotoMap};
use ym_color::mask_raster::CpuPlanes;
use ym_color::plan::{MAIN_NODE, PictureSource, PlanGraph, PlanNode, Stop as PlanStop, compile};
use ym_color::relight::{Directional, Fill, Light, LightMap, Point, Spot};
use ym_color::relight_occlusion::visibility;
use ym_color::relight_scene::{AnalyticScene, FakeSurface};
use ym_color::relight_surface::{Frame as SurfaceFrame, PlaneView, SurfacePlanes};
use ym_gpu::cpu::RgbImage;
use ym_gpu::cpu::relight::{PlacedPlanes, light_plane, light_plane_placed, light_plane_vis};
use ym_gpu::image::GpuImage;
use ym_gpu::kernels::PixelData;
use ym_gpu::kernels::color::{ColorOutput, NodeStop, PreparedChain, Stop};
use ym_gpu::kernels::mask_raster::RasterPlanes;
use ym_gpu::kernels::relight::{
    LightKernel, SurfaceRows, light_plane_host, light_plane_host_at, light_plane_host_vis,
};
use ym_gpu::queue::{JobSpec, Priority};
use ym_gpu::stream::PassList;

/// The `L` plane's bound against the CPU's, absolute (`docs/36` section 4.5, *starting*).
const L_BOUND: f64 = 1e-5;
/// The corrector's gate in LogC4 (`docs/13`, `docs/17` C10).
const LOGC4_GATE: f64 = 2e-4;
/// Codes up to this size are held to the absolute gate (as `gpu_nodes.rs`).
const SANE_CODE: f64 = 20.0;

const SIZES: [usize; 3] = [97, 160, 256];
const ROWS: SurfaceRows = SurfaceRows {
    nx: 0,
    ny: 1,
    rho: 2,
    sky: 3,
};

// ---- the surfaces -----------------------------------------------------------------------------------------

/// The planes `[nx, ny, rho, sky]` of an analytic scene on a `w x h` grid, with a sky of 1 on the left sixth and a soft sky of about
/// a half along the bottom eighth.
fn scene_planes(scene: AnalyticScene, w: usize, h: usize) -> Vec<Vec<u16>> {
    let p = scene_surface(scene, w, h);
    vec![p.nx, p.ny, p.rho, p.sky]
}

/// [`scene_planes`] with the focal length, as the surface the grid holds.
fn scene_surface(scene: AnalyticScene, w: usize, h: usize) -> SurfacePlanes {
    let out = FakeSurface::new(scene, w.max(h), 3.7).output(w, h);
    let mut p = SurfacePlanes::from_model(&out, None, 1).expect("planes");
    let mut sky = p.sky.clone();
    for y in 0..h {
        for x in 0..w {
            if x < w / 6 {
                sky[y * w + x] = 65535;
            } else if y >= h - h / 8 {
                sky[y * w + x] = 30000 + (x % 7) as u16 * 1000;
            }
        }
    }
    p.sky = sky;
    p
}

/// Planes of random codes: every `nx` and `ny` in the full range (so a pair outside the unit circle is common), `rho` anything, the
/// sky 0 mostly with runs of 65535 and a few in between.
fn random_planes(w: usize, h: usize, seed: u64) -> Vec<Vec<u16>> {
    let mut rng = Rng(seed);
    let n = w * h;
    let code = |rng: &mut Rng| (rng.next_u64() >> 48) as u16;
    let nx: Vec<u16> = (0..n).map(|_| code(&mut rng)).collect();
    let ny: Vec<u16> = (0..n).map(|_| code(&mut rng)).collect();
    let rho: Vec<u16> = (0..n).map(|_| code(&mut rng)).collect();
    let sky: Vec<u16> = (0..n)
        .map(|i| match rng.next_u64() % 10 {
            0 => 65535,
            1 => code(&mut rng),
            _ if i % 97 < 5 => 65535,
            _ => 0,
        })
        .collect();
    vec![nx, ny, rho, sky]
}

fn directional(azimuth_deg: f64, elevation_deg: f64, softness: f64) -> Light {
    Light::Directional(Directional {
        azimuth_deg,
        elevation_deg,
        softness,
    })
}

/// The light map of a Directional light (it reads no surface point, so no view is needed).
fn map_of(light: &Light) -> LightMap {
    LightMap::from_handles(light, [0.0; 3], [0.0; 3])
}

/// Every Directional light of the grid the parity runs over.
fn lights() -> Vec<Light> {
    let mut out = Vec::new();
    for az in [0.0, 45.0, 137.5, 315.0] {
        for el in [0.0, 20.0, 45.0, 90.0] {
            for softness in [0.0, 20.0, 50.0, 100.0] {
                out.push(directional(az, el, softness));
            }
        }
    }
    out
}

// ---- the L plane ---------------------------------------------------------------------------------------------

/// The worst absolute difference between the device's `L` and the twin's over every light of [`lights`], and the light it was at.
fn measure_l(dev: &common::TestGpu, planes: &[Vec<u16>], w: usize, h: usize) -> (f64, Light) {
    let (codes, all) = (planes.to_vec(), lights());
    dev.gpu
        .run(JobSpec::new(Priority::Viewport), move |ctx, _| {
            let raster = RasterPlanes::from_codes(ctx, w, h, &codes)?;
            let mut worst = (0.0f64, all[0]);
            for light in &all {
                let map = map_of(light);
                let kernel = LightKernel::of(&map).expect("a Directional kernel");
                let device = light_plane_host(ctx, &raster, ROWS, &kernel)?;
                let twin = light_plane(&map, &codes[0], &codes[1], &codes[3]);
                assert_eq!(device.len(), twin.len());
                for (g, c) in device.iter().zip(&twin) {
                    assert!(
                        g.is_finite() && (0.0..=1.0).contains(g),
                        "L is {g} for {light:?}"
                    );
                    let d = (f64::from(*g) - c).abs();
                    if d > worst.0 {
                        worst = (d, *light);
                    }
                }
            }
            Ok(worst)
        })
        .expect("GPU light map")
}

#[test]
fn the_l_plane_is_within_1e_5_of_the_cpu_twin() {
    let mut overall = 0.0f64;
    for dev in gpus() {
        for size in SIZES {
            // Odd and even widths and a window that is not square: two codes share a word, and a band starts mid-plane.
            let (w, h) = (size, size * 3 / 4 + 1);
            let cases: Vec<(&str, Vec<Vec<u16>>)> = vec![
                ("hemisphere", scene_planes(AnalyticScene::Hemisphere, w, h)),
                ("plane", scene_planes(AnalyticScene::Plane, w, h)),
                ("ramp", scene_planes(AnalyticScene::Ramp, w, h)),
                ("random codes", random_planes(w, h, 0x51 + size as u64)),
            ];
            for (name, planes) in cases {
                let (worst, at) = measure_l(dev, &planes, w, h);
                eprintln!(
                    "{:?} {name} {w} x {h}: L device against CPU {worst:.2e} (gate {L_BOUND:.0e}) at {at:?}",
                    dev.mode
                );
                assert!(worst < L_BOUND, "{name} {w} x {h}: {worst} at {at:?}");
                overall = overall.max(worst);
            }
        }
    }
    eprintln!("L plane: the worst difference over everything is {overall:.2e}");
}

#[test]
fn l_is_exactly_one_zero_and_zero_where_the_law_says() {
    let (w, h) = (40usize, 30usize);
    let n = w * h;
    // The wall square to the camera: nx = ny = 32768, so the normal is exactly (0, 0, 1).
    let mut planes = vec![
        vec![32768u16; n],
        vec![32768u16; n],
        vec![32768u16; n],
        vec![0u16; n],
    ];
    for y in 0..h {
        for x in 0..5 {
            planes[3][y * w + x] = 65535;
        }
    }
    for dev in gpus() {
        let codes = planes.clone();
        let (facing, away) = dev
            .gpu
            .run(JobSpec::new(Priority::Viewport), move |ctx, _| {
                let raster = RasterPlanes::from_codes(ctx, w, h, &codes)?;
                // From the camera, Softness 0: N . Lv = 1.
                let on = LightKernel::of(&map_of(&directional(0.0, 90.0, 0.0))).expect("kernel");
                let facing = light_plane_host(ctx, &raster, ROWS, &on)?;
                // From behind the wall, Softness 0: N . Lv = -1.
                let off = LightKernel::of(&map_of(&directional(0.0, -90.0, 0.0))).expect("kernel");
                let away = light_plane_host(ctx, &raster, ROWS, &off)?;
                Ok((facing, away))
            })
            .expect("GPU light map");
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let sky = x < 5;
                assert_eq!(
                    facing[i],
                    if sky { 0.0 } else { 1.0 },
                    "facing the light at ({x}, {y})"
                );
                assert_eq!(away[i], 0.0, "facing away at ({x}, {y})");
            }
        }
    }
}

// ---- the picture --------------------------------------------------------------------------------------------

fn plan_node(id: u32, picture: PictureSource) -> PlanNode {
    PlanNode {
        id,
        pos: [f64::from(id), 0.0],
        picture: Some(picture),
        key: None,
    }
}

/// A node that changes the picture in every way a corrector can: the trims, contrast and saturation.
fn busy() -> NodeParams {
    NodeParams {
        trim: Trim {
            exposure_ev: 0.8,
            temperature: 35.0,
            tint: -12.0,
        },
        grade: GradeParams {
            contrast: 40.0,
            saturation: -35.0,
            ..GradeParams::default()
        },
        ..NodeParams::default()
    }
}

/// Main and node 2 behind it; node 2 is a Relight node when `light` is given (the planes are the raster rows 0 to 3 and, with
/// `mask_plane`, a raster mask row reads plane 4) and a plain corrector otherwise.
fn chain_of(
    light: Option<&Light>,
    params: &NodeParams,
    mask_plane: Option<usize>,
    planes: &[Vec<u16>],
    (w, h): (usize, usize),
) -> ColorChain {
    chain_of_map(light.map(map_of), 3.7, params, mask_plane, planes, (w, h))
}

/// [`chain_of`] with the light map made by the caller (a Point or Spot light reads the surface's places) and the focal length of the
/// surface.
fn chain_of_map(
    map: Option<LightMap>,
    f_tilde: f64,
    params: &NodeParams,
    mask_plane: Option<usize>,
    planes: &[Vec<u16>],
    size: (usize, usize),
) -> ColorChain {
    chain_of_map_vis(map, f_tilde, params, (mask_plane, None), planes, size)
}

/// [`chain_of_map`] with a visibility row too: `(mask row, v row)`, the raster row of `v` (a Fill with Occlusion reads it; `planes[4]`
/// is that plane).
fn chain_of_map_vis(
    map: Option<LightMap>,
    f_tilde: f64,
    params: &NodeParams,
    (mask_plane, vis): (Option<usize>, Option<usize>),
    planes: &[Vec<u16>],
    (w, h): (usize, usize),
) -> ColorChain {
    let plan = compile(
        &PlanGraph {
            nodes: vec![
                plan_node(MAIN_NODE, PictureSource::Input),
                plan_node(2, PictureSource::Node(MAIN_NODE)),
            ],
            output: PictureSource::Node(2),
        },
        PlanStop::Output,
    )
    .expect("plan");
    let mut node = params.clone();
    if let Some(plane) = mask_plane {
        node.masks = NodeMasks {
            rows: vec![MaskRow::new(MaskKind::Raster { plane })],
            invert: false,
            intersect: false,
        };
    }
    let mut p: ChainParams = chains::base(OutputTarget::Srgb);
    p.nodes = NodeSet {
        plan,
        main: MainNode::default(),
        others: BTreeMap::from([(2, node)]),
    };
    // The chain's raster rows: the surface and, for a mask, one more.
    let surface = SurfacePlanes {
        key: 1,
        width: w,
        height: h,
        nx: planes[0].clone(),
        ny: planes[1].clone(),
        rho: planes[2].clone(),
        sky: planes[3].clone(),
        f_tilde,
        median_depth: 1.0,
        valid: w,
    };
    let extra = planes.get(4).map(|v| (7u64, v.as_slice()));
    p.rasters = surface.raster_set(extra);
    if let Some(map) = map {
        p.relights.insert(
            2,
            RelightStep {
                map: Arc::new(map),
                f_tilde,
                rows: [0, 1, 2, 3],
                vis,
                show: None,
            },
        );
    }
    ColorChain::new(&p).expect("chain")
}

/// A mask plane that is 0 on the left quarter, 1 on the right quarter and a ramp between (the codes reach 0 and 65535 exactly).
fn mask_plane(w: usize, h: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(w * h);
    for _ in 0..h {
        for x in 0..w {
            let t = ((x as f64 - w as f64 / 4.0) / (w as f64 / 2.0)).clamp(0.0, 1.0);
            out.push((t * 65535.0).round() as u16);
        }
    }
    out
}

/// A position map for the CPU frame: the centre of pixel `(x, y)` over a `w x h` photo.
struct Grid {
    w: usize,
    h: usize,
}

impl PhotoMap for Grid {
    fn position(&self, x: usize, y: usize) -> [f64; 2] {
        [
            (x as f64 + 0.5) / self.w as f64,
            (y as f64 + 0.5) / self.h as f64,
        ]
    }
}

/// The CPU chain's last LogC4 value over the image with the planes bound.
fn cpu_c10(chain: &ColorChain, img: &RgbImage, planes: &[Vec<u16>]) -> Vec<f32> {
    cpu_c10_threads(chain, img, planes, 1)
}

/// [`cpu_c10`] on `threads` threads.
fn cpu_c10_threads(
    chain: &ColorChain,
    img: &RgbImage,
    planes: &[Vec<u16>],
    threads: usize,
) -> Vec<f32> {
    let (w, h) = (img.width, img.height);
    let cpu_planes = CpuPlanes {
        width: w,
        height: h,
        planes: planes.to_vec(),
    };
    let map = Grid { w, h };
    let photo = PhotoFrame::new(w as f64, h as f64, 1.0 / w.max(h) as f64);
    let frame = Frame::planar(w, h, &img.data)
        .expect("frame")
        .with_photo(&map, photo)
        .with_rasters(&cpu_planes);
    let mut out = vec![0.0f32; 3 * w * h];
    chain
        .render_logc4_f32(&frame, Layout::Planar, &mut out, threads)
        .expect("render");
    out
}

/// The device's C10 over the image with the planes bound; `band_rows` cuts the plan buffer into bands of that many rows.
fn device_c10(
    dev: &common::TestGpu,
    chain: &ColorChain,
    img: &RgbImage,
    planes: &[Vec<u16>],
    band_rows: Option<usize>,
) -> Vec<f32> {
    let (chain, img, codes) = (chain.clone(), img.clone(), planes.to_vec());
    dev.gpu
        .run(JobSpec::new(Priority::Viewport), move |ctx, _| {
            let raster = RasterPlanes::from_codes(ctx, img.width, img.height, &codes)?;
            let mut prepared = PreparedChain::new(ctx, &chain)?.with_rasters(raster);
            if let Some(rows) = band_rows {
                let bytes =
                    rows as u64 * 4 * u64::from(prepared.pass_buffer_planes()) * img.width as u64;
                prepared = prepared.with_pass_buffer_limit(bytes);
            }
            let out = prepared.render(ctx, &img, (0, 0), ColorOutput::Stage(Stop::C10))?;
            match out.data {
                PixelData::F32Planar(v) => Ok(v),
                other => panic!("expected f32 planes, got {other:?}"),
            }
        })
        .expect("GPU render")
}

/// The worst absolute difference over codes up to [`SANE_CODE`]; `beyond` counts the codes past it (compared relatively to 1e-3).
fn worst_logc4(device: &[f32], cpu: &[f32]) -> (f64, f64) {
    let (mut worst, mut beyond) = (0.0f64, 0.0f64);
    for (&g, &c) in device.iter().zip(cpu) {
        let (g, c) = (f64::from(g), f64::from(c));
        if c.abs() > SANE_CODE {
            beyond = beyond.max((g - c).abs() / c.abs());
        } else {
            worst = worst.max((g - c).abs());
        }
    }
    (worst, beyond)
}

#[test]
fn the_picture_after_the_node_is_within_the_correctors_gate_of_the_cpu() {
    let mut overall = 0.0f64;
    for dev in gpus() {
        if dev.mode.is_f16() {
            // The camera image of these tests is f16-rounded; the f16 storage modes hold the same samples, but the gate is the
            // f32 device's (as `gpu_raster_masks.rs`).
            continue;
        }
        for size in SIZES {
            let (w, h) = (size, size * 3 / 4 + 1);
            let img = chains::camera_image(w, h, 0x1234 + size as u64);
            for (name, scene) in [
                ("hemisphere", AnalyticScene::Hemisphere),
                ("plane", AnalyticScene::Plane),
            ] {
                let base = scene_planes(scene, w, h);
                for masked in [false, true] {
                    let mut planes = base.clone();
                    if masked {
                        planes.push(mask_plane(w, h));
                    }
                    for light in [
                        directional(315.0, 45.0, 20.0),
                        directional(90.0, 10.0, 0.0),
                        directional(200.0, 80.0, 100.0),
                    ] {
                        let chain =
                            chain_of(Some(&light), &busy(), masked.then_some(4), &planes, (w, h));
                        assert!(chain.has_relight());
                        let cpu = cpu_c10(&chain, &img, &planes);
                        let device = device_c10(dev, &chain, &img, &planes, None);
                        let (worst, beyond) = worst_logc4(&device, &cpu);
                        eprintln!(
                            "{name} {w} x {h} mask {masked} {light:?}: C10 device against CPU {worst:.2e} (gate {LOGC4_GATE:.0e}), beyond {beyond:.1e}"
                        );
                        assert!(worst < LOGC4_GATE, "{name} {w} x {h} {light:?}: {worst}");
                        assert!(beyond < 1e-3, "{name} {w} x {h} {light:?}: {beyond}");
                        overall = overall.max(worst);
                        // The node is not a corrector: it moved the picture where there is light.
                        let plain = chain_of(None, &busy(), masked.then_some(4), &planes, (w, h));
                        let moved = cpu
                            .iter()
                            .zip(&cpu_c10(&plain, &img, &planes))
                            .filter(|(a, b)| (*a - *b).abs() > 1e-4)
                            .count();
                        assert!(moved > 0, "the light did nothing");
                    }
                }
            }
        }
    }
    eprintln!("picture: the worst difference in LogC4 over everything is {overall:.2e}");
}

#[test]
fn a_node_whose_light_is_one_everywhere_is_a_corrector_bit_for_bit_on_the_device() {
    let (w, h) = (97usize, 73usize);
    let n = w * h;
    // The wall square to the camera lit from the camera, Softness 0: L = 1 at every pixel.
    let planes = vec![
        vec![32768u16; n],
        vec![32768u16; n],
        vec![32768u16; n],
        vec![0u16; n],
    ];
    let img = chains::camera_image(w, h, 0x99);
    let light = directional(0.0, 90.0, 0.0);
    for dev in gpus() {
        for params in [busy(), NodeParams::default()] {
            let relit = chain_of(Some(&light), &params, None, &planes, (w, h));
            let corrector = chain_of(None, &params, None, &planes, (w, h));
            let a = device_c10(dev, &relit, &img, &planes, None);
            let b = device_c10(dev, &corrector, &img, &planes, None);
            assert_bit_equal("a node with L = 1 against a corrector", &a, &b);
        }
    }
}

#[test]
fn the_sky_and_a_mask_of_zero_give_the_inputs_bits_on_the_device() {
    let (w, h) = (97usize, 73usize);
    let mut planes = scene_planes(AnalyticScene::Plane, w, h);
    planes.push(mask_plane(w, h));
    let img = chains::camera_image(w, h, 0x77);
    let light = directional(315.0, 45.0, 20.0);
    for dev in gpus() {
        let relit = chain_of(Some(&light), &busy(), Some(4), &planes, (w, h));
        // The same chain with the node at its identity: the input's picture.
        let identity = chain_of(None, &NodeParams::default(), None, &planes, (w, h));
        let a = device_c10(dev, &relit, &img, &planes, None);
        let b = device_c10(dev, &identity, &img, &planes, None);
        let n = w * h;
        let mut checked = 0;
        for y in 0..h {
            for x in 0..w {
                // The sky's left sixth has L = 0 and the mask's left quarter is 0: the left quarter is the input's.
                if x < w / 4 {
                    for c in 0..3 {
                        let i = c * n + y * w + x;
                        assert_eq!(
                            a[i].to_bits(),
                            b[i].to_bits(),
                            "pixel ({x}, {y}) channel {c}: {} against {}",
                            a[i],
                            b[i]
                        );
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 0);
        // And somewhere the node did something.
        assert!(a.iter().zip(&b).any(|(p, q)| (p - q).abs() > 1e-3));
    }
}

#[test]
fn bands_of_rows_are_the_whole_window_bit_for_bit() {
    let (w, h) = (97usize, 73usize);
    let mut planes = scene_planes(AnalyticScene::Hemisphere, w, h);
    planes.push(mask_plane(w, h));
    let img = chains::camera_image(w, h, 0x55);
    let light = directional(137.5, 30.0, 50.0);
    let chain = chain_of(Some(&light), &busy(), Some(4), &planes, (w, h));
    for dev in gpus() {
        let whole = device_c10(dev, &chain, &img, &planes, None);
        // The plan buffer cut to bands of 7 rows of the window.
        let banded = device_c10(dev, &chain, &img, &planes, Some(7));
        assert_bit_equal("bands against the whole window", &banded, &whole);
    }
}

#[test]
fn a_chain_with_no_planes_has_no_light_on_the_device() {
    // A chain rendered with no planes has no light (the CPU's `relight_light` without a raster): the picture is the input's.
    let (w, h) = (64usize, 48usize);
    let planes = scene_planes(AnalyticScene::Hemisphere, w, h);
    let img = chains::camera_image(w, h, 0x42);
    let light = directional(315.0, 45.0, 20.0);
    let relit = chain_of(Some(&light), &busy(), None, &planes, (w, h));
    let identity = chain_of(None, &NodeParams::default(), None, &planes, (w, h));
    for dev in gpus() {
        let (chain, image) = (relit.clone(), img.clone());
        let got = dev
            .gpu
            .run(JobSpec::new(Priority::Viewport), move |ctx, _| {
                let out = PreparedChain::new(ctx, &chain)?.render(
                    ctx,
                    &image,
                    (0, 0),
                    ColorOutput::Stage(Stop::C10),
                )?;
                match out.data {
                    PixelData::F32Planar(v) => Ok(v),
                    other => panic!("expected f32 planes, got {other:?}"),
                }
            })
            .expect("GPU render");
        let (chain, image) = (identity.clone(), img.clone());
        let want = dev
            .gpu
            .run(JobSpec::new(Priority::Viewport), move |ctx, _| {
                let out = PreparedChain::new(ctx, &chain)?.render(
                    ctx,
                    &image,
                    (0, 0),
                    ColorOutput::Stage(Stop::C10),
                )?;
                match out.data {
                    PixelData::F32Planar(v) => Ok(v),
                    other => panic!("expected f32 planes, got {other:?}"),
                }
            })
            .expect("GPU render");
        assert_bit_equal("no planes, no light", &got, &want);
    }
}

// ---- Point and Spot: the light's place and the pixels' places -----------------------------------------------

/// The distance, in long edges, within which a Height 0 light's surroundings are held to [`NEAR_BOUND`] and not to [`L_BOUND`]. A light on
/// the surface has `r` down to nothing, and the direction `Lv = (P_l - P) / r` carries the f32 error of the two places over `r`
/// (about `2e-7 |P| / r`: 1e-5 at `r = 0.02 |P|`); the pixel under the light is rounding noise on the CPU as well (the oracle holds `r` only
/// to a hair's breadth, `docs/36` section 4.4). Every light with a Height of 5 or more is at least 0.05 from the surface.
const R_FLOOR: f64 = 0.03;
/// The cone `K = smoothstep(cos theta_o, cos theta_i, cos theta)` changes by at most `1.5 sin(theta_o) / (cos theta_i - cos theta_o)`
/// per radian of the angle `theta` between the beam's axis and the ray to the light (the smoothstep's slope 1.5 over its width, and
/// `d cos / d theta` at the rim). The direction `Lv` is made from f32 places of `rho (a, b, -f~)` with `|P|` of 1 to 5, whose last place is
/// 1e-7 to 5e-7, and the light is 0.05 or more from the surface or the pixel: an angle off by up to [`ANGLE_ERROR_RAD`] (measured at worst
/// 2.5e-6 on this set). A pixel on the rim of a narrow or hair-edged beam can then be off by up to that slope times the angle error:
/// 9e-5 for a 10 degree beam with Beam edge 100 and 1e-4 at Beam edge 0 on a pixel that lands in the 1e-3 rad band (the band is
/// thin: the slope there is 1500 per radian). A beam with a soft edge over a wide angle has a bound under [`L_BOUND`] and is held to it.
const ANGLE_ERROR_RAD: f64 = 5e-6;
/// The bound in that neighbourhood, absolute (measured: a few 1e-4 at the pixels next to the light, the pixel under it excluded).
const NEAR_BOUND: f64 = 1e-3;

/// A window of the photo's grid: the part of the surface the device is given.
#[derive(Clone, Copy, Debug)]
struct Win {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
}

fn cut(planes: &[Vec<u16>], grid_w: usize, win: Win) -> Vec<Vec<u16>> {
    planes
        .iter()
        .map(|p| {
            let mut out = Vec::with_capacity(win.w * win.h);
            for y in 0..win.h {
                let at = (win.y0 + y) * grid_w + win.x0;
                out.extend_from_slice(&p[at..at + win.w]);
            }
            out
        })
        .collect()
}

/// The pixels' places in the photo frame over a window, as the sampler writes them (x first, then y; the centre of the pixel over the
/// photo): the planes 4 and 5 of the source.
fn positions(grid: (usize, usize), win: Win) -> Vec<f32> {
    let n = win.w * win.h;
    let mut out = vec![0.0f32; 2 * n];
    for y in 0..win.h {
        for x in 0..win.w {
            out[y * win.w + x] = ((win.x0 + x) as f64 + 0.5) as f32 / grid.0 as f32;
            out[n + y * win.w + x] = ((win.y0 + y) as f64 + 0.5) as f32 / grid.1 as f32;
        }
    }
    out
}

/// The source image of six planes the colour pass reads: the picture is not read by the light map, so it is zero; the planes 4 and 5
/// are the places.
fn source_with_places(
    ctx: &ym_gpu::device::GpuContext,
    grid: (usize, usize),
    win: Win,
) -> Result<GpuImage, ym_gpu::device::GpuError> {
    let n = win.w * win.h;
    let mut data = vec![0.0f32; 4 * n];
    data.extend(positions(grid, win));
    GpuImage::upload(
        ctx,
        "relight places",
        win.w,
        win.h,
        6,
        &data,
        ym_gpu::cpu::Placement::whole(win.w, win.h),
    )
}

/// The photo's aspect (width, height over the long edge) of a grid.
fn aspect_of(grid: (usize, usize)) -> [f64; 2] {
    PhotoFrame::new(
        grid.0 as f64,
        grid.1 as f64,
        1.0 / grid.0.max(grid.1) as f64,
    )
    .aspect
}

fn view_of(surface: &SurfacePlanes) -> PlaneView<'_> {
    PlaneView {
        width: surface.width,
        height: surface.height,
        nx: &surface.nx,
        ny: &surface.ny,
        rho: &surface.rho,
        sky: &surface.sky,
        vis: None,
        f_tilde: surface.f_tilde,
        frame: SurfaceFrame::whole(surface.width, surface.height),
    }
}

fn point(position: [f64; 2], height: f64, reach: f64, softness: f64) -> Light {
    Light::Point(Point {
        position,
        height,
        reach,
        softness,
    })
}

#[allow(clippy::too_many_arguments)] // the fields of a Spot
fn spot(
    position: [f64; 2],
    target: [f64; 2],
    height: f64,
    reach: f64,
    beam_deg: f64,
    beam_edge: f64,
    softness: f64,
) -> Light {
    Light::Spot(Spot {
        position,
        target,
        height,
        reach,
        beam_deg,
        beam_edge,
        softness,
    })
}

/// Handles inside the frame, on its edge and corner, outside it (read from the nearest pixel), over the sky and off the window a
/// test cuts.
const PLACES: [[f64; 2]; 7] = [
    [0.5, 0.4],
    [0.1, 0.9],
    [0.95, 0.05],
    [0.0, 0.0],
    [1.0, 1.0],
    [-0.2, 1.3],
    [0.72, 0.31],
];

/// Point lights: places, Heights, Reaches and Softness that cover the ranges, mixed so that every value meets every other kind.
fn point_lights() -> Vec<Light> {
    let mut rng = Rng(0x9017);
    let mut out = Vec::new();
    for (i, position) in PLACES.iter().enumerate() {
        for (j, height) in [0.0, 5.0, 25.0, 100.0].into_iter().enumerate() {
            let reach = [1.0, 15.0, 60.0, 100.0][(i + j) % 4];
            let softness = [0.0, 20.0, 100.0][(i + 2 * j) % 3];
            out.push(point(*position, height, reach, softness));
        }
        out.push(point(
            *position,
            rng.range(0.0, 100.0),
            rng.range(0.0, 100.0),
            rng.range(0.0, 100.0),
        ));
    }
    out
}

/// Spot lights: the Point grid's places and Heights, targets in and out of the frame (and on the light), Beam angles 10 to 120, Beam
/// edge 0 to 100.
fn spot_lights() -> Vec<Light> {
    let mut rng = Rng(0x5907);
    let targets = [[0.6, 0.6], [0.5, 0.5], [1.4, -0.3], [0.1, 0.9], [0.3, 0.3]];
    let mut out = Vec::new();
    for (i, position) in PLACES.iter().enumerate() {
        for (j, height) in [0.0, 5.0, 25.0, 100.0].into_iter().enumerate() {
            let k = i + j;
            out.push(spot(
                *position,
                targets[k % targets.len()],
                height,
                [1.0, 15.0, 60.0, 100.0][k % 4],
                [10.0, 50.0, 120.0, 30.0][(k + 1) % 4],
                [0.0, 40.0, 100.0][(k + 2) % 3],
                [0.0, 20.0, 100.0][k % 3],
            ));
        }
        out.push(spot(
            *position,
            [rng.range(-0.2, 1.2), rng.range(-0.2, 1.2)],
            rng.range(0.0, 100.0),
            rng.range(0.0, 100.0),
            rng.range(10.0, 120.0),
            rng.range(0.0, 100.0),
            rng.range(0.0, 100.0),
        ));
    }
    // A target on the light itself (Height 0 over the same place): the beam points into the picture.
    out.push(spot([0.4, 0.4], [0.4, 0.4], 0.0, 40.0, 50.0, 40.0, 20.0));
    out
}

/// The worst absolute difference between the device's `L` and the twin's over `lights`, on the window `win` of the grid's surface,
/// and the light it was at, the worst difference within [`R_FLOOR`] of a Height 0 light (the pixel it sits on is left out) and the
/// worst difference that was held to [`L_BOUND`] itself. The first is scaled by the bound the light is held to
/// ([`ANGLE_ERROR_RAD`]: [`L_BOUND`] for every light but a Spot whose cone is steep), so it passes below [`L_BOUND`].
fn measure_placed(
    dev: &common::TestGpu,
    surface: &SurfacePlanes,
    win: Win,
    lights: &[Light],
) -> (f64, Light, f64, f64) {
    let (surface, lights) = (surface.clone(), lights.to_vec());
    dev.gpu
        .run(JobSpec::new(Priority::Viewport), move |ctx, _| {
            let grid = (surface.width, surface.height);
            let whole = [
                surface.nx.clone(),
                surface.ny.clone(),
                surface.rho.clone(),
                surface.sky.clone(),
            ];
            let codes = cut(&whole, grid.0, win);
            let view = view_of(&surface);
            let raster = RasterPlanes::from_codes(ctx, win.w, win.h, &codes)?;
            let image = source_with_places(ctx, grid, win)?;
            let pos = positions(grid, win);
            let aspect = aspect_of(grid);
            let mut worst = (0.0f64, lights[0]);
            let (mut near, mut raw) = (0.0f64, 0.0f64);
            for light in &lights {
                // The bound of the light: a Spot's cone edge in angle.
                let bound = match light {
                    Light::Spot(s) => {
                        let outer = (s.beam_deg / 2.0).to_radians();
                        let inner = (outer * (1.0 - s.beam_edge / 100.0))
                            .min(outer - ym_color::relight::HAIRS_BREADTH_RAD)
                            .max(0.0);
                        let slope = 1.5 * outer.sin() / (inner.cos() - outer.cos());
                        (slope * ANGLE_ERROR_RAD).max(L_BOUND)
                    }
                    _ => L_BOUND,
                };
                let map = LightMap::new(light, &view);
                let kernel = LightKernel::of(&map).expect("a Point or Spot kernel");
                let device = light_plane_host_at(
                    ctx,
                    &raster,
                    ROWS,
                    &kernel,
                    Some((
                        &image,
                        [aspect[0] as f32, aspect[1] as f32],
                        surface.f_tilde as f32,
                    )),
                )?;
                let twin = light_plane_placed(
                    &map,
                    &codes[0],
                    &codes[1],
                    &codes[3],
                    &PlacedPlanes {
                        rho: &codes[2],
                        pos: &pos,
                        aspect,
                        f_tilde: surface.f_tilde,
                    },
                );
                let (position, height) = match light {
                    Light::Point(p) => (p.position, p.height),
                    Light::Spot(s) => (s.position, s.height),
                    _ => unreachable!("a placed light"),
                };
                let handle = view.handle(position);
                for y in 0..win.h {
                    for x in 0..win.w {
                        let i = y * win.w + x;
                        let at = view.place(win.x0 + x, win.y0 + y);
                        let r = ((at[0] - handle[0]).powi(2)
                            + (at[1] - handle[1]).powi(2)
                            + (at[2] - handle[2]).powi(2))
                        .sqrt();
                        let g = device[i];
                        assert!(
                            g.is_finite() && (0.0..=1.0).contains(&g),
                            "L is {g} for {light:?}"
                        );
                        let d = (f64::from(g) - twin[i]).abs();
                        if height == 0.0 && r < R_FLOOR {
                            if r > 1e-3 {
                                near = near.max(d);
                            }
                            continue;
                        }
                        raw = raw.max(d);
                        let scaled = d * L_BOUND / bound;
                        if scaled > worst.0 {
                            worst = (scaled, *light);
                        }
                    }
                }
            }
            Ok((worst.0, worst.1, near, raw))
        })
        .expect("GPU light map")
}

/// The windows a grid is run over: the whole grid, and a part of it (odd sizes, off the corner) so that the light may stand outside.
fn windows(grid: (usize, usize)) -> [Win; 2] {
    [
        Win {
            x0: 0,
            y0: 0,
            w: grid.0,
            h: grid.1,
        },
        Win {
            x0: grid.0 / 3,
            y0: grid.1 / 4,
            w: grid.0 / 2 + 1,
            h: grid.1 / 2 + 1,
        },
    ]
}

fn placed_l_plane_parity(name: &str, lights: &[Light]) {
    let mut overall = 0.0f64;
    for dev in gpus() {
        if dev.mode.is_f16() {
            // The source image of these tests is f32; the legacy f16 storage modes read it as another type (the device never runs
            // in them: `StorageMode::F32` is what it uses).
            continue;
        }
        for size in SIZES {
            let grid = (size, size * 3 / 4 + 1);
            for (scene_name, scene) in [
                ("hemisphere", AnalyticScene::Hemisphere),
                ("plane", AnalyticScene::Plane),
                ("groove", AnalyticScene::Groove),
            ] {
                let surface = scene_surface(scene, grid.0, grid.1);
                for win in windows(grid) {
                    let (worst, at, near, raw) = measure_placed(dev, &surface, win, lights);
                    eprintln!(
                        "{name} {scene_name} {grid:?} window {win:?}: L device against CPU {worst:.2e} (gate {L_BOUND:.0e}, raw {raw:.2e}) at {at:?}; within {R_FLOOR} of a Height 0 light {near:.2e} (bound {NEAR_BOUND:.0e})"
                    );
                    assert!(
                        near < NEAR_BOUND,
                        "{name} {scene_name} {grid:?} {win:?}: near the light {near}"
                    );
                    assert!(
                        worst < L_BOUND,
                        "{name} {scene_name} {grid:?} {win:?}: {worst} at {at:?}"
                    );
                    overall = overall.max(worst);
                }
            }
        }
    }
    eprintln!("{name}: the worst L difference over everything is {overall:.2e}");
}

#[test]
fn the_l_plane_of_point_lights_is_within_1e_5_of_the_cpu_twin() {
    placed_l_plane_parity("Point", &point_lights());
}

#[test]
fn the_l_plane_of_spot_lights_is_within_1e_5_of_the_cpu_twin() {
    placed_l_plane_parity("Spot", &spot_lights());
}

#[test]
fn a_placed_light_with_no_places_has_no_light() {
    let (w, h) = (40usize, 30usize);
    let surface = scene_surface(AnalyticScene::Plane, w, h);
    let codes = vec![
        surface.nx.clone(),
        surface.ny.clone(),
        surface.rho.clone(),
        surface.sky.clone(),
    ];
    let view = view_of(&surface);
    for dev in gpus() {
        for light in [
            point([0.5, 0.5], 25.0, 60.0, 20.0),
            spot([0.5, 0.5], [0.7, 0.7], 25.0, 60.0, 90.0, 40.0, 20.0),
        ] {
            let (codes, map) = (codes.clone(), LightMap::new(&light, &view));
            let got = dev
                .gpu
                .run(JobSpec::new(Priority::Viewport), move |ctx, _| {
                    let raster = RasterPlanes::from_codes(ctx, w, h, &codes)?;
                    let kernel = LightKernel::of(&map).expect("kernel");
                    light_plane_host(ctx, &raster, ROWS, &kernel)
                })
                .expect("GPU light map");
            assert!(got.iter().all(|&l| l == 0.0), "{light:?}");
        }
    }
}

/// The window is the light: a Point light at Height 0 with Reach 100 at the centre of a plane square to the camera is brightest at its
/// own place and falls off with the distance, and a Spot's cone cuts what is outside the beam (an independent check of the maths, with
/// no CPU twin in the way).
#[test]
fn a_point_lights_pool_is_brightest_at_the_light_and_a_spots_beam_has_a_rim() {
    let (w, h) = (64usize, 48usize);
    let surface = scene_surface(AnalyticScene::Plane, w, h);
    // No sky on this plane: the scene's sky of the test surfaces is removed.
    let mut surface = surface;
    surface.sky = vec![0; w * h];
    let codes = vec![
        surface.nx.clone(),
        surface.ny.clone(),
        surface.rho.clone(),
        surface.sky.clone(),
    ];
    let view = view_of(&surface);
    let grid = (w, h);
    let win = Win { x0: 0, y0: 0, w, h };
    let aspect = aspect_of(grid);
    let f_tilde = surface.f_tilde as f32;
    let lights = [
        point([0.5, 0.5], 10.0, 100.0, 0.0),
        spot([0.5, 0.5], [0.5, 0.75], 10.0, 100.0, 40.0, 50.0, 0.0),
    ];
    for dev in gpus() {
        if dev.mode.is_f16() {
            continue;
        }
        let planes: Vec<Vec<f32>> = lights
            .iter()
            .map(|light| {
                let (codes, map) = (codes.clone(), LightMap::new(light, &view));
                dev.gpu
                    .run(JobSpec::new(Priority::Viewport), move |ctx, _| {
                        let raster = RasterPlanes::from_codes(ctx, w, h, &codes)?;
                        let image = source_with_places(ctx, grid, win)?;
                        let kernel = LightKernel::of(&map).expect("kernel");
                        light_plane_host_at(
                            ctx,
                            &raster,
                            ROWS,
                            &kernel,
                            Some((&image, [aspect[0] as f32, aspect[1] as f32], f_tilde)),
                        )
                    })
                    .expect("GPU light map")
            })
            .collect();
        let at = |plane: &[f32], x: usize, y: usize| plane[y * w + x];
        // The pool: the light's pixel is the brightest and a far corner is dark.
        let pool = &planes[0];
        let top = pool.iter().copied().fold(0.0f32, f32::max);
        assert!(
            at(pool, 32, 24) >= top - 1e-6,
            "the pool's peak is at the light"
        );
        assert!(at(pool, 32, 24) > at(pool, 50, 24), "falls off sideways");
        assert!(at(pool, 50, 24) > at(pool, 63, 47), "falls off further");
        // The beam points down: below the light is lit, above it is not (outside the cone), and between the two the edge is soft.
        let beam = &planes[1];
        assert!(at(beam, 32, 40) > 0.1, "the beam's centre is lit");
        assert_eq!(at(beam, 32, 2), 0.0, "behind the light is outside the cone");
        let across: Vec<f32> = (0..w).map(|x| at(beam, x, 40)).collect();
        let steps = across
            .windows(2)
            .map(|p| (p[1] - p[0]).abs())
            .fold(0.0f32, f32::max);
        assert!(steps < 0.2, "the edge is never a step: {steps}");
    }
}

// ---- the picture after a Point or Spot node ------------------------------------------------------------------

/// The device's C10 over the image with the planes bound and the pixels' places the sampler would write for an untouched grid (the
/// colour pass reads them as the CPU's `Grid` map gives them).
fn device_c10_placed(
    dev: &common::TestGpu,
    chain: &ColorChain,
    img: &RgbImage,
    planes: &[Vec<u16>],
) -> Vec<f32> {
    let (chain, img, codes) = (chain.clone(), img.clone(), planes.to_vec());
    dev.gpu
        .run(JobSpec::new(Priority::Viewport), move |ctx, _| {
            let (w, h) = (img.width, img.height);
            let n = w * h;
            let win = Win { x0: 0, y0: 0, w, h };
            // Planes: the picture, the letterbox mask (none outside the photo) and the places.
            let mut data = img.data.clone();
            data.extend(vec![0.0f32; n]);
            data.extend(positions((w, h), win));
            let src = GpuImage::upload(
                ctx,
                "relight source",
                w,
                h,
                6,
                &data,
                ym_gpu::cpu::Placement::whole(w, h),
            )?;
            let raster = RasterPlanes::from_codes(ctx, w, h, &codes)?;
            let frame = PhotoFrame::new(w as f64, h as f64, 1.0 / w.max(h) as f64);
            let prepared = PreparedChain::new(ctx, &chain)?
                .with_rasters(raster)
                .with_photo_frame(frame);
            let dst = GpuImage::alloc(
                ctx,
                "relight out",
                w,
                h,
                4,
                ym_gpu::cpu::Placement::whole(w, h),
            )?;
            let mut passes = PassList::new(ctx, "relight picture");
            prepared.encode_stage(
                &mut passes,
                &src,
                ym_gpu::cpu::tiling::Rect::whole(w, h),
                Stop::C10,
                &dst,
                (0, 0),
            )?;
            let read = dst.encode_read(&mut passes)?;
            let _src = passes.keep(src.buf);
            let done = passes.submit()?.finish()?;
            let all = dst.take(&done, read)?;
            Ok(all[..3 * n].to_vec())
        })
        .expect("GPU render")
}

fn picture_parity(name: &str, lights: &[Light]) {
    let mut overall = 0.0f64;
    for dev in gpus() {
        if dev.mode.is_f16() {
            continue;
        }
        for size in SIZES {
            let (w, h) = (size, size * 3 / 4 + 1);
            let img = chains::camera_image(w, h, 0x4321 + size as u64);
            for (scene_name, scene) in [
                ("hemisphere", AnalyticScene::Hemisphere),
                ("plane", AnalyticScene::Plane),
            ] {
                let surface = scene_surface(scene, w, h);
                let base = vec![
                    surface.nx.clone(),
                    surface.ny.clone(),
                    surface.rho.clone(),
                    surface.sky.clone(),
                ];
                let view = view_of(&surface);
                for masked in [false, true] {
                    let mut planes = base.clone();
                    if masked {
                        planes.push(mask_plane(w, h));
                    }
                    for light in lights {
                        let map = LightMap::new(light, &view);
                        let chain = chain_of_map(
                            Some(map),
                            surface.f_tilde,
                            &busy(),
                            masked.then_some(4),
                            &planes,
                            (w, h),
                        );
                        let cpu = cpu_c10(&chain, &img, &planes);
                        let device = device_c10_placed(dev, &chain, &img, &planes);
                        let (worst, beyond) = worst_logc4(&device, &cpu);
                        eprintln!(
                            "{name} {scene_name} {w} x {h} mask {masked} {light:?}: C10 device against CPU {worst:.2e} (gate {LOGC4_GATE:.0e}), beyond {beyond:.1e}"
                        );
                        assert!(
                            worst < LOGC4_GATE,
                            "{name} {scene_name} {w} x {h} {light:?}: {worst}"
                        );
                        assert!(
                            beyond < 1e-3,
                            "{name} {scene_name} {w} x {h} {light:?}: {beyond}"
                        );
                        overall = overall.max(worst);
                        let plain = chain_of_map(
                            None,
                            surface.f_tilde,
                            &busy(),
                            masked.then_some(4),
                            &planes,
                            (w, h),
                        );
                        let moved = cpu
                            .iter()
                            .zip(&cpu_c10(&plain, &img, &planes))
                            .filter(|(a, b)| (*a - *b).abs() > 1e-4)
                            .count();
                        assert!(moved > 0, "the light did nothing: {light:?}");
                    }
                }
            }
        }
    }
    eprintln!("{name} picture: the worst difference in LogC4 over everything is {overall:.2e}");
}

#[test]
fn the_picture_after_a_point_node_is_within_the_correctors_gate_of_the_cpu() {
    picture_parity(
        "Point",
        &[
            point([0.45, 0.4], 25.0, 60.0, 20.0),
            point([0.8, 0.7], 5.0, 30.0, 0.0),
            point([0.1, 0.2], 60.0, 100.0, 100.0),
        ],
    );
}

#[test]
fn the_picture_after_a_spot_node_is_within_the_correctors_gate_of_the_cpu() {
    picture_parity(
        "Spot",
        &[
            spot([0.3, 0.3], [0.6, 0.6], 25.0, 60.0, 50.0, 40.0, 20.0),
            spot([0.8, 0.2], [0.4, 0.8], 10.0, 80.0, 90.0, 0.0, 0.0),
            spot([0.5, 0.5], [0.5, 0.9], 40.0, 100.0, 120.0, 100.0, 100.0),
        ],
    );
}

// ---- Fill (RL-27) and its occlusion (RL-22) -----------------------------------------------------------------------

fn fill(azimuth_deg: f64, elevation_deg: f64, spread: f64, occlusion: f64) -> Light {
    Light::Fill(Fill {
        azimuth_deg,
        elevation_deg,
        spread,
        occlusion,
        radius: 20.0,
    })
}

/// The grid of Fill lights the parity runs over: three directions (the sky above, a side, below the horizon), three Spreads and
/// three Occlusions.
fn fill_lights() -> Vec<Light> {
    let mut out = Vec::new();
    for (az, el) in [(0.0, 0.0), (137.5, 45.0), (315.0, 90.0)] {
        for spread in [0.0, 25.0, 100.0] {
            for occlusion in [0.0, 60.0, 100.0] {
                out.push(fill(az, el, spread, occlusion));
            }
        }
    }
    out
}

/// The five planes of a scene: the surface's four (see [`scene_planes`]) and `v` for Radius 20, made on `threads` threads.
fn scene_planes_vis(scene: AnalyticScene, w: usize, h: usize, threads: usize) -> Vec<Vec<u16>> {
    let mut planes = scene_planes(scene, w, h);
    let out = FakeSurface::new(scene, w.max(h), 3.7).output(w, h);
    let p = SurfacePlanes::from_model(&out, None, 1).expect("planes");
    planes.push(visibility(&p.view(), 20.0, threads).codes());
    planes
}

/// Random codes for the five planes: the surface's four and a `v` of any code.
fn random_planes_vis(w: usize, h: usize, seed: u64) -> Vec<Vec<u16>> {
    let mut planes = random_planes(w, h, seed);
    let mut rng = Rng(seed ^ 0xface);
    planes.push((0..w * h).map(|_| (rng.next_u64() >> 48) as u16).collect());
    planes
}

/// The worst `abs(device - twin)` of `L` over every Fill light of [`fill_lights`], with the `v` plane (`planes[4]`) bound.
fn measure_fill(dev: &common::TestGpu, planes: &[Vec<u16>], w: usize, h: usize) -> (f64, Light) {
    let (codes, all) = (planes.to_vec(), fill_lights());
    dev.gpu
        .run(JobSpec::new(Priority::Viewport), move |ctx, _| {
            let raster = RasterPlanes::from_codes(ctx, w, h, &codes)?;
            let mut worst = (0.0f64, all[0]);
            for light in &all {
                let map = map_of(light);
                let kernel = LightKernel::of(&map).expect("a Fill kernel");
                let device = light_plane_host_vis(ctx, &raster, ROWS, Some(4), &kernel)?;
                let twin = light_plane_vis(&map, &codes[0], &codes[1], &codes[3], Some(&codes[4]));
                for (g, c) in device.iter().zip(&twin) {
                    assert!(
                        g.is_finite() && (0.0..=1.0).contains(g),
                        "L is {g} for {light:?}"
                    );
                    let d = (f64::from(*g) - c).abs();
                    if d > worst.0 {
                        worst = (d, *light);
                    }
                }
            }
            Ok(worst)
        })
        .expect("GPU light map")
}

#[test]
fn fill_l_plane_is_within_1e_5_of_the_cpu_twin() {
    let mut overall = 0.0f64;
    for dev in gpus() {
        for (i, size) in SIZES.into_iter().enumerate() {
            let (w, h) = (size, size * 3 / 4 + 1);
            // The plane `v` is made on 1, 3 and 4 threads, one count to a size (the bits are the same for any count).
            let threads = [1, 3, 4][i];
            let cases: Vec<(&str, Vec<Vec<u16>>)> = vec![
                (
                    "hemisphere",
                    scene_planes_vis(AnalyticScene::Hemisphere, w, h, threads),
                ),
                (
                    "plane",
                    scene_planes_vis(AnalyticScene::Plane, w, h, threads),
                ),
                ("ramp", scene_planes_vis(AnalyticScene::Ramp, w, h, threads)),
                (
                    "groove",
                    scene_planes_vis(AnalyticScene::Groove, w, h, threads),
                ),
                ("random codes", random_planes_vis(w, h, 0x77 + size as u64)),
            ];
            for (name, planes) in cases {
                let (worst, at) = measure_fill(dev, &planes, w, h);
                eprintln!(
                    "{:?} Fill {name} {w} x {h}: L device against CPU {worst:.2e} (gate {L_BOUND:.0e}) at {at:?}",
                    dev.mode
                );
                assert!(worst < L_BOUND, "{name} {w} x {h}: {worst} at {at:?}");
                overall = overall.max(worst);
            }
        }
    }
    eprintln!("Fill L plane: the worst difference over everything is {overall:.2e}");
}

#[test]
fn fills_law_is_exact_where_it_is_one_half_and_zero() {
    let (w, h) = (40usize, 30usize);
    let n = w * h;
    // The wall square to the camera: N = (0, 0, 1). A light from the camera's axis is N . Lv = 1 (L = 1 for every Spread); one at
    // right angles (elevation 0 is the picture's plane) is N . Lv = 0 (L = (1 + 2a) / (2 + 2a): a half at Spread 0).
    let planes = vec![
        vec![32768u16; n],
        vec![32768u16; n],
        vec![32768u16; n],
        vec![0u16; n],
    ];
    for dev in gpus() {
        let codes = planes.clone();
        let got = dev
            .gpu
            .run(JobSpec::new(Priority::Viewport), move |ctx, _| {
                let raster = RasterPlanes::from_codes(ctx, w, h, &codes)?;
                let mut out = Vec::new();
                for (el, spread) in [(90.0, 0.0), (90.0, 100.0), (0.0, 0.0), (-90.0, 0.0)] {
                    let k = LightKernel::of(&map_of(&fill(0.0, el, spread, 0.0))).expect("kernel");
                    out.push(light_plane_host(ctx, &raster, ROWS, &k)?[0]);
                }
                Ok(out)
            })
            .expect("GPU light map");
        assert_eq!(got[0], 1.0, "facing the light, Spread 0");
        assert_eq!(got[1], 1.0, "facing the light, Spread 100");
        assert!((got[2] - 0.5).abs() < 1e-6, "at right angles: {}", got[2]);
        assert_eq!(got[3], 0.0, "facing away, Spread 0");
    }
}

#[test]
fn v_does_not_move_with_the_light_and_directional_ignores_it() {
    let (w, h) = (160usize, 121usize);
    let planes = scene_planes_vis(AnalyticScene::Groove, w, h, 4);
    for dev in gpus() {
        let codes = planes.clone();
        let (a, b, d_with, d_without) = dev
            .gpu
            .run(JobSpec::new(Priority::Viewport), move |ctx, _| {
                let raster = RasterPlanes::from_codes(ctx, w, h, &codes)?;
                let l = |light: Light,
                         vis: Option<u32>|
                 -> Result<Vec<f32>, ym_gpu::device::GpuError> {
                    let k = LightKernel::of(&map_of(&light)).expect("kernel");
                    light_plane_host_vis(ctx, &raster, ROWS, vis, &k)
                };
                // Spread 100 keeps the law at 0.5 or more, so the ratio of the occluded map to the plain one is `v` where there is
                // no sky, for any direction.
                let full = |az, el| -> Result<Vec<f32>, ym_gpu::device::GpuError> {
                    let plain = l(fill(az, el, 100.0, 0.0), Some(4))?;
                    let occluded = l(fill(az, el, 100.0, 100.0), Some(4))?;
                    Ok(occluded
                        .iter()
                        .zip(&plain)
                        .map(|(o, p)| if *p > 0.0 { o / p } else { -1.0 })
                        .collect())
                };
                Ok((
                    full(0.0, 0.0)?,
                    full(250.0, 35.0)?,
                    l(directional(315.0, 45.0, 20.0), Some(4))?,
                    l(directional(315.0, 45.0, 20.0), None)?,
                ))
            })
            .expect("GPU light map");
        let mut checked = 0;
        for i in 0..w * h {
            if a[i] < 0.0 || b[i] < 0.0 {
                continue;
            }
            let v = f64::from(planes[4][i]) / 65535.0;
            assert!(
                (f64::from(a[i]) - v).abs() < 2e-5,
                "pixel {i}: {} vs {v}",
                a[i]
            );
            assert!(
                (f64::from(b[i]) - v).abs() < 2e-5,
                "pixel {i}: {} vs {v}",
                b[i]
            );
            checked += 1;
        }
        assert!(checked > w * h / 2, "{checked} pixels had light");
        // The groove has crevices: v is below 1 somewhere.
        assert!(planes[4].iter().any(|&c| c < 60000));
        assert_bit_equal("Directional ignores v", &d_with, &d_without);
    }
}

#[test]
fn the_picture_after_a_fill_node_is_within_the_correctors_gate_of_the_cpu() {
    let mut overall = 0.0f64;
    for dev in gpus() {
        if dev.mode.is_f16() {
            continue;
        }
        for (i, size) in SIZES.into_iter().enumerate() {
            let (w, h) = (size, size * 3 / 4 + 1);
            let threads = [1, 3, 4][i];
            let img = chains::camera_image(w, h, 0x4321 + size as u64);
            for (name, scene) in [
                ("hemisphere", AnalyticScene::Hemisphere),
                ("plane", AnalyticScene::Plane),
                ("groove", AnalyticScene::Groove),
            ] {
                let planes = scene_planes_vis(scene, w, h, threads);
                for light in [
                    fill(0.0, 0.0, 0.0, 0.0),
                    fill(0.0, 0.0, 0.0, 60.0),
                    fill(137.5, 45.0, 40.0, 60.0),
                    fill(315.0, 90.0, 100.0, 100.0),
                ] {
                    let chain = chain_of_map_vis(
                        Some(map_of(&light)),
                        3.7,
                        &busy(),
                        (None, Some(4)),
                        &planes,
                        (w, h),
                    );
                    let cpu = cpu_c10_threads(&chain, &img, &planes, threads);
                    let device = device_c10(dev, &chain, &img, &planes, None);
                    let (worst, beyond) = worst_logc4(&device, &cpu);
                    eprintln!(
                        "Fill {name} {w} x {h} on {threads} threads {light:?}: C10 device against CPU {worst:.2e} (gate {LOGC4_GATE:.0e}), beyond {beyond:.1e}"
                    );
                    assert!(worst < LOGC4_GATE, "{name} {w} x {h} {light:?}: {worst}");
                    assert!(beyond < 1e-3, "{name} {w} x {h} {light:?}: {beyond}");
                    overall = overall.max(worst);
                }
            }
        }
    }
    eprintln!("Fill picture: the worst difference in LogC4 over everything is {overall:.2e}");
}

#[test]
fn the_cpu_chain_is_the_same_bits_on_any_thread_count_with_a_fill_node() {
    let (w, h) = (97usize, 73usize);
    let planes = scene_planes_vis(AnalyticScene::Groove, w, h, 1);
    let img = chains::camera_image(w, h, 0x31);
    let chain = chain_of_map_vis(
        Some(map_of(&fill(0.0, 0.0, 20.0, 60.0))),
        3.7,
        &busy(),
        (None, Some(4)),
        &planes,
        (w, h),
    );
    let one = cpu_c10_threads(&chain, &img, &planes, 1);
    for t in [3, 4] {
        assert_bit_equal(
            "the CPU chain on more threads",
            &cpu_c10_threads(&chain, &img, &planes, t),
            &one,
        );
    }
}

/// The cost of `docs/36` section 10 (run with `--ignored --nocapture`): the visibility plane `v` on four threads and the Fill kernel on
/// the device, at 1280 x 853, best of five. On lavapipe the kernel runs on the CPU's own cores, so its time says the kernel is cheap
/// next to the plane, not what a graphics card takes.
#[test]
#[ignore = "a measurement, not a check"]
fn the_cost_of_fill_at_1280_x_853() {
    use std::time::Instant;
    let (w, h) = (1280usize, 853usize);
    let out = FakeSurface::new(AnalyticScene::Head, w, 3.7).output(w, h);
    let p = SurfacePlanes::from_model(&out, None, 1).expect("planes");
    let best = |f: &mut dyn FnMut()| {
        (0..5)
            .map(|_| {
                let t = Instant::now();
                f();
                t.elapsed().as_secs_f64()
            })
            .fold(f64::MAX, f64::min)
    };
    for threads in [1, 4] {
        let t = best(&mut || {
            let v = visibility(&p.view(), 20.0, threads);
            assert_eq!(v.v.len(), w * h);
        });
        eprintln!("v at {w} x {h}, Radius 20, {threads} thread(s): {t:.3} s");
    }
    let mut planes = vec![p.nx.clone(), p.ny.clone(), p.rho.clone(), p.sky.clone()];
    planes.push(visibility(&p.view(), 20.0, 4).codes());
    for dev in gpus() {
        let codes = planes.clone();
        let times = dev
            .gpu
            .run(JobSpec::new(Priority::Viewport), move |ctx, _| {
                let raster = RasterPlanes::from_codes(ctx, w, h, &codes)?;
                let k = LightKernel::of(&map_of(&fill(0.0, 0.0, 0.0, 60.0))).expect("kernel");
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let t = Instant::now();
                    light_plane_host_vis(ctx, &raster, ROWS, Some(4), &k)?;
                    best = best.min(t.elapsed().as_secs_f64());
                }
                Ok(best)
            })
            .expect("GPU light map");
        eprintln!(
            "{:?} Fill kernel with readback at {w} x {h}: {:.1} ms",
            dev.mode,
            times * 1e3
        );
    }
}

// ---- Show surface map and Show light (RL-17) -----------------------------------------------------------------

/// The CPU chain's view against the scene's own normals, in code values `[0, 1]`: the codes hold a normal to a part in 32767.
const VIEW_TRUTH: f64 = 1e-4;

/// Main and node 2, the plan ending at node 2's mask, node 2 a Relight node at its identity (no trims, no grade) that shows `show`.
/// The planes are the raster rows 0 to 3, a mask row (when given) reads `mask_plane` and `vis` is the row of `v`.
fn chain_shown(
    map: LightMap,
    f_tilde: f64,
    show: RelightShow,
    (mask_plane, vis): (Option<usize>, Option<usize>),
    planes: &[Vec<u16>],
    (w, h): (usize, usize),
) -> ColorChain {
    let plan = compile(
        &PlanGraph {
            nodes: vec![
                plan_node(MAIN_NODE, PictureSource::Input),
                plan_node(2, PictureSource::Node(MAIN_NODE)),
            ],
            output: PictureSource::Node(2),
        },
        PlanStop::Mask(2),
    )
    .expect("plan");
    let mut node = NodeParams::default();
    if let Some(plane) = mask_plane {
        node.masks = NodeMasks {
            rows: vec![MaskRow::new(MaskKind::Raster { plane })],
            invert: false,
            intersect: false,
        };
    }
    let mut p: ChainParams = chains::base(OutputTarget::Srgb);
    p.nodes = NodeSet {
        plan,
        main: MainNode::default(),
        others: BTreeMap::from([(2, node)]),
    };
    let surface = SurfacePlanes {
        key: 1,
        width: w,
        height: h,
        nx: planes[0].clone(),
        ny: planes[1].clone(),
        rho: planes[2].clone(),
        sky: planes[3].clone(),
        f_tilde,
        median_depth: 1.0,
        valid: w,
    };
    p.rasters = surface.raster_set(planes.get(4).map(|v| (7u64, v.as_slice())));
    p.relights.insert(
        2,
        RelightStep {
            map: Arc::new(map),
            f_tilde,
            rows: [0, 1, 2, 3],
            vis,
            show: Some(show),
        },
    );
    ColorChain::new(&p).expect("chain")
}

/// The CPU chain's view (three planes of code values) over the image with the planes bound.
fn cpu_view(chain: &ColorChain, img: &RgbImage, planes: &[Vec<u16>]) -> Vec<f32> {
    let (w, h) = (img.width, img.height);
    let cpu_planes = CpuPlanes {
        width: w,
        height: h,
        planes: planes.to_vec(),
    };
    let map = Grid { w, h };
    let photo = PhotoFrame::new(w as f64, h as f64, 1.0 / w.max(h) as f64);
    let frame = Frame::planar(w, h, &img.data)
        .expect("frame")
        .with_photo(&map, photo)
        .with_rasters(&cpu_planes);
    let mut out = vec![0.0f32; 3 * w * h];
    chain
        .render_encoded_f32(View::Final, &frame, Layout::Planar, &mut out, 1)
        .expect("render");
    out
}

/// The device's view over the same image, with the pixels' places the sampler writes (a Point or Spot light reads them).
fn device_view(
    dev: &common::TestGpu,
    chain: &ColorChain,
    img: &RgbImage,
    planes: &[Vec<u16>],
) -> Vec<f32> {
    let (chain, img, codes) = (chain.clone(), img.clone(), planes.to_vec());
    dev.gpu
        .run(JobSpec::new(Priority::Viewport), move |ctx, _| {
            let (w, h) = (img.width, img.height);
            let n = w * h;
            let win = Win { x0: 0, y0: 0, w, h };
            let mut data = img.data.clone();
            data.extend(vec![0.0f32; n]);
            data.extend(positions((w, h), win));
            let src = GpuImage::upload(
                ctx,
                "relight view source",
                w,
                h,
                6,
                &data,
                ym_gpu::cpu::Placement::whole(w, h),
            )?;
            let raster = RasterPlanes::from_codes(ctx, w, h, &codes)?;
            let frame = PhotoFrame::new(w as f64, h as f64, 1.0 / w.max(h) as f64);
            let prepared = PreparedChain::new(ctx, &chain)?
                .with_rasters(raster)
                .with_photo_frame(frame)
                .with_node_stop(NodeStop::Mask(2))?;
            let dst = GpuImage::alloc(
                ctx,
                "relight view out",
                w,
                h,
                4,
                ym_gpu::cpu::Placement::whole(w, h),
            )?;
            let mut passes = PassList::new(ctx, "relight view");
            prepared.encode_stage(
                &mut passes,
                &src,
                ym_gpu::cpu::tiling::Rect::whole(w, h),
                Stop::C13,
                &dst,
                (0, 0),
            )?;
            let read = dst.encode_read(&mut passes)?;
            let _src = passes.keep(src.buf);
            let done = passes.submit()?.finish()?;
            let all = dst.take(&done, read)?;
            Ok(all[..3 * n].to_vec())
        })
        .expect("GPU render")
}

fn worst_abs(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs())
        .fold(0.0, f64::max)
}

#[test]
fn show_surface_map_is_the_scenes_surface_on_the_cpu_and_the_device() {
    let (mut truth_worst, mut parity_worst) = (0.0f64, 0.0f64);
    for dev in gpus() {
        if dev.mode.is_f16() {
            continue;
        }
        for size in SIZES {
            let (w, h) = (size, size * 3 / 4 + 1);
            let img = chains::camera_image(w, h, 0x5151 + size as u64);
            for scene in [
                AnalyticScene::Hemisphere,
                AnalyticScene::Plane,
                AnalyticScene::Ramp,
                AnalyticScene::Groove,
            ] {
                // The scene's own planes, with no sky laid over them.
                let out = FakeSurface::new(scene, w.max(h), 3.7).output(w, h);
                let p = SurfacePlanes::from_model(&out, None, 1).expect("planes");
                let planes = vec![p.nx.clone(), p.ny.clone(), p.rho.clone(), p.sky.clone()];
                let mut first: Option<Vec<f32>> = None;
                for light in [
                    directional(315.0, 45.0, 20.0),
                    directional(90.0, 10.0, 100.0),
                ] {
                    let chain = chain_shown(
                        map_of(&light),
                        3.7,
                        RelightShow::SurfaceMap,
                        (None, None),
                        &planes,
                        (w, h),
                    );
                    let cpu = cpu_view(&chain, &img, &planes);
                    // The light is not read: the picture is the same for every light.
                    match &first {
                        None => first = Some(cpu.clone()),
                        Some(f) => assert_bit_equal("the surface map and the light", f, &cpu),
                    }
                    // The scene's true normals, as colour.
                    let n = w * h;
                    let u = w.max(h) as f64;
                    let mut truth = 0.0f64;
                    for y in 0..h {
                        for x in 0..w {
                            let a = (x as f64 + 0.5 - w as f64 / 2.0) / u;
                            let b = (y as f64 + 0.5 - h as f64 / 2.0) / u;
                            let hit = scene.hit(a, b).expect("a surface");
                            for c in 0..3 {
                                let want = (hit.normal[c] + 1.0) / 2.0;
                                truth = truth.max((f64::from(cpu[c * n + y * w + x]) - want).abs());
                            }
                        }
                    }
                    let device = device_view(dev, &chain, &img, &planes);
                    let parity = worst_abs(&device, &cpu);
                    eprintln!(
                        "{scene:?} {w} x {h}: Show surface map, CPU against the scene {truth:.2e} (gate {VIEW_TRUTH:.0e}), device against CPU {parity:.2e} (gate {L_BOUND:.0e})"
                    );
                    assert!(truth < VIEW_TRUTH, "{scene:?} {w} x {h}: {truth}");
                    assert!(parity < L_BOUND, "{scene:?} {w} x {h}: {parity}");
                    truth_worst = truth_worst.max(truth);
                    parity_worst = parity_worst.max(parity);
                }
            }
        }
    }
    eprintln!(
        "Show surface map: worst against the scene {truth_worst:.2e}, device against CPU {parity_worst:.2e}"
    );
}

/// Show light is `m L`: the CPU chain's picture is the twin's `L` times the mask plane, held to 0 to 1, and the device is the CPU's
/// within the bound; Point and Spot are compared device against CPU (their `L` needs the pixels' places).
#[test]
fn show_light_is_m_times_l_on_the_cpu_and_the_device() {
    let (mut truth_worst, mut parity_worst) = (0.0f64, 0.0f64);
    for dev in gpus() {
        if dev.mode.is_f16() {
            continue;
        }
        for size in SIZES {
            let (w, h) = (size, size * 3 / 4 + 1);
            let img = chains::camera_image(w, h, 0x6161 + size as u64);
            let n = w * h;
            let mask = mask_plane(w, h);
            for scene in [AnalyticScene::Hemisphere, AnalyticScene::Groove] {
                // The four planes, the mask (row 4) and `v` (row 5, Radius 20) for a Fill with occlusion.
                let mut planes = scene_planes(scene, w, h);
                planes.push(mask.clone());
                let out = FakeSurface::new(scene, w.max(h), 3.7).output(w, h);
                let sp = SurfacePlanes::from_model(&out, None, 1).expect("planes");
                planes.push(visibility(&sp.view(), 20.0, 1).codes());
                let lights = [
                    directional(315.0, 45.0, 20.0),
                    directional(90.0, 10.0, 0.0),
                    fill(137.5, 45.0, 40.0, 60.0),
                    fill(315.0, 90.0, 100.0, 100.0),
                    fill(0.0, 0.0, 0.0, 0.0),
                ];
                for light in lights {
                    let is_fill = matches!(light, Light::Fill(_));
                    let chain = chain_shown(
                        map_of(&light),
                        3.7,
                        RelightShow::Light,
                        (Some(4), is_fill.then_some(5)),
                        &planes,
                        (w, h),
                    );
                    let cpu = cpu_view(&chain, &img, &planes);
                    let twin = light_plane_vis(
                        &map_of(&light),
                        &planes[0],
                        &planes[1],
                        &planes[3],
                        is_fill.then(|| planes[5].as_slice()),
                    );
                    let mut truth = 0.0f64;
                    for i in 0..n {
                        let m = f64::from(mask[i]) / 65535.0;
                        let want = (m * twin[i]).clamp(0.0, 1.0);
                        for c in 0..3 {
                            truth = truth.max((f64::from(cpu[c * n + i]) - want).abs());
                        }
                    }
                    let device = device_view(dev, &chain, &img, &planes);
                    let parity = worst_abs(&device, &cpu);
                    eprintln!(
                        "{scene:?} {w} x {h} {light:?}: Show light, CPU against m L of the twin {truth:.2e} (gate {VIEW_TRUTH:.0e}), device against CPU {parity:.2e} (gate {L_BOUND:.0e})"
                    );
                    assert!(truth < VIEW_TRUTH, "{scene:?} {w} x {h} {light:?}: {truth}");
                    assert!(parity < L_BOUND, "{scene:?} {w} x {h} {light:?}: {parity}");
                    assert!(
                        cpu.iter().any(|v| *v > 0.1),
                        "{light:?}: Show light is dark"
                    );
                    truth_worst = truth_worst.max(truth);
                    parity_worst = parity_worst.max(parity);
                }
            }
            // Point and Spot read the pixels' places: the device against the CPU.
            let surface = scene_surface(AnalyticScene::Hemisphere, w, h);
            let mut planes = vec![
                surface.nx.clone(),
                surface.ny.clone(),
                surface.rho.clone(),
                surface.sky.clone(),
            ];
            planes.push(mask);
            let view = view_of(&surface);
            for light in [
                point([0.45, 0.4], 25.0, 60.0, 20.0),
                spot([0.3, 0.3], [0.6, 0.6], 25.0, 60.0, 50.0, 40.0, 20.0),
            ] {
                let chain = chain_shown(
                    LightMap::new(&light, &view),
                    surface.f_tilde,
                    RelightShow::Light,
                    (Some(4), None),
                    &planes,
                    (w, h),
                );
                let cpu = cpu_view(&chain, &img, &planes);
                let device = device_view(dev, &chain, &img, &planes);
                let parity = worst_abs(&device, &cpu);
                eprintln!(
                    "{w} x {h} {light:?}: Show light, device against CPU {parity:.2e} (gate {L_BOUND:.0e})"
                );
                assert!(parity < L_BOUND, "{w} x {h} {light:?}: {parity}");
                assert!(
                    cpu.iter().any(|v| *v > 0.05),
                    "{light:?}: Show light is dark"
                );
                parity_worst = parity_worst.max(parity);
            }
        }
    }
    eprintln!(
        "Show light: worst against the twin {truth_worst:.2e}, device against CPU {parity_worst:.2e}"
    );
}
