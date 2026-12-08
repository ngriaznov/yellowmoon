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
//! | a Point or Spot node | refused by name ("a Point Relight node is not on the device yet") |
//! | the `L` plane of Fill lights (directions, Spread 0 to 100, Occlusion 0 to 100) on a hemisphere, a plane, a ramp, a groove and random codes, with and without the visibility plane `v`, windows of 97, 160 and 256 px | at most [`L_BOUND`] (1e-5) from the twin |
//! | the picture after a Fill node, with Occlusion 0 and 60, the CPU on 1, 3 and 4 threads | at most [`LOGC4_GATE`] (2e-4) |
//! | `v` and the light | the device's `L(o = 1) / L(o = 0)` is `v` for any light, so `v` does not move with the light; Directional ignores a `v` row |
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
    RelightStep, Trim,
};
use ym_color::grade::GradeParams;
use ym_color::mask::{MaskKind, MaskRow, NodeMasks, PhotoFrame, PhotoMap};
use ym_color::mask_raster::CpuPlanes;
use ym_color::plan::{MAIN_NODE, PictureSource, PlanGraph, PlanNode, Stop as PlanStop, compile};
use ym_color::relight::{Directional, Fill, Light, LightMap, Point, Spot};
use ym_color::relight_occlusion::visibility;
use ym_color::relight_scene::{AnalyticScene, FakeSurface};
use ym_color::relight_surface::SurfacePlanes;
use ym_gpu::cpu::RgbImage;
use ym_gpu::cpu::relight::{light_plane, light_plane_vis};
use ym_gpu::kernels::PixelData;
use ym_gpu::kernels::color::{ColorOutput, PreparedChain, Stop};
use ym_gpu::kernels::mask_raster::RasterPlanes;
use ym_gpu::kernels::relight::{LightKernel, SurfaceRows, light_plane_host, light_plane_host_vis};
use ym_gpu::queue::{JobSpec, Priority};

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
    let out = FakeSurface::new(scene, w.max(h), 3.7).output(w, h);
    let p = SurfacePlanes::from_model(&out, None, 1).expect("planes");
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
    vec![p.nx, p.ny, p.rho, sky]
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
    size: (usize, usize),
) -> ColorChain {
    chain_with(light, params, mask_plane, None, planes, size)
}

/// [`chain_of`] with a visibility row: the raster row of `v` (a Fill with Occlusion reads it; `planes[4]` is that plane).
fn chain_with(
    light: Option<&Light>,
    params: &NodeParams,
    mask_plane: Option<usize>,
    vis: Option<usize>,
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
        f_tilde: 3.7,
        median_depth: 1.0,
        valid: w,
    };
    let extra = planes.get(4).map(|v| (7u64, v.as_slice()));
    p.rasters = surface.raster_set(extra);
    if let Some(l) = light {
        p.relights.insert(
            2,
            RelightStep {
                map: Arc::new(map_of(l)),
                f_tilde: 3.7,
                rows: [0, 1, 2, 3],
                vis,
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

#[test]
fn a_type_with_no_kernel_is_refused_by_name_and_the_plan_stays_the_cpus() {
    let (w, h) = (32usize, 24usize);
    let planes = scene_planes(AnalyticScene::Plane, w, h);
    let lights = [
        (
            "Point",
            Light::Point(Point {
                position: [0.3, 0.3],
                height: 25.0,
                reach: 15.0,
                softness: 20.0,
            }),
        ),
        (
            "Spot",
            Light::Spot(Spot {
                position: [0.3, 0.3],
                target: [0.6, 0.6],
                height: 25.0,
                reach: 15.0,
                beam_deg: 50.0,
                beam_edge: 40.0,
                softness: 20.0,
            }),
        ),
    ];
    for dev in gpus() {
        for (name, light) in &lights {
            let chain = chain_of(Some(light), &busy(), None, &planes, (w, h));
            let text = dev
                .gpu
                .run(JobSpec::new(Priority::Viewport), move |ctx, _| {
                    Ok(PreparedChain::new(ctx, &chain)
                        .err()
                        .map(|e| e.to_string())
                        .unwrap_or_default())
                })
                .expect("job");
            assert!(
                text.contains(&format!("a {name} Relight node is not on the device yet")),
                "{name}: {text}"
            );
        }
    }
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
                    let chain = chain_with(Some(&light), &busy(), None, Some(4), &planes, (w, h));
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
    let chain = chain_with(
        Some(&fill(0.0, 0.0, 20.0, 60.0)),
        &busy(),
        None,
        Some(4),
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
