//! A DNG's opcodes on the device (`shaders/warp.wgsl`, `shaders/opcode_gain.wgsl`,
//! `kernels::opcode`, task DN-10, G16): the lens warps of R9 against `cpu::resample::resample_lens`
//! over a geometry from `LensGeometry::from_warp`, and the vignetting opcodes of R3's stage
//! (`GainMap`, `FixVignetteRadial`) against `cpu::opcode::OpcodeStage`.
//!
//! What is asserted (white 1.0, smooth content with gradients up to 0.02 per pixel):
//!
//! | Case | Asserted |
//! |---|---|
//! | rectilinear (radial, tangential, valid range, reciprocal, off-centre, CA planes), fisheye, a frame inside a larger image, a binned grid | at most [`BOUND`] against the CPU |
//! | the warp in tiles of three sizes, each from its own source rectangle | bit-identical to the whole output |
//! | `GainMap` and `FixVignetteRadial` on three planes, on a mosaic, with an area and a pitch | at most [`BOUND`] against the CPU |
//! | the gain field of a tile of a mosaic | bit-identical to the whole frame |
//!
//! The device is the lavapipe software Vulkan adapter in CI (`WGPU_BACKEND=vulkan`,
//! `YM_REQUIRE_GPU=1`).

mod common;
#[path = "denoise_common/mod.rs"]
mod denoise_common;
#[path = "front_common/mod.rs"]
mod front_common;

use common::exact::assert_tiles_equal_whole;
use common::{TestGpu, gpus};
use denoise_common::compare;
use front_common::on_device;
use ym_gpu::cpu::lens::{LensGeometry, LensSwitches, LensTags};
use ym_gpu::cpu::opcode::{GainMapOp, OpArea, OpcodeStage, ValueOp};
use ym_gpu::cpu::resample::resample_lens;
use ym_gpu::cpu::warp::{RectilinearPlane, WarpKind, WarpModel};
use ym_gpu::cpu::{Cfa, Mosaic, Placement, Rect, RgbImage};
use ym_gpu::device::StorageMode;
use ym_gpu::image::GpuImage;
use ym_gpu::kernels::opcode as kop;
use ym_gpu::stream::PassList;

/// The stated bound of G16 for the opcode kernels, in units of white.
const BOUND: f32 = 2e-5;

fn f32_device() -> Option<&'static TestGpu> {
    gpus().iter().find(|d| d.mode == StorageMode::F32)
}

/// A smooth three-plane scene (gradients up to about 0.02 per pixel).
fn scene(w: usize, h: usize) -> RgbImage {
    let mut img = RgbImage::new(w, h);
    for c in 0..3 {
        for y in 0..h {
            for x in 0..w {
                let (fx, fy, fc) = (x as f32, y as f32, c as f32);
                img.data[c * w * h + y * w + x] = 0.45
                    + 0.2 * (fx * 0.09 + fc).sin() * (fy * 0.07 - 0.3 * fc).cos()
                    + 0.1 * fx / w as f32;
            }
        }
    }
    img
}

fn plane(radial1: f64, radial3: f64) -> RectilinearPlane {
    let mut radial = [0.0; 15];
    radial[0] = 1.0;
    radial[1] = radial1;
    radial[3] = radial3;
    RectilinearPlane {
        radial,
        tangential: [0.0, 0.0],
        valid_range: [0.0, 1.0],
    }
}

struct Case {
    name: &'static str,
    w: usize,
    h: usize,
    geo: LensGeometry,
}

fn geometry(w: usize, h: usize, model: WarpModel, ca: bool) -> LensGeometry {
    LensGeometry::from_warp(
        w,
        h,
        model,
        true,
        ca,
        &LensTags::default(),
        LensSwitches::default(),
    )
    .expect("a geometry")
    .with_auto_crop()
}

fn cases() -> Vec<Case> {
    let (w, h) = (212usize, 150usize);
    let rect = |planes: Vec<RectilinearPlane>, reciprocal: bool, centre: [f64; 2]| {
        WarpModel::new(
            WarpKind::Rectilinear { planes, reciprocal },
            centre,
            w,
            h,
            (0, 0),
        )
        .expect("a model")
    };
    let mut tan = plane(0.02, 0.03);
    tan.tangential = [0.004, -0.006];
    let mut ranged = plane(0.05, 0.02);
    ranged.valid_range = [0.05, 0.7];
    let ca = vec![plane(0.021, 0.03), plane(0.02, 0.03), plane(0.019, 0.03)];
    let inside = WarpModel::new(
        WarpKind::Rectilinear {
            planes: vec![plane(0.04, 0.02)],
            reciprocal: false,
        },
        [0.5, 0.5],
        w + 24,
        h + 16,
        (12, 8),
    )
    .expect("a model");
    vec![
        Case {
            name: "radial",
            w,
            h,
            geo: geometry(w, h, rect(vec![plane(0.04, 0.02)], false, [0.5, 0.5]), true),
        },
        Case {
            name: "barrel (strong, crops)",
            w,
            h,
            geo: geometry(w, h, rect(vec![plane(-0.2, -0.1)], false, [0.5, 0.5]), true),
        },
        Case {
            name: "tangential, off-centre",
            w,
            h,
            geo: geometry(w, h, rect(vec![tan], false, [0.46, 0.55]), true),
        },
        Case {
            name: "valid range",
            w,
            h,
            geo: geometry(w, h, rect(vec![ranged], false, [0.5, 0.5]), true),
        },
        Case {
            name: "reciprocal",
            w,
            h,
            geo: geometry(w, h, rect(vec![plane(0.06, 0.02)], true, [0.5, 0.5]), true),
        },
        Case {
            name: "CA planes",
            w,
            h,
            geo: geometry(w, h, rect(ca.clone(), false, [0.5, 0.5]), true),
        },
        Case {
            name: "CA planes, CA on the mosaic",
            w,
            h,
            geo: geometry(w, h, rect(ca, false, [0.5, 0.5]), true).with_ca_on_mosaic(),
        },
        Case {
            name: "frame inside the list's image",
            w,
            h,
            geo: geometry(w, h, inside, true),
        },
        Case {
            name: "fisheye",
            w,
            h,
            geo: geometry(
                w,
                h,
                WarpModel::new(
                    WarpKind::Fisheye {
                        planes: vec![[1.0, 0.1, 0.02, 0.0]; 3],
                    },
                    [0.5, 0.5],
                    w,
                    h,
                    (0, 0),
                )
                .expect("a model"),
                true,
            ),
        },
        Case {
            name: "binned by 2",
            w: w / 2,
            h: h / 2,
            geo: geometry(
                w / 2,
                h / 2,
                rect(vec![plane(0.04, 0.02)], false, [0.5, 0.5]).binned(2),
                true,
            ),
        },
    ]
}

#[test]
fn warps_match_the_cpu() {
    let Some(dev) = f32_device() else { return };
    let mut worst = 0.0f32;
    for case in cases() {
        let (cw, ch) = case.geo.output_size();
        let img = scene(case.w, case.h);
        let out = Rect::whole(cw, ch);
        let want = resample_lens(&img, &case.geo, out).expect("cpu");
        let (i2, g2) = (img.clone(), case.geo.clone());
        let got = on_device(dev, move |ctx| kop::warp(ctx, &i2, &g2, out));
        assert_eq!((got.width, got.height), (cw, ch), "{}", case.name);
        let e = compare(&got.data, &want.data);
        eprintln!(
            "[opcode] warp {:<32} {cw} x {ch}: max {:e} mean {:e}",
            case.name, e.max, e.mean
        );
        worst = worst.max(e.max);
        assert!(e.max <= BOUND, "{}: {:e} at {}", case.name, e.max, e.at);
    }
    eprintln!("[opcode] warp: worst {worst:e} (bound {BOUND:e})");
}

#[test]
fn warp_tiles_equal_the_whole_output() {
    let Some(dev) = f32_device() else { return };
    let case = &cases()[5];
    let (cw, ch) = case.geo.output_size();
    let img = scene(case.w, case.h);
    let table = kop::WarpTable::from_geometry(&case.geo).expect("table");
    let whole = assert_tiles_equal_whole("warp tiles", cw, ch, 3, &[32, 64, 100], |out| {
        let src_rect = case.geo.source_rect(out);
        let sub = img.extract(src_rect);
        let table = table.clone();
        on_device(dev, move |ctx| {
            let input = GpuImage::upload_rgb(ctx, "src", &sub)?;
            let mut passes = PassList::new(ctx, "warp tile");
            let o = kop::encode_warp(
                &mut passes,
                &input,
                Rect::whole(sub.width, sub.height),
                &table,
                out,
            )?;
            let read = o.encode_read(&mut passes)?;
            let done = passes.submit()?.finish()?;
            o.take(&done, read)
        })
    });
    let want = resample_lens(&img, &case.geo, Rect::whole(cw, ch)).expect("cpu");
    let worst = compare(&whole, &want.data).max;
    eprintln!("[opcode] warp tiles: worst against the CPU {worst:e}");
    assert!(worst <= BOUND, "{worst:e}");
}

#[test]
fn a_geometry_of_sony_tables_is_refused_by_the_warp_kernel() {
    let t = LensTags {
        vignetting: vec![],
        distortion: vec![0, 30, 100, 220],
        ca: vec![],
    };
    let geo = LensGeometry::new(100, 80, &t, LensSwitches::default()).expect("lens");
    assert!(kop::WarpTable::from_geometry(&geo).is_err());
}

// ---------------------------------------------------------------------------------------------
// The gain field
// ---------------------------------------------------------------------------------------------

fn whole_area(w: usize, h: usize, planes: u32) -> OpArea {
    OpArea {
        top: 0,
        left: 0,
        bottom: h as u32,
        right: w as u32,
        plane: 0,
        planes,
        row_pitch: 1,
        col_pitch: 1,
    }
}

fn vignetting_stage(w: usize, h: usize, planes: u32, area: OpArea) -> OpcodeStage {
    let map = GainMapOp {
        area,
        points_v: 3,
        points_h: 4,
        spacing_v: 0.5,
        spacing_h: 1.0 / 3.0,
        origin_v: 0.0,
        origin_h: 0.0,
        map_planes: planes as usize,
        gains: (0..12 * planes as usize)
            .map(|i| 0.9 + 0.013 * (i % 11) as f32)
            .collect(),
    };
    OpcodeStage::new(
        vec![
            ValueOp::GainMap(map),
            ValueOp::FixVignetteRadial {
                k: [0.2, -0.08, 0.03, 0.0, 0.0],
                centre: [0.47, 0.52],
            },
        ],
        w,
        h,
        (0, 0),
        true,
    )
}

#[test]
fn the_gain_field_matches_the_cpu_on_three_planes() {
    let Some(dev) = f32_device() else { return };
    let (w, h) = (170usize, 121usize);
    let img = scene(w, h);
    for (name, area) in [
        ("whole", whole_area(w, h, 3)),
        (
            "an area with a pitch",
            OpArea {
                top: 4,
                left: 6,
                bottom: 110,
                right: 160,
                plane: 1,
                planes: 2,
                row_pitch: 2,
                col_pitch: 3,
            },
        ),
    ] {
        let stage = vignetting_stage(w, h, area.planes, area);
        let mut want = img.clone();
        stage.apply_rgb(&mut want, [1.0; 3]).expect("cpu");
        let (i2, s2) = (img.clone(), stage.clone());
        let got = on_device(dev, move |ctx| kop::gain(ctx, &i2, &s2));
        let e = compare(&got.data, &want.data);
        eprintln!(
            "[opcode] gain field, {name}: max {:e} mean {:e}",
            e.max, e.mean
        );
        assert!(e.max <= BOUND, "{name}: {:e} at {}", e.max, e.at);
    }
}

#[test]
fn the_gain_field_of_a_mosaic_tile_equals_the_frame() {
    let Some(dev) = f32_device() else { return };
    let (w, h) = (130usize, 94usize);
    let stage = vignetting_stage(w, h, 1, whole_area(w, h, 1));
    let mut frame = Mosaic::new(w, h, Cfa::RGGB);
    for (i, v) in frame.data.iter_mut().enumerate() {
        *v = 0.2 + 0.6 * ((i * 7919) % 1013) as f32 / 1013.0;
    }
    let mut want = frame.clone();
    stage.apply_mosaic(&mut want);
    let table = kop::GainTable::from_stage(&stage).expect("table");
    let whole = assert_tiles_equal_whole("gain tiles", w, h, 1, &[32, 50], |out| {
        let mut data = Vec::with_capacity(out.area());
        for y in out.y..out.y1() {
            data.extend_from_slice(&frame.data[y * w + out.x..y * w + out.x1()]);
        }
        let table = table.clone();
        on_device(dev, move |ctx| {
            let input = GpuImage::upload(
                ctx,
                "mosaic tile",
                out.w,
                out.h,
                1,
                &data,
                Placement::whole(w, h).offset(out.x, out.y),
            )?;
            let mut passes = PassList::new(ctx, "gain tile");
            let o = kop::encode_gain(&mut passes, &input, &table)?;
            let read = o.encode_read(&mut passes)?;
            let done = passes.submit()?.finish()?;
            o.take(&done, read)
        })
    });
    let e = compare(&whole, &want.data);
    eprintln!("[opcode] gain field of a mosaic: max {:e}", e.max);
    assert!(e.max <= BOUND, "{:e}", e.max);
}

#[test]
fn a_stage_with_other_opcodes_is_refused_by_the_gain_kernel() {
    let stage = OpcodeStage::new(
        vec![ValueOp::ScalePerRow(whole_area(4, 4, 1), vec![1.0; 4])],
        4,
        4,
        (0, 0),
        true,
    );
    assert!(kop::GainTable::from_stage(&stage).is_err());
}
