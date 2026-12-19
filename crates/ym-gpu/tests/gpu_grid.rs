//! The pixel grid of R9 on the device (`shaders/grid.wgsl`, `kernels::grid`, task DN-11, G16):
//! `DefaultScale` and the staggered layouts of a DNG, in the lens kernel and the warp kernel,
//! against `cpu::resample::resample_lens`.
//!
//! What is asserted (white 1.0, smooth content with gradients up to 0.02 per pixel):
//!
//! | Case | Asserted |
//! |---|---|
//! | `CFALayout` 2 to 9 with their usual scales, with each parity of the frame's origin | at most [`BOUND`] against the CPU |
//! | a scale alone (up, down, fractional, per axis), a scale with Sony's distortion table, a scale and a stagger with a warp, a binned staggered frame | at most [`BOUND`] against the CPU |
//! | the table kernel and the warp kernel in tiles of three sizes, each from its own source rectangle | bit-identical to the whole output |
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
use ym_gpu::cpu::grid::{PixelGrid, Ratio, Shifts};
use ym_gpu::cpu::lens::{LensGeometry, LensSwitches, LensTags};
use ym_gpu::cpu::resample::resample_lens;
use ym_gpu::cpu::warp::{RectilinearPlane, WarpKind, WarpModel};
use ym_gpu::cpu::{Rect, RgbImage};
use ym_gpu::device::StorageMode;
use ym_gpu::image::GpuImage;
use ym_gpu::kernels::lens as klens;
use ym_gpu::kernels::opcode as kop;
use ym_gpu::stream::PassList;

/// The stated bound of G16 for these kernels, in units of white.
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

fn ratio(n: u32, d: u32) -> Ratio {
    Ratio::new(n, d).expect("a ratio")
}

fn grid(layout: u8, scale: [Ratio; 2], origin: [u8; 2]) -> PixelGrid {
    PixelGrid::new(scale, Shifts::of_layout(layout).expect("layout"), origin)
}

struct Case {
    name: String,
    w: usize,
    h: usize,
    geo: LensGeometry,
}

fn sony_tags() -> LensTags {
    LensTags {
        vignetting: vec![],
        distortion: vec![0, 30, 100, 220, 380, 600],
        ca: vec![],
    }
}

fn warp(w: usize, h: usize) -> LensGeometry {
    let mut radial = [0.0; 15];
    radial[0] = 1.0;
    radial[1] = 0.03;
    radial[3] = 0.02;
    let plane = RectilinearPlane {
        radial,
        tangential: [0.002, -0.003],
        valid_range: [0.0, 1.0],
    };
    let model = WarpModel::new(
        WarpKind::Rectilinear {
            planes: vec![plane],
            reciprocal: false,
        },
        [0.5, 0.5],
        w,
        h,
        (0, 0),
    )
    .expect("a model");
    LensGeometry::from_warp(
        w,
        h,
        model,
        true,
        false,
        &LensTags::default(),
        LensSwitches::default(),
    )
    .expect("geometry")
}

fn cases() -> Vec<Case> {
    let (w, h) = (130usize, 94usize);
    let id = |g: PixelGrid| LensGeometry::identity(w, h).with_grid(g);
    let mut v = Vec::new();
    // The usual scales of the layouts: 2 to 5 differ by a factor of 2 (the shifted axis's pitch is
    // half the other's), 6 to 9 are square.
    for layout in 2..=9u8 {
        let scale = match layout {
            2 | 3 => [ratio(1, 1), ratio(2, 1)],
            4 | 5 => [ratio(2, 1), ratio(1, 1)],
            _ => [ratio(1, 1), ratio(1, 1)],
        };
        for origin in [[0u8, 0u8], [1, 0], [0, 1]] {
            v.push(Case {
                name: format!("layout {layout} origin {origin:?}"),
                w,
                h,
                geo: id(grid(layout, scale, origin)),
            });
        }
    }
    for (name, scale) in [
        ("scale 3/2, 1", [ratio(3, 2), ratio(1, 1)]),
        ("scale 1/2, 5/7", [ratio(1, 2), ratio(5, 7)]),
        ("scale 1414/1000 both", [ratio(1414, 1000); 2]),
    ] {
        v.push(Case {
            name: name.into(),
            w,
            h,
            geo: id(grid(1, scale, [0, 0])),
        });
    }
    let sony = |g: PixelGrid| {
        LensGeometry::new(w, h, &sony_tags(), LensSwitches::default())
            .expect("lens")
            .with_grid(g)
            .with_auto_crop()
    };
    v.push(Case {
        name: "Sony distortion, scale 3/2 x 1".into(),
        w,
        h,
        geo: sony(grid(1, [ratio(3, 2), ratio(1, 1)], [0, 0])),
    });
    v.push(Case {
        name: "Sony distortion, layout 4, scale 2 x 1".into(),
        w,
        h,
        geo: sony(grid(4, [ratio(2, 1), ratio(1, 1)], [1, 1])),
    });
    v.push(Case {
        name: "warp, layout 2, scale 1 x 2".into(),
        w,
        h,
        geo: warp(w, h)
            .with_grid(grid(2, [ratio(1, 1), ratio(2, 1)], [0, 1]))
            .with_auto_crop(),
    });
    v.push(Case {
        name: "warp, layout 7, scale 5/4".into(),
        w,
        h,
        geo: warp(w, h)
            .with_grid(grid(7, [ratio(5, 4); 2], [1, 0]))
            .with_auto_crop(),
    });
    v.push(Case {
        name: "binned by 2, layout 6".into(),
        w: w / 2,
        h: h / 2,
        geo: LensGeometry::identity(w / 2, h / 2)
            .with_grid(grid(6, [ratio(1, 1), ratio(1, 1)], [0, 0]).binned_by(2)),
    });
    v
}

fn use_warp(geo: &LensGeometry) -> bool {
    geo.warp_for_device().is_some()
}

/// One resample of `out` on the device, through whichever kernel the geometry takes.
fn device_resample(dev: &TestGpu, img: &RgbImage, geo: &LensGeometry, out: Rect) -> RgbImage {
    let (i2, g2) = (img.clone(), geo.clone());
    if use_warp(geo) {
        on_device(dev, move |ctx| kop::warp(ctx, &i2, &g2, out))
    } else {
        on_device(dev, move |ctx| klens::lens(ctx, &i2, &g2, out))
    }
}

#[test]
fn the_grid_matches_the_cpu() {
    let Some(dev) = f32_device() else { return };
    let mut worst = 0.0f32;
    for case in cases() {
        let (cw, ch) = case.geo.output_size();
        let img = scene(case.w, case.h);
        let out = Rect::whole(cw, ch);
        let want = resample_lens(&img, &case.geo, out).expect("cpu");
        let got = device_resample(dev, &img, &case.geo, out);
        assert_eq!((got.width, got.height), (cw, ch), "{}", case.name);
        let e = compare(&got.data, &want.data);
        eprintln!(
            "[grid] {:<44} {cw} x {ch}: max {:e} mean {:e}",
            case.name, e.max, e.mean
        );
        worst = worst.max(e.max);
        assert!(e.max <= BOUND, "{}: {:e} at {}", case.name, e.max, e.at);
    }
    eprintln!("[grid] worst {worst:e} (bound {BOUND:e})");
}

#[test]
fn tiles_equal_the_whole_output() {
    let Some(dev) = f32_device() else { return };
    let all = cases();
    let pick = |name: &str| all.iter().find(|c| c.name == name).expect(name);
    for name in [
        "layout 2 origin [1, 0]",
        "layout 4 origin [0, 1]",
        "layout 8 origin [0, 0]",
        "scale 1/2, 5/7",
        "Sony distortion, layout 4, scale 2 x 1",
        "warp, layout 2, scale 1 x 2",
    ] {
        let case = pick(name);
        let (cw, ch) = case.geo.output_size();
        let img = scene(case.w, case.h);
        let whole = assert_tiles_equal_whole(name, cw, ch, 3, &[32, 64, 100], |out| {
            let src_rect = case.geo.source_rect(out);
            let sub = img.extract(src_rect);
            let geo = case.geo.clone();
            on_device(dev, move |ctx| {
                let input = GpuImage::upload_rgb(ctx, "src", &sub)?;
                let window = Rect::whole(sub.width, sub.height);
                let mut passes = PassList::new(ctx, "grid tile");
                let o = if geo.warp_for_device().is_some() {
                    let table = kop::WarpTable::from_geometry(&geo)?;
                    kop::encode_warp(&mut passes, &input, window, &table, out)?
                } else {
                    let table = klens::LensTable::from_geometry(&geo)?;
                    klens::encode_lens(&mut passes, &input, window, &table, out)?
                };
                let read = o.encode_read(&mut passes)?;
                let done = passes.submit()?.finish()?;
                o.take(&done, read)
            })
        });
        let want = resample_lens(&img, &case.geo, Rect::whole(cw, ch)).expect("cpu");
        let worst = compare(&whole, &want.data).max;
        eprintln!("[grid] tiles {name}: worst against the CPU {worst:e}");
        assert!(worst <= BOUND, "{name}: {worst:e}");
    }
}
