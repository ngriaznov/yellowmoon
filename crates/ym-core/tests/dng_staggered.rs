//! Staggered layouts and `DefaultScale` (`docs/38-dng-input.md` sections 6.4, 21 and 31, task DN-11).
//!
//! The reference is independent of the renderer: a smooth analytic scene `f(X, Y)` on the square-pixel
//! output grid. A synthetic file stores `f` at the *physical* position of every photosite, as the
//! specification places it (`CFALayout` 2 to 9: the second, fourth, ... row or column is half a pixel
//! off the grid) and scaled by `DefaultScale` (stored pixel to square pixel); the file is rendered
//! through the real pipeline (decode, plan, the raw stages, R9) and compared with `f` sampled at the
//! centres of the output pixels. The same render with the half-pixel shift taken out of the plan is
//! the control: the test needs the shift.
//!
//! What is asserted, and the measured numbers (printed with `--nocapture`):
//!
//! * every layout code 2 to 9 on a one-plane mosaic (no demosaic: the geometry alone), at the scales
//!   the specification's note gives (a factor of 2 between the two for 2 to 5), with the frame's
//!   first row and column on each parity (an odd `ActiveArea` and an odd `DefaultCropOrigin`);
//! * a rectangular layout with `DefaultScale` other than 1, one-plane and LinearRaw;
//! * the same through method G on a three-colour staggered mosaic;
//! * the size is one number everywhere: the plan, the image at `k = 1` and at `k > 1`, the probe's
//!   estimate;
//! * the fit view (`k = 2`) is the same picture at half the size.

use std::sync::Arc;

use ym_core::auto::meta_image_size;
use ym_core::pipeline::raw::{
    FrameData, RawParams, RawPlan, generic_demosaic, mosaic_rgb, reduced_rgb,
};
use ym_gpu::cpu::RgbImage;
use ym_gpu::cpu::detail::NoiseReduction;
use ym_gpu::cpu::grid::{PixelGrid, Shifts};
use ym_gpu::cpu::sharpen::SharpenParams;
use ym_gpu::queue::CancelToken;
use ym_noise::model::NoiseModel;
use ym_raw::decode::{DecodeOptions, RawImage, decode_bytes};
use ym_raw::testgen::dng::{DngBuilder, DngCfa};

const TAU: f64 = std::f64::consts::TAU;

/// The scene: plane `c` at the output-grid position `(x, y)`, in 0 to 1. Wavelengths of 70 and 90
/// pixels, so a half pixel of misplacement is 1.6e-2 of white at the steepest point.
fn scene(c: usize, x: f64, y: f64) -> f64 {
    let c = c as f64;
    0.45 + 0.2 * (TAU * x / 70.0 + 0.4 * c).sin() * (TAU * y / 90.0 - 0.3 * c).cos()
        + 0.05 * x / 100.0
        + 0.03 * y / 100.0
}

fn params() -> RawParams {
    RawParams {
        g0: [1.0; 3],
        neural_demosaic: false,
        highlight_recovery: false,
        lens_corrections: true,
        chromatic_aberration: true,
        vignetting: true,
        noise_reduction: NoiseReduction {
            luminance: 0.0,
            color: 0.0,
            detail: 0.0,
        },
        sharpen: SharpenParams {
            amount: 0.0,
            radius_px: 0.8,
        },
        iso: 100.0,
        noise: NoiseModel {
            a: 2.0e-5,
            b: 1.0e-8,
            delta: [0.0; 4],
            sigma_row: 0.0,
            q: 1.0 / 65535.0,
        },
        diffraction: None,
    }
}

/// How a case lays out its file.
#[derive(Clone)]
struct Spec {
    name: String,
    /// `CFALayout`.
    layout: u8,
    /// `DefaultScale`, horizontal and vertical.
    scale: [f64; 2],
    /// The stored size.
    size: (u32, u32),
    /// `ActiveArea` as top, left, bottom, right.
    active: Option<[u32; 4]>,
    /// `DefaultCropOrigin` and `DefaultCropSize`, relative to the active area.
    crop: Option<([u32; 2], [u32; 2])>,
    /// A one-plane mosaic, a three-plane LinearRaw file or a Bayer mosaic of three colours.
    kind: Kind,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Mono,
    Linear,
    Bayer,
}

fn offsets(layout: u8) -> Shifts {
    Shifts::of_layout(layout).expect("a layout of the specification")
}

impl Spec {
    /// The origin of the active area and the area's size.
    fn area(&self) -> ((u32, u32), (u32, u32)) {
        let (w, h) = self.size;
        match self.active {
            Some([t, l, b, r]) => ((l, t), (r - l, b - t)),
            None => ((0, 0), (w, h)),
        }
    }

    /// The crop's origin and size, relative to the active area.
    fn crop_rel(&self) -> ((u32, u32), (u32, u32)) {
        let (_, (aw, ah)) = self.area();
        match self.crop {
            Some((o, s)) => ((o[0], o[1]), (s[0], s[1])),
            None => ((0, 0), (aw, ah)),
        }
    }

    /// The size the render must have: the crop at the scale, each side rounded.
    fn output(&self) -> (usize, usize) {
        let (_, (cw, ch)) = self.crop_rel();
        (
            (f64::from(cw) * self.scale[0]).round() as usize,
            (f64::from(ch) * self.scale[1]).round() as usize,
        )
    }

    /// The physical position, in stored pixels from the active area's corner, of the photosite in
    /// column `c` and row `r` (counted from that corner), by the specification's words: the even
    /// (counting from one) rows and columns are offset by half a pixel.
    fn site(&self, c: i64, r: i64) -> (f64, f64) {
        let s = offsets(self.layout);
        let (pr, pc) = (f64::from((r & 1) as i32), f64::from((c & 1) as i32));
        (
            c as f64 + 0.5 + f64::from(s.row_dx) * pr + f64::from(s.col_dx) * pc,
            r as f64 + 0.5 + f64::from(s.row_dy) * pr + f64::from(s.col_dy) * pc,
        )
    }

    fn plane_of(&self, c: i64, r: i64, bayer: bool) -> usize {
        if bayer {
            // RGGB, anchored at the active area's corner.
            [0, 1, 1, 2][((r & 1) * 2 + (c & 1)) as usize]
        } else {
            0
        }
    }

    /// The file: every photosite holds the scene of its plane at its physical position.
    fn build(&self) -> Vec<u8> {
        let (w, h) = self.size;
        let ((al, at), _) = self.area();
        let bayer = self.kind == Kind::Bayer;
        let planes = if self.kind == Kind::Linear { 3 } else { 1 };
        let mut samples = Vec::with_capacity(w as usize * h as usize * planes);
        for y in 0..i64::from(h) {
            for x in 0..i64::from(w) {
                let (c, r) = (x - i64::from(al), y - i64::from(at));
                let (u, v) = self.site(c, r);
                // Stored pixels to the output grid: the scale.
                let (px, py) = (u * self.scale[0], v * self.scale[1]);
                if planes == 3 {
                    for p in 0..3 {
                        samples.push((scene(p, px, py) * 65_535.0).round());
                    }
                } else {
                    samples.push((scene(self.plane_of(c, r, bayer), px, py) * 65_535.0).round());
                }
            }
        }
        let mut b = match self.kind {
            Kind::Linear => DngBuilder::linear(w, h, 3),
            Kind::Mono => DngBuilder::cfa(w, h, DngCfa::single(1, 1).with_layout(self.layout)),
            Kind::Bayer => DngBuilder::cfa(w, h, DngCfa::bayer("RGGB").with_layout(self.layout)),
        }
        .samples(samples);
        if let Some(a) = self.active {
            b = b.active_area(a);
        }
        b.default_crop = self.crop;
        b.default_scale = Some(self.scale);
        b.build()
    }

    /// The reference at output pixel `(i, j)` of plane `p`: the scene at the pixel's centre.
    fn reference(&self, p: usize, i: usize, j: usize) -> f64 {
        let ((ox, oy), _) = self.crop_rel();
        scene(
            p,
            f64::from(ox) * self.scale[0] + i as f64 + 0.5,
            f64::from(oy) * self.scale[1] + j as f64 + 0.5,
        )
    }
}

struct Rendered {
    img: RgbImage,
    plan: RawPlan,
    raw: Arc<RawImage>,
}

/// The pipeline up to and including R9 at `1/k`, with the stagger of the plan left in or taken out.
fn render(spec: &Spec, k: usize, shift: bool) -> Rendered {
    let raw = Arc::new(decode_bytes(&spec.build(), &DecodeOptions::default()).expect("decodes"));
    let frame = FrameData::new(&raw).expect("frame");
    let params = params();
    let mut plan = RawPlan::new(&raw, &frame, &params).expect("plan");
    if !shift {
        let lens = plan.lens.take().expect("the plan has R9");
        let g = *lens.grid().expect("a grid");
        let flat = PixelGrid::new(g.scale, Shifts::NONE, g.origin);
        plan.lens = Some(lens.with_grid(flat));
    }
    let cancel = CancelToken::new();
    let img = if frame.reduced {
        reduced_rgb(&frame, &plan, &params, k, &cancel).expect("render")
    } else {
        let full =
            generic_demosaic(&frame, None, &NoiseModel::new(0.0, 0.0), &cancel).expect("method G");
        mosaic_rgb(&full, &plan, &params, k, &cancel).expect("render")
    };
    Rendered { img, plan, raw }
}

/// The largest and the mean absolute error of `r` against the scene, away from the border.
fn error(spec: &Spec, r: &Rendered, margin: usize) -> (f64, f64) {
    let (w, h) = (r.img.width, r.img.height);
    let (mut worst, mut sum, mut n) = (0.0f64, 0.0f64, 0usize);
    let planes = if spec.kind == Kind::Mono { 1 } else { 3 };
    for p in 0..planes {
        for j in margin..h - margin {
            for i in margin..w - margin {
                let got = f64::from(r.img.data[p * w * h + j * w + i]);
                let e = (got - spec.reference(p, i, j)).abs();
                worst = worst.max(e);
                sum += e;
                n += 1;
            }
        }
    }
    (worst, sum / n as f64)
}

fn mono(layout: u8, scale: [f64; 2]) -> Spec {
    Spec {
        name: format!("layout {layout}, scale {:.3} x {:.3}", scale[0], scale[1]),
        layout,
        scale,
        size: (120, 96),
        active: None,
        crop: None,
        kind: Kind::Mono,
    }
}

/// The scale a layout usually has: the specification's note says the two values of `DefaultScale`
/// differ by a factor of 2 for layouts 2 to 5 (the shifted axis has half the pitch of the other);
/// 6 to 9 are square.
fn usual_scale(layout: u8) -> [f64; 2] {
    match layout {
        2 | 3 => [1.0, 2.0],
        4 | 5 => [2.0, 1.0],
        _ => [1.0, 1.0],
    }
}

/// With the shift the error is the interpolation's; without it, the half pixel.
const WITH_SHIFT: f64 = 6e-4;
const WITHOUT_SHIFT_AT_LEAST: f64 = 4e-3;

fn check(spec: &Spec, must_need_shift: bool) -> (f64, f64, f64) {
    let on = render(spec, 1, true);
    let (w, h) = spec.output();
    assert_eq!(
        (on.img.width, on.img.height),
        (w, h),
        "{}: the picture's size",
        spec.name
    );
    assert_eq!(
        (on.plan.out_w, on.plan.out_h),
        (w, h),
        "{}: the plan's size",
        spec.name
    );
    assert_eq!(
        on.plan.out_size_at(1),
        (w, h),
        "{}: out_size_at(1)",
        spec.name
    );
    assert_eq!(
        meta_image_size(&on.raw.meta),
        (w, h),
        "{}: the probe's estimate",
        spec.name
    );
    let (worst, mean) = error(spec, &on, 6);
    let off = render(spec, 1, false);
    let (worst_off, mean_off) = error(spec, &off, 6);
    println!(
        "  {:<46} {} x {}: shift on worst {worst:.2e} mean {mean:.2e}; off worst {worst_off:.2e} mean {mean_off:.2e}",
        spec.name, w, h
    );
    assert!(worst <= WITH_SHIFT, "{}: {worst:e}", spec.name);
    if must_need_shift {
        assert!(
            worst_off >= WITHOUT_SHIFT_AT_LEAST,
            "{}: without the shift {worst_off:e}",
            spec.name
        );
    }
    (worst, mean, worst_off)
}

#[test]
fn every_staggered_layout_renders_with_the_shift_and_not_without_it() {
    println!("one-plane mosaics, the scene against the render (units of white):");
    let (mut w_on, mut m_on, mut w_off) = (0.0f64, 0.0f64, f64::MAX);
    let mut n = 0.0;
    for layout in 2..=9u8 {
        let (a, b, c) = check(&mono(layout, usual_scale(layout)), true);
        w_on = w_on.max(a);
        m_on += b;
        w_off = w_off.min(c);
        n += 1.0;
    }
    println!(
        "layouts 2 to 9: worst with the shift {w_on:.2e}, mean {:.2e}, smallest worst without it {w_off:.2e}",
        m_on / n
    );
}

#[test]
fn the_frames_first_row_and_column_may_sit_on_either_parity() {
    println!("an odd ActiveArea and an odd DefaultCropOrigin move the layout's numbering:");
    for layout in [2u8, 5, 7, 8] {
        let mut s = mono(layout, usual_scale(layout));
        s.name = format!("{} with an odd active area", s.name);
        s.active = Some([1, 3, 95, 119]);
        check(&s, true);
        let mut s = mono(layout, usual_scale(layout));
        s.name = format!("{} with an odd crop origin", s.name);
        s.active = Some([2, 2, 94, 118]);
        s.crop = Some(([5, 3], [100, 80]));
        check(&s, true);
    }
}

#[test]
fn a_scale_alone_and_square_roots_of_two() {
    println!("DefaultScale other than 1 on a rectangular layout:");
    for scale in [[1.5, 1.0], [0.75, 1.25], [2.0, 0.5], [1.414, 0.707]] {
        check(&mono(1, scale), false);
    }
    // A stored array with the specification's other usual scale, near the pixel-count-preserving
    // pair (1/sqrt 2, sqrt 2).
    check(&mono(2, [0.707, 1.414]), true);
    check(&mono(4, [1.414, 0.707]), true);
    let linear = Spec {
        name: "LinearRaw, scale 2 x 1".into(),
        layout: 1,
        scale: [2.0, 1.0],
        size: (120, 96),
        active: None,
        crop: None,
        kind: Kind::Linear,
    };
    check(&linear, false);
}

#[test]
fn a_three_colour_mosaic_goes_through_method_g_then_the_shift() {
    println!("RGGB mosaics, method G on the stored grid, then R9 (demosaic error included):");
    for layout in [2u8, 4, 6, 9] {
        let s = Spec {
            name: format!("RGGB layout {layout}"),
            layout,
            scale: usual_scale(layout),
            size: (120, 96),
            active: None,
            crop: None,
            kind: Kind::Bayer,
        };
        let on = render(&s, 1, true);
        let (w, h) = s.output();
        assert_eq!((on.img.width, on.img.height), (w, h));
        let (worst, mean) = error(&s, &on, 8);
        let off = render(&s, 1, false);
        let (worst_off, mean_off) = error(&s, &off, 8);
        println!(
            "  {:<46} {w} x {h}: shift on worst {worst:.2e} mean {mean:.2e}; off worst {worst_off:.2e} mean {mean_off:.2e}",
            s.name
        );
        // Method G reconstructs on the rectangular grid, so a colour is placed by its neighbours'
        // stored positions; the shift in R9 corrects what the geometry knows (see section 31).
        assert!(worst < 3.0e-2, "{}: {worst:e}", s.name);
    }
}

#[test]
fn the_fit_view_is_the_same_picture_at_half_the_size() {
    println!("k = 2 against the scene at the bins' centres:");
    for (layout, scale) in [
        (2u8, [1.0, 2.0]),
        (4, [2.0, 1.0]),
        (1, [1.5, 1.0]),
        (6, [1.0, 1.0]),
    ] {
        let s = mono(layout, scale);
        let one = render(&s, 1, true);
        let two = render(&s, 2, true);
        let want = one.plan.out_size_at(2);
        assert_eq!((two.img.width, two.img.height), want, "{}", s.name);
        let (ow, oh) = (one.img.width, one.img.height);
        assert!(
            (two.img.width as i64 - ow as i64 / 2).abs() <= 1
                && (two.img.height as i64 - oh as i64 / 2).abs() <= 1,
            "{}: {}x{} against half of {ow}x{oh}",
            s.name,
            two.img.width,
            two.img.height
        );
        // The pixel (i, j) at 1/2 is centred at (2 (i + 0.5), 2 (j + 0.5)) of the full output.
        let (w, h) = (two.img.width, two.img.height);
        let mut worst = 0.0f64;
        for j in 4..h - 4 {
            for i in 4..w - 4 {
                let got = f64::from(two.img.data[j * w + i]);
                let at = scene(0, 2.0 * (i as f64 + 0.5), 2.0 * (j as f64 + 0.5));
                worst = worst.max((got - at).abs());
            }
        }
        println!("  {:<46} {w} x {h}: worst {worst:.2e}", s.name);
        // A bin averages a 2 by 2 block of the scene: its curvature's share, 1.6e-3 / 2 per pixel
        // squared of the bin's spread, and the mean offset of the stagger.
        assert!(worst < 2.5e-3, "{}: {worst:e}", s.name);
    }
}
