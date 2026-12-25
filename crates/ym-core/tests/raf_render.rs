//! A Fujifilm RAF through the whole program (`docs/39-fuji-raf.md` sections 3 and 4): the route and the
//! profile, the white scale of a borrowed profile, the exposure offset, the lens tables, the card and
//! the caches, on synthetic X-Trans and Bayer files.
mod common;

use std::io::Write as _;
use std::sync::Arc;

use common::*;
use ym_color::display::OutputTarget;
use ym_core::dng_route::{ColorRoute, camera_gain_ev, color_route_of, route_name};
use ym_core::pipeline::{
    ComputeDevice, FrameOptions, FullImage, FullRequest, FullTarget, NeutralOnly, PhotoSource,
    RenderOptions, RenderedFrame, Renderer, ViewportMode, ViewportRect, ViewportState,
};
use ym_core::settings::DevelopSettings;
use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
use ym_gpu::queue::CancelToken;
use ym_raw::layout::CfaColor;
use ym_raw::raf::RafLensTables;
use ym_raw::raf::codec::CodecMosaic;
use ym_raw::testgen::raf::RafBuilder;

const W: u32 = 1200;
const H: u32 = 804;
/// The white level of a 14-bit RAF and the black level the builders below write.
const BLACK: f64 = 1024.0;
const WHITE: f64 = 16383.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mosaic {
    XTrans,
    Bayer,
}

const BOTH: [Mosaic; 2] = [Mosaic::XTrans, Mosaic::Bayer];

/// A synthetic RAF to write: a scene of patches under a light of `cct_k`, as `model` would record it.
#[derive(Clone)]
struct Shot {
    mosaic: Mosaic,
    model: &'static str,
    cct_k: f64,
    level: f64,
    layout: Layout,
    exposure: (i16, i16),
    lens: RafLensTables,
}

impl Shot {
    fn new(mosaic: Mosaic, model: &'static str) -> Self {
        Self {
            mosaic,
            model,
            cct_k: 5200.0,
            level: 0.3,
            layout: Layout::Patchwork,
            exposure: (-72, 100),
            lens: RafLensTables::default(),
        }
    }

    fn builder(&self) -> RafBuilder {
        let white = light("fujifilm-x-t3", self.cct_k);
        let scene = Scene::new(W, H, white, self.layout, self.level);
        let empty = vec![0u16; (W * H) as usize];
        let mut b = match self.mosaic {
            Mosaic::XTrans => RafBuilder::xtrans(W, H, 14, &empty),
            Mosaic::Bayer => RafBuilder::bayer(W, H, 14, &empty),
        };
        let cfa = b.codec_mosaic();
        let samples: Vec<u16> = (0..H)
            .flat_map(|y| (0..W).map(move |x| (x, y)))
            .map(|(x, y)| {
                let plane = match match &cfa {
                    CodecMosaic::XTrans(t) => t[((y % 6) * 6 + x % 6) as usize],
                    CodecMosaic::Bayer(p) => p.color_at(x as usize, y as usize),
                } {
                    CfaColor::Red => 0,
                    CfaColor::Blue => 2,
                    _ => 1,
                };
                let v = BLACK + scene.signal(x, y, plane).clamp(0.0, 1.0) * (WHITE - BLACK);
                v.round() as u16
            })
            .collect();
        b.strip = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        b.model = self.model.to_owned();
        b.black = vec![BLACK as u32; b.black.len()];
        let green = 1000.0;
        // A RAF states gains, green first: the inverse of the light's camera values.
        b.as_shot = [
            green as u32,
            (green / white[0]).round() as u32,
            (green / white[2]).round() as u32,
        ];
        b.exposure = self.exposure;
        b.lens = self.lens.clone();
        b
    }

    fn open(&self) -> Developed {
        let dir = tempfile::tempdir().expect("temp dir");
        // The session takes files by name; the reader knows a RAF by its first bytes.
        std::fs::write(dir.path().join("DSCF0001.ARW"), self.builder().build()).expect("write");
        Developed::open(dir)
    }
}

/// The nine knots of the X layout, with the pitch of this frame.
fn table(columns: &[&dyn Fn(f64) -> f64]) -> Vec<[i32; 2]> {
    let rational = |v: f64| [(v * 1e6).round() as i32, 1_000_000];
    let radii: Vec<f64> = (1..=9).map(|k| (f64::from(k) / 8.0).sqrt()).collect();
    let hd = f64::from(W - 8).hypot(f64::from(H - 4)) / 2.0;
    let mut out = vec![rational(hd / 9.0)];
    out.extend(radii.iter().map(|&r| rational(r)));
    for f in columns {
        out.extend(radii.iter().map(|&r| rational(f(r))));
    }
    out
}

/// 55 % of the light left at the corner.
fn vignetting() -> Vec<[i32; 2]> {
    table(&[&|r| 100.0 - 45.0 * r * r])
}

fn distortion() -> Vec<[i32; 2]> {
    table(&[&|r| -6.0 * r * r])
}

fn chromatic() -> Vec<[i32; 2]> {
    let mut t = table(&[&|r| 2.5e-3 * r * r, &|r| -2.0e-3 * r * r]);
    let lead = t[0];
    t.push(lead);
    t
}

fn all_tables() -> RafLensTables {
    RafLensTables {
        distortion: Some(distortion()),
        chromatic_aberration: Some(chromatic()),
        vignetting: Some(vignetting()),
    }
}

fn cpu_with(tile: usize) -> Renderer {
    Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            tile_px: tile,
            full_tile_px: tile,
            data_root: Some(data_root()),
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

fn cpu() -> Renderer {
    cpu_with(512)
}

fn edit(src: &PhotoSource, f: impl FnOnce(&mut DevelopSettings)) -> PhotoSource {
    let mut s = src.settings.clone();
    f(&mut s);
    src.with_settings(s)
}

/// Exposure at 0 and no sharpening, so that two renders differ by the setting under test alone.
fn plain(src: &PhotoSource) -> PhotoSource {
    edit(src, |s| {
        s.input_mut().exposure = ym_core::settings::AutoOr::manual_ev(0.0);
        s.output_mut().output_sharpening = 0.0;
    })
}

fn linear(r: &Renderer, src: &PhotoSource) -> FullImage {
    r.render_full(
        src,
        &FullRequest {
            target: FullTarget::DisplayLinear(OutputTarget::Viewport),
        },
        &CancelToken::new(),
    )
    .expect("full render")
}

fn frame(r: &Renderer, src: &PhotoSource, state: &ViewportState) -> RenderedFrame {
    r.viewport_frame(src, state, &FrameOptions::default(), &CancelToken::new())
        .expect("frame")
}

/// The mean of channel `c` over a box of `size` pixels at `(x, y)` of a full image.
fn mean(img: &FullImage, x: usize, y: usize, size: usize, c: usize) -> f64 {
    let mut sum = 0.0;
    for j in y..y + size {
        for i in x..x + size {
            sum += f64::from(img.rgb[(j * img.width + i) * 3 + c]);
        }
    }
    sum / (size * size) as f64
}

// ---------------------------------------------------------------------------------------------
// Route, profile and card
// ---------------------------------------------------------------------------------------------

#[test]
fn a_raf_takes_a_fujifilm_profile_and_says_which() {
    let cases = [
        ("X-T3", "fujifilm-x-t3", "fujifilm_registry", None),
        (
            "X-E4",
            "fujifilm-x-t3",
            "fujifilm_stand_in",
            Some("same published colour data"),
        ),
        (
            "X-T5",
            "fujifilm-x-t3",
            "fujifilm_stand_in",
            Some("No measured profile"),
        ),
        (
            "GFX 50S",
            "fujifilm-gfx-100",
            "fujifilm_stand_in",
            Some("No measured profile"),
        ),
    ];
    for mosaic in BOTH {
        for (model, profile, route, note) in cases {
            let d = Shot::new(mosaic, model).open();
            let view = d.session.view(d.id).expect("view");
            let src = d.source();
            let meta = &src.raw.meta;
            assert_eq!(color_route_of(meta), ColorRoute::Fujifilm);
            assert_eq!(view.camera.matched.profile.as_str(), profile, "{model}");
            let stand_in = view.camera.matched.how != ym_profiles::detect::MatchKind::Exact;
            assert_eq!(route_name(meta, stand_in).map(|r| r.id), Some(route));
            match note {
                None => assert_eq!(view.camera.copy.note, None, "{model}"),
                Some(part) => {
                    let text = view.camera.copy.note.clone().unwrap_or_default();
                    assert!(text.contains(part), "{model}: {text}");
                }
            }
            assert!(view.estimates.route.is_none(), "the spectral profile route");
        }
    }
}

#[test]
fn a_borrowed_profile_takes_the_white_scale_of_the_file() {
    for mosaic in BOTH {
        let exact = Shot::new(mosaic, "X-T3").open();
        assert_eq!(
            exact
                .session
                .view(exact.id)
                .expect("view")
                .estimates
                .color
                .white_scale,
            [1.0; 3]
        );
        let other = Shot::new(mosaic, "X-T5").open();
        let view = other.session.view(other.id).expect("view");
        let profile = profiles()
            .profile_by_name("fujifilm-x-t3")
            .expect("profile")
            .clone();
        // The builder's whites of tag 0xF00C: green, red, blue, light.
        let whites =
            ym_profiles::file_white::FileWhites::from_tag(&[302, 390, 810, 17, 302, 658, 473, 21])
                .expect("whites");
        let want = ym_profiles::file_white::white_scale(&whites, &profile)
            .expect("scale")
            .scale;
        assert_ne!(want, [1.0; 3]);
        assert_eq!(view.camera.matched.white_scale, want, "{mosaic:?}");
        assert_eq!(view.estimates.color.white_scale, want, "{mosaic:?}");
    }
}

#[test]
fn the_exposure_offset_starts_auto_exposure_and_the_before_view() {
    for mosaic in BOTH {
        let open = |exposure| {
            let mut shot = Shot::new(mosaic, "X-T3");
            shot.exposure = exposure;
            shot.layout = Layout::Uniform;
            shot.level = 0.1;
            shot.open()
        };
        let (a, b) = (open((-72, 100)), open((-172, 100)));
        let (sa, sb) = (a.source(), b.source());
        assert!((camera_gain_ev(&sa.raw.meta) - 0.96).abs() < 1e-12);
        assert!((camera_gain_ev(&sb.raw.meta) - 1.96).abs() < 1e-12);
        let ev = |s: &PhotoSource| s.estimates.exposure.meter.ev_before_guard;
        assert!((ev(&sa) - 0.96).abs() < 1e-9, "{}", ev(&sa));
        assert!((ev(&sb) - 1.96).abs() < 1e-9, "{}", ev(&sb));
        assert_ne!(
            sa.fingerprint, sb.fingerprint,
            "a cached image must not be shared"
        );
        // The Before view applies the same gain: one stop more light on the darker file's picture.
        let r = cpu();
        let before = |s: &PhotoSource| linear(&r, &s.for_before_view());
        let (ia, ib) = (before(&sa), before(&sb));
        let ratio = mean(&ib, 500, 300, 100, 1) / mean(&ia, 500, 300, 100, 1);
        assert!(ratio > 1.5, "{mosaic:?}: {ratio}");
    }
}

#[test]
fn an_offset_that_is_not_stated_is_read_as_the_dr100_one() {
    let gain = |exposure| {
        let mut shot = Shot::new(BOTH[0], "X-T3");
        shot.exposure = exposure;
        camera_gain_ev(&shot.open().source().raw.meta)
    };
    // Stated: -offset + 0.24.
    assert!((gain((-72, 100)) - 0.96).abs() < 1e-12);
    assert!((gain((-172, 100)) - 1.96).abs() < 1e-12);
    // Zero, a zero denominator and an offset out of range are not stated.
    for exposure in [(0, 100), (-72, 0), (-900, 100)] {
        assert!((gain(exposure) - 0.96).abs() < 1e-12, "{exposure:?}");
    }
    // A file without the tag.
    let mut meta = Shot::new(BOTH[0], "X-T3").open().source().raw.meta.clone();
    meta.raf.as_mut().expect("a RAF").exposure_offset_ev = None;
    assert!((camera_gain_ev(&meta) - 0.96).abs() < 1e-12);
}

// ---------------------------------------------------------------------------------------------
// Lens
// ---------------------------------------------------------------------------------------------

#[test]
fn vignetting_brightens_the_corners_once_at_full_size_and_binned() {
    for mosaic in BOTH {
        let mut shot = Shot::new(mosaic, "X-T3");
        shot.layout = Layout::Uniform;
        shot.level = 0.1;
        shot.lens = RafLensTables {
            vignetting: Some(vignetting()),
            ..RafLensTables::default()
        };
        let d = shot.open();
        let on = plain(&d.source());
        let off = edit(&on, |s| s.input_mut().decode.lens_corrections = false);
        let r = cpu();
        let scene = |src: &PhotoSource| {
            r.render_full(
                src,
                &FullRequest {
                    target: FullTarget::DngLinearAwg4,
                },
                &CancelToken::new(),
            )
            .expect("full render")
        };
        let (lit, dark) = (scene(&on), scene(&off));
        assert_eq!((lit.width, lit.height), (dark.width, dark.height));
        // The table: 100 - 45 r^2 percent, so the gain at radius r is 1 / (1 - 0.45 r^2).
        let gain = |x: usize, y: usize| {
            let (w, h) = (lit.width as f64, lit.height as f64);
            let r2 = ((x as f64 + 8.0 - w / 2.0).powi(2) + (y as f64 + 8.0 - h / 2.0).powi(2))
                / ((w / 2.0).powi(2) + (h / 2.0).powi(2));
            1.0 / (1.0 - 0.45 * r2)
        };
        for (x, y) in [(20, 20), (lit.width - 36, lit.height - 36), (590, 390)] {
            // The file's crop starts 8 pixels in from the measured corner of the box.
            let want = gain(x, y);
            let got = mean(&lit, x, y, 16, 1) / mean(&dark, x, y, 16, 1);
            assert!(
                (got / want - 1.0).abs() < 0.03,
                "{mosaic:?} at {x},{y}: {got} against {want}"
            );
        }
        // The fit view is binned: the same gain, so the corner over the centre matches the full size.
        let fit = ViewportState::new(ViewportRect::cell(300.0, 201.0, 1.0));
        let (f_on, f_off) = (frame(&r, &on, &fit), frame(&r, &off, &fit));
        let code = |f: &RenderedFrame, x: usize, y: usize| mean_rgba(f, x, y, 4, 4)[1];
        let corner = code(&f_on, 6, 6) - code(&f_off, 6, 6);
        let centre = code(&f_on, f_on.width / 2, f_on.height / 2)
            - code(&f_off, f_on.width / 2, f_on.height / 2);
        assert!(
            corner > 10.0 && centre.abs() < 2.0,
            "{mosaic:?}: {corner} {centre}"
        );
    }
}

#[test]
fn distortion_and_chromatic_aberration_follow_their_switches() {
    for mosaic in BOTH {
        let mut shot = Shot::new(mosaic, "X-T3");
        shot.lens = all_tables();
        let d = shot.open();
        let src = plain(&d.source());
        let r = cpu();
        let with = linear(&r, &src);
        let no_ca = linear(
            &r,
            &edit(&src, |s| s.input_mut().decode.chromatic_aberration = false),
        );
        let none = linear(
            &r,
            &edit(&src, |s| s.input_mut().decode.lens_corrections = false),
        );
        assert!(with.rgb != no_ca.rgb, "{mosaic:?}: CA has no effect");
        assert!(
            with.rgb != none.rgb,
            "{mosaic:?}: lens corrections have no effect"
        );
        // With both switches off, the file renders as one without tables.
        let off = linear(
            &r,
            &edit(&src, |s| {
                s.input_mut().decode.lens_corrections = false;
                s.input_mut().decode.chromatic_aberration = false;
            }),
        );
        let bare = Shot::new(mosaic, "X-T3").open();
        let bare = linear(&r, &plain(&bare.source()));
        assert!(off.rgb == bare.rgb, "{mosaic:?}");
    }
}

#[test]
fn a_tile_is_the_frame() {
    for mosaic in BOTH {
        let mut shot = Shot::new(mosaic, "X-T3");
        shot.lens = all_tables();
        let d = shot.open();
        let src = plain(&d.source());
        let whole = linear(&cpu_with(4096), &src);
        let tiled = linear(&cpu_with(256), &src);
        assert!(whole.rgb == tiled.rgb, "{mosaic:?}");
    }
}

#[test]
fn the_card_names_where_the_lens_data_comes_from() {
    let line = |lens: RafLensTables| {
        let mut shot = Shot::new(Mosaic::XTrans, "X-T3");
        shot.lens = lens;
        let d = shot.open();
        d.session
            .view(d.id)
            .expect("view")
            .camera
            .lens
            .map(|l| format!("{}: {}", l.label, l.value))
    };
    assert_eq!(
        line(all_tables()).as_deref(),
        Some("Lens corrections: from the file (vignetting, distortion, chromatic aberration)")
    );
    assert_eq!(
        line(RafLensTables::default()).as_deref(),
        Some("Lens data: none")
    );
}

#[test]
fn files_that_differ_only_beside_their_pixels_do_not_share_a_cache() {
    let open = |f: &dyn Fn(&mut Shot)| {
        let mut shot = Shot::new(Mosaic::XTrans, "X-T3");
        f(&mut shot);
        let d = shot.open();
        d.source().fingerprint
    };
    let base = open(&|_| {});
    assert_eq!(base, open(&|_| {}));
    assert_ne!(base, open(&|s| s.lens.vignetting = Some(vignetting())));
    assert_ne!(base, open(&|s| s.lens.distortion = Some(distortion())));
    assert_ne!(base, open(&|s| s.exposure = (-172, 100)));
}

// ---------------------------------------------------------------------------------------------
// The device
// ---------------------------------------------------------------------------------------------

fn gpu() -> Option<Arc<Gpu>> {
    match Gpu::start(GpuConfig {
        poison: true,
        readback_timeout: std::time::Duration::from_secs(900),
        ..GpuConfig::default()
    }) {
        Ok(g) => Some(Arc::new(g)),
        Err(e) => {
            assert!(
                !gpu_required_by_env(),
                "YM_REQUIRE_GPU is set but no GPU adapter could be opened: {e}"
            );
            let _ = writeln!(
                std::io::stderr(),
                "\n* GPU TESTS SKIPPED in raf_render: {e}\n"
            );
            None
        }
    }
}

/// The device's picture against the CPU's, with the allowances of `render_gpu.rs` for the same chain
/// (`docs/38` G16): 2e-3 at the worst and 1e-5 on average in display linear, one code in the Fit view.
#[test]
fn the_device_agrees_with_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let device = Renderer::new(
        Arc::new(NeutralOnly),
        RenderOptions {
            gpu: Some(gpu),
            gpu_stages: ym_core::app::gpu::GpuStages::ALL,
            gpu_strict: true,
            data_root: Some(data_root()),
            ..RenderOptions::default()
        },
    )
    .expect("render thread");
    let host = cpu();
    for mosaic in BOTH {
        let mut shot = Shot::new(mosaic, "X-T5");
        shot.lens = all_tables();
        let d = shot.open();
        let src = plain(&d.source());
        let (a, b) = (linear(&host, &src), linear(&device, &src));
        match mosaic {
            // Method G's demosaic of the whole frame ran on the device.
            Mosaic::XTrans => assert_eq!(b.report.runs.device_groups, 1, "{:?}", b.report.notes),
            // The raw stages of the 2 by 2 mosaic ran on the device.
            Mosaic::Bayer => assert!(
                b.report
                    .ranges
                    .iter()
                    .any(|r| r.device == ComputeDevice::Gpu),
                "{:?}",
                b.report.notes
            ),
        }
        assert!(!b.fell_back_to_cpu, "{:?}", b.report.notes);
        let mut worst = 0.0f32;
        let mut sum = 0.0f64;
        for (x, y) in a.rgb.iter().zip(&b.rgb) {
            worst = worst.max((x - y).abs());
            sum += f64::from((x - y).abs());
        }
        let average = sum / a.rgb.len() as f64;
        assert!(
            worst <= 2e-3 && average <= 1e-5,
            "{mosaic:?}: {worst} {average}"
        );
        let mut state = ViewportState::new(ViewportRect::cell(300.0, 201.0, 1.0));
        for mode in [ViewportMode::Fit, ViewportMode::Percent { value: 50.0 }] {
            state.set_mode(mode, (a.width, a.height));
            let (f, g) = (frame(&host, &src, &state), frame(&device, &src, &state));
            let worst = f
                .rgba
                .iter()
                .zip(&g.rgba)
                .map(|(&x, &y)| x.abs_diff(y))
                .max()
                .unwrap_or(0);
            assert!(worst <= 1, "{mosaic:?} {mode:?}: {worst} codes");
        }
    }
}
