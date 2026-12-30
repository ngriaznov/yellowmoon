//! The Object Removal node on a photo whose file says the camera was held turned or mirrored (EXIF orientation 2 to 8,
//! `docs/37-object-removal.md` section 15, OR-F18). A removal's picture and selection are in the photo as the camera oriented
//! it, and the raw group is in the sensor's orientation: every read is an exchange of whole pixels between the two.
//!
//! Every picture is made here: a raw from the test-only ARW writer for the window reads, and a `LinearRaw` DNG for the whole
//! way to the export (no demosaic, so the file that stores a scene turned and the file that stores it upright give the same
//! pixels, bit for bit).
mod common;

use std::time::{Duration, Instant};

use common::*;
use serde_json::{Value, json};
use ym_color::display::OutputTarget;
use ym_color::mask_raster::Area;
use ym_core::pipeline::surface::surface_source;
use ym_core::pipeline::{
    FrameOptions, FullImage, FullRequest, FullTarget, NeutralOnly, PhotoSource, RemovalAnalyser,
    RenderOptions, Renderer, ViewportMode, ViewportRect, ViewportState,
};
use ym_core::settings::DevelopSettings;
use ym_gpu::queue::CancelToken;
use ym_raw::testgen::dng::DngBuilder;

const MODEL: &str = "ILCE-7RM4";

/// The size of the sensor's image in the window test.
const RAW: (u32, u32) = (640, 424);

/// The size of the photo as the camera oriented it, in the tests of the whole way.
const W: usize = 640;
const H: usize = 424;

/// The place in the photo, as the camera oriented it, of the sensor's pixel `(x, y)` of a `w x h` image: the eight
/// orientations of TIFF tag 274, written out here on their own.
fn shown_at(exif: u16, x: usize, y: usize, w: usize, h: usize) -> (usize, usize) {
    match exif {
        2 => (w - 1 - x, y),
        3 => (w - 1 - x, h - 1 - y),
        4 => (x, h - 1 - y),
        5 => (y, x),
        6 => (h - 1 - y, x),
        7 => (h - 1 - y, w - 1 - x),
        8 => (y, w - 1 - x),
        _ => (x, y),
    }
}

fn renderer() -> Renderer {
    Renderer::new(
        std::sync::Arc::new(NeutralOnly),
        RenderOptions {
            data_root: Some(data_root()),
            gpu: None,
            threads: 2,
            removal_analyser: Some(RemovalAnalyser::built_in_at(&data_root())),
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

#[test]
fn a_window_of_a_turned_photo_is_the_unturned_window_with_its_pixels_exchanged() {
    let (w, h) = (RAW.0 as usize, RAW.1 as usize);
    // Coloured patches and noise: no two places are alike.
    let scene = Scene::new(
        RAW.0,
        RAW.1,
        light("sony-ilce-7rm4", 4800.0),
        Layout::Patchwork,
        0.5,
    )
    .noise(2e-4, 2e-6)
    .seed(11);
    let mosaic = scene.mosaic();
    let open = |exif: u16| {
        let dir = tempfile::tempdir().expect("temp dir");
        scene
            .builder(MODEL)
            .orientation(exif)
            .write_to(&dir.path().join("DSC00001.ARW"), &mosaic)
            .expect("write the raw");
        Developed::open(dir)
    };
    let r = renderer();
    let cancel = CancelToken::new();
    let unturned = open(1);
    let whole = Area { x: 0, y: 0, w, h };
    let (sensor, sensor_luma) = r
        .removal_window(&surface_source(&unturned.source()), whole, &cancel)
        .expect("the unturned window");
    for exif in 2..=8u16 {
        let turned = open(exif);
        let src = surface_source(&turned.source());
        let (ow, oh) = if exif >= 5 { (h, w) } else { (w, h) };
        assert_eq!(r.final_size(&src, &cancel).expect("size"), (ow, oh));
        // Where each pixel of the photo lies on the sensor.
        let mut from = vec![(0usize, 0usize); ow * oh];
        for y in 0..h {
            for x in 0..w {
                let (px, py) = shown_at(exif, x, y, w, h);
                from[py * ow + px] = (x, y);
            }
        }
        // A window inside, one at each far corner (uneven sizes), and the whole photo.
        let areas = [
            (37, 91, 203, 117),
            (0, 0, 55, 33),
            (ow - 101, oh - 63, 101, 63),
            (ow - 45, 0, 45, 77),
            (0, oh - 89, 131, 89),
            (0, 0, ow, oh),
        ]
        .map(|(x, y, w, h)| Area {
            x: x as i64,
            y: y as i64,
            w,
            h,
        });
        // One read by itself and one as a pass reads them (with the store of raw pixels).
        let shared = r
            .removal_windows_shared(&src, &areas, &cancel)
            .expect("the windows of a pass");
        for (area, (picture, luma)) in areas.iter().zip(&shared) {
            let alone = r.removal_window(&src, *area, &cancel).expect("a window");
            assert!(alone.0 == *picture && alone.1 == *luma, "{exif} {area:?}");
            for dy in 0..area.h {
                for dx in 0..area.w {
                    let (x, y) = (area.x + dx as i64, area.y + dy as i64);
                    let (sx, sy) = from[y as usize * ow + x as usize];
                    assert_eq!(
                        picture.get(x, y),
                        sensor.get(sx as i64, sy as i64),
                        "orientation {exif}, ({x}, {y})"
                    );
                    assert_eq!(luma[dy * area.w + dx], sensor_luma[sy * w + sx]);
                }
            }
        }
        // A window that leaves the photo is refused, also where it would fit the sensor's image.
        let out = Area {
            x: (ow - 10) as i64,
            y: 0,
            w: 11,
            h: 10,
        };
        assert!(r.removal_window(&src, out, &cancel).is_err(), "{exif}");
    }
}

/// The marks, in pixels of the photo: a Heal near the top right and a Fill near the bottom left, where no orientation but the
/// right one finds them.
const HEAL_AT: (usize, usize) = (505, 62);
const FILL_AT: (usize, usize) = (118, 350);
/// Half the side of a mark.
const HALF: usize = 3;

/// The photo as it is to be seen: a slope in two directions with a weave and noise (nothing in it is symmetric), and the two
/// dark marks.
fn upright() -> Vec<f64> {
    let mut rng = ym_raw::testgen::SplitMix64(29);
    let mut out = Vec::with_capacity(W * H * 3);
    for y in 0..H {
        for x in 0..W {
            let weave = if (x / 5 + 2 * (y / 7)) % 3 == 0 {
                1.12
            } else {
                1.0
            };
            let slope = 0.05 + 0.22 * x as f64 / W as f64 + 0.09 * y as f64 / H as f64;
            let marked = [HEAL_AT, FILL_AT]
                .iter()
                .any(|&(mx, my)| x.abs_diff(mx) <= HALF && y.abs_diff(my) <= HALF);
            for gain in [0.55, 1.0, 0.75] {
                let v = if marked { 0.008 } else { slope * weave * gain };
                let noisy = v + 0.004 * gaussian(&mut rng);
                out.push((noisy.clamp(0.0, 1.0) * 65535.0).round());
            }
        }
    }
    out
}

/// The DNG that shows [`upright`] through orientation `exif`, opened.
fn stored_as(exif: u16, picture: &[f64]) -> Developed {
    let (w, h) = if exif >= 5 { (H, W) } else { (W, H) };
    let mut samples = vec![0.0; picture.len()];
    for y in 0..h {
        for x in 0..w {
            let (px, py) = shown_at(exif, x, y, w, h);
            let (to, from) = (3 * (y * w + x), 3 * (py * W + px));
            samples[to..to + 3].copy_from_slice(&picture[from..from + 3]);
        }
    }
    let mut dng = DngBuilder::linear(w as u32, h as u32, 3)
        .sony(MODEL)
        .samples(samples);
    dng.orientation = Some(exif);
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(dir.path().join("turned.dng"), dng.build()).expect("write the DNG");
    Developed::open(dir)
}

fn spot(id: u32, at: (usize, usize), method: &str) -> Value {
    let center = [
        (at.0 as f64 + 0.5) / W as f64,
        (at.1 as f64 + 0.5) / H as f64,
    ];
    json!({
        "id": id,
        "method": method,
        "select": { "kind": "spot", "center": center, "radius": 6.0 / W as f64 },
    })
}

/// How the second mark is removed: a Fill, or a second Heal where the Fill's weights are not in `data/models/inpaint`
/// (`tools/fetch/inpaint.sh`); `YM_REQUIRE_INPAINT=1` makes that a failure.
fn second_method() -> &'static str {
    if data_root()
        .join("models/inpaint/big_lama.f16.safetensors")
        .exists()
    {
        return "fill";
    }
    assert!(
        std::env::var_os("YM_REQUIRE_INPAINT").is_none_or(|v| v == "0" || v.is_empty()),
        "no Big-LaMa weights in data/models/inpaint"
    );
    println!(
        "SKIPPED the Fill: no Big-LaMa weights in data/models/inpaint (tools/fetch/inpaint.sh)"
    );
    "heal"
}

/// The settings with a Removal node (2) after Main, holding `removals`, and the Input's fields from `input`.
fn settings(input: Value, removals: &[Value]) -> DevelopSettings {
    let mut input = input;
    input["id"] = json!("input");
    // The filters that sum over neighbours add them up in the sensor's order, which changes a last bit from one stored
    // order to another: with them off, every stage before the node works pixel by pixel.
    input["noise_reduction"] = json!({ "kind": "manual", "luminance": 0, "color": 0, "detail": 0 });
    input["sharpen"] = json!({ "kind": "manual", "amount": 0, "radius_px": 1.0 });
    let link = |from: Value, to: Value| json!({ "from": { "node": from, "port": "picture" }, "to": { "node": to, "port": "picture" } });
    let doc = json!({ "nodes": {
        "items": [input, { "id": 1 }, { "id": 2, "kind": "removal", "pos": [1.0, 0.0], "removals": removals }],
        "links": [
            link(json!("input"), json!(1)),
            link(json!(1), json!(2)),
            link(json!(2), json!("output")),
        ],
    } });
    serde_json::from_value::<DevelopSettings>(doc)
        .expect("a document")
        .validated()
        .expect("a valid graph")
        .0
}

fn export(r: &Renderer, src: &PhotoSource) -> FullImage {
    r.render_full(
        src,
        &FullRequest {
            target: FullTarget::DisplayLinear(OutputTarget::Srgb),
        },
        &CancelToken::new(),
    )
    .expect("render")
}

/// The preview at 100 %, once the removals' worker has made its analyses.
fn preview(r: &Renderer, src: &PhotoSource) -> Vec<u8> {
    let _ = r.removals_viewer(src).expect("views");
    let end = Instant::now() + Duration::from_secs(300);
    while r.removal_worker_alive(src.id) {
        assert!(Instant::now() < end, "the removal worker did not end");
        std::thread::sleep(Duration::from_millis(10));
    }
    let mut state = ViewportState::new(ViewportRect::cell(W as f64, H as f64, 1.0));
    state.mode = ViewportMode::Percent { value: 100.0 };
    let options = FrameOptions {
        no_cache: true,
        ..FrameOptions::default()
    };
    r.viewport_frame(src, &state, &options, &CancelToken::new())
        .expect("frame")
        .rgba
}

/// The pixels (in an image `w` wide) at which two renders differ.
fn changed(a: &FullImage, b: &FullImage) -> Vec<(usize, usize)> {
    let w = a.width;
    a.rgb
        .chunks_exact(3)
        .zip(b.rgb.chunks_exact(3))
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, _)| (i % w, i / w))
        .collect()
}

fn mean_green(image: &FullImage, at: (usize, usize)) -> f64 {
    let w = image.width;
    let mut sum = 0.0;
    for y in at.1 - HALF..=at.1 + HALF {
        for x in at.0 - HALF..=at.0 + HALF {
            sum += f64::from(image.rgb[3 * (y * w + x) + 1]);
        }
    }
    sum / ((2 * HALF + 1) * (2 * HALF + 1)) as f64
}

fn near(p: (usize, usize), at: (usize, usize)) -> bool {
    p.0.abs_diff(at.0) <= 20 && p.1.abs_diff(at.1) <= 20
}

/// Removes the two marks (the second by `second`) from the upright file, then from the same picture stored as each of
/// `orientations`: the same export and the same preview, bit for bit.
fn cleaned_like_upright(second: &str, orientations: &[u16]) {
    let picture = upright();
    let removals = [spot(1, HEAL_AT, "heal"), spot(2, FILL_AT, second)];
    let r = renderer();
    let plain = stored_as(1, &picture);
    let source = plain.source();
    let before = export(&r, &source.with_settings(settings(json!({}), &[])));
    let cleaned = source.with_settings(settings(json!({}), &removals));
    let want = export(&r, &cleaned);
    let want_preview = preview(&r, &cleaned);

    // Upright: the pixels that change lie at the two marks, and the marks are gone.
    let places = changed(&before, &want);
    assert!(places.iter().all(|&p| near(p, HEAL_AT) || near(p, FILL_AT)));
    for at in [HEAL_AT, FILL_AT] {
        assert!(places.iter().filter(|&&p| near(p, at)).count() >= 49);
        let (dark, healed) = (mean_green(&before, at), mean_green(&want, at));
        assert!(healed > 4.0 * dark, "{at:?}: {dark} then {healed}");
    }

    for &exif in orientations {
        let turned = stored_as(exif, &picture);
        let source = turned.source();
        let untouched = export(&r, &source.with_settings(settings(json!({}), &[])));
        assert!(untouched.rgb == before.rgb, "{exif}: the files differ");
        let cleaned = source.with_settings(settings(json!({}), &removals));
        let got = export(&r, &cleaned);
        assert_eq!((got.width, got.height), (want.width, want.height));
        assert_eq!(changed(&want, &got), [], "orientation {exif}: the export");
        assert!(
            preview(&r, &cleaned) == want_preview,
            "orientation {exif}: the preview"
        );
        // The preview's analyses and an export's own are of the same source.
        let seen = r.removals_viewer(&cleaned).expect("views");
        let made = r
            .removals_export(&cleaned, &CancelToken::new())
            .expect("the export's analyses");
        assert_eq!(seen.source_offset(2, 1), made.source_offset(2, 1));
    }
}

/// Upside down and both quarter turns; all eight orientations are in the window test.
#[test]
fn a_turned_photo_is_healed_like_the_same_photo_stored_upright() {
    cleaned_like_upright("heal", &[3, 6, 8]);
}

/// One turned file for the Fill, which takes a minute a picture in a debug build.
#[test]
fn a_turned_photo_is_filled_like_the_same_photo_stored_upright() {
    cleaned_like_upright(second_method(), &[6]);
}

#[test]
fn the_files_orientation_goes_with_the_persons_turn_and_crop() {
    let picture = upright();
    // Heals alone: the Fill is in the test above. No straightening, so the crop and the turn copy pixels.
    let removals = [spot(1, HEAL_AT, "heal"), spot(2, FILL_AT, "heal")];
    let input = json!({
        "orientation": 90,
        "crop": { "rect": { "x": 0.05, "y": 0.1, "width": 0.9, "height": 0.85 }, "angle_deg": 0.0, "aspect": "free" },
    });
    let r = renderer();
    let plain = stored_as(1, &picture);
    let turned = stored_as(6, &picture);
    let want = export(
        &r,
        &plain
            .source()
            .with_settings(settings(input.clone(), &removals)),
    );
    let before = export(
        &r,
        &plain.source().with_settings(settings(input.clone(), &[])),
    );
    assert!(changed(&before, &want).len() >= 2 * 49);
    let got = export(
        &r,
        &turned.source().with_settings(settings(input, &removals)),
    );
    assert_eq!((got.width, got.height), (want.width, want.height));
    assert_eq!(changed(&want, &got), []);
}
