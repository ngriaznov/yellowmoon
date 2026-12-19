//! The matrix route on the DNGs we can reach (`docs/38-dng-input.md` section 5, DN-07):
//!
//! * G15: our own DNG export re-opens as a linear DNG with no make, takes the matrix route and the route is
//!   the identity (the pixels were written in AWG4 and the file describes them as such);
//! * G5: on the public DNGs of other makers (`tools/fetch/dng-samples.sh`, `testdata/dng/`) the as-shot
//!   white goes to a neutral triple. These tests skip, with a message, when the files are absent.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::{base_env, settle};
use ym_color::display::OutputTarget;
use ym_core::dng_route::{copy_of, route_of, uses_matrix_route};
use ym_core::pipeline::{
    FullRequest, FullTarget, NeutralOnly, PhotoSource, RenderOptions, Renderer,
};
use ym_core::session::{OpenOptions, Session};
use ym_export::dng::{BaselineExposure, DngProfile};
use ym_export::*;
use ym_gpu::queue::CancelToken;
use ym_raw::dng::DngKind;
use ym_raw::testgen::DngBuilder;

fn scene(w: u32, h: u32) -> Vec<f32> {
    let mut v = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
            let base = 0.18 * (0.2 + 3.0 * fx * fx);
            v.extend([base * (1.0 + 0.5 * fy), base, base * (1.5 - fy)]);
        }
    }
    v
}

/// The bytes, the scene samples, the size and the `x_white` the writer scaled by.
fn export(make: &str) -> (Vec<u8>, Vec<f32>, (u32, u32), f32) {
    let (w, h) = (48u32, 32u32);
    let raw = scene(w, h);
    let preview: Vec<f32> = raw.iter().map(|v| v.clamp(0.0, 1.0)).collect();
    let mut meta = Metadata::default();
    meta.exif.make = Some(make.into());
    meta.exif.model = Some("ILCE-7RM4".into());
    let profile = DngProfile::identity();
    let req = ExportRequest {
        pixels: ImageRef::new(w, h, &raw, PixelEncoding::SceneLinearAwg4).unwrap(),
        format: ExportFormat::Dng,
        color_space: ColorSpace::Srgb,
        size: Size::Full,
        metadata: &meta,
        remove_location: false,
        dng: Some(DngInputs {
            preview: ImageRef::new(w, h, &preview, PixelEncoding::DisplayLinear).unwrap(),
            orientation: 1,
            crop: None,
            baseline_exposure: BaselineExposure::default(),
            profile: &profile,
        }),
    };
    let (bytes, summary) = encode_to_vec(&req, &ExportHooks::none()).unwrap();
    let x_white = summary.dng.expect("a DNG report").x_white;
    (bytes, raw, (w, h), x_white)
}

#[test]
fn our_own_export_reopens_on_the_matrix_route_as_the_identity() {
    // The make of the photo is carried into the file, and must not route it to the Sony pipeline.
    for make in ["SONY", "Canon"] {
        let (bytes, _raw, (w, h), _) = export(make);
        let meta = ym_raw::metadata::probe_bytes(&bytes).expect("probe");
        let info = meta.dng.as_deref().expect("a DNG");
        assert_eq!(info.kind, DngKind::OwnExport, "{make}");
        assert!(uses_matrix_route(info), "{make}");
        assert_eq!((info.width, info.height), (w, h));
        assert_eq!(info.samples_per_pixel, 3);

        let route = route_of(&meta).expect("a route").expect("the matrix route");
        assert_eq!(route.planes(), 3);
        let (n, _) = route.as_shot().expect("as shot");
        let m = route
            .route_matrix(&n)
            .expect("M_route")
            .to_mat3()
            .expect("three planes");
        let mut worst = 0.0f64;
        for (r, row) in m.iter().enumerate() {
            for (c, v) in row.iter().enumerate() {
                let want = if r == c { 1.0 } else { 0.0 };
                worst = worst.max((v - want).abs());
            }
        }
        eprintln!("G15 own export ({make}): max |M_route - I| = {worst:.3e}");
        assert!(
            worst < 1e-6,
            "{make}: M_route differs from identity by {worst}"
        );

        let copy = copy_of(&meta, &route).expect("a card");
        assert!(
            copy.note
                .as_deref()
                .unwrap_or("")
                .starts_with("Yellowmoon export. Colours come from the matrices in the file.")
        );
        assert!(!copy.stand_in);
        assert_eq!(copy.profile, "Matrices in the file");

        let readout = route.readout(&n).expect("readout");
        assert!(
            (readout.kelvin_k - 6500.0).abs() <= 100.0,
            "{}",
            readout.kelvin_k
        );
        assert!(readout.tint.abs() < 2.0, "{}", readout.tint);
    }
}

#[test]
fn our_own_export_keeps_its_pixels_through_the_reader() {
    let (bytes, raw, (w, h), x_white) = export("SONY");
    let img = ym_raw::dng::decode_bytes(&bytes).expect("decode");
    assert_eq!((img.info.width, img.info.height), (w, h));
    assert_eq!(img.data.len(), (w * h * 3) as usize);
    // The writer stores `round(65535 * clamp(x / x_white, 0, 1))` in f64 (`ym_export::dng`, `store`); the reader
    // must return exactly those codes, every sample, in the order the writer wrote them (R, G, B per pixel).
    let inv_white = 1.0 / f64::from(x_white);
    let mut wrong = 0usize;
    for (i, (&x, &got)) in raw
        .iter()
        .zip(img.data.as_u16().expect("16-bit samples"))
        .enumerate()
    {
        let want = (f64::from(x) * inv_white).clamp(0.0, 1.0) * 65535.0;
        let want = want.round() as u16;
        if got != want {
            wrong += 1;
            assert!(wrong < 5, "sample {i}: decoded {got}, stored {want}");
        }
    }
    assert_eq!(wrong, 0, "decoded samples differing from the stored codes");
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.filter_map(Result::ok) {
        let p = e.path();
        if p.is_dir() {
            walk(&p, out);
        } else if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("dng")) {
            out.push(p);
        }
    }
}

fn public_dngs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    walk(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/dng"),
        &mut v,
    );
    v.sort();
    v
}

#[test]
fn g5_the_as_shot_white_of_public_dngs_goes_to_a_neutral_triple() {
    let files = public_dngs();
    if files.is_empty() {
        eprintln!("SKIPPED: testdata/dng is empty (run tools/fetch/dng-samples.sh)");
        return;
    }
    let mut rows = Vec::new();
    for f in &files {
        let Ok(meta) = ym_raw::metadata::probe(f) else {
            continue;
        };
        let Some(info) = meta.dng.as_deref() else {
            continue;
        };
        if !uses_matrix_route(info) || info.samples_per_pixel != 1 && info.samples_per_pixel != 3 {
            continue;
        }
        let route = match route_of(&meta) {
            Ok(Some(r)) => r,
            Ok(None) => continue,
            Err(e) => {
                // A monochrome or colourless file is reported, not routed.
                rows.push(format!("{}: {e}", f.display()));
                continue;
            }
        };
        if route.planes() != 3 || !route.has_as_shot_white() {
            rows.push(format!("{}: planes {}", f.display(), route.planes()));
            continue;
        }
        let Ok((n, _)) = route.as_shot() else {
            continue;
        };
        let m = route
            .route_matrix(&n)
            .expect("M_route")
            .to_mat3()
            .expect("three planes");
        // The route acts on camera values divided by the white: the white itself, (1,1,1), must stay neutral.
        let out: Vec<f64> = (0..3).map(|r| m[r].iter().sum::<f64>()).collect();
        let spread = out.iter().cloned().fold(f64::MIN, f64::max)
            - out.iter().cloned().fold(f64::MAX, f64::min);
        let readout = route.readout(&n).expect("readout");
        rows.push(format!(
            "{}: {} {} neutral spread {spread:.2e}, {} K tint {}, Duv {:.4}",
            f.file_name().and_then(|s| s.to_str()).unwrap_or("?"),
            info.make,
            info.model,
            readout.kelvin_k,
            readout.tint,
            readout.duv
        ));
        assert!(
            spread < 1e-9,
            "{}: white is not neutral: {out:?}",
            f.display()
        );
    }
    eprintln!("G5 public DNGs:\n{}", rows.join("\n"));
}

/// Opens `bytes` as a file through the session (`Media` probes and decodes it), renders it in full on the CPU and
/// returns the picture. Panics when any step refuses.
fn open_and_render(name: &str, bytes: &[u8]) -> ym_core::pipeline::FullImage {
    let dir = std::env::temp_dir().join(format!("ym-dn07-media-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join(format!("{name}.dng"));
    std::fs::write(&path, bytes).expect("write");

    // The probe and the decode, the two places of `Media` that used to refuse the matrix route.
    let meta = ym_core::dng_route::require_built(ym_raw::metadata::probe(&path).expect("probe"))
        .expect("the matrix route is built");
    let image = ym_raw::decode::decode(&path).expect("decode");
    ym_core::dng_route::check(&image.meta).expect("check");
    assert!(meta.dng.is_some());

    let session = Session::new(base_env());
    let out = session.open(std::slice::from_ref(&path), OpenOptions::default());
    assert_eq!(out.added.len(), 1, "{name} opens");
    settle(&session);
    let id = out.added[0];
    let view = session.view(id).expect("view");
    let raw = session.raw_image(id).expect("raw");
    let source = PhotoSource::from_view(&view, raw);
    let renderer =
        Renderer::new(Arc::new(NeutralOnly), RenderOptions::default()).expect("render thread");
    let picture = renderer
        .render_full(
            &source,
            &FullRequest {
                target: FullTarget::DisplayLinear(OutputTarget::Srgb),
            },
            &CancelToken::new(),
        )
        .expect("render");
    let _ = std::fs::remove_dir_all(&dir);
    picture
}

#[test]
fn a_non_sony_three_plane_linear_dng_opens_through_media_and_renders() {
    let bytes = DngBuilder::linear(64, 48, 3).build();
    let picture = open_and_render("linear3", &bytes);
    assert_eq!((picture.width, picture.height), (64, 48));
    assert!(picture.rgb.iter().all(|v| v.is_finite()));
    assert!(picture.rgb.iter().any(|v| *v > 0.0));
}

#[test]
fn our_own_export_opens_through_media_and_renders() {
    let (bytes, _raw, (w, h), _) = export("SONY");
    let picture = open_and_render("own", &bytes);
    assert_eq!((picture.width, picture.height), (w as usize, h as usize));
    assert!(picture.rgb.iter().all(|v| v.is_finite()));
}

#[test]
fn a_four_plane_linear_raw_file_waits_for_its_colour_route_with_the_not_yet_sentence() {
    // A monochrome file and every mosaic render now (DN-08, DN-09); LinearRaw of four planes has no
    // demosaic to run and no route to the three planes of the chain.
    let bytes = DngBuilder::linear(32, 32, 4).build();
    let err = match ym_raw::metadata::probe_bytes(&bytes) {
        Err(e) => e,
        Ok(meta) => ym_core::dng_route::check(&meta).expect_err("four planes"),
    };
    assert_eq!(
        err.to_string(),
        "Yellowmoon can't read this kind of DNG yet."
    );
}

#[test]
fn a_monochrome_file_opens_through_media_and_renders() {
    let bytes = DngBuilder::gray(32, 32).build();
    let picture = open_and_render("mono", &bytes);
    assert_eq!((picture.width, picture.height), (32, 32));
    assert!(picture.rgb.iter().all(|v| v.is_finite()));
}
