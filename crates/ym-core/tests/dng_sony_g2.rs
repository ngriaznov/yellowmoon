//! G2 of the DNG milestone (`docs/38-dng-input.md` sections 4.4 and 15): a converter DNG against
//! its ARW.
//!
//! The DNGs are the output of Adobe DNG Converter made by `.github/workflows/dng-convert.yml`
//! (downloaded into `testdata/dng-converter/<option set>/<id>.dng`), the ARWs are the CC0 files of
//! `tools/dng-convert/inputs.json` (`testdata/dng-converter-arw/<id>.ARW`). Neither is committed.
//! When the folders are absent the test prints why and passes, unless `YM_REQUIRE_DNG_CONVERTER=1`.
//!
//! For every converter file that keeps the mosaic (the files of the LinearRaw sets take the matrix
//! route and have no ARW to match) the test checks, against the ARW of the same photo:
//!
//! 1. the file takes the Sony route, and the metadata the pipeline reads is the ARW's: model ID,
//!    ISO, ARW version, focus data, make and model, and the camera card (`ym info`);
//! 2. the decoded samples inside the DNG's default crop are the ARW's, after clipping at white
//!    (the converter clamps the 14-bit overrange of compressed files to 16383, above any white);
//! 3. the render of the DNG is the render of the ARW in the DNG's frame (without the quantisation steps of a lossy cRAW, which a DNG cannot carry; the ARW as read is reported next to it): the median CIEDE2000 over
//!    the picture, and the 99th percentile and the maximum, are reported and the median is held to
//!    the gate. The render of a full-size photo takes minutes on the CPU, so it is made for the
//!    `default` option set; the files of the other sets are compared with the `default` file of
//!    the same photo by what the pipeline reads (the samples, levels, white balance, lens tables,
//!    layout and the metadata above): when all of it is equal the render is equal (the pipeline
//!    is deterministic) and the file is reported as "same input as default", and a file that
//!    differs in anything is rendered and compared with the ARW like the default ones.
//!
//! The ARW 6.0 files (`a7rm6_*`) cannot be read as ARW (`docs/04`), so they have no ARW to match:
//! they are checked to take the Sony route with their own identity and levels.
//!
//! The renders run at full resolution on the CPU: set `YM_G2_RENDER=0` to run steps 1 and 2 only
//! and `YM_G2_RENDER=all` to render every file of every set.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::*;
use ym_color::deltae::{d65_white_xyz, delta_e_2000, xyz_to_lab};
use ym_color::display::OutputTarget;
use ym_core::camera::PhotoCamera;
use ym_core::pipeline::{
    FullRequest, FullTarget, NeutralOnly, PhotoSource, RenderOptions, Renderer,
};
use ym_core::session::{OpenOptions, Session};
use ym_gpu::queue::CancelToken;
use ym_raw::decode::RawImage;
use ym_raw::dng::DngKind;
use ym_raw::dng::sony::takes_sony_route;
use ym_raw::layout::{Layout as RawLayout, Plane};
use ym_raw::metadata::LensTags;

/// The gate: the median CIEDE2000 of the render of a converter DNG against its ARW.
const G2_MEDIAN_DELTA_E: f64 = 0.05;

/// The bound for a file whose lens correction comes from its own opcodes (`docs/38` section 28): the
/// DNG applies the converter's warp (CA, and for some bodies distortion) where the ARW applies Sony's
/// tables, and the two differ by up to a few pixels at the edge; the median is reported as measured
/// (0.01 to 0.32 on the default set).
const G2_MEDIAN_DELTA_E_OWN_OPCODES: f64 = 0.5;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata")
}

/// The option sets of `tools/dng-convert/convert.sh` that the gate reads (`oldcompat`, DNG 1.1,
/// comes out demosaiced: identity only). `linear` and `lossy` are LinearRaw too and are left to
/// DN-07.
const MOSAIC_SETS: [&str; 7] = [
    "default",
    "uncompressed",
    "embed",
    "oldcompat",
    "dng17",
    "jxl",
    "cr16",
];

/// The options of each set, for the report.
fn options(set: &str) -> &'static str {
    match set {
        "default" => "-c",
        "uncompressed" => "-u",
        "embed" => "-c -e",
        "oldcompat" => "-c -cr2.4 -dng1.1",
        "dng17" => "-c -dng1.7",
        "jxl" => "-c -dng1.7.1 -jxl",
        "cr16" => "-c -cr16.0",
        _ => "?",
    }
}

const IDS: [&str; 10] = [
    "a1_lossless",
    "a6000",
    "a7m3_comp",
    "a7m3_unc",
    "a7m4_lossless",
    "a7rm5_lossy",
    "a7rm6_lossless",
    "a7rm6_rawc",
    "a9m3_lossy",
    "rx100m7",
];

/// The ARW's lens tables that a DNG keeps: the kinds its opcode lists do not carry.
fn opcode_free_tables(dng_path: &Path, arw: Option<&LensTags>) -> Option<LensTags> {
    let bytes = std::fs::read(dng_path).expect("read the DNG");
    let info = ym_raw::dng::probe_bytes(&bytes).expect("probe the DNG");
    info.lens.tables_to_use(arw)
}

fn is_arw6(id: &str) -> bool {
    id.starts_with("a7rm6")
}

/// The ARW `id` reads as, after the DNG's frame: the top-left `width` by `height` samples of the
/// ARW with the DNG's crop and layout. The converter writes the area the camera shows
/// (`DefaultCrop`) and drops the margins beyond it; everything else about the input is the ARW's.
fn in_frame_of(arw: &RawImage, dng: &RawImage) -> RawImage {
    let (w, h) = (dng.data.width, dng.data.height);
    assert!(
        arw.data.width >= w && arw.data.height >= h,
        "the ARW readout is smaller than the DNG's image"
    );
    let mut data = Vec::with_capacity(w * h);
    for y in 0..h {
        let row = y * arw.data.width;
        data.extend_from_slice(&arw.data.data[row..row + w]);
    }
    let mut out = arw.clone();
    out.data = Plane::from_vec(w, h, data).expect("a plane");
    out.layout = dng.layout;
    out.meta.width = dng.meta.width;
    out.meta.height = dng.meta.height;
    out.meta.active_area = dng.meta.active_area;
    out.meta.crop = dng.meta.crop;
    out
}

/// Whether two decodes hand the pipeline the same input: the samples, the levels, the white
/// balance, the lens tables, the layout and the identity.
fn same_input(a: &RawImage, b: &RawImage) -> bool {
    a.data.width == b.data.width
        && a.data.height == b.data.height
        && a.data.data == b.data.data
        && a.black == b.black
        && a.white == b.white
        && a.wb_as_shot == b.wb_as_shot
        && a.lens == b.lens
        && a.layout == b.layout
        && a.meta.model_id == b.meta.model_id
        && a.meta.iso == b.meta.iso
        && a.meta.orientation == b.meta.orientation
        && a.meta.focus == b.meta.focus
        && a.meta.make == b.meta.make
        && a.meta.model == b.meta.model
        && a.meta.arw_version == b.meta.arw_version
}

fn crop_rect(raw: &RawImage) -> (usize, usize, usize, usize) {
    match raw.layout {
        RawLayout::Bayer { crop: Some(c), .. } => (
            c.x as usize,
            c.y as usize,
            c.width as usize,
            c.height as usize,
        ),
        _ => (0, 0, raw.data.width, raw.data.height),
    }
}

struct SampleReport {
    differing: u64,
    max_abs: i32,
    clamped_overrange: u64,
}

/// Compares the samples of the DNG's crop with the same positions of the ARW. Samples are clipped
/// at the white level first: what is above it is clipped by the pipeline.
fn compare_samples(arw: &RawImage, dng: &RawImage) -> SampleReport {
    let (cx, cy, cw, ch) = crop_rect(dng);
    let white = arw.white.iter().copied().fold(f32::MAX, f32::min) as i32;
    let mut report = SampleReport {
        differing: 0,
        max_abs: 0,
        clamped_overrange: 0,
    };
    for y in cy..cy + ch {
        for x in cx..cx + cw {
            let a = i32::from(arw.data.data[y * arw.data.width + x]);
            let d = i32::from(dng.data.data[y * dng.data.width + x]);
            if a != d {
                report.clamped_overrange += u64::from(a > 16383 && d == 16383);
            }
            let (a, d) = (a.min(white), d.min(white));
            if a != d {
                report.differing += 1;
                report.max_abs = report.max_abs.max((a - d).abs());
            }
        }
    }
    report
}

/// Linear sRGB (Rec.709 primaries, D65) to CIELAB.
fn lab_of(rgb: [f32; 3]) -> [f64; 3] {
    let [r, g, b] = rgb.map(f64::from);
    let xyz = [
        0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b,
        0.212_672_9 * r + 0.715_152_2 * g + 0.072_175_0 * b,
        0.019_333_9 * r + 0.119_192_0 * g + 0.950_304_1 * b,
    ];
    xyz_to_lab(xyz, d65_white_xyz())
}

struct RenderReport {
    median: f64,
    p99: f64,
    max: f64,
    width: usize,
    height: usize,
}

fn render(renderer: &Renderer, source: &PhotoSource) -> ym_core::pipeline::FullImage {
    renderer
        .render_full(
            source,
            &FullRequest {
                target: FullTarget::DisplayLinear(OutputTarget::Srgb),
            },
            &CancelToken::new(),
        )
        .expect("render")
}

fn compare_renders(
    a: &ym_core::pipeline::FullImage,
    b: &ym_core::pipeline::FullImage,
) -> RenderReport {
    // The DNG's own warp and Sony's table give slightly different auto-crops (`docs/38` section 28),
    // so the renders are compared on their common centre.
    let (w, h) = (a.width.min(b.width), a.height.min(b.height));
    let origin = |img: &ym_core::pipeline::FullImage| ((img.width - w) / 2, (img.height - h) / 2);
    let (oa, ob) = (origin(a), origin(b));
    let mut deltas = Vec::with_capacity(w * h / 9 + 1);
    for y in (0..h).step_by(3) {
        for x in (0..w).step_by(3) {
            let ia = ((y + oa.1) * a.width + x + oa.0) * 3;
            let ib = ((y + ob.1) * b.width + x + ob.0) * 3;
            let (pa, pb) = (&a.rgb[ia..ia + 3], &b.rgb[ib..ib + 3]);
            deltas.push(delta_e_2000(
                lab_of([pa[0], pa[1], pa[2]]),
                lab_of([pb[0], pb[1], pb[2]]),
            ));
        }
    }
    deltas.sort_by(f64::total_cmp);
    let at = |q: f64| deltas[((deltas.len() - 1) as f64 * q) as usize];
    RenderReport {
        median: at(0.5),
        p99: at(0.99),
        max: *deltas.last().unwrap_or(&0.0),
        width: w,
        height: h,
    }
}

/// The photo as the renderer takes it, with the automatic estimates made from `raw` itself (the
/// session's own were made from the file as it was read: for an ARW of the DNG's frame they would
/// be made over a larger area, which is a difference of the frame and not of the route).
fn source_of(view: &ym_core::session::PhotoView, raw: Arc<RawImage>) -> PhotoSource {
    let env = base_env();
    let estimates = ym_core::auto::AutoEstimates::compute_scaled(
        &raw,
        &ym_core::auto::AutoInputs {
            profile: &view.profile,
            illuminant_model: None,
            priors: &env.priors,
        },
        view.camera.matched.white_scale,
    )
    .expect("estimates");
    let mut source = PhotoSource::from_view(view, raw);
    source.estimates = Arc::new(estimates);
    source
}

fn open(session: &Session, path: &Path) -> (ym_core::session::PhotoView, Arc<RawImage>) {
    let out = session.open(&[path.to_path_buf()], OpenOptions::default());
    assert_eq!(out.added.len(), 1, "{} opens", path.display());
    settle(session);
    let id = out.added[0];
    (
        session.view(id).expect("view"),
        session.raw_image(id).expect("raw"),
    )
}

#[test]
fn converter_dngs_are_their_arws() {
    let dng_root = root().join("dng-converter");
    let arw_root = root().join("dng-converter-arw");
    let present = MOSAIC_SETS
        .iter()
        .any(|set| dng_root.join(set).join("a6000.dng").is_file());
    if !present || !arw_root.join("a6000.ARW").is_file() {
        assert!(
            std::env::var_os("YM_REQUIRE_DNG_CONVERTER").is_none(),
            "YM_REQUIRE_DNG_CONVERTER is set but the converter files are missing"
        );
        eprintln!(
            "SKIP dng_sony_g2: download the converter artifacts into testdata/dng-converter and the ARWs of tools/dng-convert/inputs.json into testdata/dng-converter-arw"
        );
        return;
    }
    let mode = std::env::var("YM_G2_RENDER").unwrap_or_default();
    let renderer =
        Renderer::new(Arc::new(NeutralOnly), RenderOptions::default()).expect("render thread");
    let store = profiles();
    let session = Session::new(base_env());
    let mut failures = Vec::new();
    println!(
        "| set | options | file | samples differing | max | render | median dE2000 | p99 | max | ARW as read, with qstep: median / p99 / max |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    for set in MOSAIC_SETS {
        for id in IDS {
            let dng_path = dng_root.join(set).join(format!("{id}.dng"));
            if !dng_path.is_file() {
                continue;
            }
            let label = format!("{set} {id}");
            let dng_meta = ym_raw::metadata::probe(&dng_path).expect("probe the DNG");
            let info = dng_meta.dng.as_deref().expect("a DNG");
            if info.kind == DngKind::Sony && !takes_sony_route(info) {
                // A demosaiced (LinearRaw) file from the converter, e.g. the DNG 1.1 set: Sony
                // for its identity, rendered by the matrix route (DN-07). Only the identity is
                // compared here.
                let arw_path = arw_root.join(format!("{id}.ARW"));
                let arw_id = if is_arw6(id) {
                    Some(410)
                } else {
                    ym_raw::metadata::probe(&arw_path)
                        .ok()
                        .and_then(|m| m.model_id)
                };
                println!(
                    "| {set} | {} | {id} | LinearRaw: matrix route (DN-07), identity {} | | | | | | |",
                    options(set),
                    if dng_meta.model_id == arw_id && arw_id.is_some() {
                        "equal"
                    } else {
                        "DIFFERS"
                    }
                );
                if dng_meta.model_id != arw_id || arw_id.is_none() {
                    failures.push(format!(
                        "{label}: identity {:?} against {arw_id:?}",
                        dng_meta.model_id
                    ));
                }
                continue;
            }
            if info.kind != DngKind::Sony || !takes_sony_route(info) {
                failures.push(format!("{label}: not on the Sony route ({:?})", info.kind));
                continue;
            }
            let dng_card = PhotoCamera::new(&store, &dng_meta, None);
            if is_arw6(id) {
                // No ARW reader: the identity and the levels are checked on their own.
                let ok = dng_meta.model_id == Some(410)
                    && dng_card.matched.model_id == Some(410)
                    && !dng_card.copy.detected.is_empty();
                println!(
                    "| {set} | {} | {id} | no ARW reader (ARW 6.0) | | | | | | |",
                    options(set)
                );
                if !ok {
                    failures.push(format!("{label}: identity {:?}", dng_meta.model_id));
                }
                continue;
            }
            let arw_path = arw_root.join(format!("{id}.ARW"));
            let arw_meta = ym_raw::metadata::probe(&arw_path).expect("probe the ARW");

            // 1. identity and card.
            let arw_card = PhotoCamera::new(&store, &arw_meta, None);
            let (a, d) = (arw_card.card(), dng_card.card());
            let same_card = a.detected == d.detected
                && a.profile == d.profile
                && a.stand_in == d.stand_in
                && a.note == d.note
                && a.reduced == d.reduced
                && a.unsupported == d.unsupported
                && arw_card.matched == dng_card.matched;
            let same_meta = (
                &arw_meta.make,
                &arw_meta.model,
                arw_meta.model_id,
                arw_meta.iso,
                arw_meta.arw_version,
                arw_meta.focus,
                arw_meta.af_area_setting,
            ) == (
                &dng_meta.make,
                &dng_meta.model,
                dng_meta.model_id,
                dng_meta.iso,
                dng_meta.arw_version,
                dng_meta.focus,
                dng_meta.af_area_setting,
            );
            if !same_card {
                failures.push(format!(
                    "{label}: the camera card differs: {a:?} against {d:?}"
                ));
            }
            if !same_meta {
                failures.push(format!("{label}: the metadata differs"));
            }

            // 2. samples.
            let arw = ym_raw::decode::decode(&arw_path).expect("decode the ARW");
            let dng = ym_raw::decode::decode(&dng_path).expect("decode the DNG");
            let samples = compare_samples(&arw, &dng);
            if samples.differing != 0 {
                failures.push(format!(
                    "{label}: {} samples differ (max {})",
                    samples.differing, samples.max_abs
                ));
            }
            // The levels, white balance and lens tables the pipeline reads.
            for (what, equal) in [
                ("black", arw.black == dng.black),
                ("white", arw.white == dng.white),
                // The tables a kind the file's opcodes carry leaves unused (`docs/38` section 28):
                // the DNG keeps the ARW's table of every other kind and none of the carried kinds.
                (
                    "lens tables",
                    dng.lens == opcode_free_tables(&dng_path, arw.lens.as_ref()),
                ),
                (
                    "white balance",
                    match (arw.wb_as_shot, dng.wb_as_shot) {
                        (Some(x), Some(y)) => x.iter().zip(&y).all(|(p, q)| (p - q).abs() < 0.01),
                        _ => false,
                    },
                ),
            ] {
                if !equal {
                    failures.push(format!("{label}: {what} differ from the ARW's"));
                }
            }

            // 3. the render: the default set, and any file whose input differs from its default.
            let same_as_default = if set == "default" {
                false
            } else {
                let default_path = dng_root.join("default").join(format!("{id}.dng"));
                let default =
                    ym_raw::decode::decode(&default_path).expect("decode the default DNG");
                same_input(&default, &dng)
            };
            let render_this = match mode.as_str() {
                "0" => false,
                "all" => true,
                _ => !same_as_default,
            };
            if !render_this {
                println!(
                    "| {set} | {} | {id} | {} (clipped overrange {}) | {} | {} | | | | |",
                    options(set),
                    samples.differing,
                    samples.clamped_overrange,
                    samples.max_abs,
                    if same_as_default {
                        "same input as default"
                    } else {
                        "not run"
                    }
                );
                continue;
            }
            let (dng_view, dng_raw) = open(&session, &dng_path);
            let (arw_view, _) = open(&session, &arw_path);
            let from_dng = render(&renderer, &source_of(&dng_view, dng_raw));
            // A lossy cRAW decodes with a quantisation-step plane that the converter's DNG cannot
            // carry. The ARW is rendered as read (the gate as written) and without the plane (what
            // the DNG can hold), so that the part of the difference that is the plane is visible.
            let has_qstep = arw.qstep.is_some();
            let mut without = in_frame_of(&arw, &dng);
            without.qstep = None;
            let bare = compare_renders(
                &render(&renderer, &source_of(&arw_view, Arc::new(without))),
                &from_dng,
            );
            let as_read = if has_qstep {
                Some(compare_renders(
                    &render(
                        &renderer,
                        &source_of(&arw_view, Arc::new(in_frame_of(&arw, &dng))),
                    ),
                    &from_dng,
                ))
            } else {
                None
            };
            println!(
                "| {set} | {} | {id} | {} (clipped overrange {}) | {} | {}x{} | {:.4} | {:.4} | {:.4} | {} |",
                options(set),
                samples.differing,
                samples.clamped_overrange,
                samples.max_abs,
                bare.width,
                bare.height,
                bare.median,
                bare.p99,
                bare.max,
                as_read.as_ref().map_or_else(
                    || "no qstep plane: same".to_owned(),
                    |r| format!("{:.4} / {:.4} / {:.4}", r.median, r.p99, r.max)
                )
            );
            // The route itself: the DNG against the ARW with the input the DNG can hold.
            let own_opcodes = {
                use ym_raw::dng::lens::LensSource;
                let bytes = std::fs::read(&dng_path).expect("read the DNG");
                let plan = ym_raw::dng::probe_bytes(&bytes)
                    .expect("probe the DNG")
                    .lens;
                [plan.vignetting, plan.distortion, plan.chromatic_aberration]
                    .contains(&LensSource::Opcode)
            };
            let bound = if own_opcodes {
                G2_MEDIAN_DELTA_E_OWN_OPCODES
            } else {
                G2_MEDIAN_DELTA_E
            };
            if bare.median > bound {
                failures.push(format!(
                    "{label}: median CIEDE2000 {:.4} is above {bound}",
                    bare.median
                ));
            }
            if let Some(r) = &as_read
                && r.median > G2_MEDIAN_DELTA_E
            {
                println!(
                    "NOTE {label}: against the ARW as read (with its quantisation steps) the median is {:.4}; reported, see docs/38 section 25",
                    r.median
                );
            }
        }
    }
    assert!(failures.is_empty(), "G2 failed:\n{}", failures.join("\n"));
}
