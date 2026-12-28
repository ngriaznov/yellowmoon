//! The Fill method of the Object Removal node (task OR-12; `docs/37-object-removal.md` sections 3.6 and 9, the Fill row), at the
//! level of the field: the content `F` of a hole, its `ContentGrid`, and what the apply (`ym_color::removal`) makes of a
//! `PieceAnalysis` built from it. The pipeline does not draw removals yet (OR-07b), so these tests build the analysis themselves.
//!
//! The scenes are analytic (a function of the pixel, read as windows through a [`PictureSource`]), so nothing is stored and a crop of
//! 3000 px costs only the read. The network needs the weights (`tools/fetch/inpaint.sh`) and an optimised build; a test that cannot
//! run says "SKIPPED" and passes, unless `YM_REQUIRE_INPAINT=1` (CI) makes that a failure. Run with
//! `cargo test -p ym-core --release --test fill -- --nocapture`.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use ym_color::mask_raster::Area;
use ym_color::removal::double::disc_mask;
use ym_color::removal::{
    Base, ContentGrid, Picture, PieceAnalysis, RemovalMask, Render, Window, fill_value, reduce,
    render_pieces,
};
use ym_core::pipeline::RemovalAnalyser;
use ym_core::pipeline::removal::fill::FillSource;
use ym_core::settings::NO_FILL_MODEL_SENTENCE;
use ym_ml::inpaint::{InpaintNet, WEIGHTS_FILE};
use ym_removal::analysis::{
    FieldError, FieldSource, ForbiddenSet, PictureSource, PieceField, PieceRequest, analyse_piece,
};
use ym_removal::holes::{HealPath, Piece, Resolved};

// ---- the bounds (starting values: the numbers of docs/STATUS.md are what they were set from) -------------------------------------------

/// A hole in a constant field is the constant to this many codes (LogC4).
const CONSTANT_TOL: f64 = 0.02;
/// A straight edge through the hole continues to within this many pixels at the crop's scale (`docs/37` section 9, *starting*).
const EDGE_TOL_SIGMA: f64 = 2.0;
/// A grade upstream (a gain of the whole picture, here a shift of the codes) moves the fill with the rim, to this many codes.
const GRADE_TOL: f64 = 0.02;
/// The mean step between the fill and the picture across the outer edge of `H_d`, in codes, after the tone correction.
const RIM_STEP_TOL: f64 = 0.02;

// ---- files ---------------------------------------------------------------------------------------------------------------------------

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn truthy(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v != "0" && !v.is_empty())
}

fn require() -> bool {
    truthy("YM_REQUIRE_INPAINT")
}

fn skip(msg: &str) {
    assert!(!require(), "{msg}");
    println!("SKIPPED: {msg}");
}

/// Whether the slow tests run in this build.
fn heavy_ok() -> bool {
    if cfg!(debug_assertions) && !(require() || truthy("YM_INPAINT_FULL")) {
        println!(
            "SKIPPED: Big-LaMa needs an optimised build for this test (cargo test -p ym-core --release --test fill); YM_INPAINT_FULL=1 runs it anyway"
        );
        return false;
    }
    true
}

/// The loaded network, or `None` after printing why not.
fn net() -> Option<std::sync::Arc<InpaintNet>> {
    static NET: OnceLock<Option<std::sync::Arc<InpaintNet>>> = OnceLock::new();
    NET.get_or_init(|| {
        let dir = repo().join("data/models/inpaint");
        if !dir.join(WEIGHTS_FILE).exists() {
            skip(&format!(
                "no Big-LaMa weights in {} (run tools/fetch/inpaint.sh)",
                dir.display()
            ));
            return None;
        }
        Some(std::sync::Arc::new(
            InpaintNet::load(&dir).expect("the weights load and match SHA256SUMS"),
        ))
    })
    .clone()
}

fn source(threads: usize) -> Option<std::sync::Arc<FillSource>> {
    if !heavy_ok() {
        return None;
    }
    net().map(|n| FillSource::from_net(n, Some(threads)))
}

// ---- scenes and holes -----------------------------------------------------------------------------------------------------------------

/// A scene given as a function of the pixel (LogC4 codes), read as windows.
struct Scene<F: Fn(i64, i64) -> [f64; 3] + Sync> {
    f: F,
}

impl<F: Fn(i64, i64) -> [f64; 3] + Sync> PictureSource for Scene<F> {
    fn window(&self, area: Area) -> Result<Picture, FieldError> {
        Ok(Picture::from_fn(
            Window::new(area.x, area.y, area.w, area.h),
            &self.f,
        ))
    }
    fn guide(&self, area: Area) -> Result<Vec<f64>, FieldError> {
        let mut out = Vec::with_capacity(area.w * area.h);
        for y in area.y..area.y + area.h as i64 {
            for x in area.x..area.x + area.w as i64 {
                let p = (self.f)(x, y);
                out.push((p[0] + p[1] + p[2]) / 3.0);
            }
        }
        Ok(out)
    }
}

/// A disc hole with its band, in a photo of `width` x `height`, and the piece that describes it.
struct Hole {
    mask: RemovalMask,
    piece: Piece,
    frame: Window,
    /// A stand-in for the piece's hole, which a Fill does not read (a Heal's search does).
    any: ym_removal::holes::Hole,
}

fn disc_hole(
    index: usize,
    photo: (usize, usize),
    centre: [f64; 2],
    radius: f64,
    band: f64,
) -> Hole {
    let reach = (radius + band).ceil() as i64 + 1;
    let x0 = (centre[0] as i64 - reach).max(0);
    let y0 = (centre[1] as i64 - reach).max(0);
    let x1 = (centre[0] as i64 + reach).min(photo.0 as i64);
    let y1 = (centre[1] as i64 + reach).min(photo.1 as i64);
    let window = Window::new(x0, y0, (x1 - x0) as usize, (y1 - y0) as usize);
    let mask = disc_mask(window, centre, radius, band).expect("a mask");
    let area = (std::f64::consts::PI * radius * radius) as u64;
    let piece = Piece {
        index,
        bbox: Area {
            x: (centre[0] - radius).floor() as i64,
            y: (centre[1] - radius).floor() as i64,
            w: (2.0 * radius).ceil() as usize + 1,
            h: (2.0 * radius).ceil() as usize + 1,
        },
        area_px: area,
        thickness_px: 2.0 * radius,
        thickness: 2.0 * radius / photo.0.max(photo.1) as f64,
        length_px: 2.0 * radius,
        length: 2.0 * radius / photo.0.max(photo.1) as f64,
        band_px: band,
    };
    let any = ym_removal::holes::build_hole(
        &ym_removal::holes::Selection::Spot(ym_removal::holes::SpotSelection {
            center: [0.5, 0.5],
            radius: 0.01,
        }),
        &ym_removal::holes::HoleSettings::default(),
        ym_removal::holes::Frame {
            width: photo.0,
            height: photo.1,
        },
    )
    .expect("a hole");
    Hole {
        mask,
        piece,
        frame: Window::new(0, 0, photo.0, photo.1),
        any,
    }
}

static PASS: AtomicU64 = AtomicU64::new(1000);

/// The request of piece `i` of `holes` (all pieces of one removal), a fresh pass for each analysis.
fn request<'a>(
    holes: &'a [Hole],
    masks: &'a [RemovalMask],
    i: usize,
    picture: &'a dyn PictureSource,
    forbidden: &'a ForbiddenSet,
    pass: u64,
    cancelled: &'a (dyn Fn() -> bool + Sync),
) -> PieceRequest<'a> {
    PieceRequest {
        removal: 1,
        variant: 0,
        resolved: Resolved::Fill,
        heal_path: HealPath::Segments,
        piece: &holes[i].piece,
        mask: &holes[i].mask,
        hole: &holes[i].any,
        masks,
        pass,
        frame: holes[i].frame,
        forbidden,
        holes: forbidden,
        skin: None,
        picture,
        cancelled,
    }
}

/// The content of the one piece of `hole` in `scene`.
fn content_of(
    src: &FillSource,
    scene: &dyn PictureSource,
    hole: Hole,
) -> Result<ContentGrid, FieldError> {
    let holes = [hole];
    let masks = vec![holes[0].mask.clone()];
    let forbidden = ForbiddenSet::new();
    let pass = PASS.fetch_add(1, Ordering::Relaxed);
    let req = request(&holes, &masks, 0, scene, &forbidden, pass, &|| false);
    match src.make(&req)? {
        PieceField::Fill { content, offsets } => {
            assert!(
                offsets.is_none(),
                "a Fill has no texture offsets in this version"
            );
            Ok(content)
        }
        PieceField::Heal(_) | PieceField::HealSegments(_) | PieceField::Diffuse(_) => {
            panic!("a Fill gave a Heal's field")
        }
    }
}

/// The analysis (field, rim samples, tone grid) of a hole.
fn analysis_of(
    src: &dyn FieldSource,
    scene: &dyn PictureSource,
    hole: Hole,
) -> Result<PieceAnalysis, FieldError> {
    let holes = [hole];
    let masks = vec![holes[0].mask.clone()];
    let forbidden = ForbiddenSet::new();
    let pass = PASS.fetch_add(1, Ordering::Relaxed);
    let req = request(&holes, &masks, 0, scene, &forbidden, pass, &|| false);
    analyse_piece(src, &req, None, &|_, _| false).map(|mut parts| parts.remove(0))
}

/// The node's input over the box of `H_d` grown by `by` pixels, cut to the photo, from the scene shifted by `shift` codes.
fn input_over(
    scene: &dyn PictureSource,
    hole: &Window,
    by: i64,
    photo: (usize, usize),
    shift: f64,
) -> Picture {
    let x0 = (hole.x - by).max(0);
    let y0 = (hole.y - by).max(0);
    let x1 = (hole.x1() + by).min(photo.0 as i64);
    let y1 = (hole.y1() + by).min(photo.1 as i64);
    let area = Area {
        x: x0,
        y: y0,
        w: (x1 - x0) as usize,
        h: (y1 - y0) as usize,
    };
    let p = scene.window(area).expect("the scene");
    Picture::from_fn(p.window, |x, y| {
        let v = p.get(x, y).expect("inside");
        [v[0] + shift, v[1] + shift, v[2] + shift]
    })
}

/// The cells of the content grid, read at their own centres.
fn cells(c: &ContentGrid) -> Vec<[f64; 3]> {
    let mut out = Vec::with_capacity(c.width * c.height);
    for j in 0..c.height {
        for i in 0..c.width {
            let at = c.cell_centre(i, j);
            out.push(c.sample(at[0], at[1]));
        }
    }
    out
}

fn bits(c: &ContentGrid) -> Vec<[u64; 3]> {
    cells(c).into_iter().map(|p| p.map(f64::to_bits)).collect()
}

// ---- the rules that need no model -------------------------------------------------------------------------------------------------

#[test]
fn a_copy_without_the_weights_makes_the_fill_cant_be_made_with_a_plain_sentence() {
    let missing = FillSource::missing();
    assert!(missing.builds(Resolved::Fill));
    assert!(!missing.builds(Resolved::Heal));
    let scene = Scene {
        f: |_, _| [0.3, 0.3, 0.3],
    };
    let hole = disc_hole(0, (1200, 900), [600.0, 450.0], 60.0, 4.0);
    let err = content_of(&missing, &scene, hole).expect_err("no weights");
    assert_eq!(err, FieldError::Failed(NO_FILL_MODEL_SENTENCE.to_owned()));
    assert_eq!(
        NO_FILL_MODEL_SENTENCE,
        "This copy of Yellowmoon has no Fill model. Reinstall the app."
    );
    // The built-in analyser of a copy with no data folder says the same, and builds Heal too (OR-07b).
    let analyser = RemovalAnalyser::built_in();
    assert!(analyser.source().builds(Resolved::Fill));
    assert!(analyser.source().builds(Resolved::Heal));
    let hole = disc_hole(0, (1200, 900), [600.0, 450.0], 60.0, 4.0);
    let err = analysis_of(analyser.source(), &scene, hole).expect_err("no weights");
    assert_eq!(err, FieldError::Failed(NO_FILL_MODEL_SENTENCE.to_owned()));
    // A folder with no weights is the same copy.
    let empty = std::env::temp_dir().join("yellowmoon-no-fill-weights");
    assert!(FillSource::probe(&empty).is_none());
    assert!(!FillSource::open(&empty).available());
}

#[test]
fn the_source_has_no_random_numbers() {
    // The method's files hold no use of a random generator (`docs/37` section 9, the Fill row).
    for text in [
        include_str!("../src/pipeline/removal/fill.rs"),
        include_str!("../../ym-removal/src/fill.rs"),
    ] {
        for word in [
            "rand::",
            "thread_rng",
            "RandomState",
            "fastrand",
            "getrandom",
            "SmallRng",
        ] {
            assert!(!text.contains(word), "{word} in a Fill source");
        }
    }
}

#[test]
fn the_analyser_names_the_weights_and_the_crop_rules_in_its_key() {
    let a = RemovalAnalyser::built_in();
    assert!(
        a.id()
            .starts_with("built-in/heal:3/fill:none:m1-g512/1024@5-s0.5"),
        "{}",
        a.id()
    );
}

// ---- the network ---------------------------------------------------------------------------------------------------------------------

#[test]
fn a_hole_in_a_constant_field_is_the_constant_and_the_grain_adds_nothing() {
    let Some(src) = source(2) else { return };
    let photo = (1600, 1200);
    let colour = [0.30, 0.33, 0.28];
    let scene = Scene {
        f: move |_, _| colour,
    };
    let hole = disc_hole(0, photo, [800.0, 600.0], 150.0, 4.0);
    let window = hole.mask.window;
    let analysis = analysis_of(src.as_ref(), &scene, hole).expect("the analysis");
    let Base::Fill { content, offsets } = &analysis.base else {
        panic!("a Fill's base")
    };
    assert!(offsets.is_none());
    assert_eq!(
        (content.width, content.height),
        (512, 512),
        "sigma_512 = {:.2}",
        content.extent[0] / 512.0
    );
    let v = input_over(&scene, &window, 40, photo, 0.0);
    let ctx = Render {
        v: &v,
        texture: None,
        key: None,
        edge_px: 3.0,
        seed: 7,
        unbounded_grain: false,
    };
    let red = reduce(&analysis, &ctx);
    assert!(
        red.sigma().iter().all(|s| *s < 1e-9),
        "no grain where the rim has none"
    );
    let mut worst = 0.0f64;
    for y in window.y..window.y1() {
        for x in window.x..window.x1() {
            if analysis.mask.in_hole(x, y) {
                let f = fill_value(&analysis, &red, &ctx, x, y);
                for c in 0..3 {
                    assert!(f[c].is_finite());
                    worst = worst.max((f[c] - colour[c]).abs());
                }
            }
        }
    }
    println!("constant field: worst |fill - constant| = {worst:.5} codes (bound {CONSTANT_TOL})");
    assert!(worst < CONSTANT_TOL, "{worst}");
}

#[test]
fn a_straight_edge_through_the_hole_continues_within_two_pixels_at_the_crops_scale() {
    let Some(src) = source(2) else { return };
    let photo = (1600, 1200);
    let (dark, light) = ([0.25, 0.26, 0.24], [0.45, 0.46, 0.44]);
    // Pixels from x = 800 on are light: the edge lies between 799 and 800, at x = 799.5.
    let scene = Scene {
        f: move |x, _| if x < 800 { dark } else { light },
    };
    let hole = disc_hole(0, photo, [800.0, 600.0], 140.0, 4.0);
    let window = hole.mask.window;
    let analysis = analysis_of(src.as_ref(), &scene, hole).expect("the analysis");
    let sigma = match &analysis.base {
        Base::Fill { content, .. } => content.extent[0] / content.width as f64,
        Base::Heal { .. } | Base::Diffuse { .. } => panic!("a Fill's base"),
    };
    let v = input_over(&scene, &window, 40, photo, 0.0);
    let ctx = Render {
        v: &v,
        texture: None,
        key: None,
        edge_px: 3.0,
        seed: 7,
        unbounded_grain: false,
    };
    let out = render_pieces(std::slice::from_ref(&analysis), &ctx);
    let mid = 0.35;
    let mut worst = 0.0f64;
    let mut rows = 0;
    for y in (window.y + 4)..(window.y1() - 4) {
        // The crossing of the middle level along the row, inside the hole.
        let mut crossing = None;
        for x in (window.x + 1)..window.x1() {
            let (a, b) = (
                out.get(x - 1, y).expect("in")[0],
                out.get(x, y).expect("in")[0],
            );
            if a < mid && b >= mid {
                crossing = Some((x - 1) as f64 + (mid - a) / (b - a));
                break;
            }
        }
        let Some(at) = crossing else { continue };
        worst = worst.max((at - 799.5).abs());
        rows += 1;
    }
    println!(
        "edge: {rows} rows, worst crossing error {worst:.2} px; the crop's scale is {sigma:.2} px a cell (bound {EDGE_TOL_SIGMA} sigma = {:.2} px)",
        EDGE_TOL_SIGMA * sigma * 512.0 / 512.0
    );
    assert!(rows > 100, "the edge was found in {rows} rows");
    // `sigma` above is the photo pixels per grid cell: the crop's scale.
    assert!(
        worst <= EDGE_TOL_SIGMA * sigma,
        "{worst} px against {}",
        EDGE_TOL_SIGMA * sigma
    );
}

#[test]
fn a_grade_upstream_moves_the_fill_with_the_rim() {
    let Some(src) = source(2) else { return };
    let photo = (1600, 1200);
    let scene = Scene {
        f: |x, y| {
            let t = 0.0001 * x as f64 + 0.00005 * y as f64;
            [0.28 + t, 0.30 + t, 0.26 + t]
        },
    };
    let hole = disc_hole(0, photo, [800.0, 600.0], 120.0, 4.0);
    let window = hole.mask.window;
    // The analysis is made on the Input's picture; the node's input is graded (here a shift of every code), as Main's exposure would.
    let analysis = analysis_of(src.as_ref(), &scene, hole).expect("the analysis");
    let shift = 0.05;
    let graded = input_over(&scene, &window, 40, photo, shift);
    let ctx = Render {
        v: &graded,
        texture: None,
        key: None,
        edge_px: 3.0,
        seed: 7,
        unbounded_grain: false,
    };
    let red = reduce(&analysis, &ctx);
    let mut worst = 0.0f64;
    for y in window.y..window.y1() {
        for x in window.x..window.x1() {
            if analysis.mask.in_hole(x, y) {
                let f = fill_value(&analysis, &red, &ctx, x, y);
                let truth = (scene.f)(x, y);
                for c in 0..3 {
                    worst = worst.max((f[c] - (truth[c] + shift)).abs());
                }
            }
        }
    }
    println!("graded input: worst |fill - (truth + shift)| = {worst:.5} codes (bound {GRADE_TOL})");
    assert!(worst < GRADE_TOL, "{worst}");
}

#[test]
fn the_same_bits_on_1_2_and_8_threads_at_512() {
    let (Some(a), Some(b), Some(c)) = (source(1), source(2), source(8)) else {
        return;
    };
    let photo = (1600, 1200);
    let scene = Scene {
        f: |x, y| {
            let s = (0.05 * x as f64).sin() * (0.04 * y as f64).cos();
            [0.30 + 0.04 * s, 0.32 + 0.03 * s, 0.27 + 0.05 * s]
        },
    };
    let make = || disc_hole(0, photo, [800.0, 600.0], 130.0, 4.0);
    let one = content_of(&a, &scene, make()).expect("1 thread");
    let two = content_of(&b, &scene, make()).expect("2 threads");
    let eight = content_of(&c, &scene, make()).expect("8 threads");
    assert_eq!((one.width, one.height), (512, 512));
    let reference = bits(&one);
    assert!(cells(&one).iter().all(|p| p.iter().all(|v| v.is_finite())));
    assert_eq!(bits(&two), reference, "2 threads differ from 1");
    assert_eq!(bits(&eight), reference, "8 threads differ from 1");
    assert_eq!(one, two);
    assert_eq!(one, eight);
}

#[test]
fn at_1024_the_same_bits_on_1_2_and_8_threads_the_content_is_finite_and_the_rim_is_continuous() {
    let (Some(a), Some(b), Some(c)) = (source(1), source(2), source(8)) else {
        return;
    };
    let photo = (4000, 3000);
    let scene = Scene {
        f: |x, y| {
            let t = 0.00003 * x as f64 + 0.00002 * y as f64;
            let s = (0.011 * x as f64).sin() * (0.009 * y as f64).cos();
            [
                0.27 + t + 0.02 * s,
                0.30 + t + 0.015 * s,
                0.25 + t + 0.02 * s,
            ]
        },
    };
    // H_d is 868 px across: the crop is 2604 px, sigma_512 = 5.09, so the network takes the 1024 grid.
    let make = || disc_hole(0, photo, [2000.0, 1500.0], 430.0, 4.0);
    let started = std::time::Instant::now();
    let one = content_of(&a, &scene, make()).expect("1 thread");
    println!(
        "1024 grid on 1 thread: {:.1} s",
        started.elapsed().as_secs_f64()
    );
    assert_eq!((one.width, one.height), (1024, 1024));
    assert!(cells(&one).iter().all(|p| p.iter().all(|v| v.is_finite())));
    let started = std::time::Instant::now();
    let two = content_of(&b, &scene, make()).expect("2 threads");
    println!(
        "1024 grid on 2 threads: {:.1} s",
        started.elapsed().as_secs_f64()
    );
    let eight = content_of(&c, &scene, make()).expect("8 threads");
    assert_eq!(bits(&two), bits(&one), "2 threads differ from 1");
    assert_eq!(bits(&eight), bits(&one), "8 threads differ from 1");

    // The rim after the apply's tone correction: the step between the fill and the picture across the outer edge of H_d.
    let hole = make();
    let window = hole.mask.window;
    let analysis = analysis_of(b.as_ref(), &scene, hole).expect("the analysis");
    let v = input_over(&scene, &window, 40, photo, 0.0);
    let ctx = Render {
        v: &v,
        texture: None,
        key: None,
        edge_px: 3.0,
        seed: 7,
        unbounded_grain: false,
    };
    let red = reduce(&analysis, &ctx);
    let zero = ym_color::removal::Reduction::zero(&analysis);
    let step = |r: &ym_color::removal::Reduction| -> f64 {
        let (mut sum, mut n) = (0.0, 0u64);
        for y in window.y..window.y1() {
            for x in window.x..window.x1() {
                if !analysis.mask.in_filled(x, y) {
                    continue;
                }
                // A pixel of H_d with a neighbour outside it: compare its fill value with that neighbour's picture value.
                for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                    let (nx, ny) = (x + dx, y + dy);
                    if analysis.mask.in_filled(nx, ny) {
                        continue;
                    }
                    if let Some(outside) = v.get(nx, ny) {
                        let f = fill_value(&analysis, r, &ctx, x, y);
                        sum += (0..3).map(|c| (f[c] - outside[c]).abs()).sum::<f64>() / 3.0;
                        n += 1;
                    }
                }
            }
        }
        sum / n as f64
    };
    let (corrected, raw) = (step(&red), step(&zero));
    println!(
        "1024 rim: mean step {corrected:.5} codes after the tone correction, {raw:.5} before (bound {RIM_STEP_TOL})"
    );
    assert!(corrected < RIM_STEP_TOL, "{corrected}");
    assert!(
        corrected <= raw + 1e-3,
        "the correction made the rim worse: {corrected} against {raw}"
    );
}

#[test]
fn the_rim_is_continuous_at_512_too() {
    let Some(src) = source(2) else { return };
    let photo = (1600, 1200);
    let scene = Scene {
        f: |x, y| {
            let t = 0.0001 * x as f64 + 0.00005 * y as f64;
            let s = (0.02 * x as f64).sin() * (0.017 * y as f64).cos();
            [
                0.27 + t + 0.02 * s,
                0.30 + t + 0.015 * s,
                0.25 + t + 0.02 * s,
            ]
        },
    };
    let hole = disc_hole(0, photo, [800.0, 600.0], 140.0, 4.0);
    let window = hole.mask.window;
    let analysis = analysis_of(src.as_ref(), &scene, hole).expect("the analysis");
    let v = input_over(&scene, &window, 40, photo, 0.0);
    let ctx = Render {
        v: &v,
        texture: None,
        key: None,
        edge_px: 3.0,
        seed: 7,
        unbounded_grain: false,
    };
    let red = reduce(&analysis, &ctx);
    let (mut sum, mut n) = (0.0, 0u64);
    for y in window.y..window.y1() {
        for x in window.x..window.x1() {
            if !analysis.mask.in_filled(x, y) {
                continue;
            }
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                if analysis.mask.in_filled(x + dx, y + dy) {
                    continue;
                }
                if let Some(outside) = v.get(x + dx, y + dy) {
                    let f = fill_value(&analysis, &red, &ctx, x, y);
                    sum += (0..3).map(|c| (f[c] - outside[c]).abs()).sum::<f64>() / 3.0;
                    n += 1;
                }
            }
        }
    }
    let step = sum / n as f64;
    println!("512 rim: mean step {step:.5} codes (bound {RIM_STEP_TOL})");
    assert!(step < RIM_STEP_TOL, "{step}");
}

#[test]
fn pieces_that_share_a_crop_run_the_network_once_and_get_the_same_content() {
    let Some(src) = source(2) else { return };
    let photo = (1600, 1200);
    let scene = Scene {
        f: |x, y| {
            let t = 0.0001 * x as f64;
            let s = (0.03 * x as f64).sin() * (0.02 * y as f64).cos();
            [0.28 + t + 0.02 * s, 0.30 + t, 0.26 + t]
        },
    };
    // Two holes 140 px apart: their crops (about 800 px) overlap by far more than half.
    let holes = [
        disc_hole(0, photo, [700.0, 600.0], 60.0, 4.0),
        disc_hole(1, photo, [840.0, 600.0], 60.0, 4.0),
    ];
    let masks: Vec<RemovalMask> = holes.iter().map(|h| h.mask.clone()).collect();
    let forbidden = ForbiddenSet::new();
    let pass = PASS.fetch_add(1, Ordering::Relaxed);
    let before = src.runs();
    let mut contents = Vec::new();
    for i in 0..2 {
        let req = request(&holes, &masks, i, &scene, &forbidden, pass, &|| false);
        match src.make(&req).expect("a field") {
            PieceField::Fill { content, .. } => contents.push(content),
            PieceField::Heal(_) | PieceField::HealSegments(_) | PieceField::Diffuse(_) => {
                panic!("a Fill gave a Heal's field")
            }
        }
    }
    assert_eq!(
        src.runs() - before,
        1,
        "one network run for two pieces of one crop"
    );
    assert_eq!(contents[0], contents[1]);
    // The crop holds both holes: the content of the second hole is filled, not a copy of the picture (the picture there is a
    // known pixel to a network that was not told about the second hole).
    let second = contents[0].sample(840.0, 600.0);
    println!("second hole's content {second:?}");
    // Another removal's pass does not take the first's result: a new pass runs the network again.
    let again = PASS.fetch_add(1, Ordering::Relaxed);
    let req = request(&holes, &masks, 1, &scene, &forbidden, again, &|| false);
    src.make(&req).expect("a field");
    assert_eq!(src.runs() - before, 2);
}

#[test]
fn a_stop_ends_the_fill_before_anything_is_read() {
    let photo = (1600, 1200);
    let scene = Scene {
        f: |_, _| [0.3, 0.3, 0.3],
    };
    let holes = [disc_hole(0, photo, [800.0, 600.0], 80.0, 4.0)];
    let masks: Vec<RemovalMask> = holes.iter().map(|h| h.mask.clone()).collect();
    let forbidden = ForbiddenSet::new();
    let src = FillSource::missing();
    let req = request(&holes, &masks, 0, &scene, &forbidden, 1, &|| true);
    assert_eq!(src.make(&req).expect_err("stopped"), FieldError::Cancelled);
}

#[test]
fn a_stop_after_the_read_ends_the_fill_and_the_network_does_not_run() {
    let Some(src) = source(2) else { return };
    let photo = (1600, 1200);
    let scene = Scene {
        f: |_, _| [0.3, 0.3, 0.3],
    };
    let holes = [disc_hole(0, photo, [800.0, 600.0], 80.0, 4.0)];
    let masks: Vec<RemovalMask> = holes.iter().map(|h| h.mask.clone()).collect();
    let forbidden = ForbiddenSet::new();
    let asked = std::sync::atomic::AtomicUsize::new(0);
    // The questions come before the network, after the read and after the resampling: the fourth stops it before the network runs.
    let cancelled = || asked.fetch_add(1, Ordering::SeqCst) >= 3;
    let before = src.runs();
    let req = request(&holes, &masks, 0, &scene, &forbidden, 1, &cancelled);
    assert_eq!(src.make(&req).expect_err("stopped"), FieldError::Cancelled);
    assert_eq!(src.runs(), before);
}
