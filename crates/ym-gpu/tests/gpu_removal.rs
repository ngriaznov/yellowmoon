//! OR-13 (`docs/37-object-removal.md` sections 4.5 and 9, "Device parity"): the Object Removal node's kernel
//! (`shaders/removal.wgsl`, `kernels::removal`) against the CPU reference (`ym_color::removal`, `ym_color::removal::geo`).
//!
//! What is asserted (the bounds are stated here, the measured numbers are printed and written into `docs/STATUS.md`):
//!
//! | Case | Asserted |
//! |---|---|
//! | the grain's integer sum `S` of places (negative ones included), seeds and channels | bit for bit `grain::uniform_sum` |
//! | the grain's `z` | bit for bit the f32 expression `(S + 2 - 131072) / 65536 * sqrt 3`, and within [`Z_BOUND`] of the f64 oracle |
//! | the analysis picture at scale 1 (the gather at whole places) | bit for bit the input's pixels |
//! | the reduction pass (`delta_k`, the membrane on the tone grid, the grain's matrix) of Heal, Fill and edge pieces | at most [`REDUCE_BOUND`] from `ym_color::removal::reduce` |
//! | a cluster at scale 1 (Heal, Fill, overlapping pieces, a hard edge, a hole at the frame's edge) | `W` within [`W_BOUND`], `F` weighted by `W` within [`F_BOUND`] of `geo::render_cluster` |
//! | a cluster through a geometry (a quarter-size view, a 2.5 step, a turn by an angle) | the same bounds |
//! | a diffusion path's content made by the caller | as the same piece given as a Fill on the CPU |
//! | a Show mask cluster (weights alone) | `W` as above, `F` exactly 0 |
//!
//! `F` is compared where it counts: the chain blends `m = W k`, so the picture's error is `W |dF|`, and `F = V + (O - I) / W` is not
//! a stable number where `W` is tiny (a quotient of two f32 values that agree to 6e-8). `F` itself is held to [`F_BOUND`] where
//! `W` is at least a half.

mod common;

use ym_color::removal::double::{
    content_from_fn, content_ramp, fill_piece, heal_constant_piece, offset_ramp, textured_scene,
};
use ym_color::removal::geo::{Geometry, PieceRun, Unit, analysis_picture, render_cluster};
use ym_color::removal::{
    Base, ContentGrid, OffsetField, Picture, PieceAnalysis, Render, Window, grain, reduce,
};
use ym_gpu::cpu::Placement;
use ym_gpu::device::GpuContext;
use ym_gpu::image::GpuImage;
use ym_gpu::kernels::removal::{
    ClusterData, ClusterIo, HostRun, PieceDesc, carry_plane, cluster_host, diffuse_window,
    gather_plane, noise_host,
};
use ym_gpu::queue::{JobSpec, Priority};

use common::gpus;

/// `z` against the f64 oracle: one f32 step of a value below 3.
const Z_BOUND: f64 = 5e-7;
/// The reduction pass's bound against `reduce` (f32 sums over bands of up to a few thousand pixels, codes of the LogC4 range).
const REDUCE_BOUND: f64 = 2e-5;
/// The composed weight.
const W_BOUND: f64 = 2e-6;
/// `F` where `W >= 1/2` and `W |dF|` everywhere.
const F_BOUND: f64 = 3e-5;

fn union(a: Window, b: Window) -> Window {
    let (x0, y0) = (a.x.min(b.x), a.y.min(b.y));
    let (x1, y1) = (a.x1().max(b.x1()), a.y1().max(b.y1()));
    Window::new(x0, y0, (x1 - x0) as usize, (y1 - y0) as usize)
}

/// A picture whose values are f32 (what the device holds), widened.
fn f32_picture(p: Picture) -> Picture {
    let w = p.window;
    Picture::from_fn(w, |x, y| {
        let v = p.get(x, y).unwrap_or([0.0; 3]);
        [
            f64::from(v[0] as f32),
            f64::from(v[1] as f32),
            f64::from(v[2] as f32),
        ]
    })
}

fn planar(p: &Picture) -> Vec<f32> {
    let n = p.window.len();
    let mut out = vec![0.0f32; 3 * n];
    for (i, v) in p.data().iter().enumerate() {
        for c in 0..3 {
            out[c * n + i] = v[c] as f32;
        }
    }
    out
}

/// A map between render and analysis pixels: `a = s R (r - c) + t`, both with a pixel's centre at its integer coordinates.
struct Affine {
    /// The matrix render to analysis.
    m: [[f64; 2]; 2],
    t: [f64; 2],
    r: f64,
}

impl Affine {
    fn scaled(s: f64, t: [f64; 2]) -> Self {
        Self {
            m: [[s, 0.0], [0.0, s]],
            t,
            r: s,
        }
    }

    fn turned(s: f64, degrees: f64, t: [f64; 2]) -> Self {
        let (sin, cos) = degrees.to_radians().sin_cos();
        Self {
            m: [[s * cos, -s * sin], [s * sin, s * cos]],
            t,
            r: s,
        }
    }
}

impl Geometry for Affine {
    fn to_analysis(&self, x: f64, y: f64) -> (f64, f64) {
        (
            self.m[0][0] * x + self.m[0][1] * y + self.t[0],
            self.m[1][0] * x + self.m[1][1] * y + self.t[1],
        )
    }

    fn to_render(&self, x: f64, y: f64) -> (f64, f64) {
        let det = self.m[0][0] * self.m[1][1] - self.m[0][1] * self.m[1][0];
        let (dx, dy) = (x - self.t[0], y - self.t[1]);
        (
            (self.m[1][1] * dx - self.m[0][1] * dy) / det,
            (-self.m[1][0] * dx + self.m[0][0] * dy) / det,
        )
    }

    fn analysis_per_render(&self) -> f64 {
        self.r
    }
}

/// One cluster to run on both sides.
struct Case {
    /// The render's picture (also the read area).
    render: Picture,
    /// The render pixels to make.
    out: Window,
    /// The analysis window.
    aw: Window,
    pieces: Vec<(PieceAnalysis, f64, u32)>,
    /// Grain was added upstream: the pieces' shares are not applied.
    unbounded_grain: bool,
}

/// `piece` with a quarter of its grain: a share clearly below 1 (`docs/37` section 4.3).
fn bounded(mut piece: PieceAnalysis) -> PieceAnalysis {
    piece.grain_share = 0.25;
    piece
}

impl Case {
    /// The analysis window that holds every piece's read box.
    fn new(render: Picture, out: Window, pieces: Vec<(PieceAnalysis, f64, u32)>) -> Self {
        let aw = pieces
            .iter()
            .map(|p| p.0.read_box())
            .reduce(union)
            .expect("a piece");
        Self {
            render,
            out,
            aw,
            pieces,
            unbounded_grain: false,
        }
    }
}

struct Outcome {
    /// `(f, w)` per out pixel as the reference makes them.
    cpu: Vec<Option<([f64; 3], f64)>>,
    host: HostRun,
    input: Picture,
}

fn run_case(ctx: &GpuContext, case: &Case, geo: &dyn Geometry, weights_only: bool) -> Outcome {
    let input = analysis_picture(case.aw, &case.render, geo);
    let runs: Vec<PieceRun<'_>> = case
        .pieces
        .iter()
        .map(|(p, edge, seed)| PieceRun {
            piece: p,
            edge_px: *edge,
            seed: *seed,
            unbounded_grain: case.unbounded_grain,
        })
        .collect();
    let cpu = render_cluster(&runs, &input, &case.render, geo, case.out);
    let rw = case.render.window;
    let img = GpuImage::upload(
        ctx,
        "removal test input",
        rw.w,
        rw.h,
        3,
        &planar(&case.render),
        Placement::whole(rw.w, rw.h),
    )
    .expect("upload");
    let descs: Vec<PieceDesc<'_>> = case
        .pieces
        .iter()
        .map(|(p, edge, seed)| PieceDesc {
            analysis: p,
            edge_px: *edge,
            seed: *seed,
            unbounded_grain: case.unbounded_grain,
        })
        .collect();
    let gather = gather_plane(case.aw, (rw.x, rw.y), geo);
    let carry = carry_plane(case.out, case.aw, geo);
    let data = ClusterData::new(
        ctx,
        case.aw,
        &descs,
        &gather,
        &carry,
        (case.out.w, case.out.h),
    )
    .expect("cluster data");
    let io = ClusterIo {
        src: Some(&img),
        read: (0, 0, rw.w, rw.h),
        out_origin: ((case.out.x - rw.x) as i32, (case.out.y - rw.y) as i32),
        per_render: geo.analysis_per_render(),
        weights_only,
        reexposure: None,
        contents: &[],
    };
    let host = cluster_host(ctx, &data, &io, None).expect("the cluster runs");
    Outcome { cpu, host, input }
}

/// The worst `|dW|`, `W |dF|` and `|dF|` (where `W >= 1/2`) of a cluster against the reference; `None` pixels must be 0.
fn compare(case: &Case, out: &Outcome, weights_only: bool) -> (f64, f64, f64) {
    let (ow, oh) = (case.out.w, case.out.h);
    let n = ow * oh;
    let (mut dw, mut wdf, mut df) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let w_dev = f64::from(out.host.res[3 * n + i]);
        let f_dev = [
            f64::from(out.host.res[i]),
            f64::from(out.host.res[n + i]),
            f64::from(out.host.res[2 * n + i]),
        ];
        match &out.cpu[i] {
            None => {
                // The reference leaves the pixel to the input: no weight, or a fill that is not finite.
                assert!(
                    w_dev == 0.0 || w_dev < 1e-6,
                    "pixel {i}: W {w_dev} for none"
                );
            }
            Some((f, w)) => {
                dw = dw.max((w_dev - w).abs());
                if weights_only {
                    assert_eq!(f_dev, [0.0; 3], "pixel {i}: F of weights alone");
                    continue;
                }
                for c in 0..3 {
                    let d = (f_dev[c] - f[c]).abs();
                    wdf = wdf.max(w * d);
                    if *w >= 0.5 {
                        df = df.max(d);
                    }
                }
            }
        }
    }
    (dw, wdf, df)
}

fn frame() -> Window {
    Window::new(0, 0, 160, 120)
}

fn scene(window: Window, seed: u32) -> Picture {
    f32_picture(textured_scene(window, [0.35, 0.40, 0.45], 0.012, seed))
}

fn heal(centre: [f64; 2], radius: f64, band: f64, offset: [i16; 2]) -> PieceAnalysis {
    heal_constant_piece(frame(), centre, radius, band, offset, 3.0).expect("a Heal piece")
}

fn fill(centre: [f64; 2], radius: f64, band: f64) -> PieceAnalysis {
    let content = content_ramp(
        Window::new(-40, -40, 240, 200),
        [0.30, 0.38, 0.42],
        [[0.0004, 0.0], [0.0, 0.0003], [0.0002, 0.0002]],
    )
    .expect("a content grid");
    fill_piece(frame(), centre, radius, band, content, 3.0).expect("a Fill piece")
}

/// A piece whose rim samples have no band in places: `excluded` stands for another hole, and the frame cuts a hole at its edge.
/// Its samples without a band take their mismatch from the others along the rim (`docs/37` section 4.2).
fn gaps(mut p: PieceAnalysis, excluded: impl Fn(i64, i64) -> bool) -> PieceAnalysis {
    p = PieceAnalysis::build(p.mask, p.base, frame(), 3.0, &excluded).expect("a piece");
    assert!(
        p.rim.iter().any(|s| s.band.is_empty()),
        "every rim sample has a band: the case tests nothing"
    );
    p
}

fn corner_fill() -> PieceAnalysis {
    gaps(fill([3.0, 3.0], 9.0, 4.0), |_, _| false)
}

fn edge_fill() -> PieceAnalysis {
    gaps(fill([2.0, 60.0], 11.0, 4.0), |_, _| false)
}

fn neighbour_heal() -> PieceAnalysis {
    gaps(ramp_heal([70.0, 55.0], 10.0, 4.0), |x, _| x > 76)
}

/// A Fill whose content is off by `codes` everywhere and by twice that much right of x = 88: the common offset is past the cap
/// (three stops are 0.19 codes) and the far side is an outlier about it (`docs/37` section 4.2).
fn lifted_fill(codes: f64, centre: [f64; 2], radius: f64) -> PieceAnalysis {
    let content = content_from_fn(Window::new(-40, -40, 240, 200), |x, y| {
        let lift = if x > 88.0 { 2.0 * codes } else { codes };
        [
            0.30 + 0.0004 * x - lift,
            0.38 + 0.0003 * y - lift,
            0.42 - lift,
        ]
    })
    .expect("a content grid");
    fill_piece(frame(), centre, radius, 5.0, content, 3.0).expect("a Fill piece")
}

/// No sample has a band: no correction at all.
fn walled_fill() -> PieceAnalysis {
    gaps(fill([70.0, 55.0], 9.0, 4.0), |_, _| true)
}

fn ramp_heal(centre: [f64; 2], radius: f64, band: f64) -> PieceAnalysis {
    let mut p = heal(centre, radius, band, [30, -5]);
    let win = p.mask.window;
    p.base = Base::Heal {
        offsets: offset_ramp(win, [30, -5], [0.12, -0.08]),
    };
    p
}

fn sample(dev: &common::TestGpu, f: impl FnOnce(&GpuContext) -> String + Send + 'static) -> String {
    dev.gpu
        .run(JobSpec::new(Priority::Viewport), move |ctx, _| Ok(f(ctx)))
        .expect("GPU run")
}

#[test]
fn the_grain_is_the_integer_hash_bit_for_bit() {
    for dev in gpus() {
        let report = sample(dev, |ctx| {
            let mut worst = 0.0f64;
            for seed in [0u32, 1, 0xdead_beef, 0x7fff_ffff, 0xffff_ffff] {
                let (x0, y0, w, h) = (-37, -11, 53, 47);
                let got = noise_host(ctx, seed, x0, y0, w, h).expect("noise");
                for gy in 0..h {
                    for gx in 0..w {
                        for c in 0..3usize {
                            let (x, y) = (x0 + gx as i32, y0 + gy as i32);
                            let s = grain::uniform_sum(seed, x as u32, y as u32, c as u32);
                            let [s_dev, z_dev] = got[(gy * w + gx) * 3 + c];
                            assert_eq!(
                                s_dev.to_bits(),
                                (s as f32).to_bits(),
                                "S at ({x}, {y}) {c}"
                            );
                            let z_expr = (s as f32 + 2.0 - 131_072.0) / 65_536.0 * 1.732_050_8_f32;
                            assert_eq!(z_dev.to_bits(), z_expr.to_bits(), "z at ({x}, {y}) {c}");
                            let z64 = grain::unit_noise(seed, i64::from(x), i64::from(y), c);
                            worst = worst.max((f64::from(z_dev) - z64).abs());
                        }
                    }
                }
            }
            format!("{worst:e}")
        });
        let worst: f64 = report.parse().expect("a number");
        eprintln!(
            "{:?} grain: S bit-identical, z bit-identical to the f32 expression, z within {worst:.2e} of the f64 oracle (bound {Z_BOUND:.0e})",
            dev.mode
        );
        assert!(worst < Z_BOUND, "{worst}");
    }
}

#[test]
fn the_analysis_picture_at_scale_one_is_the_input_bit_for_bit() {
    for dev in gpus() {
        let ok = dev.gpu.run(JobSpec::new(Priority::Viewport), |ctx, _| {
            let case = Case::new(
                scene(frame(), 7),
                Window::new(40, 30, 60, 50),
                vec![(heal([70.0, 55.0], 9.0, 4.0, [30, -5]), 3.0, 11)],
            );
            let out = run_case(ctx, &case, &Unit, false);
            let aw = case.aw;
            let plane = aw.len();
            for (i, (x, y)) in (aw.y..aw.y1())
                .flat_map(|y| (aw.x..aw.x1()).map(move |x| (x, y)))
                .enumerate()
            {
                let v = case.render.at_clamped(x, y);
                #[allow(clippy::needless_range_loop)] // c indexes the plane and the sample
                for c in 0..3 {
                    assert_eq!(
                        out.host.pic[c * plane + i].to_bits(),
                        (v[c] as f32).to_bits(),
                        "I at ({x}, {y}) channel {c}"
                    );
                }
            }
            Ok(true)
        });
        assert!(ok.expect("GPU run"));
        eprintln!("{:?} gather: exact at scale 1", dev.mode);
    }
}

/// The pieces of the reduction cases, with what each tests.
fn reduction_pieces() -> Vec<(&'static str, PieceAnalysis)> {
    vec![
        (
            "heal, constant offset",
            heal([70.0, 55.0], 9.0, 4.0, [30, -5]),
        ),
        ("heal, offset ramp", ramp_heal([60.0, 50.0], 12.0, 5.0)),
        ("heal, tiny", heal([40.0, 40.0], 1.5, 2.0, [20, 10])),
        (
            "heal at the frame's edge",
            heal([4.0, 5.0], 7.0, 4.0, [30, 20]),
        ),
        (
            "heal at the far corner",
            heal([157.0, 117.0], 8.0, 4.0, [-40, -30]),
        ),
        (
            "heal, large (several partial sums)",
            ramp_heal([80.0, 60.0], 36.0, 12.0),
        ),
        ("fill", fill([80.0, 60.0], 14.0, 5.0)),
        ("fill, large", fill([80.0, 60.0], 30.0, 6.0)),
        (
            "fill, grain bounded",
            bounded(fill([80.0, 60.0], 14.0, 5.0)),
        ),
        (
            "fill, grain bounded, grain upstream",
            bounded(fill([80.0, 60.0], 14.0, 5.0)),
        ),
        ("fill in the corner (samples without a band)", corner_fill()),
        ("fill across the edge (samples without a band)", edge_fill()),
        (
            "heal next to another hole (samples without a band)",
            neighbour_heal(),
        ),
        ("fill with no band at all", walled_fill()),
        (
            "fill 3 stops too dark",
            lifted_fill(0.1944, [84.0, 60.0], 14.0),
        ),
        (
            "fill 3 stops too light",
            lifted_fill(-0.1944, [84.0, 60.0], 14.0),
        ),
        (
            "fill 3 stops too dark, across the edge",
            gaps(lifted_fill(0.1944, [2.0, 60.0], 11.0), |_, _| false),
        ),
    ]
}

#[test]
fn the_reduction_pass_matches_the_reference() {
    for dev in gpus() {
        let lines = dev
            .gpu
            .run(JobSpec::new(Priority::Viewport), |ctx, _| {
                let mut lines = Vec::new();
                for (name, piece) in reduction_pieces() {
                    let mut case = Case::new(scene(frame(), 3), piece.mask.window, vec![(piece.clone(), 3.0, 5)]);
                    case.unbounded_grain = name.ends_with("grain upstream");
                    let out = run_case(ctx, &case, &Unit, false);
                    let ctxr = Render {
                        v: &out.input,
                        texture: None,
                        key: None,
                        edge_px: 3.0,
                        seed: 5,
                        unbounded_grain: case.unbounded_grain,
                    };
                    let red = reduce(&piece, &ctxr);
                    let dev_piece = &out.host.pieces[0];
                    let (mut d_delta, mut d_grid, mut d_grain) = (0.0f64, 0.0f64, 0.0f64);
                    assert_eq!(dev_piece.delta_k.len(), red.delta_k.len(), "{name}");
                    for (a, b) in dev_piece.delta_k.iter().zip(&red.delta_k) {
                        for c in 0..3 {
                            d_delta = d_delta.max((f64::from(a[c]) - b[c]).abs());
                        }
                    }
                    for (a, b) in dev_piece.grid.iter().zip(&red.grid) {
                        for c in 0..3 {
                            d_grid = d_grid.max((f64::from(a[c]) - b[c]).abs());
                        }
                    }
                    for (a, b) in dev_piece.grain.iter().zip(&red.grain) {
                        for c in 0..3 {
                            d_grain = d_grain.max((f64::from(a[c]) - b[c]).abs());
                        }
                    }
                    let scale = red.sigma().iter().copied().fold(0.0f64, f64::max);
                    lines.push(format!(
                        "{name}: delta_k {d_delta:.2e}, membrane {d_grid:.2e}, grain {d_grain:.2e} (grain sd up to {scale:.2e}, {} rim samples)",
                        red.delta_k.len()
                    ));
                    for (what, d) in [("delta_k", d_delta), ("membrane", d_grid), ("grain", d_grain)] {
                        assert!(d < REDUCE_BOUND, "{name}: {what} {d}");
                    }
                }
                Ok(lines.join("\n"))
            })
            .expect("GPU run");
        eprintln!(
            "{:?} reduction pass against `reduce` (bound {REDUCE_BOUND:.0e}):\n{lines}",
            dev.mode
        );
    }
}

fn cases() -> Vec<(&'static str, Case)> {
    let render = scene(frame(), 21);
    vec![
        (
            "heal",
            Case::new(
                render.clone(),
                Window::new(50, 38, 40, 36),
                vec![(heal([70.0, 55.0], 9.0, 4.0, [30, -5]), 4.0, 11)],
            ),
        ),
        (
            "heal, hard edge",
            Case::new(
                render.clone(),
                Window::new(50, 38, 40, 36),
                vec![(heal([70.0, 55.0], 9.0, 4.0, [30, -5]), 0.0, 11)],
            ),
        ),
        (
            "heal, ramp of offsets",
            Case::new(
                render.clone(),
                Window::new(40, 30, 50, 45),
                vec![(ramp_heal([62.0, 52.0], 12.0, 5.0), 3.0, 4)],
            ),
        ),
        (
            "fill",
            Case::new(
                render.clone(),
                Window::new(60, 40, 50, 45),
                vec![(fill([80.0, 60.0], 14.0, 5.0), 3.5, 9)],
            ),
        ),
        (
            "two overlapping pieces, heal over fill",
            Case::new(
                render.clone(),
                Window::new(56, 40, 60, 46),
                vec![
                    (heal([90.0, 62.0], 10.0, 4.0, [-30, 8]), 3.0, 2),
                    (fill([76.0, 58.0], 12.0, 5.0), 4.0, 3),
                ],
            ),
        ),
        (
            "heal at the frame's edge",
            Case::new(
                render.clone(),
                Window::new(0, 0, 24, 24),
                vec![(heal([4.0, 5.0], 7.0, 4.0, [30, 20]), 3.0, 8)],
            ),
        ),
        (
            "fill in the corner",
            Case::new(
                render.clone(),
                Window::new(0, 0, 24, 24),
                vec![(corner_fill(), 3.0, 8)],
            ),
        ),
        (
            "fill across the edge",
            Case::new(
                render.clone(),
                Window::new(0, 40, 24, 40),
                vec![(edge_fill(), 3.0, 8)],
            ),
        ),
        (
            "heal next to another hole",
            Case::new(
                render.clone(),
                Window::new(50, 38, 40, 36),
                vec![(neighbour_heal(), 3.0, 8)],
            ),
        ),
        (
            "heal at the far corner",
            Case::new(
                render,
                Window::new(136, 96, 24, 24),
                vec![(heal([157.0, 117.0], 8.0, 4.0, [-40, -30]), 3.0, 8)],
            ),
        ),
    ]
}

#[test]
fn a_cluster_at_scale_one_matches_the_reference() {
    for dev in gpus() {
        let lines = dev
            .gpu
            .run(JobSpec::new(Priority::Viewport), |ctx, _| {
                let mut lines = Vec::new();
                for (name, case) in cases() {
                    let out = run_case(ctx, &case, &Unit, false);
                    let (dw, wdf, df) = compare(&case, &out, false);
                    lines.push(format!(
                        "{name}: W {dw:.2e}, W dF {wdf:.2e}, F (W >= 1/2) {df:.2e}"
                    ));
                    assert!(dw < W_BOUND, "{name}: W {dw}");
                    assert!(wdf < F_BOUND, "{name}: W dF {wdf}");
                    assert!(df < F_BOUND, "{name}: F {df}");
                }
                Ok(lines.join("\n"))
            })
            .expect("GPU run");
        eprintln!(
            "{:?} clusters at scale 1 against `render_cluster` (W {W_BOUND:.0e}, F {F_BOUND:.0e}):\n{lines}",
            dev.mode
        );
    }
}

#[test]
fn a_cluster_through_a_geometry_matches_the_reference() {
    for dev in gpus() {
        let lines = dev
            .gpu
            .run(JobSpec::new(Priority::Viewport), |ctx, _| {
                let mut lines = Vec::new();
                // Each geometry has its own render: the render's pixels are the photo's at that scale.
                let geos: Vec<(&str, Affine, Window)> = vec![
                    (
                        "a quarter-size view",
                        Affine::scaled(4.0, [1.5, 1.5]),
                        Window::new(0, 0, 40, 30),
                    ),
                    (
                        "a step of 2.5",
                        Affine::scaled(2.5, [0.75, 0.75]),
                        Window::new(0, 0, 64, 48),
                    ),
                    (
                        "a step of 2",
                        Affine::scaled(2.0, [0.5, 0.5]),
                        Window::new(0, 0, 80, 60),
                    ),
                    (
                        "a turn by 7 degrees at scale 1",
                        Affine::turned(1.0, 7.0, [5.0, -9.0]),
                        Window::new(0, 0, 150, 120),
                    ),
                    (
                        "a magnification of 0.8",
                        Affine::scaled(0.8, [0.1, 0.2]),
                        Window::new(0, 0, 200, 150),
                    ),
                ];
                for (name, geo, rw) in geos {
                    let render = scene(rw, 33);
                    let pieces = vec![
                        (heal([70.0, 55.0], 9.0, 4.0, [30, -5]), 4.0, 11),
                        (fill([85.0, 62.0], 10.0, 4.0), 3.0, 12),
                    ];
                    let aw = pieces
                        .iter()
                        .map(|p| p.0.read_box())
                        .reduce(union)
                        .expect("pieces");
                    // The render pixels the analysis box covers, as the render's pass would make them.
                    let out = ym_color::removal::geo::render_bounds(aw, &geo);
                    let out = Window::new(
                        out.x.max(rw.x),
                        out.y.max(rw.y),
                        (out.x1().min(rw.x1()) - out.x.max(rw.x)).max(1) as usize,
                        (out.y1().min(rw.y1()) - out.y.max(rw.y)).max(1) as usize,
                    );
                    let case = Case {
                        render,
                        out,
                        aw,
                        pieces,
                        unbounded_grain: false,
                    };
                    let res = run_case(ctx, &case, &geo, false);
                    let (dw, wdf, df) = compare(&case, &res, false);
                    lines.push(format!(
                        "{name}: W {dw:.2e}, W dF {wdf:.2e}, F (W >= 1/2) {df:.2e}"
                    ));
                    assert!(dw < W_BOUND, "{name}: W {dw}");
                    assert!(wdf < F_BOUND, "{name}: W dF {wdf}");
                    assert!(df < F_BOUND, "{name}: F {df}");
                }
                Ok(lines.join("\n"))
            })
            .expect("GPU run");
        eprintln!("{:?} clusters through a geometry:\n{lines}", dev.mode);
    }
}

#[test]
fn a_cluster_that_makes_weights_alone_has_no_fill() {
    for dev in gpus() {
        dev.gpu
            .run(JobSpec::new(Priority::Viewport), |ctx, _| {
                let (name, case) = cases().remove(4);
                let out = run_case(ctx, &case, &Unit, true);
                let (dw, _, _) = compare(&case, &out, true);
                assert!(dw < W_BOUND, "{name}: W {dw}");
                Ok(())
            })
            .expect("GPU run");
    }
}

#[test]
fn a_diffusion_path_takes_its_content_from_the_caller() {
    for dev in gpus() {
        let line = dev
            .gpu
            .run(JobSpec::new(Priority::Viewport), |ctx, _| {
                // The reference's thin piece: a Heal's piece whose base is `Diffuse` and which, once its content is made, is a Fill of it.
                let mut diffuse = heal([70.0, 55.0], 3.0, 3.0, [18, 6]);
                let offsets = diffuse.offsets().cloned().expect("offsets");
                diffuse.base = Base::Diffuse { offsets };
                let cw = diffuse_window(&diffuse);
                // The content: the input's own pixels with a tilt on H_d, the shape of what the diffusion makes.
                let render = scene(frame(), 5);
                let content_of = |pic: &Picture| -> Vec<f32> {
                    let mut data = Vec::with_capacity(cw.len() * 3);
                    for y in cw.y..cw.y1() {
                        for x in cw.x..cw.x1() {
                            let v = pic.at_clamped(x, y);
                            let tilt = if diffuse.mask.in_filled(x, y) {
                                0.01
                            } else {
                                0.0
                            };
                            data.extend([v[0] as f32 + tilt, v[1] as f32 + tilt, v[2] as f32]);
                        }
                    }
                    data
                };
                let case = Case::new(
                    render.clone(),
                    Window::new(55, 40, 30, 30),
                    vec![(diffuse.clone(), 2.0, 17)],
                );
                let input = analysis_picture(case.aw, &render, &Unit);
                let data = content_of(&input);
                let content = ContentGrid::new(
                    [cw.x as f64 - 0.5, cw.y as f64 - 0.5],
                    [cw.w as f64, cw.h as f64],
                    cw.w,
                    cw.h,
                    data,
                )
                .expect("a content grid");
                let mut own = diffuse.clone();
                own.base = Base::Fill {
                    content,
                    offsets: None::<OffsetField>,
                };
                let cpu_case = Case {
                    render: render.clone(),
                    out: case.out,
                    aw: case.aw,
                    pieces: vec![(own, 2.0, 17)],
                    unbounded_grain: false,
                };
                let cpu = run_case(ctx, &cpu_case, &Unit, false);

                // The device, with the diffusion made by a closure on the picture it read back.
                let rw = render.window;
                let img = GpuImage::upload(
                    ctx,
                    "diffuse input",
                    rw.w,
                    rw.h,
                    3,
                    &planar(&render),
                    Placement::whole(rw.w, rw.h),
                )
                .expect("upload");
                let descs = [PieceDesc {
                    analysis: &diffuse,
                    edge_px: 2.0,
                    seed: 17,
                    unbounded_grain: false,
                }];
                let gather = gather_plane(case.aw, (rw.x, rw.y), &Unit);
                let carry = carry_plane(case.out, case.aw, &Unit);
                let data = ClusterData::new(
                    ctx,
                    case.aw,
                    &descs,
                    &gather,
                    &carry,
                    (case.out.w, case.out.h),
                )
                .expect("data");
                let io = ClusterIo {
                    src: Some(&img),
                    read: (0, 0, rw.w, rw.h),
                    out_origin: (case.out.x as i32, case.out.y as i32),
                    per_render: 1.0,
                    weights_only: false,
                    reexposure: None,
                    contents: &[],
                };
                let maker = |index: usize, pic: &Picture| -> Option<Vec<f32>> {
                    assert_eq!(index, 0);
                    Some(content_of(pic))
                };
                let host = cluster_host(ctx, &data, &io, Some(&maker)).expect("runs");
                let out = Outcome {
                    cpu: cpu.cpu,
                    host,
                    input,
                };
                let (dw, wdf, df) = compare(&case, &out, false);
                assert!(
                    dw < W_BOUND && wdf < F_BOUND && df < F_BOUND,
                    "{dw} {wdf} {df}"
                );
                Ok(format!("W {dw:.2e}, W dF {wdf:.2e}, F {df:.2e}"))
            })
            .expect("GPU run");
        eprintln!(
            "{:?} diffusion content from the caller, against the same piece as a Fill: {line}",
            dev.mode
        );
    }
}

/// The pictures that try the noise measure: the noise 3 stops stronger and weaker, a flat picture, and clipped areas beside
/// noise (nothing to measure there).
fn noise_pictures() -> Vec<(&'static str, Picture)> {
    let of = |amplitude: f64, base: [f64; 3]| textured_scene(frame(), base, amplitude, 3);
    let clipped = |part: fn(i64, i64) -> bool| {
        let noisy = of(0.012, [0.35, 0.40, 0.45]);
        Picture::from_fn(frame(), |x, y| {
            if part(x, y) {
                [0.9; 3]
            } else {
                noisy.at_clamped(x, y)
            }
        })
    };
    // Neighbours about one 16-bit code apart, where the flat test decides.
    let clean = |codes: f64, slope: f64| {
        let code = 1.0 / 65_536.0;
        let noisy = of(codes * code, [0.35, 0.40, 0.45]);
        Picture::from_fn(frame(), |x, y| {
            noisy
                .at_clamped(x, y)
                .map(|e| e + slope * code * (x + y) as f64)
        })
    };
    [
        ("one code of noise", clean(1.0, 0.0)),
        ("half a code of noise on a ramp", clean(0.5, 1.0)),
        ("a ramp of two codes", clean(0.0, 2.0)),
        ("noise 3 stops stronger", of(0.096, [0.35, 0.40, 0.45])),
        ("noise 3 stops weaker", of(0.0015, [0.20, 0.25, 0.30])),
        ("flat", of(0.0, [0.35, 0.40, 0.45])),
        ("flat black", of(0.0, [0.0; 3])),
        ("clipped above the mark", clipped(|_, y| y < 55)),
        ("clipped but for a strip", clipped(|_, y| y < 68)),
        ("clipped everywhere", clipped(|_, _| true)),
    ]
    .into_iter()
    .map(|(name, p)| (name, f32_picture(p)))
    .collect()
}

/// The pieces of the odd pictures: the three bases, small and large.
fn view_pieces() -> Vec<(&'static str, PieceAnalysis)> {
    let diffuse = |centre, radius, band| {
        let mut piece = heal(centre, radius, band, [30, -5]);
        let Base::Heal { offsets } = piece.base else {
            panic!("a Heal piece")
        };
        piece.base = Base::Diffuse { offsets };
        piece
    };
    vec![
        ("heal", heal([70.0, 55.0], 9.0, 4.0, [30, -5])),
        ("heal, tiny", heal([40.0, 60.0], 1.5, 3.0, [20, 10])),
        ("heal, large", ramp_heal([80.0, 60.0], 36.0, 12.0)),
        (
            "heal at the frame's edge",
            heal([4.0, 60.0], 7.0, 4.0, [30, 20]),
        ),
        ("diffuse", diffuse([70.0, 55.0], 9.0, 4.0)),
        ("fill", fill([80.0, 60.0], 14.0, 5.0)),
        ("fill, large", fill([80.0, 60.0], 30.0, 6.0)),
        (
            "fill, grain bounded",
            bounded(fill([80.0, 60.0], 14.0, 5.0)),
        ),
        (
            "fill, grain bounded, grain upstream",
            bounded(fill([80.0, 60.0], 14.0, 5.0)),
        ),
        ("fill with no band at all", walled_fill()),
    ]
}

#[test]
fn the_grain_matches_the_reference_on_odd_pictures_and_any_view() {
    for dev in gpus() {
        let lines = dev
            .gpu
            .run(JobSpec::new(Priority::Viewport), |ctx, _| {
                let mut lines = Vec::new();
                let pieces = view_pieces();
                for (picture, render) in noise_pictures() {
                    let (mut worst, mut largest) = (0.0f64, 0.0f64);
                    for (name, piece) in &pieces {
                        let whole = piece.mask.window;
                        let case = Case::new(render.clone(), whole, vec![(piece.clone(), 3.0, 5)]);
                        let out = run_case(ctx, &case, &Unit, false);
                        let ctxr = Render {
                            v: &out.input,
                            texture: None,
                            key: None,
                            edge_px: 3.0,
                            seed: 5,
                            unbounded_grain: false,
                        };
                        let red = reduce(piece, &ctxr);
                        let grain = out.host.pieces[0].grain;
                        for (a, b) in grain.iter().zip(&red.grain) {
                            for c in 0..3 {
                                assert!(a[c].is_finite(), "{picture}, {name}: {grain:?}");
                                worst = worst.max((f64::from(a[c]) - b[c]).abs());
                            }
                        }
                        largest = red.sigma().iter().copied().fold(largest, f64::max);
                        if picture.starts_with("flat") || picture == "clipped everywhere" {
                            // `rounding` only: the Fill's content is not flat, so its base holds what the rim lacks.
                            assert!(red.sigma().iter().all(|s| *s < 1e-9), "{picture}, {name}");
                        }
                        // The same piece made for a part of the pixels: the same grain and the same bits where they overlap.
                        let part = Window::new(whole.x + 3, whole.y + 2, whole.w / 2, whole.h / 2);
                        let tile = Case::new(render.clone(), part, vec![(piece.clone(), 3.0, 5)]);
                        let t = run_case(ctx, &tile, &Unit, false);
                        assert_eq!(
                            t.host.pieces[0].grain.map(|r| r.map(f32::to_bits)),
                            grain.map(|r| r.map(f32::to_bits)),
                            "{picture}, {name}: the grain depends on the view"
                        );
                        let (n, m) = (whole.len(), part.len());
                        for (i, (x, y)) in (part.y..part.y1())
                            .flat_map(|y| (part.x..part.x1()).map(move |x| (x, y)))
                            .enumerate()
                        {
                            let j = (y - whole.y) as usize * whole.w + (x - whole.x) as usize;
                            for c in 0..4 {
                                assert_eq!(
                                    t.host.res[c * m + i].to_bits(),
                                    out.host.res[c * n + j].to_bits(),
                                    "{picture}, {name}: tile at ({x}, {y})"
                                );
                            }
                        }
                        let (_, wdf, df) = compare(&case, &out, false);
                        assert!(
                            wdf < F_BOUND && df < F_BOUND,
                            "{picture}, {name}: {wdf} {df}"
                        );
                    }
                    assert!(worst < REDUCE_BOUND, "{picture}: grain {worst}");
                    lines.push(format!(
                        "{picture}: grain {worst:.2e} (sd up to {largest:.2e})"
                    ));
                }
                Ok(lines.join("\n"))
            })
            .expect("GPU run");
        eprintln!("{:?} grain on odd pictures:\n{lines}", dev.mode);
    }
}
