//! The synthetic DNG files of the golden set `dng-layout` (`docs/38-dng-input.md` sections 30 and 33, tasks DN-09
//! and DN-13a): one file per route and per layout, written with `ym_raw::testgen::DngBuilder` from one smooth
//! scene. No scene sidecar and no Python are needed: the bytes depend on nothing but this file, the builder and
//! (for the own export) the DNG writer, so a golden hash that moves means the pipeline moved.
//!
//! What the files cover:
//!
//! | file | route | layout |
//! |---|---|---|
//! | `xtrans`, `cygm` (DN-09) | matrix | X-Trans 6 by 6, four-colour 2 by 2 |
//! | `bayer-sony` | Sony (a Sony model, no maker note) | Bayer |
//! | `bayer-matrix` | matrix (another maker) | Bayer |
//! | `own-export` | our own export re-opened (the real writer's bytes) | LinearRaw, 3 planes |
//! | `quad` (two entries) | matrix | Quad Bayer, binned (the default) and at full resolution (`--cfa-full`) |
//! | `mono` | matrix | monochrome |
//! | `linear3` | matrix | LinearRaw, 3 planes |
//! | `stagger-2`, `stagger-4`, `stagger-7` | matrix | `CFALayout` 2 (shifted columns), 4 (shifted rows), 7 (both) |
//! | `opcodes` | matrix | Bayer with opcodes in lists 1, 2 and 3 |

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use ym_export::dng::{BaselineExposure, DngProfile};
use ym_export::{
    ColorSpace, DngInputs, ExportFormat, ExportHooks, ExportRequest, ImageRef, Metadata,
    PixelEncoding, Size, encode_to_vec,
};
use ym_raw::testgen::dng::{AreaSpec, DngColour, Opcode};
use ym_raw::testgen::{DngBuilder, DngCfa};

/// One file of the set.
pub struct Layout {
    /// The file stem; the entry id's last part is this, or this with a suffix when two entries share the file.
    pub name: &'static str,
    /// The bytes of the file.
    pub build: fn() -> Vec<u8>,
}

/// The files: X-Trans and a four-colour 2 by 2 mosaic (CYGM) from DN-09, then one per route and layout (DN-13a).
/// Quad Bayer at full resolution needs `--cfa-full`: the manifest's second entry for `quad` passes it (`args`).
pub const LAYOUTS: [Layout; 12] = [
    Layout {
        name: "xtrans",
        build: || cfa_builder(DngCfa::xtrans()).build(),
    },
    Layout {
        name: "cygm",
        build: || cfa_builder(DngCfa::cygm()).build(),
    },
    Layout {
        name: "bayer-sony",
        build: || cfa_builder(DngCfa::bayer("RGGB")).sony("ILCE-7RM4").build(),
    },
    Layout {
        name: "bayer-matrix",
        build: || cfa_builder(DngCfa::bayer("RGGB")).build(),
    },
    Layout {
        name: "own-export",
        build: own_export,
    },
    Layout {
        name: "quad",
        build: || cfa_builder(DngCfa::quad_bayer()).build(),
    },
    Layout {
        name: "mono",
        build: mono,
    },
    Layout {
        name: "linear3",
        build: linear3,
    },
    Layout {
        name: "stagger-2",
        build: || staggered(2, [1.0, 2.0]),
    },
    Layout {
        name: "stagger-4",
        build: || staggered(4, [2.0, 1.0]),
    },
    Layout {
        name: "stagger-7",
        build: || staggered(7, [1.0, 1.0]),
    },
    Layout {
        name: "opcodes",
        build: opcodes,
    },
];

/// The width of every file, a multiple of the repeats (6 and 4).
pub const WIDTH: u32 = 192;
/// The height of every file.
pub const HEIGHT: u32 = 144;
const BLACK: f64 = 512.0;
const WHITE: f64 = 60_000.0;

/// The file name of `layout`.
#[must_use]
pub fn file_name(layout: &Layout) -> String {
    format!("{}__synthetic-scene.dng", layout.name)
}

/// A smooth colour scene: a gradient, soft colour patches and a sharp-edged bright disc, in `0..1`.
fn scene(x: f64, y: f64) -> [f64; 3] {
    let (u, v) = (x / f64::from(WIDTH), y / f64::from(HEIGHT));
    let base = 0.08 + 0.55 * u * u;
    let mut c = [base * (1.0 + 0.4 * v), base, base * (1.4 - v)];
    for (cx, cy, rgb) in [
        (0.25, 0.3, [0.5, 0.1, 0.1]),
        (0.7, 0.35, [0.1, 0.45, 0.15]),
        (0.45, 0.75, [0.1, 0.15, 0.5]),
    ] {
        let d = ((u - cx).powi(2) + ((v - cy) * 0.75).powi(2)).sqrt();
        let w = (-(d / 0.12).powi(2)).exp();
        for k in 0..3 {
            c[k] += w * rgb[k];
        }
    }
    let disc = ((u - 0.8).powi(2) + ((v - 0.75) * 0.75).powi(2)).sqrt();
    if disc < 0.09 {
        c = [0.7, 0.68, 0.6];
    }
    c.map(|v| v.clamp(0.0, 1.0))
}

/// What a plane of colour code `code` (the CFAPlaneColor codes: 0 red, 1 green, 2 blue, 3 cyan, 4 magenta,
/// 5 yellow, 6 white) records of `rgb`.
fn record(code: u8, rgb: [f64; 3]) -> f64 {
    let [r, g, b] = rgb;
    match code {
        0 => r,
        1 => g,
        2 => b,
        3 => 0.5 * (g + b),
        4 => 0.5 * (r + b),
        5 => 0.5 * (r + g),
        _ => (r + g + b) / 3.0,
    }
}

/// The file's colour description: `ColorMatrix1` for D65 that is exactly what [`record`] does to linear Rec. 709
/// (so the picture's colours are the scene's), and the neutral that the planes (their colour codes) read for white.
fn colour(plane_colors: &[u8]) -> DngColour {
    const RGB_FROM_XYZ: [[f64; 3]; 3] = [
        [3.240_454_2, -1.537_138_5, -0.498_531_4],
        [-0.969_266_0, 1.876_010_8, 0.041_556_0],
        [0.055_643_4, -0.204_025_9, 1.057_225_2],
    ];
    let mut matrix = Vec::new();
    let mut neutral = Vec::new();
    for &code in plane_colors {
        // The plane's response to R, G and B, then to XYZ through the Rec. 709 inverse.
        let mix: [f64; 3] = std::array::from_fn(|c| {
            let mut unit = [0.0; 3];
            unit[c] = 1.0;
            record(code, unit)
        });
        #[allow(clippy::needless_range_loop)]
        for col in 0..3 {
            matrix.push((0..3).map(|k| mix[k] * RGB_FROM_XYZ[k][col]).sum());
        }
        neutral.push(mix.iter().sum());
    }
    DngColour {
        color_matrix: [Some(matrix), None],
        illuminant: [Some(21), None],
        as_shot_neutral: Some(neutral),
        ..DngColour::default()
    }
}

/// The builder of a mosaic file of `cfa`: the scene sampled at each photosite, black 512, white 60000.
fn cfa_builder(cfa: DngCfa) -> DngBuilder {
    let mut samples = Vec::with_capacity((WIDTH * HEIGHT) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let code = cfa.plane_colors[usize::from(cfa.plane_at(x, y))];
            // The scene is sampled at the photosite's centre; a deterministic dither of one level keeps
            // the quantisation from being the same in every cell.
            let v = record(code, scene(f64::from(x) + 0.5, f64::from(y) + 0.5));
            let dither = f64::from((x * 7 + y * 13) % 5) - 2.0;
            samples.push((BLACK + v * (WHITE - BLACK) + dither).round());
        }
    }
    let colour = colour(&cfa.plane_colors);
    DngBuilder::cfa(WIDTH, HEIGHT, cfa)
        .colour(Some(colour))
        .black_level([1, 1], vec![BLACK])
        .white_level(vec![WHITE])
        .samples(samples)
}

/// The bytes of the file of `layout`.
#[must_use]
pub fn build(layout: &Layout) -> Vec<u8> {
    (layout.build)()
}

/// A Bayer mosaic with `CFALayout` `code` and the `DefaultScale` that layout usually has (the shifted axis has
/// half the pitch of the other, `docs/38` section 31).
fn staggered(code: u8, scale: [f64; 2]) -> Vec<u8> {
    let mut b = cfa_builder(DngCfa::bayer("RGGB").with_layout(code));
    b.default_scale = Some(scale);
    b.build()
}

/// A Bayer mosaic with opcodes in all three lists: a per-column offset before linearisation, a gain map and a
/// radial vignette fix on the mosaic, and, after the demosaic, a scale per row, a radial fix and a warp with a
/// lateral chromatic aberration (so that the correction of the colour planes runs).
fn opcodes() -> Vec<u8> {
    let whole = AreaSpec::whole(WIDTH, HEIGHT, 1);
    let k = |a: f64| [a, 0.02, 0.004, 0.0, 0.0, 0.0];
    cfa_builder(DngCfa::bayer("RGGB"))
        .opcodes(
            1,
            vec![Opcode::DeltaPerColumn {
                area: whole,
                deltas: (0..WIDTH).map(|i| 0.001 * ((i % 4) as f32 - 1.5)).collect(),
            }],
        )
        .opcodes(
            2,
            vec![
                Opcode::GainMap {
                    area: whole,
                    points: [3, 4],
                    spacing: [0.5, 1.0 / 3.0],
                    origin: [0.0, 0.0],
                    map_planes: 1,
                    gains: (0..12).map(|i| 0.9 + 0.02 * (i % 7) as f32).collect(),
                },
                Opcode::FixVignetteRadial {
                    k: [0.2, -0.05, 0.02, 0.0, 0.0],
                    center: [0.5, 0.5],
                },
            ],
        )
        .opcodes(
            3,
            vec![
                Opcode::ScalePerRow {
                    area: AreaSpec::whole(WIDTH, HEIGHT, 3),
                    scales: (0..HEIGHT).map(|i| 0.98 + 0.004 * (i % 6) as f32).collect(),
                },
                Opcode::FixVignetteRadial {
                    k: [0.05, 0.0, 0.0, 0.0, 0.0],
                    center: [0.5, 0.5],
                },
                Opcode::WarpRectilinear {
                    planes: vec![k(1.0006), k(1.0), k(0.9994)],
                    center: [0.5, 0.5],
                },
            ],
        )
        .build()
}

/// A monochrome sensor: one grey plane (`BlackIsZero`), the scene's luminance.
fn mono() -> Vec<u8> {
    let mut samples = Vec::with_capacity((WIDTH * HEIGHT) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let v = record(6, scene(f64::from(x) + 0.5, f64::from(y) + 0.5));
            let dither = f64::from((x * 7 + y * 13) % 5) - 2.0;
            samples.push((BLACK + v * (WHITE - BLACK) + dither).round());
        }
    }
    DngBuilder::gray(WIDTH, HEIGHT)
        .black_level([1, 1], vec![BLACK])
        .white_level(vec![WHITE])
        .samples(samples)
        .build()
}

/// A LinearRaw file of three planes (a camera that demosaiced in hardware, or a converter's output): the scene's
/// red, green and blue, chunky, with the colour description of the mosaic files.
fn linear3() -> Vec<u8> {
    let mut samples = Vec::with_capacity((WIDTH * HEIGHT * 3) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let rgb = scene(f64::from(x) + 0.5, f64::from(y) + 0.5);
            for (c, v) in rgb.iter().enumerate() {
                let dither = f64::from((x * 7 + y * 13 + c as u32) % 5) - 2.0;
                samples.push((BLACK + v * (WHITE - BLACK) + dither).round());
            }
        }
    }
    DngBuilder::linear(WIDTH, HEIGHT, 3)
        .colour(Some(colour(&[0, 1, 2])))
        .black_level([1, 1], vec![BLACK; 3])
        .white_level(vec![WHITE])
        .samples(samples)
        .build()
}

/// Our own export, as the real writer makes it (`ym_export`, the identity profile): the scene as scene-linear AWG4
/// pixels, LinearRaw of three planes, `UniqueCameraModel` "Yellowmoon AWG4". Re-opened it takes the matrix route
/// as a linear DNG with no make (`docs/38` section 10.2).
fn own_export() -> Vec<u8> {
    let mut raw = Vec::with_capacity((WIDTH * HEIGHT * 3) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            raw.extend(scene(f64::from(x) + 0.5, f64::from(y) + 0.5).map(|v| v as f32));
        }
    }
    let meta = Metadata::default();
    let profile = DngProfile::identity();
    let request = ExportRequest {
        pixels: ImageRef::new(WIDTH, HEIGHT, &raw, PixelEncoding::SceneLinearAwg4)
            .expect("a whole image"),
        format: ExportFormat::Dng,
        color_space: ColorSpace::Srgb,
        size: Size::Full,
        metadata: &meta,
        remove_location: false,
        dng: Some(DngInputs {
            preview: ImageRef::new(WIDTH, HEIGHT, &raw, PixelEncoding::DisplayLinear)
                .expect("a whole image"),
            orientation: 1,
            crop: None,
            baseline_exposure: BaselineExposure::default(),
            profile: &profile,
        }),
    };
    encode_to_vec(&request, &ExportHooks::none())
        .expect("the writer accepts a whole scene")
        .0
}

/// Writes every file into `out` (created if missing), leaving a file alone whose bytes are already right.
/// Returns the names written or kept.
///
/// # Errors
///
/// A folder or file that cannot be written.
pub fn write(out: &Path) -> Result<Vec<String>> {
    fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    let mut names = Vec::new();
    for layout in &LAYOUTS {
        let name = file_name(layout);
        let path = out.join(&name);
        let bytes = build(layout);
        if fs::read(&path).map(|old| old != bytes).unwrap_or(true) {
            fs::write(&path, &bytes).with_context(|| format!("writing {}", path.display()))?;
        }
        names.push(name);
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_files_are_deterministic_and_probe_as_their_layouts() {
        for layout in &LAYOUTS {
            let (a, b) = (build(layout), build(layout));
            assert_eq!(a, b, "{}", layout.name);
            let meta = ym_raw::metadata::probe_bytes(&a).expect("probe");
            let info = meta.dng.as_deref().expect("a DNG");
            assert_eq!(
                (info.width, info.height),
                (WIDTH, HEIGHT),
                "{}",
                layout.name
            );
        }
    }

    #[test]
    fn the_scene_is_in_range() {
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                for v in scene(f64::from(x), f64::from(y)) {
                    assert!((0.0..=1.0).contains(&v));
                }
            }
        }
    }
}
