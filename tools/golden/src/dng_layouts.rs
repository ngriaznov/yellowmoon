//! The synthetic DNG files of the golden set (`docs/38-dng-input.md` section 30, task DN-09): one file per
//! mosaic that method G develops, written with `ym_raw::testgen::DngBuilder` from a smooth scene. No scene
//! sidecar and no Python are needed: the bytes depend on nothing but this file and the builder, so a golden
//! hash that moves means the pipeline moved.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use ym_raw::testgen::dng::DngColour;
use ym_raw::testgen::{DngBuilder, DngCfa};

/// One layout of the set.
pub struct Layout {
    /// The file stem and the entry id's last part.
    pub name: &'static str,
    /// The mosaic.
    pub cfa: fn() -> DngCfa,
}

/// The layouts: X-Trans and a four-colour 2 by 2 mosaic (CYGM). Quad Bayer at full resolution needs
/// `--cfa-full`, which a golden render does not pass; `ym-cli`'s `render` tests cover it.
pub const LAYOUTS: [Layout; 2] = [
    Layout {
        name: "xtrans",
        cfa: DngCfa::xtrans,
    },
    Layout {
        name: "cygm",
        cfa: DngCfa::cygm,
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
/// (so the picture's colours are the scene's), and the neutral that the mosaic's planes read for white.
fn colour(cfa: &DngCfa) -> DngColour {
    const RGB_FROM_XYZ: [[f64; 3]; 3] = [
        [3.240_454_2, -1.537_138_5, -0.498_531_4],
        [-0.969_266_0, 1.876_010_8, 0.041_556_0],
        [0.055_643_4, -0.204_025_9, 1.057_225_2],
    ];
    let mut matrix = Vec::new();
    let mut neutral = Vec::new();
    for &code in &cfa.plane_colors {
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

/// The bytes of the file of `layout`.
#[must_use]
pub fn build(layout: &Layout) -> Vec<u8> {
    let cfa = (layout.cfa)();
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
    let colour = colour(&cfa);
    DngBuilder::cfa(WIDTH, HEIGHT, cfa)
        .colour(Some(colour))
        .black_level([1, 1], vec![BLACK])
        .white_level(vec![WHITE])
        .samples(samples)
        .build()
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
