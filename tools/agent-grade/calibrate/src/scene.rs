//! The synthetic scene the tables are measured on: 24 patches of 128 px in a 6 x 4 grid, written as an
//! uncompressed ARW (RGGB mosaic, no noise). It is made here from numbers, so it has no source to name.
//!
//! * row 0: six hues 60 degrees apart, row 1: the six hues between them (all with the same lightness);
//! * row 2: a neutral, a second grey, light skin, deep skin, a light grey, a dark grey;
//! * row 3: a grey ramp.
//!
//! A patch is a scene luminance and a reflectance per camera channel; the light is a fixed camera white and the
//! file carries the white balance that makes it neutral, as a correctly set camera does.

use std::path::Path;

use anyhow::{Context, Result};
use ym_raw::testgen::ArwBuilder;

/// Width of the picture.
pub const WIDTH: u32 = 768;
/// Height of the picture.
pub const HEIGHT: u32 = 512;
/// Side of a patch.
pub const PATCH: usize = 128;
/// Patches per row.
pub const COLUMNS: usize = 6;
/// Rows of patches.
pub const ROWS: usize = 4;
/// The camera RGB of the light (R, G, B, green 1): a mid-day-like white of the camera.
pub const CAMERA_WHITE: [f64; 3] = [0.5, 1.0, 0.7];
/// The camera model the file claims (a body with published spectral curves).
pub const MODEL: &str = "ILCE-7RM4";
const BLACK: f64 = 512.0;
const WHITE_LEVEL: f64 = 16300.0;
/// Pixels left out at the edge of a patch when it is measured.
pub const MARGIN: usize = 24;

/// The patches by name, in grid order.
pub const NEUTRAL: usize = 12;
/// The two skin patches (light, deep).
pub const SKIN: [usize; 2] = [14, 15];

/// One patch: scene luminance and reflectance of the three camera channels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Patch {
    /// Scene luminance of a neutral of this brightness (0.9 is the brightest).
    pub lum: f64,
    /// Reflectance per camera channel.
    pub rho: [f64; 3],
}

/// A reflectance with a hue and a strength: three raised cosines 120 degrees apart.
fn hue_rho(hue_deg: f64, strength: f64) -> [f64; 3] {
    let c = |phase: f64| 1.0 + strength * (hue_deg - phase).to_radians().cos();
    [c(0.0), c(120.0), c(240.0)]
}

/// The 24 patches in grid order.
#[must_use]
pub fn patches() -> Vec<Patch> {
    let mut v = Vec::with_capacity(COLUMNS * ROWS);
    for i in 0..6 {
        v.push(Patch {
            lum: 0.2,
            rho: hue_rho(60.0 * i as f64, 0.6),
        });
    }
    for i in 0..6 {
        v.push(Patch {
            lum: 0.2,
            rho: hue_rho(30.0 + 60.0 * i as f64, 0.6),
        });
    }
    let grey = |lum: f64| Patch { lum, rho: [1.0; 3] };
    v.push(grey(0.2));
    v.push(grey(0.4));
    v.push(Patch {
        lum: 0.42,
        rho: [1.0, 0.60, 0.46],
    });
    v.push(Patch {
        lum: 0.20,
        rho: [0.72, 0.45, 0.34],
    });
    v.push(grey(0.7));
    v.push(grey(0.06));
    for lum in [0.03, 0.06, 0.12, 0.25, 0.5, 0.9] {
        v.push(grey(lum));
    }
    v
}

/// The measured area of patch `index` in pixels: `(x0, y0, x1, y1)`, inside the patch by [`MARGIN`].
#[must_use]
pub fn region(index: usize) -> (usize, usize, usize, usize) {
    let (cx, cy) = (index % COLUMNS * PATCH, index / COLUMNS * PATCH);
    (
        cx + MARGIN,
        cy + MARGIN,
        cx + PATCH - MARGIN,
        cy + PATCH - MARGIN,
    )
}

/// The normalised signal of channel `c` (0 R, 1 G, 2 B) of a patch.
fn signal(p: &Patch, c: usize) -> f64 {
    let peak = CAMERA_WHITE.iter().copied().fold(0.0, f64::max);
    (0.9 * p.lum * p.rho[c] * (CAMERA_WHITE[c] / peak)).clamp(0.0, 1.0)
}

/// The RGGB mosaic of the scene (`WIDTH * HEIGHT` raw values).
#[must_use]
pub fn mosaic() -> Vec<u16> {
    let p = patches();
    let mut out = Vec::with_capacity((WIDTH * HEIGHT) as usize);
    for y in 0..HEIGHT as usize {
        for x in 0..WIDTH as usize {
            let c = [0_usize, 1, 1, 2][(y & 1) * 2 + (x & 1)];
            let patch = &p[(y / PATCH) * COLUMNS + x / PATCH];
            let v = BLACK + signal(patch, c) * (WHITE_LEVEL - BLACK);
            out.push(v.round().clamp(0.0, 65535.0) as u16);
        }
    }
    out
}

/// The white-balance multipliers `[R, G1, G2, B]` (green 1024) that make [`CAMERA_WHITE`] neutral.
#[must_use]
pub fn wb() -> [u16; 4] {
    let g = |c: usize| (1024.0 * CAMERA_WHITE[1] / CAMERA_WHITE[c]).round() as u16;
    [g(0), 1024, 1024, g(2)]
}

/// Writes the scene as an ARW file.
///
/// # Errors
///
/// When the file cannot be written.
pub fn write_arw(path: &Path) -> Result<()> {
    ArwBuilder::new(MODEL, WIDTH, HEIGHT)
        .black([BLACK as u16; 4])
        .white([WHITE_LEVEL as u16; 3])
        .wb(Some(wb()))
        .exposure_comp(0, 10)
        .iso(400)
        .write_to(path, &mosaic())
        .with_context(|| format!("writing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_grid_has_24_patches_and_regions_inside_them() {
        assert_eq!(patches().len(), COLUMNS * ROWS);
        assert_eq!(COLUMNS * PATCH, WIDTH as usize);
        assert_eq!(ROWS * PATCH, HEIGHT as usize);
        for i in 0..24 {
            let (x0, y0, x1, y1) = region(i);
            assert_eq!((x1 - x0, y1 - y0), (PATCH - 2 * MARGIN, PATCH - 2 * MARGIN));
            assert_eq!((x0 / PATCH, y0 / PATCH), (i % COLUMNS, i / COLUMNS));
        }
    }

    #[test]
    fn the_light_is_neutral_through_the_white_balance() {
        // A grey patch gives raw channels in the ratio of the camera white; times the multipliers they are equal.
        let w = wb();
        let p = &patches()[NEUTRAL];
        let (r, g, b) = (
            signal(p, 0) * f64::from(w[0]),
            signal(p, 1) * 1024.0,
            signal(p, 2) * f64::from(w[3]),
        );
        assert!(
            (r - g).abs() / g < 0.01 && (b - g).abs() / g < 0.01,
            "{r} {g} {b}"
        );
    }

    #[test]
    fn the_neutral_and_the_skin_patches_are_where_the_tables_look() {
        let p = patches();
        assert_eq!(p[NEUTRAL].rho, [1.0; 3]);
        assert!(SKIN.iter().all(|&i| p[i].rho[0] > p[i].rho[2]));
    }

    #[test]
    fn the_file_decodes_to_the_mosaic() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("scene.ARW");
        write_arw(&path).unwrap();
        let raw = ym_raw::decode::decode(&path).unwrap();
        assert_eq!(
            (raw.data.width(), raw.data.height()),
            (WIDTH as usize, HEIGHT as usize)
        );
        assert_eq!(
            raw.data.as_u16().expect("16-bit samples").data,
            mosaic(),
            "the decoder gives the mosaic back"
        );
        let again = dir.path().join("again.ARW");
        write_arw(&again).unwrap();
        assert_eq!(
            std::fs::read(&path).unwrap(),
            std::fs::read(&again).unwrap(),
            "deterministic"
        );
    }

    #[test]
    fn hues_are_spread_round_the_circle() {
        let a = hue_rho(0.0, 0.6);
        assert!(a[0] > a[1] && a[0] > a[2]);
        let b = hue_rho(120.0, 0.6);
        assert!(b[1] > b[0] && b[1] > b[2]);
    }
}
