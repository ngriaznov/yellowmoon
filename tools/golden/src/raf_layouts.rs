//! The synthetic RAF files of the golden set `raf-layout` (`docs/39-fuji-raf.md` section 7, task RF-08b): one file
//! per route and per layout that matters, written with `ym_raw::testgen::raf::RafBuilder` from one smooth scene.
//! The bytes depend on nothing but this file and the builder, so a golden hash that moves means the pipeline moved.
//!
//! What the files cover:
//!
//! | file | camera, route | layout |
//! |---|---|---|
//! | `xtrans-uncompressed` | X-T3, own profile | X-Trans, 14 bit, uncompressed, an exposure offset, 9-knot lens tables |
//! | `xtrans-lossless` | X-T4, own profile | X-Trans, lossless |
//! | `xtrans-lossy` | X-T30, same sensor as the X-T3 | X-Trans, lossy, no exposure offset, lens tables that are refused |
//! | `xtrans-phase` | X-T10, stand-in | X-Trans at another phase |
//! | `bayer-14` | X-A5, stand-in with its white scale | RGGB, 14 bit, 11-knot lens tables |
//! | `bayer-12-bggr` | X10, stand-in | BGGR, 12 bit packed |
//! | `gfx-16` | GFX 100, own profile | RGGB, 16 bit, lossless |
//! | `gfx-50s` | GFX 50S, GFX stand-in | RGGB, 14 bit, lossless, 8-knot lens tables |
//! | `gfx-lossy-16` | GFX100 II, GFX stand-in | RGGB, 16 bit, lossy |
//! | `orientation` | X-T3, own profile | X-Trans, lossless, EXIF orientation 6 |

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use ym_raw::layout::CfaColor;
use ym_raw::raf::codec::CodecMosaic;
use ym_raw::raf::uncompressed::Packing;
use ym_raw::testgen::raf::{LAYOUT_BGGR, RafBuilder, invalid_lens_tables, lens_tables, pack};

/// One file of the set.
pub struct Layout {
    /// The file stem and the last part of the entry id.
    pub name: &'static str,
    /// The bytes of the file.
    pub build: fn() -> Vec<u8>,
}

/// The files, in the order of the table above.
pub const LAYOUTS: [Layout; 10] = [
    Layout {
        name: "xtrans-uncompressed",
        build: || {
            let mut shot = Shot::xtrans("X-T3");
            shot.builder.exposure = (-172, 100);
            shot.finish(Stored::Uncompressed)
        },
    },
    Layout {
        name: "xtrans-lossless",
        build: || Shot::xtrans("X-T4").finish(Stored::Lossless),
    },
    Layout {
        name: "xtrans-lossy",
        build: || {
            let mut shot = Shot::xtrans("X-T30");
            // Zero is how a file says that it states no offset.
            shot.builder.exposure = (0, 100);
            shot.builder.lens = invalid_lens_tables();
            shot.finish(Stored::Lossy)
        },
    },
    Layout {
        name: "xtrans-phase",
        build: || {
            let mut shot = Shot::xtrans("X-T10");
            // The table of the X-T10, the X-T1, the X70 and the X20.
            shot.builder.shift_xtrans(0, 5);
            shot.finish(Stored::Uncompressed)
        },
    },
    Layout {
        name: "bayer-14",
        build: || Shot::bayer("X-A5", 14).finish(Stored::Uncompressed),
    },
    Layout {
        name: "bayer-12-bggr",
        build: || {
            let mut shot = Shot::bayer("X10", 12);
            shot.builder.layout = LAYOUT_BGGR;
            shot.finish(Stored::Uncompressed)
        },
    },
    Layout {
        name: "gfx-16",
        build: || {
            let mut shot = Shot::bayer("GFX 100", 16);
            shot.builder.lens = lens_tables(9, shot.builder.crop_size);
            shot.finish(Stored::Lossless)
        },
    },
    Layout {
        name: "gfx-50s",
        build: || {
            let mut shot = Shot::bayer("GFX 50S", 14);
            shot.builder.lens = lens_tables(8, shot.builder.crop_size);
            shot.finish(Stored::Lossless)
        },
    },
    Layout {
        name: "gfx-lossy-16",
        build: || {
            let mut shot = Shot::bayer("GFX100 II", 16);
            shot.builder.lens = lens_tables(9, shot.builder.crop_size);
            shot.finish(Stored::Lossy)
        },
    },
    Layout {
        name: "orientation",
        build: || {
            let mut shot = Shot::xtrans("X-T3");
            shot.builder.orientation = 6;
            shot.finish(Stored::Lossless)
        },
    },
];

/// The width of every file: the compressed modes take 768 and more.
pub const WIDTH: u32 = 768;
/// The height of every file, a multiple of 6.
pub const HEIGHT: u32 = 516;

/// The camera's daylight white as the file stores it (green, red, blue): also the as-shot white, so a grey of the
/// scene is neutral. A stand-in's white scale is this against the profile's own.
const DAYLIGHT: [u32; 3] = [302, 658, 473];

/// How the strip is stored.
#[derive(Clone, Copy)]
enum Stored {
    Uncompressed,
    Lossless,
    Lossy,
}

/// A file being built.
struct Shot {
    builder: RafBuilder,
    black: u16,
}

impl Shot {
    fn xtrans(model: &str) -> Self {
        let empty = vec![0; (WIDTH * HEIGHT) as usize];
        Self::new(RafBuilder::xtrans(WIDTH, HEIGHT, 14, &empty), model, 1022)
    }

    fn bayer(model: &str, bits: u32) -> Self {
        let empty = vec![0; (WIDTH * HEIGHT) as usize];
        let black = 64 << (bits - 10);
        Self::new(RafBuilder::bayer(WIDTH, HEIGHT, bits, &empty), model, black)
    }

    fn new(mut builder: RafBuilder, model: &str, black: u16) -> Self {
        model.clone_into(&mut builder.model);
        builder.black = vec![u32::from(black); builder.black.len()];
        builder.as_shot = DAYLIGHT;
        Self { builder, black }
    }

    /// Samples the scene through the mosaic of the builder as it is now and returns the file.
    fn finish(mut self, stored: Stored) -> Vec<u8> {
        let mosaic = self.builder.codec_mosaic();
        let [green, red, blue] = DAYLIGHT.map(f64::from);
        let white = f64::from((1_u32 << self.builder.bits) - 1);
        let black = f64::from(self.black);
        let samples: Vec<u16> = (0..HEIGHT)
            .flat_map(|y| (0..WIDTH).map(move |x| (x, y)))
            .map(|(x, y)| {
                let color = match &mosaic {
                    CodecMosaic::XTrans(t) => t[((y % 6) * 6 + x % 6) as usize],
                    CodecMosaic::Bayer(p) => p.color_at(x as usize, y as usize),
                };
                let rgb = scene(f64::from(x) + 0.5, f64::from(y) + 0.5);
                // What a camera of this white records of the scene: red and blue are less sensitive.
                let v = match color {
                    CfaColor::Red => rgb[0] * green / red,
                    CfaColor::Blue => rgb[2] * green / blue,
                    _ => rgb[1],
                };
                // No dither: a regular one shows as a weave in a channel that is nearly black.
                (black + v * (white - black)).round().clamp(0.0, white) as u16
            })
            .collect();
        match stored {
            Stored::Uncompressed => {
                let packing = if self.builder.bits == 12 {
                    Packing::Low12
                } else {
                    Packing::Words16
                };
                self.builder.strip = pack(&samples, packing);
            }
            Stored::Lossless => {
                self.builder.compress(&samples, None);
            }
            Stored::Lossy => {
                self.builder.compress(&samples, Some(&[2]));
            }
        }
        self.builder.build()
    }
}

/// A smooth colour scene: a gradient, soft colour patches and a sharp-edged bright disc, in `0..1`.
fn scene(x: f64, y: f64) -> [f64; 3] {
    let (u, v) = (x / f64::from(WIDTH), y / f64::from(HEIGHT));
    let base = 0.04 + 0.35 * u * u;
    let mut c = [base; 3];
    for (cx, cy, rgb) in [
        (0.25, 0.3, [0.4, 0.02, 0.02]),
        (0.65, 0.3, [0.03, 0.3, 0.05]),
        (0.45, 0.75, [0.02, 0.05, 0.4]),
    ] {
        let d = (u - cx).hypot((v - cy) * 0.67);
        let w = (-(d / 0.11).powi(2)).exp();
        for (value, patch) in c.iter_mut().zip(rgb) {
            *value = (1.0 - w) * *value + w * patch;
        }
    }
    if (u - 0.82).hypot((v - 0.72) * 0.67) < 0.08 {
        c = [0.75; 3];
    }
    c.map(|v| v.clamp(0.0, 1.0))
}

/// The file name of `layout`.
#[must_use]
pub fn file_name(layout: &Layout) -> String {
    format!("{}__synthetic-scene.raf", layout.name)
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
        let bytes = (layout.build)();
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
    fn the_files_are_deterministic_and_decode_as_their_layouts() {
        for layout in &LAYOUTS {
            let bytes = (layout.build)();
            assert_eq!(bytes, (layout.build)(), "{}", layout.name);
            let meta = ym_raw::metadata::probe_bytes(&bytes).expect("probe");
            let raf = meta.raf.as_deref().expect("a RAF");
            let image =
                ym_raw::decode::decode_bytes(&bytes, &ym_raw::decode::DecodeOptions::default())
                    .expect("decode");
            assert_eq!(
                (image.width, image.height),
                (WIDTH as usize, HEIGHT as usize),
                "{}",
                layout.name
            );
            let lens = raf.lens_correction();
            match layout.name {
                "xtrans-lossy" => assert!(lens.is_none(), "{}", layout.name),
                _ => {
                    let lens = lens.expect(layout.name);
                    assert!(
                        lens.distortion.is_some()
                            && lens.chromatic_aberration.is_some()
                            && lens.vignetting.is_some(),
                        "{}: {lens:?}",
                        layout.name
                    );
                }
            }
        }
    }
}
