//! The bench of normal sources for the Relight node (RL-02, `docs/36` section 3.3 and 9.1). **Local and evaluation-only:** it
//! ships nothing, reads pictures and the normal maps of source B from folders, and writes numbers and contact sheets that are
//! never committed. It lives in `ym-core` because source A is made of the pieces `ym-core` already links (the depth runtime
//! of `ym-ml`, the guided filter and the log encoding of `ym-color`, the Face Mesh and the skin parts of `ym-retouch`).
//!
//! **Source A** is `docs/36` section 3.2 and 3.4: the depth map's relative inverse depth from Depth Anything V2-Small (through
//! our Rust runtime), robustly normalised by the 2 % and 98 % ranks, a height of `Relief/100 * 0.5` long edges, a Gaussian of
//! 1.5 cells, central differences, `N = normalize(-hx, -hy, 1)`, x to the right, y down, z toward the camera; the far end
//! (the smallest tie group) is the sky and gets no light; the planes are sampled onto the bench's working grid, refined by the
//! guided filter of `ym_color::mask_raster` with the photo's LogC4 luma as the guide at Refine edges 0.5 (radius 0.4 % of the
//! long edge, `eps` 10^-3.5), and `nz` rebuilt. **With the face prior**, where BlazeFace finds a face: the Face Mesh's 468
//! points in 3-D are turned into per-vertex normals, rasterised, and blended into the depth normal with the weight
//! `0.8 * skin` (SkinWithoutEars), and eyes and the mouth's inside receive at most 20 % of the light.
//!
//! **Source B** is MoGe-2 ViT-S normal. It is run by `tools/eval/moge_normals.py` (PyTorch, on this machine's CPU); this
//! program reads its `NAME.normal.npy` (f16, `H x W x 3`, x right, y down, z toward the camera) and passes it through the same
//! sampling, the same guided filter and the same fit as A.
//!
//! ```text
//! relight_bench bases   --mi DIR                     print the base picture of every scene (one path per line), for Python
//! relight_bench fit     --mi DIR --moge DIR --out DIR [--data DIR] [--scenes a,b] [--targets N]
//! relight_bench sheet   --photos DIR --moge DIR --out DIR [--data DIR] [--only a,b]
//! relight_bench index   --out DIR --rows a,b,c       one index JPEG from the tiles of `sheet`
//! ```
//!
//! **The fit** (`docs/36` section 9.1), per scene: the base picture is the one of median mean luminance among the 25 flashes
//! (the scene's own typical light); every other picture is a target. After the sRGB decode to linear light, over the pixels that
//! are neither dark nor clipped in both pictures and not on the light probes (the chrome and grey spheres), `e = log2(I_target /
//! I_base)` is fitted by `a + s * L(phi, eps, w)`, the wrapped Lambert term of a Directional light, over a grid of azimuths every
//! 15 degrees, elevations 10 to 80 degrees in steps of 10, and Softness 0, 20, 50 and 100 (`w` = Softness/100); `a` and `s` (of
//! either sign) by least squares at each point. The best point is the oracle fit. It also reports the fit at the default
//! Softness 20 alone. The baselines are the ramp `a + b x + c y` and the flat surface (a constant). The metrics are the RMSE of
//! the residual in stops and the skill `1 - RMSE / RMSE_ramp`. A **control** fits the normals of the next scene (same maths,
//! another picture's surface): its skill is what the grid and the fit give for nothing. The fit grid is 160 px on the long edge.
//!
//! The pictures are 8-bit sRGB (the dataset's JPEGs, or the app's own renders); they are decoded with the sRGB curve to linear
//! Rec.709, not to AWG4, because no node runs here. Lit pictures are `out = X * 2^(EV * L * lmul)` in linear light, shown with
//! the sRGB curve and a clip at 1.

// Index loops over several parallel planes read better than zips in a bench of this kind.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Cursor};
use std::path::{Path, PathBuf};
use std::time::Instant;

use half::f16;
use rayon::prelude::*;
use serde_json::{Value, json};
use ym_color::logc::logc4_encode;
use ym_color::mask_raster::{Area, Guided, guided};
use ym_export::ExportError;
use ym_export::jpeg::{JpegMetadata, write_jpeg_bands};
use ym_export::options::JpegQuality;
use ym_export::pixels::{BandSource, ExportHooks};
use ym_ml::depth::{DepthAnything, prepare_input};
use ym_ml::mediapipe::blazeface::{BlazeFace, FaceFinder, FinderParams, Rgb8 as FinderRgb8};
use ym_ml::mediapipe::facemesh::{FaceLandmarker, FaceMeshNet, LandmarkerParams};
use ym_retouch::face_topology::TRIANGLES;
use ym_retouch::mediapipe::{AWG4_TO_REC709, DisplayView, MediaPipeFaces, MediaPipeParser};
use ym_retouch::{Face, FaceParser, FacePart, LinearAwg4Image, Rect};

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

/// The long edge of the working grid, the stand-in for a render (the guided filter's radius follows it).
const WORK_LONG: usize = 768;
/// The long edge of the grid the fit runs on.
const FIT_LONG: usize = 160;
/// The three Relief values of `docs/36` section 3.2.
const RELIEFS: [f64; 3] = [25.0, 50.0, 75.0];
/// The fit's azimuths (degrees), every 15.
const AZIMUTHS: usize = 24;
/// The fit's elevations: 10 to 80 degrees in steps of 10.
const ELEVATIONS: [f64; 8] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
/// The fit's Softness values; 20 is the node's default.
const SOFTNESS: [f64; 4] = [0.0, 20.0, 50.0, 100.0];
/// The least number of valid pixels of a pair.
const MIN_VALID: usize = 400;
/// A face smaller than this share of the picture's long edge is not used.
const MIN_FACE_SHARE: f64 = 0.04;

// -------------------------------------------------------------------------------------------------
// Pictures and files
// -------------------------------------------------------------------------------------------------

/// An 8-bit sRGB picture.
struct Pic {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}

/// A picture in linear Rec.709, `[y][x]`.
#[derive(Clone)]
struct Lin {
    w: usize,
    h: usize,
    px: Vec<[f32; 3]>,
}

fn srgb_decode(v: u8) -> f32 {
    let c = f64::from(v) / 255.0;
    (if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }) as f32
}

fn srgb_encode8(l: f32) -> u8 {
    let l = f64::from(l).clamp(0.0, 1.0);
    let c = if l <= 0.003_130_8 {
        12.92 * l
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (c * 255.0).round().clamp(0.0, 255.0) as u8
}

fn read_pic(path: &Path) -> Fallible<Pic> {
    let bytes = fs::read(path)?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "png" {
        let mut reader = png::Decoder::new(Cursor::new(&bytes)).read_info()?;
        let mut buf = vec![0u8; reader.output_buffer_size().ok_or("png too large")?];
        let info = reader.next_frame(&mut buf)?;
        let (w, h) = (info.width as usize, info.height as usize);
        let rgb = match (info.color_type, info.bit_depth) {
            (png::ColorType::Rgb, png::BitDepth::Eight) => buf[..w * h * 3].to_vec(),
            (png::ColorType::Rgba, png::BitDepth::Eight) => buf[..w * h * 4]
                .chunks_exact(4)
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect(),
            (png::ColorType::Grayscale, png::BitDepth::Eight) => {
                buf[..w * h].iter().flat_map(|&g| [g, g, g]).collect()
            }
            other => return Err(format!("{}: unsupported PNG {other:?}", path.display()).into()),
        };
        return Ok(Pic { w, h, rgb });
    }
    use zune_jpeg::JpegDecoder;
    use zune_jpeg::zune_core::bytestream::ZCursor;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    let options = DecoderOptions::default()
        .set_use_unsafe(false)
        .jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut dec = JpegDecoder::new_with_options(ZCursor::new(&bytes), options);
    let rgb = dec
        .decode()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let info = dec.info().ok_or("no JPEG info")?;
    let (w, h) = (usize::from(info.width), usize::from(info.height));
    if rgb.len() != w * h * 3 {
        return Err(format!("{}: not an RGB JPEG", path.display()).into());
    }
    Ok(Pic { w, h, rgb })
}

/// Reads a `.npy` of f16, f32 or u8 values; returns the shape and the values as f32.
fn read_npy(path: &Path) -> Fallible<(Vec<usize>, Vec<f32>)> {
    let b = fs::read(path)?;
    if b.len() < 12 || &b[..6] != b"\x93NUMPY" {
        return Err(format!("{}: not an .npy file", path.display()).into());
    }
    let (hlen, start) = match b[6] {
        1 => (usize::from(u16::from_le_bytes([b[8], b[9]])), 10),
        _ => (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12),
    };
    let header = std::str::from_utf8(&b[start..start + hlen])?;
    let shape: Vec<usize> = header
        .split("'shape':")
        .nth(1)
        .and_then(|s| s.split(['(', ')']).nth(1))
        .ok_or("no shape")?
        .split(',')
        .filter_map(|t| t.trim().parse().ok())
        .collect();
    let body = &b[start + hlen..];
    let data: Vec<f32> = if header.contains("'<f2'") {
        body.chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()
    } else if header.contains("'<f4'") {
        body.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    } else if header.contains("'|u1'") {
        body.iter().map(|&v| f32::from(v)).collect()
    } else {
        return Err(format!("{}: unsupported dtype in {header}", path.display()).into());
    };
    if data.len() != shape.iter().product::<usize>() {
        return Err(format!("{}: data does not match the shape", path.display()).into());
    }
    Ok((shape, data))
}

/// 8-bit interleaved RGB rows for the JPEG writer (as `depth_sheet` does).
struct Rows<'a> {
    w: u32,
    h: u32,
    rgb: &'a [u8],
}

impl BandSource for Rows<'_> {
    fn width(&self) -> u32 {
        self.w
    }
    fn height(&self) -> u32 {
        self.h
    }
    fn rows_u8(&mut self, y0: usize, rows: usize, out: &mut Vec<u8>) -> Result<(), ExportError> {
        out.clear();
        let row = self.w as usize * 3;
        out.extend_from_slice(
            self.rgb
                .get(y0 * row..(y0 + rows) * row)
                .ok_or_else(|| ExportError::invalid("rows outside the picture"))?,
        );
        Ok(())
    }
    fn rows_u16(&mut self, _: usize, _: usize, _: &mut Vec<u16>) -> Result<(), ExportError> {
        Err(ExportError::invalid("8-bit rows only"))
    }
}

fn write_jpeg(path: &Path, w: usize, h: usize, rgb: &[u8], quality: u8) -> Fallible<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    write_jpeg_bands(
        BufWriter::new(File::create(path)?),
        &mut Rows {
            w: w as u32,
            h: h as u32,
            rgb,
        },
        JpegQuality::new(quality)?,
        &JpegMetadata {
            exif_app1: None,
            xmp: None,
            icc: None,
        },
        &ExportHooks::none(),
    )?;
    Ok(())
}

/// The size of a picture `w x h` with the long edge `long`.
fn fit_size(w: usize, h: usize, long: usize) -> (usize, usize) {
    let s = long as f64 / w.max(h) as f64;
    (
        ((w as f64 * s).round() as usize).max(1),
        ((h as f64 * s).round() as usize).max(1),
    )
}

/// The picture reduced to `tw x th` by area averaging in linear light.
fn lin_resized(p: &Pic, tw: usize, th: usize) -> Lin {
    let lut: Vec<f32> = (0..=255u8).map(srgb_decode).collect();
    let mut px = vec![[0f32; 3]; tw * th];
    px.par_chunks_mut(tw).enumerate().for_each(|(y, row)| {
        let (y0, y1) = (y * p.h / th, ((y + 1) * p.h / th).max(y * p.h / th + 1));
        for (x, out) in row.iter_mut().enumerate() {
            let (x0, x1) = (x * p.w / tw, ((x + 1) * p.w / tw).max(x * p.w / tw + 1));
            let mut s = [0f64; 3];
            for yy in y0..y1.min(p.h) {
                for xx in x0..x1.min(p.w) {
                    let i = (yy * p.w + xx) * 3;
                    for c in 0..3 {
                        s[c] += f64::from(lut[usize::from(p.rgb[i + c])]);
                    }
                }
            }
            let n = ((y1.min(p.h) - y0) * (x1.min(p.w) - x0)) as f64;
            *out = [(s[0] / n) as f32, (s[1] / n) as f32, (s[2] / n) as f32];
        }
    });
    Lin { w: tw, h: th, px }
}

fn luma(p: [f32; 3]) -> f32 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}

// -------------------------------------------------------------------------------------------------
// The surface planes, and source A
// -------------------------------------------------------------------------------------------------

/// A surface on the working grid: unit normals (x right, y down, z toward the camera) and the share of the light each pixel
/// may receive (0 on sky, less on eyes and the mouth's inside).
#[derive(Clone)]
struct Surface {
    w: usize,
    h: usize,
    nx: Vec<f32>,
    ny: Vec<f32>,
    nz: Vec<f32>,
    lmul: Vec<f32>,
}

/// The depth map on the network's grid with the mid-rank of every cell.
struct DepthGrid {
    w: usize,
    h: usize,
    d: Vec<f32>,
    k: Vec<u32>,
}

/// Source A on the depth grid: `nx`, `ny` and the normalised height, f64.
struct GridPlanes {
    w: usize,
    h: usize,
    nx: Vec<f64>,
    ny: Vec<f64>,
    sky: Vec<bool>,
}

fn run_depth(net: &DepthAnything, pic: &Pic) -> Fallible<(DepthGrid, f64)> {
    let rgb: Vec<f32> = pic.rgb.iter().map(|&v| f32::from(v) / 255.0).collect();
    let t = Instant::now();
    let prepared = prepare_input(&rgb, pic.w, pic.h)?;
    let map = net.infer(&prepared.data, prepared.width, prepared.height)?;
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    let ranks = ym_color::mask_depth::depth_ranks(&map.data);
    Ok((
        DepthGrid {
            w: map.width,
            h: map.height,
            d: map.data,
            k: ranks,
        },
        ms,
    ))
}

/// A Gaussian blur, `sigma` cells, clamped borders.
fn gaussian(p: &[f64], w: usize, h: usize, sigma: f64) -> Vec<f64> {
    let r = (sigma * 4.0).ceil() as i64;
    let mut k: Vec<f64> = (-r..=r)
        .map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp())
        .collect();
    let s: f64 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= s);
    let mut tmp = vec![0.0; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            *o = k
                .iter()
                .enumerate()
                .map(|(i, kv)| {
                    kv * p[y * w + (x as i64 + i as i64 - r).clamp(0, w as i64 - 1) as usize]
                })
                .sum();
        }
    });
    let mut out = vec![0.0; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            *o = k
                .iter()
                .enumerate()
                .map(|(i, kv)| {
                    kv * tmp[((y as i64 + i as i64 - r).clamp(0, h as i64 - 1) as usize) * w + x]
                })
                .sum();
        }
    });
    out
}

/// `docs/36` section 3.2, steps 1 to 3 (the quantising of step 4 is left out: f64 planes).
fn grid_planes(g: &DepthGrid, relief: f64) -> GridPlanes {
    let n = g.w * g.h;
    let mut sorted = g.d.clone();
    sorted.sort_unstable_by(f32::total_cmp);
    let at = |q: f64| f64::from(sorted[((q * (n - 1) as f64).round() as usize).min(n - 1)]);
    let (lo, hi) = (at(0.02), at(0.98));
    // The far end: the smallest tie group (`k == 0`), unless it is a single cell or a few.
    let far = g.k.iter().filter(|&&k| k == 0).count();
    let sky: Vec<bool> = g.k.iter().map(|&k| k == 0 && far >= 16).collect();
    let dn: Vec<f64> =
        g.d.iter()
            .zip(&sky)
            .map(|(&d, &s)| {
                if s || hi - lo < 1e-12 {
                    0.0
                } else {
                    ((f64::from(d) - lo) / (hi - lo)).clamp(0.0, 1.0)
                }
            })
            .collect();
    let c_long = g.w.max(g.h) as f64;
    let big_h = relief / 100.0 * 0.5 * c_long;
    let height: Vec<f64> = dn.iter().map(|v| v * big_h).collect();
    let sm = gaussian(&height, g.w, g.h, 1.5);
    let (w, h) = (g.w, g.h);
    let mut nx = vec![0.0; n];
    let mut ny = vec![0.0; n];
    for y in 0..h {
        for x in 0..w {
            let (xl, xr) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let (yu, yd) = (y.saturating_sub(1), (y + 1).min(h - 1));
            let hx = (sm[y * w + xr] - sm[y * w + xl]) / (xr - xl).max(1) as f64;
            let hy = (sm[yd * w + x] - sm[yu * w + x]) / (yd - yu).max(1) as f64;
            let inv = 1.0 / (hx * hx + hy * hy + 1.0).sqrt();
            nx[y * w + x] = -hx * inv;
            ny[y * w + x] = -hy * inv;
        }
    }
    for (i, &s) in sky.iter().enumerate() {
        if s {
            nx[i] = 0.0;
            ny[i] = 0.0;
        }
    }
    GridPlanes { w, h, nx, ny, sky }
}

/// Bilinear sample of a plane at the centre of the target pixel `(x, y)` of a `tw x th` grid covering the same frame.
fn bilinear(p: &[f64], sw: usize, sh: usize, tw: usize, th: usize) -> Vec<f64> {
    let mut out = vec![0.0; tw * th];
    out.par_chunks_mut(tw).enumerate().for_each(|(y, row)| {
        let v = ((y as f64 + 0.5) / th as f64 * sh as f64 - 0.5).clamp(0.0, sh as f64 - 1.0);
        let (y0, fy) = (v.floor() as usize, v - v.floor());
        let y1 = (y0 + 1).min(sh - 1);
        for (x, o) in row.iter_mut().enumerate() {
            let u = ((x as f64 + 0.5) / tw as f64 * sw as f64 - 0.5).clamp(0.0, sw as f64 - 1.0);
            let (x0, fx) = (u.floor() as usize, u - u.floor());
            let x1 = (x0 + 1).min(sw - 1);
            let top = p[y0 * sw + x0] * (1.0 - fx) + p[y0 * sw + x1] * fx;
            let bot = p[y1 * sw + x0] * (1.0 - fx) + p[y1 * sw + x1] * fx;
            *o = top * (1.0 - fy) + bot * fy;
        }
    });
    out
}

/// The guide of the refinement: the LogC4 encoding of the photo's luma.
fn guide_of(lin: &Lin) -> Vec<f64> {
    lin.px
        .iter()
        .map(|&p| logc4_encode(f64::from(luma(p)).max(0.0)))
        .collect()
}

/// Refine edges 0.5 (`docs/36` section 3.6) of the planes `nx`, `ny` (as the raster pass quantises them, `(v + 1) / 2`).
fn refine(nx: &[f64], ny: &[f64], guide: &[f64], w: usize, h: usize) -> (Vec<f64>, Vec<f64>) {
    let u = w.max(h) as f64;
    let radius = (0.5 * 0.008 * u).round().max(1.0) as usize;
    let f = Guided {
        radius,
        step: 1,
        samples: radius,
        eps: 10f64.powf(-2.0 - 3.0 * 0.5),
    };
    let area = Area::whole(w, h);
    let run = |p: &[f64]| -> Vec<f64> {
        let q: Vec<f64> = p.iter().map(|v| (v + 1.0) / 2.0).collect();
        guided(&q, guide, &area, &area, &f)
            .into_iter()
            .map(|v| v * 2.0 - 1.0)
            .collect()
    };
    (run(nx), run(ny))
}

/// Makes the unit normals of a surface from the two planes (`nz` rebuilt; `nx, ny` scaled back to the unit circle).
fn surface_from_planes(w: usize, h: usize, nx: &[f64], ny: &[f64], lmul: Vec<f32>) -> Surface {
    let mut s = Surface {
        w,
        h,
        nx: vec![0.0; w * h],
        ny: vec![0.0; w * h],
        nz: vec![1.0; w * h],
        lmul,
    };
    for i in 0..w * h {
        let (mut x, mut y) = (nx[i], ny[i]);
        let r2 = x * x + y * y;
        if r2 > 1.0 {
            let k = 1.0 / r2.sqrt();
            x *= k;
            y *= k;
        }
        s.nx[i] = x as f32;
        s.ny[i] = y as f32;
        s.nz[i] = (1.0 - x * x - y * y).max(0.0).sqrt() as f32;
    }
    s
}

/// What a source makes on the working grid before the refinement: the two planes and the share of light.
struct Planes {
    nx: Vec<f64>,
    ny: Vec<f64>,
    lmul: Vec<f32>,
}

/// Source A on the working grid (sampled, not yet refined).
fn a_planes(g: &DepthGrid, relief: f64, tw: usize, th: usize) -> Planes {
    let gp = grid_planes(g, relief);
    let sky: Vec<f64> = gp.sky.iter().map(|&s| if s { 1.0 } else { 0.0 }).collect();
    let sky_t = bilinear(&sky, gp.w, gp.h, tw, th);
    Planes {
        nx: bilinear(&gp.nx, gp.w, gp.h, tw, th),
        ny: bilinear(&gp.ny, gp.w, gp.h, tw, th),
        lmul: sky_t
            .iter()
            .map(|&s| if s > 0.5 { 0.0 } else { 1.0 })
            .collect(),
    }
}

/// Source B on the working grid (sampled, not yet refined). `mask` is MoGe's validity map when it should switch the light off.
fn b_planes(n: &[f32], mask: Option<&[f32]>, sw: usize, sh: usize, tw: usize, th: usize) -> Planes {
    let plane = |c: usize| -> Vec<f64> { (0..sw * sh).map(|i| f64::from(n[i * 3 + c])).collect() };
    let lmul = match mask {
        Some(m) => {
            let m64: Vec<f64> = m.iter().map(|&v| f64::from(v)).collect();
            bilinear(&m64, sw, sh, tw, th)
                .iter()
                .map(|&v| if v > 0.5 { 1.0 } else { 0.0 })
                .collect()
        }
        None => vec![1.0; tw * th],
    };
    Planes {
        nx: bilinear(&plane(0), sw, sh, tw, th),
        ny: bilinear(&plane(1), sw, sh, tw, th),
        lmul,
    }
}

/// Planes to a surface, refined by the guided filter or not.
fn finish(p: &Planes, guide: &[f64], w: usize, h: usize, refined: bool) -> Surface {
    if refined {
        let (nx, ny) = refine(&p.nx, &p.ny, guide, w, h);
        surface_from_planes(w, h, &nx, &ny, p.lmul.clone())
    } else {
        surface_from_planes(w, h, &p.nx, &p.ny, p.lmul.clone())
    }
}

// -------------------------------------------------------------------------------------------------
// The face prior (docs/36 section 3.4)
// -------------------------------------------------------------------------------------------------

struct FaceTools {
    finder: FaceFinder,
    landmarker: FaceLandmarker,
    parser: MediaPipeParser,
}

impl FaceTools {
    fn load(data: &Path) -> Fallible<Self> {
        let dir = data.join("models").join("mediapipe");
        Ok(Self {
            finder: FaceFinder::new(BlazeFace::load(&dir)?),
            landmarker: FaceLandmarker::new(FaceMeshNet::load(&dir)?),
            parser: MediaPipeFaces::load(&dir)?.parser(),
        })
    }
}

/// What the faces of a picture give on the working grid.
struct FacePrior {
    faces: usize,
    /// The mesh normal where a mesh covers the pixel, else 0.
    nx: Vec<f64>,
    ny: Vec<f64>,
    nz: Vec<f64>,
    /// `0.8 * skin`, 0 outside the faces.
    weight: Vec<f64>,
    /// The share of eyes and the mouth's inside, 0 to 1.
    parts: Vec<f32>,
    ms: f64,
}

/// Linear Rec.709 to linear AWG4 (the inverse of `AWG4_TO_REC709`), as the face networks' wrapper expects.
fn rec709_to_awg4() -> [[f32; 3]; 3] {
    let m = AWG4_TO_REC709.map(|r| r.map(f64::from));
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let c = |a: usize, b: usize, c: usize, d: usize| m[a][b] * m[c][d] - m[a][d] * m[c][b];
    let inv = [
        [c(1, 1, 2, 2), -c(0, 1, 2, 2), c(0, 1, 1, 2)],
        [-c(1, 0, 2, 2), c(0, 0, 2, 2), -c(0, 0, 1, 2)],
        [c(1, 0, 2, 1), -c(0, 0, 2, 1), c(0, 0, 1, 1)],
    ];
    inv.map(|r| r.map(|v| (v / det) as f32))
}

fn face_prior(tools: &FaceTools, pic: &Pic, lin: &Lin) -> Fallible<FacePrior> {
    let t = Instant::now();
    let (w, h) = (lin.w, lin.h);
    // The pictures the networks look at are the working picture, display-referred (sRGB 8-bit, as the app gives them).
    let work8: Vec<u8> = lin
        .px
        .iter()
        .flat_map(|p| [srgb_encode8(p[0]), srgb_encode8(p[1]), srgb_encode8(p[2])])
        .collect();
    let _ = pic;
    let found = tools.finder.find(
        &FinderRgb8::new(w, h, &work8)?,
        &FinderParams {
            score_threshold: 0.6,
            min_face_px: Some((MIN_FACE_SHARE * w.max(h) as f64) as u32),
            ..FinderParams::default()
        },
    )?;
    let m = rec709_to_awg4();
    let awg = LinearAwg4Image::new(
        w as u32,
        h as u32,
        lin.px
            .iter()
            .map(|p| [0, 1, 2].map(|r| m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2]))
            .collect(),
    )?;
    let view = DisplayView::new(&awg);
    let mut fp = FacePrior {
        faces: 0,
        nx: vec![0.0; w * h],
        ny: vec![0.0; w * h],
        nz: vec![0.0; w * h],
        weight: vec![0.0; w * h],
        parts: vec![0.0; w * h],
        ms: 0.0,
    };
    for df in &found {
        let r = df.rect;
        let rect = Rect::new(r.x_px, r.y_px, r.width_px, r.height_px);
        let face = Face {
            rect,
            scale: df.scale,
        };
        let params = LandmarkerParams::default();
        let Some(lm) = tools.landmarker.landmarks_from_box(
            &view,
            [
                f64::from(r.x_px),
                f64::from(r.y_px),
                f64::from(r.width_px),
                f64::from(r.height_px),
            ],
            2,
            &params,
        )?
        else {
            continue;
        };
        let Some(skin) = tools
            .parser
            .part_mask(&awg, &face, FacePart::SkinWithoutEars)?
        else {
            continue;
        };
        fp.faces += 1;
        // Vertex normals from the 468 mesh points: x right, y down (picture pixels), z toward the camera = -z of the mesh.
        let pts: Vec<[f64; 3]> = lm
            .points_px
            .iter()
            .take(468)
            .map(|p| {
                [
                    f64::from(p[0]) + 0.5,
                    f64::from(p[1]) + 0.5,
                    -f64::from(p[2]),
                ]
            })
            .collect();
        let mut vn = vec![[0f64; 3]; pts.len()];
        for tri in TRIANGLES.iter() {
            let [a, b, c] = tri.map(usize::from);
            let (u, v) = (
                [
                    pts[b][0] - pts[a][0],
                    pts[b][1] - pts[a][1],
                    pts[b][2] - pts[a][2],
                ],
                [
                    pts[c][0] - pts[a][0],
                    pts[c][1] - pts[a][1],
                    pts[c][2] - pts[a][2],
                ],
            );
            let mut n = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            // The mesh is a front surface: orient every triangle toward the camera (no reliance on the winding).
            if n[2] < 0.0 {
                n = [-n[0], -n[1], -n[2]];
            }
            for &i in &[a, b, c] {
                for k in 0..3 {
                    vn[i][k] += n[k]; // area-weighted: the cross product's length is twice the area
                }
            }
        }
        for n in &mut vn {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
            n.iter_mut().for_each(|v| *v /= l);
        }
        // Rasterise: barycentric interpolation of the vertex normals inside every triangle.
        let mut covered = vec![false; w * h];
        for tri in TRIANGLES.iter() {
            let [a, b, c] = tri.map(usize::from);
            let (pa, pb, pc) = (pts[a], pts[b], pts[c]);
            let (minx, maxx) = (
                pa[0].min(pb[0]).min(pc[0]).floor().max(0.0) as usize,
                (pa[0].max(pb[0]).max(pc[0]).ceil() as usize).min(w - 1),
            );
            let (miny, maxy) = (
                pa[1].min(pb[1]).min(pc[1]).floor().max(0.0) as usize,
                (pa[1].max(pb[1]).max(pc[1]).ceil() as usize).min(h - 1),
            );
            let den = (pb[1] - pc[1]) * (pa[0] - pc[0]) + (pc[0] - pb[0]) * (pa[1] - pc[1]);
            if den.abs() < 1e-9 {
                continue;
            }
            for y in miny..=maxy {
                for x in minx..=maxx {
                    let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                    let l0 =
                        ((pb[1] - pc[1]) * (px - pc[0]) + (pc[0] - pb[0]) * (py - pc[1])) / den;
                    let l1 =
                        ((pc[1] - pa[1]) * (px - pc[0]) + (pa[0] - pc[0]) * (py - pc[1])) / den;
                    let l2 = 1.0 - l0 - l1;
                    if l0 < -1e-9 || l1 < -1e-9 || l2 < -1e-9 {
                        continue;
                    }
                    let mut n = [0.0; 3];
                    for k in 0..3 {
                        n[k] = l0 * vn[a][k] + l1 * vn[b][k] + l2 * vn[c][k];
                    }
                    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
                    let i = y * w + x;
                    fp.nx[i] = n[0] / l;
                    fp.ny[i] = n[1] / l;
                    fp.nz[i] = n[2] / l;
                    covered[i] = true;
                }
            }
        }
        // The skin weight, inside the mesh's coverage; the parts that get less light.
        let put = |bm: &ym_retouch::BoundedMask, f: &mut dyn FnMut(usize, f32)| {
            for my in 0..bm.region.height_px as usize {
                for mx in 0..bm.region.width_px as usize {
                    let (x, y) = (
                        i64::from(bm.region.x_px) + mx as i64,
                        i64::from(bm.region.y_px) + my as i64,
                    );
                    if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                        f(
                            y as usize * w + x as usize,
                            f32::from(bm.mask.data[my * bm.region.width_px as usize + mx]) / 255.0,
                        );
                    }
                }
            }
        };
        put(&skin, &mut |i, v| {
            if covered[i] {
                fp.weight[i] = fp.weight[i].max(0.8 * f64::from(v));
            }
        });
        for part in [FacePart::Eyes, FacePart::MouthInterior] {
            if let Some(bm) = tools.parser.part_mask(&awg, &face, part)? {
                put(&bm, &mut |i, v| fp.parts[i] = fp.parts[i].max(v));
            }
        }
    }
    fp.ms = t.elapsed().as_secs_f64() * 1000.0;
    Ok(fp)
}

/// A's planes with the faces blended in (`docs/36` section 3.4 steps 2 and 3).
fn with_faces(p: &Planes, fp: &FacePrior) -> Planes {
    let n = p.nx.len();
    let mut out = Planes {
        nx: p.nx.clone(),
        ny: p.ny.clone(),
        lmul: p.lmul.clone(),
    };
    for i in 0..n {
        let wf = fp.weight[i];
        if wf > 0.0 {
            let nz = (1.0 - p.nx[i] * p.nx[i] - p.ny[i] * p.ny[i])
                .max(0.0)
                .sqrt();
            let v = [
                (1.0 - wf) * p.nx[i] + wf * fp.nx[i],
                (1.0 - wf) * p.ny[i] + wf * fp.ny[i],
                (1.0 - wf) * nz + wf * fp.nz[i],
            ];
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
            out.nx[i] = v[0] / l;
            out.ny[i] = v[1] / l;
        }
        out.lmul[i] *= 1.0 - 0.8 * fp.parts[i];
    }
    out
}

// -------------------------------------------------------------------------------------------------
// The light
// -------------------------------------------------------------------------------------------------

/// The unit direction toward a Directional light of azimuth `az` and elevation `el` (degrees), `docs/36` section 4.2.
fn light_dir(az_deg: f64, el_deg: f64) -> [f64; 3] {
    let (a, e) = (az_deg.to_radians(), el_deg.to_radians());
    [a.sin() * e.cos(), -a.cos() * e.cos(), e.sin()]
}

/// The wrapped Lambert term `max(0, (N . Lv + w) / (1 + w))` times the share of light the pixel may receive.
fn light_map(s: &Surface, lv: [f64; 3], w: f64) -> Vec<f32> {
    (0..s.w * s.h)
        .map(|i| {
            let d = f64::from(s.nx[i]) * lv[0]
                + f64::from(s.ny[i]) * lv[1]
                + f64::from(s.nz[i]) * lv[2];
            (((d + w) / (1.0 + w)).max(0.0) as f32) * s.lmul[i]
        })
        .collect()
}

/// The picture lit by `ev * L` stops, shown with the sRGB curve.
fn lit_rgb(lin: &Lin, l: &[f32], ev: f64) -> Vec<u8> {
    lin.px
        .iter()
        .zip(l)
        .flat_map(|(p, &l)| {
            let g = (ev * f64::from(l)).exp2() as f32;
            [
                srgb_encode8(p[0] * g),
                srgb_encode8(p[1] * g),
                srgb_encode8(p[2] * g),
            ]
        })
        .collect()
}

// -------------------------------------------------------------------------------------------------
// The fit (docs/36 section 9.1)
// -------------------------------------------------------------------------------------------------

/// A surface on the fit grid.
struct FitSurface {
    n: usize,
    nx: Vec<f32>,
    ny: Vec<f32>,
    nz: Vec<f32>,
    lmul: Vec<f32>,
}

fn to_fit(s: &Surface, fw: usize, fh: usize) -> FitSurface {
    let n = fw * fh;
    let mut f = FitSurface {
        n,
        nx: vec![0.0; n],
        ny: vec![0.0; n],
        nz: vec![0.0; n],
        lmul: vec![0.0; n],
    };
    for y in 0..fh {
        let (y0, y1) = (
            y * s.h / fh,
            ((y + 1) * s.h / fh).max(y * s.h / fh + 1).min(s.h),
        );
        for x in 0..fw {
            let (x0, x1) = (
                x * s.w / fw,
                ((x + 1) * s.w / fw).max(x * s.w / fw + 1).min(s.w),
            );
            let (mut a, mut b, mut c, mut m, mut cnt) = (0f64, 0f64, 0f64, 0f64, 0f64);
            for yy in y0..y1 {
                for xx in x0..x1 {
                    let i = yy * s.w + xx;
                    a += f64::from(s.nx[i]);
                    b += f64::from(s.ny[i]);
                    c += f64::from(s.nz[i]);
                    m += f64::from(s.lmul[i]);
                    cnt += 1.0;
                }
            }
            let l = (a * a + b * b + c * c).sqrt().max(1e-12);
            let i = y * fw + x;
            f.nx[i] = (a / l) as f32;
            f.ny[i] = (b / l) as f32;
            f.nz[i] = (c / l) as f32;
            f.lmul[i] = (m / cnt) as f32;
        }
    }
    f
}

/// A candidate light: azimuth, elevation, Softness.
#[derive(Clone, Copy)]
struct Cand {
    az: f64,
    el: f64,
    soft: f64,
    lv: [f64; 3],
}

fn candidates() -> Vec<Cand> {
    let mut v = Vec::new();
    for &soft in &SOFTNESS {
        for &el in &ELEVATIONS {
            for i in 0..AZIMUTHS {
                let az = i as f64 * 15.0;
                v.push(Cand {
                    az,
                    el,
                    soft,
                    lv: light_dir(az, el),
                });
            }
        }
    }
    v
}

/// One target of a scene on the fit grid: the weights (1 on valid pixels), the ratio in stops and what the ramp leaves of it.
struct Target {
    name: String,
    w: Vec<f64>,
    e: Vec<f64>,
    we: Vec<f64>,
    sw: f64,
    swe: f64,
    swee: f64,
    /// The ramp's coefficients `[a, b, c]` for `a + b x + c y` with `x`, `y` in shares of the frame.
    ramp: [f64; 3],
    ramp_rmse: f64,
    flat_rmse: f64,
    e_rms: f64,
    /// `w * x` and `w * y` (the frame coordinates), `w * r` for the ramp's residual `r`, and the inverse of the ramp's Gram matrix.
    wx: Vec<f64>,
    wy: Vec<f64>,
    wre: Vec<f64>,
    gram_inv: [[f64; 3]; 3],
}

fn inv3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c = |a: usize, b: usize, c: usize, d: usize| m[a][b] * m[c][d] - m[a][d] * m[c][b];
    let det = m[0][0] * c(1, 1, 2, 2) - m[0][1] * c(1, 0, 2, 2) + m[0][2] * c(1, 0, 2, 1);
    if det.abs() < 1e-12 {
        return None;
    }
    Some([
        [
            c(1, 1, 2, 2) / det,
            -c(0, 1, 2, 2) / det,
            c(0, 1, 1, 2) / det,
        ],
        [
            -c(1, 0, 2, 2) / det,
            c(0, 0, 2, 2) / det,
            -c(0, 0, 1, 2) / det,
        ],
        [
            c(1, 0, 2, 1) / det,
            -c(0, 0, 2, 1) / det,
            c(0, 0, 1, 1) / det,
        ],
    ])
}

/// A target from the valid-pixel weights `w` and the ratio `e` (stops) of a `fw x fh` grid.
fn make_target(name: String, w: Vec<f64>, e: Vec<f64>, fw: usize, fh: usize) -> Option<Target> {
    let sw: f64 = w.iter().sum();
    if sw < MIN_VALID as f64 {
        return None;
    }
    let we: Vec<f64> = w.iter().zip(&e).map(|(a, b)| a * b).collect();
    let swe: f64 = we.iter().sum();
    let swee: f64 = we.iter().zip(&e).map(|(a, b)| a * b).sum();
    let flat_rmse = (swee / sw - (swe / sw).powi(2)).max(0.0).sqrt();
    let basis = |i: usize| {
        [
            1.0,
            (i % fw) as f64 / fw as f64,
            (i / fw) as f64 / fh as f64,
        ]
    };
    let mut gram = [[0f64; 3]; 3];
    let mut rhs = [0f64; 3];
    for i in 0..fw * fh {
        if w[i] == 0.0 {
            continue;
        }
        let b = basis(i);
        for r in 0..3 {
            for c in 0..3 {
                gram[r][c] += w[i] * b[r] * b[c];
            }
            rhs[r] += w[i] * b[r] * e[i];
        }
    }
    let gram_inv = inv3(&gram)?;
    let ramp = [0, 1, 2].map(|r| (0..3).map(|c| gram_inv[r][c] * rhs[c]).sum::<f64>());
    let mut wre = vec![0.0; fw * fh];
    let mut ss = 0.0;
    for i in 0..fw * fh {
        if w[i] > 0.0 {
            let b = basis(i);
            let r = e[i] - (ramp[0] * b[0] + ramp[1] * b[1] + ramp[2] * b[2]);
            wre[i] = w[i] * r;
            ss += w[i] * r * r;
        }
    }
    let wx = (0..fw * fh).map(|i| w[i] * basis(i)[1]).collect();
    let wy = (0..fw * fh).map(|i| w[i] * basis(i)[2]).collect();
    Some(Target {
        name,
        e_rms: (swee / sw).sqrt(),
        w,
        e,
        we,
        sw,
        swe,
        swee,
        ramp,
        ramp_rmse: (ss / sw).sqrt(),
        flat_rmse,
        wx,
        wy,
        wre,
        gram_inv,
    })
}

/// The result of fitting a surface against every target of a scene.
struct SourceFit {
    /// Per target: the best RMSE over the whole grid, and at Softness 20 alone.
    best: Vec<f64>,
    best20: Vec<f64>,
    /// Per target: the best RMSE when the term is added to the ramp (`a + b x + c y + s L`).
    with_ramp: Vec<f64>,
    /// Per target: the chosen light of the best fit, `(az, el, soft)`.
    pick: Vec<(f64, f64, f64)>,
}

fn fit_source(s: &FitSurface, targets: &[Target], cands: &[Cand]) -> SourceFit {
    let nt = targets.len();
    let rows: Vec<Vec<[f64; 2]>> = cands
        .par_iter()
        .map(|c| {
            let w = c.soft / 100.0;
            let x: Vec<f64> = (0..s.n)
                .map(|i| {
                    let d = f64::from(s.nx[i]) * c.lv[0]
                        + f64::from(s.ny[i]) * c.lv[1]
                        + f64::from(s.nz[i]) * c.lv[2];
                    ((d + w) / (1.0 + w)).max(0.0) * f64::from(s.lmul[i])
                })
                .collect();
            targets
                .iter()
                .map(|t| {
                    let (mut swx, mut swxx, mut swxe) = (0f64, 0f64, 0f64);
                    let (mut sx, mut sy, mut sre) = (0f64, 0f64, 0f64);
                    for i in 0..s.n {
                        swx += x[i] * t.w[i];
                        swxx += x[i] * x[i] * t.w[i];
                        swxe += x[i] * t.we[i];
                        sx += x[i] * t.wx[i];
                        sy += x[i] * t.wy[i];
                        sre += x[i] * t.wre[i];
                    }
                    let (mx, me) = (swx / t.sw, t.swe / t.sw);
                    let cov = swxe / t.sw - mx * me;
                    let varx = swxx / t.sw - mx * mx;
                    let vare = t.swee / t.sw - me * me;
                    let res = if varx > 1e-10 {
                        vare - cov * cov / varx
                    } else {
                        vare
                    };
                    // With the ramp: the part of the term the ramp cannot make, `x - projection of x on [1, X, Y]`.
                    let b = [swx, sx, sy];
                    let mut quad = 0.0;
                    for r in 0..3 {
                        for c2 in 0..3 {
                            quad += b[r] * t.gram_inv[r][c2] * b[c2];
                        }
                    }
                    let var_rx = swxx - quad;
                    let ss0 = (t.ramp_rmse * t.ramp_rmse) * t.sw;
                    let ss = if var_rx > 1e-9 * t.sw {
                        ss0 - sre * sre / var_rx
                    } else {
                        ss0
                    };
                    [res.max(0.0).sqrt(), (ss.max(0.0) / t.sw).sqrt()]
                })
                .collect()
        })
        .collect();
    let mut best = vec![f64::INFINITY; nt];
    let mut best20 = vec![f64::INFINITY; nt];
    let mut with_ramp = vec![f64::INFINITY; nt];
    let mut pick = vec![(0.0, 0.0, 0.0); nt];
    for (c, row) in cands.iter().zip(&rows) {
        for t in 0..nt {
            if row[t][0] < best[t] {
                best[t] = row[t][0];
                pick[t] = (c.az, c.el, c.soft);
            }
            if (c.soft - 20.0).abs() < 1e-9 && row[t][0] < best20[t] {
                best20[t] = row[t][0];
            }
            with_ramp[t] = with_ramp[t].min(row[t][1]);
        }
    }
    SourceFit {
        best,
        best20,
        with_ramp,
        pick,
    }
}

/// `a + s L` for the light `(az, el, soft)` fitted to the target by least squares.
fn predict(surf: &FitSurface, t: &Target, pick: (f64, f64, f64)) -> Vec<f64> {
    let lv = light_dir(pick.0, pick.1);
    let w = pick.2 / 100.0;
    let x: Vec<f64> = (0..surf.n)
        .map(|i| {
            let d = f64::from(surf.nx[i]) * lv[0]
                + f64::from(surf.ny[i]) * lv[1]
                + f64::from(surf.nz[i]) * lv[2];
            ((d + w) / (1.0 + w)).max(0.0) * f64::from(surf.lmul[i])
        })
        .collect();
    let (mut swx, mut swxx, mut swxe) = (0.0, 0.0, 0.0);
    for i in 0..surf.n {
        swx += x[i] * t.w[i];
        swxx += x[i] * x[i] * t.w[i];
        swxe += x[i] * t.we[i];
    }
    let (mx, me) = (swx / t.sw, t.swe / t.sw);
    let varx = swxx / t.sw - mx * mx;
    let s = if varx > 1e-10 {
        (swxe / t.sw - mx * me) / varx
    } else {
        0.0
    };
    let a = me - s * mx;
    x.iter().map(|v| a + s * v).collect()
}

/// Stops to a colour: red where the target is brighter than the base, blue where it is darker (2 stops saturate).
fn stops_rgb(v: f64) -> [u8; 3] {
    let t = (v / 2.0).clamp(-1.0, 1.0);
    let k = |a: f64| (255.0 * (1.0 - a)).round() as u8;
    if t >= 0.0 {
        [255, k(t), k(t)]
    } else {
        [k(-t), k(-t), 255]
    }
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn quantile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q).round() as usize]
}

// -------------------------------------------------------------------------------------------------
// The `fit` command
// -------------------------------------------------------------------------------------------------

struct Args {
    cmd: String,
    kv: BTreeMap<String, String>,
}

fn parse_args() -> Fallible<Args> {
    let mut it = std::env::args().skip(1);
    let cmd = it
        .next()
        .ok_or("usage: relight_bench bases|fit|sheet|index ...")?;
    let mut kv = BTreeMap::new();
    while let Some(k) = it.next() {
        let k = k
            .strip_prefix("--")
            .ok_or(format!("unexpected argument {k}"))?
            .to_owned();
        kv.insert(k.clone(), it.next().ok_or(format!("--{k} needs a value"))?);
    }
    Ok(Args { cmd, kv })
}

impl Args {
    fn path(&self, k: &str) -> Fallible<PathBuf> {
        self.kv
            .get(k)
            .map(PathBuf::from)
            .ok_or_else(|| format!("--{k} is required").into())
    }
    fn data(&self) -> PathBuf {
        self.kv
            .get("data")
            .cloned()
            .or_else(|| std::env::var("YELLOWMOON_DATA").ok())
            .map_or_else(|| PathBuf::from("data"), PathBuf::from)
    }
    fn list(&self, k: &str) -> Option<Vec<String>> {
        self.kv
            .get(k)
            .map(|s| s.split(',').map(str::to_owned).collect())
    }
}

/// A scene's folder names, sorted.
fn scenes_of(mi: &Path, only: &Option<Vec<String>>) -> Fallible<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = fs::read_dir(mi)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .filter(|p| {
            only.as_ref().is_none_or(|o| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| o.iter().any(|s| s == n))
            })
        })
        .collect();
    v.sort();
    Ok(v)
}

fn dir_pic(scene: &Path, i: usize) -> PathBuf {
    scene.join(format!("dir_{i}_mip2.jpg"))
}

/// Mean linear luma of a picture read at 1/8 of its size.
fn mean_luma(p: &Pic) -> f64 {
    let lin = lin_resized(p, (p.w / 8).max(1), (p.h / 8).max(1));
    lin.px.iter().map(|&q| f64::from(luma(q))).sum::<f64>() / lin.px.len() as f64
}

/// The base picture of a scene: the flash of median mean luma (ties broken by the lower index).
fn base_of(scene: &Path) -> Fallible<usize> {
    let mut m: Vec<(f64, usize)> = (0..25)
        .into_par_iter()
        .map(|i| {
            read_pic(&dir_pic(scene, i))
                .map(|p| (mean_luma(&p), i))
                .map_err(|e| e.to_string())
        })
        .collect::<Result<_, _>>()?;
    m.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    Ok(m[12].1)
}

/// The probes' boxes (chrome and grey spheres) in mip-2 pixels, grown by 6 % of their size.
fn probe_boxes(scene: &Path) -> Vec<[f64; 4]> {
    let Ok(text) = fs::read_to_string(scene.join("meta.json")) else {
        return Vec::new();
    };
    let Ok(v) = serde_json::from_str::<Value>(&text) else {
        return Vec::new();
    };
    ["chrome", "gray"]
        .iter()
        .filter_map(|k| {
            let b = &v[*k]["bounding_box"];
            let (x, y, w, h) = (
                b["x"].as_f64()?,
                b["y"].as_f64()?,
                b["w"].as_f64()?,
                b["h"].as_f64()?,
            );
            let g = 0.06;
            Some([
                (x - g * w) / 4.0,
                (y - g * h) / 4.0,
                (x + w + g * w) / 4.0,
                (y + h + g * h) / 4.0,
            ])
        })
        .collect()
}

/// A picture on the fit grid: the mean linear luma, and whether any pixel of the block is clipped.
fn fit_grid_of(p: &Pic, fw: usize, fh: usize) -> (Vec<f64>, Vec<bool>) {
    let lut: Vec<f32> = (0..=255u8).map(srgb_decode).collect();
    let mut y_out = vec![0.0; fw * fh];
    let mut clip = vec![false; fw * fh];
    for y in 0..fh {
        let (y0, y1) = (
            y * p.h / fh,
            ((y + 1) * p.h / fh).max(y * p.h / fh + 1).min(p.h),
        );
        for x in 0..fw {
            let (x0, x1) = (
                x * p.w / fw,
                ((x + 1) * p.w / fw).max(x * p.w / fw + 1).min(p.w),
            );
            let (mut s, mut n, mut c) = (0f64, 0f64, false);
            for yy in y0..y1 {
                for xx in x0..x1 {
                    let i = (yy * p.w + xx) * 3;
                    let q = [
                        lut[usize::from(p.rgb[i])],
                        lut[usize::from(p.rgb[i + 1])],
                        lut[usize::from(p.rgb[i + 2])],
                    ];
                    s += f64::from(luma(q));
                    n += 1.0;
                    c |= p.rgb[i].max(p.rgb[i + 1]).max(p.rgb[i + 2]) >= 252;
                }
            }
            y_out[y * fw + x] = s / n;
            clip[y * fw + x] = c;
        }
    }
    (y_out, clip)
}

/// Mean over a region of a plane, in shares of the frame.
fn region_mean(p: &[f32], w: usize, h: usize, y0: f64, y1: f64) -> f64 {
    let (a, b) = ((y0 * h as f64) as usize, ((y1 * h as f64) as usize).min(h));
    let (mut s, mut n) = (0f64, 0f64);
    for y in a..b {
        for x in 0..w {
            s += f64::from(p[y * w + x]);
            n += 1.0;
        }
    }
    s / n.max(1.0)
}

fn cmd_bases(args: &Args) -> Fallible<()> {
    let mi = args.path("mi")?;
    for scene in scenes_of(&mi, &args.list("scenes"))? {
        println!("{}", dir_pic(&scene, base_of(&scene)?).display());
    }
    Ok(())
}

/// The names of the sources the fit compares, in the order of the table.
const SOURCES: [&str; 11] = [
    "A relief 25",
    "A relief 50",
    "A relief 75",
    "A relief 25 + face",
    "A relief 50 + face",
    "A relief 75 + face",
    "A relief 50, not refined",
    "B MoGe-2",
    "B, not refined",
    "control (next scene's A 50)",
    "flat (N = 0,0,1)",
];

fn cmd_fit(args: &Args) -> Fallible<()> {
    let mi = args.path("mi")?;
    let moge = args.path("moge")?;
    let out = args.path("out")?;
    let data = args.data();
    fs::create_dir_all(&out)?;
    let n_targets: usize = args
        .kv
        .get("targets")
        .map_or(24, |s| s.parse().unwrap_or(24));
    let depth = DepthAnything::load_bundled(&data)?;
    let faces = FaceTools::load(&data)?;
    let scenes = scenes_of(&mi, &args.list("scenes"))?;
    let cands = candidates();
    let (mut a50_by_scene, mut stats): (Vec<Surface>, Vec<Value>) = (Vec::new(), Vec::new());
    // Pass 1: the surfaces of every scene (the control needs the neighbour's).
    struct SceneData {
        name: String,
        base: usize,
        base_pic: Pic,
        fit_surfaces: Vec<FitSurface>,
        face_count: usize,
        a_ms: f64,
        surf_ms: f64,
        face_ms: f64,
        b_ms: f64,
        axes: Value,
    }
    let mut sd: Vec<SceneData> = Vec::new();
    for scene in &scenes {
        let name = scene
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("?")
            .to_owned();
        let base = base_of(scene)?;
        let base_pic = read_pic(&dir_pic(scene, base))?;
        let (ww, wh) = fit_size(base_pic.w, base_pic.h, WORK_LONG);
        let (fw, fh) = fit_size(base_pic.w, base_pic.h, FIT_LONG);
        let lin = lin_resized(&base_pic, ww, wh);
        let guide = guide_of(&lin);
        let (grid, depth_ms) = run_depth(&depth, &base_pic)?;
        let t = Instant::now();
        let a_raw: Vec<Planes> = RELIEFS
            .iter()
            .map(|&r| a_planes(&grid, r, ww, wh))
            .collect();
        let a_surf: Vec<Surface> = a_raw
            .iter()
            .map(|p| finish(p, &guide, ww, wh, true))
            .collect();
        let a50_raw = finish(&a_raw[1], &guide, ww, wh, false);
        let surf_ms = t.elapsed().as_secs_f64() * 1000.0 / 3.0;
        let fp = face_prior(&faces, &base_pic, &lin)?;
        let a_face: Vec<Surface> = a_raw
            .iter()
            .map(|p| finish(&with_faces(p, &fp), &guide, ww, wh, true))
            .collect();
        let bname = format!("{name}__dir_{base}_mip2");
        let (shape, bn) = read_npy(&moge.join(format!("{bname}.normal.npy")))?;
        let b_ms = fs::read_to_string(moge.join(format!("{bname}.time.json")))
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .and_then(|v| v["ms"].as_f64())
            .unwrap_or(f64::NAN);
        let b_raw = b_planes(&bn, None, shape[1], shape[0], ww, wh);
        let b_surf = finish(&b_raw, &guide, ww, wh, true);
        let b_nr = finish(&b_raw, &guide, ww, wh, false);
        // The axes check: A against B per component, and the sign of ny near the top and bottom of the frame.
        let (fa, fb) = (to_fit(&a_surf[1], fw, fh), to_fit(&b_surf, fw, fh));
        let corr = |a: &[f32], b: &[f32]| -> f64 {
            let n = a.len() as f64;
            let (ma, mb) = (
                a.iter().map(|&v| f64::from(v)).sum::<f64>() / n,
                b.iter().map(|&v| f64::from(v)).sum::<f64>() / n,
            );
            let (mut c, mut va, mut vb) = (0.0, 0.0, 0.0);
            for (x, y) in a.iter().zip(b) {
                let (x, y) = (f64::from(*x) - ma, f64::from(*y) - mb);
                c += x * y;
                va += x * x;
                vb += y * y;
            }
            c / (va * vb).sqrt().max(1e-12)
        };
        let axes = json!({
            "corr_nx": corr(&fa.nx, &fb.nx),
            "corr_ny": corr(&fa.ny, &fb.ny),
            "corr_nz": corr(&fa.nz, &fb.nz),
            "b_ny_top": region_mean(&fb.ny, fw, fh, 0.0, 0.2),
            "b_ny_bottom": region_mean(&fb.ny, fw, fh, 0.8, 1.0),
            "a_ny_top": region_mean(&fa.ny, fw, fh, 0.0, 0.2),
            "a_ny_bottom": region_mean(&fa.ny, fw, fh, 0.8, 1.0),
            "b_nz_positive_share": fb.nz.iter().filter(|&&v| v > 0.0).count() as f64 / fb.n as f64,
        });
        let mut fs_: Vec<FitSurface> = Vec::new();
        for s in a_surf.iter().chain(a_face.iter()) {
            fs_.push(to_fit(s, fw, fh));
        }
        fs_.push(to_fit(&a50_raw, fw, fh));
        fs_.push(fb);
        fs_.push(to_fit(&b_nr, fw, fh));
        // Index 9 (the control) is filled in pass 2; 10 is the flat surface.
        a50_by_scene.push(a_surf[1].clone());
        eprintln!(
            "{name}: base dir_{base}, depth {depth_ms:.0} ms, surface {surf_ms:.0} ms, faces {}, MoGe {b_ms:.0} ms",
            fp.faces
        );
        sd.push(SceneData {
            name,
            base,
            base_pic,
            fit_surfaces: fs_,
            face_count: fp.faces,
            a_ms: depth_ms,
            surf_ms,
            face_ms: fp.ms,
            b_ms,
            axes,
        });
    }
    // Pass 2: the fit of every scene.
    let flat = |n: usize| FitSurface {
        n,
        nx: vec![0.0; n],
        ny: vec![0.0; n],
        nz: vec![1.0; n],
        lmul: vec![1.0; n],
    };
    let mut rows: Vec<Value> = Vec::new();
    let mut per_source: Vec<Vec<(f64, f64, f64, f64)>> = vec![Vec::new(); SOURCES.len()]; // (rmse, rmse at soft 20, skill, skill when added to the ramp)
    let mut ramp_all: Vec<f64> = Vec::new();
    for (si, s) in sd.iter().enumerate() {
        let scene = scenes[si].clone();
        let (fw, fh) = fit_size(s.base_pic.w, s.base_pic.h, FIT_LONG);
        let n = fw * fh;
        let (yb, clip_b) = fit_grid_of(&s.base_pic, fw, fh);
        let probes = probe_boxes(&scene);
        let mut targets: Vec<Target> = Vec::new();
        let mut idx: Vec<usize> = (0..25).filter(|&i| i != s.base).collect();
        idx.truncate(n_targets);
        for i in idx {
            let tp = read_pic(&dir_pic(&scene, i))?;
            let (yt, clip_t) = fit_grid_of(&tp, fw, fh);
            let mut w = vec![0.0; n];
            let mut e = vec![0.0; n];
            for y in 0..fh {
                for x in 0..fw {
                    let k = y * fw + x;
                    let (px, py) = (
                        (x as f64 + 0.5) / fw as f64 * s.base_pic.w as f64,
                        (y as f64 + 0.5) / fh as f64 * s.base_pic.h as f64,
                    );
                    let in_probe = probes
                        .iter()
                        .any(|b| px >= b[0] && px <= b[2] && py >= b[1] && py <= b[3]);
                    let border = x < fw / 50 + 1
                        || y < fh / 50 + 1
                        || x + fw / 50 + 1 >= fw
                        || y + fh / 50 + 1 >= fh;
                    let ok = !in_probe
                        && !border
                        && !clip_b[k]
                        && !clip_t[k]
                        && yb[k] > 0.004
                        && yt[k] > 0.004;
                    if ok {
                        w[k] = 1.0;
                        e[k] = (yt[k] / yb[k]).log2();
                    }
                }
            }
            let Some(t) = make_target(format!("dir_{i}"), w, e, fw, fh) else {
                continue;
            };
            targets.push(t);
        }
        if targets.is_empty() {
            eprintln!("{}: no usable pair", s.name);
            continue;
        }
        if si == 0 {
            // Self-test of the fit: a target made from A's own surface with a known light is recovered exactly.
            let c = Cand {
                az: 135.0,
                el: 40.0,
                soft: 20.0,
                lv: light_dir(135.0, 40.0),
            };
            let surf = &s.fit_surfaces[1];
            let e: Vec<f64> = (0..n)
                .map(|i| {
                    let d = f64::from(surf.nx[i]) * c.lv[0]
                        + f64::from(surf.ny[i]) * c.lv[1]
                        + f64::from(surf.nz[i]) * c.lv[2];
                    0.3 + 1.7 * ((d + 0.2) / 1.2).max(0.0) * f64::from(surf.lmul[i])
                })
                .collect();
            let w = vec![1.0; n];
            if let Some(t) = make_target("selftest".into(), w, e, fw, fh) {
                let f = fit_source(surf, std::slice::from_ref(&t), &cands);
                eprintln!(
                    "selftest: a known light (az 135, el 40, softness 20, 1.7 stops) is recovered as az {}, el {}, softness {} with an RMSE of {:.2e} stops (ramp {:.3}, flat {:.3})",
                    f.pick[0].0, f.pick[0].1, f.pick[0].2, f.best[0], t.ramp_rmse, t.flat_rmse
                );
            }
        }
        let control_idx = (si + 1) % sd.len();
        let control = to_fit(&a50_by_scene[control_idx], fw, fh);
        let mut fits: Vec<SourceFit> = Vec::new();
        for (k, surf) in s.fit_surfaces.iter().enumerate() {
            let _ = k;
            fits.push(fit_source(surf, &targets, &cands));
        }
        fits.push(fit_source(&control, &targets, &cands));
        fits.push(fit_source(&flat(n), &targets, &cands));
        if let Some(dir) = args.kv.get("dump") {
            // The first pair of the scene: the ratio, the valid pixels, the ramp, the best A 50 and the best B, side by side.
            let t = &targets[0];
            let ramp: Vec<f64> = (0..n)
                .map(|i| {
                    t.ramp[0]
                        + t.ramp[1] * (i % fw) as f64 / fw as f64
                        + t.ramp[2] * (i / fw) as f64 / fh as f64
                })
                .collect();
            let (pa, pb) = (
                predict(&s.fit_surfaces[1], t, fits[1].pick[0]),
                predict(&s.fit_surfaces[7], t, fits[7].pick[0]),
            );
            let k = 3;
            let (pw, ph) = (fw * k, fh * k);
            let mut canvas = vec![24u8; 6 * pw * ph * 3];
            for (c, img) in [t.e.clone(), t.w.clone(), ramp, pa, pb].iter().enumerate() {
                for y in 0..ph {
                    for x in 0..pw {
                        let i = (y / k) * fw + x / k;
                        let rgb = if c == 1 {
                            let v = (img[i] * 255.0) as u8;
                            [v, v, v]
                        } else if t.w[i] == 0.0 {
                            [60, 60, 60]
                        } else {
                            stops_rgb(img[i])
                        };
                        let dst = (y * 6 * pw + c * pw + x) * 3;
                        canvas[dst..dst + 3].copy_from_slice(&rgb);
                    }
                }
            }
            // The base picture in the last panel.
            let lin = lin_resized(&s.base_pic, pw, ph);
            for y in 0..ph {
                for x in 0..pw {
                    let p = lin.px[y * pw + x];
                    let dst = (y * 6 * pw + 5 * pw + x) * 3;
                    canvas[dst..dst + 3].copy_from_slice(&[
                        srgb_encode8(p[0]),
                        srgb_encode8(p[1]),
                        srgb_encode8(p[2]),
                    ]);
                }
            }
            write_jpeg(
                &Path::new(dir).join(format!("{}__{}.jpg", s.name, t.name)),
                6 * pw,
                ph,
                &canvas,
                90,
            )?;
        }
        for (ti, t) in targets.iter().enumerate() {
            ramp_all.push(t.ramp_rmse);
            let mut row = json!({
                "scene": s.name, "base": s.base, "target": t.name, "valid_px": t.sw,
                "e_rms": t.e_rms, "flat_rmse": t.flat_rmse, "ramp_rmse": t.ramp_rmse,
            });
            for (k, f) in fits.iter().enumerate() {
                let skill = 1.0 - f.best[ti] / t.ramp_rmse.max(1e-9);
                let added = 1.0 - f.with_ramp[ti] / t.ramp_rmse.max(1e-9);
                per_source[k].push((f.best[ti], f.best20[ti], skill, added));
                row[SOURCES[k]] = json!({
                    "rmse": f.best[ti], "rmse_soft20": f.best20[ti], "skill": skill, "skill_added_to_ramp": added,
                    "az": f.pick[ti].0, "el": f.pick[ti].1, "soft": f.pick[ti].2,
                });
            }
            rows.push(row);
        }
        stats.push(json!({
            "scene": s.name, "base": s.base, "faces": s.face_count, "depth_ms": s.a_ms,
            "surface_ms": s.surf_ms, "face_ms": s.face_ms, "moge_ms": s.b_ms, "pairs": targets.len(), "axes": s.axes,
        }));
        eprintln!("{}: fitted {} pairs", s.name, targets.len());
    }
    // The table.
    let pairs = ramp_all.len();
    let mut flat_med: Vec<f64> = rows
        .iter()
        .filter_map(|r| r["flat_rmse"].as_f64())
        .collect();
    let mut ramp_med: Vec<f64> = ramp_all.clone();
    println!(
        "\nRelight bench RL-02: {} scenes, {pairs} pairs (base = the flash of median luma, targets = the other 24)",
        sd.len()
    );
    println!(
        "RMSE of the residual in stops (median over pairs), skill = 1 - RMSE/RMSE_ramp (median, share of pairs above 0)\n"
    );
    println!(
        "{:<30} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>9}",
        "source", "RMSE", "RMSE s20", "skill", "skill25", "skill75", ">ramp", "+ramp"
    );
    println!(
        "{:<30} {:>8.3} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "ramp a + b x + c y",
        median(&mut ramp_med),
        "",
        "0",
        "",
        "",
        ""
    );
    println!(
        "{:<30} {:>8.3} {:>8} {:>8.3} {:>8} {:>8} {:>8}",
        "constant (flat baseline)",
        median(&mut flat_med),
        "",
        1.0 - median(&mut flat_med.clone()) / median(&mut ramp_med.clone()),
        "",
        "",
        ""
    );
    let mut summary: Vec<Value> = Vec::new();
    for (k, name) in SOURCES.iter().enumerate() {
        let mut r: Vec<f64> = per_source[k].iter().map(|v| v.0).collect();
        let mut r20: Vec<f64> = per_source[k].iter().map(|v| v.1).collect();
        let mut sk: Vec<f64> = per_source[k].iter().map(|v| v.2).collect();
        let mut ad: Vec<f64> = per_source[k].iter().map(|v| v.3).collect();
        let share = sk.iter().filter(|&&v| v > 0.0).count() as f64 / sk.len().max(1) as f64;
        let (m_r, m_r20, m_sk, q25, q75, m_ad) = (
            median(&mut r),
            median(&mut r20),
            median(&mut sk.clone()),
            quantile(&mut sk.clone(), 0.25),
            quantile(&mut sk, 0.75),
            median(&mut ad),
        );
        println!(
            "{name:<30} {m_r:>8.3} {m_r20:>8.3} {m_sk:>8.3} {q25:>8.3} {q75:>8.3} {:>7.0}% {m_ad:>9.3}",
            share * 100.0
        );
        summary.push(json!({"source": name, "rmse_median": m_r, "rmse_soft20_median": m_r20, "skill_median": m_sk, "skill_p25": q25, "skill_p75": q75, "share_above_ramp": share, "skill_added_to_ramp_median": m_ad}));
    }
    // B against A 50, pair by pair.
    let (ia, ib) = (1, 7);
    let b_better = per_source[ib]
        .iter()
        .zip(&per_source[ia])
        .filter(|(b, a)| b.0 < a.0)
        .count();
    println!("\nB has the lower RMSE than A relief 50 on {b_better} of {pairs} pairs");
    let mut per_scene_diff: Vec<f64> = Vec::new();
    {
        let mut at = 0;
        for st in &stats {
            let p = st["pairs"].as_u64().unwrap_or(0) as usize;
            let mut d: Vec<f64> = (at..at + p)
                .map(|i| per_source[ib][i].2 - per_source[ia][i].2)
                .collect();
            per_scene_diff.push(median(&mut d));
            at += p;
        }
    }
    println!(
        "per scene, the median skill of B minus A 50: {:.3} (median over scenes), B ahead in {} of {} scenes",
        median(&mut per_scene_diff.clone()),
        per_scene_diff.iter().filter(|&&v| v > 0.0).count(),
        per_scene_diff.len()
    );
    // The axes check.
    let col = |k: &str| -> f64 {
        median(
            &mut stats
                .iter()
                .filter_map(|s| s["axes"][k].as_f64())
                .collect::<Vec<_>>(),
        )
    };
    println!(
        "\naxes: median over scenes of the correlation of A and B per component: nx {:.2}, ny {:.2}, nz {:.2}; mean ny of B in the top fifth of the frame {:+.2}, bottom fifth {:+.2} (A: {:+.2}, {:+.2}); share of B pixels with nz > 0: {:.3}",
        col("corr_nx"),
        col("corr_ny"),
        col("corr_nz"),
        col("b_ny_top"),
        col("b_ny_bottom"),
        col("a_ny_top"),
        col("a_ny_bottom"),
        col("b_nz_positive_share")
    );
    let faces_found: usize = stats
        .iter()
        .map(|s| s["faces"].as_u64().unwrap_or(0) as usize)
        .sum();
    let med = |k: &str| {
        median(
            &mut stats
                .iter()
                .filter_map(|s| s[k].as_f64())
                .collect::<Vec<_>>(),
        )
    };
    println!(
        "faces found in the base pictures: {faces_found}; times per picture (median): depth network {:.0} ms, surface from depth {:.0} ms, face prior {:.0} ms, MoGe-2 {:.0} ms",
        med("depth_ms"),
        med("surface_ms"),
        med("face_ms"),
        med("moge_ms")
    );
    fs::write(
        out.join("fit.json"),
        serde_json::to_string_pretty(&json!({"summary": summary, "scenes": stats, "pairs": rows}))?,
    )?;
    let mut csv = String::from(
        "source,rmse_median,rmse_soft20_median,skill_median,skill_p25,skill_p75,share_above_ramp,skill_added_to_ramp_median\n",
    );
    for s in &summary {
        csv += &format!(
            "{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.3},{:.4}\n",
            s["source"].as_str().unwrap_or(""),
            s["rmse_median"].as_f64().unwrap_or(f64::NAN),
            s["rmse_soft20_median"].as_f64().unwrap_or(f64::NAN),
            s["skill_median"].as_f64().unwrap_or(f64::NAN),
            s["skill_p25"].as_f64().unwrap_or(f64::NAN),
            s["skill_p75"].as_f64().unwrap_or(f64::NAN),
            s["share_above_ramp"].as_f64().unwrap_or(f64::NAN),
            s["skill_added_to_ramp_median"].as_f64().unwrap_or(f64::NAN)
        );
    }
    fs::write(out.join("fit_summary.csv"), csv)?;
    Ok(())
}

// -------------------------------------------------------------------------------------------------
// The `sheet` and `index` commands
// -------------------------------------------------------------------------------------------------

/// The 5 x 7 bitmap font: seven rows of five bits, high bit on the left (the letters and signs the sheets use).
fn glyph(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '.' => [0, 0, 0, 0, 0, 0x0C, 0x0C],
        ',' => [0, 0, 0, 0, 0x0C, 0x04, 0x08],
        ':' => [0, 0x0C, 0x0C, 0, 0x0C, 0x0C, 0],
        '-' => [0, 0, 0, 0x1F, 0, 0, 0],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '+' => [0, 0x04, 0x04, 0x1F, 0x04, 0x04, 0],
        '=' => [0, 0, 0x1F, 0, 0x1F, 0, 0],
        '_' => [0, 0, 0, 0, 0, 0, 0x1F],
        _ => [0; 7],
    }
}

fn draw_text(
    canvas: &mut [u8],
    cw: usize,
    x: usize,
    y: usize,
    text: &str,
    scale: usize,
    color: [u8; 3],
) {
    let ch = canvas.len() / 3 / cw;
    for (i, c) in text.chars().enumerate() {
        for (row, bits) in glyph(c).iter().enumerate() {
            for col in 0..5 {
                if bits & (0x10 >> col) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let (px, py) = (x + (i * 6 + col) * scale + sx, y + row * scale + sy);
                            if px < cw && py < ch {
                                canvas[(py * cw + px) * 3..(py * cw + px) * 3 + 3]
                                    .copy_from_slice(&color);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// A tile, `w x h` RGB, resampled from a picture of another size (area averaging for a reduction, bilinear otherwise).
fn tile_of(rgb: &[u8], sw: usize, sh: usize, tw: usize, th: usize) -> Vec<u8> {
    let mut out = vec![0u8; tw * th * 3];
    for y in 0..th {
        let (y0, y1) = (
            y * sh / th,
            ((y + 1) * sh / th).max(y * sh / th + 1).min(sh),
        );
        for x in 0..tw {
            let (x0, x1) = (
                x * sw / tw,
                ((x + 1) * sw / tw).max(x * sw / tw + 1).min(sw),
            );
            let mut s = [0u32; 3];
            for yy in y0..y1 {
                for xx in x0..x1 {
                    for c in 0..3 {
                        s[c] += u32::from(rgb[(yy * sw + xx) * 3 + c]);
                    }
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as u32;
            for c in 0..3 {
                out[(y * tw + x) * 3 + c] = (s[c] / n) as u8;
            }
        }
    }
    out
}

/// The surface map, colours `(n + 1) / 2`: x to red, y (down) to green, z (toward the camera) to blue.
fn map_rgb(s: &Surface) -> Vec<u8> {
    (0..s.w * s.h)
        .flat_map(|i| {
            [s.nx[i], s.ny[i], s.nz[i]]
                .map(|v| (((v + 1.0) / 2.0).clamp(0.0, 1.0) * 255.0).round() as u8)
        })
        .collect()
}

/// The angle between two surfaces in degrees as a grey picture (white = 60 degrees or more).
fn angle_rgb(a: &Surface, b: &Surface) -> (Vec<u8>, f64) {
    let mut angles: Vec<f64> = Vec::with_capacity(a.w * a.h);
    let rgb = (0..a.w * a.h)
        .flat_map(|i| {
            let d = f64::from(a.nx[i] * b.nx[i] + a.ny[i] * b.ny[i] + a.nz[i] * b.nz[i])
                .clamp(-1.0, 1.0);
            let deg = d.acos().to_degrees();
            angles.push(deg);
            let g = (deg / 60.0).clamp(0.0, 1.0);
            let v = srgb_encode8(g as f32);
            [v, v, v]
        })
        .collect();
    (rgb, median(&mut angles))
}

/// Writes the tile as `OUT/tiles/NAME/K.jpg` with its label and note drawn in a band above it.
fn save_tile(
    out: &Path,
    name: &str,
    k: &str,
    rgb: &[u8],
    w: usize,
    h: usize,
    label: &str,
    note: &str,
) -> Fallible<()> {
    const BAND: usize = 36;
    let mut canvas = vec![24u8; w * (h + BAND) * 3];
    draw_text(&mut canvas, w, 6, 4, label, 2, [255, 255, 255]);
    draw_text(&mut canvas, w, 6, 22, note, 1, [210, 210, 120]);
    canvas[BAND * w * 3..].copy_from_slice(rgb);
    write_jpeg(
        &out.join("tiles").join(name).join(format!("{k}.jpg")),
        w,
        h + BAND,
        &canvas,
        92,
    )
}

fn cmd_sheet(args: &Args) -> Fallible<()> {
    let photos = args.path("photos")?;
    let moge = args.path("moge")?;
    let out = args.path("out")?;
    let data = args.data();
    let only = args.list("only");
    let depth = DepthAnything::load_bundled(&data)?;
    let faces = FaceTools::load(&data)?;
    let mut files: Vec<PathBuf> = fs::read_dir(&photos)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png"))
        })
        .collect();
    files.sort();
    let lv = light_dir(-45.0, 40.0);
    let mut report: Vec<Value> = Vec::new();
    for path in files {
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("?")
            .to_owned();
        if only.as_ref().is_some_and(|o| !o.contains(&name)) {
            continue;
        }
        let pic = read_pic(&path)?;
        let (ww, wh) = fit_size(pic.w, pic.h, WORK_LONG);
        let lin = lin_resized(&pic, ww, wh);
        let guide = guide_of(&lin);
        let (grid, depth_ms) = run_depth(&depth, &pic)?;
        let t = Instant::now();
        let a_raw = a_planes(&grid, 50.0, ww, wh);
        let a = finish(&a_raw, &guide, ww, wh, true);
        let surf_ms = t.elapsed().as_secs_f64() * 1000.0;
        let fp = face_prior(&faces, &pic, &lin)?;
        let t = Instant::now();
        let af = finish(&with_faces(&a_raw, &fp), &guide, ww, wh, true);
        let face_blend_ms = t.elapsed().as_secs_f64() * 1000.0;
        let (shape, bn) = read_npy(&moge.join(format!("{name}.normal.npy")))?;
        let (_, bm) = read_npy(&moge.join(format!("{name}.mask.npy")))?;
        let b_ms = fs::read_to_string(moge.join(format!("{name}.time.json")))
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .and_then(|v| v["ms"].as_f64())
            .unwrap_or(f64::NAN);
        let b = finish(
            &b_planes(&bn, Some(&bm), shape[1], shape[0], ww, wh),
            &guide,
            ww,
            wh,
            true,
        );
        // Where a face is found: the median angle of A, A with the prior, and B against the mesh on the skin.
        let mut face_angles = json!(null);
        if fp.faces > 0 {
            let angle_vs_mesh = |s: &Surface| -> f64 {
                let mut v: Vec<f64> = (0..ww * wh)
                    .filter(|&i| fp.weight[i] > 0.4)
                    .map(|i| {
                        f64::from(s.nx[i])
                            .mul_add(
                                fp.nx[i],
                                f64::from(s.ny[i]).mul_add(fp.ny[i], f64::from(s.nz[i]) * fp.nz[i]),
                            )
                            .clamp(-1.0, 1.0)
                            .acos()
                            .to_degrees()
                    })
                    .collect();
                median(&mut v)
            };
            face_angles = json!({"a_vs_mesh_deg": angle_vs_mesh(&a), "a_face_vs_mesh_deg": angle_vs_mesh(&af), "b_vs_mesh_deg": angle_vs_mesh(&b),
                "skin_px": (0..ww * wh).filter(|&i| fp.weight[i] > 0.4).count()});
        }
        let (diff, med_angle) = angle_rgb(&a, &b);
        let tw = 600;
        let th = (tw * wh).div_ceil(ww);
        let tile = |rgb: &[u8]| tile_of(rgb, ww, wh, tw, th);
        let photo8: Vec<u8> = lin
            .px
            .iter()
            .flat_map(|p| [srgb_encode8(p[0]), srgb_encode8(p[1]), srgb_encode8(p[2])])
            .collect();
        let wlap = 0.2;
        let (la, laf, lb) = (
            light_map(&a, lv, wlap),
            light_map(&af, lv, wlap),
            light_map(&b, lv, wlap),
        );
        let faces_note = format!("{} FACE(S) FOUND", fp.faces);
        save_tile(
            &out,
            &name,
            "0",
            &tile(&photo8),
            tw,
            th,
            "PHOTO",
            &format!("{name} {faces_note}"),
        )?;
        save_tile(
            &out,
            &name,
            "1",
            &tile(&map_rgb(&a)),
            tw,
            th,
            "A: DEPTH SLOPES, RELIEF 50",
            &format!("DEPTH {depth_ms:.0} MS + SURFACE {surf_ms:.0} MS"),
        )?;
        save_tile(
            &out,
            &name,
            "2",
            &tile(&map_rgb(&af)),
            tw,
            th,
            "A + FACE PRIOR",
            &format!("+ FACES {:.0} MS", fp.ms + face_blend_ms),
        )?;
        save_tile(
            &out,
            &name,
            "3",
            &tile(&map_rgb(&b)),
            tw,
            th,
            "B: MOGE-2 VIT-S NORMAL",
            &format!("PYTORCH CPU {b_ms:.0} MS"),
        )?;
        save_tile(
            &out,
            &name,
            "4",
            &tile(&diff),
            tw,
            th,
            "ANGLE A VS B (WHITE = 60 DEG)",
            &format!("MEDIAN {med_angle:.0} DEG"),
        )?;
        save_tile(
            &out,
            &name,
            "5",
            &tile(&lit_rgb(&lin, &la, 1.0)),
            tw,
            th,
            "LIT BY A",
            "DIRECTIONAL UPPER LEFT, +1 EV",
        )?;
        save_tile(
            &out,
            &name,
            "6",
            &tile(&lit_rgb(&lin, &laf, 1.0)),
            tw,
            th,
            "LIT BY A + FACE PRIOR",
            "DIRECTIONAL UPPER LEFT, +1 EV",
        )?;
        save_tile(
            &out,
            &name,
            "7",
            &tile(&lit_rgb(&lin, &lb, 1.0)),
            tw,
            th,
            "LIT BY B",
            "DIRECTIONAL UPPER LEFT, +1 EV",
        )?;
        // The sheet: four columns of 600 px (2400 px wide), two rows.
        let band = 36;
        let (cw, ch) = (tw, th + band);
        let sheet_w = 4 * cw;
        let mut sheet = vec![24u8; sheet_w * 2 * ch * 3];
        for (k, (r, c)) in [
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 0),
            (1, 1),
            (1, 2),
            (1, 3),
        ]
        .iter()
        .enumerate()
        {
            let t = read_pic(&out.join("tiles").join(&name).join(format!("{k}.jpg")))?;
            for y in 0..ch {
                let dst = ((r * ch + y) * sheet_w + c * cw) * 3;
                sheet[dst..dst + cw * 3].copy_from_slice(&t.rgb[y * cw * 3..(y + 1) * cw * 3]);
            }
        }
        write_jpeg(
            &out.join(format!("{name}.jpg")),
            sheet_w,
            2 * ch,
            &sheet,
            90,
        )?;
        println!(
            "{name}: {}x{}  A depth {depth_ms:.0} ms + surface {surf_ms:.0} ms; face prior {:.0} ms ({} faces); B {b_ms:.0} ms; median angle A-B {med_angle:.1} deg; {face_angles}",
            pic.w,
            pic.h,
            fp.ms + face_blend_ms,
            fp.faces
        );
        report.push(json!({"photo": name, "size": [pic.w, pic.h], "depth_ms": depth_ms, "surface_ms": surf_ms, "face_ms": fp.ms + face_blend_ms,
            "faces": fp.faces, "moge_ms": b_ms, "median_angle_a_b_deg": med_angle, "face_angles": face_angles}));
    }
    fs::write(
        out.join("sheets.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    Ok(())
}

/// One index JPEG from the saved tiles: for each photo, a row of [photo, A map, B map, lit by A (+ face), lit by B].
fn cmd_index(args: &Args) -> Fallible<()> {
    let out = args.path("out")?;
    let rows = args.list("rows").ok_or("--rows is required")?;
    let tw = 480;
    let mut sheet: Vec<u8> = Vec::new();
    let mut sheet_h = 0;
    let which: [&str; 5] = ["0", "1", "3", "6", "7"];
    for name in &rows {
        let mut row_h = 0;
        let mut tiles: Vec<(Vec<u8>, usize, usize)> = Vec::new();
        for k in which {
            let t = read_pic(&out.join("tiles").join(name).join(format!("{k}.jpg")))?;
            let th = (tw * t.h).div_ceil(t.w);
            row_h = row_h.max(th);
            tiles.push((tile_of(&t.rgb, t.w, t.h, tw, th), tw, th));
        }
        let mut row = vec![24u8; 5 * tw * row_h * 3];
        for (c, (rgb, w, h)) in tiles.iter().enumerate() {
            for y in 0..*h {
                let dst = (y * 5 * tw + c * tw) * 3;
                row[dst..dst + w * 3].copy_from_slice(&rgb[y * w * 3..(y + 1) * w * 3]);
            }
        }
        sheet.extend_from_slice(&row);
        sheet_h += row_h;
    }
    write_jpeg(&out.join("index.jpg"), 5 * tw, sheet_h, &sheet, 90)?;
    println!("{}", out.join("index.jpg").display());
    Ok(())
}

fn main() {
    let r = parse_args().and_then(|a| match a.cmd.as_str() {
        "bases" => cmd_bases(&a),
        "fit" => cmd_fit(&a),
        "sheet" => cmd_sheet(&a),
        "index" => cmd_index(&a),
        other => Err(format!("unknown command {other}").into()),
    });
    if let Err(e) = r {
        eprintln!("relight_bench: {e}");
        std::process::exit(1);
    }
}
