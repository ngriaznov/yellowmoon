//! Object-mask quality against ground truth (OM-01). Measures how close SAM 2.1's Object masks come to hand-labelled object
//! boundaries, for the product's own path and for the prototypes of `ym_ml::sam2::zoom`. It ships nothing and holds no data:
//! the pictures and their masks are read from a folder named on the command line.
//!
//! ```text
//! cargo run --release -p ym-ml --example object_bench -- --data DIR [--model-data data] [--sets aim,p3m,hrsod]
//!     [--stride 1] [--limit 40] [--eval-long 2000] [--s0-hi 2048] [--threads N] [--csv out.csv] [--variants base,zm]
//! ```
//!
//! `DIR/<set>/<id>.jpg|png` is a picture and `DIR/<set>/<id>_gt.png` its object (white, 8 bits); an optional
//! `DIR/<set>/<set>_manifest.json` (a list of `{"id", "category"}`) names each picture's category (`portrait` counts as people,
//! as does a set called `p3m`). Public matting and segmentation sets such as AIM-500, P3M-500-NP and HRSOD fit; their
//! licences may be research-only, so keep them out of the repository.
//!
//! For each object the tool prompts the model the way a person or an agent does and rasterises every row the way the
//! product does (`ym_color::mask_raster::RasterRow`: resample to the output, guided filter on the picture's luma, u16 codes):
//!
//! * `A`  a box (the object's bounding box plus 3 % of its longer side),
//! * `B3` the box and 3 positive points in one row, `B7` the box and 7,
//! * `D7` 7 positive points and no box,
//! * `C`  two rows, `A` and `D7`, combined with the screen rule (what an agent did with a box row and a points row).
//!
//! The variant `product` takes the mask the product takes (`Sam2::decode_object`, OM-02); it must equal `c_stable` on a row of
//! two points or more and no box (D7) and `base` on every row with a box (A, B3, B7).
//!
//! Points sit at interior maxima of the object's distance transform, spread out (the point that maximises the smaller of its
//! distance to the edge and to the points already taken). Everything is deterministic.
//!
//! Metrics at the evaluation size (the picture's own size, or `--eval-long` on the long edge when larger), with Refine edges 0.5,
//! Grow 0 and Feather 0: IoU, boundary F-score at a tolerance of 0.3 % and of 1 % of the image diagonal, and the IoU inside
//! a band of 1 % of the diagonal around the true edge ("band IoU": how well the edge itself is placed).
//!
//! `--guide pipeline` (the default) makes the guided filter's guide the way the pipeline does, as far as an sRGB picture
//! allows ([`guide_pipeline`]: the LogC4 code of the picture's luminance); `--guide srgb` is the first bench's plain sRGB
//! luma. `--ids FILE` runs the pictures named in it (`set/id` per line), `--overlay-dir DIR` writes an outline overlay of every
//! row and variant it scores (truth green, prediction red).
//!
//! Limits: the guide is derived from an 8-bit display-rendered picture, so it is the pipeline's curve on a JPEG's tones, not
//! on a demosaiced raw with Auto's exposure; the pictures come from the folder's size, so a crop of a 1920 px picture is
//! interpolated where a 6000 px raw would add detail.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use ym_color::mask::PhotoFrame;
use ym_color::mask_raster::{
    Area, Guided, PlaneJob, RasterRow, RasterSource, RasterSteps, SourcePlane, guided, quantise,
};
use ym_ml::model::sha256_hex;
use ym_ml::sam2::zoom::{
    CandidatePolicy, CropRect, Outside, choose_candidate, crop_rgb8, mask_extent, remap_prompt,
    s0_from_logits, union_extent,
};
use ym_ml::sam2::{Decoded, Features, Picture, Prompt, Sam2, SoftMask, soft_mask};

// -------------------------------------------------------------------------------------------------
// Pictures
// -------------------------------------------------------------------------------------------------

fn load_rgb(path: &Path) -> (usize, usize, Vec<u8>) {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    if ext.eq_ignore_ascii_case("png") {
        let mut dec = png::Decoder::new(BufReader::new(File::open(path).expect("open picture")));
        dec.set_transformations(png::Transformations::EXPAND);
        let mut r = dec.read_info().expect("png header");
        let mut buf = vec![0; r.output_buffer_size().expect("png size")];
        let info = r.next_frame(&mut buf).expect("png frame");
        let (w, h) = (info.width as usize, info.height as usize);
        let ch = info.color_type.samples();
        let px = &buf[..info.buffer_size()];
        let rgb = match info.color_type {
            png::ColorType::Rgb => px.to_vec(),
            png::ColorType::Rgba => px.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect(),
            png::ColorType::Grayscale => px.iter().flat_map(|&g| [g, g, g]).collect(),
            png::ColorType::GrayscaleAlpha => {
                px.chunks(2).flat_map(|p| [p[0], p[0], p[0]]).collect()
            }
            png::ColorType::Indexed => unreachable!("expanded"),
        };
        assert_eq!(ch * w * h, px.len());
        (w, h, rgb)
    } else {
        let bytes = std::fs::read(path).expect("read picture");
        let mut d = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(bytes));
        let rgb = d.decode().expect("decode jpeg");
        let info = d.info().expect("jpeg header");
        (usize::from(info.width), usize::from(info.height), rgb)
    }
}

/// How the guide of the guided filter is made from the picture's sRGB codes.
#[derive(Clone, Copy, PartialEq)]
enum GuideKind {
    /// The pipeline's own guide, as close as an sRGB picture allows (`guide_pipeline`).
    Pipeline,
    /// The first bench's guide: the sRGB luma code, `0.2126 R + 0.7152 G + 0.0722 B` of the encoded values, over 255.
    Srgb,
}

/// The guide of Refine edges the way the pipeline makes it (`ColorChain::guide_pixel`, `docs/algorithms/06` section 5.1):
/// `encode(Y(lin))` of the linear AWG4 values C7 made, held to [0, 1], with `encode` the LogC4 curve.
///
/// A picture that is already sRGB is turned into those values by decoding each channel with the sRGB curve to linear
/// Rec.709. Rec.709 and AWG4 share the D65 white, so the luminance `Y` of the pixel is the same number in both
/// (`0.2126 R + 0.7152 G + 0.0722 B` of the linear Rec.709 values) and no matrix is needed. What is not the same as in the
/// pipeline: (1) a raw photo's exposure comes from Auto, here linear 1.0 stays linear 1.0, so an sRGB picture's mid grey
/// (code 118) lands near LogC4 0.28 as Auto's target does but a dark or a bright picture sits where its codes put it;
/// (2) C7's highlight range and low-light toe are skipped (they act on the top stops and are an expansion of a few
/// percent below the knee); (3) the picture is the 8-bit, display-rendered JPEG, whose own tone curve and noise differ from
/// the demosaiced raw. The curve is what matters for the filter (`eps` is a variance of the guide, and LogC4 lifts the
/// shadows and squeezes the highlights against sRGB luma), and that part is the pipeline's own code.
fn guide_pipeline(rgb: &[u8]) -> Vec<f64> {
    let lin: Vec<f64> = (0..=255u32)
        .map(|c| {
            let v = f64::from(c) / 255.0;
            if v <= 0.040_45 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        })
        .collect();
    rgb.chunks(3)
        .map(|p| {
            let y = 0.2126 * lin[usize::from(p[0])]
                + 0.7152 * lin[usize::from(p[1])]
                + 0.0722 * lin[usize::from(p[2])];
            ym_color::logc::logc4_encode(y).clamp(0.0, 1.0)
        })
        .collect()
}

/// The first bench's guide, kept to repeat it.
fn guide_srgb(rgb: &[u8]) -> Vec<f64> {
    rgb.chunks(3)
        .map(|p| {
            (0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])) / 255.0
        })
        .collect()
}

/// An overlay of a prediction on its picture: the truth's outline in green, the prediction's in red (yellow where both).
fn write_overlay(path: &Path, rgb: &[u8], pred: &[bool], t: &Truth) {
    let pb = boundary(pred, t.w, t.h);
    let mut out = rgb.to_vec();
    for i in 0..t.w * t.h {
        let (g, r) = (t.edge[i], pb[i]);
        let c = match (g, r) {
            (true, true) => [255, 255, 0],
            (true, false) => [0, 255, 0],
            (false, true) => [255, 0, 0],
            _ => continue,
        };
        out[i * 3..i * 3 + 3].copy_from_slice(&c);
    }
    let file = File::create(path).expect("create overlay");
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), t.w as u32, t.h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()
        .expect("png header")
        .write_image_data(&out)
        .expect("png data");
}

/// Per output index along one axis: the first source index and the area-coverage weights.
fn area_axis(n_src: usize, n_dst: usize) -> Vec<(usize, Vec<f32>)> {
    let s = n_src as f64 / n_dst as f64;
    (0..n_dst)
        .map(|o| {
            let (a, b) = (o as f64 * s, (o as f64 + 1.0) * s);
            let i0 = a.floor() as usize;
            let i1 = (b.ceil() as usize).min(n_src);
            let w: Vec<f32> = (i0..i1)
                .map(|i| ((b.min(i as f64 + 1.0) - a.max(i as f64)).max(0.0) / s) as f32)
                .collect();
            (i0, w)
        })
        .collect()
}

/// Area-average resize of `ch`-channel 8-bit data to `(nw, nh)`; a size that is not smaller is returned as it is.
fn resize_area(src: &[u8], w: usize, h: usize, ch: usize, nw: usize, nh: usize) -> Vec<u8> {
    if nw >= w && nh >= h {
        return src.to_vec();
    }
    let (ax, ay) = (area_axis(w, nw), area_axis(h, nh));
    let mut tmp = vec![0.0f32; nw * h * ch];
    tmp.par_chunks_mut(nw * ch)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, (i0, wt)) in ax.iter().enumerate() {
                for c in 0..ch {
                    let mut s = 0.0;
                    for (k, wk) in wt.iter().enumerate() {
                        s += wk * f32::from(src[(y * w + i0 + k) * ch + c]);
                    }
                    row[x * ch + c] = s;
                }
            }
        });
    let mut out = vec![0u8; nw * nh * ch];
    out.par_chunks_mut(nw * ch)
        .enumerate()
        .for_each(|(y, row)| {
            let (j0, wt) = &ay[y];
            for x in 0..nw * ch {
                let mut s = 0.0;
                for (k, wk) in wt.iter().enumerate() {
                    s += wk * tmp[(j0 + k) * nw * ch + x];
                }
                row[x] = s.round().clamp(0.0, 255.0) as u8;
            }
        });
    out
}

fn dims_for_long(w: usize, h: usize, long: usize) -> (usize, usize) {
    let m = w.max(h);
    if m <= long {
        return (w, h);
    }
    let f = long as f64 / m as f64;
    (
        ((w as f64 * f).round() as usize).max(1),
        ((h as f64 * f).round() as usize).max(1),
    )
}

// -------------------------------------------------------------------------------------------------
// Distances and metrics
// -------------------------------------------------------------------------------------------------

/// Distance (in pixels) from every pixel to the nearest pixel of `set` (exact, Felzenszwalb and Huttenlocher); a very large
/// number everywhere when `set` is empty.
fn dist_to_set(set: &[bool], w: usize, h: usize) -> Vec<f32> {
    const INF: f64 = 1e18;
    fn pass(f: &[f64], d: &mut [f64], v: &mut [usize], z: &mut [f64]) {
        let n = f.len();
        let mut k = 0usize;
        v[0] = 0;
        z[0] = -INF;
        z[1] = INF;
        for q in 1..n {
            loop {
                let p = v[k];
                let s = ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64))
                    / (2.0 * q as f64 - 2.0 * p as f64);
                if s <= z[k] && k > 0 {
                    k -= 1;
                } else {
                    if s <= z[k] {
                        // k == 0: replace the first parabola.
                        v[0] = q;
                        z[0] = -INF;
                        z[1] = INF;
                    } else {
                        k += 1;
                        v[k] = q;
                        z[k] = s;
                        z[k + 1] = INF;
                    }
                    break;
                }
            }
        }
        let mut k = 0usize;
        for (q, out) in d.iter_mut().enumerate() {
            while z[k + 1] < q as f64 {
                k += 1;
            }
            let p = v[k];
            *out = (q as f64 - p as f64).powi(2) + f[p];
        }
    }
    let mut g: Vec<f64> = set.iter().map(|&b| if b { 0.0 } else { INF }).collect();
    // Columns.
    let cols: Vec<Vec<f64>> = (0..w)
        .into_par_iter()
        .map(|x| {
            let f: Vec<f64> = (0..h).map(|y| g[y * w + x]).collect();
            let mut d = vec![0.0; h];
            pass(&f, &mut d, &mut vec![0; h + 1], &mut vec![0.0; h + 2]);
            d
        })
        .collect();
    for (x, col) in cols.iter().enumerate() {
        for (y, v) in col.iter().enumerate() {
            g[y * w + x] = *v;
        }
    }
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let f = &g[y * w..(y + 1) * w];
        let mut d = vec![0.0; w];
        pass(f, &mut d, &mut vec![0; w + 1], &mut vec![0.0; w + 2]);
        for (o, v) in row.iter_mut().zip(&d) {
            *o = v.sqrt().min(1e9) as f32;
        }
    });
    out
}

/// The pixels of a mask that touch a pixel outside it (4-neighbours; the picture's border is not an edge).
fn boundary(m: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut b = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            if !m[y * w + x] {
                continue;
            }
            let nb = [
                (x > 0).then(|| m[y * w + x - 1]),
                (x + 1 < w).then(|| m[y * w + x + 1]),
                (y > 0).then(|| m[(y - 1) * w + x]),
                (y + 1 < h).then(|| m[(y + 1) * w + x]),
            ];
            b[y * w + x] = nb.contains(&Some(false));
        }
    }
    b
}

/// What is known about an object's true mask, found once.
struct Truth {
    w: usize,
    h: usize,
    mask: Vec<bool>,
    edge: Vec<bool>,
    /// Distance to the true edge.
    dist: Vec<f32>,
    diag: f64,
}

impl Truth {
    fn new(mask: Vec<bool>, w: usize, h: usize) -> Self {
        let edge = boundary(&mask, w, h);
        let dist = dist_to_set(&edge, w, h);
        Self {
            w,
            h,
            mask,
            edge,
            dist,
            diag: ((w * w + h * h) as f64).sqrt(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Scores {
    iou: f64,
    f03: f64,
    f1: f64,
    band: f64,
    /// Boundary F-score at 0.1 % of the diagonal.
    f01: f64,
    /// IoU inside a band of 0.3 % of the diagonal around the true edge.
    band03: f64,
}

fn score(pred: &[bool], t: &Truth) -> Scores {
    let (mut inter, mut union) = (0usize, 0usize);
    let (mut bi, mut bu, mut ci, mut cu) = (0usize, 0usize, 0usize, 0usize);
    let band_px = 0.01 * t.diag;
    let band03_px = 0.003 * t.diag;
    for (i, (&p, &g)) in pred.iter().zip(&t.mask).enumerate() {
        inter += usize::from(p && g);
        union += usize::from(p || g);
        if f64::from(t.dist[i]) <= band03_px {
            ci += usize::from(p && g);
            cu += usize::from(p || g);
        }
        if f64::from(t.dist[i]) <= band_px {
            bi += usize::from(p && g);
            bu += usize::from(p || g);
        }
    }
    let pb = boundary(pred, t.w, t.h);
    let dp = dist_to_set(&pb, t.w, t.h);
    let f_at = |tol: f64| {
        let (np, ng) = (
            pb.iter().filter(|&&b| b).count(),
            t.edge.iter().filter(|&&b| b).count(),
        );
        if np == 0 && ng == 0 {
            return 1.0;
        }
        if np == 0 || ng == 0 {
            return 0.0;
        }
        let good_p = (0..pb.len())
            .filter(|&i| pb[i] && f64::from(t.dist[i]) <= tol)
            .count();
        let good_g = (0..pb.len())
            .filter(|&i| t.edge[i] && f64::from(dp[i]) <= tol)
            .count();
        let (p, r) = (good_p as f64 / np as f64, good_g as f64 / ng as f64);
        if p + r == 0.0 {
            0.0
        } else {
            2.0 * p * r / (p + r)
        }
    };
    Scores {
        iou: if union == 0 {
            1.0
        } else {
            inter as f64 / union as f64
        },
        f03: f_at(0.003 * t.diag),
        f1: f_at(0.01 * t.diag),
        band: if bu == 0 { 1.0 } else { bi as f64 / bu as f64 },
        f01: f_at(0.001 * t.diag),
        band03: if cu == 0 { 1.0 } else { ci as f64 / cu as f64 },
    }
}

// -------------------------------------------------------------------------------------------------
// Prompts
// -------------------------------------------------------------------------------------------------

/// `k` points in the object, spread out, as fractions of the picture. Found on a copy of the object at 256 px on the long
/// edge: the first point is the distance transform's maximum, each next one maximises the smaller of its distance to the edge
/// and to the points taken (first in raster order on a tie).
fn pick_points(mask: &[bool], w: usize, h: usize, k: usize) -> Vec<(f32, f32)> {
    let (gw, gh) = dims_for_long(w, h, 256);
    let small: Vec<bool> = {
        let g: Vec<u8> = mask.iter().map(|&b| if b { 255 } else { 0 }).collect();
        resize_area(&g, w, h, 1, gw, gh)
            .iter()
            .map(|&v| v >= 128)
            .collect()
    };
    let outside: Vec<bool> = small.iter().map(|&b| !b).collect();
    let dt = dist_to_set(&outside, gw, gh);
    let mut taken: Vec<(usize, usize)> = Vec::new();
    for _ in 0..k {
        let mut best = (-1.0f32, 0usize);
        for i in 0..gw * gh {
            if !small[i] || dt[i] < 1.0 {
                continue;
            }
            let (x, y) = ((i % gw) as f32, (i / gw) as f32);
            let mut s = dt[i];
            for &(tx, ty) in &taken {
                s = s.min(((x - tx as f32).powi(2) + (y - ty as f32).powi(2)).sqrt());
            }
            if s > best.0 {
                best = (s, i);
            }
        }
        if best.0 < 0.0 {
            break;
        }
        taken.push((best.1 % gw, best.1 / gw));
    }
    taken
        .iter()
        .map(|&(x, y)| ((x as f32 + 0.5) / gw as f32, (y as f32 + 0.5) / gh as f32))
        .collect()
}

// -------------------------------------------------------------------------------------------------
// Variants
// -------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Zoom {
    No,
    /// The crop of the prompt's box (the first pass's mask for a row without a box).
    BoxCrop,
    /// The crop of the first pass's mask joined with the box.
    MaskCrop,
}

#[derive(Clone, Copy)]
struct Variant {
    name: &'static str,
    policy: CandidatePolicy,
    /// `S0` long edge: 1024 with the sigmoid first is today's.
    logit: bool,
    hi: bool,
    zoom: Zoom,
    outside: Outside,
    refine: f64,
    eps_scale: f64,
    radius_scale: f64,
    /// The mask the product takes (`Sam2::decode_object`, OM-02) instead of a policy of this tool.
    product: bool,
}

const FP: Outside = Outside::FirstPass { blend: 0.05 };

fn variants() -> Vec<Variant> {
    use CandidatePolicy::{BestIou, BestMultiIou, Current, StableBestIou};
    let b = Variant {
        name: "base",
        policy: Current,
        logit: false,
        hi: false,
        zoom: Zoom::No,
        outside: FP,
        refine: 0.5,
        eps_scale: 1.0,
        radius_scale: 1.0,
        product: false,
    };
    let v = |name, f: &dyn Fn(Variant) -> Variant| f(Variant { name, ..b });
    vec![
        b,
        v("c_iou", &|x| Variant {
            policy: BestIou,
            ..x
        }),
        v("c_multi", &|x| Variant {
            policy: BestMultiIou,
            ..x
        }),
        v("product", &|x| Variant { product: true, ..x }),
        v("c_stable", &|x| Variant {
            policy: StableBestIou,
            ..x
        }),
        v("d", &|x| Variant { logit: true, ..x }),
        v("d_hi", &|x| Variant {
            logit: true,
            hi: true,
            ..x
        }),
        v("dc_iou", &|x| Variant {
            logit: true,
            hi: true,
            policy: BestIou,
            ..x
        }),
        v("dc_stable", &|x| Variant {
            logit: true,
            hi: true,
            policy: StableBestIou,
            ..x
        }),
        v("zm", &|x| Variant {
            logit: true,
            hi: true,
            zoom: Zoom::MaskCrop,
            ..x
        }),
        v("zm_zero", &|x| Variant {
            logit: true,
            hi: true,
            zoom: Zoom::MaskCrop,
            outside: Outside::Zero,
            ..x
        }),
        v("zb", &|x| Variant {
            logit: true,
            hi: true,
            zoom: Zoom::BoxCrop,
            ..x
        }),
        v("zm_iou", &|x| Variant {
            logit: true,
            hi: true,
            zoom: Zoom::MaskCrop,
            policy: BestIou,
            ..x
        }),
        v("zm_stable", &|x| Variant {
            logit: true,
            hi: true,
            zoom: Zoom::MaskCrop,
            policy: StableBestIou,
            ..x
        }),
        v("base_r0", &|x| Variant { refine: 0.0, ..x }),
        v("base_r1", &|x| Variant { refine: 1.0, ..x }),
        v("base_r.6", &|x| Variant { refine: 0.6, ..x }),
        v("base_r.7", &|x| Variant { refine: 0.7, ..x }),
        v("base_r.85", &|x| Variant { refine: 0.85, ..x }),
        v("base_eps.1", &|x| Variant {
            eps_scale: 0.1,
            ..x
        }),
        v("zm_r0", &|x| Variant {
            logit: true,
            hi: true,
            zoom: Zoom::MaskCrop,
            refine: 0.0,
            ..x
        }),
        v("zm_r1", &|x| Variant {
            logit: true,
            hi: true,
            zoom: Zoom::MaskCrop,
            refine: 1.0,
            ..x
        }),
        v("zm_eps.1", &|x| Variant {
            logit: true,
            hi: true,
            zoom: Zoom::MaskCrop,
            eps_scale: 0.1,
            ..x
        }),
        v("zm_rad.5", &|x| Variant {
            logit: true,
            hi: true,
            zoom: Zoom::MaskCrop,
            radius_scale: 0.5,
            ..x
        }),
    ]
}

// -------------------------------------------------------------------------------------------------
// One picture
// -------------------------------------------------------------------------------------------------

struct Row {
    prompt: Prompt,
    first: Decoded,
    /// What the product takes for the prompt (`Sam2::decode_object`).
    object: Decoded,
    /// Crop of the box, of the mask joined with the box.
    crop_box: CropRect,
    crop_mask: CropRect,
}

#[derive(Default)]
struct Timing {
    first_encodes: usize,
    first_secs: f64,
    zoom_encodes: usize,
    zoom_secs: f64,
    decodes: usize,
    decode_secs: f64,
    unique_crops_box: usize,
    unique_crops_mask: usize,
    rows: usize,
}

struct Ctx<'a> {
    model: &'a Sam2,
    e: (usize, usize),
    guide: Vec<f64>,
    s0_hi: usize,
    zoom_features: HashMap<CropRect, Features>,
    zoom_decoded: HashMap<(usize, CropRect), Decoded>,
    timing: Timing,
    rgb: Vec<u8>,
}

impl Ctx<'_> {
    fn zoom_decode(&mut self, ri: usize, row: &Row, rect: CropRect) -> &Decoded {
        if !self.zoom_features.contains_key(&rect) {
            let crop = crop_rgb8(&self.rgb, self.e.0, self.e.1, &rect);
            let pic = Picture::new(rect.w, rect.h, &crop).expect("crop picture");
            let t = Instant::now();
            let f = self.model.encode(&pic).expect("encode crop");
            self.timing.zoom_secs += t.elapsed().as_secs_f64();
            self.timing.zoom_encodes += 1;
            self.zoom_features.insert(rect, f);
        }
        let key = (ri, rect);
        if !self.zoom_decoded.contains_key(&key) {
            let p = remap_prompt(&row.prompt, self.e, &rect);
            let t = Instant::now();
            let d = self
                .model
                .decode_candidates(&self.zoom_features[&rect], &p)
                .expect("decode crop");
            self.timing.decode_secs += t.elapsed().as_secs_f64();
            self.timing.decodes += 1;
            self.zoom_decoded.insert(key, d);
        }
        &self.zoom_decoded[&key]
    }

    /// `S0` of a row for a variant, and the share of the picture the crop covers (1 without a zoom).
    fn s0(&mut self, ri: usize, row: &Row, v: &Variant) -> (SoftMask, f64) {
        let first = if v.product {
            row.object.low_res_logits().to_vec()
        } else {
            row.first
                .candidate_logits(choose_candidate(&row.first, v.policy))
                .to_vec()
        };
        let long = if v.hi { self.s0_hi } else { 1024 };
        if v.zoom == Zoom::No {
            let s0 = if v.logit {
                s0_from_logits(&first, None, self.e, long, Outside::Zero)
            } else {
                soft_mask(&first, self.e.0, self.e.1)
            };
            return (s0, 1.0);
        }
        let rect = if v.zoom == Zoom::BoxCrop {
            row.crop_box
        } else {
            row.crop_mask
        };
        let share = rect.area_share(self.e);
        let zl = {
            let d = self.zoom_decode(ri, row, rect);
            d.candidate_logits(choose_candidate(d, v.policy)).to_vec()
        };
        (
            s0_from_logits(&first, Some((&zl, rect)), self.e, long, v.outside),
            share,
        )
    }

    /// The row's plane at the evaluation size (u16 codes), through the product's raster steps.
    fn plane(&self, s0: &SoftMask, v: &Variant) -> Vec<u16> {
        let (w, h) = self.e;
        let long = w.max(h) as f64;
        let src = SourcePlane {
            key: 0,
            width: s0.width,
            height: s0.height,
            data: s0.data.iter().map(|&x| quantise(f64::from(x))).collect(),
        };
        let custom = v.eps_scale != 1.0 || v.radius_scale != 1.0;
        let row = RasterRow {
            source: RasterSource::Plane(Arc::new(src)),
            grow: 0.0,
            feather: 0.0,
            refine: if custom { 0.0 } else { v.refine },
        };
        let area = Area::whole(w, h);
        let position = move |x: usize, y: usize| {
            Some([(x as f64 + 0.5) / w as f64, (y as f64 + 0.5) / h as f64])
        };
        let job = PlaneJob {
            photo: PhotoFrame::new(w as f64, h as f64, 1.0),
            grown: area,
            frame: area,
            window: area,
            position: &position,
            guide: Some(&self.guide),
        };
        let plane = row.plane(&job);
        if !custom {
            return plane;
        }
        // The guided filter with another eps or radius, on the plane the row made without it.
        let base = RasterSteps::of(0.0, 0.0, v.refine, long).guided;
        let Some(g) = base else { return plane };
        let radius = ((g.radius as f64 * v.radius_scale).round() as usize).max(1);
        let step = if radius > 16 { radius.div_ceil(16) } else { 1 };
        let f = Guided {
            radius,
            step,
            samples: ((radius as f64 / step as f64).round() as usize).max(1),
            eps: g.eps * v.eps_scale,
        };
        let p: Vec<f64> = plane.iter().map(|&c| f64::from(c) / 65535.0).collect();
        guided(&p, &self.guide, &area, &area, &f)
            .iter()
            .map(|&x| quantise(x))
            .collect()
    }
}

fn screen(a: &[u16], b: &[u16]) -> Vec<u16> {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let (x, y) = (f64::from(x) / 65535.0, f64::from(y) / 65535.0);
            quantise(1.0 - (1.0 - x) * (1.0 - y))
        })
        .collect()
}

struct Result {
    set: String,
    id: String,
    people: bool,
    share: f64,
    style: &'static str,
    variant: &'static str,
    s: Scores,
    crop_share: f64,
}

// -------------------------------------------------------------------------------------------------
// Main
// -------------------------------------------------------------------------------------------------

struct Item {
    set: String,
    id: String,
    image: PathBuf,
    gt: PathBuf,
    people: bool,
}

fn main() {
    let mut data = PathBuf::new();
    let mut model_data = PathBuf::from("data");
    let mut sets: Vec<String> = Vec::new();
    let (mut stride, mut limit, mut eval_long, mut s0_hi, mut threads) =
        (1usize, usize::MAX, 2000usize, 2048usize, 0usize);
    let mut csv: Option<PathBuf> = None;
    let mut only: Option<Vec<String>> = None;
    let mut guide_kind = GuideKind::Pipeline;
    let mut ids_file: Option<PathBuf> = None;
    let mut overlay_dir: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut next = || args.next().expect("a value");
        match a.as_str() {
            "--data" => data = PathBuf::from(next()),
            "--model-data" => model_data = PathBuf::from(next()),
            "--sets" => sets = next().split(',').map(str::to_owned).collect(),
            "--stride" => stride = next().parse().expect("number"),
            "--limit" => limit = next().parse().expect("number"),
            "--eval-long" => eval_long = next().parse().expect("number"),
            "--s0-hi" => s0_hi = next().parse().expect("number"),
            "--threads" => threads = next().parse().expect("number"),
            "--csv" => csv = Some(PathBuf::from(next())),
            "--guide" => {
                guide_kind = match next().as_str() {
                    "pipeline" => GuideKind::Pipeline,
                    "srgb" => GuideKind::Srgb,
                    other => panic!("--guide pipeline|srgb, not {other}"),
                }
            }
            "--ids" => ids_file = Some(PathBuf::from(next())),
            "--overlay-dir" => overlay_dir = Some(PathBuf::from(next())),
            "--variants" => only = Some(next().split(',').map(str::to_owned).collect()),
            other => panic!("unknown argument {other}"),
        }
    }
    assert!(data.is_dir(), "--data DIR is required");
    if threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .expect("pool");
    }
    if sets.is_empty() {
        let mut v: Vec<String> = std::fs::read_dir(&data)
            .expect("data dir")
            .filter_map(|e| e.ok())
            .filter(|e| e.path().is_dir())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        v.sort();
        sets = v;
    }
    let model = Sam2::load_bundled(&model_data).expect("weights (tools/fetch/sam2.sh)");

    // The selection: sorted, every `stride`-th, at most `limit` per set.
    let mut items = Vec::new();
    for set in &sets {
        let dir = data.join(set);
        let cats: HashMap<String, String> = std::fs::read(dir.join(format!("{set}_manifest.json")))
            .ok()
            .and_then(|b| serde_json::from_slice::<Vec<serde_json::Value>>(&b).ok())
            .map(|v| {
                v.iter()
                    .filter_map(|r| {
                        Some((
                            r["id"].as_str()?.to_owned(),
                            r["category"].as_str()?.to_owned(),
                        ))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let mut ids: Vec<String> = std::fs::read_dir(&dir)
            .expect("set dir")
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                e.file_name()
                    .to_string_lossy()
                    .strip_suffix("_gt.png")
                    .map(str::to_owned)
            })
            .collect();
        ids.sort();
        let wanted: Option<Vec<String>> = ids_file.as_ref().map(|f| {
            std::fs::read_to_string(f)
                .expect("ids file")
                .lines()
                .filter_map(|l| l.trim().strip_prefix(&format!("{set}/")).map(str::to_owned))
                .collect()
        });
        if let Some(w) = &wanted {
            ids.retain(|i| w.contains(i));
        }
        for id in ids.into_iter().step_by(stride).take(limit) {
            let image = ["jpg", "png"]
                .iter()
                .map(|e| dir.join(format!("{id}.{e}")))
                .find(|p| p.exists())
                .expect("picture");
            let people = set == "p3m" || cats.get(&id).is_some_and(|c| c == "portrait");
            items.push(Item {
                set: set.clone(),
                gt: dir.join(format!("{id}_gt.png")),
                id,
                image,
                people,
            });
        }
    }
    println!("selection: {} pictures", items.len());
    for it in &items {
        let (a, b) = (
            std::fs::read(&it.image).expect("read"),
            std::fs::read(&it.gt).expect("read"),
        );
        println!(
            "  {}/{} {} {}",
            it.set,
            it.id,
            &sha256_hex(&a)[..16],
            &sha256_hex(&b)[..16]
        );
    }

    let vs: Vec<Variant> = variants()
        .into_iter()
        .filter(|v| only.as_ref().is_none_or(|o| o.iter().any(|n| n == v.name)))
        .collect();
    let mut results: Vec<Result> = Vec::new();
    let mut timing = Timing::default();
    let t_all = Instant::now();
    for (n, it) in items.iter().enumerate() {
        let (w0, h0, rgb0) = load_rgb(&it.image);
        let (gw0, gh0, gt0) = load_rgb(&it.gt);
        assert_eq!(
            (w0, h0),
            (gw0, gh0),
            "{}: picture and mask differ in size",
            it.id
        );
        let (w, h) = dims_for_long(w0, h0, eval_long);
        let rgb = resize_area(&rgb0, w0, h0, 3, w, h);
        let g0: Vec<u8> = gt0.chunks(3).map(|p| p[0]).collect();
        let truth_mask: Vec<bool> = resize_area(&g0, w0, h0, 1, w, h)
            .iter()
            .map(|&v| v >= 128)
            .collect();
        let area = truth_mask.iter().filter(|&&b| b).count();
        let share = area as f64 / (w * h) as f64;
        if !(0.003..=0.97).contains(&share) {
            println!(
                "skip {} (object covers {:.2} % of the picture)",
                it.id,
                100.0 * share
            );
            continue;
        }
        let truth = Truth::new(truth_mask, w, h);
        // The extent of the object and the prompts.
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
        for y in 0..h {
            for x in 0..w {
                if truth.mask[y * w + x] {
                    (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
                }
            }
        }
        let m = 0.03 * (x1 - x0).max(y1 - y0) as f64;
        let bx = [
            ((x0 as f64 - m) / w as f64).max(0.0) as f32,
            ((y0 as f64 - m) / h as f64).max(0.0) as f32,
            ((x1 as f64 + m) / w as f64).min(1.0) as f32,
            ((y1 as f64 + m) / h as f64).min(1.0) as f32,
        ];
        let pts = pick_points(&truth.mask, w, h, 7);
        let with_pts = |k: usize, boxed: bool| {
            let mut p = if boxed {
                Prompt::rect(bx[0], bx[1], bx[2], bx[3])
            } else {
                Prompt::default()
            };
            for &(x, y) in pts.iter().take(k) {
                p = p.with_point(x, y, true);
            }
            p
        };
        let styles: [(&'static str, Prompt); 4] = [
            ("A", with_pts(0, true)),
            ("B3", with_pts(3, true)),
            ("B7", with_pts(7, true)),
            ("D7", with_pts(7, false)),
        ];

        // The first pass: the picture at 1024 px on the long edge, as the product renders the Input.
        let (pw, ph) = dims_for_long(w, h, 1024);
        let p1 = resize_area(&rgb, w, h, 3, pw, ph);
        let t = Instant::now();
        let f1 = model
            .encode(&Picture::new(pw, ph, &p1).expect("picture"))
            .expect("encode");
        timing.first_secs += t.elapsed().as_secs_f64();
        timing.first_encodes += 1;

        let guide = match guide_kind {
            GuideKind::Pipeline => guide_pipeline(&rgb),
            GuideKind::Srgb => guide_srgb(&rgb),
        };
        let mut ctx = Ctx {
            model: &model,
            e: (w, h),
            guide,
            s0_hi,
            zoom_features: HashMap::new(),
            zoom_decoded: HashMap::new(),
            timing: Timing::default(),
            rgb,
        };
        let mut rows = Vec::new();
        for (_, prompt) in &styles {
            let t = Instant::now();
            let first = model.decode_candidates(&f1, prompt).expect("decode");
            timing.decode_secs += t.elapsed().as_secs_f64();
            timing.decodes += 1;
            // The product's own choice is `Current` and must be what `decode_raw` gives.
            let raw = model.decode_raw(&f1, prompt).expect("decode_raw");
            let cur = choose_candidate(&first, CandidatePolicy::Current);
            if !prompt.multimask() {
                assert_eq!(
                    raw.low_res_logits(),
                    first.candidate_logits(cur),
                    "Current policy differs from decode_raw"
                );
            }
            let ext = mask_extent(first.candidate_logits(cur)).unwrap_or([0.0, 0.0, 1.0, 1.0]);
            let box_ext = prompt.bbox.unwrap_or(ext);
            let crop_box = CropRect::around(box_ext, (w, h), 0.15);
            let crop_mask =
                CropRect::around(union_extent(ext, prompt.bbox.unwrap_or(ext)), (w, h), 0.15);
            let object = model.decode_object(&f1, prompt).expect("decode_object");
            rows.push(Row {
                prompt: prompt.clone(),
                first,
                object,
                crop_box,
                crop_mask,
            });
        }
        // Crops that would be encoded, for the cost of a style.
        let mut seen_b = std::collections::HashSet::new();
        let mut seen_m = std::collections::HashSet::new();
        for r in &rows {
            seen_b.insert(r.crop_box);
            seen_m.insert(r.crop_mask);
        }
        ctx.timing.unique_crops_box = seen_b.len();
        ctx.timing.unique_crops_mask = seen_m.len();

        for v in &vs {
            let mut planes: Vec<(Vec<u16>, f64)> = Vec::new();
            for (ri, row) in rows.iter().enumerate() {
                let (s0, cs) = ctx.s0(ri, row, v);
                planes.push((ctx.plane(&s0, v), cs));
            }
            let mut emit = |style: &'static str, plane: &[u16], cs: f64| {
                let pred: Vec<bool> = plane.iter().map(|&c| c >= 32768).collect();
                if let Some(dir) = &overlay_dir {
                    let name = format!("{}_{}_{}.png", it.id, style, v.name);
                    write_overlay(&dir.join(name), &ctx.rgb, &pred, &truth);
                }
                results.push(Result {
                    set: it.set.clone(),
                    id: it.id.clone(),
                    people: it.people,
                    share,
                    style,
                    variant: v.name,
                    s: score(&pred, &truth),
                    crop_share: cs,
                });
            };
            for (k, (style, _)) in styles.iter().enumerate() {
                emit(style, &planes[k].0, planes[k].1);
            }
            emit(
                "C",
                &screen(&planes[0].0, &planes[3].0),
                planes[0].1.max(planes[3].1),
            );
        }
        timing.zoom_encodes += ctx.timing.zoom_encodes;
        timing.zoom_secs += ctx.timing.zoom_secs;
        timing.decodes += ctx.timing.decodes;
        timing.decode_secs += ctx.timing.decode_secs;
        timing.unique_crops_box += ctx.timing.unique_crops_box;
        timing.unique_crops_mask += ctx.timing.unique_crops_mask;
        timing.rows += rows.len();
        println!(
            "[{}/{}] {} {}x{} object {:.1} % done, {:.0} s elapsed",
            n + 1,
            items.len(),
            it.id,
            w,
            h,
            100.0 * share,
            t_all.elapsed().as_secs_f64()
        );
    }

    if let Some(path) = &csv {
        let mut s = String::from(
            "set,id,people,share,style,variant,iou,f03,f1,band,crop_share,f01,band03\n",
        );
        for r in &results {
            s += &format!(
                "{},{},{},{:.5},{},{},{:.5},{:.5},{:.5},{:.5},{:.4},{:.5},{:.5}\n",
                r.set,
                r.id,
                r.people,
                r.share,
                r.style,
                r.variant,
                r.s.iou,
                r.s.f03,
                r.s.f1,
                r.s.band,
                r.crop_share,
                r.s.f01,
                r.s.band03
            );
        }
        std::fs::write(path, s).expect("write csv");
    }
    report(&results, &vs, &timing);
}

// -------------------------------------------------------------------------------------------------
// The report
// -------------------------------------------------------------------------------------------------

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        f64::NAN
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

fn report(results: &[Result], vs: &[Variant], t: &Timing) {
    type Pred = Box<dyn Fn(&Result) -> bool>;
    let groups: Vec<(&str, Pred)> = vec![
        ("all", Box::new(|_| true)),
        ("people", Box::new(|r| r.people)),
        ("objects", Box::new(|r| !r.people)),
        ("size < 10 %", Box::new(|r| r.share < 0.10)),
        (
            "size 10-30 %",
            Box::new(|r| (0.10..0.30).contains(&r.share)),
        ),
        ("size >= 30 %", Box::new(|r| r.share >= 0.30)),
    ];
    for style in ["A", "B3", "B7", "D7", "C"] {
        for (gname, pred) in &groups {
            let n = results
                .iter()
                .filter(|r| r.style == style && r.variant == vs[0].name && pred(r))
                .count();
            if n == 0 {
                continue;
            }
            println!("\n## style {style}, {gname} (n = {n})");
            println!(
                "{:<12} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
                "variant", "IoU", "IoU med", "F 0.3%", "F 1%", "band", "F 0.1%", "band.3%"
            );
            for v in vs {
                let rs: Vec<&Result> = results
                    .iter()
                    .filter(|r| r.style == style && r.variant == v.name && pred(r))
                    .collect();
                let col =
                    |f: &dyn Fn(&Scores) -> f64| rs.iter().map(|r| f(&r.s)).collect::<Vec<_>>();
                let (iou, band) = (mean(&col(&|s| s.iou)), mean(&col(&|s| s.band)));
                println!(
                    "{:<12} {:>8.4} {:>8.4} {:>8.4} {:>8.4} {:>8.4} {:>8.4} {:>8.4}",
                    v.name,
                    iou,
                    median(&col(&|s| s.iou)),
                    mean(&col(&|s| s.f03)),
                    mean(&col(&|s| s.f1)),
                    band,
                    mean(&col(&|s| s.f01)),
                    mean(&col(&|s| s.band03))
                );
            }
        }
    }
    // Where the gain of the zoom vanishes: per crop-share bucket, the zoom variant against the same variant without a zoom.
    println!(
        "\n## zoom gain by the crop's share of the picture (zm vs d_hi, IoU / band IoU, styles A B3 B7 D7)"
    );
    let by = |variant: &str, style: &str| -> HashMap<String, &Result> {
        results
            .iter()
            .filter(|r| r.variant == variant && r.style == style)
            .map(|r| (r.id.clone(), r))
            .collect()
    };
    for (lo, hi) in [
        (0.0, 0.15),
        (0.15, 0.3),
        (0.3, 0.5),
        (0.5, 0.7),
        (0.7, 0.85),
        (0.85, 1.01),
    ] {
        let (mut d_iou, mut d_band, mut n, mut wins) = (Vec::new(), Vec::new(), 0usize, 0usize);
        for style in ["A", "B3", "B7", "D7"] {
            let (z, b) = (by("zm", style), by("d_hi", style));
            for (id, rz) in &z {
                if let Some(rb) = b.get(id).filter(|_| (lo..hi).contains(&rz.crop_share)) {
                    d_iou.push(rz.s.iou - rb.s.iou);
                    d_band.push(rz.s.band - rb.s.band);
                    n += 1;
                    wins += usize::from(rz.s.iou > rb.s.iou);
                }
            }
        }
        println!(
            "crop share {lo:.2}-{hi:.2}: n {n:>4}  mean dIoU {:>+7.4}  mean dBand {:>+7.4}  zoom better in {:>3.0} %",
            mean(&d_iou),
            mean(&d_band),
            if n > 0 {
                100.0 * wins as f64 / n as f64
            } else {
                0.0
            }
        );
    }
    let pics = t.first_encodes.max(1) as f64;
    println!(
        "\n## cost (this machine, {} threads)",
        rayon::current_num_threads()
    );
    println!(
        "first pass encode: {} runs, {:.2} s each",
        t.first_encodes,
        t.first_secs / pics
    );
    println!(
        "zoom encodes: {} runs, {:.2} s each; unique box crops per picture {:.2}, unique mask crops per picture {:.2} (over 4 rows)",
        t.zoom_encodes,
        t.zoom_secs / t.zoom_encodes.max(1) as f64,
        t.unique_crops_box as f64 / pics,
        t.unique_crops_mask as f64 / pics
    );
    println!(
        "decodes: {}, {:.3} s each",
        t.decodes,
        t.decode_secs / t.decodes.max(1) as f64
    );
}
