//! MoGe-2 ViT-S normal for Relight (`docs/36-relight.md` section 3.2): from one picture, a point map, a normal map and a
//! validity mask, and the focal length, in pure Rust on the CPU.
//!
//! The weights are the authors' (`Ruicheng/moge-2-vits-normal`, MIT, with DINOv2's Apache-2.0 modules), converted once to f16
//! safetensors (`training/normal/export.py`, `data/models/normal/MODEL_CARD.md`); this module is our own code, written from a
//! reading of the authors' (`moge/model/v2.py`, `modules.py`) and checked against it (`tests/normal.rs`).
//!
//! # Use
//!
//! ```no_run
//! use ym_color::relight_surface::{SurfaceModel, SurfacePicture};
//! use ym_ml::normal::NormalNet;
//!
//! # fn run(rgb: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
//! let model = NormalNet::load_bundled(std::path::Path::new("data"))?;
//! let picture = SurfacePicture { width: 512, height: 341, rgb };
//! let out = model.run(&picture, &|| false)?; // normals, points, mask and focal length on the picture's own grid
//! assert_eq!(out.normals.len(), 512 * 341);
//! # Ok(()) }
//! ```
//!
//! # What runs
//!
//! 1. [`geometry::prepare`]: the picture (8 bits over 255) is resized, the aspect kept, to `14 base_h` by `14 base_w` with
//!    PyTorch's antialiased bilinear filter, `base_h = round(sqrt(tokens / aspect))`, and normalised with the ImageNet
//!    mean and standard deviation.
//! 2. The encoder (`encoder.rs`): the DINOv2 ViT-S/14 of Depth Anything, 12 blocks, the position grid resized to the token
//!    grid, blocks 5 and 11 tapped, projected and summed.
//! 3. The neck and the three heads (`decoder.rs`): five levels from the token grid to 16 times it; the heads give a point
//!    map (3 channels), a normal map (3) and a mask logit (1). The scale head of the checkpoint (the metric scale) is not
//!    run: Relight uses ratios only.
//! 4. The outputs are resized to the picture (bilinear), the points remapped by `exp` (`xy * e^z, e^z`), the normals made unit
//!    length and the mask put through a sigmoid; the focal length and the depth shift come from the least-squares fit of
//!    [`geometry::solve_focal_shift`] on a 64 x 64 sample of the points the mask keeps.
//!
//! # Axes
//!
//! [`NormalMaps`] and [`SurfaceModel::run`] give the authors' OpenCV camera axes: x right, y down, z forward, a normal that
//! faces the camera having a negative z. `ym_color::relight_surface` converts them to the node's (`docs/36` section 3.2).
//!
//! # Determinism
//!
//! Everything is `f32` in a fixed order. The products are fused multiply-add chains (exact, so the same on every
//! instruction set with or without FMA hardware), `exp` is a polynomial of our own, `erf` and the layer-norm sums come from
//! `libm` and `f64`; the parallel loops cut the work into the same pieces whatever the number of threads and no sum is
//! split between threads. The same picture and token count give the same bits on every run, on 1, 2 or 8 threads, and on
//! every machine (`tests/normal.rs`).

use std::path::Path;

use safetensors::SafeTensors;
use ym_color::relight_surface::{ModelOutput, SurfaceError, SurfaceModel, SurfacePicture};

use crate::cpu_runtime::read_float_tensors;
pub use crate::model::{MlError, Result};
use crate::model::{sha256_hex, verify_sha256};
use crate::sam2::Weights;
use crate::sam2::kernels::sigmoid;

mod conv;
mod decoder;
mod encoder;
pub mod geometry;
pub(crate) mod kernels;

use conv::Map;
use decoder::{Head, Neck};
use encoder::Encoder;
pub use encoder::EncoderTrace;
pub use geometry::{FocalShift, solve_focal_shift, token_grid};

/// The weights file in the model folder (`data/models/normal/`).
pub const WEIGHTS_FILE: &str = "moge_2_vits_normal.f16.safetensors";
/// The token count a surface is made at (`docs/36` section 12, decision 61): the picture is resized to about this many
/// 14 x 14 patches.
pub const DEFAULT_TOKENS: usize = 2500;
/// The authors' range of token counts.
pub const TOKENS_RANGE: (usize, usize) = (1200, 3600);
/// The smallest side of a picture, in pixels.
pub const MIN_SIDE_PX: usize = 14;
/// The largest side, in pixels (the cost of the heads grows with the picture's token grid, not with its size, but the resizes and the
/// outputs do).
pub const MAX_SIDE_PX: usize = 8192;

/// What the network and the solve give for one picture, on the picture's own grid, in the authors' axes.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalMaps {
    /// Width of every map, in pixels.
    pub width: usize,
    /// Height of every map, in pixels.
    pub height: usize,
    /// The token grid the network ran on.
    pub base_h: usize,
    /// The token grid the network ran on.
    pub base_w: usize,
    /// The affine point map (`xy * e^z, e^z` of the head's output): the scale and the shift of z are unknown (`points_raw`
    /// of the oracle).
    pub points_raw: Vec<[f32; 3]>,
    /// The unit normals in the authors' axes (x right, y down, z forward: a surface facing the camera has z below 0), not
    /// masked.
    pub normals: Vec<[f32; 3]>,
    /// The mask after the sigmoid.
    pub mask_prob: Vec<f32>,
    /// The focal length relative to half the image diagonal.
    pub focal: f64,
    /// The shift that makes `points_raw`'s z a depth.
    pub shift: f64,
    /// The focal lengths in widths and in heights of the picture (the principal point is the centre).
    pub fx: f64,
    /// See [`NormalMaps::fx`].
    pub fy: f64,
}

impl NormalMaps {
    /// The depth of pixel `i`: z plus the shift.
    #[must_use]
    pub fn depth(&self, i: usize) -> f64 {
        f64::from(self.points_raw[i][2]) + self.shift
    }

    /// Whether the mask keeps pixel `i`: its probability is above one half and its depth is positive.
    #[must_use]
    pub fn is_valid(&self, i: usize) -> bool {
        self.mask_prob[i] > 0.5 && self.depth(i) > 0.0
    }

    /// The output of a `SurfaceModel`: the normals, the camera-space points rebuilt from the depth and the intrinsics (the
    /// authors' `force_projection`), the binary mask and the focal length in pixels. The metric scale is not applied.
    #[must_use]
    pub fn to_model_output(&self) -> ModelOutput {
        let (w, h) = (self.width, self.height);
        let n = w * h;
        let mut points = Vec::with_capacity(n);
        let mut mask = Vec::with_capacity(n);
        for i in 0..n {
            let (px, py) = (i % w, i / w);
            let d = self.depth(i);
            let u = (px as f64 + 0.5) / w as f64;
            let v = (py as f64 + 0.5) / h as f64;
            points.push([
                ((u - 0.5) / self.fx * d) as f32,
                ((v - 0.5) / self.fy * d) as f32,
                d as f32,
            ]);
            mask.push(if self.is_valid(i) { 1.0 } else { 0.0 });
        }
        ModelOutput {
            width: w,
            height: h,
            normals: self.normals.clone(),
            points,
            mask,
            focal_px: self.fy * h as f64,
        }
    }
}

/// Every stage of a run, for the parity tests (copies, so slower).
#[derive(Debug, Default)]
pub struct Trace {
    /// The encoder's input, `[14 base_h][14 base_w][3]`.
    pub input: Vec<f32>,
    /// The encoder's stages.
    pub encoder: EncoderTrace,
    /// The encoder's output, `[base_h * base_w][384]`.
    pub features: Vec<f32>,
    /// The neck's five outputs, each `[2^k base_h][2^k base_w][channels]`.
    pub neck: Vec<Vec<f32>>,
    /// The three heads' last level before the resize: points, normal and mask, each `[16 base_h][16 base_w][channels]`.
    pub heads: Vec<Vec<f32>>,
}

/// Where the time of a run went, in seconds.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Timings {
    /// The resize into the network, the encoder.
    pub encoder: f64,
    /// The neck.
    pub neck: f64,
    /// The three heads.
    pub heads: f64,
    /// The resizes to the picture, the remaps and the solve.
    pub post: f64,
}

/// The MoGe-2 ViT-S normal network.
pub struct NormalNet {
    encoder: Encoder,
    neck: Neck,
    points: Head,
    normal: Head,
    mask: Head,
    sha256: String,
    tokens: usize,
    /// The weights file's `encoder.image_mean` and `encoder.image_std` (stored in f16, as the oracle's code reads them).
    mean: [f32; 3],
    std: [f32; 3],
}

impl std::fmt::Debug for NormalNet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NormalNet")
            .field("sha256", &self.sha256)
            .field("tokens", &self.tokens)
            .finish()
    }
}

/// The tensors of the checkpoint the runtime does not read: the masked-modelling token of DINOv2 and the scale head.
fn is_unused(name: &str) -> bool {
    name == "encoder.backbone.mask_token" || name.starts_with("scale_head.")
}

impl NormalNet {
    /// Loads `dir/moge_2_vits_normal.f16.safetensors`, checked against its line in `dir/SHA256SUMS` (the model folder
    /// `data/models/normal/`).
    ///
    /// # Errors
    ///
    /// [`MlError::Io`] when a file cannot be read, [`MlError::Checksum`] when the weights do not match `SHA256SUMS`, and the
    /// errors of [`NormalNet::from_bytes`].
    pub fn load(dir: &Path) -> Result<Self> {
        let bytes = std::fs::read(dir.join(WEIGHTS_FILE))?;
        let sums = std::fs::read_to_string(dir.join("SHA256SUMS"))?;
        let expected = sums
            .lines()
            .filter_map(|l| l.split_once("  "))
            .find(|(_, name)| name.trim() == WEIGHTS_FILE)
            .map(|(hash, _)| hash.trim().to_owned())
            .ok_or_else(|| {
                MlError::Weights(format!("SHA256SUMS has no line for {WEIGHTS_FILE}"))
            })?;
        Self::from_bytes(&bytes, Some(&expected))
    }

    /// Loads the model of a data folder: `<data_root>/models/normal/` ([`NormalNet::load`]).
    ///
    /// # Errors
    ///
    /// As [`NormalNet::load`].
    pub fn load_bundled(data_root: &Path) -> Result<Self> {
        Self::load(&data_root.join("models").join("normal"))
    }

    /// Loads a weights file without a checksum (development and tests).
    ///
    /// # Errors
    ///
    /// [`MlError::Io`] when the file cannot be read, and the errors of [`NormalNet::from_bytes`].
    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_bytes(&std::fs::read(path)?, None)
    }

    /// Builds the network from the bytes of a safetensors file (f16 or f32) with the checkpoint's tensor names, checked
    /// against `expected_sha256` when given.
    ///
    /// # Errors
    ///
    /// [`MlError::Checksum`] on a digest mismatch, [`MlError::Weights`] when the file is not safetensors, lacks a tensor, holds
    /// a value that is not finite or holds a tensor the network does not know, [`MlError::TensorShape`] for a wrong shape.
    pub fn from_bytes(bytes: &[u8], expected_sha256: Option<&str>) -> Result<Self> {
        if let Some(want) = expected_sha256 {
            verify_sha256("MoGe-2 ViT-S normal weights", bytes, want)?;
        }
        SafeTensors::read_metadata(bytes).map_err(|e| MlError::Weights(e.to_string()))?;
        let mut w = Weights::from_tensors(read_float_tensors(bytes)?);
        let take3 = |w: &mut Weights, name: &str| -> Result<[f32; 3]> {
            let v = w.take(name, &[1, 3, 1, 1])?;
            Ok([v[0], v[1], v[2]])
        };
        let mean = take3(&mut w, "encoder.image_mean")?;
        let std = take3(&mut w, "encoder.image_std")?;
        let encoder = Encoder::load(&mut w)?;
        let neck = Neck::load(&mut w)?;
        let points = Head::load(&mut w, "points_head", 3)?;
        let normal = Head::load(&mut w, "normal_head", 3)?;
        let mask = Head::load(&mut w, "mask_head", 1)?;
        if let Some(extra) = w.remaining().into_iter().find(|n| !is_unused(n)) {
            return Err(MlError::Weights(format!(
                "tensor `{extra}` is not part of MoGe-2 ViT-S normal"
            )));
        }
        Ok(Self {
            encoder,
            neck,
            points,
            normal,
            mask,
            sha256: expected_sha256.map_or_else(|| sha256_hex(bytes), str::to_owned),
            tokens: DEFAULT_TOKENS,
            mean,
            std,
        })
    }

    /// The same network at another token count (the authors' range is [`TOKENS_RANGE`]).
    #[must_use]
    pub fn with_tokens(mut self, tokens: usize) -> Self {
        self.tokens = tokens;
        self
    }

    /// The token count [`SurfaceModel::run`] uses.
    #[must_use]
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// The SHA-256 of the weights file.
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// Runs the network on a picture (`[height][width][3]`, RGB, 0 to 1) at `tokens` tokens.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] for a size outside [`MIN_SIDE_PX`] to [`MAX_SIDE_PX`] or a buffer of another length,
    /// [`MlError::Input`] for a value that is not finite or a token count that gives an empty grid, and
    /// [`MlError::Cancelled`] soon after `cancel` returns true (it is asked between blocks and stages).
    pub fn infer(
        &self,
        rgb: &[f32],
        width: usize,
        height: usize,
        tokens: usize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<NormalMaps> {
        self.run(
            rgb,
            width,
            height,
            tokens,
            cancel,
            None,
            &mut Timings::default(),
        )
    }

    /// [`NormalNet::infer`] that also returns the time of each part.
    ///
    /// # Errors
    ///
    /// As [`NormalNet::infer`].
    pub fn infer_timed(
        &self,
        rgb: &[f32],
        width: usize,
        height: usize,
        tokens: usize,
    ) -> Result<(NormalMaps, Timings)> {
        let mut timings = Timings::default();
        let maps = self.run(rgb, width, height, tokens, &|| false, None, &mut timings)?;
        Ok((maps, timings))
    }

    /// [`NormalNet::infer`] that also returns every stage.
    ///
    /// # Errors
    ///
    /// As [`NormalNet::infer`].
    pub fn infer_traced(
        &self,
        rgb: &[f32],
        width: usize,
        height: usize,
        tokens: usize,
    ) -> Result<(NormalMaps, Trace)> {
        let mut trace = Trace::default();
        let maps = self.run(
            rgb,
            width,
            height,
            tokens,
            &|| false,
            Some(&mut trace),
            &mut Timings::default(),
        )?;
        Ok((maps, trace))
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        rgb: &[f32],
        width: usize,
        height: usize,
        tokens: usize,
        cancel: &dyn Fn() -> bool,
        mut trace: Option<&mut Trace>,
        timings: &mut Timings,
    ) -> Result<NormalMaps> {
        let mut clock = std::time::Instant::now();
        let mut lap = |slot: &mut f64| {
            let now = std::time::Instant::now();
            *slot += now.duration_since(clock).as_secs_f64();
            clock = now;
        };
        let allowed = |n: usize| (MIN_SIDE_PX..=MAX_SIDE_PX).contains(&n);
        if !allowed(width) || !allowed(height) {
            return Err(MlError::Shape(format!(
                "a picture of {width} x {height} px: both sides must be from {MIN_SIDE_PX} to {MAX_SIDE_PX}"
            )));
        }
        if rgb.len() != width * height * 3 {
            return Err(MlError::Shape(format!(
                "the picture holds {} values, {} expected ({width} x {height} x 3)",
                rgb.len(),
                width * height * 3
            )));
        }
        if rgb.iter().any(|v| !v.is_finite()) {
            return Err(MlError::Input(
                "the picture holds a value that is not finite".into(),
            ));
        }
        let (bh, bw) = token_grid(width, height, tokens);
        if bh == 0 || bw == 0 {
            return Err(MlError::Input(format!(
                "{tokens} tokens give an empty grid for a picture of {width} x {height} px"
            )));
        }
        let input = geometry::prepare(rgb, width, height, bh, bw, self.mean, self.std);
        if let Some(t) = trace.as_deref_mut() {
            t.input = input.clone();
        }
        let features = self.encoder.forward(
            &input,
            bh,
            bw,
            cancel,
            trace.as_deref_mut().map(|t| &mut t.encoder),
        )?;
        if let Some(t) = trace.as_deref_mut() {
            t.features = features.clone();
        }
        drop(input);
        lap(&mut timings.encoder);
        let aspect = width as f64 / height as f64;
        let neck = self.neck.forward(&features, bh, bw, aspect, cancel)?;
        drop(features);
        lap(&mut timings.neck);
        if let Some(t) = trace.as_deref_mut() {
            t.neck = neck.iter().map(Map::to_plain).collect();
        }
        let points = self.points.forward(&neck, cancel)?;
        let normal = self.normal.forward(&neck, cancel)?;
        let mask = self.mask.forward(&neck, cancel)?;
        drop(neck);
        lap(&mut timings.heads);
        if let Some(t) = trace {
            t.heads = vec![points.clone(), normal.clone(), mask.clone()];
        }
        let (gw, gh) = (16 * bw, 16 * bh);
        let points = geometry::resize_bilinear(&points, gw, gh, 3, width, height);
        let normal = geometry::resize_bilinear(&normal, gw, gh, 3, width, height);
        let mask = geometry::resize_bilinear(&mask, gw, gh, 1, width, height);

        let n = width * height;
        let points_raw: Vec<[f32; 3]> = points
            .chunks_exact(3)
            .map(|p| {
                let z = libm::expf(p[2]);
                [p[0] * z, p[1] * z, z]
            })
            .collect();
        let normals: Vec<[f32; 3]> = normal
            .chunks_exact(3)
            .map(|v| {
                let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
                [v[0] / len, v[1] / len, v[2] / len]
            })
            .collect();
        let mask_prob: Vec<f32> = mask.iter().map(|&v| sigmoid(v)).collect();
        debug_assert_eq!(points_raw.len(), n);
        let binary: Vec<bool> = mask_prob.iter().map(|&p| p > 0.5).collect();
        let (uv, xy, z) = geometry::solve_samples(&points_raw, &binary, width, height);
        let solved = solve_focal_shift(&uv, &xy, &z);
        let root = (1.0 + aspect * aspect).sqrt();
        let fx = solved.focal / 2.0 * root / aspect;
        let fy = solved.focal / 2.0 * root;
        let finite = points_raw
            .iter()
            .chain(&normals)
            .all(|p| p.iter().all(|v| v.is_finite()))
            && solved.focal.is_finite()
            && solved.shift.is_finite();
        if !finite {
            return Err(MlError::Input(
                "the normal network produced a value that is not finite".into(),
            ));
        }
        lap(&mut timings.post);
        Ok(NormalMaps {
            width,
            height,
            base_h: bh,
            base_w: bw,
            points_raw,
            normals,
            mask_prob,
            focal: solved.focal,
            shift: solved.shift,
            fx,
            fy,
        })
    }
}

impl SurfaceModel for NormalNet {
    fn weights_id(&self) -> String {
        format!("{}/t{}", self.sha256, self.tokens)
    }

    fn run(
        &self,
        picture: &SurfacePicture<'_>,
        cancelled: &dyn Fn() -> bool,
    ) -> std::result::Result<ModelOutput, SurfaceError> {
        let (w, h) = (picture.width, picture.height);
        if picture.rgb.len() != w * h * 3 {
            return Err(SurfaceError::BadGrid {
                got: picture.rgb.len() / 3,
                width: w,
                height: h,
            });
        }
        let rgb: Vec<f32> = picture.rgb.iter().map(|&v| f32::from(v) / 255.0).collect();
        match self.infer(&rgb, w, h, self.tokens, cancelled) {
            Ok(maps) => Ok(maps.to_model_output()),
            Err(MlError::Cancelled) => Err(SurfaceError::Cancelled),
            Err(e) => Err(SurfaceError::Model(e.to_string())),
        }
    }
}
