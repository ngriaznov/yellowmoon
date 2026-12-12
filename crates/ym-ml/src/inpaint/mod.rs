//! Big-LaMa, the fill model of the Object Removal node (`docs/37-object-removal.md` section 3.6), in pure Rust on the CPU.
//!
//! The weights are the authors' (`advimman/lama`, `smartywu/big-lama`, Apache-2.0, trained at Samsung AI Center Moscow),
//! converted once to f16 safetensors with every BatchNorm folded into its convolution (`training/inpaint/export.py`,
//! `data/models/inpaint/MODEL_CARD.md`). This module is our own code, written from the graph in `training/inpaint/folded.py`
//! and checked against it (`tests/inpaint.rs`).
//!
//! # Use
//!
//! ```no_run
//! use ym_ml::inpaint::{InpaintNet, SIDE_PX};
//!
//! # fn run(rgb: &[f32], hole: &[bool]) -> Result<(), Box<dyn std::error::Error>> {
//! let net = InpaintNet::load_bundled(std::path::Path::new("data"))?;
//! // `rgb`: a 512 x 512 picture [y][x][r, g, b] in [0, 1]; `hole`: one flag per pixel, true inside the hole.
//! let out = net.infer(rgb, hole, SIDE_PX, &|| false)?; // [y][x][r, g, b] in [0, 1] for every pixel
//! # Ok(()) }
//! ```
//!
//! The network gives a picture for every pixel; the caller keeps the known pixels ([`crop::composite`]). [`crop`] makes the
//! 512 x 512 window of a hole and lays the result back, [`encode`] is the display encoding `E` between the Input's LogC4 codes
//! and the network's sRGB-like pictures.
//!
//! # The graph
//!
//! `x = concat(rgb * (1 - hole), hole)` (4 channels), then
//!
//! 1. a 7 x 7 convolution with reflect padding, 4 to 64 channels, ReLU;
//! 2. three 3 x 3 convolutions of stride 2 (reflect padding): 64 to 128, 128 to 256 and 256 to 512 channels, ReLU. The 512
//!    channels are the pair `(local, global)` of 128 and 384 channels at 1/8 of the resolution (64 x 64 for a 512 px crop);
//! 3. 18 residual blocks of two Fourier-convolution units each. A unit takes `(l, g)` and gives
//!    `l' = ReLU(conv3x3(l) + conv3x3(g))` and `g' = ReLU(conv3x3(l) + spectral(g))`, where `spectral` is a 1 x 1
//!    convolution, ReLU, the real 2-D FFT, a 1 x 1 convolution over the interleaved real and imaginary channels, ReLU, the
//!    inverse FFT, a residual add and a 1 x 1 convolution. The block adds its input to its second unit's output;
//! 4. three transposed 3 x 3 convolutions of stride 2, 512 to 256 to 128 to 64 channels, ReLU;
//! 5. a 7 x 7 convolution with reflect padding to 3 channels and a sigmoid.
//!
//! # Determinism
//!
//! `f32` in a fixed order. Every convolution is a product whose output values are fused multiply-add chains (the bias, then
//! the taps in `(row, column, channel)` order; a fused multiply-add is correctly rounded, so the hardware instruction and the
//! software fallback give the same bits, as in [`crate::normal`]); every output row is one task; the FFT is `f64` on the
//! radix-2 transform of `ym-color`, one channel per task; the sigmoid is `libm`'s. The same picture gives the same bits on any
//! number of threads and on every run (`tests/inpaint.rs`).
//!
//! # Memory and time
//!
//! The weights widen to 205 MB of `f32` at load (the file is 103 MB); a 512 px run holds about 400 MB of maps on top.

use std::path::Path;

use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;

pub use crate::model::{MlError, Result};
use crate::model::{sha256_hex, verify_sha256};
use crate::sam2::Weights;
use crate::sam2::kernels::{Act, sigmoid};

pub mod crop;
pub mod encode;
mod layers;
mod spectral;

use layers::{Conv, Conv1, Map, TConv, add_in_place, relu_in_place, relu_then_add_in_place};
use spectral::Spectral;

/// The weights file in the model folder (`data/models/inpaint/`).
pub const WEIGHTS_FILE: &str = "big_lama.f16.safetensors";
/// The header's `format` of the file this runtime reads.
pub const FORMAT: &str = "yellowmoon-inpaint";
/// The side of the picture the network was trained on and the fill uses, in pixels.
pub const SIDE_PX: usize = 512;
/// The number of parameters of the folded network (the file's tensors).
pub const PARAMETERS: usize = 50_934_851;
/// The number of tensors of the file.
pub const TENSORS: usize = 378;

/// Channels of the local half of the feature pair.
const LOCAL: usize = 128;
/// Channels of the global half.
const GLOBAL: usize = 384;
/// Channels of the Fourier unit's spectral branch.
const SPECTRAL: usize = 192;
/// Residual blocks.
const BLOCKS: usize = 18;
/// The network works at 1/8 of the input's resolution in its blocks.
const DEPTH: usize = 8;

/// A view of an activation handed to an observer: `[height, width, channels]` and the values `[y][x][channel]`.
pub type Observer<'a> = &'a mut dyn FnMut(&str, [usize; 3], &[f32]);

// ---- weights -----------------------------------------------------------------------------------------------------------

/// One tensor widened to `f32`.
fn read_tensor(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let t = st
        .tensor(name)
        .map_err(|e| MlError::Weights(format!("tensor `{name}`: {e}")))?;
    let bytes = t.data();
    let data: Vec<f32> = match t.dtype() {
        Dtype::F32 => bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        Dtype::F16 => bytes
            .chunks_exact(2)
            .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect(),
        Dtype::BF16 => bytes
            .chunks_exact(2)
            .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect(),
        other => {
            return Err(MlError::Weights(format!(
                "tensor `{name}` has the unsupported dtype {other:?}"
            )));
        }
    };
    Ok((t.shape().to_vec(), data))
}

/// The tensors whose names start with `prefix.` (or are `prefix`), widened, as a [`Weights`] to take from; the number of
/// tensors and values read are added to `counts`.
fn tensors_of(st: &SafeTensors<'_>, prefix: &str, counts: &mut (usize, usize)) -> Result<Weights> {
    let dotted = format!("{prefix}.");
    let mut map = std::collections::HashMap::new();
    for name in st.names() {
        if name.starts_with(&dotted) {
            let (shape, data) = read_tensor(st, name)?;
            counts.0 += 1;
            counts.1 += data.len();
            map.insert(name.to_owned(), (shape, data));
        }
    }
    Ok(Weights::from_tensors(map))
}

/// Checks that a loader took everything it read.
fn nothing_left(w: &Weights, what: &str) -> Result<()> {
    match w.remaining().first() {
        None => Ok(()),
        Some(extra) => Err(MlError::Weights(format!(
            "tensor `{extra}` is not part of {what}"
        ))),
    }
}

/// Looks `pointer` up in the architecture JSON of the header and compares it with the value this runtime implements.
fn expect(arch: &Value, pointer: &str, want: &Value) -> Result<()> {
    match arch.pointer(pointer) {
        Some(got) if got == want => Ok(()),
        Some(got) => Err(MlError::Unsupported(format!(
            "a {FORMAT} file with `{pointer}` = {got} (this runtime implements {want})"
        ))),
        None => Err(MlError::Weights(format!(
            "the header's architecture has no `{pointer}`"
        ))),
    }
}

/// Checks the header: the format, its version and the architecture this runtime implements.
fn check_header(header: &std::collections::HashMap<String, String>) -> Result<()> {
    use serde_json::json;
    let field = |k: &str| header.get(k).map_or("", String::as_str);
    if field("format") != FORMAT {
        return Err(MlError::Weights(format!(
            "not a {FORMAT} file (format = {:?})",
            field("format")
        )));
    }
    if field("version") != "1" {
        return Err(MlError::Unsupported(format!(
            "{FORMAT} version {:?} (this runtime reads 1)",
            field("version")
        )));
    }
    if field("model") != "big-lama" {
        return Err(MlError::Unsupported(format!(
            "a {FORMAT} file of the model {:?}",
            field("model")
        )));
    }
    let arch: Value = serde_json::from_str(field("architecture"))
        .map_err(|e| MlError::Weights(format!("header architecture: {e}")))?;
    for (pointer, want) in [
        ("/format", json!(FORMAT)),
        ("/version", json!(1)),
        ("/input/size_px", json!(SIDE_PX)),
        ("/input/channels", json!(4)),
        ("/output/channels", json!(3)),
        ("/output/activation", json!("sigmoid")),
        ("/init/kernel", json!(7)),
        ("/init/pad", json!(3)),
        ("/init/out", json!(64)),
        ("/blocks/count", json!(BLOCKS)),
        ("/blocks/local_channels", json!(LOCAL)),
        ("/blocks/channels", json!(LOCAL + GLOBAL)),
        ("/blocks/units_per_block", json!(2)),
        ("/blocks/unit/kernel", json!(3)),
        ("/blocks/unit/padding_mode", json!("reflect")),
        (
            "/blocks/spectral/inverse",
            json!("irfft2 with the output size (H, W), ortho"),
        ),
        ("/head/kernel", json!(7)),
        ("/head/out", json!(3)),
    ] {
        expect(&arch, pointer, &want)?;
    }
    Ok(())
}

// ---- the network -------------------------------------------------------------------------------------------------------

/// One unit of Fourier convolution (the two of a block each have their own weights).
#[derive(Debug)]
struct Unit {
    /// `l' = ReLU(l2l(l) + g2l(g))` as one convolution over the concatenated channels `(l, g)`.
    local: Conv,
    /// `l2g(l)`, the local half's contribution to the global output.
    l2g: Conv,
    spec_in: Conv1,
    spec_fu: Conv1,
    spec_out: Conv1,
}

impl Unit {
    fn load(w: &mut Weights, p: &str) -> Result<Self> {
        let l2l = w.take(&format!("{p}.l2l.weight"), &[LOCAL, LOCAL, 3, 3])?;
        let l2l_bias = w.take(&format!("{p}.l2l.bias"), &[LOCAL])?;
        let g2l = w.take(&format!("{p}.g2l.weight"), &[LOCAL, GLOBAL, 3, 3])?;
        Ok(Self {
            local: Conv::from_oihw(
                &[(&l2l, LOCAL), (&g2l, GLOBAL)],
                LOCAL,
                3,
                1,
                Some(&l2l_bias),
            ),
            l2g: Conv::load(w, &format!("{p}.l2g"), GLOBAL, LOCAL, 3, 1)?,
            spec_in: Conv1::load(w, &format!("{p}.spec.in"), SPECTRAL, GLOBAL, true)?,
            spec_fu: Conv1::load(w, &format!("{p}.spec.fu"), GLOBAL, GLOBAL, true)?,
            spec_out: Conv1::load(w, &format!("{p}.spec.out"), GLOBAL, SPECTRAL, false)?,
        })
    }

    /// The unit on `(l, g)`: the local output `ReLU(l2l(l) + g2l(g)) + local_res` and the global output **before** its ReLU,
    /// `l2g(l) + spectral(g)`.
    fn forward(
        &self,
        l: &Map,
        g: &Map,
        local_res: Option<&[f32]>,
        spectral: &Spectral,
        tag: &str,
        tap: Observer<'_>,
    ) -> (Map, Map) {
        let (h, w) = (l.h, l.w);
        let x = Map::concat(l, g).reflect_padded(1);
        let new_l = self.local.forward(&x, h + 2, w + 2, Act::Relu, local_res);
        drop(x);
        let from_l = self
            .l2g
            .forward(&l.reflect_padded(1), h + 2, w + 2, Act::None, None);
        let sum = self.spectral_branch(g, from_l, spectral, tag, tap);
        (new_l, sum)
    }

    /// `T + spec.out(y + irfft2(deinterleave(ReLU(spec.fu(interleave(rfft2(y)))))))` with `y = ReLU(spec.in(g))`, for the
    /// map `T` (`from_l`, the local half's contribution), which is returned with the sum in it.
    fn spectral_branch(
        &self,
        g: &Map,
        from_l: Map,
        sp: &Spectral,
        tag: &str,
        tap: Observer<'_>,
    ) -> Map {
        let (n, half) = (sp.n(), sp.half());
        let pixels = n * n;
        let positions = n * half;
        let y = self.spec_in.forward(&g.data, pixels, Act::Relu, None);
        tap(&format!("{tag}_fu_in"), [n, n, SPECTRAL], &y);

        // rfft2 of every channel, ortho: one task per channel.
        let spectra: Vec<(Vec<f32>, Vec<f32>)> = (0..SPECTRAL)
            .into_par_iter()
            .map_init(
                || (Vec::new(), Vec::new(), vec![0.0f64; pixels]),
                |(scratch_a, scratch_b, x), c| {
                    for (v, px) in x.iter_mut().zip(y.chunks_exact(SPECTRAL)) {
                        *v = f64::from(px[c]);
                    }
                    let (mut re, mut im) = (vec![0.0f64; positions], vec![0.0f64; positions]);
                    let mut scratch = (std::mem::take(scratch_a), std::mem::take(scratch_b));
                    sp.forward(x, &mut re, &mut im, &mut scratch);
                    (*scratch_a, *scratch_b) = scratch;
                    (
                        re.iter().map(|&v| v as f32).collect(),
                        im.iter().map(|&v| v as f32).collect(),
                    )
                },
            )
            .collect();
        // Interleaved: channel 2c is the real part of channel c, channel 2c + 1 its imaginary part.
        let mut spec = vec![0.0f32; positions * GLOBAL];
        spec.par_chunks_mut(GLOBAL)
            .enumerate()
            .for_each(|(p, row)| {
                for (c, (re, im)) in spectra.iter().enumerate() {
                    row[2 * c] = re[p];
                    row[2 * c + 1] = im[p];
                }
            });
        drop(spectra);
        tap(&format!("{tag}_spectrum"), [n, half, GLOBAL], &spec);
        let fu = self.spec_fu.forward(&spec, positions, Act::Relu, None);
        drop(spec);

        // irfft2 of every channel, ortho.
        let zs: Vec<Vec<f32>> = (0..SPECTRAL)
            .into_par_iter()
            .map_init(
                || {
                    (
                        vec![0.0f64; positions],
                        vec![0.0f64; positions],
                        vec![0.0f64; pixels],
                        (Vec::new(), Vec::new()),
                    )
                },
                |(re, im, z, scratch), c| {
                    for (p, px) in fu.chunks_exact(GLOBAL).enumerate() {
                        re[p] = f64::from(px[2 * c]);
                        im[p] = f64::from(px[2 * c + 1]);
                    }
                    sp.inverse(re, im, z, scratch);
                    z.iter().map(|&v| v as f32).collect()
                },
            )
            .collect();
        drop(fu);
        let mut z_nhwc = vec![0.0f32; pixels * SPECTRAL];
        z_nhwc
            .par_chunks_mut(SPECTRAL)
            .enumerate()
            .for_each(|(p, row)| {
                for (c, z) in zs.iter().enumerate() {
                    row[c] = z[p];
                }
            });
        drop(zs);
        tap(&format!("{tag}_fu_out"), [n, n, SPECTRAL], &z_nhwc);
        // y + z, then the 1 x 1 convolution with the local contribution added.
        add_in_place(&mut z_nhwc, &y);
        let data = self
            .spec_out
            .forward(&z_nhwc, pixels, Act::None, Some(&from_l.data));
        Map {
            h: n,
            w: n,
            c: GLOBAL,
            data,
        }
    }
}

/// One residual block: two units and the add.
#[derive(Debug)]
struct Block {
    c1: Unit,
    c2: Unit,
}

/// Big-LaMa, loaded and ready to run.
pub struct InpaintNet {
    init: Conv,
    down0: Conv,
    down1: Conv,
    /// The third downsampling: `(local, global)` as one convolution of 512 output channels (128 local, then 384 global).
    down2: Conv,
    blocks: Vec<Block>,
    up: [TConv; 3],
    head: Conv,
    sha256: String,
}

impl std::fmt::Debug for InpaintNet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InpaintNet")
            .field("sha256", &self.sha256)
            .finish_non_exhaustive()
    }
}

impl InpaintNet {
    /// Loads `dir/big_lama.f16.safetensors`, checked against its line in `dir/SHA256SUMS` (the model folder
    /// `data/models/inpaint/`).
    ///
    /// # Errors
    ///
    /// [`MlError::Io`] when a file cannot be read, [`MlError::Checksum`] when the weights do not match `SHA256SUMS`, and the
    /// errors of [`InpaintNet::from_bytes`].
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

    /// Loads the model of a data folder: `<data_root>/models/inpaint/` ([`InpaintNet::load`]).
    ///
    /// # Errors
    ///
    /// As [`InpaintNet::load`].
    pub fn load_bundled(data_root: &Path) -> Result<Self> {
        Self::load(&data_root.join("models").join("inpaint"))
    }

    /// Loads a weights file without a checksum (development and tests).
    ///
    /// # Errors
    ///
    /// [`MlError::Io`] when the file cannot be read, and the errors of [`InpaintNet::from_bytes`].
    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_bytes(&std::fs::read(path)?, None)
    }

    /// Builds the network from the bytes of a `yellowmoon-inpaint` safetensors file (f16 or f32 tensors, each widened to
    /// `f32`), checked against `expected_sha256` when given.
    ///
    /// # Errors
    ///
    /// [`MlError::Checksum`] on a digest mismatch, [`MlError::Weights`] when the file is not a `yellowmoon-inpaint` file, lacks
    /// a tensor, holds a value that is not finite or a tensor the network does not know, [`MlError::Unsupported`] for another
    /// format version or architecture, [`MlError::TensorShape`] for a wrong shape.
    pub fn from_bytes(bytes: &[u8], expected_sha256: Option<&str>) -> Result<Self> {
        if let Some(want) = expected_sha256 {
            verify_sha256("Big-LaMa weights", bytes, want)?;
        }
        let (_, meta) =
            SafeTensors::read_metadata(bytes).map_err(|e| MlError::Weights(e.to_string()))?;
        check_header(&meta.metadata().clone().unwrap_or_default())?;
        let st = SafeTensors::deserialize(bytes).map_err(|e| MlError::Weights(e.to_string()))?;
        let mut counts = (0usize, 0usize);

        let mut w = tensors_of(&st, "init", &mut counts)?;
        let init = Conv::load(&mut w, "init", 64, 4, 7, 1)?;
        nothing_left(&w, "the first layer")?;
        let mut w = tensors_of(&st, "down", &mut counts)?;
        let down0 = Conv::load(&mut w, "down.0", 128, 64, 3, 2)?;
        let down1 = Conv::load(&mut w, "down.1", 256, 128, 3, 2)?;
        let down2 = {
            // The local and the global half of the third downsampling are two convolutions of the same input; one product
            // computes both, the output channels being the local 128 and then the global 384.
            let mut wl = w.take("down.2.l2l.weight", &[LOCAL, 256, 3, 3])?;
            let wg = w.take("down.2.l2g.weight", &[GLOBAL, 256, 3, 3])?;
            let mut bias = w.take("down.2.l2l.bias", &[LOCAL])?;
            bias.extend(w.take("down.2.l2g.bias", &[GLOBAL])?);
            wl.extend(wg);
            Conv::from_oihw(&[(&wl, 256)], LOCAL + GLOBAL, 3, 2, Some(&bias))
        };
        nothing_left(&w, "the downsampling")?;

        let mut blocks = Vec::with_capacity(BLOCKS);
        for i in 0..BLOCKS {
            let mut w = tensors_of(&st, &format!("block.{i}"), &mut counts)?;
            blocks.push(Block {
                c1: Unit::load(&mut w, &format!("block.{i}.c1"))?,
                c2: Unit::load(&mut w, &format!("block.{i}.c2"))?,
            });
            nothing_left(&w, &format!("block {i}"))?;
        }

        let mut w = tensors_of(&st, "up", &mut counts)?;
        let up = [
            TConv::load(&mut w, "up.0", 512, 256)?,
            TConv::load(&mut w, "up.1", 256, 128)?,
            TConv::load(&mut w, "up.2", 128, 64)?,
        ];
        nothing_left(&w, "the upsampling")?;
        let mut w = tensors_of(&st, "head", &mut counts)?;
        let head = Conv::load(&mut w, "head", 3, 64, 7, 1)?;
        nothing_left(&w, "the head")?;

        if counts != (TENSORS, PARAMETERS) || st.names().len() != TENSORS {
            return Err(MlError::Weights(format!(
                "{} tensors with {} values read of {} tensors, {TENSORS} and {PARAMETERS} expected",
                counts.0,
                counts.1,
                st.names().len()
            )));
        }
        Ok(Self {
            init,
            down0,
            down1,
            down2,
            blocks,
            up,
            head,
            sha256: expected_sha256.map_or_else(|| sha256_hex(bytes), str::to_owned),
        })
    }

    /// The SHA-256 of the weights file.
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// Runs the network on a picture and a hole.
    ///
    /// `rgb` is `[y][x][r, g, b]` in `[0, 1]` of `side` x `side` pixels (the hole's pixels may hold anything: they are
    /// zeroed), `hole` has one flag per pixel (true inside the hole). `side` is a multiple of 8 whose eighth is a power of two
    /// of at least 8 and at most 128: 64, 128, 256, 512 (the size of the fill) or 1024. The result is `[y][x][r, g, b]`, the
    /// sigmoid output in `[0, 1]` for every pixel; the caller keeps the known pixels ([`crop::composite`]).
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] for a size the network does not take or buffers of another length, [`MlError::Input`] for a picture
    /// value that is not finite, and [`MlError::Cancelled`] soon after `cancel` returns true (it is asked between layers and
    /// units, about every 0.1 s).
    pub fn infer(
        &self,
        rgb: &[f32],
        hole: &[bool],
        side: usize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        self.infer_observed(rgb, hole, side, cancel, &mut |_, _, _| {})
    }

    /// [`InpaintNet::infer`] that also hands some activations to `observer` (name, `[height, width, channels]`, values
    /// `[y][x][channel]`): `down2_local`, `down2_global`, `b00c1_fu_in`, `b00c1_spectrum`, `b00c1_fu_out`, `block00_local`
    /// and `block00_global` (after the block's residual), the same two for blocks 8 and 17, `up0` and `head_in`. The names
    /// are those of the oracle fixtures (`training/inpaint/oracle.py`) without their `act_` prefix. The observer only
    /// reads: the result is the bits of [`InpaintNet::infer`].
    ///
    /// # Errors
    ///
    /// As [`InpaintNet::infer`].
    pub fn infer_observed(
        &self,
        rgb: &[f32],
        hole: &[bool],
        side: usize,
        cancel: &dyn Fn() -> bool,
        observer: Observer<'_>,
    ) -> Result<Vec<f32>> {
        let n = side / DEPTH;
        if !side.is_multiple_of(DEPTH) || !n.is_power_of_two() || !(8..=128).contains(&n) {
            return Err(MlError::Shape(format!(
                "a side of {side} px (the network takes 64, 128, 256, 512 or 1024)"
            )));
        }
        let pixels = side * side;
        if rgb.len() != pixels * 3 || hole.len() != pixels {
            return Err(MlError::Shape(format!(
                "a {side} x {side} picture needs {} values and {pixels} mask flags, got {} and {}",
                pixels * 3,
                rgb.len(),
                hole.len()
            )));
        }
        if rgb.iter().any(|v| !v.is_finite()) {
            return Err(MlError::Input("a picture value is not finite".into()));
        }
        let stop = || -> Result<()> {
            if cancel() {
                Err(MlError::Cancelled)
            } else {
                Ok(())
            }
        };

        // The input: the picture with the hole zeroed, and the mask.
        let mut x = Map::zeros(side, side, 4);
        x.data
            .par_chunks_mut(4)
            .zip(rgb.par_chunks(3))
            .zip(hole.par_iter())
            .for_each(|((dst, src), &h)| {
                if h {
                    dst.copy_from_slice(&[0.0, 0.0, 0.0, 1.0]);
                } else {
                    dst[..3].copy_from_slice(src);
                    dst[3] = 0.0;
                }
            });

        let x = self
            .init
            .forward(&x.reflect_padded(3), side + 6, side + 6, Act::Relu, None);
        stop()?;
        let x = self
            .down0
            .forward(&x.reflect_padded(1), side + 2, side + 2, Act::Relu, None);
        stop()?;
        let half = side / 2;
        let x = self
            .down1
            .forward(&x.reflect_padded(1), half + 2, half + 2, Act::Relu, None);
        stop()?;
        let quarter = side / 4;
        let x = self.down2.forward(
            &x.reflect_padded(1),
            quarter + 2,
            quarter + 2,
            Act::Relu,
            None,
        );
        let mut l = x.channels(0, LOCAL);
        let mut g = x.channels(LOCAL, LOCAL + GLOBAL);
        drop(x);
        observer("down2_local", [n, n, LOCAL], &l.data);
        observer("down2_global", [n, n, GLOBAL], &g.data);

        let spectral = Spectral::new(n);
        for (i, block) in self.blocks.iter().enumerate() {
            stop()?;
            let tag1 = format!("b{i:02}c1");
            let (a, mut sum1) = block
                .c1
                .forward(&l, &g, None, &spectral, &tag1, &mut *observer);
            relu_in_place(&mut sum1.data);
            let b = sum1;
            stop()?;
            let tag2 = format!("b{i:02}c2");
            let (l_next, mut sum2) =
                block
                    .c2
                    .forward(&a, &b, Some(&l.data), &spectral, &tag2, &mut *observer);
            drop((a, b));
            relu_then_add_in_place(&mut sum2.data, &g.data);
            l = l_next;
            g = sum2;
            if matches!(i, 0 | 8 | 17) {
                observer(&format!("block{i:02}_local"), [n, n, LOCAL], &l.data);
                observer(&format!("block{i:02}_global"), [n, n, GLOBAL], &g.data);
            }
        }

        let mut x = Map::concat(&l, &g);
        drop((l, g));
        for (i, up) in self.up.iter().enumerate() {
            stop()?;
            x = up.forward(&x, Act::Relu);
            if i == 0 {
                observer("up0", [x.h, x.w, x.c], &x.data);
            }
        }
        observer("head_in", [x.h, x.w, x.c], &x.data);
        stop()?;
        let mut out = self
            .head
            .forward(&x.reflect_padded(3), side + 6, side + 6, Act::None, None);
        drop(x);
        out.data.par_chunks_mut(1 << 14).for_each(|chunk| {
            for v in chunk {
                *v = sigmoid(*v);
            }
        });
        Ok(out.data)
    }
}
