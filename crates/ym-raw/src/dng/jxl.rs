//! JPEG XL compression of a DNG (`Compression` 52546, `docs/38-dng-input.md` section 7.3):
//! one JPEG XL codestream per strip or tile, decoded with `jxl-oxide` (pure Rust, no libjxl).
//!
//! The decoder is given the codestream and returns every channel (the colour channels, then the
//! extra channels) as `f32` planes. Integer samples are put back by multiplying with the largest
//! value of the codestream's bit depth, which is exact for 16 bits and fewer; floating-point
//! samples are taken as they are. No colour management is requested: the numbers are the codestream's own.
//!
//! **Determinism (gate G8).** The lossless (Modular) path of the decoder is integer, so its output
//! is the same on every CPU (checked on x86-64 and on aarch64 under emulation; the Apple-silicon
//! slice is DN-H3). The lossy (VarDCT, XYB) path uses floating point with SIMD code chosen at run
//! time, and it gives different bits on x86-64 and aarch64, so a stream that needs it is refused
//! with the sentence for an unknown compression (`docs/38` section 14; the DN-05 notes of section
//! 22). It also tone-maps a stream whose `intensity_target` is above 255 nits, which no raw reader
//! may do. [`decode`] accepts a single full-size frame that is Modular, not XYB, with no colour
//! transform, upsampling, filter, noise, patches or splines: every step of it is integer.

use jxl_oxide::image::BitDepth;
use jxl_oxide::{AllocTracker, JxlImage};

use super::refusal::{damaged, refuse};
use crate::error::{DngRefusal, RawError};

/// What a codestream decodes to.
pub struct Planes {
    /// Width of every plane.
    pub width: usize,
    /// Height of every plane.
    pub height: usize,
    /// Bits per sample of the codestream (for integer samples).
    pub bits: u32,
    /// True when the codestream's samples are floating-point numbers.
    pub float_samples: bool,
    /// One plane per channel (colour channels, then the extra channels), row by row.
    pub planes: Vec<Vec<f32>>,
}

/// Decodes the codestream (or container) in `bytes`. `max_samples` bounds the samples over all
/// channels that the codestream may declare, and the memory the decoder may use is bounded with it.
pub fn decode(bytes: &[u8], max_samples: usize) -> Result<Planes, RawError> {
    let tracker = AllocTracker::with_limit(max_samples.saturating_mul(24).saturating_add(64 << 20));
    let mut image = JxlImage::builder()
        .alloc_tracker(tracker)
        .read(std::io::Cursor::new(bytes))
        .map_err(|e| damaged(format!("a JPEG XL stream does not decode: {e}")))?;
    image.set_render_spot_color(false);
    let (width, height) = (image.width() as usize, image.height() as usize);
    let header = image.image_header();
    let colour_channels = if header.metadata.grayscale() { 1 } else { 3 };
    let channels = colour_channels + header.metadata.ec_info.len();
    if width == 0
        || height == 0
        || channels == 0
        || width.saturating_mul(height).saturating_mul(channels) > max_samples
    {
        return Err(damaged(
            "a JPEG XL stream is larger than its strip or tile can hold",
        ));
    }
    if !image.is_loading_done() {
        return Err(damaged("a JPEG XL stream is cut short"));
    }
    if !is_integer_path(&image) {
        return Err(refuse(DngRefusal::UnknownCompression));
    }
    let depth = header.metadata.bit_depth;
    let bits = depth.bits_per_sample();
    let float_samples = matches!(depth, BitDepth::FloatSample { .. });
    if image.num_loaded_keyframes() == 0 {
        return Err(damaged("a JPEG XL stream holds no image"));
    }
    let render = image
        .render_frame(0)
        .map_err(|e| damaged(format!("a JPEG XL stream does not decode: {e}")))?;
    if render.orientation() != 1 {
        return Err(damaged("a JPEG XL stream is rotated"));
    }
    let planes: Vec<Vec<f32>> = render
        .image_planar()
        .iter()
        .map(|p| p.buf().to_vec())
        .collect();
    if planes.is_empty() || planes.iter().any(|p| p.len() != width * height) {
        return Err(damaged("a JPEG XL stream decodes to unexpected planes"));
    }
    Ok(Planes {
        width,
        height,
        bits,
        float_samples,
        planes,
    })
}

/// True when every step that decodes the codestream is integer arithmetic (see the module
/// documentation).
fn is_integer_path(image: &JxlImage) -> bool {
    use jxl_oxide::frame::{Encoding, FrameType};
    let header = image.image_header();
    if header.metadata.xyb_encoded || image.num_loaded_frames() != 1 {
        return false;
    }
    let Some(frame) = image.frame_header(0) else {
        return false;
    };
    frame.encoding == Encoding::Modular
        && frame.frame_type == FrameType::RegularFrame
        && !frame.do_ycbcr
        && frame.upsampling == 1
        && frame.ec_upsampling.iter().all(|u| *u == 1)
        && !frame.flags.noise()
        && !frame.flags.patches()
        && !frame.flags.splines()
        && !frame.restoration_filter.gab.enabled()
        && !frame.restoration_filter.epf.enabled()
        && !frame.have_crop
}
