//! Lossy JPEG compression of a DNG (`Compression` 34892, `docs/38-dng-input.md` section 7.3):
//! baseline JPEG streams of 8-bit samples, one stream per strip or tile, decoded with `zune-jpeg`.
//!
//! A stream of three components is converted to RGB as the JPEG itself says (YCbCr by default; an
//! Adobe marker with transform 0 means the components already are RGB); a stream of one component
//! is grey. The SIMD paths of the decoder are off so that the pixels do not depend on the CPU
//! (`AGENTS.md` rule 8). The samples are what the stream decodes to: a `LinearizationTable`, if
//! the file has one, is applied afterwards by the reader.

use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use super::refusal::damaged;
use crate::error::RawError;

/// Decodes one strip or tile: `width` by `rows` pixels of `samples` (1 or 3) components, as
/// unsigned values, interleaved by pixel. `max_samples` bounds what the stream may claim before
/// anything is allocated.
pub fn decode(
    bytes: &[u8],
    width: usize,
    rows: usize,
    samples: usize,
    max_samples: usize,
) -> Result<Vec<u16>, RawError> {
    let out_space = match samples {
        1 => ColorSpace::Luma,
        3 => ColorSpace::RGB,
        _ => {
            return Err(damaged(
                "lossy JPEG compression holds one or three samples per pixel",
            ));
        }
    };
    let options = DecoderOptions::default()
        .set_use_unsafe(false)
        .set_strict_mode(false)
        .set_max_width(width.max(1))
        .set_max_height(rows.max(1))
        .jpeg_set_out_colorspace(out_space);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder
        .decode_headers()
        .map_err(|_| damaged("a lossy JPEG stream does not decode"))?;
    let info = decoder
        .info()
        .ok_or_else(|| damaged("a lossy JPEG stream has no header"))?;
    let (w, h) = (usize::from(info.width), usize::from(info.height));
    if usize::from(info.components) != samples {
        return Err(damaged(
            "a lossy JPEG stream has a different number of components than the image",
        ));
    }
    if w != width || h < rows || w.saturating_mul(h).saturating_mul(samples) > max_samples {
        return Err(damaged(
            "a lossy JPEG stream does not match the size of its tile",
        ));
    }
    let data = decoder
        .decode()
        .map_err(|_| damaged("a lossy JPEG stream does not decode"))?;
    if data.len() < w * rows * samples {
        return Err(damaged("a lossy JPEG stream decodes to too few samples"));
    }
    Ok(data[..w * rows * samples]
        .iter()
        .map(|v| u16::from(*v))
        .collect())
}
