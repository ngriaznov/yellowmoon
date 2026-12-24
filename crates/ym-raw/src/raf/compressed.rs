//! The compressed CFA strip: the container's words turned into those of [`super::codec`], which
//! decodes the stream (`docs/39-fuji-raf.md` section 2.2).

use super::RafCompression;
use super::codec::{self, CodecMosaic, CodecParams};
use super::probe::RafMosaic;
use crate::error::RawError;
use crate::layout::{CfaColor, Plane};

/// What the decoder of a compressed strip needs to know, besides the strip itself (which begins
/// with its own 16-byte header).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StripParams {
    /// Width of the stored readout.
    pub width: usize,
    /// Height of the stored readout.
    pub height: usize,
    /// Bits per sample: 12, 14 or 16.
    pub bits: u16,
    /// The colour filter array.
    pub mosaic: RafMosaic,
    /// Lossless or lossy.
    pub compression: RafCompression,
}

/// Decodes a compressed strip into the `width` x `height` mosaic.
///
/// # Errors
///
/// [`RawError::Corrupt`] for a damaged stream, a stream that disagrees with `params`, an X-Trans
/// arrangement the format cannot hold, or `params` of an uncompressed file.
pub fn decode(strip: &[u8], params: &StripParams) -> Result<Plane<u16>, RawError> {
    let lossless = match params.compression {
        RafCompression::Lossless => true,
        RafCompression::Lossy => false,
        RafCompression::Uncompressed => {
            return Err(RawError::corrupt("the raw data is not compressed"));
        }
    };
    let mosaic = match &params.mosaic {
        RafMosaic::Bayer { pattern } => CodecMosaic::Bayer(*pattern),
        RafMosaic::XTrans { table } => {
            let colors: Option<Vec<CfaColor>> = table
                .iter()
                .map(|&code| CfaColor::from_tiff_code(code))
                .collect();
            colors
                .and_then(|c| <[CfaColor; 36]>::try_from(c).ok())
                .map(CodecMosaic::XTrans)
                .ok_or_else(|| RawError::corrupt("the X-Trans table is damaged"))?
        }
    };
    codec::decode(
        strip,
        &CodecParams {
            width: params.width,
            height: params.height,
            bits: params.bits,
            lossless,
            mosaic,
        },
    )
}
