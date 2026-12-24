//! The seam for the compressed CFA stream (`docs/39-fuji-raf.md` section 2.2). The decoder is task
//! RF-03 and is written from the description in that section by someone who has seen no decoder
//! source; until then [`decode`] refuses every stream with a typed error.

use super::RafCompression;
use super::probe::RafMosaic;
use crate::error::{RafRefusal, RawError};
use crate::layout::Plane;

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
/// [`RawError::Raf`] with [`RafRefusal::CompressedNotYet`] until RF-03; then
/// [`RawError::Corrupt`] for a damaged stream.
pub fn decode(strip: &[u8], params: &StripParams) -> Result<Plane<u16>, RawError> {
    let _ = (strip, params);
    Err(RawError::Raf(RafRefusal::CompressedNotYet))
}
