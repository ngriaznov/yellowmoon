//! DNG input: the probe and the container reader (`docs/38-dng-input.md`, milestone DN, task
//! DN-03).
//!
//! A DNG is a TIFF (classic or BigTIFF) whose raw image is a colour filter array mosaic or a
//! LinearRaw image, with the colour description in the file. This module reads it with our own
//! walker and decoders, from the DNG specification 1.7.1 and TIFF 6.0 only.
//!
//! | Module | What |
//! |---|---|
//! | [`container`] | the TIFF and BigTIFF walker: directories, `SubIFDs`, EXIF, bounded typed reads |
//! | [`cfa`] | [`CfaLayout`]: the mosaic read strictly from `CFARepeatPatternDim`, `CFAPattern`, `CFAPlaneColor` and `CFALayout`; no fallback to RGGB |
//! | [`levels`] | black and white levels per phase, `LinearizationTable` |
//! | [`mod@probe`] | [`DngInfo`]: the kind, the raw IFD choice, storage, levels, crops, orientation, the colour tags, the private data and the opcode lists |
//! | [`read`] | the pixels: compression 1 and 7, strips and tiles, planar and chunky, `RowInterleaveFactor` |
//!
//! # Entry points
//!
//! - [`probe_source`] and [`probe_bytes`]: [`DngInfo`] without decoding pixels.
//! - [`decode_source`] and [`decode_bytes`]: [`DngImage`], the stored samples with their
//!   description, for every layout the reader knows.
//! - The ARW entry points, [`crate::metadata::probe`] and [`crate::decode::decode`], take a DNG
//!   too: they return [`crate::metadata::RawMetadata`] and [`crate::decode::RawImage`] in the shape
//!   the pipeline already consumes: every layout of `docs/38` section 6.2 becomes a
//!   [`crate::layout::Layout`] (see the `adapter` module for the table), with the 2 by 2 three-plane
//!   mosaics and the binned block mosaics on the existing Bayer path.
//!
//! Compressions read: uncompressed, lossless JPEG, Deflate with its predictors, lossy JPEG and
//! lossless (Modular) JPEG XL; samples may be integers of 1 to 16, 24 or 32 bits or floats of 16,
//! 24 or 32 bits (`DN-05`, [`samples`]). Lossy JPEG XL is refused (`docs/38` section 22).
//!
//! What is not here: the Sony route (`DN-06`), the matrix route (`DN-07`), the generic demosaic
//! (`DN-09`) and the opcodes (`DN-10`).

use std::path::Path;

use crate::error::RawError;
use crate::tiff::{FileSource, MemSource};

pub(crate) mod adapter;
pub mod cfa;
pub mod container;
mod floats;
pub mod fuji;
mod jpeg;
mod jxl;
pub mod lens;
pub mod levels;
pub mod opcodes;
pub mod probe;
pub mod read;
mod refusal;
pub mod samples;
pub mod sony;
#[cfg(test)]
mod tests;

pub use cfa::{BayerRoles, CfaLayout, PlaneColor, Stagger};
pub use levels::{Levels, PhaseLevels};
pub use probe::{
    ColourTags, DngExif, DngInfo, DngKind, FileKind, RawLayout, classify_kind,
    classify_kind_with_maker_note, is_sony_body, probe_source, sniff,
};
pub use read::{DngImage, DngPixels, decode_pixels};

/// Reads what the DNG at `path` says about itself, without decoding pixels.
pub fn probe(path: impl AsRef<Path>) -> Result<DngInfo, RawError> {
    probe_source(&FileSource::open(path.as_ref())?)
}

/// Like [`fn@probe`], for a DNG held in memory.
pub fn probe_bytes(bytes: &[u8]) -> Result<DngInfo, RawError> {
    probe_source(&MemSource(bytes))
}

/// Decodes the DNG held in `src`.
pub fn decode_source(src: &dyn crate::tiff::ByteSource) -> Result<DngImage, RawError> {
    let info = probe_source(src)?;
    let data = decode_pixels(src, &info)?;
    Ok(DngImage { info, data })
}

/// Decodes the DNG at `path`.
pub fn decode(path: impl AsRef<Path>) -> Result<DngImage, RawError> {
    decode_source(&FileSource::open(path.as_ref())?)
}

/// Like [`decode`], for a DNG held in memory.
pub fn decode_bytes(bytes: &[u8]) -> Result<DngImage, RawError> {
    decode_source(&MemSource(bytes))
}

/// The ARW-shaped metadata of the DNG in `source`, for [`crate::metadata::probe_source`].
pub(crate) fn probe_dng_metadata(
    source: &dyn crate::tiff::ByteSource,
) -> Result<crate::metadata::RawMetadata, RawError> {
    adapter::probe(source)
}

/// The ARW-shaped image of a probed DNG, for [`crate::decode::decode_with_metadata`].
pub(crate) fn decode_dng_image(
    source: &dyn crate::tiff::ByteSource,
    meta: crate::metadata::RawMetadata,
    options: &crate::decode::DecodeOptions,
) -> Result<crate::decode::RawImage, RawError> {
    adapter::decode(source, meta, options)
}

/// The layout a probed DNG decodes to for the block-mosaic choice `block`
/// ([`crate::layout::BlockCfa`]), without decoding pixels.
pub fn layout_of(info: &DngInfo, block: crate::layout::BlockCfa) -> crate::layout::Layout {
    adapter::layout_of(info, block)
}

/// The mosaic of a DNG that is not a 2 by 2 Bayer mosaic, for `ym info` (`docs/10`): the colour
/// letters (R, G, B, C, M, Y, W) of its smallest repeat, row by row with `/` between the rows
/// (X-Trans is six rows of six), `mono` for one plane and `none` for LinearRaw, which has no
/// mosaic. `None` for a Bayer mosaic, whose [`CfaPattern`](crate::layout::CfaPattern) says it.
#[must_use]
pub fn mosaic_name(info: &DngInfo) -> Option<String> {
    let probe::RawLayout::Cfa(layout) = &info.layout else {
        return Some("none".to_owned());
    };
    if layout.planes == 1 {
        return Some("mono".to_owned());
    }
    let repeat = layout.reduced();
    if repeat.bayer_roles().is_some() {
        return None;
    }
    let letter = |plane: &u8| match repeat.plane_colors.get(usize::from(*plane)) {
        Some(cfa::PlaneColor::Red) => 'R',
        Some(cfa::PlaneColor::Green) => 'G',
        Some(cfa::PlaneColor::Blue) => 'B',
        Some(cfa::PlaneColor::Cyan) => 'C',
        Some(cfa::PlaneColor::Magenta) => 'M',
        Some(cfa::PlaneColor::Yellow) => 'Y',
        Some(cfa::PlaneColor::White) => 'W',
        _ => '?',
    };
    let rows: Vec<String> = repeat
        .plane_of
        .chunks(usize::from(repeat.cols).max(1))
        .map(|row| row.iter().map(letter).collect())
        .collect();
    Some(rows.join("/"))
}

/// The line the camera card adds for the layout of a DNG ("Quad Bayer: binned to 12 MP", "Black and
/// white raw. Colour controls do not apply."), or `None` when the layout needs no word.
pub fn layout_line(info: &DngInfo, block: crate::layout::BlockCfa) -> Option<String> {
    adapter::layout_line(info, block)
}
