//! The decoder of Fujifilm's compressed raw stream, lossless and lossy, written from
//! `docs/39a-raf-codec.md` and sample files (`docs/39-fuji-raf.md` section 2.2). The module stands
//! alone: it takes the strip and [`CodecParams`] and gives the mosaic.
//!
//! | Module | Section of 39a | What it does |
//! |---|---|---|
//! | `header` | 2, 3 | the 16-byte header, the block sizes, the quantizers, the block streams |
//! | `bits` | 9.1, 9.2 | the bit reader and the code |
//! | `quant` | 7, 9.3 to 9.5 | what a quantizer fixes, the cells, one sample |
//! | `block` | 4, 5, 6, 8 | tracks, passes and predictors of one block |
//! | `gather` | 4.3, 4.4 | from tracks to the mosaic |
//!
//! Blocks are independent and decode in parallel, each into its own columns of the one output
//! plane; the only other memory per block is its tracks and statistics (about 40 KB). The result
//! and the error do not depend on the number of threads.

// The per-sample functions are forced into the pass, which keeps the bit reader in registers
// (docs/39 section 2.2, "As built"). Their casts are between values the format bounds: samples
// and predictions are at most 2^16 - 1, a read is at most 16 bits.
#![allow(
    clippy::inline_always,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "hot path, measured; value ranges bounded by the format"
)]

mod bits;
mod block;
mod gather;
mod header;
mod quant;

use rayon::prelude::*;

use crate::error::RawError;
use crate::layout::{CfaColor, CfaPattern, Plane};

/// Columns of one block.
const BLOCK_WIDTH: usize = 768;
/// Mosaic rows of one band.
const BAND_ROWS: usize = 6;
/// Bits every block stream needs for each of its bands at least: a band decodes 4608 samples
/// (both mosaics) and each takes one bit or more.
const MIN_BITS_PER_BAND: u64 = 4608;

/// The colour filter array, as the colour of each place of its repeat at raw (0, 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodecMosaic {
    /// X-Trans: the 6 by 6 repeat, row by row (`table[row * 6 + column]`). Only the two
    /// arrangements of `docs/39a` section 4.3 can be decoded.
    XTrans([CfaColor; 36]),
    /// A 2 by 2 Bayer pattern.
    Bayer(CfaPattern),
}

/// What the container says about a compressed strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodecParams {
    /// Width of the stored readout.
    pub width: usize,
    /// Height of the stored readout.
    pub height: usize,
    /// Bits per sample: 12, 14 or 16.
    pub bits: u16,
    /// Compression mode 2 (true) or 3 (false) of the container.
    pub lossless: bool,
    /// The colour filter array.
    pub mosaic: CodecMosaic,
}

/// Decodes a compressed strip into the `width` x `height` mosaic.
///
/// # Errors
///
/// [`RawError::Corrupt`] for a header that is invalid or disagrees with `params`, a colour filter
/// array the format cannot hold, a table or block outside the strip, a block stream that ends too
/// early, or a code outside its range. With several damaged blocks the first one is reported.
pub fn decode(strip: &[u8], params: &CodecParams) -> Result<Plane<u16>, RawError> {
    let plan = gather::Plan::new(&params.mosaic)?;
    let stream = header::parse(strip, params)?;
    // Before the plane is allocated: the streams must be long enough to fill it.
    let least = stream.bands as u64 * MIN_BITS_PER_BAND;
    if stream
        .blocks
        .iter()
        .any(|b| (b.data.len() as u64) * 8 < least)
    {
        return Err(RawError::corrupt(
            "a block of the compressed data is too short",
        ));
    }
    let mut plane = Plane::<u16>::try_new(params.width, params.height)?;

    // Each block gets the parts of the rows that are its columns.
    let mut columns: Vec<Vec<&mut [u16]>> = stream
        .blocks
        .iter()
        .map(|_| Vec::with_capacity(params.height))
        .collect();
    for row in plane.data.chunks_mut(params.width) {
        for (column, part) in columns.iter_mut().zip(row.chunks_mut(BLOCK_WIDTH)) {
            column.push(part);
        }
    }

    let results: Vec<Result<(), RawError>> = columns
        .into_par_iter()
        .zip(&stream.blocks)
        .map(|(mut rows, block)| block::decode(block, &stream, &plan, &mut rows))
        .collect();
    results.into_iter().collect::<Result<(), _>>()?;
    Ok(plane)
}
