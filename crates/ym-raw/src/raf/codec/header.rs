//! The stream's header and tables (`docs/39a` sections 2 and 3). Every field is checked against its
//! range and against the container before anything is sized from it.

use super::{BAND_ROWS, BLOCK_WIDTH, CodecMosaic, CodecParams};
use crate::error::{CUT_SHORT, RawError};

const HEADER_LEN: usize = 16;
const SIGNATURE: [u8; 2] = [0x49, 0x53];
const XTRANS_CODE: u8 = 16;
const BAYER_CODE: u8 = 0;
const MAX_HEIGHT: usize = 16_386;
const MAX_WIDTH: usize = 16_896;
const MAX_BLOCKS: usize = 16;

/// One block's part of the strip.
pub(super) struct BlockStream<'a> {
    /// Its bit stream.
    pub(super) data: &'a [u8],
    /// The quantizer of each band; empty for a lossless stream.
    quantizers: &'a [u8],
}

impl BlockStream<'_> {
    /// The quantizer of band `band` (0 in a lossless stream).
    pub(super) fn quantizer(&self, band: usize) -> u8 {
        self.quantizers.get(band).copied().unwrap_or(0)
    }
}

/// The parsed strip.
pub(super) struct Stream<'a> {
    pub(super) bits: u16,
    pub(super) bands: usize,
    pub(super) lossless: bool,
    pub(super) xtrans: bool,
    pub(super) blocks: Vec<BlockStream<'a>>,
}

fn bad(what: &str) -> RawError {
    RawError::corrupt(format!("the compressed data's header: {what}"))
}

pub(super) fn parse<'a>(strip: &'a [u8], params: &CodecParams) -> Result<Stream<'a>, RawError> {
    let cut = || RawError::corrupt(CUT_SHORT);
    let &[
        s0,
        s1,
        flag,
        sensor,
        bits,
        height_hi,
        height_lo,
        padded_hi,
        padded_lo,
        width_hi,
        width_lo,
        block_hi,
        block_lo,
        count,
        bands_hi,
        bands_lo,
    ] = strip.first_chunk::<HEADER_LEN>().ok_or_else(cut)?;
    let be16 = |hi, lo| usize::from(u16::from_be_bytes([hi, lo]));
    let height = be16(height_hi, height_lo);
    let padded = be16(padded_hi, padded_lo);
    let width = be16(width_hi, width_lo);
    let bands = be16(bands_hi, bands_lo);
    let count = usize::from(count);
    let bits = u16::from(bits);

    if [s0, s1] != SIGNATURE {
        return Err(bad("no signature"));
    }
    let lossless = match flag {
        0 => false,
        1 => true,
        _ => return Err(bad("unknown lossless flag")),
    };
    if lossless != params.lossless {
        return Err(bad("the compression mode disagrees with the file"));
    }
    let xtrans = match sensor {
        XTRANS_CODE => true,
        BAYER_CODE => false,
        _ => return Err(bad("unknown sensor")),
    };
    if xtrans != matches!(params.mosaic, CodecMosaic::XTrans(_)) {
        return Err(bad("the sensor disagrees with the file"));
    }
    if !matches!(bits, 12 | 14 | 16) || bits != params.bits {
        return Err(bad("bits per sample"));
    }
    if !(BAND_ROWS..=MAX_HEIGHT).contains(&height)
        || !height.is_multiple_of(BAND_ROWS)
        || height != params.height
    {
        return Err(bad("height"));
    }
    if !(BLOCK_WIDTH..=MAX_WIDTH).contains(&width)
        || !width.is_multiple_of(24)
        || width != params.width
    {
        return Err(bad("width"));
    }
    if be16(block_hi, block_lo) != BLOCK_WIDTH {
        return Err(bad("block width"));
    }
    if !(1..=MAX_BLOCKS).contains(&count)
        || padded != count * BLOCK_WIDTH
        || !(width..width + BLOCK_WIDTH).contains(&padded)
    {
        return Err(bad("number of blocks"));
    }
    if bands != height / BAND_ROWS {
        return Err(bad("number of bands"));
    }

    // All three are small: at most 64, 16 * 2736 and their sum.
    let sizes_len = (4 * count).next_multiple_of(16);
    let run = if lossless {
        0
    } else {
        bands.next_multiple_of(16)
    };
    let data_at = HEADER_LEN + sizes_len + count * run;
    let sizes = strip
        .get(HEADER_LEN..HEADER_LEN + 4 * count)
        .ok_or_else(cut)?;
    let quantizers = strip.get(HEADER_LEN + sizes_len..data_at).ok_or_else(cut)?;
    let mut rest = strip.get(data_at..).ok_or_else(cut)?;

    let mut blocks = Vec::with_capacity(count);
    for (i, &size) in sizes.as_chunks::<4>().0.iter().enumerate() {
        let (data, after) = usize::try_from(u32::from_be_bytes(size))
            .ok()
            .and_then(|size| rest.split_at_checked(size))
            .ok_or_else(cut)?;
        rest = after;
        blocks.push(BlockStream {
            data,
            quantizers: if lossless {
                &[]
            } else {
                &quantizers[i * run..i * run + bands]
            },
        });
    }
    Ok(Stream {
        bits,
        bands,
        lossless,
        xtrans,
        blocks,
    })
}
