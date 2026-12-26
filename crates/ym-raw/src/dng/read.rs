//! The pixel reader of the DNG decoder: compressions 1 (uncompressed), 7 (lossless JPEG), 8
//! (Deflate with its predictors), 34892 (lossy JPEG) and 52546 (JPEG XL) for CFA and LinearRaw
//! images (`docs/38-dng-input.md` sections 7.2 to 7.5).
//!
//! The result is the stored image, chunky (`SamplesPerPixel` samples per pixel, interleaved): as
//! unsigned 16-bit codes, the samples themselves after the `LinearizationTable`, if there is one,
//! for integers of 16 bits or fewer, and as `f32` in the units of the file for floating-point and
//! wider samples (see [`super::samples`] and `docs/38` section 32). Levels, the
//! `ActiveArea` and the default crop are **not** applied to the samples: they are described by
//! [`DngInfo`] and applied by the pipeline, exactly as it does for an ARW.
//!
//! # Storage
//!
//! Strips and tiles are one mechanism: a strip is a tile as wide as the image. A tile need not
//! divide the image; edge tiles are stored whole and cropped. With `PlanarConfiguration` 2 every
//! plane has its own tiles or strips (all of plane 0, then plane 1, ...) and is interleaved after
//! decoding. `RowInterleaveFactor` `k` is undone per tile: the rows `0, k, 2k, ...` come first,
//! then `1, k + 1, ...`.
//!
//! # Lossless JPEG
//!
//! One stream per tile or strip, decoded by our own decoder ([`crate::decode::ljpeg`]). A
//! stream with `N` components is put back as the specification describes (section "Lossless JPEG
//! compression" of the DNG specification):
//!
//! - `N` equal to the samples of a chunky chunk: component `c` is sample `c` of each pixel
//!   (LinearRaw, or a one-component mosaic);
//! - a mosaic stored with 2 or 4 components: the frame is `N` times narrower than the tile and
//!   component `c` of frame pixel `j` is the tile sample at column `N * j + c` of the same row;
//! - a mosaic stored with 4 components in a frame half the tile's width and half its height: the
//!   quad layout of the Sony files; component `c` of frame pixel `(j, i)` is the tile sample at
//!   `(2j + (c & 1), 2i + (c >> 1))`.
//!
//! - any other frame (any shape and number of components) that holds exactly as many samples as
//!   the chunk, `N * width * height = tile width * rows * samples per pixel`: the samples of the
//!   frame in raster order (row by row, the components of a pixel in turn) are the samples of the
//!   chunk in raster order. The DNG specification states no rule for such a frame; the frame is
//!   then only the carrier of the sample sequence, and the only reading that does not move a
//!   sample relative to its neighbours is the raster one. A count that differs is damage.
//!
//! Deflate, lossy JPEG and JPEG XL streams are cut the same way as the lossless JPEG ones; a JPEG
//! XL stream is put back like a lossless JPEG stream of the same number of channels.
//!
//! A frame whose sample count differs from the chunk's, a subsampled component or a count that
//! overflows is damage. Every size is checked before it allocates: a tile or strip may not
//! decode to more samples than its nominal size (plus a small margin), and the whole image is held
//! to [`super::probe::SAMPLE_CEILING`].

use rayon::prelude::*;

use super::opcodes;
use super::probe::{
    COMPRESSION_DEFLATE, COMPRESSION_JPEG_XL, COMPRESSION_LJPEG, COMPRESSION_LOSSY_JPEG,
    COMPRESSION_NONE, DngInfo, SAMPLE_CEILING,
};
use super::refusal::{damaged, refuse};
use super::samples::{SampleFormat, float_value, predictor, undo_float_row, undo_horizontal};
use super::{jpeg, jxl};
use crate::decode::ljpeg;
use crate::error::{DngRefusal, RawError};
use crate::metadata::RawStorage;
use crate::tiff::ByteSource;

/// How many strips or tiles are decoded at once. Bounds the memory the decoder holds beyond the
/// image itself.
const BATCH: usize = 32;

/// The stored samples of a DNG: 16-bit codes, or `f32` values in file units for floating-point and
/// wider samples ([`DngInfo::is_wide`]).
#[derive(Clone, Debug, PartialEq)]
pub enum DngPixels {
    /// Integers of 16 bits or fewer, after the `LinearizationTable`.
    U16(Vec<u16>),
    /// Floating-point samples and integers of 17 to 32 bits, in file units.
    F32(Vec<f32>),
}

impl DngPixels {
    /// Number of samples.
    pub fn len(&self) -> usize {
        match self {
            DngPixels::U16(v) => v.len(),
            DngPixels::F32(v) => v.len(),
        }
    }

    /// True for no samples.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The 16-bit samples, for a file that has them.
    pub fn as_u16(&self) -> Option<&[u16]> {
        match self {
            DngPixels::U16(v) => Some(v),
            DngPixels::F32(_) => None,
        }
    }

    /// The `f32` samples, for a file that has them.
    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            DngPixels::F32(v) => Some(v),
            DngPixels::U16(_) => None,
        }
    }
}

impl PartialEq<Vec<u16>> for DngPixels {
    fn eq(&self, other: &Vec<u16>) -> bool {
        self.as_u16() == Some(other.as_slice())
    }
}

impl PartialEq<Vec<f32>> for DngPixels {
    fn eq(&self, other: &Vec<f32>) -> bool {
        self.as_f32() == Some(other.as_slice())
    }
}

/// A decoded DNG: the description and the stored samples.
#[derive(Clone, Debug)]
pub struct DngImage {
    /// What the probe found.
    pub info: DngInfo,
    /// `width * height * used_samples` samples, row by row, interleaved by pixel, after the
    /// `LinearizationTable`. The whole stored image: margins and masked pixels included.
    pub data: DngPixels,
}

impl DngImage {
    /// Samples per pixel of [`DngImage::data`] ([`DngInfo::used_samples`]).
    pub fn samples_per_pixel(&self) -> usize {
        usize::from(self.info.used_samples())
    }

    /// The index in [`DngImage::data`] of the sample of plane `plane` at column `x`, row `y`.
    fn index(&self, x: u32, y: u32, plane: usize) -> Option<usize> {
        if x >= self.info.width || y >= self.info.height || plane >= self.samples_per_pixel() {
            return None;
        }
        Some(
            (y as usize * self.info.width as usize + x as usize) * self.samples_per_pixel() + plane,
        )
    }

    /// The 16-bit sample of plane `plane` at column `x`, row `y` of the stored image (`None` for a
    /// file with `f32` samples, or outside the image).
    pub fn sample(&self, x: u32, y: u32, plane: usize) -> Option<u16> {
        self.data.as_u16()?.get(self.index(x, y, plane)?).copied()
    }

    /// The `f32` sample of plane `plane` at column `x`, row `y` (`None` for a file with 16-bit
    /// samples, or outside the image).
    pub fn sample_f32(&self, x: u32, y: u32, plane: usize) -> Option<f32> {
        self.data.as_f32()?.get(self.index(x, y, plane)?).copied()
    }

    /// The 16-bit samples of the rectangle `area` (in the coordinates of the stored image), row by
    /// row. `None` when the rectangle is not inside the image or the file has `f32` samples.
    pub fn rect(&self, area: crate::layout::Rect) -> Option<Vec<u16>> {
        if !area.fits_in(self.info.width, self.info.height) {
            return None;
        }
        let data = self.data.as_u16()?;
        let spp = self.samples_per_pixel();
        let row_len = area.width as usize * spp;
        let mut out = Vec::with_capacity(row_len * area.height as usize);
        for y in area.y..area.y + area.height {
            let start = (y as usize * self.info.width as usize + area.x as usize) * spp;
            out.extend_from_slice(data.get(start..start + row_len)?);
        }
        Some(out)
    }
}

/// One strip or tile of the stored image.
#[derive(Clone, Copy, Debug)]
struct Chunk {
    /// Column and row of the first pixel in the stored image.
    x0: usize,
    y0: usize,
    /// The nominal size of the decoded chunk (a whole tile, or a whole strip of `RowsPerStrip`).
    nominal_w: usize,
    nominal_h: usize,
    /// The rows of the chunk that belong to the image (the last strip may be shorter).
    rows: usize,
    /// For a planar file the plane this chunk holds.
    plane: Option<usize>,
    offset: u64,
    len: u64,
    /// The bytes from `offset` to the next chunk's offset (`u64::MAX` for the last one in the file's order): what an
    /// uncompressed chunk may read past a `StripByteCounts` that is too small without touching another chunk.
    room: u64,
}

fn chunks_of(info: &DngInfo) -> Vec<Chunk> {
    let (w, h) = (info.width as usize, info.height as usize);
    // A planar mosaic with several samples per pixel is read from plane 0 only: the other planes' chunks are never
    // touched.
    let planes = if info.planar {
        usize::from(info.used_samples())
    } else {
        1
    };
    let (offsets, counts) = info.storage.chunks();
    let mut out = Vec::with_capacity(offsets.len());
    match &info.storage {
        RawStorage::Tiles {
            tile_width,
            tile_length,
            ..
        } => {
            let (tw, tl) = (*tile_width as usize, *tile_length as usize);
            let (across, down) = (w.div_ceil(tw), h.div_ceil(tl));
            for plane in 0..planes {
                for ty in 0..down {
                    for tx in 0..across {
                        let i = plane * across * down + ty * across + tx;
                        out.push(Chunk {
                            x0: tx * tw,
                            y0: ty * tl,
                            nominal_w: tw,
                            nominal_h: tl,
                            rows: tl.min(h - ty * tl),
                            plane: info.planar.then_some(plane),
                            offset: offsets[i],
                            len: counts[i],
                            room: u64::MAX,
                        });
                    }
                }
            }
        }
        RawStorage::Strips { rows_per_strip, .. } => {
            let rps = *rows_per_strip as usize;
            let strips = h.div_ceil(rps);
            for plane in 0..planes {
                for s in 0..strips {
                    let i = plane * strips + s;
                    out.push(Chunk {
                        x0: 0,
                        y0: s * rps,
                        nominal_w: w,
                        nominal_h: rps,
                        rows: rps.min(h - s * rps),
                        plane: info.planar.then_some(plane),
                        offset: offsets[i],
                        len: counts[i],
                        room: u64::MAX,
                    });
                }
            }
        }
    }
    // The room of each chunk: up to the nearest offset that follows it.
    let mut starts: Vec<u64> = out.iter().map(|c| c.offset).collect();
    starts.sort_unstable();
    for chunk in &mut out {
        let at = starts.partition_point(|&o| o <= chunk.offset);
        if let Some(next) = starts.get(at) {
            chunk.room = next - chunk.offset;
        }
    }
    out
}

/// The samples of one chunk as the decoders make them.
enum Samples {
    /// Unsigned integers of 16 bits or fewer.
    Int(Vec<u16>),
    /// Unsigned integers of 24 or 32 bits.
    Wide(Vec<u32>),
    /// Floating-point numbers (16, 24 or 32 bits in the file).
    Float(Vec<f32>),
}

/// One decoded chunk: 16-bit codes or `f32` values in file units.
enum ChunkPixels {
    U16(Vec<u16>),
    F32(Vec<f32>),
}

/// Unpacks uncompressed samples of 1 to 16 bits. Rows start on a byte boundary; samples that are
/// not 8 or 16 bits wide are packed most significant bit first, whatever the byte order of the
/// file; 16-bit samples follow the byte order of the file.
fn unpack_uncompressed(
    bytes: &[u8],
    bits: u16,
    little_endian: bool,
    row_samples: usize,
    rows: usize,
) -> Result<Vec<u16>, RawError> {
    let row_bytes = (row_samples * usize::from(bits)).div_ceil(8);
    let needed = row_bytes * rows;
    if bytes.len() < needed {
        return Err(damaged(
            "a strip or tile holds fewer bytes than its size needs (the file is cut short)",
        ));
    }
    let mut out = Vec::with_capacity(row_samples * rows);
    for row in bytes[..needed].chunks_exact(row_bytes.max(1)) {
        match bits {
            8 => out.extend(row.iter().map(|b| u16::from(*b))),
            16 => out.extend(row.chunks_exact(2).map(|c| {
                if little_endian {
                    u16::from_le_bytes([c[0], c[1]])
                } else {
                    u16::from_be_bytes([c[0], c[1]])
                }
            })),
            _ => {
                let mut acc = 0u32;
                let mut have = 0u32;
                let mut bytes = row.iter();
                for _ in 0..row_samples {
                    while have < u32::from(bits) {
                        acc = (acc << 8) | u32::from(*bytes.next().unwrap_or(&0));
                        have += 8;
                    }
                    have -= u32::from(bits);
                    out.push(((acc >> have) & ((1u32 << bits) - 1)) as u16);
                    acc &= (1u32 << have) - 1;
                }
            }
        }
    }
    Ok(out)
}

/// The bit pattern of each sample of `bytes_per_sample` (2, 3 or 4) bytes.
fn patterns(
    bytes: &[u8],
    bytes_per_sample: usize,
    little_endian: bool,
) -> impl Iterator<Item = u32> {
    bytes.chunks_exact(bytes_per_sample).map(move |c| {
        let mut v = 0u32;
        if little_endian {
            for b in c.iter().rev() {
                v = v << 8 | u32::from(*b);
            }
        } else {
            for b in c {
                v = v << 8 | u32::from(*b);
            }
        }
        v
    })
}

/// Unpacks the bytes of an uncompressed or inflated chunk (`little_endian` is the byte order of
/// the samples in `bytes`).
fn unpack(
    info: &DngInfo,
    bytes: &[u8],
    little_endian: bool,
    row_samples: usize,
    rows: usize,
) -> Result<Samples, RawError> {
    let bits = info.bits_per_sample;
    if bits <= 16 && info.sample_format == SampleFormat::UnsignedInt {
        return unpack_uncompressed(bytes, bits, little_endian, row_samples, rows)
            .map(Samples::Int);
    }
    let bps = usize::from(bits / 8);
    let needed = row_samples * rows * bps;
    if bytes.len() < needed {
        return Err(damaged(
            "a strip or tile holds fewer bytes than its size needs (the file is cut short)",
        ));
    }
    let bytes = &bytes[..needed];
    Ok(match info.sample_format {
        SampleFormat::UnsignedInt => Samples::Wide(patterns(bytes, bps, little_endian).collect()),
        SampleFormat::Float => Samples::Float(
            patterns(bytes, bps, little_endian)
                .map(|p| float_value(bits, p) as f32)
                .collect(),
        ),
    })
}

/// Inflates a zlib stream to exactly `expected` bytes.
fn inflate(bytes: &[u8], expected: usize) -> Result<Vec<u8>, RawError> {
    use std::io::Read;
    let mut inflated = Vec::new();
    // Deflate cannot expand a stream by more than 1032 times, so a header that claims a huge
    // strip over a few bytes does not get its memory reserved; a stream that does expand grows
    // the buffer as it is read.
    inflated
        .try_reserve_exact(expected.min(bytes.len().saturating_mul(1032).saturating_add(1024)))
        .map_err(|_| refuse(DngRefusal::TooLarge))?;
    // Never more than the size needs, whatever the stream claims.
    flate2::read::ZlibDecoder::new(bytes)
        .take(expected as u64)
        .read_to_end(&mut inflated)
        .map_err(|_| damaged("a Deflate stream does not decode"))?;
    if inflated.len() < expected {
        return Err(damaged(
            "a Deflate stream holds fewer bytes than its strip or tile needs",
        ));
    }
    Ok(inflated)
}

/// Inflates a Deflate (zlib) chunk to exactly the bytes its size needs, undoes the predictor and
/// unpacks the samples.
fn decode_deflate(
    info: &DngInfo,
    bytes: &[u8],
    row_samples: usize,
    rows: usize,
    spp: usize,
) -> Result<Samples, RawError> {
    let row_bytes = (row_samples * usize::from(info.bits_per_sample)).div_ceil(8);
    let expected = row_bytes
        .checked_mul(rows)
        .ok_or_else(|| damaged("a strip or tile is too large"))?;
    let mut inflated = inflate(bytes, expected)?;
    let bps = usize::from(info.bits_per_sample / 8);
    let step_columns = predictor::column_step(info.predictor);
    if predictor::is_float(info.predictor) {
        // Byte planes, most significant first, each byte stored as the difference to the one
        // `step` bytes before it; the result is big-endian groups.
        let mut out = vec![0u8; expected];
        for (row, row_out) in inflated
            .chunks_exact_mut(row_bytes.max(1))
            .zip(out.chunks_exact_mut(row_bytes.max(1)))
        {
            undo_float_row(row, bps, spp * step_columns, row_out);
        }
        return unpack(info, &out, false, row_samples, rows);
    }
    if predictor::is_horizontal(info.predictor) {
        for row in inflated.chunks_exact_mut(row_bytes.max(1)) {
            undo_horizontal(row, bps, info.little_endian, spp * step_columns);
        }
    }
    unpack(
        info,
        &inflated,
        info.sample_little_endian(),
        row_samples,
        rows,
    )
}

/// Puts the `n` components of a decoded stream (each `fw` by `fh`, read through `comp(c, x, y)`)
/// back into a chunk of `cw` by `rows` pixels with `s` samples each (see the module
/// documentation).
fn reassemble<T: Copy + Default>(
    n: usize,
    (fw, fh): (usize, usize),
    comp: &dyn Fn(usize, usize, usize) -> T,
    cw: usize,
    rows: usize,
    s: usize,
) -> Result<Vec<T>, RawError> {
    // Which way the components go back, decided before anything is allocated: a stream that does
    // not fit its chunk must not cost the chunk's memory (a forged header can claim a chunk of
    // gigabytes over a stream of a few bytes).
    enum Way {
        PerSample,
        Columns,
        Quad,
        Raster,
    }
    let way = if n == s && fw == cw && fh >= rows {
        // One component per sample of a pixel.
        Way::PerSample
    } else if s == 1 && (n == 2 || n == 4) && fw * n == cw && fh >= rows {
        // Horizontal pairs (or quadruples) of mosaic samples.
        Way::Columns
    } else if s == 1 && n == 4 && fw * 2 == cw && fh * 2 >= rows {
        // A 2 by 2 quad per frame pixel.
        Way::Quad
    } else if n
        .checked_mul(fw)
        .and_then(|v| v.checked_mul(fh))
        .is_some_and(|frame| frame == cw * rows * s)
    {
        // A frame of another shape that holds exactly the tile's samples: the frame is only the
        // carrier of the sample sequence, in raster order (see the module documentation).
        Way::Raster
    } else {
        return Err(damaged(format!(
            "a compressed stream of {n} components and {fw} by {fh} does not fit a {cw} by {rows} tile of {s} samples per pixel"
        )));
    };
    let mut out = vec![T::default(); cw * rows * s];
    match way {
        Way::PerSample => {
            for y in 0..rows {
                for x in 0..cw {
                    for c in 0..n {
                        out[(y * cw + x) * s + c] = comp(c, x, y);
                    }
                }
            }
        }
        Way::Columns => {
            for y in 0..rows {
                for x in 0..fw {
                    for c in 0..n {
                        out[y * cw + x * n + c] = comp(c, x, y);
                    }
                }
            }
        }
        Way::Raster => {
            // Sample `i` of the frame in raster order (row by row, the components of a pixel in turn)
            // is sample `i` of the tile in raster order.
            for (i, slot) in out.iter_mut().enumerate() {
                let (c, pixel) = (i % n, i / n);
                *slot = comp(c, pixel % fw, pixel / fw);
            }
        }
        Way::Quad => {
            for y in 0..rows {
                for x in 0..cw {
                    let c = (y & 1) * 2 + (x & 1);
                    out[y * cw + x] = comp(c, x / 2, y / 2);
                }
            }
        }
    }
    Ok(out)
}

/// The components of a lossless JPEG stream put back into a chunk.
fn reassemble_ljpeg(
    decoded: &ljpeg::Decoded,
    cw: usize,
    rows: usize,
    s: usize,
) -> Result<Vec<u16>, RawError> {
    let (fw, fh) = (decoded.width, decoded.height);
    if decoded
        .planes
        .iter()
        .any(|p| p.h != 1 || p.v != 1 || p.width < fw || p.height < fh)
    {
        return Err(damaged("a lossless JPEG stream uses subsampled components"));
    }
    let comp = |c: usize, x: usize, y: usize| -> u16 {
        let plane = &decoded.planes[c];
        plane.data.get(y * plane.width + x).copied().unwrap_or(0)
    };
    reassemble(decoded.planes.len(), (fw, fh), &comp, cw, rows, s)
}

/// Decodes a JPEG XL chunk: the channels of the stream are put back like the components of a
/// lossless JPEG stream.
fn decode_jxl(
    info: &DngInfo,
    bytes: &[u8],
    cw: usize,
    rows: usize,
    s: usize,
    max_samples: usize,
) -> Result<Samples, RawError> {
    let decoded = jxl::decode(bytes, max_samples)?;
    let n = decoded.planes.len();
    let (fw, fh) = (decoded.width, decoded.height);
    let plane = |c: usize, x: usize, y: usize| decoded.planes[c][y * fw + x];
    if info.sample_format == SampleFormat::Float {
        if !decoded.float_samples {
            return Err(damaged(
                "a JPEG XL stream holds integers where the DNG says floating point",
            ));
        }
        return reassemble(n, (fw, fh), &plane, cw, rows, s).map(Samples::Float);
    }
    // Integers: the stream's value 1.0 is its largest integer.
    let top = f64::from(((1u64 << decoded.bits.min(16)) - 1) as u32);
    if decoded.float_samples || decoded.bits > 16 || decoded.bits == 0 {
        return Err(damaged(
            "a JPEG XL stream holds samples that are not integers of 16 bits or fewer",
        ));
    }
    let int = |c: usize, x: usize, y: usize| -> u16 {
        (f64::from(plane(c, x, y)) * top)
            .round()
            .clamp(0.0, 65_535.0) as u16
    };
    reassemble(n, (fw, fh), &int, cw, rows, s).map(Samples::Int)
}

/// Undoes `RowInterleaveFactor` `k` on `rows` rows of `row_len` samples.
fn undo_row_interleave<T: Copy + Default>(
    data: &mut Vec<T>,
    row_len: usize,
    rows: usize,
    k: usize,
) {
    if k <= 1 || rows <= 1 {
        return;
    }
    let mut out = vec![T::default(); data.len()];
    let mut stored = 0usize;
    for phase in 0..k {
        let mut row = phase;
        while row < rows {
            out[row * row_len..(row + 1) * row_len]
                .copy_from_slice(&data[stored * row_len..(stored + 1) * row_len]);
            stored += 1;
            row += k;
        }
    }
    *data = out;
}

fn decode_chunk(
    src: &dyn ByteSource,
    info: &DngInfo,
    chunk: &Chunk,
    defer_table: bool,
) -> Result<ChunkPixels, RawError> {
    let s = if info.planar {
        1
    } else {
        usize::from(info.samples_per_pixel)
    };
    let nominal_samples = chunk.nominal_w * chunk.nominal_h * s;
    // A strip or tile never needs more than a few bytes per sample; a byte count far beyond that
    // is a forged one.
    let byte_limit = (nominal_samples as u64).saturating_mul(5) + (1 << 16);
    if chunk.len > byte_limit {
        return Err(damaged(
            "a strip or tile claims more bytes than its size can hold",
        ));
    }
    // An uncompressed chunk is as long as its geometry says (TIFF 6.0: `ImageWidth`, `BitsPerSample`,
    // `SamplesPerPixel` and the rows). A `StripByteCounts` below that is a conflict between two tags; it is resolved
    // by the geometry when the file holds those bytes between this chunk and the next one (or the end of the file),
    // so another chunk's data is never read. Otherwise the chunk is short and unpack refuses it.
    let mut len = chunk.len;
    if info.compression == COMPRESSION_NONE {
        let stored_rows = if matches!(info.storage, RawStorage::Tiles { .. }) {
            chunk.nominal_h
        } else {
            chunk.rows
        };
        let row_bytes = (chunk.nominal_w * s * usize::from(info.bits_per_sample)).div_ceil(8);
        let needed = (row_bytes as u64).saturating_mul(stored_rows as u64);
        let room = chunk.room.min(src.len().saturating_sub(chunk.offset));
        if len < needed && needed <= room && needed <= byte_limit {
            len = needed;
        }
    }
    let mut bytes = vec![0u8; len as usize];
    src.read_at(chunk.offset, &mut bytes).map_err(|error| {
        if error.kind() == std::io::ErrorKind::UnexpectedEof {
            damaged("a strip or tile lies beyond the end of the file (the file is cut short)")
        } else {
            RawError::Io(error)
        }
    })?;
    if info.fill_order_reversed {
        bytes.iter_mut().for_each(|b| *b = b.reverse_bits());
    }
    // The rows stored: the whole tile, or the rows of the strip.
    let stored_rows = if matches!(info.storage, RawStorage::Tiles { .. }) {
        chunk.nominal_h
    } else {
        chunk.rows
    };
    let max_samples = nominal_samples + (1 << 12);
    let mut samples = match info.compression {
        COMPRESSION_NONE => unpack(
            info,
            &bytes,
            info.sample_little_endian(),
            chunk.nominal_w * s,
            stored_rows,
        )?,
        COMPRESSION_DEFLATE => decode_deflate(info, &bytes, chunk.nominal_w * s, stored_rows, s)?,
        COMPRESSION_LJPEG => {
            let options = ljpeg::Options {
                max_samples,
                sony_420_quirk: false,
                // DNG versions before 1.1.0.0 code the 16-bit difference with 16 more bits (`docs/38` section 21).
                sixteen_extra_bits: info.dng_version < [1, 1, 0, 0],
            };
            let decoded = ljpeg::decode(&bytes, &options).map_err(|error| {
                damaged(
                    error
                        .detail()
                        .unwrap_or_else(|| "a lossless JPEG stream does not decode".to_owned()),
                )
            })?;
            Samples::Int(reassemble_ljpeg(&decoded, chunk.nominal_w, stored_rows, s)?)
        }
        COMPRESSION_LOSSY_JPEG => Samples::Int(jpeg::decode(
            &bytes,
            chunk.nominal_w,
            stored_rows,
            s,
            max_samples,
        )?),
        COMPRESSION_JPEG_XL => {
            decode_jxl(info, &bytes, chunk.nominal_w, stored_rows, s, max_samples)?
        }
        _ => return Err(refuse(DngRefusal::UnknownCompression)),
    };
    let row_len = chunk.nominal_w * s;
    let k = info.row_interleave as usize;
    match &mut samples {
        Samples::Int(v) => undo_row_interleave(v, row_len, stored_rows, k),
        Samples::Wide(v) => undo_row_interleave(v, row_len, stored_rows, k),
        Samples::Float(v) => undo_row_interleave(v, row_len, stored_rows, k),
    }
    Ok(match samples {
        Samples::Int(mut data) => {
            // With a List 1 that works on the samples as stored, the table comes after it.
            if let Some(table) = info.levels.linearization.as_ref().filter(|_| !defer_table) {
                let last = table.len().saturating_sub(1);
                for v in &mut data {
                    *v = table[usize::from(*v).min(last)];
                }
            }
            ChunkPixels::U16(data)
        }
        // A 32-bit integer rounds to the nearest f32; up to 24 bits the conversion is exact.
        Samples::Wide(data) => ChunkPixels::F32(data.into_iter().map(|v| v as f32).collect()),
        Samples::Float(mut data) => {
            // A float file can hold NaN and infinities (dead pixels, overflow). One of them would
            // poison every sum downstream, so they are replaced where they are read: NaN and minus
            // infinity by the lowest black level, plus infinity by the highest white level
            // (`docs/38` section 32). Finite values are untouched.
            let low = info
                .levels
                .black
                .iter()
                .copied()
                .fold(f32::INFINITY, f32::min);
            let high = info
                .levels
                .white
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let low = if low.is_finite() { low } else { 0.0 };
            let high = if high.is_finite() { high } else { 1.0 };
            for v in &mut data {
                if !v.is_finite() {
                    *v = if *v == f32::INFINITY { high } else { low };
                }
            }
            ChunkPixels::F32(data)
        }
    })
}

/// Copies the decoded chunks of a batch into the stored image `data` (`w` pixels wide, `spp`
/// samples per pixel).
fn place_chunks<T: Copy>(
    data: &mut [T],
    batch: &[Chunk],
    decoded: &[&[T]],
    w: usize,
    spp: usize,
    stored: usize,
    first: usize,
) {
    for (chunk, pixels) in batch.iter().zip(decoded) {
        // `stored` samples per pixel are in the chunk (1 for a planar one); `spp` of them are kept, from
        // sample `first` on.
        let s = if chunk.plane.is_some() { 1 } else { stored };
        let copy_w = chunk.nominal_w.min(w - chunk.x0);
        for r in 0..chunk.rows {
            for c in 0..copy_w {
                let dst = ((chunk.y0 + r) * w + chunk.x0 + c) * spp;
                let from = (r * chunk.nominal_w + c) * s;
                let from = from + if chunk.plane.is_some() { 0 } else { first };
                match chunk.plane {
                    Some(plane) => data[dst + plane] = pixels[from],
                    None => data[dst..dst + spp].copy_from_slice(&pixels[from..from + spp]),
                }
            }
        }
    }
}

/// Allocates the output once the first batch has decoded.
fn reserve<T: Copy + Default>(total: usize) -> Result<Vec<T>, RawError> {
    let mut data: Vec<T> = Vec::new();
    data.try_reserve_exact(total)
        .map_err(|_| refuse(DngRefusal::TooLarge))?;
    data.resize(total, T::default());
    Ok(data)
}

/// Decodes the raw samples of a probed DNG into the stored image (see the module documentation).
pub fn decode_pixels(src: &dyn ByteSource, info: &DngInfo) -> Result<DngPixels, RawError> {
    let (w, h, spp) = (
        info.width as usize,
        info.height as usize,
        usize::from(info.used_samples()),
    );
    let total = w as u64 * h as u64 * spp as u64;
    if total > SAMPLE_CEILING {
        return Err(refuse(DngRefusal::TooLarge));
    }
    // The output is allocated once the first batch of chunks has decoded, not before: a header
    // that claims an image of up to the sample ceiling (2 GiB) in a file that holds none of it
    // must fail on its first chunk without having touched the memory (fuzz finding, `docs/38`
    // section 24).
    let mut data16: Vec<u16> = Vec::new();
    let mut data32: Vec<f32> = Vec::new();
    let wide = info.is_wide();
    let stored = usize::from(info.samples_per_pixel);
    let first = info.mosaic_sample();

    // OpcodeList1 acts on the samples as stored, before the linearization table (DNG
    // specification chapter 6), so the table is deferred when the list has something to do.
    let defer_table =
        info.levels.linearization.is_some() && opcodes::list1_touches_samples(&info.opcodes);
    let chunks = chunks_of(info);
    for batch in chunks.chunks(BATCH) {
        let decoded: Vec<Result<ChunkPixels, RawError>> = batch
            .par_iter()
            .map(|chunk| decode_chunk(src, info, chunk, defer_table))
            .collect();
        let decoded = decoded.into_iter().collect::<Result<Vec<_>, _>>()?;
        if wide {
            if data32.is_empty() {
                data32 = reserve(total as usize)?;
            }
            let parts = decoded
                .iter()
                .map(|c| match c {
                    ChunkPixels::F32(v) => Ok(v.as_slice()),
                    ChunkPixels::U16(_) => Err(damaged("a chunk of the wrong sample type")),
                })
                .collect::<Result<Vec<_>, _>>()?;
            place_chunks(&mut data32, batch, &parts, w, spp, stored, first);
        } else {
            if data16.is_empty() {
                data16 = reserve(total as usize)?;
            }
            let parts = decoded
                .iter()
                .map(|c| match c {
                    ChunkPixels::U16(v) => Ok(v.as_slice()),
                    ChunkPixels::F32(_) => Err(damaged("a chunk of the wrong sample type")),
                })
                .collect::<Result<Vec<_>, _>>()?;
            place_chunks(&mut data16, batch, &parts, w, spp, stored, first);
        }
    }
    let grid = opcodes::SampleGrid {
        width: w,
        height: h,
        planes: spp,
        // Value opcodes work on the scale of the sample type: 8-bit samples are 0 to 255, any
        // other width up to 16 bits is 0 to 65,535 (the scale the DNG SDK's 16-bit buffers have).
        max_value: if info.bits_per_sample <= 8 {
            255
        } else {
            65_535
        },
    };
    if wide {
        if opcodes::list1_touches_samples(&info.opcodes) {
            opcodes::apply_list1_f32(&info.opcodes, &mut data32, grid);
        }
        Ok(DngPixels::F32(data32))
    } else {
        apply_list1(info, &mut data16, defer_table, grid);
        Ok(DngPixels::U16(data16))
    }
}

/// OpcodeList1 on the stored samples, then the table that was held back for it.
fn apply_list1(info: &DngInfo, data: &mut [u16], defer_table: bool, grid: opcodes::SampleGrid) {
    if opcodes::list1_touches_samples(&info.opcodes) {
        opcodes::apply_list1(&info.opcodes, data, grid);
    }
    if defer_table && let Some(table) = &info.levels.linearization {
        let last = table.len().saturating_sub(1);
        for v in data.iter_mut() {
            *v = table[usize::from(*v).min(last)];
        }
    }
}

/// How many samples the byte-order check reads from a float image (`docs/38` section 36.2).
pub(crate) const FLOAT_PROBE_SAMPLES: usize = 4096;
/// At most this many strips or tiles are visited for it.
const FLOAT_PROBE_CHUNKS: usize = 64;

/// A fixed, deterministic sample of the raw bytes of the floating-point samples of an image whose byte order comes
/// from the header (uncompressed, or Deflate without the floating-point predictor): up to
/// [`FLOAT_PROBE_SAMPLES`] groups of `bits / 8` bytes, in the order of the file, taken at evenly spaced places of
/// evenly spaced strips or tiles. Strips that cannot be read are skipped; the result may be short or empty.
pub(crate) fn float_byte_groups(src: &dyn ByteSource, info: &DngInfo) -> Vec<[u8; 4]> {
    let bps = usize::from(info.bits_per_sample / 8);
    if !(2..=4).contains(&bps) || info.sample_format != SampleFormat::Float {
        return Vec::new();
    }
    let chunks = chunks_of(info);
    let deflate = info.compression == COMPRESSION_DEFLATE;
    // Deflate chunks are inflated whole, so fewer of them are visited.
    let visits = chunks
        .len()
        .min(if deflate { 2 } else { FLOAT_PROBE_CHUNKS });
    if visits == 0 {
        return Vec::new();
    }
    let per_chunk = FLOAT_PROBE_SAMPLES / visits;
    let mut out = Vec::with_capacity(FLOAT_PROBE_SAMPLES);
    for j in 0..visits {
        let chunk = &chunks[j * chunks.len() / visits];
        if deflate {
            let s = if info.planar {
                1
            } else {
                usize::from(info.samples_per_pixel)
            };
            let rows = if matches!(info.storage, RawStorage::Tiles { .. }) {
                chunk.nominal_h
            } else {
                chunk.rows
            };
            let expected = (chunk.nominal_w * s * bps).saturating_mul(rows);
            let mut bytes = vec![0u8; chunk.len.min(1 << 28) as usize];
            if expected == 0 || expected > 1 << 28 || src.read_at(chunk.offset, &mut bytes).is_err()
            {
                continue;
            }
            let Ok(inflated) = inflate(&bytes, expected) else {
                continue;
            };
            let count = inflated.len() / bps;
            for k in 0..per_chunk.min(count) {
                let at = k * count / per_chunk.min(count) * bps;
                let mut group = [0u8; 4];
                group[..bps].copy_from_slice(&inflated[at..at + bps]);
                out.push(group);
            }
        } else {
            let count = (chunk.len / bps as u64) as usize;
            for k in 0..per_chunk.min(count) {
                let at = (k * count / per_chunk.min(count)) as u64 * bps as u64;
                let mut group = [0u8; 4];
                if src.read_at(chunk.offset + at, &mut group[..bps]).is_ok() {
                    out.push(group);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod reassemble_tests {
    use super::reassemble;

    /// The raster rule (a frame of another shape that holds exactly the chunk's samples) is generic over the sample
    /// type: floating-point components (JPEG XL channels) are put back in raster order like integer ones, and a frame
    /// with the wrong count is damaged (`docs/38` section 33 and section 32).
    #[test]
    fn the_raster_rule_holds_for_f32_components() {
        // A chunk of 6 by 4 pixels, 1 sample each: 24 samples; frames of 1 component 12 wide (two rows), of 2
        // components 4 wide (three rows) and of 3 components 8 wide and of 4 components 6 wide, one row.
        let want: Vec<f32> = (0..24).map(|i| i as f32 * 0.25 - 1.5).collect();
        for (n, fw, fh) in [(1usize, 12usize, 2usize), (2, 4, 3), (3, 8, 1), (4, 6, 1)] {
            assert_eq!(n * fw * fh, 24);
            let comp = |c: usize, x: usize, y: usize| want[(y * fw + x) * n + c];
            let got = reassemble(n, (fw, fh), &comp, 6, 4, 1).expect("raster order");
            assert_eq!(got, want, "{n} components, frame {fw} by {fh}");
        }
        // One frame row too many: the count is wrong.
        let comp = |_c: usize, _x: usize, _y: usize| 0.0f32;
        assert!(reassemble(1, (12, 3), &comp, 6, 4, 1).is_err());
    }
}
