//! The pixel reader of the DNG decoder: compression 1 (uncompressed) and 7 (lossless JPEG) for CFA
//! and LinearRaw images (`docs/38-dng-input.md` sections 7.2 to 7.5).
//!
//! The result is the stored image, chunky (`SamplesPerPixel` samples per pixel, interleaved), as
//! unsigned 16-bit values after the `LinearizationTable`, if there is one. Levels, the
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
//! Anything else is damage. Every size is checked before it allocates: a tile or strip may not
//! decode to more samples than its nominal size (plus a small margin), and the whole image is held
//! to [`super::probe::SAMPLE_CEILING`].

use rayon::prelude::*;

use super::probe::{COMPRESSION_LJPEG, COMPRESSION_NONE, DngInfo, RawLayout, SAMPLE_CEILING};
use super::refusal::{damaged, not_yet, refuse};
use crate::decode::ljpeg;
use crate::error::{DngRefusal, RawError};
use crate::metadata::RawStorage;
use crate::tiff::ByteSource;

/// How many strips or tiles are decoded at once. Bounds the memory the decoder holds beyond the
/// image itself.
const BATCH: usize = 32;

/// A decoded DNG: the description and the stored samples.
#[derive(Clone, Debug)]
pub struct DngImage {
    /// What the probe found.
    pub info: DngInfo,
    /// `width * height * samples_per_pixel` samples, row by row, interleaved by pixel, after the
    /// `LinearizationTable`. The whole stored image: margins and masked pixels included.
    pub data: Vec<u16>,
}

impl DngImage {
    /// Samples per pixel of [`DngImage::data`].
    pub fn samples_per_pixel(&self) -> usize {
        usize::from(self.info.samples_per_pixel)
    }

    /// The sample of plane `plane` at column `x`, row `y` of the stored image.
    pub fn sample(&self, x: u32, y: u32, plane: usize) -> Option<u16> {
        if x >= self.info.width || y >= self.info.height || plane >= self.samples_per_pixel() {
            return None;
        }
        let at =
            (y as usize * self.info.width as usize + x as usize) * self.samples_per_pixel() + plane;
        self.data.get(at).copied()
    }

    /// The samples of the rectangle `area` (in the coordinates of the stored image), row by row.
    /// `None` when the rectangle is not inside the image.
    pub fn rect(&self, area: crate::layout::Rect) -> Option<Vec<u16>> {
        if !area.fits_in(self.info.width, self.info.height) {
            return None;
        }
        let spp = self.samples_per_pixel();
        let row_len = area.width as usize * spp;
        let mut out = Vec::with_capacity(row_len * area.height as usize);
        for y in area.y..area.y + area.height {
            let start = (y as usize * self.info.width as usize + area.x as usize) * spp;
            out.extend_from_slice(self.data.get(start..start + row_len)?);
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
}

fn chunks_of(info: &DngInfo) -> Vec<Chunk> {
    let (w, h) = (info.width as usize, info.height as usize);
    let planes = if info.planar {
        usize::from(info.samples_per_pixel)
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
                    });
                }
            }
        }
    }
    out
}

/// Unpacks uncompressed samples of 8 to 16 bits. Rows start on a byte boundary; samples that are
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

/// Puts the components of a lossless JPEG stream back into a chunk of `cw` by `rows` pixels with
/// `s` samples each (see the module documentation).
fn reassemble(
    decoded: &ljpeg::Decoded,
    cw: usize,
    rows: usize,
    s: usize,
) -> Result<Vec<u16>, RawError> {
    let n = decoded.planes.len();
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
    let mut out = vec![0u16; cw * rows * s];
    if n == s {
        // One component per sample of a pixel.
        if fw != cw || fh < rows {
            return Err(damaged(
                "a lossless JPEG stream does not match the size of its tile",
            ));
        }
        for y in 0..rows {
            for x in 0..cw {
                for c in 0..n {
                    out[(y * cw + x) * s + c] = comp(c, x, y);
                }
            }
        }
    } else if s == 1 && (n == 2 || n == 4) && fw * n == cw && fh >= rows {
        // Horizontal pairs (or quadruples) of mosaic samples.
        for y in 0..rows {
            for x in 0..fw {
                for c in 0..n {
                    out[y * cw + x * n + c] = comp(c, x, y);
                }
            }
        }
    } else if s == 1 && n == 4 && fw * 2 == cw && fh * 2 >= rows {
        // A 2 by 2 quad per frame pixel.
        for y in 0..rows {
            for x in 0..cw {
                let c = (y & 1) * 2 + (x & 1);
                out[y * cw + x] = comp(c, x / 2, y / 2);
            }
        }
    } else {
        return Err(damaged(format!(
            "a lossless JPEG stream of {n} components and {fw} by {fh} does not fit a {cw} by {rows} tile of {s} samples per pixel"
        )));
    }
    Ok(out)
}

/// Undoes `RowInterleaveFactor` `k` on `rows` rows of `row_len` samples.
fn undo_row_interleave(data: &mut Vec<u16>, row_len: usize, rows: usize, k: usize) {
    if k <= 1 || rows <= 1 {
        return;
    }
    let mut out = vec![0u16; data.len()];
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

fn decode_chunk(src: &dyn ByteSource, info: &DngInfo, chunk: &Chunk) -> Result<Vec<u16>, RawError> {
    let s = if info.planar {
        1
    } else {
        usize::from(info.samples_per_pixel)
    };
    let nominal_samples = chunk.nominal_w * chunk.nominal_h * s;
    // A strip or tile never needs more than a few bytes per sample; a byte count far beyond that
    // is a forged one.
    let byte_limit = (nominal_samples as u64).saturating_mul(4) + (1 << 16);
    if chunk.len > byte_limit {
        return Err(damaged(
            "a strip or tile claims more bytes than its size can hold",
        ));
    }
    let mut bytes = vec![0u8; chunk.len as usize];
    src.read_at(chunk.offset, &mut bytes).map_err(|error| {
        if error.kind() == std::io::ErrorKind::UnexpectedEof {
            damaged("a strip or tile lies beyond the end of the file (the file is cut short)")
        } else {
            RawError::Io(error)
        }
    })?;
    // The rows stored: the whole tile, or the rows of the strip.
    let stored_rows = if matches!(info.storage, RawStorage::Tiles { .. }) {
        chunk.nominal_h
    } else {
        chunk.rows
    };
    let mut data = match info.compression {
        COMPRESSION_NONE => unpack_uncompressed(
            &bytes,
            info.bits_per_sample,
            info.little_endian,
            chunk.nominal_w * s,
            stored_rows,
        )?,
        COMPRESSION_LJPEG => {
            let options = ljpeg::Options {
                max_samples: nominal_samples + (1 << 12),
                sony_420_quirk: false,
            };
            let decoded = ljpeg::decode(&bytes, &options).map_err(|error| {
                damaged(
                    error
                        .detail()
                        .unwrap_or_else(|| "a lossless JPEG stream does not decode".to_owned()),
                )
            })?;
            reassemble(&decoded, chunk.nominal_w, stored_rows, s)?
        }
        other => return Err(not_yet(format!("compression {other}"))),
    };
    undo_row_interleave(
        &mut data,
        chunk.nominal_w * s,
        stored_rows,
        info.row_interleave as usize,
    );
    if let Some(table) = &info.levels.linearization {
        let last = table.len().saturating_sub(1);
        for v in &mut data {
            *v = table[usize::from(*v).min(last)];
        }
    }
    Ok(data)
}

/// Decodes the raw samples of a probed DNG into the stored image (see the module documentation).
pub fn decode_pixels(src: &dyn ByteSource, info: &DngInfo) -> Result<Vec<u16>, RawError> {
    let (w, h, spp) = (
        info.width as usize,
        info.height as usize,
        usize::from(info.samples_per_pixel),
    );
    let total = w as u64 * h as u64 * spp as u64;
    if total > SAMPLE_CEILING {
        return Err(refuse(DngRefusal::TooLarge));
    }
    if matches!(info.layout, RawLayout::Cfa(_)) && spp != 1 {
        return Err(damaged(
            "a colour filter array image has more than one sample per pixel",
        ));
    }
    let mut data: Vec<u16> = Vec::new();
    data.try_reserve_exact(total as usize)
        .map_err(|_| refuse(DngRefusal::TooLarge))?;
    data.resize(total as usize, 0);

    let chunks = chunks_of(info);
    for batch in chunks.chunks(BATCH) {
        let decoded: Vec<Result<Vec<u16>, RawError>> = batch
            .par_iter()
            .map(|chunk| decode_chunk(src, info, chunk))
            .collect();
        for (chunk, result) in batch.iter().zip(decoded) {
            let pixels = result?;
            let s = if chunk.plane.is_some() { 1 } else { spp };
            let copy_w = chunk.nominal_w.min(w - chunk.x0);
            for r in 0..chunk.rows {
                for c in 0..copy_w {
                    let dst = ((chunk.y0 + r) * w + chunk.x0 + c) * spp;
                    let from = (r * chunk.nominal_w + c) * s;
                    match chunk.plane {
                        Some(plane) => data[dst + plane] = pixels[from],
                        None => data[dst..dst + spp].copy_from_slice(&pixels[from..from + spp]),
                    }
                }
            }
        }
    }
    Ok(data)
}
