//! The strict reader of the RAF container: what the file says about itself without touching the
//! pixels (`docs/39-fuji-raf.md` section 2).
//!
//! # The container
//!
//! All numbers of the header and of the tag block are big-endian.
//!
//! | Where | What |
//! |---|---|
//! | bytes 0 to 15 | `FUJIFILMCCD-RAW ` |
//! | bytes 20 to 27 | camera identifier |
//! | bytes 28 to 59 | model, NUL padded |
//! | bytes 60 to 63 | firmware |
//! | bytes 84 to 107 | offset and length of the JPEG, of the tag block and of the CFA block |
//! | byte 108 | compression mode (0, 2 or 3) |
//! | tag block | `u32` count, then `u16` tag, `u16` length, payload |
//! | CFA block | a little-endian TIFF; IFD0 tag 0xF000 points to the private directory |
//!
//! EXIF and the maker note are read from the APP1 of the embedded JPEG, which is also the preview.
//!
//! # Refusals
//!
//! A model that is not an X or a GFX ([`is_x_or_gfx`]: the other `FinePix`, EXR and Super CCD bodies,
//! the GX680 back) is
//! [`RafRefusal::Camera`]; so is a colour filter layout the reader does not know. A file that is
//! cut short or inconsistent is [`RawError::Corrupt`].

use serde::{Deserialize, Serialize};

use super::RafCompression;
use super::block::CameraBlock;
use super::lens::FujiLensCorrection;
use crate::error::{CUT_SHORT, EMPTY, RafRefusal, RawError};
use crate::exif::{self, ExifInfo};
use crate::layout::{CfaColor, CfaPattern, MAX_DIMENSION, MAX_PIXELS, MIN_DIMENSION, Rect};
use crate::metadata::{JpegRef, MAX_PREVIEW_BYTES};
use crate::tiff::{ByteOrder, ByteSource, MemSource, Tiff};

/// The first 16 bytes of every RAF.
pub const MAGIC: &[u8; 16] = b"FUJIFILMCCD-RAW ";

/// The smallest RAF header: the six offsets and the compression mode end at byte 112.
const HEADER_LEN: usize = 112;
/// The most entries of the tag block that are read (real files have 16).
const MAX_TAGS: u32 = 512;
/// The largest tag block accepted (real ones are about 22 to 60 KiB).
const MAX_TAG_BLOCK: u64 = 4 << 20;
/// How much of the embedded JPEG is searched for the EXIF segment.
const JPEG_HEAD: u64 = 256 << 10;
/// The full-resolution readouts of the 2/3 inch EXR sensors (12 MP) are not a plain Bayer mosaic;
/// the half-resolution readouts (6 MP) that carry the BGGR layout are, and only those are read.
const MAX_BGGR_PIXELS: u64 = 8_000_000;

/// The layout bytes of tag 0x0130 on X-Trans files.
const LAYOUT_XTRANS: [u8; 4] = [12, 12, 12, 12];
/// The layout bytes of an RGGB mosaic (at raw (0, 0)): every X-A, X-T100, X-T200, XF10 and GFX.
const LAYOUT_RGGB: [u8; 4] = [10, 11, 9, 8];
/// The layout bytes of a BGGR mosaic (at raw (0, 0)): X10, X-S1, XF1.
const LAYOUT_BGGR: [u8; 4] = [8, 9, 11, 10];

/// A Fujifilm model as bodies are compared (`docs/03`): without blanks, without case and without a
/// leading `FinePix`.
#[must_use]
pub fn model_key(model: &str) -> String {
    let key: String = model
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '\0')
        .collect::<String>()
        .to_ascii_uppercase();
    match key.strip_prefix("FINEPIX") {
        Some(rest) => rest.to_owned(),
        None => key,
    }
}

/// Whether the model is an X or a GFX body: the one rule for which RAFs are read and which Fujifilm
/// mosaic DNGs take the profiles. The first X100 writes `FinePix X100` and is one.
#[must_use]
pub fn is_x_or_gfx(model: &str) -> bool {
    let key = model_key(model);
    key.starts_with('X') || key.starts_with("GFX")
}

/// The colour filter array of a RAF.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RafMosaic {
    /// X-Trans: the 36 colours (0 red, 1 green, 2 blue) of the 6 by 6 repeat at raw (0, 0), row by
    /// row. The file stores them in reverse order; this is already turned round.
    XTrans {
        /// `table[row * 6 + column]`.
        table: Vec<u8>,
    },
    /// A 2 by 2 Bayer mosaic, anchored at raw (0, 0).
    Bayer {
        /// The pattern.
        pattern: CfaPattern,
    },
}

impl RafMosaic {
    /// True for X-Trans.
    #[must_use]
    pub fn is_xtrans(&self) -> bool {
        matches!(self, Self::XTrans { .. })
    }

    /// The colour of the photosite at raw column `x`, row `y`.
    #[must_use]
    pub fn color_at(&self, x: usize, y: usize) -> CfaColor {
        match self {
            Self::XTrans { table } => {
                CfaColor::from_tiff_code(table[(y % 6) * 6 + x % 6]).unwrap_or(CfaColor::Green)
            }
            Self::Bayer { pattern } => pattern.color_at(x, y),
        }
    }
}

/// One of the camera's own whites for a standard light (tag 0xF00C).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StandardWhite {
    /// The EXIF light source code: 17 is illuminant A, 21 is D65.
    pub illuminant: u32,
    /// Levels in the order green, red, blue.
    pub grb: [u32; 3],
}

/// The lens-correction tables as stored (`docs/39` section 4): signed rationals
/// `[numerator, denominator]`. [`RafInfo::lens_correction`] reads them.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RafLensTables {
    /// Tag 0xF00B.
    pub distortion: Option<Vec<[i32; 2]>>,
    /// Tag 0xF00F.
    pub chromatic_aberration: Option<Vec<[i32; 2]>>,
    /// Tag 0xF010.
    pub vignetting: Option<Vec<[i32; 2]>>,
    /// The framing the camera's block states for its own pictures, as a zoom `[n, d]` of the output
    /// radius (`docs/39` section 4.3): the 4096 byte block only.
    pub zoom: Option<[i32; 2]>,
}

/// Everything the probe learns about a RAF without decoding pixels.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RafInfo {
    /// The model, from the header (`X-T5`).
    pub model: String,
    /// The camera identifier of the header.
    pub camera_id: String,
    /// The firmware of the header.
    pub firmware: String,
    /// How the CFA strip is stored.
    pub compression: RafCompression,
    /// Width of the stored readout, margins included.
    pub width: u32,
    /// Height of the stored readout.
    pub height: u32,
    /// Bits per sample: 12, 14 or 16.
    pub bits: u16,
    /// File offset of the CFA strip.
    pub strip_offset: u64,
    /// Length of the CFA strip in bytes.
    pub strip_length: u64,
    /// The colour filter array.
    pub mosaic: RafMosaic,
    /// The image inside the readout (tags 0x0110 and 0x0111). It differs with the compression
    /// mode, the aspect and the crop mode.
    pub crop: Rect,
    /// Tag 0x0115: the aspect the camera was set to, as stored (two values).
    pub aspect: Option<[u16; 2]>,
    /// Tag 0x9650 in EV: the camera's exposure offset for this file (negative: the camera exposed
    /// darker than the metering to hold highlights).
    pub exposure_offset_ev: Option<f64>,
    /// Black level (tag 0xF00A): 36 values on X-Trans, 4 on Bayer, both in raster order at raw
    /// (0, 0).
    pub black: Vec<u32>,
    /// White level: `2^bits - 1` (no tag holds it; `docs/39` section 2).
    pub white: u32,
    /// As-shot white (tag 0xF00E) in the order green, red, blue.
    pub as_shot_grb: [u32; 3],
    /// The camera's whites for standard lights (tag 0xF00C).
    pub standard_whites: Vec<StandardWhite>,
    /// The lens tables.
    pub lens: RafLensTables,
    /// The dynamic range setting in percent (maker note), shown to the person, not used for the
    /// pixels.
    pub dynamic_range: Option<u16>,
    /// EXIF orientation, 1 to 8.
    pub orientation: u16,
    /// The embedded JPEG.
    pub jpeg: JpegRef,
}

impl RafInfo {
    /// The lens corrections of the file's tables, or `None` when they give none
    /// ([`FujiLensCorrection::read`]).
    #[must_use]
    pub fn lens_correction(&self) -> Option<FujiLensCorrection> {
        FujiLensCorrection::read(&self.lens, self.width, self.crop)
    }
}

/// True when `source` begins with the RAF magic.
pub fn is_raf(source: &dyn ByteSource) -> bool {
    let mut head = [0u8; 16];
    source.len() >= 16 && source.read_at(0, &mut head).is_ok() && &head == MAGIC
}

/// Reads what the RAF in `bytes` says about itself.
///
/// # Errors
///
/// As [`probe_source`].
pub fn probe_bytes(bytes: &[u8]) -> Result<RafInfo, RawError> {
    probe_source(&MemSource(bytes))
}

/// Reads what the RAF in `source` says about itself, without decoding pixels.
///
/// # Errors
///
/// [`RawError::NotArw`] for a file without the RAF magic, [`RawError::Raf`] for a camera or a
/// colour filter layout that is not read, [`RawError::Corrupt`] for a damaged file and
/// [`RawError::Io`] when the source cannot be read.
pub fn probe_source(source: &dyn ByteSource) -> Result<RafInfo, RawError> {
    Ok(probe_full(source)?.0)
}

/// One of the three blocks the header points at, checked to lie inside the file.
#[derive(Clone, Copy, Debug)]
struct Block {
    at: u64,
    len: u64,
}

/// The fixed header, parsed once.
#[derive(Debug)]
struct Header {
    model: String,
    camera_id: String,
    firmware: String,
    compression: RafCompression,
    jpeg: Block,
    tags: Block,
    cfa: Block,
}

impl Header {
    /// Reads and checks the header. The camera is judged first, so an old body is refused as such
    /// whatever else its header holds.
    fn read(source: &dyn ByteSource) -> Result<Self, RawError> {
        if source.is_empty() {
            return Err(RawError::corrupt(EMPTY));
        }
        if !is_raf(source) {
            return Err(RawError::NotArw);
        }
        let mut head = [0u8; HEADER_LEN];
        source.read_at(0, &mut head)?;
        let model = text(&head[28..60]);
        if !is_x_or_gfx(&model) {
            return Err(RawError::Raf(RafRefusal::Camera { model }));
        }

        let word = |at: usize| ByteOrder::Big.u32(&head, at).map_or(0, u64::from);
        let block = |at: usize, what: &str| -> Result<Block, RawError> {
            let block = Block {
                at: word(at),
                len: word(at + 4),
            };
            if block
                .at
                .checked_add(block.len)
                .is_none_or(|end| end > source.len())
            {
                Err(RawError::corrupt(CUT_SHORT))
            } else if block.len == 0 {
                Err(RawError::corrupt(format!("the {what} is empty")))
            } else {
                Ok(block)
            }
        };
        let jpeg = block(84, "preview")?;
        let tags = block(92, "tag block")?;
        let cfa = block(100, "raw data")?;
        if jpeg.len > MAX_PREVIEW_BYTES {
            return Err(RawError::corrupt("the preview is too large"));
        }
        if tags.len > MAX_TAG_BLOCK {
            return Err(RawError::corrupt("the tag block is too large"));
        }
        let mode = word(108);
        let compression = u32::try_from(mode)
            .ok()
            .and_then(RafCompression::from_header)
            .ok_or_else(|| RawError::corrupt(format!("the compression mode {mode} is unknown")))?;

        Ok(Self {
            camera_id: text(&head[20..28]),
            firmware: text(&head[60..64]),
            model,
            compression,
            jpeg,
            tags,
            cfa,
        })
    }
}

/// The probe with the EXIF the common metadata is filled from.
pub(super) fn probe_full(source: &dyn ByteSource) -> Result<(RafInfo, ExifInfo), RawError> {
    let Header {
        model,
        camera_id,
        firmware,
        compression,
        jpeg,
        tags: tag_block,
        cfa: cfa_block,
    } = Header::read(source)?;

    let tags = Tags::read(&read(source, tag_block.at, tag_block.len)?)?;
    let private = Private::read(source, cfa_block)?;

    let width = private.single(0xF001, "width")?;
    let height = private.single(0xF002, "height")?;
    let bits = private.single(0xF003, "bits per sample")?;
    if !matches!(bits, 12 | 14 | 16) {
        return Err(RawError::corrupt(format!("{bits} bits per sample")));
    }
    check_size(width, height)?;
    if let Some(full) = tags.pair(0x0100)
        && full != [height, width]
    {
        return Err(RawError::corrupt("the two sizes of the file disagree"));
    }

    let strip_relative = u64::from(private.single(0xF007, "strip offset")?);
    let strip_length = u64::from(private.single(0xF008, "strip length")?);
    if strip_length == 0
        || strip_relative
            .checked_add(strip_length)
            .is_none_or(|end| end > cfa_block.len)
    {
        return Err(RawError::corrupt(CUT_SHORT));
    }

    let mosaic = mosaic_of(&tags, &model, width, height)?;
    let crop = crop_of(&tags, width, height)?;

    let cells = if mosaic.is_xtrans() { 36 } else { 4 };
    let black = private.unsigned(0xF00A, cells)?;
    let white = (1u32 << bits) - 1;
    if black.iter().any(|&b| b >= white) {
        return Err(RawError::corrupt(
            "the black level is above the white level",
        ));
    }
    let &[g, r, b] = private.unsigned(0xF00E, 3)?.as_slice() else {
        return Err(RawError::corrupt("the as-shot white is missing"));
    };
    let as_shot_grb = [g, r, b];
    if as_shot_grb.contains(&0) {
        return Err(RawError::corrupt("the as-shot white has a zero level"));
    }
    let standard_whites = private
        .unsigned(0xF00C, 8)
        .map(|v| {
            v.as_chunks::<4>()
                .0
                .iter()
                .map(|&[g, r, b, illuminant]| StandardWhite {
                    illuminant,
                    grb: [g, r, b],
                })
                .collect()
        })
        .unwrap_or_default();

    let lens = RafLensTables {
        distortion: private.rationals(0xF00B),
        chromatic_aberration: private.rationals(0xF00F),
        vignetting: private.rationals(0xF010),
        zoom: tags
            .get(0xC000)
            .and_then(|block| CameraBlock(block).stated_zoom()),
    };

    let (exif, dynamic_range) = read_exif(source, jpeg)?;
    let exposure_offset_ev = tags.exposure_offset_ev();

    let info = RafInfo {
        model,
        camera_id,
        firmware,
        compression,
        width,
        height,
        bits: bits as u16,
        strip_offset: cfa_block.at + strip_relative,
        strip_length,
        mosaic,
        crop,
        aspect: tags.pair16(0x0115),
        exposure_offset_ev,
        black,
        white,
        as_shot_grb,
        standard_whites,
        lens,
        dynamic_range,
        orientation: exif.orientation.unwrap_or(1),
        jpeg: JpegRef {
            offset: jpeg.at,
            length: jpeg.len,
        },
    };
    Ok((info, exif))
}

/// `len` bytes at `offset`. The callers have bounded `len` against the file and a limit.
fn read(source: &dyn ByteSource, offset: u64, len: u64) -> Result<Vec<u8>, RawError> {
    let len = usize::try_from(len).map_err(|_| RawError::corrupt("a block is too large"))?;
    let mut bytes = vec![0u8; len];
    source.read_at(offset, &mut bytes)?;
    Ok(bytes)
}

/// The text of a NUL-padded field, printable ASCII only: other bytes become `?`.
fn text(bytes: &[u8]) -> String {
    bytes
        .iter()
        .take_while(|&&b| b != 0)
        .map(|&b| {
            if (0x20..0x7f).contains(&b) {
                char::from(b)
            } else {
                '?'
            }
        })
        .collect::<String>()
        .trim()
        .to_owned()
}

fn check_size(width: u32, height: u32) -> Result<(), RawError> {
    if width < MIN_DIMENSION || height < MIN_DIMENSION {
        return Err(RawError::corrupt(format!(
            "the image is {width} x {height}, too small for a camera file"
        )));
    }
    if width > MAX_DIMENSION
        || height > MAX_DIMENSION
        || u64::from(width) * u64::from(height) > MAX_PIXELS
    {
        return Err(RawError::corrupt(format!(
            "image size {width} x {height} is above the 120 megapixel limit"
        )));
    }
    Ok(())
}

/// The mosaic of tags 0x0130 and 0x0131.
fn mosaic_of(tags: &Tags, model: &str, width: u32, height: u32) -> Result<RafMosaic, RawError> {
    let refused = || {
        RawError::Raf(RafRefusal::Camera {
            model: model.to_owned(),
        })
    };
    let layout: [u8; 4] = tags
        .get(0x0130)
        .and_then(|b| b.try_into().ok())
        .ok_or_else(|| RawError::corrupt("the colour filter layout is missing"))?;
    match (layout, tags.get(0x0131)) {
        (LAYOUT_XTRANS, Some(stored)) => {
            if stored.len() != 36 || stored.iter().any(|&c| c > 2) {
                return Err(RawError::corrupt("the X-Trans table is damaged"));
            }
            let mut table: Vec<u8> = stored.to_vec();
            table.reverse();
            let count = |colour: u8| table.iter().filter(|&&c| c == colour).count();
            if (count(0), count(1), count(2)) != (8, 20, 8) {
                return Err(RawError::corrupt("the X-Trans table is damaged"));
            }
            Ok(RafMosaic::XTrans { table })
        }
        (LAYOUT_XTRANS, None) => Err(RawError::corrupt("the X-Trans table is missing")),
        (LAYOUT_RGGB, None) => Ok(RafMosaic::Bayer {
            pattern: CfaPattern::RGGB,
        }),
        (LAYOUT_BGGR, None) if u64::from(width) * u64::from(height) < MAX_BGGR_PIXELS => {
            Ok(RafMosaic::Bayer {
                pattern: CfaPattern::BGGR,
            })
        }
        _ => Err(refused()),
    }
}

/// The crop of tags 0x0110 (top, left) and 0x0111 (height, width).
pub(crate) fn crop_of(tags: &Tags, width: u32, height: u32) -> Result<Rect, RawError> {
    let [top, left] = tags
        .pair(0x0110)
        .ok_or_else(|| RawError::corrupt("the crop origin is missing"))?;
    let [h, w] = tags
        .pair(0x0111)
        .ok_or_else(|| RawError::corrupt("the crop size is missing"))?;
    let crop = Rect {
        x: left,
        y: top,
        width: w,
        height: h,
    };
    if !crop.fits_in(width, height) || w < MIN_DIMENSION || h < MIN_DIMENSION {
        return Err(RawError::corrupt("the crop is outside the image"));
    }
    Ok(crop)
}

/// The tag of the exposure offset.
pub(crate) const TAG_EXPOSURE_OFFSET: u16 = 0x9650;

/// The tag block: tag to payload. A converter's DNG carries a copy of it (`docs/39` section 3.1).
pub(crate) struct Tags(Vec<(u16, Vec<u8>)>);

impl Tags {
    pub(crate) fn read(block: &[u8]) -> Result<Self, RawError> {
        let cut = || RawError::corrupt("the tag block is cut off");
        let count = ByteOrder::Big.u32(block, 0).ok_or_else(cut)?;
        if count > MAX_TAGS {
            return Err(RawError::corrupt(format!(
                "the tag block claims {count} tags"
            )));
        }
        let mut at = 4usize;
        let mut tags = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let tag = ByteOrder::Big.u16(block, at).ok_or_else(cut)?;
            let len = usize::from(ByteOrder::Big.u16(block, at + 2).ok_or_else(cut)?);
            let payload = block.get(at + 4..at + 4 + len).ok_or_else(cut)?;
            tags.push((tag, payload.to_vec()));
            at += 4 + len;
        }
        Ok(Self(tags))
    }

    pub(crate) fn get(&self, tag: u16) -> Option<&[u8]> {
        self.0.iter().find(|(t, _)| *t == tag).map(|(_, p)| &p[..])
    }

    /// Two big-endian `u16` as `u32`.
    pub(crate) fn pair(&self, tag: u16) -> Option<[u32; 2]> {
        self.pair16(tag).map(|p| p.map(u32::from))
    }

    fn pair16(&self, tag: u16) -> Option<[u16; 2]> {
        let p = self.get(tag)?;
        Some([ByteOrder::Big.u16(p, 0)?, ByteOrder::Big.u16(p, 2)?])
    }

    fn signed_pair(&self, tag: u16) -> Option<[i16; 2]> {
        self.pair16(tag).map(|p| p.map(u16::cast_signed))
    }

    /// The exposure offset in EV; `None` when the tag is absent or damaged.
    pub(crate) fn exposure_offset_ev(&self) -> Option<f64> {
        self.signed_pair(TAG_EXPOSURE_OFFSET)
            .and_then(|[num, den]| (den != 0).then(|| f64::from(num) / f64::from(den)))
    }
}

/// A window on another source, so offsets inside the CFA block are offsets from its start.
struct Window<'a> {
    inner: &'a dyn ByteSource,
    block: Block,
}

impl ByteSource for Window<'_> {
    fn len(&self) -> u64 {
        self.block.len
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
        if offset
            .checked_add(buf.len() as u64)
            .is_none_or(|end| end > self.block.len)
        {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        self.inner.read_at(self.block.at + offset, buf)
    }
}

/// The private directory (IFD0 tag 0xF000 of the CFA block), with its values read.
struct Private {
    /// Tag, field type, values as unsigned words (rationals: two words per value).
    entries: Vec<(u16, u16, Vec<u32>)>,
}

/// TIFF field types used by the private directory.
const LONG: u16 = 4;
const SRATIONAL: u16 = 10;

impl Private {
    fn read(source: &dyn ByteSource, block: Block) -> Result<Self, RawError> {
        let window = Window {
            inner: source,
            block,
        };
        let not_tiff = || RawError::corrupt("the raw directory is missing");
        let (tiff, first) = Tiff::open(&window).map_err(|e| match e {
            RawError::NotArw => not_tiff(),
            other => other,
        })?;
        let ifd0 = tiff.read_ifd(first)?;
        let pointer = ifd0.get(0xF000).ok_or_else(not_tiff)?;
        let at = u64::from(pointer.inline_uint().ok_or_else(not_tiff)?);
        let ifd = tiff.read_ifd(at)?;
        let mut entries = Vec::new();
        for entry in &ifd.entries {
            let words = match entry.ty {
                LONG => entry.count,
                SRATIONAL => entry.count.saturating_mul(2),
                _ => continue,
            };
            // The largest real table has 64 rationals.
            if words == 0 || words > 4096 {
                continue;
            }
            let bytes = tiff.entry_prefix(entry, u64::from(words) * 4)?;
            let words = bytes.as_chunks::<4>().0.iter();
            entries.push((
                entry.tag,
                entry.ty,
                words.map(|&w| u32::from_le_bytes(w)).collect(),
            ));
        }
        Ok(Self { entries })
    }

    fn values(&self, tag: u16, ty: u16) -> Option<&[u32]> {
        self.entries
            .iter()
            .find(|(t, k, _)| *t == tag && *k == ty)
            .map(|(_, _, v)| &v[..])
    }

    /// The first `n` values of a LONG tag; an error when there are fewer.
    fn unsigned(&self, tag: u16, n: usize) -> Result<Vec<u32>, RawError> {
        self.values(tag, LONG)
            .filter(|v| v.len() >= n)
            .map(|v| v[..n].to_vec())
            .ok_or_else(|| RawError::corrupt(format!("the raw directory lacks tag {tag:#06x}")))
    }

    fn single(&self, tag: u16, what: &str) -> Result<u32, RawError> {
        self.values(tag, LONG)
            .and_then(|v| v.first().copied())
            .ok_or_else(|| RawError::corrupt(format!("the raw directory lacks the {what}")))
    }

    fn rationals(&self, tag: u16) -> Option<Vec<[i32; 2]>> {
        Some(
            self.values(tag, SRATIONAL)?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[n, d]| [n.cast_signed(), d.cast_signed()])
                .collect(),
        )
    }
}

/// The EXIF and the dynamic range setting of the embedded JPEG. A JPEG with no readable EXIF
/// gives the defaults; only a read that fails is an error.
fn read_exif(source: &dyn ByteSource, jpeg: Block) -> Result<(ExifInfo, Option<u16>), RawError> {
    let head = read(source, jpeg.at, jpeg.len.min(JPEG_HEAD))?;
    let Some(tiff_bytes) = exif_segment(&head) else {
        return Ok((ExifInfo::default(), None));
    };
    let memory = MemSource(tiff_bytes);
    let Ok((tiff, nodes)) =
        Tiff::open(&memory).and_then(|(tiff, first)| tiff.walk(first).map(|nodes| (tiff, nodes)))
    else {
        return Ok((ExifInfo::default(), None));
    };
    let info = exif::read(&tiff, &nodes);
    let range = info
        .maker_note
        .and_then(|entry| tiff.entry_bytes(&entry).ok())
        .and_then(|note| dynamic_range(&note));
    Ok((info, range))
}

/// The TIFF bytes of the first `Exif` APP1 segment of a JPEG.
fn exif_segment(jpeg: &[u8]) -> Option<&[u8]> {
    if !jpeg.starts_with(&[0xFF, 0xD8]) {
        return None;
    }
    let mut at = 2usize;
    loop {
        let marker = jpeg.get(at..at + 2)?;
        if marker[0] != 0xFF {
            return None;
        }
        // Start of scan and end of image end the search.
        if matches!(marker[1], 0xDA | 0xD9) {
            return None;
        }
        let len = usize::from(ByteOrder::Big.u16(jpeg, at + 2)?);
        if len < 2 {
            return None;
        }
        let body = jpeg.get(at + 4..(at + 2 + len).min(jpeg.len()))?;
        if marker[1] == 0xE1
            && let Some(tiff) = body.strip_prefix(b"Exif\0\0")
        {
            return Some(tiff);
        }
        at += 2 + len;
    }
}

/// The dynamic range in percent from the Fujifilm maker note: a little-endian directory after
/// `FUJIFILM` and the directory's offset, both counted from the start of the note. 0x1403 counts
/// when the setting (0x1402) is manual (1), else 0x140B.
fn dynamic_range(note: &[u8]) -> Option<u16> {
    if !note.starts_with(b"FUJIFILM") {
        return None;
    }
    let le = ByteOrder::Little;
    let start = usize::try_from(le.u32(note, 8)?).ok()?;
    let count = usize::from(le.u16(note, start)?);
    let short = |tag: u16| -> Option<u16> {
        (0..count.min(512)).find_map(|i| {
            let at = start.checked_add(2 + i * 12)?;
            (le.u16(note, at)? == tag && le.u16(note, at + 2)? == 3)
                .then(|| le.u16(note, at + 8))
                .flatten()
        })
    };
    let range = if short(0x1402) == Some(1) {
        short(0x1403)
    } else {
        short(0x140B)
    };
    range.filter(|r| *r > 0)
}
