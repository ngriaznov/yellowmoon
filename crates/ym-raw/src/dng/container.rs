//! The TIFF and BigTIFF walker of the DNG reader (`docs/38-dng-input.md` section 7.1).
//!
//! Classic TIFF (magic 42, 32-bit offsets) and BigTIFF (magic 43, 64-bit offsets), little or big
//! endian. The walker reads directories through a [`ByteSource`] with positional reads; it never
//! reads the pixel data. It follows IFD0, the "next IFD" chain, `SubIFDs` (tag 330) and the EXIF
//! directory (tag 0x8769), each at most once, within the limits below.
//!
//! Every length and offset read from the file is checked against the file before it is used, no
//! count is trusted for an allocation, and a damaged directory is an error, never a panic. The
//! ARW walker (`crate::tiff`) is separate and unchanged: it reads classic TIFF only, and the ARW
//! path must stay byte for byte what it was.

use std::collections::HashSet;
use std::io;

use super::refusal::damaged;
use crate::error::RawError;
use crate::tiff::{ByteOrder, ByteSource};

/// The most entries accepted in one directory.
pub const MAX_ENTRIES: u64 = 4096;
/// The most directories visited in one walk.
pub const MAX_DIRS: usize = 64;
/// The deepest nesting followed (IFD0 is depth 0).
pub const MAX_DEPTH: u8 = 3;
/// The most top-level directories followed through the "next IFD" chain.
pub const MAX_ROOTS: usize = 8;
/// The largest value read into memory for one tag (64 MiB: an opcode list or a private block).
pub const MAX_VALUE_BYTES: u64 = 64 << 20;
/// The most bytes a [`Container`] reads for values over its lifetime (256 MiB).
pub const READ_BUDGET: u64 = 256 << 20;
/// The most elements read from one numeric tag (a tile table of a 1 Gi sample image is far below).
pub const MAX_ARRAY_ELEMENTS: u64 = 1 << 24;

/// TIFF field types, with the three BigTIFF adds.
pub mod field_type {
    /// 8-bit unsigned.
    pub const BYTE: u16 = 1;
    /// NUL-terminated text.
    pub const ASCII: u16 = 2;
    /// 16-bit unsigned.
    pub const SHORT: u16 = 3;
    /// 32-bit unsigned.
    pub const LONG: u16 = 4;
    /// Two 32-bit unsigned: numerator, denominator.
    pub const RATIONAL: u16 = 5;
    /// 8-bit signed.
    pub const SBYTE: u16 = 6;
    /// Uninterpreted bytes.
    pub const UNDEFINED: u16 = 7;
    /// 16-bit signed.
    pub const SSHORT: u16 = 8;
    /// 32-bit signed.
    pub const SLONG: u16 = 9;
    /// Two 32-bit signed: numerator, denominator.
    pub const SRATIONAL: u16 = 10;
    /// 32-bit IEEE float.
    pub const FLOAT: u16 = 11;
    /// 64-bit IEEE float.
    pub const DOUBLE: u16 = 12;
    /// 32-bit directory offset.
    pub const IFD: u16 = 13;
    /// BigTIFF: 64-bit unsigned.
    pub const LONG8: u16 = 16;
    /// BigTIFF: 64-bit signed.
    pub const SLONG8: u16 = 17;
    /// BigTIFF: 64-bit directory offset.
    pub const IFD8: u16 = 18;
}

/// The tag numbers the DNG reader uses.
pub mod tags {
    /// `NewSubfileType`.
    pub const NEW_SUBFILE_TYPE: u16 = 0x00FE;
    /// `ImageWidth`.
    pub const IMAGE_WIDTH: u16 = 0x0100;
    /// `ImageLength`.
    pub const IMAGE_LENGTH: u16 = 0x0101;
    /// `BitsPerSample`.
    pub const BITS_PER_SAMPLE: u16 = 0x0102;
    /// `Compression`.
    pub const COMPRESSION: u16 = 0x0103;
    /// `PhotometricInterpretation`.
    pub const PHOTOMETRIC: u16 = 0x0106;
    /// `FillOrder`.
    pub const FILL_ORDER: u16 = 0x010A;
    /// `Make`.
    pub const MAKE: u16 = 0x010F;
    /// `Model`.
    pub const MODEL: u16 = 0x0110;
    /// `StripOffsets`.
    pub const STRIP_OFFSETS: u16 = 0x0111;
    /// `Orientation`.
    pub const ORIENTATION: u16 = 0x0112;
    /// `SamplesPerPixel`.
    pub const SAMPLES_PER_PIXEL: u16 = 0x0115;
    /// `RowsPerStrip`.
    pub const ROWS_PER_STRIP: u16 = 0x0116;
    /// `StripByteCounts`.
    pub const STRIP_BYTE_COUNTS: u16 = 0x0117;
    /// `PlanarConfiguration`.
    pub const PLANAR_CONFIGURATION: u16 = 0x011C;
    /// `Software`.
    pub const SOFTWARE: u16 = 0x0131;
    /// `Predictor`.
    pub const PREDICTOR: u16 = 0x013D;
    /// `TileWidth`.
    pub const TILE_WIDTH: u16 = 0x0142;
    /// `TileLength`.
    pub const TILE_LENGTH: u16 = 0x0143;
    /// `TileOffsets`.
    pub const TILE_OFFSETS: u16 = 0x0144;
    /// `TileByteCounts`.
    pub const TILE_BYTE_COUNTS: u16 = 0x0145;
    /// `SubIFDs`.
    pub const SUB_IFDS: u16 = 0x014A;
    /// `SampleFormat`.
    pub const SAMPLE_FORMAT: u16 = 0x0153;
    /// XMP packet.
    pub const XMP: u16 = 0x02BC;
    /// `CFARepeatPatternDim`.
    pub const CFA_REPEAT_PATTERN_DIM: u16 = 0x828D;
    /// `CFAPattern`.
    pub const CFA_PATTERN: u16 = 0x828E;
    /// `ExposureTime`.
    pub const EXPOSURE_TIME: u16 = 0x829A;
    /// `FNumber`.
    pub const F_NUMBER: u16 = 0x829D;
    /// `ExifIFD` pointer.
    pub const EXIF_IFD: u16 = 0x8769;
    /// `ISOSpeedRatings`.
    pub const ISO_SPEED_RATINGS: u16 = 0x8827;
    /// `SensitivityType`.
    pub const SENSITIVITY_TYPE: u16 = 0x8830;
    /// `StandardOutputSensitivity`.
    pub const STANDARD_OUTPUT_SENSITIVITY: u16 = 0x8831;
    /// `RecommendedExposureIndex`.
    pub const RECOMMENDED_EXPOSURE_INDEX: u16 = 0x8832;
    /// `ISOSpeed`.
    pub const ISO_SPEED: u16 = 0x8833;
    /// `DateTimeOriginal`.
    pub const DATE_TIME_ORIGINAL: u16 = 0x9003;
    /// `OffsetTime`.
    pub const OFFSET_TIME: u16 = 0x9010;
    /// `OffsetTimeOriginal`.
    pub const OFFSET_TIME_ORIGINAL: u16 = 0x9011;
    /// `ExposureBiasValue`.
    pub const EXPOSURE_BIAS_VALUE: u16 = 0x9204;
    /// `FocalLength`.
    pub const FOCAL_LENGTH: u16 = 0x920A;
    /// `SubSecTimeOriginal`.
    pub const SUB_SEC_TIME_ORIGINAL: u16 = 0x9291;
    /// `FocalLengthIn35mmFilm`.
    pub const FOCAL_LENGTH_35MM: u16 = 0xA405;
    /// `PixelXDimension`.
    pub const PIXEL_X_DIMENSION: u16 = 0xA002;
    /// `PixelYDimension`.
    pub const PIXEL_Y_DIMENSION: u16 = 0xA003;
    /// `FocalPlaneXResolution`.
    pub const FOCAL_PLANE_X_RESOLUTION: u16 = 0xA20E;
    /// `FocalPlaneYResolution`.
    pub const FOCAL_PLANE_Y_RESOLUTION: u16 = 0xA20F;
    /// `FocalPlaneResolutionUnit`.
    pub const FOCAL_PLANE_RESOLUTION_UNIT: u16 = 0xA210;
    /// `LensModel`.
    pub const LENS_MODEL: u16 = 0xA434;
    /// `DNGVersion`.
    pub const DNG_VERSION: u16 = 0xC612;
    /// `DNGBackwardVersion`.
    pub const DNG_BACKWARD_VERSION: u16 = 0xC613;
    /// `UniqueCameraModel`.
    pub const UNIQUE_CAMERA_MODEL: u16 = 0xC614;
    /// `CFAPlaneColor`.
    pub const CFA_PLANE_COLOR: u16 = 0xC616;
    /// `CFALayout`.
    pub const CFA_LAYOUT: u16 = 0xC617;
    /// `LinearizationTable`.
    pub const LINEARIZATION_TABLE: u16 = 0xC618;
    /// `BlackLevelRepeatDim`.
    pub const BLACK_LEVEL_REPEAT_DIM: u16 = 0xC619;
    /// `BlackLevel`.
    pub const BLACK_LEVEL: u16 = 0xC61A;
    /// `BlackLevelDeltaH`.
    pub const BLACK_LEVEL_DELTA_H: u16 = 0xC61B;
    /// `BlackLevelDeltaV`.
    pub const BLACK_LEVEL_DELTA_V: u16 = 0xC61C;
    /// `WhiteLevel`.
    pub const WHITE_LEVEL: u16 = 0xC61D;
    /// `DefaultScale`.
    pub const DEFAULT_SCALE: u16 = 0xC61E;
    /// `DefaultCropOrigin`.
    pub const DEFAULT_CROP_ORIGIN: u16 = 0xC61F;
    /// `DefaultCropSize`.
    pub const DEFAULT_CROP_SIZE: u16 = 0xC620;
    /// `ColorMatrix1`.
    pub const COLOR_MATRIX_1: u16 = 0xC621;
    /// `ColorMatrix2`.
    pub const COLOR_MATRIX_2: u16 = 0xC622;
    /// `CameraCalibration1`.
    pub const CAMERA_CALIBRATION_1: u16 = 0xC623;
    /// `CameraCalibration2`.
    pub const CAMERA_CALIBRATION_2: u16 = 0xC624;
    /// `ReductionMatrix1`.
    pub const REDUCTION_MATRIX_1: u16 = 0xC625;
    /// `ReductionMatrix2`.
    pub const REDUCTION_MATRIX_2: u16 = 0xC626;
    /// `AnalogBalance`.
    pub const ANALOG_BALANCE: u16 = 0xC627;
    /// `AsShotNeutral`.
    pub const AS_SHOT_NEUTRAL: u16 = 0xC628;
    /// `AsShotWhiteXY`.
    pub const AS_SHOT_WHITE_XY: u16 = 0xC629;
    /// `BaselineExposure`.
    pub const BASELINE_EXPOSURE: u16 = 0xC62A;
    /// `DNGPrivateData`.
    pub const DNG_PRIVATE_DATA: u16 = 0xC634;
    /// `CalibrationIlluminant1`.
    pub const CALIBRATION_ILLUMINANT_1: u16 = 0xC65A;
    /// `CalibrationIlluminant2`.
    pub const CALIBRATION_ILLUMINANT_2: u16 = 0xC65B;
    /// `ActiveArea`.
    pub const ACTIVE_AREA: u16 = 0xC68D;
    /// `ProfileName`.
    pub const PROFILE_NAME: u16 = 0xC6F8;
    /// `ForwardMatrix1`.
    pub const FORWARD_MATRIX_1: u16 = 0xC714;
    /// `ForwardMatrix2`.
    pub const FORWARD_MATRIX_2: u16 = 0xC715;
    /// `SubTileBlockSize`.
    pub const SUB_TILE_BLOCK_SIZE: u16 = 0xC71D;
    /// `RowInterleaveFactor`.
    pub const ROW_INTERLEAVE_FACTOR: u16 = 0xC71F;
    /// `OpcodeList1`.
    pub const OPCODE_LIST_1: u16 = 0xC740;
    /// `OpcodeList2`.
    pub const OPCODE_LIST_2: u16 = 0xC741;
    /// `OpcodeList3`.
    pub const OPCODE_LIST_3: u16 = 0xC74E;
    /// `NoiseProfile`.
    pub const NOISE_PROFILE: u16 = 0xC761;
    /// `BaselineExposureOffset`.
    pub const BASELINE_EXPOSURE_OFFSET: u16 = 0xC7A5;
}

/// One directory entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    /// Tag number.
    pub tag: u16,
    /// Field type (see [`field_type`]).
    pub ty: u16,
    /// Number of values (not bytes).
    pub count: u64,
    /// The value field exactly as stored: four bytes in a classic TIFF, eight in BigTIFF.
    value: [u8; 8],
}

impl Entry {
    /// Size in bytes of one value of this entry's type, or `None` for an unknown type.
    pub fn type_size(&self) -> Option<u64> {
        match self.ty {
            field_type::BYTE | field_type::ASCII | field_type::SBYTE | field_type::UNDEFINED => {
                Some(1)
            }
            field_type::SHORT | field_type::SSHORT => Some(2),
            field_type::LONG | field_type::SLONG | field_type::FLOAT | field_type::IFD => Some(4),
            field_type::RATIONAL
            | field_type::SRATIONAL
            | field_type::DOUBLE
            | field_type::LONG8
            | field_type::SLONG8
            | field_type::IFD8 => Some(8),
            _ => None,
        }
    }

    /// Total size of the value in bytes, `None` for an unknown type or an overflow.
    pub fn byte_len(&self) -> Option<u64> {
        self.type_size()?.checked_mul(self.count)
    }
}

/// What a directory is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirKind {
    /// A top-level directory (IFD0, IFD1, ...).
    Root(u8),
    /// Reached through `SubIFDs`.
    Sub,
    /// The EXIF directory.
    Exif,
}

/// One parsed directory.
#[derive(Clone, Debug)]
pub struct Dir {
    /// Position in the file.
    pub offset: u64,
    /// The entries in file order.
    pub entries: Vec<Entry>,
    /// How it was reached.
    pub kind: DirKind,
    /// Index in [`Container::dirs`] of the directory that points here.
    pub parent: Option<usize>,
}

impl Dir {
    /// The first entry with this tag.
    pub fn get(&self, tag: u16) -> Option<&Entry> {
        self.entries.iter().find(|e| e.tag == tag)
    }
}

/// A walked TIFF or BigTIFF file.
pub struct Container<'a> {
    src: &'a dyn ByteSource,
    order: ByteOrder,
    big: bool,
    budget: std::cell::Cell<u64>,
    /// Every directory reached, roots first, then children breadth first.
    pub dirs: Vec<Dir>,
}

/// True when the first bytes are a TIFF or BigTIFF header (`II` or `MM`, then 42 or 43).
pub fn looks_like_tiff(src: &dyn ByteSource) -> Option<bool> {
    let mut header = [0u8; 4];
    src.read_at(0, &mut header).ok()?;
    let order = match &header[..2] {
        b"II" => ByteOrder::Little,
        b"MM" => ByteOrder::Big,
        _ => return None,
    };
    match order.u16(&header, 2)? {
        42 => Some(false),
        43 => Some(true),
        _ => None,
    }
}

impl<'a> Container<'a> {
    /// Reads the header and walks the directories.
    ///
    /// Fails with [`RawError::NotArw`] when the bytes are not a TIFF at all, and with the
    /// "damaged" refusal when IFD0 is out of range or unreadable. Every other directory is best
    /// effort: one that is out of range, malformed or already visited is skipped.
    pub fn open(src: &'a dyn ByteSource) -> Result<Self, RawError> {
        if src.is_empty() {
            return Err(RawError::corrupt(crate::error::EMPTY));
        }
        let mut header = [0u8; 16];
        let head_len = src.len().min(16) as usize;
        src.read_at(0, &mut header[..head_len])
            .map_err(read_error)?;
        let head = &header[..head_len];
        let order = match head.get(..2) {
            Some(b"II") => ByteOrder::Little,
            Some(b"MM") => ByteOrder::Big,
            _ => return Err(RawError::NotArw),
        };
        let (big, first) = match order.u16(head, 2) {
            Some(42) => (
                false,
                u64::from(order.u32(head, 4).ok_or(RawError::NotArw)?),
            ),
            Some(43) => {
                // BigTIFF: offset size 8, a zero constant, then the 8-byte offset of IFD0.
                if order.u16(head, 4) != Some(8) || order.u16(head, 6) != Some(0) {
                    return Err(RawError::NotArw);
                }
                (true, order.u64(head, 8).ok_or(RawError::NotArw)?)
            }
            _ => return Err(RawError::NotArw),
        };
        let mut container = Self {
            src,
            order,
            big,
            budget: std::cell::Cell::new(READ_BUDGET),
            dirs: Vec::new(),
        };
        container.walk(first)?;
        Ok(container)
    }

    /// The byte order of the file.
    pub fn order(&self) -> ByteOrder {
        self.order
    }

    /// True for BigTIFF.
    pub fn is_bigtiff(&self) -> bool {
        self.big
    }

    /// The length of the file in bytes.
    pub fn file_len(&self) -> u64 {
        self.src.len()
    }

    /// The underlying source, for the pixel readers.
    pub fn source(&self) -> &'a dyn ByteSource {
        self.src
    }

    fn entry_size(&self) -> u64 {
        if self.big { 20 } else { 12 }
    }

    fn inline_capacity(&self) -> u64 {
        if self.big { 8 } else { 4 }
    }

    fn read_dir(
        &self,
        offset: u64,
        kind: DirKind,
        parent: Option<usize>,
    ) -> Result<(Dir, u64), RawError> {
        let (count, table_at) = if self.big {
            let mut raw = [0u8; 8];
            self.src.read_at(offset, &mut raw).map_err(read_error)?;
            (self.order.u64(&raw, 0).unwrap_or(0), offset + 8)
        } else {
            let mut raw = [0u8; 2];
            self.src.read_at(offset, &mut raw).map_err(read_error)?;
            (u64::from(self.order.u16(&raw, 0).unwrap_or(0)), offset + 2)
        };
        if count == 0 || count > MAX_ENTRIES {
            return Err(damaged(format!("a directory claims {count} entries")));
        }
        let table_len = count * self.entry_size();
        let table = self.read_bytes(table_at, table_len)?;
        let mut entries = Vec::with_capacity(count as usize);
        for chunk in table.chunks_exact(self.entry_size() as usize) {
            let (tag, ty) = (
                self.order.u16(chunk, 0).unwrap_or(0),
                self.order.u16(chunk, 2).unwrap_or(0),
            );
            let (count, value_at) = if self.big {
                (self.order.u64(chunk, 4).unwrap_or(0), 12)
            } else {
                (u64::from(self.order.u32(chunk, 4).unwrap_or(0)), 8)
            };
            let mut value = [0u8; 8];
            let n = self.inline_capacity() as usize;
            value[..n].copy_from_slice(chunk.get(value_at..value_at + n).unwrap_or(&[0; 8][..n]));
            entries.push(Entry {
                tag,
                ty,
                count,
                value,
            });
        }
        let next_at = table_at + table_len;
        let mut next_raw = [0u8; 8];
        let next = if self.big {
            match self.src.read_at(next_at, &mut next_raw) {
                Ok(()) => self.order.u64(&next_raw, 0).unwrap_or(0),
                Err(_) => 0,
            }
        } else {
            match self.src.read_at(next_at, &mut next_raw[..4]) {
                Ok(()) => u64::from(self.order.u32(&next_raw, 0).unwrap_or(0)),
                Err(_) => 0,
            }
        };
        Ok((
            Dir {
                offset,
                entries,
                kind,
                parent,
            },
            next,
        ))
    }

    fn walk(&mut self, first: u64) -> Result<(), RawError> {
        let mut visited: HashSet<u64> = HashSet::new();
        if first < 8 || first >= self.src.len() {
            return Err(damaged("IFD0 lies outside the file"));
        }
        let (ifd0, mut next) = self.read_dir(first, DirKind::Root(0), None)?;
        visited.insert(first);
        let mut depths: Vec<u8> = vec![0];
        self.dirs.push(ifd0);
        let mut root = 1u8;
        while next != 0 && usize::from(root) < MAX_ROOTS && self.dirs.len() < MAX_DIRS {
            if next >= self.src.len() || !visited.insert(next) {
                break;
            }
            let Ok((dir, after)) = self.read_dir(next, DirKind::Root(root), None) else {
                break;
            };
            self.dirs.push(dir);
            depths.push(0);
            next = after;
            root += 1;
        }
        let mut index = 0;
        while index < self.dirs.len() {
            let depth = depths[index];
            if depth < MAX_DEPTH {
                for (tag, kind) in [
                    (tags::SUB_IFDS, DirKind::Sub),
                    (tags::EXIF_IFD, DirKind::Exif),
                ] {
                    let Some(entry) = self.dirs[index].get(tag).copied() else {
                        continue;
                    };
                    let Ok(offsets) = self.uints(&entry, 64) else {
                        continue;
                    };
                    for offset in offsets {
                        if self.dirs.len() >= MAX_DIRS {
                            break;
                        }
                        if offset < 8 || offset >= self.src.len() || !visited.insert(offset) {
                            continue;
                        }
                        let Ok((dir, _)) = self.read_dir(offset, kind, Some(index)) else {
                            continue;
                        };
                        self.dirs.push(dir);
                        depths.push(depth + 1);
                    }
                }
            }
            index += 1;
        }
        Ok(())
    }

    /// Reads `len` bytes at `offset` within the file, the per-value limit and the read budget.
    pub fn read_bytes(&self, offset: u64, len: u64) -> Result<Vec<u8>, RawError> {
        if len > MAX_VALUE_BYTES {
            return Err(damaged(format!(
                "a value of {len} bytes is larger than the {MAX_VALUE_BYTES} byte limit"
            )));
        }
        let end = offset
            .checked_add(len)
            .ok_or_else(|| damaged("an offset overflows"))?;
        if end > self.src.len() {
            return Err(damaged("a value lies beyond the end of the file"));
        }
        let remaining = self.budget.get();
        if len > remaining {
            return Err(damaged("the file's directories ask for too much data"));
        }
        self.budget.set(remaining - len);
        // `len` is at most 64 MiB here, so the allocation is bounded.
        let mut buf = vec![0u8; len as usize];
        self.src.read_at(offset, &mut buf).map_err(read_error)?;
        Ok(buf)
    }

    /// The first `max_bytes` bytes of an entry's value (all of it when shorter).
    pub fn entry_prefix(&self, entry: &Entry, max_bytes: u64) -> Result<Vec<u8>, RawError> {
        let total = entry
            .byte_len()
            .ok_or_else(|| damaged("a tag has an unknown field type"))?;
        let wanted = total.min(max_bytes);
        if total <= self.inline_capacity() {
            return Ok(entry.value[..wanted as usize].to_vec());
        }
        let offset = if self.big {
            self.order.u64(&entry.value, 0).unwrap_or(0)
        } else {
            u64::from(self.order.u32(&entry.value, 0).unwrap_or(0))
        };
        self.read_bytes(offset, wanted)
    }

    /// The whole value of an entry as bytes (at most [`MAX_VALUE_BYTES`]).
    pub fn bytes(&self, entry: &Entry) -> Result<Vec<u8>, RawError> {
        self.entry_prefix(entry, MAX_VALUE_BYTES)
    }

    /// Up to `max` leading values of an integer tag (BYTE, SHORT, LONG, LONG8, IFD, IFD8 and
    /// UNDEFINED) as unsigned numbers.
    pub fn uints(&self, entry: &Entry, max: usize) -> Result<Vec<u64>, RawError> {
        let size = match entry.ty {
            field_type::BYTE | field_type::UNDEFINED => 1,
            field_type::SHORT => 2,
            field_type::LONG | field_type::IFD => 4,
            field_type::LONG8 | field_type::IFD8 => 8,
            _ => return Err(damaged("a tag is not an unsigned integer")),
        };
        let n = entry.count.min(max as u64).min(MAX_ARRAY_ELEMENTS);
        let bytes = self.entry_prefix(entry, n * size)?;
        let order = self.order;
        Ok(bytes
            .chunks_exact(size as usize)
            .map(|c| match size {
                1 => u64::from(c[0]),
                2 => u64::from(order.u16(c, 0).unwrap_or(0)),
                4 => u64::from(order.u32(c, 0).unwrap_or(0)),
                _ => order.u64(c, 0).unwrap_or(0),
            })
            .collect())
    }

    /// Up to `max` leading values of any numeric tag as floating point numbers. Rationals become
    /// `numerator / denominator`; a zero denominator gives NaN.
    pub fn floats(&self, entry: &Entry, max: usize) -> Result<Vec<f64>, RawError> {
        let order = self.order;
        let n = entry.count.min(max as u64).min(MAX_ARRAY_ELEMENTS);
        match entry.ty {
            field_type::RATIONAL | field_type::SRATIONAL => {
                let bytes = self.entry_prefix(entry, n * 8)?;
                let signed = entry.ty == field_type::SRATIONAL;
                Ok(bytes
                    .chunks_exact(8)
                    .map(|c| {
                        let a = order.u32(c, 0).unwrap_or(0);
                        let b = order.u32(c, 4).unwrap_or(0);
                        let (num, den) = if signed {
                            (f64::from(a as i32), f64::from(b as i32))
                        } else {
                            (f64::from(a), f64::from(b))
                        };
                        if den == 0.0 { f64::NAN } else { num / den }
                    })
                    .collect())
            }
            field_type::FLOAT => {
                let bytes = self.entry_prefix(entry, n * 4)?;
                Ok(bytes
                    .chunks_exact(4)
                    .map(|c| f64::from(f32::from_bits(order.u32(c, 0).unwrap_or(0))))
                    .collect())
            }
            field_type::DOUBLE => {
                let bytes = self.entry_prefix(entry, n * 8)?;
                Ok(bytes
                    .chunks_exact(8)
                    .map(|c| f64::from_bits(order.u64(c, 0).unwrap_or(0)))
                    .collect())
            }
            field_type::SBYTE | field_type::SSHORT | field_type::SLONG | field_type::SLONG8 => {
                let size = match entry.ty {
                    field_type::SBYTE => 1,
                    field_type::SSHORT => 2,
                    field_type::SLONG => 4,
                    _ => 8,
                };
                let bytes = self.entry_prefix(entry, n * size)?;
                Ok(bytes
                    .chunks_exact(size as usize)
                    .map(|c| match size {
                        1 => f64::from(c[0] as i8),
                        2 => f64::from(order.u16(c, 0).unwrap_or(0) as i16),
                        4 => f64::from(order.u32(c, 0).unwrap_or(0) as i32),
                        _ => order.u64(c, 0).unwrap_or(0) as i64 as f64,
                    })
                    .collect())
            }
            _ => Ok(self
                .uints(entry, max)?
                .into_iter()
                .map(|v| v as f64)
                .collect()),
        }
    }

    /// A text tag: the bytes up to the first NUL, as UTF-8 (lossy), trimmed, with control and
    /// bidirectional characters replaced as the ARW reader does. Cut at 4 KiB.
    pub fn ascii(&self, entry: &Entry) -> Result<String, RawError> {
        if !matches!(
            entry.ty,
            field_type::ASCII | field_type::BYTE | field_type::UNDEFINED
        ) {
            return Err(damaged("a tag is not text"));
        }
        let bytes = self.entry_prefix(entry, 4096)?;
        let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
        Ok(String::from_utf8_lossy(&bytes[..end])
            .trim()
            .chars()
            .map(|c| {
                if crate::tiff::is_unsafe_text_char(c) {
                    '\u{FFFD}'
                } else {
                    c
                }
            })
            .collect())
    }
}

/// A read that ends early means the file is cut short; any other failure is an I/O error.
fn read_error(error: io::Error) -> RawError {
    if error.kind() == io::ErrorKind::UnexpectedEof {
        damaged("the file ends before its directories do")
    } else {
        RawError::Io(error)
    }
}

/// A typed view of one directory, with the lookups the probe needs.
pub struct DirView<'c, 'a> {
    /// The container the directory belongs to.
    pub container: &'c Container<'a>,
    /// The directory.
    pub dir: &'c Dir,
}

impl DirView<'_, '_> {
    /// The first value of an integer tag.
    pub fn uint(&self, tag: u16) -> Option<u64> {
        let entry = self.dir.get(tag)?;
        self.container.uints(entry, 1).ok()?.first().copied()
    }

    /// All values of an integer tag (at most `max`).
    pub fn uints(&self, tag: u16, max: usize) -> Option<Vec<u64>> {
        let entry = self.dir.get(tag)?;
        self.container.uints(entry, max).ok()
    }

    /// All values of a numeric tag as floats (at most `max`).
    pub fn floats(&self, tag: u16, max: usize) -> Option<Vec<f64>> {
        let entry = self.dir.get(tag)?;
        self.container.floats(entry, max).ok()
    }

    /// The first value of a numeric tag.
    pub fn float(&self, tag: u16) -> Option<f64> {
        self.floats(tag, 1)?
            .first()
            .copied()
            .filter(|v| v.is_finite())
    }

    /// A text tag.
    pub fn text(&self, tag: u16) -> Option<String> {
        let entry = self.dir.get(tag)?;
        self.container.ascii(entry).ok().filter(|s| !s.is_empty())
    }

    /// The whole value of a tag as bytes.
    pub fn bytes(&self, tag: u16) -> Option<Vec<u8>> {
        let entry = self.dir.get(tag)?;
        self.container.bytes(entry).ok()
    }
}
