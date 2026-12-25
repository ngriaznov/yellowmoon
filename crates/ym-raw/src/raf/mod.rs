//! Fujifilm RAF input: the reader and the uncompressed payload (`docs/39-fuji-raf.md`, RF-02).
//!
//! Everything here is our own reading of public CC0 files. A RAF is recognised by its first bytes,
//! never by its name.
//!
//! | Module | What it does |
//! |---|---|
//! | [`mod@probe`] | header, tag block, private TIFF directory, EXIF through the APP1 of the embedded JPEG: [`RafInfo`] |
//! | [`uncompressed`] | the 12-bit packed, 14-bit packed and 16-bit word strips |
//! | [`compressed`] | the compressed strip, handed to [`codec`] |
//! | [`codec`] | the decoder of the compressed stream |
//! | [`lens`] | the lens-correction tables, typed |
//! | the adapter (private) | [`RafInfo`] as [`crate::metadata::RawMetadata`] and [`Layout`](crate::layout::Layout) |
//!
//! # Entry points
//!
//! [`probe_source`] and [`probe_bytes`] give [`RafInfo`]; [`crate::metadata::probe`] and
//! [`crate::decode::decode`] take a RAF as they take an ARW.

mod adapter;
pub(crate) mod block;
pub mod codec;
pub mod compressed;
pub mod lens;
pub mod probe;
pub mod uncompressed;

pub(crate) use adapter::{decode_image, layout_of, probe_metadata};
pub use lens::{FujiLensCorrection, RadialTable};
pub use probe::{
    RafInfo, RafLensTables, RafMosaic, StandardWhite, is_raf, is_x_or_gfx, model_key, probe_bytes,
    probe_source,
};

use serde::{Deserialize, Serialize};

/// How the CFA strip of a RAF is stored: byte 108 of the header.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RafCompression {
    /// 0: packed or 16-bit samples.
    Uncompressed,
    /// 2: the lossless block-coded stream.
    Lossless,
    /// 3: the lossy block-coded stream.
    Lossy,
}

impl RafCompression {
    /// The mode for the header value, or `None` for a value no file has.
    #[must_use]
    pub fn from_header(value: u32) -> Option<Self> {
        Some(match value {
            0 => Self::Uncompressed,
            2 => Self::Lossless,
            3 => Self::Lossy,
            _ => return None,
        })
    }

    /// The header value.
    #[must_use]
    pub fn header_value(self) -> u32 {
        match self {
            Self::Uncompressed => 0,
            Self::Lossless => 2,
            Self::Lossy => 3,
        }
    }
}
