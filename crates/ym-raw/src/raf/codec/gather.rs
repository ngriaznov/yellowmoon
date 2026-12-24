//! From the tracks of a band to its six mosaic rows (`docs/39a` sections 4.3 and 4.4).

use super::block::{MASK, Tracks};
use super::{BAND_ROWS, CodecMosaic};
use crate::error::RawError;
use crate::layout::{CfaColor, CfaPattern};

/// The two X-Trans arrangements that can be gathered, rows from top.
const XTRANS_ARRANGEMENTS: [&[u8; 36]; 2] = [
    b"GGRGGBGGBGGRBRGRBGGGBGGRGGRGGBRBGBRG",
    b"GBGGRGGRGGBGBGBRGRGRGGBGGBGGRGRGRBGB",
];

/// Whether the compressed data can hold this 6 by 6 repeat.
pub(crate) fn holds_xtrans(table: &[CfaColor; 36]) -> bool {
    let letters = table.map(|c| c.letter() as u8);
    XTRANS_ARRANGEMENTS.contains(&&letters)
}

/// Where one place of a mosaic row comes from.
#[derive(Clone, Copy)]
struct Place {
    color: CfaColor,
    /// The track among those of its colour, the two history tracks first.
    track: usize,
    /// The slot, from the start of the repeat.
    slot: usize,
}

/// The repeat of the mosaic as places in the tracks.
pub(super) struct Plan {
    /// Columns of one repeat: 6 or 2.
    period: usize,
    /// Slots one repeat advances: 4 or 1.
    stride: usize,
    rows: [[Place; 6]; BAND_ROWS],
}

impl Plan {
    pub(super) fn new(mosaic: &CodecMosaic) -> Result<Self, RawError> {
        let (period, stride, slots) = match mosaic {
            CodecMosaic::XTrans(table) => {
                if !holds_xtrans(table) {
                    return Err(RawError::corrupt(
                        "the X-Trans arrangement is not one the compressed data can hold",
                    ));
                }
                // Columns 3j, 3j + 1, 3j + 2 are in slots 2j, 2j + 1, 2j + 1.
                (6, 4, [0, 1, 1, 2, 3, 3])
            }
            CodecMosaic::Bayer(pattern) => {
                // One red, two greens, one blue, the greens on a diagonal.
                use CfaColor::Green;
                if CfaPattern::from_tiff_codes(pattern.tiff_codes()).is_none()
                    || !matches!(pattern.0, [Green, _, _, Green] | [_, Green, Green, _])
                {
                    return Err(RawError::corrupt(
                        "the colour filter is not a Bayer pattern",
                    ));
                }
                // Both columns of a pair share a slot; they are in different tracks.
                (2, 1, [0; 6])
            }
        };
        let rows = std::array::from_fn(|row| {
            std::array::from_fn(|column| {
                let color = match mosaic {
                    CodecMosaic::XTrans(table) => table[row * 6 + column],
                    CodecMosaic::Bayer(pattern) => pattern.color_at(column, row),
                };
                let track = match color {
                    CfaColor::Green => 2 + row,
                    CfaColor::Red | CfaColor::Blue => 2 + row / 2,
                };
                Place {
                    color,
                    track,
                    slot: slots[column],
                }
            })
        });
        Ok(Self {
            period,
            stride,
            rows,
        })
    }

    /// Writes the band's rows; `rows` holds this block's part of each, which for the last block
    /// can be narrower than the tracks.
    pub(super) fn write(&self, tracks: &Tracks, rows: &mut [&mut [u16]]) {
        for (row, places) in rows.iter_mut().zip(&self.rows) {
            let from = places.map(|p| (tracks.track(p.color, p.track), p.slot));
            for (repeat, columns) in row.chunks_mut(self.period).enumerate() {
                let base = repeat * self.stride;
                for (out, &(track, slot)) in columns.iter_mut().zip(&from) {
                    // A track's entry 0 is the virtual slot -1.
                    *out = track[(base + slot + 1) & MASK];
                }
            }
        }
    }
}
