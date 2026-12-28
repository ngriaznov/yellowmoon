//! What is round a thin line (`docs/37` section 2.3, the lines rule): how busy the picture beside it is.
//!
//! The Auto rule heals a line over a smooth surround (sky, a wall out of focus), where a copied patch cannot be told from the
//! truth and costs a tenth of a Fill's time, and fills it where there is something to get wrong. The measure is the spread of the
//! analysis picture in a ring round the piece, section by section:
//!
//! - the picture is the Input's at 0 EV (section 3.2), so no grade and no exposure moves the choice;
//! - its luma code is averaged over blocks of [`block_px`] pixels first, so that noise is not taken for detail. The LogC4 curve's
//!   straight toe also holds the noise of deep shadows down;
//! - the ring is cut into squares of the photo; a square's spread is the standard deviation of its block means, in stops;
//! - the piece's number is the 90th percentile of the squares, so that a line which is mostly over sky and crosses a roof for a
//!   tenth of its length counts as busy.
//!
//! Sums are taken in reading order on one thread, so the number has the same bits everywhere.

use ym_color::mask_raster::Area;
use ym_color::removal::RemovalMask;

use crate::analysis::{FieldError, PictureSource, grow_square};
use crate::holes::{Frame, Piece};

/// The smallest block that is averaged, px.
pub const BLOCK_MIN_PX: usize = 4;
/// A block is this fraction of the long edge: the noise of a block falls with its side.
pub const BLOCK_OF_LONG_EDGE: f64 = 0.001;
/// The LogC4 codes of one stop (`docs/02` C9).
pub const CODES_PER_STOP: f64 = 0.0648;
/// The weights of the luma code.
const LUMA: [f64; 3] = [0.25, 0.67, 0.08];
/// The side of a section of the ring is at least this, px, and this many thicknesses.
const SECTION_MIN_PX: f64 = 48.0;
const SECTION_OF_THICKNESS: f64 = 6.0;
/// A square with fewer blocks of ring says nothing.
const SECTION_MIN_BLOCKS: usize = 8;
/// The percentile of the sections that stands for the piece.
const PERCENTILE: f64 = 0.9;

/// The side of the averaged blocks at this frame, px.
#[must_use]
pub fn block_px(frame: Frame) -> usize {
    ((BLOCK_OF_LONG_EDGE * frame.long_edge() as f64).round() as usize).max(BLOCK_MIN_PX)
}

/// The spread round `piece` in stops; 0 where no section has ring enough to say. `mask` is the piece's own
/// ([`crate::analysis::piece_masks`]) and `excluded` says which pixels belong to another hole.
///
/// # Errors
/// The errors of the picture's read.
pub fn ring_spread(
    picture: &dyn PictureSource,
    mask: &RemovalMask,
    piece: &Piece,
    frame: Frame,
    excluded: &dyn Fn(i64, i64) -> bool,
) -> Result<f64, FieldError> {
    let block = block_px(frame);
    // The ring reaches past the filled area by the piece's thickness, and by three blocks at least.
    let reach = (piece.thickness_px.ceil() as usize).max(3 * block).max(8);
    let own = Area {
        x: mask.window.x,
        y: mask.window.y,
        w: mask.window.w,
        h: mask.window.h,
    };
    let area = own.grown(reach, &Area::whole(frame.width, frame.height));
    if area.is_empty() {
        return Ok(0.0);
    }
    let (w, h) = (area.w, area.h);
    let filled: Vec<bool> = (0..w * h)
        .map(|i| mask.in_filled(area.x + (i % w) as i64, area.y + (i / w) as i64))
        .collect();
    let near = grow_square(&filled, w, h, reach);
    let read = picture.window(area)?;
    let codes = read.data();
    if codes.len() != w * h {
        return Err(FieldError::Failed(
            "The picture could not be read round the line.".to_owned(),
        ));
    }
    let section = (SECTION_OF_THICKNESS * piece.thickness_px)
        .max(SECTION_MIN_PX)
        .ceil() as i64;
    let b = block as i64;
    // The luma of every block that lies wholly in the ring, with the section of its centre. Blocks and sections are the photo's.
    let mut blocks: Vec<((i64, i64), f64)> = Vec::new();
    let first = |v: i64| (v + b - 1).div_euclid(b) * b;
    let mut y0 = first(area.y);
    while y0 + b <= area.y + h as i64 {
        let mut x0 = first(area.x);
        while x0 + b <= area.x + w as i64 {
            let mut sum = 0.0;
            let whole = (y0..y0 + b).all(|y| {
                (x0..x0 + b).all(|x| {
                    let i = (y - area.y) as usize * w + (x - area.x) as usize;
                    if filled[i] || !near[i] || excluded(x, y) {
                        return false;
                    }
                    let c = codes[i];
                    sum += LUMA[0] * c[0] + LUMA[1] * c[1] + LUMA[2] * c[2];
                    true
                })
            });
            if whole && sum.is_finite() {
                let centre = (
                    (y0 + b / 2).div_euclid(section),
                    (x0 + b / 2).div_euclid(section),
                );
                blocks.push((centre, sum / (b * b) as f64));
            }
            x0 += b;
        }
        y0 += b;
    }
    // A stable sort keeps the reading order inside a section.
    blocks.sort_by_key(|&(key, _)| key);
    let mut spreads: Vec<f64> = blocks
        .chunk_by(|a, b| a.0 == b.0)
        .filter(|s| s.len() >= SECTION_MIN_BLOCKS)
        .map(|s| {
            let n = s.len() as f64;
            let mean = s.iter().map(|v| v.1).sum::<f64>() / n;
            let var = s.iter().map(|v| (v.1 - mean) * (v.1 - mean)).sum::<f64>() / n;
            var.sqrt() / CODES_PER_STOP
        })
        .collect();
    spreads.sort_by(f64::total_cmp);
    let Some(last) = spreads.len().checked_sub(1) else {
        return Ok(0.0);
    };
    // The percentile with linear interpolation between the two nearest ranks.
    let at = PERCENTILE * last as f64;
    let (lo, hi) = (at.floor() as usize, at.ceil() as usize);
    Ok(spreads[lo] + (spreads[hi] - spreads[lo]) * (at - lo as f64))
}
