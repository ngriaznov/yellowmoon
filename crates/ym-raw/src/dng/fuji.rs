//! Which DNGs are a Fujifilm body's mosaic, and so take that body's profile (`docs/39` section 3.1).

use super::cfa::PlaneColor;
use super::probe::{DngInfo, DngKind, RawLayout};
use crate::raf::{is_x_or_gfx, probe::TAG_EXPOSURE_OFFSET, probe::Tags};
use crate::tiff::ByteOrder;

/// A tag's text without the blanks and NULs around it.
fn trimmed(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || c == '\0')
}

/// Whether this DNG's make is Fujifilm.
#[must_use]
pub(crate) fn is_fujifilm(make: &str) -> bool {
    trimmed(make).eq_ignore_ascii_case("fujifilm")
}

/// Whether this DNG takes the Fujifilm profiles: make `FUJIFILM`, an X or GFX model (the RAF reader's rule,
/// [`is_x_or_gfx`]) and a mosaic of red, green and blue. A linear (demosaiced) file and the other FinePix
/// models keep the file's matrices.
#[must_use]
pub fn takes_fuji_route(info: &DngInfo) -> bool {
    let RawLayout::Cfa(cfa) = &info.layout else {
        return false;
    };
    info.kind == DngKind::Other
        && is_fujifilm(&info.make)
        && is_x_or_gfx(&info.model)
        && plane_order(&cfa.plane_colors).is_some()
}

/// The most blocks of the private data that are walked.
const MAX_BLOCKS: usize = 64;

/// The exposure offset in the RAF record of `DNGPrivateData`: Adobe's converter copies the RAF's tag
/// block there, and only tag 0x9650 is read from it. `None` when there is no record, it cannot be read or
/// it has no such tag; a damaged value of the tag is `Some(0.0)`, which reads as an unstated offset.
///
/// The data is `Adobe\0`, then blocks of a 4-character name, a big-endian length and the body, padded to
/// even. The body of `RAF ` is `MM`, a length and the start of the RAF header, then a length and the tag
/// block.
#[must_use]
pub(crate) fn recorded_exposure_offset(private: &[u8]) -> Option<f64> {
    let mut rest = private.strip_prefix(b"Adobe\0")?;
    for _ in 0..MAX_BLOCKS {
        let length = usize::try_from(ByteOrder::Big.u32(rest, 4)?).ok()?;
        let end = length.checked_add(8)?;
        let body = rest.get(8..end)?;
        if rest.starts_with(b"RAF ") {
            let tags = Tags::read(record_directory(body)?).ok()?;
            tags.get(TAG_EXPOSURE_OFFSET)?;
            return Some(tags.exposure_offset_ev().unwrap_or(0.0));
        }
        rest = rest.get(end.checked_add(length % 2)?..)?;
    }
    None
}

/// The tag block inside the body of a `RAF ` record.
fn record_directory(body: &[u8]) -> Option<&[u8]> {
    if !body.starts_with(b"MM") {
        return None;
    }
    let number = |at: usize| usize::try_from(ByteOrder::Big.u32(body, at)?).ok();
    let at = number(2)?.checked_add(6)?;
    let start = at.checked_add(4)?;
    body.get(start..start.checked_add(number(at)?)?)
}

/// Where red, green and blue are among three planes; `None` for any other set of colours.
#[must_use]
pub fn plane_order(colors: &[PlaneColor]) -> Option<[usize; 3]> {
    let at = |wanted| colors.iter().position(|c| *c == wanted);
    (colors.len() == 3).then_some(())?;
    Some([
        at(PlaneColor::Red)?,
        at(PlaneColor::Green)?,
        at(PlaneColor::Blue)?,
    ])
}

/// `AsShotNeutral` as red, green and blue; `None` when it is missing, not three values or not positive.
#[must_use]
pub fn neutral_rgb(info: &DngInfo) -> Option<[f64; 3]> {
    let RawLayout::Cfa(cfa) = &info.layout else {
        return None;
    };
    let order = plane_order(&cfa.plane_colors)?;
    let neutral = info.colour.as_shot_neutral.as_deref()?;
    if neutral.len() != 3 || neutral.iter().any(|n| !n.is_finite() || *n <= 0.0) {
        return None;
    }
    Some(order.map(|plane| neutral[plane]))
}

/// The as-shot gains of a Fujifilm mosaic that is not Bayer (X-Trans), in R, G1, G2, B order with green
/// at 1024: what [`RawMetadata::wb_as_shot`](crate::metadata::RawMetadata) holds for such a mosaic.
#[must_use]
pub(crate) fn as_shot_rggb_gains(info: &DngInfo) -> Option<[f32; 4]> {
    let [r, g, b] = neutral_rgb(info)?;
    let gain = |n: f64| (1024.0 * g / n) as f32;
    let gains = [gain(r), 1024.0, 1024.0, gain(b)];
    gains
        .iter()
        .all(|v| v.is_finite() && *v > 0.0)
        .then_some(gains)
}
