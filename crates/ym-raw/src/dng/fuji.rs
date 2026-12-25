//! Which DNGs are a Fujifilm body's mosaic, and so take that body's profile (`docs/39` section 3.1).

use super::cfa::PlaneColor;
use super::probe::{DngInfo, DngKind, RawLayout};

/// A tag's text without the blanks and NULs around it.
fn trimmed(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || c == '\0')
}

/// Whether this DNG takes the Fujifilm profiles: make `FUJIFILM`, a model that starts with `X` or `GFX`,
/// and a mosaic of red, green and blue. A linear (demosaiced) file and the FinePix models keep the file's
/// matrices.
#[must_use]
pub fn takes_fuji_route(info: &DngInfo) -> bool {
    let RawLayout::Cfa(cfa) = &info.layout else {
        return false;
    };
    let model = trimmed(&info.model);
    info.kind == DngKind::Other
        && trimmed(&info.make).eq_ignore_ascii_case("fujifilm")
        && (model.starts_with('X') || model.starts_with("GFX"))
        && plane_order(&cfa.plane_colors).is_some()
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
