//! Which DNGs are a Fujifilm body's mosaic, and so take that body's profile (`docs/39` section 3.1).

use super::cfa::PlaneColor;
use super::opcodes::Opcode;
use super::probe::{DngInfo, DngKind, RawLayout};
use crate::raf::block::{CameraBlock, Frame};
use crate::raf::probe::{TAG_EXPOSURE_OFFSET, Tags, crop_of};
use crate::raf::{FujiLensCorrection, RafLensTables, is_x_or_gfx};
use crate::tiff::ByteOrder;

/// The tag of the camera's development parameters ([`CameraBlock`]).
const TAG_CAMERA_BLOCK: u16 = 0xC000;
/// The tag of the readout size, height then width.
const TAG_FULL_SIZE: u16 = 0x0100;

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

/// The RAF's tag block in `DNGPrivateData`, where Adobe's converter copies it; `None` when there is no
/// record or it cannot be read.
///
/// The data is `Adobe\0`, then blocks of a 4-character name, a big-endian length and the body, padded to
/// even. The body of `RAF ` is `MM`, a length and the start of the RAF header, then a length and the tag
/// block.
fn recorded_tags(private: &[u8]) -> Option<Tags> {
    let mut rest = private.strip_prefix(b"Adobe\0")?;
    for _ in 0..MAX_BLOCKS {
        let length = usize::try_from(ByteOrder::Big.u32(rest, 4)?).ok()?;
        let end = length.checked_add(8)?;
        let body = rest.get(8..end)?;
        if rest.starts_with(b"RAF ") {
            return Tags::read(record_directory(body)?).ok();
        }
        rest = rest.get(end.checked_add(length % 2)?..)?;
    }
    None
}

/// The exposure offset (tag 0x9650) in the RAF record of `DNGPrivateData`. `None` when there is no
/// record, it cannot be read or it has no such tag; a damaged value of the tag is `Some(0.0)`, which reads
/// as an unstated offset.
#[must_use]
pub(crate) fn recorded_exposure_offset(private: &[u8]) -> Option<f64> {
    let tags = recorded_tags(private)?;
    tags.get(TAG_EXPOSURE_OFFSET)?;
    Some(tags.exposure_offset_ev().unwrap_or(0.0))
}

/// Takes from the camera's block (tag 0xC000 of the copied tag block) what a RAF takes from the CFA
/// directory the DNG does not carry: the lens tables and the black level (`docs/39` section 3.2).
///
/// Only for a file that takes the Fujifilm route. With lens tables, the file's own warp and radial
/// vignetting opcodes are removed: the camera's statement is the one source, also where it states no
/// correction. A block that is missing or does not pass the checks changes nothing.
pub(crate) fn apply_camera_block(info: &mut DngInfo) {
    if !takes_fuji_route(info) {
        return;
    }
    let Some(tags) = recorded_tags(&info.private_data) else {
        return;
    };
    let Some(block) = tags.get(TAG_CAMERA_BLOCK).map(CameraBlock) else {
        return;
    };
    apply_black(info, block);
    if let Some(lens) = block_lens(info, &tags, block) {
        info.opcodes.remove_lens_corrections();
        info.raf_lens = Some(lens);
    }
}

/// The camera's black instead of the file's, where the file states one whole number for every photosite
/// and the block has one run close to it.
fn apply_black(info: &mut DngInfo, block: CameraBlock<'_>) {
    let levels = &mut info.levels;
    let Some(&stated) = levels.black.first() else {
        return;
    };
    let uniform = levels.black.iter().all(|&b| b == stated)
        && levels.black_delta_h.is_empty()
        && levels.black_delta_v.is_empty()
        && levels.linearization.is_none();
    if !uniform || stated.fract() != 0.0 || !(1.0..65_536.0).contains(&stated) {
        return;
    }
    if let Some(camera) = block.black(stated as u32)
        && levels.white.iter().all(|&w| w > camera as f32)
    {
        levels.black.fill(camera as f32);
    }
}

/// The lens correction the block states, read by the same rules as a RAF's tables. `None` leaves the
/// file as it is: no tables, a crop these rules refuse, or a table they do not accept.
fn block_lens(info: &DngInfo, tags: &Tags, block: CameraBlock<'_>) -> Option<FujiLensCorrection> {
    let [height, width] = tags.pair(TAG_FULL_SIZE)?;
    let crop = crop_of(tags, width, height).ok()?;
    // A file that another program has cut or scaled is not the image the tables are written over.
    let near = |a: u32, b: u32| a.abs_diff(b) <= b / 64;
    if !near(info.default_crop.width, crop.width) || !near(info.default_crop.height, crop.height) {
        return None;
    }
    let frame = Frame {
        gfx: trimmed(&info.model).starts_with("GFX"),
        half_diagonal: f64::from(crop.width).hypot(f64::from(crop.height)) / 2.0,
    };
    let warp = if block.lacks_distortion() {
        warp_distortion(info, frame.half_diagonal)?
    } else {
        None
    };
    let stated: RafLensTables = block.lens_tables(&frame, warp)?;
    // A camera that states nothing of any kind is a statement too.
    let read = FujiLensCorrection::read(&stated, width, crop).unwrap_or_default();
    let accepted = (stated.distortion.is_none() || read.distortion.is_some())
        && (stated.chromatic_aberration.is_none() || read.chromatic_aberration.is_some())
        && (stated.vignetting.is_none() || read.vignetting.is_some());
    accepted.then_some(read)
}

/// The distortion of the file's own warp as percent at the radii `0, 0.1, .. 1` of the crop, for a block
/// without a distortion table: the warp takes a corrected radius `r` to the raw radius `r f(r)`, and the
/// table states `f(r) / f(0) - 1` at the raw radius (the zoom `f(0)` is chosen again by the renderer).
///
/// The outer `None` refuses the block: the file has a warp that cannot be stated this way. The inner one is
/// a file without a warp.
#[allow(clippy::option_option)]
fn warp_distortion(info: &DngInfo, half_diagonal: f64) -> Option<Option<[f64; 11]>> {
    let warps: Vec<&Opcode> = info
        .opcodes
        .list(3)
        .iter()
        .map(|e| &e.opcode)
        .filter(|o| matches!(o, Opcode::WarpRectilinear(_) | Opcode::WarpFisheye(_)))
        .collect();
    let warp = match warps.as_slice() {
        [] => return Some(None),
        [Opcode::WarpRectilinear(warp)] => warp,
        _ => return None,
    };
    let plane = match warp.planes.as_slice() {
        [plane] | [_, plane, _] => plane,
        _ => return None,
    };
    let centred = warp.center.iter().all(|c| (c - 0.5).abs() < 0.01);
    if !centred || warp.reciprocal || plane.tangential != [0.0; 2] {
        return None;
    }
    let factor = |r: f64| plane.radial.iter().rev().fold(0.0, |sum, k| sum * r + k);
    let zoom = factor(0.0);
    // The warp's radius is 1 at the farthest corner of the active area.
    let area = info.active_area;
    let scale = half_diagonal / (f64::from(area.width).hypot(f64::from(area.height)) / 2.0);
    let mut percent = [0.0; 11];
    for (k, value) in percent.iter_mut().enumerate() {
        let raw = k as f64 / 10.0 * scale;
        let (mut low, mut high) = (0.0, 2.0 * raw);
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            if middle * factor(middle) < raw {
                low = middle;
            } else {
                high = middle;
            }
        }
        *value = (factor(0.5 * (low + high)) / zoom - 1.0) * 100.0;
    }
    percent
        .iter()
        .all(|p| p.abs() <= 40.0)
        .then_some(Some(percent))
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
