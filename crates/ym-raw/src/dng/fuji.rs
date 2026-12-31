//! Which DNGs are a Fujifilm body's mosaic, and so take that body's profile (`docs/39` section 3.1).

use super::cfa::PlaneColor;
use super::opcodes::Opcode;
use super::probe::{DngInfo, DngKind, RawLayout};
use super::samples::SampleFormat;
use crate::layout::Rect;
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
fn recorded_tags(private: &[u8]) -> Option<Tags> {
    Tags::read(record_directory(record_body(private)?)?).ok()
}

/// The body of the `RAF ` block of `DNGPrivateData`.
///
/// The data is `Adobe\0`, then blocks of a 4-character name, a big-endian length and the body, padded to
/// even. The body of `RAF ` is `MM`, a length and the start of the RAF header, then a length and the tag
/// block.
fn record_body(private: &[u8]) -> Option<&[u8]> {
    let mut rest = private.strip_prefix(b"Adobe\0")?;
    for _ in 0..MAX_BLOCKS {
        let length = usize::try_from(ByteOrder::Big.u32(rest, 4)?).ok()?;
        let end = length.checked_add(8)?;
        let body = rest.get(8..end)?;
        if rest.starts_with(b"RAF ") {
            return Some(body);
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

/// Where the firmware is in the part of the RAF header that the record keeps: byte 60 of the file, and the
/// record starts after the 16 bytes of the magic.
const RECORD_FIRMWARE_AT: usize = 44;

/// The firmware of the camera (`0203` is 2.03) from the RAF record of `DNGPrivateData`; `None` when there
/// is no record or it does not hold four digits there.
#[must_use]
pub(crate) fn recorded_firmware(private: &[u8]) -> Option<String> {
    let body = record_body(private)?;
    if !body.starts_with(b"MM") {
        return None;
    }
    let header_len = usize::try_from(ByteOrder::Big.u32(body, 2)?).ok()?;
    let header = body.get(6..header_len.checked_add(6)?)?;
    let digits = header.get(RECORD_FIRMWARE_AT..)?.first_chunk::<4>()?;
    digits
        .iter()
        .all(u8::is_ascii_digit)
        .then(|| digits.iter().copied().map(char::from).collect())
}

/// Takes for a converter's DNG what its RAF would give and the DNG does not state: the lens tables, the black
/// level, the white level and the output size (`docs/39` section 3.2).
///
/// Only for a file that takes the Fujifilm route and carries the RAF record. A file whose default crop is
/// the record's crop loses its `DefaultScale`, so that it is exported at the RAF's size. The tables come from the camera's
/// block (tag 0xC000 of the copied tag block) where it has them; then the file's own warp and radial
/// vignetting opcodes are removed, also where the camera states no correction. Without them in the block the
/// distortion and CA of the file's warp are restated as tables, so that the picture is framed as a RAF is, and
/// the vignetting opcode stays. A block with sampled tables that fail the checks changes nothing of the lens.
pub(crate) fn apply_camera_block(info: &mut DngInfo) {
    if !takes_fuji_route(info) {
        return;
    }
    let Some(tags) = recorded_tags(&info.private_data) else {
        return;
    };
    if table_frame(info, &tags).is_some() {
        info.default_scale = None;
    }
    let block = CameraBlock(tags.get(TAG_CAMERA_BLOCK).unwrap_or_default());
    let read = info.levels.clone();
    apply_white(info);
    apply_black(info, block);
    if info.levels != read {
        info.levels_replaced = Some(Box::new(read));
    }
    if block.has_sampled_tables() {
        if let Some(lens) = block_lens(info, &tags, block) {
            info.opcodes.remove_lens_corrections();
            info.raf_lens = Some(lens);
        }
    } else if !block.has_sampled_shape()
        && let Some(lens) = warp_lens(info, &tags, block)
    {
        info.opcodes.remove_lens_warps();
        info.raf_lens = Some(lens);
    }
}

/// The white of the RAF reader instead of the converter's: no tag of a RAF holds it, so it is `2^bits - 1`,
/// which here is the smallest such number that is not below the stated white (4000 and 4094 give 4095). Only
/// for integer samples with one white for all and no linearization table.
fn apply_white(info: &mut DngInfo) {
    if info.sample_format != SampleFormat::UnsignedInt || info.levels.linearization.is_some() {
        return;
    }
    let Some(&stated) = info.levels.white.first() else {
        return;
    };
    let uniform = info.levels.white.iter().all(|&w| w == stated);
    if !uniform || stated.fract() != 0.0 || !(1.0..65_536.0).contains(&stated) {
        return;
    }
    let full = (stated as u32 + 1).next_power_of_two() - 1;
    info.levels.white.fill(full as f32);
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

/// The frame the tables are written over, and the readout's width: the RAF's crop. `None` for a file that
/// another program has cut or scaled, which is not that image.
fn table_frame(info: &DngInfo, tags: &Tags) -> Option<(u32, Rect)> {
    let [height, width] = tags.pair(TAG_FULL_SIZE)?;
    let crop = crop_of(tags, width, height).ok()?;
    let near = |a: u32, b: u32| a.abs_diff(b) <= b / 64;
    (near(info.default_crop.width, crop.width) && near(info.default_crop.height, crop.height))
        .then_some((width, crop))
}

fn half_diagonal(crop: Rect) -> f64 {
    f64::from(crop.width).hypot(f64::from(crop.height)) / 2.0
}

/// Reads `stated` as a RAF's tables are read. `None` when a table it states is not accepted.
fn accept(stated: &RafLensTables, width: u32, crop: Rect) -> Option<FujiLensCorrection> {
    // A camera that states nothing of any kind is a statement too.
    let read = FujiLensCorrection::read(stated, width, crop).unwrap_or_default();
    let accepted = (stated.distortion.is_none() || read.distortion.is_some())
        && (stated.chromatic_aberration.is_none() || read.chromatic_aberration.is_some())
        && (stated.vignetting.is_none() || read.vignetting.is_some());
    accepted.then_some(read)
}

/// The lens correction a block with sampled tables states. `None` leaves the file as it is: a crop these
/// rules refuse, a warp that would be needed and cannot be restated, or a table they do not accept.
fn block_lens(info: &DngInfo, tags: &Tags, block: CameraBlock<'_>) -> Option<FujiLensCorrection> {
    let (width, crop) = table_frame(info, tags)?;
    let frame = Frame {
        gfx: trimmed(&info.model).starts_with("GFX"),
        half_diagonal: half_diagonal(crop),
    };
    let warp = if block.lacks_distortion() {
        match warp_tables(info, frame.half_diagonal) {
            Restated::Refused => return None,
            Restated::NoWarp => None,
            Restated::Tables(t) => Some(t.distortion),
        }
    } else {
        None
    };
    accept(&block.lens_tables(&frame, warp)?, width, crop)
}

/// The correction of a file whose block has no sampled tables: the distortion of the block's radial table
/// (4096 bytes) or else of the file's warp, and the CA of the warp. `None` leaves the file as it is.
fn warp_lens(info: &DngInfo, tags: &Tags, block: CameraBlock<'_>) -> Option<FujiLensCorrection> {
    let (width, crop) = table_frame(info, tags)?;
    let half = half_diagonal(crop);
    let warp = match warp_tables(info, half) {
        Restated::Refused => return None,
        Restated::NoWarp => None,
        Restated::Tables(t) => Some(t),
    };
    let radial = block.radial_distortion();
    if warp.is_none() && radial.is_none() {
        return None;
    }
    let zoom = block.stated_zoom();
    let distortion = radial.or_else(|| warp.as_ref().map(|w| w.distortion));
    let stated = stated_tables(
        half,
        distortion,
        warp.and_then(|w| w.chromatic_aberration),
        zoom,
    );
    accept(&stated, width, crop)
}

/// Distortion in percent at `0, 0.1, .. 1` and CA factors minus one at `0.1, .. 1`, in the form of a RAF's
/// tags. A table that corrects nothing is left out.
fn stated_tables(
    half_diagonal: f64,
    distortion: Option<[f64; 11]>,
    chromatic_aberration: Option<[[f64; 10]; 2]>,
    zoom: Option<[i32; 2]>,
) -> RafLensTables {
    let first = [half_diagonal as i32, 11];
    let table = |from: i32, values: &mut dyn Iterator<Item = [i32; 2]>| {
        let mut out = vec![first];
        out.extend((from..=10).map(|k| [k, 10]));
        out.extend(values);
        out
    };
    let distortion = distortion
        .map(|d| d.map(|p| [(p * 1000.0).round() as i32, 1000]))
        .filter(|d| d.iter().any(|v| v[0] != 0))
        .map(|d| table(0, &mut d.into_iter()));
    let chromatic_aberration = chromatic_aberration
        .map(|c| c.map(|c| c.map(|v| [(v * 1e6).round() as i32, 1_000_000])))
        .filter(|c| c.iter().flatten().any(|v| v[0] != 0))
        .map(|c| table(1, &mut c.into_iter().flatten()));
    RafLensTables {
        distortion,
        chromatic_aberration,
        vignetting: None,
        zoom,
    }
}

/// A file's warp restated at the radii of the camera's tables.
struct Warp {
    /// Percent at the raw radii `0, 0.1, .. 1` of the crop.
    distortion: [f64; 11],
    /// Red and blue against green, minus one, at `0.1, .. 1`; `None` for a warp of one plane.
    chromatic_aberration: Option<[[f64; 10]; 2]>,
}

/// What [`warp_tables`] finds.
enum Restated {
    /// The file has a warp that cannot be stated this way.
    Refused,
    /// The file has no warp.
    NoWarp,
    Tables(Box<Warp>),
}

/// The steps in which a warp is checked to rise, up to the radius it is read at.
const MONOTONE_STEPS: u32 = 200;

/// The file's own warp as tables. The warp takes a corrected radius `r` to the raw radius `r f(r)`, and the
/// distortion table states `f(r) / f(0) - 1` of the green plane at the raw radius (the zoom `f(0)` is chosen
/// again by the renderer); CA is each other plane's raw radius against green's. A table reaches past the
/// radius the polynomial was fitted over where the lens has barrel distortion, so the raw radius must rise
/// all the way to the radius read.
fn warp_tables(info: &DngInfo, half_diagonal: f64) -> Restated {
    let warps: Vec<&Opcode> = info
        .opcodes
        .list(3)
        .iter()
        .map(|e| &e.opcode)
        .filter(|o| matches!(o, Opcode::WarpRectilinear(_) | Opcode::WarpFisheye(_)))
        .collect();
    let warp = match warps.as_slice() {
        [] => return Restated::NoWarp,
        [Opcode::WarpRectilinear(warp)] => warp,
        _ => return Restated::Refused,
    };
    let RawLayout::Cfa(cfa) = &info.layout else {
        return Restated::Refused;
    };
    let Some([red, green, blue]) = plane_order(&cfa.plane_colors) else {
        return Restated::Refused;
    };
    let planes = warp.planes.as_slice();
    let chosen = match planes {
        [plane] => [plane, plane, plane],
        _ if planes.len() == 3 => [&planes[red], &planes[green], &planes[blue]],
        _ => return Restated::Refused,
    };
    let centred = warp.center.iter().all(|c| (c - 0.5).abs() < 0.01);
    if !centred || warp.reciprocal || chosen.iter().any(|p| p.tangential != [0.0; 2]) {
        return Restated::Refused;
    }
    let factors =
        chosen.map(|plane| move |r: f64| plane.radial.iter().rev().fold(0.0, |sum, k| sum * r + k));
    let zoom = factors[1](0.0);
    // The warp's radius is 1 at the farthest corner of the active area.
    let area = info.active_area;
    let scale = half_diagonal / (f64::from(area.width).hypot(f64::from(area.height)) / 2.0);
    let mut distortion = [0.0; 11];
    let mut ca = [[0.0; 10]; 2];
    for (k, percent) in distortion.iter_mut().enumerate() {
        let raw = k as f64 / 10.0 * scale;
        let (mut low, mut high) = (0.0, 2.0 * raw);
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            if middle * factors[1](middle) < raw {
                low = middle;
            } else {
                high = middle;
            }
        }
        let corrected = 0.5 * (low + high);
        let rises = factors.iter().all(|f| {
            let mut before = -1.0;
            (0..=MONOTONE_STEPS).all(|i| {
                let r = corrected * f64::from(i) / f64::from(MONOTONE_STEPS);
                let out = r * f(r);
                let rises = out > before || (corrected == 0.0 && out >= before);
                before = out;
                rises
            })
        });
        let reached = (corrected * factors[1](corrected) - raw).abs() < 1e-6;
        if !rises || !reached {
            return Restated::Refused;
        }
        *percent = (factors[1](corrected) / zoom - 1.0) * 100.0;
        if let Some(i) = k.checked_sub(1) {
            ca[0][i] = factors[0](corrected) / factors[1](corrected) - 1.0;
            ca[1][i] = factors[2](corrected) / factors[1](corrected) - 1.0;
        }
    }
    if !distortion.iter().all(|p| p.abs() <= 40.0) {
        return Restated::Refused;
    }
    Restated::Tables(Box::new(Warp {
        distortion,
        chromatic_aberration: (planes.len() == 3).then_some(ca),
    }))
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
