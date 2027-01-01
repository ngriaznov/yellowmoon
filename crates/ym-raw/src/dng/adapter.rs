//! The bridge between the DNG reader and the ARW-shaped types the pipeline consumes
//! ([`RawMetadata`] and [`RawImage`]) (`docs/38-dng-input.md` section 6).
//!
//! Every layout the probe accepts becomes a [`Layout`]:
//!
//! | The file | The layout | The pipeline |
//! |---|---|---|
//! | 2 by 2 mosaic, three planes, one twice (RGGB in any order, RYYB, other plane colours) | [`Layout::Bayer`], the doubled plane in the green role | the existing path, bit for bit |
//! | block mosaic (Quad Bayer, Nona, Hexadeca), by default | binned to the mosaic of its blocks (a Bayer image of `1/m` the size per side), then as above | the existing path |
//! | any other repeat, four colours, a block mosaic at full resolution | [`Layout::Cfa`] with the levels per phase | R1, the clip mask and the tiling, then the demosaic stage (`DN-09`) |
//! | LinearRaw, three planes | [`Layout::Linear`] | the camera-RGB path |
//! | LinearRaw, four planes | [`Layout::Linear`] | R1 per plane, then the projection of the colour route to three planes (DN-14) |
//! | LinearRaw, two planes | [`Layout::Linear`] | refused at the colour route: two planes cannot place colour (`docs/38` section 35) |
//! | one plane (a monochrome mosaic or LinearRaw) | [`Layout::Linear`], `gray`: the plane copied to three | the camera-RGB path |
//!
//! # Levels
//!
//! A [`Layout::Bayer`] image carries its levels as four numbers per position of the 2 by 2 raster.
//! A black level the four numbers cannot hold (a pattern larger than 2 by 2 that differs inside one
//! position, or `BlackLevelDeltaH` and `V`) is **folded into the samples**: the sample becomes
//! `round(sample - extra)` where `extra` is the black level beyond the position's reference, and the
//! white level of the position drops by the largest extra so that a saturated sample still reads as
//! saturated. For integer black levels the fold is exact; samples are clamped to 0 to 65,535. In a file with
//! `f32` samples the fold is `sample - extra` in `f32`, rounded to nothing and clamped to nothing. The
//! other layouts carry their levels per phase and fold only the row and column deltas.

use rayon::prelude::*;

use super::cfa::CfaLayout;
use super::fuji;
use super::levels::PhaseLevels;
use super::probe::{DngInfo, DngKind, RawLayout, probe_source};
use super::read::{DngPixels, decode_pixels};
use super::refusal::damaged;
use super::sony;
use crate::decode::{DecodeOptions, RawImage, Samples};
use crate::error::RawError;
use crate::layout::{BlockCfa, CfaPattern, DecodeKind, Layout, Plane, Rect};
use crate::metadata::{LevelSource, RawMetadata};
use crate::tiff::ByteSource;

/// The whole stored readout.
fn full_readout(info: &DngInfo) -> Rect {
    Rect {
        x: 0,
        y: 0,
        width: info.width,
        height: info.height,
    }
}

/// What a DNG becomes: the geometry of the decoded data and the levels the layout holds.
#[derive(Debug, Clone)]
pub(crate) struct Shape {
    /// Edge of the blocks that are averaged into one photosite (1 when nothing is binned).
    pub bin: u8,
    /// The layout of the decoded image.
    pub layout: Layout,
    /// Black levels in the order `RawImage::black` uses.
    pub black: [f32; 4],
    /// White levels in the order `RawImage::white` uses.
    pub white: [f32; 4],
}

/// The active area or crop after the blocks of edge `m` are averaged: the largest rectangle of whole
/// blocks inside it, `None` when it is the whole binned image.
fn binned_rect(rect: Rect, m: u32, width: u32, height: u32) -> Option<Rect> {
    let x0 = rect.x.div_ceil(m);
    let y0 = rect.y.div_ceil(m);
    let x1 = (rect.x + rect.width) / m;
    let y1 = (rect.y + rect.height) / m;
    let binned = Rect {
        x: x0,
        y: y0,
        width: x1.saturating_sub(x0),
        height: y1.saturating_sub(y0),
    };
    let whole = Rect {
        x: 0,
        y: 0,
        width,
        height,
    };
    (binned != whole && binned.fits_in(width, height)).then_some(binned)
}

/// The shape of a probed DNG for the block-mosaic choice `block`.
pub(crate) fn shape(info: &DngInfo, block: BlockCfa) -> Shape {
    let full = full_readout(info);
    let phase = info.levels.per_phase(&info.layout);
    match &info.layout {
        RawLayout::Cfa(file_cfa) if file_cfa.planes > 1 => {
            let mut cfa = file_cfa.reduced();
            let mut levels = phase;
            let mut bin = 1u8;
            if block == BlockCfa::Bin
                && let Some(m) = cfa.block_factor()
            {
                bin = m;
                cfa = cfa.binned(m).reduced();
                levels = levels.binned(m);
            }
            let m = u32::from(bin);
            let (width, height) = (info.width / m, info.height / m);
            let (active_area, crop) = if bin == 1 {
                (
                    (info.active_area != full).then_some(info.active_area),
                    (info.default_crop != full).then_some(info.default_crop),
                )
            } else {
                (
                    binned_rect(info.active_area, m, width, height),
                    binned_rect(info.default_crop, m, width, height),
                )
            };
            if let Some(roles) = cfa.bayer_roles() {
                let (black, white) = bayer_levels(&cfa, &levels);
                Shape {
                    bin,
                    layout: Layout::Bayer {
                        pattern: roles.pattern,
                        active_area,
                        crop,
                    },
                    black,
                    white,
                }
            } else {
                let (black, white) = bayer_levels(&cfa, &levels);
                Shape {
                    bin,
                    layout: Layout::Cfa {
                        cfa,
                        levels,
                        active_area,
                        crop,
                    },
                    black,
                    white,
                }
            }
        }
        // One plane, as a mosaic or as LinearRaw: the grey path. The plane is copied to three.
        RawLayout::Cfa(_) | RawLayout::Linear { planes: 1, .. } => {
            let b = phase.black_at(0, 0, 0);
            let w = phase.white_of(0);
            Shape {
                bin: 1,
                layout: Layout::Linear {
                    planes: 3,
                    plane_colors: info.layout.plane_colors().to_vec(),
                    gray: true,
                    levels: phase,
                    active_area: (info.active_area != full).then_some(info.active_area),
                    crop: (info.default_crop != full).then_some(info.default_crop),
                },
                black: [b; 4],
                white: [w; 4],
            }
        }
        RawLayout::Linear {
            planes,
            plane_colors,
        } => {
            let at = |p: usize| (phase.black_at(0, 0, p), phase.white_of(p));
            let n = usize::from(*planes);
            // Red, green, green, blue for three planes; the planes in order, padded, otherwise.
            let order: [usize; 4] = if n == 3 {
                [0, 1, 1, 2]
            } else {
                std::array::from_fn(|i| i.min(n - 1))
            };
            let black = order.map(|p| at(p).0);
            let white = order.map(|p| at(p).1);
            Shape {
                bin: 1,
                layout: Layout::Linear {
                    planes: *planes,
                    plane_colors: plane_colors.clone(),
                    gray: false,
                    levels: phase,
                    active_area: (info.active_area != full).then_some(info.active_area),
                    crop: (info.default_crop != full).then_some(info.default_crop),
                },
                black,
                white,
            }
        }
    }
}

/// The levels of the four positions of the mosaic's top-left 2 by 2 cell, in raster order (for a
/// Bayer layout exactly the numbers of `RawImage::black` and `white`; for another mosaic the first
/// cell, which nothing but the metadata reads).
fn bayer_levels(cfa: &CfaLayout, levels: &PhaseLevels) -> ([f32; 4], [f32; 4]) {
    let mut black = [0.0f32; 4];
    let mut white = [0.0f32; 4];
    for position in 0..4u32 {
        let (x, y) = (position & 1, position >> 1);
        black[position as usize] = levels.black_at(x, y, 0);
        white[position as usize] = levels.white_of(usize::from(cfa.plane_at(x, y)));
    }
    (black, white)
}

/// The layout of a probed DNG for the block-mosaic choice `block`.
pub(crate) fn layout_of(info: &DngInfo, block: BlockCfa) -> Layout {
    shape(info, block).layout
}

/// The line the camera card adds for the layout of a DNG, or `None` when the layout needs no word
/// (`docs/38` sections 6.4 and 6.5).
pub(crate) fn layout_line(info: &DngInfo, block: BlockCfa) -> Option<String> {
    match &info.layout {
        RawLayout::Cfa(cfa) if cfa.planes > 1 => {
            let m = cfa.reduced().block_factor()?;
            let name = match m {
                2 => "Quad Bayer",
                3 => "Nona",
                4 => "Hexadeca",
                _ => "Block mosaic",
            };
            Some(match block {
                BlockCfa::Bin => {
                    let mp = f64::from(info.width / u32::from(m))
                        * f64::from(info.height / u32::from(m))
                        / 1e6;
                    if mp >= 1.0 {
                        format!("{name}: binned to {mp:.0} MP")
                    } else {
                        format!("{name}: binned to {mp:.1} MP")
                    }
                }
                BlockCfa::Full => format!("{name}: full resolution"),
            })
        }
        layout if layout.planes() == 1 => {
            Some("Black and white raw. Colour controls do not apply.".to_owned())
        }
        // A converter's four-colour output: the planes are full resolution, so no demosaic runs
        // (`docs/38` section 35).
        RawLayout::Linear { planes: 4, .. } => {
            Some("Four colour planes, already demosaiced: no demosaic runs.".to_owned())
        }
        _ => None,
    }
}

/// Builds the ARW-shaped metadata of a probed DNG.
pub(crate) fn raw_metadata(info: DngInfo) -> Result<RawMetadata, RawError> {
    // The metadata describes the file as stored: its readout, active area and crop. The decoded
    // image of a block mosaic is smaller (`Shape`), and its layout says so. `cfa` is the
    // placeholder every file that is not a Bayer mosaic has (the ARW path's YCbCr files carry RGGB
    // the same way), and `layout()` answers for a DNG from the probe.
    let shape = shape(&info, BlockCfa::Full);
    let cfa = match &info.layout {
        RawLayout::Cfa(layout) => layout
            .reduced()
            .bayer_roles()
            .map_or(CfaPattern::RGGB, |roles| roles.pattern),
        RawLayout::Linear { .. } => CfaPattern::RGGB,
    };
    let (black, mut white) = (shape.black, shape.white);
    let full = full_readout(&info);
    let active_area = (info.active_area != full).then_some(info.active_area);
    let crop = (info.default_crop != full).then_some(info.default_crop);
    let exif = info.exif.clone();
    // A Sony photo is a Sony photo for its identity whatever route its colour takes: the model ID,
    // the ARW version, the focus data and the ISO come from the original maker note (`MakN`).
    let sony_maker = (info.kind == DngKind::Sony)
        .then_some(info.sony.maker.as_ref())
        .flatten();
    let sony_iso = sony_maker.and_then(|m| m.iso).map(|(iso, _tag)| iso);
    let (iso, iso_source) = if sony_maker.is_some() {
        crate::exif::resolve_iso(sony_iso, &exif.iso_tags)
    } else {
        exif.iso
    }
    .unzip();
    let mut white_source = LevelSource::Default;
    let mut wb_as_shot = None;
    let mut wb_source = None;
    let mut lens_corrections = None;
    if sony::takes_sony_route(&info) {
        if let Some(sony_white) = sony::sony_white(&info, cfa, black, white) {
            white = sony_white;
            white_source = LevelSource::Sr2;
        }
        if let Some((gains, source)) = sony::as_shot_gains(&info, cfa) {
            wb_as_shot = Some(gains);
            wb_source = Some(match source {
                sony::WbSource::AsShotNeutral => LevelSource::RawIfd,
                sony::WbSource::Sr2 => LevelSource::Sr2,
            });
        }
        let tables = info.sony.sr2.as_ref().and_then(|s| s.lens.as_ref());
        lens_corrections = info.lens.tables_to_use(tables);
    }
    // A Fujifilm mosaic on the profiles reads the as-shot white too (`docs/39` section 3.1).
    if fuji::takes_fuji_route(&info) {
        let bayer =
            matches!(&info.layout, RawLayout::Cfa(c) if c.reduced().bayer_roles().is_some());
        let gains = if bayer {
            sony::as_shot_gains(&info, cfa).map(|(gains, _)| gains)
        } else {
            fuji::as_shot_rggb_gains(&info).map(|g| cfa.rggb_to_positions(g))
        };
        if let Some(gains) = gains {
            wb_as_shot = Some(gains);
            wb_source = Some(LevelSource::RawIfd);
        }
    }
    let stated = |on: bool| {
        if on {
            LevelSource::RawIfd
        } else {
            LevelSource::Default
        }
    };
    Ok(RawMetadata {
        make: info.make.clone(),
        model: info.model.clone(),
        model_id: sony_maker.and_then(|m| m.model_id),
        arw_version: sony_maker.and_then(|m| m.file_format),
        software: exif.software,
        iso,
        iso_source,
        exposure_time_s: exif.exposure_time_s,
        f_number: exif.f_number,
        exposure_comp_ev: exif.exposure_comp_ev,
        focal_length_mm: exif.focal_length_mm,
        focal_length_35mm: exif.focal_length_35mm,
        sensor_diagonal_mm: exif.sensor_diagonal_mm,
        lens_model: exif.lens_model,
        capture_time: exif.capture_time,
        orientation: info.orientation,
        width: info.width,
        height: info.height,
        bits_per_sample: info.bits_per_sample,
        samples_per_pixel: info.samples_per_pixel,
        compression: info.compression,
        photometric: info.photometric,
        raw_file_type: None,
        decode: DecodeKind::Dng,
        storage: info.storage.clone(),
        cfa,
        active_area,
        crop,
        black,
        white,
        black_source: stated(info.levels.black_stated),
        white_source: if white_source == LevelSource::Sr2 {
            LevelSource::Sr2
        } else {
            stated(info.levels.white_stated)
        },
        wb_as_shot,
        wb_source,
        lens_corrections,
        tone_curve: None,
        preview: info.preview,
        gps: None,
        focus: sony_maker.and_then(|m| m.focus),
        af_area_setting: sony_maker.and_then(|m| m.af_area_setting),
        raf: None,
        dng: Some(Box::new(info)),
    })
}

/// Probes a DNG and returns the ARW-shaped metadata.
pub(crate) fn probe(source: &dyn ByteSource) -> Result<RawMetadata, RawError> {
    raw_metadata(probe_source(source)?)
}

/// Averages each `m` by `m` block of `data` (`width` by `height` pixels, one sample each) into one
/// sample: the mean, rounded half up, over whole blocks anchored at the top-left pixel. The
/// remainder columns and rows of an image that is not a multiple of `m` are dropped. The mean of
/// the samples has the mean of the blocks' black levels as its black level
/// ([`PhaseLevels::binned`]), so no level handling is needed here. Integer arithmetic only: the
/// result does not depend on the thread count.
pub(crate) fn bin_blocks(data: &[u16], width: usize, height: usize, m: usize) -> Plane<u16> {
    let (nw, nh) = (width / m, height / m);
    let n = (m * m) as u32;
    let mut out = vec![0u16; nw * nh];
    out.par_chunks_mut(nw.max(1))
        .enumerate()
        .for_each(|(by, row)| {
            for (bx, slot) in row.iter_mut().enumerate() {
                let mut sum = 0u32;
                for dy in 0..m {
                    let start = (by * m + dy) * width + bx * m;
                    sum += data[start..start + m]
                        .iter()
                        .map(|v| u32::from(*v))
                        .sum::<u32>();
                }
                *slot = ((sum + n / 2) / n) as u16;
            }
        });
    Plane {
        width: nw,
        height: nh,
        data: out,
    }
}

/// [`bin_blocks`] for `f32` samples: the mean of each block, summed in `f64` row by row and left to
/// right (a fixed order), then rounded to `f32`.
pub(crate) fn bin_blocks_f32(data: &[f32], width: usize, height: usize, m: usize) -> Plane<f32> {
    let (nw, nh) = (width / m, height / m);
    let n = (m * m) as f64;
    let mut out = vec![0f32; nw * nh];
    out.par_chunks_mut(nw.max(1))
        .enumerate()
        .for_each(|(by, row)| {
            for (bx, slot) in row.iter_mut().enumerate() {
                let mut sum = 0f64;
                for dy in 0..m {
                    let start = (by * m + dy) * width + bx * m;
                    for v in &data[start..start + m] {
                        sum += f64::from(*v);
                    }
                }
                *slot = (sum / n) as f32;
            }
        });
    Plane {
        width: nw,
        height: nh,
        data: out,
    }
}

/// Subtracts from every sample the black level it has beyond the reference the layout holds:
/// `extra(x, y, c)` is the extra black of channel `c` of pixel `(x, y)` (stored coordinates). A
/// sample becomes `round(sample - extra)`, clamped to 0 to 65,535. A saturated sample then reads
/// `extra` below the white level, which the clip rule's margin (0.5 % of the range) absorbs for any
/// real file.
fn fold_black(
    data: &mut [u16],
    width: usize,
    channels: usize,
    extra: &(dyn Fn(usize, usize, usize) -> f32 + Sync),
) {
    data.par_chunks_mut((width * channels).max(1))
        .enumerate()
        .for_each(|(y, row)| {
            for (x, px) in row.chunks_exact_mut(channels).enumerate() {
                for (c, sample) in px.iter_mut().enumerate() {
                    let e = extra(x, y, c);
                    if e != 0.0 {
                        *sample = (f32::from(*sample) - e).round().clamp(0.0, 65_535.0) as u16;
                    }
                }
            }
        });
}

/// [`fold_black`] for `f32` samples: `sample - extra` in `f32`, with no rounding to an integer and
/// no clamping (a sample below black stays negative).
fn fold_black_f32(
    data: &mut [f32],
    width: usize,
    channels: usize,
    extra: &(dyn Fn(usize, usize, usize) -> f32 + Sync),
) {
    data.par_chunks_mut((width * channels).max(1))
        .enumerate()
        .for_each(|(y, row)| {
            for (x, px) in row.chunks_exact_mut(channels).enumerate() {
                for (c, sample) in px.iter_mut().enumerate() {
                    let e = extra(x, y, c);
                    if e != 0.0 {
                        *sample -= e;
                    }
                }
            }
        });
}

/// True when a Bayer layout cannot hold the black levels of `phase`: a repeat larger than 2 by 2
/// whose phases differ inside one position.
fn pattern_needs_fold(phase: &PhaseLevels) -> bool {
    if phase.rows <= 2 && phase.cols <= 2 {
        return false;
    }
    let (rows, cols) = (u32::from(phase.rows), u32::from(phase.cols));
    (0..rows).any(|y| (0..cols).any(|x| phase.black_at(x, y, 0) != phase.black_at(x & 1, y & 1, 0)))
}

/// The extra black of a row or column delta at stored pixel `(x, y)` (zero outside the active area).
fn delta_at(info: &DngInfo, x: usize, y: usize) -> f32 {
    let area = info.active_area;
    let (ax, ay) = (x as i64 - i64::from(area.x), y as i64 - i64::from(area.y));
    let pick = |deltas: &[f32], i: i64, len: u32| {
        if i < 0 || i >= i64::from(len) {
            0.0
        } else {
            deltas.get(i as usize).copied().unwrap_or(0.0)
        }
    };
    pick(&info.levels.black_delta_h, ax, area.width)
        + pick(&info.levels.black_delta_v, ay, area.height)
}

/// Decodes the pixels of a DNG whose metadata [`probe`] made.
pub(crate) fn decode(
    source: &dyn ByteSource,
    meta: RawMetadata,
    options: &DecodeOptions,
) -> Result<RawImage, RawError> {
    let Some(info) = meta.dng.as_deref() else {
        return Err(damaged("a DNG without its description"));
    };
    let mut pixels = decode_pixels(source, info)?;
    let shape = shape(info, options.block_cfa);
    let (w, h) = (info.width as usize, info.height as usize);
    let channels = match &info.layout {
        RawLayout::Linear { planes, .. } => usize::from(*planes),
        RawLayout::Cfa(_) => 1,
    };
    // `BlackLevelDeltaH` and `V` are added to the black level of every pixel of the active area.
    // The layouts hold levels per phase, not per row and column, so the samples take them.
    if !info.levels.black_delta_h.is_empty() || !info.levels.black_delta_v.is_empty() {
        let extra = |x: usize, y: usize, _: usize| delta_at(info, x, y);
        match &mut pixels {
            DngPixels::U16(data) => fold_black(data, w, channels, &extra),
            DngPixels::F32(data) => fold_black_f32(data, w, channels, &extra),
        }
    }
    // Block mosaics are averaged into one photosite.
    let (mut width, mut height) = (w, h);
    if shape.bin > 1 {
        let m = usize::from(shape.bin);
        match &mut pixels {
            DngPixels::U16(data) => {
                let binned = bin_blocks(data, w, h, m);
                (width, height, *data) = (binned.width, binned.height, binned.data);
            }
            DngPixels::F32(data) => {
                let binned = bin_blocks_f32(data, w, h, m);
                (width, height, *data) = (binned.width, binned.height, binned.data);
            }
        }
    }
    // A black pattern that the four numbers of a Bayer layout cannot hold.
    if matches!(shape.layout, Layout::Bayer { .. }) {
        let mut phase = info.levels.per_phase(&info.layout);
        if shape.bin > 1 {
            phase = phase.binned(shape.bin);
        }
        if pattern_needs_fold(&phase) {
            let extra = |x: usize, y: usize, _: usize| {
                phase.black_at(x as u32, y as u32, 0)
                    - phase.black_at((x & 1) as u32, (y & 1) as u32, 0)
            };
            match &mut pixels {
                DngPixels::U16(data) => fold_black(data, width, 1, &extra),
                DngPixels::F32(data) => fold_black_f32(data, width, 1, &extra),
            }
        }
    }
    // The grey path: the plane copied to three.
    let gray = matches!(shape.layout, Layout::Linear { gray: true, .. });
    let plane_width = if gray { width * 3 } else { width * channels };
    fn triple<T: Copy>(data: &[T]) -> Vec<T> {
        let mut rgb = Vec::with_capacity(data.len() * 3);
        for v in data {
            rgb.extend_from_slice(&[*v, *v, *v]);
        }
        rgb
    }
    let corrupt = || damaged("the decoded samples do not fill the image");
    let plane: Samples = match pixels {
        DngPixels::U16(data) => {
            let data = if gray { triple(&data) } else { data };
            Plane::from_vec(plane_width, height, data)
                .ok_or_else(corrupt)?
                .into()
        }
        DngPixels::F32(data) => {
            let data = if gray { triple(&data) } else { data };
            Plane::from_vec(plane_width, height, data)
                .ok_or_else(corrupt)?
                .into()
        }
    };
    Ok(RawImage {
        layout: shape.layout,
        data: plane,
        // A binned block mosaic has its own levels; every other file keeps the metadata's (the
        // Sony route's SR2 white level is in them).
        black: if shape.bin > 1 {
            shape.black
        } else {
            meta.black
        },
        white: if shape.bin > 1 {
            shape.white
        } else {
            meta.white
        },
        wb_as_shot: meta.wb_as_shot,
        qstep: None,
        lens: meta.lens_corrections.clone(),
        tone_curve: None,
        preview: meta.preview,
        meta,
    })
}
