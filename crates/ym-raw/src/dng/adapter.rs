//! The bridge between the DNG reader and the ARW-shaped types the pipeline consumes
//! ([`RawMetadata`] and [`RawImage`]).
//!
//! A DNG that the pipeline can hold today (a rectangular 2 by 2 red, green, blue Bayer mosaic, or
//! three-plane LinearRaw) becomes a [`RawMetadata`] with `decode` [`DecodeKind::Dng`] and the full
//! [`DngInfo`] in [`RawMetadata::dng`]. Everything else is [`DngRefusal::NotYet`] here: `DN-08`
//! threads [`CfaLayout`](super::cfa::CfaLayout) through the pipeline and removes these cases.
//!
//! The levels are on the scale of the decoded samples, per position of the 2 by 2 raster
//! (`rggb_to_positions` order is *not* used: the positions are the raster order of the mosaic as
//! stored). A black level that varies per row or column (`BlackLevelDeltaH` and `V`) or has a
//! repeat that does not fit 2 by 2 is `NotYet` here and fully described in [`DngInfo`].

use super::probe::{DngInfo, DngKind, RawLayout, probe_source};
use super::read::decode_pixels;
use super::refusal::not_yet;
use super::sony;
use crate::decode::RawImage;
use crate::error::RawError;
use crate::layout::{CfaPattern, ChromaSubsampling, DecodeKind, Layout, Plane, Rect};
use crate::metadata::{LevelSource, RawMetadata};
use crate::tiff::ByteSource;

/// What the adapter keeps for the ARW-shaped metadata.
fn full_readout(info: &DngInfo) -> Rect {
    Rect {
        x: 0,
        y: 0,
        width: info.width,
        height: info.height,
    }
}

/// The levels of the four raster positions (mosaic) or of red, green, green, blue (three planes).
fn four_levels(info: &DngInfo) -> Result<([f32; 4], [f32; 4]), RawError> {
    if !info.levels.black_delta_h.is_empty() || !info.levels.black_delta_v.is_empty() {
        return Err(not_yet("black levels that change per row or column"));
    }
    let phase = info.levels.per_phase(&info.layout);
    match &info.layout {
        RawLayout::Cfa(cfa) => {
            if 2 % phase.rows != 0 || 2 % phase.cols != 0 {
                return Err(not_yet(
                    "a black level pattern larger than the mosaic's 2 by 2",
                ));
            }
            let mut black = [0.0f32; 4];
            let mut white = [0.0f32; 4];
            for position in 0..4u32 {
                let (x, y) = (position & 1, position >> 1);
                black[position as usize] = phase.black_at(x, y, 0);
                white[position as usize] = phase.white_of(usize::from(cfa.plane_at(x, y)));
            }
            Ok((black, white))
        }
        RawLayout::Linear { .. } => {
            if phase.rows != 1 || phase.cols != 1 {
                return Err(not_yet("a black level pattern on a LinearRaw image"));
            }
            let at = |p: usize| (phase.black_at(0, 0, p), phase.white_of(p));
            let (r, g, b) = (at(0), at(1), at(2));
            Ok(([r.0, g.0, g.0, b.0], [r.1, g.1, g.1, b.1]))
        }
    }
}

/// Builds the ARW-shaped metadata of a probed DNG.
pub(crate) fn raw_metadata(info: DngInfo) -> Result<RawMetadata, RawError> {
    let cfa = match &info.layout {
        RawLayout::Cfa(layout) => match layout.bayer_2x2() {
            Some(pattern) => pattern,
            None => {
                return Err(not_yet(
                    "a colour filter pattern other than a 2 by 2 red, green, blue Bayer mosaic (DN-08)",
                ));
            }
        },
        // A LinearRaw image is not a mosaic: `cfa` is the placeholder every non-mosaic file has
        // (the ARW path's YCbCr files carry RGGB the same way) and nothing reads it.
        RawLayout::Linear { planes: 3, .. } => CfaPattern::RGGB,
        RawLayout::Linear { planes, .. } => {
            return Err(not_yet(format!("LinearRaw with {planes} planes (DN-08)")));
        }
    };
    let (black, mut white) = four_levels(&info)?;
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
        dng: Some(Box::new(info)),
    })
}

/// Probes a DNG and returns the ARW-shaped metadata.
pub(crate) fn probe(source: &dyn ByteSource) -> Result<RawMetadata, RawError> {
    raw_metadata(probe_source(source)?)
}

/// Decodes the pixels of a DNG whose metadata [`probe`] made.
pub(crate) fn decode(source: &dyn ByteSource, meta: RawMetadata) -> Result<RawImage, RawError> {
    let Some(info) = meta.dng.as_deref() else {
        return Err(not_yet("a DNG without its description"));
    };
    let data = decode_pixels(source, info)?;
    let channels = usize::from(info.samples_per_pixel);
    let width = info.width as usize
        * if matches!(info.layout, RawLayout::Linear { .. }) {
            channels
        } else {
            1
        };
    let plane = Plane::from_vec(width, info.height as usize, data)
        .ok_or_else(|| super::refusal::damaged("the decoded samples do not fill the image"))?;
    let layout = match &info.layout {
        RawLayout::Cfa(_) => meta.layout(),
        RawLayout::Linear { .. } => Layout::Ycbcr {
            subsampling: ChromaSubsampling::Yuv444,
        },
    };
    Ok(RawImage {
        layout,
        data: plane,
        black: meta.black,
        white: meta.white,
        wb_as_shot: meta.wb_as_shot,
        qstep: None,
        lens: meta.lens_corrections.clone(),
        tone_curve: None,
        preview: meta.preview,
        meta,
    })
}
