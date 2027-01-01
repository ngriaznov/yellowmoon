//! The bridge between the RAF reader and the ARW-shaped types the pipeline consumes
//! ([`RawMetadata`] and [`RawImage`]) (`docs/39-fuji-raf.md` section 2).
//!
//! An X-Trans file becomes [`Layout::Cfa`] with a 6 by 6 repeat and the levels per phase, a Bayer
//! file [`Layout::Bayer`]. The valid area and the crop are both the file's crop: the borders
//! outside it hold rows and columns of zeros on real files.
//!
//! The white levels and the as-shot gains are those of the ARW: gains per position of the 2 by 2
//! raster as stored (the green level is 302 rather than about 1024; only ratios are used).
//! [`RawMetadata::compression`] holds the RAF mode (0, 2 or 3) and `photometric` the TIFF code of a
//! colour filter array.

use super::compressed::StripParams;
use super::probe::{RafInfo, RafMosaic, probe_full};
use super::{RafCompression, compressed, uncompressed};
use crate::decode::{DecodeOptions, RawImage};
use crate::dng::{CfaLayout, PhaseLevels, PlaneColor, Stagger};
use crate::error::RawError;
use crate::exif;
use crate::layout::{CfaPattern, DecodeKind, Layout, Plane};
use crate::metadata::{LevelSource, PHOTOMETRIC_CFA, RawMetadata, RawStorage};
use crate::tiff::ByteSource;

/// The mosaic of the file as a [`Layout`].
pub(crate) fn layout_of(info: &RafInfo) -> Layout {
    let area = Some(info.crop);
    match &info.mosaic {
        RafMosaic::Bayer { pattern } => Layout::Bayer {
            pattern: *pattern,
            active_area: area,
            crop: area,
        },
        RafMosaic::XTrans { table } => {
            let cfa = CfaLayout {
                rows: 6,
                cols: 6,
                plane_of: table.clone(),
                planes: 3,
                plane_colors: vec![PlaneColor::Red, PlaneColor::Green, PlaneColor::Blue],
                stagger: Stagger::Rectangular,
            };
            let levels = PhaseLevels {
                rows: 6,
                cols: 6,
                planes: 1,
                black: info.black.iter().map(|&b| b as f32).collect(),
                white: vec![info.white as f32; 3],
            };
            Layout::Cfa {
                cfa,
                levels,
                active_area: area,
                crop: area,
            }
        }
    }
}

/// The pattern the four-number fields of the metadata are written for: the file's own on Bayer, a
/// placeholder RGGB on X-Trans (as for a DNG).
fn pattern_of(info: &RafInfo) -> CfaPattern {
    match &info.mosaic {
        RafMosaic::Bayer { pattern } => *pattern,
        RafMosaic::XTrans { .. } => CfaPattern::RGGB,
    }
}

/// Probes a RAF into the common metadata.
pub(crate) fn probe_metadata(source: &dyn ByteSource) -> Result<RawMetadata, RawError> {
    let (info, exif) = probe_full(source)?;
    let cfa = pattern_of(&info);
    // The first 2 by 2 cell of the black levels in raster order (the whole of it on Bayer).
    let cell = |x: usize, y: usize| -> f32 {
        let columns = if info.mosaic.is_xtrans() { 6 } else { 2 };
        info.black[y * columns + x] as f32
    };
    let black = [cell(0, 0), cell(1, 0), cell(0, 1), cell(1, 1)];
    let [g, r, b] = info.as_shot_grb.map(|v| v as f32);
    let (iso, iso_source) = exif::resolve_iso(None, &exif.iso).unzip();
    Ok(RawMetadata {
        make: exif.make.clone().unwrap_or_else(|| "FUJIFILM".to_owned()),
        model: info.model.clone(),
        model_id: None,
        arw_version: None,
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
        bits_per_sample: info.bits,
        samples_per_pixel: 1,
        compression: info.compression.header_value() as u16,
        photometric: PHOTOMETRIC_CFA,
        raw_file_type: None,
        decode: DecodeKind::Raf {
            compression: info.compression,
        },
        storage: RawStorage::Strips {
            offsets: vec![info.strip_offset],
            byte_counts: vec![info.strip_length],
            rows_per_strip: info.height,
        },
        cfa,
        active_area: Some(info.crop),
        crop: Some(info.crop),
        black,
        white: [info.white as f32; 4],
        black_source: LevelSource::RawIfd,
        white_source: LevelSource::Default,
        wb_as_shot: Some(cfa.rggb_to_positions([r, g, g, b])),
        wb_source: Some(LevelSource::RawIfd),
        lens_corrections: None,
        tone_curve: None,
        preview: Some(info.jpeg),
        gps: exif.gps,
        focus: None,
        af_area_setting: None,
        dng: None,
        raf: Some(Box::new(info)),
    })
}

/// Decodes the pixels of a probed RAF. `meta` came from [`probe_metadata`] of the same source.
pub(crate) fn decode_image(
    source: &dyn ByteSource,
    meta: RawMetadata,
    _options: &DecodeOptions,
) -> Result<RawImage, RawError> {
    let info = meta
        .raf
        .as_deref()
        .ok_or_else(|| RawError::corrupt("the file is not described as a RAF"))?;
    let (width, height) = (info.width as usize, info.height as usize);
    let pixels = u64::from(info.width) * u64::from(info.height);
    let length = info.strip_length;
    // A stored strip is never more than 16 bits per sample (a compressed one is smaller).
    if length > pixels * 2 + (1 << 20)
        || info
            .strip_offset
            .checked_add(length)
            .is_none_or(|end| end > source.len())
    {
        return Err(RawError::corrupt(
            "the raw data is larger than the image allows",
        ));
    }
    if info.compression == RafCompression::Uncompressed
        && uncompressed::Packing::of(length, pixels, info.bits).is_none()
    {
        return Err(RawError::corrupt(format!(
            "the raw data holds {length} bytes, which fits no packing of {width} x {height}"
        )));
    }
    let mut strip = vec![
        0u8;
        usize::try_from(length).map_err(|_| {
            RawError::corrupt("the raw data is larger than the image allows")
        })?
    ];
    source.read_at(info.strip_offset, &mut strip)?;
    let data: Plane<u16> = match info.compression {
        RafCompression::Uncompressed => uncompressed::decode(&strip, width, height, info.bits)?,
        _ => compressed::decode(
            &strip,
            &StripParams {
                width,
                height,
                bits: info.bits,
                mosaic: info.mosaic.clone(),
                compression: info.compression,
            },
        )?,
    };
    Ok(RawImage {
        layout: layout_of(info),
        data: data.into(),
        black: meta.black,
        white: meta.white,
        wb_as_shot: meta.wb_as_shot,
        qstep: None,
        lens: None,
        tone_curve: None,
        preview: meta.preview,
        meta,
    })
}
