//! Which way a DNG goes into the pipeline, and what the person is told about it (`docs/38-dng-input.md`
//! sections 3, 4.3, 5.6 and 5.8).
//!
//! A DNG takes the **Sony route** (the registry's profile of the body, as its ARW would) when it is a
//! Sony photo whose mosaic the camera recorded ([`ym_raw::dng::sony::takes_sony_route`], DN-06). Every
//! other DNG, our own export (which copies `Make` "SONY" into IFD0 and is told apart first by the probe)
//! and a Sony file the converter demosaiced is a linear camera image with its colour in the file: the
//! **matrix route** turns the file's matrices into the matrix that takes the camera values to AWG4 in place
//! of the spectral profile (`ym_color::dng_matrix`, DN-07).
//!
//! A Fujifilm RAF takes a **profile** too, one of the Fujifilm ones, and states a few things of its own
//! beside the pixels that no other file does: the camera's whites for two lights (the white scale of a body
//! without curves), an exposure offset and lens tables (`docs/39-fuji-raf.md` sections 3 and 4).
//!
//! This module is the one switch. [`color_route_of`] answers from the file's metadata and nothing else, so
//! the estimates, the Before view, the camera card, `ym info` and the render all agree.

use ym_color::consts::{D65_XY, Vec3, xy_to_xyz};
use ym_color::dng_matrix::{
    AsShotSource, DngColorError, DngColorInput, MatrixRoute, PipelineRoute, illuminant_cct_k,
};
use ym_color::exposure::{CAMERA_GAIN_EV, FUJI_ENGINE_GAIN_EV};
use ym_profiles::color_matrices::ColorMatrices;
use ym_profiles::detect::{CameraCopy, CameraMatch, MatchKind};
use ym_profiles::file_white::{self, FILE_DAYLIGHT_K, FileWhites};
use ym_profiles::profile::Profile;
use ym_profiles::registry::WHITE_SCALE_RANGE;
use ym_raw::dng::fuji::{self, takes_fuji_route};
use ym_raw::dng::sony::takes_sony_route;
use ym_raw::dng::{DngInfo, DngKind, RawLayout};
use ym_raw::error::{DngRefusal, RawError};
use ym_raw::metadata::RawMetadata;
use ym_raw::raf::FujiLensCorrection;

/// The camera card's second line of a Before view that is not a body's own rendering.
pub const BEFORE_NOTE: &str = "Before shows a generic camera rendering.";
/// The card line of an own export: the look and grade are already in the pixels.
pub const OWN_EXPORT_NOTE: &str =
    "The look and grade are already in this file; the pipeline applies its own on top.";
/// The line for a file with no white balance.
pub const NO_WHITE_BALANCE_NOTE: &str = "No white balance in this file.";
/// The line for a white the iteration of section 5.3 could not settle.
pub const UNUSUAL_LIGHT_NOTE: &str = "The light in this file is unusual. Its colours may be off.";
/// The line of a monochrome file (`docs/38` section 6.5): one plane, no matrices, no colour.
pub const MONOCHROME_NOTE: &str = "Black and white raw. Colour controls do not apply.";
/// The line of a four-colour sensor (`docs/38` section 5.11): the matrices in the file mix four
/// channels to three.
pub const FOUR_COLOUR_NOTE: &str = "This sensor has four colour channels.";
/// The line of a Sony photo that the converter demosaiced (`docs/38` section 4.3): its mosaic is gone,
/// so the profile of the body cannot be used and the matrices in the file are.
pub const DEMOSAICED_NOTE: &str = "The converter demosaiced this photo.";
/// The line of an Apple ProRAW file (`docs/38` section 7.9).
pub const PRORAW_NOTE: &str =
    "Apple has already processed this photo; colour and noise follow its settings.";
/// What the Profile row says for a photo on the matrix route.
pub const PROFILE_ROW: &str = "Matrices in the file";

/// How a file's colour is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorRoute {
    /// The registry's profile of the body: an ARW, or a Sony photo's DNG with the camera's mosaic.
    Sony,
    /// A Fujifilm profile, with what the file states beside its pixels: a RAF.
    Fujifilm,
    /// The colour tags of the file: every other DNG.
    Matrix,
}

/// How a file's colour is made, for `ym info` (`docs/38` section 11, `docs/39` section 5): the id for
/// JSON and the words for the text row. `stand_in` says whether the profile is a body's own or
/// another's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteName {
    /// `sony_registry`, `sony_stand_in`, `fujifilm_registry`, `fujifilm_stand_in`, `matrix` or
    /// `own_export`.
    pub id: &'static str,
    /// `Sony (registry)`, `Fujifilm (stand-in)`, `Matrix`, `Own export`, ...
    pub text: &'static str,
}

/// The route named for `ym info`; `None` for an ARW.
#[must_use]
pub fn route_name(meta: &RawMetadata, stand_in: bool) -> Option<RouteName> {
    let name = |id, text| RouteName { id, text };
    let own = meta
        .dng
        .as_ref()
        .is_some_and(|d| d.kind == DngKind::OwnExport);
    Some(match color_route_of(meta) {
        ColorRoute::Sony if meta.dng.is_none() => return None,
        ColorRoute::Sony if stand_in => name("sony_stand_in", "Sony (stand-in)"),
        ColorRoute::Sony => name("sony_registry", "Sony (registry)"),
        ColorRoute::Fujifilm if stand_in => name("fujifilm_stand_in", "Fujifilm (stand-in)"),
        ColorRoute::Fujifilm => name("fujifilm_registry", "Fujifilm (registry)"),
        ColorRoute::Matrix if own => name("own_export", "Own export"),
        ColorRoute::Matrix => name("matrix", "Matrix"),
    })
}

/// The one switch: how the colour of `meta`'s file is made.
#[must_use]
pub fn color_route_of(meta: &RawMetadata) -> ColorRoute {
    match meta.dng.as_deref() {
        // A Fujifilm mosaic DNG takes the profiles, as its RAF does (`docs/39` section 3.1).
        Some(info) if takes_fuji_route(info) => ColorRoute::Fujifilm,
        Some(info) if uses_matrix_route(info) => ColorRoute::Matrix,
        Some(_) => ColorRoute::Sony,
        None if meta.raf.is_some() => ColorRoute::Fujifilm,
        None => ColorRoute::Sony,
    }
}

/// The white scale a body's file gives for `profile` (`docs/39` sections 3 and 3.1): for a Fujifilm body
/// that borrows a profile, the file's own daylight white against the profile's. `None` for a body with its
/// own curves (the scale is 1, 1, 1), for a file without the data and for every other maker.
///
/// A RAF states the white itself. A converter's DNG does not keep it, so it is taken from the table of what
/// the model's RAFs state ([`file_white::recorded_whites`]), and the two files get the same scale. A model
/// that is not in the table has only the DNG's matrix for D65, which only a stand-in takes: a body of the
/// profile's own sensor family is closer to 1, 1, 1 than to its matrix.
#[must_use]
pub fn file_white_scale(
    meta: &RawMetadata,
    matched: &CameraMatch,
    profile: &Profile,
) -> Option<Vec3> {
    if color_route_of(meta) != ColorRoute::Fujifilm || matched.how == MatchKind::Exact {
        return None;
    }
    if let Some(info) = meta.dng.as_deref() {
        // A file that does not state its as-shot white does not state its body's colour either: an HDR
        // merge can hold a placeholder matrix.
        fuji::neutral_rgb(info)?;
        if let Some(whites) = file_white::recorded_whites(&meta.model, info.raf_firmware.as_deref())
        {
            return file_white::white_scale(&whites, profile).map(|s| s.scale);
        }
        if matches!(matched.how, MatchKind::SensorFamily { .. }) {
            return None;
        }
        return dng_white_scale(info, profile);
    }
    let tags = &meta.raf.as_deref()?.standard_whites;
    let values: Vec<u32> = tags
        .iter()
        .flat_map(|w| [w.grb[0], w.grb[1], w.grb[2], w.illuminant])
        .collect();
    let whites = FileWhites::from_tag(&values)?;
    file_white::white_scale(&whites, profile).map(|s| s.scale)
}

/// The `CalibrationIlluminant` code of D65.
const ILLUMINANT_D65: u16 = 21;

/// The white scale from a DNG's matrix for D65, with its `CameraCalibration` and `AnalogBalance`: the
/// profile's white at [`FILE_DAYLIGHT_K`] over the body's white for D65. The matrices for Fujifilm bodies
/// call that light D65 where the body's own daylight white is the profile's D55 one (`docs/39` section
/// 3.1). `None` without such a matrix, or for a scale outside [`WHITE_SCALE_RANGE`].
fn dng_white_scale(info: &DngInfo, profile: &Profile) -> Option<Vec3> {
    let input = color_input(info);
    let stated = input
        .calibration_illuminant
        .iter()
        .zip(&input.color_matrix)
        .any(|(code, matrix)| *code == Some(ILLUMINANT_D65) && matrix.is_some());
    let RawLayout::Cfa(cfa) = &info.layout else {
        return None;
    };
    let order = fuji::plane_order(&cfa.plane_colors)?;
    if !stated {
        return None;
    }
    let route = MatrixRoute::new(&input).ok()?;
    let matrix = route
        .xyz_to_camera(illuminant_cct_k(ILLUMINANT_D65)?)
        .ok()?;
    let white = xy_to_xyz(D65_XY);
    let dot = |plane: usize| -> Option<f64> {
        let row = matrix.get(plane)?;
        Some((0..3).map(|k| row[k] * white[k]).sum())
    };
    let [r, g, b] = [dot(order[0])?, dot(order[1])?, dot(order[2])?];
    let curves = profile.locus.rgb_at(FILE_DAYLIGHT_K);
    let scale = [curves[0] * g / r, 1.0, curves[2] * g / b];
    scale
        .iter()
        .all(|v| WHITE_SCALE_RANGE.contains(v))
        .then_some(scale)
}

/// The largest exposure offset read from a file, in stops; a larger one is taken as damage.
const MAX_EXPOSURE_OFFSET_EV: f64 = 5.0;

/// The exposure offset read for a RAF that states none: what the X bodies write at DR100.
const UNSTATED_OFFSET_EV: f64 = -0.72;

/// What Adobe's converter writes as `BaselineExposure` for a Fujifilm body whose exposure offset is 0:
/// the offset is `-(BaselineExposure + 0.57)`.
const ADOBE_FUJI_BASELINE_EV: f64 = 0.57;

/// The smallest offset a DNG's `BaselineExposure` can imply and still count as stated: less is a RAF that
/// wrote 0.
const MIN_IMPLIED_OFFSET_EV: f64 = 0.01;

/// The exposure offset of a Fujifilm file, `None` when it states none. A RAF writes it, and a converter's
/// DNG keeps it in its private data; a DNG without that record gives what `BaselineExposure` implies.
fn fuji_exposure_offset_ev(meta: &RawMetadata) -> Option<f64> {
    let recorded = match meta.raf.as_deref() {
        Some(raf) => Some(raf.exposure_offset_ev.unwrap_or(0.0)),
        None => meta.dng.as_deref()?.raf_exposure_offset_ev,
    };
    let offset = if let Some(recorded) = recorded {
        Some(recorded).filter(|v| *v != 0.0)?
    } else {
        let baseline = meta
            .dng
            .as_deref()?
            .baseline_exposure
            .filter(|v| *v != 0.0)?;
        Some(-(baseline + ADOBE_FUJI_BASELINE_EV)).filter(|v| v.abs() > MIN_IMPLIED_OFFSET_EV)?
    };
    Some(offset).filter(|v| v.abs() <= MAX_EXPOSURE_OFFSET_EV)
}

/// The camera's gain for a photo on a profile, in stops: where auto exposure starts and what the Before
/// view applies. For a Fujifilm file it is minus its exposure offset, which moves with the dynamic range
/// setting, plus [`FUJI_ENGINE_GAIN_EV`]; else it is the constant measured on the Sony engines. An offset
/// that is missing, damaged or exactly 0 is not stated (the X-T100 and X-T200 write 0 while their own JPEGs
/// are as far above the raw as other bodies') and is read as -0.72 (`docs/39` sections 3 and 3.1).
#[must_use]
pub fn camera_gain_ev(meta: &RawMetadata) -> f64 {
    if color_route_of(meta) != ColorRoute::Fujifilm {
        return CAMERA_GAIN_EV;
    }
    FUJI_ENGINE_GAIN_EV - fuji_exposure_offset_ev(meta).unwrap_or(UNSTATED_OFFSET_EV)
}

/// The lens tables of a file that brings them outside the Sony tags and the DNG opcodes: a RAF's, or
/// those of the camera's block in a Fujifilm DNG (`docs/39` section 3.2).
#[must_use]
pub fn file_lens_tables(meta: &RawMetadata) -> Option<FujiLensCorrection> {
    match meta.raf.as_deref() {
        Some(raf) => raf.lens_correction(),
        None => meta.dng.as_deref()?.raf_lens.clone(),
    }
}

/// What a demosaic of a mosaic that is not Bayer reads of the camera's colour (`docs/38` section 6.4).
#[derive(Clone, Debug, PartialEq)]
pub struct MosaicResponses {
    /// The planes' response to XYZ, one row per plane.
    pub xyz_to_camera: Vec<[f64; 3]>,
    /// What the planes record of the as-shot white; empty when it cannot be placed.
    pub neutral: Vec<f64>,
    /// The planes the chain carries from the file's planes.
    pub projection: [[f64; 4]; 3],
}

/// The profile a photo is developed with, for [`mosaic_responses`].
#[derive(Clone, Copy, Debug)]
pub struct ProfileColor<'a> {
    /// The camera profile.
    pub profile: &'a Profile,
    /// The body's white scale (`CameraMatch::white_scale`).
    pub white_scale: Vec3,
}

/// The as-shot white of a RAF when it states none, on the profile's scale.
const FALLBACK_WHITE_K: f64 = 5500.0;

/// The mosaic responses of a photo: the file's matrices for a DNG, and for a RAF the least squares
/// XYZ-to-camera matrix of the profile at the photo's as-shot light, in the body's own raw scale
/// (`docs/39` section 3).
///
/// A profile without such matrices (only `--profile` with a Sony profile gets here) gives the A7R IV's
/// D65 matrix, which shapes the demosaic filters and nothing else.
///
/// # Errors
///
/// What is missing, in words: a DNG whose tags make no matrix, or a RAF without a profile.
pub fn mosaic_responses(
    meta: &RawMetadata,
    colour: Option<ProfileColor<'_>>,
) -> Result<MosaicResponses, String> {
    const IDENTITY: [[f64; 4]; 3] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ];
    if color_route_of(meta) != ColorRoute::Fujifilm {
        let route = pipeline_route_of(meta)
            .map_err(|e| format!("The colours in this file can't be read: {e}."))?
            .ok_or_else(|| "This photo's pixels have no colour description.".to_owned())?;
        return Ok(MosaicResponses {
            xyz_to_camera: route.xyz_to_camera,
            neutral: route.neutral,
            projection: route.projection,
        });
    }
    let ProfileColor {
        profile,
        white_scale,
    } = colour.ok_or_else(|| "This photo's pixels have no colour description.".to_owned())?;
    // The body's as-shot white, green at 1: a RAF's green, red and blue levels, or a DNG's neutral.
    let body_white = match meta.dng.as_deref() {
        Some(info) => fuji::neutral_rgb(info).map(|[r, g, b]| [r / g, 1.0, b / g]),
        None => meta
            .raf
            .as_deref()
            .map(|raf| raf.as_shot_grb.map(f64::from))
            .filter(|grb| grb.iter().all(|v| *v > 0.0))
            .map(|[g, r, b]| [g / r, 1.0, g / b]),
    };
    let white = body_white.map_or_else(
        || profile.locus.rgb_at(FALLBACK_WHITE_K),
        |w| std::array::from_fn(|c| w[c] * white_scale[c]),
    );
    let cct_k = profile
        .locus
        .rgb_to_cct_duv(white)
        .map_or(FALLBACK_WHITE_K, |r| r.cct_k);
    let matrix = profile
        .camera_matrices
        .as_ref()
        .and_then(|t| t.at(1e6 / cct_k))
        .unwrap_or_else(|| ColorMatrices::shipped().fallback().xyz_d65_to_camera);
    Ok(MosaicResponses {
        xyz_to_camera: (0..3)
            .map(|c| matrix[c].map(|v| v / white_scale[c]))
            .collect(),
        neutral: body_white.map_or_else(Vec::new, Vec::from),
        projection: IDENTITY,
    })
}

/// The route of a DNG; `None` for every other file.
#[must_use]
pub fn dng_route_of(meta: &RawMetadata) -> Option<ColorRoute> {
    meta.dng.as_ref().map(|_| color_route_of(meta))
}

/// Whether this DNG's colour comes from its own matrices: every DNG that neither the Sony route nor the
/// Fujifilm profiles take.
#[must_use]
pub fn uses_matrix_route(info: &DngInfo) -> bool {
    !takes_sony_route(info) && !takes_fuji_route(info)
}

/// The colour tags of a DNG in the shape the maths takes, with the file's baseline exposure
/// (`BaselineExposure` plus `BaselineExposureOffset`).
#[must_use]
pub fn color_input(info: &DngInfo) -> DngColorInput {
    let tags = &info.colour;
    let baseline = match (info.baseline_exposure, info.baseline_exposure_offset) {
        (None, None) => None,
        (a, b) => Some(a.unwrap_or(0.0) + b.unwrap_or(0.0)),
    };
    DngColorInput {
        planes: usize::from(info.planes()),
        color_matrix: tags.color_matrix.clone(),
        calibration_illuminant: tags.calibration_illuminant,
        camera_calibration: tags.camera_calibration.clone(),
        forward_matrix: tags.forward_matrix.clone(),
        reduction_matrix: tags.reduction_matrix.clone(),
        analog_balance: tags.analog_balance.clone(),
        as_shot_neutral: tags.as_shot_neutral.clone(),
        as_shot_white_xy: tags.as_shot_white_xy,
        baseline_exposure_ev: baseline,
    }
}

/// The matrix route of a photo, or `None` when the photo goes the Sony way (an ARW, or a Sony DNG with a
/// mosaic).
///
/// # Errors
///
/// [`DngColorError`] for a DNG whose colour description cannot make a matrix.
pub fn route_of(meta: &RawMetadata) -> Result<Option<MatrixRoute>, DngColorError> {
    match meta.dng.as_deref() {
        Some(info) if uses_matrix_route(info) => MatrixRoute::new(&color_input(info)).map(Some),
        _ => Ok(None),
    }
}

/// How the photo is named on its card: `Make Model`, the model alone when the make is empty or the model
/// already starts with it, "DNG" when the file names neither.
fn body_name(info: &DngInfo) -> String {
    let make = info
        .make
        .trim_matches(|c: char| c.is_whitespace() || c == '\0');
    let model = info
        .model
        .trim_matches(|c: char| c.is_whitespace() || c == '\0');
    match (make.is_empty(), model.is_empty()) {
        (true, true) => "DNG".to_owned(),
        (true, false) => model.to_owned(),
        (false, true) => make.to_owned(),
        (false, false) => {
            if model
                .to_ascii_lowercase()
                .starts_with(&make.to_ascii_lowercase())
            {
                model.to_owned()
            } else {
                format!("{make} {model}")
            }
        }
    }
}

/// The camera card's copy for a photo on the matrix route (`docs/38` sections 5.8 and 10.2): who it is,
/// that its colours come from the matrices in the file, that Before is a generic rendering, and what is
/// unusual about the file. `None` for a photo that does not take the matrix route.
///
/// The STAND-IN tag is never shown: no profile stands in for the body, so no claim of emulation is made.
#[must_use]
pub fn copy_of(meta: &RawMetadata, route: &MatrixRoute) -> Option<CameraCopy> {
    let info = meta.dng.as_deref()?;
    if !uses_matrix_route(info) {
        return None;
    }
    let own = info.kind == DngKind::OwnExport;
    let name = if own {
        "Yellowmoon export".to_owned()
    } else {
        body_name(info)
    };
    let note = matrix_note(
        &name,
        &NoteFacts {
            own,
            demosaiced_sony: info.kind == DngKind::Sony,
            proraw: is_proraw(info),
            planes: route.planes(),
            no_white_balance: !route.has_as_shot_white(),
            unusual_light: route_light_is_unusual(route),
        },
    );
    Some(CameraCopy {
        detected: name.clone(),
        profile: PROFILE_ROW.to_owned(),
        automatic_row: format!("{name} · file matrices"),
        stand_in: false,
        note: Some(note),
    })
}

/// What the card's note depends on, apart from the name.
struct NoteFacts {
    own: bool,
    demosaiced_sony: bool,
    proraw: bool,
    planes: usize,
    no_white_balance: bool,
    unusual_light: bool,
}

/// The note under a matrix-route card: the first line says who the photo is and where its colours
/// come from (a monochrome file has no matrices, so it says that it is black and white); the lines
/// after it are only those that apply, in a fixed order.
fn matrix_note(name: &str, facts: &NoteFacts) -> String {
    let mono = facts.planes == 1;
    let mut note = if mono {
        format!("{name}. {MONOCHROME_NOTE}")
    } else {
        format!("{name}. Colours come from the matrices in the file.")
    };
    let mut line = |text: &str| {
        note.push('\n');
        note.push_str(text);
    };
    if facts.own {
        line(OWN_EXPORT_NOTE);
    }
    if facts.demosaiced_sony {
        line(DEMOSAICED_NOTE);
    }
    if facts.proraw {
        line(PRORAW_NOTE);
    }
    if facts.planes == 4 {
        line(FOUR_COLOUR_NOTE);
    }
    line(BEFORE_NOTE);
    if facts.no_white_balance && !mono {
        line(NO_WHITE_BALANCE_NOTE);
    }
    if facts.unusual_light {
        line(UNUSUAL_LIGHT_NOTE);
    }
    note
}

/// Whether the file is an Apple ProRAW: a demosaiced (LinearRaw) file from an Apple body.
#[must_use]
pub fn is_proraw(info: &DngInfo) -> bool {
    info.kind == DngKind::Other
        && matches!(info.layout, RawLayout::Linear { .. })
        && info
            .make
            .trim_matches(|c: char| c.is_whitespace() || c == '\0')
            .eq_ignore_ascii_case("apple")
}

/// Whether the as-shot white of the file is a light the CCT iteration could not settle on.
#[must_use]
pub fn route_light_is_unusual(route: &MatrixRoute) -> bool {
    match route.as_shot() {
        Ok((n, AsShotSource::Neutral | AsShotSource::WhiteXy)) => {
            route.solve_white(&n).is_ok_and(|s| !s.converged)
        }
        _ => false,
    }
}

/// The route the pipeline runs on: [`route_of`] collapsed to three planes (`MatrixRoute::three_plane`),
/// with the projection that takes the file's planes (four colours, or one for a monochrome file) to the
/// three the chain carries. `None` for a photo that does not take the matrix route.
///
/// # Errors
///
/// [`DngColorError`] for a DNG whose colour description cannot make a matrix.
pub fn pipeline_route_of(meta: &RawMetadata) -> Result<Option<PipelineRoute>, DngColorError> {
    route_of(meta)?.map(|r| r.three_plane()).transpose()
}

/// Says whether `meta`'s file can be developed now: an ARW, a RAF, a DNG on the Sony route, or a DNG on the matrix
/// route whose pixels the pipeline reads: a Bayer, X-Trans, RGBE, CYGM or other mosaic (demosaiced by
/// method G, DN-09), a monochrome file, or a linear file with three or four planes (DN-14: four planes
/// are projected to three, `docs/38` section 35). A file with two colour planes is refused with
/// [`DngRefusal::TwoColourPlanes`].
///
/// # Errors
///
/// [`RawError::Dng`] with [`DngRefusal::TwoColourPlanes`] for a matrix-route file with two colour planes,
/// and [`DngRefusal::NotYet`] for one whose colour tags cannot make a matrix.
pub fn check(meta: &RawMetadata) -> Result<(), RawError> {
    match color_route_of(meta) {
        ColorRoute::Sony | ColorRoute::Fujifilm => Ok(()),
        ColorRoute::Matrix => {
            if meta
                .dng
                .as_deref()
                .is_some_and(|info| info.layout.planes() == 2)
            {
                return Err(RawError::Dng(DngRefusal::TwoColourPlanes));
            }
            match pipeline_route_of(meta) {
                Ok(_) => Ok(()),
                Err(e) => Err(RawError::Dng(DngRefusal::NotYet {
                    what: format!("a DNG whose colour tags make no matrix: {e}"),
                })),
            }
        }
    }
}

/// [`check`], passing `meta` through.
///
/// # Errors
///
/// As [`check`].
pub fn require_built(meta: RawMetadata) -> Result<RawMetadata, RawError> {
    check(&meta)?;
    Ok(meta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_arw_has_no_route_and_passes() {
        let arw =
            ym_raw::testgen::ArwBuilder::new("ILCE-7M3", 64, 48).build(&vec![600u16; 64 * 48]);
        let meta = ym_raw::metadata::probe_bytes(&arw).expect("probe");
        assert_eq!(dng_route_of(&meta), None);
        assert!(require_built(meta).is_ok());
    }

    fn facts() -> NoteFacts {
        NoteFacts {
            own: false,
            demosaiced_sony: false,
            proraw: false,
            planes: 3,
            no_white_balance: false,
            unusual_light: false,
        }
    }

    #[test]
    fn the_note_of_a_plain_matrix_photo_has_two_lines() {
        assert_eq!(
            matrix_note("Google Pixel 4a", &facts()),
            "Google Pixel 4a. Colours come from the matrices in the file.\nBefore shows a generic camera rendering."
        );
    }

    #[test]
    fn a_monochrome_note_does_not_claim_matrices_or_ask_for_a_white_balance() {
        let note = matrix_note(
            "Leica M Monochrom",
            &NoteFacts {
                planes: 1,
                no_white_balance: true,
                ..facts()
            },
        );
        assert_eq!(
            note,
            "Leica M Monochrom. Black and white raw. Colour controls do not apply.\nBefore shows a generic camera rendering."
        );
    }

    #[test]
    fn a_four_colour_note_names_the_channels_and_the_lines_keep_their_order() {
        let note = matrix_note(
            "Acme Four",
            &NoteFacts {
                planes: 4,
                no_white_balance: true,
                unusual_light: true,
                ..facts()
            },
        );
        let lines: Vec<&str> = note.lines().collect();
        assert_eq!(
            lines,
            [
                "Acme Four. Colours come from the matrices in the file.",
                FOUR_COLOUR_NOTE,
                BEFORE_NOTE,
                NO_WHITE_BALANCE_NOTE,
                UNUSUAL_LIGHT_NOTE
            ]
        );
    }
}
