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
//! This module is the one switch. [`dng_route_of`] answers from the file's metadata and nothing else, so
//! the estimates, the Before view, the camera card and the gate of [`check`] all agree.

use ym_color::dng_matrix::{
    AsShotSource, DngColorError, DngColorInput, MatrixRoute, PipelineRoute,
};
use ym_profiles::detect::CameraCopy;
use ym_raw::dng::sony::takes_sony_route;
use ym_raw::dng::{DngInfo, DngKind, RawLayout};
use ym_raw::error::{DngRefusal, RawError};
use ym_raw::metadata::RawMetadata;

/// The camera card's second line of a Before view that is not a body's own rendering.
pub const BEFORE_NOTE: &str = "Before shows a generic camera rendering.";
/// The card line of an own export: the look and grade are already in the pixels.
pub const OWN_EXPORT_NOTE: &str =
    "The look and grade are already in this file; the pipeline applies its own on top.";
/// The line for a file with no white balance.
pub const NO_WHITE_BALANCE_NOTE: &str = "No white balance in this file.";
/// The line for a white the iteration of section 5.3 could not settle.
pub const UNUSUAL_LIGHT_NOTE: &str = "The light in this file is unusual. Its colours may be off.";
/// What the Profile row says for a photo on the matrix route.
pub const PROFILE_ROW: &str = "Matrices in the file";

/// The route of a DNG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DngRoute {
    /// The registry's profile of the body: a Sony photo with the camera's mosaic.
    Sony,
    /// The colour tags of the file.
    Matrix,
}

/// The route of `meta`'s file: `None` for an ARW (not a DNG).
#[must_use]
pub fn dng_route_of(meta: &RawMetadata) -> Option<DngRoute> {
    let info = meta.dng.as_deref()?;
    Some(if takes_sony_route(info) {
        DngRoute::Sony
    } else {
        DngRoute::Matrix
    })
}

/// Whether this DNG's colour comes from its own matrices: every DNG the Sony route does not take.
#[must_use]
pub fn uses_matrix_route(info: &DngInfo) -> bool {
    !takes_sony_route(info)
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
    let mut note = format!("{name}. Colours come from the matrices in the file.");
    if own {
        note.push('\n');
        note.push_str(OWN_EXPORT_NOTE);
    }
    note.push('\n');
    note.push_str(BEFORE_NOTE);
    if !route.has_as_shot_white() && !route.is_monochrome() {
        note.push('\n');
        note.push_str(NO_WHITE_BALANCE_NOTE);
    }
    if route_light_is_unusual(route) {
        note.push('\n');
        note.push_str(UNUSUAL_LIGHT_NOTE);
    }
    Some(CameraCopy {
        detected: name.clone(),
        profile: PROFILE_ROW.to_owned(),
        automatic_row: format!("{name} · file matrices"),
        stand_in: false,
        note: Some(note),
    })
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

/// Says whether `meta`'s file can be developed now: an ARW, a DNG on the Sony route, or a DNG on the matrix
/// route whose pixels the pipeline reads: a Bayer, X-Trans, RGBE, CYGM or other mosaic (demosaiced by
/// method G, DN-09), a monochrome file, or a three-plane linear file. A LinearRaw file with four planes
/// has no demosaic to run and no route to the three planes the chain carries yet; it is refused with
/// [`DngRefusal::NotYet`].
///
/// # Errors
///
/// [`RawError::Dng`] with [`DngRefusal::NotYet`] for a four-plane LinearRaw file, or for a matrix-route DNG
/// whose colour tags cannot make a matrix.
pub fn check(meta: &RawMetadata) -> Result<(), RawError> {
    match dng_route_of(meta) {
        None | Some(DngRoute::Sony) => Ok(()),
        Some(DngRoute::Matrix) => {
            if let Some(info) = meta.dng.as_deref()
                && let RawLayout::Linear { planes, .. } = &info.layout
                && usize::from(*planes) > 3
            {
                return Err(RawError::Dng(DngRefusal::NotYet {
                    what: format!("a LinearRaw DNG with {planes} colour planes"),
                }));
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
}
