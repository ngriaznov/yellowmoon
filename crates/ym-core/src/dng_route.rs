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
use ym_raw::dng::{DngInfo, DngKind};
use ym_raw::error::{DngRefusal, RafRefusal, RawError};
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

/// The route of a DNG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DngRoute {
    /// The registry's profile of the body: a Sony photo with the camera's mosaic.
    Sony,
    /// The colour tags of the file.
    Matrix,
}

/// How a DNG's colour is made, for `ym info` (`docs/38` section 11): the id for JSON and the words for
/// the text row. `stand_in` says whether the Sony route uses a body's own profile or another's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteName {
    /// `sony_registry`, `sony_stand_in`, `matrix` or `own_export`.
    pub id: &'static str,
    /// `Sony (registry)`, `Sony (stand-in)`, `Matrix` or `Own export`.
    pub text: &'static str,
}

/// The route of a DNG named for `ym info`; `None` for an ARW.
#[must_use]
pub fn route_name(meta: &RawMetadata, stand_in: bool) -> Option<RouteName> {
    let info = meta.dng.as_deref()?;
    Some(match dng_route_of(meta)? {
        DngRoute::Sony if stand_in => RouteName {
            id: "sony_stand_in",
            text: "Sony (stand-in)",
        },
        DngRoute::Sony => RouteName {
            id: "sony_registry",
            text: "Sony (registry)",
        },
        DngRoute::Matrix if info.kind == DngKind::OwnExport => RouteName {
            id: "own_export",
            text: "Own export",
        },
        DngRoute::Matrix => RouteName {
            id: "matrix",
            text: "Matrix",
        },
    })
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
        && matches!(info.layout, ym_raw::dng::RawLayout::Linear { .. })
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

/// Refuses a Fujifilm RAF: the reader reads it, but no colour is wired for it yet, so nothing may
/// show or render it (it would take another maker's profile). RF-05 and RF-08 remove this.
///
/// # Errors
///
/// [`RawError::Raf`] with [`RafRefusal::NotOpenedYet`] for a RAF.
pub fn refuse_raf(meta: &RawMetadata) -> Result<(), RawError> {
    meta.raf
        .as_ref()
        .map_or(Ok(()), |_| Err(RawError::Raf(RafRefusal::NotOpenedYet)))
}

/// Says whether `meta`'s file can be developed now: an ARW, a DNG on the Sony route, or a DNG on the matrix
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
    refuse_raf(meta)?;
    match dng_route_of(meta) {
        None | Some(DngRoute::Sony) => Ok(()),
        Some(DngRoute::Matrix) => {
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

    /// Until a RAF has colour, every way into the core refuses it with one plain sentence.
    #[test]
    fn a_raf_is_refused_before_it_can_take_another_profile() {
        let raf =
            ym_raw::testgen::raf::RafBuilder::bayer(48, 24, 12, &vec![600u16; 48 * 24]).build();
        let meta = ym_raw::metadata::probe_bytes(&raf).expect("probe");
        for result in [check(&meta), require_built(meta.clone()).map(drop)] {
            let error = result.expect_err("refused");
            assert_eq!(
                error.to_string(),
                "Yellowmoon can't open Fujifilm RAF files yet."
            );
        }
    }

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
