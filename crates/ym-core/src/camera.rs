//! Camera match for one photo: `ym-profiles` detection composed with `ym-raw`'s decode kind, the
//! REDUCED flag of Lossless M and S, the STAND-IN flag and the copy of the camera card
//! (`docs/03-camera-profiles.md` section Detection, `docs/04-raw-decoding.md` section Lossless M
//! and S, `docs/11-ui.md` Camera card and Automatic card).
//!
//! `ym-profiles` does not know about the decoder and `ym-raw` does not know about profiles; this is
//! where the two meet, so the app and `ym info` say the same thing.

use serde::{Deserialize, Serialize};
use ym_profiles::detect::{CameraCopy, CameraMatch, MatchKind};
use ym_profiles::registry::ProfileStore;
use ym_raw::error::RawError;
use ym_raw::layout::DecodeKind;
use ym_raw::metadata::RawMetadata;

/// The note under the REDUCED tag of a Lossless M or S file (`docs/04`).
pub const REDUCED_NOTE: &str = "This file was saved in the camera as Lossless M or S. The camera has already processed it, so colour emulation is approximate. Use Lossless L or uncompressed for best results.";

/// The sentence the lens line adds when a mandatory opcode of the file is not applied.
pub const OPCODE_NOT_APPLIED_NOTE: &str = "A correction in this file is not applied.";

/// Where a DNG's lens corrections come from (`docs/38-dng-input.md` section 8.3), for the camera card
/// and `ym info`. An ARW has no such line: its corrections are always Sony's tables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LensLine {
    /// `Lens corrections` or `Lens data`.
    pub label: &'static str,
    /// `from the file (vignetting, distortion)`, `from the file (vignetting) and Sony's tables
    /// (distortion)`, `Sony's tables`, or `none`.
    pub value: String,
    /// [`OPCODE_NOT_APPLIED_NOTE`] when a mandatory opcode is not applied.
    pub note: Option<&'static str>,
}

impl LensLine {
    /// The line as one string: `Lens corrections: from the file (vignetting)`.
    #[must_use]
    pub fn text(&self) -> String {
        format!("{}: {}", self.label, self.value)
    }

    /// The line of a DNG: per kind of correction, the file's opcodes when they carry it (the
    /// one-source rule), else Sony's table when the file has one. `None` for a file that is not a
    /// DNG. A RAF names what its own tables correct.
    #[must_use]
    pub fn of(meta: &RawMetadata) -> Option<LensLine> {
        if meta.raf.is_some() {
            return Some(Self::of_raf(meta));
        }
        let dng = meta.dng.as_ref()?;
        // A Fujifilm DNG with the camera's tables is corrected as its RAF is.
        if dng.raf_lens.is_some() {
            let note = dng
                .opcodes
                .has_not_applied()
                .then_some(OPCODE_NOT_APPLIED_NOTE);
            // Where the block states no tables, the vignetting stays the file's opcode.
            let opcode = ym_raw::dng::lens::LensPlan::of(dng, None).vignetting
                == ym_raw::dng::lens::LensSource::Opcode;
            return Some(LensLine {
                note,
                ..Self::of_tables(meta, opcode)
            });
        }
        // One rule, `ym_raw::dng::lens` (section 8.3): the source of each kind.
        let plan = ym_raw::dng::lens::LensPlan::of(dng, meta.lens_corrections.as_ref());
        use ym_raw::dng::lens::LensSource;
        let all = [
            ("vignetting", plan.vignetting),
            ("distortion", plan.distortion),
            ("chromatic aberration", plan.chromatic_aberration),
        ];
        let from_file: Vec<&str> = all
            .iter()
            .filter(|k| k.1 == LensSource::Opcode)
            .map(|k| k.0)
            .collect();
        let from_sony: Vec<&str> = all
            .iter()
            .filter(|k| k.1 == LensSource::SonyTables)
            .map(|k| k.0)
            .collect();
        let note = dng
            .opcodes
            .has_not_applied()
            .then_some(OPCODE_NOT_APPLIED_NOTE);
        let (label, value) = match (from_file.is_empty(), from_sony.is_empty()) {
            (true, true) => ("Lens data", "none".to_owned()),
            (true, false) => ("Lens corrections", "Sony's tables".to_owned()),
            (false, true) => (
                "Lens corrections",
                format!("from the file ({})", from_file.join(", ")),
            ),
            (false, false) => (
                "Lens corrections",
                format!(
                    "from the file ({}) and Sony's tables ({})",
                    from_file.join(", "),
                    from_sony.join(", ")
                ),
            ),
        };
        Some(LensLine { label, value, note })
    }

    /// The line of a RAF: the corrections its tables carry ([`crate::dng_route::file_lens_tables`]),
    /// or "none" for a file that has no table or whose tables were dropped.
    fn of_raf(meta: &RawMetadata) -> LensLine {
        Self::of_tables(meta, false)
    }

    fn of_tables(meta: &RawMetadata, opcode_vignetting: bool) -> LensLine {
        let mut carried: Vec<&str> = crate::dng_route::file_lens_tables(meta)
            .map(|t| {
                [
                    ("vignetting", t.vignetting.is_some()),
                    ("distortion", t.distortion.is_some()),
                    ("chromatic aberration", t.chromatic_aberration.is_some()),
                ]
                .into_iter()
                .filter_map(|(name, has)| has.then_some(name))
                .collect()
            })
            .unwrap_or_default();
        if opcode_vignetting && !carried.contains(&"vignetting") {
            carried.insert(0, "vignetting");
        }
        let (label, value) = if carried.is_empty() {
            ("Lens data", "none".to_owned())
        } else {
            (
                "Lens corrections",
                format!("from the file ({})", carried.join(", ")),
            )
        };
        LensLine {
            label,
            value,
            note: None,
        }
    }
}

/// The camera of one photo: who the body is, which profile it gets and why, and how its raw data
/// is stored.
#[derive(Debug, Clone, PartialEq)]
pub struct PhotoCamera {
    /// The detection result (`ym_profiles::detect`).
    pub matched: CameraMatch,
    /// Which decoder reads the file (`ym_raw`).
    pub decode: DecodeKind,
    /// Lossless M or S: camera-processed RGB, no demosaic, colour emulation approximate.
    pub reduced: bool,
    /// The profile is a stand-in (not measured on this body): the STAND-IN tag.
    pub stand_in: bool,
    /// The display copy of the Camera and Automatic cards.
    pub copy: CameraCopy,
    /// The maker has sentences of its own (Fujifilm): [`CameraInfo`] carries them to the app.
    pub named_maker: bool,
    /// A DNG on the matrix route: [`CameraInfo`] carries its sentence too.
    pub matrix_route: bool,
    /// Where a DNG's or a RAF's lens corrections come from (`None` for an ARW).
    pub lens: Option<LensLine>,
    /// What the card says about the file's layout when it needs a word: "Quad Bayer: binned to 12 MP",
    /// "Black and white raw. Colour controls do not apply." (`docs/38` sections 6.4 and 6.5). Only
    /// a DNG has one.
    pub layout_note: Option<String>,
}

/// The `camera` object of `PhotoSummary` in `src/api/types.ts`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraInfo {
    /// Body as shown in the UI: `Sony A1`.
    pub body: String,
    /// The camera's own model string: `ILCE-1`.
    pub model: String,
    /// Sony's model ID, when the file has one.
    pub model_id: Option<u16>,
    /// Display name of the profile used: `A7R IV`.
    pub profile: String,
    /// Profile id: `sony-ilce-7rm4`.
    pub profile_id: String,
    /// Profile version (semver).
    pub profile_version: String,
    /// How the profile was chosen.
    pub match_kind: MatchKind,
    /// Show the STAND-IN tag: [`PhotoCamera::stand_in`]. A DNG on the matrix route has none,
    /// whatever its match, because no profile stands in for its body.
    pub stand_in: bool,
    /// A DNG on the matrix route ([`PhotoCamera::matrix_route`]): the Look tab's camera line
    /// names no profile, whatever the match.
    pub matrix_route: bool,
    /// The sentence under the card, where the app's own sentences (which speak of Sony's profiles)
    /// would not be true: a Fujifilm camera (`docs/39` section 3) and a DNG on the matrix route
    /// (`docs/38` section 5.8). `None` leaves the app's own sentence for the match.
    #[serde(default)]
    pub note: Option<String>,
    /// The lens corrections line of such a camera (`docs/39` section 4.3): "Lens data: none".
    #[serde(default)]
    pub lens_line: Option<String>,
}

impl CameraInfo {
    /// The camera of a file that could not be opened: nothing is known.
    #[must_use]
    pub fn unknown() -> Self {
        Self {
            body: String::new(),
            model: String::new(),
            model_id: None,
            profile: String::new(),
            profile_id: String::new(),
            profile_version: String::new(),
            match_kind: MatchKind::Default,
            stand_in: false,
            matrix_route: false,
            note: None,
            lens_line: None,
        }
    }
}

/// The RAW tab's Camera card: Detected, Profile with the STAND-IN tag, the explanation, and the
/// REDUCED tag with its note for Lossless M and S.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraCard {
    /// `Detected` row: `Sony A1 (ILCE-1)`.
    pub detected: String,
    /// `Profile` row: `A7R IV`.
    pub profile: String,
    /// Show the STAND-IN tag next to the profile.
    pub stand_in: bool,
    /// The explanation under the card; absent for a measured body.
    pub note: Option<String>,
    /// Show the REDUCED tag.
    pub reduced: bool,
    /// The note under the REDUCED tag.
    pub reduced_note: Option<String>,
    /// The line about the file's layout, when it needs one (a DNG block mosaic that was binned,
    /// a monochrome file).
    pub layout_note: Option<String>,
    /// How the raw data is stored: `Lossless L`, `compressed (lossy cRAW)`, ...
    pub raw_mode: String,
    /// When no decoder reads this kind of file yet, the plain-words message (ARW 6.0).
    pub unsupported: Option<String>,
    /// For a DNG, where the lens corrections come from: `Lens corrections: from the file
    /// (vignetting, distortion)`; absent for an ARW.
    #[serde(default)]
    pub lens_corrections: Option<String>,
    /// `A correction in this file is not applied.` when a mandatory opcode of the file is not
    /// applied.
    #[serde(default)]
    pub lens_note: Option<String>,
}

impl PhotoCamera {
    /// Matches a probed file against the registry. With `forced_profile` (the CLI's `--profile`)
    /// that profile replaces the detected one and the match is [`MatchKind::Forced`].
    ///
    /// Never fails: an unknown id for `forced_profile` is ignored here (the caller checks the id
    /// when it builds its environment) and the detected profile is used.
    #[must_use]
    pub fn new(store: &ProfileStore, meta: &RawMetadata, forced_profile: Option<&str>) -> Self {
        let detected = store.detect(&meta.make, &meta.model, meta.model_id);
        let mut matched = match forced_profile {
            Some(id) => store
                .detect_forced(&meta.make, &meta.model, meta.model_id, id)
                .unwrap_or(detected),
            None => detected,
        };
        // The white scale of a borrowed Fujifilm profile is in the photo's own file, not the registry.
        if let Some(scale) =
            crate::dng_route::file_white_scale(meta, &matched, store.resolve(&matched))
        {
            matched.white_scale = scale;
        }
        let mut copy = store.camera_copy(&matched);
        let mut stand_in = matched.is_stand_in();
        let mut matrix_route = false;
        // A DNG on the matrix route is labelled as such, and no profile stands in for its body.
        if let Ok(Some(route)) = crate::dng_route::route_of(meta)
            && let Some(own) = crate::dng_route::copy_of(meta, &route)
        {
            copy = own;
            stand_in = false;
            matrix_route = true;
        }
        Self {
            decode: meta.decode,
            reduced: matches!(meta.decode, DecodeKind::LosslessMS { .. }),
            stand_in,
            named_maker: store.registry().named_maker(&matched.make).is_some(),
            matrix_route,
            matched,
            copy,
            lens: LensLine::of(meta),
            layout_note: meta.dng.as_deref().and_then(|info| {
                ym_raw::dng::layout_line(info, ym_raw::layout::BlockCfa::default())
            }),
        }
    }

    /// The `camera` object of the photo summary.
    #[must_use]
    pub fn info(&self) -> CameraInfo {
        CameraInfo {
            body: self.matched.body.clone(),
            model: self.matched.model.clone(),
            model_id: self.matched.model_id,
            profile: self.copy.profile.clone(),
            profile_id: self.matched.profile.to_string(),
            profile_version: self.matched.profile_version.to_string(),
            match_kind: self.matched.how.clone(),
            stand_in: self.stand_in,
            matrix_route: self.matrix_route,
            note: self
                .copy
                .note
                .clone()
                .filter(|_| self.named_maker || self.matrix_route),
            lens_line: self
                .lens
                .as_ref()
                .filter(|_| self.named_maker)
                .map(LensLine::text),
        }
    }

    /// The Camera card of the RAW tab.
    #[must_use]
    pub fn card(&self) -> CameraCard {
        CameraCard {
            detected: self.copy.detected.clone(),
            profile: self.copy.profile.clone(),
            stand_in: self.stand_in,
            note: self.copy.note.clone(),
            reduced: self.reduced,
            reduced_note: self.reduced.then(|| REDUCED_NOTE.to_owned()),
            layout_note: self.layout_note.clone(),
            raw_mode: self.decode.describe(),
            unsupported: self.unsupported_message(),
            lens_corrections: self.lens.as_ref().map(LensLine::text),
            lens_note: self.lens.as_ref().and_then(|l| l.note).map(str::to_owned),
        }
    }

    /// Whether a decoder exists for this kind of file (ARW 6.0 and unrecognised layouts: none).
    #[must_use]
    pub fn is_supported(&self) -> bool {
        !matches!(self.decode, DecodeKind::Arw6 | DecodeKind::Unknown { .. })
    }

    /// The message shown for a file that cannot be decoded yet, the same text `ym-raw` returns
    /// when asked to decode it (`docs/04` section Errors).
    #[must_use]
    pub fn unsupported_message(&self) -> Option<String> {
        (!self.is_supported()).then(|| {
            RawError::Unsupported {
                camera: if self.matched.model.is_empty() {
                    self.matched.make.clone()
                } else {
                    self.matched.model.clone()
                },
                variant: self.decode,
            }
            .to_string()
        })
    }
}
