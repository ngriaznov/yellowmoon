//! The white scale of a stand-in body, taken from the photo itself (`docs/39-fuji-raf.md` section 3,
//! `docs/03-camera-profiles.md` White scale of stand-in bodies).
//!
//! The private tag `0xF00C` of a RAF holds the camera's own white for two lights: green, red, blue and an
//! illuminant code, twice, code 17 (tungsten) and code 21 (daylight). The camera white with green 1 is
//! `[G / R, 1, G / B]`. The white scale is the factor that takes it to the white of the profile's curves,
//! `w_profile = w_body * white_scale`.
//!
//! Code 21 is named D65 in EXIF, but on the three bodies with published curves (X-T3, X-T4, GFX 100) the
//! stored white is the white of a daylight of 5510 to 5640 K, not of 6504 K: against D65 their own scale
//! comes out near `[0.92, 1, 1.09]`, against D55 within 2 % of 1 (`tests/file_white.rs`). So the daylight
//! here is D55.
//!
//! A converter's DNG of a RAF does not keep the tag. For the models of [`EMBEDDED_JSON`] it is read from
//! the cameras' own RAFs instead ([`recorded_whites`]), so that a DNG gets the scale of its RAF
//! (`docs/39-fuji-raf.md` section 3.1).

use std::sync::LazyLock;

use serde::Deserialize;

use crate::named::model_key;
use crate::profile::Profile;

/// The embedded table: `data/cameras/fujifilm-whites.json`, written by
/// `training/white_scale/file_whites.py`.
pub const EMBEDDED_JSON: &str = include_str!("../../../data/cameras/fujifilm-whites.json");

/// The daylight of code 21: CIE D55.
pub const FILE_DAYLIGHT_K: f64 = 5503.0;
/// The light of code 17: CIE standard illuminant A.
pub const FILE_TUNGSTEN_K: f64 = 2856.0;
const CODE_TUNGSTEN: u32 = 17;
const CODE_DAYLIGHT: u32 = 21;

/// The two whites of tag `0xF00C`, each `[r, 1, b]` in raw camera values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FileWhites {
    /// The white under code 17.
    pub tungsten: [f64; 3],
    /// The white under code 21.
    pub daylight: [f64; 3],
}

impl FileWhites {
    /// Reads the eight values of the tag. `None` for another count, other codes or order, or a zero.
    #[must_use]
    pub fn from_tag(values: &[u32]) -> Option<Self> {
        let &[g1, r1, b1, c1, g2, r2, b2, c2] = values else {
            return None;
        };
        if (c1, c2) != (CODE_TUNGSTEN, CODE_DAYLIGHT) || [g1, r1, b1, g2, r2, b2].contains(&0) {
            return None;
        }
        let white = |g: u32, r: u32, b: u32| {
            [
                f64::from(g) / f64::from(r),
                1.0,
                f64::from(g) / f64::from(b),
            ]
        };
        Some(Self {
            tungsten: white(g1, r1, b1),
            daylight: white(g2, r2, b2),
        })
    }
}

/// One row of the table: the whites of a model, from a firmware on.
#[derive(Debug, Deserialize)]
struct Row {
    model: String,
    /// The first firmware that states these values; absent for the model's usual ones.
    #[serde(default)]
    from_firmware: Option<String>,
    tag: Vec<u32>,
}

#[derive(Debug, Deserialize)]
struct Table {
    models: Vec<Row>,
}

/// A usable row, its model as compared.
struct Recorded {
    model: String,
    from_firmware: Option<String>,
    whites: FileWhites,
}

/// The rows that can be used; a table that cannot be read has none (a test reads the shipped one).
static RECORDED: LazyLock<Vec<Recorded>> = LazyLock::new(|| {
    serde_json::from_str::<Table>(EMBEDDED_JSON)
        .map(|table| table.models)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|row| {
            Some(Recorded {
                model: model_key(&row.model),
                from_firmware: row.from_firmware,
                whites: FileWhites::from_tag(&row.tag)?,
            })
        })
        .collect()
});

/// The whites that the RAFs of a Fujifilm model state; `None` for a model that is not in the table. Case
/// and spacing of `model` do not matter. `firmware` is the four digits of the RAF header (`0203` is 2.03);
/// without it the model's usual values are given.
#[must_use]
pub fn recorded_whites(model: &str, firmware: Option<&str>) -> Option<FileWhites> {
    let wanted = model_key(model);
    RECORDED
        .iter()
        .filter(|row| row.model == wanted)
        .filter(|row| {
            row.from_firmware
                .as_deref()
                .is_none_or(|from| firmware.is_some_and(|f| f >= from))
        })
        .max_by_key(|row| row.from_firmware.as_deref())
        .map(|row| row.whites)
}

/// The white scale of a body for a profile, from its file's whites.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FileWhiteScale {
    /// The scale to use, from the daylight white.
    pub scale: [f64; 3],
    /// What the tungsten white gives, to judge the reading; not used for rendering.
    pub tungsten: [f64; 3],
}

impl FileWhiteScale {
    /// The largest ratio between the two scales, red or blue: 0 when both lights agree.
    #[must_use]
    pub fn disagreement(&self) -> f64 {
        [0, 2]
            .map(|k| (self.tungsten[k] / self.scale[k] - 1.0).abs())
            .into_iter()
            .fold(0.0, f64::max)
    }
}

/// The white scale of the body that wrote `whites` for `profile`. `None` when a factor is outside the
/// registry's usable range; the caller then uses `[1, 1, 1]`, as for a file without the tag.
#[must_use]
pub fn white_scale(whites: &FileWhites, profile: &Profile) -> Option<FileWhiteScale> {
    let against = |cct_k: f64, body: [f64; 3]| {
        let curves = profile.locus.rgb_at(cct_k);
        let scale = [curves[0] / body[0], 1.0, curves[2] / body[2]];
        scale
            .iter()
            .all(|v| crate::registry::WHITE_SCALE_RANGE.contains(v))
            .then_some(scale)
    };
    Some(FileWhiteScale {
        scale: against(FILE_DAYLIGHT_K, whites.daylight)?,
        tungsten: against(FILE_TUNGSTEN_K, whites.tungsten)?,
    })
}
