//! The DNG probe: what a DNG says about itself, without decoding pixels (`docs/38-dng-input.md`
//! sections 3, 6, 7 and 15).
//!
//! [`probe_source`] walks the container ([`super::container`]), decides the **kind** of the file
//! (our own export first, then a Sony body, then other: section 3), chooses the raw image among the
//! file's directories (the one with `NewSubFileType` 0 and the largest area whose photometric
//! interpretation is CFA, LinearRaw or, for a monochrome file, BlackIsZero), and reads, strictly:
//!
//! - the layout ([`RawLayout`]): the mosaic as a [`CfaLayout`], or the planes of a LinearRaw file;
//! - how the samples are stored (strips or tiles, planar or chunky, compression);
//! - the levels per phase ([`Levels`]), `LinearizationTable`, `ActiveArea` and `DefaultCrop`;
//! - the orientation;
//! - the colour tags, **read and kept but not used here** (`DN-07` uses them): `ColorMatrix`,
//!   `ForwardMatrix`, `CameraCalibration`, `AnalogBalance`, `AsShotNeutral`, `CalibrationIlluminant`;
//! - `DNGPrivateData` and the three opcode lists, kept as the raw bytes they are (`DN-06` and
//!   `DN-10` read them).
//!
//! Every refusal of section 6.6 is raised here when the tags show it, with its sentence
//! ([`DngRefusal`]). Nothing here panics on any input.

use serde::{Deserialize, Serialize};

use super::cfa::{CfaLayout, MAX_PLANES, PlaneColor};
use super::container::{Container, DirKind, DirView, tags};
use super::lens::LensPlan;
use super::levels::Levels;
use super::opcodes;
use super::refusal::{damaged, not_yet, refuse};
use super::samples::{SampleFormat, predictor};
use super::sony::{self, SonyPrivate};
use crate::error::{DngRefusal, RawError};
use crate::exif::sensor_diagonal_mm;
use crate::exif::{CaptureTime, IsoTags};
use crate::layout::Rect;
use crate::metadata::{JpegRef, RawStorage};
use crate::tiff::ByteSource;

/// TIFF photometric interpretation of a colour filter array.
pub const PHOTOMETRIC_CFA: u16 = 32803;
/// TIFF photometric interpretation of LinearRaw (demosaiced, in camera colours).
pub const PHOTOMETRIC_LINEAR_RAW: u16 = 34892;
/// TIFF photometric interpretation BlackIsZero (a monochrome raw).
pub const PHOTOMETRIC_BLACK_IS_ZERO: u16 = 1;

/// Compression 1: uncompressed.
pub const COMPRESSION_NONE: u16 = 1;
/// Compression 7: lossless JPEG.
pub const COMPRESSION_LJPEG: u16 = 7;
/// Compression 8: Deflate (zlib).
pub const COMPRESSION_DEFLATE: u16 = 8;
/// Compression 34892: lossy JPEG (DNG 1.4, 8-bit LinearRaw).
pub const COMPRESSION_LOSSY_JPEG: u16 = 34892;
/// Compression 52546: JPEG XL (DNG 1.7).
pub const COMPRESSION_JPEG_XL: u16 = 52546;

/// The largest image the DNG reader accepts, in samples over all planes (1 Gi, `docs/38` 7.4).
pub const SAMPLE_CEILING: u64 = 1 << 30;

/// `UniqueCameraModel` of our own DNG export.
pub const OWN_UNIQUE_CAMERA_MODEL: &str = "Yellowmoon AWG4";
/// `ProfileName` of our own DNG export.
pub const OWN_PROFILE_NAME: &str = "Yellowmoon";
/// The XMP key of our own export.
pub const OWN_XMP_KEY: &[u8] = b"ym:PipelineVersion";

/// How far into the XMP packet the probe looks for [`OWN_XMP_KEY`].
const XMP_PROBE_BYTES: u64 = 1 << 20;

/// What a DNG is, for routing (`docs/38` section 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DngKind {
    /// From a Sony body (not our own export): it goes through the Sony route.
    Sony,
    /// Our own DNG export. `Make` and `Model` are ignored: our export copies `Make` "SONY".
    OwnExport,
    /// Any other DNG: the matrix route.
    Other,
}

impl DngKind {
    /// `"sony"`, `"own_export"` or `"other"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Sony => "sony",
            Self::OwnExport => "own_export",
            Self::Other => "other",
        }
    }
}

/// What the probe knows about a file before it decodes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileKind {
    /// A Sony ARW (or anything the ARW reader takes).
    Arw,
    /// A DNG.
    Dng,
    /// Neither.
    Other,
}

/// The layout of the raw samples: a mosaic or planes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RawLayout {
    /// `PhotometricInterpretation` 32803: one sample per pixel under a repeating filter pattern.
    Cfa(CfaLayout),
    /// `PhotometricInterpretation` 34892 (or 1 for a monochrome file): `planes` colour samples per
    /// pixel, already full resolution.
    Linear {
        /// `SamplesPerPixel`, 1 to 4.
        planes: u8,
        /// The colour of each plane (`planes` entries).
        plane_colors: Vec<PlaneColor>,
    },
}

impl RawLayout {
    /// The number of colour planes `N` of the file (1 for monochrome).
    pub fn planes(&self) -> u8 {
        match self {
            Self::Cfa(cfa) => cfa.planes,
            Self::Linear { planes, .. } => *planes,
        }
    }

    /// The colour of each plane.
    pub fn plane_colors(&self) -> &[PlaneColor] {
        match self {
            Self::Cfa(cfa) => &cfa.plane_colors,
            Self::Linear { plane_colors, .. } => plane_colors,
        }
    }

    /// The mosaic, for a CFA file.
    pub fn cfa(&self) -> Option<&CfaLayout> {
        match self {
            Self::Cfa(cfa) => Some(cfa),
            Self::Linear { .. } => None,
        }
    }

    /// True for a file with one colour plane.
    pub fn is_monochrome(&self) -> bool {
        self.planes() == 1
    }
}

/// The colour tags of the file, read and kept as the file states them (`docs/38` section 5.1).
/// `DN-07` turns them into the matrix route; nothing here is used to render.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ColourTags {
    /// `ColorMatrix1` and `ColorMatrix2`: XYZ to camera, `3 * N` values each.
    pub color_matrix: [Option<Vec<f64>>; 2],
    /// `CalibrationIlluminant1` and `2`: EXIF light-source codes.
    pub calibration_illuminant: [Option<u16>; 2],
    /// `CameraCalibration1` and `2`: `N * N` values each.
    pub camera_calibration: [Option<Vec<f64>>; 2],
    /// `ForwardMatrix1` and `2`: `3 * N` values each.
    pub forward_matrix: [Option<Vec<f64>>; 2],
    /// `ReductionMatrix1` and `2`: `3 * N` values each.
    pub reduction_matrix: [Option<Vec<f64>>; 2],
    /// `AnalogBalance`: `N` values.
    pub analog_balance: Option<Vec<f64>>,
    /// `AsShotNeutral`: `N` values.
    pub as_shot_neutral: Option<Vec<f64>>,
    /// `AsShotWhiteXY`: two values.
    pub as_shot_white_xy: Option<[f64; 2]>,
}

/// The EXIF fields the camera card shows.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DngExif {
    /// `Software`.
    pub software: Option<String>,
    /// `ExposureTime` in seconds (positive).
    pub exposure_time_s: Option<f64>,
    /// `FNumber` (positive).
    pub f_number: Option<f64>,
    /// `ExposureBiasValue` in EV.
    pub exposure_comp_ev: Option<f64>,
    /// `FocalLength` in millimetres (positive).
    pub focal_length_mm: Option<f64>,
    /// `FocalLengthIn35mmFilm`.
    pub focal_length_35mm: Option<u16>,
    /// The sensor's diagonal from the `FocalPlane` tags ([`sensor_diagonal_mm`]), millimetres.
    pub sensor_diagonal_mm: Option<f64>,
    /// `LensModel`.
    pub lens_model: Option<String>,
    /// `DateTimeOriginal` with sub-second and offset when the file has them.
    pub capture_time: Option<CaptureTime>,
    /// The ISO value and the tag it came from.
    pub iso: Option<(u32, crate::exif::IsoSource)>,
    /// The EXIF sensitivity tags as the file states them. A Sony photo takes its ISO from the
    /// maker note first and from these second, as the ARW path does.
    #[serde(skip)]
    pub iso_tags: IsoTags,
}

/// Everything the probe learns about a DNG (`docs/38-dng-input.md` section 3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DngInfo {
    /// Which route the file takes: our own export, a Sony body, or other.
    pub kind: DngKind,
    /// `Make` of IFD0 (empty when absent). For our own export this is the make of the photo that
    /// was exported, and is **not** used for routing.
    pub make: String,
    /// `Model` of IFD0 (empty when absent). Not used for routing for our own export.
    pub model: String,
    /// `UniqueCameraModel`.
    pub unique_camera_model: Option<String>,
    /// `ProfileName`.
    pub profile_name: Option<String>,
    /// `DNGVersion`.
    pub dng_version: [u8; 4],
    /// `DNGBackwardVersion`.
    pub dng_backward_version: Option<[u8; 4]>,
    /// True for BigTIFF.
    pub big_tiff: bool,
    /// True when the file is little endian (`II`).
    pub little_endian: bool,
    /// Width of the raw image in samples (the whole stored image, margins included).
    pub width: u32,
    /// Height of the raw image in rows.
    pub height: u32,
    /// `SamplesPerPixel` as the file states it. A mosaic with more than one is read from one sample
    /// only ([`DngInfo::mosaic_sample`], `docs/38` section 36.1).
    pub samples_per_pixel: u16,
    /// `BitsPerSample` (the same for every sample).
    pub bits_per_sample: u16,
    /// `SampleFormat`: unsigned integers or floating-point numbers.
    pub sample_format: SampleFormat,
    /// `Predictor` of a Deflate image ([`predictor::NONE`] for every other compression).
    pub predictor: u16,
    /// True for `FillOrder` 2 (uncompressed samples with the bits of each byte reversed).
    pub fill_order_reversed: bool,
    /// True for `PlanarConfiguration` 2 (one plane per strip or tile): LinearRaw only.
    pub planar: bool,
    /// `Compression`: 1, 7, 8, 34892 or 52546.
    pub compression: u16,
    /// `PhotometricInterpretation`: 32803, 34892 or 1.
    pub photometric: u16,
    /// `NewSubFileType` of the raw IFD.
    pub new_sub_file_type: u32,
    /// The mosaic or the planes.
    pub layout: RawLayout,
    /// Where the raw samples are stored (for a planar file the chunks of plane 0, then 1, ...).
    pub storage: RawStorage,
    /// `RowInterleaveFactor` (1 when the rows are stored in order).
    pub row_interleave: u32,
    /// Black and white levels, `LinearizationTable`.
    pub levels: Levels,
    /// [`DngInfo::levels`] as read from the file, when the Fujifilm rules replaced the black or the white
    /// level (`docs/39` section 3.2); `None` when the levels in use are the file's. For the G1 check.
    #[serde(skip)]
    pub levels_replaced: Option<Box<Levels>>,
    /// `ActiveArea` in the coordinates of the stored image (the whole image when absent).
    pub active_area: Rect,
    /// The default crop in the coordinates of the stored image: `DefaultCropOrigin` and
    /// `DefaultCropSize` are relative to the corner of the active area, so this already includes
    /// it. Equal to [`DngInfo::active_area`] when the file has no crop, or one that does not fit.
    pub default_crop: Rect,
    /// `DefaultScale` (horizontal, vertical), when the file has one.
    pub default_scale: Option<[f64; 2]>,
    /// EXIF orientation, 1 to 8.
    pub orientation: u16,
    /// The colour tags, read and kept.
    pub colour: ColourTags,
    /// `BaselineExposure` in stops.
    pub baseline_exposure: Option<f64>,
    /// `BaselineExposureOffset` in stops.
    pub baseline_exposure_offset: Option<f64>,
    /// `NoiseProfile`: pairs `(S, O)` per plane.
    pub noise_profile: Option<Vec<f64>>,
    /// EXIF fields for the camera card.
    pub exif: DngExif,
    /// The embedded JPEG preview, when the file has one.
    pub preview: Option<JpegRef>,
    /// `OpcodeList1`, `OpcodeList2` and `OpcodeList3` as stored (empty when absent). `DN-10` reads
    /// them.
    #[serde(skip)]
    pub opcode_lists: [Vec<u8>; 3],
    /// The three opcode lists read and checked (`docs/38` section 8, [`opcodes`]). `default_crop`
    /// already includes the `TrimBounds` opcodes.
    #[serde(skip)]
    pub opcodes: opcodes::OpcodeLists,
    /// `DNGPrivateData` as stored (empty when absent).
    #[serde(skip)]
    pub private_data: Vec<u8>,
    /// The exposure offset of the RAF record in a Fujifilm file's private data, in EV
    /// ([`fuji`](super::fuji)); `None` for every other file.
    #[serde(default)]
    pub raf_exposure_offset_ev: Option<f64>,
    /// The camera's firmware in the same record, four digits (`0203` is 2.03); `None` for every other
    /// file.
    #[serde(default)]
    pub raf_firmware: Option<String>,
    /// The lens correction of the camera's block in the same record ([`fuji`](super::fuji)), which takes
    /// the place of the file's lens opcodes; `None` for a file without one.
    #[serde(default)]
    pub raf_lens: Option<crate::raf::FujiLensCorrection>,
    /// The Sony blocks of the private data (`Adobe\0MakN` and `SR2 `): empty for a file that is
    /// not a Sony photo, and for our own export.
    #[serde(skip)]
    pub sony: SonyPrivate,
    /// Which source corrects each kind of lens error (`docs/38` section 8.3).
    pub lens: LensPlan,
    /// True when the floating-point samples are stored in the byte order opposite to the header's
    /// (`docs/38` section 36.2).
    #[serde(default)]
    pub float_order_swapped: bool,
    /// True when the integer `WhiteLevel` was the bit pattern of a float and is read as that float
    /// (`docs/38` section 36.3).
    #[serde(default)]
    pub white_from_float_bits: bool,
}

impl DngInfo {
    /// True when the samples are kept as `f32` in file units: floating point of any width, or
    /// integers of more than 16 bits (`docs/38` section 32).
    pub fn is_wide(&self) -> bool {
        self.sample_format == SampleFormat::Float || self.bits_per_sample > 16
    }

    /// The number of colour planes `N`.
    pub fn planes(&self) -> u8 {
        self.layout.planes()
    }

    /// Samples per pixel of the pixels the reader returns: the file's `SamplesPerPixel`, except for a
    /// mosaic with several, of which one is read ([`DngInfo::mosaic_sample`]).
    pub fn used_samples(&self) -> u16 {
        if matches!(self.layout, RawLayout::Cfa(_)) {
            1
        } else {
            self.samples_per_pixel
        }
    }

    /// The sample of each pixel that a mosaic is read from: the first, except in a Fujifilm X or GFX file
    /// with two, where the second is the frame the camera's RAF starts with (`docs/38` section 36.1).
    #[must_use]
    pub fn mosaic_sample(&self) -> usize {
        usize::from(
            self.samples_per_pixel == 2 && !self.planar && super::fuji::takes_fuji_route(self),
        )
    }

    /// True when the file has several samples per pixel and the reader keeps one only.
    pub fn drops_samples(&self) -> bool {
        self.used_samples() < self.samples_per_pixel
    }

    /// The byte order of multi-byte samples whose order comes from the header: the header's, except for
    /// floating-point samples found to be in the other order ([`DngInfo::float_order_swapped`]).
    pub fn sample_little_endian(&self) -> bool {
        self.little_endian
            != (self.float_order_swapped && self.sample_format == SampleFormat::Float)
    }

    /// The default crop relative to the corner of the stored image, as a rectangle: the area the
    /// camera asks to show.
    pub fn crop_area(&self) -> Rect {
        self.default_crop
    }

    /// The mosaic as it looks from the corner of the active area: the pattern with the phase of
    /// that corner, which is the pattern as the file states it (`docs/38` section 7.5).
    pub fn active_layout(&self) -> Option<CfaLayout> {
        self.layout
            .cfa()
            .map(|cfa| cfa.shifted(self.active_area.x, self.active_area.y))
    }

    /// The mosaic as it looks from the corner of the default crop.
    pub fn crop_layout(&self) -> Option<CfaLayout> {
        self.layout
            .cfa()
            .map(|cfa| cfa.shifted(self.default_crop.x, self.default_crop.y))
    }
}

/// Reads the first IFD of `src` and says what kind of file it is, without reading more than the
/// directories: a DNG (any directory has `DNGVersion`), or not.
///
/// [`FileKind::Arw`] is returned for a classic TIFF without `DNGVersion` and [`FileKind::Other`]
/// for everything that is not a TIFF at all. (Whether the TIFF is a Sony ARW is the ARW probe's
/// decision.)
pub fn sniff(src: &dyn ByteSource) -> FileKind {
    match Container::open(src) {
        Ok(container) => {
            if container
                .dirs
                .iter()
                .any(|d| d.get(tags::DNG_VERSION).is_some())
            {
                FileKind::Dng
            } else if container.is_bigtiff() {
                FileKind::Other
            } else {
                FileKind::Arw
            }
        }
        Err(_) => FileKind::Other,
    }
}

/// True when `make` and `model` are a Sony body for the DNG rule: `Make` starts with "SONY"
/// (case-insensitive, trimmed) and the model is a Sony model string, or the pair is one of the
/// Hasselblad rebadges of Sony bodies (Lunar, Lusso, Stellar, HV) that the ARW path knows.
///
/// The other half of the rule of `docs/38` section 3 (the maker note recovered from
/// `Adobe\0MakN`) is [`classify_kind_with_maker_note`].
pub fn is_sony_body(make: &str, model: &str) -> bool {
    let make_upper = make.trim().to_ascii_uppercase();
    let model_upper = model.trim().to_ascii_uppercase();
    if make_upper.starts_with("SONY") {
        const PREFIXES: [&str; 10] = [
            "ILCE-", "ILCA-", "ILME-", "ILX-", "NEX-", "DSC-", "DSLR-", "SLT-", "ZV-", "UMC-",
        ];
        return PREFIXES.iter().any(|p| model_upper.starts_with(p));
    }
    crate::metadata::is_sony_family(make, model)
}

fn is_own_export(
    unique_camera_model: Option<&str>,
    profile_name: Option<&str>,
    xmp: Option<&[u8]>,
) -> bool {
    unique_camera_model.is_some_and(|m| m.trim() == OWN_UNIQUE_CAMERA_MODEL)
        || profile_name.is_some_and(|p| p.trim() == OWN_PROFILE_NAME)
        || xmp.is_some_and(|x| x.windows(OWN_XMP_KEY.len()).any(|w| w == OWN_XMP_KEY))
}

/// The kind of a DNG from its identity tags: our own export first (it copies `Make` "SONY"), then
/// a Sony body, then other (`docs/38` section 3). This form knows only `Make` and `Model`; the
/// probe uses [`classify_kind_with_maker_note`], which also takes what the private data says.
pub fn classify_kind(
    make: &str,
    model: &str,
    unique_camera_model: Option<&str>,
    profile_name: Option<&str>,
    xmp: Option<&[u8]>,
) -> DngKind {
    classify_kind_with_maker_note(make, model, unique_camera_model, profile_name, xmp, false)
}

/// [`classify_kind`] with the second half of the Sony test of `docs/38` section 3: the maker note
/// recovered from `Adobe\0MakN` is a Sony maker note (`sony_maker_note`).
pub fn classify_kind_with_maker_note(
    make: &str,
    model: &str,
    unique_camera_model: Option<&str>,
    profile_name: Option<&str>,
    xmp: Option<&[u8]>,
    sony_maker_note: bool,
) -> DngKind {
    if is_own_export(unique_camera_model, profile_name, xmp) {
        DngKind::OwnExport
    } else if sony_maker_note || is_sony_body(make, model) {
        DngKind::Sony
    } else {
        DngKind::Other
    }
}

/// One directory that may be the raw image.
struct Candidate {
    dir: usize,
    photometric: u16,
    area: u64,
}

fn candidate(view: &DirView, dir: usize) -> Option<Candidate> {
    let photometric = u16::try_from(view.uint(tags::PHOTOMETRIC)?).ok()?;
    if !matches!(
        photometric,
        PHOTOMETRIC_CFA | PHOTOMETRIC_LINEAR_RAW | PHOTOMETRIC_BLACK_IS_ZERO
    ) {
        return None;
    }
    // Full resolution only: not a reduced picture (bit 0), a mask (bit 2) or a depth map.
    if view.uint(tags::NEW_SUBFILE_TYPE).unwrap_or(0) != 0 {
        return None;
    }
    let width = view.uint(tags::IMAGE_WIDTH)?;
    let height = view.uint(tags::IMAGE_LENGTH)?;
    if width == 0 || height == 0 {
        return None;
    }
    if photometric == PHOTOMETRIC_BLACK_IS_ZERO {
        // A grey full-size directory is a monochrome raw only when it carries raw-only tags or
        // more than 8 bits; an 8-bit grey picture without them is a preview.
        let bits = view
            .uints(tags::BITS_PER_SAMPLE, 1)
            .and_then(|v| v.first().copied());
        let raw_only = [
            tags::WHITE_LEVEL,
            tags::BLACK_LEVEL,
            tags::ACTIVE_AREA,
            tags::LINEARIZATION_TABLE,
            tags::DEFAULT_CROP_SIZE,
        ]
        .iter()
        .any(|t| view.dir.get(*t).is_some());
        if !(raw_only || bits.is_some_and(|b| b > 8)) {
            return None;
        }
    }
    Some(Candidate {
        dir,
        photometric,
        area: width.saturating_mul(height),
    })
}

/// Reads and checks `values` as exactly `n` numbers; `None` when the tag is absent.
fn floats_exact(view: &DirView, tag: u16, n: usize) -> Result<Option<Vec<f64>>, RawError> {
    let Some(entry) = view.dir.get(tag) else {
        return Ok(None);
    };
    let values = view
        .container
        .floats(entry, n.max(1) * 2)
        .map_err(|_| damaged(format!("tag {tag:#06x} cannot be read")))?;
    if values.len() != n || values.iter().any(|v| !v.is_finite()) {
        return Err(damaged(format!(
            "tag {tag:#06x} has {} values where {n} are expected",
            values.len()
        )));
    }
    Ok(Some(values))
}

/// Where a tag is looked for: the raw IFD first, then IFD0 (image tags), or the reverse (camera
/// tags).
struct Views<'c, 'a> {
    raw: DirView<'c, 'a>,
    root: DirView<'c, 'a>,
}

impl Views<'_, '_> {
    fn image_view(&self, tag: u16) -> &DirView<'_, '_> {
        if self.raw.dir.get(tag).is_some() {
            &self.raw
        } else {
            &self.root
        }
    }

    fn camera_view(&self, tag: u16) -> &DirView<'_, '_> {
        if self.root.dir.get(tag).is_some() {
            &self.root
        } else {
            &self.raw
        }
    }
}

/// Reads `ActiveArea` (top, left, bottom, right) into a rectangle.
fn read_active_area(views: &Views, width: u32, height: u32) -> Result<Rect, RawError> {
    let full = Rect {
        x: 0,
        y: 0,
        width,
        height,
    };
    let view = views.image_view(tags::ACTIVE_AREA);
    let Some(entry) = view.dir.get(tags::ACTIVE_AREA) else {
        return Ok(full);
    };
    let values = view
        .container
        .uints(entry, 8)
        .map_err(|_| damaged("ActiveArea cannot be read"))?;
    let [top, left, bottom, right] = values[..] else {
        return Err(damaged("ActiveArea does not have four values"));
    };
    if top >= bottom || left >= right || bottom > u64::from(height) || right > u64::from(width) {
        return Err(damaged("ActiveArea lies outside the image"));
    }
    Ok(Rect {
        x: left as u32,
        y: top as u32,
        width: (right - left) as u32,
        height: (bottom - top) as u32,
    })
}

/// Reads `DefaultCropOrigin` and `DefaultCropSize` (relative to the corner of the active area)
/// into a rectangle in the coordinates of the stored image. A crop that does not fit the active
/// area is ignored.
fn read_default_crop(views: &Views, active: Rect) -> Rect {
    let origin = views
        .image_view(tags::DEFAULT_CROP_ORIGIN)
        .floats(tags::DEFAULT_CROP_ORIGIN, 4);
    let size = views
        .image_view(tags::DEFAULT_CROP_SIZE)
        .floats(tags::DEFAULT_CROP_SIZE, 4);
    let (Some(origin), Some(size)) = (origin, size) else {
        return active;
    };
    let (Ok([ox, oy]), Ok([w, h])) = (
        <[f64; 2]>::try_from(origin.as_slice()),
        <[f64; 2]>::try_from(size.as_slice()),
    ) else {
        return active;
    };
    let fits = [ox, oy, w, h].iter().all(|v| v.is_finite() && *v >= 0.0);
    if !fits {
        return active;
    }
    let (ox, oy, w, h) = (ox.round(), oy.round(), w.round(), h.round());
    if w < 1.0 || h < 1.0 || ox + w > f64::from(active.width) || oy + h > f64::from(active.height) {
        return active;
    }
    Rect {
        x: active.x + ox as u32,
        y: active.y + oy as u32,
        width: w as u32,
        height: h as u32,
    }
}

/// The storage chunks of the raw IFD: strips or tiles, with their positions checked against the
/// file.
fn read_storage(
    view: &DirView,
    width: u32,
    height: u32,
    samples: u16,
    planar: bool,
    file_len: u64,
) -> Result<RawStorage, RawError> {
    let planes_of_chunks = if planar { u64::from(samples) } else { 1 };
    let tile_w = view.uint(tags::TILE_WIDTH);
    let tile_l = view.uint(tags::TILE_LENGTH);
    let storage = if tile_w.is_some() || tile_l.is_some() {
        let (Some(tw), Some(tl)) = (tile_w, tile_l) else {
            return Err(damaged("the tile size is incomplete"));
        };
        if tw == 0 || tl == 0 || tw > u64::from(u32::MAX) || tl > u64::from(u32::MAX) {
            return Err(damaged("the tile size is not valid"));
        }
        // One tile must stay inside the sample ceiling.
        if tw.saturating_mul(tl).saturating_mul(u64::from(samples)) > SAMPLE_CEILING {
            return Err(refuse(DngRefusal::TooLarge));
        }
        let across = u64::from(width).div_ceil(tw);
        let down = u64::from(height).div_ceil(tl);
        let expected = across * down * planes_of_chunks;
        let offsets = view
            .uints(
                tags::TILE_OFFSETS,
                super::container::MAX_ARRAY_ELEMENTS as usize,
            )
            .ok_or_else(|| damaged("TileOffsets is missing"))?;
        let counts = view
            .uints(
                tags::TILE_BYTE_COUNTS,
                super::container::MAX_ARRAY_ELEMENTS as usize,
            )
            .ok_or_else(|| damaged("TileByteCounts is missing"))?;
        if offsets.len() as u64 != expected || counts.len() as u64 != expected {
            return Err(damaged(format!(
                "the file has {} tile offsets and {} byte counts for {expected} tiles",
                offsets.len(),
                counts.len()
            )));
        }
        RawStorage::Tiles {
            tile_width: tw as u32,
            tile_length: tl as u32,
            offsets,
            byte_counts: counts,
        }
    } else {
        let rows = view
            .uint(tags::ROWS_PER_STRIP)
            .unwrap_or(u64::from(height))
            .clamp(1, u64::from(height));
        let strips = u64::from(height).div_ceil(rows) * planes_of_chunks;
        let offsets = view
            .uints(
                tags::STRIP_OFFSETS,
                super::container::MAX_ARRAY_ELEMENTS as usize,
            )
            .ok_or_else(|| damaged("StripOffsets is missing"))?;
        let counts = view
            .uints(
                tags::STRIP_BYTE_COUNTS,
                super::container::MAX_ARRAY_ELEMENTS as usize,
            )
            .ok_or_else(|| damaged("StripByteCounts is missing"))?;
        if offsets.len() as u64 != strips || counts.len() as u64 != strips {
            return Err(damaged(format!(
                "the file has {} strip offsets and {} byte counts for {strips} strips",
                offsets.len(),
                counts.len()
            )));
        }
        RawStorage::Strips {
            offsets,
            byte_counts: counts,
            rows_per_strip: rows as u32,
        }
    };
    let (offsets, counts) = storage.chunks();
    for (offset, count) in offsets.iter().zip(counts) {
        if *count == 0 {
            return Err(damaged("a strip or tile is empty"));
        }
        if offset.checked_add(*count).is_none_or(|end| end > file_len) {
            return Err(damaged(
                "a strip or tile lies beyond the end of the file (the file is cut short)",
            ));
        }
    }
    Ok(storage)
}

/// The checks a file with `f32` samples must pass: no `LinearizationTable` (a table indexes 16-bit
/// codes), and a white level above the lowest black level.
pub(super) fn check_wide_levels(levels: &Levels) -> Result<(), RawError> {
    if levels.linearization.is_some() {
        return Err(damaged(
            "a LinearizationTable on samples that are floating point or wider than 16 bits",
        ));
    }
    let lowest_black = levels
        .black
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::INFINITY, f64::min);
    let lowest_black = if lowest_black.is_finite() {
        lowest_black
    } else {
        0.0
    };
    let highest_white = levels
        .white
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let span = highest_white - lowest_black;
    if !span.is_finite() || span <= 0.0 {
        return Err(damaged("the white level is not above the black level"));
    }
    Ok(())
}

fn read_levels(
    views: &Views,
    layout: &RawLayout,
    active: Rect,
    bits: u16,
    float: bool,
    samples: u16,
) -> Result<Levels, RawError> {
    let planes = usize::from(layout.planes());
    // A mosaic with several samples per pixel states its levels per sample; only sample 0 is read
    // (`docs/38` section 36.1).
    let is_cfa = matches!(layout, RawLayout::Cfa(_));
    let stored_samples = if is_cfa { usize::from(samples) } else { 1 };
    let blacks_per_pixel = if is_cfa { 1 } else { planes };
    // The repeat of the black level.
    let repeat = match views
        .image_view(tags::BLACK_LEVEL_REPEAT_DIM)
        .uints(tags::BLACK_LEVEL_REPEAT_DIM, 4)
    {
        None => [1u8, 1],
        Some(values) => {
            // Some writers store a single 1 where the spec wants "1, 1" (the Ricoh GR IV
            // Monochrome does). A lone 1 is read as a 1 by 1 repeat; any other lone value
            // stays damage.
            let [rows, cols] = match values[..] {
                [rows, cols] => [rows, cols],
                [1] => [1, 1],
                _ => return Err(damaged("BlackLevelRepeatDim does not have two values")),
            };
            if rows == 0 || cols == 0 || rows > 16 || cols > 16 {
                return Err(damaged("BlackLevelRepeatDim is not valid"));
            }
            [rows as u8, cols as u8]
        }
    };
    let expected = usize::from(repeat[0]) * usize::from(repeat[1]) * blacks_per_pixel;
    // The file's order is row, column, sample: sample 0 of each phase is every `stored_samples`-th value.
    let black = floats_exact(
        views.image_view(tags::BLACK_LEVEL),
        tags::BLACK_LEVEL,
        expected * stored_samples,
    )?
    .map_or_else(
        || vec![0.0f32; expected],
        |v| {
            v.into_iter()
                .step_by(stored_samples)
                .map(|b| b as f32)
                .collect()
        },
    );
    let deltas = |tag: u16, n: u32| -> Result<Vec<f32>, RawError> {
        Ok(floats_exact(views.image_view(tag), tag, n as usize)?
            .map(|v| v.into_iter().map(|d| d as f32).collect())
            .unwrap_or_default())
    };
    let black_delta_h = deltas(tags::BLACK_LEVEL_DELTA_H, active.width)?;
    let black_delta_v = deltas(tags::BLACK_LEVEL_DELTA_V, active.height)?;

    let linearization = match views
        .image_view(tags::LINEARIZATION_TABLE)
        .uints(tags::LINEARIZATION_TABLE, 65_537)
    {
        // Some writers (Apple's among them) store the tag with no entries; that is no table.
        None => None,
        Some(values) if values.is_empty() => None,
        Some(values) => {
            if values.len() > 65_536 || values.iter().any(|v| *v > 0xFFFF) {
                return Err(damaged("LinearizationTable is not valid"));
            }
            Some(values.into_iter().map(|v| v as u16).collect::<Vec<u16>>())
        }
    };
    let white_default = if float {
        1.0
    } else if linearization.is_some() {
        65_535.0
    } else {
        ((1u64 << bits.min(32)) - 1) as f64
    };
    let white_entry = views.image_view(tags::WHITE_LEVEL);
    let white: Vec<f32> = match white_entry
        .dir
        .get(tags::WHITE_LEVEL)
        .map(|e| white_entry.container.floats(e, 8))
    {
        None => vec![white_default as f32; planes],
        Some(Err(_)) => return Err(damaged("WhiteLevel cannot be read")),
        Some(Ok(values)) => {
            if values.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                return Err(damaged("WhiteLevel is not valid"));
            }
            match values.len() {
                1 => vec![values[0] as f32; planes],
                // One white level per sample of a pixel: sample 0 is the one read.
                n if stored_samples > 1 && n == stored_samples => vec![values[0] as f32; planes],
                n if n == planes && stored_samples == 1 => {
                    values.into_iter().map(|v| v as f32).collect()
                }
                n => {
                    return Err(damaged(format!(
                        "WhiteLevel has {n} values for {planes} planes"
                    )));
                }
            }
        }
    };
    Ok(Levels {
        black_repeat: repeat,
        black,
        black_delta_h,
        black_delta_v,
        white,
        black_stated: views
            .image_view(tags::BLACK_LEVEL)
            .dir
            .get(tags::BLACK_LEVEL)
            .is_some(),
        white_stated: white_entry.dir.get(tags::WHITE_LEVEL).is_some(),
        linearization,
    })
}

fn read_colour(views: &Views, planes: usize) -> Result<ColourTags, RawError> {
    let get = |tag: u16, n: usize| floats_exact(views.camera_view(tag), tag, n);
    let illuminant = |tag: u16| -> Option<u16> {
        views
            .camera_view(tag)
            .uint(tag)
            .and_then(|v| u16::try_from(v).ok())
    };
    let white_xy = get(tags::AS_SHOT_WHITE_XY, 2)?.map(|v| [v[0], v[1]]);
    Ok(ColourTags {
        color_matrix: [
            get(tags::COLOR_MATRIX_1, 3 * planes)?,
            get(tags::COLOR_MATRIX_2, 3 * planes)?,
        ],
        calibration_illuminant: [
            illuminant(tags::CALIBRATION_ILLUMINANT_1),
            illuminant(tags::CALIBRATION_ILLUMINANT_2),
        ],
        camera_calibration: [
            get(tags::CAMERA_CALIBRATION_1, planes * planes)?,
            get(tags::CAMERA_CALIBRATION_2, planes * planes)?,
        ],
        forward_matrix: [
            get(tags::FORWARD_MATRIX_1, 3 * planes)?,
            get(tags::FORWARD_MATRIX_2, 3 * planes)?,
        ],
        reduction_matrix: [
            get(tags::REDUCTION_MATRIX_1, 3 * planes)?,
            get(tags::REDUCTION_MATRIX_2, 3 * planes)?,
        ],
        analog_balance: get(tags::ANALOG_BALANCE, planes)?,
        as_shot_neutral: get(tags::AS_SHOT_NEUTRAL, planes)?,
        as_shot_white_xy: white_xy,
    })
}

fn version(view: &DirView, tag: u16) -> Option<[u8; 4]> {
    let bytes = view.bytes(tag)?;
    bytes.get(..4)?.try_into().ok()
}

fn read_exif(container: &Container) -> DngExif {
    let mut exif = DngExif::default();
    let Some(dir) = container.dirs.iter().find(|d| d.kind == DirKind::Exif) else {
        return exif;
    };
    let view = DirView { container, dir };
    exif.exposure_time_s = view.float(tags::EXPOSURE_TIME).filter(|v| *v > 0.0);
    exif.f_number = view.float(tags::F_NUMBER).filter(|v| *v > 0.0);
    exif.exposure_comp_ev = view.float(tags::EXPOSURE_BIAS_VALUE);
    exif.focal_length_mm = view.float(tags::FOCAL_LENGTH).filter(|v| *v > 0.0);
    exif.focal_length_35mm = view
        .uint(tags::FOCAL_LENGTH_35MM)
        .and_then(|v| u16::try_from(v).ok())
        .filter(|v| *v > 0);
    let size = |tag: u16| view.uint(tag).and_then(|v| u32::try_from(v).ok());
    exif.sensor_diagonal_mm = (|| {
        sensor_diagonal_mm(
            [
                view.float(tags::FOCAL_PLANE_X_RESOLUTION)?,
                view.float(tags::FOCAL_PLANE_Y_RESOLUTION)?,
            ],
            size(tags::FOCAL_PLANE_RESOLUTION_UNIT),
            [
                size(tags::PIXEL_X_DIMENSION)?,
                size(tags::PIXEL_Y_DIMENSION)?,
            ],
        )
    })();
    exif.lens_model = view.text(tags::LENS_MODEL);
    if let Some(datetime) = view.text(tags::DATE_TIME_ORIGINAL) {
        let subsec = view.text(tags::SUB_SEC_TIME_ORIGINAL);
        let offset = view
            .text(tags::OFFSET_TIME_ORIGINAL)
            .or_else(|| view.text(tags::OFFSET_TIME));
        exif.capture_time =
            CaptureTime::parse_exif(&datetime, subsec.as_deref(), offset.as_deref());
    }
    let u32_of = |tag: u16| view.uint(tag).and_then(|v| u32::try_from(v).ok());
    let tags_iso = IsoTags {
        speed_ratings: u32_of(tags::ISO_SPEED_RATINGS),
        sensitivity_type: view
            .uint(tags::SENSITIVITY_TYPE)
            .and_then(|v| u16::try_from(v).ok()),
        standard_output_sensitivity: u32_of(tags::STANDARD_OUTPUT_SENSITIVITY),
        recommended_exposure_index: u32_of(tags::RECOMMENDED_EXPOSURE_INDEX),
        iso_speed: u32_of(tags::ISO_SPEED),
    };
    exif.iso = crate::exif::resolve_iso(None, &tags_iso);
    exif.iso_tags = tags_iso;
    exif
}

/// Finds the embedded JPEG preview: a JPEG stored in `JPEGInterchangeFormat`, or an 8-bit JPEG
/// image in one strip of a reduced-resolution directory. The smallest JPEG whose long edge is at
/// least [`crate::metadata::PREVIEW_MIN_LONG_EDGE_PX`], else the largest. Lossless JPEG streams
/// (the raw data itself) are never chosen.
fn find_preview(container: &Container) -> Option<JpegRef> {
    const JPEG_INTERCHANGE_FORMAT: u16 = 0x0201;
    const JPEG_INTERCHANGE_FORMAT_LENGTH: u16 = 0x0202;
    let file_len = container.file_len();
    let mut candidates: Vec<JpegRef> = Vec::new();
    for dir in &container.dirs {
        let view = DirView { container, dir };
        if let (Some(offset), Some(length)) = (
            view.uint(JPEG_INTERCHANGE_FORMAT),
            view.uint(JPEG_INTERCHANGE_FORMAT_LENGTH),
        ) {
            candidates.push(JpegRef { offset, length });
        }
        let compression = view.uint(tags::COMPRESSION);
        let bits = view
            .uints(tags::BITS_PER_SAMPLE, 1)
            .and_then(|v| v.first().copied())
            .unwrap_or(8);
        if matches!(compression, Some(6 | 7))
            && bits == 8
            && dir.get(tags::STRIP_OFFSETS).is_some_and(|e| e.count == 1)
            && let (Some(offsets), Some(counts)) = (
                view.uints(tags::STRIP_OFFSETS, 1),
                view.uints(tags::STRIP_BYTE_COUNTS, 1),
            )
            && let (Some(offset), Some(length)) = (offsets.first(), counts.first())
        {
            candidates.push(JpegRef {
                offset: *offset,
                length: *length,
            });
        }
    }
    let usable: Vec<(JpegRef, u32)> = candidates
        .into_iter()
        .filter(|c| {
            (4..=crate::metadata::MAX_PREVIEW_BYTES).contains(&c.length)
                && c.offset
                    .checked_add(c.length)
                    .is_some_and(|end| end <= file_len)
        })
        .filter_map(|c| {
            let head = container.read_bytes(c.offset, c.length.min(8192)).ok()?;
            if !head.starts_with(&[0xFF, 0xD8, 0xFF]) {
                return None;
            }
            let frame = crate::metadata::jpeg_frame_header(&head);
            if frame.is_some_and(|(marker, _)| crate::metadata::is_lossless_jpeg_marker(marker)) {
                return None;
            }
            let long_edge = frame
                .and_then(|(_, at)| {
                    let height = u16::from_be_bytes([*head.get(at + 3)?, *head.get(at + 4)?]);
                    let width = u16::from_be_bytes([*head.get(at + 5)?, *head.get(at + 6)?]);
                    Some(u32::from(height.max(width)))
                })
                .unwrap_or(0);
            Some((c, long_edge))
        })
        .collect();
    usable
        .iter()
        .filter(|(_, edge)| *edge >= crate::metadata::PREVIEW_MIN_LONG_EDGE_PX)
        .min_by_key(|(jpeg, edge)| (*edge, jpeg.offset))
        .or_else(|| usable.iter().max_by_key(|(jpeg, _)| jpeg.length))
        .map(|(jpeg, _)| *jpeg)
}

/// Reads what a DNG says about itself, without decoding pixels.
///
/// Fails with [`RawError::NotArw`] when the file is not a TIFF or has no `DNGVersion`, and with the
/// refusals of `docs/38` section 6.6 ([`RawError::Dng`]) when the tags show one. A kind of DNG that
/// a later task reads (Deflate, lossy JPEG, JPEG XL, floating-point and 32-bit samples) is
/// [`DngRefusal::NotYet`].
pub fn probe_source(src: &dyn ByteSource) -> Result<DngInfo, RawError> {
    let container = Container::open(src)?;
    if !container
        .dirs
        .iter()
        .any(|d| d.get(tags::DNG_VERSION).is_some())
    {
        return Err(RawError::NotArw);
    }
    probe_container(&container)
}

/// Like [`probe_source`], for a file that is already walked.
pub fn probe_container(container: &Container) -> Result<DngInfo, RawError> {
    let file_len = container.file_len();
    let root = DirView {
        container,
        dir: &container.dirs[0],
    };
    let version_dir = container
        .dirs
        .iter()
        .find(|d| d.get(tags::DNG_VERSION).is_some())
        .map(|dir| DirView { container, dir });
    let dng_version = version_dir
        .as_ref()
        .and_then(|v| version(v, tags::DNG_VERSION))
        .ok_or_else(|| damaged("DNGVersion is not four bytes"))?;
    let dng_backward_version = version_dir
        .as_ref()
        .and_then(|v| version(v, tags::DNG_BACKWARD_VERSION));

    // Identity and the kind: our own export first.
    let identity = |tag: u16| {
        root.text(tag).or_else(|| {
            container
                .dirs
                .iter()
                .find(|d| d.get(tag).is_some())
                .and_then(|dir| DirView { container, dir }.text(tag))
        })
    };
    let make = identity(tags::MAKE).unwrap_or_default();
    let model = identity(tags::MODEL).unwrap_or_default();
    let unique_camera_model = identity(tags::UNIQUE_CAMERA_MODEL);
    let profile_name = identity(super::container::tags::PROFILE_NAME);
    let xmp = root
        .dir
        .get(tags::XMP)
        .and_then(|e| container.entry_prefix(e, XMP_PROBE_BYTES).ok());
    let private_data = root
        .bytes(tags::DNG_PRIVATE_DATA)
        .or_else(|| {
            container
                .dirs
                .iter()
                .find(|d| d.get(tags::DNG_PRIVATE_DATA).is_some())
                .and_then(|dir| DirView { container, dir }.bytes(tags::DNG_PRIVATE_DATA))
        })
        .unwrap_or_default();
    let raf_exposure_offset_ev = super::fuji::is_fujifilm(&make)
        .then(|| super::fuji::recorded_exposure_offset(&private_data))
        .flatten();
    let raf_firmware = super::fuji::is_fujifilm(&make)
        .then(|| super::fuji::recorded_firmware(&private_data))
        .flatten();
    // Our own export is decided first and never reads the private data as a Sony file's.
    let own_export = classify_kind(
        &make,
        &model,
        unique_camera_model.as_deref(),
        profile_name.as_deref(),
        xmp.as_deref(),
    ) == DngKind::OwnExport;
    let sony_private = if own_export {
        SonyPrivate::default()
    } else {
        sony::read_private(&private_data)
    };
    let kind = classify_kind_with_maker_note(
        &make,
        &model,
        unique_camera_model.as_deref(),
        profile_name.as_deref(),
        xmp.as_deref(),
        sony_private.is_sony(),
    );

    // The raw IFD: the largest full-resolution CFA or LinearRaw image; a grey image only when
    // there is none of those.
    let mut candidates: Vec<Candidate> = Vec::new();
    for (index, dir) in container.dirs.iter().enumerate() {
        if let Some(c) = candidate(&DirView { container, dir }, index) {
            candidates.push(c);
        }
    }
    let colour_exists = candidates
        .iter()
        .any(|c| c.photometric != PHOTOMETRIC_BLACK_IS_ZERO);
    let best = candidates
        .iter()
        .filter(|c| !colour_exists || c.photometric != PHOTOMETRIC_BLACK_IS_ZERO)
        .fold(None::<&Candidate>, |best, c| match best {
            Some(b) if b.area >= c.area => Some(b),
            _ => Some(c),
        })
        .ok_or_else(|| refuse(DngRefusal::NotARaw))?;
    let raw_dir = &container.dirs[best.dir];
    let raw = DirView {
        container,
        dir: raw_dir,
    };
    let views = Views { raw, root };
    let raw = &views.raw;
    let photometric = best.photometric;

    // The image parameters.
    let dim = |tag: u16| {
        raw.uint(tag)
            .filter(|v| *v > 0 && *v <= u64::from(u32::MAX))
            .ok_or_else(|| damaged("the image size is not valid"))
    };
    let (width, height) = (
        dim(tags::IMAGE_WIDTH)? as u32,
        dim(tags::IMAGE_LENGTH)? as u32,
    );
    let samples = raw.uint(tags::SAMPLES_PER_PIXEL).unwrap_or(1);
    if samples == 0 {
        return Err(damaged("SamplesPerPixel is zero"));
    }
    if samples > MAX_PLANES {
        return Err(refuse(DngRefusal::TooManyPlanes));
    }
    let samples = samples as u16;
    // A mosaic with several samples per pixel (Fujifilm Super CCD SR and EXR: a main and a secondary photodiode) is
    // read from sample 0, the main one (`docs/38` section 36.1). Compressions whose streams carry one or three
    // components only cannot hold them.
    if photometric == PHOTOMETRIC_CFA
        && samples > 1
        && !matches!(raw.uint(tags::COMPRESSION), Some(1 | 7 | 8))
    {
        return Err(refuse(DngRefusal::SeveralSamples));
    }
    if photometric == PHOTOMETRIC_BLACK_IS_ZERO && samples != 1 {
        return Err(damaged("a grey image has more than one sample per pixel"));
    }
    // Two `u32` sides fit in a `u64`; the samples of a pixel can take the product past it.
    if (u64::from(width) * u64::from(height)).saturating_mul(u64::from(samples)) > SAMPLE_CEILING {
        return Err(refuse(DngRefusal::TooLarge));
    }

    // Compression and sample format.
    let compression = raw
        .uint(tags::COMPRESSION)
        .and_then(|c| u16::try_from(c).ok())
        .ok_or_else(|| damaged("Compression is missing"))?;
    if !matches!(
        compression,
        COMPRESSION_NONE
            | COMPRESSION_LJPEG
            | COMPRESSION_DEFLATE
            | COMPRESSION_LOSSY_JPEG
            | COMPRESSION_JPEG_XL
    ) {
        return Err(refuse(DngRefusal::UnknownCompression));
    }
    let bits_list = raw
        .uints(tags::BITS_PER_SAMPLE, 8)
        .unwrap_or_else(|| vec![1]);
    let bits = *bits_list.first().unwrap_or(&0);
    if bits_list.len() != usize::from(samples) && bits_list.len() != 1 {
        return Err(damaged("BitsPerSample does not match SamplesPerPixel"));
    }
    if bits_list.iter().any(|b| *b != bits) {
        return Err(damaged(
            "the samples of a pixel have different bit depths, which the DNG specification does not allow",
        ));
    }
    let formats = raw.uints(tags::SAMPLE_FORMAT, 8).unwrap_or_default();
    let sample_format = match formats.first().copied().unwrap_or(1) {
        _ if formats.windows(2).any(|w| w[0] != w[1]) => {
            return Err(damaged("the samples of a pixel have different formats"));
        }
        1 => SampleFormat::UnsignedInt,
        3 => SampleFormat::Float,
        _ => {
            return Err(damaged(
                "SampleFormat is not unsigned integer or floating point",
            ));
        }
    };
    let bits = bits as u16;
    let float = sample_format == SampleFormat::Float;
    let bits_ok = if float {
        matches!(bits, 16 | 24 | 32)
            && matches!(
                compression,
                COMPRESSION_NONE | COMPRESSION_DEFLATE | COMPRESSION_JPEG_XL
            )
    } else {
        match compression {
            COMPRESSION_NONE | COMPRESSION_DEFLATE => {
                (1..=16).contains(&bits) || matches!(bits, 24 | 32)
            }
            COMPRESSION_LOSSY_JPEG => bits == 8,
            _ => (2..=16).contains(&bits),
        }
    };
    if !bits_ok {
        return Err(damaged(format!(
            "BitsPerSample {bits} is not valid for this compression and sample format"
        )));
    }
    let planar = match raw.uint(tags::PLANAR_CONFIGURATION).unwrap_or(1) {
        1 => false,
        2 if samples > 1 => true,
        2 => false,
        _ => return Err(damaged("PlanarConfiguration is not 1 or 2")),
    };
    // FillOrder 2 stores the bits of each byte in reverse; it matters for uncompressed samples
    // that are narrower than a byte and is read for no other stream.
    let fill_order_reversed = match raw.uint(tags::FILL_ORDER).unwrap_or(1) {
        1 => false,
        2 if compression == COMPRESSION_NONE => true,
        2 => {
            return Err(damaged(
                "FillOrder 2 on a compressed image, which the DNG specification does not define",
            ));
        }
        _ => return Err(damaged("FillOrder is not 1 or 2")),
    };
    // The predictor changes the bytes of a Deflate stream and nothing else.
    let predictor = if compression == COMPRESSION_DEFLATE {
        let p = raw
            .uint(tags::PREDICTOR)
            .and_then(|p| u16::try_from(p).ok())
            .unwrap_or(predictor::NONE);
        let fits_format = if float {
            matches!(p, predictor::NONE) || predictor::is_float(p)
        } else {
            matches!(p, predictor::NONE)
                || (predictor::is_horizontal(p) && matches!(bits, 8 | 16 | 32))
        };
        if !fits_format {
            return Err(damaged(format!(
                "Predictor {p} does not fit {bits}-bit {} samples",
                if float { "floating-point" } else { "integer" }
            )));
        }
        p
    } else {
        predictor::NONE
    };
    if let Some(block) = raw.uints(tags::SUB_TILE_BLOCK_SIZE, 4)
        && block[..] != [1, 1]
    {
        return Err(not_yet("SubTileBlockSize other than 1 by 1"));
    }

    // The layout, strictly.
    let layout = if photometric == PHOTOMETRIC_CFA {
        let view_of = |tag: u16| views.image_view(tag);
        let get = |tag: u16, max: usize| view_of(tag).uints(tag, max);
        RawLayout::Cfa(CfaLayout::parse(
            get(tags::CFA_REPEAT_PATTERN_DIM, 4).as_deref(),
            get(tags::CFA_PATTERN, 257).as_deref(),
            get(tags::CFA_PLANE_COLOR, 9).as_deref(),
            get(tags::CFA_LAYOUT, 4).as_deref(),
        )?)
    } else {
        let plane_colors = match views
            .image_view(tags::CFA_PLANE_COLOR)
            .uints(tags::CFA_PLANE_COLOR, 9)
        {
            Some(codes) if codes.len() == usize::from(samples) => codes
                .iter()
                .map(|c| PlaneColor::from_code(*c))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| damaged("a plane colour code is not defined"))?,
            Some(_) => return Err(damaged("CFAPlaneColor does not match SamplesPerPixel")),
            None => match samples {
                1 => vec![PlaneColor::Gray],
                3 => vec![PlaneColor::Red, PlaneColor::Green, PlaneColor::Blue],
                // The specification's default is 0, 1, 2 and says nothing for four planes. Adobe DNG
                // Converter writes four-plane LinearRaw with no `CFAPlaneColor` at all, and the file's
                // `ColorMatrix` (four rows) is what places its colours, so the planes stay unnamed.
                4 => vec![PlaneColor::Unstated; 4],
                _ => return Err(damaged("the plane colours of the image are not stated")),
            },
        };
        RawLayout::Linear {
            planes: samples as u8,
            plane_colors,
        }
    };

    let storage = read_storage(raw, width, height, samples, planar, file_len)?;
    let (chunk_w, chunk_l) = match &storage {
        RawStorage::Tiles {
            tile_width,
            tile_length,
            ..
        } => (*tile_width, *tile_length),
        RawStorage::Strips { rows_per_strip, .. } => (width, *rows_per_strip),
    };
    let row_interleave = match views
        .image_view(tags::ROW_INTERLEAVE_FACTOR)
        .uint(tags::ROW_INTERLEAVE_FACTOR)
    {
        None => 1,
        Some(k) if k >= 1 && k <= u64::from(chunk_l) => k as u32,
        Some(_) => return Err(damaged("RowInterleaveFactor is not valid")),
    };
    let _ = chunk_w;

    let active_area = read_active_area(&views, width, height)?;
    let default_crop = read_default_crop(&views, active_area);
    let levels = read_levels(&views, &layout, active_area, bits, float, samples)?;
    // The stated WhiteLevel values when the tag is an integer type (SHORT or LONG), exactly.
    let white_integers: Option<Vec<f64>> = views
        .image_view(tags::WHITE_LEVEL)
        .dir
        .get(tags::WHITE_LEVEL)
        .filter(|e| {
            matches!(
                e.ty,
                super::container::field_type::SHORT | super::container::field_type::LONG
            )
        })
        .and_then(|e| container.floats(e, 8).ok());
    // The file anchors the colour filter pattern and the black level repeat at the top-left corner of the
    // `ActiveArea`, as the DNG SDK reads them (its stage 2 image is the active area, and the pattern starts at its
    // first pixel). Everything after the reader anchors them at the stored image's own corner, so they move here,
    // once (`docs/38` section 35). The two are the same whenever the corner is a multiple of the repeat.
    let layout = match layout {
        RawLayout::Cfa(cfa) => RawLayout::Cfa(cfa.from_active_corner(active_area.x, active_area.y)),
        other => other,
    };
    let levels = levels.from_active_corner(
        active_area.x,
        active_area.y,
        usize::from(layout.planes()),
        matches!(layout, RawLayout::Cfa(_)),
    );
    // Floating-point and wider samples are decoded to `f32` in file units (`docs/38` section 32);
    // their levels stay in the same units.
    let wide = float || bits > 16;
    if wide {
        check_wide_levels(&levels)?;
    }

    // Colour: a colour file needs a matrix.
    let planes = usize::from(layout.planes());
    let colour = read_colour(&views, planes)?;
    if planes > 1 && colour.color_matrix[0].is_none() && colour.forward_matrix[0].is_none() {
        return Err(refuse(DngRefusal::NoColourInfo));
    }

    let orientation = views
        .root
        .uint(tags::ORIENTATION)
        .or_else(|| views.raw.uint(tags::ORIENTATION))
        .and_then(|v| u16::try_from(v).ok())
        .filter(|v| (1..=8).contains(v))
        .unwrap_or(1);
    let default_scale = views
        .image_view(tags::DEFAULT_SCALE)
        .floats(tags::DEFAULT_SCALE, 2)
        .and_then(|v| <[f64; 2]>::try_from(v).ok())
        .filter(|s| s.iter().all(|x| x.is_finite() && *x > 0.0));
    let float_tag = |tag: u16| views.camera_view(tag).float(tag);
    let noise_profile = views
        .camera_view(tags::NOISE_PROFILE)
        .floats(tags::NOISE_PROFILE, 16)
        .filter(|v| !v.is_empty() && v.len() % 2 == 0 && v.iter().all(|x| x.is_finite()));
    let opcode = |tag: u16| views.image_view(tag).bytes(tag).unwrap_or_default();
    let opcode_lists = [
        opcode(tags::OPCODE_LIST_1),
        opcode(tags::OPCODE_LIST_2),
        opcode(tags::OPCODE_LIST_3),
    ];
    let mut opcodes = opcodes::OpcodeLists::parse(
        [&opcode_lists[0], &opcode_lists[1], &opcode_lists[2]],
        opcodes::ListSpaces {
            list1: (width, height),
            active: (active_area.width, active_area.height),
            raw_planes: u32::from(if photometric == PHOTOMETRIC_CFA {
                1
            } else {
                samples
            }),
            colour_planes: u32::from(layout.planes()),
        },
    );
    if wide {
        opcodes.restrict_for_wide_samples();
    }
    let default_crop = trimmed_crop(default_crop, active_area, &opcodes);
    let mut exif = read_exif(container);
    exif.software = views.root.text(tags::SOFTWARE);
    let opcode_lists = [
        opcode(tags::OPCODE_LIST_1),
        opcode(tags::OPCODE_LIST_2),
        opcode(tags::OPCODE_LIST_3),
    ];

    let mut info = DngInfo {
        kind,
        make,
        model,
        unique_camera_model,
        profile_name,
        dng_version,
        dng_backward_version,
        big_tiff: container.is_bigtiff(),
        little_endian: container.order() == crate::tiff::ByteOrder::Little,
        width,
        height,
        samples_per_pixel: samples,
        bits_per_sample: bits,
        sample_format,
        predictor,
        fill_order_reversed,
        planar,
        compression,
        photometric,
        new_sub_file_type: views
            .raw
            .uint(tags::NEW_SUBFILE_TYPE)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(0),
        layout,
        storage,
        row_interleave,
        levels,
        levels_replaced: None,
        active_area,
        default_crop,
        default_scale,
        orientation,
        colour,
        baseline_exposure: float_tag(tags::BASELINE_EXPOSURE),
        baseline_exposure_offset: float_tag(tags::BASELINE_EXPOSURE_OFFSET),
        noise_profile,
        exif,
        preview: find_preview(container),
        opcode_lists,
        opcodes,
        raf_exposure_offset_ev,
        raf_firmware,
        raf_lens: None,
        private_data,
        sony: sony_private,
        lens: LensPlan::default(),
        float_order_swapped: false,
        white_from_float_bits: false,
    };
    if float {
        super::floats::resolve(container.source(), &mut info, white_integers.as_deref());
    }
    super::fuji::apply_camera_block(&mut info);
    info.lens = LensPlan::of(&info, info.sony.sr2.as_ref().and_then(|s| s.lens.as_ref()));
    Ok(info)
}

/// The default crop intersected with the `TrimBounds` opcodes (`docs/38` section 8.1): list 1 in the
/// coordinates of the stored image, lists 2 and 3 relative to the corner of the active area. A trim
/// that leaves nothing of the crop is ignored.
fn trimmed_crop(crop: Rect, active: Rect, opcodes: &opcodes::OpcodeLists) -> Rect {
    let mut out = crop;
    for list in 1..=3usize {
        let Some((top, left, bottom, right)) = opcodes.trim(list) else {
            continue;
        };
        let (ox, oy) = if list == 1 {
            (0, 0)
        } else {
            (active.x, active.y)
        };
        let (x0, y0) = (out.x.max(ox + left), out.y.max(oy + top));
        let x1 = (out.x + out.width).min(ox + right);
        let y1 = (out.y + out.height).min(oy + bottom);
        if x1 > x0 && y1 > y0 {
            out = Rect {
                x: x0,
                y: y0,
                width: x1 - x0,
                height: y1 - y0,
            };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn our_own_export_is_found_before_the_sony_make() {
        // Our export copies Make "SONY" and the camera's model into IFD0.
        for (unique, profile, xmp) in [
            (Some("Yellowmoon AWG4"), None, None),
            (None, Some("Yellowmoon"), None),
            (
                None,
                None,
                Some(&b"<x:xmpmeta ym:PipelineVersion=\"1.2\"/>"[..]),
            ),
        ] {
            assert_eq!(
                classify_kind("SONY", "ILCE-7RM4", unique, profile, xmp),
                DngKind::OwnExport
            );
        }
        assert_eq!(
            classify_kind("SONY", "ILCE-7RM4", Some("Sony ILCE-7RM4"), None, None),
            DngKind::Sony
        );
    }

    #[test]
    fn sony_bodies_and_hasselblad_rebadges_are_sony_everything_else_is_other() {
        assert!(is_sony_body(" sony ", "ilce-7rm5"));
        assert!(is_sony_body("SONY", "DSC-RX100M7"));
        assert!(is_sony_body("Hasselblad", "Lunar"));
        assert!(is_sony_body("HASSELBLAD", "HV"));
        assert!(!is_sony_body("Hasselblad", "L2D-20c"));
        assert!(!is_sony_body("SONY", "Xperia 1"));
        assert!(!is_sony_body("LEICA CAMERA AG", "LEICA Q2"));
        assert!(!is_sony_body("", ""));
        assert_eq!(classify_kind("", "", None, None, None), DngKind::Other);
        assert_eq!(DngKind::OwnExport.name(), "own_export");
    }
}
