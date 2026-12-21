//! Test-only synthetic DNG writer (`docs/38-dng-input.md` sections 6.2, 8 and 13, task DN-04).
//!
//! [`DngBuilder`] writes classic TIFF and BigTIFF DNGs in either byte order, written from the DNG
//! specification 1.7 and TIFF 6.0 and independently of the reader in `crate::dng` (the tag numbers,
//! the sample packing, the predictors, the opcode layouts and the sample map are all written out
//! again here; only the lossless JPEG encoder of [`super::ljpeg_enc`] and `flate2` are shared with
//! the rest of the crate). Because the builder knows what it wrote, it also says what a reader must
//! give back ([`DngBuilder::truth`]), which is what the round-trip tests and the fuzz seeds use.
//!
//! # What it writes
//!
//! | Knob | Values |
//! |---|---|
//! | container | classic TIFF or BigTIFF, little or big endian, raw IFD in IFD0 or in a SubIFD (with or without a preview decoy) |
//! | layout | [`DngCfa`] (any repeat up to 16 by 16: Bayer in four phases, RYYB, RGBE and CYGM style four-colour 2 by 2, X-Trans 6 by 6, Quad Bayer, Nona and Hexadeca blocks, staggered `CFALayout` 2 to 9), LinearRaw with 1 to 4 planes, a grey `BlackIsZero` image |
//! | samples | unsigned integers of 1 to 16, 24 and 32 bits; floating point of 16, 24 (sign, 7 exponent bits with bias 63, 16 mantissa bits) and 32 bits |
//! | compression | uncompressed (with `FillOrder` 2 if asked), lossless JPEG (one component, two or four columns, the 2 by 2 quad, or one per sample), Deflate with every `Predictor` of the DNG specification, and anything else through a [`ChunkEncoder`] (lossy JPEG, JPEG XL) |
//! | storage | strips or tiles, chunky or planar, `RowInterleaveFactor`, `SubTileBlockSize` |
//! | levels | `BlackLevel` with any `BlackLevelRepeatDim`, per-row and per-column deltas, `WhiteLevel` per plane, `LinearizationTable`, `ActiveArea`, `DefaultCropOrigin`/`Size`, `DefaultScale`, `Orientation` |
//! | colour | `ColorMatrix1/2`, `CalibrationIlluminant1/2`, `CameraCalibration1/2`, `ForwardMatrix1/2`, `AsShotNeutral`, `AsShotWhiteXY`, `AnalogBalance`, `BaselineExposure`, `NoiseProfile` |
//! | private data | the Adobe `DNGPrivateData` block with a Sony maker note in `MakN` (the maker note of an [`ArwBuilder`]) |
//! | opcodes | all 14 opcodes of the specification in any of the three lists ([`Opcode`]), as well-formed byte payloads |
//!
//! Everything is deterministic: no clocks and no randomness except the seeded [`SplitMix64`].

use std::sync::Arc;

use super::ljpeg_enc::{self, EncodeParams, HuffmanChoice};
use super::{ArwBuilder, SplitMix64};

/// Tag numbers, written out from the DNG specification and TIFF 6.0.
mod t {
    pub const NEW_SUBFILE_TYPE: u16 = 0x00FE;
    pub const IMAGE_WIDTH: u16 = 0x0100;
    pub const IMAGE_LENGTH: u16 = 0x0101;
    pub const BITS_PER_SAMPLE: u16 = 0x0102;
    pub const COMPRESSION: u16 = 0x0103;
    pub const PHOTOMETRIC: u16 = 0x0106;
    pub const FILL_ORDER: u16 = 0x010A;
    pub const MAKE: u16 = 0x010F;
    pub const MODEL: u16 = 0x0110;
    pub const STRIP_OFFSETS: u16 = 0x0111;
    pub const ORIENTATION: u16 = 0x0112;
    pub const SAMPLES_PER_PIXEL: u16 = 0x0115;
    pub const ROWS_PER_STRIP: u16 = 0x0116;
    pub const STRIP_BYTE_COUNTS: u16 = 0x0117;
    pub const PLANAR_CONFIGURATION: u16 = 0x011C;
    pub const SOFTWARE: u16 = 0x0131;
    pub const PREDICTOR: u16 = 0x013D;
    pub const TILE_WIDTH: u16 = 0x0142;
    pub const TILE_LENGTH: u16 = 0x0143;
    pub const TILE_OFFSETS: u16 = 0x0144;
    pub const TILE_BYTE_COUNTS: u16 = 0x0145;
    pub const SUB_IFDS: u16 = 0x014A;
    pub const SAMPLE_FORMAT: u16 = 0x0153;
    pub const CFA_REPEAT_PATTERN_DIM: u16 = 0x828D;
    pub const CFA_PATTERN: u16 = 0x828E;
    pub const DNG_VERSION: u16 = 0xC612;
    pub const DNG_BACKWARD_VERSION: u16 = 0xC613;
    pub const UNIQUE_CAMERA_MODEL: u16 = 0xC614;
    pub const CFA_PLANE_COLOR: u16 = 0xC616;
    pub const CFA_LAYOUT: u16 = 0xC617;
    pub const LINEARIZATION_TABLE: u16 = 0xC618;
    pub const BLACK_LEVEL_REPEAT_DIM: u16 = 0xC619;
    pub const BLACK_LEVEL: u16 = 0xC61A;
    pub const BLACK_LEVEL_DELTA_H: u16 = 0xC61B;
    pub const BLACK_LEVEL_DELTA_V: u16 = 0xC61C;
    pub const WHITE_LEVEL: u16 = 0xC61D;
    pub const DEFAULT_SCALE: u16 = 0xC61E;
    pub const DEFAULT_CROP_ORIGIN: u16 = 0xC61F;
    pub const DEFAULT_CROP_SIZE: u16 = 0xC620;
    pub const COLOR_MATRIX_1: u16 = 0xC621;
    pub const COLOR_MATRIX_2: u16 = 0xC622;
    pub const CAMERA_CALIBRATION_1: u16 = 0xC623;
    pub const CAMERA_CALIBRATION_2: u16 = 0xC624;
    pub const ANALOG_BALANCE: u16 = 0xC627;
    pub const AS_SHOT_NEUTRAL: u16 = 0xC628;
    pub const AS_SHOT_WHITE_XY: u16 = 0xC629;
    pub const BASELINE_EXPOSURE: u16 = 0xC62A;
    pub const DNG_PRIVATE_DATA: u16 = 0xC634;
    pub const CALIBRATION_ILLUMINANT_1: u16 = 0xC65A;
    pub const CALIBRATION_ILLUMINANT_2: u16 = 0xC65B;
    pub const OPCODE_LIST_1: u16 = 0xC740;
    pub const OPCODE_LIST_2: u16 = 0xC741;
    pub const OPCODE_LIST_3: u16 = 0xC74E;
    pub const ACTIVE_AREA: u16 = 0xC68D;
    pub const PROFILE_NAME: u16 = 0xC6F8;
    pub const FORWARD_MATRIX_1: u16 = 0xC714;
    pub const FORWARD_MATRIX_2: u16 = 0xC715;
    pub const SUB_TILE_BLOCK_SIZE: u16 = 0xC71D;
    pub const ROW_INTERLEAVE_FACTOR: u16 = 0xC71F;
    pub const NOISE_PROFILE: u16 = 0xC761;
}

/// TIFF field types.
mod ty {
    pub const BYTE: u16 = 1;
    pub const UNDEFINED: u16 = 7;
    pub const ASCII: u16 = 2;
    pub const SHORT: u16 = 3;
    pub const LONG: u16 = 4;
    pub const RATIONAL: u16 = 5;
    pub const SRATIONAL: u16 = 10;
    pub const DOUBLE: u16 = 12;
    pub const IFD: u16 = 13;
    pub const LONG8: u16 = 16;
    pub const IFD8: u16 = 18;
}

/// The value of a tag that a test adds to or replaces in a file ([`DngBuilder::raw_tag`] and
/// [`DngBuilder::root_tag`]). Encoded in the byte order of the file when it is written.
#[derive(Clone, Debug, PartialEq)]
pub enum TagValue {
    /// `BYTE` or `UNDEFINED` bytes.
    Bytes(Vec<u8>),
    /// `ASCII` text (the NUL is added).
    Ascii(String),
    /// `SHORT` values.
    Short(Vec<u16>),
    /// `LONG` values.
    Long(Vec<u32>),
    /// `RATIONAL` values as numerator and denominator.
    Rational(Vec<(u32, u32)>),
    /// `SRATIONAL` values (denominator 10,000).
    SRational(Vec<f64>),
    /// `DOUBLE` values.
    Double(Vec<f64>),
}

// ---------------------------------------------------------------------------------------------
// The colour filter array
// ---------------------------------------------------------------------------------------------

/// A colour filter array as the DNG tags state it: the repeat, the plane of each cell, the colour
/// of each plane and `CFALayout`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DngCfa {
    /// Rows of the repeat.
    pub rows: u16,
    /// Columns of the repeat.
    pub cols: u16,
    /// The plane index of each cell, row by row (`rows * cols` values).
    pub pattern: Vec<u8>,
    /// `CFAPlaneColor`: the colour code of each plane (0 red, 1 green, 2 blue, 3 cyan, 4 magenta,
    /// 5 yellow, 6 white).
    pub plane_colors: Vec<u8>,
    /// `CFALayout`, 1 (rectangular) to 9.
    pub layout: u8,
}

/// The colour code of a letter: R G B C M Y W.
fn letter_code(letter: char) -> u8 {
    match letter {
        'R' => 0,
        'G' => 1,
        'B' => 2,
        'C' => 3,
        'M' => 4,
        'Y' => 5,
        _ => 6,
    }
}

impl DngCfa {
    /// A repeat written as letters (`R G B C M Y W`), row by row. The planes are the distinct
    /// colours in colour-code order, so `"BGGR"` is the pattern `2 1 1 0` over the planes
    /// red, green, blue.
    pub fn from_letters(rows: u16, cols: u16, letters: &str) -> Self {
        let codes: Vec<u8> = letters.chars().map(letter_code).collect();
        assert_eq!(codes.len(), usize::from(rows) * usize::from(cols));
        let mut plane_colors = codes.clone();
        plane_colors.sort_unstable();
        plane_colors.dedup();
        let pattern = codes
            .iter()
            .map(|c| plane_colors.iter().position(|p| p == c).unwrap_or(0) as u8)
            .collect();
        Self {
            rows,
            cols,
            pattern,
            plane_colors,
            layout: 1,
        }
    }

    /// A 2 by 2 Bayer mosaic: `"RGGB"`, `"BGGR"`, `"GRBG"` or `"GBRG"` (also `"RYYB"`, whose
    /// planes are red, blue and yellow).
    pub fn bayer(order: &str) -> Self {
        Self::from_letters(2, 2, order)
    }

    /// The four phases of a Bayer mosaic.
    pub fn bayer_phases() -> [Self; 4] {
        ["RGGB", "GRBG", "GBRG", "BGGR"].map(Self::bayer)
    }

    /// A Fujifilm X-Trans style 6 by 6 mosaic.
    pub fn xtrans() -> Self {
        Self::from_letters(
            6,
            6,
            "GBGGRG\
             RGRBGB\
             GBGGRG\
             GRGGBG\
             BGBRGR\
             GRGGBG",
        )
    }

    /// A block mosaic: every cell of the 2 by 2 Bayer `order` becomes an `m` by `m` block of the
    /// same colour (Quad Bayer is `m = 2`, Nona `m = 3`, Hexadeca `m = 4`).
    pub fn block_bayer(order: &str, m: u16) -> Self {
        let base: Vec<char> = order.chars().collect();
        let mut letters = String::new();
        for y in 0..2 * m {
            for x in 0..2 * m {
                letters.push(base[usize::from((y / m) * 2 + x / m)]);
            }
        }
        Self::from_letters(2 * m, 2 * m, &letters)
    }

    /// Quad Bayer (2 by 2 blocks, 4 by 4 repeat).
    pub fn quad_bayer() -> Self {
        Self::block_bayer("RGGB", 2)
    }

    /// A four-colour 2 by 2 mosaic with red, green, blue and an emerald stand-in (cyan, the
    /// closest colour the plane codes have), the RGBE of Sony's DSC-F828.
    pub fn rgbe() -> Self {
        Self::from_letters(2, 2, "RGBC")
    }

    /// A cyan, yellow, green, magenta 2 by 2 mosaic.
    pub fn cygm() -> Self {
        Self::from_letters(2, 2, "CYGM")
    }

    /// A red, green, blue, white 2 by 2 mosaic.
    pub fn rgbw() -> Self {
        Self::from_letters(2, 2, "RGBW")
    }

    /// The same cells with `CFALayout` `code` (2 to 9 are the staggered layouts).
    pub fn with_layout(mut self, code: u8) -> Self {
        self.layout = code;
        self
    }

    /// A one-plane mosaic (a monochrome sensor written as a CFA).
    pub fn single(rows: u16, cols: u16) -> Self {
        Self {
            rows,
            cols,
            pattern: vec![0; usize::from(rows) * usize::from(cols)],
            plane_colors: vec![1],
            layout: 1,
        }
    }

    /// The number of planes.
    pub fn planes(&self) -> usize {
        self.plane_colors.len()
    }

    /// The plane of pixel `(x, y)` of the stored image.
    pub fn plane_at(&self, x: u32, y: u32) -> u8 {
        let (r, c) = (u32::from(self.rows), u32::from(self.cols));
        self.pattern[((y % r) * c + (x % c)) as usize]
    }
}

/// The shape of the raw image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DngShape {
    /// `PhotometricInterpretation` 32803: one sample per pixel under a mosaic.
    Cfa(DngCfa),
    /// `PhotometricInterpretation` 34892: `colors.len()` samples per pixel (1 to 4), already
    /// demosaiced; `colors` are the `CFAPlaneColor` codes (written when they are not 0, 1, 2).
    Linear {
        /// The colour code of each plane.
        colors: Vec<u8>,
    },
    /// `PhotometricInterpretation` 1 (`BlackIsZero`): a monochrome raw with `WhiteLevel`.
    Gray,
}

impl DngShape {
    /// Samples per pixel.
    pub fn samples_per_pixel(&self) -> usize {
        match self {
            Self::Cfa(_) | Self::Gray => 1,
            Self::Linear { colors } => colors.len(),
        }
    }

    /// The number of colour planes `N`.
    pub fn planes(&self) -> usize {
        match self {
            Self::Cfa(cfa) => cfa.planes(),
            Self::Gray => 1,
            Self::Linear { colors } => colors.len(),
        }
    }

    fn photometric(&self) -> u16 {
        match self {
            Self::Cfa(_) => 32_803,
            Self::Linear { .. } => 34_892,
            Self::Gray => 1,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Compression
// ---------------------------------------------------------------------------------------------

/// How the components of a lossless JPEG stream are laid over a chunk of a mosaic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LjpegComponents {
    /// One component per sample of a pixel: one for a mosaic, `SamplesPerPixel` for LinearRaw.
    PerSample,
    /// 2 or 4 components holding horizontally adjacent mosaic samples (a frame 2 or 4 times
    /// narrower than the chunk).
    Columns(usize),
    /// 4 components in the quad layout: a frame half as wide and half as high as the chunk,
    /// component `c` of frame pixel `(j, i)` is chunk sample `(2j + (c & 1), 2i + (c >> 1))`.
    Quad,
}

/// What a [`ChunkEncoder`] is asked to compress: one strip or tile, as sample values.
#[derive(Clone, Debug)]
pub struct ChunkPixels {
    /// Width in pixels.
    pub width: usize,
    /// Rows stored.
    pub height: usize,
    /// Samples per pixel in this chunk (1 for a planar chunk).
    pub samples_per_pixel: usize,
    /// Bits per sample.
    pub bits: u16,
    /// `width * height * samples_per_pixel` values, row by row, interleaved by pixel, after
    /// `RowInterleaveFactor`.
    pub samples: Vec<f64>,
}

/// A caller-supplied compressor of one chunk (lossy JPEG, JPEG XL): the compression code goes in
/// [`DngCodec::Encoded`].
pub type ChunkEncoder = Arc<dyn Fn(&ChunkPixels) -> Vec<u8> + Send + Sync>;

/// The compression of the raw image.
#[derive(Clone)]
pub enum DngCodec {
    /// Compression 1.
    Uncompressed,
    /// Compression 7, lossless JPEG (T.81 process 14) with the given predictor and component
    /// layout.
    Ljpeg {
        /// Predictor 1 to 7.
        predictor: u8,
        /// How the components cover the chunk.
        components: LjpegComponents,
    },
    /// Compression 8, Deflate (zlib) with this `Predictor` (1, 2, 3 or 34892 to 34895).
    Deflate {
        /// The `Predictor` tag value (1 writes no tag).
        predictor: u16,
    },
    /// Any other compression: `compression` is the tag value and `encoder` makes each chunk.
    Encoded {
        /// The `Compression` tag value (34892 for lossy JPEG, 52546 for JPEG XL).
        compression: u16,
        /// The compressor.
        encoder: ChunkEncoder,
    },
}

impl std::fmt::Debug for DngCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Uncompressed => write!(f, "Uncompressed"),
            Self::Ljpeg {
                predictor,
                components,
            } => write!(f, "Ljpeg(p{predictor}, {components:?})"),
            Self::Deflate { predictor } => write!(f, "Deflate(predictor {predictor})"),
            Self::Encoded { compression, .. } => write!(f, "Encoded({compression})"),
        }
    }
}

impl DngCodec {
    fn compression(&self) -> u16 {
        match self {
            Self::Uncompressed => 1,
            Self::Ljpeg { .. } => 7,
            Self::Deflate { .. } => 8,
            Self::Encoded { compression, .. } => *compression,
        }
    }
}

/// How the chunks are cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DngStorage {
    /// Strips of this many rows (the last may be shorter).
    Strips {
        /// `RowsPerStrip`.
        rows: u32,
    },
    /// Tiles of this size (edge tiles are padded to the full size).
    Tiles {
        /// `TileWidth`.
        width: u32,
        /// `TileLength`.
        length: u32,
    },
}

// ---------------------------------------------------------------------------------------------
// Colour tags
// ---------------------------------------------------------------------------------------------

/// The colour tags of IFD0.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DngColour {
    /// `ColorMatrix1` and `2` (`3 * N` values each).
    pub color_matrix: [Option<Vec<f64>>; 2],
    /// `CalibrationIlluminant1` and `2` (EXIF light-source codes).
    pub illuminant: [Option<u16>; 2],
    /// `CameraCalibration1` and `2` (`N * N` values).
    pub camera_calibration: [Option<Vec<f64>>; 2],
    /// `ForwardMatrix1` and `2` (`3 * N` values).
    pub forward_matrix: [Option<Vec<f64>>; 2],
    /// `AnalogBalance` (`N` values).
    pub analog_balance: Option<Vec<f64>>,
    /// `AsShotNeutral` (`N` values).
    pub as_shot_neutral: Option<Vec<f64>>,
    /// `AsShotWhiteXY`.
    pub as_shot_white_xy: Option<[f64; 2]>,
    /// `BaselineExposure` in stops.
    pub baseline_exposure: Option<f64>,
    /// `NoiseProfile` (pairs).
    pub noise_profile: Option<Vec<f64>>,
}

impl DngColour {
    /// A plausible set for `planes` colour planes: `ColorMatrix1` and `2` for D65 and illuminant A,
    /// a neutral. The numbers are made up (a smooth matrix), not any camera's.
    pub fn standard(planes: usize) -> Self {
        let matrix = |k: f64| -> Vec<f64> {
            (0..3 * planes)
                .map(|i| if i % (planes + 1) == 0 { 1.0 } else { 0.1 * k })
                .collect()
        };
        Self {
            color_matrix: [Some(matrix(1.0)), Some(matrix(1.5))],
            illuminant: [Some(21), Some(17)],
            as_shot_neutral: Some((0..planes).map(|i| 0.5 + 0.1 * i as f64).collect()),
            baseline_exposure: Some(0.25),
            ..Self::default()
        }
    }

    /// Every tag the builder writes, for `planes` planes.
    pub fn full(planes: usize) -> Self {
        let n = planes;
        let series = |len: usize, a: f64| -> Vec<f64> {
            (0..len).map(|i| a + 0.01 * (i as f64 + 1.0)).collect()
        };
        Self {
            color_matrix: [Some(series(3 * n, 0.5)), Some(series(3 * n, 0.6))],
            illuminant: [Some(21), Some(17)],
            camera_calibration: [Some(series(n * n, 0.9)), Some(series(n * n, 1.0))],
            forward_matrix: [Some(series(3 * n, 0.3)), Some(series(3 * n, 0.4))],
            analog_balance: Some(series(n, 0.95)),
            as_shot_neutral: Some(series(n, 0.4)),
            as_shot_white_xy: Some([0.3127, 0.329]),
            baseline_exposure: Some(-0.5),
            noise_profile: Some((0..2 * n).map(|i| 1e-4 * (i as f64 + 1.0)).collect()),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Opcodes
// ---------------------------------------------------------------------------------------------

/// The area an opcode acts on (the specification's `AreaSpec`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AreaSpec {
    /// Top row.
    pub top: u32,
    /// Left column.
    pub left: u32,
    /// Bottom row (exclusive).
    pub bottom: u32,
    /// Right column (exclusive).
    pub right: u32,
    /// First plane.
    pub plane: u32,
    /// Number of planes.
    pub planes: u32,
    /// Row pitch.
    pub row_pitch: u32,
    /// Column pitch.
    pub col_pitch: u32,
}

impl AreaSpec {
    /// A whole `width` by `height` image, all `planes` planes, every pixel.
    pub fn whole(width: u32, height: u32, planes: u32) -> Self {
        Self {
            top: 0,
            left: 0,
            bottom: height,
            right: width,
            plane: 0,
            planes,
            row_pitch: 1,
            col_pitch: 1,
        }
    }

    fn write(&self, out: &mut Vec<u8>) {
        for v in [
            self.top,
            self.left,
            self.bottom,
            self.right,
            self.plane,
            self.planes,
            self.row_pitch,
            self.col_pitch,
        ] {
            out.extend_from_slice(&v.to_be_bytes());
        }
    }
}

/// One opcode of an opcode list (DNG specification chapter 7), with the payload layout of the
/// specification. The lists are big-endian whatever the byte order of the file is.
#[derive(Clone, Debug, PartialEq)]
pub enum Opcode {
    /// ID 1, `WarpRectilinear`: per plane `kr0 kr1 kr2 kr3 kt0 kt1`, then the centre.
    WarpRectilinear {
        /// Coefficients of each plane.
        planes: Vec<[f64; 6]>,
        /// Optical centre, normalised.
        center: [f64; 2],
    },
    /// ID 2, `WarpFisheye`: per plane `k0 k1 k2 k3`, then the centre.
    WarpFisheye {
        /// Coefficients of each plane.
        planes: Vec<[f64; 4]>,
        /// Optical centre, normalised.
        center: [f64; 2],
    },
    /// ID 3, `FixVignetteRadial`: `k0 .. k4` and the centre.
    FixVignetteRadial {
        /// The five coefficients.
        k: [f64; 5],
        /// Optical centre, normalised.
        center: [f64; 2],
    },
    /// ID 4, `FixBadPixelsConstant`.
    FixBadPixelsConstant {
        /// The value of a bad pixel.
        constant: u32,
        /// Bayer phase of the top-left pixel (0 to 3).
        bayer_phase: u32,
    },
    /// ID 5, `FixBadPixelsList`.
    FixBadPixelsList {
        /// Bayer phase of the top-left pixel.
        bayer_phase: u32,
        /// Bad pixels as `(row, column)`.
        points: Vec<(u32, u32)>,
        /// Bad rectangles as `[top, left, bottom, right]`.
        rects: Vec<[u32; 4]>,
    },
    /// ID 6, `TrimBounds`.
    TrimBounds {
        /// `[top, left, bottom, right]`.
        bounds: [u32; 4],
    },
    /// ID 7, `MapTable`.
    MapTable {
        /// The area.
        area: AreaSpec,
        /// The table.
        table: Vec<u16>,
    },
    /// ID 8, `MapPolynomial`.
    MapPolynomial {
        /// The area.
        area: AreaSpec,
        /// Coefficients, lowest degree first.
        coefficients: Vec<f64>,
    },
    /// ID 9, `GainMap`.
    GainMap {
        /// The area.
        area: AreaSpec,
        /// Map points down and across.
        points: [u32; 2],
        /// Spacing between points, relative to the area.
        spacing: [f64; 2],
        /// Origin of the first point, relative to the area.
        origin: [f64; 2],
        /// Planes of the map.
        map_planes: u32,
        /// `points[0] * points[1] * map_planes` gains.
        gains: Vec<f32>,
    },
    /// ID 10, `DeltaPerRow`.
    DeltaPerRow {
        /// The area.
        area: AreaSpec,
        /// One delta per row of the area (by the row pitch).
        deltas: Vec<f32>,
    },
    /// ID 11, `DeltaPerColumn`.
    DeltaPerColumn {
        /// The area.
        area: AreaSpec,
        /// One delta per column of the area.
        deltas: Vec<f32>,
    },
    /// ID 12, `ScalePerRow`.
    ScalePerRow {
        /// The area.
        area: AreaSpec,
        /// One scale per row of the area.
        scales: Vec<f32>,
    },
    /// ID 13, `ScalePerColumn`.
    ScalePerColumn {
        /// The area.
        area: AreaSpec,
        /// One scale per column of the area.
        scales: Vec<f32>,
    },
    /// ID 14, `WarpRectilinear2` (DNG 1.6): per plane 15 radial coefficients, 2 tangential and
    /// the valid radius range, then the centre and the reciprocal flag (confirmed against
    /// `dng_validate`, `docs/38` section 25).
    WarpRectilinear2 {
        /// Parameters of each plane.
        planes: Vec<Warp2Plane>,
        /// Optical centre, normalised.
        center: [f64; 2],
        /// True when the radial model is `r / f(r)` instead of `r * f(r)`.
        reciprocal: bool,
    },
    /// An opcode of any ID with any payload (an unknown ID, a mandatory opcode a reader cannot
    /// apply).
    Raw {
        /// The ID.
        id: u32,
        /// The DNG version that introduced it.
        version: [u8; 4],
        /// The payload.
        data: Vec<u8>,
    },
}

/// The parameters of one plane of a `WarpRectilinear2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Warp2Plane {
    /// `kr0` to `kr14`: the radial factor is `kr0 + kr1 r + kr2 r^2 + ...` (powers of `r`, not of
    /// `r^2` as in `WarpRectilinear`).
    pub radial: [f64; 15],
    /// `kt0` and `kt1`.
    pub tangential: [f64; 2],
    /// The smallest and the largest radius the polynomial is evaluated at (`0 <= min < max <= 1`).
    pub valid_range: [f64; 2],
}

impl Warp2Plane {
    /// A plane with the radial factor `k0 + k1 r` and the full radius range.
    pub fn simple(k0: f64, k1: f64) -> Self {
        let mut radial = [0.0; 15];
        radial[0] = k0;
        radial[1] = k1;
        Self {
            radial,
            tangential: [0.0; 2],
            valid_range: [0.0, 1.0],
        }
    }
}

fn put_f64s(out: &mut Vec<u8>, values: &[f64]) {
    for v in values {
        out.extend_from_slice(&v.to_be_bytes());
    }
}

impl Opcode {
    /// The opcode ID.
    pub fn id(&self) -> u32 {
        match self {
            Self::WarpRectilinear { .. } => 1,
            Self::WarpFisheye { .. } => 2,
            Self::FixVignetteRadial { .. } => 3,
            Self::FixBadPixelsConstant { .. } => 4,
            Self::FixBadPixelsList { .. } => 5,
            Self::TrimBounds { .. } => 6,
            Self::MapTable { .. } => 7,
            Self::MapPolynomial { .. } => 8,
            Self::GainMap { .. } => 9,
            Self::DeltaPerRow { .. } => 10,
            Self::DeltaPerColumn { .. } => 11,
            Self::ScalePerRow { .. } => 12,
            Self::ScalePerColumn { .. } => 13,
            Self::WarpRectilinear2 { .. } => 14,
            Self::Raw { id, .. } => *id,
        }
    }

    /// The DNG version that introduced the opcode.
    pub fn version(&self) -> [u8; 4] {
        match self {
            Self::WarpRectilinear2 { .. } => [1, 6, 0, 0],
            Self::Raw { version, .. } => *version,
            _ => [1, 3, 0, 0],
        }
    }

    /// The payload bytes.
    pub fn data(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            Self::WarpRectilinear { planes, center } => {
                out.extend_from_slice(&(planes.len() as u32).to_be_bytes());
                planes.iter().for_each(|p| put_f64s(&mut out, p));
                put_f64s(&mut out, center);
            }
            Self::WarpFisheye { planes, center } => {
                out.extend_from_slice(&(planes.len() as u32).to_be_bytes());
                planes.iter().for_each(|p| put_f64s(&mut out, p));
                put_f64s(&mut out, center);
            }
            Self::FixVignetteRadial { k, center } => {
                put_f64s(&mut out, k);
                put_f64s(&mut out, center);
            }
            Self::FixBadPixelsConstant {
                constant,
                bayer_phase,
            } => {
                out.extend_from_slice(&constant.to_be_bytes());
                out.extend_from_slice(&bayer_phase.to_be_bytes());
            }
            Self::FixBadPixelsList {
                bayer_phase,
                points,
                rects,
            } => {
                out.extend_from_slice(&bayer_phase.to_be_bytes());
                out.extend_from_slice(&(points.len() as u32).to_be_bytes());
                out.extend_from_slice(&(rects.len() as u32).to_be_bytes());
                for (row, col) in points {
                    out.extend_from_slice(&row.to_be_bytes());
                    out.extend_from_slice(&col.to_be_bytes());
                }
                for rect in rects {
                    rect.iter()
                        .for_each(|v| out.extend_from_slice(&v.to_be_bytes()));
                }
            }
            Self::TrimBounds { bounds } => {
                bounds
                    .iter()
                    .for_each(|v| out.extend_from_slice(&v.to_be_bytes()));
            }
            Self::MapTable { area, table } => {
                area.write(&mut out);
                out.extend_from_slice(&(table.len() as u32).to_be_bytes());
                table
                    .iter()
                    .for_each(|v| out.extend_from_slice(&v.to_be_bytes()));
            }
            Self::MapPolynomial { area, coefficients } => {
                area.write(&mut out);
                out.extend_from_slice(&(coefficients.len().saturating_sub(1) as u32).to_be_bytes());
                put_f64s(&mut out, coefficients);
            }
            Self::GainMap {
                area,
                points,
                spacing,
                origin,
                map_planes,
                gains,
            } => {
                area.write(&mut out);
                out.extend_from_slice(&points[0].to_be_bytes());
                out.extend_from_slice(&points[1].to_be_bytes());
                put_f64s(&mut out, spacing);
                put_f64s(&mut out, origin);
                out.extend_from_slice(&map_planes.to_be_bytes());
                gains
                    .iter()
                    .for_each(|g| out.extend_from_slice(&g.to_be_bytes()));
            }
            Self::DeltaPerRow { area, deltas } | Self::DeltaPerColumn { area, deltas } => {
                area.write(&mut out);
                out.extend_from_slice(&(deltas.len() as u32).to_be_bytes());
                deltas
                    .iter()
                    .for_each(|v| out.extend_from_slice(&v.to_be_bytes()));
            }
            Self::ScalePerRow { area, scales } | Self::ScalePerColumn { area, scales } => {
                area.write(&mut out);
                out.extend_from_slice(&(scales.len() as u32).to_be_bytes());
                scales
                    .iter()
                    .for_each(|v| out.extend_from_slice(&v.to_be_bytes()));
            }
            Self::WarpRectilinear2 {
                planes,
                center,
                reciprocal,
            } => {
                out.extend_from_slice(&(planes.len() as u32).to_be_bytes());
                for p in planes {
                    put_f64s(&mut out, &p.radial);
                    put_f64s(&mut out, &p.tangential);
                    put_f64s(&mut out, &p.valid_range);
                }
                put_f64s(&mut out, center);
                out.extend_from_slice(&u32::from(*reciprocal).to_be_bytes());
            }
            Self::Raw { data, .. } => out.extend_from_slice(data),
        }
        out
    }

    /// One well-formed example of each of the 14 opcodes for an image of `width` by `height` with
    /// `planes` planes (the areas lie inside it).
    pub fn every_kind(width: u32, height: u32, planes: u32) -> Vec<Opcode> {
        let area = AreaSpec::whole(width, height, planes);
        let k6 = |a: f64| [a, 0.01 * a, 0.001, 0.0001, 1e-5, 2e-5];
        vec![
            Self::WarpRectilinear {
                planes: (0..planes).map(|p| k6(1.0 + 0.01 * f64::from(p))).collect(),
                center: [0.5, 0.5],
            },
            Self::WarpFisheye {
                planes: (0..planes)
                    .map(|p| [1.0 + 0.01 * f64::from(p), 0.0, 0.001, 0.0])
                    .collect(),
                center: [0.5, 0.5],
            },
            Self::FixVignetteRadial {
                k: [-0.2, 0.05, 0.0, 0.0, 0.0],
                center: [0.5, 0.5],
            },
            Self::FixBadPixelsConstant {
                constant: 0,
                bayer_phase: 1,
            },
            Self::FixBadPixelsList {
                bayer_phase: 0,
                points: vec![(1, 2), (3, 4)],
                rects: vec![[0, 0, 2.min(height), 2.min(width)]],
            },
            Self::TrimBounds {
                bounds: [0, 0, height, width],
            },
            Self::MapTable {
                area,
                table: (0..16u16).map(|i| i * 4096).collect(),
            },
            Self::MapPolynomial {
                area,
                coefficients: vec![0.0, 1.0, 0.0],
            },
            Self::GainMap {
                area,
                points: [2, 3],
                spacing: [1.0, 0.5],
                origin: [0.0, 0.0],
                map_planes: 1,
                gains: vec![1.0, 1.05, 1.1, 1.1, 1.05, 1.0],
            },
            Self::DeltaPerRow {
                area,
                deltas: vec![0.001; height as usize],
            },
            Self::DeltaPerColumn {
                area,
                deltas: vec![0.002; width as usize],
            },
            Self::ScalePerRow {
                area,
                scales: vec![1.01; height as usize],
            },
            Self::ScalePerColumn {
                area,
                scales: vec![0.99; width as usize],
            },
            Self::WarpRectilinear2 {
                planes: (0..planes)
                    .map(|p| Warp2Plane::simple(1.0 + 0.01 * f64::from(p), 0.01))
                    .collect(),
                center: [0.5, 0.5],
                reciprocal: false,
            },
        ]
    }
}

/// An opcode with its flags (bit 0 optional, bit 1 preview-skip).
#[derive(Clone, Debug, PartialEq)]
pub struct OpcodeEntry {
    /// The opcode.
    pub opcode: Opcode,
    /// The flags word.
    pub flags: u32,
}

/// The bytes of an opcode list: a count, then per opcode its ID, the DNG version, the flags, the
/// byte count and the payload, all big-endian.
pub fn opcode_list_bytes(entries: &[OpcodeEntry]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(entries.len() as u32).to_be_bytes());
    for entry in entries {
        let data = entry.opcode.data();
        out.extend_from_slice(&entry.opcode.id().to_be_bytes());
        out.extend_from_slice(&entry.opcode.version());
        out.extend_from_slice(&entry.flags.to_be_bytes());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(&data);
    }
    out
}

/// One opcode as stored: `(id, version, flags, payload)`.
pub type StoredOpcode = (u32, [u8; 4], u32, Vec<u8>);

/// Splits the bytes of an opcode list into `(id, version, flags, payload)`, or `None` when the
/// counts do not add up (the check that a list is well-formed).
pub fn parse_opcode_list(bytes: &[u8]) -> Option<Vec<StoredOpcode>> {
    let word = |at: usize| -> Option<u32> {
        Some(u32::from_be_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
    };
    let count = word(0)? as usize;
    let mut at = 4;
    let mut out = Vec::new();
    for _ in 0..count {
        let id = word(at)?;
        let version: [u8; 4] = bytes.get(at + 4..at + 8)?.try_into().ok()?;
        let flags = word(at + 8)?;
        let len = word(at + 12)? as usize;
        let data = bytes.get(at + 16..at + 16 + len)?.to_vec();
        out.push((id, version, flags, data));
        at += 16 + len;
    }
    (at == bytes.len()).then_some(out)
}

// ---------------------------------------------------------------------------------------------
// The TIFF writer
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Fmt {
    le: bool,
    big: bool,
}

impl Fmt {
    fn u16(self, v: u16) -> [u8; 2] {
        if self.le {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        }
    }
    fn u32(self, v: u32) -> [u8; 4] {
        if self.le {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        }
    }
    fn u64(self, v: u64) -> [u8; 8] {
        if self.le {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        }
    }
    fn f64(self, v: f64) -> [u8; 8] {
        if self.le {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        }
    }
}

#[derive(Clone, Debug)]
struct Ent {
    tag: u16,
    ty: u16,
    count: u64,
    data: Vec<u8>,
}

impl Ent {
    fn value(fmt: Fmt, tag: u16, value: &TagValue) -> Self {
        match value {
            TagValue::Bytes(b) => Self::bytes(tag, b),
            TagValue::Ascii(s) => Self::ascii(tag, s),
            TagValue::Short(v) => Self::short(fmt, tag, v),
            TagValue::Long(v) => Self::long(fmt, tag, v),
            TagValue::Rational(v) => Self::rational(fmt, tag, v),
            TagValue::SRational(v) => Self::srational(fmt, tag, v),
            TagValue::Double(v) => Self::double(fmt, tag, v),
        }
    }
    fn bytes(tag: u16, b: &[u8]) -> Self {
        Self {
            tag,
            ty: ty::BYTE,
            count: b.len() as u64,
            data: b.to_vec(),
        }
    }
    fn ascii(tag: u16, s: &str) -> Self {
        let mut data = s.as_bytes().to_vec();
        data.push(0);
        Self {
            tag,
            ty: ty::ASCII,
            count: data.len() as u64,
            data,
        }
    }
    fn short(fmt: Fmt, tag: u16, v: &[u16]) -> Self {
        Self {
            tag,
            ty: ty::SHORT,
            count: v.len() as u64,
            data: v.iter().flat_map(|x| fmt.u16(*x)).collect(),
        }
    }
    fn long(fmt: Fmt, tag: u16, v: &[u32]) -> Self {
        Self {
            tag,
            ty: ty::LONG,
            count: v.len() as u64,
            data: v.iter().flat_map(|x| fmt.u32(*x)).collect(),
        }
    }
    /// Offsets and byte counts: LONG8 in a BigTIFF, LONG otherwise.
    fn wide(fmt: Fmt, tag: u16, v: &[u64]) -> Self {
        if fmt.big {
            Self {
                tag,
                ty: ty::LONG8,
                count: v.len() as u64,
                data: v.iter().flat_map(|x| fmt.u64(*x)).collect(),
            }
        } else {
            Self {
                tag,
                ty: ty::LONG,
                count: v.len() as u64,
                data: v.iter().flat_map(|x| fmt.u32(*x as u32)).collect(),
            }
        }
    }
    fn rational(fmt: Fmt, tag: u16, v: &[(u32, u32)]) -> Self {
        Self {
            tag,
            ty: ty::RATIONAL,
            count: v.len() as u64,
            data: v
                .iter()
                .flat_map(|(n, d)| [fmt.u32(*n), fmt.u32(*d)].concat())
                .collect(),
        }
    }
    fn srational(fmt: Fmt, tag: u16, v: &[f64]) -> Self {
        Self {
            tag,
            ty: ty::SRATIONAL,
            count: v.len() as u64,
            data: v
                .iter()
                .flat_map(|x| {
                    [
                        fmt.u32((x * 10_000.0).round() as i32 as u32),
                        fmt.u32(10_000),
                    ]
                    .concat()
                })
                .collect(),
        }
    }
    fn double(fmt: Fmt, tag: u16, v: &[f64]) -> Self {
        Self {
            tag,
            ty: ty::DOUBLE,
            count: v.len() as u64,
            data: v.iter().flat_map(|x| fmt.f64(*x)).collect(),
        }
    }
    /// Non-negative numbers that are whole as `LONG` (`SHORT` when they fit), others as
    /// `RATIONAL` with the denominator 65,536.
    fn number(fmt: Fmt, tag: u16, v: &[f64]) -> Self {
        if v.iter()
            .all(|x| x.fract() == 0.0 && *x >= 0.0 && *x <= f64::from(u32::MAX))
        {
            if v.iter().all(|x| *x <= f64::from(u16::MAX)) {
                Self::short(fmt, tag, &v.iter().map(|x| *x as u16).collect::<Vec<_>>())
            } else {
                Self::long(fmt, tag, &v.iter().map(|x| *x as u32).collect::<Vec<_>>())
            }
        } else {
            Self::rational(
                fmt,
                tag,
                &v.iter()
                    .map(|x| ((x.max(0.0) * 65_536.0).round() as u32, 65_536))
                    .collect::<Vec<_>>(),
            )
        }
    }
}

struct File {
    fmt: Fmt,
    buf: Vec<u8>,
}

impl File {
    fn new(fmt: Fmt) -> Self {
        let mut buf = Vec::new();
        buf.extend(if fmt.le { b"II" } else { b"MM" });
        if fmt.big {
            buf.extend(fmt.u16(43));
            buf.extend(fmt.u16(8));
            buf.extend(fmt.u16(0));
            buf.extend(fmt.u64(0));
        } else {
            buf.extend(fmt.u16(42));
            buf.extend(fmt.u32(0));
        }
        Self { fmt, buf }
    }

    fn align(&mut self) {
        if self.buf.len() % 2 == 1 {
            self.buf.push(0);
        }
    }

    fn blob(&mut self, data: &[u8]) -> u64 {
        self.align();
        let at = self.buf.len() as u64;
        self.buf.extend_from_slice(data);
        at
    }

    fn ifd(&mut self, mut entries: Vec<Ent>) -> u64 {
        entries.sort_by_key(|e| e.tag);
        let fmt = self.fmt;
        let inline = if fmt.big { 8 } else { 4 };
        let mut cells: Vec<Vec<u8>> = Vec::new();
        for e in &entries {
            if e.data.len() > inline {
                let at = self.blob(&e.data);
                cells.push(if fmt.big {
                    fmt.u64(at).to_vec()
                } else {
                    fmt.u32(at as u32).to_vec()
                });
            } else {
                let mut cell = e.data.clone();
                cell.resize(inline, 0);
                cells.push(cell);
            }
        }
        self.align();
        let start = self.buf.len() as u64;
        if fmt.big {
            self.buf.extend(fmt.u64(entries.len() as u64));
        } else {
            self.buf.extend(fmt.u16(entries.len() as u16));
        }
        for (e, cell) in entries.iter().zip(cells) {
            self.buf.extend(fmt.u16(e.tag));
            self.buf.extend(fmt.u16(e.ty));
            if fmt.big {
                self.buf.extend(fmt.u64(e.count));
            } else {
                self.buf.extend(fmt.u32(e.count as u32));
            }
            self.buf.extend(cell);
        }
        // The next-IFD offset.
        self.buf.extend(if fmt.big {
            fmt.u64(0).to_vec()
        } else {
            fmt.u32(0).to_vec()
        });
        start
    }

    fn finish(mut self, first: u64) -> Vec<u8> {
        if self.fmt.big {
            let b = self.fmt.u64(first);
            self.buf[8..16].copy_from_slice(&b);
        } else {
            let b = self.fmt.u32(first as u32);
            self.buf[4..8].copy_from_slice(&b);
        }
        self.buf
    }
}

// ---------------------------------------------------------------------------------------------
// Sample formats
// ---------------------------------------------------------------------------------------------

/// A 24-bit float (sign, 7 exponent bits with bias 63, 16 mantissa bits) from an `f32`, the
/// mantissa truncated; zero and values below the smallest normal number are zero, values above the
/// largest are clamped.
fn f24_bits(v: f32) -> u32 {
    let b = v.to_bits();
    let sign = b >> 31;
    let exp = ((b >> 23) & 0xFF) as i32;
    let mant = (b & 0x7F_FFFF) >> 7;
    if !v.is_finite() {
        return (sign << 23) | (126 << 16) | 0xFFFF;
    }
    let e = exp - 127 + 63;
    if exp == 0 || e <= 0 {
        return sign << 23;
    }
    if e > 126 {
        return (sign << 23) | (126 << 16) | 0xFFFF;
    }
    (sign << 23) | ((e as u32) << 16) | mant
}

fn f24_value(bits: u32) -> f32 {
    let sign = (bits >> 23) & 1;
    let e = ((bits >> 16) & 0x7F) as i32;
    let mant = bits & 0xFFFF;
    if e == 0 {
        return f32::from_bits(sign << 31);
    }
    f32::from_bits((sign << 31) | (((e - 63 + 127) as u32) << 23) | (mant << 7))
}

/// The stored bit pattern of a floating-point value.
fn float_pattern(bits: u16, v: f64) -> u32 {
    match bits {
        16 => u32::from(half::f16::from_f64(v).to_bits()),
        24 => f24_bits(v as f32),
        _ => (v as f32).to_bits(),
    }
}

/// The value a stored floating-point bit pattern stands for.
fn float_of_pattern(bits: u16, pattern: u32) -> f64 {
    match bits {
        16 => half::f16::from_bits(pattern as u16).to_f64(),
        24 => f64::from(f24_value(pattern)),
        _ => f64::from(f32::from_bits(pattern)),
    }
}

/// A sample value after the round trip through its stored format.
fn quantize(bits: u16, float: bool, v: f64) -> f64 {
    if float {
        float_of_pattern(bits, float_pattern(bits, v))
    } else {
        let mask = if bits >= 32 {
            u64::MAX >> 32
        } else {
            (1u64 << bits) - 1
        };
        ((v.max(0.0) as u64) & mask) as f64
    }
}

/// What a reader must give back for a file ([`DngBuilder::truth`]).
#[derive(Clone, Debug, PartialEq)]
pub struct DngTruth {
    /// Width of the stored image.
    pub width: u32,
    /// Height of the stored image.
    pub height: u32,
    /// Samples per pixel.
    pub samples_per_pixel: usize,
    /// The 16-bit samples of a file of integers of 16 bits or fewer (after the
    /// `LinearizationTable`), `width * height * samples_per_pixel`, row by row, interleaved by
    /// pixel. Empty when [`wide`](Self::wide).
    pub codes: Vec<u16>,
    /// The samples of a floating-point file or one of integers of more than 16 bits, in file
    /// units, as `f32` (the rounding of the value the builder wrote; exact for fp16, fp24,
    /// fp32 and integers up to 24 bits). Empty unless [`wide`](Self::wide).
    pub values: Vec<f32>,
    /// Whether the samples are kept as `f32` (floating point or wider than 16 bits).
    pub wide: bool,
}

// ---------------------------------------------------------------------------------------------
// The builder
// ---------------------------------------------------------------------------------------------

/// Writes a synthetic DNG. See the module documentation.
#[derive(Clone, Debug)]
pub struct DngBuilder {
    /// Width of the stored image.
    pub width: u32,
    /// Height of the stored image.
    pub height: u32,
    /// The mosaic or the planes.
    pub shape: DngShape,
    /// Bits per sample.
    pub bits: u16,
    /// Floating-point samples (`SampleFormat` 3).
    pub float: bool,
    /// The compression.
    pub codec: DngCodec,
    /// Strips or tiles.
    pub storage: DngStorage,
    /// `PlanarConfiguration` 2 (LinearRaw with more than one plane, or a mosaic with several
    /// samples per pixel).
    pub planar: bool,
    /// Samples per pixel of a mosaic (1 is the specification's; Fujifilm Super CCD files have 2).
    pub cfa_samples: usize,
    /// Write floating-point samples in the byte order opposite to the header's (uncompressed
    /// and Deflate without the floating-point predictor).
    pub float_order_opposite: bool,
    /// `RowInterleaveFactor` (1 writes no tag).
    pub row_interleave: u32,
    /// `FillOrder` 2: the bits of each byte stored in reverse (uncompressed only).
    pub fill_reversed: bool,
    /// `SubTileBlockSize` (a tag is written only when it is not 1 by 1).
    pub sub_tile_block: [u32; 2],
    /// Classic TIFF is false, BigTIFF true.
    pub big_tiff: bool,
    /// Little endian (`II`) when true.
    pub little_endian: bool,
    /// Put the raw IFD in a SubIFD of IFD0.
    pub in_sub_ifd: bool,
    /// With a SubIFD: put a small RGB preview (`NewSubFileType` 1) before the raw IFD.
    pub preview_decoy: bool,
    /// `Make`.
    pub make: String,
    /// `Model`.
    pub model: String,
    /// `UniqueCameraModel`.
    pub unique_camera_model: Option<String>,
    /// `ProfileName`.
    pub profile_name: Option<String>,
    /// `Software`.
    pub software: Option<String>,
    /// `Orientation`.
    pub orientation: Option<u16>,
    /// `DNGVersion`.
    pub dng_version: [u8; 4],
    /// `DNGBackwardVersion`.
    pub dng_backward_version: [u8; 4],
    /// The colour tags; `None` writes no colour information at all.
    pub colour: Option<DngColour>,
    /// `BlackLevelRepeatDim` (rows, columns).
    pub black_repeat: [u16; 2],
    /// `BlackLevel` (`rows * cols * planes` values for LinearRaw, `rows * cols` for a mosaic);
    /// empty writes no tag.
    pub black: Vec<f64>,
    /// `BlackLevelDeltaH` (one per column of the active area); empty writes no tag.
    pub black_delta_h: Vec<f64>,
    /// `BlackLevelDeltaV` (one per row of the active area); empty writes no tag.
    pub black_delta_v: Vec<f64>,
    /// `WhiteLevel` (one value or one per plane); `None` writes no tag.
    pub white: Option<Vec<f64>>,
    /// `LinearizationTable` (integers of 16 bits or fewer).
    pub linearization: Option<Vec<u16>>,
    /// `ActiveArea` as `[top, left, bottom, right]`.
    pub active_area: Option<[u32; 4]>,
    /// `DefaultCropOrigin` and `DefaultCropSize`.
    pub default_crop: Option<([u32; 2], [u32; 2])>,
    /// `DefaultScale`.
    pub default_scale: Option<[f64; 2]>,
    /// The three opcode lists.
    pub opcodes: [Vec<OpcodeEntry>; 3],
    /// Bytes written as a whole opcode list in place of the entries of `opcodes` (damaged lists).
    pub raw_opcode_lists: [Option<Vec<u8>>; 3],
    /// `DNGPrivateData`.
    pub private_data: Option<Vec<u8>>,
    /// The sample values, `width * height * samples_per_pixel`, row by row, interleaved by pixel
    /// (generated from the seed when `None`).
    pub samples: Option<Vec<f64>>,
    /// The seed of the generated samples.
    pub seed: u64,
    /// Tags added to (or replacing the same tag in) the raw IFD.
    pub raw_tags: Vec<(u16, TagValue)>,
    /// Tags added to (or replacing) IFD0.
    pub root_tags: Vec<(u16, TagValue)>,
    /// Tags removed from the raw IFD.
    pub removed_raw_tags: Vec<u16>,
}

impl DngBuilder {
    fn new(width: u32, height: u32, shape: DngShape) -> Self {
        let planes = shape.planes();
        Self {
            width,
            height,
            shape,
            bits: 16,
            float: false,
            codec: DngCodec::Uncompressed,
            storage: DngStorage::Strips { rows: height },
            planar: false,
            cfa_samples: 1,
            float_order_opposite: false,
            row_interleave: 1,
            fill_reversed: false,
            sub_tile_block: [1, 1],
            big_tiff: false,
            little_endian: true,
            in_sub_ifd: false,
            preview_decoy: false,
            make: "TestMake".into(),
            model: "TestModel".into(),
            unique_camera_model: None,
            profile_name: None,
            software: None,
            orientation: None,
            dng_version: [1, 4, 0, 0],
            dng_backward_version: [1, 1, 0, 0],
            colour: (planes > 1).then(|| DngColour::standard(planes)),
            black_repeat: [1, 1],
            black: Vec::new(),
            black_delta_h: Vec::new(),
            black_delta_v: Vec::new(),
            white: None,
            linearization: None,
            active_area: None,
            default_crop: None,
            default_scale: None,
            opcodes: [Vec::new(), Vec::new(), Vec::new()],
            raw_opcode_lists: [None, None, None],
            private_data: None,
            samples: None,
            seed: 1,
            raw_tags: Vec::new(),
            root_tags: Vec::new(),
            removed_raw_tags: Vec::new(),
        }
    }

    /// A mosaic of `width` by `height` samples.
    pub fn cfa(width: u32, height: u32, cfa: DngCfa) -> Self {
        Self::new(width, height, DngShape::Cfa(cfa))
    }

    /// LinearRaw with `planes` (1 to 4) colour planes; three planes are red, green, blue, one is
    /// grey, two and four get the colours red, green, blue, cyan in order.
    pub fn linear(width: u32, height: u32, planes: usize) -> Self {
        Self::new(
            width,
            height,
            DngShape::Linear {
                colors: [0u8, 1, 2, 3][..planes.clamp(1, 4)].to_vec(),
            },
        )
    }

    /// A grey `BlackIsZero` monochrome raw.
    pub fn gray(width: u32, height: u32) -> Self {
        let mut b = Self::new(width, height, DngShape::Gray);
        b.white = Some(vec![f64::from((1u32 << 16) - 1)]);
        b
    }

    /// A Sony body's file: `Make` "SONY" and this `Model`.
    pub fn sony(mut self, model: &str) -> Self {
        self.make = "SONY".into();
        self.model = model.into();
        self
    }

    /// Our own export: `UniqueCameraModel` "Yellowmoon AWG4".
    pub fn own_export(mut self) -> Self {
        self.unique_camera_model = Some("Yellowmoon AWG4".into());
        self
    }

    /// Bits per sample and the sample format.
    pub fn sample_type(mut self, bits: u16, float: bool) -> Self {
        self.bits = bits;
        self.float = float;
        self
    }

    /// The compression.
    pub fn codec(mut self, codec: DngCodec) -> Self {
        self.codec = codec;
        self
    }

    /// Tiles of this size.
    pub fn tiles(mut self, width: u32, length: u32) -> Self {
        self.storage = DngStorage::Tiles { width, length };
        self
    }

    /// Strips of this many rows.
    pub fn strips(mut self, rows: u32) -> Self {
        self.storage = DngStorage::Strips { rows };
        self
    }

    /// BigTIFF or classic, and the byte order.
    pub fn container(mut self, big_tiff: bool, little_endian: bool) -> Self {
        self.big_tiff = big_tiff;
        self.little_endian = little_endian;
        self
    }

    /// A mosaic with `n` samples per pixel.
    pub fn cfa_samples(mut self, n: usize) -> Self {
        self.cfa_samples = n;
        self
    }

    /// Writes the floating-point samples in the byte order opposite to the header's.
    pub fn float_order_opposite(mut self, yes: bool) -> Self {
        self.float_order_opposite = yes;
        self
    }

    /// `PlanarConfiguration` 2.
    pub fn planar(mut self, yes: bool) -> Self {
        self.planar = yes;
        self
    }

    /// The sample values, `width * height * samples_per_pixel` of them.
    pub fn samples(mut self, values: Vec<f64>) -> Self {
        self.samples = Some(values);
        self
    }

    /// The seed of the generated samples.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// The colour tags (`None` writes no colour information).
    pub fn colour(mut self, colour: Option<DngColour>) -> Self {
        self.colour = colour;
        self
    }

    /// `BlackLevel` with its repeat.
    pub fn black_level(mut self, repeat: [u16; 2], values: Vec<f64>) -> Self {
        self.black_repeat = repeat;
        self.black = values;
        self
    }

    /// `WhiteLevel`, one value per plane or a single value.
    pub fn white_level(mut self, values: Vec<f64>) -> Self {
        self.white = Some(values);
        self
    }

    /// `ActiveArea` as `[top, left, bottom, right]`.
    pub fn active_area(mut self, area: [u32; 4]) -> Self {
        self.active_area = Some(area);
        self
    }

    /// The opcodes of list `list` (1 to 3), each with flags 0.
    pub fn opcodes(mut self, list: usize, opcodes: Vec<Opcode>) -> Self {
        self.opcodes[list - 1] = opcodes
            .into_iter()
            .map(|opcode| OpcodeEntry { opcode, flags: 0 })
            .collect();
        self
    }

    /// Writes `bytes` as the whole of opcode list `list` (1 to 3), as they are: a list the reader
    /// has to refuse.
    pub fn with_raw_opcode_bytes(mut self, list: usize, bytes: Vec<u8>) -> Self {
        self.raw_opcode_lists[list - 1] = Some(bytes);
        self
    }

    /// Sets `DNGPrivateData` to the Adobe block with a Sony maker note: `Adobe\0`, then the
    /// sub-block `MakN` holding the byte-order mark `II`, the original offset (big-endian, as the
    /// converter writes it) and the maker note of `arw`, written as if it had sat at
    /// `original_offset` in the ARW. `extra` adds more sub-blocks (for example `SR2 `).
    pub fn maker_note_block(
        mut self,
        arw: &ArwBuilder,
        original_offset: u32,
        extra: &[([u8; 4], Vec<u8>)],
    ) -> Self {
        let note = arw.maker_note_bytes(original_offset as usize);
        let mut makn = b"II".to_vec();
        makn.extend_from_slice(&original_offset.to_be_bytes());
        makn.extend_from_slice(&note);
        let mut block = b"Adobe\0".to_vec();
        for (name, data) in
            std::iter::once((b"MakN", &makn)).chain(extra.iter().map(|(n, d)| (n, d)))
        {
            block.extend_from_slice(name);
            block.extend_from_slice(&(data.len() as u32).to_be_bytes());
            block.extend_from_slice(data);
        }
        self.private_data = Some(block);
        self
    }

    /// Adds or replaces a tag of the raw IFD.
    pub fn raw_tag(mut self, tag: u16, value: TagValue) -> Self {
        self.raw_tags.retain(|(t, _)| *t != tag);
        self.raw_tags.push((tag, value));
        self
    }

    /// Adds or replaces a tag of IFD0.
    pub fn root_tag(mut self, tag: u16, value: TagValue) -> Self {
        self.root_tags.retain(|(t, _)| *t != tag);
        self.root_tags.push((tag, value));
        self
    }

    /// Leaves a tag out of the raw IFD.
    pub fn remove_raw_tag(mut self, tag: u16) -> Self {
        self.removed_raw_tags.push(tag);
        self
    }

    fn fmt(&self) -> Fmt {
        Fmt {
            le: self.little_endian,
            big: self.big_tiff,
        }
    }

    /// Samples per pixel of the image.
    pub fn samples_per_pixel(&self) -> usize {
        match self.shape {
            DngShape::Cfa(_) => self.cfa_samples.max(1),
            _ => self.shape.samples_per_pixel(),
        }
    }

    /// The sample values as they are stored: the given or generated ones, quantised to the stored
    /// format (integers masked to the bit depth, floats rounded to 16, 24 or 32 bits).
    pub fn stored_samples(&self) -> Vec<f64> {
        let n = self.width as usize * self.height as usize * self.samples_per_pixel();
        match &self.samples {
            Some(v) => {
                assert_eq!(v.len(), n, "the samples do not fill the image");
                v.iter()
                    .map(|x| quantize(self.bits, self.float, *x))
                    .collect()
            }
            None => self.generate(n),
        }
    }

    /// A smooth gradient with a little noise, scaled to the sample type: integers fill the bit
    /// depth, floats go from 0 to a little under 1.5 times the white level.
    fn generate(&self, n: usize) -> Vec<f64> {
        let mut rng = SplitMix64(self.seed);
        let spp = self.samples_per_pixel();
        let w = self.width as usize;
        let top = if self.float {
            1.5 * self.white_value(0)
        } else {
            ((1u64 << self.bits.min(32)) - 1) as f64
        };
        (0..n)
            .map(|i| {
                let (pixel, c) = (i / spp, i % spp);
                let (x, y) = (pixel % w, pixel / w);
                let base = ((x * 5 + y * 3 + c * 11) % 97) as f64 / 97.0;
                let noise = rng.below(1000) as f64 / 40_000.0;
                let v = (base * 0.9 + noise) * top;
                quantize(
                    self.bits,
                    self.float,
                    if self.float { v } else { v.floor() },
                )
            })
            .collect()
    }

    /// The white level of plane `p` as the file states it, or the default of a file without the
    /// tag (1.0 for floats, `2^bits - 1` for integers, 65,535 with a table).
    fn white_value(&self, p: usize) -> f64 {
        match &self.white {
            Some(w) => *w.get(p).or_else(|| w.first()).unwrap_or(&1.0),
            None if self.float => 1.0,
            None if self.linearization.is_some() => 65_535.0,
            None => ((1u64 << self.bits.min(32)) - 1) as f64,
        }
    }

    /// What a reader must give back: the stored image as 16-bit samples after the
    /// `LinearizationTable` for integers of 16 bits or fewer, and as `f32` values in file units
    /// for floating-point and wider samples (`docs/38` section 32).
    pub fn truth(&self) -> DngTruth {
        let samples = self.stored_samples();
        let wide = self.float || self.bits > 16;
        let (codes, values) = if wide {
            (Vec::new(), samples.iter().map(|v| *v as f32).collect())
        } else {
            let codes = samples
                .iter()
                .map(|v| {
                    let raw = *v as u16;
                    match &self.linearization {
                        Some(table) if !table.is_empty() => {
                            table[usize::from(raw).min(table.len() - 1)]
                        }
                        _ => raw,
                    }
                })
                .collect();
            (codes, Vec::new())
        };
        DngTruth {
            width: self.width,
            height: self.height,
            samples_per_pixel: self.samples_per_pixel(),
            codes,
            values,
            wide,
        }
    }

    // ----- chunks -----

    /// The values of one chunk: `rows` rows of `tw` pixels with `cps` samples each, taken from the
    /// image at `(x0, y0)` (plane `plane` only when `Some`), padded with zeros beyond the image,
    /// the rows in the order `RowInterleaveFactor` stores them.
    fn chunk_values(
        &self,
        image: &[f64],
        (x0, y0): (usize, usize),
        (tw, rows): (usize, usize),
        plane: Option<usize>,
    ) -> Vec<Vec<f64>> {
        let (w, h) = (self.width as usize, self.height as usize);
        let spp = self.samples_per_pixel();
        let cps = if plane.is_some() { 1 } else { spp };
        let mut out: Vec<Vec<f64>> = (0..rows)
            .map(|r| {
                let y = y0 + r;
                let mut row = Vec::with_capacity(tw * cps);
                for c in 0..tw {
                    let x = x0 + c;
                    for s in 0..cps {
                        let p = plane.unwrap_or(s);
                        row.push(if x < w && y < h {
                            image[(y * w + x) * spp + p]
                        } else {
                            0.0
                        });
                    }
                }
                row
            })
            .collect();
        let k = self.row_interleave.max(1) as usize;
        if k > 1 {
            let mut permuted = Vec::with_capacity(rows);
            for start in 0..k {
                let mut i = start;
                while i < rows {
                    permuted.push(std::mem::take(&mut out[i]));
                    i += k;
                }
            }
            out = permuted;
        }
        out
    }

    /// The bytes of one row of the uncompressed codec: integers of 1 to 16 bits packed most
    /// significant bit first with the row padded to a byte; 24 and 32 bits and floats whole bytes
    /// in the byte order of the file.
    fn row_bytes(&self, row: &[f64]) -> Vec<u8> {
        let fmt = self.fmt();
        let bits = self.bits;
        if !self.float && bits <= 16 && bits != 8 && bits != 16 {
            let mut out = Vec::new();
            let (mut acc, mut have) = (0u32, 0u32);
            for v in row {
                acc = (acc << bits) | (*v as u32);
                have += u32::from(bits);
                while have >= 8 {
                    out.push((acc >> (have - 8)) as u8);
                    have -= 8;
                    acc &= (1 << have) - 1;
                }
            }
            if have > 0 {
                out.push((acc << (8 - have)) as u8);
            }
            return out;
        }
        let n = usize::from(bits / 8);
        let mut out = Vec::with_capacity(row.len() * n);
        for v in row {
            let pattern = if self.float {
                float_pattern(bits, *v)
            } else {
                *v as u32
            };
            let be = pattern.to_be_bytes();
            let mut group = be[4 - n..].to_vec();
            if fmt.le != (self.float && self.float_order_opposite) {
                group.reverse();
            }
            out.extend(group);
        }
        out
    }

    /// Applies `Predictor` to the rows of a chunk (`cps` samples per pixel): horizontal
    /// differencing per sample for 2 and 34892/34893, TIFF Technical Note 3 for the floating-point
    /// predictors (big-endian groups, byte planes most significant first, byte differences).
    fn predict(&self, rows: Vec<Vec<u8>>, predictor: u16, cps: usize) -> Vec<Vec<u8>> {
        let step_columns = match predictor {
            34_892 | 34_894 => 2,
            34_893 | 34_895 => 4,
            _ => 1,
        };
        let step = cps * step_columns;
        let bps = usize::from(self.bits / 8).max(1);
        let le = self.little_endian;
        rows.into_iter()
            .map(|mut row| match predictor {
                2 | 34_892 | 34_893 => {
                    let n = row.len() / bps;
                    let read = |row: &[u8], i: usize| -> u32 {
                        let g = &row[i * bps..(i + 1) * bps];
                        let mut v = 0u32;
                        if le {
                            g.iter().rev().for_each(|x| v = v << 8 | u32::from(*x));
                        } else {
                            g.iter().for_each(|x| v = v << 8 | u32::from(*x));
                        }
                        v
                    };
                    let samples: Vec<u32> = (0..n).map(|i| read(&row, i)).collect();
                    for i in (step..n).rev() {
                        let d = samples[i].wrapping_sub(samples[i - step]);
                        let be = d.to_be_bytes();
                        let mut g = be[4 - bps..].to_vec();
                        if le {
                            g.reverse();
                        }
                        row[i * bps..(i + 1) * bps].copy_from_slice(&g);
                    }
                    row
                }
                3 | 34_894 | 34_895 => {
                    let n = row.len() / bps;
                    let mut be = Vec::with_capacity(row.len());
                    for i in 0..n {
                        let mut g = row[i * bps..(i + 1) * bps].to_vec();
                        if le {
                            g.reverse();
                        }
                        be.extend(g);
                    }
                    let mut planes = vec![0u8; row.len()];
                    for k in 0..n {
                        for b in 0..bps {
                            planes[b * n + k] = be[k * bps + b];
                        }
                    }
                    for i in (step..planes.len()).rev() {
                        planes[i] = planes[i].wrapping_sub(planes[i - step]);
                    }
                    planes
                }
                _ => row,
            })
            .collect()
    }

    /// Compresses one chunk.
    fn encode_chunk(&self, rows: &[Vec<f64>], tw: usize, cps: usize) -> Vec<u8> {
        match &self.codec {
            DngCodec::Uncompressed => {
                let mut bytes: Vec<u8> = rows.iter().flat_map(|r| self.row_bytes(r)).collect();
                if self.fill_reversed {
                    bytes.iter_mut().for_each(|b| *b = b.reverse_bits());
                }
                bytes
            }
            DngCodec::Deflate { predictor } => {
                use std::io::Write;
                let bytes: Vec<Vec<u8>> = rows.iter().map(|r| self.row_bytes(r)).collect();
                let predicted = self.predict(bytes, *predictor, cps);
                let mut z =
                    flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
                for row in &predicted {
                    z.write_all(row).expect("zlib writes to memory");
                }
                z.finish().expect("zlib finishes")
            }
            DngCodec::Ljpeg {
                predictor,
                components,
            } => {
                let h = rows.len();
                let at = |y: usize, x: usize, c: usize| rows[y][x * cps + c] as u16;
                let (n, fw, fh): (usize, usize, usize) = match components {
                    LjpegComponents::PerSample => (cps, tw, h),
                    LjpegComponents::Columns(n) => (*n, tw / n, h),
                    LjpegComponents::Quad => (4, tw / 2, h.div_ceil(2)),
                };
                let mut planes = vec![vec![0u16; fw * fh]; n];
                for y in 0..fh {
                    for x in 0..fw {
                        for (c, plane) in planes.iter_mut().enumerate() {
                            plane[y * fw + x] = match components {
                                LjpegComponents::PerSample => at(y, x, c),
                                LjpegComponents::Columns(n) => at(y, x * n + c, 0),
                                LjpegComponents::Quad => {
                                    let (yy, xx) = (2 * y + (c >> 1), 2 * x + (c & 1));
                                    if yy < h { at(yy, xx, 0) } else { 0 }
                                }
                            };
                        }
                    }
                }
                let params = EncodeParams {
                    precision: self.bits as u8,
                    predictor: *predictor,
                    point_transform: 0,
                    restart_interval: 0,
                    sony_420_quirk: false,
                    huffman: HuffmanChoice::Optimal,
                    width: fw,
                    height: fh,
                    sampling: vec![(1, 1); n],
                };
                ljpeg_enc::encode(&planes, &params)
            }
            DngCodec::Encoded { encoder, .. } => encoder(&ChunkPixels {
                width: tw,
                height: rows.len(),
                samples_per_pixel: cps,
                bits: self.bits,
                samples: rows.iter().flatten().copied().collect(),
            }),
        }
    }

    // ----- the file -----

    /// Writes the file.
    pub fn build(&self) -> Vec<u8> {
        let fmt = self.fmt();
        let mut file = File::new(fmt);
        let image = self.stored_samples();
        let (w, h) = (self.width as usize, self.height as usize);
        let spp = self.samples_per_pixel();
        let planes = if self.planar { spp } else { 1 };
        let cps = if self.planar { 1 } else { spp };
        let (tw, tl, tiled) = match self.storage {
            DngStorage::Tiles { width, length } => (width as usize, length as usize, true),
            DngStorage::Strips { rows } => (w, rows.max(1) as usize, false),
        };
        let (across, down) = (w.div_ceil(tw), h.div_ceil(tl));
        let mut chunks: Vec<Vec<u8>> = Vec::new();
        for plane in 0..planes {
            for ty_ in 0..down {
                for tx in 0..across {
                    let rows = if tiled { tl } else { tl.min(h - ty_ * tl) };
                    let values = self.chunk_values(
                        &image,
                        (tx * tw, ty_ * tl),
                        (tw, rows),
                        self.planar.then_some(plane),
                    );
                    chunks.push(self.encode_chunk(&values, tw, cps));
                }
            }
        }
        let offsets: Vec<u64> = chunks.iter().map(|c| file.blob(c)).collect();
        let counts: Vec<u64> = chunks.iter().map(|c| c.len() as u64).collect();

        let raw = self.raw_entries(fmt, &offsets, &counts);
        let mut root = self.root_entries(fmt);
        let first = if self.in_sub_ifd {
            let mut subs = Vec::new();
            if self.preview_decoy {
                let thumb = file.blob(&[0u8; 8 * 8 * 3]);
                subs.push(file.ifd(vec![
                    Ent::long(fmt, t::NEW_SUBFILE_TYPE, &[1]),
                    Ent::long(fmt, t::IMAGE_WIDTH, &[8]),
                    Ent::long(fmt, t::IMAGE_LENGTH, &[8]),
                    Ent::short(fmt, t::BITS_PER_SAMPLE, &[8, 8, 8]),
                    Ent::short(fmt, t::COMPRESSION, &[1]),
                    Ent::short(fmt, t::PHOTOMETRIC, &[2]),
                    Ent::short(fmt, t::SAMPLES_PER_PIXEL, &[3]),
                    Ent::wide(fmt, t::STRIP_OFFSETS, &[thumb]),
                    Ent::wide(fmt, t::STRIP_BYTE_COUNTS, &[192]),
                    Ent::long(fmt, t::ROWS_PER_STRIP, &[8]),
                ]));
            }
            subs.push(file.ifd(raw));
            let mut e = Ent::wide(fmt, t::SUB_IFDS, &subs);
            if fmt.big {
                e.ty = ty::IFD8;
            } else {
                e.ty = ty::IFD;
            }
            root.push(e);
            file.ifd(root)
        } else {
            root.extend(raw);
            file.ifd(root)
        };
        file.finish(first)
    }

    fn raw_entries(&self, fmt: Fmt, offsets: &[u64], counts: &[u64]) -> Vec<Ent> {
        let spp = self.samples_per_pixel();
        let mut raw = vec![
            Ent::long(fmt, t::NEW_SUBFILE_TYPE, &[0]),
            Ent::long(fmt, t::IMAGE_WIDTH, &[self.width]),
            Ent::long(fmt, t::IMAGE_LENGTH, &[self.height]),
            Ent::short(fmt, t::BITS_PER_SAMPLE, &vec![self.bits; spp]),
            Ent::short(fmt, t::COMPRESSION, &[self.codec.compression()]),
            Ent::short(fmt, t::PHOTOMETRIC, &[self.shape.photometric()]),
            Ent::short(fmt, t::SAMPLES_PER_PIXEL, &[spp as u16]),
        ];
        if self.planar {
            raw.push(Ent::short(fmt, t::PLANAR_CONFIGURATION, &[2]));
        }
        if self.float {
            raw.push(Ent::short(fmt, t::SAMPLE_FORMAT, &vec![3; spp]));
        }
        match self.storage {
            DngStorage::Tiles { width, length } => {
                raw.push(Ent::long(fmt, t::TILE_WIDTH, &[width]));
                raw.push(Ent::long(fmt, t::TILE_LENGTH, &[length]));
                raw.push(Ent::wide(fmt, t::TILE_OFFSETS, offsets));
                raw.push(Ent::wide(fmt, t::TILE_BYTE_COUNTS, counts));
            }
            DngStorage::Strips { rows } => {
                raw.push(Ent::long(fmt, t::ROWS_PER_STRIP, &[rows]));
                raw.push(Ent::wide(fmt, t::STRIP_OFFSETS, offsets));
                raw.push(Ent::wide(fmt, t::STRIP_BYTE_COUNTS, counts));
            }
        }
        if let DngCodec::Deflate { predictor } = &self.codec
            && *predictor != 1
        {
            raw.push(Ent::short(fmt, t::PREDICTOR, &[*predictor]));
        }
        if self.fill_reversed {
            raw.push(Ent::short(fmt, t::FILL_ORDER, &[2]));
        }
        if self.row_interleave > 1 {
            raw.push(Ent::long(
                fmt,
                t::ROW_INTERLEAVE_FACTOR,
                &[self.row_interleave],
            ));
        }
        if self.sub_tile_block != [1, 1] {
            raw.push(Ent::long(fmt, t::SUB_TILE_BLOCK_SIZE, &self.sub_tile_block));
        }
        match &self.shape {
            DngShape::Cfa(cfa) => {
                raw.push(Ent::short(
                    fmt,
                    t::CFA_REPEAT_PATTERN_DIM,
                    &[cfa.rows, cfa.cols],
                ));
                // The file holds colour codes (DNG 1.7.1, CFAPlaneColor); `pattern` is the plane index.
                let codes: Vec<u8> = cfa
                    .pattern
                    .iter()
                    .map(|p| cfa.plane_colors[usize::from(*p)])
                    .collect();
                raw.push(Ent::bytes(t::CFA_PATTERN, &codes));
                if cfa.plane_colors != [0, 1, 2] {
                    raw.push(Ent::bytes(t::CFA_PLANE_COLOR, &cfa.plane_colors));
                }
                if cfa.layout != 1 {
                    raw.push(Ent::short(fmt, t::CFA_LAYOUT, &[u16::from(cfa.layout)]));
                }
            }
            DngShape::Linear { colors } => {
                if colors != &[0, 1, 2] && colors.len() != 1 {
                    raw.push(Ent::bytes(t::CFA_PLANE_COLOR, colors));
                }
            }
            DngShape::Gray => {}
        }
        if let Some(table) = &self.linearization {
            raw.push(Ent::short(fmt, t::LINEARIZATION_TABLE, table));
        }
        if !self.black.is_empty() {
            raw.push(Ent::short(
                fmt,
                t::BLACK_LEVEL_REPEAT_DIM,
                &self.black_repeat,
            ));
            raw.push(Ent::number(fmt, t::BLACK_LEVEL, &self.black));
        }
        if !self.black_delta_h.is_empty() {
            raw.push(Ent::srational(
                fmt,
                t::BLACK_LEVEL_DELTA_H,
                &self.black_delta_h,
            ));
        }
        if !self.black_delta_v.is_empty() {
            raw.push(Ent::srational(
                fmt,
                t::BLACK_LEVEL_DELTA_V,
                &self.black_delta_v,
            ));
        }
        if let Some(white) = &self.white {
            raw.push(Ent::number(fmt, t::WHITE_LEVEL, white));
        }
        if let Some([top, left, bottom, right]) = self.active_area {
            raw.push(Ent::long(fmt, t::ACTIVE_AREA, &[top, left, bottom, right]));
        }
        if let Some((origin, size)) = self.default_crop {
            raw.push(Ent::long(fmt, t::DEFAULT_CROP_ORIGIN, &origin));
            raw.push(Ent::long(fmt, t::DEFAULT_CROP_SIZE, &size));
        }
        if let Some(scale) = self.default_scale {
            let r = |v: f64| ((v * 65_536.0).round() as u32, 65_536);
            raw.push(Ent::rational(
                fmt,
                t::DEFAULT_SCALE,
                &[r(scale[0]), r(scale[1])],
            ));
        }
        for (i, tag) in [t::OPCODE_LIST_1, t::OPCODE_LIST_2, t::OPCODE_LIST_3]
            .into_iter()
            .enumerate()
        {
            let bytes = match &self.raw_opcode_lists[i] {
                Some(bytes) => Some(bytes.clone()),
                None => (!self.opcodes[i].is_empty()).then(|| opcode_list_bytes(&self.opcodes[i])),
            };
            if let Some(data) = bytes {
                raw.push(Ent {
                    tag,
                    ty: ty::UNDEFINED,
                    count: data.len() as u64,
                    data,
                });
            }
        }
        raw.retain(|e| !self.removed_raw_tags.contains(&e.tag));
        for (tag, value) in &self.raw_tags {
            raw.retain(|e| e.tag != *tag);
            raw.push(Ent::value(fmt, *tag, value));
        }
        raw
    }

    fn root_entries(&self, fmt: Fmt) -> Vec<Ent> {
        let mut root = vec![
            Ent::ascii(t::MAKE, &self.make),
            Ent::ascii(t::MODEL, &self.model),
            Ent::bytes(t::DNG_VERSION, &self.dng_version),
            Ent::bytes(t::DNG_BACKWARD_VERSION, &self.dng_backward_version),
        ];
        if let Some(s) = &self.unique_camera_model {
            root.push(Ent::ascii(t::UNIQUE_CAMERA_MODEL, s));
        }
        if let Some(s) = &self.profile_name {
            root.push(Ent::ascii(t::PROFILE_NAME, s));
        }
        if let Some(s) = &self.software {
            root.push(Ent::ascii(t::SOFTWARE, s));
        }
        if let Some(o) = self.orientation {
            root.push(Ent::short(fmt, t::ORIENTATION, &[o]));
        }
        if let Some(c) = &self.colour {
            for (i, (cm, fm, cc)) in [
                (
                    t::COLOR_MATRIX_1,
                    t::FORWARD_MATRIX_1,
                    t::CAMERA_CALIBRATION_1,
                ),
                (
                    t::COLOR_MATRIX_2,
                    t::FORWARD_MATRIX_2,
                    t::CAMERA_CALIBRATION_2,
                ),
            ]
            .into_iter()
            .enumerate()
            {
                if let Some(v) = &c.color_matrix[i] {
                    root.push(Ent::srational(fmt, cm, v));
                }
                if let Some(v) = &c.forward_matrix[i] {
                    root.push(Ent::srational(fmt, fm, v));
                }
                if let Some(v) = &c.camera_calibration[i] {
                    root.push(Ent::srational(fmt, cc, v));
                }
            }
            if let Some(v) = c.illuminant[0] {
                root.push(Ent::short(fmt, t::CALIBRATION_ILLUMINANT_1, &[v]));
            }
            if let Some(v) = c.illuminant[1] {
                root.push(Ent::short(fmt, t::CALIBRATION_ILLUMINANT_2, &[v]));
            }
            let rational = |v: &[f64]| -> Vec<(u32, u32)> {
                v.iter()
                    .map(|x| ((x * 10_000.0).round() as u32, 10_000))
                    .collect()
            };
            if let Some(v) = &c.analog_balance {
                root.push(Ent::rational(fmt, t::ANALOG_BALANCE, &rational(v)));
            }
            if let Some(v) = &c.as_shot_neutral {
                root.push(Ent::rational(fmt, t::AS_SHOT_NEUTRAL, &rational(v)));
            }
            if let Some(v) = &c.as_shot_white_xy {
                root.push(Ent::rational(fmt, t::AS_SHOT_WHITE_XY, &rational(v)));
            }
            if let Some(v) = c.baseline_exposure {
                root.push(Ent::srational(fmt, t::BASELINE_EXPOSURE, &[v]));
            }
            if let Some(v) = &c.noise_profile {
                root.push(Ent::double(fmt, t::NOISE_PROFILE, v));
            }
        }
        if let Some(p) = &self.private_data {
            root.push(Ent::bytes(t::DNG_PRIVATE_DATA, p));
        }
        for (tag, value) in &self.root_tags {
            root.retain(|e| e.tag != *tag);
            root.push(Ent::value(fmt, *tag, value));
        }
        root
    }

    // ----- random configurations -----

    /// A random valid configuration from `seed`: every layout, sample type, codec and storage the
    /// builder writes, small enough (at most 40 by 40) for thousands of them to be built and
    /// decoded in a test. The same seed always gives the same file. Used for the round-trip sweep,
    /// the seeds of the fuzz targets and the mutation test.
    pub fn random(seed: u64) -> Self {
        let mut r = SplitMix64(seed ^ 0xD0_6C0F_FEE5);
        let mut pick = |n: usize| r.below(n as u64) as usize;
        let sizes = [4u32, 8, 12, 16, 20, 24, 28, 32, 36, 40];

        // The shape.
        let shape_index = pick(10);
        let (mut b, mosaic) = match shape_index {
            0..=3 => {
                let cfa = DngCfa::bayer_phases()[shape_index].clone();
                (Self::cfa(sizes[pick(10)], sizes[pick(10)], cfa), true)
            }
            4 => (Self::cfa(24, 24, DngCfa::xtrans()), true),
            5 => (Self::cfa(24, 16, DngCfa::quad_bayer()), true),
            6 => {
                let cfa = [
                    DngCfa::rgbe(),
                    DngCfa::cygm(),
                    DngCfa::rgbw(),
                    DngCfa::bayer("RYYB"),
                ][pick(4)]
                .clone();
                (Self::cfa(sizes[pick(10)], sizes[pick(10)], cfa), true)
            }
            7 => {
                let cfa = DngCfa::bayer("RGGB").with_layout(2 + pick(8) as u8);
                (Self::cfa(sizes[pick(10)], sizes[pick(10)], cfa), true)
            }
            8 => (
                Self::linear(sizes[pick(10)], sizes[pick(10)], 1 + pick(4)),
                false,
            ),
            _ => (Self::gray(sizes[pick(10)], sizes[pick(10)]), false),
        };
        b.seed = seed;
        b.big_tiff = pick(4) == 0;
        b.little_endian = pick(3) != 0;

        // The sample type and the codec.
        let codec_pick = pick(8);
        let spp = b.samples_per_pixel();
        match codec_pick {
            0..=1 => {
                // Uncompressed: any integer width, or a float.
                if pick(3) == 0 {
                    b.float = true;
                    b.bits = [16u16, 24, 32][pick(3)];
                    b.white = Some(vec![[1.0, 4.0, 0.5][pick(3)]]);
                } else {
                    b.bits = [1u16, 2, 5, 8, 10, 12, 14, 16, 24, 32][pick(10)];
                    if b.bits > 16 {
                        b.white = Some(vec![
                            [1e6_f64, 4e9, 16_000.0][pick(3)].min(((1u64 << b.bits) - 1) as f64),
                        ]);
                    }
                }
                b.fill_reversed = !b.float && b.bits <= 8 && pick(4) == 0;
            }
            2..=3 => {
                b.bits = [8u16, 10, 12, 14, 16][pick(5)];
                let layout = if mosaic {
                    match pick(4) {
                        0 => LjpegComponents::Columns(2),
                        1 => LjpegComponents::Columns(4),
                        2 => LjpegComponents::Quad,
                        _ => LjpegComponents::PerSample,
                    }
                } else {
                    LjpegComponents::PerSample
                };
                b.codec = DngCodec::Ljpeg {
                    predictor: 1 + pick(7) as u8,
                    components: layout,
                };
            }
            _ => {
                // Deflate with a predictor that fits the sample type.
                if pick(3) == 0 {
                    b.float = true;
                    b.bits = [16u16, 24, 32][pick(3)];
                    b.white = Some(vec![[1.0, 2.0][pick(2)]]);
                    b.codec = DngCodec::Deflate {
                        predictor: [1u16, 3, 34_894, 34_895][pick(4)],
                    };
                } else {
                    b.bits = [8u16, 12, 16, 24, 32][pick(5)];
                    if b.bits > 16 {
                        b.white = Some(vec![
                            [1e6_f64, 4e9][pick(2)].min(((1u64 << b.bits) - 1) as f64),
                        ]);
                    }
                    let predictors: &[u16] = if matches!(b.bits, 8 | 16 | 32) {
                        &[1, 2, 34_892, 34_893]
                    } else {
                        &[1]
                    };
                    b.codec = DngCodec::Deflate {
                        predictor: predictors[pick(predictors.len())],
                    };
                }
            }
        }

        // The storage. Lossless JPEG with several columns needs chunks that divide.
        let ljpeg_columns = match &b.codec {
            DngCodec::Ljpeg { components, .. } => match components {
                LjpegComponents::Columns(n) => *n as u32,
                LjpegComponents::Quad => 2,
                LjpegComponents::PerSample => 1,
            },
            _ => 1,
        };
        if ljpeg_columns > 1 {
            // Width a multiple of 4.
            b.width = (b.width / 4).max(1) * 4;
        }
        if mosaic && let DngShape::Cfa(cfa) = &b.shape {
            // A repeat should fit the image so every phase appears.
            b.width = b.width.max(u32::from(cfa.cols));
            b.height = b.height.max(u32::from(cfa.rows));
        }
        b.storage = if pick(2) == 0 {
            DngStorage::Tiles {
                width: [8u32, 16, 24][pick(3)],
                length: [4u32, 8, 16][pick(3)],
            }
        } else {
            DngStorage::Strips {
                rows: [1u32, 2, 3, 5, b.height][pick(5)].min(b.height).max(1),
            }
        };
        if matches!(
            b.codec,
            DngCodec::Ljpeg {
                components: LjpegComponents::Quad,
                ..
            }
        ) && let DngStorage::Strips { rows } = &mut b.storage
        {
            *rows = (*rows).max(2) & !1;
        }
        if let DngStorage::Tiles { width, .. } = &mut b.storage
            && ljpeg_columns > 1
        {
            *width = (*width / 4).max(1) * 4;
        }
        if !mosaic && spp > 1 && pick(2) == 0 {
            b.planar = true;
        }
        if spp > 1 && b.planar && matches!(b.codec, DngCodec::Ljpeg { .. }) {
            b.codec = match b.codec {
                DngCodec::Ljpeg { predictor, .. } => DngCodec::Ljpeg {
                    predictor,
                    components: LjpegComponents::PerSample,
                },
                c => c,
            };
        }
        if pick(5) == 0 {
            let chunk_rows = match b.storage {
                DngStorage::Tiles { length, .. } => length,
                DngStorage::Strips { rows } => rows,
            };
            b.row_interleave = 1 + pick(chunk_rows.clamp(1, 3) as usize) as u32;
        }
        b.in_sub_ifd = pick(3) == 0;
        b.preview_decoy = b.in_sub_ifd && pick(2) == 0;

        // Levels: only for integers of up to 16 bits, where the codes equal the samples.
        if !b.float && b.bits <= 16 && b.bits >= 8 {
            let top = ((1u32 << b.bits) - 1) as f64;
            if pick(2) == 0 {
                let (rows, cols) = [(1u16, 1u16), (2, 2), (1, 2), (3, 3)][pick(4)];
                let planes_stored = if mosaic { 1 } else { spp };
                let n = usize::from(rows) * usize::from(cols) * planes_stored;
                b.black_repeat = [rows, cols];
                b.black = (0..n).map(|i| (16 + 3 * i) as f64).collect();
            }
            if pick(2) == 0 {
                b.white = Some(vec![top]);
            }
            if pick(8) == 0 && b.bits == 16 && b.white.is_none() {
                b.linearization = Some((0..=255u16).map(|i| i * 200).collect());
            }
        }
        if pick(3) == 0 && b.width > 4 && b.height > 4 {
            // An even or odd corner, inside the image.
            let (l, t_) = (pick(3) as u32, pick(3) as u32);
            b.active_area = Some([t_, l, b.height - pick(2) as u32, b.width - pick(2) as u32]);
            if pick(2) == 0 {
                b.default_crop = Some((
                    [1, 1],
                    [
                        b.width.saturating_sub(4).max(1),
                        b.height.saturating_sub(4).max(1),
                    ],
                ));
            }
        }
        if pick(4) == 0 {
            b.orientation = Some(1 + pick(8) as u16);
        }
        if pick(3) == 0 {
            b.colour = Some(DngColour::full(b.shape.planes()));
        }
        if pick(2) == 0 {
            let which = 1 + pick(3);
            let all = Opcode::every_kind(b.width, b.height, spp as u32);
            let start = pick(all.len());
            let end = (start + 1 + pick(4)).min(all.len());
            b.opcodes[which - 1] = all[start..end]
                .iter()
                .cloned()
                .map(|opcode| OpcodeEntry {
                    opcode,
                    flags: pick(4) as u32,
                })
                .collect();
        }
        if pick(4) == 0 {
            b.make = "SONY".into();
            b.model = "ILCE-7RM4".into();
            let arw = ArwBuilder::new("ILCE-7RM4", 64, 48);
            b = b.maker_note_block(&arw, 1006 + pick(4000) as u32, &[(*b"SR2 ", vec![0u8; 16])]);
        }
        b
    }
}
