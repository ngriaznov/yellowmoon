//! The opcode lists of a DNG (`docs/38-dng-input.md` section 8, task DN-10): the reader for
//! `OpcodeList1`, `OpcodeList2` and `OpcodeList3` and the operations that run at decode time
//! (List 1 on the integer samples, before levels; `TrimBounds`).
//!
//! The lists are written from chapter 7 of the DNG specification 1.7.1: a count, then per opcode an
//! ID, the DNG version that introduced it, the flags, a byte count and the data, all big-endian
//! whatever the byte order of the file. The data layouts of the 14 opcodes are those of the
//! specification; `WarpRectilinear2` (ID 14) was checked against `dng_validate` (section 25 of the
//! spec). Nothing here is copied from Adobe's SDK, which is only run as a test oracle.
//!
//! # What is read, what is not applied
//!
//! [`OpcodeLists::parse`] checks every opcode against the image it acts on (area inside the image,
//! planes inside the planes, pitches of at least 1, counts that fit the bytes, finite numbers) and
//! keeps the ones it can apply. An opcode it cannot apply is *not applied*: an unknown ID, a
//! malformed payload, or an opcode in a list it does not belong in. If such an opcode is
//! **mandatory** (flag bit 0 clear) it is listed in [`OpcodeLists::not_applied`], which is what the
//! lens card's "A correction in this file is not applied." says; an **optional** one (bit 0 set) is
//! skipped without a word, as the specification allows. Bit 1 (the opcode may be skipped when only a
//! preview is wanted) is recorded and never acted on: Yellowmoon's views are all renderings of the
//! photo, so every opcode is applied. Nothing in this module panics on any input.

use serde::{Deserialize, Serialize};

/// Opcode IDs of the specification.
pub mod id {
    /// `WarpRectilinear` (DNG 1.3).
    pub const WARP_RECTILINEAR: u32 = 1;
    /// `WarpFisheye` (DNG 1.3).
    pub const WARP_FISHEYE: u32 = 2;
    /// `FixVignetteRadial` (DNG 1.3).
    pub const FIX_VIGNETTE_RADIAL: u32 = 3;
    /// `FixBadPixelsConstant` (DNG 1.3).
    pub const FIX_BAD_PIXELS_CONSTANT: u32 = 4;
    /// `FixBadPixelsList` (DNG 1.3).
    pub const FIX_BAD_PIXELS_LIST: u32 = 5;
    /// `TrimBounds` (DNG 1.3).
    pub const TRIM_BOUNDS: u32 = 6;
    /// `MapTable` (DNG 1.3).
    pub const MAP_TABLE: u32 = 7;
    /// `MapPolynomial` (DNG 1.3).
    pub const MAP_POLYNOMIAL: u32 = 8;
    /// `GainMap` (DNG 1.3).
    pub const GAIN_MAP: u32 = 9;
    /// `DeltaPerRow` (DNG 1.3).
    pub const DELTA_PER_ROW: u32 = 10;
    /// `DeltaPerColumn` (DNG 1.3).
    pub const DELTA_PER_COLUMN: u32 = 11;
    /// `ScalePerRow` (DNG 1.3).
    pub const SCALE_PER_ROW: u32 = 12;
    /// `ScalePerColumn` (DNG 1.3).
    pub const SCALE_PER_COLUMN: u32 = 13;
    /// `WarpRectilinear2` (DNG 1.6).
    pub const WARP_RECTILINEAR_2: u32 = 14;
}

/// The most terms of a `MapPolynomial` (degree 8 in the specification; a little room is allowed).
const MAX_POLY_DEGREE: u32 = 32;
/// The most planes an opcode names.
const MAX_PLANES: u32 = 4;

/// The area an opcode acts on (the specification's `AreaSpec`): rows `top..bottom` and columns
/// `left..right` in steps of the pitches, over `planes` planes from `plane`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Area {
    /// First row.
    pub top: u32,
    /// First column.
    pub left: u32,
    /// One past the last row.
    pub bottom: u32,
    /// One past the last column.
    pub right: u32,
    /// First plane.
    pub plane: u32,
    /// Number of planes.
    pub planes: u32,
    /// Row pitch (1 touches every row).
    pub row_pitch: u32,
    /// Column pitch.
    pub col_pitch: u32,
}

impl Area {
    /// The rows the area touches.
    #[must_use]
    pub fn rows(&self) -> u32 {
        (self.bottom - self.top).div_ceil(self.row_pitch)
    }

    /// The columns the area touches.
    #[must_use]
    pub fn cols(&self) -> u32 {
        (self.right - self.left).div_ceil(self.col_pitch)
    }

    /// Whether the pixel at `(row, col)` of the image is in the area (plane aside).
    #[must_use]
    pub fn contains(&self, row: u32, col: u32) -> bool {
        row >= self.top
            && row < self.bottom
            && col >= self.left
            && col < self.right
            && (row - self.top).is_multiple_of(self.row_pitch)
            && (col - self.left).is_multiple_of(self.col_pitch)
    }

    /// Whether the area covers every pixel of a `width` by `height` image with `planes` planes.
    #[must_use]
    pub fn is_whole(&self, width: u32, height: u32, planes: u32) -> bool {
        self.top == 0
            && self.left == 0
            && self.bottom == height
            && self.right == width
            && self.plane == 0
            && self.planes == planes
            && self.row_pitch == 1
            && self.col_pitch == 1
    }
}

/// The radial and tangential parameters of one plane of a rectilinear warp.
///
/// The radial factor is `f(r) = radial[0] + radial[1] r + ... + radial[14] r^14` with `r` clamped to
/// `valid_range` (a `WarpRectilinear` of DNG 1.3 has only the even terms `kr0 + kr1 r^2 + kr2 r^4 +
/// kr3 r^6`, which are stored here at indices 0, 2, 4 and 6).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RectPlane {
    /// The radial polynomial, lowest power first.
    pub radial: [f64; 15],
    /// `kt0` and `kt1`.
    pub tangential: [f64; 2],
    /// The radii (as a fraction of the farthest corner) the polynomial is evaluated between.
    pub valid_range: [f64; 2],
}

/// `WarpRectilinear` and `WarpRectilinear2`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WarpRect {
    /// One entry per plane (1, or one per colour plane).
    pub planes: Vec<RectPlane>,
    /// The optical centre as a fraction of the image width and height.
    pub center: [f64; 2],
    /// True for the reciprocal model `r_src = r / f(r)` of `WarpRectilinear2`.
    pub reciprocal: bool,
}

/// `WarpFisheye`: per plane `kr0 .. kr3`, `r_src = kr0 t + kr1 t^3 + kr2 t^5 + kr3 t^7` with
/// `t = atan(r)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WarpFisheye {
    /// One entry per plane (1, or one per colour plane).
    pub planes: Vec<[f64; 4]>,
    /// The optical centre as a fraction of the image width and height.
    pub center: [f64; 2],
}

/// `GainMap`: a grid of gains over the area, bilinear between the points.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GainMap {
    /// The area.
    pub area: Area,
    /// Map points down (rows of the grid).
    pub points_v: u32,
    /// Map points across.
    pub points_h: u32,
    /// Spacing of the points down, as a fraction of the area's height.
    pub spacing_v: f64,
    /// Spacing across, as a fraction of the area's width.
    pub spacing_h: f64,
    /// Position of the first point down, as a fraction of the area's height.
    pub origin_v: f64,
    /// Position of the first point across, as a fraction of the area's width.
    pub origin_h: f64,
    /// Planes of the map (1, or one per plane of the area).
    pub map_planes: u32,
    /// `points_v * points_h * map_planes` gains, plane fastest, then across, then down.
    pub gains: Vec<f32>,
}

/// One opcode with its data.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Opcode {
    /// IDs 1 and 14.
    WarpRectilinear(WarpRect),
    /// ID 2.
    WarpFisheye(WarpFisheye),
    /// ID 3: `g(r) = 1 + k0 r^2 + k1 r^4 + k2 r^6 + k3 r^8 + k4 r^10` multiplies the sample.
    FixVignetteRadial {
        /// `k0 .. k4`.
        k: [f64; 5],
        /// The optical centre as a fraction of the image width and height.
        center: [f64; 2],
    },
    /// ID 4: a pixel equal to `constant` is replaced by the mean of its same-colour neighbours.
    FixBadPixelsConstant {
        /// The value that marks a bad pixel.
        constant: u32,
        /// The Bayer phase (0 to 3) that says which pixels are green.
        bayer_phase: u32,
    },
    /// ID 5.
    FixBadPixelsList {
        /// The Bayer phase.
        bayer_phase: u32,
        /// Bad pixels as `(row, column)`.
        points: Vec<(u32, u32)>,
        /// Bad rectangles as `[top, left, bottom, right]`.
        rects: Vec<[u32; 4]>,
    },
    /// ID 6.
    TrimBounds {
        /// First row kept.
        top: u32,
        /// First column kept.
        left: u32,
        /// One past the last row kept.
        bottom: u32,
        /// One past the last column kept.
        right: u32,
    },
    /// ID 7.
    MapTable {
        /// The area.
        area: Area,
        /// The table (at most 65,536 entries).
        table: Vec<u16>,
    },
    /// ID 8.
    MapPolynomial {
        /// The area.
        area: Area,
        /// Coefficients, lowest degree first.
        coefficients: Vec<f64>,
    },
    /// ID 9.
    GainMap(GainMap),
    /// ID 10: one delta (in units of the white level) per row of the area.
    DeltaPerRow {
        /// The area.
        area: Area,
        /// One value per row the area touches.
        deltas: Vec<f32>,
    },
    /// ID 11.
    DeltaPerColumn {
        /// The area.
        area: Area,
        /// One value per column the area touches.
        deltas: Vec<f32>,
    },
    /// ID 12.
    ScalePerRow {
        /// The area.
        area: Area,
        /// One value per row the area touches.
        scales: Vec<f32>,
    },
    /// ID 13.
    ScalePerColumn {
        /// The area.
        area: Area,
        /// One value per column the area touches.
        scales: Vec<f32>,
    },
}

impl Opcode {
    /// The ID of the opcode (`WarpRectilinear` is 1; `WarpRectilinear2` reads as 1 too, with its
    /// own [`Entry::id`]).
    #[must_use]
    pub fn kind_id(&self) -> u32 {
        match self {
            Self::WarpRectilinear(_) => id::WARP_RECTILINEAR,
            Self::WarpFisheye(_) => id::WARP_FISHEYE,
            Self::FixVignetteRadial { .. } => id::FIX_VIGNETTE_RADIAL,
            Self::FixBadPixelsConstant { .. } => id::FIX_BAD_PIXELS_CONSTANT,
            Self::FixBadPixelsList { .. } => id::FIX_BAD_PIXELS_LIST,
            Self::TrimBounds { .. } => id::TRIM_BOUNDS,
            Self::MapTable { .. } => id::MAP_TABLE,
            Self::MapPolynomial { .. } => id::MAP_POLYNOMIAL,
            Self::GainMap(_) => id::GAIN_MAP,
            Self::DeltaPerRow { .. } => id::DELTA_PER_ROW,
            Self::DeltaPerColumn { .. } => id::DELTA_PER_COLUMN,
            Self::ScalePerRow { .. } => id::SCALE_PER_ROW,
            Self::ScalePerColumn { .. } => id::SCALE_PER_COLUMN,
        }
    }

    /// Whether this is a lens warp.
    #[must_use]
    pub fn is_warp(&self) -> bool {
        matches!(self, Self::WarpRectilinear(_) | Self::WarpFisheye(_))
    }

    /// Whether the opcode is one of the vignetting kind (`GainMap`, `FixVignetteRadial`).
    #[must_use]
    pub fn is_vignetting(&self) -> bool {
        matches!(self, Self::GainMap(_) | Self::FixVignetteRadial { .. })
    }
}

/// One opcode as stored: its ID and flags, and its data.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    /// The list it came from, 1 to 3.
    pub list: u8,
    /// The ID as stored.
    pub id: u32,
    /// The flags as stored.
    pub flags: u32,
    /// The data.
    pub opcode: Opcode,
}

impl Entry {
    /// Flag bit 0: a reader that cannot apply the opcode may skip it.
    #[must_use]
    pub fn optional(&self) -> bool {
        self.flags & 1 != 0
    }

    /// Flag bit 1: the opcode may be skipped when only a preview is wanted. Yellowmoon applies it
    /// anyway (see the module notes).
    #[must_use]
    pub fn preview_skip(&self) -> bool {
        self.flags & 2 != 0
    }
}

/// Why a mandatory opcode is not applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NotAppliedReason {
    /// The ID is not one of the 14 the specification (through DNG 1.7) defines.
    UnknownId,
    /// The data does not fit the opcode's layout or the image it acts on.
    Malformed,
    /// The opcode is not allowed in the list it is in.
    Misplaced,
    /// The opcode cannot act on this file's samples (a value opcode in a List 1 of floating-point
    /// data, whose samples are held as codes).
    Unsupported,
}

/// A mandatory opcode that is not applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NotApplied {
    /// The list, 1 to 3.
    pub list: u8,
    /// The ID as stored (0 when the list ended before the ID could be read).
    pub id: u32,
    /// Why.
    pub reason: NotAppliedReason,
}

/// The sizes of the images the three lists act on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ListSpaces {
    /// List 1: the stored image (width, height), margins included.
    pub list1: (u32, u32),
    /// Lists 2 and 3: the active area (width, height).
    pub active: (u32, u32),
    /// Planes of List 1 and 2 (the mosaic's 1, or the LinearRaw planes).
    pub raw_planes: u32,
    /// Planes of List 3 (the colour planes after the demosaic).
    pub colour_planes: u32,
}

/// The three opcode lists of a file, read and checked.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OpcodeLists {
    /// The opcodes that can be applied, per list, in file order.
    pub lists: [Vec<Entry>; 3],
    /// The mandatory opcodes that cannot be applied (the lens card says so).
    pub not_applied: Vec<NotApplied>,
}

impl OpcodeLists {
    /// Reads the three lists of `bytes` (empty for an absent tag).
    #[must_use]
    pub fn parse(bytes: [&[u8]; 3], spaces: ListSpaces) -> OpcodeLists {
        let mut out = OpcodeLists::default();
        for (i, b) in bytes.iter().enumerate() {
            if !b.is_empty() {
                out.parse_list(i as u8 + 1, b, spaces);
            }
        }
        out
    }

    /// Moves the list 1 value opcodes that cannot act on a file whose samples are floating point or
    /// wider than 16 bits (`f32` in file units, `docs/38` section 32) from the lists to the
    /// unapplied ones. `FixBadPixelsConstant` and `FixBadPixelsList` still work there, on the
    /// `f32` samples.
    pub fn restrict_for_wide_samples(&mut self) {
        let mut kept = Vec::new();
        for e in std::mem::take(&mut self.lists[0]) {
            let value_op = !matches!(
                e.opcode,
                Opcode::FixBadPixelsList { .. }
                    | Opcode::FixBadPixelsConstant { .. }
                    | Opcode::TrimBounds { .. }
            );
            if value_op {
                if !e.optional() {
                    self.not_applied.push(NotApplied {
                        list: 1,
                        id: e.id,
                        reason: NotAppliedReason::Unsupported,
                    });
                }
            } else {
                kept.push(e);
            }
        }
        self.lists[0] = kept;
    }

    /// Removes the lens warps and the radial vignetting, applied or not: the camera's own tables take their
    /// place (`docs/39` section 3.2). Every other opcode stays.
    pub(crate) fn remove_lens_corrections(&mut self) {
        let lens = |op: u32| {
            [
                id::WARP_RECTILINEAR,
                id::WARP_FISHEYE,
                id::FIX_VIGNETTE_RADIAL,
                id::WARP_RECTILINEAR_2,
            ]
            .contains(&op)
        };
        for list in &mut self.lists {
            list.retain(|e| !lens(e.id));
        }
        self.not_applied.retain(|n| !lens(n.id));
    }

    /// Removes the lens warps, applied or not, where tables made from them take their place
    /// (`docs/39` section 3.2). The vignetting opcodes stay.
    pub(crate) fn remove_lens_warps(&mut self) {
        let warp = |op: u32| {
            [
                id::WARP_RECTILINEAR,
                id::WARP_FISHEYE,
                id::WARP_RECTILINEAR_2,
            ]
            .contains(&op)
        };
        for list in &mut self.lists {
            list.retain(|e| !warp(e.id));
        }
        self.not_applied.retain(|n| !warp(n.id));
    }

    /// True when the file has no opcode at all (applied or not).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lists.iter().all(Vec::is_empty) && self.not_applied.is_empty()
    }

    /// The entries of list `n` (1 to 3).
    #[must_use]
    pub fn list(&self, n: usize) -> &[Entry] {
        n.checked_sub(1)
            .and_then(|i| self.lists.get(i))
            .map_or(&[], Vec::as_slice)
    }

    /// Every applied entry of the three lists.
    pub fn entries(&self) -> impl Iterator<Item = &Entry> {
        self.lists.iter().flatten()
    }

    /// Whether a mandatory opcode is not applied (the lens card's sentence).
    #[must_use]
    pub fn has_not_applied(&self) -> bool {
        !self.not_applied.is_empty()
    }

    /// The kinds of correction the file's opcodes carry, for the one-source rule (`docs/38` 8.3).
    #[must_use]
    pub fn lens_kinds(&self) -> LensKinds {
        let mut kinds = LensKinds::default();
        for e in self.entries() {
            match &e.opcode {
                Opcode::GainMap(_) | Opcode::FixVignetteRadial { .. } if e.list >= 2 => {
                    kinds.vignetting = true;
                }
                Opcode::WarpRectilinear(_) | Opcode::WarpFisheye(_) if e.list == 3 => {
                    kinds.distortion |= warp_has_distortion(&e.opcode);
                    kinds.chromatic_aberration |= warp_has_ca(&e.opcode);
                }
                _ => {}
            }
        }
        kinds
    }

    /// The crop the `TrimBounds` opcodes of list `n` ask for, as `(top, left, bottom, right)` in the
    /// list's coordinates: the intersection of all of them.
    #[must_use]
    pub fn trim(&self, n: usize) -> Option<(u32, u32, u32, u32)> {
        let mut out: Option<(u32, u32, u32, u32)> = None;
        for e in self.list(n) {
            if let Opcode::TrimBounds {
                top,
                left,
                bottom,
                right,
            } = e.opcode
            {
                out = Some(match out {
                    None => (top, left, bottom, right),
                    Some((t, l, b, r)) => (t.max(top), l.max(left), b.min(bottom), r.min(right)),
                });
            }
        }
        out
    }

    fn parse_list(&mut self, list: u8, bytes: &[u8], spaces: ListSpaces) {
        let mut cur = Cursor::new(bytes);
        let Some(count) = cur.u32() else {
            self.not_applied.push(NotApplied {
                list,
                id: 0,
                reason: NotAppliedReason::Malformed,
            });
            return;
        };
        // An opcode needs 16 bytes of header: a count that cannot fit is cut to what can.
        let count = (count as usize).min(bytes.len() / 16);
        for _ in 0..count {
            let header = (|| Some((cur.u32()?, cur.skip(4)?, cur.u32()?, cur.u32()?)))();
            let Some((op_id, (), flags, len)) = header else {
                self.not_applied.push(NotApplied {
                    list,
                    id: 0,
                    reason: NotAppliedReason::Malformed,
                });
                return;
            };
            let Some(data) = cur.take(len as usize) else {
                // The rest of the list is cut off: the opcode cannot be read.
                if flags & 1 == 0 {
                    self.not_applied.push(NotApplied {
                        list,
                        id: op_id,
                        reason: NotAppliedReason::Malformed,
                    });
                }
                return;
            };
            let optional = flags & 1 != 0;
            let mut fail = |reason| {
                if !optional {
                    self.not_applied.push(NotApplied {
                        list,
                        id: op_id,
                        reason,
                    });
                }
            };
            if !(id::WARP_RECTILINEAR..=id::WARP_RECTILINEAR_2).contains(&op_id) {
                fail(NotAppliedReason::UnknownId);
                continue;
            }
            if !allowed(op_id, list) {
                fail(NotAppliedReason::Misplaced);
                continue;
            }
            match parse_opcode(op_id, data, list, spaces) {
                Some(opcode) => self.lists[usize::from(list) - 1].push(Entry {
                    list,
                    id: op_id,
                    flags,
                    opcode,
                }),
                None => fail(NotAppliedReason::Malformed),
            }
        }
    }
}

/// Whether an opcode with `id` may stand in list `list`.
fn allowed(op_id: u32, list: u8) -> bool {
    match op_id {
        // The lens warps act on the demosaiced image.
        id::WARP_RECTILINEAR | id::WARP_FISHEYE | id::WARP_RECTILINEAR_2 => list == 3,
        id::FIX_VIGNETTE_RADIAL => list >= 2,
        // Bad pixels are fixed on the integer samples as stored.
        id::FIX_BAD_PIXELS_CONSTANT | id::FIX_BAD_PIXELS_LIST => list == 1,
        _ => true,
    }
}

/// What the opcodes of a file say about the lens, per kind (`docs/38` section 8.3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LensKinds {
    /// A `GainMap` or `FixVignetteRadial` in list 2 or 3.
    pub vignetting: bool,
    /// A warp opcode in list 3.
    pub distortion: bool,
    /// A warp whose planes differ.
    pub chromatic_aberration: bool,
}

/// Whether a warp bends the green plane (the reference colour: plane 1, or the only plane). A
/// rectilinear warp whose green polynomial is `1` and whose tangential terms are zero moves nothing:
/// it carries a lateral CA (when its planes differ) and no distortion, and the kind falls back to
/// Sony's table (`docs/38` section 28). A fisheye warp is always a distortion.
#[must_use]
pub fn warp_has_distortion(op: &Opcode) -> bool {
    match op {
        Opcode::WarpRectilinear(w) => {
            w.planes
                .get(1)
                .or_else(|| w.planes.first())
                .is_some_and(|p| {
                    let mut ideal = [0.0; 15];
                    ideal[0] = 1.0;
                    p.tangential.iter().any(|k| k.abs() > 1e-12)
                        || p.radial
                            .iter()
                            .zip(&ideal)
                            .any(|(k, i)| (k - i).abs() > 1e-12)
                })
        }
        Opcode::WarpFisheye(_) => true,
        _ => false,
    }
}

/// Whether the planes of a warp differ from each other (a lateral colour correction).
#[must_use]
pub fn warp_has_ca(op: &Opcode) -> bool {
    match op {
        Opcode::WarpRectilinear(w) => w.planes.windows(2).any(|p| p[0] != p[1]),
        Opcode::WarpFisheye(w) => w.planes.windows(2).any(|p| p[0] != p[1]),
        _ => false,
    }
}

// ---------------------------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------------------------

/// A big-endian reader over a byte slice that never reads past its end.
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(n)?;
        let s = self.bytes.get(self.at..end)?;
        self.at = end;
        Some(s)
    }

    fn skip(&mut self, n: usize) -> Option<()> {
        self.take(n).map(|_| ())
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.at
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_be_bytes(self.take(4)?.try_into().ok()?))
    }

    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_be_bytes(self.take(2)?.try_into().ok()?))
    }

    fn f32(&mut self) -> Option<f32> {
        let v = f32::from_be_bytes(self.take(4)?.try_into().ok()?);
        v.is_finite().then_some(v)
    }

    fn f64(&mut self) -> Option<f64> {
        let v = f64::from_be_bytes(self.take(8)?.try_into().ok()?);
        v.is_finite().then_some(v)
    }

    fn f64s<const N: usize>(&mut self) -> Option<[f64; N]> {
        let mut out = [0.0; N];
        for v in &mut out {
            *v = self.f64()?;
        }
        Some(out)
    }

    fn done(&self) -> bool {
        self.at == self.bytes.len()
    }
}

fn area(cur: &mut Cursor<'_>, space: (u32, u32), planes: u32) -> Option<Area> {
    let a = Area {
        top: cur.u32()?,
        left: cur.u32()?,
        bottom: cur.u32()?,
        right: cur.u32()?,
        plane: cur.u32()?,
        planes: cur.u32()?,
        row_pitch: cur.u32()?,
        col_pitch: cur.u32()?,
    };
    let ok = a.top < a.bottom
        && a.left < a.right
        && a.bottom <= space.1
        && a.right <= space.0
        && a.planes >= 1
        && a.plane < planes
        && a.planes <= planes - a.plane
        && a.row_pitch >= 1
        && a.col_pitch >= 1
        && a.row_pitch <= a.bottom - a.top
        && a.col_pitch <= a.right - a.left;
    ok.then_some(a)
}

fn parse_opcode(op_id: u32, data: &[u8], list: u8, spaces: ListSpaces) -> Option<Opcode> {
    let (space, planes) = if list == 1 {
        (spaces.list1, spaces.raw_planes)
    } else if list == 2 {
        (spaces.active, spaces.raw_planes)
    } else {
        (spaces.active, spaces.colour_planes)
    };
    let mut cur = Cursor::new(data);
    let centre = |cur: &mut Cursor<'_>| -> Option<[f64; 2]> {
        let c: [f64; 2] = cur.f64s()?;
        c.iter().all(|v| (0.0..=1.0).contains(v)).then_some(c)
    };
    let op = match op_id {
        id::WARP_RECTILINEAR => {
            let n = cur.u32()?;
            if n == 0 || n > MAX_PLANES || (n != 1 && n != planes) {
                return None;
            }
            let mut out = Vec::new();
            for _ in 0..n {
                let k: [f64; 6] = cur.f64s()?;
                let mut radial = [0.0; 15];
                radial[0] = k[0];
                radial[2] = k[1];
                radial[4] = k[2];
                radial[6] = k[3];
                out.push(RectPlane {
                    radial,
                    tangential: [k[4], k[5]],
                    valid_range: [0.0, 1.0],
                });
            }
            Opcode::WarpRectilinear(WarpRect {
                planes: out,
                center: centre(&mut cur)?,
                reciprocal: false,
            })
        }
        id::WARP_RECTILINEAR_2 => {
            let n = cur.u32()?;
            if n == 0 || n > MAX_PLANES || (n != 1 && n != planes) {
                return None;
            }
            let mut out = Vec::new();
            for _ in 0..n {
                let radial: [f64; 15] = cur.f64s()?;
                let tangential: [f64; 2] = cur.f64s()?;
                let valid_range: [f64; 2] = cur.f64s()?;
                if !(0.0 <= valid_range[0]
                    && valid_range[0] < valid_range[1]
                    && valid_range[1] <= 1.0)
                {
                    return None;
                }
                out.push(RectPlane {
                    radial,
                    tangential,
                    valid_range,
                });
            }
            let center = centre(&mut cur)?;
            let reciprocal = cur.u32()? != 0;
            Opcode::WarpRectilinear(WarpRect {
                planes: out,
                center,
                reciprocal,
            })
        }
        id::WARP_FISHEYE => {
            let n = cur.u32()?;
            if n == 0 || n > MAX_PLANES || (n != 1 && n != planes) {
                return None;
            }
            let mut out = Vec::new();
            for _ in 0..n {
                out.push(cur.f64s::<4>()?);
            }
            Opcode::WarpFisheye(WarpFisheye {
                planes: out,
                center: centre(&mut cur)?,
            })
        }
        id::FIX_VIGNETTE_RADIAL => Opcode::FixVignetteRadial {
            k: cur.f64s()?,
            center: centre(&mut cur)?,
        },
        id::FIX_BAD_PIXELS_CONSTANT => Opcode::FixBadPixelsConstant {
            constant: cur.u32()?,
            bayer_phase: cur.u32().filter(|p| *p < 4)?,
        },
        id::FIX_BAD_PIXELS_LIST => {
            let bayer_phase = cur.u32().filter(|p| *p < 4)?;
            let n_points = cur.u32()? as usize;
            let n_rects = cur.u32()? as usize;
            // 8 bytes a point, 16 a rectangle: the counts must fit the bytes left.
            let need = n_points
                .checked_mul(8)?
                .checked_add(n_rects.checked_mul(16)?)?;
            if need != cur.remaining() {
                return None;
            }
            let mut points = Vec::with_capacity(n_points);
            for _ in 0..n_points {
                points.push((cur.u32()?, cur.u32()?));
            }
            let mut rects = Vec::with_capacity(n_rects);
            for _ in 0..n_rects {
                let r = [cur.u32()?, cur.u32()?, cur.u32()?, cur.u32()?];
                if r[0] >= r[2] || r[1] >= r[3] {
                    return None;
                }
                rects.push(r);
            }
            Opcode::FixBadPixelsList {
                bayer_phase,
                points,
                rects,
            }
        }
        id::TRIM_BOUNDS => {
            let (top, left, bottom, right) = (cur.u32()?, cur.u32()?, cur.u32()?, cur.u32()?);
            if top >= bottom || left >= right || bottom > space.1 || right > space.0 {
                return None;
            }
            Opcode::TrimBounds {
                top,
                left,
                bottom,
                right,
            }
        }
        id::MAP_TABLE => {
            let a = area(&mut cur, space, planes)?;
            let n = cur.u32()? as usize;
            if n == 0 || n > 65_536 || n.checked_mul(2)? != cur.remaining() {
                return None;
            }
            let mut table = Vec::with_capacity(n);
            for _ in 0..n {
                table.push(cur.u16()?);
            }
            Opcode::MapTable { area: a, table }
        }
        id::MAP_POLYNOMIAL => {
            let a = area(&mut cur, space, planes)?;
            let degree = cur.u32()?;
            if degree > MAX_POLY_DEGREE || (degree as usize + 1) * 8 != cur.remaining() {
                return None;
            }
            let mut coefficients = Vec::with_capacity(degree as usize + 1);
            for _ in 0..=degree {
                coefficients.push(cur.f64()?);
            }
            Opcode::MapPolynomial {
                area: a,
                coefficients,
            }
        }
        id::GAIN_MAP => {
            let a = area(&mut cur, space, planes)?;
            let (points_v, points_h) = (cur.u32()?, cur.u32()?);
            let (spacing_v, spacing_h) = (cur.f64()?, cur.f64()?);
            let (origin_v, origin_h) = (cur.f64()?, cur.f64()?);
            let map_planes = cur.u32()?;
            if points_v == 0 || points_h == 0 || map_planes == 0 || map_planes > MAX_PLANES {
                return None;
            }
            // The spacing of a dimension with one point is not used; with more it must be positive.
            if (points_v > 1 && spacing_v <= 0.0) || (points_h > 1 && spacing_h <= 0.0) {
                return None;
            }
            let n = (points_v as usize)
                .checked_mul(points_h as usize)?
                .checked_mul(map_planes as usize)?;
            if n.checked_mul(4)? != cur.remaining() {
                return None;
            }
            let mut gains = Vec::with_capacity(n);
            for _ in 0..n {
                gains.push(cur.f32()?);
            }
            Opcode::GainMap(GainMap {
                area: a,
                points_v,
                points_h,
                spacing_v,
                spacing_h,
                origin_v,
                origin_h,
                map_planes,
                gains,
            })
        }
        id::DELTA_PER_ROW | id::DELTA_PER_COLUMN | id::SCALE_PER_ROW | id::SCALE_PER_COLUMN => {
            let a = area(&mut cur, space, planes)?;
            let n = cur.u32()?;
            let want = if matches!(op_id, id::DELTA_PER_ROW | id::SCALE_PER_ROW) {
                a.rows()
            } else {
                a.cols()
            };
            if n != want || (n as usize).checked_mul(4)? != cur.remaining() {
                return None;
            }
            let mut values = Vec::with_capacity(n as usize);
            for _ in 0..n {
                values.push(cur.f32()?);
            }
            match op_id {
                id::DELTA_PER_ROW => Opcode::DeltaPerRow {
                    area: a,
                    deltas: values,
                },
                id::DELTA_PER_COLUMN => Opcode::DeltaPerColumn {
                    area: a,
                    deltas: values,
                },
                id::SCALE_PER_ROW => Opcode::ScalePerRow {
                    area: a,
                    scales: values,
                },
                _ => Opcode::ScalePerColumn {
                    area: a,
                    scales: values,
                },
            }
        }
        _ => return None,
    };
    cur.done().then_some(op)
}

// ---------------------------------------------------------------------------------------------
// List 1: the integer samples as stored
// ---------------------------------------------------------------------------------------------

/// Whether any opcode of list 1 touches the samples (everything but `TrimBounds`).
#[must_use]
pub fn list1_touches_samples(lists: &OpcodeLists) -> bool {
    lists
        .list(1)
        .iter()
        .any(|e| !matches!(e.opcode, Opcode::TrimBounds { .. }))
}

/// What [`apply_list1`] needs to know about the samples.
#[derive(Clone, Copy, Debug)]
pub struct SampleGrid {
    /// Width of the stored image in pixels.
    pub width: usize,
    /// Height of the stored image.
    pub height: usize,
    /// Samples per pixel (1 for a mosaic).
    pub planes: usize,
    /// The largest value a sample can hold on the scale the value opcodes use (65,535 for 16-bit
    /// data, 255 for 8-bit data).
    pub max_value: u32,
}

/// Applies the opcodes of list 1 to the `f32` samples of a floating-point or wide-integer file, in
/// file order. The lists have been through [`OpcodeLists::restrict_for_wide_samples`], so only the
/// bad pixel opcodes are left: a sample equal to the constant, or listed, is replaced by the mean
/// of its same-colour neighbours (summed in `f64` in a fixed order, rounded to `f32`).
pub fn apply_list1_f32(lists: &OpcodeLists, samples: &mut [f32], grid: SampleGrid) {
    if samples.len() != grid.width * grid.height * grid.planes {
        return;
    }
    for e in lists.list(1) {
        match &e.opcode {
            Opcode::FixBadPixelsConstant {
                constant,
                bayer_phase,
            } => fix_constant(samples, &grid, *constant as f32, *bayer_phase),
            Opcode::FixBadPixelsList {
                bayer_phase,
                points,
                rects,
            } => fix_list(samples, &grid, *bayer_phase, points, rects),
            _ => {}
        }
    }
}

/// A sample type the bad pixel opcodes repair: the mean of the good neighbours.
trait Repair: Copy + PartialEq {
    /// The mean of `values` (at least one), in the sample's own way of rounding.
    fn mean(values: &[Self]) -> Self;
}

impl Repair for u16 {
    fn mean(values: &[u16]) -> u16 {
        let count = values.len() as u32;
        let total: u32 = values.iter().map(|v| u32::from(*v)).sum();
        ((total + count / 2) / count) as u16
    }
}

impl Repair for f32 {
    fn mean(values: &[f32]) -> f32 {
        let total: f64 = values.iter().map(|v| f64::from(*v)).sum();
        (total / values.len() as f64) as f32
    }
}

/// Applies the opcodes of list 1 to the integer samples as stored, in file order, before the
/// linearization table and the levels. Files with floating-point or wide samples take
/// [`apply_list1_f32`] instead.
pub fn apply_list1(lists: &OpcodeLists, samples: &mut [u16], grid: SampleGrid) {
    if samples.len() != grid.width * grid.height * grid.planes {
        return;
    }
    for e in lists.list(1) {
        match &e.opcode {
            Opcode::FixBadPixelsConstant {
                constant,
                bayer_phase,
            } => {
                let bad = u16::try_from(*constant).unwrap_or(u16::MAX);
                // A constant above the sample range marks nothing.
                if u32::from(bad) == *constant {
                    fix_constant(samples, &grid, bad, *bayer_phase);
                }
            }
            Opcode::FixBadPixelsList {
                bayer_phase,
                points,
                rects,
            } => fix_list(samples, &grid, *bayer_phase, points, rects),
            Opcode::MapTable { area, table } => {
                let last = table.len() - 1;
                for_each_sample(samples, &grid, area, |v, _, _, _| {
                    table[usize::from(*v).min(last)]
                });
            }
            Opcode::MapPolynomial { area, coefficients } => {
                for_each_sample(samples, &grid, area, |v, _, _, _| {
                    scaled(*v, grid.max_value, |x| {
                        coefficients
                            .iter()
                            .rev()
                            .fold(0.0_f32, |acc, c| acc * x + *c as f32)
                    })
                });
            }
            Opcode::GainMap(map) => {
                let (iw, ih) = (grid.width as f64, grid.height as f64);
                let area = map.area;
                for_each_sample(samples, &grid, &area, |v, row, col, plane| {
                    let x = (f64::from(col) + 0.5) / iw;
                    let y = (f64::from(row) + 0.5) / ih;
                    let g = gain_map_at(map, x, y, plane);
                    scaled(*v, grid.max_value, |x| x * g as f32)
                });
            }
            Opcode::DeltaPerRow { area, deltas } => {
                for_each_sample(samples, &grid, area, |v, row, _, _| {
                    let i = ((row - area.top) / area.row_pitch) as usize;
                    let d = deltas.get(i).copied().unwrap_or(0.0);
                    delta_code(*v, grid.max_value, d)
                });
            }
            Opcode::DeltaPerColumn { area, deltas } => {
                for_each_sample(samples, &grid, area, |v, _, col, _| {
                    let i = ((col - area.left) / area.col_pitch) as usize;
                    let d = deltas.get(i).copied().unwrap_or(0.0);
                    delta_code(*v, grid.max_value, d)
                });
            }
            Opcode::ScalePerRow { area, scales } => {
                for_each_sample(samples, &grid, area, |v, row, _, _| {
                    let i = ((row - area.top) / area.row_pitch) as usize;
                    let s = scales.get(i).copied().unwrap_or(1.0);
                    scaled(*v, grid.max_value, |x| x * s)
                });
            }
            Opcode::ScalePerColumn { area, scales } => {
                for_each_sample(samples, &grid, area, |v, _, col, _| {
                    let i = ((col - area.left) / area.col_pitch) as usize;
                    let s = scales.get(i).copied().unwrap_or(1.0);
                    scaled(*v, grid.max_value, |x| x * s)
                });
            }
            // Cropped at the probe; nothing to do on the samples.
            Opcode::TrimBounds { .. } => {}
            // The checks of `allowed` keep these out of list 1.
            Opcode::WarpRectilinear(_)
            | Opcode::WarpFisheye(_)
            | Opcode::FixVignetteRadial { .. } => {}
        }
    }
}

/// Runs `f` on a code as the DNG SDK does: as a 32-bit float on the 0 to 1 scale of the code range,
/// then back with rounding (so the result agrees with the SDK to the last code).
fn scaled(v: u16, max: u32, f: impl FnOnce(f32) -> f32) -> u16 {
    let m = max as f32;
    let x = f(f32::from(v) * (1.0 / m)).clamp(0.0, 1.0);
    ((x * m + 0.5) as u32).min(max) as u16
}

/// A delta of list 1 is in codes (the opcode divides it by the code range before adding it).
fn delta_code(v: u16, max: u32, delta: f32) -> u16 {
    scaled(v, max, |x| x + delta * (1.0 / max as f32))
}

/// Calls `f(value, row, col, plane)` for every sample of `area` and stores what it returns.
fn for_each_sample<F>(samples: &mut [u16], grid: &SampleGrid, area: &Area, mut f: F)
where
    F: FnMut(&u16, u32, u32, u32) -> u16,
{
    let mut row = area.top;
    while row < area.bottom {
        let mut col = area.left;
        while col < area.right {
            let base = (row as usize * grid.width + col as usize) * grid.planes;
            for p in area.plane..area.plane + area.planes {
                let at = base + p as usize;
                if let Some(v) = samples.get_mut(at) {
                    *v = f(v, row, col, p);
                }
            }
            col += area.col_pitch;
        }
        row += area.row_pitch;
    }
}

/// Whether the pixel at `(row, col)` is a green one of the Bayer phase `phase`.
fn is_green(row: usize, col: usize, phase: u32) -> bool {
    (row + col + phase as usize + (phase as usize >> 1)) & 1 == 0
}

/// The offsets of the same-colour neighbours of a pixel of a Bayer mosaic: the four diagonal
/// neighbours of a green pixel, the four at distance 2 of a red or blue one.
fn neighbour_steps(green: bool) -> [(isize, isize); 4] {
    if green {
        [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    } else {
        [(-2, 0), (2, 0), (0, -2), (0, 2)]
    }
}

fn fix_constant<T: Repair>(samples: &mut [T], grid: &SampleGrid, bad: T, phase: u32) {
    if grid.planes != 1 {
        return;
    }
    let (w, h) = (grid.width, grid.height);
    let src = samples.to_vec();
    for row in 0..h {
        for col in 0..w {
            if src[row * w + col] != bad {
                continue;
            }
            let mut good = [bad; 4];
            let mut count = 0usize;
            for (dr, dc) in neighbour_steps(is_green(row, col, phase)) {
                let (r, c) = (row as isize + dr, col as isize + dc);
                if r < 0 || c < 0 || r as usize >= h || c as usize >= w {
                    continue;
                }
                let v = src[r as usize * w + c as usize];
                if v != bad {
                    good[count] = v;
                    count += 1;
                }
            }
            if count > 0 {
                samples[row * w + col] = T::mean(&good[..count]);
            }
        }
    }
}

/// How far a search for a good neighbour goes beyond a bad rectangle, in steps.
const BAD_SEARCH_STEPS: isize = 64;

fn fix_list<T: Repair>(
    samples: &mut [T],
    grid: &SampleGrid,
    phase: u32,
    points: &[(u32, u32)],
    rects: &[[u32; 4]],
) {
    if grid.planes != 1 {
        return;
    }
    let (w, h) = (grid.width, grid.height);
    let mut bad = vec![false; w * h];
    let mut list: Vec<(usize, usize)> = Vec::new();
    let mut mark = |row: usize, col: usize, list: &mut Vec<(usize, usize)>| {
        if row < h && col < w && !bad[row * w + col] {
            bad[row * w + col] = true;
            list.push((row, col));
        }
    };
    for &(row, col) in points {
        mark(row as usize, col as usize, &mut list);
    }
    for r in rects {
        for row in r[0] as usize..(r[2] as usize).min(h) {
            for col in r[1] as usize..(r[3] as usize).min(w) {
                mark(row, col, &mut list);
            }
        }
    }
    list.sort_unstable();
    let src = samples.to_vec();
    for (row, col) in list {
        let mut good = [src[row * w + col]; 4];
        let mut count = 0usize;
        for (dr, dc) in neighbour_steps(is_green(row, col, phase)) {
            // The nearest good pixel of the same colour in this direction.
            for k in 1..=BAD_SEARCH_STEPS {
                let (r, c) = (row as isize + k * dr, col as isize + k * dc);
                if r < 0 || c < 0 || r as usize >= h || c as usize >= w {
                    break;
                }
                let at = r as usize * w + c as usize;
                if !bad[at] {
                    good[count] = src[at];
                    count += 1;
                    break;
                }
            }
        }
        if count > 0 {
            samples[row * w + col] = T::mean(&good[..count]);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// GainMap, shared with the stages that run on float data
// ---------------------------------------------------------------------------------------------

/// The gain of `map` at the position `(x, y)` inside its area, given as fractions of the area's
/// width and height (0 at the first pixel's edge), for the plane `plane` of the image: bilinear
/// between the map points, held at the first and last point beyond them.
#[must_use]
pub fn gain_map_at(map: &GainMap, x: f64, y: f64, plane: u32) -> f64 {
    let mp = (plane.saturating_sub(map.area.plane)).min(map.map_planes - 1) as usize;
    let (nv, nh) = (map.points_v as usize, map.points_h as usize);
    let axis = |pos: f64, origin: f64, spacing: f64, n: usize| -> (usize, usize, f64) {
        if n == 1 {
            return (0, 0, 0.0);
        }
        let t = ((pos - origin) / spacing).clamp(0.0, (n - 1) as f64);
        let i = (t.floor() as usize).min(n - 2);
        (i, i + 1, t - i as f64)
    };
    let (v0, v1, fv) = axis(y, map.origin_v, map.spacing_v, nv);
    let (h0, h1, fh) = axis(x, map.origin_h, map.spacing_h, nh);
    let g = |v: usize, h: usize| f64::from(map.gains[(v * nh + h) * map.map_planes as usize + mp]);
    let top = g(v0, h0) + (g(v0, h1) - g(v0, h0)) * fh;
    let bottom = g(v1, h0) + (g(v1, h1) - g(v1, h0)) * fh;
    top + (bottom - top) * fv
}
