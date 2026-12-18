//! A DNG's opcodes as the plan's lens source (`docs/38-dng-input.md` sections 8.1 and 8.3).
//!
//! `ym_raw::dng::opcodes` reads the three lists; this module turns what they carry into the
//! evaluable types of `ym_gpu::cpu` (`OpcodeStage`, `WarpModel`) and applies the one-source rule per
//! kind of lens correction: a kind the file's opcodes carry (vignetting, distortion, lateral CA) comes
//! from them and the Sony table of that kind is not read; a kind they do not carry falls back to the
//! Sony tables, when the file has them (`RawPlan::new` builds the Sony tags first).

use ym_gpu::cpu::opcode::{GainMapOp, OpArea, OpcodeStage, ValueOp};
use ym_gpu::cpu::warp::{RectilinearPlane, WarpKind, WarpModel};
use ym_raw::decode::RawImage;
use ym_raw::dng::opcodes::{self, Area, Opcode};

use crate::auto::ImageArea;

/// What the opcodes of a file give the raw stages of a photo.
#[derive(Clone, Debug, Default)]
pub struct OpcodeSource {
    /// The value opcodes of `OpcodeList2` (R1/R3 stage).
    pub list2: Option<OpcodeStage>,
    /// The value opcodes of `OpcodeList3` (R6b).
    pub list3: Option<OpcodeStage>,
    /// The lens warp of `OpcodeList3` (R9).
    pub warp: Option<WarpModel>,
    /// The kinds of lens correction the opcodes carry.
    pub kinds: opcodes::LensKinds,
    /// A mandatory opcode of the file is not applied.
    pub not_applied: bool,
}

fn area(a: &Area) -> OpArea {
    OpArea {
        top: a.top,
        left: a.left,
        bottom: a.bottom,
        right: a.right,
        plane: a.plane,
        planes: a.planes,
        row_pitch: a.row_pitch,
        col_pitch: a.col_pitch,
    }
}

/// The value opcode of `op`, if it is one (the warps and the opcodes of list 1 are not).
fn value_op(op: &Opcode) -> Option<ValueOp> {
    Some(match op {
        Opcode::DeltaPerRow { area: a, deltas } => ValueOp::DeltaPerRow(area(a), deltas.clone()),
        Opcode::DeltaPerColumn { area: a, deltas } => {
            ValueOp::DeltaPerColumn(area(a), deltas.clone())
        }
        Opcode::ScalePerRow { area: a, scales } => ValueOp::ScalePerRow(area(a), scales.clone()),
        Opcode::ScalePerColumn { area: a, scales } => {
            ValueOp::ScalePerColumn(area(a), scales.clone())
        }
        Opcode::MapTable { area: a, table } => ValueOp::MapTable(area(a), table.clone()),
        Opcode::MapPolynomial {
            area: a,
            coefficients,
        } => ValueOp::MapPolynomial(area(a), coefficients.clone()),
        Opcode::GainMap(m) => ValueOp::GainMap(GainMapOp {
            area: area(&m.area),
            points_v: m.points_v as usize,
            points_h: m.points_h as usize,
            spacing_v: m.spacing_v,
            spacing_h: m.spacing_h,
            origin_v: m.origin_v,
            origin_h: m.origin_h,
            map_planes: m.map_planes as usize,
            gains: m.gains.clone(),
        }),
        Opcode::FixVignetteRadial { k, center } => ValueOp::FixVignetteRadial {
            k: *k,
            centre: *center,
        },
        _ => return None,
    })
}

/// The warp of `op` on an image of `space` pixels with the frame at `offset`.
fn warp_of(op: &Opcode, space: (usize, usize), offset: (usize, usize)) -> Option<WarpModel> {
    let (kind, centre) = match op {
        Opcode::WarpRectilinear(w) => (
            WarpKind::Rectilinear {
                planes: w
                    .planes
                    .iter()
                    .map(|p| RectilinearPlane {
                        radial: p.radial,
                        tangential: p.tangential,
                        valid_range: p.valid_range,
                    })
                    .collect(),
                reciprocal: w.reciprocal,
            },
            w.center,
        ),
        Opcode::WarpFisheye(w) => (
            WarpKind::Fisheye {
                planes: w.planes.clone(),
            },
            w.center,
        ),
        _ => return None,
    };
    WarpModel::new(kind, centre, space.0, space.1, offset)
}

impl OpcodeSource {
    /// What the opcodes of `raw` give a frame cut from the readout at `area`. `None` for a file
    /// that is not a DNG or has no opcode list. `with_value_ops` is false for a camera-processed
    /// frame (the value opcodes see a mosaic or are of no use to a finished image).
    #[must_use]
    pub fn of(raw: &RawImage, area: ImageArea, with_value_ops: bool) -> Option<OpcodeSource> {
        let info = raw.meta.dng.as_ref()?;
        let lists = &info.opcodes;
        if lists.is_empty() && !lists.has_not_applied() {
            return None;
        }
        let active = info.active_area;
        let space = (active.width as usize, active.height as usize);
        let offset = (
            area.x.saturating_sub(active.x as usize),
            area.y.saturating_sub(active.y as usize),
        );
        let integer = matches!(
            info.sample_format,
            ym_raw::dng::samples::SampleFormat::UnsignedInt
        );
        Some(OpcodeSource::from_lists(
            lists,
            space,
            offset,
            integer,
            with_value_ops,
        ))
    }

    /// What the opcode lists give an image of `space` pixels (the active area) of which the frame
    /// starts at `offset`. `integer` is true for a file of integer samples (a delta is in codes).
    #[must_use]
    pub fn from_lists(
        lists: &opcodes::OpcodeLists,
        space: (usize, usize),
        offset: (usize, usize),
        integer: bool,
        with_value_ops: bool,
    ) -> OpcodeSource {
        let mut list2 = Vec::new();
        let mut list3 = Vec::new();
        let mut warp = None;
        for e in lists.list(2) {
            if let Some(v) = value_op(&e.opcode) {
                list2.push(v);
            }
        }
        for e in lists.list(3) {
            if let Some(v) = value_op(&e.opcode) {
                list3.push(v);
            } else if warp.is_none() {
                warp = warp_of(&e.opcode, space, offset);
            }
        }
        let stage = |ops: Vec<ValueOp>| {
            (with_value_ops && !ops.is_empty())
                .then(|| OpcodeStage::new(ops, space.0, space.1, offset, integer))
        };
        let kinds = lists.lens_kinds();
        OpcodeSource {
            list2: stage(list2),
            list3: stage(list3),
            // A warp the model cannot take (a size of zero) is not applied.
            not_applied: lists.has_not_applied() || (kinds.distortion && warp.is_none()),
            warp,
            kinds,
        }
    }
}
