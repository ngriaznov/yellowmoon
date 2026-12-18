//! Which source corrects the lens of a DNG (`docs/38-dng-input.md` section 8.3, task DN-06).
//!
//! A DNG can say the same thing twice: its opcode lists (a converter turns Sony's tables into
//! `WarpRectilinear`; phones write `GainMap` and `FixVignetteRadial` themselves) and, for a Sony
//! photo, Sony's own tables in the private data. Applying both would correct twice. The rule, per
//! kind of correction:
//!
//! 1. **The file's opcodes win for their kind.** The opcode is the file's statement in the file's
//!    own coordinates, after whatever the converter cropped; a table from a maker note is only
//!    valid for the original frame. **Exception, the Sony route** ([`super::sony::takes_sony_route`]):
//!    a photo we can see is Sony goes through the Sony pipeline, so Sony's table of a kind wins over
//!    an opcode of that kind and the opcodes serve only the kinds the file has no table for (the
//!    owner, 2026-12-18, `docs/38` section 8.3). An opcode left unused for that reason is not a
//!    correction "not applied".
//! 2. **A kind the file has no opcode for falls back to Sony's tables** when the file has them.
//! 3. **Kinds never mix**: vignetting from an opcode with distortion from a table is allowed;
//!    half of one kind from each is not.
//!
//! The opcodes themselves are applied by `DN-10` ([`OPCODE_LENS_APPLIED`]).

use serde::{Deserialize, Serialize};

use crate::metadata::LensTags;

/// Whether the opcode readers of `DN-10` apply lens opcodes. While false, a kind whose source is
/// an opcode still uses Sony's table of that kind when the file has one, as its ARW would. `DN-10`
/// sets it to true: the opcodes are applied (`docs/38` section 28), so a kind an opcode carries
/// leaves Sony's table of that kind unused.
pub const OPCODE_LENS_APPLIED: bool = true;

/// `FixVignetteRadial`.
pub const OPCODE_FIX_VIGNETTE_RADIAL: u32 = 3;
/// `GainMap`.
pub const OPCODE_GAIN_MAP: u32 = 9;
/// `WarpRectilinear`.
pub const OPCODE_WARP_RECTILINEAR: u32 = 1;
/// `WarpFisheye`.
pub const OPCODE_WARP_FISHEYE: u32 = 2;
/// `WarpRectilinear2`.
pub const OPCODE_WARP_RECTILINEAR_2: u32 = 14;

/// Where one kind of lens correction comes from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LensSource {
    /// The file has neither an opcode nor a table for this kind.
    #[default]
    None,
    /// An opcode of the file.
    Opcode,
    /// Sony's table from the private data.
    SonyTables,
}

/// One source per kind of lens correction (`docs/38` section 8.3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LensPlan {
    /// Vignetting: `GainMap` or `FixVignetteRadial` in list 2 or 3, or Sony's table.
    pub vignetting: LensSource,
    /// Distortion: a warp opcode, or Sony's table.
    pub distortion: LensSource,
    /// Lateral chromatic aberration: the difference between the planes of a warp opcode, or
    /// Sony's table.
    pub chromatic_aberration: LensSource,
}

/// Which kinds the opcode lists of a file hold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpcodeKinds {
    /// A `GainMap` or `FixVignetteRadial` in list 2 or 3.
    pub vignetting: bool,
    /// A warp opcode.
    pub distortion: bool,
    /// A warp opcode whose planes do not all have the same coefficients.
    pub chromatic_aberration: bool,
}

fn be32(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

/// The kinds that the opcode lists `[list 1, list 2, list 3]` hold. A list that is cut off or
/// garbled stops the scan of that list (what was read before stays); nothing here is an error.
pub fn opcode_kinds(lists: &[Vec<u8>; 3]) -> OpcodeKinds {
    let mut kinds = OpcodeKinds::default();
    // Vignetting opcodes act in list 2 (on the mosaic) or list 3; warps only in list 3, but a
    // warp in another list is still the file's statement about its lens, so all lists count.
    for list in lists {
        let Some(count) = be32(list, 0) else {
            continue;
        };
        let mut at = 4usize;
        for _ in 0..count.min(4096) {
            let (Some(id), Some(byte_count)) = (be32(list, at), be32(list, at + 12)) else {
                break;
            };
            let data_at = at + 16;
            let Some(end) = data_at.checked_add(byte_count as usize) else {
                break;
            };
            let Some(data) = list.get(data_at..end) else {
                break;
            };
            match id {
                OPCODE_FIX_VIGNETTE_RADIAL | OPCODE_GAIN_MAP => kinds.vignetting = true,
                OPCODE_WARP_RECTILINEAR | OPCODE_WARP_FISHEYE | OPCODE_WARP_RECTILINEAR_2 => {
                    kinds.distortion = true;
                    kinds.chromatic_aberration |= warp_planes_differ(data);
                }
                _ => {}
            }
            at = end;
        }
    }
    kinds
}

/// Whether the planes of a warp opcode's data differ. The data is the plane count, then one block
/// of coefficients per plane, then the optical centre (two doubles), whatever the warp's
/// coefficient count is; the blocks are compared as bytes.
fn warp_planes_differ(data: &[u8]) -> bool {
    let Some(planes) = be32(data, 0).map(|p| p as usize) else {
        return false;
    };
    let Some(body) = data.len().checked_sub(4 + 16) else {
        return false;
    };
    if planes < 2 || body == 0 || body % planes != 0 {
        return false;
    }
    let block = body / planes;
    let blocks: Vec<&[u8]> = data[4..4 + body].chunks_exact(block).collect();
    blocks.windows(2).any(|pair| pair[0] != pair[1])
}

impl LensPlan {
    /// The plan for a file whose opcode lists hold `opcodes` and whose private data holds
    /// `tables` (Sony's tables, `None` for a file without them). On the Sony route
    /// (`sony_route`) a table wins over an opcode of its kind; elsewhere the opcode wins.
    pub fn new(opcodes: OpcodeKinds, tables: Option<&LensTags>, sony_route: bool) -> Self {
        let pick = |opcode: bool, table: bool| match (opcode, table) {
            (_, true) if sony_route => LensSource::SonyTables,
            (true, _) => LensSource::Opcode,
            (false, true) => LensSource::SonyTables,
            (false, false) => LensSource::None,
        };
        // Sony's chromatic aberration table and distortion table are separate tags; the warp
        // opcode folds both into its planes, so an opcode with equal planes (no CA) still leaves
        // the CA table as the source of that kind.
        Self {
            vignetting: pick(
                opcodes.vignetting,
                tables.is_some_and(|t| t.vignetting.is_some()),
            ),
            distortion: pick(
                opcodes.distortion,
                tables.is_some_and(|t| t.distortion.is_some()),
            ),
            chromatic_aberration: pick(
                opcodes.chromatic_aberration,
                tables.is_some_and(|t| t.chromatic_aberration.is_some()),
            ),
        }
    }

    /// The plan of a probed file with `tables` as its Sony tables (the file's own, or whatever the
    /// caller holds for it): the opcode kinds of its lists and its route.
    pub fn of(info: &super::DngInfo, tables: Option<&LensTags>) -> Self {
        let kinds = info.opcodes.lens_kinds();
        Self::new(
            OpcodeKinds {
                vignetting: kinds.vignetting,
                distortion: kinds.distortion,
                chromatic_aberration: kinds.chromatic_aberration,
            },
            tables,
            super::sony::takes_sony_route(info),
        )
    }

    /// True when no kind has a source.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Sony's tables that stay in use for the pipeline's own lens correction: those of the kinds
    /// whose source is the tables (and, while the opcodes are not applied
    /// ([`OPCODE_LENS_APPLIED`]), those of the kinds an opcode takes over).
    pub fn tables_to_use(&self, tables: Option<&LensTags>) -> Option<LensTags> {
        let tables = tables?;
        let keep = |source: LensSource| {
            source == LensSource::SonyTables
                || (source == LensSource::Opcode && !OPCODE_LENS_APPLIED)
        };
        let out = LensTags {
            vignetting: tables.vignetting.clone().filter(|_| keep(self.vignetting)),
            chromatic_aberration: tables
                .chromatic_aberration
                .clone()
                .filter(|_| keep(self.chromatic_aberration)),
            distortion: tables.distortion.clone().filter(|_| keep(self.distortion)),
        };
        (!out.is_empty()).then_some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::LensTable;

    fn opcode(id: u32, data: &[u8]) -> Vec<u8> {
        let mut out = id.to_be_bytes().to_vec();
        out.extend_from_slice(&0x0100_0300u32.to_be_bytes()); // DNG version
        out.extend_from_slice(&1u32.to_be_bytes()); // flags: optional
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(data);
        out
    }

    fn list(opcodes: &[Vec<u8>]) -> Vec<u8> {
        let mut out = (opcodes.len() as u32).to_be_bytes().to_vec();
        for o in opcodes {
            out.extend_from_slice(o);
        }
        out
    }

    /// `WarpRectilinear` data: `planes` blocks of six doubles then the centre.
    fn warp(blocks: &[f64]) -> Vec<u8> {
        let mut data = (blocks.len() as u32).to_be_bytes().to_vec();
        for b in blocks {
            for k in 0..6 {
                data.extend_from_slice(&(b + f64::from(k) * 0.001).to_be_bytes());
            }
        }
        data.extend_from_slice(&0.5f64.to_be_bytes());
        data.extend_from_slice(&0.5f64.to_be_bytes());
        data
    }

    fn tables(v: bool, d: bool, c: bool) -> LensTags {
        let t = || Some(LensTable { raw: vec![1, 2] });
        LensTags {
            vignetting: v.then(t).flatten(),
            distortion: d.then(t).flatten(),
            chromatic_aberration: c.then(t).flatten(),
        }
    }

    #[test]
    fn a_converter_warp_holds_distortion_and_chromatic_aberration_not_vignetting() {
        let lists = [
            Vec::new(),
            Vec::new(),
            list(&[opcode(OPCODE_WARP_RECTILINEAR, &warp(&[1.0, 1.01, 0.99]))]),
        ];
        let kinds = opcode_kinds(&lists);
        assert_eq!(
            kinds,
            OpcodeKinds {
                vignetting: false,
                distortion: true,
                chromatic_aberration: true
            }
        );
        let plan = LensPlan::new(kinds, Some(&tables(true, true, true)), false);
        assert_eq!(plan.vignetting, LensSource::SonyTables);
        assert_eq!(plan.distortion, LensSource::Opcode);
        assert_eq!(plan.chromatic_aberration, LensSource::Opcode);
    }

    #[test]
    fn a_warp_with_equal_planes_has_no_chromatic_aberration() {
        let lists = [
            Vec::new(),
            Vec::new(),
            list(&[opcode(OPCODE_WARP_RECTILINEAR, &warp(&[1.0, 1.0, 1.0]))]),
        ];
        let kinds = opcode_kinds(&lists);
        assert!(kinds.distortion && !kinds.chromatic_aberration);
        let plan = LensPlan::new(kinds, Some(&tables(false, true, true)), false);
        assert_eq!(plan.chromatic_aberration, LensSource::SonyTables);
    }

    #[test]
    fn vignetting_opcodes_and_no_tables() {
        for id in [OPCODE_GAIN_MAP, OPCODE_FIX_VIGNETTE_RADIAL] {
            let lists = [Vec::new(), list(&[opcode(id, &[0; 8])]), Vec::new()];
            let plan = LensPlan::new(opcode_kinds(&lists), None, false);
            assert_eq!(plan.vignetting, LensSource::Opcode);
            assert_eq!(plan.distortion, LensSource::None);
        }
        assert!(LensPlan::new(OpcodeKinds::default(), None, false).is_empty());
    }

    #[test]
    fn damaged_lists_read_what_comes_before_the_damage() {
        let good = opcode(OPCODE_GAIN_MAP, &[0; 4]);
        let mut bad = opcode(OPCODE_WARP_RECTILINEAR, &warp(&[1.0, 2.0]));
        bad.truncate(bad.len() - 5);
        let lists = [list(&[good.clone(), bad]), Vec::new(), vec![0, 0]];
        let kinds = opcode_kinds(&lists);
        assert!(kinds.vignetting && !kinds.distortion);
        assert_eq!(
            opcode_kinds(&[vec![0xFF; 3], Vec::new(), Vec::new()]),
            OpcodeKinds::default()
        );
        // A count far past the data stops at the end of the data.
        let mut huge = u32::MAX.to_be_bytes().to_vec();
        huge.extend_from_slice(&good);
        assert!(opcode_kinds(&[huge, Vec::new(), Vec::new()]).vignetting);
    }

    #[test]
    fn a_kind_an_opcode_takes_over_leaves_its_table_unused() {
        let all = tables(true, true, true);
        let plan = LensPlan {
            vignetting: LensSource::SonyTables,
            distortion: LensSource::Opcode,
            chromatic_aberration: LensSource::Opcode,
        };
        let kept = plan.tables_to_use(Some(&all)).expect("tables");
        assert_eq!(
            kept,
            LensTags {
                vignetting: all.vignetting.clone(),
                ..LensTags::default()
            }
        );
        assert_eq!(plan.tables_to_use(None), None);
        assert_eq!(LensPlan::default().tables_to_use(Some(&all)), None);
    }

    #[test]
    fn on_the_sony_route_a_table_wins_over_an_opcode_of_its_kind() {
        let kinds = OpcodeKinds {
            vignetting: true,
            distortion: true,
            chromatic_aberration: true,
        };
        // Every kind has a table: Sony's tables for all three.
        let plan = LensPlan::new(kinds, Some(&tables(true, true, true)), true);
        assert_eq!(plan.vignetting, LensSource::SonyTables);
        assert_eq!(plan.distortion, LensSource::SonyTables);
        assert_eq!(plan.chromatic_aberration, LensSource::SonyTables);
        // A kind the tables lack comes from the opcodes; kinds never mix within one kind.
        let plan = LensPlan::new(kinds, Some(&tables(false, true, false)), true);
        assert_eq!(plan.vignetting, LensSource::Opcode);
        assert_eq!(plan.distortion, LensSource::SonyTables);
        assert_eq!(plan.chromatic_aberration, LensSource::Opcode);
        // No tables at all: the opcodes, as on any other file.
        let plan = LensPlan::new(kinds, None, true);
        assert_eq!(plan.vignetting, LensSource::Opcode);
        // Elsewhere the opcodes win.
        let plan = LensPlan::new(kinds, Some(&tables(true, true, true)), false);
        assert_eq!(plan.distortion, LensSource::Opcode);
    }
}
