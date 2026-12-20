//! The Sony data inside `DNGPrivateData` (`docs/38-dng-input.md` section 4.1, task DN-06).
//!
//! Adobe's converter writes tag 0xC634 as `Adobe\0` followed by sub-blocks, each a 4-character
//! name, a 4-byte big-endian length and the data. Two of them come from the ARW:
//!
//! | Block | Holds |
//! |---|---|
//! | `MakN` | the original Sony maker note |
//! | `SR2 ` | the SR2Private directory and the encrypted SR2 sub-IFD |
//!
//! Both start with a 2-byte byte-order mark (`II` or `MM`) of the data that follows and a 4-byte
//! **original offset, big-endian whatever the mark says**: the position the data had in the ARW.
//! Every offset inside the data is a position in the ARW, so reading rebases it by subtracting the
//! original offset. The two readers below are the ARW path's own ([`crate::makernote`] and
//! [`crate::sr2`]) pointed at the block; there is no second Sony parser.
//!
//! Everything that does not parse reads as absent: a file whose block is missing, cut off or
//! garbled is still a DNG, and the identity falls back to the model string.

use super::cfa::PlaneColor;
use super::probe::{
    COMPRESSION_DEFLATE, COMPRESSION_LJPEG, COMPRESSION_NONE, DngInfo, DngKind, RawLayout,
};
use crate::layout::CfaPattern;
use crate::makernote::{self, SonyMakerNote};
use crate::sr2::{self, Sr2Data};
use crate::tiff::{ByteOrder, MemSource, Tiff};

/// The tag that holds the private data.
const ADOBE_MAGIC: &[u8; 6] = b"Adobe\0";

/// The Sony data found in a DNG's private data.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SonyPrivate {
    /// The original maker note (`MakN`): model ID, ARW version, ISO and focus. The preview
    /// location of the note is never set: it is a position in the ARW.
    pub maker: Option<SonyMakerNote>,
    /// The SR2 data (`SR2 `): the ARW's black level, white level, white balance gains and lens
    /// tables, as the ARW path reads them.
    pub sr2: Option<Sr2Data>,
}

impl SonyPrivate {
    /// True when the private data holds a Sony maker note.
    pub fn is_sony(&self) -> bool {
        self.maker.is_some()
    }
}

/// One sub-block of the private data.
struct SubBlock<'a> {
    name: [u8; 4],
    data: &'a [u8],
}

/// Walks the sub-blocks of `private`. A block whose length goes past the end of the data stops
/// the walk (the blocks before it are kept).
fn sub_blocks(private: &[u8]) -> Vec<SubBlock<'_>> {
    let mut out = Vec::new();
    let Some(mut rest) = private.strip_prefix(ADOBE_MAGIC.as_slice()) else {
        return out;
    };
    // The format has no count: blocks until the data ends. Real files have two.
    while out.len() < 64 && rest.len() >= 8 {
        let name = [rest[0], rest[1], rest[2], rest[3]];
        let length = u32::from_be_bytes([rest[4], rest[5], rest[6], rest[7]]) as usize;
        let Some(data) = rest.get(8..).and_then(|body| body.get(..length)) else {
            break;
        };
        out.push(SubBlock { name, data });
        rest = &rest[8 + length..];
    }
    out
}

/// The byte order, the original offset and the data of a `MakN` or `SR2 ` block.
fn split_block(block: &[u8]) -> Option<(ByteOrder, u32, &[u8])> {
    let order = match block.get(..2)? {
        b"II" => ByteOrder::Little,
        b"MM" => ByteOrder::Big,
        _ => return None,
    };
    // Big-endian whatever the mark says: read as little-endian it gives absurd values.
    let original = u32::from_be_bytes(block.get(2..6)?.try_into().ok()?);
    Some((order, original, block.get(6..)?))
}

/// Reads the Sony maker note of a `MakN` block's data.
fn read_maker_note(block: &[u8]) -> Option<SonyMakerNote> {
    let (order, original, note) = split_block(block)?;
    let source = MemSource(note);
    let tiff = Tiff::headerless(&source, order, u64::from(original));
    // A modern note is headerless and the DNG says nothing about the maker, so it is read as a
    // Sony family note: a note that is not Sony's has no model ID and no known table, and reads
    // as nothing (`is_sony` below asks for a model ID).
    let found = makernote::parse_at(&tiff, 0, note.len() as u64, true, false)?;
    // A directory that parses by chance is not a Sony note: Sony's carries the model ID
    // (0xB001), and older bodies a header that `parse_at` checks itself.
    (found.model_id.is_some() || found.file_format.is_some()).then_some(found)
}

/// Reads what the Sony blocks of `private` (the value of `DNGPrivateData`) hold.
pub fn read_private(private: &[u8]) -> SonyPrivate {
    let mut out = SonyPrivate::default();
    for block in sub_blocks(private) {
        match &block.name {
            b"MakN" if out.maker.is_none() => out.maker = read_maker_note(block.data),
            b"SR2 " if out.sr2.is_none() => {
                out.sr2 = split_block(block.data)
                    .and_then(|(_, original, data)| sr2::read_embedded(data, original));
            }
            _ => {}
        }
    }
    out
}

/// True when the file takes the Sony route: a Sony photo whose mosaic the camera recorded, stored
/// uncompressed, as lossless JPEG or as Deflate (`docs/38` section 4.3). A LinearRaw file from a
/// Sony body (the converter demosaiced it) is a Sony photo for its name and noise and takes the
/// matrix route for its colour. So does a mosaic that is not a three-colour Bayer one (the
/// four-colour RGBE sensor of the DSC-F828): the Sony pipeline knows Bayer mosaics only, and a
/// four-colour file's colour is in its matrices (`docs/38` section 35).
pub fn takes_sony_route(info: &DngInfo) -> bool {
    info.kind == DngKind::Sony
        && matches!(&info.layout, RawLayout::Cfa(cfa) if cfa.reduced().bayer_roles().is_some())
        && matches!(
            info.compression,
            COMPRESSION_NONE | COMPRESSION_LJPEG | COMPRESSION_DEFLATE
        )
}

/// The as-shot white balance of a Sony DNG in the shape the ARW path stores it: gains per
/// position of the 2 by 2 mosaic, green at 1024 (`RawMetadata::wb_as_shot`).
///
/// The DNG's `AsShotNeutral` comes first (`docs/38` section 4.2): the gain of a plane is the
/// neutral of green over the neutral of the plane. When it is missing or not usable, the gains of
/// the SR2 block are the ones the ARW path reads (their order is red, green, green, blue).
pub(crate) fn as_shot_gains(info: &DngInfo, cfa: CfaPattern) -> Option<([f32; 4], WbSource)> {
    let from_neutral = || -> Option<[f32; 4]> {
        let RawLayout::Cfa(layout) = &info.layout else {
            return None;
        };
        let neutral = info.colour.as_shot_neutral.as_deref()?;
        if neutral.len() != usize::from(layout.planes)
            || neutral.iter().any(|n| !n.is_finite() || *n <= 0.0)
        {
            return None;
        }
        let green = layout
            .plane_colors
            .iter()
            .position(|c| *c == PlaneColor::Green)?;
        let mut gains = [0f32; 4];
        for (position, gain) in gains.iter_mut().enumerate() {
            let (x, y) = (position as u32 & 1, position as u32 >> 1);
            let plane = usize::from(layout.plane_at(x, y));
            *gain = (1024.0 * neutral[green] / neutral[plane]) as f32;
        }
        gains
            .iter()
            .all(|g| g.is_finite() && *g > 0.0)
            .then_some(gains)
    };
    from_neutral()
        .map(|g| (g, WbSource::AsShotNeutral))
        .or_else(|| {
            let rggb = info.sony.sr2.as_ref()?.wb?;
            Some((cfa.rggb_to_positions(rggb.map(f32::from)), WbSource::Sr2))
        })
}

/// Where the white balance of a Sony DNG came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WbSource {
    /// `AsShotNeutral`.
    AsShotNeutral,
    /// The SR2 block.
    Sr2,
}

/// The white level of a Sony DNG on the scale of the decoded samples, per position of the 2 by 2
/// mosaic: Sony's own, from the SR2 block, when it is on the same scale as the DNG's levels, else
/// the DNG's (`white` as read from the file).
///
/// "The same scale" means the SR2 black level equals the DNG's black level at every position and
/// the SR2 white level lies above it and not above the DNG's. The converter writes a generic
/// white level (16300 or 16383) while Sony's SR2 block says 15360, the white the ARW path divides
/// by and the white the profiles were fitted on; the samples are the ARW's samples, so Sony's
/// white keeps the render of the DNG equal to the render of its ARW (gate G2). A file the converter
/// rescaled (RAW-C: black 1024, white 32800 against the SR2 block's 512 and 15360) fails the black
/// test and keeps the DNG's levels.
pub(crate) fn sony_white(
    info: &DngInfo,
    cfa: CfaPattern,
    black: [f32; 4],
    white: [f32; 4],
) -> Option<[f32; 4]> {
    let sr2 = info.sony.sr2.as_ref()?;
    let (sr2_black, sr2_white) = (sr2.black?, sr2.white?);
    let sr2_black = cfa.rggb_to_positions(sr2_black.map(f32::from));
    let sr2_white = cfa.rggb_to_positions(sr2_white.map(f32::from));
    let same_scale = (0..4).all(|p| {
        sr2_black[p] == black[p] && sr2_white[p] > sr2_black[p] && sr2_white[p] <= white[p]
    });
    same_scale.then_some(sr2_white)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(name: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = name.to_vec();
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(data);
        out
    }

    use crate::metadata::probe_bytes as arw_probe;
    use crate::testgen::{ArwBuilder, SonyIsoTable};

    /// The `Adobe\0` private data of a converter file, made from the pieces of a synthetic ARW:
    /// the maker note and the SR2Private directory with the encrypted block, each behind a
    /// byte-order mark and its original offset (big-endian).
    fn converter_private_data(arw: &[u8], mark: &[u8; 2]) -> Vec<u8> {
        let source = MemSource(arw);
        let (tiff, first) = Tiff::open(&source).expect("an ARW");
        let nodes = tiff.walk(first).expect("walk");
        let exif = crate::exif::read(&tiff, &nodes);
        let entry = exif.maker_note.expect("a maker note");
        let (note_at, note_len) = tiff.entry_location(&entry).expect("loc").expect("long");
        let ifd0 = &nodes[0].ifd;
        let private = ifd0
            .get(crate::tiff::tag::DNG_PRIVATE_DATA)
            .expect("private data");
        let bytes = tiff.entry_prefix(private, 4).expect("value");
        let private_at = u64::from(u32::from_le_bytes(bytes[..4].try_into().expect("four")));
        let block = crate::sr2::read_block_location(&tiff, ifd0).expect("sr2 block");
        let sr2_len = u64::from(block.offset) - private_at + u64::from(block.length);

        let wrap = |name: &[u8; 4], at: u64, len: u64| {
            let mut data = mark.to_vec();
            data.extend_from_slice(&(at as u32).to_be_bytes());
            data.extend_from_slice(&arw[at as usize..(at + len) as usize]);
            let mut out = name.to_vec();
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            out.extend_from_slice(&data);
            out
        };
        let mut out = ADOBE_MAGIC.to_vec();
        out.extend(wrap(b"MakN", note_at, note_len));
        out.extend(wrap(b"SR2 ", private_at, sr2_len));
        out
    }

    #[test]
    fn the_blocks_read_like_the_arw_they_came_from() {
        for iso_table in [SonyIsoTable::Tag9416, SonyIsoTable::Tag9405] {
            let arw = ArwBuilder::new("ILCE-7M3", 64, 48)
                .iso(640)
                .iso_table(iso_table)
                .focus_location([6000, 4000, 1500, 900])
                .af_area_setting(3)
                .black([512; 4])
                .white([15360; 3])
                .wb(Some([2272, 1024, 1024, 1800]))
                .build(&vec![600u16; 64 * 48]);
            let meta = arw_probe(&arw).expect("the ARW probes");
            let private = converter_private_data(&arw, b"II");
            let found = read_private(&private);
            let maker = found.maker.as_ref().expect("the maker note");
            assert!(found.is_sony());
            assert_eq!(maker.model_id, meta.model_id);
            assert_eq!(maker.file_format, meta.arw_version);
            assert_eq!(maker.iso.map(|(iso, _)| iso), meta.iso);
            assert_eq!(maker.focus, meta.focus);
            assert_eq!(maker.af_area_setting, meta.af_area_setting);
            assert!(
                maker.preview.is_none(),
                "a position in the ARW is not one in the DNG"
            );
            let sr2 = found.sr2.as_ref().expect("the SR2 block");
            assert_eq!(sr2.black, Some([512; 4]));
            assert_eq!(sr2.white, Some([15360; 4]));
            assert_eq!(sr2.wb, Some([2272, 1024, 1024, 1800]));
        }
    }

    #[test]
    fn a_damaged_block_reads_as_absent() {
        let arw = ArwBuilder::new("ILCE-7M3", 64, 48).build(&vec![600u16; 64 * 48]);
        let private = converter_private_data(&arw, b"II");
        // Every cut of the private data reads without a panic and never invents a note.
        for cut in (0..private.len()).step_by(37) {
            let found = read_private(&private[..cut]);
            if let Some(maker) = &found.maker {
                assert_eq!(maker.model_id, Some(363));
            }
        }
        // Garbage in place of the data.
        let mut noisy = private.clone();
        for byte in noisy.iter_mut().skip(40).step_by(3) {
            *byte ^= 0x5A;
        }
        let _ = read_private(&noisy);
        // A byte-order mark that is neither II nor MM.
        let mut bad_mark = private;
        bad_mark[ADOBE_MAGIC.len() + 8] = b'X';
        assert!(read_private(&bad_mark).maker.is_none());
    }

    #[test]
    fn walks_blocks_and_stops_at_a_length_past_the_end() {
        let mut private = ADOBE_MAGIC.to_vec();
        private.extend(block(b"AAAA", &[1, 2, 3]));
        private.extend(block(b"BBBB", &[]));
        let mut cut = block(b"CCCC", &[9; 10]);
        cut.truncate(12);
        private.extend(cut);
        let blocks = sub_blocks(&private);
        assert_eq!(blocks.len(), 2);
        assert_eq!(&blocks[0].name, b"AAAA");
        assert_eq!(blocks[0].data, [1, 2, 3]);
        assert!(blocks[1].data.is_empty());
    }

    #[test]
    fn no_magic_no_blocks() {
        assert!(sub_blocks(b"Adobe").is_empty());
        assert!(sub_blocks(b"Other\0\0\0\0\0\0\0\0").is_empty());
        assert_eq!(read_private(&[]), SonyPrivate::default());
        assert_eq!(read_private(b"\x01\x02\x03"), SonyPrivate::default());
    }

    #[test]
    fn the_original_offset_is_big_endian_whatever_the_mark_says() {
        let (order, original, rest) =
            split_block(&[b'I', b'I', 0x00, 0x00, 0x14, 0xBE, 7, 8]).expect("a block");
        assert_eq!(order, ByteOrder::Little);
        assert_eq!(original, 0x14BE);
        assert_eq!(rest, [7, 8]);
        assert!(split_block(b"XX\0\0\0\0").is_none());
        assert!(split_block(b"II\0\0").is_none());
    }

    // -----------------------------------------------------------------------------------------
    // A tiny Sony DNG, for the kind, the route and what the adapter fills
    // -----------------------------------------------------------------------------------------

    /// One TIFF entry: tag, type (2 ASCII, 3 SHORT, 4 LONG, 1 BYTE, 10 SRATIONAL), count, bytes.
    type Entry = (u16, u16, u32, Vec<u8>);

    fn ascii(tag: u16, text: &str) -> Entry {
        let mut data = text.as_bytes().to_vec();
        data.push(0);
        (tag, 2, data.len() as u32, data)
    }
    fn shorts(tag: u16, values: &[u16]) -> Entry {
        let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        (tag, 3, values.len() as u32, data)
    }
    fn longs(tag: u16, values: &[u32]) -> Entry {
        let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        (tag, 4, values.len() as u32, data)
    }
    fn bytes(tag: u16, values: &[u8]) -> Entry {
        (tag, 1, values.len() as u32, values.to_vec())
    }
    fn rationals(tag: u16, values: &[f64]) -> Entry {
        let data = values
            .iter()
            .flat_map(|v| {
                let mut b = ((v * 1_000_000.0).round() as i32).to_le_bytes().to_vec();
                b.extend(1_000_000u32.to_le_bytes());
                b
            })
            .collect();
        (tag, 10, values.len() as u32, data)
    }
    fn unsigned_rationals(tag: u16, values: &[f64]) -> Entry {
        let mut e = rationals(tag, values);
        e.1 = 5;
        e
    }

    /// A 16 by 16 little-endian uncompressed 16-bit RGGB DNG with the identity, the levels, a
    /// colour matrix, the given neutral and the given private data. `extra` replaces tags.
    fn tiny_dng(make: &str, model: &str, private: &[u8], extra: Vec<Entry>) -> Vec<u8> {
        let (w, h) = (16u32, 16u32);
        let pixels: Vec<u8> = (0..w * h)
            .flat_map(|i| (600 + (i % 50) as u16).to_le_bytes())
            .collect();
        let mut entries: Vec<Entry> = vec![
            longs(0x0100, &[w]),
            longs(0x0101, &[h]),
            shorts(0x0102, &[16]),
            shorts(0x0103, &[1]),
            shorts(0x0106, &[32803]),
            shorts(0x0115, &[1]),
            longs(0x0116, &[h]),
            longs(0x0117, &[w * h * 2]),
            ascii(0x010F, make),
            ascii(0x0110, model),
            bytes(0xC612, &[1, 4, 0, 0]),
            shorts(0x828D, &[2, 2]),
            bytes(0x828E, &[0, 1, 1, 2]),
            shorts(0xC61A, &[512]),
            shorts(0xC61D, &[16300]),
            rationals(0xC621, &[0.8, 0.1, 0.1, 0.1, 0.8, 0.1, 0.1, 0.1, 0.8]),
            shorts(0xC65A, &[21]),
            unsigned_rationals(0xC628, &[0.5, 1.0, 0.6]),
            bytes(0xC634, private),
        ];
        let replaced: Vec<u16> = extra.iter().map(|e| e.0).collect();
        entries.retain(|e| !replaced.contains(&e.0));
        entries.extend(extra);
        entries.sort_by_key(|e| e.0);

        let mut file = b"II*\0".to_vec();
        file.extend(0u32.to_le_bytes());
        let pixel_at = file.len() as u32;
        file.extend(&pixels);
        // StripOffsets (0x0111) is the pixel position.
        entries.push(longs(0x0111, &[pixel_at]));
        entries.sort_by_key(|e| e.0);
        let mut cells = Vec::new();
        for e in &entries {
            if e.3.len() > 4 {
                if file.len() % 2 == 1 {
                    file.push(0);
                }
                cells.push((file.len() as u32).to_le_bytes().to_vec());
                file.extend(&e.3);
            } else {
                let mut cell = e.3.clone();
                cell.resize(4, 0);
                cells.push(cell);
            }
        }
        if file.len() % 2 == 1 {
            file.push(0);
        }
        let ifd_at = file.len() as u32;
        file.extend((entries.len() as u16).to_le_bytes());
        for (e, cell) in entries.iter().zip(cells) {
            file.extend(e.0.to_le_bytes());
            file.extend(e.1.to_le_bytes());
            file.extend(e.2.to_le_bytes());
            file.extend(cell);
        }
        file.extend(0u32.to_le_bytes());
        file[4..8].copy_from_slice(&ifd_at.to_le_bytes());
        file
    }

    fn sony_private() -> (Vec<u8>, crate::metadata::RawMetadata) {
        let arw = ArwBuilder::new("ILCE-7M3", 64, 48)
            .iso(640)
            .focus_location([6000, 4000, 1500, 900])
            .black([512; 4])
            .white([15360; 3])
            .wb(Some([2000, 1024, 1024, 1700]))
            .build(&vec![600u16; 64 * 48]);
        (
            converter_private_data(&arw, b"II"),
            arw_probe(&arw).expect("the ARW probes"),
        )
    }

    #[test]
    fn a_sony_dng_takes_the_sony_route_and_fills_what_the_arw_path_reads() {
        let (private, arw) = sony_private();
        let dng = tiny_dng("SONY", "ILCE-7M3", &private, vec![]);
        let info = crate::dng::probe_bytes(&dng).expect("probe");
        assert_eq!(info.kind, DngKind::Sony);
        assert!(takes_sony_route(&info));
        let meta = arw_probe(&dng).expect("the ARW entry point takes the DNG");
        assert_eq!(meta.model_id, arw.model_id);
        assert_eq!(meta.iso, arw.iso);
        assert_eq!(meta.arw_version, arw.arw_version);
        assert_eq!(meta.focus, arw.focus);
        // White balance from AsShotNeutral (0.5, 1, 0.6), green 1024, on RGGB positions.
        let wb = meta.wb_as_shot.expect("a white balance");
        for (got, want) in wb.iter().zip([2048.0, 1024.0, 1024.0, 1706.6667]) {
            assert!((got - want).abs() < 0.01, "{wb:?}");
        }
        // The SR2 black level equals the DNG's and its white is below: Sony's white is used.
        assert_eq!(meta.black, [512.0; 4]);
        assert_eq!(meta.white, [15360.0; 4]);
        assert_eq!(meta.white_source, crate::metadata::LevelSource::Sr2);
        assert_eq!(meta.black_source, crate::metadata::LevelSource::RawIfd);
    }

    #[test]
    fn the_dng_levels_stay_when_the_sr2_levels_are_on_another_scale() {
        let (private, _) = sony_private();
        // A RAW-C like file: black 1024, white 32800.
        let dng = tiny_dng(
            "SONY",
            "ILCE-7M3",
            &private,
            vec![shorts(0xC61A, &[1024]), shorts(0xC61D, &[32800])],
        );
        let meta = arw_probe(&dng).expect("probe");
        assert_eq!((meta.black, meta.white), ([1024.0; 4], [32800.0; 4]));
        assert_ne!(meta.white_source, crate::metadata::LevelSource::Sr2);
        // A DNG white below the SR2 white keeps the DNG's.
        let dng = tiny_dng("SONY", "ILCE-7M3", &private, vec![shorts(0xC61D, &[15000])]);
        assert_eq!(arw_probe(&dng).expect("probe").white, [15000.0; 4]);
    }

    #[test]
    fn without_a_usable_neutral_the_sr2_white_balance_is_read() {
        let (private, _) = sony_private();
        let dng = tiny_dng(
            "SONY",
            "ILCE-7M3",
            &private,
            vec![unsigned_rationals(0xC628, &[0.0, 1.0, 0.6])],
        );
        let meta = arw_probe(&dng).expect("probe");
        assert_eq!(meta.wb_as_shot, Some([2000.0, 1024.0, 1024.0, 1700.0]));
        assert_eq!(meta.wb_source, Some(crate::metadata::LevelSource::Sr2));
    }

    #[test]
    fn a_maker_note_makes_a_sony_photo_without_make_and_model() {
        let (private, arw) = sony_private();
        let dng = tiny_dng("", "", &private, vec![]);
        let info = crate::dng::probe_bytes(&dng).expect("probe");
        assert_eq!(info.kind, DngKind::Sony);
        let meta = arw_probe(&dng).expect("probe");
        assert_eq!(meta.model_id, arw.model_id);
        // Make and model that say another maker with no maker note: not a Sony photo.
        let other = tiny_dng("Canon", "EOS R5", &[], vec![]);
        assert_eq!(
            crate::dng::probe_bytes(&other).expect("probe").kind,
            DngKind::Other
        );
        let meta = arw_probe(&other).expect("probe");
        assert_eq!((meta.model_id, meta.wb_as_shot), (None, None));
        assert!(meta.lens_corrections.is_none());
    }

    #[test]
    fn our_own_export_is_never_the_sony_route_whatever_it_copies() {
        let (private, _) = sony_private();
        let dng = tiny_dng(
            "SONY",
            "ILCE-7M3",
            &private,
            vec![ascii(0xC614, "Yellowmoon AWG4")],
        );
        let info = crate::dng::probe_bytes(&dng).expect("probe");
        assert_eq!(info.kind, DngKind::OwnExport);
        assert!(!takes_sony_route(&info));
        assert!(
            !info.sony.is_sony(),
            "the private data is not read as Sony's"
        );
        let meta = arw_probe(&dng).expect("probe");
        assert_eq!(meta.model_id, None);
    }

    #[test]
    fn a_sony_file_that_is_not_a_camera_mosaic_is_on_the_matrix_route() {
        let (private, _) = sony_private();
        let dng = tiny_dng("SONY", "ILCE-7M3", &private, vec![]);
        let mut info = crate::dng::probe_bytes(&dng).expect("probe");
        assert!(takes_sony_route(&info));
        // What the converter writes with `-l`: three planes, demosaiced. It is still a Sony photo.
        info.layout = RawLayout::Linear {
            planes: 3,
            plane_colors: vec![PlaneColor::Red, PlaneColor::Green, PlaneColor::Blue],
        };
        assert_eq!(info.kind, DngKind::Sony);
        assert!(!takes_sony_route(&info));
        // A mosaic in a compression the Sony route does not read.
        let mut info = crate::dng::probe_bytes(&dng).expect("probe");
        info.compression = 34892;
        assert!(!takes_sony_route(&info));
        // A four-colour mosaic (the DSC-F828's RGBE, which Adobe DNG Converter writes as a CFA with four
        // planes): the Sony pipeline reads three-colour Bayer mosaics only, so the colour is the file's.
        let mut info = crate::dng::probe_bytes(&dng).expect("probe");
        info.layout = RawLayout::Cfa(
            crate::dng::CfaLayout::parse(
                Some(&[2, 2]),
                Some(&[0, 3, 1, 2]),
                Some(&[0, 1, 2, 3]),
                None,
            )
            .expect("rgbe"),
        );
        assert_eq!(info.kind, DngKind::Sony);
        assert!(!takes_sony_route(&info));
    }
}
