//! A minimal writer of synthetic RAF files for the reader's tests (the full builder with the
//! compressed encoders is RF-04). The layout follows `docs/39-fuji-raf.md` section 2: the
//! header, a JPEG with an EXIF APP1, the tag block and the CFA block with its private directory.

use crate::raf::RafCompression;
use crate::raf::uncompressed::Packing;

/// The X-Trans table of the X-T3 and most bodies as the file stores it (reversed raster).
pub const XTRANS_STORED: [u8; 36] = [
    1, 0, 2, 1, 2, 0, 2, 1, 1, 0, 1, 1, 0, 1, 1, 2, 1, 1, 1, 2, 0, 1, 0, 2, 0, 1, 1, 2, 1, 1, 2, 1,
    1, 0, 1, 1,
];

/// The layout bytes of tag 0x0130 for each kind of mosaic.
pub const LAYOUT_XTRANS: [u8; 4] = [12, 12, 12, 12];
/// RGGB at raw (0, 0).
pub const LAYOUT_RGGB: [u8; 4] = [10, 11, 9, 8];
/// BGGR at raw (0, 0).
pub const LAYOUT_BGGR: [u8; 4] = [8, 9, 11, 10];

/// Packs samples into a strip.
pub fn pack(samples: &[u16], packing: Packing) -> Vec<u8> {
    match packing {
        Packing::Words16 => samples.iter().flat_map(|v| v.to_le_bytes()).collect(),
        Packing::Low12 => {
            let mut out = vec![0u8; (samples.len() * 12).div_ceil(8)];
            for (i, &v) in samples.iter().enumerate() {
                for b in 0..12 {
                    let bit = i * 12 + b;
                    out[bit / 8] |= (((v >> b) & 1) as u8) << (bit % 8);
                }
            }
            out
        }
        Packing::High14 => {
            let mut words = vec![0u32; (samples.len() * 14).div_ceil(32)];
            for (i, &v) in samples.iter().enumerate() {
                for b in 0..14 {
                    let bit = i * 14 + b;
                    words[bit / 32] |= u32::from((v >> (13 - b)) & 1) << (31 - bit % 32);
                }
            }
            words.iter().flat_map(|w| w.to_le_bytes()).collect()
        }
    }
}

/// A RAF to build. The fields can be changed before [`RafBuilder::build`].
#[derive(Clone, Debug)]
pub struct RafBuilder {
    /// Model of the header.
    pub model: String,
    /// Width of the readout.
    pub width: u32,
    /// Height of the readout.
    pub height: u32,
    /// Bits per sample.
    pub bits: u32,
    /// Compression mode of the header.
    pub compression: RafCompression,
    /// Tag 0x0130.
    pub layout: [u8; 4],
    /// Tag 0x0131, or `None` for Bayer.
    pub xtrans: Option<Vec<u8>>,
    /// Crop origin `(top, left)`.
    pub crop_origin: (u16, u16),
    /// Crop size `(height, width)`.
    pub crop_size: (u16, u16),
    /// Black levels (36 or 4).
    pub black: Vec<u32>,
    /// As-shot white: green, red, blue.
    pub as_shot: [u32; 3],
    /// Exposure offset `(numerator, denominator)`.
    pub exposure: (i16, i16),
    /// EXIF orientation.
    pub orientation: u16,
    /// The dynamic range written into the maker note (manual setting).
    pub dynamic_range: u16,
    /// The CFA strip.
    pub strip: Vec<u8>,
}

impl RafBuilder {
    /// An uncompressed X-Trans file of `samples`.
    pub fn xtrans(width: u32, height: u32, bits: u32, samples: &[u16]) -> Self {
        let mut b = Self::bayer(width, height, bits, samples);
        b.model = "X-T3".to_owned();
        b.layout = LAYOUT_XTRANS;
        b.xtrans = Some(XTRANS_STORED.to_vec());
        b.black = vec![1022; 36];
        b
    }

    /// An uncompressed RGGB file of `samples`. A 12 or 14-bit file is packed when its width and
    /// height allow it, else stored in words.
    pub fn bayer(width: u32, height: u32, bits: u32, samples: &[u16]) -> Self {
        let pixels = u64::from(width) * u64::from(height);
        let packing = match bits {
            12 if pixels * 12 % 8 == 0 => Packing::Low12,
            _ => Packing::Words16,
        };
        Self {
            model: "X-A5".to_owned(),
            width,
            height,
            bits,
            compression: RafCompression::Uncompressed,
            layout: LAYOUT_RGGB,
            xtrans: None,
            crop_origin: (2, 4),
            crop_size: ((height - 4) as u16, (width - 8) as u16),
            black: vec![256; 4],
            as_shot: [302, 600, 450],
            exposure: (-72, 100),
            orientation: 1,
            dynamic_range: 200,
            strip: pack(samples, packing),
        }
    }

    /// The bytes of the file.
    pub fn build(&self) -> Vec<u8> {
        let jpeg = self.jpeg();
        let tags = self.tag_block();
        let cfa = self.cfa_block();
        let jpeg_at = 148u32;
        let tags_at = jpeg_at + jpeg.len() as u32;
        let cfa_at = tags_at + tags.len() as u32;

        let mut out = vec![0u8; jpeg_at as usize];
        out[..16].copy_from_slice(b"FUJIFILMCCD-RAW ");
        out[16..20].copy_from_slice(b"0201");
        out[20..28].copy_from_slice(b"FF000000");
        let model = self.model.as_bytes();
        out[28..28 + model.len().min(32)].copy_from_slice(&model[..model.len().min(32)]);
        out[60..64].copy_from_slice(b"0100");
        for (at, value) in [
            (84, jpeg_at),
            (88, jpeg.len() as u32),
            (92, tags_at),
            (96, tags.len() as u32),
            (100, cfa_at),
            (104, cfa.len() as u32),
            (108, self.compression.header_value()),
        ] {
            out[at..at + 4].copy_from_slice(&value.to_be_bytes());
        }
        out.extend(jpeg);
        out.extend(tags);
        out.extend(cfa);
        out
    }

    fn jpeg(&self) -> Vec<u8> {
        // TIFF, little endian: IFD0 (orientation, make, EXIF pointer), EXIF (ISO, maker note).
        let mut note = b"FUJIFILM".to_vec();
        note.extend(12u32.to_le_bytes());
        note.extend(2u16.to_le_bytes());
        for (tag, value) in [(0x1402u16, 1u16), (0x1403, self.dynamic_range)] {
            note.extend(tag.to_le_bytes());
            note.extend(3u16.to_le_bytes());
            note.extend(1u32.to_le_bytes());
            note.extend(u32::from(value).to_le_bytes());
        }
        note.extend(0u32.to_le_bytes());

        let entry = |t: &mut Vec<u8>, tag: u16, ty: u16, count: u32, value: u32| {
            t.extend(tag.to_le_bytes());
            t.extend(ty.to_le_bytes());
            t.extend(count.to_le_bytes());
            t.extend(value.to_le_bytes());
        };
        let mut tiff = b"II*\0".to_vec();
        tiff.extend(8u32.to_le_bytes());
        let ifd0_len = 2 + 3 * 12 + 4;
        let make_at = 8 + ifd0_len;
        let exif_at = make_at + 9 + 1;
        tiff.extend(3u16.to_le_bytes());
        entry(&mut tiff, 0x010F, 2, 9, make_at);
        entry(&mut tiff, 0x0112, 3, 1, u32::from(self.orientation));
        entry(&mut tiff, 0x8769, 4, 1, exif_at);
        tiff.extend(0u32.to_le_bytes());
        tiff.extend(b"FUJIFILM\0\0");
        let note_at = exif_at + 2 + 2 * 12 + 4;
        tiff.extend(2u16.to_le_bytes());
        entry(&mut tiff, 0x8827, 3, 1, 400);
        entry(&mut tiff, 0x927C, 7, note.len() as u32, note_at);
        tiff.extend(0u32.to_le_bytes());
        tiff.extend(note);

        let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xE1];
        jpeg.extend(((tiff.len() + 8) as u16).to_be_bytes());
        jpeg.extend(b"Exif\0\0");
        jpeg.extend(tiff);
        jpeg.extend([0xFF, 0xD9]);
        jpeg
    }

    fn tag_block(&self) -> Vec<u8> {
        let mut tags: Vec<(u16, Vec<u8>)> = Vec::new();
        let pair = |a: u16, b: u16| [a.to_be_bytes(), b.to_be_bytes()].concat();
        tags.push((0x0100, pair(self.height as u16, self.width as u16)));
        tags.push((0x0110, pair(self.crop_origin.0, self.crop_origin.1)));
        tags.push((0x0111, pair(self.crop_size.0, self.crop_size.1)));
        tags.push((0x0115, pair(2, 3)));
        tags.push((0x0130, self.layout.to_vec()));
        if let Some(table) = &self.xtrans {
            tags.push((0x0131, table.clone()));
        }
        tags.push((0x9650, pair(self.exposure.0 as u16, self.exposure.1 as u16)));
        let mut out = (tags.len() as u32).to_be_bytes().to_vec();
        for (tag, payload) in tags {
            out.extend(tag.to_be_bytes());
            out.extend((payload.len() as u16).to_be_bytes());
            out.extend(payload);
        }
        out
    }

    fn cfa_block(&self) -> Vec<u8> {
        const STRIP_AT: u32 = 2048;
        let [g, r, b] = self.as_shot;
        let whites = vec![302, 390, 810, 17, 302, 658, 473, 21];
        let longs: Vec<(u16, Vec<u32>)> = vec![
            (0xF001, vec![self.width]),
            (0xF002, vec![self.height]),
            (0xF003, vec![self.bits]),
            (0xF007, vec![STRIP_AT]),
            (0xF008, vec![self.strip.len() as u32]),
            (0xF00A, self.black.clone()),
            (0xF00C, whites),
            (0xF00E, vec![g, r, b]),
        ];
        let lens: Vec<u32> = [(1u32, 1u32), (0, 100), (5, 10)]
            .iter()
            .flat_map(|&(n, d)| [n, d])
            .collect();

        let mut out = b"II*\0".to_vec();
        out.extend(8u32.to_le_bytes());
        // IFD0: one entry pointing to the private directory.
        out.extend(1u16.to_le_bytes());
        out.extend(0xF000u16.to_le_bytes());
        out.extend(13u16.to_le_bytes());
        out.extend(1u32.to_le_bytes());
        let private_at = 8 + 2 + 12 + 4;
        out.extend((private_at as u32).to_le_bytes());
        out.extend(0u32.to_le_bytes());

        let count = longs.len() + 1;
        let mut values_at = private_at + 2 + count * 12 + 4;
        let mut values: Vec<u8> = Vec::new();
        out.extend((count as u16).to_le_bytes());
        let mut entry = |out: &mut Vec<u8>, tag: u16, ty: u16, n: u32, words: &[u32]| {
            out.extend(tag.to_le_bytes());
            out.extend(ty.to_le_bytes());
            out.extend(n.to_le_bytes());
            if words.len() == 1 {
                out.extend(words[0].to_le_bytes());
            } else {
                out.extend((values_at as u32).to_le_bytes());
                values.extend(words.iter().flat_map(|w| w.to_le_bytes()));
                values_at += words.len() * 4;
            }
        };
        for (tag, words) in &longs {
            entry(&mut out, *tag, 4, words.len() as u32, words);
        }
        entry(&mut out, 0xF00B, 10, 3, &lens);
        out.extend(0u32.to_le_bytes());
        out.extend(values);
        out.resize(STRIP_AT as usize, 0);
        out.extend(&self.strip);
        out
    }
}
