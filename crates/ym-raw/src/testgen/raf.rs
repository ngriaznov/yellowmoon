//! A writer of synthetic RAF files, uncompressed and compressed, sound and damaged, for tests and
//! fuzz seeds. The layout follows `docs/39-fuji-raf.md` section 2: the header, a JPEG with an EXIF
//! APP1, the tag block and the CFA block with its private directory. The compressed strips are those
//! of [`RafCodecEncoder`].

use super::raf_codec::{EncodedStrip, RafCodecEncoder};
use crate::layout::{CfaColor, CfaPattern};
use crate::raf::codec::CodecMosaic;
use crate::raf::uncompressed::Packing;
use crate::raf::{RafCompression, RafLensTables};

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

/// Lens tables as real files have them, for an image of `crop` pixels `(height, width)`: barrel
/// distortion up to 6 % at the corner, lateral CA of a few ten-thousandths and vignetting down to
/// 58 % of the light. `knots` picks the layout of `docs/39` section 4.1: 11 (bodies up to
/// X-Trans III), 9 (X-Trans IV and 5) or 8 (GFX 50S and 50R).
///
/// # Panics
///
/// When `knots` is not 8, 9 or 11.
#[must_use]
pub fn lens_tables(knots: usize, crop: (u16, u16)) -> RafLensTables {
    assert!(matches!(knots, 8 | 9 | 11), "no layout with {knots} knots");
    const SCALE: i32 = 1_000_000;
    let rational = |v: f64| [(v * f64::from(SCALE)).round() as i32, SCALE];
    let half_diagonal = f64::from(crop.0).hypot(f64::from(crop.1)) / 2.0;
    let first = half_diagonal / knots as f64;
    let radii: Vec<f64> = (0..knots)
        .map(|i| match knots {
            11 => i as f64 / 10.0,
            _ => ((i + 1) as f64 / 8.0).sqrt(),
        })
        .collect();
    // With 11 knots the colour table leaves the knot at the centre out.
    let ca_radii = &radii[usize::from(knots == 11)..];
    let table = |radii: &[f64], values: &[&dyn Fn(f64) -> f64]| -> Vec<[i32; 2]> {
        let blocks = values.iter().flat_map(|f| radii.iter().map(|&r| f(r)));
        std::iter::once(first)
            .chain(radii.iter().copied())
            .chain(blocks)
            .map(rational)
            .collect()
    };
    let mut chromatic_aberration = table(
        ca_radii,
        &[&|r| 2.0e-4 + 3.0e-4 * r * r, &|r| -1.0e-4 - 4.0e-4 * r * r],
    );
    if ca_radii.len() == 9 {
        chromatic_aberration.push(rational(first));
    }
    RafLensTables {
        distortion: Some(table(&radii, &[&|r| -5.4 * r * r])),
        chromatic_aberration: Some(chromatic_aberration),
        vignetting: Some(table(&radii, &[&|r| 100.0 - 38.0 * r * r])),
        zoom: None,
    }
}

/// The 4096 byte camera block (`docs/39` section 3.2): one radial table of 19 samples, the corrected
/// radius over the raw radius at raw radius `(i - 1) / 16` times 32768, between its marks.
#[must_use]
pub fn radial_block(samples: [u16; 19]) -> Vec<u8> {
    let mut out = vec![0u8; 4096];
    let mut put = |at: usize, v: u16| out[at..at + 2].copy_from_slice(&v.to_le_bytes());
    put(2244, 2048);
    for (i, v) in samples.iter().enumerate() {
        put(2248 + 2 * i, *v);
    }
    put(2288, 2048);
    out
}

/// The samples of [`radial_block`] for a distortion of `percent_at_1 r^2` percent, magnified by
/// `centre` at the middle.
#[must_use]
pub fn radial_samples(percent_at_1: f64, centre: f64) -> [u16; 19] {
    std::array::from_fn(|i| {
        let r = (i as f64 - 1.0) / 16.0;
        (32_768.0 * centre / (1.0 + percent_at_1 / 100.0 * r * r)).round() as u16
    })
}

/// The camera's block of parameters (tag 0xC000, `docs/39` section 3.2), in its 21984 byte shape unless
/// [`CameraBlockSpec::old_shape`] is set. Everything that is not a table is zero, as is a table left at its default.
#[derive(Clone, Debug)]
pub struct CameraBlockSpec {
    /// The generation byte: 0x5d and above read as knots at `sqrt(k / 8)`.
    pub generation: u8,
    /// The second placing of the tables (the `u16` at 21236 is 0x0100).
    pub shifted: bool,
    /// The sensor's whole image `(width, height)`, written with the section mark; `None` leaves the
    /// mark out.
    pub sensor: Option<(u32, u32)>,
    /// Vignetting gains, 2048 is 1.
    pub vignetting: [u16; 28],
    /// CA of red, minus one, over 65536.
    pub red: [i16; 28],
    /// CA of blue.
    pub blue: [i16; 28],
    /// Distortion factors, 65536 is 1.
    pub distortion: [i32; 31],
    /// The camera's black, written as the run of eight equal 16-bit words.
    pub black: Option<u16>,
    /// The 58648 byte shape instead, which has no place for a distortion table.
    pub old_shape: bool,
}

impl Default for CameraBlockSpec {
    fn default() -> Self {
        Self {
            generation: 0x60,
            shifted: false,
            sensor: None,
            vignetting: [0; 28],
            red: [0; 28],
            blue: [0; 28],
            distortion: [0; 31],
            black: None,
            old_shape: false,
        }
    }
}

impl CameraBlockSpec {
    /// Tables like [`lens_tables`]'s, in the block's form: barrel distortion, lateral CA and vignetting that
    /// grow with the square of the radius.
    #[must_use]
    pub fn typical(sensor: (u32, u32)) -> Self {
        let square = |i: usize| i as f64 / 24.0;
        Self {
            sensor: Some(sensor),
            vignetting: std::array::from_fn(|i| (2048.0 / (1.0 - 0.38 * square(i))) as u16),
            red: std::array::from_fn(|i| (13.0 + 20.0 * square(i)) as i16),
            blue: std::array::from_fn(|i| (-7.0 - 26.0 * square(i)) as i16),
            distortion: std::array::from_fn(|i| 65_536 - (3300.0 * square(i)) as i32),
            ..Self::default()
        }
    }

    /// The bytes of the block.
    #[must_use]
    pub fn build(&self) -> Vec<u8> {
        let mut out = vec![0u8; if self.old_shape { 58_648 } else { 21_984 }];
        let mut put = |at: usize, bytes: &[u8]| out[at..at + bytes.len()].copy_from_slice(bytes);
        put(2, &[self.generation]);
        if let Some((width, height)) = self.sensor {
            put(4, b"WRTS");
            put(20, &width.to_le_bytes());
            put(24, &height.to_le_bytes());
        }
        if let Some(black) = self.black {
            for i in 0..8 {
                put(4500 + 2 * i, &black.to_le_bytes());
            }
        }
        let (vignetting, red, blue, distortion) = if self.old_shape {
            put(39_718, &[1, 1]);
            (21_186, 39_722, 39_778, None)
        } else if self.shifted {
            put(21_236, &[0x00, 0x01]);
            (21_180, 21_244, 21_300, Some(21_380))
        } else {
            (21_178, 21_246, 21_302, Some(21_376))
        };
        for (i, gain) in self.vignetting.iter().enumerate() {
            put(vignetting + 2 * i, &gain.to_le_bytes());
        }
        for (i, (r, b)) in self.red.iter().zip(&self.blue).enumerate() {
            put(red + 2 * i, &r.to_le_bytes());
            put(blue + 2 * i, &b.to_le_bytes());
        }
        if let Some(at) = distortion {
            for (i, factor) in self.distortion.iter().enumerate() {
                put(at + 4 * i, &factor.to_le_bytes());
            }
        }
        out
    }
}

/// Lens tables that no reader may apply: a distortion table with too few numbers, and no other.
#[must_use]
pub fn invalid_lens_tables() -> RafLensTables {
    RafLensTables {
        distortion: Some(vec![[1, 1], [0, 100], [5, 10]]),
        chromatic_aberration: None,
        vignetting: None,
        zoom: None,
    }
}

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
    /// The camera's whites for standard lights (tag 0xF00C): green, red, blue and the EXIF light
    /// code, per light.
    pub whites: Vec<u32>,
    /// The lens tables (tags 0xF00B, 0xF00F and 0xF010); a table that is `None` is not written.
    pub lens: RafLensTables,
    /// Tag 0x0115.
    pub aspect: (u16, u16),
    /// Exposure offset `(numerator, denominator)`.
    pub exposure: (i16, i16),
    /// EXIF orientation.
    pub orientation: u16,
    /// The dynamic range written into the maker note (manual setting).
    pub dynamic_range: u16,
    /// The CFA strip.
    pub strip: Vec<u8>,
    /// Tag 0xC000, the camera's block of parameters; `None` leaves it out.
    pub camera_block: Option<Vec<u8>>,
}

impl RafBuilder {
    /// An uncompressed X-Trans file of `samples`, with the lens tables of 9 knots.
    pub fn xtrans(width: u32, height: u32, bits: u32, samples: &[u16]) -> Self {
        let mut b = Self::bayer(width, height, bits, samples);
        b.model = "X-T3".to_owned();
        b.layout = LAYOUT_XTRANS;
        b.xtrans = Some(XTRANS_STORED.to_vec());
        b.black = vec![1022; 36];
        b.lens = lens_tables(9, b.crop_size);
        b
    }

    /// An uncompressed RGGB file of `samples`. A 12 or 14-bit file is packed when its width and
    /// height allow it, else stored in words. It has the lens tables of 11 knots. The crop leaves a
    /// border of 4 columns and 2 rows on each side, so the readout is at least 9 by 5 (also for
    /// [`Self::xtrans`]).
    ///
    /// # Panics
    ///
    /// When `width` is under 9 or `height` under 5.
    pub fn bayer(width: u32, height: u32, bits: u32, samples: &[u16]) -> Self {
        assert!(
            width > 8 && height > 4,
            "a readout of {width} by {height} leaves no crop"
        );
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
            whites: vec![302, 390, 810, 17, 302, 658, 473, 21],
            lens: lens_tables(11, ((height - 4) as u16, (width - 8) as u16)),
            aspect: (2, 3),
            exposure: (-72, 100),
            orientation: 1,
            dynamic_range: 200,
            strip: pack(samples, packing),
            camera_block: None,
        }
    }

    /// Moves the X-Trans table by `(dx, dy)` photosites: the new colour at `(x, y)` is the old one
    /// at `(x + dx, y + dy)`. Does nothing to a Bayer file.
    pub fn shift_xtrans(&mut self, dx: usize, dy: usize) {
        if let Some(stored) = &mut self.xtrans
            && stored.len() == 36
        {
            // The file stores the raster of the table in reverse.
            let old: Vec<u8> = stored.iter().rev().copied().collect();
            *stored = (0..36)
                .rev()
                .map(|i| old[(i / 6 + dy) % 6 * 6 + (i % 6 + dx) % 6])
                .collect();
        }
    }

    /// Narrows the crop to the largest centred 16:9 rectangle of even numbers inside it, and says
    /// so in tag 0x0115.
    pub fn crop_16_9(&mut self) {
        let (top, left) = self.crop_origin;
        let (height, width) = self.crop_size;
        let wide = u32::from(width).min(u32::from(height) * 16 / 9) & !1;
        let high = (wide * 9 / 16) & !1;
        // Both are at most the old sizes, so they fit 16 bits.
        let (wide, high) = (wide as u16, high as u16);
        self.crop_origin = (
            top + (((height - high) / 2) & !1),
            left + (((width - wide) / 2) & !1),
        );
        self.crop_size = (high, wide);
        self.aspect = (9, 16);
    }

    /// The colour filter array as the codec takes it.
    ///
    /// # Panics
    ///
    /// When the builder's table or layout bytes are not those of a mosaic.
    #[must_use]
    pub fn codec_mosaic(&self) -> CodecMosaic {
        match &self.xtrans {
            Some(stored) => {
                let colors: Vec<CfaColor> = stored
                    .iter()
                    .rev()
                    .map(|&c| CfaColor::from_tiff_code(c).expect("a colour code"))
                    .collect();
                CodecMosaic::XTrans(colors.try_into().expect("36 entries"))
            }
            None => CodecMosaic::Bayer(match self.layout {
                LAYOUT_RGGB => CfaPattern::RGGB,
                LAYOUT_BGGR => CfaPattern::BGGR,
                other => panic!("no Bayer layout: {other:?}"),
            }),
        }
    }

    /// Replaces the strip by the compressed stream of `samples`, lossless without `quantizers`, and
    /// sets the compression mode. The result says what decoding must give.
    ///
    /// # Panics
    ///
    /// As [`RafCodecEncoder::encode`] and [`Self::codec_mosaic`].
    pub fn compress(&mut self, samples: &[u16], quantizers: Option<&[u8]>) -> EncodedStrip {
        let mut encoder = RafCodecEncoder::new(
            self.width as usize,
            self.height as usize,
            u16::try_from(self.bits).expect("12, 14 or 16"),
            self.codec_mosaic(),
        );
        self.compression = RafCompression::Lossless;
        if let Some(quantizers) = quantizers {
            encoder = encoder.lossy(quantizers);
            self.compression = RafCompression::Lossy;
        }
        let encoded = encoder.encode(samples);
        self.strip.clone_from(&encoded.strip);
        encoded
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
        tags.push((0x0115, pair(self.aspect.0, self.aspect.1)));
        tags.push((0x0130, self.layout.to_vec()));
        if let Some(table) = &self.xtrans {
            tags.push((0x0131, table.clone()));
        }
        tags.push((0x9650, pair(self.exposure.0 as u16, self.exposure.1 as u16)));
        if let Some(block) = &self.camera_block {
            tags.push((0xC000, block.clone()));
        }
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
        let longs: Vec<(u16, Vec<u32>)> = vec![
            (0xF001, vec![self.width]),
            (0xF002, vec![self.height]),
            (0xF003, vec![self.bits]),
            (0xF007, vec![STRIP_AT]),
            (0xF008, vec![self.strip.len() as u32]),
            (0xF00A, self.black.clone()),
            (0xF00C, self.whites.clone()),
            (0xF00E, vec![g, r, b]),
        ];
        let tables: Vec<(u16, Vec<u32>)> = [
            (0xF00B, &self.lens.distortion),
            (0xF00F, &self.lens.chromatic_aberration),
            (0xF010, &self.lens.vignetting),
        ]
        .into_iter()
        .filter_map(|(tag, table)| {
            let words = table.as_ref()?.iter().flatten();
            Some((tag, words.map(|&v| v.cast_unsigned()).collect()))
        })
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

        let count = longs.len() + tables.len();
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
        for (tag, words) in &tables {
            entry(&mut out, *tag, 10, words.len() as u32 / 2, words);
        }
        out.extend(0u32.to_le_bytes());
        out.extend(values);
        assert!(
            out.len() <= STRIP_AT as usize,
            "the lens tables are too long"
        );
        out.resize(STRIP_AT as usize, 0);
        out.extend(&self.strip);
        out
    }
}

/// Where the stream header of a compressed strip holds its fields (`docs/39a` section 2): offset and
/// width in bytes.
const STREAM_FIELDS: [(&str, usize, usize); 9] = [
    ("signature", 0, 2),
    ("lossless flag", 2, 1),
    ("mosaic flag", 3, 1),
    ("bits", 4, 1),
    ("height", 5, 2),
    ("padded width", 7, 2),
    ("width", 9, 2),
    ("block width", 11, 2),
    ("blocks per row", 13, 1),
];

/// A damaged file and what a reader may make of it.
#[derive(Clone, Debug)]
pub struct DamagedRaf {
    /// What was done to it.
    pub name: String,
    /// The bytes.
    pub file: Vec<u8>,
    /// True when no decode may succeed. False for damage that only moves the bits of a stream,
    /// which may still decode to (wrong) samples.
    pub refused: bool,
}

impl RafBuilder {
    /// Damaged variants of this file: cut off, offsets outside the file, counts too large, sizes
    /// that disagree and, for a compressed strip, every block cut short or moved. The builder
    /// must be a sound one.
    ///
    /// # Panics
    ///
    /// When the builder's own file does not have the layout [`Self::build`] writes.
    #[must_use]
    pub fn damaged(&self) -> Vec<DamagedRaf> {
        let good = self.build();
        let mut out = Vec::new();
        let mut add = |name: String, file: Vec<u8>, refused: bool| {
            out.push(DamagedRaf {
                name,
                file,
                refused,
            });
        };
        let word = |at: usize| {
            u32::from_be_bytes(*good[at..].first_chunk().expect("in the header")) as usize
        };
        let (jpeg_at, tags_at, cfa_at) = (word(84), word(92), word(100));
        let private_at = cfa_at + 26;
        let strip_at = cfa_at + 2048;
        let patch = |at: usize, bytes: &[u8]| {
            let mut file = good.clone();
            file[at..at + bytes.len()].copy_from_slice(bytes);
            file
        };

        for (what, keep) in [
            ("the header", 100),
            ("the preview", jpeg_at + 20),
            ("the tag block", tags_at + 9),
            ("the raw directory", private_at + 20),
            ("the middle of the strip", strip_at + self.strip.len() / 2),
            ("the last byte", good.len() - 1),
        ] {
            add(format!("cut in {what}"), good[..keep].to_vec(), true);
        }
        for at in [84, 88, 92, 96, 100, 104, 108] {
            add(
                format!("header word at {at} too large"),
                patch(at, &u32::MAX.to_be_bytes()),
                true,
            );
        }

        for count in [500u32, 513, u32::MAX] {
            add(
                format!("{count} tags"),
                patch(tags_at, &count.to_be_bytes()),
                true,
            );
        }
        for (what, at) in [("IFD0", cfa_at + 8), ("the private directory", private_at)] {
            add(
                format!("65535 entries in {what}"),
                patch(at, &u16::MAX.to_le_bytes()),
                true,
            );
        }
        // The value of a private entry with one number.
        let private = |tag: u16| {
            let count = u16::from_le_bytes(*good[private_at..].first_chunk().expect("a count"));
            (0..usize::from(count))
                .map(|i| private_at + 2 + 12 * i)
                .find(|&at| good[at..at + 2] == tag.to_le_bytes())
                .expect("the entry")
                + 8
        };
        for (what, length) in [
            ("past the raw data block", self.strip.len() as u32 + 1),
            ("far too large", u32::MAX),
            ("16 bytes short", self.strip.len() as u32 - 16),
            ("zero", 0),
        ] {
            add(
                format!("strip length {what}"),
                patch(private(0xF008), &length.to_le_bytes()),
                true,
            );
        }
        add(
            "strip offset outside the block".to_owned(),
            patch(private(0xF007), &u32::MAX.to_le_bytes()),
            true,
        );

        // Sizes that disagree with each other, the strip or the limits.
        add(
            "the width tags disagree".to_owned(),
            patch(private(0xF001), &(self.width + 6).to_le_bytes()),
            true,
        );
        let mut changed = |name: &str, edit: &dyn Fn(&mut Self)| {
            let mut builder = self.clone();
            edit(&mut builder);
            add(name.to_owned(), builder.build(), true);
        };
        changed("wider than the strip", &|b| b.width += 24);
        changed("taller than the strip", &|b| b.height += 6);
        changed("above 120 megapixels", &|b| {
            (b.width, b.height) = (60_000, 60_000)
        });
        changed("crop outside", &|b| b.crop_size.1 = u16::MAX);

        if self.compression != RafCompression::Uncompressed {
            self.damaged_stream(&mut add);
        }
        out
    }

    /// The variants that damage the compressed stream.
    fn damaged_stream(&self, add: &mut impl FnMut(String, Vec<u8>, bool)) {
        let strip = &self.strip;
        let mut with = |name: String, strip: Vec<u8>, refused: bool| {
            let mut builder = self.clone();
            builder.strip = strip;
            add(name, builder.build(), refused);
        };
        let patched = |at: usize, bytes: &[u8]| {
            let mut out = strip.clone();
            out[at..at + bytes.len()].copy_from_slice(bytes);
            out
        };
        for (what, at, len) in STREAM_FIELDS {
            let mut out = strip.clone();
            out[at + len - 1] ^= if what == "lossless flag" { 1 } else { 0x40 };
            with(format!("stream {what} disagrees"), out, true);
        }
        with("255 blocks".to_owned(), patched(13, &[0xFF]), true);
        with("65535 bands".to_owned(), patched(14, &[0xFF, 0xFF]), true);

        let blocks = usize::from(strip[13]);
        let size = |i: usize| {
            u32::from_be_bytes(*strip[16 + 4 * i..].first_chunk().expect("the size table"))
        };
        let sizes: Vec<u32> = (0..blocks).map(size).collect();
        let streams: u32 = sizes.iter().sum();
        let first = strip.len() - streams as usize;
        let mut start = first;
        for (i, &length) in sizes.iter().enumerate() {
            let entry = 16 + 4 * i;
            let end = start + length as usize;
            with(
                format!("block {i} larger than the strip"),
                patched(entry, &u32::MAX.to_be_bytes()),
                true,
            );
            with(format!("block {i} empty"), patched(entry, &[0; 4]), true);
            // Half the block is gone, and the table says so.
            let kept = length / 2;
            let mut cut = patched(entry, &kept.to_be_bytes());
            cut.drain(start + kept as usize..end);
            with(format!("block {i} truncated"), cut, true);
            // The block begins 16 bytes late, or (the first one) 16 bytes early.
            let mut moved = strip.clone();
            if i == 0 {
                moved.splice(start..start, [0; 16]);
                moved[entry..entry + 4].copy_from_slice(&(length + 16).to_be_bytes());
            } else {
                moved[entry - 4..entry].copy_from_slice(&(sizes[i - 1] + 16).to_be_bytes());
                moved[entry..entry + 4].copy_from_slice(&(length - 16).to_be_bytes());
            }
            with(format!("block {i} moved"), moved, false);
            start = end;
        }
    }
}
