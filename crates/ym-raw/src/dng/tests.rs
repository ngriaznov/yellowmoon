//! Structural tests of the DNG reader: tiny DNGs built by hand in test code (the full builder of
//! the export is `DN-04`'s), covering the container, the raw-IFD choice, every storage shape, the
//! levels, the crops and every refusal of `docs/38-dng-input.md` section 6.6.

use super::container::{field_type as ft, tags};
use super::probe::{DngKind, RawLayout};
use super::{decode_bytes, probe_bytes};
use crate::error::{DngRefusal, RawError};
use crate::layout::{CfaPattern, DecodeKind, Layout, Rect};
use crate::testgen::ljpeg_enc::{self, EncodeParams, HuffmanChoice};

mod codecs;

// ---------------------------------------------------------------------------------------------
// A tiny TIFF writer
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Fmt {
    le: bool,
    big: bool,
}

const FORMATS: [Fmt; 4] = [
    Fmt {
        le: true,
        big: false,
    },
    Fmt {
        le: false,
        big: false,
    },
    Fmt {
        le: true,
        big: true,
    },
    Fmt {
        le: false,
        big: true,
    },
];

#[derive(Clone)]
struct Ent {
    tag: u16,
    ty: u16,
    count: u64,
    data: Vec<u8>,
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
    fn short(self, tag: u16, values: &[u16]) -> Ent {
        let data = values.iter().flat_map(|v| self.u16(*v)).collect();
        Ent {
            tag,
            ty: ft::SHORT,
            count: values.len() as u64,
            data,
        }
    }
    fn long(self, tag: u16, values: &[u32]) -> Ent {
        let data = values.iter().flat_map(|v| self.u32(*v)).collect();
        Ent {
            tag,
            ty: ft::LONG,
            count: values.len() as u64,
            data,
        }
    }
    /// Offsets and byte counts: LONG8 in a BigTIFF, LONG otherwise.
    fn wide(self, tag: u16, values: &[u64]) -> Ent {
        if self.big {
            let data = values.iter().flat_map(|v| self.u64(*v)).collect();
            Ent {
                tag,
                ty: ft::LONG8,
                count: values.len() as u64,
                data,
            }
        } else {
            let data = values.iter().flat_map(|v| self.u32(*v as u32)).collect();
            Ent {
                tag,
                ty: ft::LONG,
                count: values.len() as u64,
                data,
            }
        }
    }
    fn sub_ifds(self, offsets: &[u64]) -> Ent {
        let mut e = self.wide(tags::SUB_IFDS, offsets);
        if self.big {
            e.ty = ft::IFD8;
        }
        e
    }
    fn ascii(self, tag: u16, text: &str) -> Ent {
        let mut data = text.as_bytes().to_vec();
        data.push(0);
        Ent {
            tag,
            ty: ft::ASCII,
            count: data.len() as u64,
            data,
        }
    }
    fn bytes(self, tag: u16, values: &[u8]) -> Ent {
        Ent {
            tag,
            ty: ft::BYTE,
            count: values.len() as u64,
            data: values.to_vec(),
        }
    }
    fn srational(self, tag: u16, values: &[f64]) -> Ent {
        let data = values
            .iter()
            .flat_map(|v| {
                let mut b = self.u32((v * 10000.0).round() as i32 as u32).to_vec();
                b.extend(self.u32(10000));
                b
            })
            .collect();
        Ent {
            tag,
            ty: ft::SRATIONAL,
            count: values.len() as u64,
            data,
        }
    }
    fn rational(self, tag: u16, values: &[(u32, u32)]) -> Ent {
        let data = values
            .iter()
            .flat_map(|(n, d)| {
                let mut b = self.u32(*n).to_vec();
                b.extend(self.u32(*d));
                b
            })
            .collect();
        Ent {
            tag,
            ty: ft::RATIONAL,
            count: values.len() as u64,
            data,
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

    fn blob(&mut self, data: &[u8]) -> u64 {
        if self.buf.len() % 2 == 1 {
            self.buf.push(0);
        }
        let at = self.buf.len() as u64;
        self.buf.extend(data);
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
        if self.buf.len() % 2 == 1 {
            self.buf.push(0);
        }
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
// Sample generation and chunk encoders
// ---------------------------------------------------------------------------------------------

/// The test image: `width * height * spp` interleaved samples below `2^bits`.
fn image(width: u32, height: u32, spp: u16, bits: u16) -> Vec<u16> {
    let mask = (1u32 << bits) - 1;
    let mut out = Vec::new();
    for y in 0..height {
        for x in 0..width {
            for c in 0..u32::from(spp) {
                out.push(((x * 37 + y * 101 + c * 1009 + (x * y) % 13 * 7) & mask) as u16);
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Codec {
    Raw,
    /// Lossless JPEG with this many components per stream.
    Ljpeg(usize),
    /// Lossless JPEG with 4 components in the quad layout.
    LjpegQuad,
    /// Lossless JPEG of `n` components in a frame `fw` samples wide (a frame shape the chunk does not have): the
    /// chunk's samples in raster order, `n` to a frame pixel, as many frame rows as they fill, and this many rows more
    /// (zeros) to make the count wrong.
    LjpegFrame(usize, usize, usize),
    /// Deflate (zlib) over the bytes of the raw codec, with `Spec::predictor` applied first.
    Deflate,
    /// Baseline JPEG of 8-bit samples (lossy; one or three components), at this quality.
    Jpeg(u8),
    /// The same bytes for every chunk (a JPEG XL fixture).
    Blob(&'static [u8]),
}

/// What the stored samples are (`SampleFormat` and the width of the integers).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// Unsigned integers of `Spec::bits` bits (8 to 16 and narrower).
    Uint,
    /// Floating point (16, 24 or 32 bits): the sample of the image value `i` is `i / 256`.
    Float,
    /// Unsigned integers of 24 or 32 bits: the sample of the image value `i` is `i * 4099`.
    Wide,
}

fn pack(fmt: Fmt, rows: &[Vec<u16>], bits: u16) -> Vec<u8> {
    let mut out = Vec::new();
    for row in rows {
        match bits {
            8 => out.extend(row.iter().map(|v| *v as u8)),
            16 => out.extend(row.iter().flat_map(|v| fmt.u16(*v))),
            _ => {
                let mut acc = 0u32;
                let mut have = 0u32;
                for v in row {
                    acc = (acc << bits) | u32::from(*v);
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
            }
        }
    }
    out
}

/// Everything that shapes a test file.
#[derive(Clone)]
struct Spec {
    fmt: Fmt,
    width: u32,
    height: u32,
    bits: u16,
    spp: u16,
    photometric: u16,
    compression: u16,
    planar: bool,
    tile: Option<(u32, u32)>,
    rows_per_strip: u32,
    interleave: u32,
    codec: Codec,
    /// `(rows, cols, pattern)` of the colour filter array, when it is one.
    cfa: Option<(u16, u16, Vec<u8>)>,
    /// Extra tags of the raw IFD.
    extra: Vec<Ent>,
    root_extra: Vec<Ent>,
    /// Colour matrix with this many planes; `None` leaves the file without colour information.
    matrix_planes: Option<usize>,
    in_sub: bool,
    decoy: bool,
    make: String,
    model: String,
    /// The samples; generated from the geometry when `None`.
    samples: Option<Vec<u16>>,
    kind: Kind,
    /// `Predictor` of a Deflate image.
    predictor: u16,
    /// Store the bits of each byte in reverse and say `FillOrder` 2.
    fill_reversed: bool,
    /// `DNGVersion` of the file.
    dng_version: [u8; 4],
    /// Write the lossless JPEG category 16 with 16 more bits, as the writers of DNG versions before 1.1.0.0 did.
    ssss16_extra_bits: bool,
    /// Bits of the generated image values when they are not `bits` (floating point and wide
    /// integers store a value derived from a small index).
    image_bits: Option<u16>,
}

impl Spec {
    fn bayer(fmt: Fmt, width: u32, height: u32, bits: u16) -> Self {
        Self {
            fmt,
            width,
            height,
            bits,
            spp: 1,
            photometric: 32803,
            compression: 1,
            planar: false,
            tile: None,
            rows_per_strip: height,
            interleave: 1,
            codec: Codec::Raw,
            cfa: Some((2, 2, vec![0, 1, 1, 2])),
            extra: Vec::new(),
            root_extra: Vec::new(),
            matrix_planes: Some(3),
            in_sub: false,
            decoy: false,
            make: "TestMake".into(),
            model: "TestModel".into(),
            samples: None,
            kind: Kind::Uint,
            predictor: 1,
            fill_reversed: false,
            dng_version: [1, 4, 0, 0],
            ssss16_extra_bits: false,
            image_bits: None,
        }
    }

    /// A Bayer file of floating-point (16, 24 or 32 bits) or wide integer (24, 32) samples, with the
    /// `WhiteLevel` that makes the stored value of index `i` land on a known code.
    fn valued(fmt: Fmt, width: u32, height: u32, bits: u16, kind: Kind) -> Self {
        let mut spec = Self {
            kind,
            image_bits: Some(10),
            ..Self::bayer(fmt, width, height, bits)
        };
        spec.set_white();
        spec
    }

    /// The `WhiteLevel` tag (and `SampleFormat` for floating point) of a [`Kind`] other than `Uint`.
    fn set_white(&mut self) {
        let fmt = self.fmt;
        self.extra
            .retain(|e| e.tag != tags::WHITE_LEVEL && e.tag != tags::SAMPLE_FORMAT);
        match self.kind {
            Kind::Uint => {}
            Kind::Float => {
                self.extra.push(fmt.short(tags::SAMPLE_FORMAT, &[3]));
                self.extra.push(fmt.rational(tags::WHITE_LEVEL, &[(4, 1)]));
            }
            Kind::Wide => self
                .extra
                .push(fmt.rational(tags::WHITE_LEVEL, &[(2048 * 4099, 1)])),
        }
    }

    /// The value stored for the image index `i`.
    fn value(&self, i: u16) -> f64 {
        match self.kind {
            Kind::Uint => f64::from(i),
            Kind::Float => f64::from(i) / 256.0,
            Kind::Wide => f64::from(i) * 4099.0,
        }
    }

    /// The `f32` values the decoder must return for a float or wide-integer spec: the value
    /// stored for each index, as `f32` (`docs/38` section 32).
    fn expected_values(&self) -> Vec<f32> {
        self.expected()
            .iter()
            .map(|i| self.value(*i) as f32)
            .collect()
    }

    fn linear(fmt: Fmt, width: u32, height: u32, bits: u16, spp: u16) -> Self {
        Self {
            photometric: 34892,
            spp,
            cfa: None,
            matrix_planes: Some(usize::from(spp)),
            ..Self::bayer(fmt, width, height, bits)
        }
    }

    fn expected(&self) -> Vec<u16> {
        self.samples.clone().unwrap_or_else(|| {
            image(
                self.width,
                self.height,
                self.spp,
                self.image_bits.unwrap_or(self.bits),
            )
        })
    }

    /// The samples of one chunk, as stored: nominal size, row-interleaved.
    fn chunk_samples(
        &self,
        img: &[u16],
        x0: usize,
        y0: usize,
        tw: usize,
        tl: usize,
        plane: Option<usize>,
    ) -> Vec<Vec<u16>> {
        let (w, h) = (self.width as usize, self.height as usize);
        let spp = usize::from(self.spp);
        let cps = if plane.is_some() { 1 } else { spp };
        let mut rows: Vec<Vec<u16>> = Vec::new();
        for r in 0..tl {
            let y = y0 + r;
            let mut row = Vec::with_capacity(tw * cps);
            for c in 0..tw {
                let x = x0 + c;
                for s in 0..cps {
                    let plane_index = plane.unwrap_or(s);
                    row.push(if x < w && y < h {
                        img[(y * w + x) * spp + plane_index]
                    } else {
                        0
                    });
                }
            }
            rows.push(row);
        }
        let k = self.interleave as usize;
        if k > 1 {
            let mut permuted = Vec::new();
            for start in 0..k {
                let mut i = start;
                while i < tl {
                    permuted.push(rows[i].clone());
                    i += k;
                }
            }
            rows = permuted;
        }
        rows
    }

    fn encode_chunk(&self, rows: &[Vec<u16>], tw: usize, tl: usize, cps: usize) -> Vec<u8> {
        match self.codec {
            Codec::Raw => {
                let mut bytes: Vec<u8> = self.row_bytes(rows).concat();
                if self.fill_reversed {
                    bytes.iter_mut().for_each(|b| *b = b.reverse_bits());
                }
                bytes
            }
            Codec::Deflate => {
                use std::io::Write;
                let predicted = self.predict(self.row_bytes(rows), cps);
                let mut z =
                    flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
                z.write_all(&predicted.concat()).expect("zlib writes");
                z.finish().expect("zlib finishes")
            }
            Codec::Jpeg(quality) => {
                let data: Vec<u8> = rows.iter().flatten().map(|v| *v as u8).collect();
                let mut out = Vec::new();
                let mut encoder = jpeg_encoder::Encoder::new(&mut out, quality);
                encoder.set_sampling_factor(jpeg_encoder::SamplingFactor::F_1_1);
                let color = if cps == 1 {
                    jpeg_encoder::ColorType::Luma
                } else {
                    jpeg_encoder::ColorType::Rgb
                };
                encoder
                    .encode(&data, tw as u16, tl as u16, color)
                    .expect("the JPEG encodes");
                out
            }
            Codec::Blob(bytes) => bytes.to_vec(),
            Codec::Ljpeg(n) => {
                let (fw, fh) = if n == cps { (tw, tl) } else { (tw / n, tl) };
                let mut planes = vec![vec![0u16; fw * fh]; n];
                for y in 0..fh {
                    for x in 0..fw {
                        for (c, plane) in planes.iter_mut().enumerate() {
                            plane[y * fw + x] = if n == cps {
                                rows[y][x * cps + c]
                            } else {
                                rows[y][x * n + c]
                            };
                        }
                    }
                }
                self.ljpeg(&planes, fw, fh, n)
            }
            Codec::LjpegFrame(n, fw, extra_rows) => {
                let mut flat: Vec<u16> = rows.iter().flatten().copied().collect();
                flat.resize(flat.len() + extra_rows * n * fw, 0);
                assert_eq!(flat.len() % (n * fw), 0, "the frame has whole rows");
                let fh = flat.len() / (n * fw);
                let mut planes = vec![vec![0u16; fw * fh]; n];
                for (i, v) in flat.iter().enumerate() {
                    planes[i % n][i / n] = *v;
                }
                self.ljpeg(&planes, fw, fh, n)
            }
            Codec::LjpegQuad => {
                let (fw, fh) = (tw / 2, tl / 2);
                let mut planes = vec![vec![0u16; fw * fh]; 4];
                for y in 0..fh {
                    for x in 0..fw {
                        for (c, plane) in planes.iter_mut().enumerate() {
                            plane[y * fw + x] = rows[2 * y + (c >> 1)][2 * x + (c & 1)];
                        }
                    }
                }
                self.ljpeg(&planes, fw, fh, 4)
            }
        }
    }

    /// The bytes of each row of a chunk, as the uncompressed codec stores them.
    fn row_bytes(&self, rows: &[Vec<u16>]) -> Vec<Vec<u8>> {
        rows.iter()
            .map(|row| match self.kind {
                Kind::Uint => pack(self.fmt, std::slice::from_ref(row), self.bits),
                _ => row
                    .iter()
                    .flat_map(|i| {
                        let pattern = self.pattern(*i);
                        let be = pattern.to_be_bytes();
                        let n = usize::from(self.bits / 8);
                        let mut b = be[4 - n..].to_vec();
                        if self.fmt.le {
                            b.reverse();
                        }
                        b
                    })
                    .collect(),
            })
            .collect()
    }

    /// The bit pattern stored for the image index `i`.
    fn pattern(&self, i: u16) -> u32 {
        match self.kind {
            Kind::Uint => u32::from(i),
            Kind::Wide => u32::from(i) * 4099,
            Kind::Float => {
                let v = self.value(i);
                match self.bits {
                    16 => u32::from(half::f16::from_f64(v).to_bits()),
                    32 => (v as f32).to_bits(),
                    _ => {
                        // 24 bits: sign, 7 exponent bits with bias 63, 16 mantissa bits.
                        let b = (v as f32).to_bits();
                        let exp = (b >> 23 & 0xFF) as i32;
                        if exp == 0 {
                            0
                        } else {
                            ((b >> 31) << 23)
                                | (((exp - 127 + 63) as u32) << 16)
                                | ((b >> 7) & 0xFFFF)
                        }
                    }
                }
            }
        }
    }

    /// Applies `Spec::predictor` to the rows of a chunk (`cps` samples per pixel).
    fn predict(&self, rows: Vec<Vec<u8>>, cps: usize) -> Vec<Vec<u8>> {
        use crate::dng::samples::predictor as p;
        let step = cps * p::column_step(self.predictor);
        let bps = usize::from(self.bits / 8);
        rows.into_iter()
            .map(|mut row| {
                if p::is_horizontal(self.predictor) {
                    let n = row.len() / bps;
                    let read = |row: &[u8], i: usize| -> u32 {
                        let mut v = 0u32;
                        let b = &row[i * bps..(i + 1) * bps];
                        if self.fmt.le {
                            for x in b.iter().rev() {
                                v = v << 8 | u32::from(*x);
                            }
                        } else {
                            for x in b {
                                v = v << 8 | u32::from(*x);
                            }
                        }
                        v
                    };
                    let samples: Vec<u32> = (0..n).map(|i| read(&row, i)).collect();
                    for i in (step..n).rev() {
                        let d = samples[i].wrapping_sub(samples[i - step]);
                        let be = d.to_be_bytes();
                        let mut b = be[4 - bps..].to_vec();
                        if self.fmt.le {
                            b.reverse();
                        }
                        row[i * bps..(i + 1) * bps].copy_from_slice(&b);
                    }
                    row
                } else if p::is_float(self.predictor) {
                    // Big-endian groups, then byte planes (most significant first), then deltas.
                    let n = row.len() / bps;
                    let mut be = Vec::with_capacity(row.len());
                    for i in 0..n {
                        let mut g = row[i * bps..(i + 1) * bps].to_vec();
                        if self.fmt.le {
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
                } else {
                    row
                }
            })
            .collect()
    }

    fn ljpeg(&self, planes: &[Vec<u16>], fw: usize, fh: usize, n: usize) -> Vec<u8> {
        let params = EncodeParams {
            precision: self.bits as u8,
            predictor: 1,
            point_transform: 0,
            restart_interval: 0,
            sony_420_quirk: false,
            huffman: HuffmanChoice::Optimal,
            width: fw,
            height: fh,
            sampling: vec![(1, 1); n],
        };
        ljpeg_enc::encode_with(planes, &params, self.ssss16_extra_bits)
    }

    fn build(&self) -> Vec<u8> {
        let fmt = self.fmt;
        let mut file = File::new(fmt);
        let img = self.expected();
        let (w, h) = (self.width as usize, self.height as usize);
        let planes = if self.planar {
            usize::from(self.spp)
        } else {
            1
        };
        let mut chunks: Vec<Vec<u8>> = Vec::new();
        let (tw, tl) = match self.tile {
            Some((a, b)) => (a as usize, b as usize),
            None => (w, self.rows_per_strip as usize),
        };
        let (across, down) = (w.div_ceil(tw), h.div_ceil(tl));
        for plane in 0..planes {
            for ty in 0..down {
                for tx in 0..across {
                    let p = self.planar.then_some(plane);
                    let cps = if self.planar {
                        1
                    } else {
                        usize::from(self.spp)
                    };
                    let rows = self.chunk_samples(&img, tx * tw, ty * tl, tw, tl, p);
                    chunks.push(self.encode_chunk(&rows, tw, tl, cps));
                }
            }
        }
        let offsets: Vec<u64> = chunks.iter().map(|c| file.blob(c)).collect();
        let counts: Vec<u64> = chunks.iter().map(|c| c.len() as u64).collect();

        let mut raw = vec![
            fmt.long(tags::NEW_SUBFILE_TYPE, &[0]),
            fmt.long(tags::IMAGE_WIDTH, &[self.width]),
            fmt.long(tags::IMAGE_LENGTH, &[self.height]),
            fmt.short(
                tags::BITS_PER_SAMPLE,
                &vec![self.bits; usize::from(self.spp)],
            ),
            fmt.short(tags::COMPRESSION, &[self.compression]),
            fmt.short(tags::PHOTOMETRIC, &[self.photometric]),
            fmt.short(tags::SAMPLES_PER_PIXEL, &[self.spp]),
        ];
        if self.planar {
            raw.push(fmt.short(tags::PLANAR_CONFIGURATION, &[2]));
        }
        if self.tile.is_some() {
            raw.push(fmt.long(tags::TILE_WIDTH, &[tw as u32]));
            raw.push(fmt.long(tags::TILE_LENGTH, &[tl as u32]));
            raw.push(fmt.wide(tags::TILE_OFFSETS, &offsets));
            raw.push(fmt.wide(tags::TILE_BYTE_COUNTS, &counts));
        } else {
            raw.push(fmt.long(tags::ROWS_PER_STRIP, &[self.rows_per_strip]));
            raw.push(fmt.wide(tags::STRIP_OFFSETS, &offsets));
            raw.push(fmt.wide(tags::STRIP_BYTE_COUNTS, &counts));
        }
        if self.interleave > 1 {
            raw.push(fmt.long(tags::ROW_INTERLEAVE_FACTOR, &[self.interleave]));
        }
        if self.predictor != 1 {
            raw.push(fmt.short(tags::PREDICTOR, &[self.predictor]));
        }
        if self.fill_reversed {
            raw.push(fmt.short(tags::FILL_ORDER, &[2]));
        }
        if let Some((rows, cols, pattern)) = &self.cfa {
            raw.push(fmt.short(tags::CFA_REPEAT_PATTERN_DIM, &[*rows, *cols]));
            raw.push(fmt.bytes(tags::CFA_PATTERN, pattern));
        }
        raw.extend(self.extra.iter().map(|e| Ent {
            tag: e.tag,
            ty: e.ty,
            count: e.count,
            data: e.data.clone(),
        }));

        let mut root = vec![
            fmt.ascii(tags::MAKE, &self.make),
            fmt.ascii(tags::MODEL, &self.model),
            fmt.bytes(tags::DNG_VERSION, &self.dng_version),
            fmt.bytes(tags::DNG_BACKWARD_VERSION, &[1, 1, 0, 0]),
        ];
        if let Some(n) = self.matrix_planes {
            let values: Vec<f64> = (0..3 * n)
                .map(|i| if i % 4 == 0 { 1.0 } else { 0.1 })
                .collect();
            root.push(fmt.srational(tags::COLOR_MATRIX_1, &values));
        }
        root.extend(self.root_extra.iter().map(|e| Ent {
            tag: e.tag,
            ty: e.ty,
            count: e.count,
            data: e.data.clone(),
        }));

        let first = if self.in_sub {
            let mut subs = Vec::new();
            if self.decoy {
                // A smaller RGB preview with NewSubFileType 1: never the raw image.
                let thumb = file.blob(&[0u8; 8 * 8 * 3]);
                let d = vec![
                    fmt.long(tags::NEW_SUBFILE_TYPE, &[1]),
                    fmt.long(tags::IMAGE_WIDTH, &[8]),
                    fmt.long(tags::IMAGE_LENGTH, &[8]),
                    fmt.short(tags::BITS_PER_SAMPLE, &[8, 8, 8]),
                    fmt.short(tags::COMPRESSION, &[1]),
                    fmt.short(tags::PHOTOMETRIC, &[2]),
                    fmt.short(tags::SAMPLES_PER_PIXEL, &[3]),
                    fmt.wide(tags::STRIP_OFFSETS, &[thumb]),
                    fmt.wide(tags::STRIP_BYTE_COUNTS, &[192]),
                    fmt.long(tags::ROWS_PER_STRIP, &[8]),
                ];
                subs.push(file.ifd(d));
            }
            subs.push(file.ifd(raw));
            root.push(fmt.sub_ifds(&subs));
            file.ifd(root)
        } else {
            root.extend(raw);
            file.ifd(root)
        };
        file.finish(first)
    }
}

/// The position of the 12-byte entry of `tag` in the first IFD of a classic little-endian file.
fn entry_at(bytes: &[u8], tag: u16) -> usize {
    let ifd = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let count = u16::from_le_bytes(bytes[ifd..ifd + 2].try_into().unwrap()) as usize;
    (0..count)
        .map(|i| ifd + 2 + i * 12)
        .find(|at| bytes[*at..*at + 2] == tag.to_le_bytes())
        .expect("the tag is in the file")
}

/// Overwrites the inline value of a one-value LONG entry.
fn patch_long(bytes: &mut [u8], tag: u16, value: u32) {
    let at = entry_at(bytes, tag);
    bytes[at + 8..at + 12].copy_from_slice(&value.to_le_bytes());
}

fn refusal_of(result: Result<impl std::fmt::Debug, RawError>) -> DngRefusal {
    match result {
        Err(RawError::Dng(r)) => r,
        other => panic!("expected a DNG refusal, got {other:?}"),
    }
}

fn damaged_of(result: Result<impl std::fmt::Debug, RawError>) {
    assert!(
        matches!(refusal_of(result), DngRefusal::Damaged { .. }),
        "expected Damaged"
    );
}

// ---------------------------------------------------------------------------------------------
// Container and storage
// ---------------------------------------------------------------------------------------------

#[test]
fn classic_and_bigtiff_in_both_byte_orders_decode_the_same_samples() {
    for fmt in FORMATS {
        for bits in [8u16, 10, 12, 14, 16] {
            let spec = Spec::bayer(fmt, 19, 11, bits);
            let bytes = spec.build();
            let info = probe_bytes(&bytes).unwrap_or_else(|e| panic!("{fmt:?} {bits}: {e:?}"));
            assert_eq!(info.big_tiff, fmt.big);
            assert_eq!(info.little_endian, fmt.le);
            assert_eq!(
                (info.width, info.height, info.bits_per_sample),
                (19, 11, bits)
            );
            let decoded = decode_bytes(&bytes).unwrap();
            assert_eq!(decoded.data, spec.expected(), "{fmt:?} {bits}");
        }
    }
}

#[test]
fn the_raw_image_is_found_in_a_subifd_and_a_preview_is_not_taken_for_it() {
    for fmt in FORMATS {
        let mut spec = Spec::bayer(fmt, 16, 8, 12);
        spec.in_sub = true;
        spec.decoy = true;
        let bytes = spec.build();
        let info = probe_bytes(&bytes).unwrap();
        assert_eq!((info.width, info.height, info.photometric), (16, 8, 32803));
        assert_eq!(decode_bytes(&bytes).unwrap().data, spec.expected());
    }
}

#[test]
fn a_file_that_is_not_a_dng_is_not_an_arw_either() {
    let mut spec = Spec::bayer(FORMATS[0], 8, 8, 12);
    spec.in_sub = false;
    let mut bytes = spec.build();
    // Turn DNGVersion into a tag nobody knows.
    let at = entry_at(&bytes, tags::DNG_VERSION);
    bytes[at..at + 2].copy_from_slice(&0xC6F0u16.to_le_bytes());
    assert!(matches!(probe_bytes(&bytes), Err(RawError::NotArw)));
}

#[test]
fn strips_and_tiles_with_edge_pieces_decode() {
    for fmt in [FORMATS[0], FORMATS[3]] {
        let mut strips = Spec::bayer(fmt, 21, 17, 14);
        strips.rows_per_strip = 4;
        assert_eq!(
            decode_bytes(&strips.build()).unwrap().data,
            strips.expected()
        );

        let mut tiles = Spec::bayer(fmt, 21, 17, 12);
        tiles.tile = Some((8, 8));
        assert_eq!(decode_bytes(&tiles.build()).unwrap().data, tiles.expected());
    }
}

#[test]
fn lossless_jpeg_one_stream_per_tile_and_strip() {
    for tile in [None, Some((16u32, 16u32))] {
        let mut spec = Spec::bayer(FORMATS[0], 40, 24, 14);
        spec.compression = 7;
        spec.codec = Codec::Ljpeg(1);
        spec.tile = tile;
        spec.rows_per_strip = 8;
        assert_eq!(
            decode_bytes(&spec.build()).unwrap().data,
            spec.expected(),
            "{tile:?}"
        );
    }
}

#[test]
fn a_mosaic_in_two_and_four_components_is_put_back_in_column_order() {
    for n in [2usize, 4] {
        for tile in [None, Some((16u32, 8u32))] {
            let mut spec = Spec::bayer(FORMATS[1], 32, 16, 12);
            spec.compression = 7;
            spec.codec = Codec::Ljpeg(n);
            spec.tile = tile;
            spec.rows_per_strip = 8;
            assert_eq!(
                decode_bytes(&spec.build()).unwrap().data,
                spec.expected(),
                "{n} {tile:?}"
            );
        }
    }
}

#[test]
fn a_frame_of_another_shape_with_the_chunks_sample_count_is_read_in_raster_order() {
    // Mosaics: 32 by 16 as one component 64 wide, 16 wide, two components 32 and 8 wide, four components 32 and
    // 4 wide (a four-component frame half the chunk's width and height is the quad layout, which wins), strips and tiles, 12 and 14 bits.
    let shapes = [(1usize, 64usize), (1, 16), (2, 32), (2, 8), (4, 32), (4, 4)];
    for (n, fw) in shapes {
        for tile in [None, Some((16u32, 8u32))] {
            for bits in [12u16, 14] {
                let mut spec = Spec::bayer(FORMATS[1], 32, 16, bits);
                spec.compression = 7;
                spec.rows_per_strip = 8;
                spec.tile = tile;
                // A chunk holds tw * rows samples: 32 * 8 = 256 for a strip and 16 * 8 = 128 for a tile.
                let chunk = if tile.is_some() { 128 } else { 256 };
                if chunk % (n * fw) != 0 {
                    continue;
                }
                spec.codec = Codec::LjpegFrame(n, fw, 0);
                assert_eq!(
                    decode_bytes(&spec.build()).unwrap().data,
                    spec.expected(),
                    "{n} components, frame {fw} wide, {tile:?}, {bits} bits"
                );
            }
        }
    }
    // LinearRaw: three samples a pixel in a frame of one component.
    let mut spec = Spec::linear(FORMATS[0], 24, 10, 12, 3);
    spec.compression = 7;
    spec.rows_per_strip = 5;
    spec.codec = Codec::LjpegFrame(1, 40, 0);
    assert_eq!(decode_bytes(&spec.build()).unwrap().data, spec.expected());
}

#[test]
fn a_frame_whose_sample_count_differs_from_the_chunks_is_damaged() {
    // One and three frame rows too many.
    for extra in [1usize, 3] {
        let mut spec = Spec::bayer(FORMATS[1], 32, 16, 12);
        spec.compression = 7;
        spec.rows_per_strip = 8;
        spec.codec = Codec::LjpegFrame(1, 64, extra);
        damaged_of(decode_bytes(&spec.build()));
        spec.codec = Codec::LjpegFrame(2, 64, extra);
        damaged_of(decode_bytes(&spec.build()));
    }
}

#[test]
fn a_strip_byte_count_below_the_geometry_is_resolved_for_floats_and_wide_integers() {
    // The short-chunk rule (the geometry of an uncompressed strip decides, within the room the file has) holds for
    // samples of 16, 24 and 32 bits as floats and of 24 and 32 bits as integers (`patch_long` edits a classic
    // little-endian file, `FORMATS[0]`).
    let cases = [
        (16u16, Kind::Float),
        (24, Kind::Float),
        (32, Kind::Float),
        (24, Kind::Wide),
        (32, Kind::Wide),
    ];
    let fmt = FORMATS[0];
    for (bits, kind) in cases {
        let spec = Spec::valued(fmt, 8, 8, bits, kind);
        let mut bytes = spec.build();
        assert_eq!(
            decode_bytes(&bytes).unwrap().data,
            spec.expected_values(),
            "{bits} bits, {kind:?}: the file as written"
        );
        patch_long(&mut bytes, tags::STRIP_BYTE_COUNTS, 4);
        assert_eq!(
            decode_bytes(&bytes).unwrap().data,
            spec.expected_values(),
            "{bits} bits, {kind:?}: a strip byte count of 4"
        );
        // The strip starts 10 bytes before the end of the file: the rows are not there.
        let at = bytes.len() as u32 - 10;
        patch_long(&mut bytes, tags::STRIP_OFFSETS, at);
        damaged_of(decode_bytes(&bytes));
    }
}

#[test]
fn a_difference_of_category_16_follows_the_dng_version() {
    // A 16-bit mosaic that jumps by exactly 32768 between neighbours, so that most differences are category 16.
    for (version, extra) in [
        ([1u8, 0, 0, 0], true),
        ([1, 0, 9, 9], true),
        ([1, 1, 0, 0], false),
        ([1, 4, 0, 0], false),
    ] {
        for components in [1usize, 2] {
            // Each component alternates between 100 and 32868, so its differences are all category 16.
            let samples: Vec<u16> = (0..16 * 8)
                .map(|i| {
                    if (i / components) % 2 == 0 {
                        100
                    } else {
                        32_868
                    }
                })
                .collect();
            for tile in [None, Some((8u32, 4u32))] {
                let mut spec = Spec::bayer(FORMATS[1], 16, 8, 16);
                spec.compression = 7;
                spec.codec = Codec::Ljpeg(components);
                spec.rows_per_strip = 4;
                spec.tile = tile;
                spec.samples = Some(samples.clone());
                spec.dng_version = version;
                // The stream written the way the version's writers wrote it reads back exactly.
                spec.ssss16_extra_bits = extra;
                assert_eq!(
                    decode_bytes(&spec.build()).unwrap().data,
                    spec.expected(),
                    "version {version:?}, {components} components, {tile:?}"
                );
                // The other convention is never applied to the version: the same samples written the other way
                // do not read back as they were (a wrong sample or a refusal), and never as the right ones.
                spec.ssss16_extra_bits = !extra;
                if let Ok(image) = decode_bytes(&spec.build()) {
                    assert_ne!(
                        image.data,
                        spec.expected(),
                        "version {version:?}, {components} components, {tile:?}: read both"
                    );
                }
            }
        }
    }
}

#[test]
fn the_quad_layout_of_four_components_is_put_back() {
    let mut spec = Spec::bayer(FORMATS[0], 32, 16, 14);
    spec.compression = 7;
    spec.codec = Codec::LjpegQuad;
    spec.tile = Some((16, 8));
    assert_eq!(decode_bytes(&spec.build()).unwrap().data, spec.expected());
}

#[test]
fn linear_raw_chunky_and_planar_in_both_codecs() {
    for planar in [false, true] {
        for compression in [1u16, 7] {
            let mut spec = Spec::linear(FORMATS[0], 24, 10, 12, 3);
            spec.planar = planar;
            spec.compression = compression;
            spec.rows_per_strip = 5;
            if compression == 7 {
                spec.codec = Codec::Ljpeg(if planar { 1 } else { 3 });
            }
            let bytes = spec.build();
            let info = probe_bytes(&bytes).unwrap();
            assert!(matches!(info.layout, RawLayout::Linear { planes: 3, .. }));
            assert_eq!(info.planar, planar);
            assert_eq!(
                decode_bytes(&bytes).unwrap().data,
                spec.expected(),
                "planar {planar} comp {compression}"
            );
        }
    }
    // Tiles that do not divide the image.
    let mut spec = Spec::linear(FORMATS[2], 25, 13, 14, 3);
    spec.compression = 7;
    spec.codec = Codec::Ljpeg(3);
    spec.tile = Some((16, 8));
    assert_eq!(decode_bytes(&spec.build()).unwrap().data, spec.expected());
}

#[test]
fn row_interleave_is_undone_per_tile() {
    for (compression, codec) in [(1u16, Codec::Raw), (7, Codec::Ljpeg(1))] {
        for k in [2u32, 4] {
            let mut spec = Spec::bayer(FORMATS[0], 16, 16, 12);
            spec.compression = compression;
            spec.codec = codec;
            spec.interleave = k;
            spec.tile = Some((8, 8));
            let bytes = spec.build();
            assert_eq!(probe_bytes(&bytes).unwrap().row_interleave, k);
            assert_eq!(
                decode_bytes(&bytes).unwrap().data,
                spec.expected(),
                "k {k} comp {compression}"
            );
        }
    }
}

#[test]
fn the_linearization_table_is_applied_while_decoding() {
    let fmt = FORMATS[0];
    let mut spec = Spec::bayer(fmt, 16, 8, 8);
    let table: Vec<u16> = (0..256u32).map(|v| (v * 16 + 5) as u16).collect();
    spec.extra
        .push(fmt.short(tags::LINEARIZATION_TABLE, &table));
    let bytes = spec.build();
    let info = probe_bytes(&bytes).unwrap();
    assert_eq!(info.levels.linearization.as_ref().map(Vec::len), Some(256));
    // Without a WhiteLevel the table's output range is 16 bits.
    assert_eq!(info.levels.white, vec![65535.0; 3]);
    let want: Vec<u16> = spec
        .expected()
        .iter()
        .map(|v| table[usize::from(*v)])
        .collect();
    assert_eq!(decode_bytes(&bytes).unwrap().data, want);
}

#[test]
fn a_short_linearization_table_holds_its_last_entry_and_a_table_with_a_bad_value_is_damage() {
    let fmt = FORMATS[0];
    let mut spec = Spec::bayer(fmt, 16, 8, 8);
    spec.extra
        .push(fmt.short(tags::LINEARIZATION_TABLE, &[0, 1, 2, 3]));
    let want: Vec<u16> = spec.expected().iter().map(|v| (*v).min(3)).collect();
    assert_eq!(decode_bytes(&spec.build()).unwrap().data, want);

    let mut bad = Spec::bayer(fmt, 16, 8, 8);
    bad.extra.push(Ent {
        tag: tags::LINEARIZATION_TABLE,
        ty: ft::LONG,
        count: 2,
        data: fmt.u32(70_000).into_iter().chain(fmt.u32(1)).collect(),
    });
    damaged_of(probe_bytes(&bad.build()));
}

// ---------------------------------------------------------------------------------------------
// Levels, crops, orientation
// ---------------------------------------------------------------------------------------------

#[test]
fn levels_follow_the_phase_and_the_active_area_moves_the_cfa() {
    let fmt = FORMATS[0];
    let mut spec = Spec::bayer(fmt, 32, 24, 14);
    spec.extra = vec![
        fmt.short(tags::BLACK_LEVEL_REPEAT_DIM, &[2, 2]),
        fmt.rational(tags::BLACK_LEVEL, &[(100, 1), (101, 1), (102, 1), (103, 1)]),
        fmt.short(tags::WHITE_LEVEL, &[16000]),
        // An odd corner: the file anchors the pattern and the black level repeat at it.
        fmt.long(tags::ACTIVE_AREA, &[3, 5, 21, 29]),
    ];
    let info = probe_bytes(&spec.build()).unwrap();
    assert_eq!(
        info.active_area,
        Rect {
            x: 5,
            y: 3,
            width: 24,
            height: 18
        }
    );
    let RawLayout::Cfa(cfa) = &info.layout else {
        panic!()
    };
    // The file's pattern (RGGB) starts at the active corner (5, 3), as the DNG SDK reads it: seen from the stored
    // origin, one column and one row before it, the first pixel is blue and the next green.
    assert_eq!(cfa.plane_at(0, 0), 2);
    assert_eq!(cfa.plane_at(1, 0), 1);
    let at_corner = cfa.shifted(5, 3);
    // Pixel (5, 3) is the file's first pixel: red.
    assert_eq!(at_corner.plane_at(0, 0), 0);
    // The black level repeat starts at the active corner too: the file's 100 is at (5, 3).
    let phase = info.levels.per_phase(&info.layout);
    assert_eq!(
        (phase.black_at(0, 0, 0), phase.black_at(1, 0, 0)),
        (103.0, 102.0)
    );
    assert_eq!(
        (phase.black_at(0, 1, 0), phase.black_at(1, 1, 0)),
        (101.0, 100.0)
    );
    assert_eq!(phase.white_of(0), 16000.0);
    let moved = phase.shifted(5, 3);
    assert_eq!(moved.black_at(0, 0, 0), 100.0);
}

#[test]
fn the_default_crop_is_relative_to_the_active_area_and_a_crop_that_does_not_fit_is_ignored() {
    let fmt = FORMATS[0];
    let mut spec = Spec::bayer(fmt, 32, 24, 12);
    spec.extra = vec![
        fmt.long(tags::ACTIVE_AREA, &[2, 4, 22, 30]),
        fmt.long(tags::DEFAULT_CROP_ORIGIN, &[3, 2]),
        fmt.long(tags::DEFAULT_CROP_SIZE, &[10, 12]),
    ];
    let info = probe_bytes(&spec.build()).unwrap();
    assert_eq!(
        info.default_crop,
        Rect {
            x: 7,
            y: 4,
            width: 10,
            height: 12
        }
    );

    spec.extra[2] = fmt.long(tags::DEFAULT_CROP_SIZE, &[100, 12]);
    let info = probe_bytes(&spec.build()).unwrap();
    assert_eq!(info.default_crop, info.active_area);
}

#[test]
fn orientation_is_read_and_a_wrong_value_is_upright() {
    let fmt = FORMATS[1];
    for (value, want) in [(6u16, 6u16), (8, 8), (3, 3), (0, 1), (9, 1)] {
        let mut spec = Spec::bayer(fmt, 8, 8, 12);
        spec.root_extra = vec![fmt.short(tags::ORIENTATION, &[value])];
        assert_eq!(
            probe_bytes(&spec.build()).unwrap().orientation,
            want,
            "{value}"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Kind
// ---------------------------------------------------------------------------------------------

#[test]
fn the_own_export_check_comes_before_the_sony_check() {
    let fmt = FORMATS[0];
    let mut own = Spec::bayer(fmt, 8, 8, 12);
    own.make = "SONY".into();
    own.model = "ILCE-7RM4".into();
    own.root_extra = vec![fmt.ascii(tags::UNIQUE_CAMERA_MODEL, "Yellowmoon AWG4")];
    assert_eq!(probe_bytes(&own.build()).unwrap().kind, DngKind::OwnExport);

    let mut sony = Spec::bayer(fmt, 8, 8, 12);
    sony.make = "SONY".into();
    sony.model = "ILCE-7RM4".into();
    assert_eq!(probe_bytes(&sony.build()).unwrap().kind, DngKind::Sony);

    assert_eq!(
        probe_bytes(&Spec::bayer(fmt, 8, 8, 12).build())
            .unwrap()
            .kind,
        DngKind::Other
    );
}

// ---------------------------------------------------------------------------------------------
// The refusals of section 6.6 (G7)
// ---------------------------------------------------------------------------------------------

#[test]
fn g7_a_dng_without_colour_information_is_refused_with_its_sentence() {
    let mut spec = Spec::linear(FORMATS[0], 8, 8, 12, 3);
    spec.matrix_planes = None;
    let r = refusal_of(probe_bytes(&spec.build()));
    assert!(matches!(r, DngRefusal::NoColourInfo));
    assert_eq!(
        r.sentence(),
        "This DNG has no colour information. Yellowmoon can't place its colours."
    );
    let mut bayer = Spec::bayer(FORMATS[0], 8, 8, 12);
    bayer.matrix_planes = None;
    assert!(matches!(
        refusal_of(probe_bytes(&bayer.build())),
        DngRefusal::NoColourInfo
    ));
}

#[test]
fn g7_a_dng_that_holds_no_raw_is_refused() {
    let fmt = FORMATS[0];
    let mut spec = Spec::bayer(fmt, 8, 8, 8);
    spec.photometric = 2;
    spec.spp = 3;
    spec.cfa = None;
    let r = refusal_of(probe_bytes(&spec.build()));
    assert!(matches!(r, DngRefusal::NotARaw));
    assert_eq!(
        r.sentence(),
        "This DNG holds a picture that is not a raw. Yellowmoon needs a raw file."
    );
}

#[test]
fn g7_more_than_four_planes_are_refused() {
    let mut spec = Spec::linear(FORMATS[0], 8, 8, 12, 5);
    spec.matrix_planes = Some(5);
    let r = refusal_of(probe_bytes(&spec.build()));
    assert!(matches!(r, DngRefusal::TooManyPlanes));
    assert_eq!(
        r.sentence(),
        "This DNG has more colour channels than Yellowmoon can read."
    );
    // A mosaic that uses five colours is refused in the same way.
    let mut mosaic = Spec::bayer(FORMATS[0], 8, 10, 12);
    mosaic.cfa = Some((5, 1, vec![0, 1, 2, 3, 4]));
    mosaic.extra = vec![FORMATS[0].bytes(tags::CFA_PLANE_COLOR, &[0, 1, 2, 3, 4])];
    assert!(matches!(
        refusal_of(probe_bytes(&mosaic.build())),
        DngRefusal::TooManyPlanes
    ));
}

#[test]
fn g7_a_pattern_larger_than_16_by_16_is_refused() {
    let mut spec = Spec::bayer(FORMATS[0], 40, 40, 12);
    spec.cfa = Some((17, 17, vec![0; 289]));
    let r = refusal_of(probe_bytes(&spec.build()));
    assert!(matches!(r, DngRefusal::PatternTooLarge));
    assert_eq!(
        r.sentence(),
        "This photo uses a colour filter pattern Yellowmoon can't read."
    );
}

#[test]
fn g7_an_unknown_compression_is_refused() {
    let mut spec = Spec::bayer(FORMATS[0], 8, 8, 12);
    spec.compression = 99;
    let r = refusal_of(probe_bytes(&spec.build()));
    assert!(matches!(r, DngRefusal::UnknownCompression));
    assert_eq!(
        r.sentence(),
        "This DNG uses a compression Yellowmoon can't read."
    );
}

#[test]
fn g7_damaged_files_are_refused_and_a_bad_pattern_is_never_rggb() {
    let fmt = FORMATS[0];
    let spec = Spec::bayer(fmt, 8, 8, 12);
    // A strip that starts beyond the end of the file.
    let mut bytes = spec.build();
    patch_long(&mut bytes, tags::STRIP_OFFSETS, 0x7fff_0000);
    damaged_of(probe_bytes(&bytes));
    // A strip whose byte count runs past the end of the file.
    let mut bytes = spec.build();
    patch_long(&mut bytes, tags::STRIP_BYTE_COUNTS, 0x7fff_0000);
    damaged_of(probe_bytes(&bytes));
    // A strip whose byte count is below what its rows need while the file holds the rows: the geometry
    // decides (TIFF 6.0 fixes the size of an uncompressed strip); the samples are the whole strip's.
    let mut bytes = spec.build();
    patch_long(&mut bytes, tags::STRIP_BYTE_COUNTS, 4);
    assert_eq!(decode_bytes(&bytes).unwrap().data, spec.expected());
    // The same count with the strip starting 10 bytes before the end of the file: the rows are not there.
    let at = bytes.len() as u32 - 10;
    patch_long(&mut bytes, tags::STRIP_OFFSETS, at);
    damaged_of(decode_bytes(&bytes));

    // No CFAPattern at all; an index with no plane; a pattern too short for its repeat.
    let mut missing = Spec::bayer(fmt, 8, 8, 12);
    missing.cfa = None;
    damaged_of(probe_bytes(&missing.build()));
    let mut outside = Spec::bayer(fmt, 8, 8, 12);
    outside.cfa = Some((2, 2, vec![0, 1, 1, 7]));
    damaged_of(probe_bytes(&outside.build()));
    let mut short = Spec::bayer(fmt, 8, 8, 12);
    short.cfa = Some((2, 2, vec![0, 1, 1]));
    damaged_of(probe_bytes(&short.build()));
    // An unused plane (the colour list names three, the pattern uses two).
    let mut unused = Spec::bayer(fmt, 8, 8, 12);
    unused.cfa = Some((2, 2, vec![0, 1, 1, 0]));
    damaged_of(probe_bytes(&unused.build()));

    // A tile that does not decode: not a JPEG at all.
    let mut junk = Spec::bayer(fmt, 16, 16, 12);
    junk.compression = 7;
    let mut bytes = junk.build();
    for b in &mut bytes[8..40] {
        *b = 0x55;
    }
    // Compression 7 over uncompressed bytes: the reader must report damage, not panic.
    damaged_of(decode_bytes(&bytes));
}

#[test]
fn g7_an_image_over_the_sample_ceiling_is_too_large() {
    // Build by hand: only the tags matter, the strip is never read.
    let fmt = FORMATS[0];
    let mut file = File::new(fmt);
    let at = file.blob(&[0u8; 16]);
    let raw = vec![
        fmt.bytes(tags::DNG_VERSION, &[1, 4, 0, 0]),
        fmt.srational(tags::COLOR_MATRIX_1, &[1.0; 9]),
        fmt.long(tags::NEW_SUBFILE_TYPE, &[0]),
        fmt.long(tags::IMAGE_WIDTH, &[40_000]),
        fmt.long(tags::IMAGE_LENGTH, &[40_000]),
        fmt.short(tags::BITS_PER_SAMPLE, &[12]),
        fmt.short(tags::COMPRESSION, &[1]),
        fmt.short(tags::PHOTOMETRIC, &[32803]),
        fmt.short(tags::SAMPLES_PER_PIXEL, &[1]),
        fmt.long(tags::ROWS_PER_STRIP, &[40_000]),
        fmt.wide(tags::STRIP_OFFSETS, &[at]),
        fmt.wide(tags::STRIP_BYTE_COUNTS, &[16]),
        fmt.short(tags::CFA_REPEAT_PATTERN_DIM, &[2, 2]),
        fmt.bytes(tags::CFA_PATTERN, &[0, 1, 1, 2]),
    ];
    let first = file.ifd(raw);
    let bytes = file.finish(first);
    let r = refusal_of(probe_bytes(&bytes));
    assert!(matches!(r, DngRefusal::TooLarge));
    assert_eq!(r.sentence(), "This DNG is too large for Yellowmoon.");
}

/// A four-plane image that states a huge size over a 16-byte strip. Only the tags matter.
fn forged_size(fmt: Fmt, width: u32, height: u32) -> Vec<u8> {
    let mut file = File::new(fmt);
    let at = file.blob(&[0u8; 16]);
    let raw = vec![
        fmt.bytes(tags::DNG_VERSION, &[1, 4, 0, 0]),
        fmt.srational(tags::COLOR_MATRIX_1, &[1.0; 12]),
        fmt.long(tags::NEW_SUBFILE_TYPE, &[0]),
        fmt.long(tags::IMAGE_WIDTH, &[width]),
        fmt.long(tags::IMAGE_LENGTH, &[height]),
        fmt.short(tags::BITS_PER_SAMPLE, &[16]),
        fmt.short(tags::COMPRESSION, &[1]),
        fmt.short(tags::PHOTOMETRIC, &[34892]),
        fmt.short(tags::SAMPLES_PER_PIXEL, &[4]),
        fmt.long(tags::ROWS_PER_STRIP, &[height]),
        fmt.wide(tags::STRIP_OFFSETS, &[at]),
        fmt.wide(tags::STRIP_BYTE_COUNTS, &[16]),
    ];
    let first = file.ifd(raw);
    file.finish(first)
}

#[test]
fn g7_a_size_whose_sample_count_overflows_is_too_large() {
    // 2^31 by 2^31 by 4 is 2^64, which is 0 in a `u64` that wraps; the other size overflows to a
    // large number (fuzz finding).
    for fmt in FORMATS {
        for (width, height) in [(1 << 31, 1 << 31), (u32::MAX, u32::MAX)] {
            let bytes = forged_size(fmt, width, height);
            for r in [
                refusal_of(probe_bytes(&bytes)),
                refusal_of(decode_bytes(&bytes)),
            ] {
                assert!(
                    matches!(r, DngRefusal::TooLarge),
                    "{width} x {height}: {r:?}"
                );
            }
        }
    }
}

#[test]
fn a_sub_tile_block_size_is_still_not_yet() {
    let fmt = FORMATS[0];
    let mut sub_tile = Spec::bayer(fmt, 8, 8, 12);
    sub_tile.extra = vec![fmt.long(tags::SUB_TILE_BLOCK_SIZE, &[2, 2])];
    let r = refusal_of(probe_bytes(&sub_tile.build()));
    assert!(matches!(r, DngRefusal::NotYet { .. }));
    assert_eq!(r.sentence(), "Yellowmoon can't read this kind of DNG yet.");
}

#[test]
fn the_refusals_have_their_kinds() {
    assert!(!DngRefusal::NoColourInfo.sentence().is_empty());
    let damaged = RawError::Dng(DngRefusal::Damaged { detail: "x".into() });
    assert_eq!(damaged.kind(), "corrupt");
    for r in [
        DngRefusal::NoColourInfo,
        DngRefusal::NotARaw,
        DngRefusal::TooManyPlanes,
        DngRefusal::PatternTooLarge,
        DngRefusal::UnknownCompression,
        DngRefusal::TooLarge,
        DngRefusal::NotYet { what: "x".into() },
    ] {
        assert_eq!(RawError::Dng(r).kind(), "unsupported");
    }
}

// ---------------------------------------------------------------------------------------------
// Hostile input
// ---------------------------------------------------------------------------------------------

#[test]
fn damaged_bytes_never_panic() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut specs = Vec::new();
    for fmt in [FORMATS[0], FORMATS[3]] {
        let mut a = Spec::bayer(fmt, 16, 8, 12);
        a.in_sub = true;
        specs.push(a);
        let mut b = Spec::bayer(fmt, 16, 16, 12);
        b.compression = 7;
        b.codec = Codec::Ljpeg(2);
        b.tile = Some((8, 8));
        specs.push(b);
        let mut c = Spec::linear(fmt, 16, 8, 12, 3);
        c.planar = true;
        specs.push(c);
    }
    for spec in specs {
        let bytes = spec.build();
        // Truncations.
        for len in (0..bytes.len()).step_by(7) {
            let _ = probe_bytes(&bytes[..len]);
            let _ = decode_bytes(&bytes[..len]);
        }
        // Flipped bytes.
        for _ in 0..300 {
            let mut copy = bytes.clone();
            for _ in 0..1 + next() % 4 {
                let at = (next() % copy.len() as u64) as usize;
                copy[at] = next() as u8;
            }
            let _ = probe_bytes(&copy);
            let _ = decode_bytes(&copy);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The adapter into the pipeline's types
// ---------------------------------------------------------------------------------------------

#[test]
fn a_bayer_dng_enters_the_pipeline_as_a_mosaic_with_its_levels() {
    let fmt = FORMATS[0];
    let mut spec = Spec::bayer(fmt, 16, 12, 14);
    spec.cfa = Some((2, 2, vec![1, 0, 2, 1]));
    spec.extra = vec![
        fmt.short(tags::BLACK_LEVEL_REPEAT_DIM, &[2, 2]),
        fmt.short(tags::BLACK_LEVEL, &[10, 20, 30, 40]),
        fmt.short(tags::WHITE_LEVEL, &[16000]),
        fmt.long(tags::ACTIVE_AREA, &[2, 2, 10, 14]),
    ];
    let bytes = spec.build();
    let meta = crate::metadata::probe_bytes(&bytes).unwrap();
    assert_eq!(meta.decode, DecodeKind::Dng);
    assert_eq!(meta.cfa, CfaPattern::GRBG);
    assert_eq!(meta.black, [10.0, 20.0, 30.0, 40.0]);
    assert_eq!(meta.white, [16000.0; 4]);
    assert_eq!(
        meta.active_area,
        Some(Rect {
            x: 2,
            y: 2,
            width: 12,
            height: 8
        })
    );
    assert!(meta.dng.is_some());
    assert!(matches!(meta.layout(), Layout::Bayer { .. }));
}

fn decode_dng(bytes: &[u8], block: crate::layout::BlockCfa) -> crate::decode::RawImage {
    crate::decode::decode_bytes(
        bytes,
        &crate::decode::DecodeOptions {
            block_cfa: block,
            ..Default::default()
        },
    )
    .expect("decode")
}

fn bin() -> crate::layout::BlockCfa {
    crate::layout::BlockCfa::Bin
}

fn full() -> crate::layout::BlockCfa {
    crate::layout::BlockCfa::Full
}

/// X-Trans: the 6 by 6 pattern of the Fujifilm X series.
#[rustfmt::skip]
const XTRANS: [u8; 36] = [
    1, 2, 1, 1, 0, 1,
    0, 1, 0, 2, 1, 2,
    1, 2, 1, 1, 0, 1,
    1, 0, 1, 1, 2, 1,
    2, 1, 2, 0, 1, 0,
    1, 0, 1, 1, 2, 1,
];

/// Quad Bayer: 2 by 2 blocks over RGGB, a 4 by 4 repeat.
#[rustfmt::skip]
const QUAD: [u8; 16] = [
    0, 0, 1, 1,
    0, 0, 1, 1,
    1, 1, 2, 2,
    1, 1, 2, 2,
];

#[test]
fn a_two_by_two_three_plane_mosaic_with_other_colours_is_relabelled_to_bayer() {
    // RYYB (some phone sensors): the doubled plane is the green role, the others red and blue.
    let fmt = FORMATS[0];
    let mut spec = Spec::bayer(fmt, 8, 8, 12);
    // The pattern holds colour codes: red, yellow, yellow, blue.
    spec.cfa = Some((2, 2, vec![0, 5, 5, 2]));
    spec.extra = vec![fmt.bytes(tags::CFA_PLANE_COLOR, &[0, 5, 2])];
    let bytes = spec.build();
    let info = probe_bytes(&bytes).unwrap();
    let RawLayout::Cfa(cfa) = &info.layout else {
        panic!()
    };
    let roles = cfa.bayer_roles().expect("a Bayer shape");
    assert!(roles.relabelled);
    assert_eq!(roles.planes, [0, 1, 2]);
    assert_eq!(roles.pattern, CfaPattern::RGGB);
    let raw = decode_dng(&bytes, bin());
    assert!(matches!(
        raw.layout,
        Layout::Bayer {
            pattern: CfaPattern::RGGB,
            ..
        }
    ));
    // The samples are the file's, untouched.
    assert_eq!(raw.data.u16_plane().data, spec.expected());

    // The doubled plane can be any plane, and the roles follow the planes: a mosaic of
    // red, blue / blue, green has the blue plane twice.
    let mut spec = Spec::bayer(fmt, 8, 8, 12);
    spec.cfa = Some((2, 2, vec![0, 2, 2, 1]));
    let info = probe_bytes(&spec.build()).unwrap();
    let RawLayout::Cfa(cfa) = &info.layout else {
        panic!()
    };
    let roles = cfa.bayer_roles().unwrap();
    assert!(roles.relabelled);
    // Plane 2 is doubled: green role; plane 0 is red and plane 1 is blue.
    assert_eq!(roles.planes, [0, 2, 1]);
    assert_eq!(roles.pattern, CfaPattern::RGGB);
    // A real RGB Bayer is not relabelled, and its roles are its colours.
    let spec = Spec::bayer(fmt, 8, 8, 12);
    let info = probe_bytes(&spec.build()).unwrap();
    let RawLayout::Cfa(cfa) = &info.layout else {
        panic!()
    };
    assert!(!cfa.bayer_roles().unwrap().relabelled);
}

#[test]
fn x_trans_reaches_the_pipeline_as_a_mosaic_with_the_phase_of_every_pixel() {
    let fmt = FORMATS[0];
    let mut spec = Spec::bayer(fmt, 24, 18, 14);
    spec.cfa = Some((6, 6, XTRANS.to_vec()));
    spec.extra = vec![
        fmt.short(tags::BLACK_LEVEL_REPEAT_DIM, &[6, 6]),
        fmt.short(
            tags::BLACK_LEVEL,
            &(0..36).map(|i| 100 + i as u16).collect::<Vec<_>>(),
        ),
        fmt.short(tags::WHITE_LEVEL, &[16000]),
    ];
    let raw = decode_dng(&spec.build(), bin());
    let Layout::Cfa {
        cfa,
        levels,
        active_area,
        crop,
    } = &raw.layout
    else {
        panic!("expected a generic mosaic, got {:?}", raw.layout)
    };
    assert_eq!((cfa.rows, cfa.cols, cfa.planes), (6, 6, 3));
    assert_eq!((*active_area, *crop), (None, None));
    assert_eq!((raw.data.width(), raw.data.height()), (24, 18));
    assert_eq!(raw.data.u16_plane().data, spec.expected());
    for y in 0..18u32 {
        for x in 0..24u32 {
            let want = XTRANS[((y % 6) * 6 + x % 6) as usize];
            assert_eq!(cfa.plane_at(x, y), want, "({x}, {y})");
            assert_eq!(
                levels.black_at(x, y, 0),
                100.0 + ((y % 6) * 6 + x % 6) as f32
            );
        }
    }
    assert_eq!(levels.white_of(2), 16000.0);
    assert!(!raw.is_reduced());
    assert_eq!(raw.channels(), 1);
}

#[test]
fn a_four_colour_mosaic_keeps_its_four_planes() {
    // RGBE: red, green / blue, emerald (cyan).
    let fmt = FORMATS[0];
    let mut spec = Spec::bayer(fmt, 12, 8, 12);
    spec.cfa = Some((2, 2, vec![0, 1, 2, 3]));
    spec.extra = vec![
        fmt.bytes(tags::CFA_PLANE_COLOR, &[0, 1, 2, 3]),
        fmt.short(tags::WHITE_LEVEL, &[4000, 4010, 4020, 4030]),
    ];
    spec.matrix_planes = Some(4);
    let raw = decode_dng(&spec.build(), bin());
    let Layout::Cfa { cfa, levels, .. } = &raw.layout else {
        panic!("{:?}", raw.layout)
    };
    assert_eq!((cfa.rows, cfa.cols, cfa.planes), (2, 2, 4));
    assert_eq!(cfa.plane_colors[3], super::cfa::PlaneColor::Cyan);
    for (p, white) in [4000.0, 4010.0, 4020.0, 4030.0].into_iter().enumerate() {
        assert_eq!(levels.white_of(p), white);
    }
    assert_eq!(
        (
            cfa.plane_at(0, 0),
            cfa.plane_at(1, 0),
            cfa.plane_at(0, 1),
            cfa.plane_at(1, 1)
        ),
        (0, 1, 2, 3)
    );
    // The levels of the first cell, by plane.
    assert_eq!(raw.white, [4000.0, 4010.0, 4020.0, 4030.0]);
}

#[test]
fn quad_bayer_is_binned_to_bayer_by_default_and_full_on_request() {
    let fmt = FORMATS[0];
    let mut spec = Spec::bayer(fmt, 16, 12, 12);
    spec.cfa = Some((4, 4, QUAD.to_vec()));
    spec.extra = vec![
        fmt.short(tags::BLACK_LEVEL_REPEAT_DIM, &[1, 1]),
        fmt.short(tags::BLACK_LEVEL, &[64]),
        fmt.short(tags::WHITE_LEVEL, &[4000]),
        // The active area of 12 by 8 pixels, on block boundaries.
        fmt.long(tags::ACTIVE_AREA, &[2, 2, 10, 14]),
    ];
    let bytes = spec.build();
    let img = spec.expected();
    let at = |x: usize, y: usize| u32::from(img[y * 16 + x]);

    let binned = decode_dng(&bytes, bin());
    assert_eq!((binned.data.width(), binned.data.height()), (8, 6));
    let Layout::Bayer {
        pattern,
        active_area,
        crop,
    } = binned.layout.clone()
    else {
        panic!("{:?}", binned.layout)
    };
    // The file's RGGB blocks start at the active corner, one block in from the stored origin.
    assert_eq!(pattern, CfaPattern::BGGR);
    assert_eq!(
        active_area,
        Some(Rect {
            x: 1,
            y: 1,
            width: 6,
            height: 4
        })
    );
    // Without a `DefaultCrop` the crop is the active area.
    assert_eq!(crop, active_area);
    for by in 0..6usize {
        for bx in 0..8usize {
            let sum = at(2 * bx, 2 * by)
                + at(2 * bx + 1, 2 * by)
                + at(2 * bx, 2 * by + 1)
                + at(2 * bx + 1, 2 * by + 1);
            assert_eq!(
                u32::from(binned.data.u16_plane().data[by * 8 + bx]),
                (sum + 2) / 4,
                "block ({bx}, {by})"
            );
        }
    }
    assert_eq!(binned.black, [64.0; 4]);
    assert_eq!(binned.white, [4000.0; 4]);
    // The metadata and the card describe the file as stored and say what was done.
    assert_eq!((binned.meta.width, binned.meta.height), (16, 12));
    let info = binned.meta.dng.as_deref().unwrap();
    assert_eq!(
        super::layout_line(info, bin()).as_deref(),
        Some("Quad Bayer: binned to 0.0 MP")
    );
    assert_eq!(
        super::layout_line(info, full()).as_deref(),
        Some("Quad Bayer: full resolution")
    );

    let whole = decode_dng(&bytes, full());
    assert_eq!((whole.data.width(), whole.data.height()), (16, 12));
    assert_eq!(whole.data.u16_plane().data, img);
    let Layout::Cfa { cfa, .. } = &whole.layout else {
        panic!("{:?}", whole.layout)
    };
    assert_eq!((cfa.rows, cfa.cols), (4, 4));
    for y in 0..12u32 {
        for x in 0..16u32 {
            // The pattern starts at the active corner (2, 2).
            assert_eq!(
                cfa.plane_at(x, y),
                QUAD[(((y + 2) % 4) * 4 + (x + 2) % 4) as usize]
            );
        }
    }
}

#[test]
fn a_block_mosaic_of_any_size_is_found_from_its_pattern_and_binned() {
    // Nona: 3 by 3 blocks, a 6 by 6 repeat.
    let fmt = FORMATS[0];
    let nona: Vec<u8> = (0..36)
        .map(|i| {
            let (x, y) = (i % 6 / 3, i / 6 / 3);
            [0, 1, 1, 2][y * 2 + x]
        })
        .collect();
    let mut spec = Spec::bayer(fmt, 20, 14, 10);
    spec.cfa = Some((6, 6, nona));
    let bytes = spec.build();
    let info = probe_bytes(&bytes).unwrap();
    let RawLayout::Cfa(cfa) = &info.layout else {
        panic!()
    };
    assert_eq!(cfa.block_factor(), Some(3));
    let raw = decode_dng(&bytes, bin());
    // 20 by 14 pixels hold 6 by 4 whole blocks.
    assert_eq!((raw.data.width(), raw.data.height()), (6, 4));
    assert!(matches!(raw.layout, Layout::Bayer { .. }));
    assert_eq!(
        super::layout_line(&info, bin()).as_deref(),
        Some("Nona: binned to 0.0 MP")
    );
    // Plain Bayer, X-Trans and a Bayer written as a 4 by 4 repeat are not block mosaics.
    for pattern in [
        ((2, 2), vec![0, 1, 1, 2]),
        ((6, 6), XTRANS.to_vec()),
        (
            (4, 4),
            [0, 1, 0, 1, 1, 2, 1, 2, 0, 1, 0, 1, 1, 2, 1, 2].to_vec(),
        ),
    ] {
        let mut spec = Spec::bayer(fmt, 24, 24, 12);
        spec.cfa = Some((pattern.0.0, pattern.0.1, pattern.1));
        let info = probe_bytes(&spec.build()).unwrap();
        let RawLayout::Cfa(cfa) = &info.layout else {
            panic!()
        };
        assert_eq!(cfa.block_factor(), None);
    }
    // A Bayer mosaic written with a 4 by 4 repeat is the Bayer path, at its smallest repeat.
    let mut spec = Spec::bayer(fmt, 8, 8, 12);
    spec.cfa = Some((4, 4, vec![0, 1, 0, 1, 1, 2, 1, 2, 0, 1, 0, 1, 1, 2, 1, 2]));
    let raw = decode_dng(&spec.build(), bin());
    assert!(matches!(raw.layout, Layout::Bayer { .. }));
}

#[test]
fn a_monochrome_file_is_a_grey_image_of_three_equal_planes() {
    let fmt = FORMATS[0];
    // A mosaic with one plane.
    let mut spec = Spec::bayer(fmt, 10, 6, 12);
    spec.cfa = Some((1, 1, vec![1]));
    spec.extra = vec![
        fmt.bytes(tags::CFA_PLANE_COLOR, &[1]),
        fmt.short(tags::BLACK_LEVEL, &[50]),
        fmt.short(tags::WHITE_LEVEL, &[4000]),
    ];
    spec.matrix_planes = None;
    let bytes = spec.build();
    let raw = decode_dng(&bytes, bin());
    let Layout::Linear { planes, gray, .. } = &raw.layout else {
        panic!("{:?}", raw.layout)
    };
    assert_eq!((*planes, *gray), (3, true));
    assert!(raw.is_reduced());
    assert_eq!((raw.data.width(), raw.data.height()), (30, 6));
    let img = spec.expected();
    for (i, v) in img.iter().enumerate() {
        assert_eq!(raw.data.u16_plane().data[3 * i..3 * i + 3], [*v; 3]);
    }
    assert_eq!((raw.black, raw.white), ([50.0; 4], [4000.0; 4]));
    let info = raw.meta.dng.as_deref().unwrap();
    assert_eq!(
        super::layout_line(info, bin()).as_deref(),
        Some("Black and white raw. Colour controls do not apply.")
    );
    // LinearRaw with one plane takes the same path.
    let mut spec = Spec::linear(fmt, 7, 5, 12, 1);
    spec.matrix_planes = None;
    let raw = decode_dng(&spec.build(), bin());
    assert!(matches!(raw.layout, Layout::Linear { gray: true, .. }));
    assert_eq!((raw.data.width(), raw.data.height()), (21, 5));
}

#[test]
fn a_four_plane_linear_file_with_no_plane_colours_is_read_with_unstated_planes() {
    // Adobe DNG Converter writes four-plane LinearRaw for a four-colour camera with no `CFAPlaneColor`
    // (the specification's default is 0, 1, 2 and says nothing for four planes). The file's `ColorMatrix`
    // is what places its colours, so the planes are read as unstated, not refused.
    let fmt = FORMATS[0];
    let spec = Spec::linear(fmt, 7, 5, 12, 4);
    let info = probe_bytes(&spec.build()).expect("opens");
    let RawLayout::Linear {
        planes,
        plane_colors,
    } = &info.layout
    else {
        panic!("{:?}", info.layout)
    };
    assert_eq!(*planes, 4);
    assert_eq!(plane_colors, &vec![super::cfa::PlaneColor::Unstated; 4]);
    // Two planes with no colours stay damage here (they are refused with their own sentence later, when the
    // colour tags are known).
    assert!(probe_bytes(&Spec::linear(fmt, 7, 5, 12, 2).build()).is_err());
}

#[test]
fn linear_raw_keeps_its_planes_and_three_planes_take_the_camera_rgb_path() {
    let fmt = FORMATS[0];
    let mut spec = Spec::linear(fmt, 7, 5, 12, 3);
    spec.extra = vec![
        fmt.short(tags::BLACK_LEVEL, &[10, 20, 30]),
        fmt.short(tags::WHITE_LEVEL, &[1000, 2000, 3000]),
    ];
    let raw = decode_dng(&spec.build(), bin());
    assert!(matches!(
        raw.layout,
        Layout::Linear {
            planes: 3,
            gray: false,
            ..
        }
    ));
    assert!(raw.is_reduced());
    assert_eq!((raw.data.width(), raw.data.height()), (21, 5));
    assert_eq!(raw.data.u16_plane().data, spec.expected());
    // Red, green, green, blue.
    assert_eq!(raw.black, [10.0, 20.0, 20.0, 30.0]);
    assert_eq!(raw.white, [1000.0, 2000.0, 2000.0, 3000.0]);

    // Four planes are held as they are and are not the camera-RGB path.
    let mut spec = Spec::linear(fmt, 7, 5, 12, 4);
    spec.extra = vec![fmt.bytes(tags::CFA_PLANE_COLOR, &[0, 1, 2, 3])];
    let raw = decode_dng(&spec.build(), bin());
    assert!(matches!(raw.layout, Layout::Linear { planes: 4, .. }));
    assert!(!raw.is_reduced());
    assert_eq!((raw.data.width(), raw.channels()), (28, 4));
    assert_eq!(raw.data.u16_plane().data, spec.expected());
}

#[test]
fn black_level_deltas_and_a_large_black_pattern_are_folded_into_the_samples() {
    let fmt = FORMATS[0];
    // Row and column deltas: added to the black level of every pixel of the active area.
    let mut spec = Spec::bayer(fmt, 8, 6, 12);
    spec.samples = Some(vec![500; 48]);
    spec.extra = vec![
        fmt.short(tags::BLACK_LEVEL, &[100]),
        fmt.srational(
            tags::BLACK_LEVEL_DELTA_H,
            &[0.0, 1.0, 2.0, 3.0, 0.0, -1.0, -2.0, -3.0],
        ),
        fmt.srational(
            tags::BLACK_LEVEL_DELTA_V,
            &[0.0, 10.0, 0.0, -10.0, 0.0, 5.0],
        ),
    ];
    let raw = decode_dng(&spec.build(), bin());
    let dh = [0.0f32, 1.0, 2.0, 3.0, 0.0, -1.0, -2.0, -3.0];
    let dv = [0.0f32, 10.0, 0.0, -10.0, 0.0, 5.0];
    for (y, v) in dv.iter().enumerate() {
        for (x, h) in dh.iter().enumerate() {
            let want = (500.0 - h - v).round() as u16;
            assert_eq!(raw.data.u16_plane().data[y * 8 + x], want, "({x}, {y})");
        }
    }
    assert_eq!(raw.black, [100.0; 4]);

    // A 4 by 4 black pattern on a Bayer mosaic: the position's reference is the pattern's first
    // phase; the samples take the difference.
    let mut spec = Spec::bayer(fmt, 8, 8, 12);
    spec.samples = Some(vec![1000; 64]);
    let blacks: Vec<u16> = (0..16)
        .map(|i| 64 + (i / 4 * 2 + i % 4 / 2) as u16)
        .collect();
    spec.extra = vec![
        fmt.short(tags::BLACK_LEVEL_REPEAT_DIM, &[4, 4]),
        fmt.short(tags::BLACK_LEVEL, &blacks),
    ];
    let raw = decode_dng(&spec.build(), bin());
    for y in 0..8usize {
        for x in 0..8usize {
            let black = f32::from(blacks[(y % 4) * 4 + x % 4]);
            let reference = f32::from(blacks[(y % 2) * 4 + x % 2]);
            let want = (1000.0 - (black - reference)) as u16;
            assert_eq!(raw.data.u16_plane().data[y * 8 + x], want, "({x}, {y})");
        }
    }
    assert_eq!(raw.black, [64.0, 64.0, 66.0, 66.0]);
    // An ordinary 2 by 2 black level leaves the samples alone.
    let mut spec = Spec::bayer(fmt, 8, 8, 12);
    spec.extra = vec![
        fmt.short(tags::BLACK_LEVEL_REPEAT_DIM, &[2, 2]),
        fmt.short(tags::BLACK_LEVEL, &[10, 20, 30, 40]),
    ];
    assert_eq!(
        decode_dng(&spec.build(), bin()).data.u16_plane().data,
        spec.expected()
    );
}

#[test]
fn binning_blocks_is_an_integer_mean_that_drops_the_remainder() {
    let data: Vec<u16> = (0..7 * 5).map(|i| (i * 13 % 251) as u16).collect();
    let binned = super::adapter::bin_blocks(&data, 7, 5, 2);
    assert_eq!((binned.width, binned.height), (3, 2));
    for by in 0..2usize {
        for bx in 0..3usize {
            let s: u32 = [(0, 0), (1, 0), (0, 1), (1, 1)]
                .iter()
                .map(|(dx, dy)| u32::from(data[(2 * by + dy) * 7 + 2 * bx + dx]))
                .sum();
            assert_eq!(u32::from(binned.data[by * 3 + bx]), (s + 2) / 4);
        }
    }
    // The levels of the blocks average the same way.
    let quad = super::cfa::CfaLayout::parse(
        Some(&[4, 4]),
        Some(&QUAD.iter().map(|v| u64::from(*v)).collect::<Vec<_>>()),
        None,
        None,
    )
    .unwrap();
    let small = quad.binned(2);
    assert_eq!((small.rows, small.cols), (2, 2));
    assert_eq!(small.plane_of, vec![0, 1, 1, 2]);
    assert_eq!(small.bayer_2x2(), Some(CfaPattern::RGGB));
    let levels = super::levels::Levels {
        black_repeat: [4, 4],
        black: (0..16).map(|i| i as f32).collect(),
        black_delta_h: Vec::new(),
        black_delta_v: Vec::new(),
        white: vec![1000.0],
        black_stated: true,
        white_stated: true,
        linearization: None,
    };
    let phase = levels.per_phase(&RawLayout::Cfa(quad));
    let b = phase.binned(2);
    assert_eq!((b.rows, b.cols), (2, 2));
    // Block (0, 0) holds the blacks 0, 1, 4 and 5.
    assert_eq!(b.black_at(0, 0, 0), 2.5);
    assert_eq!(b.black_at(1, 1, 0), 12.5);
}

#[test]
fn a_mosaic_is_never_read_as_rggb_when_it_is_not() {
    // The old refusal is gone, but a missing pattern is still damage (`g7_...` covers the rest):
    // a RYYB file is Bayer by role and its pattern comes from the tags.
    let fmt = FORMATS[0];
    let mut spec = Spec::bayer(fmt, 8, 8, 12);
    spec.cfa = Some((2, 2, vec![2, 5, 5, 0]));
    spec.extra = vec![fmt.bytes(tags::CFA_PLANE_COLOR, &[0, 5, 2])];
    let raw = decode_dng(&spec.build(), bin());
    assert!(matches!(
        raw.layout,
        Layout::Bayer {
            pattern: CfaPattern::BGGR,
            ..
        }
    ));
}
