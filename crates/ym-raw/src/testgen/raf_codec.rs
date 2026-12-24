//! Writes the compressed stream of a RAF, lossless and lossy: the mirror of `docs/39a-raf-codec.md`,
//! for tests. It is written from the text on its own and shares only the parameter types with the
//! decoder (`crate::raf::codec`), so a round trip checks one reading against the other.
//!
//! [`RafCodecEncoder`] gives the strip, what a decoder must make of it, and a tally of what the
//! stream exercises. A lossless stream decodes to the input; a lossy one differs from it by at most
//! the quantizer of the sample's band.

use crate::layout::{CfaColor, Plane};
use crate::raf::codec::{CodecMosaic, CodecParams};

const BLOCK_WIDTH: usize = 768;
const BAND_ROWS: usize = 6;

/// How often the stream used each of the things a decoder must handle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    /// Codes written as an escape.
    pub escapes: u64,
    /// Samples whose reconstruction wrapped around.
    pub wraps: u64,
    /// Coded samples that used fine table 0, 1, 2 and the main table.
    pub tables: [u64; 4],
}

/// An encoded strip.
#[derive(Clone, Debug)]
pub struct EncodedStrip {
    /// Header, tables and block streams.
    pub strip: Vec<u8>,
    /// What decoding the strip gives.
    pub decoded: Plane<u16>,
    /// What the stream exercises.
    pub tally: Tally,
    /// Where the first block's stream begins.
    pub first_block_at: usize,
}

/// The settings of an encoder. Start with [`RafCodecEncoder::new`] (lossless) and set the fields.
#[derive(Clone, Debug)]
pub struct RafCodecEncoder {
    /// Width of the mosaic: 768 to 12288, a multiple of 24.
    pub width: usize,
    /// Height of the mosaic, a multiple of 6.
    pub height: usize,
    /// 12, 14 or 16.
    pub bits: u16,
    /// The colour filter array.
    pub mosaic: CodecMosaic,
    /// `None` for a lossless stream. For a lossy one the quantizers: band `b` of block `i` takes
    /// entry `(i + b) % len`.
    pub quantizers: Option<Vec<u8>>,
    /// Write every `n`th code as an escape whether it needs one or not (0: only when it must).
    pub escape_every: u64,
    /// Zeros added to the prefix of an escape beyond the `L` a camera writes.
    pub extra_zeros: u32,
}

impl RafCodecEncoder {
    /// A lossless encoder.
    #[must_use]
    pub fn new(width: usize, height: usize, bits: u16, mosaic: CodecMosaic) -> Self {
        Self {
            width,
            height,
            bits,
            mosaic,
            quantizers: None,
            escape_every: 0,
            extra_zeros: 0,
        }
    }

    /// The same encoder, lossy with these quantizers.
    #[must_use]
    pub fn lossy(mut self, quantizers: &[u8]) -> Self {
        self.quantizers = Some(quantizers.to_vec());
        self
    }

    /// What the container of this stream would say.
    #[must_use]
    pub fn params(&self) -> CodecParams {
        CodecParams {
            width: self.width,
            height: self.height,
            bits: self.bits,
            lossless: self.quantizers.is_none(),
            mosaic: self.mosaic,
        }
    }

    /// The quantizer of band `band` of block `block`.
    #[must_use]
    pub fn quantizer(&self, block: usize, band: usize) -> u8 {
        match self.quantizers.as_deref() {
            Some(cycle @ [_, ..]) => cycle[(block + band) % cycle.len()],
            _ => 0,
        }
    }

    /// Encodes `samples`, `width * height` of them row by row.
    ///
    /// # Panics
    ///
    /// When the geometry is not one the format can hold, `samples` has another length or a sample
    /// is above `2^bits - 1`.
    #[must_use]
    pub fn encode(&self, samples: &[u16]) -> EncodedStrip {
        let (width, height) = (self.width, self.height);
        assert!((BLOCK_WIDTH..=16 * BLOCK_WIDTH).contains(&width) && width.is_multiple_of(24));
        assert!(height >= BAND_ROWS && height.is_multiple_of(BAND_ROWS));
        assert_eq!(samples.len(), width * height);
        assert!(samples.iter().all(|&v| u32::from(v) < 1 << self.bits));

        let blocks = width.div_ceil(BLOCK_WIDTH);
        let bands = height / BAND_ROWS;
        let mut decoded = vec![0u16; width * height];
        let mut tally = Tally::default();
        let streams: Vec<Vec<u8>> = (0..blocks)
            .map(|i| {
                let mut block = Block::new(self, i);
                for band in 0..bands {
                    block.band(band, samples, &mut decoded);
                }
                let Block { writer, .. } = block;
                tally.escapes += writer.tally.escapes;
                tally.wraps += writer.tally.wraps;
                for (all, one) in tally.tables.iter_mut().zip(writer.tally.tables) {
                    *all += one;
                }
                // Camera files pad each block to a multiple of 16 bytes.
                let mut bytes = writer.bytes;
                bytes.resize(bytes.len().next_multiple_of(16), 0);
                bytes
            })
            .collect();

        let lossless = self.quantizers.is_none();
        let mut strip = vec![0x49, 0x53, u8::from(lossless)];
        strip.push(match self.mosaic {
            CodecMosaic::XTrans(_) => 16,
            CodecMosaic::Bayer(_) => 0,
        });
        strip.push(u8::try_from(self.bits).expect("12, 14 or 16"));
        let be16 = |v: usize| u16::try_from(v).expect("fits 16 bits").to_be_bytes();
        strip.extend(be16(height));
        strip.extend(be16(blocks * BLOCK_WIDTH));
        strip.extend(be16(width));
        strip.extend(be16(BLOCK_WIDTH));
        strip.push(u8::try_from(blocks).expect("at most 16"));
        strip.extend(be16(bands));
        for stream in &streams {
            strip.extend(u32::try_from(stream.len()).expect("small").to_be_bytes());
        }
        strip.resize(strip.len().next_multiple_of(16), 0);
        if !lossless {
            for i in 0..blocks {
                strip.extend((0..bands).map(|b| self.quantizer(i, b)));
                // Padding, which a decoder must not read.
                strip.extend(std::iter::repeat_n(
                    0xA5,
                    bands.next_multiple_of(16) - bands,
                ));
            }
        }
        let first_block_at = strip.len();
        strip.extend(streams.into_iter().flatten());

        EncodedStrip {
            strip,
            decoded: Plane::from_vec(width, height, decoded).expect("sized above"),
            tally,
            first_block_at,
        }
    }
}

/// The bits of one block, and its share of the tally.
#[derive(Default)]
struct Writer {
    bytes: Vec<u8>,
    /// Bits used in the last byte, 0 when it is full or there is none.
    used: u32,
    /// Codes written.
    codes: u64,
    tally: Tally,
}

impl Writer {
    fn bit(&mut self, one: bool) {
        if self.used == 0 {
            self.bytes.push(0);
        }
        if one && let Some(last) = self.bytes.last_mut() {
            *last |= 0x80 >> self.used;
        }
        self.used = (self.used + 1) % 8;
    }

    fn number(&mut self, value: u32, width: u32) {
        for i in (0..width).rev() {
            self.bit(value >> i & 1 != 0);
        }
    }
}

/// Where a track is: its colour (0 red, 1 green, 2 blue) and its place in the colour's sequence,
/// the two history tracks first.
type TrackId = (usize, usize);

/// The six passes: first track, second track (section 5).
const PASSES: [(TrackId, TrackId); 6] = [
    ((0, 2), (1, 2)),
    ((1, 3), (2, 2)),
    ((0, 3), (1, 4)),
    ((1, 5), (2, 3)),
    ((0, 4), (1, 6)),
    ((1, 7), (2, 4)),
];

/// The statistics of one set: `[parity][table][number]`, each `(sum, count)`, table 3 being the
/// main one.
type SetCells = [[[(u32, u32); 41]; 4]; 2];

/// The state of one block.
struct Block<'a> {
    encoder: &'a RafCodecEncoder,
    index: usize,
    /// Slots in a track.
    n: usize,
    largest: i32,
    /// `tracks[colour][place][slot + 1]`.
    tracks: [Vec<Vec<i32>>; 3],
    /// The value wanted in each coded slot of the current band.
    targets: [Vec<Vec<i32>>; 3],
    cells: Vec<SetCells>,
    /// The quantizer of the band.
    q: i32,
    writer: Writer,
}

/// Sample depth and a quantizer (section 7).
struct Numbers {
    step: i32,
    range: i32,
    code_bits: u32,
    limit: u32,
    thresholds: [i32; 3],
    initial_sum: u32,
}

fn numbers(bits: u16, u: i32) -> Numbers {
    let largest = (1i32 << bits) - 1;
    let step = 2 * u + 1;
    let range = (largest + 2 * u) / step + 1;
    let code_bits = (0..32)
        .find(|&b| 1i64 << b >= i64::from(range))
        .unwrap_or(32);
    Numbers {
        step,
        range,
        code_bits,
        limit: 4 * u32::from(bits) - code_bits - 1,
        thresholds: [3 * u + 18, 5 * u + 67, 7 * u + 276],
        initial_sum: ((range.unsigned_abs() + 32) / 64).max(2),
    }
}

fn level(d: i32, u: i32, thresholds: [i32; 3]) -> i32 {
    let m = d.abs();
    let magnitude = match m {
        _ if m <= u => 0,
        _ if m < thresholds[0] => 1,
        _ if m < thresholds[1] => 2,
        _ if m < thresholds[2] => 3,
        _ => 4,
    };
    magnitude * d.signum()
}

impl<'a> Block<'a> {
    fn new(encoder: &'a RafCodecEncoder, index: usize) -> Self {
        let n = match encoder.mosaic {
            CodecMosaic::XTrans(_) => 512,
            CodecMosaic::Bayer(_) => 384,
        };
        let colours = |length: usize| [5, 8, 5].map(|count| vec![vec![0; length]; count]);
        let q = i32::from(encoder.quantizer(index, 0));
        let main = numbers(encoder.bits, q).initial_sum;
        let mut group = [[(main, 1); 41]; 4];
        for (u, table) in (0..).zip(&mut group[..3]) {
            *table = [(numbers(encoder.bits, u).initial_sum, 1); 41];
        }
        Self {
            encoder,
            index,
            n,
            largest: (1 << encoder.bits) - 1,
            tracks: colours(n + 2),
            targets: colours(n),
            cells: vec![[group; 2]; 3],
            q,
            writer: Writer::default(),
        }
    }

    /// The track and slot of a place (sections 4.3 and 4.4).
    fn place(&self, row: usize, x: usize) -> (TrackId, usize) {
        let (color, slot) = match self.encoder.mosaic {
            CodecMosaic::XTrans(table) => (
                table[(row % 6) * 6 + x % 6],
                2 * (x / 3) + usize::from(!x.is_multiple_of(3)),
            ),
            CodecMosaic::Bayer(pattern) => (pattern.color_at(x, row), x / 2),
        };
        let id = match color {
            CfaColor::Red => (0, 2 + row / 2),
            CfaColor::Green => (1, 2 + row),
            CfaColor::Blue => (2, 2 + row / 2),
        };
        (id, slot)
    }

    /// The mosaic column whose value stands for block column `x`: past the right edge, the last
    /// repeat of the pattern again.
    fn column(&self, x: usize) -> usize {
        let at = self.index * BLOCK_WIDTH + x;
        if at < self.encoder.width {
            at
        } else {
            self.encoder.width - 6 + x % 6
        }
    }

    fn band(&mut self, band: usize, samples: &[u16], decoded: &mut [u16]) {
        let q = i32::from(self.encoder.quantizer(self.index, band));
        if q != self.q {
            self.q = q;
            let sum = numbers(self.encoder.bits, q).initial_sum;
            for set in &mut self.cells {
                for group in set {
                    group[3] = [(sum, 1); 41];
                }
            }
        }
        let width = self.encoder.width;
        let top = band * BAND_ROWS;
        for row in 0..BAND_ROWS {
            for x in 0..BLOCK_WIDTH {
                let ((colour, place), slot) = self.place(row, x);
                self.targets[colour][place][slot] =
                    i32::from(samples[(top + row) * width + self.column(x)]);
            }
        }
        let n = self.n;
        for (number, (a, b)) in PASSES.into_iter().enumerate() {
            for (colour, place) in [a, b] {
                let previous = &self.tracks[colour][place - 1];
                let (first, last) = (previous[1], previous[n]);
                let track = &mut self.tracks[colour][place];
                track[0] = first;
                track[n + 1] = last;
            }
            for s in 0..n / 2 + 4 {
                if 2 * s < n {
                    self.slot(number % 3, a, 2 * s);
                    self.slot(number % 3, b, 2 * s);
                }
                if s >= 4 {
                    self.slot(number % 3, a, 2 * s - 7);
                    self.slot(number % 3, b, 2 * s - 7);
                }
            }
        }
        for row in 0..BAND_ROWS {
            for x in 0..BLOCK_WIDTH.min(width - self.index * BLOCK_WIDTH) {
                let ((colour, place), slot) = self.place(row, x);
                let value = self.tracks[colour][place][slot + 1];
                decoded[(top + row) * width + self.index * BLOCK_WIDTH + x] =
                    u16::try_from(value).expect("clamped");
            }
        }
        // The last two tracks of each colour become the history.
        for colour in &mut self.tracks {
            let count = colour.len();
            colour.swap(0, count - 2);
            colour.swap(1, count - 1);
        }
    }

    /// Whether slot `p` of track `id` is interpolated (the table of section 5).
    fn interpolated(&self, id: TrackId, p: usize) -> bool {
        if self.n != 512 || !p.is_multiple_of(2) {
            return false;
        }
        match id {
            (0 | 2, 2) | (1, 4 | 7) => true,
            (0, 3) | (2, 4) => p.is_multiple_of(4),
            (2, 3) | (0, 4) => p % 4 == 2,
            _ => false,
        }
    }

    /// Does one slot: predicts it, and codes it unless it is interpolated.
    fn slot(&mut self, set: usize, id: TrackId, p: usize) {
        let (colour, place) = id;
        let i = p + 1;
        let t = &self.tracks[colour][place];
        let u = &self.tracks[colour][place - 1];
        let (nw, north, ne) = (u[i - 1], u[i], u[i + 1]);
        let nn = self.tracks[colour][place - 2][i];
        let even = p.is_multiple_of(2);
        let (predicted, da, db) = if even {
            let (dw, du, de) = ((nw - north).abs(), (nn - north).abs(), (ne - north).abs());
            let sum = if dw > du && dw > de {
                nn + ne + 2 * north
            } else if de > dw && de > du {
                nn + nw + 2 * north
            } else {
                ne + nw + 2 * north
            };
            (sum >> 2, north - nn, nw - north)
        } else {
            let (w, e) = (t[i - 1], t[i + 1]);
            let peak = (north > nw && north > ne) || (north < nw && north < ne);
            let predicted = if peak {
                (w + e + 2 * north) >> 2
            } else {
                (w + e) >> 1
            };
            (predicted, north - nw, nw - w)
        };
        let value = if self.interpolated(id, p) {
            predicted
        } else {
            let target = self.targets[colour][place][p];
            self.code(set, usize::from(!even), predicted, da, db, target)
        };
        self.tracks[colour][place][i] = value;
    }

    /// Codes `target` and gives what a decoder will make of it (sections 7 to 9).
    fn code(
        &mut self,
        set: usize,
        parity: usize,
        predicted: i32,
        da: i32,
        db: i32,
        target: i32,
    ) -> i32 {
        let activity = da.abs() + db.abs();
        let (u, table) = match activity {
            0..=5 if self.q >= 1 => (0, 0),
            6 if self.q >= 2 => (1, 1),
            7 if self.q >= 3 => (2, 2),
            _ => (self.q, 3),
        };
        let numbers = numbers(self.encoder.bits, u);
        let weight = if table == 3 { 9 } else { 3 };
        let context = weight * level(da, u, numbers.thresholds) + level(db, u, numbers.thresholds);
        let direction = if context < 0 { -1 } else { 1 };

        // The nearest multiple of the step, then the representative of it that `c < R` allows.
        let distance = (target - predicted) * direction;
        let mut error = if distance >= 0 {
            (distance + u) / numbers.step
        } else {
            -((u - distance) / numbers.step)
        };
        if error > (numbers.range - 1) / 2 {
            error -= numbers.range;
        } else if error < -(numbers.range / 2) {
            error += numbers.range;
        }
        let code = if error >= 0 {
            2 * error.unsigned_abs()
        } else {
            2 * error.unsigned_abs() - 1
        };

        let cell = &mut self.cells[set][parity][table][context.unsigned_abs() as usize];
        let (mut sum, mut count) = *cell;
        let low_bits = (0..=15)
            .find(|&n| u64::from(count) << n >= u64::from(sum))
            .unwrap_or(15);
        sum += error.unsigned_abs();
        if count == 64 {
            sum >>= 1;
            count >>= 1;
        }
        *cell = (sum, count + 1);

        let writer = &mut self.writer;
        writer.codes += 1;
        writer.tally.tables[table] += 1;
        let forced = self.encoder.escape_every != 0
            && writer.codes.is_multiple_of(self.encoder.escape_every);
        // An escape stands for `x + 1`, so it cannot say 0.
        if code >> low_bits >= numbers.limit || (forced && code > 0) {
            writer.tally.escapes += 1;
            for _ in 0..numbers.limit + self.encoder.extra_zeros {
                writer.bit(false);
            }
            writer.bit(true);
            writer.number(code - 1, numbers.code_bits);
        } else {
            for _ in 0..code >> low_bits {
                writer.bit(false);
            }
            writer.bit(true);
            writer.number(code, low_bits);
        }

        let mut value = predicted + direction * error * numbers.step;
        if value < -u {
            value += numbers.range * numbers.step;
            writer.tally.wraps += 1;
        } else if value > self.largest + u {
            value -= numbers.range * numbers.step;
            writer.tally.wraps += 1;
        }
        value.clamp(0, self.largest)
    }
}
