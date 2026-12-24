//! One block: its tracks, its passes and its predictors (`docs/39a` sections 4 to 6 and 8).

use super::BAND_ROWS;
use super::bits::Bits;
use super::gather::Plan;
use super::header::{BlockStream, Stream};
use super::quant::{BandQuant, Cell, FINE_CELLS, GROUP_CELLS, MAIN_CELLS, sample};
use crate::error::{CUT_SHORT, RawError};
use crate::layout::CfaColor;

/// Room for a track and its two virtual slots. A power of two, so that a masked index needs no
/// bounds check.
const CAPACITY: usize = 1024;
pub(super) const MASK: usize = CAPACITY - 1;

/// Slot `p` is at index `p + 1`; index 0 and `N + 1` are the virtual slots.
pub(super) type Track = [u16; CAPACITY];

/// The tracks of a block, each colour's two history tracks first.
pub(super) struct Tracks {
    red: [Track; 5],
    green: [Track; 8],
    blue: [Track; 5],
}

impl Tracks {
    fn new() -> Box<Self> {
        Box::new(Self {
            red: [[0; CAPACITY]; 5],
            green: [[0; CAPACITY]; 8],
            blue: [[0; CAPACITY]; 5],
        })
    }

    pub(super) fn track(&self, color: CfaColor, index: usize) -> &Track {
        match color {
            CfaColor::Red => &self.red[index],
            CfaColor::Green => &self.green[index],
            CfaColor::Blue => &self.blue[index],
        }
    }

    /// The last two tracks of each colour become the history.
    fn keep_history(&mut self) {
        self.red.copy_within(3.., 0);
        self.green.copy_within(6.., 0);
        self.blue.copy_within(3.., 0);
    }
}

/// A track being decoded, with the previous and second previous tracks of its colour.
struct Lane<'a> {
    this: &'a mut Track,
    previous: &'a Track,
    second: &'a Track,
    /// Bit `(p / 2) % 2` set: even slot `p` is interpolated.
    interpolated: u8,
}

impl<'a> Lane<'a> {
    /// Track `index` of `colour`, with its virtual slots set.
    fn new<const N: usize>(colour: &'a mut [Track], index: usize, interpolated: u8) -> Self {
        let (above, rest) = colour.split_at_mut(index);
        let (second, previous) = (&above[index - 2], &above[index - 1]);
        let this = &mut rest[0];
        this[0] = previous[1];
        this[N + 1] = previous[N];
        Self {
            this,
            previous,
            second,
            interpolated,
        }
    }
}

/// The statistics of one set: the even and the odd group.
#[derive(Clone, Copy)]
struct Set {
    even: [Cell; GROUP_CELLS],
    odd: [Cell; GROUP_CELLS],
}

impl Set {
    fn new(main: u32, fine: [u32; 3]) -> Self {
        let mut group = [Cell::default(); GROUP_CELLS];
        group[..MAIN_CELLS].fill(Cell::new(main));
        for (table, sum) in group[MAIN_CELLS..].chunks_exact_mut(FINE_CELLS).zip(fine) {
            table.fill(Cell::new(sum));
        }
        Self {
            even: group,
            odd: group,
        }
    }

    /// A new quantizer resets the main tables only.
    fn reset_main(&mut self, sum: u32) {
        self.even[..MAIN_CELLS].fill(Cell::new(sum));
        self.odd[..MAIN_CELLS].fill(Cell::new(sum));
    }
}

/// What a pass shares between its two tracks.
struct Pass<'a, 'd> {
    bits: Bits<'d>,
    set: &'a mut Set,
    band: &'a BandQuant,
    damaged: bool,
}

impl<'d> Pass<'_, 'd> {
    #[inline]
    fn even<const LOSSY: bool>(&mut self, lane: &mut Lane<'_>, p: usize) {
        let i = p + 1;
        let north_west = i32::from(lane.previous[(i - 1) & MASK]);
        let north = i32::from(lane.previous[i & MASK]);
        let north_east = i32::from(lane.previous[(i + 1) & MASK]);
        let two_north = i32::from(lane.second[i & MASK]);
        let west = (north_west - north).abs();
        let up = (two_north - north).abs();
        let east = (north_east - north).abs();
        let sum = if west > up && west > east {
            two_north + north_east
        } else if east > west && east > up {
            two_north + north_west
        } else {
            north_east + north_west
        };
        let predicted = (sum + 2 * north) >> 2;
        lane.this[i & MASK] = if (lane.interpolated >> ((p >> 1) & 1)) & 1 != 0 {
            predicted as u16
        } else {
            sample::<LOSSY>(
                &mut self.bits,
                &mut self.set.even,
                self.band,
                predicted,
                north - two_north,
                north_west - north,
                &mut self.damaged,
            )
        };
    }

    #[inline]
    fn odd<const LOSSY: bool>(&mut self, lane: &mut Lane<'_>, p: usize) {
        let i = p + 1;
        let west = i32::from(lane.this[(i - 1) & MASK]);
        let east = i32::from(lane.this[(i + 1) & MASK]);
        let north_west = i32::from(lane.previous[(i - 1) & MASK]);
        let north = i32::from(lane.previous[i & MASK]);
        let north_east = i32::from(lane.previous[(i + 1) & MASK]);
        // A peak or a trough in the track above.
        let predicted = if (north > north_west && north > north_east)
            || (north < north_west && north < north_east)
        {
            (west + east + 2 * north) >> 2
        } else {
            (west + east) >> 1
        };
        lane.this[i & MASK] = sample::<LOSSY>(
            &mut self.bits,
            &mut self.set.odd,
            self.band,
            predicted,
            north - north_west,
            north_west - west,
            &mut self.damaged,
        );
    }

    /// The `N / 2 + 4` steps of a pass: the even slots run four steps ahead of the odd ones.
    /// Gives back the reader and whether the data was damaged.
    fn run<const N: usize, const LOSSY: bool>(
        mut self,
        mut a: Lane<'_>,
        mut b: Lane<'_>,
    ) -> (Bits<'d>, bool) {
        for step in 0..4 {
            self.even::<LOSSY>(&mut a, 2 * step);
            self.even::<LOSSY>(&mut b, 2 * step);
        }
        for step in 4..N / 2 {
            self.even::<LOSSY>(&mut a, 2 * step);
            self.even::<LOSSY>(&mut b, 2 * step);
            self.odd::<LOSSY>(&mut a, 2 * step - 7);
            self.odd::<LOSSY>(&mut b, 2 * step - 7);
        }
        for step in N / 2..N / 2 + 4 {
            self.odd::<LOSSY>(&mut a, 2 * step - 7);
            self.odd::<LOSSY>(&mut b, 2 * step - 7);
        }
        (self.bits, self.damaged)
    }
}

/// Which even slots of the two tracks of each pass are interpolated on X-Trans (the table of
/// section 5; bit 0 for `p % 4 == 0`, bit 1 for `p % 4 == 2`).
const XTRANS_INTERPOLATED: [[u8; 2]; 6] = [
    [0b11, 0],    // r0, g0
    [0, 0b11],    // g1, b0
    [0b01, 0b11], // r1, g2
    [0, 0b10],    // g3, b1
    [0b10, 0],    // r2, g4
    [0b11, 0b01], // g5, b2
];

/// Decodes the six passes of one band into the tracks. Returns false for damaged data.
fn band<const N: usize, const LOSSY: bool>(
    bits: &mut Bits<'_>,
    tracks: &mut Tracks,
    sets: &mut [Set; 3],
    quant: &BandQuant,
) -> bool {
    let interpolated = |pass: usize| {
        if N == XTRANS_SLOTS {
            XTRANS_INTERPOLATED[pass]
        } else {
            [0, 0]
        }
    };
    let mut damaged = false;
    for index in 0..6 {
        // Passes 0, 2, 4 pair red with green; 1, 3, 5 green with blue.
        let third = index / 2;
        let [first_mask, second_mask] = interpolated(index);
        let (a, b) = if index % 2 == 0 {
            (
                Lane::new::<N>(&mut tracks.red, 2 + third, first_mask),
                Lane::new::<N>(&mut tracks.green, 2 + index, second_mask),
            )
        } else {
            (
                Lane::new::<N>(&mut tracks.green, 2 + index, first_mask),
                Lane::new::<N>(&mut tracks.blue, 2 + third, second_mask),
            )
        };
        let pass = Pass {
            bits: *bits,
            set: &mut sets[index % 3],
            band: quant,
            damaged: false,
        };
        let (after, bad) = pass.run::<N, LOSSY>(a, b);
        *bits = after;
        damaged |= bad;
    }
    !damaged
}

/// Slots of a track.
const XTRANS_SLOTS: usize = 512;
const BAYER_SLOTS: usize = 384;

/// Decodes a block into `rows`, this block's part of every mosaic row.
pub(super) fn decode(
    block: &BlockStream<'_>,
    stream: &Stream<'_>,
    plan: &Plan,
    rows: &mut [&mut [u16]],
) -> Result<(), RawError> {
    let decode_band = match (stream.xtrans, stream.lossless) {
        (true, true) => band::<XTRANS_SLOTS, false>,
        (true, false) => band::<XTRANS_SLOTS, true>,
        (false, true) => band::<BAYER_SLOTS, false>,
        (false, false) => band::<BAYER_SLOTS, true>,
    };
    let mut bits = Bits::new(block.data);
    let mut tracks = Tracks::new();
    let mut q = block.quantizer(0);
    let mut quant = BandQuant::new(stream.bits, q);
    let (main, fine) = quant.initial_sums();
    let mut sets = [Set::new(main, fine); 3];

    for (index, six) in rows.chunks_mut(BAND_ROWS).enumerate() {
        let next = block.quantizer(index);
        if next != q {
            q = next;
            quant = BandQuant::new(stream.bits, q);
            let (main, _) = quant.initial_sums();
            for set in &mut sets {
                set.reset_main(main);
            }
        }
        let sound = decode_band(&mut bits, &mut tracks, &mut sets, &quant);
        if bits.overran() {
            return Err(RawError::corrupt(CUT_SHORT));
        }
        if !sound {
            return Err(RawError::corrupt(
                "the compressed data has a code out of range",
            ));
        }
        plan.write(&tracks, six);
        tracks.keep_history();
    }
    Ok(())
}
