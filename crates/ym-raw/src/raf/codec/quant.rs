//! What a quantizer fixes, the statistics cells and the decoding of one sample
//! (`docs/39a` sections 7 and 9).

use super::bits::Bits;

/// Cells of the main table.
pub(super) const MAIN_CELLS: usize = 41;
/// Cells of one fine table.
pub(super) const FINE_CELLS: usize = 5;
/// Cells of one group (even or odd slots): the main table, then fine 0, 1 and 2. A power of two,
/// so that a masked index needs no bounds check.
pub(super) const GROUP_CELLS: usize = 64;
/// Which of a band's four quantizers is the main one (0 to 2 are the fine ones).
const MAIN: u8 = 3;
/// A cell is halved when its count reaches this.
const HALVE_AT: u32 = 64;
/// The most low bits of a code.
const MAX_LOW_BITS: u32 = 15;

/// Entries of a level table: differences `-4096 ..= 4095`, clamped. A power of two, and wider
/// than the largest threshold (2061).
const LEVELS: usize = 8192;
const ZERO: usize = LEVELS / 2;

/// The level (section 7.1) of every difference, so that two loads stand for eight comparisons.
type Levels = [i8; LEVELS];

/// Everything a quantizer value fixes, and the table that goes with it.
#[derive(Clone, Debug)]
pub(super) struct Quant {
    u: i32,
    step: i32,
    range: u32,
    code_bits: u32,
    limit: u32,
    pub(super) initial_sum: u32,
    largest: i32,
    /// The signed context is `weight * a + b`.
    weight: i32,
    /// Where its table starts in a group.
    base: usize,
    levels: Levels,
}

impl Quant {
    fn new(bits: u16, u: u8, weight: i32, base: usize) -> Self {
        let q = u32::from(u);
        let largest = (1u32 << bits) - 1;
        let step = 2 * q + 1;
        let range = (largest + 2 * q) / step + 1;
        let code_bits = range.next_power_of_two().trailing_zeros();
        Self {
            u: i32::from(u),
            step: step.cast_signed(),
            range,
            code_bits,
            limit: 4 * u32::from(bits) - code_bits - 1,
            initial_sum: ((range + 32) / 64).max(2),
            largest: largest.cast_signed(),
            weight,
            base,
            levels: levels_of(q as usize, [3 * q + 18, 5 * q + 67, 7 * q + 276]),
        }
    }

    /// The level of a difference, with its sign.
    #[inline]
    fn level(&self, d: i32) -> i32 {
        let at = d.clamp(-(ZERO as i32), ZERO as i32 - 1) + ZERO as i32;
        i32::from(self.levels[at as usize & (LEVELS - 1)])
    }
}

/// The level table of quantizer `q`: 0 up to `q`, then 1 to 4 from each of the thresholds on.
fn levels_of(q: usize, thresholds: [u32; 3]) -> Levels {
    let mut levels = [0; LEVELS];
    let [t1, t2, t3] = thresholds.map(|t| t as usize);
    for (level, start, end) in [(1, q + 1, t1), (2, t1, t2), (3, t2, t3), (4, t3, ZERO)] {
        levels[ZERO + start..ZERO + end].fill(level);
        levels[ZERO - end + 1..=ZERO - start].fill(-level);
    }
    levels[0] = -4; // -4096
    levels
}

/// The quantizers in force in a band (section 7.2).
pub(super) struct BandQuant {
    /// Fine 0, 1, 2 and the band's own.
    quants: [Quant; 4],
    /// Which of them a sample of activity 0 to 8 (8 stands for all larger) uses.
    pick: [u8; 16],
}

/// Which quantizer a sample of activity 0 to 8 uses in a band of quantizer `q` (section 7.2).
fn pick_of(q: u8) -> [u8; 16] {
    let mut pick = [MAIN; 16];
    for (activity, slot) in (0u8..8).zip(&mut pick) {
        // Activity 0 to 5 takes fine 0, 6 fine 1, 7 fine 2, when `q` is above that.
        let table = activity.saturating_sub(5);
        if q > table {
            *slot = table;
        }
    }
    pick
}

impl BandQuant {
    pub(super) fn new(bits: u16, q: u8) -> Self {
        let fine = |u: u8| Quant::new(bits, u, 3, MAIN_CELLS + usize::from(u) * FINE_CELLS);
        Self {
            quants: [fine(0), fine(1), fine(2), Quant::new(bits, q, 9, 0)],
            pick: pick_of(q),
        }
    }

    /// Takes the quantizer of another band. The fine ones and their tables stay.
    pub(super) fn change(&mut self, bits: u16, q: u8) {
        self.quants[usize::from(MAIN)] = Quant::new(bits, q, 9, 0);
        self.pick = pick_of(q);
    }

    /// The initial sums of the main table and the three fine ones.
    pub(super) fn initial_sums(&self) -> (u32, [u32; 3]) {
        let [a, b, c, main] = &self.quants;
        (
            main.initial_sum,
            [a.initial_sum, b.initial_sum, c.initial_sum],
        )
    }
}

/// One pair of running statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Cell {
    pub(super) sum: u32,
    pub(super) count: u32,
}

impl Cell {
    pub(super) fn new(sum: u32) -> Self {
        Self { sum, count: 1 }
    }

    /// The smallest `n <= 15` with `count * 2^n >= sum`.
    #[inline]
    fn low_bits(self) -> u32 {
        // The difference of the bit lengths is the answer or one below it.
        let n = self
            .count
            .leading_zeros()
            .saturating_sub(self.sum.leading_zeros());
        (n + u32::from((self.count << n) < self.sum)).min(MAX_LOW_BITS)
    }
}

/// Decodes one sample: `da` and `db` are the two differences its context is made of (their
/// absolute values add up to its activity), `predicted` its prediction. A code out of range or a
/// prefix that never ends sets `damaged`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn sample<const LOSSY: bool>(
    bits: &mut Bits<'_>,
    cells: &mut [Cell; GROUP_CELLS],
    band: &BandQuant,
    predicted: i32,
    da: i32,
    db: i32,
    damaged: &mut bool,
) -> u16 {
    let quant = if LOSSY {
        let activity = (da.unsigned_abs() + db.unsigned_abs()).min(8);
        &band.quants[usize::from(band.pick[activity as usize & 15] & 3)]
    } else {
        &band.quants[usize::from(MAIN)]
    };
    let context = quant.weight * quant.level(da) + quant.level(db);
    let cell = &mut cells[(quant.base + context.unsigned_abs() as usize) & (GROUP_CELLS - 1)];

    let code = bits.code(cell.low_bits(), quant.limit, quant.code_bits);
    let code = code.unwrap_or(u32::MAX);
    *damaged |= code >= quant.range;
    let code = code.min(quant.range);

    // 0, 1, 2, 3, 4 mean 0, -1, 1, -2, 2.
    let error = (code >> 1).cast_signed() ^ -(code & 1).cast_signed();
    cell.sum += (code + 1) >> 1;
    if cell.count == HALVE_AT {
        cell.sum >>= 1;
        cell.count >>= 1;
    }
    cell.count += 1;

    let direction = context >> 31;
    let mut value = predicted + ((error ^ direction) - direction) * quant.step;
    if value < -quant.u {
        value += quant.range.cast_signed() * quant.step;
    } else if value > quant.largest + quant.u {
        value -= quant.range.cast_signed() * quant.step;
    }
    // Clamped to the sample range, which fits.
    value.clamp(0, quant.largest) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table of section 7 and the numbers of section 13's "lossy start".
    #[test]
    fn quantizers_are_those_of_the_text() {
        for (bits, q, range, code_bits, limit, sum) in [
            (12, 0, 4096, 12, 35, 64),
            (14, 0, 16384, 14, 41, 256),
            (16, 0, 65536, 16, 47, 1024),
            (14, 1, 5462, 13, 42, 85),
            (14, 2, 3278, 12, 43, 51),
            (14, 4, 1822, 11, 44, 28),
        ] {
            let quant = Quant::new(bits, q, 9, 0);
            let got = (quant.range, quant.code_bits, quant.limit, quant.initial_sum);
            assert_eq!(got, (range, code_bits, limit, sum), "{bits} bits, q {q}");
        }
        // q = 4: step 9, thresholds 30, 87 and 304.
        let quant = Quant::new(14, 4, 9, 0);
        assert_eq!(quant.step, 9);
        let differences = [0, 4, 5, 29, 30, 86, 87, 303, 304, 65_535];
        let levels = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4];
        assert_eq!(differences.map(|d| quant.level(d)), levels);
        assert_eq!(differences.map(|d| quant.level(-d)), levels.map(|l| -l));
    }

    #[test]
    fn low_bits_is_the_smallest_shift() {
        for count in 1..=64u32 {
            for sum in (0..5000).chain([65_535, 65_536, 2_000_000, 1 << 30]) {
                let want = (0..=15)
                    .find(|n| u64::from(count) << n >= u64::from(sum))
                    .unwrap_or(15);
                assert_eq!(Cell { sum, count }.low_bits(), want, "({sum}, {count})");
            }
        }
    }

    /// Section 13's escape, and the first code outside the range: all ones stand for `c = R`.
    #[test]
    fn a_code_must_be_below_the_range() {
        let first = |bytes: &[u8]| {
            let mut damaged = false;
            let value = sample::<false>(
                &mut Bits::new(bytes),
                &mut [Cell::new(256); GROUP_CELLS],
                &BandQuant::new(14, 0),
                0,
                0,
                0,
                &mut damaged,
            );
            (value, damaged)
        };
        assert_eq!(first(&[0, 0, 0, 0, 0, 0x79, 0xae]), (9000, false));
        assert!(first(&[0, 0, 0, 0, 0, 0x7f, 0xff]).1);
        assert!(first(&[0; 7]).1, "a prefix that never ends");
    }

    #[test]
    fn a_change_of_quantizer_is_a_new_band() {
        let mut changed = BandQuant::new(14, 4);
        for q in [0, 2, 255, 1] {
            changed.change(14, q);
            let new = BandQuant::new(14, q);
            assert_eq!(changed.pick, new.pick, "q {q}");
            assert_eq!(changed.initial_sums(), new.initial_sums(), "q {q}");
            for d in -3000..3000 {
                for (a, b) in changed.quants.iter().zip(&new.quants) {
                    assert_eq!(a.level(d), b.level(d), "q {q}, d {d}");
                }
            }
        }
    }

    #[test]
    fn fine_quantizers_follow_the_activity() {
        let picks = |q| BandQuant::new(14, q).pick[..9].to_vec();
        assert_eq!(picks(0), [3; 9]);
        assert_eq!(picks(1), [0, 0, 0, 0, 0, 0, 3, 3, 3]);
        assert_eq!(picks(2), [0, 0, 0, 0, 0, 0, 1, 3, 3]);
        assert_eq!(picks(255), [0, 0, 0, 0, 0, 0, 1, 2, 3]);
    }
}
