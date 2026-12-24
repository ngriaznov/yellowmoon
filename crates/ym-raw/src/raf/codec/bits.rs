//! The bit reader and the code of one sample (`docs/39a` sections 9.1 and 9.2). Bits come most
//! significant first from a 64-bit window. Past the end of the block the window holds zeros;
//! [`Bits::overran`] says whether any of them was used.

/// A unary prefix below this leaves, in a full window, room for the closing bit and the 16 bits
/// that may follow.
const SHORT_PREFIX: u32 = 40;

/// The bit stream of one block, read from the most significant bit of each byte.
///
/// The reader is a small `Copy` value, and its cold paths take it and give it back, so that its
/// address never escapes the pass that owns it and it lives in registers.
#[derive(Clone, Copy)]
pub(super) struct Bits<'a> {
    data: &'a [u8],
    /// The next byte to load.
    next: usize,
    /// The unread bits, from the most significant end.
    window: u64,
    /// How many bits of the window are loaded.
    loaded: u32,
}

impl<'a> Bits<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            next: 0,
            window: 0,
            loaded: 0,
        }
    }

    /// Loads at least 56 bits.
    #[inline]
    fn refill(&mut self) {
        match self
            .data
            .get(self.next..)
            .and_then(|d| d.first_chunk::<8>())
        {
            Some(eight) => {
                // Whole bytes are counted; the part of the next one that also lands in the window
                // is loaded again, equal, next time.
                self.window |= u64::from_be_bytes(*eight) >> self.loaded;
                self.next += ((63 - self.loaded) >> 3) as usize;
                self.loaded |= 0x38; // 56 and the bits that were over
            }
            None => *self = self.refill_at_end(),
        }
    }

    #[cold]
    #[inline(never)]
    fn refill_at_end(mut self) -> Self {
        while self.loaded <= 56 {
            let byte = self.data.get(self.next).copied().unwrap_or(0);
            self.window |= u64::from(byte) << (56 - self.loaded);
            self.next += 1;
            self.loaded += 8;
        }
        self
    }

    /// The next `n` bits (at most 16, and no more than are loaded).
    #[inline]
    fn take(&mut self, n: u32) -> u32 {
        // Two shifts so that `n = 0` gives 0.
        let value = ((self.window >> 1) >> (63 - n)) as u32;
        self.window <<= n;
        self.loaded -= n;
        value
    }

    /// Reads a unary prefix and its closing 1; `None` when the stream ends first.
    #[inline]
    fn prefix(&mut self) -> Option<u32> {
        self.refill();
        let zeros = self.window.leading_zeros();
        if zeros < SHORT_PREFIX {
            self.window <<= zeros + 1;
            self.loaded -= zeros + 1;
            Some(zeros)
        } else {
            let (bits, zeros) = self.long_prefix();
            *self = bits;
            zeros
        }
    }

    #[cold]
    #[inline(never)]
    fn long_prefix(mut self) -> (Self, Option<u32>) {
        let mut total = 0u32;
        loop {
            self.refill();
            let zeros = self.window.leading_zeros();
            if zeros < self.loaded {
                // Two shifts: `zeros + 1` can be 64.
                self.window = (self.window << zeros) << 1;
                self.loaded -= zeros + 1;
                self.refill();
                return (self, Some(total.saturating_add(zeros)));
            }
            total = total.saturating_add(self.loaded);
            self.window = 0;
            self.loaded = 0;
            if self.next > self.data.len() {
                return (self, None);
            }
        }
    }

    /// One code: `z * 2^n + low`, or the escape `x + 1` of `escape_bits` bits when the prefix has
    /// `limit` zeros or more. `n` is at most 15, `escape_bits` at most 16, `limit` at most 63.
    #[inline]
    pub(super) fn code(&mut self, n: u32, limit: u32, escape_bits: u32) -> Option<u32> {
        let zeros = self.prefix()?;
        Some(if zeros < limit {
            (zeros << n) | self.take(n)
        } else {
            self.take(escape_bits) + 1
        })
    }

    /// True when a bit past the end of the stream has been used.
    pub(super) fn overran(&self) -> bool {
        self.next as u64 * 8 - u64::from(self.loaded) > self.data.len() as u64 * 8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_prefixes_and_the_end_of_the_stream() {
        for zeros in [0usize, 7, 39, 40, 41, 55, 56, 63, 64, 65, 200] {
            // `zeros` zeros, a one, then 1010.
            let mut data = vec![0u8; (zeros + 5).div_ceil(8)];
            for i in [zeros, zeros + 1, zeros + 3] {
                data[i / 8] |= 0x80 >> (i % 8);
            }
            let mut bits = Bits::new(&data);
            // 4 low bits after a short prefix, the same 4 as an escape after a long one.
            let got = bits.code(4, 1000, 4).unwrap();
            assert_eq!(got, ((zeros as u32) << 4) | 0b1010, "{zeros}");
            assert!(!bits.overran(), "{zeros}");
        }
        assert!(Bits::new(&[0; 100]).code(0, 41, 14).is_none());
        assert!(Bits::new(&[]).code(0, 41, 14).is_none());
        let mut short = Bits::new(&[0x80]);
        assert_eq!(short.code(15, 41, 14), Some(0));
        assert!(short.overran());
    }
}
