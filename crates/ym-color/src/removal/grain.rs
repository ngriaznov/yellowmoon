//! The grain of Object Removal (`docs/37` section 4.3): unit-variance noise from integers only.
//!
//! **The hash** is [`hash`]: a 32-bit integer function of (the removal's seed, the pixel's place `(X, Y)` in the photo frame at the
//! render's scale, a key). It uses only `u32` wrapping multiplication, xor, shifts and addition, so WGSL reproduces it bit for bit:
//!
//! ```text
//! fn mix(x: u32) -> u32 {              // Wellons' "lowbias32"
//!     var h = x;  h ^= h >> 16u;  h *= 0x7feb352du;  h ^= h >> 15u;  h *= 0x846ca68bu;  h ^= h >> 16u;  return h;
//! }
//! fn hash(seed: u32, x: u32, y: u32, key: u32) -> u32 {
//!     var h = mix(seed ^ (key * 0x9e3779b9u));
//!     h = mix(h ^ (x * 0x85ebca6bu));
//!     return mix((h + y * 0xc2b2ae35u) ^ 0x27d4eb2fu);
//! }
//! ```
//!
//! **The noise** is [`unit_noise`]: channel `c` takes the hashes with keys `2c` and `2c + 1`; each gives two 16-bit uniforms, so there
//! are four; with `S` the sum of the four 16-bit integers, `z = (S + 2 - 131072) / 65536 * sqrt(3)`. That is the Irwin-Hall sum of four
//! uniforms `(bits + 0.5) / 65536`, centred and scaled to unit variance: the integer part is exact, then one division by a power of
//! two and one multiplication by `sqrt(3)`. Mean 0, variance 1. The grain is **added only** (`sigma >= 0`).

/// `sqrt(3)`, the scale of the sum of four uniforms (variance 1/3 each, 4/12 in all).
pub const SQRT_3: f64 = 1.732_050_807_568_877_2;

/// The integer mixer (Wellons' `lowbias32`, a bijection of `u32`).
#[must_use]
pub const fn mix(x: u32) -> u32 {
    let mut h = x;
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    h
}

/// The hash of (seed, place, key), integer operations only (see the module's WGSL).
#[must_use]
pub const fn hash(seed: u32, x: u32, y: u32, key: u32) -> u32 {
    let mut h = mix(seed ^ key.wrapping_mul(0x9e37_79b9));
    h = mix(h ^ x.wrapping_mul(0x85eb_ca6b));
    mix(h.wrapping_add(y.wrapping_mul(0xc2b2_ae35)) ^ 0x27d4_eb2f)
}

/// The removal's seed: a hash of its id's bytes (FNV-1a, 32 bits, then [`mix`]) and its variant (`docs/37` section 4.3).
#[must_use]
pub fn seed_of(id: &[u8], variant: u32) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in id {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    mix(h ^ mix(variant.wrapping_add(0x9e37_79b9)))
}

/// The integer sum `S` of the four 16-bit uniforms of a place and channel.
#[must_use]
pub const fn uniform_sum(seed: u32, x: u32, y: u32, channel: u32) -> u32 {
    let a = hash(seed, x, y, 2 * channel);
    let b = hash(seed, x, y, 2 * channel + 1);
    (a & 0xffff) + (a >> 16) + (b & 0xffff) + (b >> 16)
}

/// `z`: unit-variance noise at a pixel of the photo frame (at the render's scale) and a channel. A pixel place below 0 wraps to a
/// `u32` as the device's `u32(i32)` does.
#[must_use]
pub fn unit_noise(seed: u32, x: i64, y: i64, channel: usize) -> f64 {
    let s = uniform_sum(seed, x as u32, y as u32, channel as u32);
    (f64::from(s) + 2.0 - 131_072.0) / 65_536.0 * SQRT_3
}

/// `n = m z`: the unit noise of the three channels through the grain's matrix, which gives it the channels' correlation
/// (`docs/37` section 4.3). A matrix of zeros gives 0 bit for bit, and so does a sum that is not finite.
#[must_use]
pub fn noise_rgb(seed: u32, x: i64, y: i64, m: &[[f64; 3]; 3]) -> [f64; 3] {
    if m.iter().flatten().all(|e| *e == 0.0) {
        return [0.0; 3];
    }
    let z: [f64; 3] = std::array::from_fn(|c| unit_noise(seed, x, y, c));
    std::array::from_fn(|i| {
        let n = m[i][0] * z[0] + m[i][1] * z[1] + m[i][2] * z[2];
        if n.is_finite() { n } else { 0.0 }
    })
}
