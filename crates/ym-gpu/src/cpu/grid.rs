//! The pixel grid of R9: `DefaultScale` and the staggered layouts of a DNG (`docs/38-dng-input.md`
//! sections 6.4 and 31).
//!
//! A DNG's stored array is rectangular, but its photosites need not be. Two things say where they
//! are: `DefaultScale` (the pixels are not square: the stored array is stretched by `DefaultScale`
//! to give square pixels) and `CFALayout` 2 to 9 (every other row or column of the array sits half
//! a pixel off the grid). Both are properties of *positions*, so they belong in the one resample
//! R9 already makes ([`LensGeometry`](super::lens::LensGeometry)), not in a pass of their own.
//!
//! # The maps, in order
//!
//! For the output pixel `x` of the cropped output (centre convention: pixel `x` is centred at
//! `x + 0.5`):
//!
//! 1. `DefaultScale`: the position in the stored-pixel grid is `crop + (x + 0.5) / scale`.
//! 2. The lens maps (a warp opcode, Sony's distortion table, the CA placements), exactly as without
//!    a scale: they act in stored-pixel units, as the DNG opcodes do.
//! 3. The staggered layout: the result is a *physical* position in stored-pixel units, and photosite
//!    `(r, c)` of the array sits at its own physical position (`c + 0.5 + dx`, `r + 0.5 + dy`) with
//!    the offset of its row and column ([`Shifts`]). The Catmull-Rom taps are the photosites around
//!    the position and each tap's weight comes from its *physical* position
//!    ([`sample_staggered`]): the half-pixel shift is part of the bicubic resample.
//!
//! The scale is an exact fraction ([`Ratio`]): DNG writes `DefaultScale` as a RATIONAL, and the
//! position of an output pixel is then `((2 x + 1) den) / (2 num)`, an integer and a remainder that
//! the CPU and the kernel both form exactly. A tile of any size has the frame's positions.

/// The largest numerator of a [`Ratio`] (the scale is at most 32768).
pub const RATIO_MAX_NUM: u32 = 1 << 15;
/// The largest denominator of a [`Ratio`].
pub const RATIO_MAX_DEN: u32 = 1 << 13;

/// The offsets of the odd rows and the odd columns of a staggered layout, in pixels (positive is
/// right or down). "Odd" is the 0-based index: the specification counts from one and offsets its
/// "even" rows and columns, which are the second, fourth and so on.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Shifts {
    /// Horizontal offset of every odd row (`CFALayout` 4 and 5).
    pub row_dx: f32,
    /// Vertical offset of every odd row (6 to 9).
    pub row_dy: f32,
    /// Horizontal offset of every odd column (6 to 9).
    pub col_dx: f32,
    /// Vertical offset of every odd column (`CFALayout` 2 and 3).
    pub col_dy: f32,
}

impl Shifts {
    /// No offset: the rectangular layout.
    pub const NONE: Shifts = Shifts {
        row_dx: 0.0,
        row_dy: 0.0,
        col_dx: 0.0,
        col_dy: 0.0,
    };

    /// The offsets of `CFALayout` `code` (1 to 9); `None` for any other code. Reading of
    /// `docs/38` section 21: 2 and 3 move the even columns down and up, 4 and 5 move the even
    /// rows right and left, and 6 to 9 move the even rows up (6, 7) or down (8, 9) and the even
    /// columns left (6, 8) or right (7, 9), each by half a pixel.
    #[must_use]
    pub fn of_layout(code: u8) -> Option<Shifts> {
        let s = |row_dx, row_dy, col_dx, col_dy| Shifts {
            row_dx,
            row_dy,
            col_dx,
            col_dy,
        };
        Some(match code {
            1 => Shifts::NONE,
            2 => s(0.0, 0.0, 0.0, 0.5),
            3 => s(0.0, 0.0, 0.0, -0.5),
            4 => s(0.5, 0.0, 0.0, 0.0),
            5 => s(-0.5, 0.0, 0.0, 0.0),
            6 => s(0.0, -0.5, -0.5, 0.0),
            7 => s(0.0, -0.5, 0.5, 0.0),
            8 => s(0.0, 0.5, -0.5, 0.0),
            9 => s(0.0, 0.5, 0.5, 0.0),
            _ => return None,
        })
    }

    /// Whether every offset is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        *self == Shifts::NONE
    }
}

/// A positive scale factor as an exact fraction `num / den`, in lowest terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ratio {
    /// The numerator, 1 to [`RATIO_MAX_NUM`].
    pub num: u32,
    /// The denominator, 1 to [`RATIO_MAX_DEN`].
    pub den: u32,
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl Ratio {
    /// The scale 1.
    pub const ONE: Ratio = Ratio { num: 1, den: 1 };

    /// `num / den` in lowest terms; `None` for a zero or an out-of-range term.
    #[must_use]
    pub fn new(num: u32, den: u32) -> Option<Ratio> {
        if num == 0 || den == 0 {
            return None;
        }
        let g = gcd(u64::from(num), u64::from(den)) as u32;
        let (num, den) = (num / g, den / g);
        (num <= RATIO_MAX_NUM && den <= RATIO_MAX_DEN).then_some(Ratio { num, den })
    }

    /// The fraction nearest to `x` within the limits of [`Ratio`] (the best convergent of the
    /// continued fraction); `None` for a value that is not finite and positive. A value a file
    /// wrote as a fraction of small terms is returned as that fraction.
    #[must_use]
    pub fn approx(x: f64) -> Option<Ratio> {
        if !(x.is_finite() && x > 0.0) {
            return None;
        }
        // Convergents h/k of the continued fraction, until a term would pass the limits.
        let (mut h0, mut k0, mut h1, mut k1) = (0u64, 1u64, 1u64, 0u64);
        let mut r = x;
        for _ in 0..40 {
            let a = r.floor();
            if a >= 4.0e9 {
                break;
            }
            let a = a as u64;
            let (h2, k2) = (a * h1 + h0, a * k1 + k0);
            if h2 > u64::from(RATIO_MAX_NUM) || k2 > u64::from(RATIO_MAX_DEN) {
                break;
            }
            (h0, k0, h1, k1) = (h1, k1, h2, k2);
            let frac = r - a as f64;
            if frac < 1e-12 || (h1 as f64 / k1 as f64 - x).abs() <= x * 1e-12 {
                break;
            }
            r = 1.0 / frac;
        }
        if h1 == 0 || k1 == 0 {
            // x below the smallest fraction: the smallest one.
            return Some(Ratio {
                num: 1,
                den: RATIO_MAX_DEN,
            });
        }
        Ratio::new(h1 as u32, k1 as u32)
    }

    /// Whether the scale is exactly 1.
    #[must_use]
    pub fn is_one(self) -> bool {
        self.num == self.den
    }

    /// The value as a float.
    #[must_use]
    pub fn value(self) -> f64 {
        f64::from(self.num) / f64::from(self.den)
    }

    /// `n` pixels scaled: `round(n * num / den)`, at least 1 for a non-empty extent. Integer
    /// arithmetic, so the plan, `ym info`, the estimate and the render agree to the pixel.
    #[must_use]
    pub fn extent(self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        let (num, den) = (self.num as u128, self.den as u128);
        let v = (2 * n as u128 * num + den) / (2 * den);
        (v as usize).max(1)
    }

    /// The position of the centre of output pixel `x`, in stored pixels from the crop's origin,
    /// as the integer part of `position - 0.5` and the remainder: `position = (2 x + 1) den /
    /// (2 num)`, so `position - 0.5 = floor + rem / (2 num)`.
    #[must_use]
    pub fn base(self, x: usize) -> (i64, u32) {
        let n = (2 * x as i64 + 1) * i64::from(self.den) - i64::from(self.num);
        let m = 2 * i64::from(self.num);
        (n.div_euclid(m), n.rem_euclid(m) as u32)
    }

    /// The position of the centre of output pixel `x`, in stored pixels from the crop's origin
    /// (the output pixel's own `x + 0.5` for the scale 1).
    #[must_use]
    pub fn position(self, x: usize) -> f64 {
        if self.is_one() {
            return x as f64 + 0.5;
        }
        (2 * x as u64 * u64::from(self.den) + u64::from(self.den)) as f64
            / (2 * u64::from(self.num)) as f64
    }

    /// The position of the continuous output coordinate `x` (0 at the output's left edge): the
    /// inverse of the scale.
    #[must_use]
    pub fn unscale(self, x: f64) -> f64 {
        if self.is_one() {
            x
        } else {
            x * f64::from(self.den) / f64::from(self.num)
        }
    }
}

/// How the output pixels sit on the stored array: the scale of each axis and the stagger.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PixelGrid {
    /// `DefaultScale` horizontally and vertically.
    pub scale: [Ratio; 2],
    /// The offsets of the odd rows and columns (all zero for a rectangular layout).
    pub shifts: Shifts,
    /// The parity of the frame's first column and first row in the layout's numbering (0: the
    /// first row or column is "odd" in the specification's counting from one, that is, on the grid).
    pub origin: [u8; 2],
    /// The frame is binned by this factor (1 at full resolution). A binned frame has no stagger of
    /// its own left: every bin holds as many odd as even rows and columns, so the stagger is the
    /// bins' common mean offset ([`PixelGrid::mean_shift`]).
    pub binned: usize,
}

impl PixelGrid {
    /// A grid at full resolution.
    #[must_use]
    pub fn new(scale: [Ratio; 2], shifts: Shifts, origin: [u8; 2]) -> PixelGrid {
        PixelGrid {
            scale,
            shifts,
            origin: [origin[0] & 1, origin[1] & 1],
            binned: 1,
        }
    }

    /// Whether the grid changes nothing: square pixels, a rectangular layout.
    #[must_use]
    pub fn is_trivial(&self) -> bool {
        self.scale[0].is_one() && self.scale[1].is_one() && self.shifts.is_zero()
    }

    /// Whether photosites sit at positions that differ from the grid's by row or column (the
    /// resample then weighs each tap by its own position). False for a binned frame.
    #[must_use]
    pub fn is_staggered(&self) -> bool {
        self.binned == 1 && !self.shifts.is_zero()
    }

    /// The size of `w x h` output pixels' worth of stored pixels after the scale.
    #[must_use]
    pub fn out_extent(&self, w: usize, h: usize) -> (usize, usize) {
        (self.scale[0].extent(w), self.scale[1].extent(h))
    }

    /// The same grid for a frame binned by `k`.
    #[must_use]
    pub fn binned_by(&self, k: usize) -> PixelGrid {
        PixelGrid {
            binned: k.max(1),
            ..*self
        }
    }

    /// The mean offset of the photosites of a binned frame, in pixels of the binned grid: half of
    /// the odd rows' and half of the odd columns' offsets, over `k`. Zero at full resolution (the
    /// stagger is then exact, see [`PixelGrid::is_staggered`]).
    #[must_use]
    pub fn mean_shift(&self) -> [f64; 2] {
        if self.binned <= 1 {
            return [0.0, 0.0];
        }
        let k = self.binned as f64;
        let s = &self.shifts;
        [
            0.5 * (f64::from(s.row_dx) + f64::from(s.col_dx)) / k,
            0.5 * (f64::from(s.row_dy) + f64::from(s.col_dy)) / k,
        ]
    }
}

/// The four Catmull-Rom weights for the nodes `t` (increasing) and a position `x` in `[t1, t2]`:
/// the Barry-Goldman pyramid, which is the uniform Catmull-Rom spline of
/// [`catmull_rom_weights`](super::resample::catmull_rom_weights) when the nodes are `0, 1, 2, 3`
/// and the same spline through nodes of any spacing otherwise.
#[must_use]
pub fn node_weights(t: [f64; 4], x: f64) -> [f64; 4] {
    let a1 = (t[1] - x) / (t[1] - t[0]);
    let a2 = (t[2] - x) / (t[2] - t[1]);
    let a3 = (t[3] - x) / (t[3] - t[2]);
    // First level: weights on the four points of A1, A2, A3.
    let l1 = [a1, 1.0 - a1, 0.0, 0.0];
    let l2 = [0.0, a2, 1.0 - a2, 0.0];
    let l3 = [0.0, 0.0, a3, 1.0 - a3];
    let b1a = (t[2] - x) / (t[2] - t[0]);
    let b2a = (t[3] - x) / (t[3] - t[1]);
    let c1 = (t[2] - x) / (t[2] - t[1]);
    let mut out = [0.0; 4];
    for i in 0..4 {
        let b1 = b1a * l1[i] + (1.0 - b1a) * l2[i];
        let b2 = b2a * l2[i] + (1.0 - b2a) * l3[i];
        out[i] = c1 * b1 + (1.0 - c1) * b2;
    }
    out
}

/// The nodes of one axis around the base pixel: the offset `m` of the first tap, the four node
/// positions (relative to the base pixel's centre) and the position's offset `e` in `[0, 1)`.
/// `shift(m)` is the offset of the pixel `m` away from the base pixel.
fn axis_nodes(e: f64, shift: impl Fn(i64) -> f64) -> (i64, [f64; 4]) {
    // The last node at or before `e`: one of -1, 0, 1.
    let mut m1 = 1i64;
    while m1 > -2 && (m1 as f64 + shift(m1)) > e {
        m1 -= 1;
    }
    let nodes = std::array::from_fn(|k| {
        let m = m1 - 1 + k as i64;
        m as f64 + shift(m)
    });
    (m1 - 1, nodes)
}

fn parity(base: i64, m: i64, origin: u8) -> f64 {
    ((base + m + i64::from(origin)) & 1) as f64
}

/// A Catmull-Rom sample of a `w x h` plane at the physical position `(sx, sy)` (centre convention:
/// pixel `i` is centred at `i + 0.5` plus its own offset) of a staggered layout. `origin` is the
/// parity of the plane's first column and row, `shifts` the offsets of the odd rows and columns.
///
/// The taps are the photosites around the position; each axis uses the Catmull-Rom spline through
/// the taps' own positions, so a row that sits half a pixel to the right is weighed as such. When
/// the columns carry the vertical stagger (`CFALayout` 2 and 3) each column is interpolated down
/// its own nodes first and the columns after; otherwise each row is interpolated along its own
/// nodes first and the rows after. Edge pixels are replicated.
#[must_use]
pub fn sample_staggered(
    plane: &[f32],
    w: usize,
    h: usize,
    sx: f64,
    sy: f64,
    origin: [u8; 2],
    shifts: &Shifts,
) -> f32 {
    let (ux, uy) = (sx - 0.5, sy - 0.5);
    let (fx, fy) = (ux.floor(), uy.floor());
    let (ix, iy) = (fx as i64, fy as i64);
    let (ex, ey) = (ux - fx, uy - fy);
    let tap = |c: i64, r: i64| -> f64 {
        let cx = c.clamp(0, w as i64 - 1) as usize;
        let cy = r.clamp(0, h as i64 - 1) as usize;
        f64::from(plane[cy * w + cx])
    };
    let s = shifts;
    let (dx, dy) = (f64::from(s.row_dx), f64::from(s.row_dy));
    let (cdx, cdy) = (f64::from(s.col_dx), f64::from(s.col_dy));
    let acc = if s.col_dy == 0.0 {
        // Rows first: the row's nodes along x carry the row's and the column's own offsets.
        let (m0, ty) = axis_nodes(ey, |m| dy * parity(iy, m, origin[1]));
        let wy = node_weights(ty, ey);
        let mut acc = 0.0;
        for (k, wyk) in wy.iter().enumerate() {
            let r = iy + m0 + k as i64;
            let pr = parity(iy, m0 + k as i64, origin[1]);
            let (n0, tx) = axis_nodes(ex, |m| dx * pr + cdx * parity(ix, m, origin[0]));
            let wx = node_weights(tx, ex);
            let mut row = 0.0;
            for (l, wxl) in wx.iter().enumerate() {
                row += wxl * tap(ix + n0 + l as i64, r);
            }
            acc += wyk * row;
        }
        acc
    } else {
        // Columns first: the column's nodes along y carry the column's and the row's offsets.
        let (n0, tx) = axis_nodes(ex, |m| cdx * parity(ix, m, origin[0]));
        let wx = node_weights(tx, ex);
        let mut acc = 0.0;
        for (l, wxl) in wx.iter().enumerate() {
            let c = ix + n0 + l as i64;
            let pc = parity(ix, n0 + l as i64, origin[0]);
            let (m0, ty) = axis_nodes(ey, |m| cdy * pc + dy * parity(iy, m, origin[1]));
            let wy = node_weights(ty, ey);
            let mut col = 0.0;
            for (k, wyk) in wy.iter().enumerate() {
                col += wyk * tap(c, iy + m0 + k as i64);
            }
            acc += wxl * col;
        }
        acc
    };
    acc as f32
}

#[cfg(test)]
mod tests {
    use super::super::resample::catmull_rom_weights;
    use super::*;

    #[test]
    fn ratio_is_exact_for_the_fractions_a_file_writes() {
        for (num, den) in [
            (1u32, 1u32),
            (2, 1),
            (1, 2),
            (3, 2),
            (1414, 1000),
            (7, 5),
            (1000, 707),
        ] {
            let x = f64::from(num) / f64::from(den);
            let r = Ratio::approx(x).unwrap();
            let want = Ratio::new(num, den).unwrap();
            assert_eq!(r, want, "{num}/{den}");
        }
        assert_eq!(Ratio::approx(0.0), None);
        assert_eq!(Ratio::approx(f64::NAN), None);
        // An irrational value is within the limits' resolution.
        let r = Ratio::approx(std::f64::consts::SQRT_2).unwrap();
        assert!((r.value() - std::f64::consts::SQRT_2).abs() < 1e-6);
    }

    #[test]
    fn ratio_extent_rounds_half_up_and_base_is_exact() {
        let r = Ratio::new(3, 2).unwrap();
        assert_eq!(r.extent(10), 15);
        assert_eq!(r.extent(11), 17); // 16.5 rounds up
        assert_eq!(Ratio::new(1, 2).unwrap().extent(7), 4); // 3.5 rounds up
        assert_eq!(Ratio::ONE.extent(7), 7);
        for (n, d) in [(3u32, 2u32), (1, 2), (2, 1), (1414, 1000), (1, 1)] {
            let r = Ratio::new(n, d).unwrap();
            for x in [0usize, 1, 2, 7, 100, 4000] {
                let (b, rem) = r.base(x);
                let pos = r.position(x);
                let from_base = b as f64 + 0.5 + f64::from(rem) / (2.0 * f64::from(r.num));
                assert!(
                    (pos - from_base).abs() < 1e-9,
                    "{n}/{d} x={x}: {pos} vs {from_base}"
                );
            }
        }
    }

    #[test]
    fn node_weights_are_catmull_rom_on_uniform_nodes() {
        for i in 0..=20 {
            let t = f64::from(i) / 20.0;
            let want = catmull_rom_weights(t as f32);
            let got = node_weights([-1.0, 0.0, 1.0, 2.0], t);
            for k in 0..4 {
                assert!((got[k] - f64::from(want[k])).abs() < 1e-6, "t={t} k={k}");
            }
            assert!((got.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn node_weights_reproduce_lines_on_uneven_nodes() {
        let t = [0.0, 0.5, 2.0, 2.5];
        for x in [0.5, 0.9, 1.4, 2.0] {
            let w = node_weights(t, x);
            let v: f64 = w.iter().zip(t).map(|(w, t)| w * (3.0 * t - 1.0)).sum();
            assert!((v - (3.0 * x - 1.0)).abs() < 1e-12, "x={x}");
        }
    }

    /// A smooth field sampled where the layout puts its photosites is read back at any position
    /// to within the interpolation error, whichever rows or columns are shifted.
    #[test]
    fn staggered_sampling_follows_the_photosites() {
        let field = |x: f64, y: f64| {
            0.4 + 0.2 * (0.31 * x).sin() + 0.15 * (0.23 * y + 0.4 * (0.17 * x).cos()).sin()
        };
        let (w, h) = (40usize, 36usize);
        let layouts = [
            Shifts {
                row_dx: 0.0,
                row_dy: 0.0,
                col_dx: 0.0,
                col_dy: 0.5,
            },
            Shifts {
                row_dx: 0.0,
                row_dy: 0.0,
                col_dx: 0.0,
                col_dy: -0.5,
            },
            Shifts {
                row_dx: 0.5,
                row_dy: 0.0,
                col_dx: 0.0,
                col_dy: 0.0,
            },
            Shifts {
                row_dx: -0.5,
                row_dy: 0.0,
                col_dx: 0.0,
                col_dy: 0.0,
            },
            Shifts {
                row_dx: 0.0,
                row_dy: -0.5,
                col_dx: -0.5,
                col_dy: 0.0,
            },
            Shifts {
                row_dx: 0.0,
                row_dy: 0.5,
                col_dx: 0.5,
                col_dy: 0.0,
            },
        ];
        for (i, s) in layouts.iter().enumerate() {
            for origin in [[0u8, 0u8], [1, 0], [0, 1]] {
                let mut plane = vec![0.0f32; w * h];
                for r in 0..h {
                    for c in 0..w {
                        let pr = ((r + usize::from(origin[1])) & 1) as f64;
                        let pc = ((c + usize::from(origin[0])) & 1) as f64;
                        let x =
                            c as f64 + 0.5 + f64::from(s.row_dx) * pr + f64::from(s.col_dx) * pc;
                        let y =
                            r as f64 + 0.5 + f64::from(s.row_dy) * pr + f64::from(s.col_dy) * pc;
                        plane[r * w + c] = field(x, y) as f32;
                    }
                }
                let mut worst = 0.0f64;
                for j in 0..30 {
                    for k in 0..30 {
                        let (px, py) = (4.0 + k as f64 * 1.0371, 4.0 + j as f64 * 0.9713);
                        let got = f64::from(sample_staggered(&plane, w, h, px, py, origin, s));
                        worst = worst.max((got - field(px, py)).abs());
                    }
                }
                assert!(
                    worst < 4e-3,
                    "layout {i} origin {origin:?}: worst {worst:.2e}"
                );
            }
        }
    }
}
