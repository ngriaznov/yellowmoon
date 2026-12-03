//! Display CIELAB of 16-bit sRGB samples (D65), and the means over a region the tables are made of.

use ym_core::agent_grade::Lab;

const WHITE: [f64; 3] = [0.950_47, 1.0, 1.088_83];

fn srgb_decode(v: f64) -> f64 {
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn f(t: f64) -> f64 {
    const D: f64 = 6.0 / 29.0;
    if t > D * D * D {
        t.cbrt()
    } else {
        t / (3.0 * D * D) + 4.0 / 29.0
    }
}

/// The CIELAB colour of one 16-bit sRGB pixel.
#[must_use]
pub fn srgb16_to_lab(p: [u16; 3]) -> Lab {
    let [r, g, b] = p.map(|v| srgb_decode(f64::from(v) / 65535.0));
    let x = 0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b;
    let y = 0.212_672_9 * r + 0.715_152_2 * g + 0.072_175_0 * b;
    let z = 0.019_333_9 * r + 0.119_192_0 * g + 0.950_304_1 * b;
    let (fx, fy, fz) = (f(x / WHITE[0]), f(y / WHITE[1]), f(z / WHITE[2]));
    Lab {
        l: 116.0 * fy - 16.0,
        a: 500.0 * (fx - fy),
        b: 200.0 * (fy - fz),
    }
}

/// The mean colour of the pixels of a region `x0..x1` by `y0..y1` of an interleaved RGB picture of `width`.
#[must_use]
pub fn mean_lab(data: &[u16], width: usize, region: (usize, usize, usize, usize)) -> Lab {
    let (x0, y0, x1, y1) = region;
    let (mut l, mut a, mut b, mut n) = (0.0, 0.0, 0.0, 0.0);
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * width + x) * 3;
            let c = srgb16_to_lab([data[i], data[i + 1], data[i + 2]]);
            l += c.l;
            a += c.a;
            b += c.b;
            n += 1.0;
        }
    }
    Lab {
        l: l / n,
        a: a / n,
        b: b / n,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_black_and_grey_have_the_known_lab() {
        let w = srgb16_to_lab([65535; 3]);
        assert!(
            (w.l - 100.0).abs() < 0.01 && w.a.abs() < 0.02 && w.b.abs() < 0.02,
            "{w:?}"
        );
        let k = srgb16_to_lab([0; 3]);
        assert!(k.l.abs() < 1e-9 && k.a.abs() < 1e-9);
        // sRGB 50 % (code 32768 of 65535) is L* 53.39.
        let g = srgb16_to_lab([32768; 3]);
        assert!((g.l - 53.39).abs() < 0.05 && g.chroma() < 0.02, "{g:?}");
    }

    #[test]
    fn srgb_red_is_the_known_lab() {
        let r = srgb16_to_lab([65535, 0, 0]);
        assert!(
            (r.l - 53.24).abs() < 0.05 && (r.a - 80.09).abs() < 0.1 && (r.b - 67.20).abs() < 0.1,
            "{r:?}"
        );
        assert!((r.hue() - 40.0).abs() < 0.1);
    }

    #[test]
    fn the_mean_is_taken_over_the_region_only() {
        // 2 x 1 picture: black, white. The region of the second pixel is white.
        let data = [0, 0, 0, 65535, 65535, 65535];
        assert!((mean_lab(&data, 2, (1, 0, 2, 1)).l - 100.0).abs() < 0.01);
        assert!((mean_lab(&data, 2, (0, 0, 2, 1)).l - 50.0).abs() < 0.01);
    }
}
