// Show spots (docs/37-object-removal.md section 2.6): the local contrast of a LogC4 picture's luma, stretched so that dust and marks
// stand out, written as grey RGBA8. `ym_color::spots` is the reference.
//
//   Y     = logc4_encode(dot(Y_AWG4, logc4_decode3(rgb)))        the picture's LogC4 luma code
//   shown = clamp(0.5 + (Y - G(Y)) / (2 T), 0, 1)                G the Gaussian normalised over the pixels that exist
//
// Three ops of one entry point (the uniform's `op`), over a scratch of four planes (Y, weight, rows of Y, rows of weight):
//   0  luma    every pixel of the frame: Y and the weight (1 inside the photo, 0 for the letterbox plane or a value that is not finite)
//   1  rows    the core's columns, the rows from `ry0` to `ry1`: the Gaussian-weighted sums along the row, taps in ascending order
//   2  cols    the core's pixels: the sums down the column, the high-pass, the grey, one RGBA8 word each (the paper where the pixel is outside)
//
// Bindings: 0 uniform, 1 the picture (planes 0 to 2 the LogC4 triple, plane 3 the letterbox flag when `misc.z` is 1), 2 the scratch,
// 3 the kernel's weights g[0..=R], 4 the RGBA8 words of the core.

struct SpotsU {
    img: vec4<u32>,   // picture: row stride, plane length, width, height
    core: vec4<u32>,  // the shown pixels: column, row, width, height
    rows: vec4<u32>,  // the rows the vertical pass reads: first, end (exclusive), 0, 0
    misc: vec4<u32>,  // op, radius R, letterbox plane present (0 or 1), the paper's RGBA8 word
    fl: vec4<f32>,    // the Threshold T in codes, 0, 0, 0
};

@group(0) @binding(0) var<uniform> su: SpotsU;
@group(0) @binding(1) var<storage, read> spic: array<f32>;
@group(0) @binding(2) var<storage, read_write> sscr: array<f32>;
@group(0) @binding(3) var<storage, read> sker: array<f32>;
@group(0) @binding(4) var<storage, read_write> sout: array<u32>;

fn spots_finite(x: f32) -> bool {
    return x == x && abs(x) < 3.0e38;
}

// Whether the pixel (x, y) of the frame is inside the photo with a usable value.
fn spots_inside(x: u32, y: u32) -> bool {
    let at = y * su.img.x + x;
    if (su.misc.z != 0u && spic[3u * su.img.y + at] != 0.0) {
        return false;
    }
    return spots_finite(spic[at]) && spots_finite(spic[su.img.y + at]) && spots_finite(spic[2u * su.img.y + at]);
}

fn spots_main(gid: vec3<u32>) {
    let w = su.img.z;
    let h = su.img.w;
    let n = w * h;
    let op = su.misc.x;
    let rad = su.misc.y;
    if (op == 0u) {
        if (gid.x >= w || gid.y >= h) {
            return;
        }
        let at = gid.y * su.img.x + gid.x;
        let o = gid.y * w + gid.x;
        var y = 0.0;
        var a = 0.0;
        if (spots_inside(gid.x, gid.y)) {
            let rgb = vec3<f32>(spic[at], spic[su.img.y + at], spic[2u * su.img.y + at]);
            y = logc4_encode(dot(Y_AWG4, logc4_decode3(rgb)));
            a = 1.0;
        }
        sscr[o] = y;
        sscr[n + o] = a;
        return;
    }
    if (op == 1u) {
        let x = su.core.x + gid.x;
        let y = su.rows.x + gid.y;
        if (gid.x >= su.core.z || y >= su.rows.y) {
            return;
        }
        let lo = max(x, rad) - rad;
        let hi = min(x + rad, w - 1u);
        var sy = 0.0;
        var sa = 0.0;
        for (var xx = lo; xx <= hi; xx = xx + 1u) {
            var d = xx - x;
            if (xx < x) {
                d = x - xx;
            }
            let g = sker[d];
            sy = sy + g * sscr[y * w + xx];
            sa = sa + g * sscr[n + y * w + xx];
        }
        sscr[2u * n + y * w + x] = sy;
        sscr[3u * n + y * w + x] = sa;
        return;
    }
    // op 2
    if (gid.x >= su.core.z || gid.y >= su.core.w) {
        return;
    }
    let x = su.core.x + gid.x;
    let y = su.core.y + gid.y;
    let o = gid.y * su.core.z + gid.x;
    if (!spots_inside(x, y)) {
        sout[o] = su.misc.w;
        return;
    }
    let lo = max(y, rad) - rad;
    let hi = min(y + rad, h - 1u);
    var sy = 0.0;
    var sa = 0.0;
    for (var yy = lo; yy <= hi; yy = yy + 1u) {
        var d = yy - y;
        if (yy < y) {
            d = y - yy;
        }
        let g = sker[d];
        sy = sy + g * sscr[2u * n + yy * w + x];
        sa = sa + g * sscr[3u * n + yy * w + x];
    }
    var shown = 0.5;
    if (sa > 0.0) {
        shown = clamp(0.5 + (sscr[y * w + x] - sy / sa) / (2.0 * su.fl.x), 0.0, 1.0);
    }
    let q = u32(floor(shown * 255.0 + 0.5));
    sout[o] = q | (q << 8u) | (q << 16u) | 0xff000000u;
}
