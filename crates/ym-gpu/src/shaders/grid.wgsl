// The pixel grid of R9 on the device: `DefaultScale` and the staggered layouts of a DNG
// (`docs/38-dng-input.md` sections 6.4 and 31). Shared by `lens.wgsl` and `warp.wgsl`, which define
// `tap(plane, x, y)` (the source sample with the edge replicated) and carry a `GridU` in their uniform.
//
// The GPU port of `cpu::grid` and of `cpu::resample::resample_lens`:
//
//   * the position of output pixel `x` in stored pixels from the crop's origin is `(2 x + 1) den /
//     (2 num)`; the kernel forms its integer part (`bx`) and remainder (`frx`) from exact integers, so
//     no float holds a position of the order of the frame size and a tile has the frame's positions;
//   * a staggered layout weighs each of the 4 x 4 taps by the photosite's own position (the
//     Barry-Goldman form of the Catmull-Rom spline through the taps' positions, which is the uniform
//     Catmull-Rom spline when the positions are uniform).

struct GridU {
    scale: vec4<i32>,   // den x, num x, den y, num y of DefaultScale (scale = num / den)
    first: vec4<i32>,   // absolute column and row of the tile's first output pixel; crop x and y
    src0: vec4<i32>,    // the source image's origin in the frame (x, y); 2 crop x + 1 - width, 2 crop y + 1 - height
    par: vec4<i32>,     // parity of the source's first column and row, form (0 rows first, 1 columns first), flags (bit 0 grid, bit 1 staggered)
    sh: vec4<f32>,      // offsets of the odd rows (x, y) and of the odd columns (x, y)
    mean: vec4<f32>,    // the mean offset of a binned frame, subtracted from the source position
};

fn grid_on(g: GridU) -> bool {
    return (g.par.w & 1) != 0;
}

fn grid_staggered(g: GridU) -> bool {
    return (g.par.w & 2) != 0;
}

// The position of output pixel `a` (absolute index) on an axis, as the integer part of `position -
// 0.5` and the fraction of a pixel: (bx, fr).
fn axis_base(a: i32, den: i32, num: i32) -> vec2<f32> {
    let n = (2 * a + 1) * den - num;
    let m = 2 * num;
    var q = n / m;
    var r = n - q * m;
    if (r < 0) {
        q = q - 1;
        r = r + m;
    }
    return vec2<f32>(f32(q), f32(r) / f32(m));
}

fn axis_base_int(a: i32, den: i32, num: i32) -> i32 {
    let n = (2 * a + 1) * den - num;
    let m = 2 * num;
    var q = n / m;
    let r = n - q * m;
    if (r < 0) {
        q = q - 1;
    }
    return q;
}

fn par_of(i: i32, o: i32) -> f32 {
    return f32((i + o) & 1);
}

// The Catmull-Rom weights for the nodes `t` (increasing) at the position `x` in [t.y, t.z].
fn node_weights(t: vec4<f32>, x: f32) -> vec4<f32> {
    let a1 = (t.y - x) / (t.y - t.x);
    let a2 = (t.z - x) / (t.z - t.y);
    let a3 = (t.w - x) / (t.w - t.z);
    let b1 = (t.z - x) / (t.z - t.x);
    let b2 = (t.w - x) / (t.w - t.y);
    let c1 = (t.z - x) / (t.z - t.y);
    let l1 = vec4<f32>(a1, 1.0 - a1, 0.0, 0.0);
    let l2 = vec4<f32>(0.0, a2, 1.0 - a2, 0.0);
    let l3 = vec4<f32>(0.0, 0.0, a3, 1.0 - a3);
    let m1 = b1 * l1 + (1.0 - b1) * l2;
    let m2 = b2 * l2 + (1.0 - b2) * l3;
    return c1 * m1 + (1.0 - c1) * m2;
}

struct AxisW {
    m0: i32,
    w: vec4<f32>,
};

// The taps and weights of one axis: the node of the pixel `m` away from the base pixel is `m + a + b *
// parity`, and `e` is the position's offset from the base pixel's centre, in [0, 1).
fn axis_weights(e: f32, a: f32, b: f32, base: i32, o: i32) -> AxisW {
    var m1 = 1;
    loop {
        if (m1 <= -2) {
            break;
        }
        let n = f32(m1) + a + b * par_of(base + m1, o);
        if (n <= e) {
            break;
        }
        m1 = m1 - 1;
    }
    let t = vec4<f32>(
        f32(m1 - 1) + a + b * par_of(base + m1 - 1, o),
        f32(m1) + a + b * par_of(base + m1, o),
        f32(m1 + 1) + a + b * par_of(base + m1 + 1, o),
        f32(m1 + 2) + a + b * par_of(base + m1 + 2, o),
    );
    return AxisW(m1 - 1, node_weights(t, e));
}

// The staggered sample of plane `plane` at the pixel (ix, iy) plus the offset (ex, ey) of the position
// from its centre (`cpu::grid::sample_staggered`).
fn sample_stagger(plane: u32, ix: i32, iy: i32, ex: f32, ey: f32, g: GridU) -> f32 {
    let fx = floor(ex);
    let fy = floor(ey);
    let bx = ix + i32(fx);
    let by = iy + i32(fy);
    let ux = ex - fx;
    let uy = ey - fy;
    var acc = 0.0;
    if (g.par.z == 0) {
        let ay = axis_weights(uy, 0.0, g.sh.y, by, g.par.y);
        for (var k = 0; k < 4; k = k + 1) {
            let r = by + ay.m0 + k;
            let pr = par_of(r, g.par.y);
            let ax = axis_weights(ux, g.sh.x * pr, g.sh.z, bx, g.par.x);
            var row = 0.0;
            for (var l = 0; l < 4; l = l + 1) {
                row = row + ax.w[l] * tap(plane, bx + ax.m0 + l, r);
            }
            acc = acc + ay.w[k] * row;
        }
    } else {
        let ax = axis_weights(ux, 0.0, g.sh.z, bx, g.par.x);
        for (var l = 0; l < 4; l = l + 1) {
            let c = bx + ax.m0 + l;
            let pc = par_of(c, g.par.x);
            let ay = axis_weights(uy, g.sh.w * pc, g.sh.y, by, g.par.y);
            var col = 0.0;
            for (var k = 0; k < 4; k = k + 1) {
                col = col + ay.w[k] * tap(plane, c, by + ay.m0 + k);
            }
            acc = acc + ax.w[l] * col;
        }
    }
    return acc;
}
