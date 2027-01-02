// The positions of a grid under a perspective correction (docs/40 section 2.4): the map from output to buffer
// positions is projective, not a sum of a column's and a row's part. About any point u0 it is again projective,
//
//     p(u0 + d) = p0 + J d / (1 + g . d)
//
// exactly. The host gives p0 (an integer and a fraction), J and g in f64 for one point of every block of
// su.bk.w x su.bk.w absolute output pixels (32, halved while the grid shrinks the photo:
// `SamplerGrid::perspective_block_px`), and the kernel adds a displacement of some tens of
// pixels to p0 in f32, so no f32 value of order 1e4 occurs (D4). A block's entry depends on the grid and the
// block alone, and d on the absolute position alone, so a tile and the whole frame give a pixel the same bits (D5).

struct Block {
    i: vec2<i32>,       // p0, integer part, less the source window's origin
    f: vec2<f32>,       // its fraction
    j: vec4<f32>,       // J, row-major
    g: vec2<f32>,
    c: vec2<f32>,       // u0 less the block's first output position, a multiple of 1/8
};

@group(0) @binding(2) var<storage, read> blocks: array<Block>;

// The position, without the bend, of sub-sample (i, j) of `taps` a side of the window's pixel (x, y).
fn base_pos(x: u32, y: u32, i: u32, j: u32, taps: u32) -> Pos {
    let at = su.bk.xy + vec2<u32>(x, y);
    let b = blocks[(at.y / su.bk.w) * su.bk.z + at.x / su.bk.w];
    let sub = (vec2<f32>(f32(i), f32(j)) + 0.5) / f32(taps);
    let d = (vec2<f32>(at % vec2<u32>(su.bk.w)) - b.c) + sub;
    let w = 1.0 + (b.g.x * d.x + b.g.y * d.y);
    let q = vec2<f32>(b.j.x * d.x + b.j.y * d.y, b.j.z * d.x + b.j.w * d.y) / w;
    let moved = b.f + q;
    let fl = floor(moved);
    return Pos(b.i + vec2<i32>(fl), moved - fl);
}

// The filter widened where the correction shrinks the photo (docs/40 section 2.6), the CPU's `widening_of` and
// `sample_widened` operation by operation in f32. The Jacobian of p0 + J d / (1 + g . d) at d is
// (J - q x g) / (1 + g . d) with q the displacement; a row of it over the zoom is how much wider than the filter
// without a correction this axis takes it, held to 1..3 (`WIDEN_MAX`).
fn widening(x: u32, y: u32) -> vec2<f32> {
    let at = su.bk.xy + vec2<u32>(x, y);
    let b = blocks[(at.y / su.bk.w) * su.bk.z + at.x / su.bk.w];
    let d = (vec2<f32>(at % vec2<u32>(su.bk.w)) - b.c) + vec2<f32>(0.5);
    let w = 1.0 + (b.g.x * d.x + b.g.y * d.y);
    let q = vec2<f32>(b.j.x * d.x + b.j.y * d.y, b.j.z * d.x + b.j.w * d.y) / w;
    let row0 = (b.j.xy - q.x * b.g) / w;
    let row1 = (b.j.zw - q.y * b.g) / w;
    let inv_z = bitcast<f32>(su.po.z);
    return clamp(vec2<f32>(length(row0), length(row1)) * inv_z, vec2<f32>(1.0), vec2<f32>(3.0));
}

// The most taps an axis takes: 4 * 3 + 1.
const WIDE_TAPS: u32 = 13u;

struct Axis {
    first: i32,
    count: u32,
    w: array<f32, WIDE_TAPS>,
};

fn cr_kernel(x: f32) -> f32 {
    let d = abs(x);
    if (d < 1.0) {
        return (1.5 * d - 2.5) * d * d + 1.0;
    }
    if (d < 2.0) {
        return ((-0.5 * d + 2.5) * d - 4.0) * d + 2.0;
    }
    return 0.0;
}

// The pixels within `support * r` of the position i + f and their normalised weights: Catmull-Rom (support 2) or
// the tent (1).
fn wide_axis(i: i32, f: f32, r: f32, support: f32) -> Axis {
    let u = f - 0.5;
    let fl = floor(u);
    let t = u - fl;
    let reach = support * r;
    let first = i32(floor(t - reach)) + 1;
    let last = i32(ceil(t + reach)) - 1;
    var a: Axis;
    a.count = min(u32(max(last - first + 1, 1)), WIDE_TAPS);
    a.first = i + i32(fl) + first;
    var sum = 0.0;
    for (var k = 0u; k < a.count; k = k + 1u) {
        let d = (f32(first + i32(k)) - t) / r;
        var v: f32;
        if (support > 1.5) {
            v = cr_kernel(d);
        } else {
            v = max(1.0 - abs(d), 0.0);
        }
        a.w[k] = v;
        sum = sum + v;
    }
    for (var k = 0u; k < a.count; k = k + 1u) {
        a.w[k] = a.w[k] / sum;
    }
    return a;
}

fn sample_wide(pi: vec2<i32>, pf: vec2<f32>, r: vec2<f32>, support: f32) -> vec3<f32> {
    var ax = wide_axis(pi.x, pf.x, r.x, support);
    var ay = wide_axis(pi.y, pf.y, r.y, support);
    var acc = vec3<f32>(0.0);
    for (var k = 0u; k < ay.count; k = k + 1u) {
        let yy = ay.first + i32(k);
        var row = vec3<f32>(0.0);
        for (var i = 0u; i < ax.count; i = i + 1u) {
            let xx = ax.first + i32(i);
            row = row + ax.w[i] * vec3<f32>(px(0u, xx, yy), px(1u, xx, yy), px(2u, xx, yy));
        }
        acc = acc + ay.w[k] * row;
    }
    return acc;
}

fn take_cr(pi: vec2<i32>, pf: vec2<f32>, r: vec2<f32>) -> vec3<f32> {
    if (r.x > 1.0 || r.y > 1.0) {
        return sample_wide(pi, pf, r, 2.0);
    }
    return vec3<f32>(sample_cr(0u, pi, pf), sample_cr(1u, pi, pf), sample_cr(2u, pi, pf));
}

fn take_bil(pi: vec2<i32>, pf: vec2<f32>, r: vec2<f32>) -> vec3<f32> {
    if (r.x > 1.0 || r.y > 1.0) {
        return sample_wide(pi, pf, r, 1.0);
    }
    return vec3<f32>(sample_bil(0u, pi, pf), sample_bil(1u, pi, pf), sample_bil(2u, pi, pf));
}
