// R9 for a DNG's lens warp (`WarpRectilinear`, `WarpRectilinear2`, `WarpFisheye` of OpcodeList3,
// `docs/38-dng-input.md` section 8): the GPU port of `cpu::resample::resample_lens` for a geometry
// from `LensGeometry::from_warp`. One Catmull-Rom resample per colour plane from the output pixel to
// the source position the warp gives, edge pixels replicated.
//
//   d = (position in the list's image - centre) / max_dist,  r = |d|
//   rectilinear: source = position + max_dist * (d (f(r) - 1) + t)
//   fisheye:     source = position + max_dist * d (atan(r) g(atan(r)) / r - 1)
//
// Positions are kept small: the host gives the offset of the position of pixel `i` from the centre as
// `i * scale + c` (one rounding of an f64 for `c`), the kernel forms the displacement
// `src - dst` from the factors minus one (`k0 - 1` is formed by the host), so no float holds a
// position of the order of the frame size and the sampling needs the displacement only.
//
// Bindings: 0 uniform, 1 the source planes, 2 the output planes.

struct WarpU {
    zero: vec4<u32>,   // always +0.0 bits
    src: vec4<u32>,    // source width, height, row stride, plane length
    out: vec4<i32>,    // source column and row of the first output pixel, output width, height
    dst: vec4<u32>,    // output row stride, plane length, 0, 0
    mode: vec4<u32>,   // fisheye (1) or rectilinear (0), reciprocal (1), 0, 0
    geo: vec4<f32>,    // x and y offsets of position `i * scale` from the centre (full resolution), 1 / max_dist, max_dist
    grid: vec4<f32>,   // source pixels per grid pixel, its reciprocal, the grid column and row of the first output pixel (exact integers)
    par: array<vec4<f32>, 15>,   // per colour: radial 0..3 (k0 - 1), 4..7, 8..11, 12..14 + 0, then t0, t1, valid min, valid max
    g: GridU,          // DefaultScale and the staggered layout (grid.wgsl); off for every other file
};

@group(0) @binding(0) var<uniform> pu: WarpU;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

fn cr_weights(t: f32) -> vec4<f32> {
    let t2 = opaque(t * t);
    let t3 = opaque(t2 * t);
    let w0 = opaque(opaque(opaque(-0.5 * t3) + t2) - opaque(0.5 * t));
    let w1 = opaque(opaque(opaque(1.5 * t3) - opaque(2.5 * t2)) + 1.0);
    let w2 = opaque(opaque(opaque(-1.5 * t3) + opaque(2.0 * t2)) + opaque(0.5 * t));
    let w3 = opaque(opaque(0.5 * t3) - opaque(0.5 * t2));
    return vec4<f32>(w0, w1, w2, w3);
}

fn tap(plane: u32, x: i32, y: i32) -> f32 {
    let cx = u32(clamp(x, 0, i32(pu.src.x) - 1));
    let cy = u32(clamp(y, 0, i32(pu.src.y) - 1));
    return src[plane * pu.src.w + cy * pu.src.z + cx];
}

fn sample(plane: u32, ix: i32, iy: i32, ex: f32, ey: f32) -> f32 {
    let fx = floor(ex);
    let fy = floor(ey);
    let wx = cr_weights(ex - fx);
    let wy = cr_weights(ey - fy);
    let i0 = ix + i32(fx);
    let j0 = iy + i32(fy);
    var acc = 0.0;
    for (var k = 0; k < 4; k = k + 1) {
        let b = j0 - 1 + k;
        let p0 = opaque(wx.x * tap(plane, i0 - 1, b));
        let p1 = opaque(wx.y * tap(plane, i0, b));
        let p2 = opaque(wx.z * tap(plane, i0 + 1, b));
        let p3 = opaque(wx.w * tap(plane, i0 + 2, b));
        let row = opaque(opaque(opaque(p0 + p1) + p2) + p3);
        acc = opaque(acc + opaque(wy[k] * row));
    }
    return acc;
}

fn radial(c: u32, i: u32) -> f32 {
    return pu.par[c * 5u + (i >> 2u)][i & 3u];
}

// The displacement (source - destination) of colour `c` for the pixel at the continuous grid index
// (cx, cy) (the pixel's own index with a scaled output's fraction), in pixels of the grid.
fn displacement(c: u32, cx: f32, cy: f32) -> vec2<f32> {
    // One rounding per pixel whatever the tile: an exact integer times the scale, plus a constant.
    let px = cx * pu.grid.x + pu.geo.x;
    let py = cy * pu.grid.x + pu.geo.y;
    let dx = px * pu.geo.z;
    let dy = py * pu.geo.z;
    let r2 = dx * dx + dy * dy;
    let r = sqrt(r2);
    let extra = pu.par[c * 5u + 4u];
    var ox = 0.0;
    var oy = 0.0;
    if (pu.mode.x == 0u) {
        let rc = clamp(min(r, 1.0), extra.z, extra.w);
        var f1 = radial(c, 14u);
        for (var i = 13; i >= 0; i = i - 1) {
            let k = radial(c, u32(i));
            f1 = k + rc * f1;
        }
        // The Horner sum above ran the powers 1..14 with k0 - 1 as the constant term: f(r) - 1.
        if (pu.mode.y != 0u) {
            f1 = -f1 / (1.0 + f1);
        }
        ox = dx * f1 + 2.0 * extra.x * dx * dy + extra.y * (r2 + 2.0 * dx * dx);
        oy = dy * f1 + 2.0 * extra.y * dx * dy + extra.x * (r2 + 2.0 * dy * dy);
    } else {
        var ratio1 = radial(c, 0u);
        if (r > 1e-6) {
            let a = atan(r);
            let a2 = a * a;
            let poly = a * (radial(c, 0u) + 1.0 + a2 * (radial(c, 1u) + a2 * (radial(c, 2u) + a2 * radial(c, 3u))));
            ratio1 = (poly - r) / r;
        }
        ox = dx * ratio1;
        oy = dy * ratio1;
    }
    let s = pu.geo.w * pu.grid.y;
    return vec2<f32>(ox * s, oy * s);
}

fn warp_main(gid: vec3<u32>) {
    if (i32(gid.x) >= pu.out.z || i32(gid.y) >= pu.out.w) {
        return;
    }
    let o = gid.y * pu.dst.x + gid.x;
    if (!grid_on(pu.g)) {
        let ix = pu.out.x + i32(gid.x);
        let iy = pu.out.y + i32(gid.y);
        for (var c = 0u; c < 3u; c = c + 1u) {
            let e = displacement(c, pu.grid.z + f32(gid.x), pu.grid.w + f32(gid.y));
            dst[c * pu.dst.y + o] = sample(c, ix, iy, e.x, e.y);
        }
        return;
    }
    // The output pixel's position in stored pixels: an exact integer and a remainder per axis.
    let ax = pu.g.first.x + i32(gid.x);
    let ay = pu.g.first.y + i32(gid.y);
    let bx = axis_base(ax, pu.g.scale.x, pu.g.scale.y);
    let by = axis_base(ay, pu.g.scale.z, pu.g.scale.w);
    let ix = pu.g.first.z - pu.g.src0.x + i32(bx.x);
    let iy = pu.g.first.w - pu.g.src0.y + i32(by.x);
    let cx = f32(pu.g.first.z + i32(bx.x)) + bx.y;
    let cy = f32(pu.g.first.w + i32(by.x)) + by.y;
    for (var c = 0u; c < 3u; c = c + 1u) {
        let e = displacement(c, cx, cy);
        let ex = bx.y + e.x - pu.g.mean.x;
        let ey = by.y + e.y - pu.g.mean.y;
        var v: f32;
        if (grid_staggered(pu.g)) {
            v = sample_stagger(c, ix, iy, ex, ey, pu.g);
        } else {
            v = sample(c, ix, iy, ex, ey);
        }
        dst[c * pu.dst.y + o] = v;
    }
}
