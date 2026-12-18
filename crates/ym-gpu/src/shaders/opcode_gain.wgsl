// R3's stage for a DNG's own vignetting (`GainMap` and `FixVignetteRadial` of OpcodeList2,
// `docs/38-dng-input.md` section 8.1): the GPU port of `cpu::opcode::OpcodeStage` for a stage that
// holds those two opcodes. Every sample is multiplied by
//
//   map gain (bilinear, held at the end points, at ((col + 0.5) / width, (row + 0.5) / height) of the
//   image the list acts on) * (1 + k0 r^2 + k1 r^4 + ... + k4 r^10)
//
// with r the distance from `centre * size` to the pixel centre over the distance to the farthest
// corner. The planes of the image are the opcode's planes (a mosaic has one).
//
// Bindings: 0 uniform, 1 the source planes, 2 the output planes.

struct GainU {
    zero: vec4<u32>,   // always +0.0 bits
    dim: vec4<u32>,    // width, height, row stride, plane length
    org: vec4<i32>,    // column and row of the first pixel in the list's image, planes, 0
    space: vec4<f32>,  // width and height of the list's image, 0, 0
    vig: vec4<f32>,    // k0 .. k3
    vig2: vec4<f32>,   // k4, centre x, centre y (in pixels), 1 / max_dist^2
    map: vec4<u32>,    // points down, points across, map planes, the map is on (1)
    mapf: vec4<f32>,   // spacing down, spacing across, origin down, origin across
    area: array<vec4<u32>, 2>,   // top, left, bottom, right; plane, planes, row pitch, column pitch
    flags: vec4<u32>,  // the vignette is on (1)
    gains: array<vec4<f32>, 192>,
};

@group(0) @binding(0) var<uniform> pu: GainU;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

fn gain_at(i: u32) -> f32 {
    return pu.gains[i >> 2u][i & 3u];
}

fn map_gain(col: u32, row: u32, plane: u32) -> f32 {
    let mp = min(plane - pu.area[1].x, pu.map.z - 1u);
    let u = (f32(col) + 0.5) / pu.space.x;
    let v = (f32(row) + 0.5) / pu.space.y;
    var h0 = 0u;
    var h1 = 0u;
    var fh = 0.0;
    if (pu.map.y > 1u) {
        let t = clamp((u - pu.mapf.w) / pu.mapf.y, 0.0, f32(pu.map.y - 1u));
        h0 = min(u32(floor(t)), pu.map.y - 2u);
        h1 = h0 + 1u;
        fh = t - f32(h0);
    }
    var v0 = 0u;
    var v1 = 0u;
    var fv = 0.0;
    if (pu.map.x > 1u) {
        let t = clamp((v - pu.mapf.z) / pu.mapf.x, 0.0, f32(pu.map.x - 1u));
        v0 = min(u32(floor(t)), pu.map.x - 2u);
        v1 = v0 + 1u;
        fv = t - f32(v0);
    }
    let n = pu.map.y * pu.map.z;
    let a = gain_at(v0 * n + h0 * pu.map.z + mp);
    let b = gain_at(v0 * n + h1 * pu.map.z + mp);
    let c = gain_at(v1 * n + h0 * pu.map.z + mp);
    let d = gain_at(v1 * n + h1 * pu.map.z + mp);
    let top = a + (b - a) * fh;
    let bottom = c + (d - c) * fh;
    return top + (bottom - top) * fv;
}

fn gain_main(gid: vec3<u32>) {
    if (gid.x >= pu.dim.x || gid.y >= pu.dim.y) {
        return;
    }
    let col = u32(pu.org.x + i32(gid.x));
    let row = u32(pu.org.y + i32(gid.y));
    var vig = 1.0;
    if (pu.flags.x != 0u) {
        let dx = f32(col) + 0.5 - pu.vig2.y;
        let dy = f32(row) + 0.5 - pu.vig2.z;
        let r2 = (dx * dx + dy * dy) * pu.vig2.w;
        vig = 1.0 + r2 * (pu.vig.x + r2 * (pu.vig.y + r2 * (pu.vig.z + r2 * (pu.vig.w + r2 * pu.vig2.x))));
    }
    let o = gid.y * pu.dim.z + gid.x;
    for (var p = 0u; p < u32(pu.org.z); p = p + 1u) {
        var g = vig;
        let in_area = row >= pu.area[0].x && row < pu.area[0].z && col >= pu.area[0].y && col < pu.area[0].w
            && p >= pu.area[1].x && p < pu.area[1].x + pu.area[1].y
            && (row - pu.area[0].x) % pu.area[1].z == 0u && (col - pu.area[0].y) % pu.area[1].w == 0u;
        if (pu.map.w != 0u && in_area) {
            g = g * map_gain(col, row, p);
        }
        dst[p * pu.dim.w + o] = src[p * pu.dim.w + o] * g;
    }
}
