// A DNG's value opcodes on the device (`docs/38-dng-input.md` sections 8.1 and 28): the GPU port of
// `cpu::opcode::OpcodeStage`. One thread per pixel runs the ordered list of opcodes on every plane
// of the image (a mosaic has one plane, the demosaiced image three).
//
// The values are first multiplied by the reciprocal of the R4 gain of their colour and multiplied by
// the gain again at the end (`gp` and `ip`, per position of the mosaic's 2 by 2 pattern, or per
// plane), so the opcodes act on the file's own values. That is R2's rule for the mosaic after
// R4 and R6b's for the demosaiced image.
//
// Bindings: 0 uniform, 1 the source planes, 2 the output planes, 3 the opcode words.
//
// An opcode is 20 words: kind; top, left, bottom, right, plane, planes, row pitch, column pitch;
// the offset of its data in the words, the data count; nine parameters (f32 bits, or counts).
//   0 DeltaPerRow, 1 DeltaPerColumn, 2 ScalePerRow, 3 ScalePerColumn: data = f32 per touched row/column
//   4 MapTable: data = u32 entries;  5 MapPolynomial: data = f32 coefficients, lowest power first
//   6 GainMap: params = points down, points across, map planes, spacing down, spacing across, origin
//     down, origin across, points down used (1 or n), points across used; data = f32 gains
//   7 FixVignetteRadial: params = k0 .. k4, centre x, centre y (pixels), 1 / max_dist^2

struct StageU {
    zero: vec4<u32>,   // always +0.0 bits
    dim: vec4<u32>,    // width, height, row stride, plane length
    org: vec4<i32>,    // column and row of the first pixel in the list's image, planes, wrap (0 none, 1 mosaic, 2 planes)
    frame: vec4<u32>,  // column and row of the first pixel in the frame, number of opcodes, 0
    space: vec4<f32>,  // width and height of the list's image, delta unit, 0
    gp: vec4<f32>,     // the R4 gains
    ip: vec4<f32>,     // their reciprocals
};

@group(0) @binding(0) var<uniform> pu: StageU;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> ops: array<u32>;

fn wf(i: u32) -> f32 {
    return bitcast<f32>(ops[i]);
}

fn hits(h: u32, row: u32, col: u32, plane: u32) -> bool {
    let top = ops[h + 1u];
    let left = ops[h + 2u];
    let pr = ops[h + 7u];
    let pc = ops[h + 8u];
    return row >= top && row < ops[h + 3u] && col >= left && col < ops[h + 4u]
        && plane >= ops[h + 5u] && plane < ops[h + 5u] + ops[h + 6u]
        && pr > 0u && pc > 0u && (row - top) % pr == 0u && (col - left) % pc == 0u;
}

fn gain_at(base: u32, i: u32) -> f32 {
    return wf(base + i);
}

fn map_gain(h: u32, col: u32, row: u32, plane: u32) -> f32 {
    let pv = ops[h + 11u];
    let ph = ops[h + 12u];
    let mpl = ops[h + 13u];
    let nv = ops[h + 19u];
    let nh = ops[h + 20u];
    let sv = wf(h + 14u);
    let sh = wf(h + 15u);
    let ov = wf(h + 16u);
    let oh = wf(h + 17u);
    let base = ops[h + 9u];
    let mp = min(plane - ops[h + 5u], mpl - 1u);
    let u = (f32(col) + 0.5) / pu.space.x;
    let v = (f32(row) + 0.5) / pu.space.y;
    var h0 = 0u;
    var h1 = 0u;
    var fh = 0.0;
    if (nh > 1u) {
        let t = clamp((u - oh) / sh, 0.0, f32(nh - 1u));
        h0 = min(u32(floor(t)), nh - 2u);
        h1 = h0 + 1u;
        fh = t - f32(h0);
    }
    var v0 = 0u;
    var v1 = 0u;
    var fv = 0.0;
    if (nv > 1u) {
        let t = clamp((v - ov) / sv, 0.0, f32(nv - 1u));
        v0 = min(u32(floor(t)), nv - 2u);
        v1 = v0 + 1u;
        fv = t - f32(v0);
    }
    let a = gain_at(base, (v0 * ph + h0) * mpl + mp);
    let b = gain_at(base, (v0 * ph + h1) * mpl + mp);
    let c = gain_at(base, (v1 * ph + h0) * mpl + mp);
    let d = gain_at(base, (v1 * ph + h1) * mpl + mp);
    let top = a + (b - a) * fh;
    let bottom = c + (d - c) * fh;
    return top + (bottom - top) * fv;
}

fn run_op(h: u32, v_in: f32, row: u32, col: u32, plane: u32) -> f32 {
    var v = v_in;
    let kind = ops[h];
    let base = ops[h + 9u];
    let count = ops[h + 10u];
    if (kind == 7u) {
        let dx = f32(col) + 0.5 - wf(h + 16u);
        let dy = f32(row) + 0.5 - wf(h + 17u);
        let r2 = (dx * dx + dy * dy) * wf(h + 18u);
        let g = 1.0 + r2 * (wf(h + 11u) + r2 * (wf(h + 12u) + r2 * (wf(h + 13u) + r2 * (wf(h + 14u) + r2 * wf(h + 15u)))));
        return opaque(v * g);
    }
    if (!hits(h, row, col, plane)) {
        return v;
    }
    if (kind == 0u) {
        let i = (row - ops[h + 1u]) / ops[h + 7u];
        if (i < count) {
            v = v + opaque(wf(base + i) * pu.space.z);
        }
    } else if (kind == 1u) {
        let i = (col - ops[h + 2u]) / ops[h + 8u];
        if (i < count) {
            v = v + opaque(wf(base + i) * pu.space.z);
        }
    } else if (kind == 2u) {
        let i = (row - ops[h + 1u]) / ops[h + 7u];
        if (i < count) {
            v = opaque(v * wf(base + i));
        }
    } else if (kind == 3u) {
        let i = (col - ops[h + 2u]) / ops[h + 8u];
        if (i < count) {
            v = opaque(v * wf(base + i));
        }
    } else if (kind == 4u) {
        if (count > 0u) {
            let code = u32(opaque(clamp(v, 0.0, 1.0) * 65535.0) + 0.5);
            v = f32(ops[base + min(code, count - 1u)]) / 65535.0;
        }
    } else if (kind == 5u) {
        let x = clamp(v, 0.0, 1.0);
        var y = 0.0;
        for (var k = count; k > 0u; k = k - 1u) {
            y = y * x + wf(base + k - 1u);
        }
        v = clamp(y, 0.0, 1.0);
    } else if (kind == 6u) {
        v = opaque(v * map_gain(h, col, row, plane));
    }
    return v;
}

fn stage_main(gid: vec3<u32>) {
    if (gid.x >= pu.dim.x || gid.y >= pu.dim.y) {
        return;
    }
    let col = u32(pu.org.x + i32(gid.x));
    let row = u32(pu.org.y + i32(gid.y));
    let o = gid.y * pu.dim.z + gid.x;
    let par = ((pu.frame.y + gid.y) & 1u) * 2u + ((pu.frame.x + gid.x) & 1u);
    for (var p = 0u; p < u32(pu.org.z); p = p + 1u) {
        var gi = p;
        if (pu.org.w == 1) {
            gi = par;
        }
        var g = 1.0;
        var ig = 1.0;
        if (pu.org.w != 0) {
            g = pu.gp[gi];
            ig = pu.ip[gi];
        }
        var v = opaque(src[p * pu.dim.w + o] * ig);
        for (var i = 0u; i < pu.frame.z; i = i + 1u) {
            v = run_op(i * 21u, v, row, col, p);
        }
        dst[p * pu.dim.w + o] = opaque(v * g);
    }
}
