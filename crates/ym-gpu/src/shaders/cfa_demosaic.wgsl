// Method G, the generic linear demosaic (docs/38-dng-input.md section 6.4): every output plane at a
// photosite is a sum of the mosaic's samples over a (2R + 1) x (2R + 1) window with the taps of the
// photosite's phase in the repeat. The CPU twin is ym_gpu::cpu::cfa_demosaic::cfa_demosaic: the same
// table of taps, the same row-major order, the same fold of a window that leaves the frame.
//
// Bindings: 0 uniform, 1 the normalised mosaic (one plane), 2 the taps [phase][out][tap],
// 3 the output (three planes).

struct CfaU {
    src: vec4<u32>,    // the mosaic's row stride, width, height, the window radius R
    frame: vec4<u32>,  // the mosaic's first column and row in the frame, the frame's width and height
    core: vec4<u32>,   // the output rectangle in the mosaic's pixels: x, y, width, height
    rep: vec4<u32>,    // the repeat's rows and columns, the output's row stride and plane length
};

@group(0) @binding(0) var<uniform> pu: CfaU;
@group(0) @binding(1) var<storage, read> mosaic: array<f32>;
@group(0) @binding(2) var<storage, read> taps: array<f32>;
@group(0) @binding(3) var<storage, read_write> outp: array<f32>;

// ym_gpu::cpu::cfa_demosaic::fold_index: the index mirrored into 0..n, then moved to the nearest
// index of the same phase (i mod period) so that the tap reads the colour the filter was made for.
fn fold_index(i: i32, n: i32, period: i32) -> i32 {
    if (i >= 0 && i < n) {
        return i;
    }
    let j = mirror_idx(i, n);
    if (period <= 1 || n < 2 * period) {
        return j;
    }
    let r = ((i - j) % period + period) % period;
    if (r == 0) {
        return j;
    }
    let up = j + r;
    if (up < n) {
        return up;
    }
    return up - period;
}

fn cfa_main(gid: vec3<u32>) {
    if (gid.x >= pu.core.z || gid.y >= pu.core.w) {
        return;
    }
    let radius = i32(pu.src.w);
    let side = 2 * radius + 1;
    let width = i32(pu.src.y);
    let height = i32(pu.src.z);
    let rows = i32(pu.rep.x);
    let cols = i32(pu.rep.y);
    let x = i32(pu.core.x + gid.x);
    let y = i32(pu.core.y + gid.y);
    let fx = i32(pu.frame.x) + x;
    let fy = i32(pu.frame.y) + y;
    let fw = i32(pu.frame.z);
    let fh = i32(pu.frame.w);
    let phase = (fy % rows) * cols + (fx % cols);
    let n = side * side;
    let base = u32(phase * 3 * n);
    let n_u = u32(n);
    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var t = 0u;
    for (var ty = 0; ty < side; ty = ty + 1) {
        let yy = clamp(fold_index(fy + ty - radius, fh, rows) - i32(pu.frame.y), 0, height - 1);
        let line = u32(yy) * pu.src.x;
        for (var tx = 0; tx < side; tx = tx + 1) {
            let xx = clamp(fold_index(fx + tx - radius, fw, cols) - i32(pu.frame.x), 0, width - 1);
            let v = mosaic[line + u32(xx)];
            acc0 = acc0 + taps[base + t] * v;
            acc1 = acc1 + taps[base + n_u + t] * v;
            acc2 = acc2 + taps[base + 2u * n_u + t] * v;
            t = t + 1u;
        }
    }
    let at = gid.y * pu.rep.z + gid.x;
    outp[at] = acc0;
    outp[pu.rep.w + at] = acc1;
    outp[2u * pu.rep.w + at] = acc2;
}
