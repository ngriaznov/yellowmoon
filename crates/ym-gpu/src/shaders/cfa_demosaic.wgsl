// Method G, the generic demosaic (docs/38-dng-input.md section 6.4): every plane of the mosaic at a
// photosite is a sum of the samples over a (2R + 1) x (2R + 1) window with the taps of the
// photosite's phase in the repeat, blended from the filter sets (no direction and four directions)
// in the shares the host measured there. The samples arrive balanced and companded; after the sum
// the curve is undone, the mean it took from noisy samples is returned, the gains are taken out and
// the planes are projected on three. The CPU twin is ym_gpu::cpu::cfa_demosaic::cfa_demosaic: the
// same tables, the same row-major order, the same fold of a window that leaves the frame.
//
// Bindings: 0 uniform, 1 the samples (one plane), 2 the taps [phase][set][tap] of vec4 (one weight
// per output), 3 the output (three planes), 4 the sums of products of taps [phase][set pair][plane]
// of vec4 (one per output), 5 the shares of the four directions per output pixel.

struct CfaU {
    src: vec4<u32>,    // the mosaic's row stride, width, height, the window radius R
    frame: vec4<u32>,  // the mosaic's first column and row in the frame, the frame's width and height
    core: vec4<u32>,   // the output rectangle in the mosaic's pixels: x, y, width, height
    rep: vec4<u32>,    // the repeat's rows and columns, the output's row stride and plane length
    gains: vec4<f32>,  // the gain of each plane
    noise: vec4<f32>,  // shot gain, read variance, the curve's offset, the damping of the correction
    projection: array<vec4<f32>, 3>,
    mode: vec4<u32>,   // x: 1 when the samples are balanced and companded; y: the filter sets
};

@group(0) @binding(0) var<uniform> pu: CfaU;
@group(0) @binding(1) var<storage, read> mosaic: array<f32>;
@group(0) @binding(2) var<storage, read> taps: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outp: array<f32>;
@group(0) @binding(4) var<storage, read> grams: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> shares: array<vec4<f32>>;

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

// ym_gpu::cpu::cfa_demosaic::expand, for one value.
fn expand(y: f32, twice_root: f32) -> f32 {
    if (y >= 0.0) {
        return y * (y + twice_root);
    }
    return y * twice_root;
}

// ym_gpu::cpu::cfa_demosaic::finish: squares[q] holds, per output, the sum of the squared taps on the
// photosites of plane q.
fn finish(acc: vec4<f32>, squares: array<vec4<f32>, 4>) -> vec3<f32> {
    let c = pu.noise.z;
    let twice_root = 2.0 * sqrt(c);
    var u = vec4<f32>(
        expand(acc.x, twice_root),
        expand(acc.y, twice_root),
        expand(acc.z, twice_root),
        expand(acc.w, twice_root),
    );
    let x = max(u, vec4<f32>(0.0));
    let linear = pu.gains * pu.noise.x * x + pu.gains * pu.gains * pu.noise.y;
    let d = x + vec4<f32>(c);
    let variance = linear / (4.0 * d + pu.noise.w * linear / d);
    u = u + variance
        - (squares[0] * variance.x
            + squares[1] * variance.y
            + squares[2] * variance.z
            + squares[3] * variance.w);
    u = u / pu.gains;
    return vec3<f32>(
        dot(pu.projection[0], u),
        dot(pu.projection[1], u),
        dot(pu.projection[2], u),
    );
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
    let n = u32(side * side);
    let sets = pu.mode.y;
    let base = u32(phase) * sets * n;
    var share = vec4<f32>(0.0);
    if (sets > 1u) {
        share = shares[gid.y * pu.core.z + gid.x];
    }
    var part = array<f32, 5>(
        1.0 - (share.x + share.y + share.z + share.w),
        share.x,
        share.y,
        share.z,
        share.w,
    );
    // Each set's sum, then the sums in their shares.
    var sum = array<vec4<f32>, 5>();
    var t = 0u;
    for (var ty = 0; ty < side; ty = ty + 1) {
        let yy = clamp(fold_index(fy + ty - radius, fh, rows) - i32(pu.frame.y), 0, height - 1);
        let line = u32(yy) * pu.src.x;
        for (var tx = 0; tx < side; tx = tx + 1) {
            let xx = clamp(fold_index(fx + tx - radius, fw, cols) - i32(pu.frame.x), 0, width - 1);
            let v = mosaic[line + u32(xx)];
            sum[0] = sum[0] + taps[base + t] * v;
            if (sets > 1u) {
                sum[1] = sum[1] + taps[base + n + t] * v;
                sum[2] = sum[2] + taps[base + 2u * n + t] * v;
                sum[3] = sum[3] + taps[base + 3u * n + t] * v;
                sum[4] = sum[4] + taps[base + 4u * n + t] * v;
            }
            t = t + 1u;
        }
    }
    let acc = sum[0] * part[0] + sum[1] * part[1] + sum[2] * part[2] + sum[3] * part[3]
        + sum[4] * part[4];
    var rgb = acc.xyz;
    if (pu.mode.x != 0u) {
        // The squares of the blended filter's taps: 15 pairs of sets, 4 planes each.
        var squares = array<vec4<f32>, 4>();
        var at = u32(phase) * 60u;
        for (var a = 0; a < 5; a = a + 1) {
            for (var b = a; b < 5; b = b + 1) {
                let both = part[a] * part[b];
                for (var q = 0; q < 4; q = q + 1) {
                    squares[q] = squares[q] + grams[at] * both;
                    at = at + 1u;
                }
            }
        }
        rgb = finish(acc, squares);
    }
    let at = gid.y * pu.rep.z + gid.x;
    outp[at] = rgb.x;
    outp[pu.rep.w + at] = rgb.y;
    outp[2u * pu.rep.w + at] = rgb.z;
}
