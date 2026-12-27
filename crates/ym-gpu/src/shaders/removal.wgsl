// The Object Removal node on the device (docs/37-object-removal.md sections 4 and 7, OR-13).
//
// The CPU reference is `ym_color::removal` (the maths: `reduce`, `render_piece`, the grain) and `ym_color::removal::geo`
// (`analysis_picture`, `render_cluster`): everything here is the same expressions in f32 where the CPU uses f64, in the same
// ANALYSIS pixels (the photo frame at full resolution), and the same order of passes:
//
//    RESAMPLE   the node's input (render pixels, `rm_src`) into the analysis picture `I` over the cluster's window (`rm_pic`), the
//               positions of the gather made on the CPU in f64 and uploaded as an f32 pair plane (a pixel at a whole place is the
//               pixel itself, bit for bit); the output `O` starts as `I`, the composed weight `Wc` as 0.
//    for each piece, in the apply order:
//    RIM        the rim mismatch `delta_k` of each rim sample (a fixed-order sum over its band, capped at two stops);
//    MEMBRANE   `N(u) = sum_k lambda_k delta_k` on the tone grid's nodes (the weights are the CPU's, narrowed to f32);
//    STATS      the grain statistics: the standard deviation of `v - box5(v)` over the rim band and over the base, in three
//               dispatches a list (partial sums per workgroup, a second pass about the mean, the combine), a fixed order whatever the
//               device; then `sigma_c = min(sqrt(max(0, s_t^2 - s_s^2)), 1.5 s_t)`;
//    FILL       per pixel of the piece's box: the weight `w`, the base (the gather of `I` at `p + o`, or the content grid), `delta`
//               (the grid's bilinear), the grain from the integer hash and the blend `O = O + w (f - O)`;
//    CARRY      the output and the weights back to the render's pixels: a bilinear read, or the mean of `n x n` taps over the footprint
//               of a render pixel that spans several analysis pixels, and `F = V + (O - I) / W` where the weight is below 1.
//    NOISE      (tests) the grain's integer sum and unit noise of places.
//    PLACE      a rectangle of a cluster's result into a tile's picture of the node: `F` into the three planes of the picture (binding 3),
//               `W` into the plane of its weight (binding 2), a pixel with no weight left alone (the tile's picture is zero there).
//
// The grain is made of integers (`rm_hash`): the same steps as `ym_color::removal::grain`, so the integer sum is bit for bit the CPU's;
// `z` is one f32 scale of it.
//
// Bindings: 0 the uniform; 1 `rm_src` the node's input image (planar f32, the region assembly or the prefix chain's picture), read;
// 2 `rm_pic` the analysis picture (three planes of the window), read_write; 3 `rm_out` the output `O` (three planes), the composed
// weight (a fourth plane) and, after them, the scratch of the reductions and a render's content grids, read_write; 4 `rm_ints` the
// integer data of the pieces (packed cells, offsets, rim samples and bands), read; 5 `rm_flts` the float data (distances, content
// grids, the membrane's weights, the two position planes), read; 6 `rm_res` the cluster's picture over the render's pixels (planar
// f32: three planes of `F` and the weight), read_write.
//
// Nothing here relies on NaN or infinity: a value is tested on its bits before it is used.

struct RU {
    op: vec4<u32>,                 // x: the op
    i: array<vec4<i32>, 12>,       // the integers of the op, see the slots below
    f: array<vec4<f32>, 2>,
};

@group(0) @binding(0) var<uniform> RM: RU;
@group(0) @binding(1) var<storage, read> rm_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> rm_pic: array<f32>;
@group(0) @binding(3) var<storage, read_write> rm_out: array<f32>;
@group(0) @binding(4) var<storage, read> rm_ints: array<u32>;
@group(0) @binding(5) var<storage, read> rm_flts: array<f32>;
@group(0) @binding(6) var<storage, read_write> rm_res: array<f32>;

// The integer slots (RM.i[n]); a slot is used by the ops that name it.
//   i[0]  the analysis window: x, y, w, h                                              (every op but NOISE)
//   i[1]  RIM, MEMBRANE, STATS, FILL: the scratch, as indices of rm_out: delta_k, grid, sigma, the samples' means before the cap
//   i[2]  the piece's box (mask window): x, y, w, h.  RESAMPLE: read width, read height, the read area's first column and row in rm_src.
//         CARRY: the output area's width and height.
//   i[3]  the piece: packed cells (index of rm_ints), distances (index of rm_flts), the base kind (BASE_*), the stat list.
//         RESAMPLE: rm_src's row stride and plane length, the gather plane (index of rm_flts), 1 for a picture of zeros.
//         CARRY: rm_res's row stride and plane length, the carry plane (index of rm_flts), the taps a side (0: a bilinear read).
//   i[4]  the piece's offsets: the index of rm_ints, the field's x, y, w.  CARRY: the read area's width, height and its first column and row in rm_src.
//   i[5]  the offsets' h, the rim samples K, the rim samples (index of rm_ints), the bands (index of rm_ints).
//   i[6]  the content: the first float (of rm_flts, or of rm_out for BASE_FILL_DYN), width, height, the stats' groups.
//   i[7]  the tone grid: nodes across, nodes down, the weights (index of rm_flts), the number of elements of the stats' list.
//   i[8]  the union of the rim bands: the index of rm_ints, its number of pixels, the stats' partials (index of rm_out), where the rim's
//         deviation is kept (index of rm_out).
//   i[9]  the grain: the removal's seed, the stats' list (0 the rim, 1 the base), weights only (FILL), 0.
//   i[10] CARRY: rm_src's row stride and plane length, the output area's origin in the read area (x, y). NOISE: x0, y0, w, h of the places.
//   i[11] the dispatch's workgroups across (for the ops that index linearly)
//   f[0]  edge_px, c_max, the grain's cap (1.5), 0.   CARRY: the render pixel's side in analysis pixels, 0, 0, 0
//   f[1]  the content grid: origin x, origin y, extent x, extent y

const OP_RESAMPLE: u32 = 0u;
const OP_RIM: u32 = 1u;
const OP_MEMBRANE: u32 = 2u;
const OP_STATS_A: u32 = 3u;
const OP_STATS_B: u32 = 4u;
const OP_STATS_C: u32 = 5u;
const OP_FILL: u32 = 6u;
const OP_CARRY: u32 = 7u;
const OP_NOISE: u32 = 8u;
const OP_PLACE: u32 = 9u;

const BASE_HEAL: u32 = 0u;
const BASE_FILL: u32 = 1u;
const BASE_FILL_DYN: u32 = 2u;

const RM_SQRT3: f32 = 1.7320508;
const RM_GROUP: u32 = 256u;
const RM_NEAR_ONE: f32 = 0.9999999;

var<workgroup> sh_n: array<u32, 256>;
var<workgroup> sh_a: array<f32, 256>;
var<workgroup> sh_b: array<f32, 256>;
var<workgroup> sh_c: array<f32, 256>;

fn rm_finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn rm_finite3(v: vec3<f32>) -> bool {
    return rm_finite(v.x) && rm_finite(v.y) && rm_finite(v.z);
}

fn rm_comp(v: vec3<f32>, c: u32) -> f32 {
    if (c == 0u) {
        return v.x;
    }
    if (c == 1u) {
        return v.y;
    }
    return v.z;
}

fn rm_lerp(a: f32, b: f32, t: f32) -> f32 {
    return select(a * (1.0 - t) + b * t, a, t == 0.0);
}

fn rm_lerp3(a: vec3<f32>, b: vec3<f32>, t: f32) -> vec3<f32> {
    return vec3<f32>(rm_lerp(a.x, b.x, t), rm_lerp(a.y, b.y, t), rm_lerp(a.z, b.z, t));
}

// ---- the grain: ym_color::removal::grain, integers only ----------------------------------------------------------------

fn rm_mix(x: u32) -> u32 {
    var h = x;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

fn rm_hash(seed: u32, x: u32, y: u32, key: u32) -> u32 {
    var h = rm_mix(seed ^ (key * 0x9e3779b9u));
    h = rm_mix(h ^ (x * 0x85ebca6bu));
    return rm_mix((h + y * 0xc2b2ae35u) ^ 0x27d4eb2fu);
}

fn rm_sum(seed: u32, x: u32, y: u32, channel: u32) -> u32 {
    let a = rm_hash(seed, x, y, 2u * channel);
    let b = rm_hash(seed, x, y, 2u * channel + 1u);
    return (a & 0xffffu) + (a >> 16u) + (b & 0xffffu) + (b >> 16u);
}

fn rm_z(seed: u32, x: i32, y: i32, channel: u32) -> f32 {
    let s = rm_sum(seed, bitcast<u32>(x), bitcast<u32>(y), channel);
    return (f32(s) + 2.0 - 131072.0) / 65536.0 * RM_SQRT3;
}

// ---- the analysis picture ----------------------------------------------------------------------------------------------

fn aw_plane() -> u32 {
    return u32(RM.i[0].z * RM.i[0].w);
}

fn aw_inside(x: i32, y: i32) -> bool {
    return x >= RM.i[0].x && y >= RM.i[0].y && x < RM.i[0].x + RM.i[0].z && y < RM.i[0].y + RM.i[0].w;
}

fn aw_index(x: i32, y: i32) -> u32 {
    return u32((y - RM.i[0].y) * RM.i[0].z + (x - RM.i[0].x));
}

fn aw_clamp_x(x: i32) -> i32 {
    return clamp(x, RM.i[0].x, RM.i[0].x + RM.i[0].z - 1);
}

fn aw_clamp_y(y: i32) -> i32 {
    return clamp(y, RM.i[0].y, RM.i[0].y + RM.i[0].w - 1);
}

fn pic_at(x: i32, y: i32) -> vec3<f32> {
    let i = aw_index(x, y);
    let p = aw_plane();
    return vec3<f32>(rm_pic[i], rm_pic[i + p], rm_pic[i + 2u * p]);
}

fn pic_clamped(x: i32, y: i32) -> vec3<f32> {
    return pic_at(aw_clamp_x(x), aw_clamp_y(y));
}

fn out_clamped(x: i32, y: i32) -> vec3<f32> {
    let i = aw_index(aw_clamp_x(x), aw_clamp_y(y));
    let p = aw_plane();
    return vec3<f32>(rm_out[i], rm_out[i + p], rm_out[i + 2u * p]);
}

fn weight_at(x: i32, y: i32) -> f32 {
    if (!aw_inside(x, y)) {
        return 0.0;
    }
    return rm_out[3u * aw_plane() + aw_index(x, y)];
}

// ---- RESAMPLE ----------------------------------------------------------------------------------------------------------

// The node's input at `(x, y)` of the read area, the edge repeating: `Picture::at_clamped` of the render's picture.
fn src_clamped(x: i32, y: i32) -> vec3<f32> {
    let cx = clamp(x, 0, RM.i[2].x - 1) + RM.i[2].z;
    let cy = clamp(y, 0, RM.i[2].y - 1) + RM.i[2].w;
    let at = u32(cy) * u32(RM.i[3].x) + u32(cx);
    let p = u32(RM.i[3].y);
    return vec3<f32>(rm_src[at], rm_src[at + p], rm_src[at + 2u * p]);
}

// `Picture::sample`: the bilinear value, the edge repeating, the pixel itself at a whole place.
fn src_sample(x: f32, y: f32) -> vec3<f32> {
    let fx = floor(x);
    let fy = floor(y);
    let tx = x - fx;
    let ty = y - fy;
    let ix = i32(fx);
    let iy = i32(fy);
    let p00 = src_clamped(ix, iy);
    if (tx == 0.0 && ty == 0.0) {
        return p00;
    }
    let p10 = src_clamped(ix + 1, iy);
    let p01 = src_clamped(ix, iy + 1);
    let p11 = src_clamped(ix + 1, iy + 1);
    return rm_lerp3(rm_lerp3(p00, p10, tx), rm_lerp3(p01, p11, tx), ty);
}

fn op_resample(gid: vec3<u32>) {
    let w = u32(RM.i[0].z);
    let h = u32(RM.i[0].w);
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let i = gid.y * w + gid.x;
    let p = w * h;
    var v = vec3<f32>(0.0);
    if (RM.i[3].w == 0) {
        let g = u32(RM.i[3].z) + 2u * i;
        v = src_sample(rm_flts[g], rm_flts[g + 1u]);
    }
    rm_pic[i] = v.x;
    rm_pic[i + p] = v.y;
    rm_pic[i + 2u * p] = v.z;
    rm_out[i] = v.x;
    rm_out[i + p] = v.y;
    rm_out[i + 2u * p] = v.z;
    rm_out[i + 3u * p] = 0.0;
}

// ---- the piece ---------------------------------------------------------------------------------------------------------

fn cell_at(x: i32, y: i32) -> u32 {
    let mx = RM.i[2].x;
    let my = RM.i[2].y;
    if (x < mx || y < my || x >= mx + RM.i[2].z || y >= my + RM.i[2].w) {
        return 0u;
    }
    let k = u32((y - my) * RM.i[2].z + (x - mx));
    let word = rm_ints[u32(RM.i[3].x) + (k >> 2u)];
    return (word >> ((k & 3u) * 8u)) & 0xffu;
}

fn weight_of_cell(x: i32, y: i32) -> f32 {
    let c = cell_at(x, y);
    if (c == 2u) {
        return 1.0;
    }
    let edge = RM.f[0].x;
    if (c == 1u && edge > 0.0) {
        let k = u32((y - RM.i[2].y) * RM.i[2].z + (x - RM.i[2].x));
        let d = rm_flts[u32(RM.i[3].y) + k];
        return clamp(1.0 - d / edge, 0.0, 1.0);
    }
    return 0.0;
}

// The offset at a pixel of the piece's field; (0, 0) outside it.
fn offset_at(x: i32, y: i32) -> vec2<i32> {
    let ox = RM.i[4].y;
    let oy = RM.i[4].z;
    if (x < ox || y < oy || x >= ox + RM.i[4].w || y >= oy + RM.i[5].x) {
        return vec2<i32>(0, 0);
    }
    let word = rm_ints[u32(RM.i[4].x) + u32((y - oy) * RM.i[4].w + (x - ox))];
    let dx = i32(word << 16u) >> 16u;
    let dy = i32(word) >> 16u;
    return vec2<i32>(dx, dy);
}

// ---- the content grid (`ContentGrid::sample`) ----------------------------------------------------------------------------

fn content_cell(i: i32, j: i32) -> vec3<f32> {
    let w = RM.i[6].y;
    let k = u32(RM.i[6].x) + u32((j * w + i) * 3);
    if (u32(RM.i[3].z) == BASE_FILL_DYN) {
        return vec3<f32>(rm_out[k], rm_out[k + 1u], rm_out[k + 2u]);
    }
    return vec3<f32>(rm_flts[k], rm_flts[k + 1u], rm_flts[k + 2u]);
}

fn content_sample(x: f32, y: f32) -> vec3<f32> {
    let gw = RM.i[6].y;
    let gh = RM.i[6].z;
    let u = clamp((x - RM.f[1].x) / RM.f[1].z * f32(gw) - 0.5, 0.0, f32(gw - 1));
    let v = clamp((y - RM.f[1].y) / RM.f[1].w * f32(gh) - 0.5, 0.0, f32(gh - 1));
    let i0 = min(i32(floor(u)), max(gw - 2, 0));
    let j0 = min(i32(floor(v)), max(gh - 2, 0));
    let i1 = min(i0 + 1, gw - 1);
    let j1 = min(j0 + 1, gh - 1);
    let tx = u - f32(i0);
    let ty = v - f32(j0);
    let a = content_cell(i0, j0);
    let b = content_cell(i1, j0);
    let c = content_cell(i0, j1);
    let d = content_cell(i1, j1);
    let top = a * (1.0 - tx) + b * tx;
    let bottom = c * (1.0 - tx) + d * tx;
    return top * (1.0 - ty) + bottom * ty;
}

// ---- the tone grid (`ToneGrid::interp`) ----------------------------------------------------------------------------------

fn tone_axis(n: i32, len: i32, o: i32, p: f32) -> vec2<f32> {
    if (len <= 1 || n <= 1) {
        return vec2<f32>(0.0, 0.0);
    }
    let t = clamp((p - f32(o)) / f32(len - 1) * f32(n - 1), 0.0, f32(n - 1));
    let i0 = min(i32(floor(t)), n - 2);
    return vec2<f32>(f32(i0), t - f32(i0));
}

fn grid_at(i: i32, j: i32) -> vec3<f32> {
    let k = u32(RM.i[1].y) + u32((j * RM.i[7].x + i) * 3);
    return vec3<f32>(rm_out[k], rm_out[k + 1u], rm_out[k + 2u]);
}

fn tone_interp(x: i32, y: i32) -> vec3<f32> {
    let nx = RM.i[7].x;
    let ny = RM.i[7].y;
    let ax = tone_axis(nx, RM.i[2].z, RM.i[2].x, f32(x));
    let ay = tone_axis(ny, RM.i[2].w, RM.i[2].y, f32(y));
    let i0 = i32(ax.x);
    let j0 = i32(ay.x);
    let i1 = min(i0 + 1, nx - 1);
    let j1 = min(j0 + 1, ny - 1);
    let a = grid_at(i0, j0);
    let b = grid_at(i1, j0);
    let c = grid_at(i0, j1);
    let d = grid_at(i1, j1);
    let top = a * (1.0 - ax.y) + b * ax.y;
    let bottom = c * (1.0 - ax.y) + d * ax.y;
    return top * (1.0 - ay.y) + bottom * ay.y;
}

// ---- RIM: delta_k ------------------------------------------------------------------------------------------------------

fn linear_id(gid: vec3<u32>, group: vec3<u32>, local: u32) -> u32 {
    return (group.y * u32(RM.i[11].x) + group.x) * RM_GROUP + local;
}

// The mismatch of rim sample `k` from its band; `w` is 1, or 0 when no pixel of the band counts.
fn rim_mean(k: u32) -> vec4<f32> {
    let s = u32(RM.i[5].z) + 6u * k;
    let start = rm_ints[s + 2u];
    let len = rm_ints[s + 3u];
    let ok = vec2<i32>(bitcast<i32>(rm_ints[s + 4u]), bitcast<i32>(rm_ints[s + 5u]));
    let band = u32(RM.i[5].w) + 2u * start;
    var sum = vec3<f32>(0.0);
    var block = vec3<f32>(0.0);
    var n = 0u;
    var in_block = 0u;
    for (var e = 0u; e < len; e = e + 1u) {
        let x = bitcast<i32>(rm_ints[band + 2u * e]);
        let y = bitcast<i32>(rm_ints[band + 2u * e + 1u]);
        if (!aw_inside(x, y)) {
            continue;
        }
        let v = pic_at(x, y);
        var base = vec3<f32>(0.0);
        if (u32(RM.i[3].z) == BASE_HEAL) {
            let sx = x + ok.x;
            let sy = y + ok.y;
            if (!aw_inside(sx, sy)) {
                continue;
            }
            base = pic_at(sx, sy);
        } else {
            base = content_sample(f32(x), f32(y));
        }
        let d = v - base;
        if (!rm_finite3(d)) {
            continue;
        }
        block = block + d;
        n = n + 1u;
        in_block = in_block + 1u;
        if (in_block == 32u) {
            sum = sum + block;
            block = vec3<f32>(0.0);
            in_block = 0u;
        }
    }
    sum = sum + block;
    if (n == 0u) {
        return vec4<f32>(0.0);
    }
    let mean = sum / f32(n);
    return vec4<f32>(
        select(0.0, mean.x, rm_finite(mean.x)),
        select(0.0, mean.y, rm_finite(mean.y)),
        select(0.0, mean.z, rm_finite(mean.z)),
        1.0,
    );
}

// The samples' means before the cap, for `op_rim_cap`.
fn op_rim(k: u32) {
    if (k >= u32(RM.i[5].y)) {
        return;
    }
    let out = rim_mean(k);
    let at = u32(RM.i[1].w) + 4u * k;
    rm_out[at] = out.x;
    rm_out[at + 1u] = out.y;
    rm_out[at + 2u] = out.z;
    rm_out[at + 3u] = out.w;
}

fn rim_raw(k: u32) -> vec4<f32> {
    let at = u32(RM.i[1].w) + 4u * k;
    return vec4<f32>(rm_out[at], rm_out[at + 1u], rm_out[at + 2u], rm_out[at + 3u]);
}

fn rim_capped(k: u32, lo: vec3<f32>, hi: vec3<f32>) -> vec4<f32> {
    let d = rim_raw(k);
    return vec4<f32>(min(max(d.xyz, lo), hi), d.w);
}

// `delta_k`: the cap (`cap_mismatch`: a content's about the samples' mid offset), then the samples without a band.
fn op_rim_cap(k: u32) {
    let count = u32(RM.i[5].y);
    if (k >= count) {
        return;
    }
    var mid = vec3<f32>(0.0);
    if (u32(RM.i[3].z) != BASE_HEAL) {
        var n = 0u;
        for (var j = 0u; j < count; j = j + 1u) {
            let d = rim_raw(j);
            if (d.w != 0.0) {
                mid = mid + d.xyz;
                n = n + 1u;
            }
        }
        if (n != 0u) {
            mid = mid / f32(n);
        }
    }
    let cm = RM.f[0].y;
    let lo = min(mid - vec3<f32>(cm), vec3<f32>(-cm));
    let hi = max(mid + vec3<f32>(cm), vec3<f32>(cm));
    var out = rim_capped(k, lo, hi);
    // A sample with no usable band takes its mismatch from the nearest usable ones on either side, linear in the steps
    // between them (`fill_along_rim`); 0 when there is none.
    if (out.w == 0.0) {
        var a = vec4<f32>(0.0);
        var b = vec4<f32>(0.0);
        var da = 0u;
        var db = 0u;
        for (var d = 1u; d < count && a.w == 0.0; d = d + 1u) {
            a = rim_capped((k + count - d) % count, lo, hi);
            da = d;
        }
        for (var d = 1u; d < count && b.w == 0.0; d = d + 1u) {
            b = rim_capped((k + d) % count, lo, hi);
            db = d;
        }
        if (a.w != 0.0 && b.w != 0.0) {
            out = a + (b - a) * (f32(da) / f32(da + db));
        }
    }
    let at = u32(RM.i[1].x) + 3u * k;
    rm_out[at] = out.x;
    rm_out[at + 1u] = out.y;
    rm_out[at + 2u] = out.z;
}

// ---- MEMBRANE: N(u) = sum_k lambda_k delta_k ---------------------------------------------------------------------------

fn op_membrane(node: u32) {
    let nodes = u32(RM.i[7].x * RM.i[7].y);
    if (node >= nodes) {
        return;
    }
    let k = u32(RM.i[5].y);
    let w = u32(RM.i[7].z) + node * k;
    var acc = vec3<f32>(0.0);
    for (var j = 0u; j < k; j = j + 1u) {
        let l = rm_flts[w + j];
        let d = u32(RM.i[1].x) + 3u * j;
        acc = acc + l * vec3<f32>(rm_out[d], rm_out[d + 1u], rm_out[d + 2u]);
    }
    let at = u32(RM.i[1].y) + 3u * node;
    rm_out[at] = acc.x;
    rm_out[at + 1u] = acc.y;
    rm_out[at + 2u] = acc.z;
}

// ---- STATS: the standard deviation of the high-pass ----------------------------------------------------------------------

// `x - box5(x)` of the analysis picture at an integer pixel; invalid when the 5 x 5 box is not inside the picture or the result is not
// finite (`high_pass` over `v.get`).
fn hp_pic(x: i32, y: i32, ok: ptr<function, bool>) -> vec3<f32> {
    *ok = false;
    if (!aw_inside(x - 2, y - 2) || !aw_inside(x + 2, y + 2)) {
        return vec3<f32>(0.0);
    }
    var sum = vec3<f32>(0.0);
    for (var dy = -2; dy <= 2; dy = dy + 1) {
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            sum = sum + pic_at(x + dx, y + dy);
        }
    }
    let out = pic_at(x, y) - sum / 25.0;
    *ok = rm_finite3(out);
    return out;
}

// The same over the Fill's base (the content grid is defined everywhere).
fn hp_fill(x: i32, y: i32, ok: ptr<function, bool>) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    for (var dy = -2; dy <= 2; dy = dy + 1) {
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            sum = sum + content_sample(f32(x + dx), f32(y + dy));
        }
    }
    let out = content_sample(f32(x), f32(y)) - sum / 25.0;
    *ok = rm_finite3(out);
    return out;
}

// The high-pass of element `e` of the stats' list; invalid for an element that does not count.
fn stat_element(e: u32, ok: ptr<function, bool>) -> vec3<f32> {
    *ok = false;
    if (RM.i[9].y == 0) {
        let at = u32(RM.i[8].x) + 2u * e;
        let x = bitcast<i32>(rm_ints[at]);
        let y = bitcast<i32>(rm_ints[at + 1u]);
        return hp_pic(x, y, ok);
    }
    let w = u32(RM.i[2].z);
    let x = RM.i[2].x + i32(e % w);
    let y = RM.i[2].y + i32(e / w);
    if (cell_at(x, y) == 0u) {
        return vec3<f32>(0.0);
    }
    if (u32(RM.i[3].z) == BASE_HEAL) {
        let o = offset_at(x, y);
        return hp_pic(x + o.x, y + o.y, ok);
    }
    return hp_fill(x, y, ok);
}

// The elements of group `g`: a chunk of the list, strided over the 256 threads.
fn chunk_bounds(g: u32) -> vec2<u32> {
    let n = u32(RM.i[7].w);
    let groups = u32(RM.i[6].w);
    let chunk = (n + groups - 1u) / groups;
    let lo = min(g * chunk, n);
    let hi = min(lo + chunk, n);
    return vec2<u32>(lo, hi);
}

fn partial_at(g: u32) -> u32 {
    return u32(RM.i[8].z) + 8u * g;
}

// Pass 1: the count and the sums per channel of each group. The tree below adds the threads in a fixed order.
fn op_stats_a(local: u32, g: u32) {
    let b = chunk_bounds(g);
    var cnt = 0u;
    var s = vec3<f32>(0.0);
    for (var e = b.x + local; e < b.y; e = e + RM_GROUP) {
        var ok = false;
        let h = stat_element(e, &ok);
        if (ok) {
            cnt = cnt + 1u;
            s = s + h;
        }
    }
    sh_n[local] = cnt;
    sh_a[local] = s.x;
    sh_b[local] = s.y;
    sh_c[local] = s.z;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (local < stride) {
            sh_n[local] = sh_n[local] + sh_n[local + stride];
            sh_a[local] = sh_a[local] + sh_a[local + stride];
            sh_b[local] = sh_b[local] + sh_b[local + stride];
            sh_c[local] = sh_c[local] + sh_c[local + stride];
        }
        workgroupBarrier();
    }
    if (local == 0u) {
        let at = partial_at(g);
        rm_out[at] = f32(sh_n[0]);
        rm_out[at + 1u] = sh_a[0];
        rm_out[at + 2u] = sh_b[0];
        rm_out[at + 3u] = sh_c[0];
    }
}

// The mean of the list, from the partials of pass 1 in the order of the groups.
fn stat_mean(count: ptr<function, u32>) -> vec3<f32> {
    let groups = u32(RM.i[6].w);
    var n = 0u;
    var s = vec3<f32>(0.0);
    for (var g = 0u; g < groups; g = g + 1u) {
        let at = partial_at(g);
        n = n + u32(rm_out[at]);
        s = s + vec3<f32>(rm_out[at + 1u], rm_out[at + 2u], rm_out[at + 3u]);
    }
    *count = n;
    if (n == 0u) {
        return vec3<f32>(0.0);
    }
    return s / f32(n);
}

// Pass 2: the sum of squares about the mean, per group.
fn op_stats_b(local: u32, g: u32) {
    var n = 0u;
    let mean = stat_mean(&n);
    let b = chunk_bounds(g);
    var s = vec3<f32>(0.0);
    for (var e = b.x + local; e < b.y; e = e + RM_GROUP) {
        var ok = false;
        let h = stat_element(e, &ok);
        if (ok) {
            let d = h - mean;
            s = s + d * d;
        }
    }
    sh_a[local] = s.x;
    sh_b[local] = s.y;
    sh_c[local] = s.z;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (local < stride) {
            sh_a[local] = sh_a[local] + sh_a[local + stride];
            sh_b[local] = sh_b[local] + sh_b[local + stride];
            sh_c[local] = sh_c[local] + sh_c[local + stride];
        }
        workgroupBarrier();
    }
    if (local == 0u) {
        let at = partial_at(g);
        rm_out[at + 4u] = sh_a[0];
        rm_out[at + 5u] = sh_b[0];
        rm_out[at + 6u] = sh_c[0];
    }
}

// The standard deviation of the list (`std_of`: 0 for fewer than two values or a result that is not finite). The rim's goes to the
// first three floats of the stats' scratch, the base's is the second list: with both, the grain's sigma goes to the sigma slot.
fn op_stats_c() {
    var n = 0u;
    let mean = stat_mean(&n);
    var sd = vec3<f32>(0.0);
    if (n >= 2u) {
        let groups = u32(RM.i[6].w);
        var q = vec3<f32>(0.0);
        for (var g = 0u; g < groups; g = g + 1u) {
            let at = partial_at(g);
            q = q + vec3<f32>(rm_out[at + 4u], rm_out[at + 5u], rm_out[at + 6u]);
        }
        let v = sqrt(max(q / f32(n), vec3<f32>(0.0)));
        sd = vec3<f32>(
            select(0.0, v.x, rm_finite(v.x)),
            select(0.0, v.y, rm_finite(v.y)),
            select(0.0, v.z, rm_finite(v.z)),
        );
    }
    let keep = u32(RM.i[8].w);
    if (RM.i[9].y == 0) {
        rm_out[keep] = sd.x;
        rm_out[keep + 1u] = sd.y;
        rm_out[keep + 2u] = sd.z;
        return;
    }
    let st = vec3<f32>(rm_out[keep], rm_out[keep + 1u], rm_out[keep + 2u]);
    let cap = RM.f[0].z;
    let at = u32(RM.i[1].z);
    for (var c = 0u; c < 3u; c = c + 1u) {
        let t = rm_comp(st, c);
        let b = rm_comp(sd, c);
        var sigma = min(sqrt(max(t * t - b * b, 0.0)), cap * t);
        if (!rm_finite(sigma)) {
            sigma = 0.0;
        }
        rm_out[at + c] = sigma;
    }
}

// ---- FILL --------------------------------------------------------------------------------------------------------------

fn blend3(v: vec3<f32>, f: vec3<f32>, m: f32) -> vec3<f32> {
    if (!(m > 0.0)) {
        return v;
    }
    if (m >= 1.0) {
        return select(v, f, rm_finite3(f));
    }
    var out = v;
    for (var c = 0u; c < 3u; c = c + 1u) {
        let o = v[c] + m * (f[c] - v[c]);
        if (rm_finite(o)) {
            out[c] = o;
        }
    }
    return out;
}

fn op_fill(gid: vec3<u32>) {
    let mw = u32(RM.i[2].z);
    let mh = u32(RM.i[2].w);
    if (gid.x >= mw || gid.y >= mh) {
        return;
    }
    let x = RM.i[2].x + i32(gid.x);
    let y = RM.i[2].y + i32(gid.y);
    let w = weight_of_cell(x, y);
    if (!(w > 0.0)) {
        return;
    }
    if (!aw_inside(x, y)) {
        return;
    }
    let p = aw_plane();
    let i = aw_index(x, y);
    // The composed weight `W = w + W' - W' w` of the pieces so far (1 exactly where this piece's weight is).
    let prev = rm_out[3u * p + i];
    var composed = prev + w - prev * w;
    if (w >= 1.0) {
        composed = 1.0;
    }
    rm_out[3u * p + i] = min(composed, 1.0);
    if (RM.i[9].z != 0) {
        return;
    }
    var base = vec3<f32>(0.0);
    if (u32(RM.i[3].z) == BASE_HEAL) {
        let o = offset_at(x, y);
        base = pic_clamped(x + o.x, y + o.y);
    } else {
        base = content_sample(f32(x), f32(y));
    }
    let delta = tone_interp(x, y);
    var f = base + delta;
    let sg = u32(RM.i[1].z);
    for (var c = 0u; c < 3u; c = c + 1u) {
        let sigma = rm_out[sg + c];
        if (sigma > 0.0 && rm_finite(sigma)) {
            f[c] = f[c] + sigma * rm_z(bitcast<u32>(RM.i[9].x), x, y, c);
        }
    }
    let cur = vec3<f32>(rm_out[i], rm_out[i + p], rm_out[i + 2u * p]);
    let o = blend3(cur, f, min(w, 1.0));
    rm_out[i] = o.x;
    rm_out[i + p] = o.y;
    rm_out[i + 2u * p] = o.z;
}

// ---- CARRY -------------------------------------------------------------------------------------------------------------

// The three bilinear reads of the carry, at the analysis place `(ix + tx, iy + ty)` (the whole part absolute, the fraction apart so that
// no precision is lost to the size of the photo).
fn out_sample(ix: i32, iy: i32, tx: f32, ty: f32) -> vec3<f32> {
    let p00 = out_clamped(ix, iy);
    if (tx == 0.0 && ty == 0.0) {
        return p00;
    }
    let p10 = out_clamped(ix + 1, iy);
    let p01 = out_clamped(ix, iy + 1);
    let p11 = out_clamped(ix + 1, iy + 1);
    return rm_lerp3(rm_lerp3(p00, p10, tx), rm_lerp3(p01, p11, tx), ty);
}

fn pic_sample(ix: i32, iy: i32, tx: f32, ty: f32) -> vec3<f32> {
    let p00 = pic_clamped(ix, iy);
    if (tx == 0.0 && ty == 0.0) {
        return p00;
    }
    let p10 = pic_clamped(ix + 1, iy);
    let p01 = pic_clamped(ix, iy + 1);
    let p11 = pic_clamped(ix + 1, iy + 1);
    return rm_lerp3(rm_lerp3(p00, p10, tx), rm_lerp3(p01, p11, tx), ty);
}

fn weight_sample(ix: i32, iy: i32, tx: f32, ty: f32) -> f32 {
    let w00 = weight_at(ix, iy);
    if (tx == 0.0 && ty == 0.0) {
        return w00;
    }
    let w10 = weight_at(ix + 1, iy);
    let w01 = weight_at(ix, iy + 1);
    let w11 = weight_at(ix + 1, iy + 1);
    return rm_lerp(rm_lerp(w00, w10, tx), rm_lerp(w01, w11, tx), ty);
}

fn op_carry(gid: vec3<u32>) {
    let ow = u32(RM.i[2].x);
    let oh = u32(RM.i[2].y);
    if (gid.x >= ow || gid.y >= oh) {
        return;
    }
    let res_stride = u32(RM.i[3].x);
    let res_plane = u32(RM.i[3].y);
    let at = gid.y * res_stride + gid.x;
    rm_res[at] = 0.0;
    rm_res[at + res_plane] = 0.0;
    rm_res[at + 2u * res_plane] = 0.0;
    rm_res[at + 3u * res_plane] = 0.0;
    let q = u32(RM.i[3].z) + 2u * (gid.y * ow + gid.x);
    // The analysis place of the render pixel, relative to the window's corner.
    let rx = rm_flts[q];
    let ry = rm_flts[q + 1u];
    let r = RM.f[0].x;
    let taps = RM.i[3].w;
    var w = 0.0;
    var o = vec3<f32>(0.0);
    var v_est = vec3<f32>(0.0);
    if (taps > 0) {
        let n = f32(taps);
        for (var j = 0; j < taps; j = j + 1) {
            for (var i = 0; i < taps; i = i + 1) {
                let tx = rx + ((f32(i) + 0.5) / n - 0.5) * r;
                let ty = ry + ((f32(j) + 0.5) / n - 0.5) * r;
                let px = i32(floor(tx + 0.5)) + RM.i[0].x;
                let py = i32(floor(ty + 0.5)) + RM.i[0].y;
                w = w + weight_at(px, py);
                o = o + out_clamped(px, py);
                v_est = v_est + pic_clamped(px, py);
            }
        }
        let k = n * n;
        w = w / k;
        o = o / k;
        v_est = v_est / k;
    } else {
        let fx = floor(rx);
        let fy = floor(ry);
        let ix = i32(fx) + RM.i[0].x;
        let iy = i32(fy) + RM.i[0].y;
        w = weight_sample(ix, iy, rx - fx, ry - fy);
        o = out_sample(ix, iy, rx - fx, ry - fy);
        v_est = pic_sample(ix, iy, rx - fx, ry - fy);
    }
    if (is_nan_f(w) || !(w > 0.0)) {
        return;
    }
    var f = vec3<f32>(0.0);
    if (w >= RM_NEAR_ONE) {
        f = o;
    } else if (w > 1e-9) {
        // The node's input at the render pixel, the read area's edge repeating.
        let sx = clamp(i32(gid.x) + RM.i[10].z, 0, RM.i[4].x - 1) + RM.i[4].z;
        let sy = clamp(i32(gid.y) + RM.i[10].w, 0, RM.i[4].y - 1) + RM.i[4].w;
        let s = u32(sy) * u32(RM.i[10].x) + u32(sx);
        let sp = u32(RM.i[10].y);
        let v = vec3<f32>(rm_src[s], rm_src[s + sp], rm_src[s + 2u * sp]);
        f = v + (o - v_est) / w;
    } else {
        return;
    }
    if (!rm_finite3(f)) {
        return;
    }
    if (RM.i[9].z != 0) {
        f = vec3<f32>(0.0);
    }
    rm_res[at] = f.x;
    rm_res[at + res_plane] = f.y;
    rm_res[at + 2u * res_plane] = f.z;
    rm_res[at + 3u * res_plane] = min(w, 1.0);
}

// ---- NOISE (tests) -----------------------------------------------------------------------------------------------------

// rm_res: per place and channel the integer sum `S` (as bits) and `z`; the places are a w x h grid from (x0, y0).
fn op_noise(gid: vec3<u32>) {
    let w = u32(RM.i[10].z);
    let h = u32(RM.i[10].w);
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let x = RM.i[10].x + i32(gid.x);
    let y = RM.i[10].y + i32(gid.y);
    let seed = bitcast<u32>(RM.i[9].x);
    for (var c = 0u; c < 3u; c = c + 1u) {
        let at = ((gid.y * w + gid.x) * 3u + c) * 2u;
        rm_res[at] = f32(rm_sum(seed, bitcast<u32>(x), bitcast<u32>(y), c));
        rm_res[at + 1u] = rm_z(seed, x, y, c);
    }
}

// rm_res (a cluster's result) into the tile's picture: i[2] the rectangle of the result (x, y, w, h), i[3] the result's row stride and plane
// length, i[4] the picture's row stride, plane length and the rectangle's place in it (x, y), i[5] the weight image's row stride and
// the same place.
fn op_place(gid: vec3<u32>) {
    let w = u32(RM.i[2].z);
    let h = u32(RM.i[2].w);
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let sx = u32(RM.i[2].x) + gid.x;
    let sy = u32(RM.i[2].y) + gid.y;
    let s = sy * u32(RM.i[3].x) + sx;
    let sp = u32(RM.i[3].y);
    let wt = rm_res[s + 3u * sp];
    if (!(wt > 0.0)) {
        return;
    }
    let d = u32(RM.i[4].w + i32(gid.y)) * u32(RM.i[4].x) + u32(RM.i[4].z + i32(gid.x));
    let dp = u32(RM.i[4].y);
    rm_out[d] = rm_res[s];
    rm_out[d + dp] = rm_res[s + sp];
    rm_out[d + 2u * dp] = rm_res[s + 2u * sp];
    rm_pic[u32(RM.i[5].w + i32(gid.y)) * u32(RM.i[5].x) + u32(RM.i[5].z + i32(gid.x))] = wt;
}

fn removal_main(gid: vec3<u32>, local: u32, group: vec3<u32>) {
    switch (RM.op.x) {
        case 0u: { op_resample(gid); }
        case 1u: { op_rim(linear_id(gid, group, local)); }
        case 2u: { op_membrane(linear_id(gid, group, local)); }
        case 3u: { op_stats_a(local, group.x); }
        case 4u: { op_stats_b(local, group.x); }
        case 5u: {
            if (local == 0u) {
                op_stats_c();
            }
        }
        case 6u: { op_fill(gid); }
        case 7u: { op_carry(gid); }
        case 8u: { op_noise(gid); }
        case 9u: { op_place(gid); }
        case 10u: { op_rim_cap(linear_id(gid, group, local)); }
        default: {}
    }
}
