// The Relight node's light map `L` (docs/36 section 4.2) over a window of the colour pass: one f32 plane, 0 to 1, made from the
// surface planes the raster pass left (nx, ny, rho and the sky as u16 codes, the colour kernel's binding 7) and the light's numbers.
// The plane goes into the colour pass's plane buffer (`pbuf`, binding 8 of color.wgsl) before the colour pass runs, and the colour
// kernel multiplies it by the node's mask `m` to get the key `kappa = m L` (so the colour kernel gains no binding).
//
// One kernel, one entry point, the light type chosen by `RL.dims.w`. The types are the branches of `light_at`: Directional is here
// (RL-08), Point and Spot (RL-09, RL-10) and Fill (RL-27, with its occlusion, RL-22). Fill's law is Directional's wrapped Lambert with `w = 1 + 2a`.
// Nothing reads a picture: the light map is the same for any trim, grade or exposure.
//
// Bindings: 0 the uniform; 1 the raster planes (u16 codes, two to a word, read); 2 the plan buffer (f32 planes, read_write);
// 3 the colour pass's source image, read only for the pixels' places in the photo frame (its planes 4 and 5, the sampler's: Point and Spot).
// One thread a pixel. The maths is the CPU's (`ym_color::relight`, `ym_color::relight_surface`) in f32.

struct RelightU {
    dims: vec4<u32>,   // x: window width, y: window height, z: the plane of `pbuf` that takes L, w: the light type (K_*)
    rst: vec4<u32>,    // the raster planes, as `CU.rst` of the colour kernel: x: words in a plane, y: the first row of this dispatch, z: the row stride (elements), w: the number of planes
    rows: vec4<u32>,   // the planes of nx, ny, rho and the sky
    vis: vec4<u32>,    // x: the raster plane of the visibility v (Fill; 0xffffffff: none), y: Fill's Occlusion o as f32 bits, z, w: 0
    lv: vec4<f32>,     // Directional: xyz the unit vector to the light, w the wrap (Directional, Point, Spot: Softness / 100; Fill: 1 + 2a)
    src: vec4<u32>,    // the source image as `CU.src` of the colour kernel: x: row stride, y: plane length, z, w: the window's first column and row
    sp: vec4<u32>,     // x: the source has the photo-frame position planes (4 and 5), y, z, w: 0
    pt: vec4<f32>,     // Point and Spot: xyz the light's place P_l, w the window's reach R (long edges)
    ax: vec4<f32>,     // Spot: xyz the unit axis from P_l to the target, w 1 - cos(outer angle)
    cn: vec4<f32>,     // x: Spot's 1 - cos(inner angle), y: the focal length f~ (long edges), zw: the photo's aspect (width, height over the long edge)
};

@group(0) @binding(0) var<uniform> RL: RelightU;
@group(0) @binding(1) var<storage, read> rasters: array<u32>;
@group(0) @binding(2) var<storage, read_write> pbuf: array<f32>;
@group(0) @binding(3) var<storage, read> img: array<ST_ELEM>;
//@ACCESSORS img ro

const K_DIRECTIONAL: u32 = 0u;
const K_POINT: u32 = 1u;
const K_SPOT: u32 = 2u;
const K_FILL: u32 = 3u;

// The u16 code of plane `plane` at the raster pixel `rpix` of the window.
fn surface_code(plane: u32, rpix: u32) -> u32 {
    let word = rasters[plane * RL.rst.x + (rpix >> 1u)];
    return (word >> ((rpix & 1u) * 16u)) & 0xffffu;
}

// `normal_of`: the unit normal of two codes. A code's value is (code - 32768) / 32767, held to at least -1 (`decode_signed`), so the
// sum of squares is an exact integer over 32767^2 and `nz = sqrt(1 - s)` is the square root of an exact integer difference over
// 32767: no cancellation near a surface that is edge-on (where an f32 `1 - x x - y y` would lose its digits and the square root
// would magnify the loss). A pair outside the unit circle is scaled back onto it (`a / sqrt(n2)` is `x / sqrt(s)`).
const CODE_ONE: u32 = 1073676289u; // 32767 * 32767

fn surface_normal(nx: u32, ny: u32) -> vec3<f32> {
    let a = max(i32(nx) - 32768, -32767);
    let b = max(i32(ny) - 32768, -32767);
    let n2 = u32(a * a) + u32(b * b);
    if (n2 == 0u) {
        // Square to the camera: exactly (0, 0, 1) on any device (the root of 32767^2 in f32 is a half spacing from 32767, and a fast
        // square root or a reciprocal product may land on either side).
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    if (n2 > CODE_ONE) {
        let r = sqrt(f32(n2));
        return vec3<f32>(f32(a) / r, f32(b) / r, 0.0);
    }
    return vec3<f32>(f32(a) / 32767.0, f32(b) / 32767.0, sqrt(f32(CODE_ONE - n2)) / 32767.0);
}

// A u16 code's share of the full range, `code / 65535`, exact at both ends on any device (K8): a quotient taken as a reciprocal
// product is not exactly 1 at 65535, and `1 - share` is then not exactly 0 (docs/17 section 13). The ends are chosen on the integer.
fn code_share(code: u32) -> f32 {
    if (code >= 65535u) {
        return 1.0;
    }
    if (code == 0u) {
        return 0.0;
    }
    return f32(code) / 65535.0;
}

// The share of the light that is kept where the sky code is `code`: `1 - code / 65535`, exactly 1 at code 0 and exactly 0 at 65535.
fn sky_kept(code: u32) -> f32 {
    if (code >= 65535u) {
        return 0.0;
    }
    if (code == 0u) {
        return 1.0;
    }
    return f32(65535u - code) / 65535.0;
}

// The wrapped Lambert term `D = max(0, (N . Lv + w) / (1 + w))`, held to at most 1 (`ym_color::relight::wrapped_lambert`).
fn wrapped_lambert(n: vec3<f32>, lv: vec3<f32>, w: f32) -> f32 {
    return clamp((dot(n, lv) + w) / (1.0 + w), 0.0, 1.0);
}

// The place `P = rho (a, b, -f~)` of a surface point (`PlaneView::place`): `rho` from its code, `(a, b)` from the pixel's place in the
// photo frame `pos` (shares of the frame, from the sampler's planes) in long edges from the frame's centre.
fn surface_place(rho_code: u32, pos: vec2<f32>) -> vec3<f32> {
    let rho = exp2(max((f32(rho_code) - 32768.0) / 32767.0 * 6.0, -6.0));
    let a = (pos.x - 0.5) * RL.cn.z;
    let b = (pos.y - 0.5) * RL.cn.w;
    return vec3<f32>(rho * a, rho * b, -rho * RL.cn.y);
}

// The window `F(r) = (1 - (r / R)^2)^2`, 0 from `r = R` on (`ym_color::relight::window`).
fn window_of(r: f32, big_r: f32) -> f32 {
    let q = r / big_r;
    let t = max(1.0 - q * q, 0.0);
    return t * t;
}

// `smoothstep(a, b, x)` for `a != b` as the oracle has it (`ym_color::relight::smoothstep`): 0 at `a`, 1 at `b`, held outside.
fn smooth_between(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// `L` of the light type at a surface point with the normal `n` and the place `p` (before the sky is taken out; Point and Spot read `p`).
fn light_at(n: vec3<f32>, p: vec3<f32>) -> f32 {
    let kind = RL.dims.w;
    if (kind == K_DIRECTIONAL) {
        return wrapped_lambert(n, RL.lv.xyz, RL.lv.w);
    }
    if (kind == K_POINT || kind == K_SPOT) {
        // The unit vector from the surface to the light and the distance, held to a hair's breadth (`relight::toward`).
        let d = RL.pt.xyz - p;
        let r = max(length(d), 1e-9);
        let lv = d / r;
        let lit = wrapped_lambert(n, lv, RL.lv.w) * window_of(r, RL.pt.w);
        if (kind == K_POINT) {
            return lit;
        }
        // Spot: the cone, `smoothstep(cos outer, cos inner, -Lv . A)` taken in `1 - cos` (the same `t`, as the map `x -> 1 - x` turns
        // both ends and the point round together), and `1 - (-Lv . A) = |(-Lv) - A|^2 / 2` from a difference: nothing cancels near the
        // axis, where f32 `cos` values of a narrow beam differ by less than their own spacing.
        let e = -lv - RL.ax.xyz;
        let off = 0.5 * dot(e, e);
        return lit * smooth_between(RL.ax.w, RL.cn.x, off);
    }
    if (kind == K_FILL) {
        // RL-27: Fill's law (N . Lv + 1 + 2a) / (2 + 2a) is Directional's wrap with w = 1 + 2a (`lv.w`); the visibility is
        // applied by `relight_main`, which reads its plane.
        return wrapped_lambert(n, RL.lv.xyz, RL.lv.w);
    }
    return 0.0;
}

fn relight_main(gid: vec3<u32>) {
    if (gid.x >= RL.dims.x || gid.y >= RL.dims.y) {
        return;
    }
    let n = RL.dims.x * RL.dims.y;
    let pix = gid.y * RL.dims.x + gid.x;
    // The pixel's place in the raster planes (the window's, two to a word): the dispatch may be a band of rows of it.
    let rpix = (RL.rst.y + gid.y) * RL.rst.z + gid.x;
    var l = 0.0;
    // A chain rendered with no planes, or a node whose rows are not among them, has no light (the CPU's `relight_light`); nor has a
    // Point or Spot light where the pixels' places in the photo are not known (a frame with no photo map).
    var have = max(max(RL.rows.x, RL.rows.y), max(RL.rows.z, RL.rows.w)) < RL.rst.w;
    let placed = RL.dims.w == K_POINT || RL.dims.w == K_SPOT;
    if (placed && RL.sp.x == 0u) {
        have = false;
    }
    if (have) {
        let normal = surface_normal(surface_code(RL.rows.x, rpix), surface_code(RL.rows.y, rpix));
        let kept = sky_kept(surface_code(RL.rows.w, rpix));
        var place = vec3<f32>(0.0);
        if (placed) {
            let s = (gid.y + RL.src.w) * RL.src.x + gid.x + RL.src.z;
            let pos = vec2<f32>(img_ld(4u * RL.src.y + s), img_ld(5u * RL.src.y + s));
            place = surface_place(surface_code(RL.rows.z, rpix), pos);
        }
        l = light_at(normal, place);
        // Fill's occlusion (RL-22): L <- L (1 - o + o v), v the raster plane's code / 65535. Occlusion 0, or no plane, is the law alone.
        let o = bitcast<f32>(RL.vis.y);
        if (RL.dims.w == K_FILL && RL.vis.x < RL.rst.w && o > 0.0) {
            let v = code_share(surface_code(RL.vis.x, rpix));
            l = l * (1.0 - o + o * v);
        }
        if (is_nan_f(l)) {
            l = 0.0;
        } else {
            l = clamp(l * kept, 0.0, 1.0);
        }
    }
    pbuf[RL.dims.z * n + pix] = l;
}
