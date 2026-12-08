// The Relight node's light map `L` (docs/36 section 4.2) over a window of the colour pass: one f32 plane, 0 to 1, made from the
// surface planes the raster pass left (nx, ny, rho and the sky as u16 codes, the colour kernel's binding 7) and the light's numbers.
// The plane goes into the colour pass's plane buffer (`pbuf`, binding 8 of color.wgsl) before the colour pass runs, and the colour
// kernel multiplies it by the node's mask `m` to get the key `kappa = m L` (so the colour kernel gains no binding).
//
// One kernel, one entry point, the light type chosen by `RL.dims.w`. The types are the branches of `light_at`: Directional is here
// (RL-08) and Fill (RL-27, with its occlusion, RL-22); Point and Spot are separate tasks (RL-09, RL-10) and are the empty branches below,
// which host code never dispatches while they are empty. Fill's law is Directional's wrapped Lambert with `w = 1 + 2a`.
// Nothing reads a picture: the light map is the same for any trim, grade or exposure.
//
// Bindings: 0 the uniform; 1 the raster planes (u16 codes, two to a word, read); 2 the plan buffer (f32 planes, read_write).
// One thread a pixel. The maths is the CPU's (`ym_color::relight`, `ym_color::relight_surface`) in f32.

struct RelightU {
    dims: vec4<u32>,   // x: window width, y: window height, z: the plane of `pbuf` that takes L, w: the light type (K_*)
    rst: vec4<u32>,    // the raster planes, as `CU.rst` of the colour kernel: x: words in a plane, y: the first row of this dispatch, z: the row stride (elements), w: the number of planes
    rows: vec4<u32>,   // the planes of nx, ny, rho and the sky
    vis: vec4<u32>,    // x: the raster plane of the visibility v (Fill; 0xffffffff: none), y: Fill's Occlusion o as f32 bits, z, w: 0
    lv: vec4<f32>,     // Directional and Fill: xyz the unit vector to the light, w the wrap (Directional: Softness / 100; Fill: 1 + 2a)
};

@group(0) @binding(0) var<uniform> RL: RelightU;
@group(0) @binding(1) var<storage, read> rasters: array<u32>;
@group(0) @binding(2) var<storage, read_write> pbuf: array<f32>;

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
    if (n2 > CODE_ONE) {
        let r = sqrt(f32(n2));
        return vec3<f32>(f32(a) / r, f32(b) / r, 0.0);
    }
    return vec3<f32>(f32(a) / 32767.0, f32(b) / 32767.0, sqrt(f32(CODE_ONE - n2)) / 32767.0);
}

// The wrapped Lambert term `D = max(0, (N . Lv + w) / (1 + w))`, held to at most 1 (`ym_color::relight::wrapped_lambert`).
fn wrapped_lambert(n: vec3<f32>, lv: vec3<f32>, w: f32) -> f32 {
    return clamp((dot(n, lv) + w) / (1.0 + w), 0.0, 1.0);
}

// `L` of the light type at a surface point with the normal `n` (before the sky is taken out).
fn light_at(n: vec3<f32>) -> f32 {
    let kind = RL.dims.w;
    if (kind == K_DIRECTIONAL) {
        return wrapped_lambert(n, RL.lv.xyz, RL.lv.w);
    }
    if (kind == K_POINT) {
        // RL-09: the window falloff, the light's place and Height.
        return 0.0;
    }
    if (kind == K_SPOT) {
        // RL-10: the cone, the target and Edge softness.
        return 0.0;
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
    // A chain rendered with no planes, or a node whose rows are not among them, has no light (the CPU's `relight_light`).
    let have = max(max(RL.rows.x, RL.rows.y), max(RL.rows.z, RL.rows.w)) < RL.rst.w;
    if (have) {
        let normal = surface_normal(surface_code(RL.rows.x, rpix), surface_code(RL.rows.y, rpix));
        let sky = f32(surface_code(RL.rows.w, rpix)) / 65535.0;
        l = light_at(normal);
        // Fill's occlusion (RL-22): L <- L (1 - o + o v), v the raster plane's code / 65535. Occlusion 0, or no plane, is the law alone.
        let o = bitcast<f32>(RL.vis.y);
        if (RL.dims.w == K_FILL && RL.vis.x < RL.rst.w && o > 0.0) {
            let v = f32(surface_code(RL.vis.x, rpix)) / 65535.0;
            l = l * (1.0 - o + o * v);
        }
        if (is_nan_f(l)) {
            l = 0.0;
        } else {
            l = clamp(l * (1.0 - sky), 0.0, 1.0);
        }
    }
    pbuf[RL.dims.z * n + pix] = l;
}
