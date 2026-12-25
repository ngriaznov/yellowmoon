// The tables of `lens_even.wgsl` for knots at radii of their own (`cpu::spline::LinearKnots::at_radii`):
// the same `factor_minus_one`, the knot radii from `pu.kr`, the tail of the kernel's one uniform block
// (K3 of `docs/17-gpu.md`). `scale` is `1 / hypot(width, height)`, so that `root * scale` is the radius.

struct LensR {
    square: vec4<u32>,          // linear in the squared radius: distortion, red, blue, 0
    dist: array<vec4<f32>, 8>,  // knot radii, or their squares where the table is linear in them
    car: array<vec4<f32>, 8>,
    cab: array<vec4<f32>, 8>,
}

fn knot(tab: u32, i: u32) -> f32 {
    if (tab == 0u) {
        return pu.dist[i >> 2u][i & 3u];
    }
    if (tab == 1u) {
        return pu.car[i >> 2u][i & 3u];
    }
    return pu.cab[i >> 2u][i & 3u];
}

fn knot_at(tab: u32, i: u32) -> f32 {
    if (tab == 0u) {
        return pu.kr.dist[i >> 2u][i & 3u];
    }
    if (tab == 1u) {
        return pu.kr.car[i >> 2u][i & 3u];
    }
    return pu.kr.cab[i >> 2u][i & 3u];
}

fn factor_minus_one(tab: u32, n: u32, scale: f32, root: f32) -> f32 {
    if (n == 0u) {
        return 0.0;
    }
    let r = root * scale;
    var x = r;
    if (pu.kr.square[tab] != 0u) {
        x = r * r;
    }
    if (!(x > knot_at(tab, 0u))) {
        return knot(tab, 0u);
    }
    if (x >= knot_at(tab, n - 1u)) {
        return knot(tab, n - 1u);
    }
    var i = 0u;
    for (var k = 1u; k + 1u < n; k = k + 1u) {
        if (x < knot_at(tab, k)) {
            break;
        }
        i = k;
    }
    let lo = knot_at(tab, i);
    let t = (x - lo) / (knot_at(tab, i + 1u) - lo);
    let a = knot(tab, i);
    return a + opaque(opaque(knot(tab, i + 1u) - a) * t);
}
