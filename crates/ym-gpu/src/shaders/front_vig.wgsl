// R3's vignetting gain on the device: `1 / max(G(r), 1e-4)` with `G` the piecewise-linear
// interpolation of the lens knots (`cpu::vignette::VignetteProfile`, `cpu::spline::LinearKnots`), the
// knot `i` of `n` at the normalised radius `(i + 0.5) / (n - 1)`. The CPU forms the gain in f64 and
// multiplies the photosite by `gain as f32`; so that the device multiplies by the same f32, the gain is
// formed in double-floats (`front_exact.wgsl`): the knots are (hi, lo) pairs, the radius is the exact
// integer `X^2 + Y^2` of the doubled offset of the pixel centre from the frame centre under a
// double-float square root, `u = sqrt(X^2 + Y^2) (n - 1) / sqrt(w^2 + h^2) - 0.5` (the constant is a
// pair too), the knot index and the fraction come from the pair, and the quotient is a double-float
// reciprocal. The radius never forms a large float position (D4 of docs/17-gpu.md): the same value
// in a tile as in the whole frame.
//
// A kernel that includes this file has the member `vig: VigU` in its uniform `pu` and includes
// `front_opaque.wgsl` and `front_exact.wgsl` before it.

struct VigU {
    info: vec4<u32>,   // n (0: no vignetting), 0, 0, 0
    k: vec4<f32>,      // (n - 1) / sqrt(width^2 + height^2) as a pair (hi, lo), the smallest attenuation, 0
    att: array<vec4<f32>, 16>,   // the knot attenuations as pairs: knot i is (att[i / 2][2 (i % 2)], att[i / 2][2 (i % 2) + 1])
}

fn vig_att(i: u32) -> vec2<f32> {
    let v = pu.vig.att[i >> 1u];
    if ((i & 1u) == 0u) {
        return vec2<f32>(v.x, v.y);
    }
    return vec2<f32>(v.z, v.w);
}

