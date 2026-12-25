// The vignetting gain for knots at radii of their own (`cpu::spline::LinearKnots::at_radii`), in the
// place of `front_vig_even.wgsl`, after `front_vig.wgsl`: the same `vig_gain`, formed in
// double-floats as the CPU forms it in f64. The table is linear in the radius, or in its square
// (`pu.vig.info.y`); `x` below is that variable, from the exact integer `X^2 + Y^2` of the doubled
// offset: `sqrt(X^2 + Y^2) / hypot(width, height)`, or `(X^2 + Y^2) / (width^2 + height^2)`. The
// scale is `pu.vig.k.xy`.
//
// The positions are `pu.vr`, the tail of the kernel's one uniform block (K3 of `docs/17-gpu.md`).

struct VigR {
    at: array<vec4<f32>, 16>,    // the knot positions in `x` as pairs, packed as `VigU::att`
    inv: array<vec4<f32>, 16>,   // 1 / (at[i + 1] - at[i]) as pairs
}

fn vig_pair(v: vec4<f32>, i: u32) -> vec2<f32> {
    if ((i & 1u) == 0u) {
        return vec2<f32>(v.x, v.y);
    }
    return vec2<f32>(v.z, v.w);
}

fn vig_gain(dx2: i32, dy2: i32) -> f32 {
    let ax = u32(abs(dx2));
    let ay = u32(abs(dy2));
    let s = ax * ax + ay * ay;
    var v: vec2<f32>;
    if (pu.vig.info.y != 0u) {
        // `s` split exactly, whichever way the conversion rounded.
        let hi = f32(s);
        v = df_quick_two_sum(hi, f32(bitcast<i32>(s - u32(hi))));
    } else {
        v = df_sqrt_u32(s);
    }
    let x = df_mul(v, vec2<f32>(pu.vig.k.x, pu.vig.k.y));
    let last = pu.vig.info.x - 1u;
    // The last knot at or below `x`.
    var i = 0u;
    var past = df_add(x, df_neg(vig_pair(pu.vr.at[0], 0u)));
    for (var k = 1u; k <= last; k = k + 1u) {
        let d = df_add(x, df_neg(vig_pair(pu.vr.at[k >> 1u], k)));
        if (d.x < 0.0) {
            break;
        }
        i = k;
        past = d;
    }
    var att = vig_att(i);
    if (i < last && past.x > 0.0) {
        let t = df_mul(past, vig_pair(pu.vr.inv[i >> 1u], i));
        att = df_add(att, df_mul(df_add(vig_att(i + 1u), df_neg(att)), t));
    }
    if (att.x < pu.vig.k.z) {
        att = vec2<f32>(pu.vig.k.z, 0.0);
    }
    return df_recip(att).x;
}
