// The gain at the pixel centre whose doubled offset from the frame centre is (dx2, dy2).
fn vig_gain(dx2: i32, dy2: i32) -> f32 {
    let ax = u32(abs(dx2));
    let ay = u32(abs(dy2));
    let s = df_sqrt_u32(ax * ax + ay * ay);
    let scale = vec2<f32>(pu.vig.k.x, pu.vig.k.y);
    let u = df_add(df_mul(s, scale), vec2<f32>(-0.5, 0.0));
    let last = pu.vig.info.x - 1u;
    var att: vec2<f32>;
    if (u.x < 0.0 || (u.x == 0.0 && u.y <= 0.0) || u.x != u.x) {
        att = vig_att(0u);
    } else if (u.x > f32(last) || (u.x == f32(last) && u.y >= 0.0)) {
        att = vig_att(last);
    } else {
        var i = u32(floor(u.x));
        // The fraction from the pair; the integer part of the pair may be one off in the last place.
        var t = df_two_sum(opaque(u.x - f32(i)), u.y);
        if (t.x < 0.0 && i > 0u) {
            i = i - 1u;
            t = df_add(t, vec2<f32>(1.0, 0.0));
        } else if (t.x >= 1.0 && i + 1u < last) {
            i = i + 1u;
            t = df_add(t, vec2<f32>(-1.0, 0.0));
        }
        i = min(i, last - 1u);
        let a = vig_att(i);
        let b = vig_att(i + 1u);
        att = df_add(a, df_mul(df_add(b, df_neg(a)), t));
    }
    if (att.x < pu.vig.k.z) {
        att = vec2<f32>(pu.vig.k.z, 0.0);
    }
    return df_recip(att).x;
}
