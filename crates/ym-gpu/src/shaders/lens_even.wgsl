fn knot(tab: u32, i: u32) -> f32 {
    if (tab == 0u) {
        return pu.dist[i >> 2u][i & 3u];
    }
    if (tab == 1u) {
        return pu.car[i >> 2u][i & 3u];
    }
    return pu.cab[i >> 2u][i & 3u];
}

// The table `tab` (n knots) minus one, linear between knots and held beyond them, at the root of the
// doubled squared radius (`root = sqrt(X^2 + Y^2)`, `scale = (n - 1) / hypot`).
fn factor_minus_one(tab: u32, n: u32, scale: f32, root: f32) -> f32 {
    if (n == 0u) {
        return 0.0;
    }
    let u = root * scale - 0.5;
    if (!(u > 0.0)) {
        return knot(tab, 0u);
    }
    if (u >= f32(n - 1u)) {
        return knot(tab, n - 1u);
    }
    let i = u32(u);
    let t = u - f32(i);
    let a = knot(tab, i);
    return a + opaque(opaque(knot(tab, i + 1u) - a) * t);
}

