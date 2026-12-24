fn cr_weights(t: f32) -> vec4<f32> {
    let t2 = opaque(t * t);
    let t3 = opaque(t2 * t);
    let w0 = opaque(opaque(opaque(-0.5 * t3) + t2) - opaque(0.5 * t));
    let w1 = opaque(opaque(opaque(1.5 * t3) - opaque(2.5 * t2)) + 1.0);
    let w2 = opaque(opaque(opaque(-1.5 * t3) + opaque(2.0 * t2)) + opaque(0.5 * t));
    let w3 = opaque(opaque(0.5 * t3) - opaque(0.5 * t2));
    return vec4<f32>(w0, w1, w2, w3);
}

fn tap(plane: u32, x: i32, y: i32) -> f32 {
    let cx = u32(clamp(x, 0, i32(pu.src.x) - 1));
    let cy = u32(clamp(y, 0, i32(pu.src.y) - 1));
    return src[plane * pu.src.w + cy * pu.src.z + cx];
}

// The Catmull-Rom sample of plane `plane` at the pixel (ix, iy) of the source plus the displacement
// (ex, ey) (the CPU's `sample_catmull_rom` at position `ix + 0.5 + e`).
fn sample(plane: u32, ix: i32, iy: i32, ex: f32, ey: f32) -> f32 {
    let fx = floor(ex);
    let fy = floor(ey);
    let wx = cr_weights(ex - fx);
    let wy = cr_weights(ey - fy);
    let i0 = ix + i32(fx);
    let j0 = iy + i32(fy);
    var acc = 0.0;
    for (var k = 0; k < 4; k = k + 1) {
        let b = j0 - 1 + k;
        let p0 = opaque(wx.x * tap(plane, i0 - 1, b));
        let p1 = opaque(wx.y * tap(plane, i0, b));
        let p2 = opaque(wx.z * tap(plane, i0 + 1, b));
        let p3 = opaque(wx.w * tap(plane, i0 + 2, b));
        let row = opaque(opaque(opaque(p0 + p1) + p2) + p3);
        acc = opaque(acc + opaque(wy[k] * row));
    }
    return acc;
}

fn lens_main(gid: vec3<u32>) {
    if (i32(gid.x) >= pu.out.z || i32(gid.y) >= pu.out.w) {
        return;
    }
    let nd = u32(pu.fr.z);
    let nc = u32(pu.fr.w);
    var root: f32;
    var dx: f32;
    var dy: f32;
    var ix: i32;
    var iy: i32;
    var fx = 0.0;
    var fy = 0.0;
    if (!grid_on(pu.g)) {
        let x2 = pu.fr.x + 2 * i32(gid.x);
        let y2 = pu.fr.y + 2 * i32(gid.y);
        let s2 = u32(abs(x2)) * u32(abs(x2)) + u32(abs(y2)) * u32(abs(y2));
        root = sqrt(f32(s2));
        dx = 0.5 * f32(x2);
        dy = 0.5 * f32(y2);
        ix = pu.out.x + i32(gid.x);
        iy = pu.out.y + i32(gid.y);
    } else {
        // The output pixel's position in stored pixels: an exact integer and a remainder per axis.
        let ax = pu.g.first.x + i32(gid.x);
        let ay = pu.g.first.y + i32(gid.y);
        let bx = axis_base(ax, pu.g.scale.x, pu.g.scale.y);
        let by = axis_base(ay, pu.g.scale.z, pu.g.scale.w);
        fx = bx.y;
        fy = by.y;
        ix = pu.g.first.z - pu.g.src0.x + i32(bx.x);
        iy = pu.g.first.w - pu.g.src0.y + i32(by.x);
        let x2 = f32(pu.g.src0.z + 2 * i32(bx.x)) + 2.0 * fx;
        let y2 = f32(pu.g.src0.w + 2 * i32(by.x)) + 2.0 * fy;
        root = sqrt(x2 * x2 + y2 * y2);
        dx = 0.5 * x2;
        dy = 0.5 * y2;
    }
    let f1 = factor_minus_one(0u, nd, pu.k.x, root);
    var kr = 0.0;
    var kb = 0.0;
    if (pu.flags.x != 0u) {
        kr = factor_minus_one(1u, nc, pu.k.y, root);
        kb = factor_minus_one(2u, nc, pu.k.y, root);
    }
    // F K - 1 = (F - 1) + (K - 1) + (F - 1)(K - 1).
    let fr1 = opaque(opaque(f1 + kr) + opaque(f1 * kr));
    let fb1 = opaque(opaque(f1 + kb) + opaque(f1 * kb));
    let o = gid.y * pu.dst.x + gid.x;
    if (!grid_on(pu.g)) {
        dst[o] = sample(0u, ix, iy, opaque(dx * fr1), opaque(dy * fr1));
        dst[pu.dst.y + o] = sample(1u, ix, iy, opaque(dx * f1), opaque(dy * f1));
        dst[2u * pu.dst.y + o] = sample(2u, ix, iy, opaque(dx * fb1), opaque(dy * fb1));
        return;
    }
    // The position is the output pixel's plus the displacement; a binned frame's mean stagger moves it.
    let ex = array<f32, 3>(fx + dx * fr1 - pu.g.mean.x, fx + dx * f1 - pu.g.mean.x, fx + dx * fb1 - pu.g.mean.x);
    let ey = array<f32, 3>(fy + dy * fr1 - pu.g.mean.y, fy + dy * f1 - pu.g.mean.y, fy + dy * fb1 - pu.g.mean.y);
    for (var c = 0u; c < 3u; c = c + 1u) {
        var v: f32;
        if (grid_staggered(pu.g)) {
            v = sample_stagger(c, ix, iy, ex[c], ey[c], pu.g);
        } else {
            v = sample(c, ix, iy, ex[c], ey[c]);
        }
        dst[c * pu.dst.y + o] = v;
    }
}
