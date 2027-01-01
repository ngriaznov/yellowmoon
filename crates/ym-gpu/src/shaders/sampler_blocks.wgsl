// The positions of a grid under a perspective correction (docs/40 section 2.4): the map from output to buffer
// positions is projective, not a sum of a column's and a row's part. About any point u0 it is again projective,
//
//     p(u0 + d) = p0 + J d / (1 + g . d)
//
// exactly. The host gives p0 (an integer and a fraction), J and g in f64 for one point of every block of
// su.bk.w x su.bk.w absolute output pixels (32, halved while the grid shrinks the photo:
// `SamplerGrid::perspective_block_px`), and the kernel adds a displacement of some tens of
// pixels to p0 in f32, so no f32 value of order 1e4 occurs (D4). A block's entry depends on the grid and the
// block alone, and d on the absolute position alone, so a tile and the whole frame give a pixel the same bits (D5).

struct Block {
    i: vec2<i32>,       // p0, integer part, less the source window's origin
    f: vec2<f32>,       // its fraction
    j: vec4<f32>,       // J, row-major
    g: vec2<f32>,
    c: vec2<f32>,       // u0 less the block's first output position, a multiple of 1/8
};

@group(0) @binding(2) var<storage, read> blocks: array<Block>;

// The position, without the bend, of sub-sample (i, j) of `taps` a side of the window's pixel (x, y).
fn base_pos(x: u32, y: u32, i: u32, j: u32, taps: u32) -> Pos {
    let at = su.bk.xy + vec2<u32>(x, y);
    let b = blocks[(at.y / su.bk.w) * su.bk.z + at.x / su.bk.w];
    let sub = (vec2<f32>(f32(i), f32(j)) + 0.5) / f32(taps);
    let d = (vec2<f32>(at % vec2<u32>(su.bk.w)) - b.c) + sub;
    let w = 1.0 + (b.g.x * d.x + b.g.y * d.y);
    let q = vec2<f32>(b.j.x * d.x + b.j.y * d.y, b.j.z * d.x + b.j.w * d.y) / w;
    let moved = b.f + q;
    let fl = floor(moved);
    return Pos(b.i + vec2<i32>(fl), moved - fl);
}
