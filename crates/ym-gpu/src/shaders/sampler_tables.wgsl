// The positions of a grid without a perspective correction: one entry of the column table and one of the row table.

struct PosEntry {
    i: vec2<i32>,       // integer parts of the contribution to the source x and y
    f: vec2<f32>,       // fractions, in [0, 1)
};

@group(0) @binding(2) var<storage, read> cols: array<PosEntry>;
@group(0) @binding(3) var<storage, read> rows: array<PosEntry>;

// The position, without the bend, of sub-sample (i, j) of `taps` a side of the window's pixel (x, y).
fn base_pos(x: u32, y: u32, i: u32, j: u32, taps: u32) -> Pos {
    let ce = cols[x * taps + i];
    let re = rows[y * taps + j];
    return Pos(ce.i + re.i, ce.f + re.f);
}

// Without a correction the filters are as they are.
fn widening(x: u32, y: u32) -> vec2<f32> {
    return vec2<f32>(1.0);
}

fn take_cr(pi: vec2<i32>, pf: vec2<f32>, r: vec2<f32>) -> vec3<f32> {
    return vec3<f32>(sample_cr(0u, pi, pf), sample_cr(1u, pi, pf), sample_cr(2u, pi, pf));
}

fn take_bil(pi: vec2<i32>, pf: vec2<f32>, r: vec2<f32>) -> vec3<f32> {
    return vec3<f32>(sample_bil(0u, pi, pf), sample_bil(1u, pi, pf), sample_bil(2u, pi, pf));
}
