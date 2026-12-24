// R9 lens resample: the GPU port of `cpu::resample::resample_lens` (`docs/05-raw-processing.md`
// section R9). One Catmull-Rom resample per colour plane from the output pixel to the source position
// the lens tables give: distortion `F(r)` for all three planes, the lateral CA factors `K_red(r)` and
// `K_blue(r)` for red and blue (only when the geometry keeps its CA in R9; with the CA on the mosaic
// the factors are 1), edge pixels replicated at the edge of the source image.
//
//   source = centre + d F K,   d = pixel centre - centre,   r = |d| / half diagonal of the source frame
//
// Positions are kept small (D4): the source position is the output position plus the displacement
// `d (F K - 1)`, so the integer pixel index is added to the fraction of the displacement and no float
// ever holds a position of the order of the frame size. The factors are the tables minus one, which
// the host forms exactly (`d_i 2^-14`, `ca_i 2^-21`), interpolated linearly in `u = r (n - 1) - 0.5`
// as `LinearKnots::eval` does; the offset from the centre is the exact integer `X = 2 x + 1 - width`
// (twice the offset), the radius `sqrt(X^2 + Y^2) / hypot(width, height)`.
//
// Bindings: 0 uniform, 1 the source planes, 2 the output planes.

struct LensU {
    zero: vec4<u32>,   // always +0.0 bits
    src: vec4<u32>,    // source width, height, row stride, plane length
    out: vec4<i32>,    // source column and row of the first output pixel's centre (output - source origin), output width, height
    dst: vec4<u32>,    // output row stride, plane length, 0, 0
    fr: vec4<i32>,     // doubled offset of the first pixel's centre from the frame centre (x, y), knots of the distortion, of one CA curve
    flags: vec4<u32>,  // the CA is applied here (1) or on the mosaic (0)
    k: vec4<f32>,      // (n_distortion - 1) / hypot, (n_ca - 1) / hypot
    dist: array<vec4<f32>, 8>,   // F_i - 1
    car: array<vec4<f32>, 8>,    // K_red,i - 1
    cab: array<vec4<f32>, 8>,    // K_blue,i - 1
    g: GridU,          // DefaultScale and the staggered layout (grid.wgsl); off for every ARW
};

@group(0) @binding(0) var<uniform> pu: LensU;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

