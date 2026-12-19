// The photo's raw samples on the device for a DNG with floating-point or wide-integer samples
// (`docs/38` section 32): the `f32` values of the file, in the units of its black and white levels.
// `front_raw.wgsl` is the 16-bit twin and stays as it is; the two are never included together.
//
// `DeviceRaw` keeps the samples in one to four slabs of at most one 128 MiB binding each (32 Mi
// samples), cut by sample index and not at a row: sample `i = y * width + x` is in slab
// `i / per_slab` at `i % per_slab`. The four bindings of `front_raw.wgsl` (words 0 and 1, steps 0
// and 1) hold the four slabs: a float photo has no quantisation step plane, so those bindings are
// free. A photo with fewer slabs binds slab 0 in the rest, and the index never reaches them.
// `RawFrame` is the block of `front_raw.wgsl` as it is: `dims.z` is the samples per slab here (the
// first row of the second slab there) and `dims.w`, the quantisation mode, is always 0.
//
// A kernel that includes this file declares the uniform `pu` with a member `fr: RawFrame` (and the
// zero word of `front_opaque.wgsl`) and uses bindings 1 to 4 for these buffers.

struct RawFrame {
    dims: vec4<u32>,   // width, height, samples per slab, 0 (no quantisation step)
    black: vec4<f32>,  // black level per CFA position of the frame, 2 * (y & 1) + (x & 1), file units
    inv: vec4<f32>,    // 1 / (white - black), as the CPU forms it in f32
    white: vec4<f32>,
    clip: vec4<f32>,   // QSTEP_MARGIN, CLIP_FRACTION, 0, 0
    qtab: array<vec4<f32>, 64>,
};

@group(0) @binding(1) var<storage, read> raw0: array<u32>;
@group(0) @binding(2) var<storage, read> raw1: array<u32>;
@group(0) @binding(3) var<storage, read> raw2: array<u32>;
@group(0) @binding(4) var<storage, read> raw3: array<u32>;

// The sample of photosite (x, y) of the frame, in file units.
fn raw_f32(x: u32, y: u32) -> f32 {
    let i = y * pu.fr.dims.x + x;
    let s = i / pu.fr.dims.z;
    let j = i - s * pu.fr.dims.z;
    var bits: u32;
    if (s == 0u) {
        bits = raw0[j];
    } else if (s == 1u) {
        bits = raw1[j];
    } else if (s == 2u) {
        bits = raw2[j];
    } else {
        bits = raw3[j];
    }
    return bitcast<f32>(bits);
}

// R1's clip rule, as `cpu::normalize` writes it for a frame without a step plane:
// `(raw - black) * inv >= 0.995`.
fn is_clipped(x: u32, y: u32) -> bool {
    let p = 2u * (y & 1u) + (x & 1u);
    let v = raw_f32(x, y);
    let n = opaque((v - pu.fr.black[p]) * pu.fr.inv[p]);
    return n >= pu.fr.clip.y;
}

// R1 for one photosite: `max((raw - black) * inv, floor)`.
fn normalised(x: u32, y: u32, floor_v: f32) -> f32 {
    let p = 2u * (y & 1u) + (x & 1u);
    let v = raw_f32(x, y);
    return max(opaque((v - pu.fr.black[p]) * pu.fr.inv[p]), floor_v);
}
