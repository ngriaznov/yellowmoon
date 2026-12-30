// The achromatic gate of C7, for the kernels that run or undo it: the colour kernel and the removal's. It is its own file
// so that it is in no other kernel's module (`tests/shaders_u16_pin.rs` pins the raw front's).

// ---- The achromatic gate (docs/02 C7) ----------------------------------------------------------------

// ym_color::tone::AchromaticGate: g = 1 - smoothstep(from, to, p) of the purity p = (max - min) / max of a linear AWG4
// pixel, held to 2 (the CPU's PURITY_MAX) so that nothing is large (K8). `lo` (the CPU's `from`) and 1 / (to - from) are the lanes of
// `CU.gate` in the colour kernel. Exactly 1.0 for a grey pixel (max == min gives p = 0 and t = 0) and for every p up to `from`. Called only
// where the stage expands (above the C7 knee), so the largest channel is at least the luma,
// over 0.36; a largest channel at or under 0 (never reached) gives 1. The gate is continuous in the pixel.
fn achromatic_gate(rgb: vec3<f32>, lo: f32, inv_span: f32) -> f32 {
    let mx = max(rgb.x, max(rgb.y, rgb.z));
    let mn = min(rgb.x, min(rgb.y, rgb.z));
    if (mx <= 0.0) {
        return 1.0;
    }
    let p = min((mx - mn) / mx, 2.0);
    let t = clamp((p - lo) * inv_span, 0.0, 1.0);
    return 1.0 - t * t * (3.0 - 2.0 * t);
}
