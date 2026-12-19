//! The 16-bit raw front must not change when the float front is added (`docs/38` section 32): the
//! text of its shaders is pinned by SHA-256, so a change to it fails here and has to be made on
//! purpose, with the golden renders checked. The float front lives in `front_raw_f32.wgsl` and its own
//! kernel ids.

use sha2::{Digest, Sha256};
use ym_gpu::device::StorageMode;
use ym_gpu::kernels::{KernelId, shader_source};

fn hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// The three source files as they were before DN-05b.
const FILES: [(&str, &str, &str); 3] = [
    (
        "front_raw.wgsl",
        include_str!("../src/shaders/front_raw.wgsl"),
        "7468201339e8523edbeb2b3d02adbd63754d4ade7e7cd16f89fd36bec7990721",
    ),
    (
        "prep.wgsl",
        include_str!("../src/shaders/prep.wgsl"),
        "7a7cc2e22753aef78f1ceedf5602228510e0335bc964e026dfe8b136e8c9c3e1",
    ),
    (
        "sigma.wgsl",
        include_str!("../src/shaders/sigma.wgsl"),
        "fbec1b2b461e72fa486aee11a11148ea8852d0894bd1cde7b0a0c5deb1c67a1c",
    ),
];

/// The assembled modules of the 16-bit kernels in the two storage modes.
const ASSEMBLED: [(KernelId, StorageMode, &str); 6] = [
    (
        KernelId::Prep,
        StorageMode::F32,
        "3fe3f8713b718f16b82cb87490f09f3075db6a79a1327a8e7c78a28ee0926ec8",
    ),
    (
        KernelId::PrepMask,
        StorageMode::F32,
        "c554a2e40ce963c49763c2e21f04fd909781593b00d1167bee00bab2129b7541",
    ),
    (
        KernelId::Sigma,
        StorageMode::F32,
        "182bdeb3b7109c98753b796c24a549671c9f44d39426409c96521902b99ff08f",
    ),
    (
        KernelId::Prep,
        StorageMode::F16Native,
        "f096283fdabf89c04a9c6600500e3ebabe96537449b34f7cdf11e32b973d66d6",
    ),
    (
        KernelId::PrepMask,
        StorageMode::F16Native,
        "7d1e8263b8c85ecde3f0ff85af26f1d255b80dac9daa105cf21e9daf9a33bb71",
    ),
    (
        KernelId::Sigma,
        StorageMode::F16Native,
        "ade0b99bf3500c8c61486c6007e2dea4fe4d2afbda3e42239063c06360cd8e91",
    ),
];

#[test]
fn the_sixteen_bit_shader_sources_are_pinned() {
    for (name, text, want) in FILES {
        assert_eq!(hex(text.as_bytes()), want, "{name} changed");
    }
    for (id, mode, want) in ASSEMBLED {
        let source = shader_source(mode, id);
        assert_eq!(hex(source.as_bytes()), want, "{id:?} in {mode:?} changed");
    }
}

#[test]
fn the_float_kernels_have_their_own_front() {
    for id in [KernelId::PrepF32, KernelId::PrepMaskF32, KernelId::SigmaF32] {
        let source = shader_source(StorageMode::F32, id);
        assert!(source.contains("raw_f32"), "{id:?}");
    }
    for id in [KernelId::Prep, KernelId::PrepMask, KernelId::Sigma] {
        let source = shader_source(StorageMode::F32, id);
        assert!(!source.contains("raw_f32"), "{id:?}");
    }
}
