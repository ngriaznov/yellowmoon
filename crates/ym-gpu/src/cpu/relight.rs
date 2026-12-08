//! The Relight node's light map on the CPU, the twin of the device's kernel (`crate::kernels::relight`, `docs/36-relight.md`
//! section 4.2).
//!
//! It makes `L` from the same inputs the kernel reads, the surface planes' u16 codes, with the oracle itself
//! ([`ym_color::relight::LightMap::at`], f64): the normal rebuilt from the codes of `nx` and `ny`, the sky from its code, and the
//! light's law. The kernel is held to it within 1e-5 (`tests/gpu_relight.rs`). The pixel's place `P` (Point and Spot) is not read
//! here yet: Directional does not use it (RL-09 brings it with its branch).

use ym_color::relight::LightMap;
use ym_color::relight_surface::normal_of;

/// One plane of `L` in f64, row-major, from the codes of the planes `nx`, `ny` and `sky` (each one code a pixel).
///
/// # Panics
///
/// When the three planes are not of one length: a mistake of the caller.
#[must_use]
pub fn light_plane(map: &LightMap, nx: &[u16], ny: &[u16], sky: &[u16]) -> Vec<f64> {
    light_plane_vis(map, nx, ny, sky, None)
}

/// [`light_plane`] with the codes of the visibility plane `v` (a Fill with Occlusion above 0 reads them; the other lights do not).
///
/// # Panics
///
/// When the planes are not of one length: a mistake of the caller.
#[must_use]
pub fn light_plane_vis(
    map: &LightMap,
    nx: &[u16],
    ny: &[u16],
    sky: &[u16],
    vis: Option<&[u16]>,
) -> Vec<f64> {
    assert!(
        nx.len() == ny.len()
            && nx.len() == sky.len()
            && vis.is_none_or(|v| v.len() == nx.len()),
        "the planes of a light map are of one size"
    );
    nx.iter()
        .zip(ny)
        .zip(sky)
        .enumerate()
        .map(|(i, ((&x, &y), &s))| {
            map.at(
                normal_of(x, y),
                [0.0; 3],
                f64::from(s) / ym_color::mask_raster::PLANE_ONE,
                vis.map(|v| f64::from(v[i]) / ym_color::mask_raster::PLANE_ONE),
            )
        })
        .collect()
}
