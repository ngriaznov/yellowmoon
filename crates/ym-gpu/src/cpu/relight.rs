//! The Relight node's light map on the CPU, the twin of the device's kernel (`crate::kernels::relight`, `docs/36-relight.md`
//! section 4.2).
//!
//! It makes `L` from the same inputs the kernel reads, the surface planes' u16 codes, with the oracle itself
//! ([`ym_color::relight::LightMap::at`], f64): the normal rebuilt from the codes of `nx` and `ny`, the sky from its code, and the
//! light's law. The kernel is held to it within 1e-5 (`tests/gpu_relight.rs`). Directional reads no place ([`light_plane`]); Point and Spot
//! read the pixel's place `P = rho (a, b, -f~)`, `rho` from its code and `(a, b)` from the pixel's place in the photo frame the sampler
//! wrote ([`light_plane_placed`]).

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
        nx.len() == ny.len() && nx.len() == sky.len() && vis.is_none_or(|v| v.len() == nx.len()),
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

/// Where the pixels are, for the light types that read a place (Point and Spot): the `rho` plane's codes, each pixel's place in the
/// photo frame (the sampler's two position planes, shares of the frame), the photo's aspect and the focal length.
#[derive(Debug, Clone, Copy)]
pub struct PlacedPlanes<'a> {
    /// The `rho` plane's codes.
    pub rho: &'a [u16],
    /// The pixels' places in the photo frame, `x` first: `2 * n` samples, all the x then all the y (the sampler's planes 4 and 5).
    pub pos: &'a [f32],
    /// The photo's width and height over its long edge.
    pub aspect: [f64; 2],
    /// The focal length in long edges.
    pub f_tilde: f64,
}

/// [`light_plane`] for every type: with a pixel's place when the light reads one. The place is the one the chain's CPU path works
/// out (`ColorChain::relight_light`): `(a, b) = (pos - 1/2) * aspect`, `P = rho (a, b, -f~)`.
///
/// # Panics
///
/// When the planes are not of one length: a mistake of the caller.
#[must_use]
pub fn light_plane_placed(
    map: &LightMap,
    nx: &[u16],
    ny: &[u16],
    sky: &[u16],
    placed: &PlacedPlanes<'_>,
) -> Vec<f64> {
    let n = nx.len();
    assert!(
        ny.len() == n && sky.len() == n && placed.rho.len() == n && placed.pos.len() == 2 * n,
        "the planes of a light map are of one size"
    );
    (0..n)
        .map(|i| {
            let rho = ym_color::relight_surface::decode_rho(placed.rho[i]);
            let a = (f64::from(placed.pos[i]) - 0.5) * placed.aspect[0];
            let b = (f64::from(placed.pos[n + i]) - 0.5) * placed.aspect[1];
            map.at(
                normal_of(nx[i], ny[i]),
                [rho * a, rho * b, -rho * placed.f_tilde],
                f64::from(sky[i]) / ym_color::mask_raster::PLANE_ONE,
                None,
            )
        })
        .collect()
}
