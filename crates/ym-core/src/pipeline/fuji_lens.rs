//! A RAF's lens tables as the types the lens stages take (`docs/39-fuji-raf.md` section 4.3).
//! The render plan (`pipeline::raw`) takes its R3 profile and its geometry from here, for the full
//! frame and again for a binned one.
//!
//! The tables are functions of the radius over the half-diagonal of the crop, so the geometry
//! holds at any binning: call [`fuji_lens_stages`] again with the binned frame's size.
//!
//! * Vignetting is read at the raw radius, where R3 runs: the table is taken as it is.
//! * [`LensGeometry`] wants its factors over the output radius, so distortion and CA are
//!   tabulated there ([`FujiLensCorrection::over_output`]). The curves of the mosaic CA step
//!   (R5b) then come from the geometry, as for Sony
//!   ([`LensGeometry::with_ca_on_mosaic`], [`LensGeometry::mosaic_ca_curves`]).
//!   Without distortion the output is the raw, and the CA tables are taken as they are.
//! * A Fujifilm table has no zoom of its own. With barrel distortion the corrected raw is larger
//!   than the frame, so the output radius is scaled until the frame holds the whole of it:
//!   `F'(r) = s F(s r)` and `K'(r) = K(s r)`, `s >= 1` ([`FujiStages::zoom`]).

use ym_gpu::cpu::CpuError;
use ym_gpu::cpu::lens::{LensGeometry, LensSwitches};
use ym_gpu::cpu::spline::LinearKnots;
use ym_gpu::cpu::vignette::VignetteProfile;
use ym_raw::raf::{FujiLensCorrection, RadialTable};

/// What the lens stages take for one RAF.
#[derive(Clone, Debug)]
pub struct FujiStages {
    /// R3; `None` without a vignetting table or with lens corrections off.
    pub vignette: Option<VignetteProfile>,
    /// R5b and R9, not yet cropped: apply [`LensGeometry::with_auto_crop`] and then
    /// [`LensGeometry::with_ca_on_mosaic`], as for a Sony file.
    pub geometry: LensGeometry,
    /// The scale `s` of the output radius in `geometry`: the largest at which no output pixel is
    /// sampled outside the frame, at least 1. It is 1 without distortion and where the unscaled
    /// frame already reaches outside (pincushion).
    pub zoom: f64,
}

/// The steps of the search for the zoom.
const ZOOM_BISECTIONS: u32 = 40;
/// No table within the reader's limits needs more.
const MAX_ZOOM: f64 = 2.0;

/// `table` over the output radius of a picture scaled by `zoom`: the knots move to `radius / zoom`
/// and the values are multiplied by `gain` (`zoom` for the distortion, 1 for a CA ratio). Linear
/// in the radius or in its square stays so.
fn knots(table: &RadialTable, zoom: f64, gain: f64) -> Result<LinearKnots, CpuError> {
    let radii: Vec<f64> = table.radii().iter().map(|r| r / zoom).collect();
    let values: Vec<f64> = table.values().iter().map(|v| v * gain).collect();
    LinearKnots::at_radii(&radii, &values, table.linear_in_square())
}

/// The stages of `lens` for a `frame_w x frame_h` mosaic (the RAF's crop, or a binning of it).
/// The switches work as for Sony: `lens_corrections` covers distortion and vignetting,
/// `chromatic_aberration` the CA.
///
/// # Errors
///
/// [`CpuError`] for a table that is not a table of knots; the reader of `ym-raw` makes none.
pub fn fuji_lens_stages(
    lens: &FujiLensCorrection,
    frame_w: usize,
    frame_h: usize,
    switches: LensSwitches,
) -> Result<FujiStages, CpuError> {
    let lens = FujiLensCorrection {
        distortion: lens
            .distortion
            .clone()
            .filter(|_| switches.lens_corrections),
        chromatic_aberration: lens
            .chromatic_aberration
            .clone()
            .filter(|_| switches.chromatic_aberration),
        vignetting: lens
            .vignetting
            .clone()
            .filter(|_| switches.lens_corrections),
    };
    let distortion = lens.source_table();
    let ca = lens
        .chromatic_aberration
        .as_ref()
        .map(|[red, blue]| [lens.over_output(red), lens.over_output(blue)]);
    let geometry = |zoom: f64| -> Result<LensGeometry, CpuError> {
        Ok(LensGeometry::from_knots(
            frame_w,
            frame_h,
            distortion
                .as_ref()
                .map(|t| knots(t, zoom, zoom))
                .transpose()?,
            ca.as_ref()
                .map(|[red, blue]| {
                    Ok::<_, CpuError>([knots(red, zoom, 1.0)?, knots(blue, zoom, 1.0)?])
                })
                .transpose()?,
        ))
    };
    // The source radius grows with the zoom (the reader refuses a table that folds), so the
    // largest zoom that stays inside the frame is found by bisection.
    let mut zoom = 1.0;
    if distortion.is_some() && geometry(zoom)?.frame_is_valid() {
        let mut beyond = MAX_ZOOM;
        for _ in 0..ZOOM_BISECTIONS {
            let middle = 0.5 * (zoom + beyond);
            if geometry(middle)?.frame_is_valid() {
                zoom = middle;
            } else {
                beyond = middle;
            }
        }
    }
    Ok(FujiStages {
        vignette: lens
            .vignetting
            .as_ref()
            .map(|t| knots(t, 1.0, 1.0).map(VignetteProfile::from_table))
            .transpose()?,
        geometry: geometry(zoom)?,
        zoom,
    })
}
