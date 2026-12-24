//! A RAF's lens tables as the types the lens stages take (`docs/39-fuji-raf.md` section 4.3).
//! Nothing calls this yet: RF-05b wires it into the render path.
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
}

fn knots(table: &RadialTable) -> Result<LinearKnots, CpuError> {
    LinearKnots::at_radii(table.radii(), table.values(), table.linear_in_square())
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
    let distortion = lens.source_table().as_ref().map(knots).transpose()?;
    let ca = lens
        .chromatic_aberration
        .as_ref()
        .map(|[red, blue]| {
            Ok::<_, CpuError>([
                knots(&lens.over_output(red))?,
                knots(&lens.over_output(blue))?,
            ])
        })
        .transpose()?;
    Ok(FujiStages {
        vignette: lens
            .vignetting
            .as_ref()
            .map(|t| knots(t).map(VignetteProfile::from_table))
            .transpose()?,
        geometry: LensGeometry::from_knots(frame_w, frame_h, distortion, ca),
    })
}
