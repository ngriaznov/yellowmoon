//! Everything per pixel after C1 to C6: the CPU reference of the colour chain from the fused
//! matrix to display code values (stages C7 to C13) (`docs/02-colour-pipeline.md` sections Stage
//! order, C7 to C13).
//!
//! This is the function the CPU fallback path runs and every GPU kernel is parity-tested against.
//! It reuses the finished stage modules and adds no colour maths of its own:
//!
//! | Stage | Module |
//! |---|---|
//! | C1 to C6 (fused 3x3, supplied by the caller) | [`crate::chain`] (the matrix is taken as `[[f64; 3]; 3]`) |
//! | C7 highlight range and low-light toe | [`crate::tone`] |
//! | C8 LogC4 encode | [`crate::logc`] |
//! | The nodes: trims, C9 primary grade, C9b colour warp, C11 curve, in the plan's order | [`node`], [`trim`], [`crate::plan`], [`crate::grade`], [`crate::warp`], [`crate::curve`] |
//! | C10 look (CDL, LUT, intensity), in the Output | [`crate::look`] |
//! | C12 display transform | [`cine::CineRendering`], the cine rendering |
//! | C13 display encode and dither | [`crate::encode`] |
//!
//! # Pieces
//!
//! * [`cine::CineRendering`] (C12): the cine rendering, forward and inverse.
//! * [`OutputTarget`]: Viewport (Display P3), sRGB, Display P3 or Rec.2020, the rows of the C12 table.
//! * [`ChainParams`] and [`ColorChain`]: an immutable, prepared per-photo chain. Methods work on one
//!   pixel ([`ColorChain::apply_pixel`], [`ColorChain::apply_to_display_linear`],
//!   [`ColorChain::apply_dng_pixel`], [`ColorChain::apply_before_pixel`], [`ColorChain::trace`]) or on
//!   whole buffers ([`Frame`], [`Layout`]) split into row bands over scoped threads.
//!
//! # Order of the stages
//!
//! ```text
//! camera RGB --M--> linear AWG4 --C7--> --C8--> LogC4 --{ trims, C9, C9b, C11 }* --C10 look--> --C12--> --C13--> code values
//!                   (M is C1..C6)       L = luma of the linear values entering C8 (docs/02, C9)
//! ```
//!
//! The braces are one corrector node; the chain runs the nodes of its [`crate::plan::Plan`] in order
//! (Main alone for the default graph), and then the look, once. The curve moved in front of the look
//! with the nodes (pipeline 0.9.0; until 0.8.2 the order was C9, C9b, C10, C11).
//!
//! A look that **includes display rendering** (LogC3 to Rec.709) replaces C12 (`docs/02`, C10):
//! `nodes -> { our C12, look LUT } -> blend in display-linear`. Both branches start from the same output
//! of the nodes, and the blend uses the look intensity. [`StageTrace`] shows where each value lands for
//! both kinds of look.
//!
//! # Conventions
//!
//! * **American spelling in identifiers.** The chain type is [`ColorChain`], not `ColourChain`.
//! * **f64 throughout.** Buffers are f32 on the way in and out (the layout of
//!   `ym_gpu::cpu::RgbImage`: planar, all red samples, then green, then blue) and every pixel is
//!   computed in f64.
//! * **Deterministic.** Pixels are independent, so the result does not depend on the thread count,
//!   the band size or the order bands run in. Dither uses absolute output pixel coordinates (the
//!   `origin` argument of the 8-bit methods), so tiled and whole-image renders agree bit for bit.
//! * **Non-finite input.** A NaN camera sample counts as 0 and infinities are limited to +-1e30, so
//!   the output is always a defined code value.
//! * **Before view.** The camera default rendering, outside the stages above. See [`BeforePoint`],
//!   [`crate::camera_default`] and [`ColorChain::apply_before_pixel`].

mod chain;
pub mod cine;
mod dng_inverse;
mod frame;
pub mod mix;
pub mod node;
mod transform;
pub mod trim;

pub use chain::{BeforePoint, ChainParams, ColorChain, LookSetting, PlanState, StageTrace, View};
pub use dng_inverse::DNG_SCENE_LIMIT;
pub use frame::{Frame, Layout};
pub use mix::{BlendMode, JoinParams};
pub use node::{
    CorrectorStep, FilmStep, MainNode, NodeParams, NodeSet, RelightShow, RelightStep, UniformStep,
    key_blend,
};
pub use trim::Trim;

use crate::encode::OutputSpace;

/// Why a chain or a buffer was rejected.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum DisplayError {
    /// The fused colour matrix has a NaN or infinite entry.
    #[error("the fused colour matrix contains a value that is not a finite number")]
    NonFiniteMatrix,
    /// A buffer does not hold three samples per pixel.
    #[error("buffer holds {got} samples but {width} x {height} pixels need {expected}")]
    BadBuffer {
        /// Samples supplied.
        got: usize,
        /// Samples required.
        expected: usize,
        /// Image width in pixels.
        width: usize,
        /// Image height in pixels.
        height: usize,
    },
    /// The image is so large that its sample count overflows `usize`.
    #[error("an image of {width} x {height} pixels is too large")]
    TooLarge {
        /// Image width in pixels.
        width: usize,
        /// Image height in pixels.
        height: usize,
    },
    /// The plan runs a corrector the chain has no parameters for.
    #[error("the plan runs node {0}, which the chain has no parameters for")]
    MissingNode(u32),
}

/// One of the four display outputs of the table in `docs/02` section C12.
///
/// `Viewport` and `DisplayP3` are the same colours (Display P3 primaries, sRGB transfer); they differ only
/// in what the caller means by them (the on-screen viewport against a P3 export file). The cine rendering
/// runs its gamut stage on each output's own primaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OutputTarget {
    /// The viewport: Display P3 primaries, sRGB transfer.
    Viewport,
    /// sRGB export: Rec.709 primaries, sRGB transfer.
    Srgb,
    /// Display P3 export: P3-D65 primaries, sRGB transfer.
    DisplayP3,
    /// Rec.2020 export: Rec.2020 primaries, BT.1886 (gamma 2.4) transfer.
    Rec2020,
}

impl OutputTarget {
    /// All four targets, in the order of the spec table.
    pub const ALL: [OutputTarget; 4] = [
        OutputTarget::Viewport,
        OutputTarget::Srgb,
        OutputTarget::DisplayP3,
        OutputTarget::Rec2020,
    ];

    /// The C13 colour space (primaries and transfer) this target is encoded in.
    #[must_use]
    pub fn space(self) -> OutputSpace {
        match self {
            Self::Viewport | Self::DisplayP3 => OutputSpace::DisplayP3,
            Self::Srgb => OutputSpace::Srgb,
            Self::Rec2020 => OutputSpace::Rec2020,
        }
    }

    /// A stable lower-case name (`viewport`, `srgb`, `display_p3`, `rec2020`).
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Viewport => "viewport",
            Self::Srgb => "srgb",
            Self::DisplayP3 => "display_p3",
            Self::Rec2020 => "rec2020",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets_map_to_the_matching_space_and_name() {
        assert_eq!(OutputTarget::Viewport.space(), OutputSpace::DisplayP3);
        assert_eq!(OutputTarget::DisplayP3.space(), OutputSpace::DisplayP3);
        assert_eq!(OutputTarget::Srgb.space(), OutputSpace::Srgb);
        assert_eq!(OutputTarget::Rec2020.space(), OutputSpace::Rec2020);
        assert_eq!(OutputTarget::Rec2020.name(), "rec2020");
        assert_eq!(OutputTarget::Viewport.name(), "viewport");
        assert_eq!(OutputTarget::Srgb.name(), "srgb");
        assert_eq!(OutputTarget::DisplayP3.name(), "display_p3");
    }
}
