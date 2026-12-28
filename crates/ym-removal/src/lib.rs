//! Object Removal on the CPU (`docs/37-object-removal.md`).
//!
//! This crate holds the node's maths that does not depend on the settings types of `ym-core`: it takes plain
//! inputs (strokes, a spot, an object mask) and gives plain results. Task OR-05 is [`holes`]: from a selection
//! to the hole `H`, the filled area `H_d`, the pieces with their thickness and length, the Auto rule's method
//! for each piece, and the hole limits.
//!
//! Everything is `f64`, has no random part and gives the same answer on any thread count (it is single
//! threaded) and, for the shapes the spec names, at any analysis resolution.

pub mod analysis;
pub mod fill;
pub mod heal;
pub mod holes;
pub mod ring;
pub mod skin;

/// The version of the rules' constants (`docs/37` section 8): the analysis key holds it, so a change of a
/// constant of [`holes`] (or of the search and Fill, in their tasks) makes the fields again. OR-05 set it to 1; OR-07b moved it to 2 (the band of a piece thinner than 3 px is widened to 1.5 px); OR-F5 to 3 (the rim
/// bands leave out the other holes themselves and no margin round them, a Heal's band pixel counts only with a source outside every
/// hole, and a rim sample without a band is interpolated along the rim; the ladder of OR-F4, unreleased with it, is under the same number).
pub const REMOVAL_RULES_VERSION: u32 = 3;
