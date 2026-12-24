//! Camera profile registry: loads `data/cameras/**` and answers "which profile does this body get?".
//!
//! Lookup order is exact model ID, then same-sensor sibling, then the default profile (A7R IV);
//! a Sony file is never refused for lack of a profile.
//!
//! Fujifilm bodies are found by make and model string ([`named`]); a Fujifilm file takes a Fujifilm
//! profile, never the A7R IV. [`camera_matrix`] and [`file_white`] give what their RAF files do not carry
//! (`docs/39-fuji-raf.md` section 3).
//!
//! [`color_matrices`] holds the body D65 colour matrices of the Before view (the camera default
//! rendering, `docs/02`), embedded from `data/cameras/color-matrices.json`.
//!
//! Specs: `docs/03-camera-profiles.md` (detection, lookup, profile files, tests); the JSON schema
//! lives in `crates/ym-profiles/schema/`.

#![warn(missing_docs)]

pub mod camera_matrix;
pub mod color_matrices;
pub mod detect;
pub mod file_white;
pub mod named;
pub mod profile;
pub mod registry;
