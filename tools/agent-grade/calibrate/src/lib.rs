//! Makes the two measured tables of the Reference Grade agent, `data/agent-grade/effects.json` (what one step of
//! each control does to a neutral and to skin) and `hue_map.json` (the node hue that gives a displayed hue)
//! (`docs/35` section 6.5 and section 16, AG-07).
//!
//! The input is a synthetic patch scene ([`scene`]) written as an ARW file. It is developed through the real `ym`
//! binary on the CPU path and measured on the displayed picture (16-bit sRGB PNG, [`lab`]). No photograph, no
//! measured data and nothing from outside the repository goes in, and the run is deterministic: the same `ym`
//! gives the same tables byte for byte.

#![warn(missing_docs)]

pub mod effects;
pub mod huemap;
pub mod lab;
pub mod probe;
pub mod scene;
