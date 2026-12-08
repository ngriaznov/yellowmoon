//! What the Reference Grade agent reads (`docs/35` section 6.5, AG-07): the **brief**, the node
//! **catalogue** generated from the settings schema, the catalogue's **additions**, and the two measured
//! **tables** (control strengths and the hue map).
//!
//! The brief, the additions and the tables are our own files in `data/agent-grade/`, built into the program
//! with `include_str!`, so that the app and `ym` read the same bytes whatever folder they find their data in
//! (`docs/35` section 16, decision 44). The catalogue is made at run time from the schema compiled into the
//! core ([`catalog::SETTINGS_SCHEMA`]), restricted to what this computer can make ([`Availability`]).
//!
//! The grade service (AG-09) puts them in each round's request: [`brief`] is the system text,
//! [`catalogue_for`] and [`Tables::text`] are two text parts.

pub mod catalog;
pub mod tables;

pub use catalog::{
    Availability, Catalogue, CatalogueError, Example, SETTINGS_SCHEMA, catalogue_for, compact,
    generate, is_not_offered,
};
pub use tables::{ControlEffect, Effect, Effects, HueMap, Lab, Tables, TablesError, version_older};

/// The agent's brief (`data/agent-grade/brief.md`): how to grade to a reference in the rounds of `docs/35`
/// section 5. The system text of every round.
pub const BRIEF: &str = include_str!("../../../../data/agent-grade/brief.md");

/// The additions to the catalogue (`data/agent-grade/catalog-additions.md`): the facts the schema does not
/// carry.
pub const CATALOG_ADDITIONS: &str =
    include_str!("../../../../data/agent-grade/catalog-additions.md");

/// `data/agent-grade/effects.json`, as shipped.
pub const EFFECTS_JSON: &str = include_str!("../../../../data/agent-grade/effects.json");

/// `data/agent-grade/hue_map.json`, as shipped.
pub const HUE_MAP_JSON: &str = include_str!("../../../../data/agent-grade/hue_map.json");

/// The brief, the system text of every round.
#[must_use]
pub fn brief() -> &'static str {
    BRIEF
}

/// The catalogue's additions.
#[must_use]
pub fn catalogue_additions() -> &'static str {
    CATALOG_ADDITIONS
}

/// The text "Control strengths and hue map" of the tables built into the program, which the agent reads each
/// round (`docs/35` section 5.2).
///
/// # Errors
///
/// [`TablesError`] when the shipped files do not parse (a build error that a test catches).
pub fn tables_text() -> Result<String, TablesError> {
    Ok(Tables::builtin()?.text())
}
