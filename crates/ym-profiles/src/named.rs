//! Bodies found by make and model string instead of a maker-note ID: the Fujifilm X and GFX cameras
//! (`docs/39-fuji-raf.md` section 3). The list in `registry.json` (`named_bodies`, `maker_defaults`) is the one
//! list of supported bodies; [`Registry::named_bodies_of`] gives it to the reader and the interface.

use serde::{Deserialize, Serialize};

use crate::profile::ProfileId;
use crate::registry::{BodyMatch, Registry, RegistryError};

/// A body found by make and model string.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedBody {
    /// The maker (`FUJIFILM`).
    pub make: String,
    /// The model string as the camera writes it (`X-T30 II`, `GFX100S`).
    pub model: String,
    /// Display name (`Fujifilm X-T30 II`).
    pub body: String,
    /// The profile it uses.
    pub profile: ProfileId,
    /// How the body relates to the profile.
    #[serde(rename = "match")]
    pub match_kind: BodyMatch,
    /// The profile's measured body, for a sensor family.
    pub via: Option<String>,
    /// Where the choice comes from.
    pub notes: String,
    /// Set while it is not decided that the camera's raw files can be read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open: Option<String>,
}

/// The stand-in of a model that is not listed, by make and model prefix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MakerDefault {
    /// The maker (`FUJIFILM`).
    pub make: String,
    /// The start of the model string (`GFX`); empty for every other model of the maker.
    pub model_prefix: String,
    /// The stand-in profile.
    pub profile: ProfileId,
}

/// Whether two Make strings name the same maker: the cameras and converters write `FUJIFILM`, and longer or
/// differently cased forms (`Fujifilm Corporation`) are the same maker.
fn same_maker(from_file: &str, maker: &str) -> bool {
    from_file
        .get(..maker.len())
        .is_some_and(|start| start.eq_ignore_ascii_case(maker))
}

/// A model string for comparison: no white space or NULs, ASCII lower case, a leading `FinePix` removed
/// (`FinePix X10` is the X10; the cameras write `GFX100S` and `GFX 100` alike).
fn model_key(model: &str) -> String {
    let squeezed: String = model
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '\0')
        .map(|c| c.to_ascii_lowercase())
        .collect();
    match squeezed.strip_prefix("finepix") {
        Some(rest) => rest.to_string(),
        None => squeezed,
    }
}

impl Registry {
    /// The maker of the list that `make` names, as the registry writes it.
    #[must_use]
    pub fn named_maker(&self, make: &str) -> Option<&str> {
        self.maker_defaults
            .iter()
            .find(|d| same_maker(make, &d.make))
            .map(|d| d.make.as_str())
    }

    /// The listed bodies of a maker: for Fujifilm, the X and GFX bodies in scope.
    pub fn named_bodies_of<'a, 'm>(
        &'a self,
        make: &'m str,
    ) -> impl Iterator<Item = &'a NamedBody> + use<'a, 'm> {
        self.named_bodies
            .iter()
            .filter(move |b| same_maker(make, &b.make))
    }

    /// The listed body a Make and Model name; case and spacing do not matter.
    #[must_use]
    pub fn named_body(&self, make: &str, model: &str) -> Option<&NamedBody> {
        let wanted = model_key(model);
        self.named_bodies_of(make)
            .find(|b| model_key(&b.model) == wanted)
    }

    /// The stand-in of a maker for a model that is not listed: the longest matching prefix.
    #[must_use]
    pub fn maker_default(&self, make: &str, model: &str) -> Option<&ProfileId> {
        let key = model_key(model);
        self.maker_defaults
            .iter()
            .filter(|d| same_maker(make, &d.make) && key.starts_with(&model_key(&d.model_prefix)))
            .max_by_key(|d| d.model_prefix.len())
            .map(|d| &d.profile)
    }

    /// The display name of the one body, ID-keyed or named, whose profile was measured on it.
    #[must_use]
    pub fn measured_body_name(&self, profile: &ProfileId) -> Option<&str> {
        self.exact_body(profile)
            .map(|b| b.body.as_str())
            .or_else(|| {
                self.named_bodies
                    .iter()
                    .find(|b| &b.profile == profile && b.match_kind == BodyMatch::Exact)
                    .map(|b| b.body.as_str())
            })
    }

    /// The checks of `maker_defaults` and `named_bodies`: profiles listed, one catch-all per maker, no body
    /// twice, `via` naming the measured body of a sensor family, a stand-in using its maker's default.
    pub(crate) fn validate_named(
        &self,
        listed: impl Fn(&ProfileId) -> bool,
    ) -> Result<(), RegistryError> {
        let bad = |what: String| RegistryError::BadNamedBody(what);
        for (i, d) in self.maker_defaults.iter().enumerate() {
            if !listed(&d.profile) {
                return Err(RegistryError::UnknownProfile {
                    what: format!("maker default of {}", d.make),
                    profile: d.profile.to_string(),
                });
            }
            if self.maker_defaults[..i].iter().any(|o| {
                same_maker(&o.make, &d.make)
                    && model_key(&o.model_prefix) == model_key(&d.model_prefix)
            }) {
                return Err(bad(format!(
                    "{}: two defaults for prefix {:?}",
                    d.make, d.model_prefix
                )));
            }
            if self.maker_default(&d.make, "").is_none() {
                return Err(bad(format!("{}: no default for every model", d.make)));
            }
        }
        for (i, b) in self.named_bodies.iter().enumerate() {
            let what = format!("{} {}", b.make, b.model);
            if !listed(&b.profile) {
                return Err(RegistryError::UnknownProfile {
                    what,
                    profile: b.profile.to_string(),
                });
            }
            if self.named_bodies[..i]
                .iter()
                .any(|o| same_maker(&o.make, &b.make) && model_key(&o.model) == model_key(&b.model))
            {
                return Err(bad(format!("{what} appears twice")));
            }
            let Some(default) = self.maker_default(&b.make, &b.model) else {
                return Err(bad(format!("{what}: its maker has no default")));
            };
            if b.match_kind == BodyMatch::Default && &b.profile != default {
                return Err(bad(format!(
                    "{what}: a stand-in must use {default}, not {}",
                    b.profile
                )));
            }
            let expected = if b.match_kind == BodyMatch::SensorFamily {
                self.measured_body_name(&b.profile)
            } else {
                None
            };
            if b.via.as_deref() != expected {
                return Err(bad(format!(
                    "{what}: `via` is {:?}, expected {expected:?}",
                    b.via
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn makers_and_models_compare_loosely_but_not_wrongly() {
        assert!(same_maker("FUJIFILM", "FUJIFILM"));
        assert!(same_maker("Fujifilm Corporation", "FUJIFILM"));
        assert!(!same_maker("FUJI", "FUJIFILM"));
        assert!(!same_maker("SONY", "FUJIFILM"));
        assert!(!same_maker("é", "FUJIFILM"));
        assert_eq!(model_key(" GFX 100S\0"), model_key("GFX100S"));
        assert_eq!(model_key("FinePix X10"), "x10");
        assert_eq!(model_key("X-T30 II"), "x-t30ii");
        assert_ne!(model_key("GFX100 II"), model_key("GFX100S"));
    }
}
