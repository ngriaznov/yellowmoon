//! The analyser of the Object Removal node and what its worker tells its listener (`docs/37-object-removal.md` sections 3.3 and 6.2).
//!
//! A removal's analysis is made by a [`FieldSource`] (`ym_removal::analysis`): the method that finds, for each piece of the hole, which
//! pixels of the photo to copy into it. **Heal is built** (OR-08's search, wired by OR-07b: [`RemovalAnalyser::built_in`] is a
//! composite that dispatches on the piece's resolved method); **Fill is not yet** (OR-12), and a piece whose method is not built is
//! "Can't be made" (the Colour Uniform and Blur precedent, `docs/37` section 14). The tests of the worker, the cache, the keys and the apply use [`RemovalAnalyser::fake`], an
//! analytic double (a constant offset and a ramp given by hand), and `ym` and the app read the same double from
//! `YELLOWMOON_TEST_REMOVAL` ([`RemovalAnalyser::from_env`]). What runs when a photo has a Removal node is in `graph/removal.rs`.

use std::path::Path;
use std::sync::Arc;

use ym_removal::analysis::{
    FieldError, FieldSource, HealSource, PieceField, PieceRequest, TestField,
};
use ym_removal::holes::{Resolved, TOO_BIG_SENTENCE};

use crate::settings::{NO_OBJECT_MODEL_SENTENCE, removal_cant_be_made_sentence};

pub mod fill;

use super::resident::Unloadable;
use fill::FillSource;

/// The test hook of `ym` and the app: `const:dx,dy` or `ramp:dx,dy,sx,sy` (then `;fill:r,g,b`), the double of the search
/// ([`TestField::parse`]). Unset or unreadable, the analyser is the built-in one.
pub const TEST_REMOVAL_ENV: &str = "YELLOWMOON_TEST_REMOVAL";

/// What the removal worker is doing for a photo, as the renderer's listener hears it
/// ([`Renderer::set_removal_listener`](super::Renderer::set_removal_listener)).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemovalPhase {
    /// The worker has analyses to make for the photo. The Removal node's head says "Finding… (n of m)"
    /// ([`Renderer::removal_progress`](super::Renderer::removal_progress)).
    Started,
    /// One analysis of the pass was made and is in the photo's slot: the head's "Finding… (done of total)" moves on, and the row of
    /// that removal is Ready or can't be made.
    Progress {
        /// The analyses the running pass has made.
        done: usize,
        /// The analyses the pass has to make.
        total: usize,
    },
    /// The worker ended its work for the photo (after a `Started`). A frame that was the identity for want of an analysis should be
    /// drawn again.
    Finished {
        /// The sentence of the first removal that can't be made, or `None` when every analysis is ready.
        failed: Option<String>,
    },
}

/// The methods of this version: Heal is built ([`HealSource`], OR-08's search, wired by OR-07b) and Fill is built ([`FillSource`],
/// Big-LaMa, OR-12). The composite dispatches on the piece's resolved method: **the fill slot is `fill`, the heal slot is `heal`**.
struct BuiltIn {
    heal: HealSource,
    fill: Arc<FillSource>,
}

impl FieldSource for BuiltIn {
    fn id(&self) -> String {
        format!("built-in/{}/{}", self.heal.id(), self.fill.id())
    }
    fn builds(&self, _resolved: Resolved) -> bool {
        true
    }
    fn offers(&self, resolved: Resolved) -> bool {
        resolved == Resolved::Heal || self.fill.available()
    }
    fn make(&self, req: &PieceRequest<'_>) -> Result<PieceField, FieldError> {
        match req.resolved {
            Resolved::Fill => self.fill.make(req),
            Resolved::Heal => self.heal.make(req),
        }
    }
}

/// The method that makes the analyses, and what it is called in the analysis key.
pub struct RemovalAnalyser {
    source: Arc<dyn FieldSource>,
    id: String,
    /// The model it holds that a memory warning may unload.
    unloadable: Option<Arc<dyn Unloadable>>,
}

impl std::fmt::Debug for RemovalAnalyser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemovalAnalyser")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl RemovalAnalyser {
    /// The analyser of a copy with no data folder: Fill has no weights, so a Fill is "Can't be made" with the sentence of a copy
    /// with no Fill model ([`crate::settings::NO_FILL_MODEL_SENTENCE`]); a Heal that needs a search is not built yet.
    #[must_use]
    pub fn built_in() -> Arc<Self> {
        Self::with_fill(FillSource::missing())
    }

    /// [`RemovalAnalyser::built_in`] with the Fill model of a data folder (`<data_root>/models/inpaint/`), as the app and `ym` find the
    /// other models. The weights load when a Fill first needs them.
    #[must_use]
    pub fn built_in_at(data_root: &Path) -> Arc<Self> {
        Self::with_fill(FillSource::open(data_root))
    }

    /// The built-in analyser with the Fill method given (tests: a source on a loaded network).
    #[must_use]
    pub fn with_fill(fill: Arc<FillSource>) -> Arc<Self> {
        let source = BuiltIn {
            heal: HealSource::new(),
            fill: Arc::clone(&fill),
        };
        let id = source.id();
        Arc::new(Self {
            source: Arc::new(source),
            id,
            unloadable: Some(fill as Arc<dyn Unloadable>),
        })
    }

    /// The model this analyser holds that the core unloads when idle or when memory is short.
    #[must_use]
    pub fn unloadable(&self) -> Option<Arc<dyn Unloadable>> {
        self.unloadable.clone()
    }

    /// An analyser made of a [`FieldSource`] given (tests: [`TestField`]). Its name is the source's own `id`, so two that differ do not
    /// share analyses.
    #[must_use]
    pub fn fake(source: Arc<dyn FieldSource>) -> Arc<Self> {
        let id = source.id();
        Arc::new(Self {
            source,
            id,
            unloadable: None,
        })
    }

    /// The double [`TEST_REMOVAL_ENV`] names (`YELLOWMOON_TEST_REMOVAL`), or `None` when the variable is not set or cannot be read:
    /// the test hook of `ym` and the app, so that their parity and their Removal nodes can be tested without a search.
    #[must_use]
    pub fn from_env() -> Option<Arc<Self>> {
        let text = std::env::var(TEST_REMOVAL_ENV).ok()?;
        match Self::from_text(&text) {
            Ok(analyser) => Some(analyser),
            Err(e) => {
                tracing::error!(error = %e, "the test removal analyser is not usable");
                None
            }
        }
    }

    /// The double a text names (`const:dx,dy` or `ramp:dx,dy,sx,sy`, then optionally `;fill:r,g,b`): what
    /// [`RemovalAnalyser::from_env`] reads, for a test that gives it by hand.
    ///
    /// # Errors
    /// The words of [`TestField::parse`] for a text that is not one of those.
    pub fn from_text(text: &str) -> Result<Arc<Self>, String> {
        TestField::parse(text).map(|field| Self::fake(Arc::new(field)))
    }

    /// Names the analyser in a removal's key.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The method that makes the fields.
    #[must_use]
    pub fn source(&self) -> &dyn FieldSource {
        self.source.as_ref()
    }
}

/// Why a removal can't be made (`docs/37` section 6.2). The panel's row shows [`CantBeMade::row_sentence`]; an export is refused with
/// [`CantBeMade::export_sentence`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CantBeMade {
    /// The allowed sources are empty.
    NothingToCopy,
    /// The hole is on a face's skin and the skin the source may come from is empty (`docs/37` section 3.5).
    NothingOnFace,
    /// The hole, or the node's holes together, are over the limit.
    TooBig,
    /// An Object selection found no mask.
    NothingFound,
    /// An Object selection with no Object model on this computer.
    ObjectModelMissing,
    /// The method of a piece is not built in this version.
    NotBuilt(Resolved),
    /// Something else, with its own sentence (the picture could not be made, a model failed).
    Failed(String),
}

impl CantBeMade {
    /// The sentence the removal's row shows: what went wrong and what to do.
    #[must_use]
    pub fn row_sentence(&self) -> String {
        match self {
            Self::NothingToCopy => "Nothing to copy from here. Mark a smaller area, or check that there is similar texture nearby.".to_owned(),
            Self::NothingOnFace => "Nothing to copy from on this face. Mark a smaller area.".to_owned(),
            Self::TooBig => TOO_BIG_SENTENCE.to_owned(),
            Self::NothingFound => "Nothing found there. Click another part of the object, or draw a box.".to_owned(),
            Self::ObjectModelMissing => NO_OBJECT_MODEL_SENTENCE.to_owned(),
            Self::NotBuilt(Resolved::Heal) => "Healing is not available in this version. Update Yellowmoon.".to_owned(),
            Self::NotBuilt(Resolved::Fill) => "Filling is not available in this version. Update Yellowmoon.".to_owned(),
            Self::Failed(s) => s.clone(),
        }
    }

    /// The reason an export gives, without its closing full stop: the template of
    /// [`removal_cant_be_made_sentence`] adds ", or delete the removal, and export again."
    #[must_use]
    pub fn export_reason(&self) -> String {
        match self {
            Self::NothingToCopy => "Nothing to copy from here. Mark a smaller area".to_owned(),
            Self::NothingOnFace => {
                "Nothing to copy from on this face. Mark a smaller area".to_owned()
            }
            Self::TooBig => "This area is too big to remove. Mark a smaller part".to_owned(),
            Self::NothingFound => {
                "Nothing found there. Click another part of the object".to_owned()
            }
            Self::NotBuilt(Resolved::Heal) => {
                "Healing is not available in this version. Update Yellowmoon".to_owned()
            }
            Self::NotBuilt(Resolved::Fill) => {
                "Filling is not available in this version. Update Yellowmoon".to_owned()
            }
            Self::ObjectModelMissing => {
                "This copy of Yellowmoon has no Object model. Reinstall the app".to_owned()
            }
            Self::Failed(s) => s.trim_end_matches('.').to_owned(),
        }
    }

    /// The sentence that refuses an export for removal `id`: "Removal 3 can't be made. Nothing to copy from here. Mark a smaller area,
    /// or delete the removal, and export again."
    #[must_use]
    pub fn export_sentence(&self, id: u32) -> String {
        removal_cant_be_made_sentence(id, &self.export_reason())
    }
}
