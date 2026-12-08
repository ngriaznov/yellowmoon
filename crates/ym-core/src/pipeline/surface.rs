//! The surface model of the Relight node and what its worker tells its listener (`docs/36-relight.md` sections 3.2 and 3.7).
//!
//! The model ([`SurfaceEngine`]) is `ym_ml::normal::NormalNet` (MoGe-2 ViT-S normal) with its weights, loaded the first time
//! something needs it, or an analytic stand-in ([`SurfaceEngine::fake`]) that the tests of the worker, the cache, the geometry,
//! the random graphs and the app-and-`ym` parity use, so they need no weights. The renderer keeps one
//! ([`RenderOptions::surface_model`](super::RenderOptions)); what runs when a photo has a Relight node is in `graph/surface.rs`:
//! the worker in the background, the surface the photo keeps and the planes the render reads.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use ym_color::relight_scene::TEST_SURFACE_ENV;
use ym_color::relight_surface::{ModelOutput, SurfaceError, SurfaceModel, SurfacePicture};
use ym_ml::normal::{DEFAULT_TOKENS, NormalNet, WEIGHTS_FILE};

use crate::settings::{ExposureSetting, NO_SURFACE_MODEL_SENTENCE};

use super::RenderError;
use super::color::PhotoSource;
use super::object::object_source;
use super::resident::{ModelSlot, SlotError, Unload, Unloadable};

/// What the surface worker is doing for a photo, as the renderer's listener hears it
/// ([`Renderer::set_surface_listener`](super::Renderer::set_surface_listener)).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SurfacePhase {
    /// The worker has work for the photo: the picture and the network are on their way, or about to be. The Relight node's head
    /// says "Finding surfaces…" (`viewport_busy.finding`).
    Started,
    /// The worker ended its work for the photo (after a `Started`). A frame that was the identity for want of a surface should be
    /// drawn again.
    Finished {
        /// The plain sentence of the failure ("The surface can't be made: …"), or `None` when the surface is ready.
        failed: Option<String>,
    },
}

enum Net {
    /// MoGe-2 ViT-S normal, read from the model folder when first needed and let go when idle or when memory is short.
    Network {
        dir: PathBuf,
        slot: ModelSlot<NormalNet>,
    },
    /// A model that stands in for it (tests). Its "weights" are a unit value in a slot, so it unloads like the real ones.
    Fake {
        model: Arc<dyn SurfaceModel>,
        resident: ModelSlot<()>,
    },
}

/// The surface model and where its weights are. The weights load the first time they are asked for (on the first surface); a
/// file that is damaged takes the model away for the rest of the run ([`SurfaceEngine::available`]). They are let go after five
/// minutes without use and when memory is short ([`Unloadable`]), and the next surface reads them again.
pub struct SurfaceEngine {
    net: Net,
    /// Names the weights in the surface's key: their SHA-256 and the token count, or the fake's name.
    weights_id: String,
    pool: OnceLock<Option<rayon::ThreadPool>>,
}

impl std::fmt::Debug for SurfaceEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SurfaceEngine")
            .field("weights_id", &self.weights_id)
            .field("available", &self.available())
            .finish_non_exhaustive()
    }
}

/// The SHA-256 `dir/SHA256SUMS` lists for the weights file.
fn listed_sha256(dir: &Path) -> Option<String> {
    std::fs::read_to_string(dir.join("SHA256SUMS"))
        .ok()?
        .lines()
        .filter_map(|l| l.split_once("  "))
        .find(|(_, name)| name.trim() == WEIGHTS_FILE)
        .map(|(hash, _)| hash.trim().to_owned())
}

impl Unloadable for SurfaceEngine {
    fn name(&self) -> &'static str {
        "Surface"
    }
    fn sweep(&self) -> Unload {
        match &self.net {
            Net::Network { slot, .. } => slot.sweep(),
            Net::Fake { resident, .. } => resident.sweep(),
        }
    }
    fn trim(&self) -> Unload {
        match &self.net {
            Net::Network { slot, .. } => slot.trim(),
            Net::Fake { resident, .. } => resident.trim(),
        }
    }
    fn loaded(&self) -> bool {
        match &self.net {
            Net::Network { slot, .. } => slot.loaded(),
            Net::Fake { resident, .. } => resident.loaded(),
        }
    }
}

impl SurfaceEngine {
    /// The model of a data folder (`<data_root>/models/normal/`), when its weights file and a `SHA256SUMS` that lists it are
    /// there. Nothing is read beyond the sums: the weights load, and are checked against their checksum and their header, on
    /// first use, and a file that fails takes the model away ([`SurfaceEngine::available`]).
    #[must_use]
    pub fn probe(data_root: &Path) -> Option<Arc<Self>> {
        let dir = data_root.join("models").join("normal");
        if !dir.join(WEIGHTS_FILE).is_file() {
            return None;
        }
        let sha = listed_sha256(&dir)?;
        Some(Arc::new(Self {
            net: Net::Network {
                dir,
                slot: ModelSlot::lazy(),
            },
            // The same text `NormalNet::weights_id` gives once the weights are loaded.
            weights_id: format!("{sha}/t{DEFAULT_TOKENS}"),
            pool: OnceLock::new(),
        }))
    }

    /// A model that is a [`SurfaceModel`] given (tests: [`ym_color::relight_scene`]'s analytic scenes). Its name is the model's
    /// own `weights_id`, so two fakes that differ do not share surfaces.
    #[must_use]
    pub fn fake(model: Arc<dyn SurfaceModel>) -> Arc<Self> {
        let weights_id = model.weights_id();
        Arc::new(Self {
            net: Net::Fake {
                model,
                resident: ModelSlot::pinned(Arc::new(())),
            },
            weights_id,
            pool: OnceLock::new(),
        })
    }

    /// The analytic model [`TEST_SURFACE_ENV`] names (`YELLOWMOON_TEST_SURFACE`), or `None` when the variable is not set or
    /// names no scene: the test hook of `ym` and the app, so that their parity and their Relight nodes can be tested without
    /// the weights.
    #[must_use]
    pub fn from_env() -> Option<Arc<Self>> {
        std::env::var_os(TEST_SURFACE_ENV)?;
        match <dyn SurfaceModel>::fake_from_env() {
            Ok(Some(model)) => Some(Self::fake(model)),
            Ok(None) => None,
            Err(e) => {
                tracing::error!(error = %e, "the test surface model is not usable");
                None
            }
        }
    }

    /// Names the weights in the surface's key (`docs/36` section 3.7).
    #[must_use]
    pub fn weights_id(&self) -> &str {
        &self.weights_id
    }

    /// Whether Relight can be offered: the weights are there and have not been found damaged.
    #[must_use]
    pub fn available(&self) -> bool {
        match &self.net {
            Net::Fake { .. } => true,
            Net::Network { slot, .. } => !slot.damaged(),
        }
    }

    /// How many times the weights have been read since the model was made (a pinned model has none).
    #[must_use]
    pub fn loads(&self) -> u64 {
        match &self.net {
            Net::Network { slot, .. } => slot.loads(),
            Net::Fake { resident, .. } => resident.loads(),
        }
    }

    /// The network, loading the weights when they are not in memory. The caller keeps the `Arc` while it runs the network, which
    /// is what keeps the weights from being unloaded under it.
    fn network(&self) -> Result<Arc<NormalNet>, RenderError> {
        let Net::Network { dir, slot } = &self.net else {
            return Err(RenderError::Surface(NO_SURFACE_MODEL_SENTENCE.to_owned()));
        };
        let loaded = slot.get(|| {
            let started = std::time::Instant::now();
            let net = NormalNet::load(dir)?;
            tracing::debug!(
                ms = started.elapsed().as_secs_f64() * 1000.0,
                "the Surface model loaded"
            );
            Ok::<_, ym_ml::model::MlError>(net)
        });
        match loaded {
            Ok(net) => Ok(net),
            Err(SlotError::Damaged) => {
                Err(RenderError::Surface(NO_SURFACE_MODEL_SENTENCE.to_owned()))
            }
            Err(SlotError::Load(e)) => {
                tracing::error!(error = %e, "the Surface model could not be loaded");
                Err(RenderError::Surface(NO_SURFACE_MODEL_SENTENCE.to_owned()))
            }
        }
    }

    /// Runs `f` on the threads this model keeps for the network: all the cores but one, so that a photo being edited stays
    /// smooth while it runs (the bits do not depend on the number of threads).
    fn on_threads<T: Send>(&self, f: impl FnOnce() -> T + Send) -> T {
        let pool = self.pool.get_or_init(|| {
            let cores = std::thread::available_parallelism().map_or(1, usize::from);
            rayon::ThreadPoolBuilder::new()
                .num_threads(cores.saturating_sub(1).max(1))
                .thread_name(|i| format!("yellowmoon-surface-{i}"))
                .build()
                .ok()
        });
        match pool {
            Some(pool) => pool.install(f),
            None => f(),
        }
    }

    /// Runs the model on a picture (`width x height`, `[y][x][rgb]`, 8 bits, sRGB, exposure-normalised): the grid's normals,
    /// points, mask and focal length. `cancelled` is asked between the network's blocks.
    ///
    /// # Errors
    ///
    /// [`RenderError::Cancelled`] when `cancelled` says so; [`RenderError::Surface`] with [`NO_SURFACE_MODEL_SENTENCE`] when the
    /// weights cannot be read, and with "The surface can't be made: …" when the network fails.
    pub(crate) fn run(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<ModelOutput, RenderError> {
        let picture = SurfacePicture { width, height, rgb };
        let result = match &self.net {
            Net::Fake { model, resident } => {
                // Held while the fake runs, as the real weights are held while the network runs.
                let _weights = resident
                    .get(|| Ok::<(), ()>(()))
                    .map_err(|_| RenderError::Surface(NO_SURFACE_MODEL_SENTENCE.to_owned()))?;
                model.run(&picture, cancelled)
            }
            Net::Network { .. } => {
                let net = self.network()?;
                self.on_threads(|| net.run(&picture, cancelled))
            }
        };
        result.map_err(|e| match e {
            SurfaceError::Cancelled => RenderError::Cancelled,
            other => RenderError::Surface(failed_sentence(&other.to_string())),
        })
    }
}

/// "The surface can't be made: `<the text>`." (`docs/36` section 3.7).
#[must_use]
pub fn failed_sentence(text: &str) -> String {
    format!("The surface can't be made: {}.", text.trim_end_matches('.'))
}

/// The photo as the surface network looks at it (`docs/36` section 3.2): the Input's picture as Object reads it
/// ([`object_source`]: the photo frame, the Input's colour, the Neutral look, no crop, turn or lens character) with its
/// **exposure at a manual 0 EV** and the automatic exposure the estimates carry at 0, so that the picture, and with it the
/// surface and its key, are the same whatever the Input's exposure says (`docs/36` section 3.7,
/// [`EXPOSURE_ONLY_INPUT_FIELDS`](ym_color::relight_surface::EXPOSURE_ONLY_INPUT_FIELDS)). Kelvin, tint, range, the profile and
/// the rest of the Input stay.
#[must_use]
pub fn surface_source(src: &PhotoSource) -> PhotoSource {
    let mut stripped = object_source(src);
    stripped.settings.input_mut().exposure = ExposureSetting::manual_ev(0.0);
    let mut estimates = (*stripped.estimates).clone();
    estimates.color.ev_auto = 0.0;
    stripped.estimates = Arc::new(estimates);
    stripped
}

/// The linear value of an sRGB code.
fn srgb_to_linear(code: u8) -> f64 {
    let v = f64::from(code) / 255.0;
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// The sRGB code of a linear value, rounded and held to 0 to 255.
fn linear_to_srgb(v: f64) -> u8 {
    let v = v.clamp(0.0, 1.0);
    let e = if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (e * 255.0).round().clamp(0.0, 255.0) as u8
}

/// The grey the picture's median luma is brought to (linear, mid-grey).
pub const MID_GREY: f64 = 0.18;

/// The most a picture's gain is held to either way (6 stops), so a black or a white picture does not blow up.
const MAX_GAIN: f64 = 64.0;

/// Brings the picture's median luma to mid-grey (`docs/36` section 3.2: "scaled so that its median luma is mid-grey"): the
/// samples are scaled in linear light by one gain, `0.18 / median`, held to `1/64 .. 64`, and encoded again. The median is the
/// exact lower median (rank `(n - 1) / 2`) of the pixels' Rec. 709 luma, so it does not depend on the order the pixels are read in. A picture whose median is 0 is left as it is.
pub fn normalise_median(rgb: &mut [u8]) {
    let luma_of = |p: &[u8]| {
        0.2126 * srgb_to_linear(p[0])
            + 0.7152 * srgb_to_linear(p[1])
            + 0.0722 * srgb_to_linear(p[2])
    };
    let mut lumas: Vec<f64> = rgb.chunks_exact(3).map(luma_of).collect();
    if lumas.is_empty() {
        return;
    }
    let rank = (lumas.len() - 1) / 2;
    let (_, median, _) = lumas.select_nth_unstable_by(rank, f64::total_cmp);
    let median = *median;
    if !(median > 0.0 && median.is_finite()) {
        return;
    }
    let gain = (MID_GREY / median).clamp(1.0 / MAX_GAIN, MAX_GAIN);
    // One table for the 256 codes: the same bytes whatever order the pixels come in.
    let table: Vec<u8> = (0..=255u8)
        .map(|c| linear_to_srgb(srgb_to_linear(c) * gain))
        .collect();
    for v in rgb.iter_mut() {
        *v = table[usize::from(*v)];
    }
}
