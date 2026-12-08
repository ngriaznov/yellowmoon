//! The surface of the Relight node in the render graph (`docs/36-relight.md` sections 3.6 and 3.7).
//!
//! A Relight node lights the photo from its **surface**: the normal and the place of every part of it, which
//! `ym_ml::normal` (MoGe-2) makes from the Input's picture ([`surface_source`]: the photo frame, the Input's colour at 0 EV, the
//! Neutral look, 8 bits, sRGB, median luma at mid-grey), rendered by the renderer of its own that has no graphics device, so the
//! picture, the surface and the light are the CPU reference path's bytes whatever the machine, and the app and `ym` agree. The
//! worker is the depth worker's twin and never shares a map with it.
//!
//! * **The surface** (the planes on the model's grid, a few MB) lives in the photo's graph ([`SurfaceSlot`]), in memory, and
//!   never touches the disk. Its key names what the picture was made from ([`Renderer::surface_key`]): the raw group's numbers
//!   and the Input's colour **with the exposure left out**, the weights and the rules' version. A drag of the Input's exposure
//!   makes no new surface; Kelvin does. A light's value, the trims and the grade are not in the key at all.
//! * **The visibility plane `v`** (a Fill with Occlusion above 0) is made from the planes on the grid by
//!   `ym_color::relight_occlusion` and kept with the surface under the Radius ([`SurfaceEntry::visibility`]): a change of the
//!   Radius makes a new `v` and runs no network.
//! * **The worker** ([`Renderer::surface_prepare`]) makes the surface in the background as soon as the core sees an enabled
//!   Relight node that does something on the photo the person is looking at ([`surface_wanted`](crate::pipeline::color::surface_wanted);
//!   RL-17's Show surface map and Show light ask for it through the same call): one worker per photo that waits
//!   [`PREPARE_DEBOUNCE`], runs the picture and the network, and tells the listener ([`SurfacePhase`]). A run started in the
//!   background stops when the person leaves the photo or asks for another picture's surface.
//! * **A viewer never waits.** A frame takes the surface the photo has for its picture; for another key's surface (Kelvin
//!   moved) it keeps the latest one meanwhile, and a photo with none renders the node as the identity until the listener tells
//!   the page to draw again. A surface that failed is kept as a failure for its key and nothing asks again until the key
//!   changes ([`Renderer::surface_retry`]).
//! * **An export makes its own surface** when the photo has none of the right key, on the CPU, and does not keep it. A copy
//!   with no surface model refuses the export ([`RenderError::Surface`]).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

use ym_color::mask_raster::RasterRow;
use ym_color::relight::{Light, LightMap};
use ym_color::relight_face::face_raster;
use ym_color::relight_occlusion;
use ym_color::relight_surface::{SurfacePlanes, fnv1a, surface_key_text, visibility_key_text};
use ym_gpu::queue::CancelToken;
use ym_retouch::face_topology::TRIANGLES;

use super::object::PREPARE_DEBOUNCE;
use super::{Job, PhotoGraph, Renderer, lock};
use crate::pipeline::RenderError;
use crate::pipeline::color::{PhotoSource, uses_surface};
use crate::pipeline::faces::{FACES_FORMAT_VERSION, FACES_RULES_VERSION};
use crate::pipeline::surface::{SurfaceEngine, SurfacePhase, failed_sentence, surface_source};
use crate::session::PhotoId;
use crate::settings::{DevelopSettings, NO_SURFACE_MODEL_SENTENCE};

/// How often a request that waits for the worker looks at its own cancel flag.
const WAIT_STEP: std::time::Duration = std::time::Duration::from_millis(40);

/// Threads the visibility pass splits its rows across (its bits do not depend on the number).
const VISIBILITY_THREADS: usize = 4;

/// Who hears when the surface worker starts or ends its work for a photo ([`Renderer::set_surface_listener`]).
pub(crate) type SurfaceListener = Arc<dyn Fn(PhotoId, SurfacePhase) + Send + Sync>;

/// What a surface is made from: the text names the picture, the weights and the rules; the hash names the planes' sources.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurfaceKey {
    /// The surface's key text ([`surface_key_text`]).
    pub text: String,
    /// The FNV-1a of the text: the planes' source keys are made from it.
    hash: u64,
}

/// The photo's surface with what it was made from, and the visibility planes made from it.
/// The answer of [`Renderer::surface_depth`].
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceDepth {
    /// The focal length in long edges at the median distance (`f~`, `docs/36` section 3.2), which the page needs to put a
    /// handle's place in space.
    pub f_tilde: f64,
    /// The photo frame's width over its height (the surface grid's), which gives a point's place in long edges.
    pub aspect: f64,
    /// `rho` under each point asked, in `1/64` to `64`; `None` for sky or invalid.
    pub rho: Vec<Option<f64>>,
}

#[derive(Debug)]
pub struct SurfaceEntry {
    /// What the surface was made from.
    pub(crate) key: String,
    /// The planes on the model's grid.
    pub(crate) planes: Arc<SurfacePlanes>,
    /// Milliseconds the picture and the network took (for the log and the tests).
    pub(crate) ms: f64,
    /// The faces the prior found in the picture (`docs/36` section 3.4); `None` when it did not run (no face models, or they
    /// failed): the surface is then the model's alone.
    pub(crate) faces: Option<usize>,
    /// The raster rows of `nx`, `ny`, `rho` and the sky, made the first time the render asks.
    rows: OnceLock<Vec<RasterRow>>,
    /// The raster rows of the visibility planes made so far, by the Radius's bits.
    visibility: Mutex<BTreeMap<u64, RasterRow>>,
    /// The light maps made so far, by the light and the places of its handles.
    light_maps: Mutex<BTreeMap<String, Arc<LightMap>>>,
    /// How many visibility planes were made for the photo (shared by the entries of its slot).
    runs: Arc<AtomicU64>,
    /// How many light maps were made for the photo (shared by the entries of its slot).
    light_runs: Arc<AtomicU64>,
}

impl SurfaceEntry {
    /// The raster pass's rows for `nx`, `ny`, `rho` and the sky (`docs/36` section 3.6): Refine edges at the fixed 0.5, no Grow or
    /// Feather. The sources are the planes on the grid, kept with the surface, so a frame copies none.
    pub(crate) fn rows(&self) -> &[RasterRow] {
        self.rows.get_or_init(|| self.planes.raster_set(None).rows)
    }

    /// The raster row of the visibility plane `v` for a Radius (`docs/36` section 4.7), on the grid, made the first time it is
    /// asked for and kept under the surface's key and the Radius. It runs no network.
    pub(crate) fn visibility(&self, radius: f64) -> RasterRow {
        let mut kept = lock(&self.visibility);
        kept.entry(radius.to_bits())
            .or_insert_with(|| {
                let codes =
                    relight_occlusion::visibility(&self.planes.view(), radius, VISIBILITY_THREADS)
                        .codes();
                self.runs.fetch_add(1, Ordering::Relaxed);
                let key = fnv1a(&visibility_key_text(&self.key, radius));
                let mut set = self.planes.raster_set(Some((key, &codes)));
                // The fifth row of the set is `v`.
                set.rows.pop().unwrap_or_else(|| self.rows()[0].clone())
            })
            .clone()
    }

    /// The light map of a light on this surface (`docs/36` section 4.2): the light with the places of its Point and Spot handles read
    /// from the planes on the grid, worked out the first time a light of these values is asked for and kept. A drag of a light's
    /// value makes a new one; a change of the Exposure trim, the colour trims or the grade (which are not the light's) makes none.
    pub(crate) fn light_map(&self, light: &Light) -> Arc<LightMap> {
        let view = self.planes.view();
        let (p_h, p_t) = match light {
            Light::Point(p) => (view.handle(p.position), [0.0; 3]),
            Light::Spot(s) => (view.handle(s.position), view.handle(s.target)),
            _ => ([0.0; 3], [0.0; 3]),
        };
        let key = format!("{light:?}|{p_h:?}|{p_t:?}");
        let mut kept = lock(&self.light_maps);
        Arc::clone(kept.entry(key).or_insert_with(|| {
            self.light_runs.fetch_add(1, Ordering::Relaxed);
            Arc::new(LightMap::from_handles(light, p_h, p_t))
        }))
    }

    /// The key text the surface was made under.
    #[must_use]
    pub fn key(&self) -> &str {
        &self.key
    }
}

/// One run of the network.
struct Running {
    key: String,
    stop: CancelToken,
    /// Started in the background: leaving the photo or a newer wish stops it. A run an export asked for is never stopped by anyone
    /// but its caller.
    speculative: bool,
}

/// A wish of the background worker: the surface of this picture, made from this photo.
struct Wanted {
    key: SurfaceKey,
    src: PhotoSource,
    /// When the wish was made: the worker starts once nobody has changed it for [`PREPARE_DEBOUNCE`].
    at: Instant,
}

#[derive(Default)]
struct SlotState {
    /// The latest surface the photo has. A request for another picture replaces it when it finishes.
    ready: Option<Arc<SurfaceEntry>>,
    /// The surface of this key could not be made, and why (the sentence). Nothing asks again until the key changes.
    failed: Option<(String, String)>,
    /// The network is running for this key.
    running: Option<Running>,
    /// What the background worker will make next.
    wanted: Option<Wanted>,
    /// A background worker is alive for the photo (it may be waiting out the debounce).
    worker: bool,
    /// The worker is making a surface (the picture or the network is running): the node says "Finding surfaces…".
    finding: bool,
    /// How many times the network finished for the photo.
    networks: u64,
    /// How many workers were started for the photo.
    workers: u64,
    /// How many times the face prior ran for the photo (once for each surface made while the face models were there).
    face_runs: u64,
}

/// What a photo's graph keeps for its Relight nodes.
#[derive(Default)]
pub(crate) struct SurfaceSlot {
    state: Mutex<SlotState>,
    cv: Condvar,
    /// How many visibility planes were made for the photo.
    visibility_runs: Arc<AtomicU64>,
    /// How many light maps were made for the photo.
    light_map_runs: Arc<AtomicU64>,
}

impl SurfaceSlot {
    /// Bytes the planes and the visibility planes hold (two bytes a cell: four planes, and one for each Radius kept).
    pub(crate) fn bytes(&self) -> usize {
        lock(&self.state).ready.as_ref().map_or(0, |e| {
            let cells = e.planes.width * e.planes.height;
            2 * cells * (4 + lock(&e.visibility).len())
        })
    }

    /// The person left the photo: nothing is wanted for it, and a run that was started in the background stops.
    pub(crate) fn abandon(&self) {
        let mut st = lock(&self.state);
        st.wanted = None;
        if let Some(run) = st.running.as_ref().filter(|r| r.speculative) {
            run.stop.cancel();
        }
    }

    /// Whether the worker is making the surface for the photo ("Finding surfaces…").
    pub(crate) fn working(&self) -> bool {
        lock(&self.state).finding
    }

    /// Whether a worker thread is alive for the photo, even one that only waits out the debounce.
    pub(crate) fn worker_alive(&self) -> bool {
        lock(&self.state).worker
    }

    /// How many times the network finished for the photo.
    pub(crate) fn networks(&self) -> u64 {
        lock(&self.state).networks
    }

    /// How many workers were started for the photo.
    pub(crate) fn workers(&self) -> u64 {
        lock(&self.state).workers
    }

    /// How many times the face prior ran for the photo.
    pub(crate) fn face_runs(&self) -> u64 {
        lock(&self.state).face_runs
    }

    /// How many faces the photo's latest surface found.
    pub(crate) fn faces_found(&self) -> Option<usize> {
        lock(&self.state).ready.as_ref().and_then(|e| e.faces)
    }

    /// How many visibility planes were made for the photo.
    pub(crate) fn visibility_runs(&self) -> u64 {
        self.visibility_runs.load(Ordering::Relaxed)
    }

    /// How many light maps were made for the photo.
    pub(crate) fn light_map_runs(&self) -> u64 {
        self.light_map_runs.load(Ordering::Relaxed)
    }

    /// The surface the photo has, whatever picture it was made from.
    pub(crate) fn latest(&self) -> Option<Arc<SurfaceEntry>> {
        lock(&self.state).ready.clone()
    }

    /// The sentence of the failure kept for this key, if the photo has one.
    pub(crate) fn failure(&self, key: &str) -> Option<String> {
        lock(&self.state)
            .failed
            .as_ref()
            .filter(|(k, _)| k == key)
            .map(|(_, why)| why.clone())
    }

    /// The key of the surface the photo has, if any.
    pub(crate) fn ready_key(&self) -> Option<String> {
        lock(&self.state).ready.as_ref().map(|e| e.key.clone())
    }
}

/// What a request remembers of its Relight nodes.
#[derive(Default)]
pub(crate) struct JobSurface {
    key: Option<SurfaceKey>,
    entry: Option<Arc<SurfaceEntry>>,
}

// ---------------------------------------------------------------------------------------------
// The renderer
// ---------------------------------------------------------------------------------------------

impl Renderer {
    /// The surface model this renderer has, when its weights are there and have not been found damaged.
    #[must_use]
    pub fn surface_model(&self) -> Option<Arc<SurfaceEngine>> {
        self.options()
            .surface_model
            .clone()
            .filter(|m| m.available())
    }

    /// Whether this renderer can make surfaces (Relight is offered).
    #[must_use]
    pub fn surface_available(&self) -> bool {
        self.surface_model().is_some()
    }

    /// Who hears when the surface worker starts or ends its work for a photo ([`SurfacePhase`]). Replaces the one set before.
    pub fn set_surface_listener(&self, f: SurfaceListener) {
        *lock(&self.inner.surface_listener) = Some(f);
    }

    fn surface_notify(&self, id: PhotoId, phase: SurfacePhase) {
        let listener = lock(&self.inner.surface_listener).clone();
        if let Some(f) = listener {
            f(id, phase);
        }
    }

    /// Whether the worker is making the surface for the photo ("Finding surfaces…").
    #[must_use]
    pub fn surface_working(&self, id: PhotoId) -> bool {
        self.existing_graph(id).is_some_and(|g| g.surface.working())
    }

    /// Whether a background worker thread is alive for the photo, including one that only waits out the debounce.
    #[must_use]
    pub fn surface_worker_alive(&self, id: PhotoId) -> bool {
        self.existing_graph(id)
            .is_some_and(|g| g.surface.worker_alive())
    }

    /// How many times the network finished for the photo since its graph was made.
    #[must_use]
    pub fn surface_networks(&self, id: PhotoId) -> u64 {
        self.existing_graph(id).map_or(0, |g| g.surface.networks())
    }

    /// How many background workers were started for the photo since its graph was made.
    #[must_use]
    pub fn surface_workers(&self, id: PhotoId) -> u64 {
        self.existing_graph(id).map_or(0, |g| g.surface.workers())
    }

    /// How many times the face prior ran for the photo since its graph was made: once for each surface, so a drag of a light, a trim
    /// or a Radius makes none (`docs/36` section 3.7).
    #[must_use]
    pub fn surface_face_runs(&self, id: PhotoId) -> u64 {
        self.existing_graph(id).map_or(0, |g| g.surface.face_runs())
    }

    /// How many faces the prior found for the photo's latest surface, `None` when it did not run (no face models).
    #[must_use]
    pub fn surface_faces_found(&self, id: PhotoId) -> Option<usize> {
        self.existing_graph(id)?.surface.faces_found()
    }

    /// How many visibility planes `v` were made for the photo since its graph was made (a test's count that a change of the
    /// Radius makes one and a drag of a light makes none).
    #[must_use]
    pub fn surface_visibility_runs(&self, id: PhotoId) -> u64 {
        self.existing_graph(id)
            .map_or(0, |g| g.surface.visibility_runs())
    }

    /// How many light maps (a light with the places of its handles, `docs/36` section 4.2) were made for the photo since its graph
    /// was made: a drag of a light's value makes one for each value, and a trim or a grade control makes none.
    #[must_use]
    pub fn surface_light_maps(&self, id: PhotoId) -> u64 {
        self.existing_graph(id)
            .map_or(0, |g| g.surface.light_map_runs())
    }

    /// Whether the photo has a surface for the picture of these settings (a render would not wait).
    #[must_use]
    pub fn surface_ready(&self, src: &PhotoSource) -> bool {
        let Ok(key) = self.surface_key(src) else {
            return false;
        };
        self.existing_graph(src.id)
            .is_some_and(|g| g.surface.ready_key().as_deref() == Some(key.text.as_str()))
    }

    /// The sentence of the failure the photo keeps for the picture of these settings ("The surface can't be made: …"), when its
    /// surface could not be made: the head's "Can't be made" (`docs/36` section 3.7).
    #[must_use]
    pub fn surface_failure(&self, src: &PhotoSource) -> Option<String> {
        let key = self.surface_key(src).ok()?;
        self.existing_graph(src.id)?.surface.failure(&key.text)
    }

    /// What the photo's surface is made from: the picture (the one the network reads: the photo, the raw group's numbers and the
    /// Input's colour with its exposure left out, and nothing a node, the look, the crop or the lens character says), the
    /// weights and the rules. Equal keys are equal surfaces.
    ///
    /// # Errors
    ///
    /// [`RenderError::Color`] for estimates that cannot make a picture, and [`RenderError::Surface`] with
    /// [`NO_SURFACE_MODEL_SENTENCE`] when the renderer has no model.
    pub fn surface_key(&self, src: &PhotoSource) -> Result<SurfaceKey, RenderError> {
        let model = self
            .surface_model()
            .ok_or_else(|| RenderError::Surface(NO_SURFACE_MODEL_SENTENCE.to_owned()))?;
        // The picture's key is the one Object reads, of the source with its exposure stripped (stripping twice changes nothing).
        let picture_key = self.object_key(&surface_source(src))?;
        // The faces' part: the face models the prior reads and the rules of the faces' selection; none when they are missing.
        let faces_key = self.face_model().map(|m| {
            format!(
                "{}|f{FACES_FORMAT_VERSION}|r{FACES_RULES_VERSION}",
                m.weights_id()
            )
        });
        let text = surface_key_text(&picture_key, faces_key.as_deref(), model.weights_id());
        Ok(SurfaceKey {
            hash: fnv1a(&text),
            text,
        })
    }

    /// Makes the photo's surface for `key`: the picture on the CPU reference path, then the network on the model's threads, then
    /// the planes on the grid. `cancel` stops the picture and `also` (asked between the network's blocks) the network.
    fn make_surface_entry(
        &self,
        model: &SurfaceEngine,
        src: &PhotoSource,
        key: &SurfaceKey,
        runs: (&Arc<AtomicU64>, &Arc<AtomicU64>),
        cancel: &CancelToken,
        also: &(dyn Fn() -> bool + Sync),
    ) -> Result<SurfaceEntry, RenderError> {
        let started = Instant::now();
        let (picture, full) = self.surface_picture_made(src, cancel)?;
        let picture_ms = started.elapsed().as_secs_f64() * 1000.0;
        let stopped = || cancel.is_cancelled() || also();
        let out = model.run(&picture.rgb, picture.width, picture.height, &stopped)?;
        if cancel.is_cancelled() {
            return Err(RenderError::Cancelled);
        }
        // The face prior (`docs/36` section 3.4): the faces of the same picture, found once with the surface. No face models, or a
        // failure of theirs, is no prior and no error.
        let (faces, found) = match self.face_model() {
            None => (None, None),
            Some(fm) => match fm.prior_faces(&picture.rgb, picture.width, picture.height, full) {
                Ok(list) => (
                    face_raster(
                        (out.width, out.height),
                        (picture.width, picture.height),
                        &TRIANGLES,
                        &list,
                    ),
                    Some(list.len()),
                ),
                Err(e) => {
                    tracing::warn!(error = %e, "the face prior could not be made; the surface is the model's alone");
                    (None, None)
                }
            },
        };
        if cancel.is_cancelled() {
            return Err(RenderError::Cancelled);
        }
        let planes = SurfacePlanes::from_model(&out, faces.as_ref(), key.hash)
            .map_err(|e| RenderError::Surface(failed_sentence(&e.to_string())))?;
        let ms = started.elapsed().as_secs_f64() * 1000.0;
        tracing::debug!(
            ms,
            picture_ms,
            "the surface (the picture, the network and the planes)"
        );
        Ok(SurfaceEntry {
            key: key.text.clone(),
            planes: Arc::new(planes),
            ms,
            faces: found,
            rows: OnceLock::new(),
            visibility: Mutex::new(BTreeMap::new()),
            light_maps: Mutex::new(BTreeMap::new()),
            runs: Arc::clone(runs.0),
            light_runs: Arc::clone(runs.1),
        })
    }

    /// The photo's surface for `key`, made when it has none: waits for the network when it is running for this key, stops a run
    /// that was started in the background for another one, and runs the network itself when nobody does. A surface that cannot be
    /// made is kept as the failure of its key.
    ///
    /// # Errors
    ///
    /// [`RenderError::Cancelled`] when `cancel` is cancelled (or a run of this call was stopped because the person left the photo
    /// and the call is a background one), and the errors of the picture and the model.
    fn ensure_surface_entry(
        &self,
        graph: &Arc<PhotoGraph>,
        model: &SurfaceEngine,
        src: &PhotoSource,
        key: &SurfaceKey,
        speculative: bool,
        cancel: &CancelToken,
    ) -> Result<Arc<SurfaceEntry>, RenderError> {
        let slot = &graph.surface;
        loop {
            if cancel.is_cancelled() {
                return Err(RenderError::Cancelled);
            }
            let mut st = lock(&slot.state);
            if let Some(ready) = st.ready.as_ref().filter(|e| e.key == key.text) {
                return Ok(Arc::clone(ready));
            }
            if let Some(run) = &st.running {
                // A run for another picture that nobody asked for in words is stopped; one an export is waiting for is not.
                if run.key != key.text && run.speculative && !speculative {
                    run.stop.cancel();
                }
                let (guard, _) = slot
                    .cv
                    .wait_timeout(st, WAIT_STEP)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                drop(guard);
                continue;
            }
            let stop = CancelToken::new();
            st.running = Some(Running {
                key: key.text.clone(),
                stop: stop.clone(),
                speculative,
            });
            drop(st);
            let result = self.make_surface_entry(
                model,
                src,
                key,
                (&slot.visibility_runs, &slot.light_map_runs),
                &stop,
                &|| cancel.is_cancelled(),
            );
            let mut st = lock(&slot.state);
            st.running = None;
            match result {
                Ok(entry) => {
                    let entry = Arc::new(entry);
                    st.ready = Some(Arc::clone(&entry));
                    st.failed = None;
                    st.networks += 1;
                    st.face_runs += u64::from(entry.faces.is_some());
                    slot.cv.notify_all();
                    return Ok(entry);
                }
                Err(RenderError::Cancelled) => {
                    slot.cv.notify_all();
                    drop(st);
                    if speculative || cancel.is_cancelled() {
                        return Err(RenderError::Cancelled);
                    }
                }
                Err(e) => {
                    st.failed = Some((key.text.clone(), e.to_string()));
                    slot.cv.notify_all();
                    return Err(e);
                }
            }
        }
    }

    /// Asks for the surface of the photo's picture in the background (`docs/36` section 3.7: when an enabled Relight node that does
    /// something appears on the photo, or Show surface map or Show light is on, RL-17). Returns at once. Nothing is done when the
    /// model is missing, the photo has the surface, the network is working for it, it failed for this picture, or a worker already
    /// wants it; a worker waits until nobody has changed the wish for a moment (150 ms) so a stream of requests makes one surface.
    pub fn surface_prepare(&self, src: &PhotoSource) {
        let Some(model) = self.surface_model() else {
            return;
        };
        let Ok(key) = self.surface_key(src) else {
            return;
        };
        let graph = self.graph(src.id);
        self.surface_prepare_keyed(&graph, &model, src, key);
    }

    fn surface_prepare_keyed(
        &self,
        graph: &Arc<PhotoGraph>,
        model: &Arc<SurfaceEngine>,
        src: &PhotoSource,
        key: SurfaceKey,
    ) {
        {
            let mut st = lock(&graph.surface.state);
            if st.ready.as_ref().is_some_and(|r| r.key == key.text)
                || st.failed.as_ref().is_some_and(|(k, _)| *k == key.text)
                || st.running.as_ref().is_some_and(|r| r.key == key.text)
                || st.wanted.as_ref().is_some_and(|w| w.key == key)
            {
                return;
            }
            if let Some(run) = st.running.as_ref().filter(|r| r.speculative) {
                run.stop.cancel();
            }
            st.wanted = Some(Wanted {
                key,
                src: src.clone(),
                at: Instant::now(),
            });
            if st.worker {
                return;
            }
            st.worker = true;
            st.workers += 1;
        }
        let renderer = self.clone();
        let (worker_graph, worker_model) = (Arc::clone(graph), Arc::clone(model));
        let spawned = std::thread::Builder::new()
            .name("yellowmoon-surface-prepare".to_owned())
            .spawn(move || renderer.surface_worker(&worker_graph, &worker_model));
        if let Err(e) = spawned {
            tracing::error!(error = %e, "the Surface worker could not start");
            let mut st = lock(&graph.surface.state);
            st.worker = false;
            st.wanted = None;
        }
    }

    /// The background worker of a photo: makes what is wanted, one picture at a time, until nothing is. A wish is taken once it has
    /// been left alone for [`PREPARE_DEBOUNCE`]. The listener hears [`SurfacePhase::Started`] when the first run begins and
    /// [`SurfacePhase::Finished`] when the worker ends; a worker whose wishes were all dropped before a run began (the person left
    /// the photo) ends without a word.
    fn surface_worker(&self, graph: &Arc<PhotoGraph>, model: &Arc<SurfaceEngine>) {
        let id = graph.id();
        let mut announced = false;
        let mut failed: Option<String> = None;
        loop {
            let wanted = {
                let mut st = lock(&graph.surface.state);
                match &st.wanted {
                    None => {
                        st.worker = false;
                        st.finding = false;
                        break;
                    }
                    Some(w) if w.at.elapsed() < PREPARE_DEBOUNCE => {
                        let wait = PREPARE_DEBOUNCE - w.at.elapsed();
                        drop(st);
                        std::thread::sleep(wait);
                        continue;
                    }
                    Some(_) => st.wanted.take(),
                }
            };
            let Some(wanted) = wanted else { continue };
            if self.is_retired(id) {
                continue;
            }
            lock(&graph.surface.state).finding = true;
            if !announced {
                announced = true;
                self.surface_notify(id, SurfacePhase::Started);
            }
            match self.ensure_surface_entry(
                graph,
                model,
                &wanted.src,
                &wanted.key,
                true,
                &CancelToken::new(),
            ) {
                Ok(e) => {
                    failed = None;
                    tracing::debug!(ms = e.ms, "the surface is ready");
                }
                Err(RenderError::Cancelled) => {}
                Err(e) => {
                    tracing::warn!(error = %e, "the surface could not be made");
                    failed = Some(e.to_string());
                }
            }
        }
        if announced {
            self.surface_notify(id, SurfacePhase::Finished { failed });
        }
    }

    /// Asks again for the photo's surface after it failed ("Try again" in the note of the Light card, `docs/36` section 3.7):
    /// forgets the failure kept for the picture of these settings and asks the background worker for the surface as
    /// [`Renderer::surface_prepare`] does. Returns at once; the listener hears the worker start and end. Nothing happens when the
    /// photo has no failure for this picture (a surface that is ready or being made is left alone), or when the model is missing.
    pub fn surface_retry(&self, src: &PhotoSource) {
        let Some(model) = self.surface_model() else {
            return;
        };
        let Ok(key) = self.surface_key(src) else {
            return;
        };
        let graph = self.graph(src.id);
        {
            let mut st = lock(&graph.surface.state);
            if st.failed.as_ref().is_none_or(|(k, _)| *k != key.text) {
                return;
            }
            st.failed = None;
        }
        self.surface_prepare_keyed(&graph, &model, src, key);
    }

    /// The photo is no longer the one being looked at: the worker stops working for it if it started on its own.
    pub(crate) fn surface_leave(&self, id: PhotoId) {
        if let Some(g) = self.existing_graph(id) {
            g.surface.abandon();
        }
    }

    /// `rho` under photo-frame points for the photo's surface as the cache has it (`docs/36` section 2.4): the Reach ring and the
    /// beam's outline are drawn at this depth. It reads only the newest surface the photo has, for any picture (as a viewer
    /// does while the right one is made), and starts nothing: `None` while there is none (no model, not made yet, failed, a
    /// photo that was never shown).
    ///
    /// `points` are shares of the photo's width and height; the answer has one entry for each, `None` for sky or invalid.
    #[must_use]
    pub fn surface_depth(&self, id: PhotoId, points: &[[f64; 2]]) -> Option<SurfaceDepth> {
        let entry = self.existing_graph(id)?.surface.latest()?;
        let view = entry.planes.view();
        Some(SurfaceDepth {
            f_tilde: view.f_tilde,
            aspect: view.width as f64 / view.height.max(1) as f64,
            rho: points.iter().map(|p| view.rho_at(*p)).collect(),
        })
    }

    /// The photo's surface for the picture of these settings, made now when the photo has none (waiting for the worker when it
    /// runs): for checks and diagnostics, like [`Renderer::depth_map`].
    ///
    /// # Errors
    ///
    /// [`RenderError::Surface`] when there is no model or the surface cannot be made; [`RenderError::Cancelled`]; the errors of the
    /// picture.
    pub fn surface_planes(
        &self,
        src: &PhotoSource,
        cancel: &CancelToken,
    ) -> Result<Arc<SurfacePlanes>, RenderError> {
        let model = self
            .surface_model()
            .ok_or_else(|| RenderError::Surface(NO_SURFACE_MODEL_SENTENCE.to_owned()))?;
        let key = self.surface_key(src)?;
        let graph = self.graph(src.id);
        let entry = self.ensure_surface_entry(&graph, &model, src, &key, false, cancel)?;
        Ok(Arc::clone(&entry.planes))
    }
}

// ---------------------------------------------------------------------------------------------
// The request
// ---------------------------------------------------------------------------------------------

impl Job<'_> {
    /// The photo's surface for the Relight nodes of the plan that ends at `stop`, or `None` when the plan has none that does
    /// something, or this computer has no model (the node is then the identity in a viewer; an export refuses first,
    /// [`Renderer::unmakeable_surface`]).
    ///
    /// A viewer never waits: it takes the surface of the picture it has, asks the worker for the right one and keeps the latest
    /// meanwhile (or nothing, and the listener tells the page to draw again). An export makes its own on the CPU when the photo has
    /// none of the right key, and keeps nothing.
    ///
    /// # Errors
    ///
    /// The errors of the picture and the model for an export, which makes the surface itself; [`RenderError::Cancelled`].
    pub(crate) fn surface_for(
        &mut self,
        settings: &DevelopSettings,
        stop: ym_color::plan::Stop,
    ) -> Result<Option<Arc<SurfaceEntry>>, RenderError> {
        // The Before view runs no node: it asks for no surface, and the worker is never started with its source.
        if self.src.before_view {
            return Ok(None);
        }
        let shown = matches!(stop, ym_color::plan::Stop::Mask(id)
            if self.relight_view().is_some_and(|(node, _)| node == id));
        if !shown && !uses_surface(settings, stop) {
            return Ok(None);
        }
        let Some(model) = self.opts.surface_model.clone().filter(|m| m.available()) else {
            return Ok(None);
        };
        if let Some(entry) = &self.surface.entry {
            return Ok(Some(Arc::clone(entry)));
        }
        let key = match &self.surface.key {
            Some(k) => k.clone(),
            None => {
                let k = self.r.surface_key(self.src)?;
                self.surface.key = Some(k.clone());
                k
            }
        };
        let ready = self.g.surface.latest();
        if let Some(e) = ready.as_ref().filter(|e| e.key == key.text) {
            self.surface.entry = Some(Arc::clone(e));
            return Ok(Some(Arc::clone(e)));
        }
        if self.restartable {
            self.check()?;
            let cancel = self.cancel;
            let made = Arc::new(self.r.make_surface_entry(
                &model,
                self.src,
                &key,
                (
                    &self.g.surface.visibility_runs,
                    &self.g.surface.light_map_runs,
                ),
                cancel,
                &|| false,
            )?);
            self.surface.entry = Some(Arc::clone(&made));
            return Ok(Some(made));
        }
        // A surface that failed for this picture is not asked for again; the node is the identity.
        if self.g.surface.failure(&key.text).is_none() {
            self.r.surface_prepare_keyed(&self.g, &model, self.src, key);
        }
        // Meanwhile the latest surface, from another picture: it stays put while the picture moves.
        Ok(ready)
    }
}

impl Renderer {
    /// The sentence for a photo with a Relight node that does something on a copy of Yellowmoon with no surface model, or `None`
    /// (`docs/36` section 3.7): the export preflight raises it as [`RenderError::Surface`]. A node that is bypassed or at its
    /// identity needs no model.
    #[must_use]
    pub fn unmakeable_surface(&self, settings: &DevelopSettings) -> Option<String> {
        (self.surface_model().is_none() && uses_surface(settings, ym_color::plan::Stop::Output))
            .then(|| NO_SURFACE_MODEL_SENTENCE.to_owned())
    }
}
