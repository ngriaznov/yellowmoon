//! The in-memory `Session`: the photos opened in this run, the current photo, the picked set and
//! each photo's settings and automatic estimates. Nothing is persisted (`docs/01-architecture.md`
//! section Session; hard rule 4 of `AGENTS.md`).
//!
//! # Opening files
//!
//! [`Session::open`] collects the raw files in what it is given (folders are walked for `*.ARW`,
//! `*.DNG` and `*.RAF`, case-insensitively, one level deep unless [`OpenOptions::recursive`]; other
//! files and `.`-files such as macOS's `._DSC0001.ARW` are ignored), probes them in parallel (`ym_raw::metadata::probe`,
//! well under 20 ms each), registers a photo for each and returns. A file that fails the probe is a
//! photo that is *Skipped* with the plain-words reason of `docs/04` (the UI's CAN'T OPEN). Then one
//! background job per photo runs on the decode pool:
//!
//! ```text
//! decode -> automatic estimates -> thumbnail (the hook of part 2) -> Ready
//! ```
//!
//! The pool has `min(available_parallelism - 2, 6)` threads (at least one) and never touches the
//! GPU. It takes the current photo's job first, so a photo the user is waiting for is not behind
//! 500 others. A failing file never blocks the others: its job ends in *Skipped*, and a panic in a
//! job is caught and reported the same way.
//!
//! # Progress events
//!
//! Each photo emits [`PhotoProgress`] events, in this order per photo (photos interleave):
//!
//! ```text
//! probe(done) | decode(start) decode(done) | estimate(start) estimate(done)
//!             | thumbnail(start) [ThumbnailReady] thumbnail(done)
//! ```
//!
//! `thumbnail(done)` is *Ready*. A failure ends the photo's sequence with one event that carries
//! `error` (its stage, `done = true`): *Skipped*. [`PhotoStatus`] is what `session_state` shows:
//! Waiting, Developing at a stage, Ready or Skipped with the reason. Events go to the
//! [`EventSink`]; they are emitted while an internal lock is held (that is what makes "no event
//! after `close` returns" true), so a sink must not call back into the session. Forward them to a
//! channel ([`EventSink::channel`]) or to the webview.
//!
//! # Memory
//!
//! At most [`MOSAIC_CACHE_LEN`] decoded mosaics are kept: the current photo and its neighbours. A
//! mosaic outside that window is dropped when its job is done, and [`Session::raw_image`] decodes
//! again when something needs one (a render, Pick white, Re-run). Moving the current photo queues
//! the new window for decoding; a queued prefetch is dropped unless its photo is still in the window
//! when it runs. Callers that ask for a photo while it is being decoded wait for that decode and
//! share its image: one decode per photo at a time.
//!
//! # Removing photos
//!
//! [`Session::remove`] takes photos out of the filmstrip (the files on disk are never touched) and [`Session::restore_removed`]
//! puts the last removal back where it was, with the photos' settings, picks and estimates exactly as they were. The queued
//! jobs of removed photos are dropped, a running one stops at its next stage, and no event about a removed photo is sent once
//! `remove` returns (each photo carries an `incarnation` that jobs copy, so the job of a photo that was removed and put back
//! cannot report as the new one). The shared estimates below follow the set of photos that is left. With Apple Auto, a
//! removed photo keeps its answer for Undo but is no work for the worker, and an answer that arrives for it is dropped
//! (see the Apple Auto section below).
//!
//! # Shared estimates
//!
//! Two parts of the estimates depend on the other photos: burst frames share the median exposure
//! (`docs/02`, step 6) and photos of the same body, ISO, bit depth and compression pool their
//! noise estimate (`docs/06`). The session keeps each photo's own values and serves the shared ones
//! from [`Session::view`] / [`Session::estimates`]. Both are deterministic functions of the set of
//! photos, never of which job finished first. When a burst's median moves, the photos whose
//! exposure changed get [`SessionEvent::EstimatesChanged`].
//!
//! # Apple Auto
//!
//! With advisors ([`SessionEnv::with_apple_auto`], `docs/19`, `docs/22`), the session has more
//! threads, the Auto workers (as many as the largest `concurrency()` of its advisors). While a
//! provider acts ([`crate::apple_auto::Activity`]: an advisor for the chosen provider, available,
//! and its consent saved or the run naming it) they ask about photos, at most the chosen advisor's
//! `concurrency()` at once and never one photo twice: the photo on screen first, then the photos an export is waiting for, then the others in
//! filmstrip order. The picture it shows the model is rendered from the photo's own estimates by the
//! [`PictureRenderer`] hook, after the development job's thumbnail (or by the worker when its turn
//! comes, decoding the file again). The answer (or the failure) is kept in memory; the served
//! estimates take its values (burst frames share the median of their steps) and the photo, and any
//! photo whose values moved, get [`SessionEvent::EstimatesChanged`] and a new thumbnail. Nothing
//! waits for the worker except an export ([`Session::estimates_final`]) and
//! [`Session::wait_idle`]; the viewer shows the rule meanwhile. The advisor is never called on a
//! caller's thread or under the session's lock. A panic in a request (the advisor, the picture,
//! storing the result, the event sink) fails that photo with kind `other` and the worker goes on;
//! a worker that cannot start, or stops, leaves the session as one without an advisor, so nothing
//! waits for it. Answers are kept per photo **and per provider** (`docs/22` section 10.5): switching
//! provider asks the photos that have no answer from the new one and leaves the others' in place.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use ym_color::consts::Vec3;
use ym_color::exposure::{BurstFrame, burst_groups, share_burst_ev};
use ym_color::look::{LookTransform, ParametricLook};
use ym_lens::LensLibrary;
use ym_looks::library::LookId;
use ym_ml::bokeh_net::BokehNet;
use ym_ml::crop_net::CropNet;
use ym_noise::estimate::PoolKey;
use ym_noise::priors::{NoisePrior, PriorStore};
use ym_profiles::profile::Profile;
use ym_profiles::registry::ProfileStore;
use ym_raw::decode::RawImage;
use ym_raw::error::RawError;
use ym_raw::metadata::RawMetadata;

use crate::album::{
    Album, AlbumOutcome, AlbumPhoto, AlbumPhotoState, AlbumState, Fingerprint, album_dir,
    not_found_sentence, resolve_relative,
};
use crate::apple_auto::{
    Activity, AdvisorAnswer, AdvisorError, AdvisorPicture, AppleAuto, AutoAdvisor, AutoSteps,
    Availability, FailureKind, RETRIES, RETRY_PAUSE_MS, UnavailableReason, effective_instructions,
    share_burst_steps,
};
use crate::auto::{
    AutoError, AutoEstimates, AutoInputs, IlluminantModels, NoisePool, POOL_MAX_FILES, burst_frame,
    meta_image_size, noise_prior, pick_white_sample, pool_key, tables_of,
};
use crate::auto_crop::{CropSuggestion, suggestion, suggestion_corrected};
use crate::auto_provider::{
    AdvisorDetails, AutoChoice, AutoConsent, AutoProvider, AutoStatus, ProviderAdvisors,
    StatusInput,
};
use crate::camera::{CameraCard, CameraInfo, PhotoCamera};
use crate::data_dir::{DataDirError, find_data_dir};
use crate::media::{CHANGED_MESSAGE, FileStamp, Guarded, Media, NO_ANSWER_MESSAGE, ReadFailure};
use crate::pipeline::perspective::focal_diagonals;
use crate::scheduler::{MemoryLedger, Reservation, total_ram_bytes};
use crate::settings::{
    CROP_ANGLE_RANGE_DEG, CropAspect, DevelopSettings, Orientation, Perspective, ResolvedSettings,
    SettingsError, SettingsPatch,
};

/// How many decoded mosaics the session keeps: the current photo, the previous and the next
/// (`docs/01` section Scheduling and threads).
pub const MOSAIC_CACHE_LEN: usize = 3;

/// The message of the Start screen when a drop holds no ARW file (`docs/11` section Start).
pub const NO_ARW_MESSAGE: &str = "No ARW, DNG or RAF files in what you dropped.";

/// The bytes of a decoded mosaic of `width` x `height` photosites: two bytes each (`docs/26` H-13).
fn mosaic_bytes(width: u32, height: u32) -> u64 {
    2 * u64::from(width) * u64::from(height)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One run at a time per key. The first caller for a key runs the work (the leader); callers that
/// arrive while it runs wait for its result and share it, instead of repeating the work.
///
/// A leader that fails, or panics, leaves the waiters with nothing: each looks again and may lead
/// a run of its own, so every caller still gets its own error.
struct SingleFlight<K, V> {
    flights: Mutex<HashMap<K, Arc<Flight<V>>>>,
}

/// A run in progress and, once it is over, what came of it.
struct Flight<V> {
    outcome: Mutex<Outcome<V>>,
    done: Condvar,
}

enum Outcome<V> {
    Running,
    Done(V),
    Failed,
}

/// What a caller of [`SingleFlight::join`] is to do.
enum Role<'a, K: std::hash::Hash + Eq + Copy, V: Clone> {
    /// Another caller is running it: [`Flight::wait`] for the result.
    Wait(Arc<Flight<V>>),
    /// This caller runs it and ends it with [`Lead::finish`].
    Lead(Lead<'a, K, V>),
}

/// The leader's end of a run. Dropped without [`Lead::finish`] (an error, a panic), it ends the run
/// as failed, so the waiters never wait for ever.
struct Lead<'a, K: std::hash::Hash + Eq + Copy, V: Clone> {
    owner: &'a SingleFlight<K, V>,
    key: K,
    flight: Arc<Flight<V>>,
    ended: bool,
}

impl<K: std::hash::Hash + Eq + Copy, V: Clone> SingleFlight<K, V> {
    fn new() -> Self {
        Self {
            flights: Mutex::new(HashMap::new()),
        }
    }

    /// Joins the run for `key`, or starts one.
    fn join(&self, key: K) -> Role<'_, K, V> {
        let mut flights = lock(&self.flights);
        if let Some(flight) = flights.get(&key) {
            return Role::Wait(Arc::clone(flight));
        }
        let flight = Arc::new(Flight {
            outcome: Mutex::new(Outcome::Running),
            done: Condvar::new(),
        });
        flights.insert(key, Arc::clone(&flight));
        Role::Lead(Lead {
            owner: self,
            key,
            flight,
            ended: false,
        })
    }
}

impl<V: Clone> Flight<V> {
    /// Waits for the leader; `None` when it failed.
    fn wait(&self) -> Option<V> {
        let mut outcome = lock(&self.outcome);
        loop {
            match &*outcome {
                Outcome::Running => {
                    outcome = self
                        .done
                        .wait(outcome)
                        .unwrap_or_else(PoisonError::into_inner);
                }
                Outcome::Done(value) => return Some(value.clone()),
                Outcome::Failed => return None,
            }
        }
    }
}

impl<K: std::hash::Hash + Eq + Copy, V: Clone> Lead<'_, K, V> {
    /// Ends the run with its result (`None` for a failure) and wakes the waiters.
    fn finish(mut self, value: Option<V>) {
        self.end(value);
    }

    fn end(&mut self, value: Option<V>) {
        if std::mem::replace(&mut self.ended, true) {
            return;
        }
        *lock(&self.flight.outcome) = value.map_or(Outcome::Failed, Outcome::Done);
        self.flight.done.notify_all();
        let mut flights = lock(&self.owner.flights);
        if flights
            .get(&self.key)
            .is_some_and(|f| Arc::ptr_eq(f, &self.flight))
        {
            flights.remove(&self.key);
        }
    }
}

impl<K: std::hash::Hash + Eq + Copy, V: Clone> Drop for Lead<'_, K, V> {
    fn drop(&mut self) {
        self.end(None);
    }
}

// ---------------------------------------------------------------------------------------------
// Identifiers, status and events (the wire shapes of src/api/types.ts)
// ---------------------------------------------------------------------------------------------

/// Identifies a photo for the lifetime of the session only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PhotoId(pub u32);

impl std::fmt::Display for PhotoId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Stages of the background job that develops a freshly opened photo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhotoStage {
    /// The metadata probe.
    Probe,
    /// Decoding the raw data.
    Decode,
    /// The automatic estimates.
    Estimate,
    /// The thumbnail render.
    Thumbnail,
    /// Apple Auto's answer (`docs/19` section 6): started while Apple Auto acts on the photo and has
    /// not answered for it, done when the answer or a failure arrived or Apple Auto stopped acting on
    /// it. Sent only by a session with an Apple Auto advisor, after the photo's other stages or when
    /// its state changes later (new instructions, Re-run, the preference); the photo is ready, and
    /// can be edited, before this stage is done.
    Apple,
}

/// A photo's place in the development pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PhotoStatus {
    /// Probed, waiting for a decode thread.
    Waiting,
    /// A stage is running.
    Developing {
        /// The stage in flight.
        stage: PhotoStage,
    },
    /// Developed: estimates and thumbnail are there.
    Ready,
    /// Can't be developed; the plain-words reason.
    Skipped {
        /// What went wrong and what to do next.
        reason: String,
    },
}

/// `photo_progress { id, stage, done, error }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhotoProgress {
    /// The photo.
    pub id: PhotoId,
    /// The stage that started or finished.
    pub stage: PhotoStage,
    /// True when the stage has finished. A photo is ready when `thumbnail` is done.
    pub done: bool,
    /// The plain-words reason when the photo can't be developed (it becomes Skipped).
    pub error: Option<String>,
}

/// `thumbnail_ready { id, png_bytes }`: a PNG of at most 240 px on its long edge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThumbnailReady {
    /// The photo.
    pub id: PhotoId,
    /// The PNG file.
    pub png_bytes: Vec<u8>,
}

/// What the session tells its listeners.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionEvent {
    /// A development stage started or finished.
    PhotoProgress(PhotoProgress),
    /// A thumbnail was rendered.
    ThumbnailReady(ThumbnailReady),
    /// The estimates a photo resolves against changed because other photos finished (the burst
    /// median moved): re-render it and its thumbnail.
    EstimatesChanged {
        /// The photo.
        id: PhotoId,
    },
}

impl SessionEvent {
    /// The name of the event on the bridge (`photo_progress`, `thumbnail_ready`,
    /// `estimates_changed`).
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::PhotoProgress(_) => "photo_progress",
            Self::ThumbnailReady(_) => "thumbnail_ready",
            Self::EstimatesChanged { .. } => "estimates_changed",
        }
    }
}

/// Where session events go: a callback the app or the CLI provides.
#[derive(Clone)]
pub struct EventSink(Arc<dyn Fn(SessionEvent) + Send + Sync>);

impl EventSink {
    /// A sink that calls `f` for every event. `f` runs while the session holds an internal lock:
    /// it must be quick and must not call back into the session.
    pub fn new(f: impl Fn(SessionEvent) + Send + Sync + 'static) -> Self {
        Self(Arc::new(f))
    }

    /// A sink that drops every event.
    #[must_use]
    pub fn none() -> Self {
        Self::new(|_| {})
    }

    /// A sink that sends every event into a channel, and the receiving end.
    #[must_use]
    pub fn channel() -> (Self, mpsc::Receiver<SessionEvent>) {
        let (tx, rx) = mpsc::channel();
        let tx = Mutex::new(tx);
        (
            Self::new(move |e| {
                let _ = lock(&tx).send(e);
            }),
            rx,
        )
    }

    fn send(&self, event: SessionEvent) {
        (self.0)(event);
    }
}

impl std::fmt::Debug for EventSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("EventSink")
    }
}

// ---------------------------------------------------------------------------------------------
// Summaries
// ---------------------------------------------------------------------------------------------

/// What the UI needs to know about one photo without asking for its settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhotoSummary {
    /// The photo.
    pub id: PhotoId,
    /// File name with its extension: `DSC04204.ARW`.
    pub file_name: String,
    /// The detected body and the profile used.
    pub camera: CameraInfo,
    /// ISO, 0 when the file does not say.
    pub iso: u32,
    /// Exposure time in seconds (0.008 for 1/125), 0 when unknown.
    pub shutter_s: f64,
    /// F-number, 0 when unknown.
    pub aperture_f: f64,
    /// Capture time as local ISO 8601 without a zone (`2026-10-04T17:42:10`); empty when unknown.
    pub captured_at: String,
    /// The focal length in diagonals of the canvas that a perspective correction of this photo uses
    /// ([`focal_diagonals`](crate::pipeline::perspective::focal_diagonals), `docs/40` section 2.2), 0 when
    /// the photo could not be read.
    #[serde(default)]
    pub focal_diagonals: f64,
    /// Width in pixels after the camera's orientation.
    pub width_px: u32,
    /// Height in pixels after the camera's orientation.
    pub height_px: u32,
    /// Where the photo is in development.
    pub status: PhotoStatus,
    /// Picked for the batch actions.
    pub picked: bool,
    /// Lossless M or S: the camera already processed it, so colour emulation is approximate.
    pub reduced: bool,
    /// Apple Auto acts on the photo and has not answered for it yet (`docs/19` section 6): its Auto
    /// values are Yellowmoon's own until the answer. The `apple` stage of [`PhotoProgress`] reports
    /// each change.
    #[serde(default)]
    pub apple_pending: bool,
}

/// The session as the webview mirrors it (`session_state`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionState {
    /// Name of the folder the photos came from, for the header cell.
    pub folder_name: Option<String>,
    /// The photos in filmstrip order.
    pub photos: Vec<PhotoSummary>,
    /// Index of the current photo; null when the session is empty.
    pub current_index: Option<usize>,
    /// Ids of the picked photos.
    pub picked: Vec<PhotoId>,
    /// Where Export saves by default: `<source folder> export` next to the source folder.
    pub default_export_folder: Option<String>,
}

/// "Apply to" on the Look card: which photos a command acts on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApplyScope {
    /// The current photo.
    This,
    /// The picked photos.
    Picked,
    /// Every photo.
    All,
}

/// What [`Session::paste_settings`] did to one photo: the fields it changed, as a pair of patches
/// the caller can keep as one undo step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PastedPhoto {
    /// The photo.
    pub id: PhotoId,
    /// The changed fields as they were (what Undo sends). Empty when the photo already had the
    /// pasted settings.
    pub before: SettingsPatch,
    /// The same fields as they are now (what Redo sends).
    pub after: SettingsPatch,
}

/// What [`Session::paste_settings`] did.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PasteReport {
    /// The photos that took the settings, in the order they were asked for.
    pub pasted: Vec<PastedPhoto>,
    /// The photos left out: still developing, failed or not in the session.
    pub skipped: Vec<PhotoId>,
}

/// One photo of the strip as an album saves it ([`Session::capture_photos`]).
#[derive(Debug, Clone)]
pub struct PhotoCapture {
    /// The photo.
    pub id: PhotoId,
    /// Its path (a failed entry's is the album's absolute path).
    pub path: PathBuf,
    /// Its settings as stored: Auto kept, nothing pinned.
    pub settings: DevelopSettings,
    /// Picked for the batch actions.
    pub picked: bool,
    /// The photo on screen.
    pub current: bool,
    /// The provider's answer the photo uses, when one answered.
    pub answer: Option<AppleAuto>,
    /// The fingerprint an album gave the photo, kept for when the file cannot be read.
    pub fingerprint: Option<Fingerprint>,
}

/// Gives a photo what an album kept of it: its settings, its provider's answer and its fingerprint, and freezes its Auto grading
/// so that nothing asks a provider about it (`Photo::auto_frozen`).
fn give_album_entry(photo: &mut Photo, entry: &AlbumPhoto) {
    photo.settings = match entry.settings.clone().validated() {
        Ok((settings, _)) => settings,
        Err(_) => entry.settings.clone(),
    };
    photo.auto_frozen = true;
    photo.kept_fingerprint = Some(entry.fingerprint.clone());
    if let Some(answer) = &entry.auto
        && let Some(slot) = answer.provider.slot()
    {
        photo.apple_results[slot] = Some(answer.to_applied());
    }
}

/// What [`Session::remove`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RemoveOutcome {
    /// The photos taken out of the session, in filmstrip order. An id that was not in the session is not listed; when
    /// none was, this is empty and nothing changed.
    pub removed: Vec<PhotoId>,
    /// The current photo afterwards: the one it was, or when that was removed the next photo that stays (the previous one
    /// when the last was removed); `None` when no photo is left.
    pub current: Option<PhotoId>,
    /// Photos that stay whose served estimates moved because of the photos that left (the burst median exposure, the
    /// steps Apple Auto's answers give the burst, and for the current photo the pooled noise). Each one was sent
    /// [`SessionEvent::EstimatesChanged`].
    pub estimates_changed: Vec<PhotoId>,
}

/// What [`Session::restore_removed`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RestoreOutcome {
    /// The photos put back, in filmstrip order.
    pub restored: Vec<PhotoId>,
    /// Photos of the removal that stayed out because their file was added again meanwhile.
    pub already_open: usize,
    /// The current photo afterwards.
    pub current: Option<PhotoId>,
    /// Photos that were in the session whose served estimates moved because the restored photos joined their burst or
    /// their noise pool (the median exposure, Apple Auto's steps of the burst, the pooled noise). Each one was sent
    /// [`SessionEvent::EstimatesChanged`].
    pub estimates_changed: Vec<PhotoId>,
}

// ---------------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------------

/// Why a session command failed. The text is plain words with a next step where there is one.
#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    /// No photo has this id.
    #[error("That photo isn't in the session any more.")]
    UnknownPhoto(PhotoId),
    /// The photo's estimates are not there yet.
    #[error("This photo is still being developed. Try again in a moment.")]
    NotReady(PhotoId),
    /// The photo could not be developed; the text is the reason it was skipped with.
    #[error("{0}")]
    Skipped(String),
    /// A decode failed (when a mosaic had to be read again).
    #[error(transparent)]
    Decode(#[from] RawError),
    /// The automatic estimates failed.
    #[error(transparent)]
    Estimate(#[from] AutoError),
    /// A settings value or patch was refused.
    #[error(transparent)]
    Settings(#[from] SettingsError),
    /// The data folder could not be found or read.
    #[error("{0}")]
    Data(String),
    /// Auto crop could not look at the photo (`docs/20-auto-crop.md` §3).
    #[error("Couldn't suggest a frame for this photo: {0}")]
    AutoCrop(String),
}

impl From<DataDirError> for SessionError {
    fn from(e: DataDirError) -> Self {
        Self::Data(e.to_string())
    }
}

// ---------------------------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------------------------

/// What a rendered thumbnail is made from (part 2 implements [`ThumbnailRenderer`]).
pub struct ThumbnailInput<'a> {
    /// The photo.
    pub id: PhotoId,
    /// The decoded raw data.
    pub raw: &'a Arc<RawImage>,
    /// The camera match.
    pub camera: &'a PhotoCamera,
    /// The profile the photo uses.
    pub profile: &'a Arc<Profile>,
    /// The estimates (burst and pooled values applied).
    pub estimates: &'a Arc<AutoEstimates>,
    /// The photo's settings (the defaults when it is first developed).
    pub settings: &'a DevelopSettings,
    /// True when the job was cancelled (the session closed): stop early.
    pub cancelled: &'a dyn Fn() -> bool,
}

/// The thumbnail hook: renders the quarter-resolution classical preview of a freshly developed
/// photo and returns it as a PNG of at most 240 px on its long edge. Implemented by the render
/// graph (part 2); without one the thumbnail stage is a no-op and a photo is Ready after its
/// estimates.
pub trait ThumbnailRenderer: Send + Sync {
    /// Renders one thumbnail. An `Err` is the plain-words reason the photo is Skipped with.
    ///
    /// # Errors
    ///
    /// Whatever the renderer reports.
    fn render(&self, input: &ThumbnailInput<'_>) -> Result<Vec<u8>, String>;
}

/// What Apple Auto's picture is made from (`docs/19` section 3).
pub struct PictureInput<'a> {
    /// The photo.
    pub id: PhotoId,
    /// The decoded raw data.
    pub raw: &'a Arc<RawImage>,
    /// The camera match.
    pub camera: &'a PhotoCamera,
    /// The profile the photo uses.
    pub profile: &'a Arc<Profile>,
    /// The photo's own estimates: the rule for this photo alone (its own exposure after the
    /// highlight guard and its own noise, not the burst median or the pooled noise, and no Apple
    /// values), so the picture depends on the photo alone and not on the order photos develop in.
    pub estimates: &'a Arc<AutoEstimates>,
    /// True when the request was abandoned (the session closed): stop early.
    pub cancelled: &'a dyn Fn() -> bool,
}

/// The hook that renders the picture Apple Auto's model sees (`docs/19` section 3): the photo at its
/// default settings through the Signature look and the cine rendering, at 768 px on the long edge, on the CPU
/// reference path, 8-bit sRGB. Implemented by the render graph
/// ([`crate::pipeline::AdvisorPictures`]); tests may give a cheaper one.
pub trait PictureRenderer: Send + Sync {
    /// Renders one picture. An `Err` fails the photo's request with [`FailureKind::Other`].
    ///
    /// # Errors
    ///
    /// Whatever the renderer reports.
    fn render(&self, input: &PictureInput<'_>) -> Result<AdvisorPicture, String>;
}

/// The Auto providers' part of a [`SessionEnv`] (`docs/19` sections 2, 6 and 12; `docs/22` sections
/// 10 and 11).
#[derive(Clone)]
pub struct AppleAutoEnv {
    /// What looks at the photos: Apple's model through `ym-apple`, the programs through
    /// `ym-agents`, or test advisors.
    pub advisors: ProviderAdvisors,
    /// What renders the pictures they see.
    pub pictures: Arc<dyn PictureRenderer>,
    /// The saved `auto_provider` when the session starts ([`Session::set_auto_preference`] changes
    /// it).
    pub preference: AutoProvider,
    /// The saved consent when the session starts ([`Session::set_auto_consent`] changes it).
    pub consent: AutoConsent,
    /// How the run chooses ([`Session::set_auto_choice`] changes it).
    pub choice: AutoChoice,
    /// The person's own instructions for the model when the session starts (the
    /// `apple_auto_instructions` preference, or `ym --auto-instructions`); `""` for the
    /// default ([`crate::apple_auto::effective_instructions`]).
    /// [`Session::set_apple_auto_instructions`] changes them.
    pub instructions: String,
    /// The pause before a request that macOS asked to wait is tried again: [`RETRY_PAUSE_MS`]
    /// (tests shorten it).
    pub retry_pause: Duration,
}

impl AppleAutoEnv {
    /// Auto providers with these advisors and picture renderer, the preference Apple Intelligence,
    /// no consent, the choice [`AutoChoice::FromPreference`] and the documented retry pause.
    #[must_use]
    pub fn new(advisors: ProviderAdvisors, pictures: Arc<dyn PictureRenderer>) -> Self {
        Self {
            advisors,
            pictures,
            preference: AutoProvider::Apple,
            consent: AutoConsent::default(),
            choice: AutoChoice::FromPreference,
            instructions: String::new(),
            retry_pause: Duration::from_millis(RETRY_PAUSE_MS),
        }
    }
}

impl std::fmt::Debug for AppleAutoEnv {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AppleAutoEnv")
            .field("advisors", &self.advisors)
            .field("preference", &self.preference)
            .field("consent", &self.consent)
            .field("choice", &self.choice)
            .field("instructions", &self.instructions)
            .field("retry_pause", &self.retry_pause)
            .finish_non_exhaustive()
    }
}

/// Everything a session needs from outside: the loaded data, the event sink and the knobs.
#[derive(Clone)]
pub struct SessionEnv {
    /// Camera profiles and the registry.
    pub profiles: Arc<ProfileStore>,
    /// Noise priors by body.
    pub priors: Arc<PriorStore>,
    /// Illuminant estimator models by profile (the as-shot fallback where there is none).
    pub illuminants: Arc<IlluminantModels>,
    /// Where progress events go.
    pub events: EventSink,
    /// The thumbnail hook, if the render graph is attached.
    pub thumbnails: Option<Arc<dyn ThumbnailRenderer>>,
    /// The user's default look: the look of every photo opened from now on.
    pub default_look: LookId,
    /// The look Apple Auto's pictures are rendered with: Signature, read from
    /// `<data>/looks/builtin/signature.json` by [`SessionEnv::load`] (`None`, the identity look, when the
    /// file is missing or unusable). It does not follow the user's default look.
    pub reference_look: Option<Arc<LookTransform>>,
    /// Threads of the decode pool.
    pub decode_threads: usize,
    /// A profile id that replaces the detected one (the CLI's `--profile`).
    pub forced_profile: Option<String>,
    /// The Auto providers, when the app or `ym` gives advisors (`docs/19`, `docs/22`); `None`
    /// everywhere else, which is Default Auto only.
    pub apple_auto: Option<AppleAutoEnv>,
    /// The renderer of the picture Auto crop looks at (`docs/20-auto-crop.md` §4), the same as
    /// Apple Auto's. Without it Auto crop uses Apple Auto's renderer, and without either it is not
    /// available.
    pub pictures: Option<Arc<dyn PictureRenderer>>,
    /// Auto crop's crop model (`<data_root>/models/crop`, `docs/20` §6), or why it could not be
    /// loaded; Auto crop answers that reason as its error.
    pub crop_model: Result<Arc<CropNet>, String>,
    /// The seven lenses (`<data_root>/lenses`, `docs/21` section 6), loaded and checked once, or why
    /// they could not be: a missing or damaged folder is not a crash, the lens list is then empty
    /// and a lens setting renders as no lens (the render's note says so).
    pub lens_library: Result<Arc<LensLibrary>, String>,
    /// The bokeh map network (`<data_root>/models/bokeh`, `docs/21` section 7), loaded once, or why it could
    /// not be: without it the lens's bokeh reshaping reads the blur from the classical detector (the render is
    /// still made; only the map is less sure).
    pub bokeh_model: Result<Arc<BokehNet>, String>,
    /// How files that may not answer are touched: the probe, the whole-file read and the canonical
    /// path, with their time limits (`docs/26` H-15). The standard value uses the real calls.
    pub media: Media,
    /// The memory ledger of the render engine, when there is one: every decoded mosaic (a develop
    /// job's, the cache's, a render's) is reserved in it while it is held, and a job that cannot
    /// reserve waits (`docs/26` H-13). `None` counts nothing and waits for nothing.
    pub ledger: Option<Arc<MemoryLedger>>,
    /// The switch that pauses the decode pool's optional jobs (prefetches and thumbnail refreshes) while memory is critical
    /// (`docs/26` H-14). `None`: never paused.
    pub background_gate: Option<Arc<crate::scheduler::BackgroundGate>>,
}

/// Auto crop's model from `<data_root>/models/crop`, checked against its `SHA256SUMS`; a missing or
/// damaged file is the reason Auto crop gives instead of a frame.
fn load_crop_model(data_root: &Path) -> Result<Arc<CropNet>, String> {
    CropNet::load(&data_root.join("models").join("crop"))
        .map(Arc::new)
        .map_err(|e| {
            tracing::warn!(error = %e, "Auto crop's model is not usable");
            format!("the crop model could not be loaded ({e})")
        })
}

/// The bokeh map network from `<data_root>/models/bokeh`, checked against its `SHA256SUMS`; a missing or damaged
/// file is the reason it gives instead of a model, and the lens falls back to the classical detector.
fn load_bokeh_model(data_root: &Path) -> Result<Arc<BokehNet>, String> {
    BokehNet::load_bundled(data_root).map(Arc::new).map_err(|e| {
        tracing::warn!(error = %e, "the bokeh map model is not usable; the classical detector is used");
        format!("the bokeh model could not be loaded ({e})")
    })
}

/// The lens library from `<data_root>/lenses`, checked against its `SHA256SUMS`; a missing or damaged
/// folder is the reason the lens list gives instead of lenses.
fn load_lens_library(data_root: &Path) -> Result<Arc<LensLibrary>, String> {
    LensLibrary::load(data_root).map(Arc::new).map_err(|e| {
        tracing::warn!(error = %e, "the lens data are not usable");
        format!("the lens data could not be loaded ({e})")
    })
}

/// The most develop jobs at once, whatever the machine.
pub const MAX_DECODE_THREADS: usize = 6;

/// What one develop job of a 61 MP photo is counted at when the pool is sized: its mosaic
/// (`2 B x w x h`, 120 MB) and the scratch the job works in (the estimates, the thumbnail render and
/// the Apple Auto picture), 1.25 GiB in all. It is a budget share, not a measured peak: it is set
/// so that the pool the rule gives is three threads on an 8 GB machine and six on a 16 GB one
/// (`docs/26` H-13, `docs/17`); the ledger counts the mosaic itself, exactly.
pub const DEVELOP_JOB_BYTES: u64 = 5 << 28;

/// The share of the RAM the develop pool may plan for: half, before the 6 GiB cap of
/// [`crate::scheduler::MemoryBudget`] (the cap is for the caches, not the pool).
pub const DEVELOP_POOL_RAM_SHARE: (u64, u64) = (1, 2);

/// The decode pool size for a machine with `cores` cores and `ram_bytes` of RAM (`None`: not
/// known): `min(cores - 2, 6, max(1, ram / 2 / DEVELOP_JOB_BYTES))`, at least one. A table:
///
/// | RAM | 4 GiB | 8 GiB | 16 GiB | 32 GiB |
/// |---|---|---|---|---|
/// | threads (8 cores or more) | 1 | 3 | 6 | 6 |
#[must_use]
pub fn default_decode_threads_for(cores: usize, ram_bytes: Option<u64>) -> usize {
    let by_cores = cores.saturating_sub(2).clamp(1, MAX_DECODE_THREADS);
    let Some(ram) = ram_bytes else {
        return by_cores;
    };
    let (num, den) = DEVELOP_POOL_RAM_SHARE;
    let by_ram =
        u128::from(ram) * u128::from(num) / u128::from(den) / u128::from(DEVELOP_JOB_BYTES);
    let by_ram = usize::try_from(by_ram).unwrap_or(usize::MAX).max(1);
    by_cores.min(by_ram)
}

/// The decode pool size here: [`default_decode_threads_for`] with this machine's cores and RAM
/// (`YELLOWMOON_RAM_GB` replaces the RAM).
#[must_use]
pub fn default_decode_threads() -> usize {
    let cpus = std::thread::available_parallelism().map_or(2, std::num::NonZero::get);
    default_decode_threads_for(cpus, total_ram_bytes())
}

/// The Signature look Apple Auto's pictures are rendered with: `<data_root>/looks/builtin/signature.json`,
/// baked like any built-in look. `None` when there is no such file or it cannot be used (the pictures are
/// then rendered with the identity look).
fn load_reference_look(data_root: &Path) -> Option<Arc<LookTransform>> {
    let text = std::fs::read_to_string(
        data_root
            .join("looks")
            .join("builtin")
            .join("signature.json"),
    )
    .ok()?;
    let look = ParametricLook::from_json(&text).ok()?.to_transform().ok()?;
    Some(Arc::new(look))
}

impl SessionEnv {
    /// Loads the profiles, the noise priors and the illuminant models from a data folder
    /// (`<data_root>/cameras`, `<data_root>/models/illum`, ...).
    ///
    /// # Errors
    ///
    /// [`SessionError::Data`] when the profiles or priors cannot be read (a missing illuminant
    /// model is not an error: that profile uses the as-shot fallback).
    pub fn load(data_root: &Path) -> Result<Self, SessionError> {
        let profiles =
            ProfileStore::load(data_root).map_err(|e| SessionError::Data(e.to_string()))?;
        let priors = PriorStore::load_dir(&data_root.join("cameras").join("noise"))
            .map_err(|e| SessionError::Data(e.to_string()))?;
        let illuminants = IlluminantModels::load(data_root, &profiles);
        Ok(Self {
            profiles: Arc::new(profiles),
            priors: Arc::new(priors),
            illuminants: Arc::new(illuminants),
            events: EventSink::none(),
            thumbnails: None,
            // No look library is attached yet, so the identity look; `Core::open` sets the user's
            // default look (Signature out of the box) with `with_default_look`.
            default_look: LookId::neutral(),
            reference_look: load_reference_look(data_root),
            decode_threads: default_decode_threads(),
            forced_profile: None,
            apple_auto: None,
            pictures: None,
            crop_model: load_crop_model(data_root),
            lens_library: load_lens_library(data_root),
            bokeh_model: load_bokeh_model(data_root),
            media: Media::new(),
            ledger: None,
            background_gate: None,
        })
    }

    /// [`SessionEnv::load`] from the data folder of the running process (`docs/01` section Finding
    /// `data/`).
    ///
    /// # Errors
    ///
    /// [`SessionError::Data`] when the folder is missing or unreadable.
    pub fn from_data_dir() -> Result<Self, SessionError> {
        Self::load(&find_data_dir()?)
    }

    /// Counts the mosaics the session holds in `ledger` (the render engine's).
    #[must_use]
    pub fn with_ledger(mut self, ledger: Arc<MemoryLedger>) -> Self {
        self.ledger = Some(ledger);
        self
    }

    /// Lets `gate` pause the prefetches and thumbnail refreshes of the decode pool (`docs/26` H-14).
    #[must_use]
    pub fn with_background_gate(mut self, gate: Arc<crate::scheduler::BackgroundGate>) -> Self {
        self.background_gate = Some(gate);
        self
    }

    /// Sets where events go.
    #[must_use]
    pub fn with_events(mut self, events: EventSink) -> Self {
        self.events = events;
        self
    }

    /// Attaches the thumbnail renderer.
    #[must_use]
    pub fn with_thumbnails(mut self, renderer: Arc<dyn ThumbnailRenderer>) -> Self {
        self.thumbnails = Some(renderer);
        self
    }

    /// Sets the default look of new photos.
    #[must_use]
    pub fn with_default_look(mut self, look: LookId) -> Self {
        self.default_look = look;
        self
    }

    /// Gives the session the Auto providers (`docs/19`, `docs/22`): the advisors and the renderer of
    /// their pictures.
    #[must_use]
    pub fn with_apple_auto(mut self, apple: AppleAutoEnv) -> Self {
        self.apple_auto = Some(apple);
        self
    }

    /// Gives Auto crop the renderer of its pictures (`docs/20-auto-crop.md` §4).
    #[must_use]
    pub fn with_pictures(mut self, pictures: Arc<dyn PictureRenderer>) -> Self {
        self.pictures = Some(pictures);
        self
    }

    /// Sets how files that may not answer are touched (a test seam, `docs/26` H-15).
    #[must_use]
    pub fn with_media(mut self, media: Media) -> Self {
        self.media = media;
        self
    }

    /// Sets the number of decode threads (at least one).
    #[must_use]
    pub fn with_decode_threads(mut self, threads: usize) -> Self {
        self.decode_threads = threads.max(1);
        self
    }

    /// Forces a camera profile for every photo (`ym render --profile`).
    ///
    /// # Errors
    ///
    /// [`SessionError::Data`] with the valid ids when `id` names no profile.
    pub fn with_forced_profile(mut self, id: &str) -> Result<Self, SessionError> {
        match self.profiles.profile_by_name(id.trim()) {
            Some(p) => {
                self.forced_profile = Some(p.id.to_string());
                Ok(self)
            }
            None => Err(SessionError::Data(format!(
                "There is no camera profile called {id}. The profiles are: {}.",
                self.profiles
                    .profile_ids()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ))),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Opening: collecting files
// ---------------------------------------------------------------------------------------------

/// How [`Session::open`] reads folders.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OpenOptions {
    /// Walk subfolders too (the CLI's `--recursive`). The app opens one folder level.
    pub recursive: bool,
}

/// What [`Session::open`] found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpenOutcome {
    /// The photos added, in filmstrip order.
    pub added: Vec<PhotoId>,
    /// ARW files that were already in the session (same file) and so were not added again. A file
    /// counts once, however often the call listed it.
    pub already_open: usize,
    /// Files and folder entries that were ignored: not ARW, or hidden `.` files.
    pub ignored: usize,
    /// Paths that do not exist.
    pub missing: Vec<PathBuf>,
    /// Folders that exist but could not be read (no permission, a drive that went away), in the
    /// order they were met. A folder that was read and held no ARW file is not here.
    pub unreadable: Vec<PathBuf>,
    /// True when the first of [`unreadable`](Self::unreadable) was refused with `EPERM` ("Operation
    /// not permitted": on macOS the privacy block of Desktop, Documents and removable volumes).
    pub unreadable_privacy_block: bool,
    /// True when [`Session::cancel_open`] stopped the call: the files read before that are in
    /// [`added`](Self::added), the others were dropped.
    pub cancelled: bool,
}

/// How far reading the files of an open has got (`docs/26` P3-3): `done` of `total` files probed.
/// Sent at the start (`done` is 0), after every [`OPEN_PROGRESS_STEP`] files and at the end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenProgress {
    /// Files probed so far.
    pub done: usize,
    /// Files to probe.
    pub total: usize,
}

/// Files between two [`OpenProgress`] reports.
pub const OPEN_PROGRESS_STEP: usize = 50;

/// Writes the log line of a read that failed (`detail` is for the log, never for the person).
fn log_read_failure(id: PhotoId, failure: &ReadFailure) {
    match failure {
        ReadFailure::Raw(e) => tracing::warn!(
            photo = id.0,
            kind = e.kind(),
            detail = e.detail().as_deref().unwrap_or(""),
            "the file could not be decoded"
        ),
        ReadFailure::Changed => {
            tracing::warn!(photo = id.0, "the file changed after it was opened");
        }
    }
}

/// What a probe gave: the metadata with the file's stamp, or why there is none.
type Probed = Result<(RawMetadata, Option<FileStamp>), ProbeFailure>;

/// Why a file has no metadata.
#[derive(Debug)]
enum ProbeFailure {
    /// The file is not a readable ARW.
    Raw(RawError),
    /// The file did not answer in time (`docs/26` H-15).
    NoAnswer,
    /// An album's photo that is not there: the sentence the cell shows ("Not found: /Users/anna/…"), `docs/31` section 4.
    Missing(String),
}

impl OpenOutcome {
    /// True when what was given held no ARW file at all: the Start screen says
    /// [`NO_ARW_MESSAGE`].
    #[must_use]
    pub fn no_arw(&self) -> bool {
        self.added.is_empty() && self.already_open == 0
    }

    /// The message for the Start screen, when there is one: [`unreadable_message`] when a folder
    /// could not be read, else [`NO_ARW_MESSAGE`] for what was read and held no ARW file.
    #[must_use]
    pub fn message(&self) -> Option<String> {
        if !self.no_arw() || self.cancelled {
            return None;
        }
        unreadable_message(
            &self.unreadable,
            self.unreadable_privacy_block && cfg!(target_os = "macos"),
        )
        .or_else(|| Some(NO_ARW_MESSAGE.to_owned()))
    }
}

/// The folder's name as the messages say it: its last component, else the whole path.
fn folder_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

/// The sentence for folders that could not be read (`docs/26` P1-1), or `None` when there are
/// none. It names the first folder and counts the others ("…and 2 more folders."). `privacy` is
/// the macOS privacy block on the first folder: the sentence then says where to allow access.
#[must_use]
pub fn unreadable_message(folders: &[PathBuf], privacy: bool) -> Option<String> {
    let (first, rest) = folders.split_first()?;
    let name = folder_name(first);
    let mut text = if privacy {
        format!(
            "Yellowmoon can't read the folder {name}. Allow access in System Settings, under Privacy & Security › Files and Folders (or Full Disk Access), then try again."
        )
    } else {
        format!(
            "Yellowmoon can't read the folder {name}. Check that it is still there and that you may open it, then try again."
        )
    };
    match rest.len() {
        0 => {}
        1 => text.push_str(" …and 1 more folder."),
        n => text.push_str(&format!(" …and {n} more folders.")),
    }
    Some(text)
}

/// True for the error of a folder macOS will not let the app read: `PermissionDenied` with
/// `EPERM` (1), where an ordinary missing permission is `EACCES` (13).
#[must_use]
pub fn is_privacy_block(error: &std::io::Error) -> bool {
    cfg!(unix)
        && error.kind() == std::io::ErrorKind::PermissionDenied
        && error.raw_os_error() == Some(1)
}

#[derive(Debug, Default)]
struct Collected {
    files: Vec<PathBuf>,
    ignored: usize,
    missing: Vec<PathBuf>,
    unreadable: Vec<PathBuf>,
    unreadable_privacy_block: bool,
    /// The only folder that was given, if exactly one folder and nothing else was.
    single_folder: Option<PathBuf>,
}

fn is_arw(path: &Path) -> bool {
    crate::raw_files::is_raw_path(path)
}

fn is_hidden(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with('.'))
}

/// The entries of a folder, unsorted; the error when it cannot be listed.
fn list_dir(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    Ok(std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect())
}

/// How a folder is listed: [`list_dir`], or a stand-in that fails (the tests of the unreadable
/// folder, which cannot rely on `chmod` when they run as root).
type Lister<'a> = &'a dyn Fn(&Path) -> std::io::Result<Vec<PathBuf>>;

fn walk(dir: &Path, recursive: bool, out: &mut Collected, list: Lister<'_>) {
    let mut entries = match list(dir) {
        Ok(entries) => entries,
        Err(error) => {
            if out.unreadable.is_empty() {
                out.unreadable_privacy_block = is_privacy_block(&error);
            }
            out.unreadable.push(dir.to_path_buf());
            return;
        }
    };
    entries.sort();
    for path in entries {
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        let is_dir = meta.is_dir();
        let is_file = meta.is_file() || (meta.file_type().is_symlink() && path.is_file());
        if is_hidden(&path) {
            out.ignored += 1;
        } else if is_dir {
            if recursive {
                walk(&path, recursive, out, list);
            }
        } else if is_file && is_arw(&path) {
            out.files.push(path);
        } else {
            out.ignored += 1;
        }
    }
}

fn collect(paths: &[PathBuf], recursive: bool) -> Collected {
    collect_with(paths, recursive, &list_dir)
}

fn collect_with(paths: &[PathBuf], recursive: bool, list: Lister<'_>) -> Collected {
    let mut out = Collected::default();
    for path in paths {
        if path.is_dir() {
            walk(path, recursive, &mut out, list);
        } else if path.is_file() {
            if is_arw(path) {
                out.files.push(path.clone());
            } else {
                out.ignored += 1;
            }
        } else {
            out.missing.push(path.clone());
        }
    }
    if let [only] = paths
        && only.is_dir()
    {
        out.single_folder = Some(named_folder(only));
    }
    out
}

/// The folder all of the given photos are in, if they share one.
fn common_parent(st: &State, ids: &[PhotoId]) -> Option<PathBuf> {
    let mut parents = ids
        .iter()
        .filter_map(|id| st.photo(*id))
        .map(|p| p.path.parent().map(Path::to_path_buf));
    let first = parents.next()??;
    parents.all(|p| p.as_ref() == Some(&first)).then_some(first)
}

fn canonical(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// `path` made absolute against the working directory without resolving symbolic links (the
/// photo keeps the name the user gave it). A path that cannot be made absolute is kept.
fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

/// A folder the user gave, in a form that has a name: `.` and `..` have none, so they are
/// resolved (`ym render .` names its export folder after the folder it is run in).
fn named_folder(path: &Path) -> PathBuf {
    let abs = absolute(path);
    if abs.file_name().is_some() {
        abs
    } else {
        canonical(path)
    }
}

// ---------------------------------------------------------------------------------------------
// Internal state
// ---------------------------------------------------------------------------------------------

/// The Pick white sample that belongs to `white_pick`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PickedWhite {
    /// The point, as in `DevelopSettings::white_pick`.
    pub point: [f64; 2],
    /// The 5 x 5 median of the g0-balanced camera RGB there ([`pick_white_sample`]).
    pub sample: Vec3,
}

/// Where the picture Apple Auto's model sees stands, while the photo waits for its turn.
#[derive(Debug, Clone, Default)]
enum PictureSlot {
    /// None: the worker renders it when the photo's turn comes.
    #[default]
    Empty,
    /// The development job is rendering it: the worker leaves the photo until it is there.
    Rendering,
    /// Rendered, waiting for its turn (dropped once the answer arrives, hard rule 4).
    Ready(Arc<AdvisorPicture>),
}

/// What a photo's served estimates were made from, besides its own: the rule's exposure after the
/// burst median, and Apple Auto's steps in effect and state.
#[derive(Debug, Clone, PartialEq)]
struct Served {
    rule_ev: f64,
    steps: Option<AutoSteps>,
    state: AppleAuto,
    /// The provider whose grading `steps` and `state` are: the chosen one while a provider acts or
    /// is asked about, Default Auto while the state is off.
    provider: AutoProvider,
}

/// What a refresh of the served estimates changed.
#[derive(Debug, Default)]
struct Refresh {
    /// Photos a viewer should react to (`estimates_changed`).
    changed: Vec<PhotoId>,
    /// Photos whose picture changed because Apple Auto's values moved: their thumbnails are rendered
    /// again.
    repaint: Vec<PhotoId>,
}

/// How many Apple Auto pictures the development jobs keep in memory at once (about 1.2 MB each).
/// A photo developed beyond that has its picture rendered by the worker when its turn comes, from
/// the file again (the same bytes: the picture depends on the photo alone).
const PICTURES_HELD: usize = 64;

/// How long [`Session::cancel_auto`] waits for the programs the Auto advisors started to be reaped and
/// their temporary folders removed (`docs/22` section 9.4). A program that ignores the polite stop is
/// killed after 2 s of grace (`ym-agents`, `process.rs`, `TERM_GRACE`; this crate does not depend on
/// `ym-agents`, so the number is written here) and is gone a few milliseconds later, so this is that
/// grace plus 2 s: a loaded machine has a whole 2 s of margin. A program that stops on `SIGTERM` is
/// not waited for any longer than it takes to be reaped.
pub const AUTO_CANCEL_WAIT: Duration = Duration::from_secs(4);

struct Photo {
    id: PhotoId,
    path: PathBuf,
    /// The canonical form of `path`, the key of the set of files already open (`State::known`).
    canon: PathBuf,
    /// The file's length and modification time at the probe; every later read of the file compares
    /// them first (`docs/26` P1-4). `None` when the photo was not probed or `stat` failed then.
    stamp: Option<FileStamp>,
    /// Counts the times the photo was taken out of the session ([`Session::remove`]). A job carries the number the photo
    /// had when it was queued, so the job of a photo that was removed and put back stops: the photo has a new job.
    incarnation: u32,
    summary: PhotoSummary,
    meta: Option<Arc<RawMetadata>>,
    camera: Option<PhotoCamera>,
    profile: Option<Arc<Profile>>,
    pool_key: Option<PoolKey>,
    burst: Option<BurstFrame>,
    /// The photo's own estimates.
    own: Option<Arc<AutoEstimates>>,
    /// The estimates served: own, with the burst median and the pooled noise.
    effective: Option<Arc<AutoEstimates>>,
    /// Bumped whenever `own` is replaced (the pool of a group is rebuilt only when this changed).
    own_gen: u64,
    /// The version of the noise pool the effective noise was built from.
    noise_version: u64,
    settings: DevelopSettings,
    pick: Option<PickedWhite>,
    /// Bumped whenever the effective estimates change; the render graph's cache key.
    version: u64,
    /// Each provider's result for the current `own` estimates ([`AppleAuto::Answered`] or
    /// [`AppleAuto::Failed`]), by [`AutoProvider::slot`] (Apple, Claude Code, Antigravity); kept
    /// while the provider is not the chosen one, dropped by Re-run and by new instructions.
    apple_results: [Option<AppleAuto>; 3],
    /// The picture Apple Auto's model will see.
    apple_picture: PictureSlot,
    /// What the listeners were last told of the photo's `apple` stage: true while it waits for
    /// Apple Auto's answer ([`Inner::sync_apple_stage`]).
    apple_pending_sent: bool,
    /// What `effective` was made from (see [`Served`]).
    served: Option<Served>,
    /// Apple Auto moved the photo's values before its first thumbnail was out: the development job
    /// renders the thumbnail again when it is done.
    repaint: bool,
    /// Auto crop's analysis of the photo's picture, with the `own_gen` it was made for
    /// ([`Session::suggest_crop`]); in memory only.
    crop_analysis: Option<(u64, Arc<ym_compose::Analysis>)>,
    /// Opened from an album (`docs/31` section 4): no provider is asked about the photo, so it is graded by the stored answer
    /// or by Default Auto's rule, until Re-run or new instructions for the model ask again.
    auto_frozen: bool,
    /// The fingerprint the album had for the photo, written back when the file cannot be read (a failed entry kept in the strip).
    kept_fingerprint: Option<Fingerprint>,
}

/// The session's Auto switches and what the workers are doing.
#[derive(Debug, Clone)]
struct AppleState {
    /// Whether the session has advisors at all (false once the workers are gone).
    has_advisors: bool,
    /// The saved `auto_provider`.
    preference: AutoProvider,
    /// How this run chooses.
    choice: AutoChoice,
    /// The saved consent.
    consent: AutoConsent,
    /// The last availability read of each advisor, by [`AutoProvider::slot`]; `None` before the
    /// first read or where no advisor is registered.
    availability: [Option<Availability>; 3],
    /// How many requests each advisor takes at once, by slot (fixed when the session starts).
    concurrency: [usize; 3],
    /// The photos an export waits for, in the order they were asked for.
    urgent: Vec<PhotoId>,
    /// The requests being made: the photo and the provider asked. Each provider's advisor takes at
    /// most its own `concurrency()` at once; a request made before the provider changed finishes
    /// without holding up the new one.
    in_flight: Vec<(PhotoId, AutoProvider)>,
    /// The person's own instructions, `""` for the default.
    instructions: Arc<str>,
    /// Bumped when the instructions change: an answer to a request made with older instructions
    /// is dropped and the photo asked again.
    instructions_gen: u64,
}

impl Default for AppleState {
    /// No advisor, the preference Apple Intelligence (its default), the run following it and the
    /// default instructions.
    fn default() -> Self {
        Self {
            has_advisors: false,
            preference: AutoProvider::Apple,
            choice: AutoChoice::FromPreference,
            consent: AutoConsent::default(),
            availability: [None, None, None],
            concurrency: [1, 1, 1],
            urgent: Vec::new(),
            in_flight: Vec::new(),
            instructions: Arc::from(""),
            instructions_gen: 0,
        }
    }
}

impl AppleState {
    /// The provider chosen for this run: the preference, or the one the run named.
    fn chosen(&self) -> AutoProvider {
        self.choice.chosen(self.preference)
    }

    /// Whether the chosen provider could act if it were available: it is not a cloud program, the run
    /// named it (which is the consent for the run), or its consent is saved (`docs/22` sections 10.2
    /// and 10.4). A provider that could not act is never asked to probe: a run touches no program it
    /// does not use (`docs/22` section 13.1), and the app asks nothing of a program the person has
    /// not agreed to use.
    fn chosen_may_act(&self) -> bool {
        let chosen = self.chosen();
        !chosen.is_cloud() || self.choice.is_explicit() || self.consent.get(chosen)
    }

    /// The last availability read of the chosen provider's advisor.
    fn chosen_availability(&self) -> Option<&Availability> {
        self.chosen()
            .slot()
            .and_then(|slot| self.availability[slot].as_ref())
    }

    /// How many requests the chosen provider's advisor takes at once.
    fn chosen_concurrency(&self) -> usize {
        self.chosen().slot().map_or(1, |s| self.concurrency[s])
    }

    fn activity(&self) -> Activity {
        Activity::decide(
            self.has_advisors,
            self.chosen(),
            self.choice.is_explicit(),
            &self.consent,
            self.chosen_availability(),
        )
    }
}

impl Photo {
    /// This photo's result from `provider` for its current estimates (`None` for Yellowmoon's own
    /// Auto and for a provider that has not answered).
    fn apple_result(&self, provider: AutoProvider) -> Option<&AppleAuto> {
        provider.slot().and_then(|s| self.apple_results[s].as_ref())
    }
}

struct GroupPool {
    /// Bumped when the pool is rebuilt from a different set of estimates.
    version: u64,
    pool: NoisePool,
    /// The members the pool was built from: photo id and `own_gen`.
    signature: Vec<(PhotoId, u64)>,
}

#[derive(Default)]
struct MosaicCache {
    /// The photo, its mosaic and the bytes the ledger holds for it (shared with the job that
    /// decoded it until that job ends). Dropping an entry gives the bytes back.
    entries: Vec<(PhotoId, Arc<RawImage>, Option<Arc<Reservation>>)>,
    max_len: usize,
}

/// A photo taken out of the session, and what it takes to put it back.
struct RemovedPhoto {
    /// Its place in the filmstrip before the removal.
    place: usize,
    photo: Photo,
    picked: bool,
}

/// The photos of the last removal, kept in memory for [`Session::restore_removed`] until the next removal, until the
/// session is closed, or until files are opened into the emptied session (a new session).
struct Removal {
    /// In filmstrip order.
    photos: Vec<RemovedPhoto>,
    /// The current photo before the removal.
    was_current: Option<PhotoId>,
    /// The current photo after it: the one `was_current` handed over to.
    successor: Option<PhotoId>,
    /// The session's folder before the removal, for a session that is empty when the photos come back.
    folder: Option<PathBuf>,
    mixed_folders: bool,
    /// The generation of Apple Auto's instructions when the photos left: their answers are good only while it is the
    /// session's (new instructions drop every answer of the session, and these photos were not in it to be dropped).
    instructions_gen: u64,
}

struct State {
    photos: Vec<Photo>,
    index: HashMap<PhotoId, usize>,
    next_id: u32,
    current: Option<usize>,
    picked: BTreeSet<PhotoId>,
    known: HashSet<PathBuf>,
    folder: Option<PathBuf>,
    mixed_folders: bool,
    pools: HashMap<PoolKey, GroupPool>,
    cache: MosaicCache,
    default_look: LookId,
    apple: AppleState,
    /// What [`Session::restore_removed`] puts back.
    removal: Option<Removal>,
    /// The open album (`docs/31` section 6), set by [`Session::open_album`] and [`Session::set_album`].
    album: Option<AlbumMeta>,
    /// Counts every change to the album: a setting of any photo, a pick, a photo added or removed, a photo put back. The album
    /// is edited while this is not what it was at the last save. Undo bumps it too: it never clears the state.
    edits: u64,
    /// The edited state flipped to true since the listeners were last told ([`Inner::flush_album_event`]).
    album_notify: bool,
}

/// The album the session has open: its file, and the value of [`State::edits`] when it was opened or last saved.
struct AlbumMeta {
    path: PathBuf,
    saved: u64,
}

impl State {
    /// One more change to the album.
    fn bump(&mut self) {
        if self.album.as_ref().is_some_and(|a| a.saved == self.edits) {
            self.album_notify = true;
        }
        self.edits += 1;
    }

    /// The state of the open album.
    fn album_state(&self) -> Option<AlbumState> {
        self.album
            .as_ref()
            .map(|a| AlbumState::new(&a.path, a.saved != self.edits))
    }

    fn new(default_look: LookId) -> Self {
        Self {
            photos: Vec::new(),
            index: HashMap::new(),
            next_id: 1,
            current: None,
            picked: BTreeSet::new(),
            known: HashSet::new(),
            folder: None,
            mixed_folders: false,
            pools: HashMap::new(),
            cache: MosaicCache::default(),
            default_look,
            apple: AppleState::default(),
            removal: None,
            album: None,
            edits: 0,
            album_notify: false,
        }
    }

    /// Forgets every photo. Ids keep counting: a command or job that outlives the close names an
    /// id that no longer exists, instead of a different photo of the next session. Apple Auto's
    /// switches stay; its answers go with the photos.
    fn clear(&mut self) {
        let look = self.default_look.clone();
        let next_id = self.next_id;
        let apple = AppleState {
            urgent: Vec::new(),
            in_flight: Vec::new(),
            ..self.apple.clone()
        };
        *self = Self::new(look);
        self.next_id = next_id;
        self.apple = apple;
    }

    fn photo(&self, id: PhotoId) -> Option<&Photo> {
        self.index.get(&id).map(|&i| &self.photos[i])
    }

    /// Whether the photo is in the session (and, with `incarnation`, has not been taken out and put back since).
    fn has_photo(&self, id: PhotoId, incarnation: Option<u32>) -> bool {
        self.photo(id)
            .is_some_and(|p| incarnation.is_none_or(|n| p.incarnation == n))
    }

    /// Rebuilds the id-to-place map after photos came out of the list or went into it.
    fn reindex(&mut self) {
        self.index = self
            .photos
            .iter()
            .enumerate()
            .map(|(i, p)| (p.id, i))
            .collect();
    }

    /// The photos of the window around the current one that are developed and whose mosaic is not cached: what a
    /// move of the current photo queues for decoding.
    fn prefetch_candidates(&self) -> Vec<PhotoId> {
        self.window()
            .into_iter()
            .map(|w| &self.photos[w])
            .filter(|p| p.effective.is_some() && self.cache_get(p.id).is_none())
            .map(|p| p.id)
            .collect()
    }

    /// The indices of the photos whose mosaic is worth keeping: current, previous, next.
    fn window(&self) -> Vec<usize> {
        let Some(cur) = self.current else {
            return Vec::new();
        };
        let lo = cur.saturating_sub(1);
        let hi = (cur + 1).min(self.photos.len().saturating_sub(1));
        (lo..=hi).collect()
    }

    fn in_window(&self, id: PhotoId) -> bool {
        self.index
            .get(&id)
            .is_some_and(|i| self.window().contains(i))
    }

    fn cache_get(&self, id: PhotoId) -> Option<Arc<RawImage>> {
        self.cache
            .entries
            .iter()
            .find(|(i, ..)| *i == id)
            .map(|(_, r, _)| r.clone())
    }

    /// Keeps `raw` when its photo is in the window; evicts what fell out of it.
    fn cache_offer(&mut self, id: PhotoId, raw: Arc<RawImage>, held: Option<Arc<Reservation>>) {
        self.cache_trim();
        if self.in_window(id) && self.cache_get(id).is_none() {
            self.cache.entries.push((id, raw, held));
            self.cache.max_len = self.cache.max_len.max(self.cache.entries.len());
        }
    }

    /// Lets go of one cached mosaic to make room for a decode that cannot reserve: the oldest
    /// that is not the current photo's, else the current photo's. Returns whether one went. The
    /// mosaic comes back from the file when it is needed again.
    fn cache_evict_one(&mut self) -> bool {
        let current = self.current.map(|i| self.photos[i].id);
        let victim = self
            .cache
            .entries
            .iter()
            .position(|(id, ..)| Some(*id) != current)
            .or_else(|| (!self.cache.entries.is_empty()).then_some(0));
        victim.map(|i| self.cache.entries.remove(i)).is_some()
    }

    /// Lets go of the cached mosaics a reclaim asks for: all but the photo `what.keep`'s, or all of them.
    /// A mosaic that a render holds goes on living in it; only the cache's claim on it ends.
    fn cache_reclaim(&mut self, what: crate::scheduler::Reclaim) {
        self.cache
            .entries
            .retain(|(id, ..)| !what.all && Some(*id) == what.keep);
    }

    fn cache_trim(&mut self) {
        let window: HashSet<PhotoId> = self
            .window()
            .into_iter()
            .map(|i| self.photos[i].id)
            .collect();
        self.cache.entries.retain(|(id, ..)| window.contains(id));
    }

    /// Recomputes the burst median exposure of every photo with estimates, Apple Auto's steps (each
    /// photo's answer, shared across its burst, `docs/19` section 5) and, for the photos whose pooled
    /// noise is out of date, the pooled noise. Returns the photos whose served estimates changed in a
    /// way a viewer should react to (a different exposure, Apple Auto's values or state, or a
    /// different noise model on the current photo) and those whose picture Apple Auto changed.
    fn refresh_effective(&mut self, priors: &PriorStore) -> Refresh {
        let with: Vec<usize> = (0..self.photos.len())
            .filter(|&i| self.photos[i].own.is_some())
            .collect();
        let frames: Vec<BurstFrame> = with
            .iter()
            .filter_map(|&i| self.photos[i].burst.clone())
            .collect();
        let evs: Vec<f64> = with
            .iter()
            .filter_map(|&i| self.photos[i].own.as_ref().map(|o| o.exposure.own_ev))
            .collect();
        let grouped = frames.len() == with.len();
        let shared = if grouped {
            share_burst_ev(&frames, &evs)
        } else {
            evs
        };
        // Apple Auto: each photo's state, and the steps of its burst (the median of the answered
        // frames' steps; the rule when none answered).
        let activity = self.apple.activity();
        let chosen = self.apple.chosen();
        let states: Vec<AppleAuto> = with
            .iter()
            .map(|&i| {
                let p = &self.photos[i];
                // A frozen photo (an album's) with no answer is never asked: it is graded by the
                // built-in rule, not pending (`docs/31`). Only Re-run unfreezes it.
                if p.auto_frozen && p.apple_result(chosen).is_none() {
                    AppleAuto::Off
                } else {
                    activity.photo_state(p.apple_result(chosen))
                }
            })
            .collect();
        let groups: Vec<usize> = if grouped {
            burst_groups(&frames)
        } else {
            (0..with.len()).collect()
        };
        let group_count = groups.iter().copied().max().map_or(0, |g| g + 1);
        let mut members: Vec<Vec<Option<AutoSteps>>> = vec![Vec::new(); group_count];
        for (slot, g) in groups.iter().enumerate() {
            members[*g].push(states[slot].steps());
        }
        let group_steps: Vec<Option<AutoSteps>> =
            members.iter().map(|m| share_burst_steps(m)).collect();
        let current = self.current;
        let mut refresh = Refresh::default();
        for (slot, &i) in with.iter().enumerate() {
            let served = Served {
                rule_ev: shared.get(slot).copied().unwrap_or(0.0),
                steps: groups.get(slot).and_then(|g| group_steps[*g]),
                state: states[slot].clone(),
                provider: if states[slot] == AppleAuto::Off {
                    AutoProvider::Yellowmoon
                } else {
                    chosen
                },
            };
            if let Some((id, repaint)) =
                self.refresh_photo(i, Some(served), priors, current == Some(i))
            {
                refresh.changed.push(id);
                if repaint {
                    refresh.repaint.push(id);
                }
            }
        }
        refresh
    }

    /// Rebuilds one photo's served estimates when the burst median, Apple Auto's steps or state or
    /// the pooled noise moved; returns its id when a viewer should react, with whether Apple Auto's
    /// values (and so its picture) moved. `served` of `None` keeps what the photo was served from
    /// (the pooled noise alone is refreshed). Cheap when nothing moved: the pooled model is refitted
    /// only for a photo whose pool was rebuilt since.
    fn refresh_photo(
        &mut self,
        i: usize,
        served: Option<Served>,
        priors: &PriorStore,
        is_current: bool,
    ) -> Option<(PhotoId, bool)> {
        let own = self.photos[i].own.clone()?;
        let old = self.photos[i].effective.clone();
        let served = served
            .or_else(|| self.photos[i].served.clone())
            .unwrap_or(Served {
                rule_ev: own.exposure.own_ev,
                steps: None,
                state: AppleAuto::Off,
                provider: AutoProvider::Yellowmoon,
            });
        let values = served.steps.and_then(|s| s.values());
        // `EV = EV_rule + delta`, the rule's value itself when there is no change (bit for bit).
        let ev = match values {
            Some(v) if v.exposure_ev != 0.0 => served.rule_ev + v.exposure_ev,
            _ => served.rule_ev,
        };
        let group_version = self.photos[i]
            .pool_key
            .as_ref()
            .and_then(|k| self.pools.get(k))
            .map(|g| g.version);
        let noise_stale =
            old.is_none() || group_version.is_some_and(|v| v != self.photos[i].noise_version);
        let ev_moved = old
            .as_ref()
            .is_none_or(|o| (o.exposure.ev - ev).abs() > 1e-12);
        // Apple Auto's values (what the pixels see; no answer is the rule, all zeros), its steps (an
        // answer of keep is Apple's source with the rule's values) and the photo's state.
        let apple_moved = old.as_ref().is_some_and(|o| {
            o.apple_steps.and_then(|s| s.values()).unwrap_or_default() != values.unwrap_or_default()
        });
        let steps_moved = old.as_ref().is_some_and(|o| o.apple_steps != served.steps);
        let state_moved = old
            .as_ref()
            .is_some_and(|o| o.apple != served.state || o.provider != served.provider);
        if !noise_stale && !ev_moved && !apple_moved && !steps_moved && !state_moved {
            self.photos[i].served = Some(served);
            return None;
        }
        // The noise: pooled when the photo has a pool, else its own; unchanged when only the
        // exposure or Apple Auto moved.
        let mut noise_version = self.photos[i].noise_version;
        let noise = if noise_stale {
            let pooled = match (self.photos[i].pool_key.clone(), self.photos[i].meta.clone()) {
                (Some(key), Some(meta)) => self.pools.get_mut(&key).map(|group| {
                    noise_version = group.version;
                    group
                        .pool
                        .result_for(&key, &own.noise, &noise_prior(priors, &meta))
                }),
                _ => None,
            };
            pooled.unwrap_or_else(|| own.noise.clone())
        } else {
            old.as_ref()
                .map_or_else(|| own.noise.clone(), |o| o.noise.clone())
        };
        let noise_moved = old.as_ref().is_some_and(|o| o.noise.model != noise.model);
        let mut next = if (served.rule_ev - own.exposure.own_ev).abs() < 1e-12 {
            (*own).clone()
        } else {
            own.with_shared_ev(served.rule_ev)
        };
        next = next.with_noise(noise);
        if (served.steps.is_some() || served.state != AppleAuto::Off)
            && let Some(profile) = self.photos[i].profile.clone()
        {
            next = next.with_apple(
                served.steps,
                served.state.clone(),
                served.provider,
                tables_of(&profile),
            );
        }
        let photo = &mut self.photos[i];
        photo.noise_version = noise_version;
        photo.served = Some(served);
        let changed =
            old.is_none() || ev_moved || noise_moved || apple_moved || steps_moved || state_moved;
        if changed {
            photo.effective = Some(Arc::new(next));
            photo.version += 1;
        }
        let react = old.is_some()
            && (ev_moved
                || apple_moved
                || steps_moved
                || state_moved
                || (noise_moved && is_current));
        react.then_some((photo.id, apple_moved))
    }

    /// Whether the estimates of photo `id` that depend on other photos are final: every photo that
    /// can still move them has finished its own estimates (or failed and never will).
    ///
    /// Two things are shared. The burst median exposure depends on the frames of the photo's burst,
    /// which are known from the metadata alone: the groups are made over **every** photo with a
    /// capture record, so a frame that has not been estimated yet is still a member (grouping only
    /// the estimated photos can split a burst and join it again when the missing frame arrives;
    /// leaving frames out only ever splits a group, so a group whose members are all resolved is
    /// final in the served numbers too). The pooled noise depends on the photos of the pool key
    /// (model, ISO, bit depth, compression), of which the first sixteen estimated ones in id order
    /// build the pool: all of them must be resolved, which is stricter than needed for a group of
    /// more than sixteen and simple. A photo with no ISO has no pool.
    ///
    /// # Errors
    ///
    /// [`SessionError::UnknownPhoto`], and [`SessionError::Skipped`] for a photo that cannot be
    /// developed. A photo with no estimates of its own yet is `Ok(false)`.
    fn estimates_final(&self, id: PhotoId) -> Result<bool, SessionError> {
        self.estimates_blocker(id).map(|b| b.is_none())
    }

    /// What keeps the estimates of photo `id` from being final, in a word for the log (`None` when they are final); see
    /// [`State::estimates_final`].
    ///
    /// # Errors
    ///
    /// As [`State::estimates_final`].
    fn estimates_blocker(&self, id: PhotoId) -> Result<Option<&'static str>, SessionError> {
        let i = *self.index.get(&id).ok_or(SessionError::UnknownPhoto(id))?;
        let photo = &self.photos[i];
        if let PhotoStatus::Skipped { reason } = &photo.summary.status {
            return Err(SessionError::Skipped(reason.clone()));
        }
        if photo.own.is_none() {
            return Ok(Some("the photo has no estimates of its own yet"));
        }
        let resolved =
            |p: &Photo| p.own.is_some() || matches!(p.summary.status, PhotoStatus::Skipped { .. });
        // Apple Auto, while it acts: the photo has its answer or its failure (`docs/19` section 6). A
        // frozen photo (an album's, `Photo::auto_frozen`) is never asked, so it has what it was given
        // (its stored answer, else Default Auto's grade): waiting for it would wait for nobody.
        let apple_active = self.apple.activity().is_active();
        let chosen = self.apple.chosen();
        let settled = |p: &Photo| {
            !apple_active
                || p.auto_frozen
                || p.apple_result(chosen).is_some()
                || matches!(p.summary.status, PhotoStatus::Skipped { .. })
        };
        if !settled(photo) {
            return Ok(Some("the photo waits for its provider's answer"));
        }
        // Every frame of the burst has its estimates, and, with Apple Auto, its answer: the burst
        // shares both.
        if self
            .burst_of(i)
            .into_iter()
            .any(|j| !(resolved(&self.photos[j]) && settled(&self.photos[j])))
        {
            return Ok(Some(
                "a frame of the photo's burst has no estimates or no answer yet",
            ));
        }
        if let Some(key) = &photo.pool_key
            && self
                .photos
                .iter()
                .any(|p| p.pool_key.as_ref() == Some(key) && !resolved(p))
        {
            return Ok(Some("a photo of the noise pool has no estimates yet"));
        }
        Ok(None)
    }

    /// The indices of the frames of photo `i`'s burst, `i` included, in filmstrip order; `[i]` for a
    /// photo without a capture record. As in [`State::estimates_final`], the groups are made over
    /// every photo with a capture record, estimated or not, so a frame still developing is a member.
    fn burst_of(&self, i: usize) -> Vec<usize> {
        if self.photos[i].burst.is_none() {
            return vec![i];
        }
        let members: Vec<usize> = (0..self.photos.len())
            .filter(|&j| self.photos[j].burst.is_some())
            .collect();
        let frames: Vec<BurstFrame> = members
            .iter()
            .filter_map(|&j| self.photos[j].burst.clone())
            .collect();
        let groups = burst_groups(&frames);
        let mine = members.iter().position(|&j| j == i).map(|k| groups[k]);
        members
            .iter()
            .zip(&groups)
            .filter(|&(_, &g)| Some(g) == mine)
            .map(|(&j, _)| j)
            .collect()
    }

    /// Whether the chosen provider acts on the photo and has not answered for it yet: what the
    /// summary's `apple_pending` and the `apple` stage say. A photo still developing counts: it will
    /// be asked.
    fn apple_pending(&self, p: &Photo) -> bool {
        self.apple.activity().is_active()
            && p.apple_result(self.apple.chosen()).is_none()
            && !p.auto_frozen
            && !matches!(p.summary.status, PhotoStatus::Skipped { .. })
    }

    /// Whether the chosen provider still has to be asked about the photo: it has its own estimates,
    /// is not skipped, has no result from `provider` for them and is not being asked about.
    fn apple_wanted(&self, p: &Photo, provider: AutoProvider) -> bool {
        p.own.is_some()
            && p.apple_result(provider).is_none()
            && !p.auto_frozen
            && !self.apple.in_flight.contains(&(p.id, provider))
            && !matches!(p.summary.status, PhotoStatus::Skipped { .. })
    }

    /// The photo an Auto worker asks about next (`docs/19` section 6): the photo on screen, then
    /// the photos an export waits for, then the others in filmstrip order. A photo whose picture the
    /// development job is still rendering waits for it, and a photo being asked about is never
    /// returned. `None` while no provider acts or the chosen advisor's `concurrency()` requests are
    /// in flight.
    fn next_apple_task(&self) -> Option<usize> {
        let provider = self.apple.chosen();
        if self.in_flight_of(provider) >= self.apple.chosen_concurrency()
            || !self.apple.activity().is_active()
        {
            return None;
        }
        let eligible = |i: usize| {
            let p = &self.photos[i];
            self.apple_wanted(p, provider) && !matches!(p.apple_picture, PictureSlot::Rendering)
        };
        self.current
            .filter(|&c| eligible(c))
            .or_else(|| {
                self.apple
                    .urgent
                    .iter()
                    .filter_map(|id| self.index.get(id).copied())
                    .find(|&i| eligible(i))
            })
            .or_else(|| (0..self.photos.len()).find(|&i| eligible(i)))
    }

    /// Whether the Auto workers have work: a request in flight, or a photo to ask about while a
    /// provider acts (and the run is not halted: a halted run asks nothing more, so the photos that
    /// were not asked are not work).
    fn apple_busy(&self, halted: bool) -> bool {
        let provider = self.apple.chosen();
        self.in_flight_of(provider) > 0
            || (!halted
                && self.apple.activity().is_active()
                && self.photos.iter().any(|p| self.apple_wanted(p, provider)))
    }

    /// How many requests to `provider`'s advisor are in flight.
    fn in_flight_of(&self, provider: AutoProvider) -> usize {
        self.apple
            .in_flight
            .iter()
            .filter(|(_, p)| *p == provider)
            .count()
    }

    /// How many pictures the development jobs hold or are rendering.
    fn pictures_held(&self) -> usize {
        self.photos
            .iter()
            .filter(|p| !matches!(p.apple_picture, PictureSlot::Empty))
            .count()
    }

    /// Rebuilds the noise pool of a photo's group when the set of estimates in it changed; the
    /// group's photos are re-served on their next refresh.
    fn rebuild_pool(&mut self, key: &PoolKey, priors: &PriorStore) {
        let mut members: Vec<(PhotoId, u64)> = self
            .photos
            .iter()
            .filter(|p| p.pool_key.as_ref() == Some(key))
            .filter(|p| p.own.as_ref().is_some_and(|o| o.noise.estimate.is_some()))
            .map(|p| (p.id, p.own_gen))
            .collect();
        members.sort_by_key(|m| m.0);
        members.truncate(POOL_MAX_FILES);
        if self.pools.get(key).is_some_and(|g| g.signature == members) {
            return;
        }
        let built: Vec<(Arc<AutoEstimates>, NoisePrior)> = members
            .iter()
            .filter_map(|(id, _)| {
                let p = self.photo(*id)?;
                Some((p.own.clone()?, noise_prior(priors, p.meta.as_ref()?)))
            })
            .collect();
        let pool = NoisePool::build(key, built.iter().map(|(o, p)| (&o.noise, p)));
        let version = self.pools.get(key).map_or(1, |g| g.version + 1);
        self.pools.insert(
            key.clone(),
            GroupPool {
                version,
                pool,
                signature: members,
            },
        );
    }

    /// Takes the photos in `doomed` out of the filmstrip in one step (see [`Session::remove`]): the photos, with their
    /// places and picks, are set aside as the session's [`Removal`] (the files on disk are not touched), the current photo hands over to the next photo that stays (the
    /// previous one when the last was removed), their mosaics leave the cache, and the estimates the remaining photos
    /// share (the burst median, Apple Auto's steps of the burst, the pooled noise) are made again from the photos that are left. Returns the ids taken out,
    /// in filmstrip order, and what the refresh changed; `None` when none of the ids is in the session
    /// (nothing changes, and a removal set aside earlier stays).
    ///
    /// **Apple Auto.** The photos' answers and failures stay with the photos in the [`Removal`] (a removed photo no longer
    /// counts for its burst: its steps are not in the median any more), their pictures are dropped (hard rule 4), they leave
    /// the order of the photos an export waits for, and nothing asks about them: the worker only looks at the photos in the
    /// session. A request that is in flight for one is dropped when it returns ([`Inner::apple_store`]).
    fn take_out(
        &mut self,
        doomed: &HashSet<PhotoId>,
        priors: &PriorStore,
    ) -> Option<(Vec<PhotoId>, Refresh)> {
        if !self.photos.iter().any(|p| doomed.contains(&p.id)) {
            return None;
        }
        self.bump();
        let was_current = self.current.map(|i| self.photos[i].id);
        let successor = match self.current {
            Some(cur) if doomed.contains(&self.photos[cur].id) => {
                let stays = |i: &usize| !doomed.contains(&self.photos[*i].id);
                (cur + 1..self.photos.len())
                    .find(stays)
                    .or_else(|| (0..cur).rev().find(stays))
                    .map(|i| self.photos[i].id)
            }
            _ => was_current,
        };
        let mut taken = Vec::new();
        let mut kept = Vec::with_capacity(self.photos.len());
        for (place, mut photo) in std::mem::take(&mut self.photos).into_iter().enumerate() {
            if doomed.contains(&photo.id) {
                photo.incarnation += 1;
                // The picture is not kept: if the photo comes back unanswered, its turn renders it again.
                photo.apple_picture = PictureSlot::Empty;
                self.known.remove(&photo.canon);
                let picked = self.picked.remove(&photo.id);
                taken.push(RemovedPhoto {
                    place,
                    photo,
                    picked,
                });
            } else {
                kept.push(photo);
            }
        }
        self.photos = kept;
        self.reindex();
        self.current = successor.and_then(|id| self.index.get(&id).copied());
        self.cache.entries.retain(|(id, ..)| !doomed.contains(id));
        self.cache_trim();
        self.apple.urgent.retain(|id| !doomed.contains(id));
        // The burst median, Apple Auto's steps of a burst and the pooled noise are functions of the set of photos: made
        // again from the ones left.
        let keys: HashSet<PoolKey> = taken
            .iter()
            .filter_map(|t| t.photo.pool_key.clone())
            .collect();
        for key in &keys {
            self.rebuild_pool(key, priors);
        }
        let refresh = self.refresh_effective(priors);
        let removed = taken.iter().map(|t| t.photo.id).collect();
        self.removal = Some(Removal {
            photos: taken,
            was_current,
            successor,
            folder: self.folder.clone(),
            mixed_folders: self.mixed_folders,
            instructions_gen: self.apple.instructions_gen,
        });
        Some((removed, refresh))
    }

    /// Puts the photos of the last removal back (see [`Session::restore_removed`]); `None` when there is none.
    ///
    /// **Apple Auto.** A photo comes back with its answer or its failure, unless the instructions changed while it was
    /// out (then every answer of the session was dropped, and its answer is too); a photo without an answer is asked
    /// again by the worker in its turn, and joins the order of the photos an export waits for when it is a frame of
    /// the burst of one of them.
    fn put_back(&mut self, priors: &PriorStore) -> Option<PutBack> {
        let removal = self.removal.take()?;
        let was_empty = self.photos.is_empty();
        let answers_stand = removal.instructions_gen == self.apple.instructions_gen;
        let current_id = self.current.map(|i| self.photos[i].id);
        let mut restored = Vec::new();
        let mut already_open = 0;
        let mut redevelop = Vec::new();
        for RemovedPhoto {
            place,
            mut photo,
            picked,
        } in removal.photos
        {
            // The same file was added again meanwhile: that photo is the one in the session.
            if self.known.contains(&photo.canon) {
                already_open += 1;
                continue;
            }
            if !matches!(
                photo.summary.status,
                PhotoStatus::Ready | PhotoStatus::Skipped { .. }
            ) {
                // Its development was cut short: it starts again.
                photo.summary.status = PhotoStatus::Waiting;
                photo.own = None;
                photo.effective = None;
                photo.served = None;
                redevelop.push(photo.id);
            }
            if !answers_stand {
                photo.apple_results = [None, None, None];
            }
            self.known.insert(photo.canon.clone());
            if picked {
                self.picked.insert(photo.id);
            }
            restored.push(photo.id);
            let at = place.min(self.photos.len());
            self.photos.insert(at, photo);
        }
        self.reindex();
        if !restored.is_empty() {
            self.bump();
        }
        // The photo on screen stays, unless the removal had taken it away and the person has not moved since: then it
        // comes back to it.
        self.current = current_id.and_then(|id| self.index.get(&id).copied());
        let back_to = removal
            .was_current
            .filter(|c| restored.contains(c) && current_id == removal.successor);
        if let Some(c) = back_to {
            self.current = self.index.get(&c).copied();
        }
        if self.current.is_none() && !self.photos.is_empty() {
            self.current = Some(0);
        }
        if !restored.is_empty() {
            if was_empty {
                self.folder = removal.folder;
                self.mixed_folders = removal.mixed_folders;
            } else {
                let source = common_parent(self, &restored);
                if source.is_none() || source != self.folder {
                    self.mixed_folders = true;
                }
            }
        }
        self.cache_trim();
        let keys: HashSet<PoolKey> = restored
            .iter()
            .filter_map(|id| self.photo(*id)?.pool_key.clone())
            .collect();
        for key in &keys {
            self.rebuild_pool(key, priors);
        }
        // A restored frame without an answer is a frame an export waits for when one of its burst-mates is.
        let waiting = self.apple.urgent.clone();
        self.prioritise(&waiting);
        // The photos that came back are not told (the restore hands them over); their thumbnails are still made
        // again when Apple Auto's values for them moved while they were out.
        let Refresh { changed, repaint } = self.refresh_effective(priors);
        let changed = changed
            .into_iter()
            .filter(|c| !restored.contains(c))
            .collect();
        Some(PutBack {
            restored,
            already_open,
            redevelop,
            refresh: Refresh { changed, repaint },
        })
    }

    /// Moves photos up the Apple Auto worker's order (see [`Session::prioritise_apple_auto`]).
    fn prioritise(&mut self, ids: &[PhotoId]) {
        let chosen = self.apple.chosen();
        let mut order: Vec<PhotoId> = Vec::with_capacity(ids.len());
        for id in ids {
            order.push(*id);
            if let Some(&i) = self.index.get(id) {
                order.extend(
                    self.burst_of(i)
                        .into_iter()
                        .map(|j| &self.photos[j])
                        .filter(|p| {
                            p.apple_result(chosen).is_none()
                                && !matches!(p.summary.status, PhotoStatus::Skipped { .. })
                        })
                        .map(|p| p.id),
                );
            }
        }
        for id in order {
            if !self.apple.urgent.contains(&id) {
                self.apple.urgent.push(id);
            }
        }
    }
}

/// What [`State::put_back`] did.
struct PutBack {
    restored: Vec<PhotoId>,
    already_open: usize,
    /// The restored photos whose development had not finished: they need a job again.
    redevelop: Vec<PhotoId>,
    /// The photos to tell (`changed`; the restored ones are left out) and those to render again (`repaint`).
    refresh: Refresh,
}

// ---------------------------------------------------------------------------------------------
// The decode pool
// ---------------------------------------------------------------------------------------------

/// How many times `update_settings` applies its patch again after a conflicting command before it
/// stops waiting for a quiet moment.
const MAX_COMMIT_ATTEMPTS: u32 = 64;

/// Whether a commit of settings waits for the photo's settings to be what the caller started from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Commit {
    /// A patch: only if no other command changed the settings meanwhile.
    IfUnchanged,
    /// A replacement: whatever is there.
    Always,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JobKind {
    /// Decode, estimate, thumbnail.
    Develop,
    /// Decode again so a neighbour of the current photo is cached.
    Prefetch,
    /// Render the thumbnail again: Apple Auto moved the photo's values.
    Thumbnail,
}

#[derive(Debug, Clone, Copy)]
struct Job {
    epoch: u64,
    photo: PhotoId,
    kind: JobKind,
    /// The photo's [`Photo::incarnation`] when the job was queued.
    incarnation: u32,
}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    running: usize,
    shutdown: bool,
}

const NO_PHOTO: u32 = u32::MAX;

struct Inner {
    env: SessionEnv,
    state: Mutex<State>,
    /// Held while an event is checked and sent, and by `close` while it bumps the epoch.
    emit_lock: Mutex<()>,
    epoch: AtomicU64,
    /// Bumped by [`Session::cancel_open`]: an open that began before the bump stops reading files.
    open_cancels: AtomicU64,
    shutdown: AtomicBool,
    current_hint: AtomicU32,
    queue: Mutex<Queue>,
    work: Condvar,
    idle: Condvar,
    /// Jobs started, for tests and `doctor`-style diagnostics.
    jobs_started: AtomicU64,
    /// Files decoded by [`Session::raw_image`] (not by the development jobs), for tests.
    raw_decodes: AtomicU64,
    /// The decodes of [`Session::raw_image`] in progress: callers that ask for a photo that is
    /// being decoded wait for that decode instead of reading the file again.
    decoding: SingleFlight<PhotoId, Arc<RawImage>>,
    /// Wakes the Auto workers, and whoever waits for them to be idle (paired with `state`).
    apple_wake: Condvar,
    /// Calls of the advisors' `ask`, retries included (for tests and diagnostics).
    apple_asks: AtomicU64,
    /// How many decodes hold a mosaic of their own now (a develop job's, or a
    /// [`Session::raw_image`] read): what a decode that cannot reserve waits for. The lock is held
    /// only for a reservation attempt or a count, never while anything else is locked or waited
    /// for.
    mosaic_wait: Mutex<usize>,
    /// Signals that a holder ended, so a waiting decode looks again.
    mosaic_freed: Condvar,
    /// The most holders at once (for tests).
    mosaic_holders_peak: AtomicUsize,
    /// Told when the open album's state changed ([`Session::on_album_changed`]).
    album_listeners: Mutex<Vec<Arc<dyn Fn() + Send + Sync>>>,
}

/// How long a decode waits for other decodes to give their mosaics back before it takes its own
/// bytes anyway. The rule of [`Inner::reserve_mosaic`] never reaches it (it waits only for holders
/// that are running and that wait for nothing); it is the net under a mistake.
const MOSAIC_WAIT_LIMIT: Duration = Duration::from_secs(60);
/// How often a waiting decode looks again without being told.
const MOSAIC_WAIT_SLICE: Duration = Duration::from_millis(25);

/// A decode's claim on memory for one mosaic: the bytes in the ledger, and its place among the
/// running holders. Dropping it ends the claim on every path (success, error, cancel, panic); a
/// mosaic that goes on into the cache keeps the bytes through its own clone of the reservation.
struct MosaicHold<'a> {
    inner: &'a Inner,
    reservation: Option<Arc<Reservation>>,
}

impl MosaicHold<'_> {
    /// The reservation to hand to the cache with the mosaic.
    fn reservation(&self) -> Option<Arc<Reservation>> {
        self.reservation.clone()
    }
}

impl Drop for MosaicHold<'_> {
    fn drop(&mut self) {
        let mut running = lock(&self.inner.mosaic_wait);
        *running -= 1;
        drop(running);
        self.reservation = None;
        self.inner.mosaic_freed.notify_all();
    }
}

/// One Auto worker thread. `asking` is true while it is inside a request: an advisor's call can
/// block for up to the provider's hard stop ([`AutoProvider::timeout_s`]), so dropping the session
/// does not wait for such a worker.
struct AppleWorker {
    handle: JoinHandle<()>,
    asking: Arc<AtomicBool>,
}

/// The session: photos in memory, the current photo, the picked set, the decode pool.
///
/// All methods take `&self`; the session can be shared between threads (`Arc<Session>`). Dropping
/// it stops the pool.
pub struct Session {
    inner: Arc<Inner>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    /// The Auto workers (`ym-auto-0`, ...), as many as the largest `concurrency()` of the advisors,
    /// when the session has advisors.
    apple_workers: Mutex<Vec<AppleWorker>>,
}

/// A photo as the render graph and the export queue need it: everything immutable about the
/// photo, plus a snapshot of its settings and estimates.
#[derive(Debug, Clone)]
pub struct PhotoView {
    /// The photo.
    pub id: PhotoId,
    /// The original file (never written).
    pub path: PathBuf,
    /// The probe's metadata.
    pub meta: Arc<RawMetadata>,
    /// The camera match.
    pub camera: PhotoCamera,
    /// The profile the photo uses.
    pub profile: Arc<Profile>,
    /// The photo's settings.
    pub settings: DevelopSettings,
    /// The estimates, with the burst median and the pooled noise.
    pub estimates: Arc<AutoEstimates>,
    /// The Pick white sample, when `settings.white_pick` is set.
    pub pick: Option<PickedWhite>,
    /// Changes whenever the estimates or the Pick white sample change.
    pub estimates_version: u64,
}

impl PhotoView {
    /// The Pick white sample to give the colour chain: the one that belongs to the current
    /// `settings.white_pick`.
    #[must_use]
    pub fn picked_white(&self) -> Option<Vec3> {
        self.pick
            .filter(|p| Some(p.point) == self.settings.input().white_pick)
            .map(|p| p.sample)
    }

    /// The settings resolved against the estimates.
    ///
    /// # Errors
    ///
    /// [`SettingsError`] when the colour chain cannot be built.
    pub fn resolved(&self) -> Result<ResolvedSettings, SettingsError> {
        ResolvedSettings::resolve(
            self.id,
            &self.settings,
            &self.estimates,
            &self.profile,
            self.picked_white(),
        )
    }
}

impl Session {
    /// A session with an empty filmstrip and a running decode pool.
    #[must_use]
    pub fn new(env: SessionEnv) -> Self {
        let threads = env.decode_threads.max(1);
        let default_look = env.default_look.clone();
        let mut state = State::new(default_look);
        if let Some(apple) = &env.apple_auto {
            let read = |p: AutoProvider| apple.advisors.get(p).map(|a| a.availability());
            let concurrency =
                |p: AutoProvider| apple.advisors.get(p).map_or(1, |a| a.concurrency().max(1));
            state.apple = AppleState {
                has_advisors: !apple.advisors.is_empty(),
                preference: apple.preference,
                choice: apple.choice,
                consent: apple.consent,
                availability: [
                    read(AutoProvider::Apple),
                    read(AutoProvider::Claude),
                    read(AutoProvider::Agy),
                ],
                concurrency: [
                    concurrency(AutoProvider::Apple),
                    concurrency(AutoProvider::Claude),
                    concurrency(AutoProvider::Agy),
                ],
                instructions: Arc::from(apple.instructions.as_str()),
                ..AppleState::default()
            };
        }
        let inner = Arc::new(Inner {
            env,
            state: Mutex::new(state),
            emit_lock: Mutex::new(()),
            epoch: AtomicU64::new(1),
            open_cancels: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            current_hint: AtomicU32::new(NO_PHOTO),
            queue: Mutex::new(Queue::default()),
            work: Condvar::new(),
            idle: Condvar::new(),
            jobs_started: AtomicU64::new(0),
            raw_decodes: AtomicU64::new(0),
            decoding: SingleFlight::new(),
            apple_wake: Condvar::new(),
            apple_asks: AtomicU64::new(0),
            mosaic_wait: Mutex::new(0),
            mosaic_freed: Condvar::new(),
            mosaic_holders_peak: AtomicUsize::new(0),
            album_listeners: Mutex::new(Vec::new()),
        });
        // A render that would be refused for want of ledger room asks the session to let go of its cached
        // mosaics first (`MemoryLedger::reserve_reclaiming`): they are only a cache.
        if let Some(ledger) = &inner.env.ledger {
            let weak = Arc::downgrade(&inner);
            ledger.add_reclaimer(Arc::new(move |what| match weak.upgrade() {
                Some(inner) => {
                    lock(&inner.state).cache_reclaim(what);
                    true
                }
                None => false,
            }));
        }
        // When the gate opens again the paused jobs are waiting in the queue: wake the workers. The queue's lock is taken
        // first so a worker that has just found nothing to take and is about to wait does not miss the wake-up.
        if let Some(gate) = &inner.env.background_gate {
            let weak = Arc::downgrade(&inner);
            gate.on_resume(Arc::new(move || match weak.upgrade() {
                Some(inner) => {
                    drop(lock(&inner.queue));
                    inner.work.notify_all();
                    true
                }
                None => false,
            }));
        }
        let workers: Vec<JoinHandle<()>> = (0..threads)
            .filter_map(|n| {
                let inner = Arc::clone(&inner);
                std::thread::Builder::new()
                    .name(format!("ym-decode-{n}"))
                    .spawn(move || inner.worker())
                    .map_err(|e| tracing::error!(error = %e, "could not start a decode thread"))
                    .ok()
            })
            .collect();
        // One Auto worker per request the largest advisor takes at once; none without advisors.
        let apple_threads = inner
            .env
            .apple_auto
            .as_ref()
            .filter(|a| !a.advisors.is_empty())
            .map_or(0, |a| a.advisors.max_concurrency());
        let apple_workers: Vec<AppleWorker> = (0..apple_threads)
            .filter_map(|n| {
                let asking = Arc::new(AtomicBool::new(false));
                let thread_inner = Arc::clone(&inner);
                let flag = Arc::clone(&asking);
                std::thread::Builder::new()
                    .name(format!("ym-auto-{n}"))
                    .spawn(move || thread_inner.apple_worker(&flag))
                    .map_err(|e| tracing::error!(error = %e, "could not start an Auto thread"))
                    .ok()
                    .map(|handle| AppleWorker { handle, asking })
            })
            .collect();
        if apple_threads > 0 && apple_workers.is_empty() {
            // No worker: the session behaves as one without an advisor (`docs/19` section 6).
            inner.apple_worker_gone();
        }
        Self {
            inner,
            workers: Mutex::new(workers),
            apple_workers: Mutex::new(apple_workers),
        }
    }

    /// The environment the session was built with.
    #[must_use]
    pub fn env(&self) -> &SessionEnv {
        &self.inner.env
    }

    /// The lens library (`docs/21` section 6), or why it could not be loaded.
    ///
    /// # Errors
    ///
    /// The reason, in plain words, when `<data>/lenses` is missing or damaged.
    pub fn lens_library(&self) -> Result<Arc<LensLibrary>, String> {
        self.inner.env.lens_library.clone()
    }

    // --- Opening -----------------------------------------------------------------------------

    /// Opens files and folders, adding to the photos already open (see the module documentation).
    /// Relative paths are taken against the working directory and stored as absolute paths; a file
    /// that another `open` registered while this one probed is counted as already open.
    ///
    /// Returns once every file has been probed and the background jobs are queued; the photos
    /// then develop while the caller carries on. The new photos are in the filmstrip in the order
    /// of their paths (case-insensitive); the first photo of an empty session becomes current.
    pub fn open(&self, paths: &[PathBuf], options: OpenOptions) -> OpenOutcome {
        self.open_with_progress(paths, options, &|_| {})
    }

    /// [`Session::open`] that reports how far it has got (`docs/26` P3-3): `progress` is called
    /// from the threads that probe, at the start, after every [`OPEN_PROGRESS_STEP`] files and at
    /// the end. [`Session::cancel_open`] stops the call: the files read by then are added, the
    /// others dropped, and the outcome says `cancelled`.
    pub fn open_with_progress(
        &self,
        paths: &[PathBuf],
        options: OpenOptions,
        progress: &(dyn Fn(OpenProgress) + Sync),
    ) -> OpenOutcome {
        self.open_inner(paths, options, progress, None)
    }

    /// [`Session::open_with_progress`], with `on_new` called for each photo that is added, before it is registered and before its
    /// development is queued (an album gives its photos their settings there, so no job ever sees the defaults).
    fn open_inner(
        &self,
        paths: &[PathBuf],
        options: OpenOptions,
        progress: &(dyn Fn(OpenProgress) + Sync),
        on_new: Option<&dyn Fn(&mut Photo)>,
    ) -> OpenOutcome {
        // Apple Auto may have become available, or stopped being, since the last look (`docs/19`
        // section 1: read again when a session opens).
        self.refresh_apple_auto();
        let inner = &self.inner;
        let epoch = inner.epoch.load(Ordering::SeqCst);
        let cancels = inner.open_cancels.load(Ordering::SeqCst);
        let cancelled = || inner.open_cancels.load(Ordering::SeqCst) != cancels;
        let media = &inner.env.media;
        let collected = collect(paths, options.recursive);
        let mut outcome = OpenOutcome {
            ignored: collected.ignored,
            missing: collected.missing,
            unreadable: collected.unreadable,
            unreadable_privacy_block: collected.unreadable_privacy_block,
            ..OpenOutcome::default()
        };
        // Canonical paths first, outside the session lock: on a slow volume each takes a while, and
        // every other command waits for the lock (`docs/26` G3-3).
        let canons: Vec<PathBuf> = collected
            .files
            .par_iter()
            .map(|path| media.canonical(path))
            .collect();
        // New files only, sorted, each file once.
        let mut files: Vec<(PathBuf, PathBuf)> = {
            let st = lock(&inner.state);
            let mut seen: HashSet<PathBuf> = HashSet::new();
            let mut fresh = Vec::new();
            for (path, canon) in collected.files.into_iter().zip(canons) {
                // A file listed twice in one call (a folder and a file inside it) is one file:
                // the repeat is neither added nor counted as already open.
                if !seen.insert(canon.clone()) {
                    continue;
                }
                if st.known.contains(&canon) {
                    outcome.already_open += 1;
                } else {
                    fresh.push((absolute(&path), canon));
                }
            }
            fresh
        };
        files.sort_by_key(|(p, _)| p.to_string_lossy().to_lowercase());
        // Probe in parallel, each probe on a thread of its own with a time limit; the result order
        // is the file order. `None`: the open was cancelled before this file answered.
        let total = files.len();
        let done = std::sync::atomic::AtomicUsize::new(0);
        progress(OpenProgress { done: 0, total });
        let probed: Vec<Option<Probed>> = files
            .par_iter()
            .map(|(path, _)| {
                let answer = if cancelled() {
                    None
                } else {
                    match media.probe(path, &cancelled) {
                        Guarded::Done(result) => Some(result.map_err(ProbeFailure::Raw)),
                        Guarded::NoAnswer => Some(Err(ProbeFailure::NoAnswer)),
                        Guarded::Cancelled => None,
                    }
                };
                let n = done.fetch_add(1, Ordering::SeqCst) + 1;
                if n.is_multiple_of(OPEN_PROGRESS_STEP) || n == total {
                    progress(OpenProgress { done: n, total });
                }
                answer
            })
            .collect();
        outcome.cancelled = probed.iter().any(Option::is_none);
        let (files, probed): (Vec<_>, Vec<_>) = files
            .into_iter()
            .zip(probed)
            .filter_map(|(file, probe)| Some((file, probe?)))
            .unzip();

        let mut events = Vec::new();
        let mut develop = Vec::new();
        {
            let mut st = lock(&inner.state);
            if inner.epoch.load(Ordering::SeqCst) != epoch {
                return outcome; // closed while probing
            }
            let was_empty = st.photos.is_empty();
            // Files opened into an emptied session start a new one: what the last removal kept is not offered any more.
            if was_empty && !files.is_empty() {
                st.removal = None;
            }
            for ((path, canon), probe) in files.into_iter().zip(probed) {
                // Another `open` of the same file (a folder dropped twice in a row) may have
                // registered it while this one was probing.
                if st.known.contains(&canon) {
                    outcome.already_open += 1;
                    continue;
                }
                let id = PhotoId(st.next_id);
                st.next_id += 1;
                let mut photo = inner.new_photo(id, path, canon.clone(), &st.default_look, probe);
                // The summary read after `open` says whether the photo waits for Apple Auto; the `apple`
                // stage reports only the changes after that.
                if let Some(on_new) = on_new {
                    on_new(&mut photo);
                }
                photo.apple_pending_sent = st.apple_pending(&photo);
                events.push(PhotoProgress {
                    id,
                    stage: PhotoStage::Probe,
                    done: true,
                    error: match &photo.summary.status {
                        PhotoStatus::Skipped { reason } => Some(reason.clone()),
                        _ => None,
                    },
                });
                if photo.meta.is_some() {
                    develop.push(id);
                }
                st.known.insert(canon);
                let idx = st.photos.len();
                st.index.insert(id, idx);
                st.photos.push(photo);
                outcome.added.push(id);
            }
            if !outcome.added.is_empty() {
                st.bump();
                let source = collected
                    .single_folder
                    .clone()
                    .or_else(|| common_parent(&st, &outcome.added));
                if was_empty {
                    st.current = Some(0);
                    inner
                        .current_hint
                        .store(st.photos[0].id.0, Ordering::SeqCst);
                    st.folder = source;
                    st.mixed_folders = st.folder.is_none();
                } else if source.is_none() || source != st.folder {
                    st.mixed_folders = true;
                }
            }
        }
        for e in events {
            inner.emit(epoch, SessionEvent::PhotoProgress(e));
        }
        inner.enqueue(epoch, &develop, JobKind::Develop);
        inner.flush_album_event();
        outcome
    }

    // --- Reading -----------------------------------------------------------------------------

    /// The session as the webview mirrors it (`session_state`).
    #[must_use]
    pub fn state(&self) -> SessionState {
        let st = lock(&self.inner.state);
        let photos = st
            .photos
            .iter()
            .map(|p| {
                let mut s = p.summary.clone();
                s.picked = st.picked.contains(&p.id);
                s.apple_pending = st.apple_pending(p);
                s
            })
            .collect();
        // An emptied session (every photo was removed) names no folder; the next `open` sets it afresh.
        let folder = st
            .folder
            .as_ref()
            .filter(|_| !st.mixed_folders && !st.photos.is_empty());
        let folder_name = folder
            .and_then(|f| f.file_name())
            .map(|n| n.to_string_lossy().into_owned());
        let default_export_folder = folder.and_then(|f| {
            let name = f.file_name()?.to_string_lossy().into_owned();
            let parent = f.parent()?;
            Some(
                parent
                    .join(format!("{name} export"))
                    .to_string_lossy()
                    .into_owned(),
            )
        });
        SessionState {
            folder_name,
            photos,
            current_index: st.current,
            picked: st.picked.iter().copied().collect(),
            default_export_folder,
        }
    }

    /// The ids of the photos in filmstrip order.
    #[must_use]
    pub fn photo_ids(&self) -> Vec<PhotoId> {
        lock(&self.inner.state)
            .photos
            .iter()
            .map(|p| p.id)
            .collect()
    }

    /// The summary of one photo.
    #[must_use]
    pub fn summary(&self, id: PhotoId) -> Option<PhotoSummary> {
        let st = lock(&self.inner.state);
        st.photo(id).map(|p| {
            let mut s = p.summary.clone();
            s.picked = st.picked.contains(&id);
            s.apple_pending = st.apple_pending(p);
            s
        })
    }

    /// The status of one photo.
    #[must_use]
    pub fn status(&self, id: PhotoId) -> Option<PhotoStatus> {
        lock(&self.inner.state)
            .photo(id)
            .map(|p| p.summary.status.clone())
    }

    /// The current photo.
    #[must_use]
    pub fn current(&self) -> Option<PhotoId> {
        let st = lock(&self.inner.state);
        st.current.map(|i| st.photos[i].id)
    }

    /// The picked photos, in filmstrip order.
    #[must_use]
    pub fn picked(&self) -> Vec<PhotoId> {
        let st = lock(&self.inner.state);
        st.photos
            .iter()
            .map(|p| p.id)
            .filter(|id| st.picked.contains(id))
            .collect()
    }

    /// The Camera card of a photo (RAW tab).
    #[must_use]
    pub fn camera_card(&self, id: PhotoId) -> Option<CameraCard> {
        lock(&self.inner.state)
            .photo(id)
            .and_then(|p| p.camera.as_ref().map(PhotoCamera::card))
    }

    /// The camera match of a photo.
    #[must_use]
    pub fn camera(&self, id: PhotoId) -> Option<PhotoCamera> {
        lock(&self.inner.state)
            .photo(id)
            .and_then(|p| p.camera.clone())
    }

    /// A photo's settings and estimates, as the render graph and the export queue read them.
    ///
    /// # Errors
    ///
    /// [`SessionError::UnknownPhoto`], [`SessionError::Skipped`] for a photo that cannot be
    /// developed and [`SessionError::NotReady`] while its estimates are not there yet.
    pub fn view(&self, id: PhotoId) -> Result<PhotoView, SessionError> {
        let mut st = lock(&self.inner.state);
        let i = *st.index.get(&id).ok_or(SessionError::UnknownPhoto(id))?;
        if let PhotoStatus::Skipped { reason } = &st.photos[i].summary.status {
            return Err(SessionError::Skipped(reason.clone()));
        }
        // Serve the current pooled noise.
        let stale = {
            let p = &st.photos[i];
            p.pool_key
                .as_ref()
                .and_then(|k| st.pools.get(k))
                .is_some_and(|g| g.version != p.noise_version)
        };
        if stale {
            st.refresh_photo(i, None, &self.inner.env.priors, false);
        }
        let p = &st.photos[i];
        let (Some(meta), Some(camera), Some(profile), Some(estimates)) = (
            p.meta.clone(),
            p.camera.clone(),
            p.profile.clone(),
            p.effective.clone(),
        ) else {
            return Err(SessionError::NotReady(id));
        };
        Ok(PhotoView {
            id,
            path: p.path.clone(),
            meta,
            camera,
            profile,
            settings: p.settings.clone(),
            estimates,
            pick: p.pick,
            estimates_version: p.version,
        })
    }

    /// The estimates of a photo (see [`Session::view`]).
    #[must_use]
    pub fn estimates(&self, id: PhotoId) -> Option<Arc<AutoEstimates>> {
        self.view(id).ok().map(|v| v.estimates)
    }

    /// Whether the automatic estimates of a photo that depend on other photos, the burst median
    /// exposure and the pooled noise (`docs/02` Auto exposure step 6, `docs/06` Batch pooling), are
    /// final: every photo that can still change them has been estimated or has failed. The command
    /// line waits for the whole session to go idle before it exports, so its files carry final
    /// estimates; the export queue uses this to give a job started earlier the same ones, waiting
    /// only for the photos its photos depend on and not for thumbnails, prefetching or viewport work.
    ///
    /// Opening more photos or re-running a photo's automatic estimates can make final estimates
    /// move again; this answers for the photos open now.
    ///
    /// # Errors
    ///
    /// [`SessionError::UnknownPhoto`] when the photo is gone (the session was closed) and
    /// [`SessionError::Skipped`] for a photo that cannot be developed. `Ok(false)` while the photo
    /// has no estimates of its own yet.
    pub fn estimates_final(&self, id: PhotoId) -> Result<bool, SessionError> {
        lock(&self.inner.state).estimates_final(id)
    }

    /// What keeps the estimates of photo `id` from being final, for the log of an export that waits; `None` when they are final.
    ///
    /// # Errors
    ///
    /// As [`Session::estimates_final`].
    pub fn estimates_blocker(&self, id: PhotoId) -> Result<Option<&'static str>, SessionError> {
        lock(&self.inner.state).estimates_blocker(id)
    }

    /// `get_settings`: a photo's settings resolved against its estimates.
    ///
    /// # Errors
    ///
    /// As [`Session::view`], and [`SettingsError`] when the colour chain cannot be built.
    pub fn settings(&self, id: PhotoId) -> Result<ResolvedSettings, SessionError> {
        Ok(self.view(id)?.resolved()?)
    }

    // --- Removing photos ---------------------------------------------------------------------

    /// Takes photos out of the session (Remove from filmstrip): they leave the filmstrip, the picks and the caches, and
    /// their edits go with them (nothing is saved per photo, hard rule 4). **The files on disk are not touched** (hard
    /// rule 5); the session only forgets them.
    ///
    /// - Queued development and prefetch jobs for these photos are dropped, and a running one stops at its next stage; no
    ///   event about them is sent once this returns (a late `thumbnail_ready` or `photo_progress` is dropped).
    /// - Their decoded mosaics leave the cache.
    /// - The current photo hands over to the next photo that stays, or to the previous one when the last was removed; with
    ///   no photo left the session is empty and the start screen shows.
    /// - The estimates the other photos share are made again from the photos that are left: the burst median exposure of
    ///   the remaining frames of a burst, the steps Apple Auto's answers give the burst, and the pooled noise of a noise
    ///   group. The photos whose served estimates moved get [`SessionEvent::EstimatesChanged`] and are listed in the
    ///   outcome; those whose picture Apple Auto's values changed have their thumbnails drawn again.
    /// - Apple Auto: the photos' answers and failures are kept with them for Undo, but nothing asks about them while they
    ///   are out, they leave the order of the photos an export waits for (an export stops waiting for them), their
    ///   pictures are dropped, and an answer that arrives for one (also one that was put back meanwhile) is dropped.
    /// - What was taken out is kept in memory for [`Session::restore_removed`] (their settings, estimates and place), until
    ///   the next removal that takes something out, [`Session::close`], or files opened into the emptied session (a new
    ///   session begins). Ids that are not in the session are ignored.
    ///
    /// The render cache of the photos is the renderer's: [`Core::remove_photos`](crate::app::Core::remove_photos) clears it
    /// and cancels their renders. Exports queued earlier keep the photos they were started with (their snapshots).
    pub fn remove(&self, ids: &[PhotoId]) -> RemoveOutcome {
        let inner = &self.inner;
        let doomed: HashSet<PhotoId> = ids.iter().copied().collect();
        // Held for the whole removal: a job that reports after this has the lock finds its photo gone and sends nothing.
        let emit = lock(&inner.emit_lock);
        let epoch = inner.epoch.load(Ordering::SeqCst);
        let (outcome, repaint, prefetch) = {
            let mut st = lock(&inner.state);
            let Some((removed, refresh)) = st.take_out(&doomed, &inner.env.priors) else {
                return RemoveOutcome::default();
            };
            let current = st.current.map(|i| st.photos[i].id);
            inner
                .current_hint
                .store(current.map_or(NO_PHOTO, |c| c.0), Ordering::SeqCst);
            let outcome = RemoveOutcome {
                removed,
                current,
                estimates_changed: refresh.changed,
            };
            (outcome, refresh.repaint, st.prefetch_candidates())
        };
        if inner.live(epoch) {
            for &id in &outcome.estimates_changed {
                inner.env.events.send(SessionEvent::EstimatesChanged { id });
            }
        }
        drop(emit);
        inner.flush_album_event();
        // The worker looks at the photos that are left (a removed photo is no work; a burst whose last unanswered frame
        // left is complete), and whoever waits for it to be idle looks again.
        inner.apple_wake.notify_all();
        inner.repaint(epoch, repaint);
        {
            let mut q = lock(&inner.queue);
            q.jobs.retain(|j| !doomed.contains(&j.photo));
            if q.jobs.is_empty() && q.running == 0 {
                inner.idle.notify_all();
            }
        }
        inner.enqueue(epoch, &prefetch, JobKind::Prefetch);
        outcome
    }

    /// Puts back the photos of the last [`Session::remove`], where they were in the filmstrip, with their settings, picks
    /// and estimates exactly as they were; the photo that was current is current again when the removal took it away and
    /// the person has not moved to another since. A photo whose development was cut short starts again. A photo whose file
    /// was added to the session again meanwhile stays out (it is already there). Does nothing, and returns an empty
    /// outcome, when there is nothing to put back: after [`Session::close`], after a second removal took the place of the
    /// first, or when it was restored already.
    ///
    /// With Apple Auto the photos come back with their answers or failures, and are not asked again; a photo without
    /// one is asked in its turn, and so is one whose answer was made under instructions that have changed since.
    pub fn restore_removed(&self) -> RestoreOutcome {
        let inner = &self.inner;
        let emit = lock(&inner.emit_lock);
        let epoch = inner.epoch.load(Ordering::SeqCst);
        let (outcome, redevelop, repaint, prefetch) = {
            let mut st = lock(&inner.state);
            let Some(back) = st.put_back(&inner.env.priors) else {
                return RestoreOutcome::default();
            };
            let current = st.current.map(|i| st.photos[i].id);
            inner
                .current_hint
                .store(current.map_or(NO_PHOTO, |c| c.0), Ordering::SeqCst);
            let outcome = RestoreOutcome {
                restored: back.restored,
                already_open: back.already_open,
                current,
                estimates_changed: back.refresh.changed,
            };
            (
                outcome,
                back.redevelop,
                back.refresh.repaint,
                st.prefetch_candidates(),
            )
        };
        if inner.live(epoch) {
            for &id in &outcome.estimates_changed {
                inner.env.events.send(SessionEvent::EstimatesChanged { id });
            }
        }
        drop(emit);
        inner.flush_album_event();
        // Photos that came back without an answer are work for the worker again.
        inner.apple_wake.notify_all();
        inner.sync_apple_stage(epoch);
        inner.repaint(epoch, repaint);
        inner.enqueue(epoch, &redevelop, JobKind::Develop);
        inner.enqueue(epoch, &prefetch, JobKind::Prefetch);
        outcome
    }

    /// The photos [`Session::restore_removed`] would put back, in filmstrip order of the removal.
    #[must_use]
    pub fn restorable(&self) -> Vec<PhotoId> {
        lock(&self.inner.state)
            .removal
            .as_ref()
            .map(|r| r.photos.iter().map(|p| p.photo.id).collect())
            .unwrap_or_default()
    }

    // --- Navigation and picking --------------------------------------------------------------

    /// Makes `id` the current photo. The cache keeps the mosaics of the new current photo and its
    /// neighbours; the ones that are not cached yet are queued for decoding.
    ///
    /// # Errors
    ///
    /// [`SessionError::UnknownPhoto`].
    pub fn set_current(&self, id: PhotoId) -> Result<(), SessionError> {
        let inner = &self.inner;
        let epoch = inner.epoch.load(Ordering::SeqCst);
        let prefetch: Vec<PhotoId> = {
            let mut st = lock(&inner.state);
            let i = *st.index.get(&id).ok_or(SessionError::UnknownPhoto(id))?;
            st.current = Some(i);
            inner.current_hint.store(id.0, Ordering::SeqCst);
            st.cache_trim();
            st.prefetch_candidates()
        };
        inner.enqueue(epoch, &prefetch, JobKind::Prefetch);
        Ok(())
    }

    /// Marks or unmarks a photo as picked.
    ///
    /// # Errors
    ///
    /// [`SessionError::UnknownPhoto`].
    pub fn set_picked(&self, id: PhotoId, picked: bool) -> Result<(), SessionError> {
        let mut st = lock(&self.inner.state);
        if !st.index.contains_key(&id) {
            return Err(SessionError::UnknownPhoto(id));
        }
        let changed = if picked {
            st.picked.insert(id)
        } else {
            st.picked.remove(&id)
        };
        if changed {
            st.bump();
        }
        drop(st);
        self.inner.flush_album_event();
        Ok(())
    }

    /// Picks every photo that can be exported (not the skipped ones).
    pub fn pick_all(&self) {
        let mut st = lock(&self.inner.state);
        let ids: Vec<PhotoId> = st
            .photos
            .iter()
            .filter(|p| !matches!(p.summary.status, PhotoStatus::Skipped { .. }))
            .map(|p| p.id)
            .collect();
        let before = st.picked.len();
        st.picked.extend(ids);
        if st.picked.len() != before {
            st.bump();
        }
        drop(st);
        self.inner.flush_album_event();
    }

    /// Clears the picked set.
    pub fn clear_picks(&self) {
        let mut st = lock(&self.inner.state);
        if !st.picked.is_empty() {
            st.picked.clear();
            st.bump();
        }
        drop(st);
        self.inner.flush_album_event();
    }

    /// The photos a command with this scope acts on, in filmstrip order. Skipped photos are left
    /// out.
    #[must_use]
    pub fn scope_ids(&self, scope: ApplyScope) -> Vec<PhotoId> {
        let st = lock(&self.inner.state);
        st.photos
            .iter()
            .enumerate()
            .filter(|(_, p)| !matches!(p.summary.status, PhotoStatus::Skipped { .. }))
            .filter(|(i, p)| match scope {
                ApplyScope::This => st.current == Some(*i),
                ApplyScope::Picked => st.picked.contains(&p.id),
                ApplyScope::All => true,
            })
            .map(|(_, p)| p.id)
            .collect()
    }

    // --- Settings ----------------------------------------------------------------------------

    /// `update_settings`: applies a patch to a photo's settings and returns them resolved.
    ///
    /// Numbers out of range are clamped; a patch that cannot be applied (not a number, a bad
    /// curve, a Pick white spot that is too bright or too dark) changes nothing and returns the
    /// error. A white pick samples the photo's pixels, which decodes the photo again when its
    /// mosaic is not cached.
    ///
    /// Commands may arrive from several threads (the webview sends one per slider move, and a
    /// Pick white takes a while): the patch is applied to the settings the photo has when it is
    /// committed, so two commands on different fields both take effect, whatever their order.
    ///
    /// # Errors
    ///
    /// [`SessionError`] as above, and as [`Session::view`]; [`SessionError::UnknownPhoto`] when
    /// the session was closed meanwhile.
    pub fn update_settings(
        &self,
        id: PhotoId,
        patch: &SettingsPatch,
    ) -> Result<ResolvedSettings, SessionError> {
        let epoch = self.inner.epoch.load(Ordering::SeqCst);
        let mut sample = None;
        let mut attempt = 0;
        loop {
            attempt += 1;
            let view = self.view(id)?;
            let current = view.resolved()?;
            let mut next = view.settings.clone();
            next.apply_patch(patch, Some(&current.seeds()))?;
            // Another command may change this photo's settings while this one works (a Pick
            // white decodes the photo): then the patch is applied again to what is there now.
            // Every retry means another command succeeded; the cap only guards against a loop
            // that something unforeseen would make endless, and then the last attempt wins.
            let how = if attempt < MAX_COMMIT_ATTEMPTS {
                Commit::IfUnchanged
            } else {
                Commit::Always
            };
            if let Some(resolved) = self.commit_settings(epoch, &view, next, how, &mut sample)? {
                return Ok(resolved);
            }
        }
    }

    /// Replaces a photo's settings wholesale (the CLI's `--settings`, a golden manifest): values
    /// are clamped like a patch's.
    ///
    /// # Errors
    ///
    /// As [`Session::update_settings`].
    pub fn replace_settings(
        &self,
        id: PhotoId,
        settings: DevelopSettings,
    ) -> Result<ResolvedSettings, SessionError> {
        let epoch = self.inner.epoch.load(Ordering::SeqCst);
        let view = self.view(id)?;
        let (next, _clamped) = settings.validated()?;
        let mut sample = None;
        // Replacing is the last word: it never has to retry.
        self.commit_settings(epoch, &view, next, Commit::Always, &mut sample)?
            .ok_or(SessionError::UnknownPhoto(id))
    }

    /// Resolves `next` against the photo and stores it. `Ok(None)` means `how` asked for the
    /// settings to be unchanged since `view` and they were not: the caller starts again from the
    /// current ones. `sample` keeps a Pick white sample between attempts (it depends on the
    /// photo's initial gains only).
    fn commit_settings(
        &self,
        epoch: u64,
        view: &PhotoView,
        next: DevelopSettings,
        how: Commit,
        sample: &mut Option<([f64; 3], PickedWhite)>,
    ) -> Result<Option<ResolvedSettings>, SessionError> {
        let id = view.id;
        let mut pick = view.pick;
        match next.input().white_pick {
            None => pick = None,
            Some(point) => {
                if pick.map(|p| p.point) != Some(point) {
                    let g0 = view
                        .estimates
                        .initial_gains()
                        .map_err(|e| SettingsError::Chain(e.to_string()))?;
                    pick = match *sample {
                        Some((g, picked)) if g == g0 && picked.point == point => Some(picked),
                        _ => {
                            let raw = self.raw_image(id)?;
                            let value = pick_white_sample(&raw, point, g0).ok_or_else(|| {
                                SettingsError::WhitePick(
                                    "That spot is outside the photo. Pick a grey or white area."
                                        .to_owned(),
                                )
                            })?;
                            let picked = PickedWhite {
                                point,
                                sample: value,
                            };
                            *sample = Some((g0, picked));
                            Some(picked)
                        }
                    };
                }
            }
        }
        let picked_white = pick
            .filter(|p| Some(p.point) == next.input().white_pick)
            .map(|p| p.sample);
        let resolved =
            ResolvedSettings::resolve(id, &next, &view.estimates, &view.profile, picked_white)?;
        let mut st = lock(&self.inner.state);
        if self.inner.epoch.load(Ordering::SeqCst) != epoch {
            return Err(SessionError::UnknownPhoto(id));
        }
        let i = *st.index.get(&id).ok_or(SessionError::UnknownPhoto(id))?;
        let p = &mut st.photos[i];
        if how == Commit::IfUnchanged && p.settings != view.settings {
            return Ok(None);
        }
        let changed = p.settings != next;
        p.settings = next;
        if p.pick != pick {
            // The sample is part of what the colour chain renders from.
            p.version += 1;
        }
        p.pick = pick;
        if changed {
            st.bump();
        }
        drop(st);
        self.inner.flush_album_event();
        Ok(Some(resolved))
    }

    /// `apply_look`: copies a look and its intensity to the photos in `scope` (This photo, Picked,
    /// All). Other settings are not touched. Returns the photos that changed.
    ///
    /// # Errors
    ///
    /// [`SessionError::Settings`] when the intensity is not a number.
    pub fn apply_look(
        &self,
        scope: ApplyScope,
        look: &LookId,
        intensity: f64,
    ) -> Result<Vec<PhotoId>, SessionError> {
        if !intensity.is_finite() {
            return Err(SettingsError::NotFinite("look_intensity".to_owned()).into());
        }
        let intensity = intensity.clamp(
            crate::settings::LOOK_INTENSITY_RANGE.0,
            crate::settings::LOOK_INTENSITY_RANGE.1,
        );
        let ids = self.scope_ids(scope);
        let mut st = lock(&self.inner.state);
        let mut changed = Vec::new();
        for id in ids {
            if let Some(&i) = st.index.get(&id) {
                let s = &mut st.photos[i].settings;
                if s.output().look != *look || s.output().look_intensity != intensity {
                    s.output_mut().look = look.clone();
                    s.output_mut().look_intensity = intensity;
                    changed.push(id);
                }
            }
        }
        if !changed.is_empty() {
            st.bump();
        }
        drop(st);
        self.inner.flush_album_event();
        Ok(changed)
    }

    /// `copy_settings`: the settings of a photo as a patch to paste onto other photos
    /// ([`SettingsPatch::copied_from`]): everything but the crop, the orientation and the Pick
    /// white point, Auto kept as Auto, a white balance that came from a picked white as the
    /// manual Kelvin and tint it resolved to. Nothing is stored: the caller keeps the patch.
    ///
    /// # Errors
    ///
    /// As [`Session::settings`].
    pub fn copy_settings(&self, id: PhotoId) -> Result<SettingsPatch, SessionError> {
        Ok(SettingsPatch::copied_from(&self.settings(id)?))
    }

    /// Ungroup (`docs/35` section 4.5): the patch that turns Reference Grade container `container` of the photo into ordinary nodes
    /// ([`DevelopSettings::ungrouped`](crate::settings::DevelopSettings::ungrouped)), with the new ids. Nothing changes here: the
    /// caller applies the patch as any other, which makes it one undo step.
    ///
    /// # Errors
    ///
    /// As [`Session::settings`], and [`SessionError::Settings`] when the node is not a container or the result would break the
    /// graph's rules.
    pub fn ungroup_nodes(
        &self,
        id: PhotoId,
        container: u32,
    ) -> Result<crate::settings::Ungrouped, SessionError> {
        Ok(self.settings(id)?.settings.ungrouped(container)?)
    }

    /// `paste_settings`: applies `patch` (what [`Session::copy_settings`] made) to every photo in
    /// `ids`, in one call under one lock, so a hundred photos are one change and not a hundred
    /// commands. The crop, the orientation and the Pick white point are never touched, whatever
    /// the patch says. A photo that has no estimates yet (still developing), failed, or is not in
    /// the session is skipped. A photo's own automatic values stay its own: only the settings
    /// change, nothing is rendered here (the caller draws the current photo and the thumbnails
    /// again). Each id counts once, in the order given.
    ///
    /// The patch is checked against every photo before any is changed, so a patch that cannot be
    /// applied changes nothing.
    ///
    /// # Errors
    ///
    /// [`SessionError::Settings`] for a patch that cannot be applied (a value that is not a
    /// number, a partial manual value for a photo whose field is Auto: `copy_settings` makes
    /// whole ones).
    pub fn paste_settings(
        &self,
        ids: &[PhotoId],
        patch: &SettingsPatch,
    ) -> Result<PasteReport, SessionError> {
        let mut st = lock(&self.inner.state);
        let mut report = PasteReport::default();
        let mut seen = HashSet::new();
        let mut apply: Vec<(usize, DevelopSettings)> = Vec::new();
        for &id in ids {
            if !seen.insert(id) {
                continue;
            }
            let ready = st.index.get(&id).copied().filter(|&i| {
                let p = &st.photos[i];
                !matches!(p.summary.status, PhotoStatus::Skipped { .. })
                    && p.meta.is_some()
                    && p.camera.is_some()
                    && p.profile.is_some()
                    && p.effective.is_some()
            });
            let Some(i) = ready else {
                report.skipped.push(id);
                continue;
            };
            // The graph the patch carries replaces the photo's own; the Input's crop, orientation
            // and white pick are never touched (`SettingsPatch::pasted_onto`).
            let mut next = st.photos[i].settings.clone();
            let for_photo = patch.pasted_onto(&next);
            next.apply_patch(&for_photo, None)?;
            apply.push((i, next));
        }
        let mut changed = false;
        for (i, next) in apply {
            let p = &mut st.photos[i];
            report.pasted.push(PastedPhoto {
                id: p.id,
                before: SettingsPatch::between(&next, &p.settings),
                after: SettingsPatch::between(&p.settings, &next),
            });
            changed |= p.settings != next;
            p.settings = next;
        }
        if changed {
            st.bump();
        }
        drop(st);
        self.inner.flush_album_event();
        Ok(report)
    }

    /// Sets the default look: the look of photos opened from now on (a preference).
    pub fn set_default_look(&self, look: LookId) {
        lock(&self.inner.state).default_look = look;
    }

    /// `rerun_auto`: recomputes a photo's automatic estimates from its pixels and sets exposure,
    /// white balance (the light preset, Kelvin and tint and a picked white)
    /// and noise reduction back to Auto, and contrast and saturation too while Apple Auto acts on
    /// the photo ([`DevelopSettings::reset_automatic`]). Runs on the calling thread and decodes the
    /// photo again when its mosaic is not cached.
    ///
    /// # Errors
    ///
    /// As [`Session::view`], and [`SessionError::Decode`] or [`SessionError::Estimate`].
    pub fn rerun_auto(&self, id: PhotoId) -> Result<ResolvedSettings, SessionError> {
        let epoch = self.inner.epoch.load(Ordering::SeqCst);
        let view = self.view(id)?;
        let raw = self.raw_image(id)?;
        let model = self.inner.env.illuminants.get(view.profile.id.as_str());
        let estimates = AutoEstimates::compute_scaled(
            &raw,
            &AutoInputs {
                profile: &view.profile,
                illuminant_model: model.map(|m| &**m),
                priors: &self.inner.env.priors,
            },
            view.camera.matched.white_scale,
        )?;
        let estimates = Arc::new(estimates);
        let changed = {
            let mut st = lock(&self.inner.state);
            if self.inner.epoch.load(Ordering::SeqCst) != epoch {
                return Err(SessionError::UnknownPhoto(id));
            }
            let i = *st.index.get(&id).ok_or(SessionError::UnknownPhoto(id))?;
            let key = st.photos[i].pool_key.clone();
            // Contrast and saturation go back to Auto only while Apple Auto acts on the photo (its
            // state pending, answered or failed: the Automatic card shows their rows; `docs/19`
            // section 5); otherwise Re-run leaves them as they were before Apple Auto.
            let chosen = st.apple.chosen();
            let apple_acts = st
                .apple
                .activity()
                .photo_state(st.photos[i].apple_result(chosen))
                .acts();
            {
                let p = &mut st.photos[i];
                p.own = Some(estimates.clone());
                p.own_gen += 1;
                p.effective = Some(estimates);
                p.settings.reset_automatic(apple_acts);
                // Re-run asks the chosen provider again, also for a photo that came from an album (`docs/31` section 4).
                p.auto_frozen = false;
                p.pick = None;
                p.version += 1;
                // The chosen provider asks again about the new estimates (`docs/19` section 6,
                // `docs/22` section 10.5); an answer to the old ones that is still on its way is
                // dropped.
                if let Some(slot) = chosen.slot() {
                    p.apple_results[slot] = None;
                }
                p.apple_picture = PictureSlot::Empty;
                p.served = None;
            }
            if let Some(key) = key {
                st.rebuild_pool(&key, &self.inner.env.priors);
            }
            st.bump();
            st.refresh_effective(&self.inner.env.priors)
        };
        self.inner.flush_album_event();
        self.inner.apple_wake.notify_all();
        let Refresh { changed, repaint } = changed;
        self.inner.after_refresh(
            epoch,
            Refresh {
                changed: changed.into_iter().filter(|c| *c != id).collect(),
                repaint: repaint.into_iter().filter(|c| *c != id).collect(),
            },
        );
        self.inner.sync_apple_stage(epoch);
        self.settings(id)
    }

    // --- Auto crop ---------------------------------------------------------------------------

    /// Auto crop's proposal for a photo at an aspect and the user's orientation
    /// (`docs/20-auto-crop.md` §3). The first call for a photo renders its picture and analyses it
    /// (the analysis is kept in memory until Re-run changes the photo's own estimates); later calls
    /// only make the frames. The same file, settings and version give the same answer in the app and
    /// `ym`.
    ///
    /// # Errors
    ///
    /// [`SessionError::UnknownPhoto`], [`SessionError::Skipped`], [`SessionError::NotReady`] while
    /// the photo develops, [`SessionError::Decode`], and [`SessionError::AutoCrop`] when there is
    /// no picture renderer or the picture cannot be made.
    pub fn suggest_crop(
        &self,
        id: PhotoId,
        aspect: CropAspect,
        orientation: Orientation,
    ) -> Result<CropSuggestion, SessionError> {
        let analysis = self.inner.crop_analysis(id)?;
        let size = {
            let st = lock(&self.inner.state);
            let p = st.photo(id).ok_or(SessionError::UnknownPhoto(id))?;
            (p.summary.width_px, p.summary.height_px)
        };
        Ok(suggestion(&analysis, aspect, orientation, size))
    }

    /// [`Session::suggest_crop`] for a photo whose perspective is corrected (`docs/40` section 4.1): the
    /// Straighten angle and the correction stay, and the frames lie inside the corrected photo. A correction
    /// at rest is [`Session::suggest_crop`], angle and all.
    ///
    /// # Errors
    ///
    /// Those of [`Session::suggest_crop`].
    pub fn suggest_crop_corrected(
        &self,
        id: PhotoId,
        aspect: CropAspect,
        orientation: Orientation,
        angle_deg: f64,
        perspective: &Perspective,
    ) -> Result<CropSuggestion, SessionError> {
        if perspective.is_at_rest() {
            return self.suggest_crop(id, aspect, orientation);
        }
        let analysis = self.inner.crop_analysis(id)?;
        let (size, focal) = {
            let st = lock(&self.inner.state);
            let p = st.photo(id).ok_or(SessionError::UnknownPhoto(id))?;
            (
                (p.summary.width_px, p.summary.height_px),
                p.summary.focal_diagonals,
            )
        };
        let angle_deg = if angle_deg.is_finite() {
            angle_deg.clamp(CROP_ANGLE_RANGE_DEG.0, CROP_ANGLE_RANGE_DEG.1)
        } else {
            0.0
        };
        Ok(suggestion_corrected(
            &analysis,
            aspect,
            orientation,
            size,
            angle_deg,
            &perspective.correction(focal),
        ))
    }

    // --- Pixels ------------------------------------------------------------------------------

    /// The decoded raw image of a photo: from the cache when it is there, else decoded now (and
    /// cached when the photo is in the window of the current photo and its neighbours).
    ///
    /// # Errors
    ///
    /// [`SessionError::UnknownPhoto`], [`SessionError::Skipped`] and [`SessionError::Decode`].
    pub fn raw_image(&self, id: PhotoId) -> Result<Arc<RawImage>, SessionError> {
        self.inner.raw_image(id)
    }

    /// The ids whose mosaics are cached, in cache order (for tests and diagnostics).
    #[must_use]
    pub fn cached_ids(&self) -> Vec<PhotoId> {
        lock(&self.inner.state)
            .cache
            .entries
            .iter()
            .map(|(id, ..)| *id)
            .collect()
    }

    /// The most decodes that held a mosaic of their own at once: develop jobs and
    /// [`Session::raw_image`] reads (for tests; `docs/26` H-13).
    #[must_use]
    pub fn peak_mosaic_holders(&self) -> usize {
        self.inner.mosaic_holders_peak.load(Ordering::SeqCst)
    }

    /// The most mosaics the cache ever held at once (for tests).
    #[must_use]
    pub fn max_cached(&self) -> usize {
        lock(&self.inner.state).cache.max_len
    }

    // --- Lifecycle ---------------------------------------------------------------------------

    /// Jobs that are queued or running.
    #[must_use]
    pub fn pending_jobs(&self) -> usize {
        let q = lock(&self.inner.queue);
        q.jobs.len() + q.running
    }

    /// Jobs that have started since the session was created (for tests).
    #[must_use]
    pub fn jobs_started(&self) -> u64 {
        self.inner.jobs_started.load(Ordering::SeqCst)
    }

    /// Files [`Session::raw_image`] has decoded since the session was created, prefetching
    /// included (the development jobs decode on their own and are not counted). For tests.
    #[must_use]
    pub fn raw_decodes(&self) -> u64 {
        self.inner.raw_decodes.load(Ordering::SeqCst)
    }

    /// Waits until no job is queued or running, and, while Apple Auto acts, until every photo has
    /// its answer or its failure (`ym` waits for the answers of the photos it develops, `docs/19`
    /// section 6); false when `timeout` ran out first.
    #[must_use]
    pub fn wait_idle(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            if !self.wait_jobs(deadline) || !self.wait_apple(deadline) {
                return false;
            }
            // An answer can queue a thumbnail; idle means both at once.
            let q = lock(&self.inner.queue);
            if q.jobs.is_empty() && q.running == 0 {
                return true;
            }
        }
    }

    /// Waits until the decode pool has nothing queued or running; false at `deadline`.
    fn wait_jobs(&self, deadline: Instant) -> bool {
        let mut q = lock(&self.inner.queue);
        while !q.jobs.is_empty() || q.running > 0 {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            q = self
                .inner
                .idle
                .wait_timeout(q, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        true
    }

    /// Waits until the Apple Auto worker has nothing to do; false at `deadline`.
    fn wait_apple(&self, deadline: Instant) -> bool {
        let mut st = lock(&self.inner.state);
        while st.apple_busy(self.inner.auto_halted()) {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            st = self
                .inner
                .apple_wake
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        true
    }

    /// The highest photo id the session has handed out, across closes (`None` before the first
    /// photo). Ids only count up, so every photo of a later session is above it: what a renderer
    /// needs to tell the photos of a closed session from the next one's.
    #[must_use]
    pub fn last_photo_id(&self) -> Option<PhotoId> {
        let next = lock(&self.inner.state).next_id;
        (next > 1).then(|| PhotoId(next - 1))
    }

    /// Stops the [`Session::open`] calls that are running (`docs/26` P3-3): files not read yet are
    /// dropped, a probe that is waiting for a file stops waiting, and the files read so far stay.
    /// Photos already open, and their development, are untouched (that is [`Session::close`]).
    pub fn cancel_open(&self) {
        self.inner.open_cancels.fetch_add(1, Ordering::SeqCst);
    }

    /// Closes the session (`close_session`): cancels every background job, forgets every photo,
    /// settings and cache. Jobs that are running stop at their next stage; their results are
    /// discarded and no event is sent for them after this returns. The session can be opened
    /// again.
    pub fn close(&self) {
        let inner = &self.inner;
        {
            let _emit = lock(&inner.emit_lock);
            inner.epoch.fetch_add(1, Ordering::SeqCst);
        }
        {
            let mut q = lock(&inner.queue);
            q.jobs.clear();
            if q.running == 0 {
                inner.idle.notify_all();
            }
        }
        inner.current_hint.store(NO_PHOTO, Ordering::SeqCst);
        let had_album = {
            let mut st = lock(&inner.state);
            let had = st.album.is_some();
            st.clear();
            had
        };
        if had_album {
            inner.notify_album();
        }
        // The requests that are running are of no use now: their answers would be dropped (`docs/22`
        // section 9.4).
        if let Some(apple) = &inner.env.apple_auto {
            apple.advisors.cancel_requests();
        }
        // A worker pausing between retries looks again, and whoever waits for it.
        inner.apple_wake.notify_all();
    }

    // --- Albums (`docs/31`) ------------------------------------------------------------------

    /// The photos of the strip as an album saves them, in order: each one's path, its settings as stored (a failed photo's too),
    /// whether it is picked and current, the provider's answer it uses, and the fingerprint an album gave it.
    #[must_use]
    pub fn capture_photos(&self) -> Vec<PhotoCapture> {
        let st = lock(&self.inner.state);
        let chosen = st.apple.chosen();
        let answered = |a: &&AppleAuto| matches!(a, AppleAuto::Answered { .. });
        st.photos
            .iter()
            .enumerate()
            .map(|(i, p)| PhotoCapture {
                id: p.id,
                path: p.path.clone(),
                settings: p.settings.clone(),
                picked: st.picked.contains(&p.id),
                current: st.current == Some(i),
                // The chosen provider's answer, else any answer the photo kept (an album's photo graded by another provider keeps
                // its answer when it is saved again).
                answer: p
                    .apple_result(chosen)
                    .filter(answered)
                    .or_else(|| p.apple_results.iter().flatten().find(answered))
                    .cloned(),
                fingerprint: p.kept_fingerprint.clone(),
            })
            .collect()
    }

    /// The open album: its file, its name and whether it has changes that are not saved. `None` while no album is open (a session
    /// opened from photos, until the first Save).
    #[must_use]
    pub fn album_state(&self) -> Option<AlbumState> {
        lock(&self.inner.state).album_state()
    }

    /// Makes the session the album saved at `path` and not edited (after File > Save or Save As): the changes counted so far are
    /// saved.
    pub fn set_album(&self, path: &Path) {
        {
            let mut st = lock(&self.inner.state);
            st.album = Some(AlbumMeta {
                path: path.to_path_buf(),
                saved: st.edits,
            });
            st.album_notify = false;
        }
        self.inner.notify_album();
    }

    /// How many changes the session has counted (every setting, pick, photo added, removed or put back; an undo is one more). The
    /// album is edited while this is not what it was at the last save.
    #[must_use]
    pub fn edit_count(&self) -> u64 {
        lock(&self.inner.state).edits
    }

    /// Registers a callback for the album's state changing: it became edited, was saved, opened or closed. It runs on the thread
    /// that made the change, outside every lock, and must not call back into a command that waits for the session.
    pub fn on_album_changed(&self, f: impl Fn() + Send + Sync + 'static) {
        lock(&self.inner.album_listeners).push(Arc::new(f));
    }

    /// Opens an album (`docs/31` section 4): **replaces the session** ([`Session::close`]) with the album's photos, in its order.
    ///
    /// * Each photo is looked for at its relative path (against the folder of the album file), then at its absolute path; the first
    ///   that is a file is the photo. A photo found by neither stays in the strip as a **failed photo** ("Not found: followed by the absolute path")
    ///   with its settings, its pick and its place, so that saving again does not drop it. A photo listed twice is one photo.
    /// * Each photo found gets its stored settings before its development is queued, so nothing is drawn with the defaults; its
    ///   Pick white sample is taken when it is developed.
    /// * A photo with an `auto` answer gets it as its provider state; **nothing asks a provider**: a photo without one is graded by
    ///   Default Auto's rule until Re-run or new instructions.
    /// * Picks and the current photo are restored. The album is not edited.
    /// * The fingerprints are compared (128 KiB a photo, in parallel before this returns); a file that differs is
    ///   [`AlbumPhotoState::Changed`] and its settings still apply.
    ///
    /// `album_path` is the album's file (the folder of the photos' relative paths is its folder; a folder given instead is used as
    /// that folder). The caller reads and checks the album first ([`Album::read_file`]), so that a refused album leaves the
    /// session as it was.
    pub fn open_album(
        &self,
        album: &Album,
        album_path: &Path,
        options: OpenOptions,
    ) -> AlbumOutcome {
        let inner = &self.inner;
        self.close();
        let dir = album_dir(album_path);
        let media = &inner.env.media;
        // Where each photo is: the relative path first, then the absolute one.
        let located: Vec<Option<PathBuf>> = album
            .photos
            .iter()
            .map(|p| {
                let relative = p.path.as_deref().map(|r| resolve_relative(&dir, r));
                relative
                    .into_iter()
                    .chain(std::iter::once(PathBuf::from(&p.absolute)))
                    .find(|c| c.is_file())
            })
            .collect();
        let canons: Vec<Option<PathBuf>> = located
            .par_iter()
            .map(|p| p.as_ref().map(|p| media.canonical(p)))
            .collect();
        let same_file: Vec<bool> = located
            .par_iter()
            .zip(&album.photos)
            .map(|(found, entry)| {
                found
                    .as_ref()
                    .and_then(|p| Fingerprint::of(p).ok())
                    .is_none_or(|f| f == entry.fingerprint)
            })
            .collect();
        // The entry that gives a photo its settings, by the file's canonical path (the first one wins for a file listed twice).
        let mut by_canon: HashMap<PathBuf, &AlbumPhoto> = HashMap::new();
        for (canon, entry) in canons.iter().zip(&album.photos) {
            if let Some(c) = canon {
                by_canon.entry(c.clone()).or_insert(entry);
            }
        }
        let give = |photo: &mut Photo| {
            if let Some(entry) = by_canon.get(&photo.canon) {
                give_album_entry(photo, entry);
            }
        };
        let mut paths: Vec<PathBuf> = Vec::new();
        for p in located.iter().flatten() {
            if !paths.contains(p) {
                paths.push(p.clone());
            }
        }
        if !paths.is_empty() {
            self.open_inner(&paths, options, &|_| {}, Some(&give));
        }

        let mut st = lock(&inner.state);
        let mut pool: HashMap<PathBuf, Photo> = std::mem::take(&mut st.photos)
            .into_iter()
            .map(|p| (p.canon.clone(), p))
            .collect();
        let mut placed: HashMap<PathBuf, PhotoId> = HashMap::new();
        let mut entry_ids: Vec<PhotoId> = Vec::with_capacity(album.photos.len());
        let mut photos: Vec<Photo> = Vec::new();
        let mut states: Vec<(PhotoId, AlbumPhotoState)> = Vec::new();
        for (n, entry) in album.photos.iter().enumerate() {
            let key = canons[n]
                .clone()
                .unwrap_or_else(|| PathBuf::from(&entry.absolute));
            if let Some(id) = placed.get(&key) {
                entry_ids.push(*id);
                continue;
            }
            let (photo, state) = match canons[n].as_ref().and_then(|c| pool.remove(c)) {
                Some(photo) => (
                    photo,
                    if same_file[n] {
                        AlbumPhotoState::Found
                    } else {
                        AlbumPhotoState::Changed
                    },
                ),
                None => {
                    // Not found by either path: a failed photo that keeps its settings, pick and place.
                    let id = PhotoId(st.next_id);
                    st.next_id += 1;
                    let path = PathBuf::from(&entry.absolute);
                    let mut photo = inner.new_photo(
                        id,
                        path.clone(),
                        path,
                        &st.default_look,
                        Err(ProbeFailure::Missing(not_found_sentence(&entry.absolute))),
                    );
                    give_album_entry(&mut photo, entry);
                    (
                        photo,
                        AlbumPhotoState::Missing {
                            absolute: entry.absolute.clone(),
                        },
                    )
                }
            };
            placed.insert(key, photo.id);
            entry_ids.push(photo.id);
            states.push((photo.id, state));
            if entry.picked {
                st.picked.insert(photo.id);
            }
            photos.push(photo);
        }
        // Anything `open` made that no entry claimed (it cannot happen: only the entries' files were opened) goes last.
        let mut left: Vec<Photo> = pool.into_values().collect();
        left.sort_by_key(|p| p.id);
        photos.extend(left);
        st.photos = photos;
        st.reindex();
        let current = album
            .current
            .and_then(|c| entry_ids.get(c))
            .and_then(|id| st.index.get(id).copied())
            .or(if st.photos.is_empty() { None } else { Some(0) });
        st.current = current;
        inner.current_hint.store(
            current.map_or(NO_PHOTO, |i| st.photos[i].id.0),
            Ordering::SeqCst,
        );
        st.edits = 0;
        st.album = Some(AlbumMeta {
            path: album_path.to_path_buf(),
            saved: 0,
        });
        st.album_notify = false;
        drop(st);
        inner.notify_album();
        AlbumOutcome {
            photos: states,
            album: AlbumState::new(album_path, false),
            notice: album
                .photos
                .iter()
                .any(|p| p.removed_reference_grade)
                .then(|| crate::settings::REMOVED_REFERENCE_GRADE_NOTICE.to_owned()),
        }
    }

    // --- Auto providers ------------------------------------------------------------------------

    /// Photos are about to be graded (a session opens): reads the chosen provider's availability
    /// again and brings every photo in step with it (`docs/19` section 1, `docs/22` section 3.3). A
    /// program is started **only here and at an export, never at launch** (owner, 2026-10-29): the
    /// chosen advisor is asked to check ([`AutoAdvisor::refresh`]: a background thread, never waited
    /// for) when what it last said is not `available`, which is the case before its first check (it
    /// reads `checking`) and after a check that found it signed out, missing or failing. Once it
    /// said `available` the cached reading serves: a later session opening starts no check, and the
    /// requests renew it. Returns what it says now; `None` without an advisor for the chosen provider
    /// (Default Auto included), once the workers are gone (they could not start, or one stopped),
    /// which is the same, and when the chosen provider could not act: a cloud program the run did not
    /// name and whose consent is not saved is not asked to check at all (`docs/22` sections 10.2 and
    /// 13.1), so nothing is returned for the caller to wait for. No process runs on the caller's
    /// thread. When an advisor *says* that its availability changed, the core reads it with
    /// [`Session::read_auto_availability`] instead, which starts no check.
    pub fn refresh_apple_auto(&self) -> Option<Availability> {
        self.read_chosen_auto(|availability| !availability.is_available())
    }

    /// An export is about to start (`Core::export_start`, `ym render`): as [`Session::refresh_apple_auto`],
    /// but the chosen program is asked to check **only when it was never checked** (it still reads
    /// `checking`; a check that is running serves every caller), so an export started at once does
    /// not skip the provider by accident. A program that was checked and found signed out, missing or
    /// failing is not checked again for an export (`docs/22` section 3.3).
    pub fn refresh_auto_for_export(&self) -> Option<Availability> {
        self.read_chosen_auto(|availability| {
            matches!(
                availability,
                Availability::Unavailable(UnavailableReason::Checking)
            )
        })
    }

    /// Reads the chosen advisor's availability, asks it to check when it could act, the run is not
    /// halted and `wants_check` says so of what it last said, and brings the photos in step.
    fn read_chosen_auto(
        &self,
        wants_check: impl Fn(&Availability) -> bool,
    ) -> Option<Availability> {
        let apple = self.inner.env.apple_auto.as_ref()?;
        let (chosen, may_act) = {
            let st = lock(&self.inner.state);
            if !st.apple.has_advisors {
                // The workers are gone (they could not start, or one stopped): as without advisors.
                return None;
            }
            (st.apple.chosen(), st.apple.chosen_may_act())
        };
        let advisor = apple.advisors.get(chosen)?;
        let mut availability = advisor.availability();
        // After the run was halted nothing probes either: a new probe would start a program that
        // nobody is left to stop.
        if may_act && !apple.advisors.is_halted() && wants_check(&availability) {
            advisor.refresh();
            availability = advisor.availability();
        }
        self.inner.read_availability(chosen, availability.clone());
        may_act.then_some(availability)
    }

    /// Reads what every advisor last said about its availability and brings every photo in step with
    /// it, **without** asking any advisor to probe (`docs/22` section 3.3: what the core does when an
    /// advisor says its availability changed, and after a probe it waited for). A change notification
    /// that started a probe would let a request-time sign-out and the probe that undoes it feed each
    /// other: the request fails, the listener probes, the probe says available, the photo is asked
    /// again.
    pub fn read_auto_availability(&self) {
        let Some(apple) = self.inner.env.apple_auto.as_ref() else {
            return;
        };
        for provider in [AutoProvider::Apple, AutoProvider::Claude, AutoProvider::Agy] {
            if let Some(advisor) = apple.advisors.get(provider) {
                self.inner
                    .read_availability(provider, advisor.availability());
            }
        }
    }

    /// Sets the saved `auto_provider` (`docs/22` section 10) and reads the new chosen provider's
    /// availability. The photos that have no answer from it are asked, the photo on screen first;
    /// the answers of the other providers stay (switching back reuses them).
    pub fn set_auto_preference(&self, preference: AutoProvider) {
        self.change_choice(|a| a.preference = preference);
    }

    /// Sets how this run chooses ([`AutoChoice`]: the preference, or `ym --auto-provider p`) and
    /// reads the new chosen provider's availability. As [`Session::set_auto_preference`].
    pub fn set_auto_choice(&self, choice: AutoChoice) {
        self.change_choice(|a| a.choice = choice);
    }

    /// Sets the saved consent (`docs/22` section 10.2). A cloud provider that is chosen and
    /// available acts as soon as its consent is saved, and stops acting when it is taken away; the
    /// answers already received are kept.
    pub fn set_auto_consent(&self, consent: AutoConsent) {
        self.change_choice(|a| a.consent = consent);
    }

    /// Changes one of the switches that decide which provider acts, reads what the advisor of the
    /// provider chosen afterwards last said, and brings every photo in step. It starts **no check**
    /// (`docs/22` section 3.3): a change of the choice or the consent is made in Preferences, which has
    /// just asked every program to check, and the run's own choice (`ym`) was checked before the core
    /// opened. What a program that was never checked reads is `checking`.
    fn change_choice(&self, change: impl Fn(&mut AppleState)) {
        let Some(apple) = self.inner.env.apple_auto.as_ref() else {
            // The switches are known with or without advisors (the status says them).
            self.inner.change_apple(change);
            return;
        };
        // The advisor of the provider that will be chosen is read before the lock is taken; the
        // switches are applied first on a copy to find out which one that is.
        let mut next = lock(&self.inner.state).apple.clone();
        change(&mut next);
        let chosen = next.chosen();
        let read = apple
            .advisors
            .get(chosen)
            .map(|advisor| (chosen, advisor.availability()));
        self.inner.change_apple(move |a| {
            change(a);
            if let Some((provider, availability)) = read
                && let Some(slot) = provider.slot()
            {
                a.availability[slot] = Some(availability);
            }
        });
    }

    /// Sets the person's own instructions for the model (`docs/19` section 2; `""` for the
    /// default). When they change, every answer of the session, of every provider, is dropped and
    /// every photo asked again, the photo on screen first, as when a provider is first chosen; the
    /// requests that are running are cancelled (their answers would be dropped), an answer to a
    /// request made with the old instructions is dropped when it arrives, and an export waits for
    /// the new answers, as after Re-run. Text the core refuses never gets here
    /// ([`crate::apple_auto::check_instructions`]).
    pub fn set_apple_auto_instructions(&self, own: &str) {
        let epoch = self.inner.epoch.load(Ordering::SeqCst);
        let refresh = {
            let mut st = lock(&self.inner.state);
            if *st.apple.instructions == *own {
                return;
            }
            st.apple.instructions = Arc::from(own);
            st.apple.instructions_gen += 1;
            for p in &mut st.photos {
                p.apple_results = [None, None, None];
                // New instructions ask every photo again, an album's photos too.
                p.auto_frozen = false;
            }
            st.refresh_effective(&self.inner.env.priors)
        };
        if let Some(apple) = &self.inner.env.apple_auto {
            apple.advisors.cancel_requests();
        }
        self.inner.apple_wake.notify_all();
        self.inner.after_refresh(epoch, refresh);
        self.inner.sync_apple_stage(epoch);
    }

    /// Asks the chosen provider about every photo again, without touching a photo's settings: every answer the session holds is
    /// dropped (an album's stored answers too) and the photos are no longer frozen (`Photo::auto_frozen`). `ym render <album>`
    /// does this when the run names a provider (`docs/31` section 8); Re-run and new instructions do the same for one photo
    /// and for all of them, as they have always done, and Re-run also puts the automatic fields back to Auto, which this does not.
    pub fn ask_auto_again(&self) {
        let epoch = self.inner.epoch.load(Ordering::SeqCst);
        let refresh = {
            let mut st = lock(&self.inner.state);
            for p in &mut st.photos {
                p.apple_results = [None, None, None];
                p.auto_frozen = false;
            }
            st.refresh_effective(&self.inner.env.priors)
        };
        self.inner.apple_wake.notify_all();
        self.inner.after_refresh(epoch, refresh);
        self.inner.sync_apple_stage(epoch);
    }

    /// The person's own instructions for the model, `""` for the default.
    #[must_use]
    pub fn apple_auto_instructions(&self) -> String {
        lock(&self.inner.state).apple.instructions.to_string()
    }

    /// The run is ending: kills the running requests and probes of every advisor, makes the session
    /// ask and probe nothing more (the registry is [halted](ProviderAdvisors::halt), for good), and
    /// waits (up to [`AUTO_CANCEL_WAIT`]) until the programs were reaped and their temporary folders
    /// removed (`docs/22` section 9.4). What the app does when it quits (`Core::shutdown`) and what
    /// `ym` does from its Ctrl-C handler, since a child is not stopped by its parent's death on Unix.
    /// A request that ends with it stores nothing; the photos it was asked about stay unasked.
    pub fn cancel_auto(&self) {
        let Some(apple) = &self.inner.env.apple_auto else {
            return;
        };
        // Halted first, so that a worker whose request ends with the cancel does not start the next
        // one; then every advisor is told to stop its programs and waited for, so that when this
        // returns the programs were reaped and their temporary folders removed. The process may end
        // right after (the app quitting, `ym` on Ctrl-C), and a program is not stopped by its
        // parent's death on Unix.
        apple.advisors.halt();
        self.inner.apple_wake.notify_all();
        if !apple.advisors.wait_idle(AUTO_CANCEL_WAIT) {
            tracing::warn!(
                "an Auto program did not stop within {} s; quitting anyway",
                AUTO_CANCEL_WAIT.as_secs()
            );
        }
    }

    /// The Auto status for the app's Preferences and `ym doctor` (`docs/22` section 11): every
    /// advisor is asked to probe again (this is when `agy`'s sign-in check runs; background threads,
    /// never waited for) and the status is built from what each last said, so no process runs on the
    /// caller's thread.
    #[must_use]
    pub fn auto_status(&self) -> AutoStatus {
        if let Some(apple) = &self.inner.env.apple_auto {
            apple.advisors.refresh(None);
        }
        self.auto_status_cached()
    }

    /// [`Session::auto_status`] without asking any advisor to probe: what each last said. `ym` uses it,
    /// so a run touches no program it does not use (`docs/22` section 13.1).
    #[must_use]
    pub fn auto_status_cached(&self) -> AutoStatus {
        let apple = self.inner.env.apple_auto.as_ref();
        let readings: [Option<(Availability, AdvisorDetails)>; 3] = std::array::from_fn(|slot| {
            let advisor = AutoProvider::from_slot(slot)
                .and_then(|p| apple.and_then(|a| a.advisors.get(p)))?;
            Some((advisor.availability(), advisor.details()))
        });
        // What the status read is also what the session works from from now on.
        for (slot, reading) in readings.iter().enumerate() {
            if let (Some(provider), Some((availability, _))) =
                (AutoProvider::from_slot(slot), reading)
            {
                self.inner.read_availability(provider, availability.clone());
            }
        }
        let st = lock(&self.inner.state);
        AutoStatus::build(&StatusInput {
            has_advisors: st.apple.has_advisors,
            readings,
            preference: st.apple.preference,
            choice: st.apple.choice,
            consent: st.apple.consent,
            own_instructions: &st.apple.instructions,
        })
    }

    /// What the chosen provider's advisor says about itself besides its availability: its program's
    /// path and version, how it is signed in, the breaker's sentence while it is open
    /// ([`AutoAdvisor::details`]). `None` without an advisor for the chosen provider.
    #[must_use]
    pub fn chosen_details(&self) -> Option<AdvisorDetails> {
        let chosen = lock(&self.inner.state).apple.chosen();
        self.advisor_details(chosen)
    }

    /// What `provider`'s advisor says about itself besides its availability; `None` without one.
    #[must_use]
    pub fn advisor_details(&self, provider: AutoProvider) -> Option<AdvisorDetails> {
        let apple = self.inner.env.apple_auto.as_ref()?;
        Some(apple.advisors.get(provider)?.details())
    }

    /// The provider chosen for this run: the saved choice, or the one the run named.
    #[must_use]
    pub fn chosen_provider(&self) -> AutoProvider {
        lock(&self.inner.state).apple.chosen()
    }

    /// The photo's result from the chosen provider: answered, failed, or `None` while it is asked
    /// about (or when no provider acts). For tests and tools.
    #[must_use]
    pub fn apple_result_of(&self, id: PhotoId) -> Option<AppleAuto> {
        let st = lock(&self.inner.state);
        let chosen = st.apple.chosen();
        st.photo(id).and_then(|p| p.apple_result(chosen).cloned())
    }

    /// Whether Apple Auto acts for this session now (without reading the availability again).
    #[must_use]
    pub fn apple_auto_active(&self) -> bool {
        lock(&self.inner.state).apple.activity().is_active()
    }

    /// Moves photos up the Apple Auto worker's order: an export is waiting for them (`docs/19`
    /// section 6). They come after the photo on screen, in the order given, each followed by the
    /// frames of its burst that have no answer yet (in filmstrip order): a photo's export waits for
    /// its whole burst's answers ([`Session::estimates_final`]), so they move up with it.
    pub fn prioritise_apple_auto(&self, ids: &[PhotoId]) {
        lock(&self.inner.state).prioritise(ids);
    }

    /// Calls of the advisor's `ask` since the session was created, retries included (for tests and
    /// diagnostics).
    #[must_use]
    pub fn apple_auto_asks(&self) -> u64 {
        self.inner.apple_asks.load(Ordering::SeqCst)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.close();
        {
            let mut q = lock(&self.inner.queue);
            q.shutdown = true;
        }
        self.inner.shutdown.store(true, Ordering::SeqCst);
        self.inner.work.notify_all();
        {
            let _st = lock(&self.inner.state);
            self.inner.apple_wake.notify_all();
        }
        let handles = std::mem::take(&mut *lock(&self.workers));
        let me = std::thread::current().id();
        for h in handles {
            if h.thread().id() != me {
                let _ = h.join();
            }
        }
        // The running requests are cancelled first (`docs/22` section 9.4). An Auto worker is
        // joined unless it is inside a request, which can block for up to the provider's hard stop
        // (30 s for Apple's model, which cannot be cancelled): then it ends on its own when the
        // advisor answers, and drops the answer.
        if let Some(apple) = &self.inner.env.apple_auto {
            apple.advisors.cancel_all();
        }
        for w in std::mem::take(&mut *lock(&self.apple_workers)) {
            if w.handle.thread().id() != me && !w.asking.load(Ordering::SeqCst) {
                let _ = w.handle.join();
            }
        }
        // The programs the cancel told to stop are reaped, and their temporary folders removed, before
        // the session is gone (`ym` ends the process right after it): bounded, as `cancel_auto` is.
        // `close()` does not wait: the person is at the keyboard there.
        if let Some(apple) = &self.inner.env.apple_auto
            && !apple.advisors.wait_idle(AUTO_CANCEL_WAIT)
        {
            tracing::warn!(
                "an Auto program did not stop within {} s; the session is gone anyway",
                AUTO_CANCEL_WAIT.as_secs()
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Inner: events, jobs
// ---------------------------------------------------------------------------------------------

impl Inner {
    /// Auto crop's analysis of a photo: kept from an earlier call while the photo's own estimates
    /// are the same, else made from its picture now, the crop model's crop with it
    /// (`docs/20-auto-crop.md` §4 and §6).
    fn crop_analysis(&self, id: PhotoId) -> Result<Arc<ym_compose::Analysis>, SessionError> {
        let epoch = self.epoch.load(Ordering::SeqCst);
        let model = self
            .env
            .crop_model
            .as_ref()
            .map(Arc::clone)
            .map_err(|e| SessionError::AutoCrop(e.clone()))?;
        let (camera, profile, own, generation, incarnation) = {
            let st = lock(&self.state);
            let p = st.photo(id).ok_or(SessionError::UnknownPhoto(id))?;
            if let PhotoStatus::Skipped { reason } = &p.summary.status {
                return Err(SessionError::Skipped(reason.clone()));
            }
            if let Some((generation, analysis)) = &p.crop_analysis
                && *generation == p.own_gen
            {
                return Ok(Arc::clone(analysis));
            }
            let (Some(camera), Some(profile), Some(own)) = (&p.camera, &p.profile, &p.own) else {
                return Err(SessionError::NotReady(id));
            };
            (
                camera.clone(),
                Arc::clone(profile),
                Arc::clone(own),
                p.own_gen,
                p.incarnation,
            )
        };
        let pictures = self
            .env
            .pictures
            .clone()
            .or_else(|| {
                self.env
                    .apple_auto
                    .as_ref()
                    .map(|a| Arc::clone(&a.pictures))
            })
            .ok_or_else(|| SessionError::AutoCrop("there is no picture renderer".to_owned()))?;
        let raw = self.raw_image(id)?;
        let cancelled = || !self.live(epoch);
        let picture = catch_panic(|| {
            pictures.render(&PictureInput {
                id,
                raw: &raw,
                camera: &camera,
                profile: &profile,
                estimates: &own,
                cancelled: &cancelled,
            })
        })
        .map_err(SessionError::AutoCrop)?;
        let crop = model
            .crop(&picture.rgb, picture.width, picture.height)
            .map_err(|e| SessionError::AutoCrop(e.to_string()))?;
        let picture = ym_compose::Picture::new(picture.width, picture.height, &picture.rgb)
            .map_err(|e| SessionError::AutoCrop(e.to_string()))?;
        let analysis = Arc::new(ym_compose::analyse(&picture, crop));
        let mut st = lock(&self.state);
        if self.live(epoch)
            && let Some(&i) = st.index.get(&id)
            && let Some(p) = st.photos.get_mut(i)
            && p.incarnation == incarnation
            && p.own_gen == generation
        {
            p.crop_analysis = Some((generation, Arc::clone(&analysis)));
        }
        Ok(analysis)
    }

    fn live(&self, epoch: u64) -> bool {
        !self.shutdown.load(Ordering::SeqCst) && self.epoch.load(Ordering::SeqCst) == epoch
    }

    /// Sends an event unless the job is cancelled. Returns whether the job is still live.
    fn emit(&self, epoch: u64, event: SessionEvent) -> bool {
        let _guard = lock(&self.emit_lock);
        if !self.live(epoch) {
            return false;
        }
        self.env.events.send(event);
        true
    }

    /// Tells the album's listeners that the state changed (an open, a save, a close).
    fn notify_album(&self) {
        let listeners: Vec<Arc<dyn Fn() + Send + Sync>> = lock(&self.album_listeners).clone();
        for l in listeners {
            l();
        }
    }

    /// Tells the album's listeners when the album became edited since they were last told. Called by every command that
    /// changes the album, after it has let go of the state's lock.
    fn flush_album_event(&self) {
        let due = std::mem::take(&mut lock(&self.state).album_notify);
        if due {
            self.notify_album();
        }
    }

    /// Sends an event about photo `id` unless the job is cancelled or the photo is not in the session any more (it was
    /// removed, [`Session::remove`]); with `incarnation`, also unless it was removed and put back since the job was queued.
    /// Returns whether the job is still live for the photo.
    fn emit_photo(
        &self,
        epoch: u64,
        id: PhotoId,
        incarnation: Option<u32>,
        event: SessionEvent,
    ) -> bool {
        let _guard = lock(&self.emit_lock);
        if !self.live(epoch) || !lock(&self.state).has_photo(id, incarnation) {
            return false;
        }
        self.env.events.send(event);
        true
    }

    /// Records a stage change in the photo's status and sends the event, as one step. False (and nothing
    /// sent) when the job is cancelled or its photo has left the session since the job was queued.
    fn progress(&self, job: &Job, stage: PhotoStage, done: bool, error: Option<String>) -> bool {
        let id = job.photo;
        let _guard = lock(&self.emit_lock);
        if !self.live(job.epoch) {
            return false;
        }
        {
            let mut st = lock(&self.state);
            let Some(&i) = st.index.get(&id) else {
                return false;
            };
            let p = &mut st.photos[i];
            if p.incarnation != job.incarnation {
                return false;
            }
            if let Some(reason) = &error {
                p.summary.status = PhotoStatus::Skipped {
                    reason: reason.clone(),
                };
            } else if stage == PhotoStage::Thumbnail && done {
                p.summary.status = PhotoStatus::Ready;
            } else if !done {
                p.summary.status = PhotoStatus::Developing { stage };
            }
        }
        self.env
            .events
            .send(SessionEvent::PhotoProgress(PhotoProgress {
                id,
                stage,
                done,
                error,
            }));
        true
    }

    /// Skips a photo that was Ready (or developing) because its file went away or changed: the
    /// status becomes `Skipped` and a `photo_progress` error event is sent, as for a photo whose
    /// develop job failed. Nothing happens when the session was closed or the photo was removed
    /// (or removed and put back) since `incarnation` was read.
    fn skip_photo(&self, epoch: u64, id: PhotoId, incarnation: u32, reason: &str) {
        let _guard = lock(&self.emit_lock);
        if !self.live(epoch) {
            return;
        }
        {
            let mut st = lock(&self.state);
            let Some(&i) = st.index.get(&id) else {
                return;
            };
            let p = &mut st.photos[i];
            if p.incarnation != incarnation
                || matches!(p.summary.status, PhotoStatus::Skipped { .. })
            {
                return;
            }
            p.summary.status = PhotoStatus::Skipped {
                reason: reason.to_owned(),
            };
        }
        self.env
            .events
            .send(SessionEvent::PhotoProgress(PhotoProgress {
                id,
                stage: PhotoStage::Decode,
                done: true,
                error: Some(reason.to_owned()),
            }));
    }

    fn new_photo(
        &self,
        id: PhotoId,
        path: PathBuf,
        canon: PathBuf,
        default_look: &LookId,
        probe: Probed,
    ) -> Photo {
        let file_name = path
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        let settings = DevelopSettings::with_look(default_look.clone());
        match probe {
            Ok((meta, stamp)) => {
                let camera = PhotoCamera::new(
                    &self.env.profiles,
                    &meta,
                    self.env.forced_profile.as_deref(),
                );
                let profile = self.env.profiles.resolve(&camera.matched).clone();
                let (w, h) = meta_image_size(&meta);
                let summary = PhotoSummary {
                    id,
                    file_name,
                    camera: camera.info(),
                    iso: meta.iso.unwrap_or(0),
                    shutter_s: meta.exposure_time_s.unwrap_or(0.0),
                    aperture_f: meta.f_number.unwrap_or(0.0),
                    captured_at: meta
                        .capture_time
                        .map(|t| {
                            let s = t.to_iso8601();
                            s.get(..19).unwrap_or(&s).to_owned()
                        })
                        .unwrap_or_default(),
                    focal_diagonals: focal_diagonals(&meta, camera.matched.sensor.as_ref()),
                    width_px: u32::try_from(w).unwrap_or(u32::MAX),
                    height_px: u32::try_from(h).unwrap_or(u32::MAX),
                    status: PhotoStatus::Waiting,
                    picked: false,
                    reduced: camera.reduced,
                    apple_pending: false,
                };
                Photo {
                    id,
                    path,
                    canon,
                    stamp,
                    incarnation: 0,
                    summary,
                    burst: Some(burst_frame(&meta)),
                    // Files that do not say their ISO cannot be told apart by it: each keeps its
                    // own noise estimate rather than pooling with files of another gain.
                    pool_key: meta.iso.filter(|iso| *iso > 0).map(|_| pool_key(&meta)),
                    meta: Some(Arc::new(meta)),
                    camera: Some(camera),
                    profile: Some(profile),
                    own: None,
                    effective: None,
                    noise_version: 0,
                    own_gen: 0,
                    settings,
                    pick: None,
                    version: 0,
                    apple_results: [None, None, None],
                    apple_picture: PictureSlot::Empty,
                    apple_pending_sent: false,
                    served: None,
                    repaint: false,
                    crop_analysis: None,
                    auto_frozen: false,
                    kept_fingerprint: None,
                }
            }
            Err(error) => {
                let reason = match &error {
                    ProbeFailure::Raw(error) => {
                        tracing::warn!(
                            photo = id.0,
                            kind = error.kind(),
                            detail = error.detail().as_deref().unwrap_or(""),
                            "the file could not be read"
                        );
                        error.to_string()
                    }
                    ProbeFailure::NoAnswer => {
                        tracing::warn!(photo = id.0, "the file did not answer in time");
                        NO_ANSWER_MESSAGE.to_owned()
                    }
                    ProbeFailure::Missing(reason) => reason.clone(),
                };
                Photo {
                    id,
                    path,
                    canon,
                    stamp: None,
                    incarnation: 0,
                    summary: PhotoSummary {
                        id,
                        file_name,
                        camera: CameraInfo::unknown(),
                        iso: 0,
                        shutter_s: 0.0,
                        aperture_f: 0.0,
                        captured_at: String::new(),
                        focal_diagonals: 0.0,
                        width_px: 0,
                        height_px: 0,
                        status: PhotoStatus::Skipped { reason },
                        picked: false,
                        reduced: false,
                        apple_pending: false,
                    },
                    meta: None,
                    camera: None,
                    profile: None,
                    pool_key: None,
                    burst: None,
                    own: None,
                    effective: None,
                    noise_version: 0,
                    own_gen: 0,
                    settings,
                    pick: None,
                    version: 0,
                    apple_results: [None, None, None],
                    apple_picture: PictureSlot::Empty,
                    apple_pending_sent: false,
                    served: None,
                    repaint: false,
                    crop_analysis: None,
                    auto_frozen: false,
                    kept_fingerprint: None,
                }
            }
        }
    }

    fn enqueue(&self, epoch: u64, ids: &[PhotoId], kind: JobKind) {
        if ids.is_empty() {
            return;
        }
        // A photo that has left the session since is not queued; the number a photo has now is the one its job carries.
        let queued: Vec<(PhotoId, u32)> = {
            let st = lock(&self.state);
            ids.iter()
                .filter_map(|&id| st.photo(id).map(|p| (id, p.incarnation)))
                .collect()
        };
        let mut q = lock(&self.queue);
        for (photo, incarnation) in queued {
            let dup = q.jobs.iter().any(|j| j.photo == photo && j.kind == kind);
            if !dup {
                q.jobs.push_back(Job {
                    epoch,
                    photo,
                    kind,
                    incarnation,
                });
            }
        }
        drop(q);
        self.work.notify_all();
    }

    /// The body of a decode thread.
    fn worker(self: &Arc<Self>) {
        loop {
            let job = {
                let mut q = lock(&self.queue);
                loop {
                    if q.shutdown {
                        return;
                    }
                    if let Some(job) = self.take_job(&mut q) {
                        q.running += 1;
                        break job;
                    }
                    q = self.work.wait(q).unwrap_or_else(PoisonError::into_inner);
                }
            };
            if self.live(job.epoch) {
                self.jobs_started.fetch_add(1, Ordering::SeqCst);
                let run =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match job.kind {
                        JobKind::Develop => self.develop(&job),
                        JobKind::Prefetch => self.prefetch(job.photo),
                        JobKind::Thumbnail => self.refresh_thumbnail(&job),
                    }));
                if let Err(payload) = run {
                    let message = payload
                        .downcast_ref::<&str>()
                        .map(|m| (*m).to_owned())
                        .or_else(|| payload.downcast_ref::<String>().cloned())
                        .unwrap_or_default();
                    tracing::error!(photo = job.photo.0, panic = %message, "a decode job panicked");
                    // Only a development job decides a photo's fate; a failed prefetch just
                    // means the next render decodes the file again (and a failed thumbnail keeps the
                    // one that is there). Reporting must not take the
                    // thread down either (a sink that panics), or the pool would shrink.
                    if job.kind == JobKind::Develop {
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            self.progress(
                                &job,
                                PhotoStage::Decode,
                                true,
                                Some(
                                    "Yellowmoon hit a problem it didn't expect with this file. Skip it and open the others."
                                        .to_owned(),
                                ),
                            )
                        }));
                    }
                }
            }
            let mut q = lock(&self.queue);
            q.running -= 1;
            if q.jobs.is_empty() && q.running == 0 {
                self.idle.notify_all();
            }
        }
    }

    /// The next job: the current photo's development first, then the oldest development, then a
    /// prefetch (the current photo's first). While the background gate is paused (memory is critical, `docs/26` H-14)
    /// a prefetch and a thumbnail refresh are left in the queue; developments are not optional work and go on.
    fn take_job(&self, q: &mut Queue) -> Option<Job> {
        let current = self.current_hint.load(Ordering::SeqCst);
        let paused = self
            .env
            .background_gate
            .as_ref()
            .is_some_and(|g| g.is_paused());
        let runs = |j: &Job| !paused || j.kind == JobKind::Develop;
        let pos = q
            .jobs
            .iter()
            .position(|j| j.photo.0 == current && j.kind == JobKind::Develop)
            .or_else(|| q.jobs.iter().position(|j| j.kind == JobKind::Develop))
            .or_else(|| q.jobs.iter().position(|j| j.photo.0 == current && runs(j)))
            .or_else(|| q.jobs.iter().position(runs))?;
        q.jobs.remove(pos)
    }

    /// Reserves `bytes` for the mosaic a decode is about to read, waiting when the ledger is full.
    /// `None` when the session closed while it waited.
    ///
    /// **It cannot deadlock.** The ledger is full of three kinds of holders. (1) The cache: not
    /// waited for. The decode evicts cached mosaics itself, one at a time, until its bytes fit,
    /// and the cache is only a cache (a mosaic that went comes back from the file). (2) Running
    /// decodes: waited for, and only for those. They hold their bytes while they read, estimate
    /// and render a thumbnail, reserve nothing more and wait for nothing, so each one ends and
    /// signals. (3) Anything else (a render's output, a cached group): not waited for. When no
    /// decode is running and the cache is empty and the bytes still do not fit, the decode takes
    /// them over the budget ([`MemoryLedger::reserve_forced`]): a photo is always developed, the
    /// next request is refused instead. [`MOSAIC_WAIT_LIMIT`] is the net under all of it.
    fn reserve_mosaic(&self, epoch: u64, bytes: u64) -> Option<MosaicHold<'_>> {
        let start = |reservation: Option<Reservation>, running: &mut usize| {
            *running += 1;
            self.mosaic_holders_peak
                .fetch_max(*running, Ordering::SeqCst);
            MosaicHold {
                inner: self,
                reservation: reservation.map(Arc::new),
            }
        };
        let Some(ledger) = &self.env.ledger else {
            return Some(start(None, &mut lock(&self.mosaic_wait)));
        };
        let waiting_since = Instant::now();
        loop {
            {
                let mut running = lock(&self.mosaic_wait);
                if let Ok(r) = ledger.try_reserve(bytes) {
                    return Some(start(Some(r), &mut running));
                }
            }
            if lock(&self.state).cache_evict_one() {
                continue;
            }
            let mut running = lock(&self.mosaic_wait);
            if let Ok(r) = ledger.try_reserve(bytes) {
                return Some(start(Some(r), &mut running));
            }
            if *running == 0 || waiting_since.elapsed() >= MOSAIC_WAIT_LIMIT {
                return Some(start(Some(ledger.reserve_forced(bytes)), &mut running));
            }
            if !self.live(epoch) {
                return None;
            }
            let _ = self
                .mosaic_freed
                .wait_timeout(running, MOSAIC_WAIT_SLICE)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Decodes a photo so that its mosaic is cached, if it still belongs in the cache. The job
    /// was queued when the photo was in the window of the current photo; stepping through photos
    /// faster than they decode leaves jobs for photos the person has already passed, and
    /// decoding those would only be thrown away again (`cache_offer` keeps nothing outside the
    /// window) while the photo they reached waits for the same cores.
    fn prefetch(&self, id: PhotoId) {
        let wanted = {
            let st = lock(&self.state);
            st.in_window(id) && st.cache_get(id).is_none()
        };
        if wanted {
            let _ = self.raw_image(id);
        }
    }

    /// Decode, estimate, thumbnail for one photo.
    fn develop(&self, job: &Job) {
        let (epoch, id) = (job.epoch, job.photo);
        let snapshot = {
            let st = lock(&self.state);
            st.photo(id)
                .filter(|p| p.incarnation == job.incarnation)
                .and_then(|p| {
                    Some((
                        p.path.clone(),
                        p.stamp,
                        p.camera.clone()?,
                        p.profile.clone()?,
                        p.settings.clone(),
                        mosaic_bytes(p.summary.width_px, p.summary.height_px),
                    ))
                })
        };
        let Some((path, stamp, camera, profile, settings, mosaic)) = snapshot else {
            return;
        };
        let fail = |stage: PhotoStage, reason: String| {
            self.progress(job, stage, true, Some(reason));
        };

        // Decode.
        if !self.progress(job, PhotoStage::Decode, false, None) {
            return;
        }
        // The mosaic is counted before it is read; a job that does not fit waits for the others
        // (`reserve_mosaic`). The hold ends with the job, whichever way it ends.
        let Some(hold) = self.reserve_mosaic(epoch, mosaic) else {
            return;
        };
        let started = Instant::now();
        // The read has a time limit: a file on media that went away fails the photo and frees the
        // pool thread instead of keeping it for ever (`docs/26` H-15).
        let raw = match self.env.media.decode(&path, stamp, &|| !self.live(epoch)) {
            Guarded::Done(Ok(raw)) => Arc::new(raw),
            Guarded::Done(Err(e)) => {
                log_read_failure(id, &e);
                return fail(PhotoStage::Decode, e.message());
            }
            Guarded::NoAnswer => {
                tracing::warn!(photo = id.0, "the file did not answer in time");
                return fail(PhotoStage::Decode, NO_ANSWER_MESSAGE.to_owned());
            }
            Guarded::Cancelled => return,
        };
        tracing::debug!(
            photo = id.0,
            ms = started.elapsed().as_millis() as u64,
            "decoded"
        );
        if !self.progress(job, PhotoStage::Decode, true, None)
            || !self.progress(job, PhotoStage::Estimate, false, None)
        {
            return;
        }

        // Estimates.
        let started = Instant::now();
        let model = self.env.illuminants.get(profile.id.as_str());
        let estimates = match AutoEstimates::compute_scaled(
            &raw,
            &AutoInputs {
                profile: &profile,
                illuminant_model: model.map(|m| &**m),
                priors: &self.env.priors,
            },
            camera.matched.white_scale,
        ) {
            Ok(e) => Arc::new(e),
            Err(e) => {
                tracing::warn!(photo = id.0, detail = %e.detail(), "the photo could not be analysed");
                return fail(PhotoStage::Estimate, e.to_string());
            }
        };
        tracing::debug!(
            photo = id.0,
            ms = started.elapsed().as_millis() as u64,
            "estimated"
        );
        let changed = {
            let mut st = lock(&self.state);
            if !self.live(epoch) {
                return;
            }
            let Some(&i) = st.index.get(&id) else {
                return;
            };
            if st.photos[i].incarnation != job.incarnation {
                return;
            }
            let key = st.photos[i].pool_key.clone();
            // Apple Auto's picture is rendered by this job, after the thumbnail, while there is room
            // for it; the worker leaves the photo until it is there.
            let picture = self.env.apple_auto.is_some()
                && st.apple.activity().is_active()
                && st.photos[i].apple_result(st.apple.chosen()).is_none()
                && !st.photos[i].auto_frozen
                && st.pictures_held() < PICTURES_HELD;
            {
                let p = &mut st.photos[i];
                p.own = Some(estimates.clone());
                p.own_gen += 1;
                p.effective = Some(Arc::clone(&estimates));
                p.version += 1;
                if picture {
                    p.apple_picture = PictureSlot::Rendering;
                }
                // A photo that came with a Pick white point (an album's) takes its sample now that its estimates and its
                // pixels are here; `commit_settings` does the same when the point is set by hand.
                if let Some(point) = p.settings.input().white_pick
                    && p.pick.map(|picked| picked.point) != Some(point)
                    && let Ok(g0) = estimates.initial_gains()
                    && let Some(sample) = pick_white_sample(&raw, point, g0)
                {
                    p.pick = Some(PickedWhite { point, sample });
                }
            }
            if let Some(key) = key {
                st.rebuild_pool(&key, &self.env.priors);
            }
            let changed = st.refresh_effective(&self.env.priors);
            st.cache_offer(id, raw.clone(), hold.reservation());
            let served = st.photos[i].effective.clone();
            let claim = picture.then(|| PictureClaim {
                inner: self,
                id,
                generation: st.photos[i].own_gen,
                done: false,
            });
            (changed, served, claim)
        };
        let (changed, served, claim) = changed;
        // A photo with estimates is work for the Apple Auto worker (unless its picture is coming).
        self.apple_wake.notify_all();
        let Refresh { changed, repaint } = changed;
        self.after_refresh(
            epoch,
            Refresh {
                changed: changed.into_iter().filter(|c| *c != id).collect(),
                repaint: repaint.into_iter().filter(|c| *c != id).collect(),
            },
        );
        let Some(served) = served else { return };
        if !self.progress(job, PhotoStage::Estimate, true, None)
            || !self.progress(job, PhotoStage::Thumbnail, false, None)
        {
            return;
        }

        // Thumbnail, with the settings the photo has now (the look may have been applied while
        // it was being decoded).
        if let Some(renderer) = &self.env.thumbnails {
            let settings = lock(&self.state)
                .photo(id)
                .map_or(settings, |p| p.settings.clone());
            let cancelled = || !self.live(epoch);
            let started = Instant::now();
            let result = renderer.render(&ThumbnailInput {
                id,
                raw: &raw,
                camera: &camera,
                profile: &profile,
                estimates: &served,
                settings: &settings,
                cancelled: &cancelled,
            });
            match result {
                Ok(png_bytes) => {
                    tracing::debug!(
                        photo = id.0,
                        ms = started.elapsed().as_millis() as u64,
                        "thumbnail"
                    );
                    if !self.emit_photo(
                        epoch,
                        id,
                        Some(job.incarnation),
                        SessionEvent::ThumbnailReady(ThumbnailReady { id, png_bytes }),
                    ) {
                        return;
                    }
                }
                Err(reason) => return fail(PhotoStage::Thumbnail, reason),
            }
        }
        if !self.progress(job, PhotoStage::Thumbnail, true, None) {
            return;
        }
        // Apple Auto moved the photo's values while its thumbnail was being made: make it again.
        let repaint = {
            let mut st = lock(&self.state);
            st.index
                .get(&id)
                .copied()
                .is_some_and(|i| std::mem::take(&mut st.photos[i].repaint))
        };
        if repaint && self.env.thumbnails.is_some() {
            self.enqueue(epoch, &[id], JobKind::Thumbnail);
        }

        // Apple Auto's picture, from the photo's own estimates.
        if let (Some(mut claim), Some(apple)) = (claim, &self.env.apple_auto) {
            let cancelled = || !self.live(epoch);
            let rendered = catch_panic(|| {
                apple.pictures.render(&PictureInput {
                    id,
                    raw: &raw,
                    camera: &camera,
                    profile: &profile,
                    estimates: &estimates,
                    cancelled: &cancelled,
                })
            });
            match rendered {
                Ok(picture) => claim.finish(Some(picture)),
                Err(reason) => {
                    tracing::warn!(photo = id.0, %reason, "the Apple Auto picture could not be rendered; the worker tries again");
                    claim.finish(None);
                }
            }
        }
    }

    fn raw_image(&self, id: PhotoId) -> Result<Arc<RawImage>, SessionError> {
        // Before anything is read: a session closed while the file is decoded must not receive
        // the image.
        let epoch = self.epoch.load(Ordering::SeqCst);
        loop {
            let (path, stamp, incarnation) = {
                let st = lock(&self.state);
                let p = st.photo(id).ok_or(SessionError::UnknownPhoto(id))?;
                if let PhotoStatus::Skipped { reason } = &p.summary.status {
                    return Err(SessionError::Skipped(reason.clone()));
                }
                // A mosaic in the cache is served with no `stat` (`docs/26` P1-4).
                if let Some(raw) = st.cache_get(id) {
                    return Ok(raw);
                }
                (p.path.clone(), p.stamp, p.incarnation)
            };
            // One decode per photo at a time: the viewport, the histogram, a tile for each look and
            // the prefetch all ask at once, and each holds a whole mosaic (122 MB at 61 MP) while
            // it works. The others wait for the leader's image and share it.
            let lead = match self.decoding.join(id) {
                Role::Wait(flight) => match flight.wait() {
                    Some(raw) => return Ok(raw),
                    // The leader failed: look again, and lead (and fail with our own error).
                    None => continue,
                },
                Role::Lead(lead) => lead,
            };
            // A decode that finished between our look at the cache and our turn to lead.
            if let Some(raw) = lock(&self.state).cache_get(id) {
                lead.finish(Some(raw.clone()));
                return Ok(raw);
            }
            let bytes = lock(&self.state)
                .photo(id)
                .map_or(0, |p| mosaic_bytes(p.summary.width_px, p.summary.height_px));
            let Some(hold) = self.reserve_mosaic(epoch, bytes) else {
                return Err(SessionError::UnknownPhoto(id));
            };
            self.raw_decodes.fetch_add(1, Ordering::SeqCst);
            let decoded = match self.env.media.decode(&path, stamp, &|| !self.live(epoch)) {
                Guarded::Done(Ok(raw)) => Arc::new(raw),
                // The file is gone or is not the one that was opened: the photo is skipped, with
                // an event, so the filmstrip and the cell say so and nothing asks for it again.
                Guarded::Done(Err(failure)) if failure.is_gone_or_changed() => {
                    log_read_failure(id, &failure);
                    let reason = failure.message();
                    self.skip_photo(epoch, id, incarnation, &reason);
                    return Err(SessionError::Skipped(reason));
                }
                Guarded::Done(Err(ReadFailure::Raw(error))) => return Err(error.into()),
                // (`is_gone_or_changed` is true for every `Changed`; the arm is for the compiler.)
                Guarded::Done(Err(ReadFailure::Changed)) => {
                    return Err(SessionError::Skipped(CHANGED_MESSAGE.to_owned()));
                }
                Guarded::NoAnswer => {
                    return Err(SessionError::Skipped(NO_ANSWER_MESSAGE.to_owned()));
                }
                // The session closed while the file was read: nobody wants the image.
                Guarded::Cancelled => return Err(SessionError::UnknownPhoto(id)),
            };
            let raw = {
                let mut st = lock(&self.state);
                // The development job may have cached it while we read the file: one image.
                let raw = st.cache_get(id).unwrap_or(decoded);
                if self.epoch.load(Ordering::SeqCst) == epoch {
                    st.cache_offer(id, raw.clone(), hold.reservation());
                }
                raw
            };
            lead.finish(Some(raw.clone()));
            return Ok(raw);
        }
    }

    // --- Apple Auto ----------------------------------------------------------------------------

    /// Tells the viewers about photos whose served estimates changed (`estimates_changed`) and
    /// renders again the thumbnails of those whose picture Apple Auto changed (when the session
    /// renders thumbnails): now for a photo that is ready, after its first thumbnail for one that is
    /// still developing.
    fn after_refresh(&self, epoch: u64, refresh: Refresh) {
        for id in refresh.changed {
            // Not for a photo that has left the session meanwhile ([`Session::remove`]).
            self.emit_photo(epoch, id, None, SessionEvent::EstimatesChanged { id });
        }
        self.repaint(epoch, refresh.repaint);
    }

    /// Renders again the thumbnails of photos whose picture Apple Auto's values changed (when the
    /// session renders thumbnails): now for a photo that is ready, after its first thumbnail for
    /// one that is still developing. Sends no event itself (the part of [`Inner::after_refresh`]
    /// that [`Session::remove`] and [`Session::restore_removed`] call after they have told the
    /// viewers under the event lock).
    fn repaint(&self, epoch: u64, repaint: Vec<PhotoId>) {
        if repaint.is_empty() || self.env.thumbnails.is_none() {
            return;
        }
        let ready: Vec<PhotoId> = {
            let mut st = lock(&self.state);
            if !self.live(epoch) {
                return;
            }
            let mut ready = Vec::new();
            for id in repaint {
                if let Some(&i) = st.index.get(&id) {
                    let p = &mut st.photos[i];
                    match p.summary.status {
                        PhotoStatus::Ready => ready.push(id),
                        PhotoStatus::Skipped { .. } => {}
                        _ => p.repaint = true,
                    }
                }
            }
            ready
        };
        self.enqueue(epoch, &ready, JobKind::Thumbnail);
    }

    /// Changes the Auto switches (the preference, the choice, the consent, an availability) and
    /// brings every photo in step: the served estimates are rebuilt, the viewers told, the workers
    /// woken.
    fn change_apple(&self, change: impl FnOnce(&mut AppleState)) {
        let epoch = self.epoch.load(Ordering::SeqCst);
        let refresh = {
            let mut st = lock(&self.state);
            let before = st.apple.activity();
            change(&mut st.apple);
            if st.apple.activity() == before {
                return;
            }
            st.refresh_effective(&self.env.priors)
        };
        self.apple_wake.notify_all();
        self.after_refresh(epoch, refresh);
        self.sync_apple_stage(epoch);
    }

    /// Records what `provider`'s advisor said about its availability, and brings every photo in
    /// step when that changes what acts.
    fn read_availability(&self, provider: AutoProvider, availability: Availability) {
        let Some(slot) = provider.slot() else {
            return;
        };
        self.change_apple(move |a| a.availability[slot] = Some(availability));
    }

    /// Tells the listeners which photos started or stopped waiting for Apple Auto's answer since
    /// they were last told: the `apple` stage of [`PhotoProgress`] (`docs/19` section 6), started
    /// when a photo waits, done when its answer or failure was stored or Apple Auto stopped acting
    /// on it. Called after every change of an answer or of what Apple Auto does (a result stored,
    /// the preference, the availability, new instructions, Re-run, photos put back). Nothing is sent
    /// by a session without an Apple Auto advisor. The flags are compared and the events sent under
    /// the emit lock, so two calls cannot deliver a photo's changes out of order.
    fn sync_apple_stage(&self, epoch: u64) {
        if self.env.apple_auto.is_none() {
            return;
        }
        let _guard = lock(&self.emit_lock);
        if !self.live(epoch) {
            return;
        }
        let changes: Vec<PhotoProgress> = {
            let mut st = lock(&self.state);
            let now: Vec<bool> = st.photos.iter().map(|p| st.apple_pending(p)).collect();
            st.photos
                .iter_mut()
                .zip(now)
                .filter(|(p, pending)| p.apple_pending_sent != *pending)
                .map(|(p, pending)| {
                    p.apple_pending_sent = pending;
                    PhotoProgress {
                        id: p.id,
                        stage: PhotoStage::Apple,
                        done: !pending,
                        error: None,
                    }
                })
                .collect()
        };
        for e in changes {
            self.env.events.send(SessionEvent::PhotoProgress(e));
        }
    }

    /// Whether the run was halted ([`ProviderAdvisors::halt`]: the app is quitting, `ym` got Ctrl-C):
    /// nothing is asked or probed from then on.
    fn auto_halted(&self) -> bool {
        self.env
            .apple_auto
            .as_ref()
            .is_some_and(|a| a.advisors.is_halted())
    }

    /// Whether the session is ending: halted, or being dropped. A request that fails now was cancelled
    /// by that and stores nothing (`docs/01`: "a cancelled request stores nothing").
    fn auto_stopping(&self) -> bool {
        self.shutdown.load(Ordering::SeqCst) || self.auto_halted()
    }

    /// The body of an Auto worker (see the module documentation). A request is panic-safe as a
    /// whole: a panic anywhere in it (the advisor, the picture, storing the result, refreshing the
    /// served estimates, the event sink) fails that photo with kind `other` and the worker goes on
    /// with the next ([`Inner::apple_recover`]). Should the worker end in a panic outside a
    /// request (choosing the next photo), its guard turns the Auto providers off for the session
    /// ([`Inner::apple_worker_gone`]), so neither an export nor `wait_idle` waits for it. `asking`
    /// is true while the worker is inside a request (the session's drop does not wait for it then).
    fn apple_worker(self: &Arc<Self>, asking: &AtomicBool) {
        let Some(apple) = self.env.apple_auto.clone() else {
            return;
        };
        let _guard = WorkerGuard(self);
        while let Some(task) = self.next_apple_request() {
            let request = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                asking.store(true, Ordering::SeqCst);
                let outcome = self.apple_request(&apple, &task);
                asking.store(false, Ordering::SeqCst);
                self.apple_store(&task, outcome);
            }));
            if let Err(payload) = request {
                asking.store(false, Ordering::SeqCst);
                self.apple_recover(&task, panic_message(payload.as_ref()));
            }
        }
    }

    /// Waits for the photo a worker asks about next and marks it in flight; `None` when the
    /// session is shutting down.
    fn next_apple_request(&self) -> Option<AppleTask> {
        let mut st = lock(&self.state);
        loop {
            if self.shutdown.load(Ordering::SeqCst) {
                return None;
            }
            if !self.auto_halted()
                && let Some(i) = st.next_apple_task()
            {
                let provider = st.apple.chosen();
                let advisor = self
                    .env
                    .apple_auto
                    .as_ref()
                    .and_then(|a| a.advisors.get(provider))
                    .cloned();
                if let Some(advisor) = advisor {
                    let p = &mut st.photos[i];
                    let picture = match std::mem::take(&mut p.apple_picture) {
                        PictureSlot::Ready(picture) => Some(picture),
                        PictureSlot::Empty | PictureSlot::Rendering => None,
                    };
                    let task = AppleTask {
                        epoch: self.epoch.load(Ordering::SeqCst),
                        id: p.id,
                        incarnation: p.incarnation,
                        generation: p.own_gen,
                        picture,
                        camera: p.camera.clone(),
                        profile: p.profile.clone(),
                        own: p.own.clone(),
                        instructions: Arc::from(effective_instructions(&st.apple.instructions)),
                        instructions_gen: st.apple.instructions_gen,
                        provider,
                        advisor,
                    };
                    st.apple.in_flight.push((task.id, provider));
                    return Some(task);
                }
            }
            st = self
                .apple_wake
                .wait(st)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// A request panicked: the photo is failed with kind `other` and the panic's message (unless
    /// the session closed, Re-run replaced its estimates or the provider is not available, when it
    /// is left to be asked again), so it uses the rule and an export of it does not wait; the served
    /// estimates are rebuilt and the viewers told as for any result. Every step is guarded, so a
    /// panic that comes back here cannot stop the worker: the request ends and whoever waits is
    /// woken whatever happens.
    fn apple_recover(&self, task: &AppleTask, message: String) {
        tracing::error!(photo = task.id.0, %message, "an Auto request stopped unexpectedly; the photo uses Default Auto");
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let refresh = {
                let mut st = lock(&self.state);
                let slot = task.provider.slot();
                let info = match slot.and_then(|s| st.apple.availability[s].as_ref()) {
                    Some(Availability::Available(info)) => {
                        Some(info.clone().with_instructions(&task.instructions))
                    }
                    _ => None,
                };
                let i = st
                    .index
                    .get(&task.id)
                    .copied()
                    .filter(|&i| st.photos[i].incarnation == task.incarnation)
                    .filter(|&i| st.photos[i].own_gen == task.generation)
                    .filter(|_| st.apple.instructions_gen == task.instructions_gen);
                match (info, i, slot) {
                    (Some(info), Some(i), Some(slot)) if self.live(task.epoch) => {
                        let p = &mut st.photos[i];
                        p.apple_results[slot] = Some(AppleAuto::Failed {
                            kind: FailureKind::Other,
                            message,
                            info,
                        });
                        p.apple_picture = PictureSlot::Empty;
                        st.apple.urgent.retain(|id| *id != task.id);
                        Some(st.refresh_effective(&self.env.priors))
                    }
                    _ => None,
                }
            };
            if let Some(refresh) = refresh {
                self.after_refresh(task.epoch, refresh);
            }
        }));
        {
            let mut st = lock(&self.state);
            st.apple
                .in_flight
                .retain(|r| *r != (task.id, task.provider));
        }
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.sync_apple_stage(task.epoch);
        }));
        self.apple_wake.notify_all();
    }

    /// An Auto worker is gone: its thread could not be started, or it ended in a panic outside a
    /// request. The Auto providers are then off for the session, as without advisors (no
    /// availability, nothing asked, every photo the rule), so nothing waits for a worker that
    /// will not come. Guarded: called while a panic unwinds, it must not panic again.
    fn apple_worker_gone(&self) {
        tracing::error!("an Auto worker stopped; the Auto providers are off for this session");
        lock(&self.state).apple.in_flight.clear();
        let off = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.change_apple(|a| a.has_advisors = false);
        }));
        if off.is_err() {
            lock(&self.state).apple.has_advisors = false;
        }
        self.apple_wake.notify_all();
    }

    /// One request: the picture (rendered now when the development job did not leave one), the
    /// availability, then the advisor, tried again [`RETRIES`] times after a wait for the failures
    /// macOS asks to wait after (Apple Intelligence only, [`FailureKind::retried`]). `None` when the
    /// request was abandoned (the session closed, the instructions changed, a cancel overlapped a
    /// request that failed, or the provider stopped being available before the call or turned out
    /// not to be signed in).
    fn apple_request(&self, apple: &AppleAutoEnv, task: &AppleTask) -> Option<AppleAuto> {
        let info = match task.advisor.availability() {
            Availability::Available(info) => info.with_instructions(&task.instructions),
            unavailable @ Availability::Unavailable(_) => {
                // Read before the call: the photo is not failed, it waits for the provider to be back.
                self.read_availability(task.provider, unavailable);
                return None;
            }
        };
        let failed = |message: String| AppleAuto::Failed {
            kind: FailureKind::Other,
            message,
            info: info.clone(),
        };
        let picture = match &task.picture {
            Some(picture) => Arc::clone(picture),
            None => match self.render_picture(apple, task) {
                Ok(picture) => Arc::new(picture),
                Err(None) => return None,
                Err(Some(message)) => return Some(failed(message)),
            },
        };
        let mut retries = 0;
        loop {
            // A photo that was removed while the request waited (to be rendered, between two tries) is not asked about.
            // Nor is any, once the run is ending: the request would only be cancelled. Nor with instructions that
            // have changed meanwhile: it would cost the person's quota and its answer would be dropped.
            let wanted = self.live(task.epoch) && !self.auto_stopping() && {
                let st = lock(&self.state);
                st.apple.instructions_gen == task.instructions_gen
                    && st.has_photo(task.id, Some(task.incarnation))
            };
            if !wanted {
                return None;
            }
            self.apple_asks.fetch_add(1, Ordering::SeqCst);
            let mark = apple.advisors.cancel_mark();
            let answer = catch_panic(|| {
                task.advisor
                    .ask(&picture, &task.instructions)
                    .and_then(AdvisorAnswer::checked)
                    .map_err(|e: AdvisorError| AnswerError::Advisor((e.kind, e.message)))
            });
            // A request that failed while the run is ending, or while a cancel may have reached it,
            // was not refused by the provider: it stores nothing, not even "the request was
            // cancelled" as the photo's failure (`docs/01`), and is not retried as it is. A cancel
            // for new instructions or a closed session can stop a request made just after the
            // change, so that photo stays unasked and is asked again.
            if answer.is_err() && (self.auto_stopping() || apple.advisors.cancelled_since(mark)) {
                return None;
            }
            match answer {
                Ok(answer) => {
                    // A program says which model answered; that is the photo's `info.model`.
                    let info = match &answer.served_model {
                        Some(model) => info.clone().with_model(model),
                        None => info.clone(),
                    };
                    return Some(AppleAuto::Answered { answer, info });
                }
                Err(AnswerError::Advisor((kind, _)))
                    if kind.retried(task.provider) && retries < RETRIES =>
                {
                    retries += 1;
                    if !self.apple_pause(task.epoch, apple.retry_pause) {
                        return None;
                    }
                }
                Err(AnswerError::Advisor((FailureKind::NotSignedIn, message))) => {
                    // One sign-out must not fail every photo of a batch (`docs/22` D10): when the
                    // provider is found unavailable on the re-read, the photo waits.
                    match task.advisor.availability() {
                        unavailable @ Availability::Unavailable(_) => {
                            self.read_availability(task.provider, unavailable);
                            return None;
                        }
                        Availability::Available(_) => {
                            return Some(AppleAuto::Failed {
                                kind: FailureKind::NotSignedIn,
                                message,
                                info,
                            });
                        }
                    }
                }
                Err(AnswerError::Advisor((kind, message))) => {
                    return Some(AppleAuto::Failed {
                        kind,
                        message,
                        info,
                    });
                }
                Err(AnswerError::Panicked(message)) => return Some(failed(message)),
            }
        }
    }

    /// Renders the picture of a photo whose development job left none: from the file again (or the
    /// mosaic cache). `Err(None)` when the photo is gone, `Err(Some(reason))` when it cannot be
    /// rendered.
    fn render_picture(
        &self,
        apple: &AppleAutoEnv,
        task: &AppleTask,
    ) -> Result<AdvisorPicture, Option<String>> {
        let (Some(camera), Some(profile), Some(own)) = (&task.camera, &task.profile, &task.own)
        else {
            return Err(None);
        };
        let raw = match self.raw_image(task.id) {
            Ok(raw) => raw,
            Err(SessionError::UnknownPhoto(_)) => return Err(None),
            Err(e) => return Err(Some(e.to_string())),
        };
        let cancelled = || !self.live(task.epoch);
        catch_panic(|| {
            apple.pictures.render(&PictureInput {
                id: task.id,
                raw: &raw,
                camera,
                profile,
                estimates: own,
                cancelled: &cancelled,
            })
        })
        .map_err(|e| self.live(task.epoch).then_some(e))
    }

    /// Waits `pause` between two tries of a request; false when the session closed or is shutting
    /// down meanwhile.
    fn apple_pause(&self, epoch: u64, pause: Duration) -> bool {
        let deadline = Instant::now() + pause;
        let mut st = lock(&self.state);
        loop {
            if !self.live(epoch) {
                return false;
            }
            let now = Instant::now();
            if now >= deadline {
                return true;
            }
            st = self
                .apple_wake
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// Keeps what a request came to and serves it: the photo's result is stored under the provider
    /// that was asked (unless the session closed or Re-run replaced the estimates meanwhile), its
    /// picture dropped, the served estimates rebuilt, the viewers told and the workers woken for the
    /// next photo.
    fn apple_store(&self, task: &AppleTask, outcome: Option<AppleAuto>) {
        let refresh = {
            let mut st = lock(&self.state);
            let stored = outcome.and_then(|outcome| {
                if !self.live(task.epoch) {
                    return None;
                }
                let slot = task.provider.slot()?;
                // A photo that was removed meanwhile has no place to put the answer (and one that was put back
                // since is a new incarnation: it is asked again, unless it came back with an answer).
                let i = *st.index.get(&task.id)?;
                if st.photos[i].incarnation != task.incarnation {
                    return None;
                }
                // Re-run replaced the estimates, or the instructions changed, meanwhile: the photo
                // is asked again.
                if st.photos[i].own_gen != task.generation
                    || st.apple.instructions_gen != task.instructions_gen
                {
                    return None;
                }
                let p = &mut st.photos[i];
                p.apple_results[slot] = Some(outcome);
                p.apple_picture = PictureSlot::Empty;
                st.apple.urgent.retain(|id| *id != task.id);
                Some(())
            });
            stored.map(|()| st.refresh_effective(&self.env.priors))
        };
        if let Some(refresh) = refresh {
            self.after_refresh(task.epoch, refresh);
        }
        // The request ends only now, after the thumbnails it calls for are queued: whoever waits for
        // the session to be idle never sees the gap between the two.
        {
            let mut st = lock(&self.state);
            st.apple
                .in_flight
                .retain(|r| *r != (task.id, task.provider));
        }
        self.sync_apple_stage(task.epoch);
        self.apple_wake.notify_all();
    }

    /// Renders a photo's thumbnail again with its estimates now (Apple Auto moved its values).
    fn refresh_thumbnail(&self, job: &Job) {
        let (epoch, id) = (job.epoch, job.photo);
        let Some(renderer) = &self.env.thumbnails else {
            return;
        };
        let snapshot = {
            let st = lock(&self.state);
            st.photo(id).and_then(|p| {
                if p.summary.status != PhotoStatus::Ready || p.incarnation != job.incarnation {
                    return None;
                }
                Some((
                    p.camera.clone()?,
                    p.profile.clone()?,
                    p.effective.clone()?,
                    p.settings.clone(),
                ))
            })
        };
        let Some((camera, profile, estimates, settings)) = snapshot else {
            return;
        };
        let Ok(raw) = self.raw_image(id) else {
            return;
        };
        let cancelled = || !self.live(epoch);
        match renderer.render(&ThumbnailInput {
            id,
            raw: &raw,
            camera: &camera,
            profile: &profile,
            estimates: &estimates,
            settings: &settings,
            cancelled: &cancelled,
        }) {
            Ok(png_bytes) => {
                self.emit_photo(
                    epoch,
                    id,
                    Some(job.incarnation),
                    SessionEvent::ThumbnailReady(ThumbnailReady { id, png_bytes }),
                );
            }
            Err(reason) => {
                tracing::debug!(photo = id.0, %reason, "a thumbnail could not be rendered again");
            }
        }
    }
}

/// An Auto worker's guard: dropped while the worker's thread unwinds from a panic outside a
/// request, it turns the Auto providers off for the session ([`Inner::apple_worker_gone`]).
struct WorkerGuard<'a>(&'a Inner);

impl Drop for WorkerGuard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.apple_worker_gone();
        }
    }
}

/// A request of the Apple Auto worker: the photo, the estimates it is about and what its picture
/// is made from.
struct AppleTask {
    epoch: u64,
    id: PhotoId,
    /// The photo's [`Photo::incarnation`] when the request was made: the answer for a photo that was removed
    /// ([`Session::remove`]) while the model worked, and maybe put back since, is dropped.
    incarnation: u32,
    /// `own_gen` when the request was made: an answer to estimates that Re-run replaced is dropped.
    generation: u64,
    picture: Option<Arc<AdvisorPicture>>,
    camera: Option<PhotoCamera>,
    profile: Option<Arc<Profile>>,
    own: Option<Arc<AutoEstimates>>,
    /// The text the model reads ([`effective_instructions`]).
    instructions: Arc<str>,
    /// `instructions_gen` when the request was made: an answer to older instructions is dropped.
    instructions_gen: u64,
    /// The provider asked: the answer is kept under it, whatever is chosen when it arrives.
    provider: AutoProvider,
    /// The advisor of `provider`.
    advisor: Arc<dyn AutoAdvisor>,
}

/// The development job's hold on a photo's picture slot ([`PictureSlot::Rendering`]). Finished with
/// the picture, or dropped (an early return, a panic), it fills or empties the slot and wakes the
/// worker, so the photo is never left waiting for a picture that will not come.
struct PictureClaim<'a> {
    inner: &'a Inner,
    id: PhotoId,
    generation: u64,
    done: bool,
}

impl PictureClaim<'_> {
    fn finish(&mut self, picture: Option<AdvisorPicture>) {
        if std::mem::replace(&mut self.done, true) {
            return;
        }
        {
            let mut st = lock(&self.inner.state);
            let chosen = st.apple.chosen();
            if let Some(&i) = st.index.get(&self.id) {
                let p = &mut st.photos[i];
                if p.own_gen == self.generation && matches!(p.apple_picture, PictureSlot::Rendering)
                {
                    p.apple_picture = match picture {
                        Some(picture) if p.apple_result(chosen).is_none() => {
                            PictureSlot::Ready(Arc::new(picture))
                        }
                        _ => PictureSlot::Empty,
                    };
                }
            }
        }
        self.inner.apple_wake.notify_all();
    }
}

impl Drop for PictureClaim<'_> {
    fn drop(&mut self) {
        self.finish(None);
    }
}

/// Why an answer did not come.
enum AnswerError {
    /// The advisor said why.
    Advisor((FailureKind, String)),
    /// The advisor's call panicked.
    Panicked(String),
}

/// Runs `f`, turning a panic into an error with its message, so that a misbehaving advisor or
/// picture renderer fails one photo instead of the worker.
fn catch_panic<T, E: From<String>>(f: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(result) => result,
        Err(payload) => Err(E::from(panic_message(payload.as_ref()))),
    }
}

/// What a caught panic says, as a failure's message: `it stopped unexpectedly (<the panic's text>)`.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    let message = payload
        .downcast_ref::<&str>()
        .map(|m| (*m).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_default();
    format!("it stopped unexpectedly ({message})")
}

impl From<String> for AnswerError {
    fn from(message: String) -> Self {
        Self::Panicked(message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    fn refused(code: i32) -> std::io::Error {
        std::io::Error::from_raw_os_error(code)
    }

    /// A lister that fails for the folders named `bad` with `error` and lists the real ones.
    fn failing<'a>(
        bad: &'a [PathBuf],
        error: impl Fn() -> std::io::Error + 'a,
    ) -> impl Fn(&Path) -> std::io::Result<Vec<PathBuf>> + 'a {
        move |dir| {
            if bad.iter().any(|b| b == dir) {
                Err(error())
            } else {
                list_dir(dir)
            }
        }
    }

    #[test]
    fn a_paused_gate_leaves_prefetches_and_thumbnail_refreshes_in_the_queue_and_developments_go_on()
    {
        // Decided by the queue alone (no thread, no clock): `take_job` is what a worker asks.
        let gate = Arc::new(crate::scheduler::BackgroundGate::new());
        let env = SessionEnv::load(&find_data_dir().expect("data"))
            .expect("env")
            .with_decode_threads(1)
            .with_background_gate(Arc::clone(&gate));
        let session = Session::new(env);
        let job = |n: u32, kind: JobKind| Job {
            epoch: 1,
            photo: PhotoId(n),
            kind,
            incarnation: 0,
        };
        let queue = || Queue {
            jobs: VecDeque::from([
                job(1, JobKind::Prefetch),
                job(2, JobKind::Thumbnail),
                job(3, JobKind::Develop),
                job(4, JobKind::Prefetch),
            ]),
            running: 0,
            shutdown: false,
        };
        let taken = |q: &mut Queue| session.inner.take_job(q).map(|j| (j.photo.0, j.kind));

        // Open: every job runs, developments first.
        let mut q = queue();
        assert_eq!(taken(&mut q), Some((3, JobKind::Develop)));
        assert_eq!(taken(&mut q), Some((1, JobKind::Prefetch)));

        // Paused: only the development is taken; the others stay queued, in order.
        assert!(gate.set_paused(true));
        let mut q = queue();
        assert_eq!(taken(&mut q), Some((3, JobKind::Develop)));
        assert_eq!(taken(&mut q), None, "nothing else runs while it is paused");
        assert_eq!(q.jobs.len(), 3, "and nothing was dropped");

        // Open again: the queued jobs run, the first queued first.
        assert!(gate.set_paused(false));
        assert_eq!(taken(&mut q), Some((1, JobKind::Prefetch)));
        assert_eq!(taken(&mut q), Some((2, JobKind::Thumbnail)));
        assert_eq!(taken(&mut q), Some((4, JobKind::Prefetch)));
        assert_eq!(taken(&mut q), None);
    }

    #[test]
    fn a_folder_walk_and_a_named_file_accept_dng_in_any_case() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["a.dng", "B.DNG", "c.ARW", "d.sr2", "e.txt"] {
            std::fs::write(dir.path().join(name), b"x").unwrap();
        }
        let walked = collect_with(&[dir.path().to_path_buf()], false, &list_dir);
        let mut names: Vec<_> = walked
            .files
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["B.DNG", "a.dng", "c.ARW"]);
        let named = collect_with(&[dir.path().join("a.dng")], false, &list_dir);
        assert_eq!(named.files, [dir.path().join("a.dng")]);
        let other = collect_with(&[dir.path().join("d.sr2")], false, &list_dir);
        assert!(other.files.is_empty());
    }

    #[test]
    fn a_folder_that_cannot_be_listed_is_unreadable_and_not_empty() {
        let dir = tempfile::tempdir().unwrap();
        let locked = dir.path().join("Locked");
        let open = dir.path().join("Open");
        std::fs::create_dir_all(&locked).unwrap();
        std::fs::create_dir_all(&open).unwrap();
        std::fs::write(open.join("a.ARW"), b"x").unwrap();
        let bad = [locked.clone()];
        let list = failing(&bad, || refused(13));
        let got = collect_with(&[locked.clone(), open.clone()], false, &list);
        assert_eq!(got.unreadable, std::slice::from_ref(&locked));
        assert!(
            !got.unreadable_privacy_block,
            "EACCES is not the privacy block"
        );
        assert_eq!(got.files, [open.join("a.ARW")]);
        // Nothing read: the message is the folder's.
        let got = collect_with(std::slice::from_ref(&locked), false, &list);
        let outcome = OpenOutcome {
            unreadable: got.unreadable,
            ..OpenOutcome::default()
        };
        assert_eq!(
            outcome.message().as_deref(),
            Some(
                "Yellowmoon can't read the folder Locked. Check that it is still there and that you may open it, then try again."
            )
        );
        // A folder that was read and held no ARW file keeps the old sentence.
        let empty = OpenOutcome::default();
        assert_eq!(empty.message().as_deref(), Some(NO_ARW_MESSAGE));
    }

    #[test]
    fn a_subfolder_that_cannot_be_listed_is_named_when_walking_deep() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        let bad = [sub.clone()];
        let list = failing(&bad, || refused(1));
        let deep = collect_with(&[dir.path().to_path_buf()], true, &list);
        assert_eq!(deep.unreadable, [sub]);
        assert!(deep.unreadable_privacy_block == cfg!(unix));
        let flat = collect_with(&[dir.path().to_path_buf()], false, &list);
        assert!(
            flat.unreadable.is_empty(),
            "one level: the subfolder is not entered"
        );
    }

    #[test]
    fn the_message_names_the_first_folder_and_counts_the_rest() {
        let f = |n: &[&str]| n.iter().map(PathBuf::from).collect::<Vec<_>>();
        assert_eq!(unreadable_message(&[], false), None);
        let one = unreadable_message(&f(&["/a/Card"]), false).unwrap();
        assert!(
            one.starts_with("Yellowmoon can't read the folder Card. "),
            "{one}"
        );
        assert!(!one.contains("more folder"));
        let two = unreadable_message(&f(&["/a/Card", "/b/X"]), false).unwrap();
        assert!(two.ends_with(" …and 1 more folder."), "{two}");
        let three = unreadable_message(&f(&["/a/Card", "/b/X", "/c/Y"]), false).unwrap();
        assert!(three.ends_with(" …and 2 more folders."), "{three}");
        let privacy = unreadable_message(&f(&["/a/Desktop"]), true).unwrap();
        assert_eq!(
            privacy,
            "Yellowmoon can't read the folder Desktop. Allow access in System Settings, under Privacy & Security › Files and Folders (or Full Disk Access), then try again."
        );
    }

    /// Runs `work` for `key` the way `Inner::raw_image` does: lead it, or wait for the leader's
    /// result and lead again if the leader failed.
    fn run(
        flights: &SingleFlight<u32, Arc<String>>,
        key: u32,
        work: impl Fn() -> Option<Arc<String>>,
    ) -> Option<Arc<String>> {
        loop {
            match flights.join(key) {
                Role::Wait(flight) => match flight.wait() {
                    Some(value) => return Some(value),
                    None => continue,
                },
                Role::Lead(lead) => {
                    let value = work();
                    lead.finish(value.clone());
                    return value;
                }
            }
        }
    }

    #[test]
    fn callers_of_one_key_share_the_result_of_one_run() {
        // The leader takes a while, so that every other caller arrives while it runs.
        let flights = Arc::new(SingleFlight::new());
        let runs = Arc::new(AtomicU64::new(0));
        let barrier = Arc::new(Barrier::new(8));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let (flights, runs, barrier) = (
                    Arc::clone(&flights),
                    Arc::clone(&runs),
                    Arc::clone(&barrier),
                );
                std::thread::spawn(move || {
                    barrier.wait();
                    run(&flights, 7, || {
                        runs.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(400));
                        Some(Arc::new("decoded".to_owned()))
                    })
                })
            })
            .collect();
        let results: Vec<Arc<String>> = threads
            .into_iter()
            .map(|t| t.join().expect("thread").expect("a result"))
            .collect();
        assert_eq!(runs.load(Ordering::SeqCst), 1, "one run for eight callers");
        assert!(results.iter().all(|r| Arc::ptr_eq(r, &results[0])));
        // The run is over: the next caller starts a new one, and another key is independent.
        run(&flights, 7, || {
            runs.fetch_add(1, Ordering::SeqCst);
            Some(Arc::new("again".to_owned()))
        });
        assert_eq!(runs.load(Ordering::SeqCst), 2);
        assert!(
            lock(&flights.flights).is_empty(),
            "nothing is left in flight"
        );
    }

    #[test]
    fn a_leader_that_fails_or_panics_does_not_leave_the_others_waiting() {
        let flights = Arc::new(SingleFlight::<u32, Arc<String>>::new());
        // A failure: the waiter leads its own run, which succeeds.
        let Role::Lead(lead) = flights.join(1) else {
            panic!("the first caller leads");
        };
        let waiter = {
            let flights = Arc::clone(&flights);
            std::thread::spawn(move || run(&flights, 1, || Some(Arc::new("mine".to_owned()))))
        };
        std::thread::sleep(Duration::from_millis(100));
        lead.finish(None);
        assert_eq!(
            waiter
                .join()
                .expect("thread")
                .as_deref()
                .map(String::as_str),
            Some("mine")
        );

        // A panic: the lead is dropped while unwinding and ends the run as failed.
        let panicked = {
            let flights = Arc::clone(&flights);
            std::thread::spawn(move || {
                let Role::Lead(_lead) = flights.join(2) else {
                    panic!("the first caller leads");
                };
                panic!("the decode panicked");
            })
        };
        assert!(panicked.join().is_err());
        let value = run(&flights, 2, || Some(Arc::new("after".to_owned())));
        assert_eq!(value.as_deref().map(String::as_str), Some("after"));
        assert!(lock(&flights.flights).is_empty());
    }
}

#[cfg(test)]
mod removal_tests {
    //! The estimates a burst shares, after a frame leaves it and when it comes back. A synthetic Sony frame never makes
    //! the highlight guard lower its exposure, so the frames of a burst all have the camera's gain and share it whatever
    //! leaves; here the frames' own exposures are set to different numbers (as the guard would make them) to see the
    //! median follow the set of photos.

    use super::*;
    use ym_raw::testgen::ArwBuilder;

    fn write_frame(dir: &Path, name: &str, second: u32) {
        let (w, h) = (128u32, 96u32);
        ArwBuilder::new("ILCE-7RM4", w, h)
            .black([512; 4])
            .white([16300; 3])
            .wb(Some([2048, 1024, 1024, 1536]))
            .exposure_comp(0, 10)
            .iso(400)
            .capture_time(&format!("2026:10:04 12:03:{second:02}"), "00", None)
            .write_to(&dir.join(name), &vec![4000u16; (w * h) as usize])
            .expect("write a synthetic ARW");
    }

    /// Gives the photos (in filmstrip order) these exposures as their own, and shares them again.
    fn set_own_evs(session: &Session, evs: &[f64]) {
        let mut st = lock(&session.inner.state);
        for (i, ev) in evs.iter().enumerate() {
            let mut own = (**st.photos[i].own.as_ref().expect("estimated")).clone();
            own.exposure.own_ev = *ev;
            own.exposure.ev = *ev;
            own.color.ev_auto = *ev;
            st.photos[i].own = Some(Arc::new(own));
            st.photos[i].own_gen += 1;
        }
        st.refresh_effective(&session.inner.env.priors);
    }

    #[test]
    fn a_burst_shares_the_median_of_the_frames_that_are_left_and_gets_the_old_one_back_with_undo() {
        let dir = tempfile::tempdir().expect("dir");
        // Five frames a second apart: one burst.
        for i in 0..5 {
            write_frame(dir.path(), &format!("f{i}.ARW"), 10 + i);
        }
        let (sink, rx) = EventSink::channel();
        let env = SessionEnv::load(&find_data_dir().expect("data"))
            .expect("env")
            .with_decode_threads(2)
            .with_events(sink);
        let session = Session::new(env);
        session.open(&[dir.path().to_path_buf()], OpenOptions::default());
        assert!(session.wait_idle(Duration::from_secs(60)));
        let ids = session.photo_ids();
        assert_eq!(ids.len(), 5);

        // Own exposures 0, 1, 2, 3 and 10 stops: the burst median is 2.
        let evs = [0.0, 1.0, 2.0, 3.0, 10.0];
        set_own_evs(&session, &evs);
        let shared = |id: PhotoId| session.estimates(id).expect("estimates").exposure.ev;
        let own = |id: PhotoId| session.estimates(id).expect("estimates").exposure.own_ev;
        for id in &ids {
            assert_eq!(shared(*id), 2.0, "{id}");
        }
        let _ = rx.try_iter().count();

        // The two darkest frames leave: the median of 2, 3 and 10 is 3.
        let out = session.remove(&[ids[0], ids[1]]);
        assert_eq!(out.removed, vec![ids[0], ids[1]]);
        for id in &ids[2..] {
            assert_eq!(shared(*id), 3.0, "{id}");
        }
        assert_eq!(own(ids[4]), 10.0, "a frame keeps its own exposure");
        // The three frames that stayed are told, and nobody else is.
        assert_eq!(out.estimates_changed, vec![ids[2], ids[3], ids[4]]);
        let told: Vec<PhotoId> = rx
            .try_iter()
            .filter_map(|e| match e {
                SessionEvent::EstimatesChanged { id } => Some(id),
                _ => None,
            })
            .collect();
        assert_eq!(told, out.estimates_changed);
        // What the render reads carries the shared value.
        let est = session.estimates(ids[2]).expect("estimates");
        assert_eq!(est.color.ev_auto, 3.0);

        // A burst with one frame left is that frame's own exposure.
        let out = session.remove(&[ids[2], ids[3]]);
        assert_eq!(out.estimates_changed, vec![ids[4]]);
        assert_eq!(shared(ids[4]), 10.0);

        // Undo brings the frames back, and the median with them: the photo that stayed is told once more.
        let _ = rx.try_iter().count();
        let back = session.restore_removed();
        assert_eq!(back.restored, vec![ids[2], ids[3]]);
        assert_eq!(back.estimates_changed, vec![ids[4]]);
        assert_eq!(shared(ids[4]), 3.0);
        assert_eq!(shared(ids[2]), 3.0);
        // The restored frames are in the burst again; none of them is "told" about its own return.
        let told: Vec<PhotoId> = rx
            .try_iter()
            .filter_map(|e| match e {
                SessionEvent::EstimatesChanged { id } => Some(id),
                _ => None,
            })
            .collect();
        assert_eq!(told, vec![ids[4]]);
    }

    #[test]
    fn the_burst_of_two_frames_that_lost_one_is_alone_and_the_other_burst_is_not_told() {
        let dir = tempfile::tempdir().expect("dir");
        // A burst of three, and a lone frame half a minute later.
        for (name, second) in [("a.ARW", 10), ("b.ARW", 11), ("c.ARW", 12), ("z.ARW", 50)] {
            write_frame(dir.path(), name, second);
        }
        let env = SessionEnv::load(&find_data_dir().expect("data"))
            .expect("env")
            .with_decode_threads(1);
        let session = Session::new(env);
        session.open(&[dir.path().to_path_buf()], OpenOptions::default());
        assert!(session.wait_idle(Duration::from_secs(60)));
        let ids = session.photo_ids();
        set_own_evs(&session, &[0.0, 4.0, 8.0, 1.0]);
        let shared = |id: PhotoId| session.estimates(id).expect("estimates").exposure.ev;
        assert_eq!([shared(ids[0]), shared(ids[3])], [4.0, 1.0]);
        // The lone frame leaves: the burst is as it was and nobody is told.
        let out = session.remove(&[ids[3]]);
        assert!(out.estimates_changed.is_empty(), "{out:?}");
        assert_eq!(shared(ids[0]), 4.0);
        // A frame of the burst leaves: the two left share their median.
        let out = session.remove(&[ids[0]]);
        assert_eq!(out.estimates_changed, vec![ids[1], ids[2]]);
        assert_eq!(shared(ids[1]), 6.0);
    }
}
