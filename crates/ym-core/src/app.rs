//! [`Core`]: the session, the renderer, the look library, the preferences and the export queue wired
//! together, with one method per IPC command of `docs/01-architecture.md`.
//!
//! The Tauri application builds one [`Core`] at start and forwards each command to it; the CLI builds
//! one per run. What the parts need from each other is settled here once:
//!
//! * the **renderer** reads looks through the look library (the display rendering is always
//!   Yellowmoon's own: there is no choice of it);
//! * new photos get the **default look** from the preferences (or Neutral when that look is gone);
//! * a change of the default look or the look list reaches the session, and then the application's
//!   `looks_changed` listener;
//! * an **export** snapshots the photos and the preference "Remove location from exports" when it is
//!   queued, and runs through `export_photo`, the function the CLI calls too;
//! * **Auto providers** (`docs/19`, `docs/22`): Apple Intelligence, Claude Code and Antigravity act
//!   when the caller gives advisors ([`CoreOptions::advisors`]: the app and `ym` give
//!   `ym_apple::system_advisor()` and `ym_agents::system_advisors()`, every other caller none), the
//!   chosen provider (the preference, or the run's choice, [`CoreOptions::auto_choice`],
//!   [`Core::set_auto_choice`]) is available, and for a cloud provider its consent is saved or the
//!   run named it; the availability is read again when a session opens, when the status is asked
//!   ([`Core::auto_status`]), when an advisor says it changed ([`Core::on_auto_changed`]), when
//!   the preferences change and before each export.
//!
//! Nothing here persists anything but the preferences and the looks (`docs/01` section
//! Persistence).
//!
//! The graphics device is opened in [`gpu`] and nowhere else: [`gpu::open_gpu`] turns a
//! [`gpu::GpuPolicy`] into a [`gpu::GpuSlot`], and [`Core::attach_gpu`] gives the slot to the
//! renderer.

pub mod gpu;
pub mod metal;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::time::Duration;

use crate::album::{Album, AlbumError, AlbumOutcome, AlbumState, write_album};
use crate::apple_auto::{Availability, UnavailableReason, check_instructions};
use crate::auto_provider::{AutoChoice, AutoStatus, ProviderAdvisors};

use ym_color::look::LookInput;
use ym_lens::{LensInfo, LensLibrary};
use ym_looks::import::Progress;
use ym_looks::library::LookId;

use crate::cli_preview::{CliPreview, cli_preview};
use crate::data_dir::{DataDirError, find_data_dir};
use crate::export::ExportContext;
use crate::export_queue::{
    ExportEstimate, ExportJob, ExportJobId, ExportQueue, ExportSink, JobSummary, QueueError,
};
use crate::looks::{ImportRequest, LookEntry, LookService, LooksError, LooksImportResult};
use crate::pipeline::{
    AdvisorPictures, PhotoSource, RenderError, RenderOptions, Renderer, Unloadable,
};
use crate::preferences::{
    LastUsedFolders, Preferences, PreferencesError, PreferencesPatch, PreferencesStore,
    own_instructions,
};
use crate::presets::{
    ImportOutcome, PresetApplyReport, PresetEntry, PresetError, PresetGroup, PresetInspect,
    PresetList, PresetService, PresetSource,
};
use crate::scheduler::{JobHandle, Priority};
use crate::session::{
    AppleAutoEnv, ApplyScope, EventSink, OpenOptions, PasteReport, PhotoId, PictureRenderer,
    RemoveOutcome, RestoreOutcome, Session, SessionEnv, SessionError, default_decode_threads,
};
use crate::settings::SettingsPatch;

/// How long [`Core::export_start`] waits for a provider that still reads `checking` (`docs/22` section
/// 3.3).
pub const AUTO_SETTLE_BEFORE_EXPORT: Duration = Duration::from_secs(5);

/// How long [`Core::shutdown`] waits for a cancelled export to delete its partial file. A cancel is
/// noticed between render tiles and writer bands (a few tenths of a second at 24 MP); this is the
/// bound for a tile that takes much longer, after which the application quits anyway.
pub const SHUTDOWN_EXPORT_WAIT: Duration = Duration::from_secs(5);

/// Why a command failed. [`CoreError::scope`] is the `AppError.scope` the webview shows it under.
#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    /// The shipped `data/` folder is missing.
    #[error(transparent)]
    Data(#[from] DataDirError),
    /// A session command failed.
    #[error(transparent)]
    Session(#[from] SessionError),
    /// A look command failed.
    #[error(transparent)]
    Looks(#[from] LooksError),
    /// The preferences could not be changed or saved.
    #[error(transparent)]
    Preferences(#[from] PreferencesError),
    /// An export could not be queued.
    #[error(transparent)]
    Export(#[from] QueueError),
    /// The render engine could not start.
    #[error(transparent)]
    Render(#[from] RenderError),
    /// A preset command failed.
    #[error(transparent)]
    Presets(#[from] PresetError),
    /// An album could not be read, saved or opened.
    #[error(transparent)]
    Album(#[from] AlbumError),
}

impl CoreError {
    /// The `ErrorScope` of `src/api/types.ts` this error belongs to.
    #[must_use]
    pub fn scope(&self) -> &'static str {
        match self {
            Self::Data(_) => "app",
            Self::Session(_) => "open",
            Self::Looks(_) => "looks",
            Self::Preferences(_) => "preferences",
            Self::Export(_) => "export",
            // A mask this computer cannot make or cannot find (`docs/23` section 9).
            Self::Render(RenderError::Mask(_)) => "mask",
            Self::Render(_) => "render",
            Self::Presets(_) => "presets",
            Self::Album(_) => "album",
        }
    }
}

/// How a [`Core`] is built.
pub struct CoreOptions {
    /// The shipped `data/` folder ([`find_data_dir`]).
    pub data_root: PathBuf,
    /// The app folder: `preferences.json` and `looks/` live in it
    /// (`ym_looks::library::default_root`; `YELLOWMOON_HOME` replaces it).
    pub app_root: PathBuf,
    /// Where the session's events go (`photo_progress`, `thumbnail_ready`).
    pub session_events: EventSink,
    /// Where the export queue's events go (`export_progress`, busy or idle).
    pub export_events: ExportSink,
    /// The render engine's options (threads, tile sizes, the GPU).
    pub render: RenderOptions,
    /// Threads of the decode pool.
    pub decode_threads: usize,
    /// Forces a camera profile for every photo (the CLI's `--profile`).
    pub forced_profile: Option<String>,
    /// The home folder, for the export fallback `~/Pictures/Yellowmoon export`. `None`: `$HOME`.
    pub home: Option<PathBuf>,
    /// Render a thumbnail for every photo that finishes developing (`thumbnail_ready`). The
    /// application wants them; the CLI does not (it would spend the render worker on pictures
    /// nobody sees, and an export waits for such work).
    pub thumbnails: bool,
    /// What looks at the photos for the Auto providers (`docs/19`, `docs/22`): the app and `ym` give
    /// Apple's `ym_apple::system_advisor()` and the two programs' `ym_agents::system_advisors()`;
    /// every other caller (tests, the golden tool, examples) gives none, which is Yellowmoon's own
    /// Auto and today's bytes everywhere.
    pub advisors: ProviderAdvisors,
    /// How this run chooses its provider: the preference ([`AutoChoice::FromPreference`], the app's
    /// and `ym`'s default) or `ym --auto-provider p` ([`AutoChoice::Provider`]).
    pub auto_choice: AutoChoice,
    /// Instructions for the model for this run instead of the `apple_auto_instructions` preference
    /// (`ym --auto-instructions FILE`, `docs/19` section 8); `None` follows the preference. Checked
    /// by [`Core::open`].
    pub apple_auto_instructions: Option<String>,
    /// What a DNG block mosaic (Quad Bayer and larger) is decoded as: binned to Bayer (the default)
    /// or at full resolution (`ym render --cfa-full`, `docs/38` section 6.4). The app has no control
    /// for it.
    pub block_cfa: ym_raw::layout::BlockCfa,
}

impl CoreOptions {
    /// The options of this machine: the data folder and the app folder as the app and the CLI find
    /// them, no event listeners.
    ///
    /// # Errors
    ///
    /// [`CoreError::Data`] when the `data/` folder is missing, [`CoreError::Looks`] when there is no
    /// home folder for the app folder.
    pub fn from_environment() -> Result<Self, CoreError> {
        let data_root = find_data_dir()?;
        let app_root = ym_looks::library::default_root().map_err(LooksError::from)?;
        Ok(Self::new(data_root, app_root))
    }

    /// Options over the given folders, with no event listeners.
    #[must_use]
    pub fn new(data_root: PathBuf, app_root: PathBuf) -> Self {
        let render = RenderOptions {
            neural: crate::pipeline::NeuralStatus::probe(Some(&data_root)),
            // The app and the CLI keep whole-image levels for the viewer; a render that has no
            // viewer (the CLI's export) never asks for one.
            levels: true,
            ..RenderOptions::default()
        };
        Self {
            data_root,
            app_root,
            session_events: EventSink::none(),
            export_events: ExportSink::none(),
            render,
            decode_threads: default_decode_threads(),
            forced_profile: None,
            home: None,
            thumbnails: true,
            advisors: ProviderAdvisors::default(),
            auto_choice: AutoChoice::FromPreference,
            apple_auto_instructions: None,
            block_cfa: ym_raw::layout::BlockCfa::default(),
        }
    }
}

/// Everything the application and the CLI work with (see the module documentation).
pub struct Core {
    /// The preferences (`preferences.json`).
    pub preferences: Arc<PreferencesStore>,
    /// The look library.
    pub looks: Arc<LookService>,
    /// The presets folder (`docs/30`).
    pub presets: Arc<PresetService>,
    /// The render engine.
    pub renderer: Renderer,
    /// The photos opened in this run.
    pub session: Arc<Session>,
    /// The export queue.
    pub exports: ExportQueue,
    data_root: PathBuf,
    /// The Auto instructions for this run when they override the preference
    /// ([`CoreOptions::apple_auto_instructions`]).
    instructions_override: Option<String>,
    /// The advisors the core was given (the same ones the session asks).
    advisors: ProviderAdvisors,
    /// Who is told when an advisor's availability changed ([`Core::on_auto_changed`]).
    auto_hub: Arc<AutoHub>,
    /// What memory pressure acts on, shared with the poll thread (`crate::memory`).
    memory: Arc<crate::memory::Guard>,
    /// The poll thread, while it runs ([`Core::start_memory_watch`]). Ended first when the core is dropped.
    watch: Mutex<Option<crate::memory::Watch>>,
    /// The references chosen for nodes, held for the session and never saved (`docs/35` section 9).
    pub(crate) references: crate::reference_hold::ReferenceHold,
}

/// What an advisor's change notification does: the session reads the availability again, then the
/// application's callbacks run (`docs/22` section 11.2). It exists before the session does, because
/// the listener is registered first.
#[derive(Default)]
struct AutoHub {
    session: OnceLock<Weak<Session>>,
    callbacks: Mutex<Vec<Arc<dyn Fn() + Send + Sync>>>,
}

impl AutoHub {
    fn callbacks(&self) -> MutexGuard<'_, Vec<Arc<dyn Fn() + Send + Sync>>> {
        self.callbacks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The advisor said its availability changed. Runs on its probe thread: it never blocks, and it
    /// starts no probe (`docs/22` section 3.3: the re-read on a change notification is "no
    /// process"): the session reads what the advisors say and brings the photos in step.
    fn changed(&self) {
        if let Some(session) = self.session.get().and_then(Weak::upgrade) {
            session.read_auto_availability();
        }
        let callbacks: Vec<_> = self.callbacks().clone();
        for callback in callbacks {
            callback();
        }
    }
}

impl std::fmt::Debug for Core {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Core")
            .field("data_root", &self.data_root)
            .finish_non_exhaustive()
    }
}

impl Core {
    /// Builds the core: opens the preferences and the look library, starts the render engine, the
    /// decode pool and the export queue. Nothing is written to disk, and **no Auto program is
    /// started**: the advisors it was given are only read (`docs/22` section 3.3); the chosen one is
    /// checked when photos are opened or an export starts.
    ///
    /// # Errors
    ///
    /// [`CoreError::Session`] when the data folder cannot be read (profiles, noise priors),
    /// [`CoreError::Looks`], [`CoreError::Render`].
    pub fn open(options: CoreOptions) -> Result<Self, CoreError> {
        let instructions_override = match &options.apple_auto_instructions {
            Some(text) => {
                check_instructions(text).map_err(PreferencesError::Invalid)?;
                Some(own_instructions(text))
            }
            None => None,
        };
        let preferences = Arc::new(PreferencesStore::open(&options.app_root));
        let prefs = preferences.get();
        let own = instructions_override
            .clone()
            .unwrap_or(prefs.apple_auto_instructions.clone());
        let looks = Arc::new(LookService::open(
            &options.app_root,
            &options.data_root,
            Arc::clone(&preferences),
        )?);
        // The data folder is read once: the lens library it holds goes to the renderer (which will run
        // the lens, `docs/21`) and stays in the session's environment (which answers `lens_list`).
        let env = SessionEnv::load(&options.data_root)?;
        let mut render = options.render;
        if render.lens.is_none() {
            render.lens = env.lens_library.as_ref().ok().cloned();
        }
        if render.bokeh_model.is_none() {
            render.bokeh_model = env.bokeh_model.as_ref().ok().cloned();
        }
        // SAM 2.1 small for the Object mask: found here (its weights load when a mask first needs them).
        if render.object_model.is_none() {
            render.object_model = crate::pipeline::ObjectModel::probe(&options.data_root);
        }
        // Depth Anything V2-Small for the Depth mask: found here too (its weights load when a mask first needs them).
        // The test hook `YELLOWMOON_TEST_DEPTH=fake` puts a fake model in its place, for `ym` and the app alike.
        if render.depth_model.is_none() {
            render.depth_model =
                if std::env::var(crate::pipeline::DepthModel::TEST_ENV).as_deref() == Ok("fake") {
                    Some(crate::pipeline::DepthModel::fake_default())
                } else {
                    crate::pipeline::DepthModel::probe(&options.data_root)
                };
        }
        // MoGe-2 ViT-S normal for the Relight node: found here too (its weights load when a node first needs them). The test hook
        // `YELLOWMOON_TEST_SURFACE=<scene>` puts an analytic surface in its place, for `ym` and the app alike.
        if render.surface_model.is_none() {
            render.surface_model = crate::pipeline::SurfaceEngine::from_env()
                .or_else(|| crate::pipeline::SurfaceEngine::probe(&options.data_root));
        }
        // The analyser of the Object Removal node: the built-in one, with Big-LaMa for Fill found in the data folder (its weights load
        // when a Fill first needs them). The test hook `YELLOWMOON_TEST_REMOVAL=const:dx,dy` (or `ramp:dx,dy,sx,sy`) puts an analytic
        // field in its place, for `ym` and the app alike.
        if render.removal_analyser.is_none() {
            render.removal_analyser = crate::pipeline::RemovalAnalyser::from_env().or_else(|| {
                Some(crate::pipeline::RemovalAnalyser::built_in_at(
                    &options.data_root,
                ))
            });
        }
        // The scene model of Reference Grade (EoMT small, with MediaPipe's Selfie Multiclass for skin): found here too (its weights
        // load when a node's element grade first needs them). The test hook `YELLOWMOON_TEST_SCENE=fake` puts a fake scene in
        // its place, for `ym` and the app alike.
        if render.scene_model.is_none() {
            render.scene_model =
                if std::env::var(crate::pipeline::SceneModel::TEST_ENV).as_deref() == Ok("fake") {
                    Some(crate::pipeline::SceneModel::fake_default())
                } else {
                    crate::pipeline::SceneModel::probe(&options.data_root)
                };
        }
        // MediaPipe's face models for the Face Refinement node: found here too (their weights load when a node first needs
        // them). The test hook `YELLOWMOON_TEST_FACES=fake` puts a fake finder in their place, for `ym` and the app alike.
        if render.face_model.is_none() {
            render.face_model =
                if std::env::var(crate::pipeline::FaceModel::TEST_ENV).as_deref() == Ok("fake") {
                    Some(crate::pipeline::FaceModel::fake_default())
                } else {
                    crate::pipeline::FaceModel::probe(&options.data_root)
                };
        }
        // The lens reads the cameras' spectral curves from the same folder.
        if render.data_root.is_none() {
            render.data_root = Some(options.data_root.clone());
        }
        let renderer = Renderer::new(looks.provider(), render)?;

        // Optional background work (prefetches, thumbnail refreshes) stops while memory is critical (`docs/26` H-14).
        let gate = Arc::new(crate::scheduler::BackgroundGate::new());
        let mut env = env
            .with_background_gate(Arc::clone(&gate))
            .with_events(options.session_events)
            .with_default_look(looks.effective_default())
            .with_decode_threads(options.decode_threads)
            // The mosaics the session holds are counted in the renderer's ledger (`docs/26` H-13).
            .with_ledger(Arc::clone(renderer.ledger()));
        if options.thumbnails {
            env = env.with_thumbnails(renderer.thumbnail_renderer());
        }
        if let Some(profile) = &options.forced_profile {
            env = env.with_forced_profile(profile)?;
        }
        if options.block_cfa != ym_raw::layout::BlockCfa::default() {
            let media = env.media.clone().with_block_cfa(options.block_cfa);
            env = env.with_media(media);
        }
        // The pictures Apple Auto's model and Auto crop look at come from a renderer of their own,
        // without the device, so they are the CPU reference path's bytes whatever the GPU policy
        // (`docs/19` section 3, `docs/20` section 4).
        let pictures: Arc<dyn PictureRenderer> = Arc::new(AdvisorPictures::new(
            env.reference_look.clone(),
            &renderer.options(),
        )?);
        env = env.with_pictures(Arc::clone(&pictures));
        // The listener is registered first, then the session is built, then the availability is read
        // once more, so a probe that finished in between is not missed (`docs/22` section 11.2).
        let auto_hub = Arc::new(AutoHub::default());
        let advisors = options.advisors;
        if !advisors.is_empty() {
            let hub = Arc::clone(&auto_hub);
            advisors.on_change(Arc::new(move || hub.changed()));
            env = env.with_apple_auto(AppleAutoEnv {
                preference: prefs.auto_provider,
                consent: prefs.auto_consent,
                choice: options.auto_choice,
                instructions: own.clone(),
                ..AppleAutoEnv::new(advisors.clone(), pictures)
            });
        }
        let session = Arc::new(Session::new(env));
        // The switches are known to the session with or without advisors (the status says them).
        session.set_auto_preference(prefs.auto_provider);
        session.set_auto_consent(prefs.auto_consent);
        session.set_auto_choice(options.auto_choice);
        session.set_apple_auto_instructions(&own);
        let _ = auto_hub.session.set(Arc::downgrade(&session));
        // What the advisors last said is read, and **no program is started**: nothing runs at launch
        // (`docs/22` section 3.3, owner 2026-10-29). The chosen program is checked when photos are
        // opened or an export starts (`Session::open`, `Core::export_start`), and every program when
        // Preferences opens (`Core::auto_status`).
        session.read_auto_availability();

        let ctx = Arc::new(
            ExportContext::new(renderer.clone())
                .with_home(options.home.clone().or_else(ym_export::naming::home_dir)),
        );
        let exports = ExportQueue::new(ctx, options.export_events);

        // What a memory warning acts on, and the models it unloads: the two the renderer holds.
        let memory = Arc::new(crate::memory::Guard::new(
            renderer.clone(),
            Arc::clone(&session),
            gate,
        ));
        let models = renderer.options();
        if let Some(model) = &models.object_model {
            memory.register(Arc::clone(model) as Arc<dyn Unloadable>);
        }
        if let Some(model) = &models.depth_model {
            memory.register(Arc::clone(model) as Arc<dyn Unloadable>);
        }
        if let Some(model) = &models.surface_model {
            memory.register(Arc::clone(model) as Arc<dyn Unloadable>);
        }
        if let Some(model) = &models.scene_model {
            memory.register(Arc::clone(model) as Arc<dyn Unloadable>);
        }
        if let Some(model) = models
            .removal_analyser
            .as_ref()
            .and_then(|a| a.unloadable())
        {
            memory.register(model);
        }

        // The first listener on `looks_changed` keeps the session and the renderer in step; the
        // application's own listener (to tell the webview) is added after it.
        {
            let looks_weak = Arc::downgrade(&looks);
            let session = Arc::clone(&session);
            looks.on_change(move || {
                if let Some(looks) = looks_weak.upgrade() {
                    session.set_default_look(looks.effective_default());
                }
            });
        }
        // The presets folder is read when something asks (nothing is created here).
        let presets = Arc::new(PresetService::open(
            &options.app_root,
            Arc::clone(&looks),
            Arc::clone(&session),
        ));
        Ok(Self {
            preferences,
            looks,
            presets,
            renderer,
            session,
            exports,
            data_root: options.data_root,
            instructions_override,
            advisors,
            auto_hub,
            memory,
            watch: Mutex::new(None),
            references: crate::reference_hold::ReferenceHold::default(),
        })
    }

    /// The shipped data folder.
    #[must_use]
    pub fn data_root(&self) -> &Path {
        &self.data_root
    }

    /// Gives the renderer the device of `slot`, the stages it may run and the memory budgets that
    /// go with it (the unified-memory rule lowers the CPU budget on a machine whose GPU shares the
    /// RAM). `ym` opens the device in the background while photos decode and attaches it here
    /// before it queues the export, so that one export is wholly on the device or wholly on the
    /// CPU: call it before the first render of the run, not during one. A slot that uses the CPU
    /// takes any device away (the renderer then uses the CPU for everything).
    pub fn attach_gpu(&self, slot: &gpu::GpuSlot) {
        if slot.budget() != self.renderer.options().budget {
            self.renderer.set_budget(slot.budget());
        }
        self.renderer.set_gpu(slot.gpu().cloned(), slot.stages());
        self.renderer.set_gpu_strict(slot.policy().is_strict());
        self.renderer.set_gpu_reopener(slot.reopener());
    }

    /// Registers the application's listener for `looks_changed`.
    pub fn on_looks_changed(&self, f: impl Fn() + Send + Sync + 'static) {
        self.looks.on_change(f);
    }

    /// Closes the session (⌘W): drops the photos and cancels the viewport, tile, thumbnail,
    /// histogram and look-tile renders, queued and running, then forgets what the renderer cached
    /// for them and refuses any such request for the closed session's photos that is still on its
    /// way (a command that read its photo before the close and queues its job after the cancel).
    /// Exports that were queued keep going; they hold their own snapshots.
    pub fn close_session(&self) {
        let last = self.session.last_photo_id();
        self.session.close();
        self.references.clear_all();
        self.renderer.scheduler().cancel_foreground();
        match last {
            Some(last) => self.renderer.retire_through(last),
            None => self.renderer.forget_all(),
        }
    }

    /// `remove_photos`: takes photos out of the filmstrip ([`Session::remove`]) and stops the renderer working for them:
    /// their viewport, tile, thumbnail, histogram and look-tile renders are cancelled, queued and running, the render caches
    /// they filled are dropped, and requests for them are refused from now on, so nothing is cached for a photo that is
    /// gone. **The files on disk are not touched** (hard rule 5). Exports that were queued keep going with the snapshots
    /// they hold: a photo removed while its export runs is still exported, with the settings it had when the export was
    /// started.
    ///
    /// What was taken out is kept for [`Core::restore_photos`] until the next removal or the end of the session.
    pub fn remove_photos(&self, ids: &[PhotoId]) -> RemoveOutcome {
        let outcome = self.session.remove(ids);
        for id in &outcome.removed {
            self.references.clear_photo(*id);
        }
        self.renderer.retire_photos(&outcome.removed);
        outcome
    }

    /// `restore_photos`: Undo of the last [`Core::remove_photos`] ([`Session::restore_removed`]): the photos come back
    /// where they were, with their settings, and the renderer serves them again.
    pub fn restore_photos(&self) -> RestoreOutcome {
        // Served again before they are in the session, so that the first request for one is not refused.
        self.renderer.unretire_photos(&self.session.restorable());
        self.session.restore_removed()
    }

    /// Quitting: cancels exports and renders, kills the programs Auto started and waits for them
    /// ([`Core::cancel_auto`]), and waits (up to [`SHUTDOWN_EXPORT_WAIT`]) for the export queue to
    /// stop.
    ///
    /// The process ends as soon as this returns, so a worker that was still writing would never
    /// get to delete its temporary file, and a hidden `.yellowmoon-*.tmp` of tens or hundreds of
    /// megabytes would stay in the person's export folder for good. A cancel is noticed between
    /// render tiles and writer bands, a fraction of a second away.
    pub fn shutdown(&self) {
        self.stop_memory_watch();
        self.exports.cancel_all();
        self.cancel_auto();
        self.close_session();
        self.renderer.scheduler().cancel_all();
        if !self.exports.wait_idle(SHUTDOWN_EXPORT_WAIT) {
            tracing::warn!(
                "an export did not stop within {} s; quitting anyway",
                SHUTDOWN_EXPORT_WAIT.as_secs()
            );
        }
    }

    // --- Memory pressure (`docs/26` H-14) ---------------------------------------------------

    /// Lets go of what `level` lists (`crate::memory`): at warning the cached mosaics of the photos next to the one on screen,
    /// the finished-frame caches of every photo that is not on screen, and the models; at critical also the device's resident
    /// raw words of the other photos and the pool's free buffers. The photo on screen ([`Session::current`]) keeps every cache.
    /// Normal frees nothing. A model that is running an inference unloads when it ends. Does not touch the background work: that
    /// is [`Core::apply_pressure`].
    pub fn trim_caches(&self, level: crate::memory::PressureLevel) -> crate::memory::TrimReport {
        self.memory.trim(level)
    }

    /// Acts on one reading of the memory level, as the poll does: trims when the level rose, pauses the background work
    /// (prefetches and thumbnail refreshes) at critical and resumes it below, and tells the listeners of
    /// [`Core::on_memory_notice`] when the notice appears or goes.
    pub fn apply_pressure(
        &self,
        level: crate::memory::PressureLevel,
    ) -> crate::memory::PressureStep {
        self.memory.apply(level)
    }

    /// Registers the application's listener for the memory notice: it is given the sentence to show
    /// ([`crate::memory::MEMORY_NOTICE_SENTENCE`]) once on the way into critical, and `None` when the level is normal again.
    /// It runs on the poll thread (or on the caller of [`Core::apply_pressure`]) and must not block.
    pub fn on_memory_notice(&self, f: impl Fn(Option<&str>) + Send + Sync + 'static) {
        self.memory.on_notice(Arc::new(f));
    }

    /// Puts a model under the idle unload and the memory warning, as the Object and Depth models are
    /// (`pipeline::Unloadable`): a model that loads on first use joins with this one call.
    pub fn register_unloadable(&self, model: Arc<dyn Unloadable>) {
        self.memory.register(model);
    }

    /// Unloads the models that have been idle for their idle time (five minutes) and those whose unload waited for an inference.
    /// The poll thread does this every tick; returns how many were unloaded.
    pub fn sweep_idle_models(&self) -> usize {
        self.memory.sweep()
    }

    /// The switch that pauses optional background work while memory is critical: the shell's thumbnail refresher waits on it.
    #[must_use]
    pub fn background_gate(&self) -> &Arc<crate::scheduler::BackgroundGate> {
        &self.memory.gate
    }

    /// Starts the thread that reads `source` at once and then every `interval`, applies each reading ([`Core::apply_pressure`])
    /// and sweeps the idle models. The application starts it with [`crate::memory::system_pressure_source`] and
    /// [`crate::memory::POLL_INTERVAL`]; `ym` does not (a run of the CLI is short, has no window to tell, and its exports are
    /// held to the ledger's budget). A thread that is running is stopped first.
    ///
    /// # Errors
    ///
    /// The operating system's error when the thread cannot start.
    pub fn start_memory_watch(
        &self,
        source: crate::memory::PressureSource,
        interval: Duration,
    ) -> std::io::Result<()> {
        let mut watch = self.watch.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(mut old) = watch.take() {
            old.stop();
        }
        *watch = Some(crate::memory::Watch::start(
            Arc::clone(&self.memory),
            source,
            interval,
        )?);
        Ok(())
    }

    /// Stops the poll thread and waits for it ([`Core::shutdown`] does this; so does dropping the core). Does nothing when it is
    /// not running.
    pub fn stop_memory_watch(&self) {
        let old = self
            .watch
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        drop(old);
    }

    /// How many readings of the level have been applied since the core was made (a test waits on it).
    #[must_use]
    pub fn memory_polls(&self) -> u64 {
        self.memory.polls()
    }

    // --- Preferences ----------------------------------------------------------------------

    /// `preferences_get`.
    #[must_use]
    pub fn preferences_get(&self) -> Preferences {
        self.preferences.get()
    }

    /// `preferences_set`: validates the patch (the default look must exist and be usable, a display
    /// LUT must be imported), saves it, and brings the session and the renderer in step.
    ///
    /// # Errors
    ///
    /// [`CoreError::Looks`] with "That look isn't in the library." or "File missing or changed.
    /// Import again.", [`CoreError::Preferences`] when the
    /// file cannot be saved. Nothing changes on an error.
    pub fn preferences_set(&self, patch: &PreferencesPatch) -> Result<Preferences, CoreError> {
        let next = self.looks.preferences_set(patch)?;
        self.session
            .set_default_look(self.looks.effective_default());
        // The Auto providers follow their preferences at once: a provider chosen, or its consent
        // given or taken away, acts or stops acting with the availability read again, and the photos
        // without an answer are asked; new instructions ask every photo again (unless this run
        // overrides them).
        self.session.set_auto_preference(next.auto_provider);
        self.session.set_auto_consent(next.auto_consent);
        if self.instructions_override.is_none() {
            self.session
                .set_apple_auto_instructions(&next.apple_auto_instructions);
        }
        Ok(next)
    }

    // --- Auto providers -------------------------------------------------------------------

    /// The Auto status for the app's Preferences (the dropdown, its entries and whether to show it)
    /// and `ym doctor`, with every advisor asked to read its availability again (`docs/22` sections
    /// 3.3 and 11). It never waits for a process: the advisors probe in the background and the status
    /// is built from what they last said. Without advisors every program is `not_installed` and the
    /// dropdown is hidden.
    #[must_use]
    pub fn auto_status(&self) -> AutoStatus {
        self.session.auto_status()
    }

    /// The Auto status as each advisor last said it, with no probe started. This is what the
    /// webview reads after a change of the choice, the consent or the instructions, and on
    /// `auto_status_changed`; only Preferences opening uses [`Core::auto_status`], which refreshes
    /// every advisor (`docs/22` section 3.3 and decision D7).
    #[must_use]
    pub fn auto_status_cached(&self) -> AutoStatus {
        self.session.auto_status_cached()
    }

    /// Sets how this run chooses its provider (`ym --auto-provider p`; the app keeps
    /// [`AutoChoice::FromPreference`]). Takes effect at once, as the preference does.
    pub fn set_auto_choice(&self, choice: AutoChoice) {
        self.session.set_auto_choice(choice);
    }

    /// Registers the application's callback for "an advisor's availability changed" (the shell emits
    /// `auto_status_changed`; the webview then asks [`Core::auto_status`] again). It runs on the
    /// advisor's probe thread after the session has read the availability again, so it must not
    /// block.
    pub fn on_auto_changed(&self, f: impl Fn() + Send + Sync + 'static) {
        self.auto_hub.callbacks().push(Arc::new(f));
    }

    /// Kills the requests and probes the advisors are running, stops the session asking, and waits
    /// (up to [`crate::session::AUTO_CANCEL_WAIT`]) until the programs were reaped and their
    /// temporary folders removed (`docs/22` section 9.4): the app calls it when it quits (through
    /// [`Core::shutdown`]), so the process may end as soon as it returns. A child is not stopped by its
    /// parent's death on Unix. It cannot be undone: nothing is asked afterwards.
    pub fn cancel_auto(&self) {
        self.session.cancel_auto();
    }

    /// Waits until the **chosen** provider's advisor is not probing, or `timeout` has passed, and
    /// reads what it said (`ym`, and an export that starts while the chosen provider still reads
    /// `checking`). The other advisors are not waited for: right after launch an export with one
    /// program chosen must not spend its 5 s on another program's start-up probe (`docs/22`
    /// section 3.3). It starts no probe of its own.
    pub fn settle_auto(&self, timeout: Duration) {
        self.advisors
            .settle_provider(self.session.chosen_provider(), timeout);
        self.session.read_auto_availability();
    }

    /// Waits until the program of `provider` is not being checked, or `timeout` has passed, whatever provider Auto has chosen (the
    /// Reference Grade uses its own program, `docs/35` section 7), then reads the availability again.
    pub fn settle_provider(&self, provider: crate::auto_provider::AutoProvider, timeout: Duration) {
        self.advisors.settle_provider(provider, timeout);
        self.session.read_auto_availability();
    }

    // --- Lens -------------------------------------------------------------------------------

    /// `lens_list`: the seven lenses of `data/lenses` in menu order, with what the Lens card shows
    /// (`docs/21` sections 1 and 10). Empty when the lens data could not be loaded
    /// ([`Core::lens_library`] says why); a lens setting then renders as no lens.
    #[must_use]
    pub fn lens_list(&self) -> Vec<LensInfo> {
        self.session
            .lens_library()
            .map(|library| library.lenses().to_vec())
            .unwrap_or_default()
    }

    /// The lens library, or why it could not be loaded (`ym lenses list` and `--lens` say so).
    ///
    /// # Errors
    ///
    /// The reason, in plain words, when `<data>/lenses` is missing or damaged.
    pub fn lens_library(&self) -> Result<Arc<LensLibrary>, String> {
        self.session.lens_library()
    }

    // --- Looks ------------------------------------------------------------------------------

    /// `looks_list`. Looks at the library folder first (a stat per look and the manifest), so an
    /// import made by the CLI shows up and a look whose file has gone is marked missing; if that
    /// changed the list, `looks_changed` fires before this returns.
    #[must_use]
    pub fn looks_list(&self) -> Vec<LookEntry> {
        self.looks.reload();
        self.looks.list()
    }

    /// `looks_import`: a zip, a folder or a `.cube` file; `input` answers the generic question.
    /// Remembers the folder it came from.
    ///
    /// # Errors
    ///
    /// [`CoreError::Looks`].
    pub fn looks_import(
        &self,
        path: &Path,
        input: Option<LookInput>,
        progress: &mut dyn FnMut(Progress<'_>),
    ) -> Result<LooksImportResult, CoreError> {
        let result = self.looks.import(
            path,
            &ImportRequest {
                input,
                cancel: None,
            },
            progress,
        )?;
        if let Some(folder) = path.parent() {
            self.remember_folder(|f| f.looks_import = Some(folder.to_path_buf()));
        }
        Ok(result)
    }

    /// `looks_remove`.
    ///
    /// # Errors
    ///
    /// [`CoreError::Looks`].
    pub fn looks_remove(&self, id: &LookId) -> Result<(), CoreError> {
        self.looks.remove(id)?;
        Ok(())
    }

    /// `looks_set_default`.
    ///
    /// # Errors
    ///
    /// [`CoreError::Looks`].
    pub fn looks_set_default(&self, id: &LookId) -> Result<(), CoreError> {
        self.looks.set_default(id)?;
        self.session
            .set_default_look(self.looks.effective_default());
        Ok(())
    }

    /// `update_settings`: applies a patch to a photo's settings ([`Session::update_settings`]) and, when the photo is the
    /// one being looked at and has an Object, Subject, People or Depth row, asks for what those rows read in the background
    /// ([`Core::prepare_masks`], `docs/23` sections 4.4, 4.5 and 4.8: "as soon as the row exists on the photo").
    ///
    /// # Errors
    ///
    /// [`SessionError`] as [`Session::update_settings`].
    pub fn update_settings(
        &self,
        id: PhotoId,
        patch: &SettingsPatch,
    ) -> Result<crate::settings::ResolvedSettings, SessionError> {
        let resolved = self.session.update_settings(id, patch)?;
        // A reference is held for a node: a node that is gone has none (`docs/35` section 9).
        if !self.references.is_empty() {
            self.references.prune(id, &resolved.settings);
        }
        self.prepare_masks(id);
        Ok(resolved)
    }

    /// Asks for what the photo's raster rows read, in the background, when it is the photo being looked at: SAM's features
    /// for an Object row ([`Core::prepare_object`]), Vision's masks for a Subject or People row
    /// ([`Core::prepare_vision`]) and the depth map for a Depth row ([`Core::prepare_depth`]). Returns at once.
    pub fn prepare_masks(&self, id: PhotoId) {
        self.prepare_object(id);
        self.prepare_vision(id);
        self.prepare_depth(id);
        self.prepare_surface(id);
        self.prepare_removals(id);
        self.prepare_faces(id);
    }

    /// Asks for the analyses of the photo's removals in the background when it is the photo being looked at and has an Object Removal
    /// node ([`Renderer::removal_prepare`]; `docs/37` section 3.3): with no removal yet, the photo's noise table is made ahead. Returns at once;
    /// the worker waits 150 ms so that a drag of Kelvin, or a brush stroke, makes one pass. Nothing happens for a photo that is not
    /// current or one without such a node.
    pub fn prepare_removals(&self, id: PhotoId) {
        if self.session.current() != Some(id) {
            return;
        }
        let Ok(view) = self.session.view(id) else {
            return;
        };
        // A node with no removal yet is asked too: the worker makes the photo's noise table ahead of the first one.
        if !crate::pipeline::color::has_removal_node(&view.settings) {
            return;
        }
        if let Ok(src) = crate::pipeline::PhotoSource::from_session(&self.session, id) {
            self.renderer.removal_prepare(&src);
        }
    }

    /// Asks again for the removals whose analysis failed for a reason of the picture ([`Renderer::removal_retry`]). Returns at once.
    pub fn retry_removals(&self, id: PhotoId) {
        if self.session.current() != Some(id) {
            return;
        }
        if let Ok(src) = crate::pipeline::PhotoSource::from_session(&self.session, id) {
            self.renderer.removal_retry(&src);
        }
    }

    /// Asks for the surface of the photo in the background when it is the photo being looked at and has a Relight node that does
    /// something ([`Renderer::surface_prepare`]; `docs/36` section 3.7). Returns at once; the picture and the network run on the
    /// worker, which waits 150 ms so that a drag of the Input's colour makes one surface. Nothing happens for a photo that is not
    /// current, one without such a node, and a copy of Yellowmoon with no surface model.
    pub fn prepare_surface(&self, id: PhotoId) {
        self.prepare_surface_shown(id, false);
    }

    /// [`Core::prepare_surface`] for a photo whose Show surface map or Show light is on (RL-17): `shown` asks for the surface of a
    /// Relight node that does nothing yet too.
    pub fn prepare_surface_shown(&self, id: PhotoId, shown: bool) {
        if self.session.current() != Some(id) || !self.renderer.surface_available() {
            return;
        }
        let Ok(view) = self.session.view(id) else {
            return;
        };
        if !crate::pipeline::surface_wanted(&view.settings, shown) {
            return;
        }
        if let Ok(src) = crate::pipeline::PhotoSource::from_session(&self.session, id) {
            self.renderer.surface_prepare(&src);
        }
    }

    /// `retry_surface(photo_id)` (`docs/36` section 3.7, "Try again"): starts the surface of a photo again after it failed. Returns at
    /// once; the worker's end is told to the listener ([`crate::pipeline::SurfacePhase`]). Nothing happens for a photo whose surface
    /// did not fail, one that is not the photo being looked at, and a copy of Yellowmoon with no surface model.
    ///
    /// # Errors
    ///
    /// [`CoreError::Session`] for a photo that is unknown or not developed yet.
    pub fn retry_surface(&self, id: PhotoId) -> Result<(), CoreError> {
        let src = crate::pipeline::PhotoSource::from_session(&self.session, id)?;
        if self.session.current() == Some(id) {
            self.renderer.surface_retry(&src);
        }
        Ok(())
    }

    /// `relight_surface_depth(photo_id, points)` (`docs/36` section 2.4): `rho` under photo-frame points for the photo's surface,
    /// for the Reach ring and the beam's outline. It reads what the cache has and starts no surface run: `None` while the photo has
    /// no surface (and for a photo that is unknown). See [`Renderer::surface_depth`].
    #[must_use]
    pub fn surface_depth(
        &self,
        id: PhotoId,
        points: &[[f64; 2]],
    ) -> Option<crate::pipeline::SurfaceDepth> {
        self.renderer.surface_depth(id, points)
    }

    /// Asks for the faces of the photo in the background when it is the photo being looked at and has a Face Refinement node
    /// ([`Renderer::faces_prepare`]; `docs/27` decision 9). Returns at once; the picture, the finder and the masks run on the
    /// worker, which waits 150 ms so that a drag of the Input's exposure makes one analysis. Nothing happens for a photo that is
    /// not current, one without such a node, and a copy of Yellowmoon with no face models.
    pub fn prepare_faces(&self, id: PhotoId) {
        if self.session.current() != Some(id) || !self.renderer.faces_available() {
            return;
        }
        let Ok(view) = self.session.view(id) else {
            return;
        };
        // A Face Refinement node wants the faces, and so does an Object Removal node (a removal on a face is told so,
        // `docs/37` section 3.5): they are found when the node appears, not at the first spot.
        if !crate::pipeline::color::has_face_node(&view.settings)
            && !crate::pipeline::color::has_removal_node(&view.settings)
        {
            return;
        }
        if let Ok(src) = crate::pipeline::PhotoSource::from_session(&self.session, id) {
            self.renderer.faces_prepare(&src);
        }
    }

    /// `face_state(photo_id)` (`docs/27` S-11b): where the faces of the photo are, for the panel of a Face Refinement node: finding,
    /// ready with the faces' numbers and boxes (none is a valid answer), failed with the sentence, or the models missing.
    /// Asking changes nothing and starts nothing.
    ///
    /// # Errors
    ///
    /// [`CoreError::Session`] for a photo that is unknown or not developed yet.
    pub fn face_state(&self, id: PhotoId) -> Result<crate::pipeline::FaceState, CoreError> {
        let src = crate::pipeline::PhotoSource::from_session(&self.session, id)?;
        Ok(self.renderer.face_state(&src))
    }

    /// Asks for the depth map of the photo in the background when it is the photo being looked at and has a Depth row with
    /// the eye on ([`Renderer::depth_prepare`]; `docs/23` section 4.8). Returns at once; the picture and the network run
    /// on the worker, which waits 150 ms so that a drag of the Input's exposure makes one map. Nothing happens for a photo
    /// that is not current, one without a Depth row, and a copy of Yellowmoon with no Depth model.
    pub fn prepare_depth(&self, id: PhotoId) {
        if self.session.current() != Some(id) || !self.renderer.depth_available() {
            return;
        }
        let Ok(view) = self.session.view(id) else {
            return;
        };
        if !crate::pipeline::has_depth_row(&view.settings) {
            return;
        }
        if let Ok(src) = crate::pipeline::PhotoSource::from_session(&self.session, id) {
            self.renderer.depth_prepare(&src);
        }
    }

    /// `retry_depth(photo_id)` (`docs/23` section 4.8, "Try again"): starts the depth map of a photo again after it failed.
    /// Returns at once; the worker's end is told to the listener ([`crate::pipeline::DepthPhase`]). Nothing happens for a photo
    /// whose map did not fail, one that is not the photo being looked at, and a copy of Yellowmoon with no Depth model.
    ///
    /// # Errors
    ///
    /// [`CoreError::Session`] for a photo that is unknown or not developed yet.
    pub fn retry_depth(&self, id: PhotoId) -> Result<(), CoreError> {
        let src = crate::pipeline::PhotoSource::from_session(&self.session, id)?;
        if self.session.current() == Some(id) {
            self.renderer.depth_retry(&src);
        }
        Ok(())
    }

    /// Asks for the Subject and People masks of the photo in the background when it is the photo being looked at and has a
    /// Subject or People row with the eye on ([`Renderer::vision_prepare`]; `docs/23` section 4.5). Returns at once; the
    /// probe, the picture and Vision run on the worker. Nothing happens for a photo that is not current, one without such
    /// a row, and a core given no Vision provider.
    pub fn prepare_vision(&self, id: PhotoId) {
        if self.session.current() != Some(id) || self.renderer.vision_masks().is_none() {
            return;
        }
        let Ok(view) = self.session.view(id) else {
            return;
        };
        if crate::pipeline::color::vision_kinds(&view.settings).is_empty() {
            return;
        }
        if let Ok(src) = crate::pipeline::PhotoSource::from_session(&self.session, id) {
            self.renderer.vision_prepare(&src);
        }
    }

    /// Asks for the Object features of the photo in the background when it is the photo being looked at and has an Object
    /// row with the eye on ([`Renderer::object_prepare`]) or an Object Removal node ([`Renderer::object_prepare_removal`]). Returns at once; nothing happens for a photo that is not
    /// current, one without an Object row, and a copy of Yellowmoon with no Object model.
    pub fn prepare_object(&self, id: PhotoId) {
        if self.session.current() != Some(id) || !self.renderer.object_available() {
            return;
        }
        let Ok(view) = self.session.view(id) else {
            return;
        };
        let rows = crate::pipeline::has_object_row(&view.settings);
        // An Object Removal node is where the Object tool is: the encoder runs for its picture (the analysis's) as the node appears, so the
        // first click finds it done.
        let removals = crate::pipeline::color::has_removal_node(&view.settings);
        if !rows && !removals {
            return;
        }
        if let Ok(src) = crate::pipeline::PhotoSource::from_session(&self.session, id) {
            if rows {
                self.renderer.object_prepare(&src);
            }
            if removals {
                self.renderer.object_prepare_removal(&src);
            }
        }
    }

    /// `mask_kinds`: the kinds of mask this machine can make now (`docs/23` section 9): Object when the SAM weights are
    /// there, Subject and People where the Vision probe said yes (the first call runs the probe), Depth when the depth
    /// weights are there.
    #[must_use]
    pub fn mask_kinds(&self) -> Vec<crate::settings::MaskKind> {
        self.renderer.mask_kinds()
    }

    /// The kinds of mask this machine cannot make, each with its reason (`ym doctor`).
    #[must_use]
    pub fn mask_unavailable(
        &self,
    ) -> Vec<(crate::settings::MaskKind, crate::settings::MaskUnavailable)> {
        crate::settings::mask_unavailable_with(self.renderer.mask_support())
    }

    /// `mask_find(photo_id, node, inner, mask, prompt)` (`docs/23` section 9): what the row would become with the click or the box,
    /// or that nothing was found there; with `inner`, `node` is a Reference Grade container and the row is that of its inner node.
    /// It changes no settings. See [`Renderer::mask_find`].
    ///
    /// # Errors
    ///
    /// [`CoreError::Session`] for a photo that is unknown or not developed yet; [`CoreError::Render`] with the `mask` scope
    /// for a model that is missing, a mask that is not an Object row and a row with 256 points already.
    pub fn mask_find(
        &self,
        id: PhotoId,
        node: u32,
        inner: Option<u32>,
        mask: usize,
        prompt: crate::pipeline::ObjectPrompt,
        cancel: &ym_gpu::queue::CancelToken,
    ) -> Result<crate::pipeline::MaskFound, CoreError> {
        let src = crate::pipeline::PhotoSource::from_session(&self.session, id)?;
        // A node inside a Reference Grade container is read by its plan id (`PhotoSource::plan_node`, `docs/35` section 3.3).
        let node = src.plan_node(node, inner)?;
        // On an Object Removal node `mask` is the removal's id (`docs/37` section 15): the removal's own points and box, the prompt added.
        if inner.is_none() && src.settings.nodes.removal(node).is_some() {
            let id = u32::try_from(mask).unwrap_or(u32::MAX);
            return Ok(self
                .renderer
                .removal_mask_find(&src, node, id, prompt, cancel)?);
        }
        Ok(self.renderer.mask_find(&src, node, mask, prompt, cancel)?)
    }

    /// Where the photo's removals stand (`docs/37` section 3.3), for the app's `removal_state` event: the photo's slot read without
    /// asking the worker for anything ([`Renderer::removals_peek`]), with the head's progress. `None` for a photo that is unknown or
    /// has no Removal node that does something.
    #[must_use]
    pub fn removal_state(
        &self,
        id: PhotoId,
    ) -> Option<(crate::pipeline::RemovalSet, Option<(usize, usize)>)> {
        let src = crate::pipeline::PhotoSource::from_session(&self.session, id).ok()?;
        if !crate::pipeline::removal_wanted(&src.settings) {
            return None;
        }
        let set = self.renderer.removals_peek(&src).ok()?;
        Some((set, self.renderer.removal_progress(id)))
    }

    /// `sample_depth(photo_id, x, y)` (`docs/23` section 9, Pick depth): the far limit for the depth at the point
    /// `(x, y)` of the photo frame, or `None` when no depth map can be made. It changes no settings. See
    /// [`Renderer::sample_depth`].
    ///
    /// # Errors
    ///
    /// [`CoreError::Session`] for a photo that is unknown or not developed yet; [`CoreError::Render`] with the `mask` scope
    /// for a model that is missing or a point that is not a number.
    pub fn sample_depth(
        &self,
        id: PhotoId,
        x: f64,
        y: f64,
        cancel: &ym_gpu::queue::CancelToken,
    ) -> Result<Option<f64>, CoreError> {
        let src = crate::pipeline::PhotoSource::from_session(&self.session, id)?;
        Ok(self.renderer.sample_depth(&src, x, y, cancel)?)
    }

    /// `focus_plane(photo_id)` (`docs/23` section 9, Focus plane): the far limit for the plane the camera focused on, or why
    /// there is none. It changes no settings. See [`Renderer::focus_plane`].
    ///
    /// # Errors
    ///
    /// [`CoreError::Session`] for a photo that is unknown or not developed yet; [`CoreError::Render`] with the `mask` scope
    /// for a model that is missing.
    pub fn focus_plane(
        &self,
        id: PhotoId,
        cancel: &ym_gpu::queue::CancelToken,
    ) -> Result<crate::pipeline::FocusPlane, CoreError> {
        let src = crate::pipeline::PhotoSource::from_session(&self.session, id)?;
        Ok(self.renderer.focus_plane(&src, cancel)?)
    }

    /// `apply_look`: copies a look and its intensity to This photo, the Picked photos or All.
    ///
    /// # Errors
    ///
    /// [`CoreError::Looks`] for a look that is not in the library or whose file is gone.
    pub fn apply_look(
        &self,
        scope: ApplyScope,
        id: &LookId,
        intensity: f64,
    ) -> Result<Vec<PhotoId>, CoreError> {
        Ok(self.looks.apply_look(&self.session, scope, id, intensity)?)
    }

    /// `copy_settings`: a photo's settings as a patch to paste onto other photos
    /// ([`SettingsPatch::copied_from`]).
    ///
    /// # Errors
    ///
    /// [`CoreError::Session`] for a photo that is unknown, failed or not developed yet.
    pub fn copy_settings(&self, id: PhotoId) -> Result<SettingsPatch, CoreError> {
        Ok(self.session.copy_settings(id)?)
    }

    /// `ungroup_nodes`: the patch that ungroups a Reference Grade container ([`Session::ungroup_nodes`]).
    ///
    /// # Errors
    ///
    /// [`CoreError::Session`] for a photo that is unknown, failed or not developed yet, a node that is not a container, or a result
    /// that would break the graph's rules.
    pub fn ungroup_nodes(
        &self,
        id: PhotoId,
        container: u32,
    ) -> Result<crate::settings::Ungrouped, CoreError> {
        Ok(self.session.ungroup_nodes(id, container)?)
    }

    /// `paste_settings`: applies a copied patch to the photos in `ids` ([`Session::paste_settings`]).
    /// A look in the patch whose file is gone, or that is not in the library any more, is refused,
    /// as `apply_look` refuses it: the photos would not draw.
    ///
    /// # Errors
    ///
    /// [`CoreError::Looks`] for such a look, [`CoreError::Session`] for a patch that cannot be applied.
    pub fn paste_settings(
        &self,
        ids: &[PhotoId],
        patch: &SettingsPatch,
    ) -> Result<PasteReport, CoreError> {
        if let Some(look) = patch.look() {
            self.looks.check_usable(look)?;
        }
        let report = self.session.paste_settings(ids, patch)?;
        // A pasted graph may bring an Object row (empty) or Subject and People rows, which are worked out again on the
        // new photo: the encoder and the worker start for the photo being looked at.
        if let Some(current) = self.session.current()
            && report.pasted.iter().any(|p| p.id == current)
        {
            self.prepare_masks(current);
        }
        Ok(report)
    }

    // --- Albums (`docs/31`) ------------------------------------------------------------------

    /// `album_open(path)`: reads the album at `path`, and only when it is whole and this version can read it replaces the session
    /// with its photos ([`Core::close_session`] and [`Session::open_album`]): in the album's order, with their settings, picks and
    /// provider answers, a photo that cannot be found kept as a failed entry, and no provider asked. A refused album leaves the
    /// session as it was. The question "Save changes to the album?" is the shell's, before this is called.
    ///
    /// # Errors
    ///
    /// [`CoreError::Album`] (the scope `album`): "This album was made by a newer version of Yellowmoon. Update to open it.",
    /// "This file isn't a Yellowmoon album.", "This file is too large to be an album." or "Yellowmoon couldn't read this file. …".
    pub fn album_open(&self, path: &Path, options: OpenOptions) -> Result<AlbumOutcome, CoreError> {
        let album = Album::read_file(path)?;
        self.close_session();
        let outcome = self.session.open_album(&album, path, options);
        if let Some(current) = self.session.current() {
            self.prepare_masks(current);
        }
        Ok(outcome)
    }

    /// `album_save(path)`: writes the session as an album at `path` (File > Save when the album has a file, Save As otherwise;
    /// the shell asks for the file) and makes the session that album, not edited. The write is atomic and writes only the album
    /// file (hard rules 4 and 5); a write that fails changes nothing.
    ///
    /// # Errors
    ///
    /// [`CoreError::Album`]: "Yellowmoon can't save the path of DSC04201.ARW in an album. …", "Yellowmoon couldn't save the album to
    /// {folder}. … Nothing was changed."
    pub fn album_save(&self, path: &Path) -> Result<AlbumState, CoreError> {
        let album = Album::capture(&self.session, path)?;
        write_album(path, &album)?;
        self.session.set_album(path);
        Ok(AlbumState::new(path, false))
    }

    /// `album_state()`: the open album, or `None`.
    #[must_use]
    pub fn album_state(&self) -> Option<AlbumState> {
        self.session.album_state()
    }

    /// Registers the application's listener for `album_changed`: the album became edited, was saved, opened or closed.
    pub fn on_album_changed(&self, f: impl Fn() + Send + Sync + 'static) {
        self.session.on_album_changed(f);
    }

    // --- Presets (`docs/30`) -----------------------------------------------------------------

    /// `presets_list(photo_id)`: reads the folder again and says for each preset whether applying it to the photo would change
    /// nothing. When the folder differs from the last listing (a preset made by `ym`), `presets_changed` fires before this
    /// returns.
    #[must_use]
    pub fn presets_list(&self, photo_id: Option<PhotoId>) -> PresetList {
        self.presets.list(photo_id)
    }

    /// `preset_inspect(source)`: the groups the Save dialog ticks.
    ///
    /// # Errors
    ///
    /// [`CoreError::Presets`] (the scope `presets`).
    pub fn preset_inspect(&self, source: &PresetSource) -> Result<PresetInspect, CoreError> {
        Ok(self.presets.inspect(source)?)
    }

    /// `preset_save(name, groups, source, replace)`: makes the preset from a photo or a settings file and writes it. Without
    /// `replace` a name that exists is refused ("A preset called Warm evening already exists.").
    ///
    /// # Errors
    ///
    /// [`CoreError::Presets`].
    pub fn preset_save(
        &self,
        name: &str,
        groups: &[PresetGroup],
        source: &PresetSource,
        replace: bool,
    ) -> Result<PresetEntry, CoreError> {
        Ok(self.presets.save(name, groups, source, replace)?)
    }

    /// `preset_update(name, photo_id)`: the photo's values again for the preset's own groups.
    ///
    /// # Errors
    ///
    /// [`CoreError::Presets`].
    pub fn preset_update(&self, name: &str, photo_id: PhotoId) -> Result<PresetEntry, CoreError> {
        Ok(self.presets.update(name, photo_id)?)
    }

    /// `preset_rename(name, new_name)`: refuses a name that exists, case aside from its own.
    ///
    /// # Errors
    ///
    /// [`CoreError::Presets`].
    pub fn preset_rename(&self, name: &str, new_name: &str) -> Result<PresetEntry, CoreError> {
        Ok(self.presets.rename(name, new_name)?)
    }

    /// `preset_apply(name, photo_ids)`: applies the preset through [`Session::paste_settings`], the call every Paste goes
    /// through: one call for many photos, atomic, one undo pair for each photo, and the photos still developing or failed
    /// skipped. A look the library has not is left out and named in [`PresetApplyReport::missing_look`]; the rest applies. As
    /// after a paste, the photo being looked at gets its mask work asked for.
    ///
    /// # Errors
    ///
    /// [`CoreError::Presets`] for a preset that is gone or a patch that cannot be applied (nothing changes).
    pub fn preset_apply(
        &self,
        name: &str,
        photo_ids: &[PhotoId],
    ) -> Result<PresetApplyReport, CoreError> {
        let report = self.presets.apply(name, photo_ids)?;
        if let Some(current) = self.session.current()
            && report.pasted.iter().any(|p| p.id == current)
        {
            self.prepare_masks(current);
        }
        Ok(report)
    }

    /// `preset_remove(name)`: moves the preset's file to the Trash.
    ///
    /// # Errors
    ///
    /// [`CoreError::Presets`].
    pub fn preset_remove(&self, name: &str) -> Result<(), CoreError> {
        Ok(self.presets.remove(name)?)
    }

    /// `preset_remove_file(file)`: moves a damaged file to the Trash, by its file name.
    ///
    /// # Errors
    ///
    /// [`CoreError::Presets`].
    pub fn preset_remove_file(&self, file: &str) -> Result<(), CoreError> {
        Ok(self.presets.remove_file(file)?)
    }

    /// `preset_export(name)`, after the shell's save panel chose `dest`: writes the preset's file there (an existing file is
    /// overwritten).
    ///
    /// # Errors
    ///
    /// [`CoreError::Presets`].
    pub fn preset_export(&self, name: &str, dest: &Path) -> Result<(), CoreError> {
        Ok(self.presets.export(name, dest)?)
    }

    /// `presets_import(paths, replace)`: reads `.ympreset` files into the folder. A name that exists is not replaced unless
    /// `replace`, and comes back in `exists` for the page to ask about.
    #[must_use]
    pub fn presets_import(&self, paths: &[PathBuf], replace: bool) -> ImportOutcome {
        self.presets.import(paths, replace)
    }

    /// `preset_reveal(name)`: the file Show in Finder reveals.
    #[must_use]
    pub fn preset_reveal(&self, name: &str) -> Option<PathBuf> {
        self.presets.path_of(name)
    }

    /// Registers the application's listener for `presets_changed`.
    pub fn on_presets_changed(&self, f: impl Fn() + Send + Sync + 'static) {
        self.presets.on_change(f);
    }

    /// `preset_thumbnail(photo_id, name)`: queues the tile of a preset, the photo as it is developed now with the preset applied
    /// (`docs/30` section 8), through the photo's own look. Built like [`crate::film_tiles::spawn_film_tile`]: at most 240 px on
    /// the long edge, sRGB, [`Priority::Thumbnail`], superseded when the person moves to another photo. The photo's detail
    /// statistic is left alone and nothing is written to disk.
    ///
    /// # Errors
    ///
    /// [`CoreError::Session`] for a photo that is unknown or not developed, [`CoreError::Presets`] for a preset that is gone.
    pub fn spawn_preset_tile(
        &self,
        photo_id: PhotoId,
        name: &str,
    ) -> Result<JobHandle<Result<Vec<u8>, RenderError>>, CoreError> {
        let src = PhotoSource::from_session(&self.session, photo_id)?;
        let settings = self.presets.thumbnail_settings(name, &src.settings)?;
        let tile = src.with_settings(settings);
        let renderer = self.renderer.clone();
        Ok(self.renderer.scheduler().submit_superseded(
            Priority::Thumbnail,
            photo_id,
            move |token| {
                let look = tile.settings.nodes.output.look.clone();
                renderer.look_thumbnail_png(&tile, &look, token)
            },
            || Err(RenderError::Cancelled),
        ))
    }

    // --- Export -----------------------------------------------------------------------------

    /// `export_estimate`.
    #[must_use]
    pub fn export_estimate(&self, job: &ExportJob) -> ExportEstimate {
        self.exports.estimate(&self.session, job)
    }

    /// `export_start`: snapshots the photos and the preference "Remove location from exports" and
    /// queues the job. Remembers the destination folder when one was chosen. Looks at the library
    /// folder first, as [`Core::looks_list`] does (and fires `looks_changed` if that changed the
    /// list), so a look whose file has gone is noticed now.
    ///
    /// The session need not have finished developing: the burst median exposure and the pooled
    /// noise of a photo depend on the photos of its burst and of its noise pool, and a photo whose
    /// turn comes before they are final waits for them (not for thumbnails, prefetching or
    /// viewport work) and reads them then, so the file is the one `ym render` writes after
    /// waiting for the whole session (`ExportQueue::start`).
    ///
    /// # Errors
    ///
    /// [`CoreError::Export`] (`QueueError::Developing` when photos of the scope have no estimates
    /// yet).
    pub fn export_start(&self, job: &ExportJob) -> Result<ExportJobId, CoreError> {
        // Look at the library folder first: a look whose file has gone since the last look at it is
        // noticed now, and a look the CLI imported is known.
        tracing::info!("export: start");
        self.looks.reload();
        // The chosen provider is read again (`docs/19` section 1, `docs/22` section 3.3); the export's
        // photos then wait for their answers. The program is asked to check only when it was never
        // checked, and an export started in the first seconds waits for a check that is still running.
        if matches!(
            self.session.refresh_auto_for_export(),
            Some(Availability::Unavailable(UnavailableReason::Checking))
        ) {
            tracing::info!("export: the chosen program is still checking; waiting for it");
            self.settle_auto(AUTO_SETTLE_BEFORE_EXPORT);
            tracing::info!("export: the wait for the check is over");
        }
        let remove_location = self.preferences.get().remove_location_from_exports;
        tracing::info!("export: queueing");
        let id = self.exports.start(&self.session, job, remove_location)?;
        tracing::info!(job = id, "export: queued");
        if let Some(folder) = &job.options.destination {
            self.remember_folder(|f| f.export = Some(folder.clone()));
        }
        Ok(id)
    }

    /// `export_cancel`.
    pub fn export_cancel(&self, id: ExportJobId) {
        self.exports.cancel(id);
    }

    /// How a job stands (counts, the files written, the folders): "N photos saved to {folder}.".
    #[must_use]
    pub fn export_summary(&self, id: ExportJobId) -> Option<JobSummary> {
        self.exports.summary(id)
    }

    /// What "Show in Finder" opens for a job.
    #[must_use]
    pub fn export_reveal_path(&self, id: ExportJobId) -> Option<PathBuf> {
        self.exports.reveal_path(id)
    }

    /// Whether an export is queued or running: "Restart to update" waits while this is true.
    #[must_use]
    pub fn export_busy(&self) -> bool {
        self.exports.is_busy()
    }

    /// `cli_preview`: the `ym render …` command for a job.
    #[must_use]
    pub fn cli_preview(&self, job: &ExportJob) -> String {
        self.cli_preview_detail(job).command
    }

    /// [`Core::cli_preview`] with the number of photos the command leaves adjustments out for.
    #[must_use]
    pub fn cli_preview_detail(&self, job: &ExportJob) -> CliPreview {
        cli_preview(
            &self.session,
            job,
            Some(&self.looks),
            self.exports.context().home(),
        )
    }

    /// Remembers a folder in the preferences. A failure to save is logged, never shown: a folder
    /// not being remembered is no reason to fail the command that used it.
    fn remember_folder(&self, set: impl FnOnce(&mut LastUsedFolders)) {
        // One read-modify-write under the store's lock: two commands remembering different
        // folders at once (an export and an import) keep both.
        if let Err(e) = self.preferences.modify(|prefs| {
            set(&mut prefs.last_used_folders);
            Ok(())
        }) {
            tracing::warn!(kind = e.kind(), "could not remember the folder");
            tracing::debug!(error = %e, "could not remember the folder: details");
        }
    }
}
