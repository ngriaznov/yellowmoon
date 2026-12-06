//! The grade service of Reference Grade (`docs/35` section 5, AG-09): the loop that the app and `ym grade` both run.
//!
//! One grade is a [`GradeJob`], started by [`GradeService::begin`] (which checks that it can start and says why not) and run by
//! [`GradeJob::run`] on a thread of the caller's. A grade is:
//!
//! 1. **Prepare**: the before picture (the photo with this container bypassed, at 768 px), the reference, the elements of both.
//! 2. **The structure pass** (round 0): the brief, the catalogue, the tables, the two pictures and the container's current inner
//!    graph go to the person's program through a [`GradeRunner`]; the answer is the first inner graph.
//! 3. **Rounds 1 to 6**: every answer is validated (it parses, matches the answer's form, passes the core's checks for an inner graph
//!    with this machine's availability, and renders), measured, and sent back with its render, its mask pictures, the crops of the
//!    people, the tables and the history. A bad answer is asked again once in the same round with the problems in plain words.
//! 4. **End**: the agent says `done`, the sixth round is rendered, 30 minutes have passed, the person cancels, or something fails. The
//!    last good round stays.
//!
//! **Nothing is half-applied, and nothing is applied during the grade.** The service never changes the photo's settings: every
//! candidate graph is rendered from a copy, and the last good round leaves as **one** [`SettingsPatch`] of the container in
//! [`GradeResult::patch`], which the caller applies as one undo step. A grade that fails with no good round gives no patch: the node
//! is as it was. The rounds are kept in the service for the session only (`docs/35` section 5.7; rule 4): never written anywhere.
//!
//! The service has no Tauri and no command-line types; the app and `ym` give it a [`Core`] and a sink for the [`GradeEvent`]s.

mod graph;
mod material;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use serde_json::Value;
use ym_core::agent_grade::{Availability, brief, catalogue_for, tables_text};
use ym_core::app::Core;
use ym_core::auto_provider::{ProviderState, unavailable_words};
use ym_core::pipeline::{
    GradePicture as CorePicture, MaskFinding, PhotoSource, inner_nodes_with_masks,
};
use ym_core::session::PhotoId;
use ym_core::settings::{DevelopSettings, SettingsPatch};
use ym_gpu::queue::CancelToken;

use crate::grade::{
    GradeAnswer, GradeCancel, GradeError, GradePicture, GradeRound, GradeRunner, GradeText,
};
use crate::schema::{GradeBody, GradeRegion};
use crate::tool::Tool;

use graph::{
    clip, container_graph, edits_between, empty_graph, patch_between, with_inner, with_notes,
};
use material::{Halt, Prepared, Tables, advisor, fit_long_edge, measure, prepare, round_pictures};

/// The rounds after the structure pass (`docs/35` section 5.5).
pub const MAX_ROUNDS: u32 = 6;

/// The long edge of a round's thumbnail in the Rounds tab, in pixels.
pub const THUMBNAIL_PX: usize = 160;

/// The caps of a grade (`docs/35` section 5.5). The tests shorten them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// The rounds after the structure pass: 6.
    pub rounds: u32,
    /// One request: 5 minutes.
    pub request: Duration,
    /// The whole grade: 30 minutes.
    pub total: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            rounds: MAX_ROUNDS,
            request: crate::grade::REQUEST_TIMEOUT,
            total: Duration::from_secs(30 * 60),
        }
    }
}

/// What to grade.
#[derive(Debug, Clone)]
pub struct GradeRequest {
    /// The photo.
    pub photo: PhotoId,
    /// The Reference Grade container (a node of the photo's graph).
    pub node: u32,
    /// **Start over**: the grade begins from an empty inner graph (`docs/35` section 5.8); otherwise from the current one.
    pub start_over: bool,
    /// The person agreed for this run only: `ym grade --auto-provider claude` is the consent for that run (`docs/35` section 7.5).
    /// The app passes `false` and needs the saved `grade_consent`.
    pub consent_for_run: bool,
    /// The caps.
    pub limits: Limits,
}

impl GradeRequest {
    /// A grade of `node` of `photo` with the caps of the spec, from the current inner graph.
    #[must_use]
    pub fn new(photo: PhotoId, node: u32) -> Self {
        Self {
            photo,
            node,
            start_over: false,
            consent_for_run: false,
            limits: Limits::default(),
        }
    }
}

/// Why a grade did not start. The text is the sentence for the person.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StartError {
    /// The photo is not open or not ready.
    #[error("{0}")]
    Photo(String),
    /// The node is not a Reference Grade of the photo.
    #[error("Node {0} is not a Reference Grade of this photo.")]
    NotAContainer(u32),
    /// No reference is chosen.
    #[error("Choose a reference picture first.")]
    NoReference,
    /// The person has not agreed to Reference Grade sending pictures through this program.
    #[error("You haven't agreed to send pictures to {0} for Reference Grade yet.")]
    NoConsent(&'static str),
    /// This node is being graded already.
    #[error("This Reference Grade is already grading.")]
    Busy,
    /// Another grade holds the program (a program takes one grade at a time).
    #[error("Another photo is being graded with {0}. Wait for it to finish, or cancel it.")]
    ProviderBusy(&'static str),
    /// The program cannot be used: not installed, signed out, too old.
    #[error("{0}")]
    Provider(String),
}

/// What the service is doing now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Rendering the before picture, reading the reference and finding the elements.
    Preparing,
    /// A request is with the person's program.
    Asking,
    /// Rendering a candidate graph, its mask pictures and crops.
    Rendering,
    /// Making the tables.
    Measuring,
}

impl Stage {
    /// "Preparing", "Asking Claude Code", "Rendering", "Measuring".
    #[must_use]
    pub fn words(self, tool: Tool) -> String {
        match self {
            Stage::Preparing => "Preparing".to_owned(),
            Stage::Asking => format!("Asking {}", tool.display_name()),
            Stage::Rendering => "Rendering".to_owned(),
            Stage::Measuring => "Measuring".to_owned(),
        }
    }
}

/// A step of the grade, for the card, the panel and `ym`'s stderr.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Progress {
    /// The photo.
    pub photo: PhotoId,
    /// The container.
    pub node: u32,
    /// What the service is doing.
    pub stage: Stage,
    /// The round: 0 is the structure pass.
    pub round: u32,
    /// How many rounds there can be (6).
    pub of: u32,
    /// "Round 3 of 6 · Asking Claude Code", or "Reading the look · Asking Claude Code" for the structure pass, "Preparing".
    pub line: String,
    /// The agent's last sentence (what it changed), once it has said one.
    pub sentence: Option<String>,
}

/// A small picture of a round, 8-bit sRGB.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Thumbnail {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// `width * height * 3` bytes.
    pub rgb: Vec<u8>,
}

/// One round of the history (`docs/35` sections 5.7 and 8.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoundEntry {
    /// The round: 0 is the structure pass.
    pub round: u32,
    /// The agent's sentence: its reading of the look for the structure pass, what it changed after.
    pub sentence: String,
    /// "14 of 16 rows in tolerance; no flags".
    pub summary: String,
    /// The tables raised a flag (the line is amber).
    pub flagged: bool,
    /// The render of the round.
    pub thumbnail: Thumbnail,
    /// This round is what the node holds now.
    pub in_use: bool,
}

/// How a grade ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    /// The agent said it was done.
    Done,
    /// A cap or Cancel ended it; the last good round stays.
    Stopped(StopReason),
    /// A failure; the last good round, or the node as it was, stays.
    Error,
}

/// Why a grade stopped before the agent said it was done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The sixth round was rendered.
    Rounds,
    /// 30 minutes passed.
    Minutes,
    /// The person cancelled (or Yellowmoon is quitting).
    Cancelled,
}

/// The end of a grade.
#[derive(Debug, Clone, PartialEq)]
pub struct GradeResult {
    /// The photo.
    pub photo: PhotoId,
    /// The container.
    pub node: u32,
    /// How it ended.
    pub end: End,
    /// The sentence for the panel: "Graded in 4 rounds", "Stopped after 6 rounds", "Claude Code reported a rate limit. Your grade is
    /// back to round 3.".
    pub message: String,
    /// The round the node holds now: the last good one (0 is the structure pass); `None` when no round got through.
    pub kept_round: Option<u32>,
    /// The look the node's summary now says (the last good round's), empty without one.
    pub summary: String,
    /// The container as one patch (graph, notes, summary), to apply as **one undo step**; `None` when nothing is to change.
    pub patch: Option<SettingsPatch>,
    /// The model that answered last, when the program names one.
    pub model: Option<String>,
    /// The notice for a small model, when one answered (`docs/35` section 7.4).
    pub notice: Option<String>,
}

/// What the service reports while a grade runs.
#[derive(Debug, Clone, PartialEq)]
pub enum GradeEvent {
    /// A step.
    Progress(Progress),
    /// A round got through: its entry for the Rounds tab.
    Round {
        /// The photo.
        photo: PhotoId,
        /// The container.
        node: u32,
        /// The entry.
        entry: RoundEntry,
        /// The container as one patch from what the photo holds now, with this round's inner graph, notes and summary in it: what the
        /// panel shows read-only inside while the grade runs (`docs/35` section 4.3). It is never applied; `None` when the photo can no
        /// longer take the graph (the end says so).
        patch: Option<SettingsPatch>,
        /// The look this round's summary says (the end's `summary` for the same round), cut as the container takes it.
        summary: String,
    },
    /// A notice for the panel: a small model answered.
    Notice {
        /// The photo.
        photo: PhotoId,
        /// The container.
        node: u32,
        /// The sentence.
        text: String,
    },
    /// The grade ended (always the last event).
    Ended(Box<GradeResult>),
}

/// Where events go.
pub type Sink<'a> = &'a (dyn Fn(GradeEvent) + Send + Sync);

/// A round put back by [`GradeService::use_round`].
#[derive(Debug, Clone, PartialEq)]
pub struct UsedRound {
    /// The round.
    pub round: u32,
    /// The container as one patch from what it is now: one undo step.
    pub patch: SettingsPatch,
    /// The summary the round carries.
    pub summary: String,
}

/// Why a round could not be put back.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum UseRoundError {
    /// The service holds no such round (the photo was closed, or the round never was).
    #[error("That round isn't kept any more.")]
    NoRound,
    /// A grade is running.
    #[error("A grade is running. Cancel it first.")]
    Grading,
    /// The photo is not open.
    #[error("{0}")]
    Photo(String),
    /// The round's graph can no longer be used on this photo.
    #[error("{0}")]
    Graph(String),
}

#[derive(Debug, Clone)]
struct Record {
    entry: RoundEntry,
    graph: Value,
    look: String,
}

struct Live {
    cancel: GradeCancel,
    token: CancelToken,
    tool: Tool,
}

#[derive(Default)]
struct State {
    running: BTreeMap<(PhotoId, u32), Live>,
    history: BTreeMap<(PhotoId, u32), Vec<Record>>,
}

/// The grade service: what is running, and the rounds of the session. One per app (or per `ym` run).
#[derive(Default)]
pub struct GradeService {
    state: Mutex<State>,
}

impl std::fmt::Debug for GradeService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GradeService").finish_non_exhaustive()
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The runner for `tool`: the program that provider's advisor found, when it can answer. A program that has not been checked yet is
/// asked to check and waited for up to ten seconds.
///
/// # Errors
///
/// [`StartError::Provider`] with the sentence ("Claude Code isn't installed.", "Claude Code isn't signed in.").
pub fn runner_for(core: &Core, tool: Tool) -> Result<GradeRunner, StartError> {
    program_of(core, tool).map(|path| GradeRunner::new(tool, path))
}

/// [`runner_for`] with the tuning of a test double (its plan and record folder); the app and `ym` never call it.
///
/// # Errors
///
/// As [`runner_for`].
#[doc(hidden)]
pub fn runner_with(
    core: &Core,
    tool: Tool,
    tuning: crate::tool::Tuning,
) -> Result<GradeRunner, StartError> {
    program_of(core, tool).map(|path| GradeRunner::custom(tool, path, tuning))
}

fn program_of(core: &Core, tool: Tool) -> Result<std::path::PathBuf, StartError> {
    let provider = tool.provider();
    let read = |core: &Core| {
        core.auto_status_cached()
            .providers
            .into_iter()
            .find(|p| p.provider == provider)
    };
    let mut status = read(core);
    if status
        .as_ref()
        .is_none_or(|p| p.state == ProviderState::Checking)
    {
        let _ = core.auto_status();
        // The tool's own advisor: the chosen provider of Auto is another matter.
        core.settle_provider(provider, Duration::from_secs(10));
        status = read(core);
    }
    let Some(status) = status else {
        return Err(StartError::Provider(format!(
            "{} isn't installed.",
            tool.display_name()
        )));
    };
    if status.state != ProviderState::Available {
        let words = status.reason.map_or_else(
            || format!("{} can't be used", tool.display_name()),
            |r| unavailable_words(provider, r, status.tool_version.as_deref()),
        );
        return Err(StartError::Provider(format!("{words}.")));
    }
    match status.path {
        Some(path) => Ok(path),
        None => Err(StartError::Provider(format!(
            "{} isn't installed.",
            tool.display_name()
        ))),
    }
}

impl GradeService {
    /// A service with no rounds and no grade running.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Checks that a grade can start and holds its place: the photo is open and the node is a container with a reference, the
    /// person agreed (`grade_consent` of the preferences, or the run's own consent), nothing else is grading this node or using this
    /// program. Nothing starts until [`GradeJob::run`].
    ///
    /// # Errors
    ///
    /// [`StartError`], whose text is the sentence for the person.
    pub fn begin(
        self: &Arc<Self>,
        core: &Core,
        runner: GradeRunner,
        req: GradeRequest,
    ) -> Result<GradeJob, StartError> {
        let tool = runner.tool();
        let view = core
            .session
            .view(req.photo)
            .map_err(|e| StartError::Photo(e.to_string()))?;
        if container_graph(&view.settings, req.node).is_none() {
            return Err(StartError::NotAContainer(req.node));
        }
        if core.reference_held(req.photo, req.node).is_none() {
            return Err(StartError::NoReference);
        }
        let agreed =
            req.consent_for_run || core.preferences_get().grade_consent.get(tool.provider());
        if !agreed {
            return Err(StartError::NoConsent(tool.display_name()));
        }
        let token = CancelToken::new();
        let key = (req.photo, req.node);
        let mut st = lock(&self.state);
        if st.running.contains_key(&key) {
            return Err(StartError::Busy);
        }
        if st.running.values().any(|l| l.tool == tool) {
            return Err(StartError::ProviderBusy(tool.display_name()));
        }
        st.running.insert(
            key,
            Live {
                cancel: runner.canceller(),
                token: token.clone(),
                tool,
            },
        );
        drop(st);
        Ok(GradeJob {
            slot: Slot {
                service: Arc::clone(self),
                key,
            },
            runner,
            req,
            token,
        })
    }

    /// Cancels the grade of a node: the request in flight is stopped and the last good round stays. `false` when none is running.
    pub fn cancel(&self, photo: PhotoId, node: u32) -> bool {
        let st = lock(&self.state);
        let Some(live) = st.running.get(&(photo, node)) else {
            return false;
        };
        live.token.cancel();
        live.cancel.cancel();
        true
    }

    /// Cancels every grade (quitting).
    pub fn cancel_all(&self) {
        for live in lock(&self.state).running.values() {
            live.token.cancel();
            live.cancel.cancel();
        }
    }

    /// Whether a grade of the node is running.
    #[must_use]
    pub fn is_grading(&self, photo: PhotoId, node: u32) -> bool {
        lock(&self.state).running.contains_key(&(photo, node))
    }

    /// The rounds of the node's last grade of this session, oldest first. Memory only.
    #[must_use]
    pub fn rounds(&self, photo: PhotoId, node: u32) -> Vec<RoundEntry> {
        lock(&self.state)
            .history
            .get(&(photo, node))
            .map(|h| h.iter().map(|r| r.entry.clone()).collect())
            .unwrap_or_default()
    }

    /// Lets go of the rounds of a node (it was deleted or ungrouped).
    pub fn forget_node(&self, photo: PhotoId, node: u32) {
        lock(&self.state).history.remove(&(photo, node));
    }

    /// Lets go of every round of a photo (it was closed).
    pub fn forget_photo(&self, photo: PhotoId) {
        lock(&self.state).history.retain(|(p, _), _| *p != photo);
    }

    /// Lets go of every round (the session was closed).
    pub fn forget_all(&self) {
        lock(&self.state).history.clear();
    }

    /// Puts a round of the node's last grade back: the container's patch from what it is now to that round's graph, notes and
    /// summary. The caller applies it as one undo step; the service changes no settings.
    ///
    /// # Errors
    ///
    /// [`UseRoundError`].
    pub fn use_round(
        &self,
        core: &Core,
        photo: PhotoId,
        node: u32,
        round: u32,
    ) -> Result<UsedRound, UseRoundError> {
        if self.is_grading(photo, node) {
            return Err(UseRoundError::Grading);
        }
        let record = lock(&self.state)
            .history
            .get(&(photo, node))
            .and_then(|h| h.iter().find(|r| r.entry.round == round).cloned())
            .ok_or(UseRoundError::NoRound)?;
        let now = core
            .session
            .view(photo)
            .map_err(|e| UseRoundError::Photo(e.to_string()))?
            .settings;
        let next = with_inner(
            &now,
            node,
            &record.graph,
            Some(&record.look),
            &machine(core),
        )
        .map_err(|p| UseRoundError::Graph(p.join(" ")))?;
        let patch = patch_between(&now, &next);
        self.mark_in_use(photo, node, round);
        Ok(UsedRound {
            round,
            patch,
            summary: clip(&record.look, graph::NOTE_MAX),
        })
    }

    fn mark_in_use(&self, photo: PhotoId, node: u32, round: u32) {
        if let Some(h) = lock(&self.state).history.get_mut(&(photo, node)) {
            for r in h {
                r.entry.in_use = r.entry.round == round;
            }
        }
    }

    fn push(&self, photo: PhotoId, node: u32, record: Record) {
        let mut st = lock(&self.state);
        let h = st.history.entry((photo, node)).or_default();
        if record.entry.round == 0 {
            h.clear();
        }
        h.push(record);
    }

    fn last_graph(&self, photo: PhotoId, node: u32) -> Option<Value> {
        lock(&self.state)
            .history
            .get(&(photo, node))
            .and_then(|h| h.last())
            .map(|r| r.graph.clone())
    }
}

/// What this machine can make: the catalogue and the checks of an inner graph use it (`docs/35` section 2.2).
fn machine(core: &Core) -> Availability {
    Availability::of_machine(
        core.renderer.faces_available(),
        core.renderer.mask_support(),
    )
}

/// Holds the node's place in the service; freed when the grade ends, on every path.
struct Slot {
    service: Arc<GradeService>,
    key: (PhotoId, u32),
}

impl Drop for Slot {
    fn drop(&mut self) {
        lock(&self.service.state).running.remove(&self.key);
    }
}

/// A grade that can start: [`GradeService::begin`] made it, [`GradeJob::run`] runs it.
pub struct GradeJob {
    slot: Slot,
    runner: GradeRunner,
    req: GradeRequest,
    token: CancelToken,
}

impl std::fmt::Debug for GradeJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GradeJob")
            .field("photo", &self.req.photo)
            .field("node", &self.req.node)
            .finish_non_exhaustive()
    }
}

/// A candidate that was validated, rendered and measured.
struct Accepted {
    body: GradeBody,
    graph: Value,
    render: CorePicture,
    tables: Tables,
    candidate: PhotoSource,
    model: Option<String>,
}

/// Why a request or its validation failed.
enum Fail {
    Run(GradeError),
    Bad(Vec<String>),
    Cancelled,
    /// The request had only what was left of the grade's time and ran out of it.
    OutOfTime,
}

fn problems_text(problems: &[String]) -> String {
    let mut text = String::from("Yellowmoon could not use your last answer:\n");
    for p in problems {
        text.push_str(&format!("- {p}\n"));
    }
    text.push_str("Answer again with the whole JSON object, corrected.");
    text
}

fn minutes_words(d: Duration) -> String {
    let s = d.as_secs();
    if s.is_multiple_of(60) && s >= 60 {
        let m = s / 60;
        format!("{m} minute{}", if m == 1 { "" } else { "s" })
    } else {
        format!("{s} second{}", if s == 1 { "" } else { "s" })
    }
}

fn rounds_words(n: u32) -> String {
    format!("{n} round{}", if n == 1 { "" } else { "s" })
}

struct Drive<'a> {
    core: &'a Core,
    job: &'a GradeJob,
    sink: Sink<'a>,
    started: Instant,
    tool: Tool,
    available: Availability,
    /// The photo's settings when the grade started: every candidate is the container of these replaced.
    now: DevelopSettings,
    src: PhotoSource,
    prep: Prepared,
    regions: Vec<GradeRegion>,
    records: Vec<Record>,
    model: Option<String>,
    told_small_model: bool,
    notice: Option<String>,
    last_sentence: Option<String>,
}

impl GradeJob {
    /// Runs the grade to its end, blocking, and reports each step to `sink`; the last event is [`GradeEvent::Ended`]. Every
    /// temporary folder the program's runs made is deleted before this returns. The photo's settings are not changed: the result's
    /// patch is for the caller to apply.
    pub fn run(self, core: &Core, sink: Sink<'_>) -> GradeResult {
        let result = self.drive(core, sink);
        sink(GradeEvent::Ended(Box::new(result.clone())));
        result
    }

    fn drive(&self, core: &Core, sink: Sink<'_>) -> GradeResult {
        let (photo, node) = (self.req.photo, self.req.node);
        let tool = self.runner.tool();
        let progress = |stage: Stage, round: u32, sentence: Option<String>| {
            sink(GradeEvent::Progress(Progress {
                photo,
                node,
                stage,
                round,
                of: self.req.limits.rounds,
                line: stage_line(tool, stage, round, self.req.limits.rounds),
                sentence,
            }));
        };
        let nothing = |end: End, message: String| GradeResult {
            photo,
            node,
            end,
            message,
            kept_round: None,
            summary: String::new(),
            patch: None,
            model: None,
            notice: None,
        };
        progress(Stage::Preparing, 0, None);
        let (now, src) = match (
            core.session.view(photo),
            PhotoSource::from_session(&core.session, photo),
        ) {
            (Ok(v), Ok(s)) => (v.settings, s),
            (Err(e), _) | (_, Err(e)) => {
                return nothing(End::Error, format!("The photo can't be graded: {e}."));
            }
        };
        let Some(held) = core.reference_held(photo, node) else {
            return nothing(
                End::Error,
                "The reference is gone. Choose it again.".to_owned(),
            );
        };
        let prep = match prepare(core, &src, &now, node, held.picture(), &self.token) {
            Ok(p) => p,
            Err(Halt::Cancelled) => {
                return nothing(
                    End::Stopped(StopReason::Cancelled),
                    "Cancelled. Nothing was changed.".to_owned(),
                );
            }
            Err(Halt::Failed(why)) => return nothing(End::Error, why),
        };
        let mut drive = Drive {
            core,
            job: self,
            sink,
            started: Instant::now(),
            tool,
            available: machine(core),
            now,
            src,
            prep,
            regions: Vec::new(),
            records: Vec::new(),
            model: None,
            told_small_model: false,
            notice: None,
            last_sentence: None,
        };
        drive.rounds(&nothing)
    }
}

fn stage_line(tool: Tool, stage: Stage, round: u32, of: u32) -> String {
    match (stage, round) {
        (Stage::Preparing, _) => stage.words(tool),
        (_, 0) => format!("Reading the look · {}", stage.words(tool)),
        _ => format!("Round {round} of {of} · {}", stage.words(tool)),
    }
}

impl Drive<'_> {
    fn photo(&self) -> PhotoId {
        self.job.req.photo
    }

    fn node(&self) -> u32 {
        self.job.req.node
    }

    fn progress(&self, stage: Stage, round: u32) {
        let limits = self.job.req.limits;
        (self.sink)(GradeEvent::Progress(Progress {
            photo: self.photo(),
            node: self.node(),
            stage,
            round,
            of: limits.rounds,
            line: stage_line(self.tool, stage, round, limits.rounds),
            sentence: self.last_sentence.clone(),
        }));
    }

    fn cancelled(&self) -> bool {
        self.job.token.is_cancelled()
    }

    fn remaining(&self) -> Duration {
        self.job
            .req
            .limits
            .total
            .saturating_sub(self.started.elapsed())
    }

    /// "Your grade is back to round 3." and its two other forms.
    fn back_to(&self) -> String {
        match self.records.last().map(|r| r.entry.round) {
            Some(0) => "Your grade is back to the structure pass.".to_owned(),
            Some(n) => format!("Your grade is back to round {n}."),
            None => "Your node is as it was before this grade.".to_owned(),
        }
    }

    /// The text parts and pictures every request of the grade carries.
    fn base_round(&self, catalogue: &str, tables: &str) -> GradeRound {
        let mut round = GradeRound::new(brief());
        round = round
            .with_text(GradeText::new("Node catalogue", catalogue))
            .with_text(GradeText::new("Control strengths and hue map", tables))
            .with_picture(GradePicture::new(
                "reference",
                "Reference: the picture to match",
                advisor(&self.prep.reference),
            ))
            .with_picture(GradePicture::new(
                "before",
                "Before: the photo without this node's grade",
                advisor(&self.prep.before),
            ));
        round
    }

    /// The history text of a request: the earlier rounds, then the person's edits.
    fn history_text(&self, edits: &[String]) -> String {
        let mut out = String::new();
        for r in &self.records {
            let what = if r.entry.round == 0 {
                format!("Structure pass: {}", r.entry.sentence)
            } else {
                format!("Round {}: {}", r.entry.round, r.entry.sentence)
            };
            out.push_str(&format!("- {what} ({})\n", r.entry.summary));
        }
        if !edits.is_empty() {
            out.push_str("\nThe person edited your last graph before this grade began:\n");
            for e in edits {
                out.push_str(&format!("- {e}\n"));
            }
            out.push_str(
                "Their edits stand unless they make a gap to the reference worse; if one does, say so in that node's note.\n",
            );
        }
        out
    }

    fn rounds(&mut self, nothing: &dyn Fn(End, String) -> GradeResult) -> GradeResult {
        let req = self.job.req.clone();
        let limits = req.limits;
        let catalogue = match catalogue_for(&self.available) {
            Ok(c) => c.text,
            Err(e) => {
                return nothing(
                    End::Error,
                    format!("The node catalogue could not be made: {e}."),
                );
            }
        };
        let tables_words = match tables_text() {
            Ok(t) => t,
            Err(e) => {
                return nothing(
                    End::Error,
                    format!("The control tables could not be read: {e}."),
                );
            }
        };
        let current = if req.start_over {
            empty_graph()
        } else {
            container_graph(&self.now, req.node).unwrap_or_else(empty_graph)
        };
        let edits = if req.start_over {
            Vec::new()
        } else {
            self.job
                .slot
                .service
                .last_graph(req.photo, req.node)
                .map(|was| edits_between(&was, &current))
                .unwrap_or_default()
        };
        let mut graph_now = current;
        let mut previous: Option<Accepted> = None;
        for round_no in 0..=limits.rounds {
            if self.cancelled() {
                return self.finish(End::Stopped(StopReason::Cancelled), None);
            }
            if self.remaining().is_zero() {
                return self.finish(End::Stopped(StopReason::Minutes), None);
            }
            let mut round = self.base_round(&catalogue, &tables_words);
            round = round.with_text(GradeText::json("Current inner graph", &graph_now));
            match &previous {
                None => {
                    let t = measure(&self.prep, &self.prep.before, &[], true);
                    round = round.with_text(GradeText::new(
                        "Gap table: the before picture against the reference",
                        t.check.as_ref().map(|c| c.gap_text()).unwrap_or_default(),
                    ));
                    round =
                        round.with_text(GradeText::new("This round", self.this_round(0, &edits)));
                    if !edits.is_empty() {
                        round =
                            round.with_text(GradeText::new("History", self.history_text(&edits)));
                    }
                }
                Some(prev) => {
                    self.progress(Stage::Rendering, round_no);
                    let extra = match round_pictures(
                        self.core,
                        &self.prep,
                        &prev.candidate,
                        req.node,
                        &self.job.token,
                    ) {
                        Ok(p) => p,
                        Err(Halt::Cancelled) => {
                            return self.finish(End::Stopped(StopReason::Cancelled), None);
                        }
                        Err(Halt::Failed(why)) => {
                            return self.finish(End::Error, Some(why));
                        }
                    };
                    round = round.with_picture(GradePicture::new(
                        "render",
                        format!("Render: your round {} graph on the photo", round_no - 1),
                        advisor(&prev.render),
                    ));
                    for p in extra {
                        round = round.with_picture(p);
                    }
                    // A People, Subject or Object row that selected nothing is said in words, so that the agent never has to guess
                    // from a black mask picture (`docs/35` decision 94).
                    let empty: Vec<String> = self
                        .core
                        .renderer
                        .mask_findings(
                            &prev.candidate,
                            &inner_nodes_with_masks(&prev.candidate, req.node),
                        )
                        .iter()
                        .map(MaskFinding::sentence)
                        .collect();
                    if !empty.is_empty() {
                        round = round.with_text(GradeText::new(
                            "Mask rows that selected nothing",
                            empty.join("\n"),
                        ));
                    }
                    let text = prev.tables.check.as_ref();
                    round = round.with_text(GradeText::new(
                        "Gap table: the render against the reference",
                        text.map(|c| c.gap_text()).unwrap_or_default(),
                    ));
                    round = round.with_text(GradeText::new(
                        "Shading table: the render against the before picture",
                        text.map(|c| c.shading_text()).unwrap_or_default(),
                    ));
                    round = round.with_text(GradeText::new(
                        "This round",
                        self.this_round(round_no, &edits),
                    ));
                    round = round.with_text(GradeText::new("History", self.history_text(&edits)));
                }
            }
            self.progress(Stage::Asking, round_no);
            let accepted = match self.ask(&round, round_no) {
                Ok(a) => a,
                Err(Fail::Cancelled) => {
                    return self.finish(End::Stopped(StopReason::Cancelled), None);
                }
                Err(Fail::OutOfTime) => {
                    return self.finish(End::Stopped(StopReason::Minutes), None);
                }
                Err(Fail::Run(GradeError::Timeout { .. })) if self.remaining().is_zero() => {
                    return self.finish(End::Stopped(StopReason::Minutes), None);
                }
                Err(Fail::Run(GradeError::Cancelled)) => {
                    return self.finish(End::Stopped(StopReason::Cancelled), None);
                }
                Err(Fail::Run(e)) => {
                    let words = e.words(self.tool);
                    return self.finish(End::Error, Some(format!("{words}. {}", self.back_to())));
                }
                Err(Fail::Bad(problems)) => {
                    let first = problems.first().map_or("", String::as_str);
                    let first = first.trim().trim_end_matches('.');
                    let words = format!(
                        "{} sent a graph Yellowmoon can't use: {first}",
                        self.tool.display_name()
                    );
                    return self.finish(End::Error, Some(format!("{words}. {}", self.back_to())));
                }
            };
            self.keep(&accepted, round_no);
            let said_done = accepted.body.done && round_no >= 1;
            graph_now = accepted.graph.clone();
            if said_done {
                return self.finish(End::Done, None);
            }
            if round_no >= limits.rounds {
                return self.finish(End::Stopped(StopReason::Rounds), None);
            }
            previous = Some(accepted);
        }
        self.finish(End::Stopped(StopReason::Rounds), None)
    }

    fn this_round(&self, round_no: u32, edits: &[String]) -> String {
        let rounds = self.job.req.limits.rounds;
        let mut text = if round_no == 0 {
            format!(
                "This is the structure pass. Answer your reading of the look, your pairing of the elements and the first inner graph, with `done` false. You will have up to {rounds} rounds to refine it."
            )
        } else {
            format!(
                "This is round {round_no} of {rounds}. The Render picture is the graph you sent last; the tables measure it. Answer the next whole inner graph. Set `done` when no row needs more work, with a reason for every row that stays flagged. The grade ends after round {rounds}."
            )
        };
        if self.prep.grey {
            text.push_str("\nThe reference has no colour: match it in black and white.");
        }
        if round_no == 0 && !edits.is_empty() {
            text.push_str("\nThe inner graph above includes the person's own edits; the History says what they changed.");
        }
        text
    }

    /// One request with its one repair try, and the answer validated, rendered and measured.
    fn ask(&mut self, base: &GradeRound, round_no: u32) -> Result<Accepted, Fail> {
        let mut problems_before: Option<String> = None;
        for attempt in 0..2 {
            if self.cancelled() {
                return Err(Fail::Cancelled);
            }
            let mut round = base.clone();
            if let Some(text) = &problems_before {
                round = round.with_text(GradeText::new(
                    "Problems with your last answer",
                    text.clone(),
                ));
            }
            // A request never gets more than what is left of the grade. One that was cut that way and
            // ran out of time was ended by the grade's cap, not by its own 5 minutes.
            let request = self.job.req.limits.request;
            let cut = self.remaining() < request;
            round.timeout = request.min(self.remaining()).max(Duration::from_secs(1));
            self.progress(Stage::Asking, round_no);
            let answer = match self.job.runner.run(&round) {
                Ok(a) => a,
                Err(GradeError::Cancelled) => return Err(Fail::Cancelled),
                Err(GradeError::Timeout { .. }) if cut => return Err(Fail::OutOfTime),
                Err(e) if e.is_repairable() && attempt == 0 => {
                    problems_before = e.repair_text();
                    continue;
                }
                Err(e) => return Err(Fail::Run(e)),
            };
            if self.cancelled() {
                return Err(Fail::Cancelled);
            }
            match self.validate(answer, round_no) {
                Ok(accepted) => return Ok(accepted),
                Err(Fail::Bad(problems)) if attempt == 0 => {
                    problems_before = Some(problems_text(&problems));
                }
                Err(other) => return Err(other),
            }
        }
        Err(Fail::Bad(vec!["the answer could not be used".to_owned()]))
    }

    /// The answer's graph checked, rendered and measured.
    fn validate(&mut self, answer: GradeAnswer, round_no: u32) -> Result<Accepted, Fail> {
        let GradeAnswer { body, model, .. } = answer;
        let graph = with_notes(&body.graph, &body.notes);
        let settings = with_inner(
            &self.now,
            self.node(),
            &graph,
            Some(&body.look),
            &self.available,
        )
        .map_err(Fail::Bad)?;
        self.progress(Stage::Rendering, round_no);
        let candidate = self.src.with_settings(settings);
        let render = self
            .core
            .renderer
            .grade_picture(
                &candidate,
                ym_core::pipeline::GRADE_PICTURE_PX,
                &self.job.token,
            )
            .map_err(|e| match Halt::from(e) {
                Halt::Cancelled => Fail::Cancelled,
                Halt::Failed(_) => Fail::Bad(vec![
                    "The graph could not be rendered on this photo.".to_owned(),
                ]),
            })?;
        self.progress(Stage::Measuring, round_no);
        for r in &body.regions {
            self.regions.retain(|old| old.name != r.name);
            self.regions.push(r.clone());
        }
        let tables = measure(&self.prep, &render, &self.regions, false);
        Ok(Accepted {
            body,
            graph,
            render,
            tables,
            candidate,
            model,
        })
    }

    /// Records a round that got through: the history, the event, the notice for a small model.
    fn keep(&mut self, a: &Accepted, round_no: u32) {
        let sentence = if round_no == 0 || a.body.changed.trim().is_empty() {
            a.body.look.trim().to_owned()
        } else {
            a.body.changed.trim().to_owned()
        };
        self.last_sentence = Some(sentence.clone());
        let thumb = fit_long_edge(&a.render, THUMBNAIL_PX);
        let entry = RoundEntry {
            round: round_no,
            sentence,
            summary: a.tables.line(),
            flagged: a.tables.flagged(),
            thumbnail: Thumbnail {
                width: thumb.width,
                height: thumb.height,
                rgb: thumb.rgb,
            },
            in_use: false,
        };
        let record = Record {
            entry: entry.clone(),
            graph: a.graph.clone(),
            look: a.body.look.clone(),
        };
        self.job
            .slot
            .service
            .push(self.photo(), self.node(), record.clone());
        self.records.push(record);
        let live = self.core.session.view(self.photo()).ok().and_then(|v| {
            with_inner(
                &v.settings,
                self.node(),
                &a.graph,
                Some(&a.body.look),
                &self.available,
            )
            .ok()
            .map(|next| patch_between(&v.settings, &next))
        });
        (self.sink)(GradeEvent::Round {
            photo: self.photo(),
            node: self.node(),
            entry,
            patch: live,
            summary: clip(&a.body.look, graph::NOTE_MAX),
        });
        if a.model.is_some() {
            self.model.clone_from(&a.model);
        }
        let small = a.model.as_deref().is_some_and(crate::grade::is_haiku_class);
        if small && !self.told_small_model {
            self.told_small_model = true;
            let name = self.tool.display_name();
            let text = format!(
                "{name} answered with a small model. Grades are much better with Sonnet or Opus; change the model in {name}."
            );
            self.notice = Some(text.clone());
            (self.sink)(GradeEvent::Notice {
                photo: self.photo(),
                node: self.node(),
                text,
            });
        }
    }

    /// The end: the last good round as one patch, and the sentence.
    fn finish(&mut self, end: End, error: Option<String>) -> GradeResult {
        let (photo, node) = (self.photo(), self.node());
        let limits = self.job.req.limits;
        let kept = self.records.last().cloned();
        let mut end = end;
        let mut message = match (end, &error) {
            (End::Done, _) => {
                let n = kept.as_ref().map_or(0, |r| r.entry.round);
                format!("Graded in {}", rounds_words(n))
            }
            (End::Stopped(StopReason::Rounds), _) => {
                format!("Stopped after {}", rounds_words(limits.rounds))
            }
            (End::Stopped(StopReason::Minutes), _) => {
                format!("Stopped after {}", minutes_words(limits.total))
            }
            (End::Stopped(StopReason::Cancelled), _) => match &kept {
                Some(r) if r.entry.round == 0 => {
                    "Cancelled. Your grade is at the structure pass.".to_owned()
                }
                Some(r) => format!("Cancelled. Your grade is at round {}.", r.entry.round),
                None => "Cancelled. Nothing was changed.".to_owned(),
            },
            (End::Error, Some(why)) => why.clone(),
            (End::Error, None) => format!("The grade failed. {}", self.back_to()),
        };
        // The container as it is now, with the last good round in it.
        let mut patch = None;
        let mut summary = String::new();
        if let Some(record) = &kept {
            let fresh = self.core.session.view(photo).map(|v| v.settings);
            match fresh {
                Ok(now) => match with_inner(
                    &now,
                    node,
                    &record.graph,
                    Some(&record.look),
                    &self.available,
                ) {
                    Ok(next) => {
                        let p = patch_between(&now, &next);
                        if !p.is_empty() {
                            patch = Some(p);
                        }
                        summary = clip(&record.look, graph::NOTE_MAX);
                        self.job
                            .slot
                            .service
                            .mark_in_use(photo, node, record.entry.round);
                    }
                    Err(problems) => {
                        end = End::Error;
                        message = format!(
                            "The grade could not be put in the node: {}",
                            problems.join(" ")
                        );
                    }
                },
                Err(e) => {
                    end = End::Error;
                    message = format!("The photo can't be graded any more: {e}.");
                }
            }
        }
        GradeResult {
            photo,
            node,
            end,
            message,
            kept_round: kept.map(|r| r.entry.round),
            summary,
            patch,
            model: self.model.clone(),
            notice: self.notice.clone(),
        }
    }
}
