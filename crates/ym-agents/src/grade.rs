//! The round request of Reference Grade (`docs/35` sections 5.2, 5.6 and 7): one stateless grading
//! round, run through the person's own Claude Code or `agy`.
//!
//! A [`GradeRound`] carries everything a round needs, every time: the brief (`system`), the text parts
//! (the catalogue, the tables, the current inner graph as JSON, the history) and many labelled pictures.
//! [`GradeRunner::run`] starts the program once, in a private temporary folder, and returns the agent's
//! answer checked against the answer's schema ([`GradeAnswer`]) or a typed [`GradeError`]. No program
//! session is kept between rounds; the folder is deleted on every path (success, error, time-out and
//! cancel).
//!
//! What this module does **not** do: build the pictures or the texts (AG-06, AG-07 and AG-09 do), check
//! the inner graph against the core's rules, repair a malformed answer, revert a grade or count rounds
//! and minutes across rounds (AG-09). It uses the process runner, the environment profiles, the
//! redaction and the temporary folders of Auto grading, but none of its advisors: a grade holds no
//! breaker and no probe, so its failures never count toward Auto's breaker (`docs/35` section 16,
//! decision 17). The caller holds the provider's concurrency slot for the length of the grade.

use std::collections::HashSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::Duration;

use base64::Engine;
use serde_json::{Value, json};
use ym_core::apple_auto::{AdvisorPicture, FailureKind};

use crate::advisor::Fail;
use crate::jpeg;
use crate::process::{CancelSource, EnvProfile, RunOutput, RunSpec, message, run};
use crate::schema::{self, GradeBody};
use crate::tool::{Tool, Tuning};
use crate::{agy, claude};

/// The hard stop of one request (`docs/35` section 5.5): 5 minutes.
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);

/// The most pictures a round sends (`docs/35` section 5.2).
pub const MAX_PICTURES: usize = 16;

/// The most bytes of standard input a request may hold (`research/cli-auto-2026-10-26.md` section 2.2:
/// Claude Code takes 10 MB). A round of 16 JPEGs at 768 px is about 3 MB.
pub const MAX_STDIN_BYTES: usize = 10 * 1024 * 1024;

/// The longest prompt `agy` is given as an argument (a single argument is limited to 128 KB on Linux,
/// and a long catalogue is possible). A longer text goes in `request.md` in the working folder, named
/// with `@` in the prompt.
pub const AGY_PROMPT_MAX_BYTES: usize = 100_000;

/// The line after the pictures (Claude Code).
const REQUEST_LINE: &str =
    "Grade this photo against the reference. Answer only with the JSON object of the answer form.";

/// A titled text of the request: the catalogue, a table, the current inner graph, the history.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GradeText {
    /// The heading the agent reads.
    pub heading: String,
    /// The text.
    pub body: String,
}

impl GradeText {
    /// A text part.
    #[must_use]
    pub fn new(heading: impl Into<String>, body: impl Into<String>) -> Self {
        Self {
            heading: heading.into(),
            body: body.into(),
        }
    }

    /// A part whose body is `value` as compact JSON (the current inner graph).
    #[must_use]
    pub fn json(heading: impl Into<String>, value: &Value) -> Self {
        Self::new(heading, value.to_string())
    }
}

/// One picture of the request: the reference, the before picture, the current render, a mask picture,
/// a crop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GradePicture {
    /// The file stem `agy` finds it by (`reference`, `before`, `render`, `mask-2`, `person-1`):
    /// lower-case letters, digits and `-`, at most 40, never `request`, and unique in a round.
    pub name: String,
    /// The label the agent reads before the picture ("Reference", "Mask of node 2").
    pub label: String,
    /// The picture, 8-bit sRGB; the round encodes it (`jpeg.rs`: JPEG 4:4:4, quality 92, no metadata).
    pub picture: AdvisorPicture,
}

impl GradePicture {
    /// A picture of the round.
    #[must_use]
    pub fn new(name: impl Into<String>, label: impl Into<String>, picture: AdvisorPicture) -> Self {
        Self {
            name: name.into(),
            label: label.into(),
            picture,
        }
    }
}

/// Everything one round sends (`docs/35` section 7.1).
#[derive(Debug, Clone)]
pub struct GradeRound {
    /// The brief (`docs/35` section 6.5): the system prompt.
    pub system: String,
    /// The texts, in the order the agent reads them.
    pub text: Vec<GradeText>,
    /// The pictures, in the order the agent sees them; at most [`MAX_PICTURES`].
    pub pictures: Vec<GradePicture>,
    /// The answer's JSON Schema, when it is built with the catalogue; `None` is
    /// [`schema::grade_schema_text`].
    pub schema: Option<String>,
    /// The time limit of this request ([`REQUEST_TIMEOUT`]).
    pub timeout: Duration,
}

impl GradeRound {
    /// A round with the brief, nothing else, the default schema and the 5 minutes of the spec.
    #[must_use]
    pub fn new(system: impl Into<String>) -> Self {
        Self {
            system: system.into(),
            text: Vec::new(),
            pictures: Vec::new(),
            schema: None,
            timeout: REQUEST_TIMEOUT,
        }
    }

    /// Adds a text part.
    #[must_use]
    pub fn with_text(mut self, part: GradeText) -> Self {
        self.text.push(part);
        self
    }

    /// Adds a picture.
    #[must_use]
    pub fn with_picture(mut self, picture: GradePicture) -> Self {
        self.pictures.push(picture);
        self
    }

    /// The schema the answer is read against.
    #[must_use]
    pub fn schema_text(&self) -> &str {
        self.schema
            .as_deref()
            .unwrap_or_else(|| schema::grade_schema_text())
    }

    /// The texts as one: each part as `## heading`, a blank line and its body.
    #[must_use]
    pub fn text_block(&self) -> String {
        let mut out = String::new();
        for part in &self.text {
            if part.body.trim().is_empty() {
                continue;
            }
            out.push_str(&format!(
                "## {}\n\n{}\n\n",
                part.heading.trim(),
                part.body.trim_end()
            ));
        }
        out
    }

    /// Checks what can be checked before anything is started.
    fn check(&self) -> Result<(), GradeError> {
        if self.system.trim().is_empty() {
            return Err(GradeError::Invalid("the brief is empty".to_owned()));
        }
        if self.pictures.is_empty() {
            return Err(GradeError::Invalid(
                "a round needs at least one picture".to_owned(),
            ));
        }
        if self.pictures.len() > MAX_PICTURES {
            return Err(GradeError::Invalid(format!(
                "a round sends at most {MAX_PICTURES} pictures, not {}",
                self.pictures.len()
            )));
        }
        let mut seen = HashSet::new();
        for p in &self.pictures {
            let ok = !p.name.is_empty()
                && p.name.len() <= 40
                && p.name != "request"
                && p.name
                    .starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit())
                && p.name
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-');
            if !ok {
                return Err(GradeError::Invalid(format!(
                    "{:?} is not a picture name (lower-case letters, digits and -)",
                    p.name
                )));
            }
            if !seen.insert(p.name.as_str()) {
                return Err(GradeError::Invalid(format!(
                    "two pictures are named {:?}",
                    p.name
                )));
            }
            if p.label.trim().is_empty() {
                return Err(GradeError::Invalid(format!(
                    "the picture {:?} has no label",
                    p.name
                )));
            }
        }
        Ok(())
    }
}

/// What the agent answered, checked against the schema.
#[derive(Debug, Clone, PartialEq)]
pub struct GradeAnswer {
    /// The answer: the whole inner graph, a note per node, the sentences, `done` and the reasons.
    pub body: GradeBody,
    /// The id of the model that answered, where the program says (Claude Code does; `agy`'s envelope
    /// names none). For the notice of `docs/35` section 7.4, see [`is_haiku_class`].
    pub model: Option<String>,
    /// The program that answered.
    pub tool: Tool,
}

impl GradeAnswer {
    /// Whether a Haiku-class model answered (the panel then says so and the grade goes on).
    #[must_use]
    pub fn is_haiku_class(&self) -> bool {
        self.model.as_deref().is_some_and(is_haiku_class)
    }
}

/// Whether a model id names a Haiku-class model (`docs/35` section 7.4): the id, in any case, contains
/// `haiku` (`claude-haiku-4-5`, `claude-3-5-haiku-20241022`, `haiku`).
#[must_use]
pub fn is_haiku_class(model_id: &str) -> bool {
    model_id.to_ascii_lowercase().contains("haiku")
}

/// How a round failed. The kinds are those Auto grading tells apart (`docs/22` section 9.1), as the
/// grade needs them (`docs/35` section 5.4): [`GradeError::Malformed`] is the one the repair try is for,
/// and every other kind but [`GradeError::Cancelled`] stops the grade.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GradeError {
    /// The request itself is wrong (no picture, too many, a bad name); nothing was started.
    #[error("the request is not valid: {0}")]
    Invalid(String),
    /// A temporary folder or file could not be made.
    #[error("{0}")]
    Io(String),
    /// No answer within the request's time limit; the program and its children were killed.
    #[error("no answer within {seconds} seconds")]
    Timeout {
        /// The limit that ran out.
        seconds: u64,
    },
    /// The program reported a rate limit.
    #[error("rate limited")]
    RateLimited,
    /// The program is not signed in (also when it became signed out during the grade).
    #[error("not signed in")]
    NotSignedIn,
    /// The model refused.
    #[error("the model refused")]
    Refused,
    /// The program could not be started, crashed, exited with an error or produced no answer.
    #[error("{0}")]
    Crashed(String),
    /// The answer is not in the answer form: the problems in plain words, for the repair try.
    #[error("the answer is not in the answer form: {}", .0.join("; "))]
    Malformed(Vec<String>),
    /// The round was cancelled (or the app is quitting): nothing is kept of it.
    #[error("the request was cancelled")]
    Cancelled,
}

impl GradeError {
    /// The failure kind of Auto grading this error is, or `None` for a cancel.
    #[must_use]
    pub fn kind(&self) -> Option<FailureKind> {
        match self {
            Self::Invalid(_) | Self::Io(_) => Some(FailureKind::Other),
            Self::Timeout { .. } => Some(FailureKind::Timeout),
            Self::RateLimited => Some(FailureKind::RateLimited),
            Self::NotSignedIn => Some(FailureKind::NotSignedIn),
            Self::Refused => Some(FailureKind::Refused),
            Self::Crashed(_) => Some(FailureKind::CliFailed),
            Self::Malformed(_) => Some(FailureKind::BadAnswer),
            Self::Cancelled => None,
        }
    }

    /// Whether the one repair try of `docs/35` section 5.4 applies: only a malformed answer.
    #[must_use]
    pub fn is_repairable(&self) -> bool {
        matches!(self, Self::Malformed(_))
    }

    /// The problems of a malformed answer as one text the agent can be given back ("The answer did not
    /// match the form: at graph.links: ..."), one per line; `None` for any other error.
    #[must_use]
    pub fn repair_text(&self) -> Option<String> {
        match self {
            Self::Malformed(problems) => {
                let mut text = String::from("Your last answer did not match the answer form:\n");
                for p in problems {
                    text.push_str(&format!("- {p}\n"));
                }
                text.push_str("Answer again with the whole JSON object, corrected.");
                Some(text)
            }
            _ => None,
        }
    }

    /// What happened, as a clause for the panel ("Claude Code reported a rate limit"; the caller adds
    /// "Your grade is back to round 3."). Timeouts say the limit as minutes when it is a whole number.
    #[must_use]
    pub fn words(&self, tool: Tool) -> String {
        let name = tool.display_name();
        match self {
            Self::Timeout { seconds } if seconds % 60 == 0 => {
                let m = seconds / 60;
                format!(
                    "{name} gave no answer within {m} minute{}",
                    if m == 1 { "" } else { "s" }
                )
            }
            Self::Timeout { seconds } => format!("{name} gave no answer within {seconds} seconds"),
            Self::RateLimited => format!("{name} reported a rate limit"),
            Self::NotSignedIn => format!("{name} isn't signed in"),
            Self::Refused => format!("{name} refused"),
            Self::Crashed(why) if why.trim().is_empty() => format!("{name} reported an error"),
            Self::Crashed(why) => format!("{name} reported an error: {why}"),
            Self::Malformed(_) => format!("{name} answered in a form Yellowmoon can't read"),
            Self::Invalid(why) => format!("The grade could not start: {why}"),
            Self::Io(why) => format!("The grade could not start: {why}"),
            Self::Cancelled => "The grade was cancelled".to_owned(),
        }
    }

    fn from_fail(fail: Fail, timeout: Duration) -> Self {
        match fail {
            Fail::Cancelled => Self::Cancelled,
            Fail::Failed(kind, text) => match kind {
                FailureKind::Timeout => Self::Timeout {
                    seconds: timeout.as_secs(),
                },
                FailureKind::RateLimited => Self::RateLimited,
                FailureKind::NotSignedIn => Self::NotSignedIn,
                FailureKind::Refused => Self::Refused,
                FailureKind::BadAnswer => Self::Malformed(vec![text]),
                _ => Self::Crashed(text),
            },
        }
    }
}

/// Cancels the rounds of one [`GradeRunner`] from another thread: the cancel button, Esc and quitting.
/// Cheap to clone.
#[derive(Debug, Clone)]
pub struct GradeCancel {
    source: CancelSource,
}

impl GradeCancel {
    /// Ends every round that started before this call: the program's process group is told to stop
    /// **before this returns** (`SIGTERM`, then `SIGKILL` after 2 s; a job object on Windows), the run
    /// returns [`GradeError::Cancelled`] and its temporary folder is deleted. A round started after
    /// is not affected.
    pub fn cancel(&self) {
        self.source.cancel();
    }
}

/// Runs grading rounds through one of the person's programs. One runner per grade: [`GradeRunner::canceller`]
/// stops that grade and no other work, so cancelling a grade never touches Auto grading.
#[derive(Debug)]
pub struct GradeRunner {
    tool: Tool,
    program: PathBuf,
    tuning: Tuning,
    cancel: CancelSource,
}

impl GradeRunner {
    /// A runner for `tool`, found at `program` (the path its advisor discovered:
    /// `AdvisorDetails::path`).
    #[must_use]
    pub fn new(tool: Tool, program: PathBuf) -> Self {
        Self::custom(tool, program, Tuning::for_tool(tool))
    }

    /// Any tuning (the tests name a double's scenario, a temporary folder to look for leftovers in).
    /// Only `extra_env`, `model` and `temp_dir` are read; the time limit is the round's.
    #[doc(hidden)]
    #[must_use]
    pub fn custom(tool: Tool, program: PathBuf, tuning: Tuning) -> Self {
        Self {
            tool,
            program,
            tuning,
            cancel: CancelSource::new(),
        }
    }

    /// The program this runner starts.
    #[must_use]
    pub fn tool(&self) -> Tool {
        self.tool
    }

    /// A handle that cancels this runner's rounds from another thread.
    #[must_use]
    pub fn canceller(&self) -> GradeCancel {
        GradeCancel {
            source: self.cancel.clone(),
        }
    }

    /// Cancels the rounds in flight; as [`GradeCancel::cancel`].
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// The model a developer named (`YELLOWMOON_CLAUDE_MODEL`, `YELLOWMOON_AGY_MODEL`); `None` in
    /// production, which passes no model (`docs/35` section 7.4).
    fn named_model(&self) -> Option<String> {
        let var = match self.tool {
            Tool::Claude => "YELLOWMOON_CLAUDE_MODEL",
            Tool::Agy => "YELLOWMOON_AGY_MODEL",
        };
        self.tuning
            .model
            .clone()
            .or_else(|| std::env::var(var).ok())
            .filter(|m| !m.trim().is_empty())
    }

    /// One round, blocking until the program answers, fails, runs out of time or is cancelled. A
    /// round is stateless: it carries all it needs.
    pub fn run(&self, round: &GradeRound) -> Result<GradeAnswer, GradeError> {
        round.check()?;
        let mut jpegs = Vec::with_capacity(round.pictures.len());
        for p in &round.pictures {
            let bytes = jpeg::encode(&p.picture)
                .map_err(|e| GradeError::Invalid(format!("the picture {:?}: {e}", p.name)))?;
            jpegs.push(bytes);
        }
        let io = |what: &str, e: std::io::Error| {
            GradeError::Io(message(&format!("could not {what}: {e}")))
        };
        // Deleted when it drops: after the run has ended, on every path out of this function.
        let workdir = self
            .tuning
            .workdir()
            .map_err(|e| io("make a temporary folder", e))?;
        let schema_text = round.schema_text();
        // A schema that does not compile is the caller's mistake: found before a program is started.
        schema::check_grade_schema(schema_text).map_err(GradeError::Invalid)?;

        let (spec, agy_limits) = match self.tool {
            Tool::Claude => {
                let instructions = workdir.input().join("instructions.txt");
                std::fs::write(&instructions, round.system.as_bytes())
                    .map_err(|e| io("write the brief", e))?;
                let stdin = claude_stdin(round, &jpegs);
                if stdin.len() > MAX_STDIN_BYTES {
                    return Err(GradeError::Invalid(format!(
                        "the request is {} MB, more than the 10 MB a request may hold",
                        stdin.len() / (1024 * 1024)
                    )));
                }
                let spec = RunSpec::new(&self.program, workdir.cwd(), EnvProfile::Claude)
                    .args(claude_arguments(
                        self.named_model().as_deref(),
                        &instructions,
                        schema_text,
                    ))
                    .stdin(stdin);
                (spec, None)
            }
            Tool::Agy => {
                let mut names = Vec::new();
                for (p, bytes) in round.pictures.iter().zip(&jpegs) {
                    let file = format!("{}.jpg", p.name);
                    std::fs::write(workdir.cwd().join(&file), bytes)
                        .map_err(|e| io("write a picture", e))?;
                    names.push((file, p.label.clone()));
                }
                let schema_file = workdir.input().join("schema.json");
                std::fs::write(&schema_file, schema_text).map_err(|e| io("write the schema", e))?;
                let mut prompt = agy_prompt(round, &names, schema_text, false);
                if prompt.len() > AGY_PROMPT_MAX_BYTES {
                    // The long text goes to a file in the folder; unverified, like the `@` mention.
                    std::fs::write(
                        workdir.cwd().join("request.md"),
                        agy_text(round, schema_text),
                    )
                    .map_err(|e| io("write the request", e))?;
                    prompt = agy_prompt(round, &names, schema_text, true);
                }
                let print_timeout = round
                    .timeout
                    .saturating_sub(Duration::from_secs(10))
                    .max(Duration::from_secs(1));
                let own_limit = round
                    .timeout
                    .saturating_sub(Duration::from_secs(15))
                    .max(Duration::from_secs(1));
                let spec = RunSpec::new(&self.program, workdir.cwd(), EnvProfile::Agy).args(
                    agy_arguments(
                        &prompt,
                        &schema_file,
                        print_timeout,
                        self.named_model().as_deref(),
                    ),
                );
                (spec, Some(own_limit))
            }
        };
        let spec = spec
            .timeout(round.timeout)
            .cancel(self.cancel.token())
            .extra_env(self.tuning.extra_env.clone());
        let output = run(spec);
        let result = self.read(&output, agy_limits, round);
        drop(workdir);
        result
    }

    /// What the program printed, as a checked answer or an error.
    fn read(
        &self,
        output: &RunOutput,
        agy_own_limit: Option<Duration>,
        round: &GradeRound,
    ) -> Result<GradeAnswer, GradeError> {
        let (structured, model) = match self.tool {
            Tool::Claude => claude::structured_of(output),
            Tool::Agy => agy::structured_of(output, agy_own_limit.unwrap_or(Duration::MAX), None)
                .map(|v| (v, None)),
        }
        .map_err(|f| GradeError::from_fail(f, round.timeout))?;
        let body = schema::parse_grade(&structured, round.schema.as_deref())
            .map_err(GradeError::Malformed)?;
        Ok(GradeAnswer {
            body,
            model,
            tool: self.tool,
        })
    }
}

/// The argument list of a grading round for Claude Code (`docs/35` section 7.2): Auto's
/// (`docs/22` section 7.2) with no `--effort`, and no `--model` unless a developer named one.
fn claude_arguments(
    model: Option<&str>,
    instructions_file: &Path,
    schema_text: &str,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = [
        "-p",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--verbose",
        "--safe-mode",
        "--tools",
        "",
        "--no-session-persistence",
        "--max-turns",
        "3",
    ]
    .iter()
    .map(OsString::from)
    .collect();
    if let Some(model) = model {
        args.push("--model".into());
        args.push(model.into());
    }
    args.push("--system-prompt-file".into());
    args.push(instructions_file.as_os_str().to_owned());
    args.extend(
        [
            "--json-schema",
            schema_text,
            "--disable-slash-commands",
            "--strict-mcp-config",
        ]
        .iter()
        .map(OsString::from),
    );
    args
}

/// The one line of standard input: a user message of the texts, then for each picture its label and the
/// image, then the request line (`docs/35` section 7.2).
fn claude_stdin(round: &GradeRound, jpegs: &[Vec<u8>]) -> Vec<u8> {
    let mut content: Vec<Value> = Vec::new();
    let text = round.text_block();
    if !text.trim().is_empty() {
        content.push(json!({"type": "text", "text": text.trim_end()}));
    }
    for (p, bytes) in round.pictures.iter().zip(jpegs) {
        content.push(
            json!({"type": "text", "text": format!("{}:", p.label.trim().trim_end_matches(':'))}),
        );
        content.push(json!({"type": "image", "source": {
            "type": "base64", "media_type": "image/jpeg",
            "data": base64::engine::general_purpose::STANDARD.encode(bytes)}}));
    }
    content.push(json!({"type": "text", "text": REQUEST_LINE}));
    let mut line =
        json!({"type": "user", "message": {"role": "user", "content": content}}).to_string();
    line.push('\n');
    line.into_bytes()
}

/// The texts of an `agy` request: the brief, the texts and the answer form.
fn agy_text(round: &GradeRound, schema_text: &str) -> String {
    format!(
        "{}\n\n{}Answer form (JSON Schema):\n{schema_text}\n",
        round.system.trim_end(),
        round.text_block()
    )
}

/// The prompt of a grading round for `agy` (`docs/35` section 7.3): the first line is fixed so that the
/// brief never begins with `-` or `/`; the pictures are named with `@` and also in words, so that the
/// program's file viewer finds them if the mention does not attach them; the text follows, inline or as
/// `@request.md`.
fn agy_prompt(
    round: &GradeRound,
    files: &[(String, String)],
    schema_text: &str,
    in_file: bool,
) -> String {
    let mut prompt = String::from(
        "You will grade one photograph against a reference. Follow these instructions.\n\n",
    );
    if in_file {
        prompt.push_str(
            "The instructions, the tables and the answer form are in @request.md in the current folder. Read that file first.\n\n",
        );
    } else {
        prompt.push_str(&agy_text(round, schema_text));
        prompt.push('\n');
    }
    prompt.push_str("The pictures, each a file in the current folder:\n");
    for (file, label) in files {
        prompt.push_str(&format!("- @{file}: {}\n", label.trim()));
    }
    prompt.push_str(
        "\nLook only at those files. Do not open, read, write or run anything else, and use no tool but the one that shows you the pictures. Grade this photo against the reference. Answer only with the JSON object of the answer form, as your final structured answer.\n",
    );
    prompt
}

/// The argument list of a grading round for `agy` (`docs/35` section 7.3): Auto's (`docs/22`
/// section 8.2) with no `--effort`, no `--model` unless a developer named one, and a `--print-timeout`
/// just under the request's.
fn agy_arguments(
    prompt: &str,
    schema_file: &Path,
    print_timeout: Duration,
    model: Option<&str>,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = vec![
        "-p".into(),
        prompt.into(),
        "--output-format".into(),
        "json".into(),
        "--json-schema".into(),
        schema_file.as_os_str().to_owned(),
        "--print-timeout".into(),
        format!("{}s", print_timeout.as_secs()).into(),
        "--disable-slash-commands".into(),
        "--sandbox".into(),
    ];
    if let Some(model) = model {
        args.push("--model".into());
        args.push(model.into());
    }
    args
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture() -> AdvisorPicture {
        AdvisorPicture {
            width: 8,
            height: 8,
            rgb: vec![90; 8 * 8 * 3],
        }
    }

    fn round() -> GradeRound {
        GradeRound::new("You are a colourist.")
            .with_text(GradeText::new("Catalogue", "corrector: ..."))
            .with_text(GradeText::json("Graph", &json!({"items": [], "links": []})))
            .with_picture(GradePicture::new("reference", "Reference", picture()))
            .with_picture(GradePicture::new("before", "Before:", picture()))
    }

    #[test]
    fn haiku_class_is_found_by_name() {
        for id in [
            "claude-haiku-4-5",
            "claude-3-5-haiku-20241022",
            "HAIKU",
            "haiku",
        ] {
            assert!(is_haiku_class(id), "{id}");
        }
        for id in ["claude-sonnet-5-5", "claude-opus-4-7", "default", ""] {
            assert!(!is_haiku_class(id), "{id}");
        }
    }

    #[test]
    fn a_bad_request_is_refused_before_anything_starts() {
        let mut r = round();
        r.system = " ".into();
        assert!(matches!(r.check(), Err(GradeError::Invalid(_))));
        let mut r = round();
        r.pictures.clear();
        assert!(matches!(r.check(), Err(GradeError::Invalid(_))));
        let mut r = round();
        for i in 0..MAX_PICTURES {
            r.pictures
                .push(GradePicture::new(format!("p-{i}"), "x", picture()));
        }
        assert!(r.check().unwrap_err().to_string().contains("at most 16"));
        for bad in ["", "Reference", "a b", "../x", "request", "-x", "a.jpg"] {
            let mut r = round();
            r.pictures[0].name = bad.into();
            assert!(r.check().is_err(), "{bad:?}");
        }
        let mut r = round();
        r.pictures[1].name = "reference".into();
        assert!(r.check().unwrap_err().to_string().contains("two pictures"));
        let mut r = round();
        r.pictures[0].label = " ".into();
        assert!(r.check().is_err());
        assert!(round().check().is_ok());
    }

    #[test]
    fn the_claude_arguments_pass_no_model_and_no_effort() {
        let args = claude_arguments(None, Path::new("/t/in/i.txt"), "{}");
        let text: Vec<String> = args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(!text.iter().any(|a| a == "--model" || a == "--effort"));
        assert!(text.windows(2).any(|w| w == ["--max-turns", "3"]));
        assert!(text.windows(2).any(|w| w == ["--tools", ""]));
        assert!(
            text.windows(2)
                .any(|w| w == ["--system-prompt-file", "/t/in/i.txt"])
        );
        for flag in [
            "--no-session-persistence",
            "--safe-mode",
            "--strict-mcp-config",
        ] {
            assert!(text.iter().any(|a| a == flag), "{flag}");
        }
        let named = claude_arguments(Some("sonnet"), Path::new("/t/i"), "{}");
        assert!(
            named
                .windows(2)
                .any(|w| w[0] == "--model" && w[1] == "sonnet")
        );
    }

    #[test]
    fn the_claude_message_labels_every_picture_before_it() {
        let r = round();
        let jpegs = vec![vec![0xFF, 0xD8], vec![0xFF, 0xD9]];
        let line = String::from_utf8(claude_stdin(&r, &jpegs)).unwrap();
        assert_eq!(line.matches('\n').count(), 1);
        let v: Value = serde_json::from_str(line.trim()).unwrap();
        let c = v["message"]["content"].as_array().unwrap();
        let types: Vec<&str> = c.iter().map(|b| b["type"].as_str().unwrap()).collect();
        assert_eq!(types, ["text", "text", "image", "text", "image", "text"]);
        assert_eq!(c[1]["text"], "Reference:");
        assert_eq!(c[3]["text"], "Before:", "a colon is not doubled");
        assert!(
            c[0]["text"]
                .as_str()
                .unwrap()
                .contains("## Catalogue\n\ncorrector: ...")
        );
        assert!(c[0]["text"].as_str().unwrap().contains("## Graph"));
        assert_eq!(c[5]["text"], REQUEST_LINE);
    }

    #[test]
    fn the_agy_prompt_names_every_picture_and_never_starts_with_a_dash() {
        let r = round();
        let files = vec![
            ("reference.jpg".to_owned(), "Reference".to_owned()),
            ("before.jpg".to_owned(), "Before".to_owned()),
        ];
        let p = agy_prompt(&r, &files, "{}", false);
        assert!(p.starts_with("You will grade"));
        assert!(
            p.contains("- @reference.jpg: Reference\n") && p.contains("- @before.jpg: Before\n")
        );
        assert!(p.contains("You are a colourist.") && p.contains("## Catalogue"));
        let q = agy_prompt(&r, &files, "{}", true);
        assert!(q.contains("@request.md") && !q.contains("colourist"));
        let args = agy_arguments(&p, Path::new("/t/s.json"), Duration::from_secs(290), None);
        let text: Vec<String> = args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(text.windows(2).any(|w| w == ["--print-timeout", "290s"]));
        assert!(
            !text
                .iter()
                .any(|a| a == "--effort" || a == "--model" || a == "--continue")
        );
        assert!(text.iter().any(|a| a == "--sandbox"));
    }

    #[test]
    fn the_failures_read_as_words_and_only_a_malformed_answer_is_repairable() {
        let t = Tool::Claude;
        assert_eq!(
            GradeError::RateLimited.words(t),
            "Claude Code reported a rate limit"
        );
        assert_eq!(
            GradeError::Timeout { seconds: 300 }.words(t),
            "Claude Code gave no answer within 5 minutes"
        );
        assert_eq!(
            GradeError::Timeout { seconds: 2 }.words(Tool::Agy),
            "Antigravity gave no answer within 2 seconds"
        );
        assert_eq!(
            GradeError::NotSignedIn.words(Tool::Agy),
            "Antigravity isn't signed in"
        );
        let m = GradeError::Malformed(vec!["at graph: \"links\" is a required property".into()]);
        assert!(m.is_repairable() && !GradeError::RateLimited.is_repairable());
        let text = m.repair_text().unwrap();
        assert!(text.contains("- at graph: \"links\" is a required property"));
        assert_eq!(GradeError::Cancelled.kind(), None);
        assert_eq!(m.kind(), Some(FailureKind::BadAnswer));
    }
}
