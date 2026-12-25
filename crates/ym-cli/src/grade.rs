//! `ym grade`: Reference Grade from the command line (`docs/35-agent-reference-grade.md` section 10, `docs/10-cli.md`).
//!
//! The command is a front end of the grade service the app uses, `ym_agents::grade_service` (decision 51): it opens one photo,
//! gives it a Reference Grade container (or finds the one `--node` names), holds the reference for the run, asks the service to
//! grade and prints what the service reports. The rounds, the stopping rules, the repair try and the revert to the last good round
//! are the service's; this file parses, prints and turns the end into an exit code.
//!
//! * **stdout carries data only**: the settings document (or, with `--json`, one object that holds it), unless `--out-settings`
//!   names a file for it.
//! * **stderr carries the rounds**, as they happen: `Round 3 of 6 · Asking Claude Code`, then each round's sentence and table
//!   summary, the notice of a small model and how the grade ended.
//! * **The exit code**: 0 when the grade ended `done` or at a limit, 1 when it failed (the last good round is written all the same),
//!   2 for a usage error, 130 after Ctrl-C (the last good round is written).
//! * **The reference is held in memory** for the run (`ym_core::reference_hold`) and written nowhere; nothing is saved but the
//!   document the person asked for.

use std::collections::BTreeSet;
use std::io::IsTerminal;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use serde_json::{Value, json};
use ym_agents::Tool;
use ym_agents::grade_service::{
    End, GradeEvent, GradeRequest, GradeResult, GradeService, RoundEntry, StartError, StopReason,
    runner_for,
};
use ym_core::app::Core;
use ym_core::app::gpu::{GpuPolicy, GpuSlot};
use ym_core::auto_provider::{AutoChoice, AutoProvider};
use ym_core::reference_hold::ReferenceFailure;
use ym_core::session::{OpenOptions, PhotoId, PhotoStatus};
use ym_core::settings::{
    AgentGradeNode, DevelopSettings, MAIN_ID, MAX_CORRECTORS, NodeId, NodeLink, NodeRef, Port,
    SettingsPatch,
};

use crate::cli::GradeArgs;
use crate::console::{Console, bar, data_line};
use crate::exit::{self, Failure};
use crate::inputs;
use crate::render::{load_settings_file, no_gpu_message, report_gpu};
use crate::runtime::{
    BackgroundGpu, CoreSettings, Runtime, handle_interrupts, interrupted, register_cancel_hook,
    saved_preferences,
};
use crate::text::path_text;

/// Runs `ym grade` and returns the exit code.
pub fn run(args: &GradeArgs, console: &mut Console) -> u8 {
    match run_checked(args, console) {
        Ok(code) => code,
        Err(failure) => {
            console.failure(&failure);
            failure.code
        }
    }
}

/// The program that grades this run: the one `--auto-provider` names (which is the consent for the run), else the program saved in
/// Preferences > Auto grading (its consent is the app's `grade_consent`, which the service checks).
fn chosen_tool(args: &GradeArgs) -> Result<(Tool, bool), Failure> {
    let tool = |p: AutoProvider| match p {
        AutoProvider::Claude => Some(Tool::Claude),
        AutoProvider::Agy => Some(Tool::Agy),
        AutoProvider::Yellowmoon | AutoProvider::Apple => None,
    };
    if let Some(arg) = args.auto_provider {
        return tool(arg.provider())
            .map(|t| (t, true))
            .ok_or_else(|| Failure::usage(NEEDS_A_PROGRAM));
    }
    let saved = saved_preferences()?.auto_provider;
    tool(saved).map(|t| (t, false)).ok_or_else(|| {
        Failure::usage(format!(
            "Reference Grade needs Claude Code or Antigravity. {NAME_ONE}"
        ))
    })
}

const NEEDS_A_PROGRAM: &str = "Reference Grade needs Claude Code or Antigravity. Use --auto-provider claude or --auto-provider agy.";
const NAME_ONE: &str = "Use --auto-provider claude or --auto-provider agy, or choose one in Preferences > Auto grading in the app.";

/// The word `--auto-provider` takes for a program.
const fn word(tool: Tool) -> &'static str {
    match tool {
        Tool::Claude => "claude",
        Tool::Agy => "agy",
    }
}

/// Where the pictures go, said once before a grade starts (the sentence of the consent dialog, `docs/35` section 7.5, as `ym` says
/// it for Auto, `docs/22` section 13.2): the program sends them with the person's own sign-in; `ym` makes no connection.
fn destination_notice(tool: Tool, api: Option<&str>) -> String {
    let to = match tool {
        Tool::Claude if api == Some("firstParty") => "Anthropic",
        Tool::Claude => "the service your Claude Code is set up to use",
        Tool::Agy => "Google",
    };
    format!(
        "{} will send the reference picture, 768 px copies of the photo as it is graded and pictures of its masks and measurements to {to}, up to seven times.",
        tool.display_name()
    )
}

fn start_failure(error: &StartError, tool: Tool) -> Failure {
    match error {
        StartError::NoConsent(_) => Failure::usage(format!(
            "{error} Use --auto-provider {} to agree for this run, or agree in the app.",
            word(tool)
        )),
        other => Failure::failed(other.to_string()),
    }
}

/// Whether two paths are the same existing file.
fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

fn run_checked(args: &GradeArgs, console: &mut Console) -> Result<u8, Failure> {
    // Everything that could be a usage mistake, before anything is opened.
    let (tool, named) = chosen_tool(args)?;
    if args
        .out_settings
        .as_deref()
        .is_some_and(|out| same_file(out, &args.photo) || same_file(out, &args.reference))
    {
        return Err(Failure::usage(
            "--out-settings is the photo or the reference. Yellowmoon never writes to an original: choose another file.",
        ));
    }
    if args.photo.is_dir() {
        return Err(Failure::usage("Give one raw file to grade, not a folder."));
    }
    let expanded = inputs::expand(std::slice::from_ref(&args.photo), false);
    if let Some(problem) = expanded.problems.first() {
        let code = if problem.kind == "unreadable" {
            exit::SOME_FAILED
        } else {
            exit::NO_INPUT
        };
        return Err(Failure::new(
            code,
            format!("{}: {}", path_text(&problem.path), problem.message),
        ));
    }
    let Some(photo_path) = expanded.files.first().cloned() else {
        return Err(Failure::new(
            exit::NO_INPUT,
            "There is no photo to grade. Give a raw file (ARW, DNG or RAF).",
        ));
    };

    // The data folder, the preferences, the look library and the advisors. The photo's own Auto is Default Auto (the rule):
    // the program is asked for the grade only, and its advisor is probed before the core opens so the grade starts with its
    // state known.
    let rt = Runtime::open(&CoreSettings {
        jobs: None,
        forced_profile: None,
        auto: Some(AutoChoice::Provider(AutoProvider::Yellowmoon)),
        auto_instructions: None,
        grade_program: Some(tool.provider()),
        block_cfa: ym_raw::layout::BlockCfa::default(),
    })?;
    let core = &rt.core;

    // The graphics policy, as `ym render` has it: `--cpu`, else `YELLOWMOON_GPU`, else Auto.
    let policy =
        GpuPolicy::from_environment(args.cpu.then_some(ym_core::app::gpu::PolicyFlag::Cpu));
    if let Some(warning) = &policy.warning {
        console.warn(warning);
    }
    let budget = core.renderer.options().budget;
    let mut gpu_slot: Option<GpuSlot> = None;
    if policy.policy.is_strict() {
        let slot = ym_apple::gpu_opener(policy.policy, budget).open();
        if let Some(reason) = slot.failure() {
            return Err(Failure::new(exit::NO_GPU, no_gpu_message(&policy, reason)));
        }
        drop(slot.warm_up_for_exports());
        gpu_slot = Some(slot);
    } else if policy.policy == GpuPolicy::Off {
        gpu_slot = Some(GpuSlot::off(budget));
    }
    let mut gpu_open = (gpu_slot.is_none() && policy.policy != GpuPolicy::Off)
        .then(|| BackgroundGpu::start(policy.policy, budget));

    // The settings file: the photo's settings before the grade.
    let settings_file = match &args.settings {
        Some(path) => Some(load_settings_file(
            path,
            &core.looks.effective_default(),
            console,
        )?),
        None => None,
    };

    // The photo, developed.
    let outcome = core
        .session
        .open(std::slice::from_ref(&photo_path), OpenOptions::default());
    let Some(photo) = outcome.added.first().copied() else {
        return Err(Failure::failed(
            "This file couldn't be opened. Check that it exists and try again.",
        ));
    };
    let developed = rt.wait_developed(|w| {
        console.progress(format!(
            "Developing {}",
            bar(w.ready as f64 / w.total.max(1) as f64, 20)
        ));
    });
    console.finish_progress();
    if !developed {
        core.close_session();
        console.info("Interrupted.");
        return Ok(exit::INTERRUPTED);
    }
    if let Some(PhotoStatus::Skipped { reason }) = core.session.status(photo) {
        return Err(Failure::failed(format!(
            "{}: {reason}",
            path_text(&photo_path)
        )));
    }
    if let Some(settings) = settings_file
        .as_ref()
        .and_then(|file| file.for_file(&photo_path))
    {
        core.session
            .replace_settings(photo, settings.clone())
            .map_err(|e| Failure::usage(format!("The settings can't be used: {e}")))?;
    }

    // The container: the one `--node` names, or a new one after Main.
    let (node, added) = match args.node {
        Some(node) => {
            check_container(core, photo, node)?;
            (node, false)
        }
        None => (add_container(core, photo)?, true),
    };
    if added {
        console.info(&format!(
            "Added a Reference Grade after Main as node {node}."
        ));
    }

    // The reference, held in memory for this run.
    let info = core
        .reference_choose_file(photo, node, &args.reference, None)
        .map_err(|e| match e {
            ReferenceFailure::Reference(_) => Failure::usage(e.to_string()),
            other => Failure::failed(other.to_string()),
        })?;
    for note in &info.notes {
        console.info(note);
    }

    // The device the grade's pictures are rendered on, after the photo is developed (as an export's).
    let gpu_slot = gpu_slot.or_else(|| gpu_open.as_mut().and_then(BackgroundGpu::finish));
    if let Some(slot) = &gpu_slot {
        report_gpu(console, slot);
        core.attach_gpu(slot);
    }

    // The program, and the grade's place in the service.
    let runner = runner_for(core, tool).map_err(|e| start_failure(&e, tool))?;
    let service = GradeService::new();
    let mut request = GradeRequest::new(photo, node);
    request.consent_for_run = named;
    let job = service
        .begin(core, runner, request)
        .map_err(|e| start_failure(&e, tool))?;
    let api = rt
        .auto_status()
        .provider(tool.provider())
        .and_then(|p| p.info.as_ref())
        .and_then(|i| i.tool.as_ref())
        .and_then(|t| t.api.clone());
    console.warn(&destination_notice(tool, api.as_deref()));

    // Ctrl-C cancels the grade, and the last good round is kept. Registered before the flag is looked at, so a signal in between
    // is not lost.
    handle_interrupts();
    {
        let service = Arc::clone(&service);
        register_cancel_hook(move || {
            service.cancel(photo, node);
        });
    }
    if interrupted() {
        core.close_session();
        console.info("Interrupted.");
        return Ok(exit::INTERRUPTED);
    }

    let live = !args.json && std::io::stderr().is_terminal();
    let printer = Mutex::new(Printer {
        console,
        live,
        last: String::new(),
        rounds: Vec::new(),
    });
    let result = job.run(core, &|event| {
        printer
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .event(event);
    });
    let Printer {
        console, rounds, ..
    } = printer.into_inner().unwrap_or_else(PoisonError::into_inner);
    console.finish_progress();

    // The last good round, as the one patch the service made; then the document.
    if let Some(patch) = &result.patch {
        core.update_settings(photo, patch)
            .map_err(|e| Failure::failed(format!("The grade could not be applied: {e}")))?;
    }
    let settings = core
        .session
        .view(photo)
        .map_err(|e| Failure::failed(e.to_string()))?
        .settings;
    let document = serde_json::to_string_pretty(&settings)
        .map_err(|e| Failure::failed(format!("The settings could not be written: {e}")))?;

    say_end(console, &result);
    if let Some(path) = &args.out_settings {
        std::fs::write(path, format!("{document}\n")).map_err(|e| {
            Failure::failed(format!(
                "Couldn't write the settings to {}: {e}. Check the folder and try again.",
                path_text(path)
            ))
        })?;
        console.info(&format!("Settings written to {}.", path_text(path)));
    }
    if args.json {
        let object = json_object(
            args,
            tool,
            &photo_path,
            node,
            added,
            &result,
            &rounds,
            &settings,
        );
        data_line(&object.to_string());
    } else if args.out_settings.is_none() {
        data_line(&document);
    }
    core.close_session();
    Ok(exit_code(&result))
}

/// The exit code of an end: 0 for `done` and for a limit, 1 for an error, 130 for Ctrl-C.
fn exit_code(result: &GradeResult) -> u8 {
    match result.end {
        End::Done | End::Stopped(StopReason::Rounds | StopReason::Minutes) => exit::OK,
        End::Stopped(StopReason::Cancelled) => exit::INTERRUPTED,
        End::Error => exit::SOME_FAILED,
    }
}

/// How the grade ended, in the service's own sentence.
fn say_end(console: &mut Console, result: &GradeResult) {
    match result.end {
        End::Error => console.error(&result.message),
        _ => console.info(&result.message),
    }
    if !result.summary.is_empty() && !matches!(result.end, End::Error) {
        console.info(&format!("Look: {}", result.summary));
    }
}

/// The container `--node` names must be a Reference Grade of the photo.
fn check_container(core: &Core, photo: PhotoId, node: u32) -> Result<(), Failure> {
    let settings = core
        .session
        .view(photo)
        .map_err(|e| Failure::failed(e.to_string()))?
        .settings;
    if settings.nodes.agent_grade(node).is_some() {
        return Ok(());
    }
    Err(Failure::usage(
        match settings.nodes.kind_of(NodeId::Corrector(node)) {
            Some(kind) => format!(
                "Node {node} is {}, not a Reference Grade. Give the number of a Reference Grade node, or leave out --node to add one after Main.",
                kind.with_article()
            ),
            None => format!(
                "These settings have no node {node}. Give the number of a Reference Grade node, or leave out --node to add one after Main."
            ),
        },
    ))
}

/// Adds a Reference Grade after Main to the photo (one patch, as the app's Add node makes it) and returns its number.
fn add_container(core: &Core, photo: PhotoId) -> Result<u32, Failure> {
    let now = core
        .session
        .view(photo)
        .map_err(|e| Failure::failed(e.to_string()))?
        .settings;
    let (next, node) = with_container_after_main(&now).map_err(Failure::usage)?;
    core.update_settings(photo, &SettingsPatch::between(&now, &next))
        .map_err(|e| Failure::failed(format!("The Reference Grade could not be added: {e}")))?;
    Ok(node)
}

/// The settings with a new Reference Grade node after Main, as the Add node menu puts a node after the selected one
/// (`docs/23` section 7.2): it goes into Main's outgoing picture link that leads to the Output (else the first), `Main → X`
/// becoming `Main → new → X`; its place is one unit right of Main, and the nodes after it move right as far as it takes to leave
/// it its unit. Its number is one more than the largest in use.
///
/// # Errors
///
/// A sentence when the photo has 64 nodes already, or Main has no picture link to go into.
fn with_container_after_main(now: &DevelopSettings) -> Result<(DevelopSettings, u32), String> {
    let graph = &now.nodes;
    if graph.node_count() >= MAX_CORRECTORS {
        return Err("A photo can have up to 64 nodes. Delete one, or use --node.".to_owned());
    }
    let id = graph
        .numbered()
        .iter()
        .map(|(n, _)| *n)
        .max()
        .unwrap_or(MAIN_ID)
        + 1;
    let new = NodeId::Corrector(id);
    let from_main: Vec<&NodeLink> = graph
        .links
        .iter()
        .filter(|l| l.from.node == NodeId::MAIN && l.from.port == Port::Picture)
        .collect();
    let into = from_main
        .iter()
        .find(|l| l.to.node == NodeId::Output || reaches(&graph.links, l.to.node, NodeId::Output))
        .or_else(|| from_main.first())
        .map(|l| (*l).clone())
        .ok_or_else(|| {
            "Main isn't linked to anything in these settings, so there is no place after it. Link Main first, or use --node.".to_owned()
        })?;
    let mut next = now.clone();
    let links = &mut next.nodes.links;
    links.retain(|l| *l != into);
    links.push(NodeLink {
        from: into.from.clone(),
        to: NodeRef::picture(new),
    });
    links.push(NodeLink {
        from: NodeRef::picture(new),
        to: into.to.clone(),
    });
    links.sort();
    // Its place, and room for it: the nodes after it move right when they were next to it.
    let main_pos = graph.pos(NodeId::MAIN).unwrap_or([0.0, 0.0]);
    let pos = [main_pos[0] + 1.0, main_pos[1]];
    let before = (into.to.node != NodeId::Output)
        .then(|| graph.pos(into.to.node))
        .flatten();
    let delta = before.map_or(0.0, |b| (pos[0] + 1.0 - b[0]).max(0.0));
    let downstream = after(&next.nodes.links, new);
    next.nodes.agent_grades.insert(
        id,
        AgentGradeNode {
            pos,
            ..AgentGradeNode::default()
        },
    );
    if delta > 0.0 {
        for node in downstream {
            if let NodeId::Corrector(n) = node
                && n != id
                && let Some(p) = next.nodes.pos_mut(n)
            {
                p[0] += delta;
            }
        }
    }
    let (next, _) = next
        .validated()
        .map_err(|e| format!("A Reference Grade can't be added to these settings: {e}"))?;
    Ok((next, id))
}

/// The nodes a link path leads to from `start`, `start` not included.
fn after(links: &[NodeLink], start: NodeId) -> BTreeSet<NodeId> {
    let mut seen = BTreeSet::new();
    let mut open = vec![start];
    while let Some(node) = open.pop() {
        for l in links.iter().filter(|l| l.from.node == node) {
            if seen.insert(l.to.node) {
                open.push(l.to.node);
            }
        }
    }
    seen
}

fn reaches(links: &[NodeLink], from: NodeId, target: NodeId) -> bool {
    from == target || after(links, from).contains(&target)
}

/// What is said on stderr while the grade runs, and what is kept for `--json`.
struct Printer<'a> {
    console: &'a mut Console,
    /// A terminal: the line of the stage is drawn in place. Otherwise each new line is printed.
    live: bool,
    last: String,
    rounds: Vec<RoundEntry>,
}

impl Printer<'_> {
    fn event(&mut self, event: GradeEvent) {
        match event {
            GradeEvent::Progress(p) => {
                if self.live {
                    self.console.progress(p.line);
                } else if p.line != self.last {
                    self.console.info(&p.line);
                    self.last = p.line;
                }
            }
            GradeEvent::Round { entry, .. } => {
                let label = if entry.round == 0 {
                    "Structure".to_owned()
                } else {
                    format!("Round {}", entry.round)
                };
                self.console
                    .info(&format!("{label} · {} · {}", entry.sentence, entry.summary));
                self.rounds.push(entry);
            }
            GradeEvent::Notice { text, .. } => self.console.warn(&text),
            GradeEvent::Ended(_) => {}
        }
    }
}

/// The object `--json` prints when the grade ends.
#[expect(
    clippy::too_many_arguments,
    reason = "the pieces of one object, each used once"
)]
fn json_object(
    args: &GradeArgs,
    tool: Tool,
    photo: &Path,
    node: u32,
    added: bool,
    result: &GradeResult,
    rounds: &[RoundEntry],
    settings: &DevelopSettings,
) -> Value {
    let (end, stopped_by) = match result.end {
        End::Done => ("done", None),
        End::Stopped(StopReason::Rounds) => ("stopped", Some("rounds")),
        End::Stopped(StopReason::Minutes) => ("stopped", Some("minutes")),
        End::Stopped(StopReason::Cancelled) => ("cancelled", None),
        End::Error => ("error", None),
    };
    let mut object = json!({
        "photo": crate::text::lossy(photo),
        "provider": word(tool),
        "node": node,
        "added": added,
        "end": end,
        "stopped_by": stopped_by,
        "message": result.message,
        "kept_round": result.kept_round,
        "summary": result.summary,
        "model": result.model,
        "notice": result.notice,
        "rounds": rounds.iter().map(|r| json!({
            "round": r.round,
            "sentence": r.sentence,
            "summary": r.summary,
            "flagged": r.flagged,
        })).collect::<Vec<_>>(),
        "settings_file": args.out_settings.as_deref().map(crate::text::lossy),
    });
    if args.out_settings.is_none() {
        object["settings"] = serde_json::to_value(settings).unwrap_or(Value::Null);
    }
    object
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use ym_looks::library::LookId;

    fn settings(doc: Value) -> DevelopSettings {
        DevelopSettings::from_value(doc, &LookId::builtin("neutral"))
            .expect("a document")
            .0
    }

    fn has(s: &DevelopSettings, from: NodeId, to: NodeId) -> bool {
        s.nodes.links.contains(&NodeLink::picture(from, to))
    }

    #[test]
    fn the_container_goes_between_main_and_the_output() {
        let (next, id) = with_container_after_main(&DevelopSettings::default()).expect("added");
        assert_eq!(id, 2);
        let new = NodeId::Corrector(id);
        assert!(has(&next, NodeId::MAIN, new));
        assert!(has(&next, new, NodeId::Output));
        assert!(!has(&next, NodeId::MAIN, NodeId::Output));
        assert!(next.nodes.agent_grade(id).is_some());
        assert_eq!(next.nodes.pos(new), Some([1.0, 0.0]));
    }

    #[test]
    fn the_container_takes_the_next_number_and_the_nodes_after_it_move_right() {
        // Main → 5 → Output: the container is node 6, between Main and 5, and 5 leaves it its unit.
        let now = settings(json!({ "nodes": {
            "items": [ { "id": 1 }, { "id": 5, "kind": "corrector", "pos": [1, 0] } ],
            "links": [
                { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
                { "from": { "node": 1, "port": "picture" }, "to": { "node": 5, "port": "picture" } },
                { "from": { "node": 5, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
            ] } }));
        let (next, id) = with_container_after_main(&now).expect("added");
        assert_eq!(id, 6);
        let new = NodeId::Corrector(6);
        let five = NodeId::Corrector(5);
        assert!(has(&next, NodeId::MAIN, new));
        assert!(has(&next, new, five));
        assert!(has(&next, five, NodeId::Output));
        assert!(!has(&next, NodeId::MAIN, five));
        let (a, b) = (
            next.nodes.pos(new).expect("pos"),
            next.nodes.pos(five).expect("pos"),
        );
        assert!(b[0] >= a[0] + 1.0, "{a:?} {b:?}");
    }

    #[test]
    fn the_notice_says_where_the_pictures_go() {
        let first = destination_notice(Tool::Claude, Some("firstParty"));
        assert!(
            first.contains("Claude Code") && first.contains("to Anthropic"),
            "{first}"
        );
        let other = destination_notice(Tool::Claude, None);
        assert!(
            other.contains("the service your Claude Code is set up to use"),
            "{other}"
        );
        assert!(destination_notice(Tool::Agy, None).contains("to Google"));
    }
}
