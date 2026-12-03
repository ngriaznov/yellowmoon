//! The round request of Reference Grade (`docs/35` sections 5 and 7) against the two test doubles: the
//! request they saw, the answers they gave, what every failure becomes, cancel, and that nothing is left
//! behind. These are the scenarios of the Loop row (`docs/35` section 13) that the request owns.

mod common;

use std::time::{Duration, Instant};

use common::{Rig, Run, assert_tree_dead, double, gradient, leftovers, read_runs, wait_for_slow};
use serde_json::{Value, json};
use tempfile::TempDir;
use ym_agents::grade::{
    AGY_PROMPT_MAX_BYTES, GradeError, GradePicture, GradeRound, GradeRunner, GradeText,
    MAX_PICTURES,
};
use ym_agents::schema::grade_schema_text;
use ym_agents::tool::{Tool, Tuning};
use ym_core::apple_auto::AutoAdvisor;

const BOTH: [Tool; 2] = [Tool::Claude, Tool::Agy];

/// A runner over `tool`'s double with the grading `plan`, a record folder and a temporary folder.
struct Rig2 {
    runner: GradeRunner,
    record: TempDir,
    temp: TempDir,
}

fn rig(tool: Tool, plan: &str) -> Rig2 {
    rig_with(tool, plan, |_| {})
}

fn rig_with(tool: Tool, plan: &str, adjust: impl FnOnce(&mut Tuning)) -> Rig2 {
    let (record, temp) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    let mut tuning = Tuning::for_tool(tool)
        .with_env("YM_FAKE_GRADE", plan)
        .with_env("YM_FAKE_RECORD", &record.path().to_string_lossy());
    tuning.temp_dir = Some(temp.path().to_path_buf());
    adjust(&mut tuning);
    Rig2 {
        runner: GradeRunner::custom(tool, double(tool), tuning),
        record,
        temp,
    }
}

impl Rig2 {
    fn runs(&self) -> Vec<Run> {
        read_runs(self.record.path())
    }
    fn leftovers(&self) -> usize {
        leftovers(self.temp.path())
    }
}

/// A round of `n` pictures with the brief, a catalogue and the current graph.
fn round(n: usize) -> GradeRound {
    let mut r = GradeRound::new("You are a colourist. Grade the photo to match the reference.")
        .with_text(GradeText::new(
            "Catalogue",
            "corrector: exposure_ev, temperature",
        ))
        .with_text(GradeText::json(
            "Current graph",
            &json!({"items": [], "links": []}),
        ));
    let names = ["reference", "before", "render", "mask-2", "person-1"];
    for i in 0..n {
        let name = names
            .get(i)
            .map_or_else(|| format!("extra-{i}"), |s| (*s).to_owned());
        r = r.with_picture(GradePicture::new(
            name.clone(),
            format!("Picture {i} ({name})"),
            gradient(96 + i, 64),
        ));
    }
    r.timeout = Duration::from_secs(30);
    r
}

#[test]
fn a_good_answer_comes_back_checked_for_both_programs() {
    for tool in BOTH {
        let rig = rig(tool, "good");
        let answer = rig.runner.run(&round(4)).unwrap();
        assert_eq!(answer.tool, tool);
        assert!(!answer.body.done && answer.body.reasons.is_empty());
        assert_eq!(answer.body.look, "A warm, low-key look.");
        assert_eq!(answer.body.graph["items"].as_array().unwrap().len(), 3);
        assert_eq!(answer.body.graph["links"].as_array().unwrap().len(), 2);
        assert_eq!(answer.body.notes["1"], "Warm the frame.");
        assert_eq!(answer.body.regions[0].name, "red bus");
        assert_eq!(answer.body.regions[0].bounds, [0.55, 0.40, 0.80, 0.70]);
        assert_eq!(answer.body.regions[0].pair.as_deref(), Some("palette"));
        match tool {
            Tool::Claude => assert_eq!(answer.model.as_deref(), Some("claude-fake-1")),
            Tool::Agy => assert_eq!(answer.model, None, "the envelope names no model"),
        }
        assert!(!answer.is_haiku_class());
        assert_eq!(rig.leftovers(), 0, "{tool:?}");
        assert_eq!(rig.runs().len(), 1, "no probe, no second run");
    }
}

#[test]
fn claude_gets_every_picture_as_a_labelled_image_block_and_no_model_or_effort() {
    let rig = rig(Tool::Claude, "good");
    rig.runner.run(&round(5)).unwrap();
    let run = &rig.runs()[0];
    for flag in ["--model", "--effort", "--continue", "--resume"] {
        assert!(!run.argv.iter().any(|a| a == flag), "{flag}");
    }
    for flag in [
        "--no-session-persistence",
        "--safe-mode",
        "--strict-mcp-config",
    ] {
        assert!(run.argv.iter().any(|a| a == flag), "{flag}");
    }
    assert!(run.files.is_empty(), "the working folder is empty");
    let line = run.stdin.split(|b| *b == b'\n').next().unwrap();
    let message: Value = serde_json::from_slice(line).unwrap();
    let blocks = message["message"]["content"].as_array().unwrap();
    let images: Vec<usize> = (0..blocks.len())
        .filter(|i| blocks[*i]["type"] == "image")
        .collect();
    assert_eq!(images.len(), 5);
    for (n, at) in images.iter().enumerate() {
        assert_eq!(blocks[at - 1]["type"], "text");
        assert!(
            blocks[at - 1]["text"]
                .as_str()
                .unwrap()
                .starts_with(&format!("Picture {n} ("))
        );
    }
    assert!(blocks[0]["text"].as_str().unwrap().contains("## Catalogue"));
    // The brief is the system prompt file, which the double read and found not empty.
    assert!(run.argv.iter().any(|a| a == "--system-prompt-file"));
}

#[test]
fn agy_gets_every_picture_as_a_file_named_with_an_at_sign() {
    let rig = rig(Tool::Agy, "good");
    rig.runner.run(&round(5)).unwrap();
    let run = &rig.runs()[0];
    assert_eq!(
        run.files,
        [
            "before.jpg",
            "mask-2.jpg",
            "person-1.jpg",
            "reference.jpg",
            "render.jpg"
        ]
    );
    for flag in ["--model", "--effort", "--continue"] {
        assert!(!run.argv.iter().any(|a| a == flag), "{flag}");
    }
    assert!(run.argv.iter().any(|a| a == "--sandbox"));
    let at = run
        .argv
        .iter()
        .position(|a| a == "--print-timeout")
        .unwrap();
    assert_eq!(
        run.argv[at + 1],
        "20s",
        "ten seconds under the request's 30"
    );
    let prompt = &run.argv[run.argv.iter().position(|a| a == "-p").unwrap() + 1];
    for name in ["reference", "before", "render", "mask-2", "person-1"] {
        assert!(prompt.contains(&format!("@{name}.jpg")), "{name}");
    }
    assert!(
        prompt.contains("You are a colourist.") && prompt.contains("Answer form (JSON Schema)")
    );
    assert!(!prompt.starts_with('-') && !prompt.starts_with('/'));
}

#[test]
fn a_long_text_goes_to_request_md_for_agy() {
    let rig = rig(Tool::Agy, "good");
    let mut r = round(2);
    r.text.push(GradeText::new(
        "Tables",
        "x".repeat(AGY_PROMPT_MAX_BYTES + 10),
    ));
    rig.runner.run(&r).unwrap();
    let run = &rig.runs()[0];
    assert!(run.files.contains(&"request.md".to_owned()));
    let prompt = &run.argv[run.argv.iter().position(|a| a == "-p").unwrap() + 1];
    assert!(prompt.contains("@request.md") && prompt.len() < 5000);
}

#[test]
fn sixteen_pictures_go_and_seventeen_are_refused_before_a_program_starts() {
    for tool in BOTH {
        let rig = rig(tool, "good");
        rig.runner.run(&round(MAX_PICTURES)).unwrap();
        assert_eq!(rig.runs().len(), 1);
        let rig = self::rig(tool, "good");
        let error = rig.runner.run(&round(MAX_PICTURES + 1)).unwrap_err();
        assert!(matches!(error, GradeError::Invalid(_)), "{error:?}");
        assert!(rig.runs().is_empty(), "nothing was started");
        assert_eq!(rig.leftovers(), 0);
    }
    let rig = rig(Tool::Claude, "good");
    assert!(matches!(
        rig.runner.run(&round(0)),
        Err(GradeError::Invalid(_))
    ));
    assert!(rig.runs().is_empty());
}

#[test]
fn a_developer_model_is_passed_and_nothing_else_names_one() {
    let rig = rig_with(Tool::Claude, "good", |t| {
        t.model = Some("sonnet".to_owned())
    });
    rig.runner.run(&round(2)).unwrap();
    let argv = &rig.runs()[0].argv;
    let at = argv.iter().position(|a| a == "--model").unwrap();
    assert_eq!(argv[at + 1], "sonnet");
}

#[test]
fn a_three_round_run_ends_done_with_its_reasons() {
    for tool in BOTH {
        let rig = rig(tool, "good,good,done");
        let mut last = None;
        for n in 0..3 {
            let answer = rig.runner.run(&round(3)).unwrap();
            assert!(
                answer.body.changed.starts_with(&format!("Round {n}:")),
                "{}",
                answer.body.changed
            );
            assert_eq!(answer.body.done, n == 2, "round {n}");
            last = Some(answer);
        }
        let last = last.unwrap();
        assert!(last.body.reasons[0].starts_with("Row 3 stays"));
        assert_eq!(rig.runs().len(), 3);
        assert_eq!(rig.leftovers(), 0);
    }
}

#[test]
fn a_malformed_answer_then_a_good_one_is_the_repair_try() {
    for tool in BOTH {
        let rig = rig(tool, "bad,good");
        let error = rig.runner.run(&round(2)).unwrap_err();
        assert!(error.is_repairable(), "{error:?}");
        let GradeError::Malformed(problems) = &error else {
            panic!("{error:?}");
        };
        let all = problems.join("\n");
        assert!(all.contains("\"links\" is a required property"), "{all}");
        assert!(all.contains("at graph:"), "where, in words: {all}");
        assert!(all.contains("at done:") && all.contains("boolean"), "{all}");
        let repair = error.repair_text().unwrap();
        assert!(repair.starts_with("Your last answer did not match the answer form:\n- "));
        assert_eq!(
            error.words(tool),
            format!(
                "{} answered in a form Yellowmoon can't read",
                tool.display_name()
            )
        );
        // The second ask, in the same round, answers.
        assert!(rig.runner.run(&round(2)).is_ok());
        assert_eq!(rig.leftovers(), 0);
    }
}

#[test]
fn two_malformed_answers_are_two_errors() {
    for tool in BOTH {
        let rig = rig(tool, "bad,bad");
        assert!(rig.runner.run(&round(2)).unwrap_err().is_repairable());
        assert!(rig.runner.run(&round(2)).unwrap_err().is_repairable());
    }
}

#[test]
fn an_answer_in_words_is_malformed_too() {
    for tool in BOTH {
        let rig = rig(tool, "words");
        let error = rig.runner.run(&round(2)).unwrap_err();
        let GradeError::Malformed(problems) = &error else {
            panic!("{error:?}");
        };
        assert!(
            problems[0].contains("instead of the answer form"),
            "{problems:?}"
        );
    }
}

#[test]
fn a_schema_of_the_callers_is_the_one_enforced() {
    let mut schema: Value = serde_json::from_str(grade_schema_text()).unwrap();
    schema["properties"]["look"]["maxLength"] = json!(5);
    for tool in BOTH {
        let rig = rig(tool, "good");
        let mut r = round(2);
        r.schema = Some(schema.to_string());
        let GradeError::Malformed(problems) = rig.runner.run(&r).unwrap_err() else {
            panic!("expected malformed");
        };
        assert!(
            problems.iter().any(|p| p.starts_with("at look:")),
            "{problems:?}"
        );
    }
    // A schema that is not a schema is the caller's mistake, found before a program starts.
    let rig = rig(Tool::Claude, "good");
    let mut r = round(2);
    r.schema = Some("{\"type\":".to_owned());
    assert!(matches!(rig.runner.run(&r), Err(GradeError::Invalid(_))));
    assert!(rig.runs().is_empty());
}

#[test]
fn a_timeout_kills_the_tree_and_leaves_no_folder() {
    for tool in BOTH {
        let pidfile = TempDir::new().unwrap();
        let pidfile = pidfile.path().join("pids");
        let p = pidfile.clone();
        let rig = rig_with(tool, "timeout", move |t| {
            *t = std::mem::replace(t, Tuning::for_tool(tool))
                .with_env("YM_FAKE_PIDFILE", &p.to_string_lossy());
        });
        let mut r = round(2);
        r.timeout = Duration::from_secs(2);
        let started = Instant::now();
        let error = rig.runner.run(&r).unwrap_err();
        assert_eq!(error, GradeError::Timeout { seconds: 2 }, "{tool:?}");
        assert!(started.elapsed() < Duration::from_secs(10));
        assert_eq!(
            error.words(tool),
            format!("{} gave no answer within 2 seconds", tool.display_name())
        );
        assert_tree_dead(&pidfile);
        assert_eq!(rig.leftovers(), 0);
    }
}

#[test]
fn the_default_time_limit_is_five_minutes() {
    assert_eq!(GradeRound::new("x").timeout, Duration::from_secs(300));
    assert_eq!(ym_agents::grade::REQUEST_TIMEOUT, Duration::from_secs(300));
}

#[test]
fn a_rate_limit_a_crash_and_a_sign_out_are_their_own_errors() {
    for tool in BOTH {
        let rig = rig(tool, "rate,crash,signedout");
        assert_eq!(
            rig.runner.run(&round(2)).unwrap_err(),
            GradeError::RateLimited,
            "{tool:?}"
        );
        let crash = rig.runner.run(&round(2)).unwrap_err();
        let GradeError::Crashed(why) = &crash else {
            panic!("{crash:?}");
        };
        assert!(why.contains("exit code 3"), "{why}");
        assert!(!why.contains("FAKE0123456789"), "redacted: {why}");
        assert_eq!(
            rig.runner.run(&round(2)).unwrap_err(),
            GradeError::NotSignedIn,
            "{tool:?}"
        );
        for e in [GradeError::RateLimited, crash, GradeError::NotSignedIn] {
            assert!(!e.is_repairable());
            assert!(e.kind().is_some());
        }
        assert_eq!(rig.leftovers(), 0);
    }
}

#[test]
fn a_haiku_class_answer_is_flagged_and_still_an_answer() {
    let rig = rig(Tool::Claude, "haiku");
    let answer = rig.runner.run(&round(2)).unwrap();
    assert_eq!(answer.model.as_deref(), Some("claude-haiku-4-5"));
    assert!(answer.is_haiku_class());
    assert!(!answer.body.graph.is_null());
}

#[test]
fn an_answer_with_a_mask_kind_the_machine_lacks_is_carried_untouched() {
    // The request only carries; the core's checks and the catalogue's availability are AG-09's.
    for tool in BOTH {
        let rig = rig(tool, "unavailable_mask");
        let answer = rig.runner.run(&round(2)).unwrap();
        let items = answer.body.graph["items"].as_array().unwrap();
        let masked = items.iter().find(|i| i["id"] == 2).unwrap();
        assert_eq!(masked["masks"]["items"][0]["kind"], "subject");
    }
}

#[test]
fn cancel_stops_the_round_at_once_and_deletes_the_folder() {
    for tool in BOTH {
        let dir = TempDir::new().unwrap();
        let pidfile = dir.path().join("pids");
        let p = pidfile.clone();
        let rig = rig_with(tool, "timeout", move |t| {
            *t = std::mem::replace(t, Tuning::for_tool(tool))
                .with_env("YM_FAKE_PIDFILE", &p.to_string_lossy());
        });
        let runner = std::sync::Arc::new(rig.runner);
        let canceller = runner.canceller();
        let worker = {
            let runner = std::sync::Arc::clone(&runner);
            std::thread::spawn(move || runner.run(&round(2)))
        };
        wait_for_slow(&pidfile);
        let at = Instant::now();
        canceller.cancel();
        let result = worker.join().unwrap();
        assert_eq!(result.unwrap_err(), GradeError::Cancelled, "{tool:?}");
        assert!(at.elapsed() < Duration::from_secs(5), "{:?}", at.elapsed());
        assert_tree_dead(&pidfile);
        assert_eq!(leftovers(rig.temp.path()), 0);
        // A round after a cancel is a new round.
        assert!(runner.run(&round(2)).is_ok_or_timeout_free());
    }
}

/// `Result::is_ok`, spelled so that the test above reads as what it checks.
trait OkOrNot {
    fn is_ok_or_timeout_free(&self) -> bool;
}
impl<T> OkOrNot for Result<T, GradeError> {
    fn is_ok_or_timeout_free(&self) -> bool {
        // The double's plan has ended its `timeout` step at index 0: the next round is a `good` one.
        self.is_ok()
    }
}

#[test]
fn failed_grades_do_not_touch_autos_breaker() {
    // Three failures in a row open Auto's breaker (`docs/22` section 9.2); a grade holds no breaker, so
    // three failed rounds leave Auto's advisor over the same program answering.
    let auto = Rig::claude("signed_in");
    auto.probe();
    let grade = rig(Tool::Claude, "rate,rate,rate");
    for _ in 0..3 {
        assert_eq!(
            grade.runner.run(&round(2)).unwrap_err(),
            GradeError::RateLimited
        );
    }
    assert!(auto.advisor.details().breaker.is_none());
    assert!(auto.advisor.ask(&common::dark_flat(), "Moody.").is_ok());
    // And the other way: Auto's failures do not stop a grade.
    let failing = Rig::claude_with("rate_limit", |_| {});
    failing.probe();
    for _ in 0..3 {
        assert!(failing.advisor.ask(&common::dark_flat(), "x").is_err());
    }
    assert!(
        failing.advisor.details().breaker.is_some(),
        "Auto's breaker is open"
    );
    assert!(rig(Tool::Claude, "good").runner.run(&round(2)).is_ok());
}
