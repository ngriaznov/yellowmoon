//! `ym grade` (`docs/35` section 10, `docs/10`): a grade through the test double of Claude Code (`ym-fake-claude`, built by
//! `cargo test -p ym-agents`; a missing double is a printed `SKIPPED`, or a failure with `YM_REQUIRE_FAKE_CLI`), the settings
//! document it writes, the rounds on stderr, the exit codes and Ctrl-C.
//!
//! The double answers each round as `YM_FAKE_GRADE` says (`good`, `done`, `rate`, `crash`, `haiku`, `timeout`, ...): the structure
//! pass is the first request.

mod common;

use std::path::{Path, PathBuf};

use common::{Sandbox, json_lines, text};
use serde_json::Value;
use ym_agents::Tool;

/// What a run printed and ended with.
struct Run {
    code: i32,
    stdout: String,
    stderr: String,
}

fn double() -> Option<PathBuf> {
    ym_agents::testing::require_fake_cli(Tool::Claude)
}

/// The photo of these tests: big enough for the grade's pictures.
fn photo(sb: &Sandbox) -> PathBuf {
    sb.arw_sized("a.ARW", 480, 320, 11)
}

/// A reference picture: 320 x 256, a colour gradient (the short side is at least 256 px).
fn reference(sb: &Sandbox) -> PathBuf {
    let path = sb.root().join("reference.png");
    let (w, h) = (320usize, 256usize);
    let mut data = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            data.extend([
                (60 + x * 150 / w) as u8,
                (40 + y * 120 / h) as u8,
                (120 + (x + y) * 60 / (w + h)) as u8,
            ]);
        }
    }
    let file = std::fs::File::create(&path).expect("create the reference");
    let mut encoder = png::Encoder::new(file, w as u32, h as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder
        .write_header()
        .and_then(|mut writer| writer.write_image_data(&data))
        .expect("write the reference");
    path
}

/// `ym grade <photo> --reference <png> --cpu --auto-provider claude <flags>` with the double answering as `plan` says.
fn grade(sb: &Sandbox, claude: &Path, plan: &str, flags: &[&str]) -> Run {
    let counter = sb
        .root()
        .join(format!("counter-{}", plan.replace(',', "-")));
    std::fs::create_dir_all(&counter).expect("the counter folder");
    let mut cmd = sb.ym_provider(&format!("claude=exec:{}", claude.display()));
    let out = cmd
        .env("YM_FAKE_GRADE", plan)
        .env("YM_FAKE_COUNTER", &counter)
        .arg("grade")
        .arg(sb.photos().join("a.ARW"))
        .arg("--reference")
        .arg(sb.root().join("reference.png"))
        .args(["--cpu", "--auto-provider", "claude"])
        .args(flags)
        .output()
        .expect("run ym");
    Run {
        code: out.status.code().expect("an exit code"),
        stdout: text(&out.stdout),
        stderr: text(&out.stderr),
    }
}

/// A sandbox with the photo and the reference, and the double.
fn rig() -> Option<(Sandbox, PathBuf)> {
    let claude = double()?;
    let sb = Sandbox::new();
    photo(&sb);
    reference(&sb);
    Some((sb, claude))
}

/// The Reference Grade item of a settings document, by node id.
fn container(document: &Value, id: u64) -> &Value {
    document["nodes"]["items"]
        .as_array()
        .expect("items")
        .iter()
        .find(|i| i["id"] == id)
        .unwrap_or_else(|| panic!("no node {id} in {document}"))
}

/// How many nodes the container's inner graph holds, Input and Output not counted.
fn inner_nodes(container: &Value) -> usize {
    container["graph"]["items"]
        .as_array()
        .map_or(0, |items| items.iter().filter(|i| i["id"].is_u64()).count())
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).expect("read")).expect("JSON")
}

#[test]
fn a_grade_that_ends_done_writes_the_container_and_exits_0() {
    let Some((sb, claude)) = rig() else { return };
    let out = sb.root().join("grade.json");
    let run = grade(
        &sb,
        &claude,
        "good,good,done",
        &["--out-settings", &out.to_string_lossy()],
    );
    assert_eq!(run.code, 0, "{}", run.stderr);
    assert!(
        run.stdout.is_empty(),
        "stdout is for data: {:?}",
        run.stdout
    );
    let document = read_json(&out);
    let node = container(&document, 2);
    assert_eq!(node["kind"], "agent_grade");
    assert_eq!(node["summary"], "A warm, low-key look.");
    assert_eq!(inner_nodes(node), 1, "{node}");
    // After Main: Main → 2 → Output.
    let links = document["nodes"]["links"].to_string();
    assert!(!links.contains(r#"{"from":{"node":1,"port":"picture"},"to":{"node":"output""#));
    assert!(
        run.stderr
            .contains("Added a Reference Grade after Main as node 2."),
        "{}",
        run.stderr
    );
    assert!(
        run.stderr.contains("will send the reference picture"),
        "{}",
        run.stderr
    );
    assert!(run.stderr.contains("Graded in 2 rounds"), "{}", run.stderr);
    assert!(run.stderr.contains("Settings written to"), "{}", run.stderr);
}

#[test]
fn the_rounds_are_printed_on_stderr_as_they_happen() {
    let Some((sb, claude)) = rig() else { return };
    let run = grade(&sb, &claude, "good,good,done", &[]);
    assert_eq!(run.code, 0, "{}", run.stderr);
    let lines: Vec<&str> = run.stderr.lines().collect();
    let at = |needle: &str| {
        lines
            .iter()
            .position(|l| l.contains(needle))
            .unwrap_or_else(|| panic!("no {needle:?} in\n{}", run.stderr))
    };
    // The stages in order, then each round's sentence and table summary.
    let structure = at("Reading the look · Asking Claude Code");
    let first = at("Round 1 of 6 · Asking Claude Code");
    let second = at("Round 2 of 6 · Asking Claude Code");
    assert!(structure < first && first < second, "{}", run.stderr);
    assert!(
        run.stderr.contains("Round 1 of 6 · Measuring"),
        "{}",
        run.stderr
    );
    let round_1 = at("Round 1 · ");
    assert!(first < round_1 && round_1 < second, "{}", run.stderr);
    assert!(
        lines[round_1].contains("rows in tolerance"),
        "{}",
        lines[round_1]
    );
    assert!(lines[at("Structure · ")].contains("A warm, low-key look."));
    // stdout is the document, nothing else.
    let document: Value = serde_json::from_str(&run.stdout).expect("the document on stdout");
    assert_eq!(container(&document, 2)["kind"], "agent_grade");
}

#[test]
fn a_grade_that_reaches_the_rounds_limit_exits_0_and_says_so() {
    let Some((sb, claude)) = rig() else { return };
    // Every answer is `good`: the agent never says it is done.
    let run = grade(&sb, &claude, "good", &[]);
    assert_eq!(run.code, 0, "{}", run.stderr);
    assert!(
        run.stderr.contains("Stopped after 6 rounds"),
        "{}",
        run.stderr
    );
    let document: Value = serde_json::from_str(&run.stdout).expect("the document");
    assert_eq!(container(&document, 2)["summary"], "A warm, low-key look.");
}

#[test]
fn an_error_exits_1_with_the_last_good_round_written() {
    let Some((sb, claude)) = rig() else { return };
    let out = sb.root().join("grade.json");
    // The structure pass and round 1 got through; round 2 hit a rate limit.
    let run = grade(
        &sb,
        &claude,
        "good,good,rate",
        &["--out-settings", &out.to_string_lossy()],
    );
    assert_eq!(run.code, 1, "{}", run.stderr);
    assert!(
        run.stderr
            .contains("Error: Claude Code reported a rate limit. Your grade is back to round 1."),
        "{}",
        run.stderr
    );
    let node = container(&read_json(&out), 2).clone();
    assert_eq!(
        node["summary"], "A warm, low-key look.",
        "the last good round is kept"
    );
    assert_eq!(inner_nodes(&node), 1);
}

#[test]
fn an_error_before_any_round_leaves_the_container_as_it_was() {
    let Some((sb, claude)) = rig() else { return };
    let run = grade(&sb, &claude, "crash", &[]);
    assert_eq!(run.code, 1, "{}", run.stderr);
    assert!(
        run.stderr
            .contains("Your node is as it was before this grade."),
        "{}",
        run.stderr
    );
    let document: Value = serde_json::from_str(&run.stdout).expect("the document");
    let node = container(&document, 2);
    assert_eq!(inner_nodes(node), 0, "an empty container: {node}");
    assert!(node.get("summary").is_none());
}

#[test]
fn node_grades_the_container_it_names_from_what_it_holds() {
    let Some((sb, claude)) = rig() else { return };
    let first = sb.root().join("first.json");
    let run = grade(
        &sb,
        &claude,
        "good,done",
        &["--out-settings", &first.to_string_lossy()],
    );
    assert_eq!(run.code, 0, "{}", run.stderr);
    // The document is the settings of the next run: node 2 is the container, and no second one is added.
    let second = sb.root().join("second.json");
    let run = grade(
        &sb,
        &claude,
        "good,done",
        &[
            "--settings",
            &first.to_string_lossy(),
            "--node",
            "2",
            "--out-settings",
            &second.to_string_lossy(),
            "--json",
        ],
    );
    assert_eq!(run.code, 0, "{}", run.stderr);
    assert!(
        !run.stderr.contains("Added a Reference Grade"),
        "{}",
        run.stderr
    );
    let object = &json_lines(run.stdout.as_bytes())[0];
    assert_eq!(object["node"], 2);
    assert_eq!(object["added"], false);
    let items = read_json(&second)["nodes"]["items"]
        .as_array()
        .expect("items")
        .len();
    assert_eq!(
        items,
        read_json(&first)["nodes"]["items"]
            .as_array()
            .expect("items")
            .len()
    );
}

#[test]
fn node_that_is_not_a_reference_grade_is_refused_in_plain_words() {
    let Some((sb, claude)) = rig() else { return };
    let run = grade(&sb, &claude, "good", &["--node", "1"]);
    assert_eq!(run.code, 2, "{}", run.stderr);
    assert!(
        run.stderr
            .contains("Node 1 is a corrector, not a Reference Grade."),
        "{}",
        run.stderr
    );
    assert!(run.stdout.is_empty());
    let run = grade(&sb, &claude, "good", &["--node", "9"]);
    assert_eq!(run.code, 2, "{}", run.stderr);
    assert!(
        run.stderr.contains("These settings have no node 9."),
        "{}",
        run.stderr
    );
}

#[test]
fn json_prints_one_object_with_the_rounds_and_the_document() {
    let Some((sb, claude)) = rig() else { return };
    let run = grade(&sb, &claude, "good,good,done", &["--json"]);
    assert_eq!(run.code, 0, "{}", run.stderr);
    let lines = json_lines(run.stdout.as_bytes());
    assert_eq!(lines.len(), 1, "one object: {}", run.stdout);
    let object = &lines[0];
    assert_eq!(object["end"], "done");
    assert_eq!(object["provider"], "claude");
    assert_eq!(object["node"], 2);
    assert_eq!(object["added"], true);
    assert_eq!(object["message"], "Graded in 2 rounds");
    assert_eq!(object["kept_round"], 2);
    assert_eq!(object["summary"], "A warm, low-key look.");
    assert!(object["settings_file"].is_null());
    let rounds = object["rounds"].as_array().expect("rounds");
    assert_eq!(
        rounds
            .iter()
            .map(|r| r["round"].as_u64().expect("round"))
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
    for round in rounds {
        assert!(
            round["sentence"].as_str().is_some_and(|s| !s.is_empty()),
            "{round}"
        );
        assert!(
            round["summary"]
                .as_str()
                .is_some_and(|s| s.contains("rows in tolerance")),
            "{round}"
        );
        assert!(round["flagged"].is_boolean());
    }
    assert_eq!(container(&object["settings"], 2)["kind"], "agent_grade");
    // The rounds are on stderr as well.
    assert!(run.stderr.contains("Round 2 of 6"), "{}", run.stderr);
}

#[test]
fn the_document_renders_with_ym_render() {
    let Some((sb, claude)) = rig() else { return };
    let out = sb.root().join("grade.json");
    let run = grade(
        &sb,
        &claude,
        "good,done",
        &["--out-settings", &out.to_string_lossy()],
    );
    assert_eq!(run.code, 0, "{}", run.stderr);
    let render = sb
        .ym()
        .args([
            "render",
            "--cpu",
            "--auto-provider",
            "yellowmoon",
            "--overwrite",
            "--settings",
        ])
        .arg(&out)
        .arg("--out")
        .arg(sb.root().join("exports"))
        .arg(sb.photos().join("a.ARW"))
        .assert()
        .success();
    assert!(!text(&render.get_output().stdout).is_empty());
}

#[test]
fn a_small_model_is_noticed_on_stderr_and_the_grade_goes_on() {
    let Some((sb, claude)) = rig() else { return };
    let run = grade(&sb, &claude, "haiku,done", &[]);
    assert_eq!(run.code, 0, "{}", run.stderr);
    assert!(
        run.stderr
            .contains("Warning: Claude Code answered with a small model."),
        "{}",
        run.stderr
    );
    assert!(run.stderr.contains("Graded in 1 round"), "{}", run.stderr);
}

#[test]
fn without_a_program_named_or_saved_it_is_a_usage_error() {
    let Some((sb, claude)) = rig() else { return };
    let out = sb
        .ym_provider(&format!("claude=exec:{}", claude.display()))
        .arg("grade")
        .arg(sb.photos().join("a.ARW"))
        .arg("--reference")
        .arg(sb.root().join("reference.png"))
        .output()
        .expect("run ym");
    assert_eq!(out.status.code(), Some(2), "{}", text(&out.stderr));
    let said = text(&out.stderr);
    assert!(
        said.contains("Reference Grade needs Claude Code or Antigravity."),
        "{said}"
    );
    assert!(said.contains("--auto-provider claude"), "{said}");
    // Default Auto and Apple's model cannot grade.
    for word in ["yellowmoon", "apple"] {
        let out = sb
            .ym()
            .arg("grade")
            .arg(sb.photos().join("a.ARW"))
            .arg("--reference")
            .arg(sb.root().join("reference.png"))
            .args(["--auto-provider", word])
            .output()
            .expect("run ym");
        assert_eq!(out.status.code(), Some(2), "{word}: {}", text(&out.stderr));
    }
}

#[test]
fn the_saved_program_grades_only_where_the_app_has_its_grade_consent() {
    let Some((sb, claude)) = rig() else { return };
    let run_saved = |sb: &Sandbox| {
        let counter = sb.root().join("counter-saved");
        std::fs::create_dir_all(&counter).expect("counter");
        let out = sb
            .ym_provider(&format!("claude=exec:{}", claude.display()))
            .env("YM_FAKE_GRADE", "good,done")
            .env("YM_FAKE_COUNTER", &counter)
            .arg("grade")
            .arg(sb.photos().join("a.ARW"))
            .arg("--reference")
            .arg(sb.root().join("reference.png"))
            .arg("--cpu")
            .output()
            .expect("run ym");
        (out.status.code(), text(&out.stderr))
    };
    // Claude Code is the saved program, and only Auto's consent is saved: a grade has its own.
    sb.set_auto_provider("claude", &["claude"]);
    let (code, said) = run_saved(&sb);
    assert_eq!(code, Some(2), "{said}");
    assert!(
        said.contains(
            "You haven't agreed to send pictures to Claude Code for Reference Grade yet."
        ),
        "{said}"
    );
    assert!(said.contains("--auto-provider claude"), "{said}");
    sb.write_preferences(&serde_json::json!({
        "auto_provider": "claude",
        "grade_consent": { "claude": true, "agy": false },
    }));
    let (code, said) = run_saved(&sb);
    assert_eq!(code, Some(0), "{said}");
    assert!(said.contains("Graded in 1 round"), "{said}");
}

#[test]
fn a_program_that_is_not_installed_is_an_error_that_says_so() {
    let Some((sb, _)) = rig() else { return };
    // `ym()` says no program is installed.
    let out = sb
        .ym()
        .arg("grade")
        .arg(sb.photos().join("a.ARW"))
        .arg("--reference")
        .arg(sb.root().join("reference.png"))
        .args(["--cpu", "--auto-provider", "claude"])
        .output()
        .expect("run ym");
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
    assert!(
        text(&out.stderr).contains("Error: Claude Code"),
        "{}",
        text(&out.stderr)
    );
}

#[test]
fn a_reference_that_cannot_be_used_and_a_missing_photo_are_refused() {
    let Some((sb, claude)) = rig() else { return };
    let small = sb.root().join("small.png");
    let file = std::fs::File::create(&small).expect("create");
    let mut encoder = png::Encoder::new(file, 16, 16);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder
        .write_header()
        .and_then(|mut w| w.write_image_data(&[128u8; 16 * 16 * 3]))
        .expect("write");
    let out = sb
        .ym_provider(&format!("claude=exec:{}", claude.display()))
        .arg("grade")
        .arg(sb.photos().join("a.ARW"))
        .arg("--reference")
        .arg(&small)
        .args(["--cpu", "--auto-provider", "claude"])
        .output()
        .expect("run ym");
    assert_eq!(out.status.code(), Some(2), "{}", text(&out.stderr));
    assert!(
        text(&out.stderr).contains("too small"),
        "{}",
        text(&out.stderr)
    );
    let out = sb
        .ym()
        .arg("grade")
        .arg(sb.photos().join("missing.ARW"))
        .arg("--reference")
        .arg(sb.root().join("reference.png"))
        .args(["--auto-provider", "claude"])
        .output()
        .expect("run ym");
    assert_eq!(out.status.code(), Some(5), "{}", text(&out.stderr));
}

#[test]
fn the_photo_and_the_reference_are_never_written() {
    let Some((sb, claude)) = rig() else { return };
    let photo = sb.photos().join("a.ARW");
    let before = std::fs::read(&photo).expect("read");
    let run = grade(
        &sb,
        &claude,
        "good",
        &["--out-settings", &photo.to_string_lossy()],
    );
    assert_eq!(run.code, 2, "{}", run.stderr);
    assert_eq!(std::fs::read(&photo).expect("read"), before);
}

/// Ctrl-C during a request: `ym` cancels the grade, writes the last good round, exits 130 and leaves no temporary folder.
#[cfg(unix)]
#[test]
fn ctrl_c_cancels_and_keeps_the_last_good_round() {
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};
    let Some((sb, claude)) = rig() else { return };
    let tmp = sb.root().join("tmp");
    let counter = sb.root().join("counter-ctrl-c");
    std::fs::create_dir_all(&tmp).expect("tmp");
    std::fs::create_dir_all(&counter).expect("counter");
    let log = sb.root().join("stderr.txt");
    let ym = assert_cmd::cargo::cargo_bin_cmd!("ym");
    let mut child = Command::new(ym.get_program())
        .env("YELLOWMOON_HOME", sb.home())
        .env("YELLOWMOON_DATA", common::data_dir())
        .env("HOME", sb.root())
        .env("TMPDIR", &tmp)
        .env_remove("RUST_LOG")
        .env(common::NO_APPLE_AUTO.0, common::NO_APPLE_AUTO.1)
        .env(common::NO_VISION.0, common::NO_VISION.1)
        .env(
            common::AUTO_PROVIDERS_ENV,
            format!("claude=exec:{}", claude.display()),
        )
        // The structure pass answers; round 1 sleeps for ten minutes.
        .env("YM_FAKE_GRADE", "good,timeout")
        .env("YM_FAKE_COUNTER", &counter)
        .arg("grade")
        .arg(sb.photos().join("a.ARW"))
        .arg("--reference")
        .arg(sb.root().join("reference.png"))
        .args(["--cpu", "--auto-provider", "claude"])
        .current_dir(sb.root())
        .stdout(Stdio::piped())
        .stderr(std::fs::File::create(&log).expect("log"))
        .spawn()
        .expect("start ym");
    // Wait for the request of round 1 to begin.
    let deadline = Instant::now() + Duration::from_secs(180);
    loop {
        let said = std::fs::read_to_string(&log).unwrap_or_default();
        if said.contains("Round 1 of 6 · Asking Claude Code") {
            break;
        }
        assert!(Instant::now() < deadline, "round 1 never began:\n{said}");
        assert!(
            child.try_wait().expect("wait").is_none(),
            "ym ended on its own:\n{said}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    std::thread::sleep(Duration::from_millis(300));
    Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .expect("send Ctrl-C");
    let out = child.wait_with_output().expect("ym ends");
    let said = std::fs::read_to_string(&log).unwrap_or_default();
    assert_eq!(out.status.code(), Some(130), "{said}");
    assert!(
        said.contains("Cancelled. Your grade is at the structure pass."),
        "{said}"
    );
    // The structure pass is the last good round: its container is on stdout.
    let document: Value = serde_json::from_slice(&out.stdout).expect("the document on stdout");
    let node = container(&document, 2);
    assert_eq!(node["summary"], "A warm, low-key look.");
    assert_eq!(inner_nodes(node), 1);
    let left: Vec<_> = std::fs::read_dir(&tmp)
        .expect("tmp")
        .flatten()
        .map(|e| e.file_name())
        .collect();
    assert!(left.is_empty(), "temporary folders left: {left:?}");
}
