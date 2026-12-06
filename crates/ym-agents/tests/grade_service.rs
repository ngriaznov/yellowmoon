//! The grade service (`docs/35` sections 5 and 7, AG-09) against the two test doubles and a real core with a synthetic photo: the
//! "Loop" row of section 13. A grade of three rounds ending `done`; a bad answer repaired; two bad answers revert with the message; a
//! time-out, a rate limit, a crash and a sign-out mid-grade revert to the last good round; cancel keeps the last good round; the caps;
//! an unavailable mask kind is refused with its sentence; nothing written to disk but the temporary folders, and those deleted.

mod common;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::{Run, double, leftovers, read_runs};
use serde_json::{Value, json};
use tempfile::TempDir;
use ym_agents::grade::GradeRunner;
use ym_agents::grade_service::{
    End, GradeEvent, GradeRequest, GradeResult, GradeService, Limits, Stage, StartError,
    StopReason, UseRoundError,
};
use ym_agents::tool::{Tool, Tuning};
use ym_core::app::{Core, CoreOptions};
use ym_core::auto_provider::AutoConsent;
use ym_core::preferences::PreferencesPatch;
use ym_core::session::{OpenOptions, PhotoId};
use ym_core::settings::{DevelopSettings, SettingsPatch};
use ym_core::vision::{FakeAnswer, FakeVision, VisionKind, VisionMasks, VisionProvider};
use ym_gpu::queue::CancelToken;
use ym_raw::testgen::ArwBuilder;

const MODEL: &str = "ILCE-7RM4";
const NODE: u32 = 2;

/// A core with one synthetic photo that has a Reference Grade container (node 2) and a reference chosen for it.
struct Rig {
    core: Core,
    app: TempDir,
    folder: TempDir,
    photo: PhotoId,
    service: Arc<GradeService>,
}

/// The mosaic of a 6 by 4 patchwork under a light with this camera white, noiseless.
fn mosaic(width: u32, height: u32, white: [f64; 3], black: f64, white_level: f64) -> Vec<u16> {
    let peak = white.iter().copied().fold(0.0, f64::max);
    let range = white_level - black;
    let colours = [
        [1.0, 0.55, 0.40],
        [0.35, 0.80, 0.35],
        [0.40, 0.50, 0.90],
        [0.90, 0.80, 0.30],
    ];
    let mut out = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let c = [0usize, 1, 1, 2][((y & 1) * 2 + (x & 1)) as usize];
            let k = ((y * 4 / height) * 6 + x * 6 / width) as usize;
            let m = 0.12 + 0.88 * ((k * 7 % 24) as f64 / 23.0);
            let rho = if k % 5 == 3 {
                colours[(k / 5) % 4][c]
            } else {
                1.0
            };
            let v = 0.9 * 0.4 * m * rho * white[c] / peak;
            out.push((black + v.clamp(0.0, 1.0) * range).round() as u16);
        }
    }
    out
}

fn pic(from: Value, to: Value) -> Value {
    json!({ "from": { "node": from, "port": "picture" }, "to": { "node": to, "port": "picture" } })
}

impl Rig {
    fn new() -> Self {
        Self::with_vision(None)
    }

    /// A rig whose core has this Vision provider (the Mac's People and Subject masks).
    fn with_vision(vision: Option<Arc<dyn VisionProvider>>) -> Self {
        let app = tempfile::tempdir().expect("app root");
        let folder = tempfile::tempdir().expect("photos");
        let white: [f64; 3] = [0.62, 1.0, 0.55];
        let (w, h) = (480u32, 320u32);
        let wb = |c: usize| (1024.0 * white[1] / white[c]).round() as u16;
        ArwBuilder::new(MODEL, w, h)
            .black([512; 4])
            .white([16300; 3])
            .wb(Some([wb(0), 1024, 1024, wb(2)]))
            .exposure_comp(0, 10)
            .iso(400)
            .write_to(
                &folder.path().join("DSC00001.ARW"),
                &mosaic(w, h, white, 512.0, 16300.0),
            )
            .expect("a synthetic ARW");
        let data = ym_core::data_dir::find_data_dir().expect("the data folder");
        let mut options = CoreOptions::new(data.clone(), app.path().to_path_buf());
        options.render.data_root = Some(data);
        options.render.vision = vision.map(VisionMasks::new);
        options.decode_threads = 2;
        options.thumbnails = false;
        let core = Core::open(options).expect("a core");
        let out = core
            .session
            .open(&[folder.path().to_path_buf()], OpenOptions::default());
        assert_eq!(out.added.len(), 1);
        assert!(core.session.wait_idle(Duration::from_secs(60)), "decoded");
        let photo = out.added[0];
        let rig = Self {
            core,
            app,
            folder,
            photo,
            service: GradeService::new(),
        };
        rig.add_container();
        rig.agree();
        rig.choose_reference();
        rig
    }

    fn settings(&self) -> DevelopSettings {
        self.core.session.view(self.photo).expect("view").settings
    }

    fn add_container(&self) {
        let now = self.settings();
        let mut doc = serde_json::to_value(&now).expect("settings");
        doc["nodes"] = json!({
            "items": [ { "id": 1 }, { "id": NODE, "kind": "agent_grade", "pos": [1, 0.0] } ],
            "links": [ pic(json!("input"), json!(1)), pic(json!(1), json!(NODE)), pic(json!(NODE), json!("output")) ] });
        let next = serde_json::from_value::<DevelopSettings>(doc)
            .expect("a document")
            .validated()
            .expect("a valid graph")
            .0;
        self.core
            .update_settings(self.photo, &SettingsPatch::between(&now, &next))
            .expect("the container is added");
    }

    fn agree(&self) {
        let consent = AutoConsent {
            claude: true,
            agy: true,
        };
        self.core
            .preferences_set(&PreferencesPatch {
                grade_consent: Some(consent),
                ..PreferencesPatch::default()
            })
            .expect("the consent is saved");
    }

    fn choose_reference(&self) {
        let src = ym_core::pipeline::PhotoSource::from_session(&self.core.session, self.photo)
            .expect("a source");
        let p = self
            .core
            .renderer
            .advisor_picture(&src, &CancelToken::new())
            .expect("a picture");
        let path = self.folder.path().join("reference.png");
        std::fs::write(
            &path,
            ym_core::pipeline::thumbs::encode_png_rgb8(p.width, p.height, &p.rgb).expect("a png"),
        )
        .expect("write");
        self.core
            .reference_choose_file(self.photo, NODE, &path, None)
            .expect("a reference");
    }

    /// The inner graph the node holds now.
    fn inner(&self) -> Value {
        serde_json::to_value(self.settings()).expect("settings")["nodes"]["items"]
            .as_array()
            .expect("items")
            .iter()
            .find(|i| i["id"] == NODE)
            .expect("the container")
            .clone()
    }

    fn apply(&self, patch: &SettingsPatch) {
        self.core
            .update_settings(self.photo, patch)
            .expect("the patch applies");
    }
}

/// A runner over the double with a plan, a record folder and a temporary folder of its own.
struct Fx {
    runner: Option<GradeRunner>,
    record: TempDir,
    temp: TempDir,
}

fn fx(tool: Tool, plan: &str) -> Fx {
    let (record, temp) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    let mut tuning = Tuning::for_tool(tool)
        .with_env("YM_FAKE_GRADE", plan)
        .with_env("YM_FAKE_RECORD", &record.path().to_string_lossy());
    tuning.temp_dir = Some(temp.path().to_path_buf());
    Fx {
        runner: Some(GradeRunner::custom(tool, double(tool), tuning)),
        record,
        temp,
    }
}

impl Fx {
    fn runs(&self) -> Vec<Run> {
        read_runs(self.record.path())
    }

    fn leftovers(&self) -> usize {
        leftovers(self.temp.path())
    }

    fn stdin(&self, k: usize) -> String {
        String::from_utf8_lossy(&self.runs()[k].stdin).into_owned()
    }
}

fn images(text: &str) -> usize {
    text.matches("\"type\":\"image\"").count()
}

fn grade(rig: &Rig, fx: &mut Fx, req: GradeRequest) -> (GradeResult, Vec<GradeEvent>) {
    let events = Mutex::new(Vec::new());
    let job = rig
        .service
        .begin(&rig.core, fx.runner.take().unwrap(), req)
        .expect("the grade starts");
    let result = job.run(&rig.core, &|e| events.lock().unwrap().push(e));
    (result, events.into_inner().unwrap())
}

fn request(rig: &Rig) -> GradeRequest {
    GradeRequest::new(rig.photo, NODE)
}

fn rounds_of(events: &[GradeEvent]) -> Vec<u32> {
    events
        .iter()
        .filter_map(|e| match e {
            GradeEvent::Round { entry, .. } => Some(entry.round),
            _ => None,
        })
        .collect()
}

const BOTH: [Tool; 2] = [Tool::Claude, Tool::Agy];

#[test]
fn a_grade_of_three_rounds_ends_done_with_one_patch() {
    let rig = Rig::new();
    for tool in BOTH {
        let mut fx = fx(tool, "good,good,good,done");
        let (result, events) = grade(&rig, &mut fx, request(&rig));
        assert_eq!(result.end, End::Done, "{tool:?}: {}", result.message);
        assert_eq!(result.message, "Graded in 3 rounds");
        assert_eq!(result.kept_round, Some(3));
        assert_eq!(rounds_of(&events), vec![0, 1, 2, 3]);
        assert!(matches!(events.last(), Some(GradeEvent::Ended(_))));
        assert_eq!(fx.runs().len(), 4, "the structure pass and three rounds");
        // The first request has the reference and the before picture; the rounds add the render.
        if tool == Tool::Claude {
            assert_eq!(images(&fx.stdin(0)), 2);
            assert_eq!(images(&fx.stdin(1)), 3);
            assert!(!fx.stdin(0).contains("\"History\""));
            assert!(
                fx.stdin(1)
                    .contains("Structure pass: A warm, low-key look.")
            );
        }
        // The container holds nothing until the caller applies the patch, which is one patch.
        assert_eq!(
            rig.inner().get("summary"),
            None,
            "nothing applied by the service"
        );
        let patch = result.patch.clone().expect("a patch");
        rig.apply(&patch);
        let node = rig.inner();
        assert_eq!(node["summary"], "A warm, low-key look.");
        let items = node["graph"]["items"].as_array().unwrap();
        let first = items.iter().find(|i| i["id"] == 1).unwrap();
        assert_eq!(first["note"], "Warm the frame.");
        assert!((first["trim"]["exposure_ev"].as_f64().unwrap() + 0.6).abs() < 1e-9);
        assert_eq!(fx.leftovers(), 0);
        // Put the node back for the other program.
        let before = SettingsPatch::between(&rig.settings(), &{
            let mut doc = serde_json::to_value(rig.settings()).unwrap();
            let items = doc["nodes"]["items"].as_array_mut().unwrap();
            let c = items.iter_mut().find(|i| i["id"] == NODE).unwrap();
            c.as_object_mut().unwrap().remove("graph");
            c.as_object_mut().unwrap().remove("summary");
            serde_json::from_value::<DevelopSettings>(doc)
                .unwrap()
                .validated()
                .unwrap()
                .0
        });
        rig.apply(&before);
    }
}

/// AG-10 (`docs/35` section 4.3): each round's event carries the container's patch for that round and its summary, so the panel can show the
/// inside live; the last round's equals the end's patch, and applying none of them is the service's rule.
#[test]
fn each_round_event_carries_the_round_s_inner_graph_and_summary() {
    let rig = Rig::new();
    let mut fx = fx(Tool::Claude, "good,good,done");
    let (result, events) = grade(&rig, &mut fx, request(&rig));
    let rounds: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            GradeEvent::Round {
                entry,
                patch,
                summary,
                ..
            } => Some((entry.round, patch.clone(), summary.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(rounds.len(), 3);
    for (round, patch, summary) in &rounds {
        let patch = patch
            .as_ref()
            .unwrap_or_else(|| panic!("round {round} has a patch"));
        assert!(!patch.is_empty(), "round {round}");
        assert_eq!(summary, "A warm, low-key look.", "round {round}");
    }
    assert_eq!(rounds.last().and_then(|r| r.1.clone()), result.patch);
    assert_eq!(
        rig.inner().get("summary"),
        None,
        "nothing applied while it ran"
    );
}

#[test]
fn progress_names_the_round_and_what_is_going_on() {
    let rig = Rig::new();
    let mut fx = fx(Tool::Claude, "good,done");
    let (_, events) = grade(&rig, &mut fx, request(&rig));
    let lines: Vec<String> = events
        .iter()
        .filter_map(|e| match e {
            GradeEvent::Progress(p) => Some(p.line.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(lines.first().map(String::as_str), Some("Preparing"));
    assert!(
        lines.contains(&"Reading the look · Asking Claude Code".to_owned()),
        "{lines:?}"
    );
    assert!(lines.contains(&"Reading the look · Rendering".to_owned()));
    assert!(lines.contains(&"Round 1 of 6 · Asking Claude Code".to_owned()));
    assert!(lines.contains(&"Round 1 of 6 · Measuring".to_owned()));
    let last_sentence = events.iter().rev().find_map(|e| match e {
        GradeEvent::Progress(p) => p.sentence.clone(),
        _ => None,
    });
    // The `done` answer's own sentence is the last one said.
    assert_eq!(last_sentence.as_deref(), Some("A warm, low-key look."));
    assert_eq!(Stage::Asking.words(Tool::Agy), "Asking Antigravity");
}

#[test]
fn a_bad_answer_is_asked_again_once_in_the_same_round() {
    let rig = Rig::new();
    for tool in BOTH {
        let mut fx = fx(tool, "good,bad,good,done");
        let (result, events) = grade(&rig, &mut fx, request(&rig));
        assert_eq!(result.end, End::Done, "{tool:?}: {}", result.message);
        assert_eq!(result.message, "Graded in 2 rounds");
        assert_eq!(rounds_of(&events), vec![0, 1, 2]);
        let runs = fx.runs();
        assert_eq!(runs.len(), 4, "the repair try is one more request");
        if tool == Tool::Claude {
            let repair = fx.stdin(2);
            assert!(
                repair.contains("Problems with your last answer"),
                "{repair}"
            );
            assert!(repair.contains("did not match the answer form"));
            assert_eq!(
                images(&repair),
                images(&fx.stdin(1)),
                "the same round again"
            );
            assert!(!fx.stdin(1).contains("Problems with your last answer"));
        }
        let patch = result.patch.expect("a patch");
        assert!(!patch.is_empty());
    }
}

#[test]
fn two_bad_answers_revert_to_the_last_good_round_with_the_message() {
    let rig = Rig::new();
    let mut fx = fx(Tool::Claude, "good,good,bad,bad");
    let (result, events) = grade(&rig, &mut fx, request(&rig));
    assert_eq!(result.end, End::Error);
    assert_eq!(
        result.message,
        "Claude Code answered in a form Yellowmoon can't read. Your grade is back to round 1."
    );
    assert_eq!(result.kept_round, Some(1));
    assert_eq!(rounds_of(&events), vec![0, 1]);
    assert_eq!(fx.runs().len(), 4);
    // What stays is round 1's graph.
    rig.apply(&result.patch.expect("round 1 is put in the node"));
    let items = rig.inner()["graph"]["items"].clone();
    let first = items
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["id"] == 1)
        .unwrap();
    assert!((first["trim"]["exposure_ev"].as_f64().unwrap() + 0.4).abs() < 1e-9);
}

#[test]
fn a_failure_with_no_good_round_leaves_the_node_as_it_was() {
    let rig = Rig::new();
    let mut fx = fx(Tool::Claude, "rate");
    let (result, events) = grade(&rig, &mut fx, request(&rig));
    assert_eq!(result.end, End::Error);
    assert_eq!(
        result.message,
        "Claude Code reported a rate limit. Your node is as it was before this grade."
    );
    assert_eq!((result.kept_round, result.patch), (None, None));
    assert!(rounds_of(&events).is_empty());
    assert!(rig.service.rounds(rig.photo, NODE).is_empty());
    assert_eq!(rig.inner().get("graph"), None);
}

#[test]
fn a_timeout_a_rate_limit_a_crash_and_a_sign_out_mid_grade_revert_to_the_last_good_round() {
    let rig = Rig::new();
    let cases = [
        ("timeout", "Claude Code gave no answer within 3 seconds."),
        ("rate", "Claude Code reported a rate limit."),
        ("crash", "Claude Code reported an error"),
        ("signedout", "Claude Code isn't signed in."),
    ];
    for (step, words) in cases {
        let mut fx = fx(Tool::Claude, &format!("good,good,{step}"));
        let mut req = request(&rig);
        req.limits.request = Duration::from_secs(3);
        let (result, events) = grade(&rig, &mut fx, req);
        assert_eq!(result.end, End::Error, "{step}: {}", result.message);
        assert!(
            result.message.starts_with(words),
            "{step}: {}",
            result.message
        );
        assert!(
            result.message.ends_with(" Your grade is back to round 1."),
            "{step}: {}",
            result.message
        );
        assert_eq!(result.kept_round, Some(1), "{step}");
        assert!(result.patch.is_some(), "{step}");
        assert_eq!(rounds_of(&events), vec![0, 1], "{step}");
        assert_eq!(fx.leftovers(), 0, "{step}: the temporary folders are gone");
    }
}

#[test]
fn cancel_between_rounds_keeps_the_last_good_round() {
    let rig = Rig::new();
    let mut fx = fx(Tool::Claude, "good,good,good");
    let events = Mutex::new(Vec::new());
    let job = rig
        .service
        .begin(&rig.core, fx.runner.take().unwrap(), request(&rig))
        .unwrap();
    let service = Arc::clone(&rig.service);
    let photo = rig.photo;
    let result = job.run(&rig.core, &|e| {
        if matches!(&e, GradeEvent::Round { entry, .. } if entry.round == 1) {
            assert!(service.cancel(photo, NODE));
        }
        events.lock().unwrap().push(e);
    });
    assert_eq!(result.end, End::Stopped(StopReason::Cancelled));
    assert_eq!(result.message, "Cancelled. Your grade is at round 1.");
    assert_eq!(result.kept_round, Some(1));
    assert!(result.patch.is_some());
    assert_eq!(fx.runs().len(), 2, "no request after the cancel");
    assert!(!rig.service.is_grading(rig.photo, NODE));
}

#[test]
fn cancel_stops_a_request_in_flight_and_keeps_the_last_good_round() {
    let rig = Rig::new();
    let mut fx = fx(Tool::Claude, "good,timeout");
    let service = Arc::clone(&rig.service);
    let photo = rig.photo;
    let started = Instant::now();
    let (result, _) = {
        let events = Mutex::new(Vec::new());
        let job = rig
            .service
            .begin(&rig.core, fx.runner.take().unwrap(), request(&rig))
            .unwrap();
        let result = job.run(&rig.core, &|e| {
            // The request of round 1 is with the program: cancel it from another thread.
            if matches!(&e, GradeEvent::Progress(p) if p.round == 1 && p.stage == Stage::Asking) {
                let service = Arc::clone(&service);
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(800));
                    service.cancel(photo, NODE);
                });
            }
            events.lock().unwrap().push(e);
        });
        (result, events.into_inner().unwrap())
    };
    assert_eq!(
        result.end,
        End::Stopped(StopReason::Cancelled),
        "{}",
        result.message
    );
    assert_eq!(result.kept_round, Some(0));
    assert_eq!(
        result.message,
        "Cancelled. Your grade is at the structure pass."
    );
    assert!(
        started.elapsed() < Duration::from_secs(60),
        "the ten-minute sleep was cut"
    );
    assert_eq!(fx.leftovers(), 0);
}

#[test]
fn cancel_before_anything_is_good_changes_nothing() {
    let rig = Rig::new();
    let mut fx = fx(Tool::Claude, "good");
    let job = rig
        .service
        .begin(&rig.core, fx.runner.take().unwrap(), request(&rig))
        .unwrap();
    assert!(rig.service.cancel(rig.photo, NODE));
    let result = job.run(&rig.core, &|_| {});
    assert_eq!(result.end, End::Stopped(StopReason::Cancelled));
    assert_eq!(result.message, "Cancelled. Nothing was changed.");
    assert_eq!(result.patch, None);
    assert!(fx.runs().is_empty(), "no program was started");
}

#[test]
fn the_sixth_round_ends_the_grade_with_its_sentence() {
    let rig = Rig::new();
    let mut fx = fx(Tool::Claude, "good");
    let (result, events) = grade(&rig, &mut fx, request(&rig));
    assert_eq!(result.end, End::Stopped(StopReason::Rounds));
    assert_eq!(result.message, "Stopped after 6 rounds");
    assert_eq!(result.kept_round, Some(6));
    assert_eq!(rounds_of(&events), (0..=6).collect::<Vec<u32>>());
    assert_eq!(fx.runs().len(), 7, "the structure pass and six rounds");
    assert!(result.patch.is_some());
}

#[test]
fn thirty_minutes_end_the_grade_and_keep_the_last_good_round() {
    let rig = Rig::new();
    let mut fx = fx(Tool::Claude, "good,timeout");
    let mut req = request(&rig);
    // The cap is 30 minutes; the test shortens it. A request never gets more than what is left of it.
    req.limits = Limits {
        rounds: 6,
        request: Duration::from_secs(300),
        total: Duration::from_secs(20),
    };
    let started = Instant::now();
    let (result, _) = grade(&rig, &mut fx, req);
    assert_eq!(
        result.end,
        End::Stopped(StopReason::Minutes),
        "{}",
        result.message
    );
    assert_eq!(result.message, "Stopped after 20 seconds");
    assert_eq!(result.kept_round, Some(0));
    assert!(started.elapsed() < Duration::from_secs(120));
    assert_eq!(Limits::default().total, Duration::from_secs(1800));
}

#[test]
fn a_request_cut_by_the_grade_cap_that_times_out_ends_the_grade_as_minutes() {
    // `agy` double: round 1 gets only what is left of the grade, so its own `--print-timeout` fires
    // first and it exits 3 with DEADLINE_EXCEEDED. That is the cap, not an error.
    let rig = Rig::new();
    let mut fx = fx(Tool::Agy, "good,deadline");
    let mut req = request(&rig);
    req.limits = Limits {
        rounds: 6,
        request: Duration::from_secs(300),
        total: Duration::from_secs(14),
    };
    let (result, _) = grade(&rig, &mut fx, req);
    assert_eq!(
        result.end,
        End::Stopped(StopReason::Minutes),
        "{}",
        result.message
    );
    assert_eq!(result.message, "Stopped after 14 seconds");
    assert_eq!(result.kept_round, Some(0));
    assert!(result.patch.is_some());
    assert_eq!(fx.runs().len(), 2, "the structure pass and the cut round");
    assert_eq!(fx.leftovers(), 0);
}

#[test]
fn a_request_that_runs_out_of_its_own_time_is_still_an_error() {
    // The request has its whole 12 s and the grade has plenty left: the time-out is the request's, not the cap's.
    let rig = Rig::new();
    let mut fx = fx(Tool::Agy, "good,deadline");
    let mut req = request(&rig);
    req.limits = Limits {
        rounds: 6,
        request: Duration::from_secs(12),
        total: Duration::from_secs(600),
    };
    let (result, _) = grade(&rig, &mut fx, req);
    assert_eq!(result.end, End::Error, "{}", result.message);
    assert!(
        result
            .message
            .starts_with("Antigravity gave no answer within 12 seconds"),
        "{}",
        result.message
    );
    assert!(!result.message.contains('{'));
}

#[test]
fn an_unavailable_mask_kind_is_refused_with_its_sentence() {
    let rig = Rig::new();
    let sentence = "Node 2 has a Subject mask, and this computer cannot make one.";
    // Repaired: the sentence is in the second request of the round, and the round goes on.
    let mut fx1 = fx(Tool::Claude, "unavailable_mask,good,done");
    let (result, _) = grade(&rig, &mut fx1, request(&rig));
    assert_eq!(result.end, End::Done, "{}", result.message);
    assert!(fx1.stdin(1).contains(sentence), "{}", fx1.stdin(1));
    // Twice: the grade stops, with the sentence in the message.
    let mut fx2 = fx(Tool::Claude, "unavailable_mask,unavailable_mask");
    let (result, _) = grade(&rig, &mut fx2, request(&rig));
    assert_eq!(result.end, End::Error);
    assert_eq!(
        result.message,
        format!(
            "Claude Code sent a graph Yellowmoon can't use: {sentence} Your node is as it was before this grade."
        )
    );
    assert_eq!(result.patch, None);
}

#[test]
fn an_answer_that_adds_a_brush_row_is_accepted_with_no_repair_try() {
    let rig = Rig::new();
    let mut fx = fx(Tool::Claude, "brush_mask,done");
    let (result, _) = grade(&rig, &mut fx, request(&rig));
    assert_eq!(result.end, End::Done, "{}", result.message);
    // One request per round: the Brush row was not sent back, and round 1 is not a repair of round 0.
    assert_eq!(fx.runs().len(), 2);
    assert!(!fx.stdin(1).contains("Brush mask"), "{}", fx.stdin(1));
    assert!(result.patch.is_some());
}

#[test]
fn rounds_after_the_first_carry_mask_pictures_and_the_regions_the_agent_named() {
    let rig = Rig::new();
    let mut fx = fx(Tool::Claude, "masked,masked,done");
    let (result, _) = grade(&rig, &mut fx, request(&rig));
    assert_eq!(result.end, End::Done, "{}", result.message);
    // Round 0 has two pictures; round 1: the reference, the before picture, the render and the mask picture of node 2.
    assert_eq!(images(&fx.stdin(0)), 2);
    let round1 = fx.stdin(1);
    assert_eq!(images(&round1), 4, "{round1}");
    assert!(round1.contains("Mask of node 2"));
    // The agent named "red bus" in its answer: it is in the tables from the next round.
    assert!(
        round1.contains("red bus"),
        "the named region is a row of the gap table"
    );
}

/// AG-14 (`docs/35` decision 94): a People row that found nobody is said in words in the next round, so the agent never has to guess
/// from a black mask picture; a row that found someone is not.
#[test]
fn a_detector_row_that_found_nothing_is_said_in_the_next_round() {
    let none = FakeVision::new().answering(VisionKind::People, FakeAnswer::NothingFound);
    let rig = Rig::with_vision(Some(Arc::new(none)));
    let mut first = fx(Tool::Claude, "people_mask,people_mask,done");
    let (result, _) = grade(&rig, &mut first, request(&rig));
    assert_eq!(result.end, End::Done, "{}", result.message);
    assert!(!first.stdin(0).contains("Mask rows that selected nothing"));
    let round1 = first.stdin(1);
    assert!(
        round1.contains("Mask rows that selected nothing"),
        "{round1}"
    );
    assert!(
        round1.contains("Node 2 'People', row 1 (People): Vision found no person in this photo."),
        "{round1}"
    );
    assert!(
        round1.contains("Mask of node 2"),
        "the mask picture is still sent"
    );

    // A People row that finds someone is not listed.
    let rig = Rig::with_vision(Some(Arc::new(FakeVision::new())));
    let mut again = fx(Tool::Claude, "people_mask,people_mask,done");
    let (result, _) = grade(&rig, &mut again, request(&rig));
    assert_eq!(result.end, End::Done, "{}", result.message);
    assert!(
        !again.stdin(1).contains("Mask rows that selected nothing"),
        "{}",
        again.stdin(1)
    );
}

#[test]
fn a_small_model_gets_the_notice_and_the_grade_goes_on() {
    let rig = Rig::new();
    let mut fx = fx(Tool::Claude, "haiku,good,done");
    let (result, events) = grade(&rig, &mut fx, request(&rig));
    assert_eq!(result.end, End::Done);
    let want = "Claude Code answered with a small model. Grades are much better with Sonnet or Opus; change the model in Claude Code.";
    assert_eq!(result.notice.as_deref(), Some(want));
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, GradeEvent::Notice { text, .. } if text == want))
            .count(),
        1,
        "said once"
    );
}

#[test]
fn grade_again_tells_the_agent_what_the_person_changed_and_start_over_empties_the_graph() {
    let rig = Rig::new();
    let mut first = fx(Tool::Claude, "good,done");
    let (result, _) = grade(&rig, &mut first, request(&rig));
    rig.apply(&result.patch.unwrap());
    // The person sets node 1's exposure to +0.4.
    let now = rig.settings();
    let mut doc = serde_json::to_value(&now).unwrap();
    let c = doc["nodes"]["items"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|i| i["id"] == NODE)
        .unwrap();
    c["graph"]["items"][1]["trim"]["exposure_ev"] = json!(0.4);
    let next = serde_json::from_value::<DevelopSettings>(doc)
        .unwrap()
        .validated()
        .unwrap()
        .0;
    rig.apply(&SettingsPatch::between(&now, &next));
    // Grade again: the history says so, and the current graph is theirs.
    let mut again = fx(Tool::Claude, "good,done");
    let (result, _) = grade(&rig, &mut again, request(&rig));
    assert_eq!(result.end, End::Done);
    let structure = again.stdin(0);
    assert!(
        structure.contains("You set node 1's exposure to +0.4"),
        "{structure}"
    );
    let compact: String = structure
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '\\')
        .collect();
    assert!(
        compact.contains("\"exposure_ev\":0.4"),
        "the current graph is the person's"
    );
    // Start over: an empty graph, and no edits to tell.
    let mut over = fx(Tool::Claude, "good,done");
    let mut req = request(&rig);
    req.start_over = true;
    let (result, _) = grade(&rig, &mut over, req);
    assert_eq!(result.end, End::Done);
    let structure = over.stdin(0);
    let compact: String = structure
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '\\')
        .collect();
    assert!(
        compact.contains("{\"items\":[{\"id\":\"input\"},{\"id\":\"output\"}]"),
        "{structure}"
    );
    assert!(!structure.contains("You set node"));
}

#[test]
fn the_rounds_are_kept_for_the_session_and_any_round_can_be_put_back() {
    let rig = Rig::new();
    let mut fx = fx(Tool::Claude, "good,good,good,done");
    let (result, _) = grade(&rig, &mut fx, request(&rig));
    rig.apply(&result.patch.unwrap());
    let rounds = rig.service.rounds(rig.photo, NODE);
    assert_eq!(
        rounds.iter().map(|r| r.round).collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    assert!(rounds.iter().all(|r| !r.thumbnail.rgb.is_empty()
        && r.thumbnail.width.max(r.thumbnail.height) <= 160
        && r.summary.contains(" rows in tolerance; ")));
    assert_eq!(
        rounds
            .iter()
            .filter(|r| r.in_use)
            .map(|r| r.round)
            .collect::<Vec<_>>(),
        vec![3]
    );
    assert_eq!(rounds[1].sentence, "Round 1: lowered the frame a little.");
    // Use round 1: one patch, and the node holds round 1's graph.
    let used = rig
        .service
        .use_round(&rig.core, rig.photo, NODE, 1)
        .unwrap();
    rig.apply(&used.patch);
    let items = rig.inner()["graph"]["items"].clone();
    let first = items
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["id"] == 1)
        .unwrap();
    assert!((first["trim"]["exposure_ev"].as_f64().unwrap() + 0.4).abs() < 1e-9);
    assert_eq!(
        rig.service
            .rounds(rig.photo, NODE)
            .iter()
            .filter(|r| r.in_use)
            .map(|r| r.round)
            .collect::<Vec<_>>(),
        vec![1]
    );
    assert_eq!(
        rig.service.use_round(&rig.core, rig.photo, NODE, 9),
        Err(UseRoundError::NoRound)
    );
    // Closing the photo drops them.
    rig.service.forget_photo(rig.photo);
    assert!(rig.service.rounds(rig.photo, NODE).is_empty());
}

#[test]
fn a_grade_does_not_start_without_what_it_needs() {
    let rig = Rig::new();
    let runner = |fx: &mut Fx| fx.runner.take().unwrap();
    // Not a container.
    let mut a = fx(Tool::Claude, "good");
    assert_eq!(
        rig.service
            .begin(&rig.core, runner(&mut a), GradeRequest::new(rig.photo, 1))
            .unwrap_err(),
        StartError::NotAContainer(1)
    );
    // No consent.
    rig.core
        .preferences_set(&PreferencesPatch {
            grade_consent: Some(AutoConsent::default()),
            ..PreferencesPatch::default()
        })
        .unwrap();
    let mut b = fx(Tool::Claude, "good");
    assert_eq!(
        rig.service
            .begin(&rig.core, runner(&mut b), request(&rig))
            .unwrap_err(),
        StartError::NoConsent("Claude Code")
    );
    // The run's own consent (`ym grade --auto-provider claude`) is enough.
    let mut c = fx(Tool::Claude, "good");
    let mut req = request(&rig);
    req.consent_for_run = true;
    let job = rig
        .service
        .begin(&rig.core, runner(&mut c), req)
        .expect("starts");
    // Busy while the first holds the node, and the program holds one grade.
    rig.agree();
    let mut d = fx(Tool::Claude, "good");
    assert_eq!(
        rig.service
            .begin(&rig.core, runner(&mut d), request(&rig))
            .unwrap_err(),
        StartError::Busy
    );
    drop(job);
    // The place is free again after the job is dropped unrun.
    let mut e = fx(Tool::Claude, "good");
    drop(
        rig.service
            .begin(&rig.core, runner(&mut e), request(&rig))
            .expect("free"),
    );
    // No reference.
    assert!(rig.core.reference_clear(rig.photo, NODE));
    let mut f = fx(Tool::Claude, "good");
    assert_eq!(
        rig.service
            .begin(&rig.core, runner(&mut f), request(&rig))
            .unwrap_err(),
        StartError::NoReference
    );
    assert_eq!(
        StartError::NoReference.to_string(),
        "Choose a reference picture first."
    );
}

fn listing(dir: &Path) -> BTreeSet<(PathBuf, u64)> {
    let mut out = BTreeSet::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            let meta = e.metadata().unwrap();
            if meta.is_dir() {
                stack.push(p);
            } else {
                out.insert((p, meta.len()));
            }
        }
    }
    out
}

#[test]
fn nothing_is_written_but_the_temporary_folders_and_those_are_deleted() {
    let rig = Rig::new();
    for tool in BOTH {
        let mut fx = fx(tool, "good,bad,good,done");
        let before = (listing(rig.app.path()), listing(rig.folder.path()));
        let (result, _) = grade(&rig, &mut fx, request(&rig));
        assert_eq!(result.end, End::Done, "{}", result.message);
        // Not the app folder (no preferences, sidecar, history or round file), not the photos' folder.
        assert_eq!(
            before,
            (listing(rig.app.path()), listing(rig.folder.path())),
            "{tool:?}"
        );
        // The program's temporary folders were made in the runner's folder and are gone.
        assert_eq!(fx.leftovers(), 0, "{tool:?}");
        assert_eq!(
            std::fs::read_dir(fx.temp.path()).unwrap().count(),
            0,
            "{tool:?}: nothing at all is left"
        );
        // The photo's settings did not change by themselves.
        assert_eq!(rig.inner().get("summary"), None);
        assert!(!rig.service.is_grading(rig.photo, NODE));
    }
}

#[test]
fn the_same_answers_give_the_same_patch_whoever_calls() {
    // The app and `ym grade` call this one service: same photo, same reference, same answers, same bytes (rule 8).
    let rig = Rig::new();
    let mut patches = Vec::new();
    for _ in 0..2 {
        let mut fx = fx(Tool::Claude, "good,good,done");
        let (result, _) = grade(&rig, &mut fx, request(&rig));
        patches.push(serde_json::to_string(&result.patch.unwrap()).unwrap());
    }
    assert_eq!(patches[0], patches[1]);
}

#[test]
fn the_app_and_the_command_line_both_use_the_service() {
    // The shell's API calls `ym_agents::grade_service`; so does `ym grade` (AG-11) when it lands. Neither has a loop of its own.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let api = std::fs::read_to_string(root.join("src-tauri/src/api.rs")).unwrap();
    assert!(
        api.contains("ym_agents::grade_service"),
        "the app's API runs the service"
    );
    assert!(!api.contains("GradeRunner::run") && !api.contains(".run(&GradeRound"));
}
