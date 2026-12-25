//! Fujifilm RAF files at the entry points of `ym` (`docs/39-fuji-raf.md` section 5), on synthetic
//! files of `ym_raw::testgen::raf`: every compression mode, X-Trans and Bayer.

mod common;

use std::path::{Path, PathBuf};

use common::{Sandbox, json_lines, lines, text};
use serde_json::Value;
use ym_raw::testgen::raf::{RafBuilder, invalid_lens_tables};

const W: u32 = 768;
const H: u32 = 516;

const CAMERA_SENTENCE: &str =
    "This Fujifilm camera's raw files are not supported. Yellowmoon reads the X and GFX cameras.";
const MOSAIC_SENTENCE: &str = "Yellowmoon can't read this compressed Fujifilm file. It reads this camera's uncompressed files.";

const LENS_LINE: &str =
    "Lens corrections: from the file (vignetting, distortion, chromatic aberration)";

#[derive(Clone, Copy, Debug)]
enum Mode {
    Uncompressed,
    Lossless,
    Lossy,
}

const MODES: [Mode; 3] = [Mode::Uncompressed, Mode::Lossless, Mode::Lossy];

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Uncompressed => "uncompressed",
            Self::Lossless => "lossless",
            Self::Lossy => "lossy",
        }
    }
}

fn samples() -> Vec<u16> {
    (0..H)
        .flat_map(|y| (0..W).map(move |x| (x, y)))
        .map(|(x, y)| (1200 + (x * 11 + y * 7) % 9000 + (x % 3) * 40) as u16)
        .collect()
}

fn builder(xtrans: bool, mode: Mode) -> RafBuilder {
    let values = samples();
    let mut b = if xtrans {
        RafBuilder::xtrans(W, H, 14, &values)
    } else {
        RafBuilder::bayer(W, H, 14, &values)
    };
    match mode {
        Mode::Uncompressed => {}
        Mode::Lossless => {
            b.compress(&values, None);
        }
        Mode::Lossy => {
            b.compress(&values, Some(&[2]));
        }
    }
    b
}

fn write(sb: &Sandbox, name: &str, builder: &RafBuilder) -> PathBuf {
    let path = sb.photos().join(name);
    std::fs::write(&path, builder.build()).expect("write a synthetic RAF");
    path
}

/// The value of the text row `label` of `ym info`.
fn row<'a>(out: &'a str, label: &str) -> Option<&'a str> {
    out.lines()
        .find_map(|l| l.trim_start().strip_prefix(label)?.strip_prefix(' '))
        .map(str::trim)
}

fn info(sb: &Sandbox, path: &Path) -> (String, Value) {
    let shown = sb.ym().arg("info").arg(path).assert().success();
    let out = text(&shown.get_output().stdout);
    let shown = sb
        .ym()
        .args(["info", "--json"])
        .arg(path)
        .assert()
        .success();
    (out, json_lines(&shown.get_output().stdout).remove(0))
}

#[test]
fn info_says_the_compression_the_mosaic_and_the_route() {
    let sb = Sandbox::new();
    for xtrans in [true, false] {
        for mode in MODES {
            // The cameras write the extension in capitals.
            let path = write(&sb, "DSCF0001.RAF", &builder(xtrans, mode));
            let (out, v) = info(&sb, &path);
            let name = mode.name();
            let compression = match mode {
                Mode::Uncompressed => "uncompressed RAF".to_owned(),
                _ => format!("{name} compressed RAF"),
            };
            let image = row(&out, "Image").expect("an Image row");
            assert!(image.contains(&compression), "{out}");
            let body = if xtrans { "X-T3" } else { "X-A5" };
            assert_eq!(
                row(&out, "Camera"),
                Some(format!("FUJIFILM {body}").as_str())
            );
            let (route, id) = if xtrans {
                ("Fujifilm (registry)", "fujifilm_registry")
            } else {
                ("Fujifilm (stand-in)", "fujifilm_stand_in")
            };
            assert_eq!(row(&out, "Route"), Some(route), "{out}");
            assert_eq!(v["route"], id);
            assert_eq!(v["status"], "ok", "{v}");
            assert_eq!(v["raw"]["decode"], format!("raf_{name}"));
            assert_eq!(v["raw"]["description"], compression);
            assert_eq!(v["raw"]["supported"], true);
            let cfa = v["raw"]["cfa"].as_str().expect("a mosaic");
            assert!(image.ends_with(&format!("({cfa})")), "{out}");
            assert_eq!(cfa.len(), if xtrans { 41 } else { 4 }, "{cfa}");
            assert_eq!(v["raf"]["dynamic_range_percent"], 200);
            assert_eq!(v["raf"]["exposure_offset_ev"], -0.72);
            assert_eq!(row(&out, "Dynamic range"), Some("200 %"));
            assert_eq!(row(&out, "Exposure offset"), Some("-0.72 EV"));
            assert_eq!(v["camera"]["lens_corrections"], LENS_LINE);
            assert_eq!(
                row(&out, "Lens corrections"),
                LENS_LINE.strip_prefix("Lens corrections: ")
            );
            // A borrowed profile says whose colour data it is, in both forms.
            let note = v["camera"]["note"].as_str();
            assert_eq!(note.is_some(), !xtrans, "{note:?}");
            assert_eq!(row(&out, "Card"), note);
            // The path differs per run; nothing else of a Fujifilm photo names another maker.
            let shown = out.lines().skip(1).collect::<Vec<_>>().join("\n");
            let mut json = v.clone();
            json["input"] = Value::Null;
            for words in [shown, json.to_string()] {
                assert!(!words.contains("Sony") && !words.contains("ARW"), "{words}");
            }
        }
    }
}

#[test]
fn info_says_none_for_lens_tables_that_are_refused() {
    let sb = Sandbox::new();
    let mut raf = builder(true, Mode::Uncompressed);
    // Too few knots, so the table is dropped (`docs/39` section 4.1).
    raf.lens = invalid_lens_tables();
    let (out, v) = info(&sb, &write(&sb, "DSCF0001.RAF", &raf));
    assert_eq!(v["camera"]["lens_corrections"], "Lens data: none");
    assert_eq!(row(&out, "Lens data"), Some("none"));
}

/// Rounds every non-integer number to four significant digits, as the ARW snapshot does.
fn round_floats(v: &mut Value) {
    match v {
        Value::Number(n) if n.is_f64() => {
            let x = n.as_f64().expect("f64");
            if x != 0.0 && x.is_finite() {
                let rounded: f64 = format!("{x:.3e}").parse().expect("number");
                *v = serde_json::json!(rounded);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(round_floats),
        Value::Object(map) => map.values_mut().for_each(round_floats),
        _ => {}
    }
}

#[test]
fn json_snapshot_of_a_synthetic_x_t3() {
    let sb = Sandbox::new();
    let path = write(&sb, "DSCF0001.RAF", &builder(true, Mode::Lossless));
    let shown = sb
        .ym()
        .args(["info", "--json", "--apple-auto", "off"])
        .arg(&path)
        .assert()
        .success();
    let mut v = json_lines(&shown.get_output().stdout).remove(0);
    v["input"] = Value::from("[path]");
    v["preview"] = Value::from("[preview location]");
    round_floats(&mut v);
    insta::assert_json_snapshot!(v);
}

#[test]
fn a_folder_of_rafs_renders_and_the_originals_are_not_written_to() {
    let sb = Sandbox::new();
    let mut before = Vec::new();
    let mut expected = Vec::new();
    for xtrans in [true, false] {
        for mode in MODES {
            let stem = format!("{}_{}", if xtrans { "x" } else { "b" }, mode.name());
            let path = write(&sb, &format!("{stem}.RAF"), &builder(xtrans, mode));
            before.push((path.clone(), std::fs::read(&path).expect("read")));
            expected.push(sb.default_export().join(format!("{stem}_signature.jpg")));
        }
    }
    expected.sort();
    let done = sb.ym().arg("render").arg(sb.photos()).assert().success();
    let mut written: Vec<PathBuf> = lines(&done.get_output().stdout)
        .into_iter()
        .map(PathBuf::from)
        .collect();
    written.sort();
    assert_eq!(written, expected);
    for (path, bytes) in before {
        assert_eq!(std::fs::read(&path).expect("read"), bytes, "{path:?}");
    }
}

#[test]
fn a_refused_raf_says_why_and_does_not_stop_the_others() {
    let sb = Sandbox::new();
    let mut fine_pix = builder(false, Mode::Uncompressed);
    fine_pix.model = "FinePix S5Pro".to_owned();
    let fine_pix = write(&sb, "old.RAF", &fine_pix);
    // An X-Trans phase of the X-T1: read uncompressed, refused compressed.
    let mut phase = builder(true, Mode::Uncompressed);
    phase.model = "X-T1".to_owned();
    phase.compression = ym_raw::raf::RafCompression::Lossless;
    phase.shift_xtrans(1, 0);
    let phase = write(&sb, "phase.raf", &phase);
    write(&sb, "good.Raf", &builder(true, Mode::Uncompressed));

    let done = sb.ym().arg("render").arg(sb.photos()).assert().code(1);
    assert_eq!(
        lines(&done.get_output().stdout),
        [sb.default_export()
            .join("good_signature.jpg")
            .display()
            .to_string()]
    );
    let err = text(&done.get_output().stderr);
    assert!(
        err.contains(&format!("old.RAF: {CAMERA_SENTENCE}")),
        "{err}"
    );
    assert!(err.contains(MOSAIC_SENTENCE), "{err}");

    let shown = sb
        .ym()
        .args(["info", "--json"])
        .arg(&fine_pix)
        .assert()
        .failure();
    let v = json_lines(&shown.get_output().stdout).remove(0);
    assert_eq!(v["error"]["kind"], "unsupported");
    assert_eq!(v["error"]["message"], CAMERA_SENTENCE);
    let shown = sb.ym().arg("info").arg(&phase).output().expect("run");
    let said = text(&shown.stdout) + &text(&shown.stderr);
    assert!(said.contains(MOSAIC_SENTENCE), "{said}");
}
