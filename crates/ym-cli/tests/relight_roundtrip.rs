//! The `ym:Settings` round trip of a Relight node (`docs/36` section 9, RL-12): a settings file with a node of each type is
//! exported by the binary as a JPEG, a TIFF, a PNG and a DNG (the XMP packet of the file, `docs/12`), and the packet's `ym:Settings`
//! reads back, through the core's own reader, to the settings the file gave: every field of the node, the groups of the types that
//! are not in use too, the trim and the grade, and the masks. The analytic surface (`YELLOWMOON_TEST_SURFACE`) stands for the network,
//! so the test needs no weights.

mod common;

use common::Sandbox;
use ym_core::settings::{DevelopSettings, LightType};
use ym_looks::library::LookId;

/// The text of one XMP property (`ym:Settings`) from the packet in `bytes` (it is plain text in all four formats).
fn xmp_property(bytes: &[u8], name: &str) -> Option<String> {
    let text = String::from_utf8_lossy(bytes);
    let begin = text.find("<?xpacket begin")?;
    let text = &text[begin..];
    let open = format!("<{name}>");
    let close = format!("</{name}>");
    let from = text.find(&open)? + open.len();
    let to = from + text[from..].find(&close)?;
    Some(text[from..to].to_owned())
}

/// The node of `type` with values that are not the defaults in any group, so that a field dropped on the way shows.
fn graph(light_type: &str) -> serde_json::Value {
    serde_json::json!({ "nodes": {
        "items": [
            { "id": 2, "kind": "relight", "name": "Round trip", "bypass": false, "pos": [3, 0],
              "trim": { "exposure_ev": 1.75, "temperature": -12.5, "tint": 6 },
              "grade": { "contrast": { "kind": "manual", "value": 12 }, "saturation": { "kind": "manual", "value": -8 } },
              "light": { "type": light_type, "softness": 35,
                "directional": { "azimuth_deg": 250, "elevation_deg": 33 },
                "point": { "position": [0.21, 0.64], "height": 9, "reach": 27 },
                "spot": { "position": [0.15, 0.25], "target": [0.7, 0.55], "height": 31, "reach": 72, "beam_deg": 64, "beam_edge": 22 },
                "fill": { "azimuth_deg": 40, "elevation_deg": 12, "spread": 45, "occlusion": 70, "radius": 33 } },
              "masks": { "invert": false, "items": [
                { "kind": "radial", "mode": "add", "invert": false, "enabled": true, "opacity": 0.8, "feather": 0.3 } ] } }
        ],
        "links": [
            { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
            { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
            { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
        ] } })
}

#[test]
fn a_relight_node_of_each_type_reads_back_from_the_xmp_of_every_format() {
    let sb = Sandbox::new();
    let arw = sb.arw("DSC00001.ARW");
    for (light_type, expected) in [
        ("directional", LightType::Directional),
        ("point", LightType::Point),
        ("spot", LightType::Spot),
        ("fill", LightType::Fill),
    ] {
        let doc = graph(light_type);
        let file = sb.root().join(format!("{light_type}.json"));
        std::fs::write(&file, doc.to_string()).expect("write");
        let (given, clamped) =
            DevelopSettings::from_value(doc, &LookId::neutral()).expect("the file reads");
        assert!(clamped.is_empty(), "{light_type}: {clamped:?}");
        let given = given.nodes.relight(2).expect("node 2").clone();
        assert_eq!(given.light.light_type, expected);
        for (format, extra) in [
            ("jpeg", vec![]),
            ("tiff", vec!["--bits", "16"]),
            ("png", vec!["--bits", "16"]),
            ("dng", vec![]),
        ] {
            let dir = sb.root().join(format!("{light_type}-{format}"));
            let out = sb
                .ym()
                .env(common::FAKE_SURFACE.0, common::FAKE_SURFACE.1)
                .args([
                    "render",
                    "--cpu",
                    "--auto-provider",
                    "yellowmoon",
                    "--format",
                    format,
                ])
                .args(&extra)
                .args(["--settings"])
                .arg(&file)
                .arg(&arw)
                .arg("--out")
                .arg(&dir)
                .assert()
                .success();
            let stdout = String::from_utf8_lossy(&out.get_output().stdout).into_owned();
            let path = stdout.lines().next().expect("a file");
            let bytes = std::fs::read(path).expect("the export");
            let packet = xmp_property(&bytes, "ym:Settings")
                .unwrap_or_else(|| panic!("{light_type} {format}: no ym:Settings in the file"));
            let json = packet
                .replace("&quot;", "\"")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&apos;", "'")
                .replace("&amp;", "&");
            let value: serde_json::Value = serde_json::from_str(&json).expect("JSON");
            let (back, clamped) = DevelopSettings::from_value(value, &LookId::neutral())
                .unwrap_or_else(|e| panic!("{light_type} {format}: the packet reads: {e:?}"));
            assert!(clamped.is_empty(), "{light_type} {format}: {clamped:?}");
            let node = back.nodes.relight(2).expect("the node is in the file");
            assert_eq!(
                node, &given,
                "{light_type} {format}: the node reads back as it was given"
            );
        }
    }
}
