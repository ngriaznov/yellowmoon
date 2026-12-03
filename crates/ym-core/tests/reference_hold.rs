//! The references the core holds for the session (`docs/35-agent-reference-grade.md` section 9, kept from `docs/34` section 3.7, AG-03):
//! a reference chosen for a node (an image file or a photo of the strip), held for the session, never in a setting, and dropped with
//! the node. The code is generic over a node id, so a corrector stands in for the node that takes the reference (AG-04).
mod common;

use std::path::PathBuf;

use common::*;
use serde_json::json;
use ym_core::app::{Core, CoreOptions};
use ym_core::pipeline::thumbs::encode_png_rgb8;
use ym_core::reference_hold::ReferenceFailure;
use ym_core::session::{OpenOptions, PhotoId};
use ym_core::settings::{DevelopSettings, SettingsPatch};
use ym_gpu::queue::CancelToken;

const MODEL: &str = "ILCE-7RM4";
const PROFILE: &str = "sony-ilce-7rm4";

struct Rig {
    core: Core,
    _app: tempfile::TempDir,
    folder: tempfile::TempDir,
    ids: Vec<PhotoId>,
}

/// A core with `n` synthetic photos open.
fn rig(n: usize) -> Rig {
    let app = tempfile::tempdir().expect("app root");
    let folder = tempfile::tempdir().expect("photos");
    for k in 0..n {
        let scene = Scene::new(
            640,
            420,
            light(PROFILE, 4800.0 + 700.0 * k as f64),
            Layout::Patchwork,
            0.5,
        )
        .noise(2e-4, 2e-6)
        .seed(21 + k as u64);
        scene.write(folder.path(), &format!("DSC{:05}.ARW", k + 1), MODEL);
    }
    let mut options = CoreOptions::new(data_root(), app.path().to_path_buf());
    options.render.data_root = Some(data_root());
    options.decode_threads = 2;
    options.thumbnails = false;
    let core = Core::open(options).expect("a core");
    let out = core
        .session
        .open(&[folder.path().to_path_buf()], OpenOptions::default());
    assert_eq!(out.added.len(), n);
    settle(&core.session);
    Rig {
        core,
        _app: app,
        folder,
        ids: out.added,
    }
}

impl Rig {
    fn settings(&self, k: usize) -> DevelopSettings {
        self.core.session.view(self.ids[k]).expect("view").settings
    }

    /// Adds a corrector, node 2, after Main (through a patch, as the app does).
    fn add_node(&self, k: usize) {
        let now = self.settings(k);
        let mut doc = serde_json::to_value(&now).expect("settings");
        doc["nodes"] = json!({ "items": [ { "id": 1 }, { "id": 2, "kind": "corrector", "pos": [1, 0.0] } ], "links": [
            { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
            { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
            { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } } ] });
        let next = serde_json::from_value::<DevelopSettings>(doc)
            .expect("a document")
            .validated()
            .expect("a valid graph")
            .0;
        self.core
            .update_settings(self.ids[k], &SettingsPatch::between(&now, &next))
            .expect("the node is added");
    }

    /// A file holding the picture of photo `k` as shown, as a reference.
    fn file_of(&self, name: &str, k: usize) -> PathBuf {
        let src = ym_core::pipeline::PhotoSource::from_session(&self.core.session, self.ids[k])
            .expect("a source");
        let p = self
            .core
            .renderer
            .advisor_picture(&src, &CancelToken::new())
            .expect("a picture");
        let path = self.folder.path().join(name);
        std::fs::write(
            &path,
            encode_png_rgb8(p.width, p.height, &p.rgb).expect("a png"),
        )
        .expect("write");
        path
    }
}

#[test]
fn a_reference_is_held_per_node_for_the_session_and_dropped_with_the_node() {
    let r = rig(2);
    r.add_node(0);
    let path = r.file_of("ref.png", 1);
    // Nothing chosen: nothing held.
    assert_eq!(r.core.reference_info(r.ids[0], 2), None);
    // A file: the label is its name; the notes are the reference's.
    let info = r
        .core
        .reference_choose_file(r.ids[0], 2, &path, None)
        .expect("a reference");
    assert_eq!(info.label, "ref.png");
    assert!(info.notes.is_empty() && !info.grey);
    assert_eq!(r.core.reference_info(r.ids[0], 2), Some(info));
    // A node the photo does not have cannot have one.
    assert_eq!(
        r.core
            .reference_choose_file(r.ids[0], 9, &path, None)
            .unwrap_err(),
        ReferenceFailure::NotANode(9)
    );
    // A photo of the strip: not the photo being graded; its label is the caller's.
    let same = r
        .core
        .reference_choose_photo(r.ids[0], 2, r.ids[0], "Photo 1 of 2", &CancelToken::new())
        .unwrap_err();
    assert_eq!(
        same.to_string(),
        "The reference can't be used: That's the photo you're grading. Choose another."
    );
    assert_eq!(
        r.core.reference_info(r.ids[0], 2).map(|i| i.label),
        Some("ref.png".into())
    );
    let snap = r
        .core
        .reference_choose_photo(r.ids[0], 2, r.ids[1], "Photo 2 of 2", &CancelToken::new())
        .expect("a snapshot");
    assert_eq!(snap.label, "Photo 2 of 2");
    // An unreadable file keeps the earlier reference.
    let junk = r.folder.path().join("junk.png");
    std::fs::write(&junk, b"not a picture").unwrap();
    let err = r
        .core
        .reference_choose_file(r.ids[0], 2, &junk, None)
        .unwrap_err();
    assert_eq!(
        err.to_string(),
        "The reference can't be used: Yellowmoon reads JPEG, PNG and TIFF pictures. Save this one as one of those, then choose it again."
    );
    assert_eq!(
        r.core.reference_info(r.ids[0], 2).map(|i| i.label),
        Some("Photo 2 of 2".into())
    );
    // The reference is in no setting of the photo: the settings document has no word of it.
    let doc = serde_json::to_string(&r.settings(0)).unwrap();
    assert!(
        !doc.contains("ref.png") && !doc.contains("Photo 2"),
        "{doc}"
    );
    // Removing the node drops the reference; so does clear.
    let now = r.settings(0);
    let mut gone = now.clone();
    gone.nodes = DevelopSettings::default().nodes;
    r.core
        .update_settings(r.ids[0], &SettingsPatch::between(&now, &gone))
        .expect("the node is removed");
    assert!(r.core.reference_info(r.ids[0], 2).is_none());
    r.add_node(0);
    r.core
        .reference_choose_file(r.ids[0], 2, &path, None)
        .unwrap();
    assert!(r.core.reference_clear(r.ids[0], 2) && !r.core.reference_clear(r.ids[0], 2));
}

#[test]
fn the_card_gets_a_small_picture_of_what_is_held() {
    let r = rig(2);
    r.add_node(0);
    assert!(r.core.reference_thumbnail(r.ids[0], 2, 128).is_none());
    let path = r.file_of("ref.png", 1);
    r.core
        .reference_choose_file(r.ids[0], 2, &path, None)
        .expect("a reference");
    let (w, h, rgb) = r
        .core
        .reference_thumbnail(r.ids[0], 2, 128)
        .expect("a thumbnail");
    assert_eq!(w.max(h), 128);
    assert_eq!(rgb.len(), w * h * 3);
    assert!(
        rgb.iter().any(|&c| c != rgb[0]),
        "a picture, not a flat fill"
    );
    // A picture is never enlarged.
    let (w, h, _) = r
        .core
        .reference_thumbnail(r.ids[0], 2, 10_000)
        .expect("a thumbnail");
    assert!(w.max(h) <= 10_000 && w.max(h) >= 128);
    assert!(r.core.reference_thumbnail(r.ids[0], 2, 0).is_none());
    // The original file is untouched.
    assert!(path.exists());
}
