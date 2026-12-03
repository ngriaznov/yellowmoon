//! Developing a settings document through `ym` and reading the displayed picture back.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail, ensure};
use golden::image::{Rgb16, read_png16};
use golden::ymrun::{Output, YmBinary, find_ym};
use serde_json::{Value, json};
use ym_core::version::PIPELINE_VERSION;

use crate::scene;

/// The scene's ARW and the `ym` that renders it.
pub struct Probe {
    ym: YmBinary,
    input: PathBuf,
    work: PathBuf,
    count: usize,
}

impl Probe {
    /// Writes the scene into `work` and finds `ym` (`explicit`, `$YM_BIN`, or the workspace's build).
    ///
    /// # Errors
    ///
    /// When no `ym` is found or the scene cannot be written.
    pub fn new(explicit: Option<&Path>, work: &Path) -> Result<Self> {
        let ym = YmBinary {
            path: find_ym(explicit)?,
            data: None,
        };
        std::fs::create_dir_all(work)?;
        let input = work.join("scene.ARW");
        scene::write_arw(&input)?;
        Ok(Self {
            ym,
            input,
            work: work.to_path_buf(),
            count: 0,
        })
    }

    /// Develops the scene with the nodes `items` after Main, chained in order (an empty list is the photo as it
    /// opens), and returns the displayed picture.
    ///
    /// # Errors
    ///
    /// When `ym` fails, or reports a pipeline version other than this build's (the tables would be stamped with
    /// a version they were not made at).
    pub fn render(&mut self, items: &[Value]) -> Result<Rgb16> {
        self.count += 1;
        let dir = self.work.join(format!("r{:03}", self.count));
        let settings = settings_of(items);
        let r = self.ym.render(
            &self.input,
            &settings,
            Output::Png16Unsharpened,
            &dir.join("out"),
            &dir,
        )?;
        let reported = r.pipeline_version();
        if reported != PIPELINE_VERSION {
            bail!(
                "ym is pipeline {reported} but this tool is {PIPELINE_VERSION}: build `ym` and the tool from one checkout"
            );
        }
        let picture = read_png16(&r.output)?;
        ensure!(
            (picture.width, picture.height) == (scene::WIDTH as usize, scene::HEIGHT as usize),
            "the picture is {}x{}",
            picture.width,
            picture.height
        );
        // The renders are many and large: keep only the work folder's scene.
        std::fs::remove_dir_all(&dir).ok();
        Ok(picture)
    }
}

/// The settings document: `items` (nodes with ids 2, 3, ...) chained after Main (id 1), Input to Output.
#[must_use]
pub fn settings_of(items: &[Value]) -> Value {
    let mut nodes: Vec<Value> = Vec::new();
    let mut links = Vec::new();
    let mut prev = json!(1);
    links.push(json!({ "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } }));
    for (i, item) in items.iter().enumerate() {
        let id = i + 2;
        let mut n = item.clone();
        n["id"] = json!(id);
        nodes.push(n);
        links.push(json!({ "from": { "node": prev, "port": "picture" }, "to": { "node": id, "port": "picture" } }));
        prev = json!(id);
    }
    links.push(json!({ "from": { "node": prev, "port": "picture" }, "to": { "node": "output", "port": "picture" } }));
    json!({ "nodes": { "items": nodes, "links": links } })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_document_chains_the_nodes_after_main() {
        let d = settings_of(&[
            json!({ "kind": "corrector" }),
            json!({ "kind": "corrector" }),
        ]);
        let items = d["nodes"]["items"].as_array().unwrap();
        assert_eq!(
            (items[0]["id"].clone(), items[1]["id"].clone()),
            (json!(2), json!(3))
        );
        let links = d["nodes"]["links"].as_array().unwrap();
        assert_eq!(links.len(), 4);
        assert_eq!(links[0]["to"]["node"], json!(1));
        assert_eq!(links[3]["from"]["node"], json!(3));
        assert_eq!(links[3]["to"]["node"], json!("output"));
    }

    #[test]
    fn no_nodes_is_main_alone() {
        let d = settings_of(&[]);
        assert_eq!(d["nodes"]["links"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn the_document_passes_the_cores_checks() {
        let d = settings_of(&[json!({ "kind": "corrector", "trim": { "exposure_ev": 0.4 } })]);
        ym_core::settings::DevelopSettings::from_value(d, &ym_looks::library::LookId::neutral())
            .unwrap();
    }
}
