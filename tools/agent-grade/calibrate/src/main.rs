//! `agent-calibrate`: makes `data/agent-grade/effects.json` and `hue_map.json` (see the library's docs).

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use clap::Parser;
use ym_core::agent_grade::Tables;

use agent_calibrate::probe::Probe;
use agent_calibrate::{effects, huemap};

/// Measures the control strengths and the hue map on a synthetic scene through the real `ym`.
#[derive(Parser)]
#[command(version, about)]
struct Cli {
    /// The `ym` binary (default: `$YM_BIN`, else the newer of the workspace's release and debug builds).
    #[arg(long)]
    ym: Option<PathBuf>,
    /// The folder the tables are written to (default: `data/agent-grade` of the workspace).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Write nothing; measure and fail when the files in the folder differ from what is measured.
    #[arg(long)]
    check: bool,
    /// Print the displayed colour of each of the scene's 24 patches and stop (to look at the scene).
    #[arg(long)]
    patches: bool,
    /// Keep the work folder (the scene and the renders) here instead of a temporary one.
    #[arg(long)]
    work: Option<PathBuf>,
}

fn to_json<T: serde::Serialize>(v: &T) -> Result<String> {
    Ok(serde_json::to_string_pretty(v)? + "\n")
}

fn run(cli: &Cli) -> Result<()> {
    let out = cli
        .out
        .clone()
        .unwrap_or_else(|| golden::ymrun::workspace_root().join("data/agent-grade"));
    let temp = tempfile::tempdir()?;
    let work = cli
        .work
        .clone()
        .unwrap_or_else(|| temp.path().to_path_buf());
    let mut probe = Probe::new(cli.ym.as_deref(), &work)?;
    if cli.patches {
        let picture = probe.render(&[])?;
        for i in 0..agent_calibrate::scene::COLUMNS * agent_calibrate::scene::ROWS {
            let c = agent_calibrate::lab::mean_lab(
                &picture.data,
                picture.width,
                agent_calibrate::scene::region(i),
            );
            println!(
                "{i:2}  L* {:5.1}  a* {:6.1}  b* {:6.1}  C* {:5.1}  h {:5.1}",
                c.l,
                c.a,
                c.b,
                c.chroma(),
                c.hue()
            );
        }
        return Ok(());
    }
    eprintln!("hue map ...");
    let hue_map = huemap::measure(&mut probe)?;
    eprintln!("control strengths ...");
    let effects = effects::measure(&mut probe)?;
    let (e, h) = (to_json(&effects)?, to_json(&hue_map)?);
    // What is written must read back as the tables the program loads.
    Tables::parse(&e, &h).context("the measured tables do not read back")?;
    let (ep, hp) = (out.join("effects.json"), out.join("hue_map.json"));
    if cli.check {
        let same = |p: &PathBuf, s: &str| std::fs::read_to_string(p).is_ok_and(|t| t == s);
        if !(same(&ep, &e) && same(&hp, &h)) {
            bail!(
                "{} or {} differs from a fresh measurement: run agent-calibrate and commit the result",
                ep.display(),
                hp.display()
            );
        }
        eprintln!(
            "the tables in {} are what the pipeline gives today",
            out.display()
        );
        return Ok(());
    }
    std::fs::create_dir_all(&out)?;
    std::fs::write(&ep, e).with_context(|| format!("writing {}", ep.display()))?;
    std::fs::write(&hp, h).with_context(|| format!("writing {}", hp.display()))?;
    eprintln!("wrote {} and {}", ep.display(), hp.display());
    Ok(())
}

fn main() -> ExitCode {
    match run(&Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("agent-calibrate: {e:#}");
            ExitCode::FAILURE
        }
    }
}
