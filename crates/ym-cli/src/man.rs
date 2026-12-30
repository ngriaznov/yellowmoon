//! The manual pages of `ym` (`docs/10-cli.md`, *Manual pages*): `man/ym.1` and one page for each
//! command, made from the clap definitions in [`crate::cli`] with `clap_mangen`.
//!
//! This module is a test only: the pages are committed files, and `clap_mangen` is not in the
//! binary. The test makes the pages again and fails when a committed one differs. Every sentence in
//! a page is one that `--help` prints. No page holds a version, a commit or a date.

use std::collections::BTreeMap;
use std::io;
use std::path::PathBuf;

use clap::CommandFactory;
use clap_mangen::Man;
use clap_mangen::roff::{Roff, roman};

use crate::cli::{Cli, version_text};

/// The command that writes the pages again.
const UPDATE: &str = "YM_UPDATE_MAN=1 cargo test -p ym-cli --bin ym man";

/// What `roff` puts in front of everything it writes; a page needs it once.
const PREAMBLE: &str = ".ie \\n(.g .ds Aq \\(aq\n.el .ds Aq '\n";

/// The text after the options of `--help`, split into the sections a manual page has for it.
#[derive(Default)]
struct AfterHelp<'a> {
    /// Paragraphs that continue the description.
    description: Vec<&'a str>,
    /// The command lines under `Examples:`.
    examples: Vec<&'a str>,
    /// The sentence that starts with `Exit codes:`.
    exit_status: Option<&'a str>,
}

impl<'a> AfterHelp<'a> {
    fn parse(text: &'a str) -> Self {
        let mut parts = Self::default();
        for paragraph in text.split("\n\n") {
            if let Some(lines) = paragraph.strip_prefix("Examples:\n") {
                parts.examples.extend(lines.lines().map(str::trim));
                continue;
            }
            let codes = paragraph.find("Exit codes:").unwrap_or(paragraph.len());
            let (before, exit) = paragraph.split_at(codes);
            if !before.trim().is_empty() {
                parts.description.push(before.trim_end());
            }
            if !exit.is_empty() {
                parts.exit_status = Some(exit);
            }
        }
        parts
    }
}

/// `clap_mangen` leaves out the other names of an option (`--color-space`); `--help` shows them.
fn with_aliases(cmd: clap::Command) -> clap::Command {
    let aliased: Vec<(clap::Id, String)> = cmd
        .get_arguments()
        .filter_map(|arg| {
            // `Some` but empty for an option that has only hidden aliases.
            let names = arg
                .get_visible_aliases()
                .filter(|names| !names.is_empty())?;
            let help = arg.get_long_help().or_else(|| arg.get_help())?;
            let names: Vec<String> = names.iter().map(|name| format!("--{name}")).collect();
            let text = format!("{help} [aliases: {}]", names.join(", "));
            Some((arg.get_id().clone(), text))
        })
        .collect();
    aliased.into_iter().fold(cmd, |cmd, (id, text)| {
        cmd.mut_arg(id, |arg| arg.help(text.clone()).long_help(text))
    })
}

/// Runs `write` into a buffer and drops the preamble that each part of a page starts with.
fn part(page: &mut String, write: impl FnOnce(&mut Vec<u8>) -> io::Result<()>) {
    let mut buffer = Vec::new();
    write(&mut buffer).expect("writing to memory");
    let text = String::from_utf8(buffer).expect("roff of UTF-8 text");
    page.push_str(text.strip_prefix(PREAMBLE).unwrap_or(&text));
}

/// The page of one command, built by [`clap::Command::build`].
fn page(cmd: &clap::Command) -> (String, String) {
    let name = cmd.get_display_name().unwrap_or(cmd.get_name()).to_owned();
    // The synopsis is the usage line of `--help`. `clap_mangen`'s own lists every option in one
    // paragraph, which for `ym render` is unreadable.
    let usage = cmd.clone().render_usage().to_string();
    let usage = usage.trim_start_matches("Usage:").trim().to_owned();
    let after = cmd.get_after_help().map(ToString::to_string);
    let after = AfterHelp::parse(after.as_deref().unwrap_or_default());
    let man = Man::new(with_aliases(cmd.clone()).override_usage(usage));

    let mut page = String::from(PREAMBLE);
    // Name and section only: the other fields of the title are a date, a version and a heading.
    // `HY 0`: no hyphenation, so that no option, file name or piece of JSON is broken with a
    // hyphen that is not in it.
    part(&mut page, |w| {
        Roff::new()
            .control("nr", ["HY", "0"])
            .control("TH", [name.as_str(), "1"])
            .to_writer(w)
    });
    part(&mut page, |w| man.render_name_section(w));
    part(&mut page, |w| man.render_synopsis_section(w));
    part(&mut page, |w| man.render_description_section(w));
    part(&mut page, |w| {
        let mut roff = Roff::new();
        for paragraph in &after.description {
            roff.control("PP", []).text([roman(*paragraph)]);
        }
        roff.to_writer(w)
    });
    part(&mut page, |w| man.render_options_section(w));
    if cmd.has_subcommands() {
        part(&mut page, |w| man.render_subcommands_section(w));
    }
    part(&mut page, |w| {
        let mut roff = Roff::new();
        if !after.examples.is_empty() {
            // No filling: a command line is copied as it stands.
            roff.control("SH", ["EXAMPLES"]).control("nf", []);
            for line in &after.examples {
                roff.text([roman(*line)]);
            }
            roff.control("fi", []);
        }
        if let Some(codes) = after.exit_status {
            roff.control("SH", ["EXIT STATUS"]).text([roman(codes)]);
        }
        roff.to_writer(w)
    });
    (format!("{name}.1"), page)
}

/// Every command, the hidden ones aside, with `ym` first.
fn commands() -> Vec<clap::Command> {
    fn walk(cmd: &clap::Command, all: &mut Vec<clap::Command>) {
        all.push(cmd.clone());
        for sub in cmd.get_subcommands().filter(|sub| !sub.is_hide_set()) {
            walk(sub, all);
        }
    }
    let mut root = Cli::command().disable_help_subcommand(true);
    root.build();
    let mut all = Vec::new();
    walk(&root, &mut all);
    all
}

fn folder() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("man")
}

#[test]
fn committed_pages_are_the_ones_the_command_line_makes() {
    let pages: BTreeMap<String, String> = commands().iter().map(page).collect();
    let folder = folder();
    if std::env::var_os("YM_UPDATE_MAN").is_some() {
        if folder.exists() {
            std::fs::remove_dir_all(&folder).expect("remove the old pages");
        }
        std::fs::create_dir_all(&folder).expect("create man/");
        for (name, text) in &pages {
            std::fs::write(folder.join(name), text).expect("write a page");
        }
    }
    let committed: BTreeMap<String, String> = std::fs::read_dir(&folder)
        .unwrap_or_else(|e| {
            panic!(
                "{}: {e}. Make the pages with:\n  {UPDATE}",
                folder.display()
            )
        })
        .map(|entry| {
            let entry = entry.expect("a directory entry");
            let text = std::fs::read_to_string(entry.path()).expect("a page");
            (entry.file_name().to_string_lossy().into_owned(), text)
        })
        .collect();
    let names = |pages: &BTreeMap<String, String>| pages.keys().cloned().collect::<Vec<_>>();
    assert_eq!(
        names(&committed),
        names(&pages),
        "man/ does not hold one page per command. Update it with:\n  {UPDATE}"
    );
    for (name, text) in &pages {
        assert!(
            committed[name] == *text,
            "man/{name} is out of date. Update it with:\n  {UPDATE}\nand commit the result."
        );
    }
}

#[test]
fn every_option_is_in_its_page_and_no_build_is() {
    let version = version_text().replace('-', "\\-");
    for cmd in commands() {
        let (name, text) = page(&cmd);
        for arg in cmd.get_arguments().filter(|arg| !arg.is_hide_set()) {
            let aliases = arg.get_visible_aliases().unwrap_or_default();
            for long in arg.get_long().into_iter().chain(aliases) {
                let flag = format!("\\-\\-{}", long.replace('-', "\\-"));
                assert!(text.contains(&flag), "{name} has no --{long}");
            }
        }
        assert!(
            !text.contains("[aliases: ]"),
            "{name} names an empty alias list"
        );
        assert!(!text.contains(&version), "{name} holds the version");
        assert!(
            !text.contains(env!("YM_GIT_SHA")),
            "{name} holds the commit"
        );
    }
}
