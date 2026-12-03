//! The text of the two tables, in the proof of concept's table form with plain units (L\*, degrees).

use std::fmt::Write as _;

use super::{
    CHROMA_MIN, GapFlag, GapRow, GradeCheck, RowState, SHADE_HIGH, SHADE_LOW, SHADE_MIN_SPREAD,
    SHADE_REPAINT, TOL_CHROMA, TOL_HUE_DEG, TOL_L,
};

const HEAD: &str = "| region | note | L* render / reference | L* gap | hue (degrees) render / reference | hue gap | chroma render / reference | chroma gap | verdict |\n|---|---|---|---|---|---|---|---|---|";

fn flag_word(f: &GapFlag) -> String {
    match f {
        GapFlag::Lightness(d) => format!("L* {d:+.1}"),
        GapFlag::Hue(d) => format!("hue {d:+.0} degrees"),
        GapFlag::Chroma(d) => format!("chroma {d:+.1}"),
    }
}

fn row_line(r: &GapRow) -> String {
    let name = &r.name;
    let note = &r.note;
    match (&r.render, &r.reference, r.state) {
        (_, _, RowState::Empty { render }) => {
            let who = if render { "render" } else { "reference" };
            format!(
                "| {name} | {note} | no pixels in the {who} | | | | | | !! empty: say why, or use the class rule |"
            )
        }
        (Some(a), Some(b), RowState::TooFew) => format!(
            "| {name} | {note} | {:.1} / {:.1} | | {:.0} / {:.0} | | {:.1} / {:.1} | | too few pixels ({}) to judge |",
            a.l50,
            b.l50,
            a.hue,
            b.hue,
            a.chroma,
            b.chroma,
            a.n.min(b.n)
        ),
        (Some(a), Some(b), _) => {
            let mark = if r.flags.is_empty() {
                "ok".to_owned()
            } else {
                format!(
                    "!! {}",
                    r.flags.iter().map(flag_word).collect::<Vec<_>>().join(", ")
                )
            };
            let dl = if r.palette {
                format!("({:+.1}, palette: not judged)", r.d_l)
            } else {
                format!("{:+.1}", r.d_l)
            };
            let dh = r.d_hue.map_or("-".to_owned(), |d| format!("{d:+.0}"));
            format!(
                "| {name} | {note} | {:.1} / {:.1} | {dl} | {:.0} / {:.0} | {dh} | {:.1} / {:.1} | {:+.1} | {mark} |",
                a.l50, b.l50, a.hue, b.hue, a.chroma, b.chroma, r.d_chroma
            )
        }
        _ => format!("| {name} | {note} | | | | | | | |"),
    }
}

pub(super) fn gap_text(c: &GradeCheck) -> String {
    let mut o = String::new();
    let _ = writeln!(
        o,
        "Gap table: the render ({}x{}) against the reference ({}x{}). Tolerances: L* {TOL_L}, hue {TOL_HUE_DEG} degrees (both chromas above {CHROMA_MIN}), chroma {TOL_CHROMA} (either chroma above {CHROMA_MIN}).\n",
        c.size.0, c.size.1, c.reference_size.0, c.reference_size.1
    );
    let f = &c.frame;
    let d = f.delta();
    let flags: Vec<String> = [10, 50, 90]
        .iter()
        .zip(&f.flags)
        .filter_map(|(p, fl)| fl.map(|v| format!("p{p} {v:+.1}")))
        .collect();
    let _ = writeln!(
        o,
        "Frame tone (L*):\n\n| | p10 | p50 | p90 | verdict |\n|---|---|---|---|---|"
    );
    let _ = writeln!(
        o,
        "| render | {:.1} | {:.1} | {:.1} | |",
        f.render[0], f.render[1], f.render[2]
    );
    let _ = writeln!(
        o,
        "| reference | {:.1} | {:.1} | {:.1} | |",
        f.reference[0], f.reference[1], f.reference[2]
    );
    let verdict = if flags.is_empty() {
        "ok".to_owned()
    } else {
        format!("!! {}", flags.join(", "))
    };
    let _ = writeln!(
        o,
        "| gap | {:+.1} | {:+.1} | {:+.1} | {verdict} |\n",
        d[0], d[1], d[2]
    );
    let _ = writeln!(
        o,
        "Colour by tone rank (the darkest 30 %, the middle 40 %, the brightest 30 % of each picture's pixels; compares like with like even when the frame tone differs; these count):\n\n{HEAD}"
    );
    for r in &c.ranks {
        let _ = writeln!(o, "{}", row_line(r));
    }
    let _ = writeln!(
        o,
        "\nColour by absolute tone band (shadows L* under 30, midtones 30 to 65, highlights 65 and above; for information, not counted):\n\n{HEAD}"
    );
    for r in &c.bands {
        let _ = writeln!(o, "{}", row_line(r));
    }
    if !c.regions.is_empty() {
        let _ = writeln!(o, "\nElements:\n\n{HEAD}");
        for r in &c.regions {
            let _ = writeln!(o, "{}", row_line(r));
        }
    }
    let s = c.summary();
    let gaps = s.gaps - s.shading_flags;
    let _ = writeln!(
        o,
        "\n{gaps} gap(s) beyond tolerance in this table. Each `!!` needs a fix or a stated reason."
    );
    o
}

pub(super) fn shading_text(c: &GradeCheck) -> String {
    let Some(t) = &c.shading else {
        return String::new();
    };
    let mut o = String::new();
    let _ = writeln!(
        o,
        "Shading and own lightness (each element against the before picture; these count):\n\nFrame: spread {:.1} -> {:.1} (x{:.2}), median L* change {:+.1}. An element is flagged when its spread (L* p90 minus p10) ratio is under {SHADE_LOW} x min(frame ratio, 1) (flattened) or over {SHADE_HIGH} x max(frame ratio, 1) (harsher); a palette element is also flagged (repainted) when its own lightness change differs from the frame's by more than {SHADE_REPAINT} L*.\n",
        t.frame_spread[0], t.frame_spread[1], t.frame_ratio, t.frame_move
    );
    let _ = writeln!(
        o,
        "| element | spread before -> render | spread ratio | own L* change vs frame (palette) | verdict |\n|---|---|---|---|---|"
    );
    for r in &t.rows {
        let Some(sp) = r.spread else {
            let _ = writeln!(o, "| {} | too few pixels | | | not judged |", r.name);
            continue;
        };
        let ratio = r.ratio.map_or("-".to_owned(), |(x, lo, hi)| {
            format!(
                "x{x:.2} (limits {lo:.2} to {hi:.2}; frame x{:.2})",
                t.frame_ratio
            )
        });
        let own = r.own.map_or("-".to_owned(), |m| {
            format!("{:+.1} vs {:+.1} = {:+.1}", m.element, m.frame, m.diff)
        });
        let mut v = if r.flags.is_empty() {
            "ok".to_owned()
        } else {
            format!(
                "!! {}",
                r.flags
                    .iter()
                    .map(|f| f.word())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        if r.flat_skip {
            let _ = write!(
                v,
                " (shading skipped: the before spread is under {SHADE_MIN_SPREAD} L*, a flat element)"
            );
        }
        let _ = writeln!(
            o,
            "| {} | {:.1} -> {:.1} | {ratio} | {own} | {v} |",
            r.name, sp[0], sp[1]
        );
    }
    let n: usize = t.rows.iter().map(|r| r.flags.len()).sum();
    let _ = writeln!(
        o,
        "\n{n} flag(s) in this table. Each `!!` needs a fix or a stated reason."
    );
    o
}
