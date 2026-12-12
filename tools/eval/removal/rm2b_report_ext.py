"""Tables of the OR-02b extension (`rm2b_ext.py`) from one or more `results.jsonl`. Evaluation tooling; nothing ships.

    python3 -I tools/eval/removal/rm2b_report_ext.py <run dir> [<run dir> ...]

Per class: the median (and the worst) of hole LPIPS at full resolution and at the 512 crop's scale, the fine-band texture ratio,
the speckle rate and the seam, for every variant `F|Fg|B|BG|BH` at every network crop size; paired wins between sizes and
between the guard settings; the network's and the search's seconds per crop size; the share of nodes the guard faded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

CLASSES = ("medium", "large", "structure", "all")
KINDS = ("F", "Fg", "B", "BG", "BH", "BR")


def load(runs: list[Path]) -> tuple[list[dict], list[dict]]:
    rows = [json.loads(l) for r in runs for l in (r / "results.jsonl").read_text().splitlines() if l.strip()]
    return [r for r in rows if r.get("variants")], [r for r in rows if r.get("cls") == "screen"]


def sizes_of(holes) -> list[int]:
    return sorted({int(k) for h in holes for k in h["sizes"] if "skipped" not in h["sizes"][k]})


def vals(holes, name, key):
    out = []
    for h in holes:
        v = h["variants"].get(name, {}).get(key)
        if v is not None and np.isfinite(v):
            out.append(v)
    return out


def cell(x, d=3):
    return "–" if not x else f"{np.median(x):.{d}f} ({max(x):.{d}f})"


def pick(holes, cls):
    return holes if cls == "all" else [h for h in holes if h["cls"] == cls]


def table(holes, key, title, sizes, d=3) -> list[str]:
    cols = [f"{k}{n}" for n in sizes for k in KINDS]
    out = [f"**{title}** (median, worst in brackets; the same holes in every column of a row: those that ran every size)", "",
           "| class (n) | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for cls in CLASSES:
        hs = [h for h in pick(holes, cls) if all(f"B{n}" in h["variants"] for n in sizes)]
        if hs:
            out.append(f"| {cls} ({len(hs)}) | " + " | ".join(cell(vals(hs, c, key), d) for c in cols) + " |")
    return out + [""]


def paired(holes, a, b, key="lpips_full"):
    w = l = n = 0
    for h in holes:
        x, y = h["variants"].get(a, {}).get(key), h["variants"].get(b, {}).get(key)
        if x is None or y is None:
            continue
        n += 1
        w += y < x
        l += x < y
    return w, l, n


def report(runs: list[Path]) -> str:
    holes, screens = load(runs)
    sizes = sizes_of(holes)
    out = [f"{len(holes)} holes on {len({h['photo'] for h in holes})} photos; sizes {sizes}.", ""]
    out.append("| class | n | sigma median (min to max) | area % median |")
    out.append("|---|---|---|---|")
    for cls in CLASSES[:3]:
        hs = [h for h in holes if h["cls"] == cls]
        if hs:
            s = [h["sigma"] for h in hs]
            out.append(f"| {cls} | {len(hs)} | {np.median(s):.1f} ({min(s):.1f} to {max(s):.1f}) | {100 * np.median([h['area_frac'] for h in hs]):.2f} |")
    out.append("")
    skipped = {h["id"]: {k: v["skipped"] for k, v in h["sizes"].items() if "skipped" in v} for h in holes if any("skipped" in v for v in h["sizes"].values())}
    if skipped:
        out += ["Holes where a size was not run (the crop is under 1.2 x the network's side): " + "; ".join(f"{k} {v}" for k, v in skipped.items()), ""]
    reasons = {k: v for s in screens for k, v in s.get("skips", {}).items()}
    out += [f"Screened draws refused (clipped, black or flat): {len(reasons)} holes redrawn: " + "; ".join(f"{k} {v}" for k, v in sorted(reasons.items())), ""]
    miss = [(s["photo"], c) for s in screens for c in ("structure",) if not any(i.startswith(f"{s['photo']}-{c}") for i in s["holes"])]
    out += ["Photos with no structure hole (no straight edge over 8 % of the width): " + ", ".join(sorted({p for p, _ in miss})), ""]
    out += table(holes, "lpips_full", "Hole LPIPS at full resolution, lower is better", sizes)
    out += table(holes, "lpips_crop", "Hole LPIPS at the 512 crop's scale (the same scale for every network size)", sizes)
    out += table(holes, "tex_fine", "Texture ratio, fine band (1 is as textured as the photo)", sizes, 2)
    out += table(holes, "tex_b1", "Texture ratio, band b1", sizes, 2)
    out += table(holes, "tex_b2", "Texture ratio, band b2", sizes, 2)
    out += table(holes, "speckle", "Speckle rate (the photo's own is about 0.2)", sizes, 3)
    out += table(holes, "seam", "Seam ratio (1 is no seam)", sizes, 2)
    out += table(holes, "block_seam", "Block seam ratio (lattice visibility; 1 is none)", sizes, 2)
    out += ["**By the 512 crop's factor sigma** (hole LPIPS at full resolution, median; all classes)", "", "| sigma (n) | " + " | ".join(f"LPIPS {k}{n}" for n in sizes for k in ("F", "B")) + " | | " + " | ".join(f"fine {k}{n}" for n in sizes for k in ("F", "B")) + " |", "|---|" + "---|" * (4 * len(sizes) + 1)]
    for lo, hi in ((0, 5), (5, 7.5), (7.5, 100)):
        hs = [h for h in holes if lo <= h["sigma"] < hi and all(f"B{n}" in h["variants"] for n in sizes)]
        if hs:
            out.append(f"| {lo} to {hi} ({len(hs)}) | " + " | ".join(f"{np.median(vals(hs, f'{k}{n}', 'lpips_full')):.3f}" for n in sizes for k in ("F", "B")) + " | | " + " | ".join(f"{np.median(vals(hs, f'{k}{n}', 'tex_fine')):.2f}" for n in sizes for k in ("F", "B")) + " |")
    out.append("")
    out += ["**Paired on the same hole** (hole LPIPS at full resolution; `b` wins of `n`, over the holes that have both)", "", "| comparison | all | medium | large | structure |", "|---|---|---|---|---|"]
    pairs = []
    for n in sizes:
        pairs += [(f"F{n}", f"Fg{n}"), (f"Fg{n}", f"B{n}"), (f"F{n}", f"B{n}"), (f"B{n}", f"BG{n}"), (f"B{n}", f"BH{n}"), (f"B{n}", f"BR{n}"), (f"F{n}", f"BR{n}")]
    for n in sizes[1:]:
        pairs += [(f"F{sizes[0]}", f"F{n}"), (f"B{sizes[0]}", f"B{n}"), (f"B{sizes[0]}", f"F{n}")]
    if len(sizes) > 2:
        pairs += [(f"F{sizes[1]}", f"F{sizes[2]}")]
    for n in sizes:
        pairs += [(f"F{n}", f"BG{n}"), (f"F{n}", f"BH{n}")]
    for a, b in pairs:
        cells = []
        for cls in ("all", "medium", "large", "structure"):
            w, l, n_ = paired(pick(holes, cls), a, b)
            cells.append(f"{w} of {n_}" if n_ else "–")
        out.append(f"| {b} beats {a} | " + " | ".join(cells) + " |")
    out.append("")
    out += ["**The network and the search per crop** (seconds, median over holes; the machine is shared)", "", "| size | LaMa | 64 px search | sigma median |", "|---|---|---|---|"]
    for n in sizes:
        ss = [h["sizes"][str(n)] for h in holes if str(n) in h["sizes"] and "lama_s" in h["sizes"][str(n)]]
        if ss:
            out.append(f"| {n} | {np.median([s['lama_s'] for s in ss]):.1f} ({min(s['lama_s'] for s in ss):.1f} to {max(s['lama_s'] for s in ss):.1f}) | {np.median([s['search_s'] for s in ss]):.1f} | {np.median([s['sigma'] for s in ss]):.1f} |")
    out += ["", "**The guard**: share of lattice nodes faded (some or all of the band removed), median over holes", "", "| size | strong (0.6 to 1.2): faded | strong: removed | weak (1.0 to 2.0): faded | relative: faded | relative: removed | median r (match error over texture level) |", "|---|---|---|---|---|---|---|"]
    for n in sizes:
        ss = [h["sizes"][str(n)] for h in holes if str(n) in h["sizes"] and "share_faded" in h["sizes"][str(n)]]
        if ss:
            out.append(f"| {n} | {np.median([s['share_faded'] for s in ss]):.2f} | {np.median([s['share_zero'] for s in ss]):.2f} | {np.median([s['share_faded_weak'] for s in ss]):.2f} | {np.median([s.get('share_faded_rel', np.nan) for s in ss]):.2f} | {np.median([s.get('share_zero_rel', np.nan) for s in ss]):.2f} | {np.median([s['r_quantiles'][2] for s in ss]):.2f} |")
    return "\n".join(out)


if __name__ == "__main__":
    print(report([Path(a) for a in sys.argv[1:]]))
