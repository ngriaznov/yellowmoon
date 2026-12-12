#!/usr/bin/env python3
"""Aggregate the bench's `results.jsonl` files into per-class tables (median and worst) and paired comparisons.

    python3 -I tools/eval/removal/rm_report.py <run dir> [<run dir> ...] [--markdown out.md] [--timing <run dir>]

"Worst" is the worst composite of the class for that metric: lowest PSNR and SSIM, highest LPIPS, DeltaE and seam ratio, the
largest absolute signed rim error, and the texture ratio furthest from 1 (in the log). `--timing` takes a second run made on a
quiet machine; the time column then comes from it (the quality run may have shared the machine with a build).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

CLASSES = ("small", "medium", "large", "thin", "structure", "identity", "tight")
METHODS = ("heal", "A", "B", "C", "B-direct", "C-direct")
LABEL = {"heal": "Heal", "A": "A", "B": "B (MI-GAN guide)", "C": "C (Big-LaMa guide)", "B-direct": "B-direct", "C-direct": "C-direct"}


def load(dirs: list[Path]) -> list[dict]:
    rows = []
    for d in dirs:
        p = d / "results.jsonl" if d.is_dir() else d
        rows += [json.loads(l) for l in open(p) if l.strip()]
    return rows


def worst(vals: list[float], kind: str) -> float:
    if kind == "low":
        return min(vals)
    if kind == "high":
        return max(vals)
    if kind == "abs":
        return max(vals, key=abs)
    return max(vals, key=lambda v: abs(math.log(max(v, 1e-6))))  # ratio


COLS = [  # (key, header, worst kind, format)
    ("hole_psnr", "PSNR dB", "low", "{:.1f}"), ("hole_ssim", "SSIM", "low", "{:.2f}"), ("hole_lpips", "LPIPS", "high", "{:.3f}"),
    ("rim_log2_err", "rim stops", "abs", "{:+.3f}"), ("rim_de00", "rim dE00", "high", "{:.2f}"),
    ("tex_ratio", "texture", "ratio", "{:.2f}"), ("seam_ratio", "seam", "ratio", "{:.2f}"),
]


def table(rows: list[dict], cls: str, times: dict | None) -> str:
    out = [f"**{cls}** (n = {len({r['id'] for r in rows if r['class'] == cls and r['method'] == 'A'})}); each cell: median / worst"]
    head = "| method | " + " | ".join(h for _, h, _, _ in COLS) + " | time s | failed |"
    out += [head, "|---|" + "---|" * (len(COLS) + 2)]
    for m in METHODS:
        rs = [r for r in rows if r["class"] == cls and r["method"] == m]
        ok = [r for r in rs if "failed" not in r]
        if not rs:
            continue
        cells = []
        for key, _, kind, fmt in COLS:
            v = [r[key] for r in ok if key in r]
            cells.append(f"{fmt.format(float(np.median(v)))} / {fmt.format(worst(v, kind))}" if v else "-")
        tt = [r["t_total"] for r in (times.get((cls, m), []) if times else ok) if "t_total" in r] if True else []
        tcell = f"{np.median(tt):.1f}" if tt else "-"
        out.append(f"| {LABEL[m]} | " + " | ".join(cells) + f" | {tcell} | {len(rs) - len(ok)} |")
    return "\n".join(out)


def paired(rows: list[dict], a: str, b: str, key: str = "hole_lpips", lower_better: bool = True) -> dict[str, str]:
    """Per class: in how many composites `b` beats `a` on `key`."""
    res = {}
    for cls in CLASSES:
        ra = {r["id"]: r for r in rows if r["class"] == cls and r["method"] == a and key in r}
        rb = {r["id"]: r for r in rows if r["class"] == cls and r["method"] == b and key in r}
        ids = sorted(set(ra) & set(rb))
        if ids:
            wins = sum((rb[i][key] < ra[i][key]) if lower_better else (rb[i][key] > ra[i][key]) for i in ids)
            res[cls] = f"{wins}/{len(ids)}"
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--markdown", type=Path)
    ap.add_argument("--timing", type=Path, nargs="*", default=[])
    a = ap.parse_args()
    rows = load(a.runs)
    times = None
    if a.timing:
        times = defaultdict(list)
        for r in load(a.timing):
            if "t_total" in r:
                times[(r["class"], r["method"])].append(r)
    parts = []
    for cls in CLASSES:
        if any(r["class"] == cls for r in rows):
            parts.append(table(rows, cls, times))
    pairs = (("A", "B"), ("A", "C"), ("B", "C"), ("heal", "A"), ("B", "B-direct"), ("C", "C-direct"), ("A", "C-direct"))
    for title, key, lower in (("Paired, hole LPIPS: composites where the second method beats the first (of n)", "hole_lpips", True), ("Paired, hole PSNR (the second method has the higher PSNR)", "hole_psnr", False)):
        lines = [f"**{title}**", "", "| pair | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
        for x, y in pairs:
            pr = paired(rows, x, y, key, lower)
            lines.append(f"| {x} vs {y} | " + " | ".join(pr.get(c, "-") for c in CLASSES) + " |")
        parts.append("\n".join(lines))
    text = "\n\n".join(parts) + "\n"
    if a.markdown:
        a.markdown.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
