#!/usr/bin/env python3
"""OR-F11: the hold-out of the built lines rule (`docs/37` section 2.3), on raws the stage-1 evaluation did not use.

    python3 or19_lines_holdout.py places --ym target/release/ym --out <dir> --extra a7c=<file> --extra x70=<file>
    python3 or19_lines_holdout.py run    ... (the same arguments)
    python3 or19_lines_holdout.py report --out <dir>

Six raws come from `or19-photos.tsv`. Two more are named only: `a7c` is a Sony ILCE-7C raw at ISO 2000 and `x70` a
Fujifilm X70 at ISO 6400; give their files with `--extra`. Lines are pasted and healed and filled as in `or19_lines.py`;
the Auto render's log gives the built rule's ring spread. Nothing made here is committed."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import or19_common as O
import or19_composites as C
import or19_lines as F
import or19_run as R

HOLD = {
    "s2647": ("clear_sky", "sky_to_busy"),
    "s3480": ("cloudy_sky", "sky_to_busy"),
    "xh1": ("clear_sky", "sky_to_busy"),
    "ka1223": ("skin", "clear_sky"),
    "ka4774": ("skin",),
    "ka0057": ("cloudy_sky",),
    "a7c": ("bokeh",),
    "x70": ("cloudy_sky", "sky_to_busy"),
}
#: Lengths of the short lines, as the brush's thickness times this: one below the rule's 5 and three above.
RATIOS = (4.5, 5.5, 6.0, 6.8)
THRESHOLD = 0.1
LOG = re.compile(r"a line removal=(\d+) piece=0 spread=([0-9.eE+-]+)")
#: A difference that counts.
MARGIN = {"hole_lpips": 0.05, "level": 0.02, "blot": 0.05}


def short_of(line: dict, L: int, k: int) -> dict | None:
    """A seeded piece of a long line about `RATIOS[k % 4]` times as long as its brush is thick; the end of a line that
    runs into busy things. `None` if the line is not long enough."""
    rng = C.rng_of("or-f11-short", C.SEED, line["item"])
    ratio = RATIOS[k % len(RATIOS)]
    d = F.pixels(line, L)
    n = max(4, int(round((ratio - 0.785) * F.brush_px(line["width"] * L) / 0.5)))
    if n >= len(d):
        return None
    if line["region"] == "sky_to_busy":
        i = len(d) - n - int(rng.uniform(0, 0.1) * (len(d) - n))
    else:
        i = int(rng.uniform(0, len(d) - n))
    part = d[i : i + n + 1]
    pts = [[float(x / L), float(y / L)] for x, y in [*part[:: max(1, len(part) // 12)], part[-1]]]
    return {**line, "points": pts, "length": n * 0.5 / L, "item": line["item"] + "-short", "ratio": ratio}


def lines_of(ctx, pid: str, regions: list[str], x) -> list[dict]:
    """Per region three long lines and up to four short ones, none crossing another."""
    f = ctx.out / "places" / f"{pid}.json"
    if f.exists():
        return json.loads(f.read_text())
    L = max(x.shape[:2])
    gray = C.gray_of(x, max(1, L // 1500))
    small = max(gray.shape)
    out, grid = [], np.zeros(gray.shape, bool)
    for region in regions:
        for line in F.place(gray, pid, region, 8):
            d = np.asarray(line["points"]) * small
            if F.along(grid, F.dense(d)).any():
                continue
            img = F.Image.new("L", (gray.shape[1], gray.shape[0]), 0)
            F.ImageDraw.Draw(img).line([tuple(p) for p in d], fill=255, width=int(0.02 * small))
            grid |= np.asarray(img) > 0
            out.append(line)
    kept: list[dict] = []
    for region in regions:
        of = [l for l in out if l["region"] == region]
        kept += of[:3]
        for k, line in enumerate(of[3:7]):
            s = short_of(line, L, k + len(kept))
            if s:
                kept.append(s)
    return kept


def part_report(out: Path) -> None:
    rows = {r["item"]: r for r in map(json.loads, (out / "lines.jsonl").read_text().splitlines())}
    spread = {r["item"]: r["spread"] for r in map(json.loads, (out / "spread.jsonl").read_text().splitlines())}
    groups: dict[str, list] = {}
    for item, r in rows.items():
        if "heal" not in r["m"] or "fill" not in r["m"]:
            print("refused", item, r["refused"])
            continue
        s = spread[item]
        name = "no spread (short)" if s is None else f"spread <= {THRESHOLD}" if s <= THRESHOLD else f"spread > {THRESHOLD}"
        groups.setdefault(name, []).append(r["m"])
    for name, ms in sorted(groups.items()):
        print(name, len(ms), end="")
        for key, margin in MARGIN.items():
            d = [abs(m["heal"][key]) - abs(m["fill"][key]) for m in ms]
            print(f"  {key}: fill better {sum(v > margin for v in d)}, heal better {sum(v < -margin for v in d)}", end="")
        print()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part", choices=["places", "run", "report"])
    ap.add_argument("--ym", default="target/release/ym")
    ap.add_argument("--data", default="data")
    ap.add_argument("--testdata", default="testdata")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", action="append", default=[], help="name=file for a raw that is not in or19-photos.tsv")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    if a.part == "report":
        part_report(Path(a.out))
        return 0
    ctx = R.Ctx(a)
    for pid, path in (e.split("=", 1) for e in a.extra):
        p = Path(path).resolve()
        ctx.photos[pid] = O.Photo(pid, "local", pid, str(p), O.sha256_of(p), "", "")
    hold = {p: r for p, r in HOLD.items() if p in ctx.photos}
    print("not run, no file:", sorted(set(HOLD) - set(hold)), flush=True)
    F.PLAN = {r: tuple(p for p, rs in hold.items() if r in rs) for r in F.REGIONS}
    F.AUTO_PHOTOS = tuple(hold)
    F.lines_of = lines_of
    os.environ["RUST_LOG"] = "ym_core=debug"
    run, seen = ctx.ym.run, {}

    def logged(args):
        p, wall, cpu = run(args)
        seen.update({int(i): float(v) for i, v in LOG.findall(p.stderr)})
        return p, wall, cpu

    ctx.ym.run = logged
    for pid in hold:
        F.part_places(ctx, [pid])
        if a.part == "places" or pid in R.done_photos(ctx.out / "lines.jsonl"):
            continue
        seen.clear()
        F.part_run(ctx, [pid])
        lines = json.loads((ctx.out / "places" / f"{pid}.json").read_text())
        with open(ctx.out / "spread.jsonl", "a") as fh:
            for i, line in enumerate(lines):
                fh.write(json.dumps({"photo": pid, "item": line["item"], "spread": seen.get(i + 1)}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
