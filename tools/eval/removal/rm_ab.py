#!/usr/bin/env python3
"""The owner's blind A/B pairs (docs/37 section 9.4): prepared here, never run here.

    python3 -I tools/eval/removal/rm_ab.py --run <run dir> [<run dir> ...] --out <dir> [--pairs 40] [--seed 20261212]

Forty pairs, eight composites from each of the classes small, medium, large, thin and structure, each shown once: option A against
the better of B and C on that composite (the one with the lower hole LPIPS, which favours the model side), two crops at 100 %
side by side, left and right assigned by a seeded draw, no labels. The order of the pairs is seeded too. The answer key is a
separate file (`answer-key.json`); `answers.csv` is the sheet the owner fills ("which looks more like the photo without the
object", L or R). One judge is a sample of one; 40 pairs need at least 26 right for p < 0.05 one-sided (docs/37 section 9.4).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ("small", "medium", "large", "thin", "structure")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pairs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261212)
    a = ap.parse_args()
    rows = []
    for d in a.run:
        rows += [dict(json.loads(l), _dir=str(d)) for l in open(d / "results.jsonl") if l.strip()]
    rng = np.random.default_rng(a.seed)
    per = a.pairs // len(CLASSES)
    chosen = []
    for cls in CLASSES:
        by_id: dict[str, dict] = {}
        for r in rows:
            if r["class"] == cls and "hole_lpips" in r and r["method"] in ("A", "B", "C"):
                by_id.setdefault(r["id"], {})[r["method"]] = r
        ids = sorted(i for i, m in by_id.items() if {"A", "B", "C"} <= set(m))
        pick = [ids[i] for i in rng.permutation(len(ids))[:per]]
        for cid in pick:
            m = by_id[cid]
            other = "B" if m["B"]["hole_lpips"] <= m["C"]["hole_lpips"] else "C"
            chosen.append((cid, cls, other, m["A"]["_dir"]))
    order = rng.permutation(len(chosen))
    a.out.mkdir(parents=True, exist_ok=True)
    key = []
    for n, i in enumerate(order, 1):
        cid, cls, other, d = chosen[i]
        left_is_a = bool(rng.integers(0, 2))
        pa, po = Path(d) / "crops" / cid / "A.png", Path(d) / "crops" / cid / f"{other}.png"
        ia, io_ = Image.open(pa).convert("RGB"), Image.open(po).convert("RGB")
        s = min(ia.width, ia.height, 360)
        def cc(im):
            l, t = (im.width - s) // 2, (im.height - s) // 2
            return im.crop((l, t, l + s, t + s))
        L, R = (cc(ia), cc(io_)) if left_is_a else (cc(io_), cc(ia))
        sheet = Image.new("RGB", (2 * s + 12, s), (20, 20, 20))
        sheet.paste(L, (0, 0))
        sheet.paste(R, (s + 12, 0))
        sheet.save(a.out / f"pair-{n:02d}.jpg", quality=92)
        key.append({"pair": n, "composite": cid, "class": cls, "left": "A" if left_is_a else other, "right": other if left_is_a else "A", "comparator": other})
    (a.out / "answer-key.json").write_text(json.dumps({"seed": a.seed, "note": "open only after answering", "pairs": key}, indent=1))
    with open(a.out / "answers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "more_like_the_photo_without_the_object (L or R)"])
        for n in range(1, len(key) + 1):
            w.writerow([n, ""])
    print(f"{len(key)} pairs in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
