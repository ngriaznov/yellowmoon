"""The owner's blind material (docs/37 section 9.4, task OR-H3), from the crops of `or19_run.py`. Prepared, never answered.

    python3 -I tools/eval/removal/or19_blind.py <out dir>

`<out>/blind/ab/` holds pairs of two results of the same removal (Heal and Fill), `<out>/blind/detect/` single crops, half of
them untouched and half edited. `<out>/blind/key.json` says which is which; the answer sheets have one line a picture.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SEED = 20261226
MAX_SIDE = 900


def crop(dirp: Path, name: str) -> Image.Image:
    im = Image.open(dirp / f"{name}.png").convert("RGB")
    if max(im.size) > MAX_SIDE:  # the middle of the crop, at 100 %
        w, h = min(im.width, MAX_SIDE), min(im.height, MAX_SIDE)
        im = im.crop(((im.width - w) // 2, (im.height - h) // 2, (im.width + w) // 2, (im.height + h) // 2))
    return im


def candidates(out: Path) -> list[dict]:
    rows = []
    for part in ("classes", "skin"):
        p = out / f"{part}.jsonl"
        if p.exists():
            rows += [json.loads(l) for l in p.read_text().splitlines() if l]
    return [r for r in rows if r["cls"] not in ("identity", "tight") and (out / "crops" / r["item"] / "gt.png").exists()]


def differs(out: Path, item: str) -> bool:
    d = out / "crops" / item
    if not (d / "heal.png").exists() or not (d / "fill.png").exists():
        return False
    return not np.array_equal(np.asarray(Image.open(d / "heal.png")), np.asarray(Image.open(d / "fill.png")))


def build(out: Path, pairs: int = 40, singles: int = 30) -> dict:
    rng = random.Random(SEED)
    rows = candidates(out)
    rng.shuffle(rows)
    blind = out / "blind"
    (blind / "ab").mkdir(parents=True, exist_ok=True)
    (blind / "detect").mkdir(parents=True, exist_ok=True)
    key: dict = {"seed": SEED, "ab": [], "detect": []}
    for n, r in enumerate([r for r in rows if differs(out, r["item"])][:pairs], 1):
        order = ["heal", "fill"]
        rng.shuffle(order)
        a, b = (crop(out / "crops" / r["item"], m) for m in order)
        pair = Image.new("RGB", (a.width + b.width + 24, a.height), "white")
        pair.paste(a, (0, 0))
        pair.paste(b, (a.width + 24, 0))
        pair.save(blind / "ab" / f"{n:02d}.png")
        key["ab"].append({"n": n, "left": order[0], "right": order[1], "item": r["item"]})
    # half the items show the edit (Auto), the other half, other items, the untouched picture
    pool = [r for r in rows if (out / "crops" / r["item"] / "auto.png").exists()][: 2 * singles]
    cut = [(r, "edited") for r in pool[: len(pool) // 2]] + [(r, "untouched") for r in pool[len(pool) // 2 :]]
    rng.shuffle(cut)
    for n, (r, truth) in enumerate(cut, 1):
        crop(out / "crops" / r["item"], "auto" if truth == "edited" else "gt").save(blind / "detect" / f"{n:02d}.png")
        key["detect"].append({"n": n, "truth": truth, "item": r["item"]})
    (blind / "key.json").write_text(json.dumps(key, indent=1))
    (blind / "answers-ab.txt").write_text("# which looks better, left (L) or right (R)?\n" + "".join(f"{k['n']:02d}: \n" for k in key["ab"]))
    (blind / "answers-detect.txt").write_text("# has this picture been edited, yes or no?\n" + "".join(f"{k['n']:02d}: \n" for k in key["detect"]))
    return key


if __name__ == "__main__":
    k = build(Path(sys.argv[1]))
    print(len(k["ab"]), "pairs,", len(k["detect"]), "single pictures")
