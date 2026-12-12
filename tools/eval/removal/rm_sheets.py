"""Contact sheets of the removal bench (docs/37 section 9.4): local pictures for the owner, never committed.

    python3 -I tools/eval/removal/rm_sheets.py classes --run <run dir> --out <dir> [--per-class 6]

One JPEG per class: a row per composite (the median-ish and the worst by A's hole LPIPS, then the first ones of the seed list),
columns composite, ground truth, Heal, A, B, C, B-direct, C-direct, each a 100 % crop round the hole and labelled.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLUMNS = [("composite", "composite"), ("truth", "ground truth"), ("heal", "Heal"), ("A", "A"), ("B", "B (MI-GAN)"), ("C", "C (Big-LaMa)"), ("B-direct", "B-direct"), ("C-direct", "C-direct")]


def font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # an old Pillow
        return ImageFont.load_default()


def sheet(rows: list[tuple[str, dict[str, Path]]], title: str, cell: int | None = None, cols=COLUMNS) -> Image.Image:
    """`rows` are `(label, {column key: png path})`; every crop is drawn at 100 % (cropped to the largest common square)."""
    f, ft = font(13), font(16)
    imgs = [[Image.open(p[k]).convert("RGB") if k in p else None for k, _ in cols] for _, p in rows]
    side = cell or max(max(i.width, i.height) for r in imgs for i in r if i is not None)
    gap, head = 6, 44
    W = len(cols) * (side + gap) + gap
    H = head + len(rows) * (side + 22 + gap) + gap
    out = Image.new("RGB", (W, H), (24, 24, 26))
    d = ImageDraw.Draw(out)
    d.text((gap, 8), title, fill=(235, 235, 235), font=ft)
    for j, (_, name) in enumerate(cols):
        d.text((gap + j * (side + gap), 26), name, fill=(200, 200, 120), font=f)
    for i, ((label, _), r) in enumerate(zip(rows, imgs)):
        y = head + i * (side + 22 + gap)
        d.text((gap, y), label, fill=(170, 200, 255), font=f)
        for j, im in enumerate(r):
            if im is None:
                continue
            if im.width > side or im.height > side:
                l, t = (im.width - side) // 2, (im.height - side) // 2
                im = im.crop((l, t, l + side, t + side))
            out.paste(im, (gap + j * (side + gap), y + 18))
    return out


def pick(run: Path, cls: str, n: int) -> list[str]:
    """The composites of a class to show: A's worst and median hole LPIPS first, then the earliest ones of the list."""
    rows = [json.loads(l) for l in open(run / "results.jsonl") if l.strip()]
    a = sorted((r for r in rows if r["class"] == cls and r["method"] == "A" and "hole_lpips" in r), key=lambda r: r["hole_lpips"])
    ids = [r["id"] for r in a]
    if not ids:
        return []
    chosen = []
    for i in (ids[-1], ids[len(ids) // 2], ids[0]):
        if i not in chosen:
            chosen.append(i)
    for i in sorted(ids):
        if i not in chosen and len(chosen) < n:
            chosen.append(i)
    return chosen[:n]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["classes"])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-class", type=int, default=6)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for cls in ("small", "medium", "large", "thin", "structure", "identity", "tight"):
        ids = pick(a.run, cls, a.per_class)
        if not ids:
            continue
        rows = []
        for cid in ids:
            d = a.run / "crops" / cid
            rows.append((cid, {k: d / f"{k}.png" for k, _ in COLUMNS if (d / f"{k}.png").exists()}))
        sheet(rows, f"class {cls}: crops at 100 %, hole outlined nowhere; first rows are A's worst and median hole LPIPS").save(a.out / f"class-{cls}.jpg", quality=88)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
