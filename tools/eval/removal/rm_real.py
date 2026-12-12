#!/usr/bin/env python3
"""Contact sheet on real public photos (docs/37 section 9.4): hand-written removals, local, never committed.

    python3 -I tools/eval/removal/rm_real.py --out <dir> [--threads 2]

Eleven Open Images validation photos (CC BY 2.0; the ids are in `REAL` below and are fetched into `testdata/removal-bench/real-cache/`
by this script) with removals marked by shapes written by hand in this file (a sign, a bin, a pole, a person far away, wires,
a watermark and a few dust-like spots), including failures on purpose (a fence or a building edge behind the object). Each
removal is one run from the original photo; columns: before, Heal, A, B, C, B-direct, C-direct, at 100 %.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rm_fill as F  # noqa: E402
from rm_bench import TESTDATA, crop_box, guide_window, paste, window_for  # noqa: E402
from rm_common import dilate_disc, lin_to_srgb8, srgb8_to_lin, srgb8_to_logc4  # noqa: E402
from rm_sheets import sheet  # noqa: E402

S3 = "https://s3.amazonaws.com/open-images-dataset/validation"
#: photo id -> list of (label, grow_px, [shapes]); a shape is ("poly", pts), ("line", pts, width) or ("ellipse", cx, cy, rx, ry).
REAL = {
    "d149f8fd6f33910c": [
        ("stop sign, names and pole", 5, [("poly", [(240, 0), (425, 0), (425, 74), (372, 78), (374, 150), (330, 214), (284, 160), (283, 80), (240, 74)]), ("line", [(322, 205), (278, 625)], 18)]),
        ("orange post in water", 4, [("line", [(851, 462), (851, 680)], 22)]),
    ],
    "97293a439963c5f2": [
        ("no-entry sign and plaque against sky", 6, [("ellipse", 458, 240, 39, 39), ("poly", [(420, 278), (497, 278), (497, 316), (420, 316)])]),
        ("thin lamp pole at the kerb (failure: a building edge and trees behind)", 4, [("line", [(526, 0), (508, 472)], 12)]),
    ],
    "64de505bd2bac82b": [("wheelie bin (failure: wall, hedge and cobbles meet)", 6, [("poly", [(918, 252), (1024, 252), (1024, 400), (930, 398), (920, 378)])])],
    "295a7f2d76bcccb2": [
        ("two riders far away (failure: a fence line behind them)", 8, [("poly", [(690, 365), (819, 350), (819, 520), (690, 520)])]),
        ("photographer's name", 4, [("poly", [(700, 980), (800, 980), (800, 1004), (700, 1004)])]),
    ],
    "c7b1e6f7c38fa1a0": [
        ("two wires across the sky (stopped above the street sign)", 4, [("line", [(798, 0), (822, 90), (838, 140)], 5), ("line", [(815, 0), (840, 80), (854, 130)], 5)]),
        ("lamp pole in front of trees", 4, [("line", [(131, 335), (133, 500)], 8)]),
    ],
    "dae81f70ddcef155": [("street lamp pole at the horizon", 4, [("line", [(505, 458), (550, 470), (552, 628)], 7)])],
    "b0cdcbe7266892a9": [("small red bin on a periodic mat (failure: a wall edge behind)", 6, [("poly", [(468, 392), (566, 392), (566, 580), (480, 580), (468, 560)])])],
    "823037151f0730c6": [("child far behind the net and railing (failure)", 8, [("poly", [(866, 350), (950, 350), (950, 442), (866, 442)])])],
    "2551daa537c23108": [("swimmer in water", 8, [("poly", [(236, 255), (350, 255), (362, 420), (355, 505), (330, 520), (240, 530), (215, 545), (235, 430), (260, 340)])])],
    "b26ed3fdc5e763a1": [
        ("lamp arch and exit sign", 5, [("line", [(783, 268), (840, 275), (880, 310), (895, 380), (895, 520)], 9), ("poly", [(884, 462), (918, 462), (918, 518), (884, 518)])]),
        ("distant speed sign", 4, [("poly", [(468, 488), (494, 488), (494, 522), (468, 522)])]),
    ],
}
DUST_PHOTO = "dae81f70ddcef155"


def shape_mask(shape_list, size) -> np.ndarray:
    w, h = size
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    for s in shape_list:
        if s[0] == "poly":
            d.polygon([tuple(p) for p in s[1]], fill=255)
        elif s[0] == "line":
            d.line([tuple(p) for p in s[1]], fill=255, width=s[2], joint="curve")
        elif s[0] == "ellipse":
            _, cx, cy, rx, ry = s
            d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
    return np.asarray(im) > 127


def dust_photo(img8: np.ndarray, truth_only_sky=True) -> tuple[np.ndarray, np.ndarray]:
    """Dust-like spots on a clean sky (docs/37 section 9.2's model): multiplicative, blurred discs, `I = U (1 - b * disc)`, seeded.
    Returns the dusty picture and the hand-marked hole (each spot's disc grown by 3 px)."""
    rng = np.random.default_rng(2026)
    lin = srgb8_to_lin(img8)
    h, w = img8.shape[:2]
    gain = np.ones((h, w))
    hole = np.zeros((h, w), bool)
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(7):
        cx, cy = rng.uniform(40, w - 40), rng.uniform(25, 230)
        r = rng.uniform(5, 14)
        beta = rng.uniform(0.12, 0.35)
        d = np.hypot(xx - cx, yy - cy)
        gain *= 1.0 - beta * np.clip((r + 2.0 - d) / 4.0, 0, 1)
        hole |= d <= r + 4
    return lin_to_srgb8(lin * gain[..., None]), hole


def run_all(img8: np.ndarray, H: np.ndarray, inp, seed: int) -> dict[str, tuple[np.ndarray, float]]:
    L = max(H.shape)
    hf = F.make_hole(H, L)
    win = window_for(hf.Hd, L)
    y0, y1, x0, x1 = win
    img = srgb8_to_logc4(img8)[y0:y1, x0:x1]
    hole = F.Hole(H=H[y0:y1, x0:x1], Hd=hf.Hd[y0:y1, x0:x1], w=hf.w[y0:y1, x0:x1], t=hf.t, b=hf.b, L=L)
    out: dict[str, tuple[np.ndarray, float]] = {}
    g = {}
    for tag, which in (("B", "migan"), ("C", "lama")):
        box, pic8, _ = inp.guide_for(which, img8, hf.Hd)
        g[tag] = guide_window(img, win, box, pic8)
    steps = {
        "heal": lambda: F.apply_field(img, hole, F.heal_field(img, hole), seed)[0],
        "A": lambda: F.apply_field(img, hole, F.complete_field(img, hole.Hd), seed)[0],
        "B": lambda: F.apply_field(img, hole, F.complete_field(img, hole.Hd, guide=g["B"]), seed)[0],
        "C": lambda: F.apply_field(img, hole, F.complete_field(img, hole.Hd, guide=g["C"]), seed)[0],
        "B-direct": lambda: F.apply_direct(img, hole, g["B"])[0],
        "C-direct": lambda: F.apply_direct(img, hole, g["C"])[0],
    }
    for name, fn in steps.items():
        t = time.perf_counter()
        try:
            out[name] = (paste(img8, win, fn(), hole), time.perf_counter() - t)
        except F.NoSource:
            pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(a.threads)
    from rm_models import Inpainters

    inp = Inpainters(TESTDATA / "models", threads=a.threads)
    cache = TESTDATA / "real-cache"
    cache.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    cols = [("before", "before"), ("heal", "Heal"), ("A", "A"), ("B", "B (MI-GAN)"), ("C", "C (Big-LaMa)"), ("B-direct", "B-direct"), ("C-direct", "C-direct")]
    rows_all = []
    work = a.out / "work"
    work.mkdir(exist_ok=True)
    jobs = []
    for pid, items in REAL.items():
        p = cache / f"{pid}.jpg"
        if not p.exists():
            p.write_bytes(urllib.request.urlopen(f"{S3}/{pid}.jpg", timeout=60).read())
        img8 = np.asarray(Image.open(p).convert("RGB"))
        for k, (label, grow, shapes) in enumerate(items):
            H = dilate_disc(shape_mask(shapes, (img8.shape[1], img8.shape[0])), grow)
            jobs.append((f"{pid}-{k}", label, img8, H, None))
    p = cache / f"{DUST_PHOTO}.jpg"
    clean = np.asarray(Image.open(p).convert("RGB"))
    dusty, dh = dust_photo(clean)
    jobs.append((f"{DUST_PHOTO}-dust", "seven dust-like spots on a clean sky (the ground truth is the third column of the first row's photo, not shown)", dusty, dh, clean))
    for jid, label, img8, H, truth in jobs:
        t = time.perf_counter()
        res = run_all(img8, H, inp, seed=7)
        cb = crop_box(H, 360)
        d = work / jid
        d.mkdir(exist_ok=True)
        paths = {}
        for name, arr in {"before": img8, **{k: v[0] for k, v in res.items()}}.items():
            ov = arr.copy()
            if name == "before":
                edge = H & ~ndi.binary_erosion(H)
                ov[edge] = (255, 40, 40)
            Image.fromarray(ov[cb[0] : cb[1], cb[2] : cb[3]]).save(d / f"{name}.png")
            paths[name] = d / f"{name}.png"
        rows_all.append((f"{jid}: {label}", paths))
        print(f"{jid} {time.perf_counter() - t:.1f}s", flush=True)
    per = 4
    for n in range(0, len(rows_all), per):
        sheet(rows_all[n : n + per], f"real photos, removals marked by hand (red outline on 'before'), crops at 100 %", cell=360, cols=cols).save(a.out / f"real-{n // per + 1}.jpg", quality=88)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
