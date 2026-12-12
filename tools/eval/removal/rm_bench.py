#!/usr/bin/env python3
"""Run the fill bench of OR-02 (docs/37 sections 3.6 and 9.1): every method on every composite, metrics, timings.

    python3 -I tools/eval/removal/rm_bench.py --out testdata/removal-bench/run1 [--classes small,medium] [--limit 4] [--threads 2]

Methods (each makes an offset field, then the shared apply of docs/37 section 4 makes the picture):
  heal    rigid offset per piece or segment from the rim search (3.4)      A   classical multi-scale completion (3.6.1)
  B       MI-GAN 512 as the coarse guide of the same search                C   Big-LaMa as the guide
  B-direct, C-direct   the model's own picture pasted in with the same tone correction (reference rows; the product never does this)
Writes `results.jsonl` (one line per composite and method) and, for the contact sheets, 8-bit crops under `crops/<id>/`.
Evaluation only; nothing is committed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rm_fill as F  # noqa: E402
from rm_common import bbox, logc4_to_srgb8, srgb8_to_logc4, srgb8_to_lin, logc4_encode  # noqa: E402
from rm_composites import make_composite, read_seeds  # noqa: E402
from rm_metrics import Lpips, evaluate  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
TESTDATA = Path(os.environ.get("YM_TESTDATA", ROOT / "testdata")) / "removal-bench"
METHODS = ("identity", "heal", "A", "B", "C", "B-direct", "C-direct")


def window_for(hd: np.ndarray, L: int) -> tuple[int, int, int, int]:
    """The analysis window: the box of the filled area grown by a margin that stands for the search radius (docs/37 section 3.2)."""
    y0, y1, x0, x1 = bbox(hd)
    side = max(y1 - y0, x1 - x0)
    t = 2.0 * float(ndi.distance_transform_edt(hd).max())
    m = int(np.clip(np.clip(8.0 * t, 0.02 * L, 0.12 * L) + 0.5 * side, 96, 0.30 * L))
    return max(0, y0 - m), min(hd.shape[0], y1 + m), max(0, x0 - m), min(hd.shape[1], x1 + m)


def paste(comp8: np.ndarray, win, res_codes: np.ndarray, hole: F.Hole) -> np.ndarray:
    """Write the result's changed pixels (w > 0) into a copy of the composite; every other pixel keeps its bits."""
    y0, y1, x0, x1 = win
    out = comp8.copy()
    sel = hole.w > 0
    sub = out[y0:y1, x0:x1]
    sub[sel] = logc4_to_srgb8(res_codes)[sel]
    return out


def guide_window(img_codes: np.ndarray, win, box, pic8: np.ndarray) -> np.ndarray:
    """The model's picture, in LogC4 codes, laid into a copy of the window's photo where its crop covers it."""
    y0, y1, x0, x1 = win
    by0, by1, bx0, bx1 = box
    g = img_codes.copy()
    iy0, iy1, ix0, ix1 = max(y0, by0), min(y1, by1), max(x0, bx0), min(x1, bx1)
    g[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = srgb8_to_logc4(pic8[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0])
    return g


def crop_box(hd: np.ndarray, size: int = 320) -> tuple[int, int, int, int]:
    """A fixed-size crop (at most `size`) centred on the hole, for the contact sheets."""
    y0, y1, x0, x1 = bbox(hd)
    s = int(min(max(y1 - y0, x1 - x0) + 64, size if max(y1 - y0, x1 - x0) + 64 <= size else max(y1 - y0, x1 - x0) + 64))
    s = min(s, *hd.shape)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    ty = int(np.clip(cy - s // 2, 0, hd.shape[0] - s))
    tx = int(np.clip(cx - s // 2, 0, hd.shape[1] - s))
    return ty, ty + s, tx, tx + s


def run_one(comp, inp: F.Inpainters | None, lp: Lpips | None, out_dir: Path | None, only: set[str]) -> list[dict]:
    comp8, gt8, H = comp.comp8, comp.gt8, comp.H
    L = max(H.shape)
    hole_full = F.make_hole(H, L)
    win = window_for(hole_full.Hd, L)
    y0, y1, x0, x1 = win
    img = srgb8_to_logc4(comp8)[y0:y1, x0:x1]
    hole = F.Hole(H=H[y0:y1, x0:x1], Hd=hole_full.Hd[y0:y1, x0:x1], w=hole_full.w[y0:y1, x0:x1], t=hole_full.t, b=hole_full.b, L=L)
    Hd = hole_full.Hd
    gt_cache = {"c_gt": srgb8_to_logc4(gt8), "y_gt": np.asarray(gt8, dtype=np.float64) @ np.array([0.299, 0.587, 0.114])}
    seed = int(comp.meta.get("seed", 1)) & 0x7FFFFFFF
    rows: list[dict] = []
    results: dict[str, np.ndarray] = {}
    import hashlib

    base = {"id": comp.id, "class": comp.cls, "hole_frac": comp.meta["hole_frac"], "hole_t_px": hole.t, "size": list(H.shape)}

    def record(name: str, res8: np.ndarray, secs: dict, extra: dict | None = None):
        m = evaluate(res8, comp8, gt8, H, Hd, lp, gt_cache)
        results[name] = res8
        rows.append({**base, "method": name, **secs, **(extra or {}), **m})

    if "identity" in only:
        record("identity", comp8, {"t_total": 0.0})  # reference row: the composite itself, nothing done
    guides: dict[str, tuple] = {}
    if inp is not None and (only & {"B", "C", "B-direct", "C-direct"}):
        for tag, which in (("B", "migan"), ("C", "lama")):
            if only & {tag, tag + "-direct"}:
                box, pic8, secs = inp.guide_for(which, comp8, Hd)
                guides[tag] = (guide_window(img, win, box, pic8), secs)
    for name in METHODS[1:]:
        if name not in only:
            continue
        t0 = time.perf_counter()
        extra: dict = {}
        try:
            if name == "heal":
                fld = F.heal_field(img, hole)
                out, info = F.apply_field(img, hole, fld, seed)
                secs = {"t_search": time.perf_counter() - t0}
            elif name == "A":
                fld = F.complete_field(img, hole.Hd)
                t1 = time.perf_counter()
                out, info = F.apply_field(img, hole, fld, seed)
                secs = {"t_search": t1 - t0}
            elif name in ("B", "C"):
                g, gsecs = guides[name]
                t0 = time.perf_counter()
                fld = F.complete_field(img, hole.Hd, guide=g)
                t1 = time.perf_counter()
                out, info = F.apply_field(img, hole, fld, seed)
                secs = {"t_search": t1 - t0, "t_model": gsecs}
            else:
                g, gsecs = guides[name[0]]
                t0 = time.perf_counter()
                out, info = F.apply_direct(img, hole, g)
                secs = {"t_search": 0.0, "t_model": gsecs}
            secs["t_apply"] = time.perf_counter() - t0 - secs["t_search"] if name not in ("heal",) else 0.0
            secs["t_total"] = secs["t_search"] + secs.get("t_model", 0.0) + max(secs["t_apply"], 0.0)
            extra = {"rim_delta_max_stops": info.get("rim_delta_max_stops", 0.0), **(fld.notes if name not in ("B-direct", "C-direct") else {})}
            record(name, paste(comp8, win, out, hole), secs, extra)
        except F.NoSource as e:
            rows.append({**base, "method": name, "failed": str(e)})
    if out_dir is not None:
        cb = crop_box(Hd)
        d = out_dir / "crops" / comp.id
        d.mkdir(parents=True, exist_ok=True)
        for nm, arr in {"composite": comp8, "truth": gt8, **results}.items():
            Image.fromarray(arr[cb[0] : cb[1], cb[2] : cb[3]]).save(d / f"{nm}.png")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--classes", default="small,medium,large,thin,structure,identity,tight")
    ap.add_argument("--limit", type=int, default=0, help="composites per class (0 = all of the seed list)")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--no-models", action="store_true")
    args = ap.parse_args()
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(args.threads)
    only = set(args.methods.split(","))
    rows_seed = read_seeds(HERE / "removal-bench-composites.tsv")
    wanted = args.classes.split(",")
    todo = []
    for cls in wanted:
        r = [x for x in rows_seed if x["class"] == cls]
        todo += r[: args.limit] if args.limit else r
    args.out.mkdir(parents=True, exist_ok=True)
    inp = None if args.no_models else F.Inpainters(TESTDATA / "models", threads=args.threads) if hasattr(F, "Inpainters") else None
    if inp is None and not args.no_models:
        from rm_models import Inpainters

        inp = Inpainters(TESTDATA / "models", threads=args.threads)
    lp = None if args.no_lpips else Lpips()
    res_path = args.out / "results.jsonl"
    done = set()
    if res_path.exists():
        done = {json.loads(l)["id"] for l in open(res_path) if l.strip()}
    with open(res_path, "a") as f:
        for i, row in enumerate(todo):
            if row["id"] in done:
                continue
            t = time.perf_counter()
            comp = make_composite(row, TESTDATA)
            comp.meta["seed"] = row["seed"]
            rows = run_one(comp, inp, lp, args.out, only)
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(todo)}] {row['id']} {time.perf_counter() - t:.1f}s load {os.getloadavg()[0]:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
