"""Runs the parts of OR-19 on the photos of `or19-photos.tsv` with `ym` (the built product). Local; writes only under `--out`.

    python3 -I tools/eval/removal/or19_run.py classes --ym target/release/ym --out <dir> [--photos ids] [--large ids]
    python3 -I tools/eval/removal/or19_run.py dust    ... (regions found in the picture; skin regions from or19-skin.json)
    python3 -I tools/eval/removal/or19_run.py skin    ... (or19-skin.json)

Every result is one line of `<dir>/<part>.jsonl`; crops at 100 % go to `<dir>/crops/<item>/`. A photo that already has its
lines is skipped, so a stopped run is taken up again.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))

import or19_common as O
import or19_composites as C
import rm_metrics as M
from PIL import Image

HERE = Path(__file__).resolve().parent
CLASSES_A = ["tiny", "mid", "small", "medium", "structure", "thin", "identity", "tight"]


class Ctx:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.work = self.out / "work"
        self.work.mkdir(parents=True, exist_ok=True)
        self.testdata = Path(a.testdata)
        self.ym = O.Ym(Path(a.ym).resolve(), Path(a.data).resolve(), threads=a.threads)
        self.photos = O.photos()
        self._lpips = None

    def lpips(self):
        if self._lpips is None:
            import torch

            torch.set_num_threads(1)
            self._lpips = M.Lpips()
        return self._lpips

    def linear(self, pid: str):
        """The linear picture of a photo (kept as float16 under `<out>/x`) and the DNG colour matrices."""
        store = self.out / "x"
        store.mkdir(exist_ok=True)
        npy, meta = store / f"{pid}.npy", store / f"{pid}.json"
        if not npy.exists():
            raw = O.fetch(self.photos[pid], self.testdata)
            t = time.perf_counter()
            x, cm, fm = O.prepare(self.ym, raw, self.work / pid)
            np.save(npy, x.astype(np.float16))
            meta.write_text(json.dumps({"cm": cm, "fm": fm, "shape": list(x.shape[:2]), "prep_s": time.perf_counter() - t}))
        m = json.loads(meta.read_text())
        return np.load(npy).astype(np.float32), m["cm"], m["fm"]

    def render_clean(self, pid: str, x, cm, fm, name="gt") -> tuple[Path, np.ndarray]:
        d = self.work / pid
        d.mkdir(exist_ok=True)
        dng = d / f"{name}.dng"
        O.write_linear_dng(dng, x, cm, fm)
        f, _, _ = self.ym.render(dng, d / f"r-{name}", "tiff")
        return dng, O.read_tiff16(f)


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l] if path.exists() else []


def done_photos(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(l)["photo"] for l in path.read_text().splitlines() if l}


def crop_box(H: np.ndarray, pad_frac: float = 0.6, min_pad: int = 96) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(H)
    p = int(max(min_pad, pad_frac * max(ys.max() - ys.min(), xs.max() - xs.min())))
    return max(0, ys.min() - p), min(H.shape[0], ys.max() + p + 1), max(0, xs.min() - p), min(H.shape[1], xs.max() + p + 1)


def measure(res16, comp16, gt16, H, allowed, lp, box) -> dict:
    """`rm_metrics.evaluate` on the crop `box`; the pixels changed outside every allowed area are counted on 16 bits."""
    y0, y1, x0, x1 = box
    res, comp, gt = (O.to8(a[y0:y1, x0:x1]) for a in (res16, comp16, gt16))
    h = H[y0:y1, x0:x1]
    changed = (res != comp).any(axis=2)
    Hd = allowed[y0:y1, x0:x1] | changed
    out = M.evaluate(res, comp, gt, h, Hd, lp)
    out.pop("outside_identical")
    return out


def save_crops(dirp: Path, box, H, **pictures) -> None:
    dirp.mkdir(parents=True, exist_ok=True)
    y0, y1, x0, x1 = box
    for name, a in pictures.items():
        Image.fromarray(O.to8(a[y0:y1, x0:x1])).save(dirp / f"{name}.png")
    Image.fromarray((H[y0:y1, x0:x1] * 255).astype(np.uint8)).save(dirp / "H.png")


def same_area(a, b, H) -> bool:
    return bool(np.array_equal(a[H], b[H]))


def run_group(ctx: Ctx, pid: str, x, cm, fm, items, gt, tag: str) -> list[dict]:
    """One composite with all `items` in one node: renders without the node, then auto, heal and fill."""
    L = max(x.shape[:2])
    d = ctx.work / pid
    comp_x = C.composite(x, items)
    dng = d / f"comp-{tag}.dng"
    O.write_linear_dng(dng, comp_x, cm, fm)
    del comp_x
    f, _, _ = ctx.ym.render(dng, d / "r-comp", "tiff")
    comp = O.read_tiff16(f)
    removals = [O.brush_removal(i + 1, it.strokes) for i, it in enumerate(items)]
    refused: dict[str, dict[int, str]] = {}
    res = {}
    res["auto"], refused["auto"], _, _ = O.render_with_refusals(ctx.ym, dng, d / "r-node", O.with_method(removals, "auto"))
    res["heal"], refused["heal"], _, _ = O.render_with_refusals(ctx.ym, dng, d / "r-node", O.with_method(removals, "heal"))
    chose_heal = {i for i, it in enumerate(items) if (i + 1) not in refused["auto"] and (i + 1) not in refused["heal"] and same_area(res["auto"], res["heal"], it.H)}
    if chose_heal:
        rem = [dict(r, method="fill" if i in chose_heal else "heal") for i, r in enumerate(removals)]
        res["fill"], refused["fill"], _, _ = O.render_with_refusals(ctx.ym, dng, d / "r-node", rem)
    else:
        res["fill"], refused["fill"] = res["auto"], refused["auto"]
    Ts = [O.thickness(it.mark) for it in items]
    allowed = np.zeros(x.shape[:2], bool)
    for it, t in zip(items, Ts):
        allowed |= O.filled_area(it.H, t, L)
    leak = {m: int(((r != comp).any(axis=2) & ~allowed).sum()) for m, r in res.items()}
    rows = []
    lp = ctx.lpips()
    for i, (it, t) in enumerate(zip(items, Ts)):
        box = crop_box(it.H)
        auto = "heal" if i in chose_heal else "fill"
        row = {"photo": pid, "item": it.id, "cls": it.cls, "kind": ctx.photos[pid].kind, "shape": list(x.shape[:2]), "t_over_L": t / L,
               "hole_frac": float(it.H.mean()), "auto": auto, "leak": leak, "refused": {m: v.get(i + 1) for m, v in refused.items()}, "meta": it.meta, "m": {}}
        # where Auto chose Fill, forced Fill is Auto's own picture (the fill render held the other removals on Heal)
        pick = {"auto": "auto", "heal": "heal", "fill": "fill" if i in chose_heal else "auto"}
        row["refused"] = {m: refused[k].get(i + 1) for m, k in pick.items()}
        for m, k in pick.items():
            if (i + 1) in refused[k]:
                continue
            row["m"][m] = measure(res[k], comp, gt, it.H, allowed, lp, box)
        row["before"] = measure(comp, comp, gt, it.H, allowed, lp, box)
        save_crops(ctx.out / "crops" / it.id, box, it.H, gt=gt, comp=comp, **{m: res[k] for m, k in pick.items() if (i + 1) not in refused[k]})
        rows.append(row)
    return rows


def part_classes(ctx: Ctx, ids: list[str], large: set[str]) -> None:
    out = ctx.out / "classes.jsonl"
    done = done_photos(out)
    objects = []
    with open(HERE / "or19-objects.tsv") as f:
        for l in f:
            if not l.startswith("#"):
                objects.append(tuple(l.split()))
    images = ctx.testdata / "removal-bench"
    for pid in ids:
        if pid in done:
            continue
        t0 = time.perf_counter()
        x, cm, fm = ctx.linear(pid)
        _, gt = ctx.render_clean(pid, x, cm, fm)
        rows = run_group(ctx, pid, x, cm, fm, C.class_items(x, pid, objects, images, CLASSES_A), gt, "a")
        if pid in large:
            rows += run_group(ctx, pid, x, cm, fm, C.class_items(x, pid, objects, images, ["large"]), gt, "b")
        with open(out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        shutil.rmtree(ctx.work / pid, ignore_errors=True)
        print(pid, len(rows), f"{time.perf_counter() - t0:.0f}s", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["classes", "dust", "skin", "sheets", "thin", "refused"])
    ap.add_argument("--ym", default="target/release/ym")
    ap.add_argument("--data", default="data")
    ap.add_argument("--testdata", default="testdata")
    ap.add_argument("--out", required=True)
    ap.add_argument("--photos", default="")
    ap.add_argument("--large", default="")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    ctx = Ctx(a)
    ids = [s for s in a.photos.split(",") if s]
    if a.part == "classes":
        part_classes(ctx, ids, {s for s in a.large.split(",") if s})
    else:
        import or19_parts as P

        getattr(P, f"part_{a.part}")(ctx, ids)
    return 0


if __name__ == "__main__":
    sys.exit(main())
