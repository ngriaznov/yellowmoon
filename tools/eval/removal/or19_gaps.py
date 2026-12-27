"""How near each evaluated hole is to another removal's hole and to the photo's edge (both as fractions of the long edge), so
that the report can keep the two known defects of the built node out of the numbers of the method itself.

    python3 -I tools/eval/removal/or19_gaps.py --ym <ym> --out <dir>

The holes are made again from the same seeds as the run (nothing is rendered). Writes `<dir>/gaps.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))

import or19_common as O
import or19_composites as C
import or19_parts as P
import or19_run as R

HERE = Path(__file__).resolve().parent


def gaps(holes: list[np.ndarray]) -> list[float | None]:
    """For each hole (points `(n, 2)`), the smallest distance to a pixel of another, in pixels."""
    trees = [cKDTree(h) for h in holes]
    return [min((float(trees[j].query(h, k=1)[0].min()) for j in range(len(holes)) if j != i), default=None) for i, h in enumerate(holes)]


def record(out: dict, names: list[str], masks: list[np.ndarray]) -> None:
    pts = [np.argwhere(m) for m in masks]
    h, w = masks[0].shape
    L = max(h, w)
    for name, p, g in zip(names, pts, gaps(pts)):
        edge = float(min(p[:, 0].min(), p[:, 1].min(), h - 1 - p[:, 0].max(), w - 1 - p[:, 1].max()))
        out[name] = {"gap": None if g is None else g / L, "edge": edge / L}


def disc_mask(shape, cy, cx, r) -> np.ndarray:
    yy, xx = np.ogrid[0 : shape[0], 0 : shape[1]]
    return np.hypot(yy - cy, xx - cx) <= r


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ym", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--testdata", default="testdata")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    ctx = R.Ctx(a)
    path = ctx.out / "gaps.json"
    out: dict = json.loads(path.read_text()) if path.exists() else {}
    objects = [tuple(l.split()) for l in (HERE / "or19-objects.tsv").read_text().splitlines() if not l.startswith("#")]
    faces = json.loads((HERE / "or19-skin.json").read_text())["faces"]
    classes = R.load(ctx.out / "classes.jsonl")
    skin = R.load(ctx.out / "skin.jsonl")
    dust = R.load(ctx.out / "dust.jsonl")
    for pid in dict.fromkeys(r["photo"] for r in [*classes, *skin, *dust]):
        todo = [r for r in [*classes, *skin, *dust] if r["photo"] == pid and r["item"] not in out]
        if not todo:
            continue
        x, _, _ = ctx.linear(pid)
        h, w = x.shape[:2]
        if any(r in classes for r in todo):
            for group in (R.CLASSES_A, ["large"]):
                if not any(r["photo"] == pid and (r["cls"] == "large") == (group == ["large"]) for r in classes):
                    continue
                items = C.class_items(x, pid, objects, ctx.testdata / "removal-bench", group)
                record(out, [i.id for i in items], [i.H for i in items])
        for face in faces:
            if any(r.get("face") == face["id"] for r in todo):
                fw = face["face_width"] * (face["crop"][2] - face["crop"][0]) * w
                items = [C.skin_item(x, f"{pid}-{face['id']}", k, P.frame_point(face, at), fw) for k, at in face["marks"].items()]
                P.skin_removals(items, (h, w))
                record(out, [i.id for i in items], [i.H for i in items])
        if any(r in dust for r in todo):
            p = ctx.photos[pid]
            items = P.dust_of(x, pid, p.kind, p.camera, 12)
            record(out, [f"{pid}-dust{i}" for i in range(len(items))], [disc_mask((h, w), it["cy"], it["cx"], it["radius"] * max(h, w)) for it in items])
        path.write_text(json.dumps(out))
        for f in (ctx.out / "x").glob(f"{pid}.*"):  # the caches are large and can be made again
            f.unlink()
        print(pid, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
