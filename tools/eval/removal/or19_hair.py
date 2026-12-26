"""The refused hair of OR-19: a stray hair that Heal fills on its own is refused when a second removal is in the node.

    python3 -I tools/eval/removal/or19_hair.py --ym <ym> --out <dir> [--faces f1,f3]

The composite and every recipe come from `or19-skin.json` and the fixed seed, so a fixed build can be given exactly the same
set. Cases: the hair alone; the hair with each other mark's removal; the hair with the blocking spot moved away; with a
hand-set source; and the hair marked as two or three removals. One line a case in `<dir>/hair.jsonl`, the settings files
beside it, and the face crop of every render that was made.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import or19_common as O
import or19_composites as C
import or19_parts as P
import or19_run as R

#: Where the hand-set source of case b lies from the hair, in pixels: further than the search radius of both faces.
HAND_OFFSET_PX = {"f1": (0, 130), "f3": (0, -130)}
#: How far the blocking spot is moved for case a, in pixels (well outside the hair's search window).
MOVED_PX = 500


def removals_of(x, face: dict, pid: str, tips: bool):
    h, w = x.shape[:2]
    L = max(h, w)
    fw = face["face_width"] * (face["crop"][2] - face["crop"][0]) * w
    items = [C.skin_item(x, f"{pid}-{face['id']}", k, P.frame_point(face, at), fw) for k, at in face["marks"].items()]
    return items, {it.cls: r for it, r in zip(items, P.skin_removals(items, (h, w), tips))}


def split(it: C.Item, parts: int, shape, tips: bool) -> list[list[dict]]:
    """The hair's mark cut into `parts` along its longer side, each part's strokes."""
    ys, xs = np.nonzero(it.mark)
    along = xs if np.ptp(xs) >= np.ptp(ys) else ys
    edges = np.linspace(along.min(), along.max() + 1, parts + 1)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = np.zeros_like(it.mark)
        keep = (along >= a) & (along < b)
        m[ys[keep], xs[keep]] = True
        out.append(O.strokes_from_mask(m, shape, (it.y0, it.x0), max(shape), tips)[0])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--testdata", default="testdata")
    ap.add_argument("--out", required=True)
    ap.add_argument("--faces", default="f1,f3")
    ap.add_argument("--photos", default="")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tips", action="store_true", help="paint the tips too (the recipe without it is the one that found the refusal)")
    a = ap.parse_args(argv)
    ctx = R.Ctx(a)
    out = ctx.out / ("hair-tips" if a.tips else "hair")
    out.mkdir(exist_ok=True)
    faces = {f["id"]: f for f in json.loads((P.HERE / "or19-skin.json").read_text())["faces"]}
    for fid in a.faces.split(","):
        face, pid = faces[fid], faces[fid]["photo"]
        x, cm, fm = ctx.linear(pid)
        h, w = x.shape[:2]
        L = max(h, w)
        items, rm = removals_of(x, face, pid, a.tips)
        hair = next(i for i in items if i.cls == "hair")
        dng = out / f"{fid}.dng"
        O.write_linear_dng(dng, C.composite(x, items), cm, fm)
        hair_rm = dict(rm["hair"], id=1, method="heal")
        t = O.thickness(hair.mark)

        def case(name: str, removals: list[dict]) -> bool:
            s = O.node_settings(removals)
            (out / f"{fid}-{name}.json").write_text(json.dumps(s))
            row = {"face": fid, "case": name, "frame": [w, h], "hair_t_px": t, "made": True, "message": None}
            try:
                f, _, _ = ctx.ym.render(dng, out / "r", "tiff", s)
                y0, y1, x0, x1 = P.frame_box(face, [0, 0, 1, 1], (h, w))
                Image.fromarray(O.to8(O.read_tiff16(f)[y0:y1, x0:x1])).save(out / f"{fid}-{name}.png")
            except O.YmError as e:
                m = re.search(r"Removal \d+ can't be made\. [^.]*\.", str(e))
                if not m:
                    raise
                row["made"], row["message"] = False, m.group(0)
            with open(out / "hair.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(fid, name, "made" if row["made"] else row["message"], flush=True)
            return row["made"]

        case("alone", [hair_rm])
        blocking = [k for k in rm if k != "hair" and not case(f"with-{k}", [hair_rm, dict(rm[k], id=2, method="heal")])]
        for k in blocking:
            other = dict(rm[k], id=2, method="heal")
            if other["select"]["kind"] == "spot":
                cx, cy = other["select"]["center"]
                moved = dict(other, select=dict(other["select"], center=[cx, round(min(0.98, cy + MOVED_PX / h), 6)]))
                case(f"with-{k}-moved", [hair_rm, moved])
            dx, dy = HAND_OFFSET_PX[fid]
            case(f"with-{k}-hand", [dict(hair_rm, source={"mode": "offset", "offset": [dx / L, dy / L]}), other])
            for parts in (2, 3):
                pieces = [O.brush_removal(10 + n, s, "heal") for n, s in enumerate(split(hair, parts, (h, w), a.tips))]
                case(f"with-{k}-in-{parts}", pieces + [other])
                case(f"alone-in-{parts}", pieces)
        dng.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
