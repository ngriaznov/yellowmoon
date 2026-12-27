"""Dark discs of OR-19: two holes near each other (or a hole at the photo's edge) on a smooth gradient with no marks at all.

    python3 -I tools/eval/removal/or19_near.py --ym <ym> --out <dir>

Recipes only: the gradient is computed from a fixed seed, so a fixed build is given exactly the same set. Every case is
rendered on Heal and on Fill; the numbers are the difference from the unmarked gradient inside each hole, in 8-bit codes.
Writes `<dir>/near/near.jsonl`, the settings of every case and a strip of the crops.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

import or19_common as O

W, H = 3000, 2000
L = max(W, H)
RADIUS_PX = 7
SEED = 1
#: The colour matrices of `ym`'s own linear DNG (AWG4 to XYZ), rounded.
COLOR_MATRIX = [1.5092155, -0.2505973, -0.1688115, -0.4915455, 1.3612455, 0.1430000, -0.0017, 0.0042, 0.9057]


def gradient() -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = (0.12 + 0.12 * xx / W + 0.05 * yy / H)[..., None] * np.array([0.8, 0.95, 1.2], np.float32)
    return base + np.random.default_rng(SEED).normal(0, 0.002, base.shape).astype(np.float32)


def spot(rid: int, at: tuple[int, int], method: str) -> dict:
    return O.spot_removal(rid, ((at[0] + 0.5) / W, (at[1] + 0.5) / H), RADIUS_PX / L, method)


def dabs(rid: int, ats: list[tuple[int, int]], method: str) -> dict:
    strokes = [{"size": round(2 * RADIUS_PX / L, 6), "hardness": 1.0, "erase": False, "points": [[(x + 0.5) / W, (y + 0.5) / H]]} for x, y in ats]
    return O.brush_removal(rid, strokes, method)


def two_nodes(first: dict, second: dict) -> dict:
    link = lambda a, b: {"from": {"node": a, "port": "picture"}, "to": {"node": b, "port": "picture"}}
    node = lambda n, r: {"id": n, "kind": "removal", "name": f"Object Removal {n}", "pos": [n - 1, 0], "removals": [r]}
    return {"nodes": {"items": [node(2, first), node(3, second)], "links": [link("input", 1), link(1, 2), link(2, 3), link(3, "output")]}}


def cases() -> list[tuple[str, object, list[tuple[int, int]], int | None]]:
    """`(name, settings of a method, the holes' centres, distance in px)`."""
    c = (1500, 1000)
    one = lambda at: (lambda m: O.node_settings([spot(1, at, m)]))
    out = [("control", one(c), [c], None)]
    for d in (8, 14, 20, 35, 60):
        b = (c[0] + d, c[1])
        name = {8: "two-spots-overlap", 14: "two-spots-touch"}.get(d, "two-spots")
        out.append((name, (lambda b: lambda m: O.node_settings([spot(1, c, m), spot(2, b, m)]))(b), [c, b], d))
    for d in (20, 35):
        b = (c[0] + d, c[1])
        out.append(("one-brush-two-strokes", (lambda b: lambda m: O.node_settings([dabs(1, [c, b], m)]))(b), [c, b], d))
        out.append(("two-nodes", (lambda b: lambda m: two_nodes(spot(1, c, m), spot(2, b, m)))(b), [c, b], d))
    for name, at in (("edge-crosses", (3, 1000)), ("edge-touches", (RADIUS_PX, 1000)), ("corner", (3, 3))):
        out.append((name, one(at), [at], None))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    ym = O.Ym(Path(a.ym).resolve(), Path(a.data).resolve(), threads=a.threads)
    out = Path(a.out) / "near"
    out.mkdir(parents=True, exist_ok=True)
    dng = out / "gradient.dng"
    O.write_linear_dng(dng, gradient(), COLOR_MATRIX, COLOR_MATRIX)
    clean = O.read_tiff16(ym.render(dng, out / "r", "tiff")[0]).astype(float)
    yy, xx = np.ogrid[0:H, 0:W]
    rows, strips = [], {}
    for name, settings, holes, dist in cases():
        for method in ("heal", "fill"):
            s = settings(method)
            tag = f"{name}-{dist}-{method}"
            (out / f"{tag}.json").write_text(json.dumps(s))
            got = O.read_tiff16(ym.render(dng, out / "r", "tiff", s)[0])
            diff = (got.astype(float) - clean) / 257.0
            row = {"case": name, "method": method, "dist_px": dist, "dist_over_L": None if dist is None else round(dist / L, 4), "holes": []}
            for x, y in holes:
                inside = np.hypot(yy - y, xx - x) <= RADIUS_PX - 1
                d = diff[inside]
                row["holes"].append({"at": [x, y], "mean": round(float(d.mean()), 2), "mean_abs": round(float(np.abs(d).mean()), 2), "max_abs": round(float(np.abs(d).max()), 1)})
            rows.append(row)
            x, y = holes[0]
            y0, x0 = min(max(0, y - 40), H - 80), min(max(0, x - 40), W - 140)
            strips.setdefault(method, []).append((f"{name} {dist or ''}", O.to8(got[y0 : y0 + 80, x0 : x0 + 140])))
            print(tag, [(h["mean"], h["max_abs"]) for h in row["holes"]], flush=True)
    (out / "near.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    n = len(strips["heal"])
    sheet = Image.new("RGB", (2 * 560, n * 320), "white")
    for col, method in enumerate(("heal", "fill")):
        for i, (label, crop) in enumerate(strips[method]):
            sheet.paste(Image.fromarray(crop).resize((560, 320), Image.NEAREST), (col * 560, i * 320))
            ImageDraw.Draw(sheet).text((col * 560 + 4, i * 320 + 4), f"{method} {label}", fill=(255, 255, 0))
    sheet.save(out / "near.png")
    dng.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
