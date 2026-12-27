"""The speed of one removal through `ym render` (docs/37 section 10): the wall and CPU seconds of a full export with the node
minus the same export without it, on the raw itself, median of three.

    python3 -I tools/eval/removal/or19_speed.py --ym <ym> --out <dir>

Writes `<dir>/speed/speed.jsonl` and the crops before and after of the last repeat (also the check that a result seen through
the harness's linear DNG looks the same on the raw). Linux numbers are no claim about a Mac.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import or19_common as O

#: `(name, method, radius as a fraction of the long edge)`.
CASES = [("spot heal", "auto", 0.002), ("larger heal", "heal", 0.0075), ("fill", "auto", 0.02)]
CENTER = (0.5, 0.75)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--testdata", default="testdata")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--photos", default="s3151,s6235")
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args(argv)
    ym = O.Ym(Path(a.ym).resolve(), Path(a.data).resolve(), threads=a.threads)
    out = Path(a.out) / "speed"
    out.mkdir(parents=True, exist_ok=True)
    photos = O.photos()
    rows = []
    for pid in a.photos.split(","):
        raw = O.fetch(photos[pid], Path(a.testdata))
        base: list[tuple[float, float]] = []
        runs: dict[str, list[tuple[float, float]]] = {name: [] for name, _, _ in CASES}
        pictures: dict[str, np.ndarray] = {}
        for _ in range(a.repeats):  # interleaved, so that a change of load falls on every case alike
            for name, method, radius in [("none", None, None), *CASES]:
                settings = None if method is None else O.node_settings([O.spot_removal(1, CENTER, radius, method)])
                f, wall, cpu = ym.render(raw, out / "r", "tiff", settings)
                (base if method is None else runs[name]).append((wall, cpu))
                pictures[name] = O.read_tiff16(f)
        h, w = pictures["none"].shape[:2]
        x, y = int(CENTER[0] * w), int(CENTER[1] * h)
        half = int(0.04 * max(h, w))
        crop = lambda im: Image.fromarray(O.to8(im[y - half : y + half, x - half : x + half]))
        for name, method, radius in CASES:
            med = lambda v, i: float(np.median([t[i] for t in v]))
            rows.append({
                "photo": pid, "shape": [h, w], "case": name, "method": method, "radius_over_L": radius,
                "wall_s": round(med(runs[name], 0) - med(base, 0), 2), "cpu_s": round(med(runs[name], 1) - med(base, 1), 2),
                "base_wall_s": round(med(base, 0), 2), "base_cpu_s": round(med(base, 1), 2),
                "walls": [round(t[0], 2) for t in runs[name]], "base_walls": [round(t[0], 2) for t in base],
                "threads": a.threads, "load": [round(v, 2) for v in os.getloadavg()],
            })
            print(json.dumps(rows[-1]), flush=True)
            pair = Image.new("RGB", (4 * half + 12, 2 * half), "white")
            pair.paste(crop(pictures["none"]), (0, 0))
            pair.paste(crop(pictures[name]), (2 * half + 12, 0))
            pair.save(out / f"{pid}-{name.replace(' ', '-')}.png")
        (out / "speed.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for f in (out / "r").glob("*"):
        f.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
