"""OR-F11: thin lines (wires, scratches, hairs), Heal against Fill, on real raws. Local evaluation; nothing ships.

    python3 -I tools/eval/removal/or19_lines.py places --ym <ym> --out <dir>    # where the lines go, to be looked at
    python3 -I tools/eval/removal/or19_lines.py run    --ym <ym> --out <dir>    # lines.jsonl and crops
    python3 -I tools/eval/removal/or19_lines.py time   --ym <ym> --out <dir>    # CPU time per removal, three times
    python3 -I tools/eval/removal/or19_lines.py report --out <dir>              # paired tables and contact sheets

A line is pasted into the linear picture (soft-edged, dark or light, straight or slightly curved), marked with a Brush a
little wider than it, and removed by Heal, Fill and Auto; the picture without the line is the ground truth. Places come
from the seed and the local statistics of the picture (skin: the hand-picked skin points of `or19-skin.json`); a place the
eye finds to be something else is listed in `REJECT` and the next seeded draw takes it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))

import or19_common as O
import or19_composites as C
import or19_run as R

HERE = Path(__file__).resolve().parent
Y = np.array([0.2126, 0.7152, 0.0722])

#: Line width (full width at half maximum before the lens blur) as a fraction of the long edge.
WIDTHS = (0.0006, 0.0012, 0.0022, 0.0035)
#: The photos of each kind of surround, chosen by looking at the photos.
PLAN = {
    "clear_sky": ("s3837", "gfx50s", "xs20", "s3590"),
    "cloudy_sky": ("s3151", "s7035", "xt5", "ka2987", "x20"),
    "bokeh": ("ka0324", "ka4859", "ka1732", "xt3"),
    "skin": ("ka0324", "ka4859", "ka1732", "ka0312", "ka4233"),
    "sky_to_busy": ("s3837", "s1536", "xt5", "s7035", "gfx50s"),
}
#: Places the eye rejected: `photo/region/slot` -> the number of seeded places to pass over.
REJECT: dict[str, int] = {}
#: Lines the eye found on something else than the kind they were drawn for: kept, under the right name.
RELABEL = {"ka0324-bokeh-1": "plain_thing", "ka0324-bokeh-2": "plain_thing", "xt3-bokeh-1": "plain_thing", "xt3-bokeh-2": "plain_thing"}
#: The kinds of surround of the report.
REGIONS = ("clear_sky", "cloudy_sky", "bokeh", "plain_thing", "skin", "sky_to_busy")
#: Auto is today's Heal for every line here; it is rendered on these photos only, to check that.
AUTO_PHOTOS = ("s3837", "gfx50s", "s7035", "ka0324")
SIDE = 320


def lines_per_cell(region: str) -> int:
    return 8 if region.endswith("_sky") else 4


# ---------------------------------------------------------------------------------------------------------------
# Places
# ---------------------------------------------------------------------------------------------------------------


def maps(gray: np.ndarray) -> np.ndarray:
    """The local structure of a reduced grey picture: the mean absolute band between 1 and 8 px, over a window."""
    band = np.abs(ndi.gaussian_filter(gray, 1.0) - ndi.gaussian_filter(gray, 8.0))
    return ndi.uniform_filter(band, 15)


def polyline(start, angle: float, length: float, bend: float, n: int = 17) -> list[tuple[float, float]]:
    """Points `(x, y)` of a line from `start`, bowed sideways by `bend * length` at its middle."""
    ca, sa = math.cos(angle), math.sin(angle)
    out = []
    for s in np.linspace(0.0, 1.0, n):
        b = bend * length * 4 * s * (1 - s)
        out.append((start[0] + length * s * ca - b * sa, start[1] + length * s * sa + b * ca))
    return out


def dense(points, step: float = 1.0) -> np.ndarray:
    """The polyline resampled every `step` px, `(N, 2)` as `(x, y)`."""
    p = np.asarray(points, float)
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.arange(0.0, d[-1], step)
    return np.stack([np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])], axis=1)


def along(mask: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """`mask` at the points, `False` outside the frame."""
    x, y = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
    ok = (x >= 3) & (y >= 3) & (x < mask.shape[1] - 3) & (y < mask.shape[0] - 3)
    out = np.zeros(len(pts), bool)
    out[ok] = mask[y[ok], x[ok]]
    return out


def smooth_mask(gray: np.ndarray, region: str) -> tuple[np.ndarray, np.ndarray]:
    """Where a line of this kind of surround may go, and the busy places (for a line that runs into them)."""
    s = maps(gray)
    h = gray.shape[0]
    upper = np.zeros(gray.shape, bool)
    upper[: int(0.55 * h)] = True
    lit = (gray > 0.12) & (gray < 0.99)
    busy = s > np.percentile(s, 75)
    if region in ("clear_sky", "cloudy_sky", "sky_to_busy"):
        base = upper & lit
        limit = max(2.0 * np.percentile(s[base], 10), np.percentile(s[base], 30)) if base.any() else 0.0
        return base & (s <= min(limit, 0.02)), busy
    if region == "skin":  # the hand-picked points place it; only hair, eyes and the frame's darks are kept out
        return lit & (s <= np.percentile(s[lit], 80)), busy
    return lit & (s <= np.percentile(s[lit], 45)), busy


def skin_points(pid: str, shape: tuple[int, int]) -> tuple[list, list]:
    """The hand-picked skin points `(x, y)` of this photo's faces and the boxes of eyes, brows and lips."""
    h, w = shape
    points, boxes = [], []
    for face in json.loads((HERE / "or19-skin.json").read_text())["faces"]:
        if face["photo"] != pid:
            continue
        x0, y0, x1, y1 = face["crop"]
        at = lambda u, v: ((x0 + u * (x1 - x0)) * w, (y0 + v * (y1 - y0)) * h)
        points += [at(*p) for p in face["marks"].values()]
        for k in ("eyes", "brows", "lips"):
            boxes += [(*at(b[0], b[1]), *at(b[2], b[3])) for b in face[k]]
    return points, boxes


def place(gray: np.ndarray, pid: str, region: str, count: int, reject: dict | None = None) -> list[dict]:
    """`count` lines on a reduced grey picture, a pure function of the picture, the photo id and the seed. Coordinates and
    lengths are fractions of the frame's long edge `L`."""
    reject = REJECT if reject is None else reject
    h, w = gray.shape
    L = max(h, w)
    ok, busy = smooth_mask(gray, region)
    taken = np.zeros(gray.shape, bool)
    skin = skin_points(pid, (h, w)) if region == "skin" else ([], [])
    for x0, y0, x1, y1 in skin[1]:
        ok[max(0, int(y0) - 4) : int(y1) + 4, max(0, int(x0) - 4) : int(x1) + 4] = False
    ys, xs = np.nonzero(ok)
    out: list[dict] = []
    for slot in range(count):
        width = WIDTHS[slot % len(WIDTHS)]
        light = (slot // len(WIDTHS) + slot) % 2 == 1
        curved = (slot // 2) % 2 == 1
        rng = C.rng_of("or-f11", C.SEED, pid, region, slot)
        skip = reject.get(f"{pid}/{region}/{slot}", 0)
        longest = 0.10 if region == "skin" else 0.30
        shortest = 0.04 if region == "skin" else 0.05
        line = None
        for attempt in range(4000):
            # a long line is tried first; every 400 misses the longest allowed gets shorter
            top = max(shortest * 1.2, longest * 0.8 ** (attempt // 400))
            length = math.exp(rng.uniform(math.log(shortest), math.log(top))) * L
            bend = float(rng.uniform(0.03, 0.08) * rng.choice([-1, 1])) if curved else 0.0
            level = region.endswith("_sky")
            angle = float(rng.uniform(-0.6, 0.6)) if level else float(rng.uniform(0, math.pi))
            if region == "skin":
                if not skin[0]:
                    break
                c = skin[0][int(rng.integers(len(skin[0])))]
                c = (c[0] + rng.uniform(-0.01, 0.01) * L, c[1] + rng.uniform(-0.01, 0.01) * L)
                length = float(rng.uniform(shortest, max(shortest * 1.05, top))) * L
                start = (c[0] - length / 2 * math.cos(angle), c[1] - length / 2 * math.sin(angle))
            else:
                if not len(ys):
                    break
                i = int(rng.integers(len(ys)))
                if region == "sky_to_busy":
                    angle = float(rng.uniform(0.15, math.pi - 0.15))  # downwards
                    start = (float(xs[i]), float(ys[i]))
                else:
                    start = (xs[i] - length / 2 * math.cos(angle), ys[i] - length / 2 * math.sin(angle))
            pts = polyline(start, angle, length, bend)
            d = dense(pts)
            x, y = d[:, 0], d[:, 1]
            if x.min() < 0.01 * L or y.min() < 0.01 * L or x.max() > w - 0.01 * L or y.max() > h - 0.01 * L:
                continue
            if along(taken, d).any():
                continue
            if region == "sky_to_busy":
                a, b = along(ok, d), along(busy, d)
                n = len(d)
                good = a[: int(0.35 * n)].mean() > 0.95 and b[int(0.7 * n) :].mean() > 0.6
            elif region == "skin":
                good = along(ok, d).mean() > (0.8 if attempt < 2000 else 0.6)
            else:
                good = along(ok, d).mean() > 0.98
            if not good:
                continue
            if skip:
                skip -= 1
                continue
            line = {"photo": pid, "region": region, "item": f"{pid}-{region}-{slot}", "width": width, "light": bool(light), "curved": curved,
                    "points": [[float(p[0] / L), float(p[1] / L)] for p in pts], "length": float(length / L)}
            img = Image.new("L", (w, h), 0)
            ImageDraw.Draw(img).line([tuple(p) for p in pts], fill=255, width=int(0.025 * L))
            taken |= np.asarray(img) > 0
            break
        if line:
            out.append(line)
    return out


# ---------------------------------------------------------------------------------------------------------------
# The pasted line and its brush
# ---------------------------------------------------------------------------------------------------------------


def brush_px(width_px: float) -> float:
    """The brush's diameter for a line: a little wider than it, as a person paints it."""
    return max(6.0, 1.35 * width_px + 4.0)


def pixels(line: dict, L: int) -> np.ndarray:
    return dense([(p[0] * L, p[1] * L) for p in line["points"]], 0.5)


def near(line: dict, shape: tuple[int, int], reach: float):
    """The pixels of the frame within `reach` px of the line: `(ys, xs, distance, position along the line in px)`."""
    h, w = shape
    d = pixels(line, max(h, w))
    pad = int(reach) + 3
    x0, y0 = max(0, int(d[:, 0].min()) - pad), max(0, int(d[:, 1].min()) - pad)
    x1, y1 = min(w, int(d[:, 0].max()) + pad), min(h, int(d[:, 1].max()) + pad)
    on = np.ones((y1 - y0, x1 - x0), bool)
    on[np.clip(np.round(d[:, 1]).astype(int) - y0, 0, y1 - y0 - 1), np.clip(np.round(d[:, 0]).astype(int) - x0, 0, x1 - x0 - 1)] = False
    ys, xs = np.nonzero(ndi.distance_transform_edt(on) <= reach + 1.5)
    ys, xs = ys + y0, xs + x0
    dist, i = cKDTree(d).query(np.stack([xs, ys], axis=1).astype(float), workers=1)
    keep = dist <= reach
    return ys[keep], xs[keep], dist[keep], i[keep] * 0.5


def paste(x: np.ndarray, line: dict) -> dict:
    """Pastes the line into the linear picture in place: a soft-edged stroke of one tone, darker or lighter than what is
    behind it. Returns its width in px and its contrast in stops."""
    h, w = x.shape[:2]
    L = max(h, w)
    width = line["width"] * L
    sigma = 0.7 * max(1.0, L / 6000.0)
    ys, xs, dist, _ = near(line, (h, w), width / 2 + 4 * sigma + 2)
    y0, x0 = ys.min(), xs.min()
    cov = np.zeros((ys.max() - y0 + 1, xs.max() - x0 + 1), np.float32)
    cov[ys - y0, xs - x0] = np.clip(width / 2 + 0.5 - dist, 0.0, min(1.0, width))
    cov = ndi.gaussian_filter(cov, sigma)
    a = cov[ys - y0, xs - x0][:, None]
    old = x[ys, xs].astype(np.float32)
    behind = float(np.median(old @ Y.astype(np.float32)))
    light = line["light"]
    if light and min(2.5 * behind + 0.03 * C.EXPOSE, 1.1 * C.EXPOSE) < 1.4 * behind:
        light = False  # nothing lighter than a white sky can be seen
    tone = min(2.5 * behind + 0.03 * C.EXPOSE, 1.1 * C.EXPOSE) if light else 0.15 * behind
    rng = C.rng_of("or-f11-tone", C.SEED, line["item"])
    colour = tone * (1 + 0.05 * rng.standard_normal((len(ys), 1))).astype(np.float32)
    x[ys, xs] = old * (1 - a) + colour * a
    return {"width_px": width, "contrast": math.log2((tone + 1e-5) / (behind + 1e-5)), "light_used": light}


def brush_of(line: dict, shape: tuple[int, int], rid: int, method: str = "auto") -> tuple[dict, list]:
    h, w = shape
    L = max(h, w)
    size = max(0.001, brush_px(line["width"] * L) / L)
    points = [[round((p[0] * L + 0.5) / w, 6), round((p[1] * L + 0.5) / h, 6)] for p in line["points"]]
    strokes = [{"size": round(size, 6), "hardness": 1.0, "erase": False, "points": points}]
    return O.brush_removal(rid, strokes, method), strokes


def hole_of(line: dict, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """The pixels the brush paints, as `(ys, xs)`."""
    L = max(shape)
    r = max(0.5, brush_px(line["width"] * L) / 2.0 - 0.5)
    ys, xs, _, _ = near(line, shape, r)
    return ys, xs


# ---------------------------------------------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------------------------------------------


def luma(a16: np.ndarray) -> np.ndarray:
    v = a16.astype(np.float64) / 65535.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4) @ Y


def section_means(value: np.ndarray, section: np.ndarray, n: int) -> np.ndarray:
    total, count = np.bincount(section, value, n), np.bincount(section, minlength=n)
    return np.where(count >= 8, total / np.maximum(count, 1), np.nan)


class Band:
    """The centre of a line and the untouched picture at its two sides, cut into sections along the line."""

    def __init__(self, line: dict, shape: tuple[int, int], other: np.ndarray):
        L = max(shape)
        width = line["width"] * L
        bp = brush_px(width)
        outer = bp / 2 + min(0.005 * L, bp / 2) * 0.3 + 3  # past the hole and its edge ramp (Edge 30)
        ys, xs, dist, s = near(line, shape, outer + max(8.0, bp))
        d = pixels(line, L)
        i = np.clip((s * 2).astype(int), 0, len(d) - 1)
        j = np.clip(i + 4, 0, len(d) - 1)
        k = np.clip(i - 4, 0, len(d) - 1)
        side = np.sign((d[j, 0] - d[k, 0]) * (ys - d[i, 1]) - (d[j, 1] - d[k, 1]) * (xs - d[i, 0]))
        section = (s / max(48.0, 6 * bp)).astype(int)
        self.n = int(section.max()) + 1
        free = (dist >= outer) & ~other[ys, xs]
        self.ys, self.xs, self.section = ys, xs, section
        self.masks = {"centre": dist <= width / 2 + 1, "left": free & (side < 0), "right": free & (side > 0)}

    def of(self, a16: np.ndarray) -> dict[str, np.ndarray]:
        y = luma(a16[self.ys, self.xs])
        return {k: section_means(y[m], self.section[m], self.n) for k, m in self.masks.items()}


def ghost(res: dict, gt: dict) -> dict:
    """The line that is still seen: per section, the centre against the mean of the two sides, in stops, less the same of
    the true picture. `signed` is the mean over the sections, `abs` the mean size."""
    stops = lambda m: np.log2((m["centre"] + 1e-4) / (np.nanmean(np.stack([m["left"], m["right"]]), axis=0) + 1e-4))
    with np.errstate(invalid="ignore"):
        d = stops(res) - stops(gt)
    d = d[np.isfinite(d)]
    if not len(d):
        return {"signed": float("nan"), "abs": float("nan")}
    return {"signed": float(d.mean()), "abs": float(np.abs(d).mean())}


def ring_stats(band: Band, comp16: np.ndarray) -> dict:
    """What a rule could see round the piece, from the picture with the line and only outside the hole."""
    a = comp16
    free = band.masks["left"] | band.masks["right"]
    ys, xs = band.ys[free], band.xs[free]
    g = np.log2(luma(a[ys, xs]) + 1e-4)
    around = np.mean([np.log2(luma(a[np.clip(ys + dy, 0, a.shape[0] - 1), np.clip(xs + dx, 0, a.shape[1] - 1)]) + 1e-4)
                      for dy, dx in ((-2, 0), (2, 0), (0, -2), (0, 2))], axis=0)
    fine = np.abs(g - around)
    sec = band.section[free]
    m = band.of(a)
    with np.errstate(invalid="ignore", divide="ignore"):
        across = np.abs(np.log2((m["left"] + 1e-4) / (m["right"] + 1e-4)))
    spread = [np.std(g[sec == i]) for i in range(band.n) if (sec == i).sum() >= 16]
    return {"fine": float(np.median(fine)), "spread": float(np.median(spread)) if spread else 0.0,
            "spread_hi": float(np.percentile(spread, 90)) if spread else 0.0,
            "across": float(np.nanmedian(across)) if np.isfinite(across).any() else 0.0}


def windows(line: dict, shape: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    """Up to four windows of `SIDE` px centred on points of the line, in order along it."""
    h, w = shape
    d = pixels(line, max(h, w))
    k = int(np.clip(round(len(d) * 0.5 / SIDE), 1, 4))
    out = []
    for i in range(k):
        cx, cy = d[int((i + 0.5) / k * len(d))]
        y0 = int(np.clip(cy - SIDE / 2, 0, h - SIDE))
        x0 = int(np.clip(cx - SIDE / 2, 0, w - SIDE))
        out.append((y0, y0 + SIDE, x0, x0 + SIDE))
    return out


def measure_line(res16, comp16, gt16, H, hole: np.ndarray, allowed: np.ndarray, lp, boxes) -> dict:
    """`rm_metrics` in windows along the line, and the numbers of the whole hole."""
    from skimage.color import deltaE_ciede2000, rgb2lab

    res = res16
    rows = []
    for y0, y1, x0, x1 in boxes:
        box = (y0, y1, x0, x1)
        rows.append(R.measure(res, comp16, gt16, hole, allowed, lp, box))
    keys = ("hole_lpips", "rim_lpips", "rim_de00", "seam_ratio", "tex_ratio")
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out["rim_err"] = float(np.mean([abs(r["rim_log2_err"]) for r in rows]))
    ys, xs = H
    lab = lambda a: rgb2lab(O.to8(a[ys, xs])[None] / 255.0)
    out["hole_de00"] = float(deltaE_ciede2000(lab(res), lab(gt16)).mean())
    a, g = luma(res[ys, xs]), luma(gt16[ys, xs])
    out["level"] = float(np.mean(np.log2((a + 1e-4) / (g + 1e-4))))

    def hp(img16):
        v = []
        for y0, y1, x0, x1 in boxes:
            y = luma(img16[y0:y1, x0:x1])
            v.append((y - ndi.uniform_filter(y, 7))[hole[y0:y1, x0:x1]])
        return np.concatenate(v)

    out["var"] = float(np.var(hp(res)) / (np.var(hp(gt16)) + 1e-12))
    out["blot"] = blot(res, gt16, ys, xs)
    return out


def blot(res16, gt16, ys, xs) -> float:
    """The worst local tone error of the hole, which the means over a long line hide: the 99.5th percentile of the size of
    the difference in stops, averaged over 9 px of the hole."""
    y0, x0 = ys.min(), xs.min()
    d = np.zeros((ys.max() - y0 + 1, xs.max() - x0 + 1), np.float32)
    n = np.zeros_like(d)
    d[ys - y0, xs - x0] = np.log2((luma(res16[ys, xs]) + 1e-4) / (luma(gt16[ys, xs]) + 1e-4))
    n[ys - y0, xs - x0] = 1
    mean = ndi.uniform_filter(d, 9) / np.maximum(ndi.uniform_filter(n, 9), 1e-6)
    return float(np.percentile(np.abs(mean[ys - y0, xs - x0]), 99.5))


# ---------------------------------------------------------------------------------------------------------------
# The parts
# ---------------------------------------------------------------------------------------------------------------


def plan_of(ids: list[str]) -> dict[str, list[str]]:
    by: dict[str, list[str]] = {}
    for region, photos in PLAN.items():
        for p in photos:
            if not ids or p in ids:
                by.setdefault(p, []).append(region)
    return by


def linear_of(ctx, pid: str, keep: bool):
    """The linear picture, kept under `<out>/x` (float16) from `places` until `run` has used it."""
    f, m = ctx.out / "x" / f"{pid}.npy", ctx.out / "x" / f"{pid}.json"
    if f.exists():
        x, meta = np.load(f).astype(np.float32), json.loads(m.read_text())
        if not keep:
            f.unlink()
        return x, meta["cm"], meta["fm"]
    x, cm, fm = O.prepare(ctx.ym, O.fetch(ctx.photos[pid], ctx.testdata), ctx.work / pid)
    if keep and shutil.disk_usage(ctx.out).free > 5e9:
        f.parent.mkdir(exist_ok=True)
        np.save(f, x.astype(np.float16))
        m.write_text(json.dumps({"cm": cm, "fm": fm}))
    # the same picture whether it was kept or not
    return x.astype(np.float16).astype(np.float32), cm, fm


def lines_of(ctx, pid: str, regions: list[str], x) -> list[dict]:
    """The lines of one photo, from `<out>/places/<photo>.json` when it is there (the places looked at are the places run)."""
    f = ctx.out / "places" / f"{pid}.json"
    if f.exists():
        return [dict(l, region=RELABEL.get(l["item"], l["region"])) for l in json.loads(f.read_text())]
    step = max(1, max(x.shape[:2]) // 1500)
    gray = C.gray_of(x, step)
    out: list[dict] = []
    for region in regions:
        out += place(gray, pid, region, lines_per_cell(region))
    # one photo's regions share the frame: a later line that crosses an earlier one is left out
    kept, grid = [], np.zeros(gray.shape, bool)
    L = max(gray.shape)
    for line in out:
        d = np.asarray(line["points"]) * L
        fine = dense(d)
        if along(grid, fine).any():
            continue
        img = Image.new("L", (gray.shape[1], gray.shape[0]), 0)
        ImageDraw.Draw(img).line([tuple(p) for p in d], fill=255, width=int(0.02 * L))
        grid |= np.asarray(img) > 0
        kept.append(line)
    return kept


def part_places(ctx, ids: list[str]) -> None:
    (ctx.out / "places").mkdir(exist_ok=True)
    colours = {"clear_sky": (255, 0, 0), "cloudy_sky": (255, 128, 0), "bokeh": (0, 255, 0), "skin": (0, 255, 255), "sky_to_busy": (255, 0, 255)}
    for pid, regions in plan_of(ids).items():
        f = ctx.out / "places" / f"{pid}.json"
        if f.exists():
            continue
        x, _, _ = linear_of(ctx, pid, keep=True)
        lines = lines_of(ctx, pid, regions, x)
        f.write_text(json.dumps(lines))
        step = max(1, max(x.shape[:2]) // 1500)
        img = Image.fromarray((C.gray_of(x, step) * 255).astype(np.uint8)).convert("RGB")
        draw = ImageDraw.Draw(img)
        L = max(img.size)
        for i, line in enumerate(lines):
            pts = [(p[0] * L, p[1] * L) for p in line["points"]]
            draw.line(pts, fill=colours[line["region"]], width=3)
            draw.text(pts[0], line["item"].rsplit("-", 1)[1], fill=(255, 255, 0))
        draw.text((4, 4), pid, fill=(255, 255, 0))
        img.save(ctx.out / "places" / f"{pid}.jpg", quality=85)
        shutil.rmtree(ctx.work / pid, ignore_errors=True)
        print(pid, {r: sum(l["region"] == r for l in lines) for r in regions}, flush=True)


def part_run(ctx, ids: list[str]) -> None:
    out = ctx.out / "lines.jsonl"
    done = R.done_photos(out)
    for pid, regions in plan_of(ids).items():
        if pid in done:
            continue
        if shutil.disk_usage(ctx.out).free < 3.5e9:
            raise SystemExit("less than 3.5 GB of disk free: stopping")
        t0 = time.perf_counter()
        x, cm, fm = linear_of(ctx, pid, keep=False)
        h, w = x.shape[:2]
        L = max(h, w)
        lines = lines_of(ctx, pid, regions, x)
        d = ctx.work / pid
        _, gt = ctx.render_clean(pid, x, cm, fm)
        meta = [paste(x, line) for line in lines]
        dng = d / "comp.dng"
        O.write_linear_dng(dng, x, cm, fm)
        del x
        f, _, _ = ctx.ym.render(dng, d / "r-comp", "tiff")
        comp = O.read_tiff16(f)
        removals = [brush_of(line, (h, w), i + 1)[0] for i, line in enumerate(lines)]
        holes = [hole_of(line, (h, w)) for line in lines]
        res, refused = {}, {}
        for m in ("heal", "fill", "auto") if pid in AUTO_PHOTOS else ("heal", "fill"):
            res[m], refused[m], _, _ = O.render_with_refusals(ctx.ym, dng, d / "r-node", O.with_method(removals, m))
        hole = np.zeros((h, w), bool)
        allowed = np.zeros((h, w), bool)
        each = []
        for ys, xs in holes:
            one = np.zeros((h, w), bool)
            one[ys, xs] = True
            hole |= one
            t = O.thickness(one[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1])
            allowed |= O.filled_area(one, t, L)
            each.append(t)
        leak = {m: int(((v != comp).any(axis=2) & ~allowed).sum()) for m, v in res.items()}
        lp = ctx.lpips()
        rows = []
        for i, (line, (ys, xs), t) in enumerate(zip(lines, holes, each)):
            mine = np.zeros((h, w), bool)
            mine[ys, xs] = True
            band = Band(line, (h, w), hole & ~mine)
            truth = band.of(gt)
            boxes = windows(line, (h, w))
            row = {**{k: line[k] for k in ("photo", "region", "item", "width", "curved", "length")}, **meta[i], "t_over_L": t / L,
                   "leak": leak, "refused": {m: v.get(i + 1) for m, v in refused.items()}, "ring": ring_stats(band, comp), "m": {}}
            for name, v in (("before", comp), ("heal", res["heal"]), ("fill", res["fill"])):
                if name != "before" and (i + 1) in refused[name]:
                    continue
                q = measure_line(v, comp, gt, (ys, xs), mine, allowed, lp, boxes)
                q["ghost"] = ghost(band.of(v), truth)
                row["m"][name] = q
            if "auto" in res and (i + 1) not in refused["auto"]:
                row["auto_is"] = next((m for m in ("heal", "fill") if (i + 1) not in refused[m] and np.array_equal(res["auto"][ys, xs], res[m][ys, xs])), "other")
            # windows for the eye: the middle of the line, and for a line into busy things also where it enters them
            shots = {"mid": boxes[len(boxes) // 2]}
            if line["region"] == "sky_to_busy":
                shots = {"mid": boxes[len(boxes) // 2], "end": boxes[-1]}
            for tag, (y0, y1, x0, x1) in shots.items():
                dirp = ctx.out / "crops" / f"{line['item']}-{tag}"
                dirp.mkdir(parents=True, exist_ok=True)
                for name, v in (("gt", gt), ("comp", comp), ("heal", res["heal"]), ("fill", res["fill"])):
                    Image.fromarray(O.to8(v[y0:y1, x0:x1])).save(dirp / f"{name}.png")
            rows.append(row)
        with open(out, "a") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        shutil.rmtree(d, ignore_errors=True)
        print(pid, len(rows), f"{time.perf_counter() - t0:.0f}s", flush=True)


def part_time(ctx, ids: list[str]) -> None:
    """CPU seconds of `ym render` with the node, less the same without it: ten lines, and one line of each width."""
    out = ctx.out / "time.jsonl"
    for pid in ids or ["s3837", "s7035"]:
        raw = O.fetch(ctx.photos[pid], ctx.testdata)
        x, cm, fm = O.prepare(ctx.ym, raw, ctx.work / pid)
        h, w = x.shape[:2]
        lines = lines_of(ctx, pid, plan_of([pid])[pid], x)
        d = ctx.work / f"time-{pid}"
        d.mkdir(exist_ok=True)
        for line in lines:
            paste(x, line)
        dng = d / "comp.dng"
        O.write_linear_dng(dng, x, cm, fm)
        del x
        ten = [lines[i % len(lines)] for i in range(min(10, len(lines)))]
        sets = {f"{len(ten)} lines": ten}
        for width in WIDTHS:
            of = [l for l in lines if l["width"] == width]
            if of:
                sets[f"one {width}"] = [sorted(of, key=lambda l: l["length"])[len(of) // 2]]
        for k in range(3):
            _, wall, cpu = ctx.ym.render(dng, d / "r", "tiff")
            base = {"wall": wall, "cpu": cpu}
            for name, chosen in sets.items():
                for m in ("heal", "fill", "auto"):
                    removals = [brush_of(l, (h, w), i + 1, m)[0] for i, l in enumerate(chosen)]
                    _, refused, wall, cpu = O.render_with_refusals(ctx.ym, dng, d / "r", removals)
                    row = {"photo": pid, "shape": [h, w], "set": name, "method": m, "run": k, "n": len(chosen), "refused": len(refused),
                           "cpu": cpu - base["cpu"], "wall": wall - base["wall"], "base_cpu": base["cpu"], "load": os.getloadavg()[0],
                           "length": [l["length"] for l in chosen]}
                    with open(out, "a") as f:
                        f.write(json.dumps(row) + "\n")
            print(pid, k, flush=True)
        shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(ctx.work / pid, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------------------

#: A difference that counts, per number (LPIPS as in OR-19; the ghost in stops).
MARGIN = {"hole_lpips": 0.05, "hole_de00": 0.5, "ghost": 0.05, "rim_err": 0.03, "level": 0.02, "blot": 0.05}


def value(m: dict, key: str) -> float:
    if key == "ghost":
        return m["ghost"]["abs"]
    if key == "level":
        return abs(m["level"])
    return m[key]


def paired(rows: list[dict], key: str) -> dict:
    """Fill against Heal on the same lines: how often it is better or worse by the margin, and the two medians."""
    pairs = [(value(r["m"]["heal"], key), value(r["m"]["fill"], key)) for r in rows if "heal" in r["m"] and "fill" in r["m"]]
    pairs = [(h, f) for h, f in pairs if math.isfinite(h) and math.isfinite(f)]
    if not pairs:
        return {"n": 0}
    return {"n": len(pairs), "fill_better": sum(f < h - MARGIN[key] for h, f in pairs), "fill_worse": sum(f > h + MARGIN[key] for h, f in pairs),
            "heal": float(np.median([h for h, _ in pairs])), "fill": float(np.median([f for _, f in pairs]))}


def sheet(ctx, rows: list[dict], name: str, tag: str = "mid") -> None:
    """One row per line: before, heal, fill, truth, then heal and fill less the truth, four times, on grey."""
    cells = []
    for r in rows:
        dirp = ctx.out / "crops" / f"{r['item']}-{tag}"
        if not dirp.exists():
            continue
        a = {k: np.asarray(Image.open(dirp / f"{k}.png"), np.int16) for k in ("comp", "heal", "fill", "gt")}
        diffs = [np.clip(128 + 4 * (a[k] - a["gt"]), 0, 255) for k in ("heal", "fill")]
        gap = np.full((SIDE, 6, 3), 255)
        row = np.concatenate([v for k in (a["comp"], a["heal"], a["fill"], a["gt"], *diffs) for v in (k, gap)], axis=1).astype(np.uint8)
        img = Image.fromarray(row)
        h, f = r["m"].get("heal"), r["m"].get("fill")
        text = f"{r['item']} w={r['width']} t={r['t_over_L']:.4f}"
        if h and f:
            text += "".join(f"  {n}: lpips {m['hole_lpips']:.3f} ghost {m['ghost']['abs']:.3f} blot {m['blot']:.3f}" for n, m in (("heal", h), ("fill", f)))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 7 * len(text), 13], fill=(0, 0, 0))
        d.text((2, 1), text, fill=(255, 255, 0))
        cells.append(img)
    if not cells:
        return
    dirp = ctx.out / "sheets"
    dirp.mkdir(exist_ok=True)
    for i in range(0, len(cells), 6):
        part = cells[i : i + 6]
        page = Image.new("RGB", (part[0].width, (SIDE + 6) * len(part)), (255, 255, 255))
        for j, c in enumerate(part):
            page.paste(c, (0, j * (SIDE + 6)))
        page.save(dirp / f"{name}-{i // 6 + 1}.jpg", quality=92)


def part_report(ctx, ids: list[str]) -> None:
    rows = R.load(ctx.out / "lines.jsonl")
    print(len(rows), "lines,", len({r["photo"] for r in rows}), "photos; leak", sum(sum(r["leak"].values()) for r in rows),
          "; refused", sum(any(r["refused"].values()) for r in rows), "; auto", {k: sum(r.get("auto_is") == k for r in rows) for k in ("heal", "fill", "other", None)})
    for key in MARGIN:
        print(f"\n{key}: n, fill better/worse, median heal -> fill")
        for region in (*REGIONS, None):
            for width in (*WIDTHS, None):
                of = [r for r in rows if (region is None or r["region"] == region) and (width is None or r["width"] == width)]
                p = paired(of, key)
                if p["n"]:
                    print(f"  {region or 'all':12} {width or 'all'!s:7} {p['n']:3}  {p['fill_better']:3}/{p['fill_worse']:<3} {p['heal']:.3f} -> {p['fill']:.3f}")
    for region in REGIONS:
        for width in WIDTHS:
            of = [r for r in rows if r["region"] == region and r["width"] == width]
            sheet(ctx, of, f"{region}-{round(width * 1e4):02d}")
            if region == "sky_to_busy":
                sheet(ctx, of, f"{region}-{round(width * 1e4):02d}-end", "end")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["places", "run", "time", "report"])
    ap.add_argument("--ym", default="target/release/ym")
    ap.add_argument("--data", default="data")
    ap.add_argument("--testdata", default="testdata")
    ap.add_argument("--out", required=True)
    ap.add_argument("--photos", default="")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    ctx = R.Ctx(a)
    ids = [s for s in a.photos.split(",") if s]
    {"places": part_places, "run": part_run, "time": part_time, "report": part_report}[a.part](ctx, ids)
    return 0


if __name__ == "__main__":
    sys.exit(main())
