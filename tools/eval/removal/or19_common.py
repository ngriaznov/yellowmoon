"""Shared pieces of the evaluation of the built Object Removal node (OR-19, docs/37 section 9). Local tooling; nothing ships.

Every picture comes from `ym render`. A raw is rendered once to a DNG (the scene-linear AWG4 picture after the Input's stages,
exposure 0); composites change those linear pixels, are written as a floating-point linear DNG that `ym` opens, and are
rendered with and without a Removal node. The clean picture goes the same way, so both sides of every comparison share the
route. `docs/37` section 15 (OR-19) says how close the route is to rendering the raw itself.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
#: Exposure of every evaluation render: the constant of the automatic exposure (docs/02), so pictures look as a person sees them.
VIEW_EV = 1.11
#: A linear AWG4 value of 1 in the DNG `ym` writes is 1 in the DNG it opens (measured; see docs/37 section 15).
RENDER_ARGS = ["--look", "neutral", "--sharpen", "0,1", "--output-sharpening", "0", "--nr", "0,0,0", "--jobs", "1", "--overwrite"]


@dataclass(frozen=True)
class Photo:
    id: str
    kind: str
    camera: str
    path: str
    sha256: str
    url: str
    licence: str


def photos(table: Path = HERE / "or19-photos.tsv") -> dict[str, Photo]:
    with open(table, newline="") as f:
        lines = [l for l in f if not l.startswith("#")]
    return {r["id"]: Photo(r["id"], r["kind"], r["camera_or_name"], r["path_in_testdata"], r["sha256"], r["url"], r["licence"])
            for r in csv.DictReader(lines, delimiter="\t")}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(photo: Photo, testdata: Path, verify_only: bool = False) -> Path:
    """The photo's file, downloaded if missing; refused when its SHA-256 is not the pinned one."""
    out = testdata / photo.path
    if not out.exists():
        if verify_only:
            raise FileNotFoundError(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(photo.url, headers={"User-Agent": "raw-eval"})
        part = out.with_suffix(out.suffix + ".part")
        with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as w:
            shutil.copyfileobj(r, w)
        part.rename(out)
    got = sha256_of(out)
    if got != photo.sha256:
        raise ValueError(f"{out}: SHA-256 {got}, the pin is {photo.sha256}")
    return out


# ---------------------------------------------------------------------------------------------------------------
# ym
# ---------------------------------------------------------------------------------------------------------------


class YmError(RuntimeError):
    pass


@dataclass
class Ym:
    exe: Path
    data: Path
    threads: int = 2

    def env(self) -> dict:
        e = dict(os.environ)
        e["YELLOWMOON_DATA"] = str(self.data)
        e["RAYON_NUM_THREADS"] = str(self.threads)
        e.pop("YELLOWMOON_TEST_REMOVAL", None)
        return e

    def run(self, args: list[str]) -> tuple[subprocess.CompletedProcess, float, float]:
        """Runs `ym`; returns the process, wall seconds and CPU (user + system) seconds of the child."""
        r0 = os.times()
        t = time.perf_counter()
        p = subprocess.run([str(self.exe), *args], capture_output=True, text=True, env=self.env())
        wall = time.perf_counter() - t
        r1 = os.times()
        return p, wall, (r1.children_user - r0.children_user) + (r1.children_system - r0.children_system)

    def render(self, src: Path, out_dir: Path, fmt: str, settings: dict | None = None, ev: float = VIEW_EV) -> tuple[Path, float, float]:
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("*"):
            old.unlink()
        args = ["render", str(src), "--format", fmt, "--exposure", str(ev), *RENDER_ARGS, "--out", str(out_dir)]
        if fmt == "dng":
            args = ["render", str(src), "--format", "dng", "--exposure", str(ev), "--look", "neutral", "--jobs", "1", "--overwrite", "--out", str(out_dir)]
        if fmt == "tiff":
            args += ["--bits", "16"]
        cfg = None
        if settings is not None:
            fd, cfg = tempfile.mkstemp(suffix=".json", dir=out_dir.parent)
            with os.fdopen(fd, "w") as f:
                json.dump(settings, f)
            args += ["--settings", cfg]
        p, wall, cpu = self.run(args)
        if cfg:
            os.unlink(cfg)
        files = sorted(out_dir.glob("*"))
        if p.returncode != 0 or not files:
            raise YmError(p.stderr.strip()[-600:] or p.stdout.strip()[-600:])
        return files[0], wall, cpu


def read_tiff16(path: Path) -> np.ndarray:
    import tifffile

    a = tifffile.imread(path)
    return a[..., :3] if a.ndim == 3 else np.repeat(a[..., None], 3, axis=2)


def to8(a16: np.ndarray) -> np.ndarray:
    return ((a16.astype(np.uint32) + 128) // 257).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------------
# The linear picture and its DNG
# ---------------------------------------------------------------------------------------------------------------

def orient(a: np.ndarray, orientation: int) -> np.ndarray:
    """The picture as TIFF `Orientation` shows it (the photo frame of the removal settings)."""
    if orientation == 3:
        return a[::-1, ::-1]
    if orientation == 6:
        return np.rot90(a, -1, axes=(0, 1))
    if orientation == 8:
        return np.rot90(a, 1, axes=(0, 1))
    if orientation == 2:
        return a[:, ::-1]
    if orientation == 4:
        return a[::-1]
    if orientation == 5:
        return np.swapaxes(a, 0, 1)
    if orientation == 7:
        return np.swapaxes(a, 0, 1)[::-1, ::-1]
    return a


def read_export_dng(path: Path) -> tuple[np.ndarray, list, list]:
    """The linear AWG4 pixels (float32, oriented, default crop applied) of a DNG `ym` wrote, and its two colour matrices."""
    import tifffile

    def mat(tag):
        v = tag.value
        return [v[i] / v[i + 1] for i in range(0, len(v), 2)]

    with tifffile.TiffFile(path) as tf:
        p0 = tf.pages[0]
        raw = [p for p in p0.pages if p.photometric == 34892][0]
        be = p0.tags["BaselineExposure"].value
        be = be[0] / be[1] if isinstance(be, tuple) else float(be)
        a = raw.asarray()
        cm, fm = mat(p0.tags["ColorMatrix1"]), mat(p0.tags["ForwardMatrix1"])
        ox, oy = raw.tags["DefaultCropOrigin"].value
        cw, ch = raw.tags["DefaultCropSize"].value
        o = p0.tags.get("Orientation") or raw.tags.get("Orientation")
        o = int(o.value) if o else 1
    a = a[int(oy) : int(oy) + int(ch), int(ox) : int(ox) + int(cw)]
    x = a.astype(np.float32) * np.float32(2.0 ** (be + 4.0) / 65535.0)
    return np.ascontiguousarray(orient(x, o)), cm, fm


def write_linear_dng(path: Path, x: np.ndarray, cm: list, fm: list) -> None:
    """A floating-point LinearRaw DNG of `x` (linear AWG4, `(H, W, 3)`), which `ym` opens on the matrix route."""
    import tifffile

    def rat(values):
        return tuple(sum(([int(round(v * 1e7)), 10_000_000] for v in np.ravel(values)), []))

    extra = [
        (50706, "B", 4, (1, 4, 0, 0), False), (50707, "B", 4, (1, 1, 0, 0), False), (50708, "s", 0, "OR19 linear", False),
        (50721, "2i", 9, rat(cm), False), (50964, "2i", 9, rat(fm), False), (50728, "2I", 3, (1, 1, 1, 1, 1, 1), False),
        (50778, "H", 1, 21, False), (50713, "H", 2, (1, 1), False), (50714, "H", 3, (0, 0, 0), False), (50717, "I", 3, (1, 1, 1), False),
        (254, "I", 1, 0, False),
    ]
    tifffile.imwrite(path, np.ascontiguousarray(x, np.float32), photometric=34892, planarconfig="contig", extratags=extra, metadata=None, subfiletype=None)


def prepare(ym: Ym, raw: Path, work: Path) -> tuple[np.ndarray, list, list]:
    """The linear picture of a raw: `ym render --format dng` at exposure 0 with every automatic setting, read back."""
    out = work / "prep-dng"
    dng, _, _ = ym.render(raw, out, "dng", ev=0.0)
    r = read_export_dng(dng)
    shutil.rmtree(out, ignore_errors=True)
    return r


# ---------------------------------------------------------------------------------------------------------------
# Selections
# ---------------------------------------------------------------------------------------------------------------


def disc(r: int) -> np.ndarray:
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    return x * x + y * y <= r * r


def thickness(mask: np.ndarray) -> float:
    """`t` of docs/37 section 2.3 for a mask's largest piece: twice the radius of the largest inscribed circle, in px."""
    return 2.0 * float(ndi.distance_transform_edt(np.pad(mask, 1)).max())


def strokes_from_mask(mask: np.ndarray, shape: tuple[int, int], offset: tuple[int, int], long_edge: int, tips: bool = True, brush: float = 0.0015) -> tuple[list[dict], np.ndarray]:
    """Brush strokes (as a person paints) that cover `mask` (a window at `offset = (y0, x0)` in a frame `shape`): the outline of
    the mask eroded by the brush radius, then horizontal runs inside it. Returns the strokes and the mask they paint (the same
    window, padded by the radius: `(painted, (y0, x0))` is returned by `painted_window`)."""
    t = thickness(mask)
    r = max(3, int(min(brush * long_edge, t / 3.0)))
    size = max(0.001, (2 * r + 1) / long_edge)
    r_px = size * long_edge / 2.0
    r = int(r_px)
    er = ndi.binary_erosion(np.pad(mask, r + 2), structure=disc(r))
    y0, x0 = offset[0] - r - 2, offset[1] - r - 2
    h, w = shape
    norm = lambda y, x: [round(float(np.clip((x + 0.5) / w, 0, 1)), 6), round(float(np.clip((y + 0.5) / h, 0, 1)), 6)]
    strokes: list[list] = []
    from skimage.measure import find_contours

    for c in find_contours(np.pad(er, 1).astype(float), 0.5):
        c = c - 1
        step = max(1, int(r / 2))
        pts = [norm(y0 + p[0], x0 + p[1]) for p in c[::step]]
        if len(pts) > 1:
            pts.append(pts[0])
        if pts:
            strokes.append(pts)
    ys = np.nonzero(er.any(axis=1))[0]
    if len(ys):
        rows = list(range(int(ys.min()), int(ys.max()) + 1, max(1, r)))
        if rows[-1] != int(ys.max()):
            rows.append(int(ys.max()))
        for yy in rows:
            lab, n = ndi.label(er[yy])
            for s in ndi.find_objects(lab):
                a, b = s[0].start, s[0].stop - 1
                strokes.append([norm(y0 + yy, x0 + a), norm(y0 + yy, x0 + b)])
    if not strokes:  # thinner than the brush: paint the skeleton
        from skimage.morphology import skeletonize

        ys, xs = np.nonzero(skeletonize(np.pad(mask, r + 2)))
        order = np.argsort(xs if np.ptp(xs) >= np.ptp(ys) else ys, kind="stable")
        strokes.append([norm(y0 + ys[i], x0 + xs[i]) for i in order[:: max(1, int(r / 2))]])
    out = [{"size": round(size, 6), "hardness": 1.0, "erase": False, "points": p} for p in strokes]
    if not tips:  # outline and runs alone: the recipe the first refused hair was found with
        return out, painted(out, shape)
    # a person covers the tips too: dab what the outline and the runs left uncovered
    h_, w_ = mask.shape
    covered = painted(out, shape)[offset[0] : offset[0] + h_, offset[1] : offset[1] + w_]
    left = mask[: covered.shape[0], : covered.shape[1]] & ~covered
    dab = 7.0 / long_edge
    near = ~disc(2)  # what a dab leaves of the pixels round its centre
    pad = np.pad(left, 2)
    for yy, xx in np.argwhere(left):
        if pad[yy + 2, xx + 2]:
            out.append({"size": round(dab, 6), "hardness": 1.0, "erase": False, "points": [norm(offset[0] + int(yy), offset[1] + int(xx))]})
            pad[yy : yy + 5, xx : xx + 5] &= near
    return out, painted(out, shape)


def painted(strokes: list[dict], shape: tuple[int, int]) -> np.ndarray:
    """The pixels the strokes paint, as the product draws a hard brush (a disc of radius `size L / 2 - 0.5` along the line),
    over the whole frame."""
    from PIL import Image, ImageDraw

    h, w = shape
    L = max(h, w)
    out = np.zeros(shape, bool)
    for s in strokes:
        r = max(0.5, s["size"] * L / 2.0 - 0.5)
        pts = [(p[0] * w - 0.5, p[1] * h - 0.5) for p in s["points"]]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x0, y0 = max(0, int(min(xs) - r - 2)), max(0, int(min(ys) - r - 2))
        x1, y1 = min(w, int(max(xs) + r + 3)), min(h, int(max(ys) + r + 3))
        if x1 <= x0 or y1 <= y0:
            continue
        img = Image.new("L", (x1 - x0, y1 - y0), 0)
        d = ImageDraw.Draw(img)
        loc = [(x - x0, y - y0) for x, y in pts]
        if len(loc) == 1:
            d.point(loc, fill=255)
        else:
            d.line(loc, fill=255, width=1)
        line = np.asarray(img) > 0
        dist = ndi.distance_transform_edt(~line)
        out[y0:y1, x0:x1] |= dist <= r
    return out


def brush_removal(rid: int, strokes: list[dict], method: str = "auto", edge: int = 30) -> dict:
    return {"id": rid, "select": {"kind": "brush", "grow": 0, "refine": 0, "strokes": strokes}, "method": method,
            "source": {"mode": "auto"}, "variant": 0, "edge": edge, "enabled": True}


def spot_removal(rid: int, center_xy: tuple[float, float], radius: float, method: str = "auto", edge: int = 30, source: dict | None = None) -> dict:
    return {"id": rid, "select": {"kind": "spot", "center": [round(center_xy[0], 6), round(center_xy[1], 6)], "radius": round(radius, 6), "grow": 0},
            "method": method, "source": source or {"mode": "auto"}, "variant": 0, "edge": edge, "enabled": True}


def node_settings(removals: list[dict]) -> dict:
    """The graph with the Removal node right after Main."""
    return {"nodes": {
        "items": [{"id": 2, "kind": "removal", "name": "Object Removal", "pos": [1, 0], "removals": removals}],
        "links": [
            {"from": {"node": "input", "port": "picture"}, "to": {"node": 1, "port": "picture"}},
            {"from": {"node": 1, "port": "picture"}, "to": {"node": 2, "port": "picture"}},
            {"from": {"node": 2, "port": "picture"}, "to": {"node": "output", "port": "picture"}},
        ]}}


def with_method(removals: list[dict], method: str) -> list[dict]:
    return [dict(r, method=method) for r in removals]


def filled_area(H: np.ndarray, t: float, long_edge: int) -> np.ndarray:
    """The widest area a removal may change: `H` grown by the edge band `min(0.005, 0.5 t) L` (docs/37 section 2.4) and 3 px."""
    b = min(0.005 * long_edge, 0.5 * t) + 3.0
    pad = int(b) + 3
    ys, xs = np.nonzero(H)
    out = np.zeros_like(H)
    y0, y1 = max(0, ys.min() - pad), min(H.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(H.shape[1], xs.max() + pad + 1)
    out[y0:y1, x0:x1] = ndi.distance_transform_edt(~H[y0:y1, x0:x1]) <= b
    return out


def render_with_refusals(ym: Ym, src: Path, out_dir: Path, removals: list[dict]) -> tuple[np.ndarray, dict[int, str], float, float]:
    """Renders with the node; a removal that can't be made (which refuses the export) is taken out and reported, and the
    render is repeated. Returns the picture, the refusals by removal id, wall and CPU seconds of the last render."""
    import re

    left = list(removals)
    refused: dict[int, str] = {}
    while True:
        try:
            f, wall, cpu = ym.render(src, out_dir, "tiff", node_settings(left))
            return read_tiff16(f), refused, wall, cpu
        except YmError as e:
            m = re.search(r"Removal (\d+) can't be made\. (.*?)(?:, or delete|$)", str(e), re.S)
            if not m:
                raise
            rid = int(m.group(1))
            refused[rid] = m.group(2).strip()
            left = [r for r in left if r["id"] != rid]
            if len(left) == len(removals):
                raise
