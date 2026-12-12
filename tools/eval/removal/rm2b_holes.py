"""Holes cut into real photos at full resolution (OR-02b, docs/37 section 9.1 classes, scaled to the frame).

Evaluation tooling; nothing ships. Unlike OR-02 nothing is pasted: the **original pixels are the reference**, and the hole is a
mask the person could have drawn over any part of the photo. Classes (hole area as a fraction of the frame, `rm_composites.AREA_FRAC`
for the first four): small 0.2 to 0.5 %, medium 0.7 to 2.8 %, large 3.5 to 7.5 % (the limit of docs/37 section 6.2 is 8 %),
structure 0.7 to 2.5 % (the hole is centred on a long straight edge of the photo), thin (a stroke 3 to 19 px wide at 1/3000 of the
long edge per px of OR-02's 2 to 6, about 4 to 12 % of the long edge in length: a wire, hair, scratch or pole).

Positions are a seeded draw (an integer hash, no global state), kept away from the frame's edge by the hole's own size so a
crop and a rim exist all round. The shape is a blob: a radial profile with a few seeded low harmonics, as a brush stroke
round an object would be.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from rm_composites import AREA_FRAC, line_segment

#: Hole area as a fraction of the frame per class (thin is a stroke, below).
CLASS_FRAC = dict(AREA_FRAC)
CLASS_FRAC["structure"] = (0.0070, 0.0250)


#: Reasons a screened draw was refused, by hole id (filled by `make_holes(screen=True)`).
HOLE_SKIPS: dict[str, list[str]] = {}


@dataclass
class HoleSpec:
    """One hole: its class, mask (full frame, boolean, kept as the bounding window and its origin) and what made it."""

    id: str
    cls: str
    y0: int
    x0: int
    mask: np.ndarray  # (h, w) bool in the window starting at (y0, x0)
    meta: dict = field(default_factory=dict)

    @property
    def area(self) -> int:
        return int(self.mask.sum())

    def box(self) -> tuple[int, int, int, int]:
        return self.y0, self.y0 + self.mask.shape[0], self.x0, self.x0 + self.mask.shape[1]


def _rng(*key) -> np.random.Generator:
    """A generator from a tuple of ints/strings, by hashing: the same key gives the same stream on every machine."""
    import hashlib

    h = hashlib.sha256("|".join(map(str, key)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def blob(rng: np.random.Generator, area_px: float, aspect: float = 1.0) -> np.ndarray:
    """A closed random blob of the given area (`bool`, tight bounding box): radial profile `1 + sum a_k cos(k t + p_k)`."""
    k = np.arange(2, 6)
    amp = rng.uniform(0.04, 0.16, size=k.size) / k**0.5
    ph = rng.uniform(0, 2 * math.pi, size=k.size)
    rot = rng.uniform(0, math.pi)
    n = 720
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    r = 1.0 + (amp[:, None] * np.cos(k[:, None] * t[None, :] + ph[:, None])).sum(axis=0)
    r_area = 0.5 * np.sum(r**2) * (2 * math.pi / n)
    scale = math.sqrt(area_px / r_area)
    x = scale * r * np.cos(t) * math.sqrt(aspect)
    y = scale * r * np.sin(t) / math.sqrt(aspect)
    xr = x * math.cos(rot) - y * math.sin(rot)
    yr = x * math.sin(rot) + y * math.cos(rot)
    x0, y0 = xr.min(), yr.min()
    w, h = int(math.ceil(xr.max() - x0)) + 3, int(math.ceil(yr.max() - y0)) + 3
    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).polygon([(float(a - x0 + 1), float(b - y0 + 1)) for a, b in zip(xr, yr)], fill=255)
    m = np.asarray(img) > 127
    m = ndi.binary_fill_holes(m)
    ys, xs = np.nonzero(m)
    return m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def thin_stroke(rng: np.random.Generator, long_edge: int) -> np.ndarray:
    """A curved stroke 3 to 19 px wide and 4 to 12 % of the long edge long (`bool`, tight box)."""
    width = float(rng.uniform(2.0, 6.0)) * long_edge / 3000.0
    length = float(rng.uniform(0.04, 0.12)) * long_edge
    ang = rng.uniform(0, math.pi)
    sag = rng.uniform(-0.12, 0.12) * length
    t = np.linspace(0, 1, 160)
    x = (t - 0.5) * length
    y = sag * (1 - (2 * t - 1) ** 2)
    xr = x * math.cos(ang) - y * math.sin(ang)
    yr = x * math.sin(ang) + y * math.cos(ang)
    pad = int(width) + 4
    x0, y0 = xr.min() - pad, yr.min() - pad
    w, h = int(math.ceil(xr.max() - x0)) + pad, int(math.ceil(yr.max() - y0)) + pad
    ss = 2
    img = Image.new("L", (w * ss, h * ss), 0)
    ImageDraw.Draw(img).line([(float((a - x0) * ss), float((b - y0) * ss)) for a, b in zip(xr, yr)], fill=255, width=max(1, int(round(width * ss))))
    m = np.asarray(img.resize((w, h), Image.BOX)) > 127
    ys, xs = np.nonzero(m)
    return m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def straight_edge(gray_small: np.ndarray, scale: int) -> tuple[float, tuple[int, int, int, int] | None]:
    """The longest straight edge of the photo (Canny and a probabilistic Hough transform on a picture reduced by `scale`),
    as `(length / width, (x0, y0, x1, y1))` in full-resolution pixels."""
    ln, seg = line_segment(gray_small)
    if seg is None:
        return 0.0, None
    x0, y0, x1, y1 = seg
    return ln / gray_small.shape[1], (x0 * scale, y0 * scale, x1 * scale, y1 * scale)


def edge_segments(gray_small: np.ndarray, scale: int, min_frac: float) -> list[tuple[float, tuple[int, int, int, int]]]:
    """Straight edges at least `min_frac` of the picture's width long (Canny and a probabilistic Hough transform with a fixed seed),
    longest first, near-duplicates (midpoints closer than 4 % of the width, and angles within 10 degrees) dropped; each as
    `(length / width, (x0, y0, x1, y1))` in full-resolution pixels. Deterministic."""
    from skimage.feature import canny
    from skimage.transform import probabilistic_hough_line

    w = gray_small.shape[1]
    edges = canny(gray_small, sigma=2.0, low_threshold=0.04, high_threshold=0.12)
    segs = probabilistic_hough_line(edges, threshold=10, line_length=max(8, int(min_frac * w)), line_gap=4, rng=1)
    found = sorted(((float(math.hypot(x1 - x0, y1 - y0)), (x0, y0, x1, y1)) for (x0, y0), (x1, y1) in segs), key=lambda t: (-t[0], t[1]))
    out: list[tuple[float, tuple[int, int, int, int]]] = []
    for ln, (x0, y0, x1, y1) in found:
        mx, my, ang = (x0 + x1) / 2, (y0 + y1) / 2, math.atan2(y1 - y0, x1 - x0) % math.pi
        dup = False
        for _, (a0, b0, a1, b1) in out:
            if math.hypot((a0 + a1) / 2 - mx, (b0 + b1) / 2 - my) < 0.04 * w:
                da = abs(ang - math.atan2(b1 - b0, a1 - a0) % math.pi)
                if min(da, math.pi - da) < math.radians(10):
                    dup = True
                    break
        if not dup:
            out.append((ln, (x0, y0, x1, y1)))
    return [(ln / w, (x0 * scale, y0 * scale, x1 * scale, y1 * scale)) for ln, (x0, y0, x1, y1) in out]


def screen_reason(gray_small: np.ndarray, scale: int, shape: tuple[int, int], y0: int, x0: int, m: np.ndarray) -> str | None:
    """Why a hole tells us nothing, or `None`. `gray_small` is the display picture's grey (0..1) reduced by `scale`. A hole is
    **clipped** when over half of its box is above 0.97 or its median is above 0.95, **black** when the median is below 0.02,
    **flat** when the grey's standard deviation over the crop's box (three times the hole's longer side) is below 0.015."""
    h, w = m.shape
    sy0, sy1 = y0 // scale, max(y0 // scale + 1, (y0 + h) // scale)
    sx0, sx1 = x0 // scale, max(x0 // scale + 1, (x0 + w) // scale)
    box = gray_small[sy0:sy1, sx0:sx1]
    if box.size == 0:
        return None
    if np.median(box) > 0.95 or (box > 0.97).mean() > 0.5:
        return "clipped"
    if np.median(box) < 0.02:
        return "black"
    side = 3 * max(h, w)
    cy, cx = y0 + h // 2, x0 + w // 2
    c = gray_small[max(0, (cy - side // 2) // scale) : (cy + side // 2) // scale + 1, max(0, (cx - side // 2) // scale) : (cx + side // 2) // scale + 1]
    if c.size and float(c.std()) < 0.015:
        return "flat"
    return None


def place(rng: np.random.Generator, shape: tuple[int, int], m: np.ndarray, around: tuple[float, float] | None = None, keep: float = 1.0) -> tuple[int, int]:
    """Top-left `(y0, x0)` of mask `m` in a frame `shape`, at least `keep x` the hole's longer side from every edge (or as near as
    the frame allows), centred on `around` (y, x) when given."""
    h, w = m.shape
    mh, mw = int(keep * max(h, w)), int(keep * max(h, w))
    lo_y, hi_y = min(mh, (shape[0] - h) // 2), max(shape[0] - h - mh, (shape[0] - h) // 2)
    lo_x, hi_x = min(mw, (shape[1] - w) // 2), max(shape[1] - w - mw, (shape[1] - w) // 2)
    if around is not None:
        y = int(np.clip(around[0] - h / 2, lo_y, hi_y))
        x = int(np.clip(around[1] - w / 2, lo_x, hi_x))
        return y, x
    return int(rng.integers(lo_y, hi_y + 1)), int(rng.integers(lo_x, hi_x + 1))


def make_holes(photo_id: str, shape: tuple[int, int], gray_small: np.ndarray, scale: int, plan: dict[str, int], seed: int = 20260612,
               screen: bool = False, min_edge: float = 0.15, multi_edge: bool = False) -> list[HoleSpec]:
    """The holes of one photo: `plan` maps a class to how many. `gray_small` (0..1) is the photo reduced by `scale`, for the straight
    edge of the structure class (a structure hole is skipped when the photo has no straight edge over `min_edge` of its width).

    `screen` redraws a hole (the next attempt of the same seeded sequence, up to 40) whose place is clipped, black or flat
    (`screen_reason`; the first attempt is the unscreened draw, so a hole that passes is the same hole); a hole that fails all
    attempts is dropped and its reasons go to `HOLE_SKIPS`. `multi_edge` gives the i-th structure hole the i-th edge of
    `edge_segments` (building edges, horizons, kerbs) instead of always the longest."""
    h, w = shape
    out: list[HoleSpec] = []
    ln, seg = straight_edge(gray_small, scale)
    edges = edge_segments(gray_small, scale, min_edge) if (multi_edge and plan.get("structure")) else []
    for cls, n in plan.items():
        for i in range(n):
            for attempt in range(40 if screen else 1):
                key = ("or02b", seed, photo_id, cls, i) + ((attempt,) if attempt else ())
                rng = _rng(*key)
                if cls == "thin":
                    m = thin_stroke(rng, max(h, w))
                    y0, x0 = place(rng, shape, m, keep=0.3)
                    meta = {"kind": "stroke"}
                else:
                    lo, hi = CLASS_FRAC[cls]
                    frac = float(rng.uniform(lo, hi))
                    m = blob(rng, frac * h * w, aspect=float(rng.uniform(0.7, 1.4)))
                    if cls == "structure":
                        if multi_edge:
                            if not edges:
                                break
                            eln, eseg = edges[i % len(edges)]
                        else:
                            eln, eseg = ln, seg
                            if eseg is None or eln < min_edge:
                                break
                        x0e, y0e, x1e, y1e = eseg
                        t = float(rng.uniform(0.25, 0.75))
                        cy, cx = y0e + t * (y1e - y0e), x0e + t * (x1e - x0e)
                        y0, x0 = place(rng, shape, m, around=(cy, cx), keep=0.55)
                        meta = {"edge": [float(v) for v in eseg], "edge_len_frac": float(eln), "frac": frac}
                    else:
                        y0, x0 = place(rng, shape, m, keep=0.55)
                        meta = {"frac": frac}
                if screen:
                    why = screen_reason(gray_small, scale, shape, y0, x0, m)
                    if why:
                        HOLE_SKIPS.setdefault(f"{photo_id}-{cls}{i + 1}", []).append(why)
                        continue
                    if attempt:
                        meta["attempt"] = attempt
                out.append(HoleSpec(id=f"{photo_id}-{cls}{i + 1}", cls=cls, y0=y0, x0=x0, mask=m, meta=meta))
                break
    return out
