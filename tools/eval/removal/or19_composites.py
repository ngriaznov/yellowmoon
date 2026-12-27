"""Composites of OR-19 (docs/37 sections 9.1 to 9.3): a pure function of the linear picture, the photo id and a seed.

Paste and recover: an Open Images object (the masks and images of the OR-02 seed list) or a synthetic wire is pasted into the
linear picture; the hole is painted with the Brush as a person would, and the ground truth is the picture itself. Dust: a
multiplicative attenuation disc (the model of section 9.2) and its Spot. Skin marks: moles, scars, stray hairs and small
tattoos at hand-picked points of a face, with their Spot or Brush.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

import or19_common as O
import rm2b_holes as RH
from rm2b_common import REC709_TO_AWG4
from rm_composites import _object_alpha, _scaled_object, line_segment  # noqa: F401
from rm_common import dilate_disc

SEED = 20261226
EXPOSE = float(2.0**-O.VIEW_EV)
AREA = {"small": (0.002, 0.005), "medium": (0.007, 0.028), "large": (0.035, 0.075), "structure": (0.007, 0.025),
        "identity": (0.007, 0.028), "tight": (0.007, 0.028)}
#: Target thickness over the long edge of the two classes that test the Auto rule's limit (0.010, docs/37 section 2.3).
THICK = {"tiny": 0.006, "mid": 0.015}
#: A hole whose median display grey (0..1) is below this is drawn again.
DARK = 0.12


def rng_of(*key) -> np.random.Generator:
    h = hashlib.sha256("|".join(map(str, key)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def gray_of(x: np.ndarray, step: int) -> np.ndarray:
    """A display-like grey (0..1) of the linear picture, reduced by `step`: for placing and screening holes."""
    g = x[::step, ::step] @ np.array([0.25, 0.67, 0.08], np.float32)
    return np.clip(g / EXPOSE, 0, 1) ** (1 / 2.2)


def lin_object(rgb_lin709: np.ndarray) -> np.ndarray:
    """An object's linear Rec.709 pixels in the picture's linear AWG4 at the photo's exposure."""
    return np.maximum(rgb_lin709 @ REC709_TO_AWG4.T, 0.0) * EXPOSE


@dataclass
class Item:
    id: str
    cls: str
    y0: int
    x0: int
    alpha: np.ndarray | None  # soft coverage of the pasted thing over the window, or None
    colour: np.ndarray | None  # (h, w, 3) linear AWG4
    mark: np.ndarray  # the person's mark (bool window) before the brush
    meta: dict = field(default_factory=dict)
    strokes: list = field(default_factory=list)
    H: np.ndarray | None = None  # painted, whole frame


def _paste(x: np.ndarray, it: Item) -> None:
    if it.alpha is None:
        return
    h, w = it.alpha.shape
    win = x[it.y0 : it.y0 + h, it.x0 : it.x0 + w]
    a = it.alpha[: win.shape[0], : win.shape[1], None].astype(np.float32)
    col = it.colour[: win.shape[0], : win.shape[1]].astype(np.float32)
    win[...] = np.where(a > 0, win * (1 - a) + col * a, win)


def _window(shape, cy, cx, h, w):
    y0 = int(np.clip(round(cy - h / 2), 4, max(4, shape[0] - h - 4)))
    x0 = int(np.clip(round(cx - w / 2), 4, max(4, shape[1] - w - 4)))
    return y0, x0


def _object_item(x, pid, cls, spec, objects, images: Path, L: int) -> Item:
    """The object of a seeded draw, scaled so that the mark (its dilated alpha) has the class's size, centred on the spec's place."""
    rng = rng_of("or19", SEED, pid, cls)
    obj_id, mask_name = objects[int(rng.integers(0, len(objects)))]
    obj8 = np.asarray(Image.open(images / "images" / f"{obj_id}.jpg").convert("RGB"))
    alpha_n = _object_alpha(images / "masks" / mask_name, (obj8.shape[1], obj8.shape[0]))
    frame = x.shape[0] * x.shape[1]
    if cls in THICK:
        target, measure = THICK[cls] * L, O.thickness
        d = max(2.0, 0.12 * target)
    else:
        target = float(rng.uniform(*AREA[cls])) * frame
        measure = lambda m: float(m.sum())
        d = 0.0 if cls == "tight" else float(np.clip(rng.uniform(0.06, 0.16) * math.sqrt(target), 6.0, 0.004 * L))
    lo, hi = 0.005, 20.0
    for _ in range(18):
        s = math.sqrt(lo * hi)
        _, soft = _scaled_object(obj8, alpha_n, s)
        p = int(d) + 3
        mark = ndi.distance_transform_edt(~np.pad(soft > 0.5, p)) <= d
        mark = ndi.binary_fill_holes(mark)
        v = measure(mark)
        if abs(v / target - 1) < 0.03:
            break
        lo, hi = (lo, s) if v > target else (s, hi)
    rgb, soft = _scaled_object(obj8, alpha_n, s)
    soft = np.pad(soft, p)
    rgb = np.pad(rgb, ((p, p), (p, p), (0, 0)), mode="edge")
    cy, cx = spec.y0 + spec.mask.shape[0] / 2, spec.x0 + spec.mask.shape[1] / 2
    y0, x0 = _window(x.shape[:2], cy, cx, *mark.shape)
    pasted = cls != "identity"
    return Item(f"{pid}-{cls}", cls, y0, x0, soft.astype(np.float32) if pasted else None, lin_object(rgb) if pasted else None, mark,
                {"object": obj_id, "scale": s, "dilation_px": d, "place": spec.meta})


def _thin_item(x, pid, spec, L: int) -> Item:
    """A synthetic wire, hair or scratch along the seeded stroke: 2 to 6 px wide per 3000 px of long edge."""
    rng = rng_of("or19", SEED, pid, "thin-colour")
    m = spec.mask
    pad = 8
    m = np.pad(m, pad)
    soft = ndi.gaussian_filter(m.astype(np.float32), 0.8)
    d = float(rng.uniform(1.0, 2.0)) * max(1.0, L / 3000.0)
    mark = ndi.distance_transform_edt(~(soft > 0.25)) <= d
    y0, x0 = _window(x.shape[:2], spec.y0 + spec.mask.shape[0] / 2, spec.x0 + spec.mask.shape[1] / 2, *m.shape)
    tone = float(rng.choice([0.02, 0.05, 0.35, 0.6]))
    col = np.ones(m.shape + (3,), np.float32) * np.float32(tone * EXPOSE) * (1 + 0.08 * rng.standard_normal(m.shape))[..., None].astype(np.float32)
    return Item(f"{pid}-thin", "thin", y0, x0, soft, col, mark, {"tone": tone, "dilation_px": d})


def _box(it: Item, grow: float) -> tuple[float, float, float, float]:
    h, w = it.mark.shape
    g = grow * max(h, w)
    return it.y0 - g, it.y0 + h + g, it.x0 - g, it.x0 + w + g


def _overlap(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def class_items(x: np.ndarray, pid: str, objects: list, images: Path, classes: list[str]) -> list[Item]:
    """One item per class, no two within a third of their size of each other. Places come from the seeded, screened draws of
    the full-resolution bench (not clipped, black or flat)."""
    h, w = x.shape[:2]
    L = max(h, w)
    step = max(1, L // 1000)
    g = gray_of(x, step)
    out: list[Item] = []
    for cls in sorted(classes, key=lambda c: ["large", "structure", "tight", "medium", "identity", "small", "thin", "mid", "tiny"].index(c)):
        base = {"tiny": "small", "mid": "small", "identity": "medium", "tight": "medium"}.get(cls, cls)
        for attempt in range(12):
            key = f"{pid}-{cls}-{attempt}"
            specs = RH.make_holes(key, (h, w), g, step, {base: 1}, seed=SEED, screen=True, multi_edge=True)
            if not specs:
                continue
            spec = specs[0]
            box = g[spec.y0 // step : (spec.y0 + spec.mask.shape[0]) // step + 1, spec.x0 // step : (spec.x0 + spec.mask.shape[1]) // step + 1]
            if np.median(box) < DARK:  # near black: neither the eye nor the metrics can tell anything there
                continue
            it = _thin_item(x, pid, spec, L) if cls == "thin" else _object_item(x, pid, cls, spec, objects, images, L)
            if any(_overlap(_box(it, 0.3), _box(o, 0.3)) for o in out):
                continue
            # tips=False: the strokes the recorded paste-and-recover run was painted with
            it.strokes, it.H = O.strokes_from_mask(it.mark, (h, w), (it.y0, it.x0), L, tips=False)
            out.append(it)
            break
    return out


def composite(x: np.ndarray, items: list[Item]) -> np.ndarray:
    c = x.copy()
    for it in items:
        _paste(c, it)
    return c


# ---------------------------------------------------------------------------------------------------------------
# Dust (section 9.2)
# ---------------------------------------------------------------------------------------------------------------

SENSOR_WIDTH_MM = {"sony": 35.9, "fuji": 23.5, "gfx": 43.8, "fivek": 30.0}
STACK_UM = 1500.0


def dust_disc(diameter_px: float, blur_px: float, opacity: float) -> np.ndarray:
    """The attenuation of a particle: its disc convolved with the aperture's blur disc, `opacity` at most (section 9.2)."""
    r_p, r_b = max(0.5, diameter_px / 2), max(0.5, blur_px / 2)
    n = int(math.ceil(r_p + r_b)) + 2
    ss = 4
    y, x = (np.mgrid[-n * ss : n * ss + 1, -n * ss : n * ss + 1]) / ss
    part = (x * x + y * y <= r_p * r_p).astype(np.float64)
    ker = (x * x + y * y <= r_b * r_b).astype(np.float64)
    ker /= ker.sum()
    from scipy.signal import fftconvolve

    c = fftconvolve(part, ker, mode="same")
    c = c[::ss, ::ss]
    return np.clip(c, 0, 1) * opacity


def dust_items(x: np.ndarray, pid: str, region: str, box: tuple[int, int, int, int], sensor_mm: float, count: int) -> list[dict]:
    """`count` particles inside `box = (y0, y1, x0, x1)`: diameters log-normal over 20 to 120 um, opacity 0.7 to 1, f/8 to
    f/22, with the Spot that covers each one."""
    h, w = x.shape[:2]
    L = max(h, w)
    pitch = sensor_mm * 1000.0 / L
    rng = rng_of("or19-dust", SEED, pid, region)
    out: list[dict] = []
    y0, y1, x0, x1 = box
    tries = 0
    while len(out) < count and tries < 400:
        tries += 1
        d_um = float(np.clip(math.exp(rng.normal(math.log(48), 0.5)), 20, 120))
        fnum = float(rng.choice([8.0, 11.0, 16.0, 22.0]))
        op = float(rng.uniform(0.7, 1.0))
        disc = dust_disc(d_um / pitch, STACK_UM / fnum / pitch, op)
        n = disc.shape[0]
        if y1 - y0 <= 4 * n or x1 - x0 <= 4 * n:
            continue
        cy, cx = int(rng.integers(y0 + 2 * n, y1 - 2 * n)), int(rng.integers(x0 + 2 * n, x1 - 2 * n))
        if any(math.hypot(cy - o["cy"], cx - o["cx"]) < 3 * n for o in out):
            continue
        radius_px = (d_um + STACK_UM / fnum) / pitch / 2 + 2
        out.append({"cy": cy, "cx": cx, "beta": disc, "d_um": d_um, "fnum": fnum, "opacity": op, "peak": float(disc.max()),
                    "radius_px": float(radius_px), "radius": float(np.clip(radius_px / L, 0.0005, 0.1)), "region": region})
    return out


def apply_dust(x: np.ndarray, items: list[dict]) -> np.ndarray:
    c = x.copy()
    for it in items:
        b = it["beta"]
        n = b.shape[0] // 2
        win = c[it["cy"] - n : it["cy"] - n + b.shape[0], it["cx"] - n : it["cx"] - n + b.shape[1]]
        win *= (1 - b[: win.shape[0], : win.shape[1], None]).astype(np.float32)
    return c


# ---------------------------------------------------------------------------------------------------------------
# Skin marks (section 9.3)
# ---------------------------------------------------------------------------------------------------------------

#: Width of a face, cheek to cheek, in millimetres: the scale of a mark on it.
FACE_MM = 140.0
MARKS = ("mole-small", "mole-large", "scar", "hair", "tattoo")


def _polyline_alpha(pts: list, width: float, shape: tuple[int, int]) -> np.ndarray:
    ss = 4
    img = Image.new("L", (shape[1] * ss, shape[0] * ss), 0)
    ImageDraw.Draw(img).line([(x * ss, y * ss) for x, y in pts], fill=255, width=max(1, int(round(width * ss))), joint="curve")
    return np.asarray(img.resize((shape[1], shape[0]), Image.BOX), np.float32) / 255.0


def skin_item(x: np.ndarray, pid: str, kind: str, at: tuple[float, float], face_w_px: float) -> Item:
    """A synthetic mark of `kind` at the point `at = (x, y)` (fractions of the frame) of a face `face_w_px` wide."""
    h, w = x.shape[:2]
    L = max(h, w)
    mm = face_w_px / FACE_MM
    rng = rng_of("or19-skin", SEED, pid, kind, at)
    cx, cy = at[0] * w, at[1] * h
    colour = None
    if kind.startswith("mole"):
        dia = (2.0 if kind == "mole-small" else 4.5) * mm
        half = int(dia) + 6
    elif kind == "tattoo":
        dia = 9.0 * mm
        half = int(dia) + 6
    elif kind == "scar":
        dia = 16.0 * mm
        half = int(dia / 2) + 8
    else:  # hair: a path of 150 to 400 px, no longer than the face is wide
        dia = min(face_w_px * 0.8, max(40.0, float(rng.uniform(150, 400)) * face_w_px / 1000.0))
        half = int(dia / 2) + 8
    y0, x0 = int(cy) - half, int(cx) - half
    size = (2 * half + 1, 2 * half + 1)
    under = x[y0 : y0 + size[0], x0 : x0 + size[1]]
    skin = np.median(under.reshape(-1, 3), axis=0)
    yy, xx = np.mgrid[0 : size[0], 0 : size[1]] - half
    if kind.startswith("mole"):
        ang = np.arctan2(yy, xx)
        r = dia / 2 * (1 + 0.08 * np.sin(3 * ang + rng.uniform(0, 6)))
        a = np.clip(r - np.hypot(yy, xx) + 0.5, 0, 1).astype(np.float32)
        a = ndi.gaussian_filter(a, max(0.6, 0.05 * dia)) * 0.95
        colour = under * np.array([0.34, 0.26, 0.24], np.float32)
        width = dia
    elif kind == "tattoo":
        star = []
        rot = rng.uniform(0, 6)
        for k in range(11):
            rr = dia / 2 * (1.0 if k % 2 == 0 else 0.45)
            star.append((half + rr * math.cos(rot + k * math.pi / 5), half + rr * math.sin(rot + k * math.pi / 5)))
        a = _polyline_alpha(star, max(1.5, 0.6 * mm), size) * 0.85
        colour = under * np.array([0.25, 0.33, 0.45], np.float32)
        width = dia
    else:
        ang = float(rng.uniform(0, math.pi))
        t = np.linspace(-0.5, 0.5, 60)
        wob = (0.04 if kind == "scar" else 0.12) * dia * np.sin(t * rng.uniform(4, 9) + rng.uniform(0, 6))
        pts = [(half + dia * s * math.cos(ang) - o * math.sin(ang), half + dia * s * math.sin(ang) + o * math.cos(ang)) for s, o in zip(t, wob)]
        width = max(1.2, 1.0 * mm) if kind == "scar" else float(rng.uniform(1.0, 2.0))
        a = _polyline_alpha(pts, width, size)
        if kind == "scar":
            a = ndi.gaussian_filter(a, 0.8) * 0.9
            lighter = bool(rng.integers(0, 2))
            colour = under * np.array([1.45, 1.25, 1.2] if lighter else [0.62, 0.50, 0.50], np.float32)
        else:
            a = a * 0.95
            colour = np.broadcast_to(skin * 0.18, under.shape).astype(np.float32)
    alpha = a.astype(np.float32)
    d = max(2.0, 0.6 * mm) if kind != "hair" else 3.0
    mark = ndi.distance_transform_edt(~(alpha > 0.1)) <= d
    mark = ndi.binary_fill_holes(mark)
    it = Item(f"{pid}-{kind}", kind, y0, x0, alpha, np.ascontiguousarray(colour), mark, {"at": at, "face_w_px": face_w_px, "width_px": float(width)})
    it.H = None
    return it
