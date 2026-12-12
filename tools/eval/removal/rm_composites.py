"""Paste-and-recover composites of the removal bench (docs/37 section 9.1). Pure function of a seed-list row and the
downloaded images: the same row always gives the same composite, byte for byte.

A composite is `C = alpha O + (1 - alpha) B` in linear light, with the hole `H` the dilated alpha (what a person would mark)
and the ground truth `B`. Classes: small, medium, large (hole area of the frame: up to 0.5 %, 0.5 to 3 %, 3 to 8 %), thin (a
synthetic wire, pole or hair), structure (the hole crosses a straight edge of `B`), identity (a mark on `B` with nothing
pasted) and tight (no dilation: the fringe stays).
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from rm_common import dilate_disc, lin_to_srgb8, srgb8_to_lin

#: Hole area as a fraction of the frame, per class (seeded uniform draw inside the range).
AREA_FRAC = {
    "small": (0.0020, 0.0050), "medium": (0.0070, 0.0280), "large": (0.0350, 0.0750),
    "structure": (0.0070, 0.0250), "identity": (0.0070, 0.0280), "tight": (0.0070, 0.0280),
}


@dataclass
class Composite:
    id: str
    cls: str
    comp8: np.ndarray  # (H, W, 3) uint8, what the methods see
    gt8: np.ndarray  # the background, the ground truth
    H: np.ndarray  # the person's mark
    meta: dict = field(default_factory=dict)


def read_seeds(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def line_segment(gray: np.ndarray) -> tuple[float, tuple[int, int, int, int] | None]:
    """Longest straight edge of a grey picture (0..1) by Canny and a probabilistic Hough transform: `(length, (x0, y0, x1, y1))`."""
    from skimage.feature import canny
    from skimage.transform import probabilistic_hough_line

    edges = canny(gray, sigma=2.0, low_threshold=0.04, high_threshold=0.12)
    segs = probabilistic_hough_line(edges, threshold=10, line_length=int(0.3 * gray.shape[1]), line_gap=4, rng=1)
    best, best_len = None, 0.0
    for (x0, y0), (x1, y1) in segs:
        ln = float(np.hypot(x1 - x0, y1 - y0))
        if ln > best_len:
            best, best_len = (x0, y0, x1, y1), ln
    return best_len, best


def _object_alpha(mask_png: Path, img_size: tuple[int, int]) -> np.ndarray:
    m = Image.open(mask_png).convert("L").resize(img_size, Image.BILINEAR)
    a = np.asarray(m, dtype=np.float64) / 255.0 > 0.5
    lab, n = ndi.label(a)
    if n > 1:
        sizes = ndi.sum(a, lab, range(1, n + 1))
        a = lab == (1 + int(np.argmax(sizes)))
    return ndi.binary_fill_holes(a)


def _scaled_object(obj: np.ndarray, alpha_bin: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
    """Crop the object to its box, scale by `s`; returns linear RGB `(h, w, 3)` and a soft alpha `(h, w)`."""
    ys, xs = np.nonzero(alpha_bin)
    y0, y1, x0, x1 = max(0, ys.min() - 3), ys.max() + 4, max(0, xs.min() - 3), xs.max() + 4
    rgb = Image.fromarray(obj[y0:y1, x0:x1])
    a = Image.fromarray((alpha_bin[y0:y1, x0:x1] * 255).astype(np.uint8))
    w2, h2 = max(4, int(round(rgb.width * s))), max(4, int(round(rgb.height * s)))
    resample = Image.LANCZOS if s < 1 else Image.BICUBIC
    rgb2 = np.asarray(rgb.resize((w2, h2), resample))
    a2 = np.asarray(a.resize((w2, h2), Image.BILINEAR), dtype=np.float64) / 255.0 > 0.5
    # a one-pixel erosion removes the halo of the original background that polygon masks leave, then a 1 to 2 px feather
    a2 = ndi.distance_transform_edt(a2) > 1.0
    soft = ndi.gaussian_filter(a2.astype(np.float64), 0.8)
    return srgb8_to_lin(rgb2), np.clip(soft, 0.0, 1.0)


def _hole_area(alpha_bin: np.ndarray, d: float) -> int:
    p = int(np.ceil(d)) + 2  # the dilation must not be cut by the crop
    return int(ndi.binary_fill_holes(dilate_disc(np.pad(alpha_bin, p), d)).sum())


def _thin_stroke(rng: np.random.Generator, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, dict]:
    """A synthetic wire, pole or hair: returns linear colour `(h, w, 3)` of the stroke and its coverage `(h, w)`."""
    h, w = shape
    kind = ["wire", "pole", "hair"][int(rng.integers(0, 3))]
    ss = 4
    img = Image.new("L", (w * ss, h * ss), 0)
    dr = ImageDraw.Draw(img)
    if kind == "wire":
        width = float(rng.uniform(2.0, 3.0))
        y0 = rng.uniform(0.25, 0.7) * h
        x0, x1 = rng.uniform(0.0, 0.2) * w, rng.uniform(0.6, 1.0) * w
        sag = rng.uniform(0.02, 0.08) * h
        xs = np.linspace(x0, x1, 200)
        t = (xs - x0) / (x1 - x0)
        ys = y0 + sag * (1 - (2 * t - 1) ** 2) + (rng.uniform(-0.1, 0.1) * h) * t
    elif kind == "pole":
        width = float(rng.uniform(4.0, 6.0))
        x0 = rng.uniform(0.2, 0.8) * w
        top, bot = rng.uniform(0.1, 0.3) * h, rng.uniform(0.6, 0.9) * h
        ys = np.linspace(top, bot, 100)
        xs = x0 + (ys - top) * rng.uniform(-0.04, 0.04)
    else:
        width = float(rng.uniform(1.5, 2.5))
        x0 = rng.uniform(0.2, 0.7) * w
        y0 = rng.uniform(0.15, 0.4) * h
        ln = rng.uniform(0.25, 0.4) * w
        t = np.linspace(0, 1, 160)
        ys = y0 + t * ln * rng.uniform(0.6, 1.0)
        xs = x0 + 0.04 * w * np.sin(t * rng.uniform(2.5, 5.0) * np.pi + rng.uniform(0, 6)) + t * ln * rng.uniform(-0.3, 0.3)
    pts = [(float(x) * ss, float(y) * ss) for x, y in zip(xs, ys)]
    dr.line(pts, fill=255, width=max(1, int(round(width * ss))))
    cov = np.asarray(img.resize((w, h), Image.BOX), dtype=np.float64) / 255.0
    if kind == "pole":
        base = rng.uniform(0.15, 0.45)
        tone = np.full((h, w), base)
    elif kind == "wire":
        tone = np.full((h, w), rng.uniform(0.02, 0.08))
    else:
        tone = np.full((h, w), rng.choice([0.02, 0.35, 0.6]))
    tone = tone * (1.0 + 0.08 * rng.standard_normal((h, w)))
    col = np.clip(tone, 0, 1)[..., None] * np.array([1.0, 0.97, 0.93])[None, None, :]
    return col, cov, {"kind": kind, "width_px": width}


def make_composite(row: dict, data: Path) -> Composite:
    """Build one composite from a seed-list row. `data` is `testdata/removal-bench`."""
    rng = np.random.default_rng(int(row["seed"]))
    cls = row["class"]
    bg8 = load_rgb(data / "images" / f"{row['background']}.jpg")
    h, w = bg8.shape[:2]
    bg = srgb8_to_lin(bg8)
    meta: dict = {"background": row["background"], "object": row["object"], "size": [w, h]}
    if cls == "thin":
        col, cov, info = _thin_stroke(rng, (h, w))
        meta.update(info)
        alpha = cov
        comp = bg * (1 - alpha[..., None]) + col * alpha[..., None]
        d = float(rng.uniform(1.0, 2.0))
        H = dilate_disc(alpha > 0.25, d)
        meta["dilation_px"] = d
    else:
        obj8 = load_rgb(data / "images" / f"{row['object']}.jpg")
        alpha_n = _object_alpha(data / "masks" / row["mask"], (obj8.shape[1], obj8.shape[0]))
        lo, hi = AREA_FRAC[cls]
        a_t = float(rng.uniform(lo, hi)) * h * w
        d = 0.0 if cls == "tight" else float(np.clip(rng.uniform(0.06, 0.16) * np.sqrt(a_t), 6.0, 20.0))
        native = float(alpha_n.sum())
        lo_s, hi_s = 0.02, 4.0
        for _ in range(14):  # bisection on the scale: the dilated hole's area grows with it
            s = float(np.sqrt(lo_s * hi_s))
            rgb_l, soft = _scaled_object(obj8, alpha_n, s)
            area = _hole_area(soft > 0.5, d)
            if abs(area / a_t - 1.0) < 0.02:
                break
            if area > a_t:
                hi_s = s
            else:
                lo_s = s
        rgb_l, soft = _scaled_object(obj8, alpha_n, s)
        oh, ow = soft.shape
        # position: inside the frame with the dilation and a margin; the structure class puts the centre on the longest straight edge
        pad = int(d) + 10
        if cls == "structure":
            ln, seg = line_segment(np.asarray(Image.fromarray(bg8).convert("L"), dtype=np.float64) / 255.0)
            meta["line_len_px"] = ln
            if seg is not None:
                tt = float(rng.uniform(0.25, 0.75))
                cx, cy = seg[0] + tt * (seg[2] - seg[0]), seg[1] + tt * (seg[3] - seg[1])
            else:
                cx, cy = rng.uniform(0, w), rng.uniform(0, h)
            x0 = int(round(cx - ow / 2))
            y0 = int(round(cy - oh / 2))
        else:
            x0 = int(rng.integers(pad, max(pad + 1, w - ow - pad)))
            y0 = int(rng.integers(pad, max(pad + 1, h - oh - pad)))
        x0 = int(np.clip(x0, pad, max(pad, w - ow - pad)))
        y0 = int(np.clip(y0, pad, max(pad, h - oh - pad)))
        alpha = np.zeros((h, w))
        col = np.zeros((h, w, 3))
        ys, xs = slice(y0, min(h, y0 + oh)), slice(x0, min(w, x0 + ow))
        alpha[ys, xs] = soft[: ys.stop - ys.start, : xs.stop - xs.start]
        col[ys, xs] = rgb_l[: ys.stop - ys.start, : xs.stop - xs.start]
        pasted = cls != "identity"
        if pasted:
            comp = bg * (1 - alpha[..., None]) + col * alpha[..., None]
        else:
            comp = bg.copy()
        H = dilate_disc(alpha > 0.5, d)
        meta.update({"scale": s, "dilation_px": d, "target_area_frac": a_t / (h * w), "offset": [x0, y0]})
    H = ndi.binary_fill_holes(H)
    comp8 = lin_to_srgb8(comp) if cls != "identity" else bg8.copy()
    if cls != "identity":
        # outside the pasted object's alpha the composite is the background bit for bit (no round trip through linear light)
        comp8 = np.where((alpha > 0)[..., None], comp8, bg8)
    meta["hole_frac"] = float(H.mean())
    return Composite(id=row["id"], cls=cls, comp8=comp8, gt8=bg8, H=H, meta=meta)
