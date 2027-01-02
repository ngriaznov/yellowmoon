"""The comparisons: CIEDE2000, the warp by OpenCV, the offset of small patches and the fit of a line."""

from __future__ import annotations

import math

import cv2
import numpy as np

# Linear sRGB to XYZ, D65.
SRGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
WHITE_D65 = SRGB_TO_XYZ.sum(axis=1)


def srgb_decode(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def srgb_encode(v):
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(np.maximum(v, 0.0031308), 1 / 2.4) - 0.055)


def lab(srgb: np.ndarray) -> np.ndarray:
    """CIELAB (D65) of encoded sRGB in 0..1, RGB order."""
    t = srgb_decode(srgb) @ SRGB_TO_XYZ.T / WHITE_D65
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def delta_e2000(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """CIEDE2000 between two arrays of Lab, after Sharma, Wu and Dalal (2005)."""
    L1, a1, b1 = a[..., 0], a[..., 1], a[..., 2]
    L2, a2, b2 = b[..., 0], b[..., 1], b[..., 2]
    cm = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(cm**7 / (cm**7 + 25.0**7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1, c2 = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1 = np.degrees(np.arctan2(b1, a1p)) % 360
    h2 = np.degrees(np.arctan2(b2, a2p)) % 360
    grey = c1 * c2 == 0
    dh = h2 - h1
    dh = np.where(dh > 180, dh - 360, dh)
    dh = np.where(dh < -180, dh + 360, dh)
    dh = np.where(grey, 0, dh)
    dL, dC = L2 - L1, c2 - c1
    dH = 2 * np.sqrt(c1 * c2) * np.sin(np.radians(dh / 2))
    Lm, Cm = (L1 + L2) / 2, (c1 + c2) / 2
    total = h1 + h2
    hm = np.where(np.abs(h1 - h2) <= 180, total / 2, np.where(total < 360, (total + 360) / 2, (total - 360) / 2))
    hm = np.where(grey, total, hm)
    T = (
        1
        - 0.17 * np.cos(np.radians(hm - 30))
        + 0.24 * np.cos(np.radians(2 * hm))
        + 0.32 * np.cos(np.radians(3 * hm + 6))
        - 0.20 * np.cos(np.radians(4 * hm - 63))
    )
    sl = 1 + 0.015 * (Lm - 50) ** 2 / np.sqrt(20 + (Lm - 50) ** 2)
    sc = 1 + 0.045 * Cm
    sh = 1 + 0.015 * Cm * T
    rt = -2 * np.sqrt(Cm**7 / (Cm**7 + 25.0**7)) * np.sin(np.radians(60 * np.exp(-(((hm - 275) / 25) ** 2))))
    return np.sqrt((dL / sl) ** 2 + (dC / sc) ** 2 + (dH / sh) ** 2 + rt * (dC / sc) * (dH / sh))


INTERPOLATIONS = {"cubic": cv2.INTER_CUBIC, "lanczos4": cv2.INTER_LANCZOS4, "linear": cv2.INTER_LINEAR}


def warp(picture: np.ndarray, matrix: np.ndarray, size, interpolation: str = "cubic", linear: bool = True, samples: int = 2):
    """``cv2.warpPerspective`` of an encoded sRGB picture by ``matrix`` (continuous pixels to pixels).

    With ``linear`` the picture is decoded to linear light first and encoded again afterwards.
    ``warpPerspective`` takes one sample for each output pixel and so aliases where the map shrinks
    the picture; with ``samples`` above 1 the warp is made that many times larger each way and averaged
    down (``INTER_AREA``). OpenCV counts pixel centres as whole numbers, so the matrix is moved by half
    a pixel on both sides.
    """
    half = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])
    m = np.linalg.inv(half) @ np.diag([samples, samples, 1.0]) @ matrix @ half
    src = (srgb_decode(picture) if linear else picture).astype(np.float32)
    big = (size[0] * samples, size[1] * samples)
    out = cv2.warpPerspective(src, m, big, flags=INTERPOLATIONS[interpolation], borderMode=cv2.BORDER_REPLICATE)
    if samples > 1:
        out = cv2.resize(out, size, interpolation=cv2.INTER_AREA)
    return np.clip(srgb_encode(out) if linear else out, 0, 1)


def valid_mask(matrix: np.ndarray, src_size, out_size, margin: int = 8) -> np.ndarray:
    """Output pixels away from the border: ``margin`` from the output's edge and from the photo's edge."""
    w, h = out_size
    xs, ys = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    inv = np.linalg.inv(matrix)
    d = inv[2, 0] * xs + inv[2, 1] * ys + inv[2, 2]
    sx = (inv[0, 0] * xs + inv[0, 1] * ys + inv[0, 2]) / d
    sy = (inv[1, 0] * xs + inv[1, 1] * ys + inv[1, 2]) / d
    mask = (d > 0) & (sx > margin) & (sy > margin) & (sx < src_size[0] - margin) & (sy < src_size[1] - margin)
    mask[:margin] = mask[-margin:] = False
    mask[:, :margin] = mask[:, -margin:] = False
    return mask


def colour_difference(a: np.ndarray, b: np.ndarray, mask: np.ndarray):
    """Median and 99th percentile of CIEDE2000 over the mask (rows at a time, to spare memory)."""
    values = []
    for i in range(0, a.shape[0], 256):
        m = mask[i : i + 256]
        if m.any():
            values.append(delta_e2000(lab(a[i : i + 256][m]), lab(b[i : i + 256][m])).astype(np.float32))
    v = np.concatenate(values)
    return float(np.median(v)), float(np.percentile(v, 99))


def _shifted(big: np.ndarray, d, pad: int, size: int) -> np.ndarray:
    """``big[pad + y + d[1], pad + x + d[0]]`` for a ``size`` square, by Catmull-Rom.

    Written out because ``cv2.remap`` rounds its positions to 1/32 of a pixel.
    """
    out = big
    for axis, move in ((1, d[0]), (0, d[1])):
        whole = math.floor(move)
        t = move - whole
        w = (-0.5 * t**3 + t**2 - 0.5 * t, 1.5 * t**3 - 2.5 * t**2 + 1, -1.5 * t**3 + 2 * t**2 + 0.5 * t, 0.5 * t**3 - 0.5 * t**2)
        first = pad + whole - 1
        parts = [k * out.take(range(first + i, first + i + size), axis=axis) for i, k in enumerate(w)]
        out = sum(parts)
    return out


def patch_shift(a: np.ndarray, b: np.ndarray, x: int, y: int, size: int):
    """The shift ``d`` with ``b(p + d) = gain * a(p) + offset`` over one patch, by Gauss-Newton."""
    ref = a[y : y + size, x : x + size].astype(np.float64)
    pad = 6
    big = b[y - pad : y + size + pad, x - pad : x + size + pad].astype(np.float64)
    d = np.zeros(2)
    gain, offset = 1.0, 0.0
    for _ in range(20):
        moved = _shifted(big, d, pad, size)
        gy, gx = np.gradient(moved)
        j = np.stack([gx.ravel(), gy.ravel(), -ref.ravel(), -np.ones(ref.size)], axis=1)
        r = moved.ravel() - gain * ref.ravel() - offset
        step = np.linalg.lstsq(j, -r, rcond=None)[0]
        d += step[:2]
        gain += step[2]
        offset += step[3]
        if np.abs(d).max() > 3:
            return None
        if np.abs(step[:2]).max() < 1e-4:
            break
    return d


def patch_offsets(a: np.ndarray, b: np.ndarray, mask: np.ndarray, size: int = 64, most: int = 80):
    """Median and largest offset, in pixels, of textured patches of the two pictures' grey values."""
    ga, gb = a.mean(axis=2), b.mean(axis=2)
    h, w = ga.shape
    found = []
    for y in range(8, h - size - 8, size):
        for x in range(8, w - size - 8, size):
            if not mask[y - 4 : y + size + 4, x - 4 : x + size + 4].all():
                continue
            gy, gx = np.gradient(ga[y : y + size, x : x + size])
            # the weaker direction of the gradients: 0 for a flat patch or a single straight edge
            t = np.array([[np.mean(gx * gx), np.mean(gx * gy)], [np.mean(gx * gy), np.mean(gy * gy)]])
            weakest = np.linalg.eigvalsh(t)[0]
            if weakest > 2e-5:
                found.append((x, y))
    if len(found) > most:
        found = found[:: math.ceil(len(found) / most)]
    d = [patch_shift(ga, gb, x, y, size) for x, y in found]
    d = np.array([np.hypot(*v) for v in d if v is not None])
    if d.size == 0:
        return None, None, 0
    return float(np.median(d)), float(d.max()), int(d.size)


def clip_segment(p, q, width: float, height: float, margin: float = 15.0):
    """The part of the segment ``p q`` at least ``margin`` inside a picture, or None (Liang and Barsky)."""
    p, d = np.asarray(p, float), np.asarray(q, float) - np.asarray(p, float)
    lo, hi = 0.0, 1.0
    for axis, size in ((0, width), (1, height)):
        if abs(d[axis]) < 1e-9:
            if not margin <= p[axis] <= size - margin:
                return None
            continue
        a, b = sorted(((margin - p[axis]) / d[axis], (size - margin - p[axis]) / d[axis]))
        lo, hi = max(lo, a), min(hi, b)
    return (p + lo * d, p + hi * d) if hi > lo else None


def line_angle(grey: np.ndarray, p, q, search: int = 12, trim: float = 0.08):
    """The angle, in degrees, of a dark line expected from ``p`` to ``q`` (output pixels), and its error
    of position. Upright lines are read row by row, level ones column by column; 0 is upright or level.
    """
    upright = abs(q[1] - p[1]) >= abs(q[0] - p[0])
    img = grey if upright else grey.T
    if not upright:
        p, q = (p[1], p[0]), (q[1], q[0])
    (x0, y0), (x1, y1) = sorted((p, q), key=lambda v: v[1])
    rows = np.arange(math.ceil(y0 + trim * (y1 - y0)), math.floor(y1 - trim * (y1 - y0)))
    rows = rows[(rows >= 0) & (rows < img.shape[0])]
    centres, used = [], []
    for row in rows:
        x = x0 + (x1 - x0) * (row + 0.5 - y0) / (y1 - y0)
        a, b = int(x) - search, int(x) + search + 1
        if a < 0 or b > img.shape[1]:
            continue
        seg = img[row, a:b].astype(np.float64)
        dark = np.median(seg) - seg
        peak = int(dark.argmax())
        if dark[peak] < 0.05 or peak < 5 or peak > len(seg) - 6:
            continue
        window = np.clip(dark[peak - 5 : peak + 6] - 0.1 * dark[peak], 0, None)
        centres.append(a + peak - 5 + (window * np.arange(11)).sum() / window.sum() + 0.5)
        used.append(row + 0.5)
    if len(used) < 40:
        raise ValueError("the line was not found")
    used, centres = np.array(used), np.array(centres)
    slope, at = np.polyfit(used, centres, 1)
    expected = x0 + (x1 - x0) * (used - y0) / (y1 - y0)
    return math.degrees(math.atan(slope)), float(np.abs(slope * used + at - expected).max())
