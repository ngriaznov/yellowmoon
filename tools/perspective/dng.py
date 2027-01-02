"""A minimal linear DNG (uncompressed 16-bit RGB, camera RGB = linear sRGB) and the drawn scenes in it.

Written here so that the check needs nothing but Python, numpy and OpenCV: no download and no Rust to
make its photos. ``ym`` reads it like any other DNG.
"""

from __future__ import annotations

import struct

import cv2
import numpy as np

# XYZ (D65) to linear sRGB: the camera of these files sees linear sRGB.
COLOR_MATRIX = (3.2406, -1.5372, -0.4986, -0.9689, 1.8758, 0.0415, 0.0557, -0.2040, 1.0570)
BYTE, ASCII, SHORT, LONG, RATIONAL, SRATIONAL = 1, 2, 3, 4, 5, 10
WHITE = 65535


def _pack(kind, values):
    if kind == ASCII:
        return values.encode() + b"\0"
    if kind in (RATIONAL, SRATIONAL):
        fmt = "<2i" if kind == SRATIONAL else "<2I"
        return b"".join(struct.pack(fmt, round(v * 10000), 10000) for v in values)
    return struct.pack("<%d%s" % (len(values), {BYTE: "B", SHORT: "H", LONG: "I"}[kind]), *values)


def _ifd(entries, at):
    """One IFD placed at offset ``at``, its long values after it."""
    head = 2 + 12 * len(entries) + 4
    out, extra = struct.pack("<H", len(entries)), b""
    for tag, kind, values in sorted(entries):
        data = _pack(kind, values)
        count = len(data) if kind == ASCII else len(values)
        if len(data) <= 4:
            out += struct.pack("<HHI", tag, kind, count) + data.ljust(4, b"\0")
        else:
            out += struct.pack("<HHII", tag, kind, count, at + head + len(extra))
            extra += data + b"\0" * (len(data) % 2)
    return out + b"\0\0\0\0" + extra


def write_dng(path, linear: np.ndarray, orientation: int = 1, f35: int = 35) -> None:
    """Writes ``linear`` (H x W x 3 in 0..1, as stored in the sensor) with an EXIF orientation."""
    h, w, _ = linear.shape
    pixels = (np.clip(linear, 0, 1) * WHITE + 0.5).astype("<u2").tobytes()

    def entries(strip, exif):
        return [
            (254, LONG, [0]),
            (256, LONG, [w]),
            (257, LONG, [h]),
            (258, SHORT, [16, 16, 16]),
            (259, SHORT, [1]),
            (262, SHORT, [34892]),
            (271, ASCII, "Test"),
            (272, ASCII, "Drawn"),
            (273, LONG, [strip]),
            (274, SHORT, [orientation]),
            (277, SHORT, [3]),
            (278, LONG, [h]),
            (279, LONG, [len(pixels)]),
            (284, SHORT, [1]),
            (34665, LONG, [exif]),
            (50706, BYTE, [1, 4, 0, 0]),
            (50707, BYTE, [1, 1, 0, 0]),
            (50708, ASCII, "Test Drawn"),
            (50714, LONG, [0, 0, 0]),
            (50717, LONG, [WHITE] * 3),
            (50721, SRATIONAL, COLOR_MATRIX),
            (50728, RATIONAL, [1, 1, 1]),
            (50778, SHORT, [21]),
        ]

    exif_entries = [(41989, SHORT, [f35])]
    exif_at = 8 + len(_ifd(entries(0, 0), 8))
    strip_at = exif_at + len(_ifd(exif_entries, exif_at))
    with open(path, "wb") as fh:
        fh.write(b"II" + struct.pack("<HI", 42, 8))
        fh.write(_ifd(entries(strip_at, exif_at), 8))
        fh.write(_ifd(exif_entries, exif_at))
        fh.write(pixels)


def textured_scene(width: int, height: int, seed: int = 7) -> np.ndarray:
    """A deterministic picture with detail everywhere: coloured noise of several sizes, a few soft shapes."""
    rng = np.random.default_rng(seed)
    out = np.full((height, width, 3), 0.18, np.float32)
    for sigma, amount in ((1.6, 0.05), (5.0, 0.05), (24.0, 0.06)):
        n = rng.standard_normal((height, width, 3)).astype(np.float32)
        n = cv2.GaussianBlur(n, (0, 0), sigma)
        out += amount * n / n.std()
    for _ in range(40):
        c = (int(rng.integers(width)), int(rng.integers(height)))
        colour = tuple(float(v) for v in rng.uniform(0.03, 0.6, 3))
        r = int(rng.integers(min(width, height) // 40, min(width, height) // 10))
        cv2.circle(out, c, r, colour, -1, cv2.LINE_AA)
    return np.clip(cv2.GaussianBlur(out, (0, 0), 0.7), 0.01, 0.8)


def line_scene(width: int, height: int, lines, half_width: float = 2.0) -> np.ndarray:
    """Dark soft lines on mid grey. ``lines`` are ``((x0, y0), (x1, y1))`` in continuous pixels."""
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    xs += 0.5
    ys += 0.5
    out = np.full((height, width), 0.35, np.float32)
    for (ax, ay), (bx, by) in lines:
        dx, dy = bx - ax, by - ay
        t = np.clip(((xs - ax) * dx + (ys - ay) * dy) / (dx * dx + dy * dy), 0, 1)
        d = np.hypot(xs - ax - t * dx, ys - ay - t * dy)
        out -= 0.3 * np.exp(-((d / half_width) ** 2)) * (out > 0.05)
    return np.repeat(np.clip(out, 0.02, 1)[..., None], 3, axis=2)
