"""The perspective correction of `docs/40-perspective.md` sections 2.1 to 2.5, written again here.

Nothing is taken from the Rust or the TypeScript. Coordinates are continuous (pixel ``i`` covers
``[i, i + 1)``), x to the right, y down. The *canvas* is the photo after the camera's orientation and
the person's quarter turns, ``W x H``. Everything below is centred on the middle of the canvas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DIAGONAL_35MM = 43.27
MIN_CORNER_W = 0.5
MAX_FACTOR = 2.0


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def rot_z(a: float) -> np.ndarray:
    """Clockwise on a y-down picture for a positive angle."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def translate(x: float, y: float) -> np.ndarray:
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], dtype=float)


def focal_px(f35: float, width: float, height: float) -> float:
    """Section 2.2: ``f35 * sqrt(W^2 + H^2) / 43.27`` (no lens crop, no in-camera crop)."""
    return f35 * math.hypot(width, height) / DIAGONAL_35MM


def apply(m: np.ndarray, points) -> np.ndarray:
    """Maps ``(n, 2)`` points with a 3 x 3 projective matrix."""
    p = np.atleast_2d(np.asarray(points, dtype=float))
    q = np.c_[p, np.ones(len(p))] @ m.T
    return q[:, :2] / q[:, 2:]


@dataclass(frozen=True)
class Settings:
    """What the person sets: the two angles in degrees, Amount in percent, Aspect, Straighten in degrees."""

    vertical: float = 0.0
    horizontal: float = 0.0
    amount: float = 100.0
    aspect: float = 0.0
    straighten: float = 0.0


@dataclass(frozen=True)
class Plan:
    """The correction on one canvas.

    ``matrix`` maps centred canvas pixels to centred crop-canvas pixels (the corrected picture);
    ``factor`` is ``g``: the crop canvas is ``g W x g H``. ``scale`` is how much of the two angles
    the limits of section 2.5 left (1 when no limit is met).
    """

    width: float
    height: float
    matrix: np.ndarray
    factor: float
    scale: float

    def to_crop_canvas(self) -> np.ndarray:
        """Canvas pixels to crop-canvas pixels, both with the origin in the top left corner."""
        gw, gh = self.factor * self.width, self.factor * self.height
        return translate(gw / 2, gh / 2) @ self.matrix @ translate(-self.width / 2, -self.height / 2)

    def shrink(self, steps: int = 16) -> float:
        """How many photo pixels one corrected pixel spans along an output axis, at most, over a lattice
        of the whole photo (for the report; the comparison does not use it)."""
        to_photo = np.linalg.inv(self.to_crop_canvas())
        worst = 0.0
        for x in np.linspace(0, self.width, steps + 1):
            for y in np.linspace(0, self.height, steps + 1):
                q = self.to_crop_canvas() @ (x, y, 1.0)
                w = to_photo @ (q / q[2])
                p = w[:2] / w[2]
                jacobian = (to_photo[:2, :2] - np.outer(p, to_photo[2, :2])) / w[2]
                worst = max(worst, float(np.linalg.norm(jacobian, axis=0).max()))
        return worst

    def window(self, rect) -> tuple[int, int, int, int]:
        """The whole pixels an export of ``rect`` (fractions of the crop canvas) holds, ``(x, y, w, h)``.

        An export is at full resolution: the size is the frame's size rounded, and the origin is rounded
        to a whole pixel and kept inside the crop canvas, so that one output pixel is one canvas pixel.
        """
        x, y, w, h = rect
        gw, gh = self.factor * self.width, self.factor * self.height
        whole = lambda v: math.floor(v + 0.5)  # noqa: E731
        ow, oh = max(whole(w * gw), 1), max(whole(h * gh), 1)
        x0 = min(max(whole(x * gw), 0), math.floor(max(gw - ow, 0)))
        y0 = min(max(whole(y * gh), 0), math.floor(max(gh - oh, 0)))
        return (x0, y0, ow, oh)

    def to_output(self, rect) -> np.ndarray:
        """Canvas pixels to pixels of an export of ``rect``."""
        x0, y0, _, _ = self.window(rect)
        return translate(-x0, -y0) @ self.to_crop_canvas()

    def outline(self) -> np.ndarray:
        """The photo's corners on the crop canvas, as fractions of it (top left first, clockwise)."""
        c = [(0, 0), (self.width, 0), (self.width, self.height), (0, self.height)]
        return apply(self.to_crop_canvas(), c) / [self.factor * self.width, self.factor * self.height]


def _turned(width, height, f, v, h, aspect):
    """``H``, the bounding box of ``H(photo)``, its least corner ``w`` over the centre's, and ``g``."""
    k = np.diag([f, f, 1.0])
    rot = rot_x(v) @ rot_y(h)
    m = k @ rot @ np.linalg.inv(k)
    corners = np.array([(x, y, 1.0) for x in (-width / 2, width / 2) for y in (-height / 2, height / 2)])
    q = corners @ m.T
    w_min = float((q[:, 2] / m[2, 2]).min())
    if w_min <= 0:
        return m, None, w_min, math.inf
    p = q[:, :2] / q[:, 2:]
    lo, hi = p.min(axis=0), p.max(axis=0)
    ax, ay = 2.0 ** (-aspect / 100), 2.0 ** (aspect / 100)
    factor = max(1.0, (hi[0] - lo[0]) * ax / width, (hi[1] - lo[1]) * ay / height)
    return m, (lo + hi) / 2, w_min, factor


def plan(settings: Settings, width: float, height: float, f: float) -> Plan:
    """Sections 2.1, 2.4 and 2.5: ``A . Straighten . H``, Straighten about the middle of ``H(photo)``'s box."""
    v = math.radians(settings.vertical * settings.amount / 100)
    h = math.radians(settings.horizontal * settings.amount / 100)

    def within(k):
        _, _, w_min, factor = _turned(width, height, f, k * v, k * h, settings.aspect)
        return w_min >= MIN_CORNER_W and factor <= MAX_FACTOR

    scale = 1.0
    if not within(1.0):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if within(mid) else (lo, mid)
        scale = lo
    m, centre, _, factor = _turned(width, height, f, scale * v, scale * h, settings.aspect)
    a = np.diag([2.0 ** (-settings.aspect / 100), 2.0 ** (settings.aspect / 100), 1.0])
    matrix = a @ rot_z(math.radians(settings.straighten)) @ translate(-centre[0], -centre[1]) @ m
    return Plan(width, height, matrix, factor, scale)


def inside_rect(p: Plan, centre=(0.5, 0.5), size: float = 0.97, shape: float = 1.0):
    """A frame ``(x, y, w, h)`` inside the corrected photo: the largest of the shape ``shape`` (its
    width over height on the crop canvas, as a multiple of the canvas's own) about a centre, times ``size``.
    """
    quad = p.outline()
    edges = []
    middle = quad.mean(axis=0)
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        n = np.array([b[1] - a[1], a[0] - b[0]])
        if n @ (middle - a) > 0:
            n = -n
        edges.append((n, float(n @ a)))
    cx, cy = centre
    rx, ry = (shape, 1.0) if shape <= 1 else (1.0, 1.0 / shape)
    t = math.inf
    for n, d in edges:
        room = d - n @ (cx, cy)
        if room <= 0:
            raise ValueError("the centre is outside the corrected photo")
        t = min(t, room / (abs(n[0]) * rx / 2 + abs(n[1]) * ry / 2))
    t = min(t, 2 * cx / rx, 2 * (1 - cx) / rx, 2 * cy / ry, 2 * (1 - cy) / ry) * size
    return (cx - t * rx / 2, cy - t * ry / 2, t * rx, t * ry)


def line_normal(p, q, f: float) -> np.ndarray:
    n = np.cross([p[0] / f, p[1] / f, 1.0], [q[0] / f, q[1] / f, 1.0])
    return n / np.linalg.norm(n)


def solve_lines(lines, f: float):
    """Section 2.3: ``(vertical, horizontal, straighten)`` in degrees from lines in centred canvas pixels.

    ``lines`` are ``(kind, p, q)`` with ``kind`` ``"vertical"`` or ``"level"``. Least squares with a
    pull of 1e-6 towards zero, damped Gauss-Newton; an angle the lines do not set is held at 0. Not the
    renderer's nine starts and limits: for lines of a real tilted camera, well inside the ranges.
    """
    kinds = [k for k, _, _ in lines]
    normals = [line_normal(p, q, f) for _, p, q in lines]
    if len(lines) == 1:
        free = [2]
    elif set(kinds) == {"vertical"}:
        free = [0, 2]
    elif set(kinds) == {"level"}:
        free = [1, 2]
    else:
        free = [0, 1, 2]

    def residuals(x):
        full = np.zeros(3)
        full[free] = x
        r = rot_z(full[2]) @ rot_x(full[0]) @ rot_y(full[1])
        res = [(r @ n)[1 if k == "vertical" else 0] for k, n in zip(kinds, normals)]
        return np.array(res + [1e-3 * v for v in x])

    x = np.zeros(len(free))
    damping = 1e-3
    cost = np.sum(residuals(x) ** 2)
    for _ in range(200):
        r = residuals(x)
        j = np.stack([(residuals(x + e) - residuals(x - e)) / 2e-6 for e in 1e-6 * np.eye(len(free))], axis=1)
        step = np.linalg.solve(j.T @ j + damping * np.eye(len(free)), -j.T @ r)
        new = np.sum(residuals(x + step) ** 2)
        if new < cost:
            x, cost, damping = x + step, new, damping / 10
        else:
            damping *= 10
        if np.linalg.norm(step) < 1e-12 or damping > 1e12:
            break
    full = np.zeros(3)
    full[free] = x
    return tuple(math.degrees(v) for v in full)
