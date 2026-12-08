#!/usr/bin/env python3
"""Draws the synthetic scenes of design/relight/ and writes every picture of html/assets/ (task RL-03). NOT PRODUCT CODE; design tooling only (AGENTS.md rule 6).

Two scenes, both made of simple shapes with KNOWN surfaces (the normals and the height are the shapes' own, analytic) and rendered in linear light with a base lighting:
  A. a stylised head and shoulders against a wall with a lamp (an ellipsoid head, nose, brow, cheeks, chin, ears, plain hair, neck and shoulders; nobody's likeness);
  B. an architectural street (two facades, a ground, a far wall with a tower, windows, a cornice, an awning, a lamp post, sky).
The node's surface is then ESTIMATED from the height alone as docs/36 section 3 says (source A: robust normalise, Gaussian, central differences, the guided filter on the
picture's luma), and the light is the maths of docs/36 section 4 (relight_ref.py). The display transform is a simple filmic curve and the sRGB encoding, not the product's.
Run:  python3 -I relight_demo.py      (numpy, scipy, PIL; about a minute)
"""
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, binary_dilation, binary_erosion

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import relight_ref as R  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "assets")
os.makedirs(A, exist_ok=True)
W, H = 1500, 1000
U = 1500.0
YS, XS = np.mgrid[0:H, 0:W]
X = (XS + 0.5) / U
Y = (YS + 0.5) / U
NUM = {}


# ---------------------------------------------------------------------------------------------------------------- display
def tone(x):
    x = np.maximum(x, 0)
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def srgb(y):
    return np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(np.maximum(y, 1e-9), 1 / 2.4) - 0.055)


def display(x):
    return np.clip(srgb(tone(x)), 0, 1)


def save(name, x, q=90):
    Image.fromarray((display(x) * 255 + 0.5).astype(np.uint8)).save(os.path.join(A, name), quality=q)


def save_grey(name, m, q=90):
    Image.fromarray((np.clip(m, 0, 1) * 255 + 0.5).astype(np.uint8)).save(os.path.join(A, name), quality=q)


def save_normals(name, n, sky=None):
    c = (n + 1.0) / 2.0
    if sky is not None:
        c = np.where(sky[..., None], np.array([0.5, 0.5, 1.0]) * 0.55, c)
    Image.fromarray((np.clip(c, 0, 1) * 255 + 0.5).astype(np.uint8)).save(os.path.join(A, name), quality=92)


def luma(x):
    return 0.2627 * x[..., 0] + 0.678 * x[..., 1] + 0.0593 * x[..., 2]


def sstep(a, b, x):
    return R.smoothstep(a, b, x)


def ang_err(n, nt, m):
    a = np.degrees(np.arccos(np.clip(np.sum(n * nt, -1), -1, 1)))
    return float(a[m].mean())


# ---------------------------------------------------------------------------------------------------------------- scene A: the head, by soft union of ellipsoids
TAU = 0.0025


class Ell:
    def __init__(self, c, r, alb, tag="", emis=None):
        self.c, self.r, self.alb, self.tag, self.emis = c, r, np.array(alb, float), tag, emis

    def eval(self):
        cx, cy, cz = self.c
        rx, ry, rz = self.r
        u = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2
        inside = u < 1.0
        s = np.sqrt(np.maximum(1.0 - u, 0.0))
        s2 = np.maximum(s, 0.03)
        z = np.where(inside, cz + rz * s, -1.0)
        gx = np.where(inside, -rz * (X - cx) / (rx * rx * s2), 0.0)
        gy = np.where(inside, -rz * (Y - cy) / (ry * ry * s2), 0.0)
        return z, gx, gy


class Rect:
    def __init__(self, x0, x1, y0, y1, z, alb, tag=""):
        self.b, self.z, self.alb, self.tag, self.emis = (x0, x1, y0, y1), z, np.array(alb, float), tag, None

    def eval(self):
        x0, x1, y0, y1 = self.b
        inside = (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)
        return np.where(inside, self.z, -1.0), np.zeros_like(X), np.zeros_like(X)


class Ring:
    """A thin ring standing proud of the face (a spectacle frame): flat top, so the gradient is 0."""
    def __init__(self, c, r, wd, z, alb, tag=""):
        self.c, self.r, self.wd, self.z, self.alb, self.tag, self.emis = c, r, wd, z, np.array(alb, float), tag, None

    def eval(self):
        u = np.sqrt(((X - self.c[0]) / self.r[0]) ** 2 + ((Y - self.c[1]) / self.r[1]) ** 2)
        inside = np.abs(u - 1.0) < self.wd
        return np.where(inside, self.z, -1.0), np.zeros_like(X), np.zeros_like(X)


def union(shapes):
    """Soft union of heights; the gradient of the soft maximum is the weighted mean of the shapes' gradients, so the normal is analytic."""
    ev = [s.eval() for s in shapes]
    zmax = np.maximum.reduce([e[0] for e in ev])
    ws = [np.exp((e[0] - zmax) / TAU) for e in ev]
    tot = np.sum(ws, axis=0)
    ws = [w / tot for w in ws]
    z = zmax + TAU * np.log(tot)
    gx = sum(w * e[1] for w, e in zip(ws, ev))
    gy = sum(w * e[2] for w, e in zip(ws, ev))
    return z, gx, gy, ws


def normals(gx, gy):
    n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def blob(cx, cy, rx, ry, soft=0.002):
    return sstep(1.0 + soft / min(rx, ry) * 4, 1.0 - soft / min(rx, ry) * 4, np.sqrt(((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2))


def stroke(points, width, mask=None):
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    d.line([(px * U, py * U) for px, py in points], fill=255, width=width, joint="curve")
    return np.asarray(im, float) / 255.0


def build_head(glasses=False, wisps=False, lamp=True, fine=True):
    """Returns the scene as a dict: lin (linear light), z (true height, long edges), n (true normals), person (mask), sky=None.
    `fine` False leaves out what a depth map would not see (the frame ridge and the wisps): that is the height the depth model is given."""
    hx, hy = 0.40, 0.27
    skin = (0.50, 0.33, 0.26)
    hair = (0.045, 0.033, 0.028)
    shirt = (0.06, 0.15, 0.21)
    wall = (0.36, 0.33, 0.29)
    sh = [
        Rect(-1.0, 2.0, -1.0, 2.0, 0.0, wall, "wall"),
        Ell((hx, 0.665, 0.09), (0.25, 0.16, 0.09), shirt, "body"),
        Ell((hx, 0.43, 0.10), (0.05, 0.085, 0.05), skin, "neck"),
        Ell((hx, hy, 0.13), (0.095, 0.125, 0.10), skin, "head"),
        Ell((hx - 0.097, 0.285, 0.10), (0.012, 0.03, 0.02), skin, "ear"),
        Ell((hx + 0.097, 0.285, 0.10), (0.012, 0.03, 0.02), skin, "ear"),
        Ell((hx, 0.285, 0.215), (0.016, 0.034, 0.03), skin, "nose"),
        Ell((hx - 0.045, 0.300, 0.208), (0.032, 0.026, 0.014), skin, "cheek"),
        Ell((hx + 0.045, 0.300, 0.208), (0.032, 0.026, 0.014), skin, "cheek"),
        Ell((hx, 0.235, 0.205), (0.07, 0.012, 0.03), skin, "brow"),
        Ell((hx, 0.355, 0.18), (0.03, 0.025, 0.035), skin, "chin"),
        Ell((hx, 0.225, 0.125), (0.105, 0.13, 0.108), skin, "hair"),
        Rect(0.075, 0.205, 0.075, 0.255, 0.03, (0.07, 0.05, 0.04), "frame"),
        Rect(0.085, 0.195, 0.085, 0.245, 0.034, (0.5, 0.4, 0.3), "canvas"),
    ]
    if lamp:
        sh += [Ell((0.80, 0.285, 0.075), (0.05, 0.05, 0.04), (0.8, 0.7, 0.5), "shade"), Rect(0.792, 0.808, 0.215, 0.24, 0.05, (0.03, 0.03, 0.03), "arm"), Rect(0.785, 0.815, 0.335, 0.365, 0.035, (0.05, 0.05, 0.05), "plate")]
    if glasses and fine:
        for sx in (-1, 1):
            sh.append(Ring((hx + sx * 0.036, 0.258), (0.0265, 0.0195), 0.075, 0.245, (0.03, 0.03, 0.03), "rim"))
        sh.append(Rect(hx - 0.011, hx + 0.011, 0.252, 0.258, 0.245, (0.03, 0.03, 0.03), "bridge"))
    z, gx, gy, ws = union(sh)
    tags = {}
    for s, w in zip(sh, ws):
        tags.setdefault(s.tag, np.zeros_like(z))
        tags[s.tag] = tags[s.tag] + w
    albedo = sum(w[..., None] * s.alb for s, w in zip(sh, ws))
    # glass in the frame: the rim ellipsoids are rings; the inside is the lens, at the face's level, with a faint tint (no height of its own)
    # the wall's plaster, the hairline, the face's features are painted (albedo only)
    wallw = tags["wall"]
    rng = np.random.default_rng(5)
    plaster = gaussian_filter(rng.normal(size=(H, W)), 14) * 0.9 + gaussian_filter(rng.normal(size=(H, W)), 2.0) * 0.18
    albedo = albedo * (1.0 + 0.30 * plaster[..., None] * wallw[..., None])
    c_canvas = np.where((X < 0.14)[..., None], np.array([0.62, 0.30, 0.16]), np.array([0.22, 0.34, 0.42]))
    albedo = np.where((tags["canvas"] > 0.5)[..., None], c_canvas * np.where(Y < 0.18, 1.0, 0.75)[..., None], albedo)
    # hair: the shape's weight plus a hairline across the forehead
    head_ok = np.clip(tags["head"] + tags["hair"], 0, 1)
    hl = sstep(0.004, -0.004, Y - (0.178 + 1.9 * (X - hx) ** 2)) * head_ok * (1 - np.clip(tags["ear"], 0, 1))
    hairm = np.clip(np.maximum(tags["hair"] * sstep(0.078, 0.092, np.abs(X - hx)) + tags["hair"] * sstep(0.170, 0.160, Y), hl), 0, 1)
    albedo = albedo * (1 - hairm[..., None]) + np.array(hair) * hairm[..., None]
    # skin features
    def paint(m, col, a=1.0):
        nonlocal albedo
        albedo = albedo * (1 - m[..., None] * a) + np.array(col) * (m[..., None] * a)
    for sx in (-1, 1):
        ex = hx + sx * 0.036
        paint(blob(ex, 0.262, 0.026, 0.017, 0.003) * (1 - hairm), skin, 0.0)
        paint(blob(ex, 0.262, 0.027, 0.018, 0.004) * 0.35 * (1 - hairm), (0.22, 0.12, 0.10))      # the socket's shade
        paint(blob(ex, 0.262, 0.0145, 0.0065, 0.002), (0.55, 0.52, 0.5))                         # white of the eye
        paint(blob(ex, 0.262, 0.0063, 0.0063, 0.0015), (0.03, 0.02, 0.015))                      # iris and pupil
        paint(blob(ex, 0.2335, 0.026, 0.0050, 0.002) * (1 - hairm) * 0.9, (0.05, 0.035, 0.03))   # eyebrow
        paint(blob(hx + sx * 0.011, 0.3125, 0.005, 0.0035, 0.0015), (0.2, 0.1, 0.08), 0.8)        # nostril
    paint(blob(hx, 0.3375, 0.022, 0.0042, 0.0015), (0.28, 0.10, 0.09))                           # lips
    paint(blob(hx, 0.3425, 0.014, 0.0028, 0.0012), (0.36, 0.16, 0.14), 0.7)
    shirt_collar = blob(hx, 0.47, 0.06, 0.04, 0.003) * tags["body"]
    paint(shirt_collar, (0.12, 0.26, 0.34), 0.8)
    # base lighting: open shade. A wide soft light from the right (az 75, el 30) and a cool ambient; no light from the left.
    lv = R.light_vector(75.0, 30.0)
    d_key = R.wrapped_lambert(normals(gx, gy), lv, 45.0)
    amb = 0.26 * np.array([0.92, 1.0, 1.12])
    key = 0.62 * np.array([1.0, 0.93, 0.84])
    lin = albedo * (amb + d_key[..., None] * key) * 0.55
    if lamp:
        em = np.clip(tags["shade"], 0, 1)
        nz = normals(gx, gy)[..., 2]
        glow = np.array([1.0, 0.70, 0.40])
        e = em[..., None] * (4.5 + 3.0 * nz[..., None]) * glow
        bloom = gaussian_filter(e, (22, 22, 0)) * 0.55 + gaussian_filter(e, (80, 80, 0)) * 0.55
        lin = lin * (1 - em[..., None]) + e + bloom
    person = np.clip(sum(tags[k] for k in ("body", "neck", "head", "ear", "nose", "cheek", "brow", "chin", "hair") if k in tags), 0, 1)
    if glasses:
        # a window reflected in each lens: a bright diagonal streak, painted over the lens (the depth map does not see it)
        for sx in (-1, 1):
            ex = hx + sx * 0.036
            lens = blob(ex, 0.258, 0.0245, 0.0175, 0.003)
            streak = lens * sstep(0.0, 0.012, 0.012 - np.abs((X - ex) * 0.9 + (Y - 0.258) * 0.55 + 0.004)) * (1.0 if sx < 0 else 0.6)
            lin = lin + streak[..., None] * np.array([1.4, 1.5, 1.7])
            lin = lin * (1 - 0.25 * lens[..., None]) + 0.0
    if wisps:
        rng2 = np.random.default_rng(11)
        im = np.zeros((H, W))
        for _ in range(26):
            a0 = rng2.uniform(math.radians(200), math.radians(335))  # angle around the head's top
            r0 = rng2.uniform(0.07, 0.115)
            px, py = hx + r0 * 0.9 * math.cos(a0) * 1.1, 0.225 + r0 * 1.0 * math.sin(a0) * 1.15
            pts = []
            dx, dy = math.cos(a0) * 1.0, math.sin(a0) * 1.0
            bend = rng2.uniform(-0.8, 0.8)
            L = rng2.uniform(0.03, 0.075)
            for k in range(14):
                t = k / 13.0
                ang = a0 + bend * t * 0.9
                pts.append((px + math.cos(ang) * L * t, py + math.sin(ang) * L * t))
            im = np.maximum(im, stroke(pts, 2))
        im = gaussian_filter(im, 0.6)
        wm = np.clip(im * 1.6, 0, 1) * (1 - np.clip(tags["head"] + tags["hair"], 0, 1)) * (1 if fine else 0)
        lin = lin * (1 - wm[..., None]) + np.array(hair) * 1.1 * wm[..., None]
    n = normals(gx, gy)
    return dict(lin=lin, z=z, n=n, person=person, sky=None, tags=tags)


# ---------------------------------------------------------------------------------------------------------------- scene B: the street, planar regions with analytic normals
def poly(points):
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).polygon([(px * U, py * U) for px, py in points], fill=255)
    return np.asarray(im) > 127


def build_street(fine=True):
    z = np.zeros((H, W))
    gx = np.zeros((H, W))
    gy = np.zeros((H, W))
    alb = np.zeros((H, W, 3))
    sky = np.ones((H, W), bool)
    rng = np.random.default_rng(9)
    tex = gaussian_filter(rng.normal(size=(H, W)), 1.5) * 0.12 + gaussian_filter(rng.normal(size=(H, W)), 9) * 0.10
    # regions (painter's order)
    left = poly([(0, 0), (0.40, 0.19), (0.40, 0.37), (0, 0.60)])
    right = poly([(1.0, 0), (0.60, 0.19), (0.60, 0.37), (1.0, 0.60)])
    ground = poly([(0, 0.60), (0.40, 0.37), (0.60, 0.37), (1.0, 0.60), (1.0, 0.667), (0, 0.667)])
    back = poly([(0.40, 0.19), (0.60, 0.19), (0.60, 0.37), (0.40, 0.37)])
    tower = poly([(0.465, 0.06), (0.535, 0.06), (0.535, 0.19), (0.465, 0.19)])
    roof = poly([(0.455, 0.07), (0.545, 0.07), (0.50, 0.0)])
    pole = poly([(0.768, 0.22), (0.778, 0.22), (0.778, 0.60), (0.768, 0.60)])
    def put(m, zf, gxv, gyv, col):
        nonlocal z, gx, gy, alb, sky
        z = np.where(m, zf, z)
        gx = np.where(m, gxv, gx)
        gy = np.where(m, gyv, gy)
        alb = np.where(m[..., None], col, alb)
        sky = sky & ~m
    zl = 0.02 + (0.40 - X) * 0.62
    zr = 0.02 + (X - 0.60) * 0.62
    zg = 0.02 + (Y - 0.37) * 0.9
    put(back, 0.02, 0.0, 0.0, np.array([0.42, 0.37, 0.31]))
    put(tower, 0.015, 0.0, 0.0, np.array([0.30, 0.27, 0.24]))
    put(roof, 0.03 + (0.07 - Y) * 0.6, 0.0, -0.6, np.array([0.10, 0.10, 0.12]))
    put(left, zl, -0.62, 0.0, np.array([0.47, 0.31, 0.19]))
    put(right, zr, 0.62, 0.0, np.array([0.30, 0.33, 0.37]))
    put(ground, zg, 0.0, 0.9, np.array([0.24, 0.225, 0.21]))
    alb = alb * (1 + tex[..., None] * np.where(ground[..., None], 1.6, 1.0))
    # windows (recessed), a cornice (proud), an awning, a pole
    def wall_param(side):
        # the wall's own frame: a coordinate s along the wall (distance from the vanishing point, geometric columns) and v down it
        return None
    def win_polys(side):
        out = []
        d = [0.40 * 0.72 ** k for k in range(0, 8)]
        xs = [0.40 - dd for dd in d] if side == "L" else [0.60 + dd for dd in d]
        for k in range(len(xs) - 1):
            xa, xb = xs[k], xs[k + 1]
            for row in (0.10, 0.38, 0.62):
                x0, x1 = (xa + 0.22 * (xb - xa), xa + 0.78 * (xb - xa))
                for xx in (x0, x1):
                    pass
                def yt(x, v):
                    dx = (0.40 - x) if side == "L" else (x - 0.60)
                    top = 0.19 - dx * 0.475
                    bot = 0.37 + dx * 0.575
                    return top + (bot - top) * v
                v0, v1 = row, row + 0.20
                out.append([(x0, yt(x0, v0)), (x1, yt(x1, v0)), (x1, yt(x1, v1)), (x0, yt(x0, v1))])
        return out
    for side, plane_z, col in (("L", zl, np.array([0.05, 0.06, 0.08])), ("R", zr, np.array([0.04, 0.05, 0.07]))):
        for pts in win_polys(side):
            m = poly(pts) & (left if side == "L" else right)
            if fine:
                z = np.where(m, plane_z - 0.012, z)
            alb = np.where(m[..., None], col * (1.0 + 4.0 * gaussian_filter(m.astype(float), 6)[..., None] * 0), alb)
            # a pale sill under each window
    # cornice: the top 4 % of each wall stands 0.02 proud
    for side, wallm, plane_z in (("L", left, zl), ("R", right, zr)):
        dx = (0.40 - X) if side == "L" else (X - 0.60)
        top = 0.19 - dx * 0.475
        bot = 0.37 + dx * 0.575
        v = (Y - top) / (bot - top)
        cm = wallm & (v < 0.045)
        z = np.where(cm, plane_z + 0.02, z)
        alb = np.where(cm[..., None], alb * 1.25, alb)
    # an awning on the right wall's ground floor: tilts up and out
    dxr = X - 0.60
    topr = 0.19 - dxr * 0.475
    botr = 0.37 + dxr * 0.575
    vr = (Y - topr) / (botr - topr)
    aw = right & (vr > 0.80) & (vr < 0.90) & (dxr > 0.12)
    z = np.where(aw, zr + 0.03 + (vr - 0.80) * 0.55, z)
    gy = np.where(aw, 0.0, gy)
    gy = np.where(aw, -0.0, gy)
    alb = np.where(aw[..., None], np.array([0.55, 0.12, 0.10]) * (1 + 0.15 * np.sin(XS / 9.0))[..., None], alb)
    # lamp post (a thin cylinder: height from its own round section)
    pc = pole
    rr = np.abs((X - 0.773) / 0.005)
    z = np.where(pc, 0.20 + 0.01 * np.sqrt(np.maximum(1 - rr**2, 0)) if fine else z, z)
    gx = np.where(pc, np.where(fine, -0.01 * (X - 0.773) / (0.005**2) / np.sqrt(np.maximum(1 - rr**2, 0.03)), gx), gx)
    gy = np.where(pc, 0.0, gy)
    alb = np.where(pc[..., None], np.array([0.03, 0.03, 0.035]), alb)
    n = normals(gx, gy)
    # sky: clouds with a bright horizon (linear light, brighter than the walls)
    cl = gaussian_filter(rng.normal(size=(H, W)), 40) * 0.5 + gaussian_filter(rng.normal(size=(H, W)), 12) * 0.12
    base = np.stack([0.85 + 0.0 * Y, 1.15 + 0.0 * Y, 1.80 + 0.0 * Y], -1) * (1.0 + 0.9 * np.clip(Y / 0.2, 0, 1))[..., None] * 0.9
    skycol = base * (1.0 + 1.6 * np.clip(cl, -0.2, 0.5))[..., None]
    # base lighting: a low sun from the upper right; the right wall is in shade
    lv = R.light_vector(62.0, 48.0)
    d_key = R.wrapped_lambert(n, lv, 8.0)
    amb = 0.30 * np.array([0.85, 0.95, 1.12])
    key = 0.95 * np.array([1.0, 0.92, 0.78])
    lin = alb * (amb + d_key[..., None] * key)
    lin = np.where(sky[..., None], skycol, lin)
    # the windows catch a little sky
    return dict(lin=lin, z=np.where(sky, 0.0, z), n=np.where(sky[..., None], np.array([0, 0, 1.0]), n), person=None, sky=sky, fine=fine)


# ---------------------------------------------------------------------------------------------------------------- the node on a scene
def estimate_surface(scene, relief=50.0, depth_height=None, sky=None, grid=2):
    h = scene["z"] if depth_height is None else depth_height
    return R.surface(h, luma(scene["lin"]), relief=relief, sky=sky, grid=grid)


def relit(scene, n, dn, light, ev, temp=0.0, tint=0.0, m=None, sky=None):
    lm = R.light_map(n, dn, light, sky=sky)
    key = lm if m is None else lm * m
    return R.apply_node(scene["lin"], key, ev=ev, temp=temp, tint=tint), lm, key


def ball(az, el, soft=20.0, temp=0.0, tint=0.0, size=256):
    """The light ball: a shaded sphere lit by the node's own maths (wrapped Lambert), tinted by the trims. RGBA, transparent outside."""
    s = size
    yy, xx = np.mgrid[0:s, 0:s]
    px = (xx + 0.5 - s / 2) / (s / 2 - 3)
    py = (yy + 0.5 - s / 2) / (s / 2 - 3)
    r2 = px * px + py * py
    inside = r2 < 1.0
    nz = np.sqrt(np.maximum(1 - r2, 0.0))
    n = np.stack([px, py, nz], -1)
    lm = R.wrapped_lambert(n, R.light_vector(az, el), soft)
    gain = R.trim_gain(temp, tint)
    rad = (0.012 + 0.50 * lm[..., None]) * gain
    rgb = display(rad)
    edge = np.clip((1.0 - np.sqrt(r2)) * (s / 2 - 3) + 0.5, 0, 1)
    a = np.where(inside, 1.0, edge * (r2 < 1.1))
    out = np.concatenate([rgb, a[..., None]], -1)
    Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA").save(os.path.join(A, f"ball-{int(az)}-{int(el)}-{int(temp)}.png"))


def cone_overlay(dn, n, light, name):
    """The outline of a Spot's cone at the surface: the outer cone (where K = 0) and the inner cone (where K = 1), dashed, as a transparent PNG."""
    s = {**R.DEFAULT_LIGHT, **light}
    h, w = dn.shape
    u = float(max(h, w))
    hp = s["relief"] / 100.0 * 0.5
    ys, xs = np.mgrid[0:h, 0:w]
    p = np.stack([(xs + 0.5) / u, (ys + 0.5) / u, hp * dn], -1)
    pl = np.array([s["pos"][0] * w / u, s["pos"][1] * h / u, hp + s["height"] / 100.0])
    d = pl - p
    lv = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
    tx, ty = int(s["target"][0] * w), int(s["target"][1] * h)
    pt = np.array([(tx + 0.5) / u, (ty + 0.5) / u, hp * dn[ty, tx]])
    a = (pt - pl) / np.linalg.norm(pt - pl)
    cosang = np.sum(-lv * a, -1)
    th_o = math.radians(s["beam"] / 2)
    th_i = th_o * (1 - s["edge"] / 100)
    img = np.zeros((h, w, 4))
    ang = np.arctan2(ys - ty, xs - tx)
    for th, alpha, dash in ((th_o, 1.0, 36), (th_i, 0.55, 72)):
        m = cosang >= math.cos(th)
        edge = binary_dilation(m, iterations=2) & ~binary_erosion(m, iterations=1)
        on = (np.floor((ang + math.pi) / (2 * math.pi) * dash).astype(int) % 2) == 0
        sel = edge & on
        blk = binary_dilation(sel, iterations=2)
        img[blk] = [0, 0, 0, 0.45 * alpha]
        img[sel] = [1, 1, 1, alpha]
    Image.fromarray((img * 255 + 0.5).astype(np.uint8), "RGBA").save(os.path.join(A, name))


def crop(name_in, x0, y0, w, h, scale=2, name_out=None):
    im = Image.open(os.path.join(A, name_in)).crop((x0, y0, x0 + w, y0 + h)).resize((w * scale, h * scale), Image.LANCZOS)
    im.save(os.path.join(A, name_out), quality=92)


# ---------------------------------------------------------------------------------------------------------------- main
def main():
    # ---- A. the head
    sa = build_head()
    save("head-base.jpg", sa["lin"])
    la = luma(sa["lin"])
    n_est, dn_est = estimate_surface(sa)
    NUM["head_mean_angular_error_deg"] = round(ang_err(n_est, sa["n"], (sa["z"] > 0.02)), 2)
    save_normals("head-surface.jpg", n_est)
    save_normals("head-surface-true.jpg", sa["n"])
    person = gaussian_filter(sa["person"], 1.0)
    fill = dict(type="directional", az=315.0, el=45.0, softness=20.0, relief=50.0)
    p1, lm_a, key_none = relit(sa, n_est, dn_est, fill, +1.0)
    m1, _, _ = relit(sa, n_est, dn_est, fill, -1.0)
    p1p, _, key_p = relit(sa, n_est, dn_est, fill, +1.0, m=person)
    m1p, _, _ = relit(sa, n_est, dn_est, fill, -1.0, m=person)
    w0, _, _ = relit(sa, n_est, dn_est, fill, 0.0, temp=40.0, m=person)
    wb, _, _ = relit(sa, n_est, dn_est, fill, 1.0, temp=40.0, m=person)
    save("head-warm-only.jpg", w0)
    save("head-warm-both.jpg", wb)
    NUM["warm_only_luma_ratio_on_cheek"] = round(float(luma(w0)[((np.hypot((X - 0.355) / 0.03, (Y - 0.30) / 0.03) < 1) & (sa["tags"]["cheek"] > 0.5))].mean() / luma(sa["lin"])[((np.hypot((X - 0.355) / 0.03, (Y - 0.30) / 0.03) < 1) & (sa["tags"]["cheek"] > 0.5))].mean()), 3)
    save("head-p1.jpg", p1)
    save("head-m1.jpg", m1)
    save("head-p1-people.jpg", p1p)
    save("head-m1-people.jpg", m1p)
    save_grey("head-light.jpg", key_p)
    save_grey("head-light-nomask.jpg", lm_a)
    save_grey("head-light-m1.jpg", lm_a)
    # numbers on the left cheek, in linear light (the lit cheek of the fill)
    cheek = (np.hypot((X - 0.355) / 0.03, (Y - 0.30) / 0.03) < 1) & (sa["tags"]["cheek"] > 0.5)
    NUM["left_cheek_linear_base"] = round(float(luma(sa["lin"])[cheek].mean()), 4)
    NUM["left_cheek_linear_plus1"] = round(float(luma(p1p)[cheek].mean()), 4)
    NUM["left_cheek_linear_minus1"] = round(float(luma(m1p)[cheek].mean()), 4)
    NUM["left_cheek_key_mean"] = round(float(key_p[cheek].mean()), 3)
    # the warm Point light near the lamp
    point = dict(type="point", pos=(0.78, 0.43), height=5.0, reach=25.0, softness=20.0, relief=50.0)
    pt, lm_pt, _ = relit(sa, n_est, dn_est, point, +1.5, temp=40.0)
    save("head-point.jpg", pt)
    save_grey("head-point-light.jpg", lm_pt)
    # the recipe of docs/36 1.3 as written (Height 10, Reach 40): a wash, not a pool
    rec = dict(type="point", pos=(0.78, 0.43), height=10.0, reach=40.0, softness=20.0, relief=50.0)
    pr, lm_rec, _ = relit(sa, n_est, dn_est, rec, +1.5, temp=40.0)
    save("head-point-recipe.jpg", pr)
    NUM["point_recipe_share_of_frame_with_L_over_0.05"] = round(float((lm_rec > 0.05).mean()), 2)
    NUM["point_pool_share_of_frame_with_L_over_0.05"] = round(float((lm_pt > 0.05).mean()), 2)
    # Point's reach ring on the wall, in pixels (the radius at which L reaches 0 on the surface at the light's own place)
    big_r = max(0.02, 25 / 100 * 2)
    hp = 0.25
    px_, py_ = int(0.78 * W), int(0.43 * H)
    dz = hp + 0.05 - hp * dn_est[py_, px_]
    NUM["point_ring_radius_px"] = round(math.sqrt(max(big_r**2 - dz**2, 0)) * U)
    NUM["point_ring_radius_px_recipe"] = round(math.sqrt(max((0.8) ** 2 - (hp + 0.10 - hp * dn_est[py_, px_]) ** 2, 0)) * U)
    # the light ball, and a few for the states sheet
    ball(315, 45, 20, 0)
    ball(315, 45, 20, 40)
    ball(90, 20, 20, 0)
    ball(200, 70, 60, 0)
    ball(0, 90, 20, 0)
    ball(270, 8, 0, 0)

    # ---- B. the street
    sb = build_street()
    save("street-base.jpg", sb["lin"])
    skyb = sb["sky"]
    n_b, dn_b = estimate_surface(sb, sky=skyb)
    NUM["street_mean_angular_error_deg"] = round(ang_err(n_b, sb["n"], ~skyb & (sb["z"] > 0.0)), 2)
    save_normals("street-surface.jpg", n_b, sky=skyb)
    save_normals("street-surface-true.jpg", sb["n"], sky=skyb)
    spot = dict(type="spot", pos=(0.20, 0.12), target=(0.66, 0.80), height=25.0, reach=90.0, beam=45.0, edge=40.0, softness=20.0, relief=50.0)
    sp, lm_sp, _ = relit(sb, n_b, dn_b, spot, +2.0, sky=skyb)
    save("street-spot.jpg", sp)
    save_grey("street-spot-light.jpg", lm_sp)
    cone_overlay(dn_b, n_b, spot, "street-spot-cone.png")
    NUM["spot_sky_key_max"] = float(lm_sp[skyb].max())

    # ---- the failure sheet: a depth map with the faults of a network's (coarse, soft, blind to thin things), through the same maths
    sg = build_head(glasses=True, wisps=True)
    sg_nofine = build_head(glasses=True, wisps=True, fine=False)
    save("fail-head-base.jpg", sg["lin"])
    z_blind = gaussian_filter(sg_nofine["z"], 7.0)
    n_f, dn_f = R.surface(z_blind, luma(sg["lin"]), relief=50.0, grid=2)
    pf, lm_f, _ = relit(sg, n_f, dn_f, fill, +1.0)
    save("fail-head-p1.jpg", pf)
    save_normals("fail-head-surface.jpg", n_f)
    ok_n, ok_dn = R.surface(sg["z"], luma(sg["lin"]), relief=50.0, grid=2)
    pok, _, _ = relit(sg, ok_n, ok_dn, fill, +1.0)
    save("fail-head-p1-truth.jpg", pok)
    NUM["fail_head_mean_angular_error_deg"] = round(ang_err(n_f, sg["n"], sg["z"] > 0.02), 2)
    # street, sky: the depth (and the sky group) as the network would give them: blurred, so the sky's edge is soft
    zb = gaussian_filter(np.where(skyb, 0.0, sb["z"]), 7.0)
    sky_est = zb <= 0.006
    n_s, dn_s = R.surface(zb, luma(sb["lin"]), relief=50.0, sky=sky_est, grid=2)
    ps, lm_s, _ = relit(sb, n_s, dn_s, dict(type="directional", az=290.0, el=40.0, softness=20.0, relief=50.0), +1.0, sky=sky_est)
    save("fail-street-p1.jpg", ps)
    save_normals("fail-street-surface.jpg", n_s, sky=sky_est)
    save("fail-street-base.jpg", sb["lin"])
    d_sky = (np.abs(luma(ps) - luma(sb["lin"])) / np.maximum(luma(sb["lin"]), 1e-3))
    NUM["fail_sky_pixels_changed_over_5pct"] = int(((d_sky > 0.05) & skyb).sum())
    NUM["fail_sky_share_changed"] = round(float(((d_sky > 0.05) & skyb).sum() / skyb.sum()), 4)
    # crops (3:2): the hair edge, the glasses, the sky and roofline
    names = ["fail-head-base", "fail-head-p1", "fail-head-surface", "fail-street-base", "fail-street-p1", "fail-street-surface"]
    for nm in names[:3]:
        crop(nm + ".jpg", 345, 90, 330, 220, 2, nm + "-hair.jpg")
        crop(nm + ".jpg", 450, 340, 240, 160, 3, nm + "-glasses.jpg")
    for nm in names[3:]:
        crop(nm + ".jpg", 555, 20, 390, 260, 2, nm + "-sky.jpg")
    json.dump(NUM, open(os.path.join(A, "numbers.json"), "w"), indent=1)
    with open(os.path.join(A, "numbers.txt"), "w") as f:
        for k, v in NUM.items():
            f.write(f"{k} {v}\n")
    print(json.dumps(NUM, indent=1))


if __name__ == "__main__":
    main()
