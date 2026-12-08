#!/usr/bin/env python3
"""Draws the synthetic scenes of design/relight/ and writes every picture of html/assets/ (tasks RL-03 and RL-03b). NOT PRODUCT CODE; design tooling only (AGENTS.md rule 6).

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
        Ell((hx, 0.445, 0.03), (0.05, 0.085, 0.04), skin, "neck"),             # set back, so the jaw overhangs it
        Ell((hx - 0.205, 0.64, 0.17), (0.052, 0.13, 0.06), shirt, "uarm"),       # the two upper arms stand proud of the body: a crease on each side
        Ell((hx + 0.205, 0.64, 0.17), (0.052, 0.13, 0.06), shirt, "uarm"),
        Ell((hx, hy, 0.13), (0.095, 0.125, 0.10), skin, "head"),
        Ell((hx - 0.097, 0.285, 0.10), (0.012, 0.03, 0.02), skin, "ear"),
        Ell((hx + 0.097, 0.285, 0.10), (0.012, 0.03, 0.02), skin, "ear"),
        Ell((hx, 0.288, 0.222), (0.018, 0.034, 0.044), skin, "nose"),          # a nose that stands out of the face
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
    # the eye sockets: a soft dent in the skin either side of the nose (height and slope, analytic), so the face has concave parts as a face does
    skin_w = np.clip(tags["head"] + tags["hair"] + tags["cheek"], 0, 1)
    for sx in (-1, 1):
        qx, qy = (X - (hx + sx * 0.036)) / 0.030, (Y - 0.262) / 0.020
        g = 0.016 * np.exp(-(qx**2 + qy**2)) * skin_w
        z = z - g
        gx = gx + g * 2.0 * qx / 0.030
        gy = gy + g * 2.0 * qy / 0.020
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
    person = np.clip(sum(tags[k] for k in ("body", "uarm", "neck", "head", "ear", "nose", "cheek", "brow", "chin", "hair") if k in tags), 0, 1)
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
SIGMA_NET = 2.0   # the softness of the stand-in for MoGe-2's output, in pixels of the 1500 px picture


def moge_planes(scene, radius=None, sigma=SIGMA_NET, grid=2):
    """A STAND-IN for MoGe-2's output made refined planes (docs/36 sections 3.2 and 3.6): the shapes' own normals and places, softened as a network's are (Gaussian `sigma`),
    on the network's grid (`grid` times smaller than the picture), then taken to the picture by the raster pass and the guided filter on the picture's luma (Refine edges 0.5:
    r = 0.4 % of the long edge, eps 3.2e-4). With `radius` the visibility plane v of section 4.7 is made on the grid too (a Fill with Occlusion above 0). Returns a dict of planes."""
    n_true, z, sky = scene["n"], scene["z"], scene["sky"]
    valid = np.ones((H, W), bool) if sky is None else ~sky
    ns = np.stack([gaussian_filter(n_true[..., c], sigma) for c in range(3)], -1)
    ns /= np.linalg.norm(ns, axis=-1, keepdims=True)
    zs = gaussian_filter(z, sigma)
    ng, zg, vg = ns[::grid, ::grid], zs[::grid, ::grid], valid[::grid, ::grid]
    pg, rho_g, _ = R.points_from_depth(zg, valid=vg)
    guide = R.logc4_encode(luma(scene["lin"]))
    r = max(2, int(round(0.004 * max(H, W))))
    eps = 3.2e-4

    def refine(plane_g, lo=None, hi=None):
        full = R.guided(R.zoom_to(plane_g, (H, W)), guide, r, eps)
        return full if lo is None else np.clip(full, lo, hi)

    nx, ny = refine(ng[..., 0]), refine(ng[..., 1])
    k = np.maximum(1.0, np.hypot(nx, ny))
    nx, ny = nx / k, ny / k
    nz = np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny))
    n = np.stack([nx, ny, nz], -1)
    rho = refine(np.where(vg, rho_g, 1.0), 0.05, 20.0)
    skyp = refine((~vg).astype(float), 0.0, 1.0)
    n = np.where((skyp > 0.5)[..., None], np.array([0.0, 0.0, 1.0]), n)
    out = dict(n=n, rho=rho, p=R.planes_to_points(rho), sky=skyp if sky is not None else None, grid=(ng, pg, vg, rho_g))
    if radius is not None:
        v_g = R.fill_visibility(pg, ng, vg, radius, rho=rho_g)
        out["vis"] = refine(v_g, 0.0, 1.0)
        out["vis_grid"] = v_g
    return out


def relit(scene, pl, light, ev, temp=0.0, tint=0.0, m=None):
    lm = R.light_map(pl["n"], light, p=pl["p"], sky=pl["sky"], vis=pl.get("vis"))
    key = lm if m is None else lm * m
    return R.apply_node(scene["lin"], key, ev=ev, temp=temp, tint=tint), lm, key


def ball(az, el, soft=20.0, temp=0.0, tint=0.0, size=256, spread=None):
    """The light ball: a shaded sphere lit by the node's own maths (wrapped Lambert; Fill's law when `spread` is given), tinted by the trims. RGBA, transparent outside."""
    s = size
    yy, xx = np.mgrid[0:s, 0:s]
    px = (xx + 0.5 - s / 2) / (s / 2 - 3)
    py = (yy + 0.5 - s / 2) / (s / 2 - 3)
    r2 = px * px + py * py
    inside = r2 < 1.0
    nz = np.sqrt(np.maximum(1 - r2, 0.0))
    n = np.stack([px, py, nz], -1)
    if spread is None:
        lm = R.wrapped_lambert(n, R.light_vector(az, el), soft)
    else:
        lm = R.fill_law(n, R.light_vector(az, el), spread)
    gain = R.trim_gain(temp, tint)
    rad = (0.012 + 0.50 * lm[..., None]) * gain
    rgb = display(rad)
    edge = np.clip((1.0 - np.sqrt(r2)) * (s / 2 - 3) + 0.5, 0, 1)
    a = np.where(inside, 1.0, edge * (r2 < 1.1))
    out = np.concatenate([rgb, a[..., None]], -1)
    name = f"ball-{int(az)}-{int(el)}-{int(temp)}.png" if spread is None else f"ballf-{int(az)}-{int(el)}-{int(spread)}.png"
    Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA").save(os.path.join(A, name))


def cone_overlay(pl, light, name):
    """The outline of a Spot's cone at the surface: the outer cone (where K = 0) and the inner cone (where K = 1), dashed, as a transparent PNG."""
    s = {**R.DEFAULT_LIGHT, **light}
    _, _, _, cosang = R.point_geometry(pl["p"], s, pl["sky"])
    tx, ty = int(s["target"][0] * W), int(s["target"][1] * H)
    th_o = math.radians(s["beam"] / 2)
    th_i = th_o * (1 - s["beam_edge"] / 100)
    ys, xs = np.mgrid[0:H, 0:W]
    img = np.zeros((H, W, 4))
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
    im = Image.open(os.path.join(A, name_in)).crop((x0, y0, x0 + w, y0 + h)).resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    im.save(os.path.join(A, name_out), quality=92)


def disc(cx_px, cy_px, r_px=6):
    return (XS - cx_px) ** 2 + (YS - cy_px) ** 2 < r_px**2


# ---------------------------------------------------------------------------------------------------------------- main
def main():
    # ---- A. the head
    sa = build_head()
    save("head-base.jpg", sa["lin"])
    pa = moge_planes(sa, radius=20.0)
    NUM["head_mean_angular_error_deg"] = round(ang_err(pa["n"], sa["n"], (sa["z"] > 0.02)), 2)
    save_normals("head-surface.jpg", pa["n"])
    save_normals("head-surface-true.jpg", sa["n"])
    person = gaussian_filter(sa["person"], 1.0)
    fill = dict(type="directional", az=315.0, el=45.0, softness=20.0)
    p1, lm_a, key_none = relit(sa, pa, fill, +1.0)
    m1, _, _ = relit(sa, pa, fill, -1.0)
    p1p, _, key_p = relit(sa, pa, fill, +1.0, m=person)
    m1p, _, _ = relit(sa, pa, fill, -1.0, m=person)
    w0, _, _ = relit(sa, pa, fill, 0.0, temp=40.0, m=person)
    wb, _, _ = relit(sa, pa, fill, 1.0, temp=40.0, m=person)
    save("head-warm-only.jpg", w0)
    save("head-warm-both.jpg", wb)
    cheek = (np.hypot((X - 0.355) / 0.03, (Y - 0.30) / 0.03) < 1) & (sa["tags"]["cheek"] > 0.5)
    NUM["warm_only_luma_ratio_on_cheek"] = round(float(luma(w0)[cheek].mean() / luma(sa["lin"])[cheek].mean()), 3)
    save("head-p1.jpg", p1)
    save("head-m1.jpg", m1)
    save("head-p1-people.jpg", p1p)
    save("head-m1-people.jpg", m1p)
    save_grey("head-light.jpg", key_p)
    save_grey("head-light-nomask.jpg", lm_a)
    save_grey("head-light-m1.jpg", lm_a)
    NUM["left_cheek_linear_base"] = round(float(luma(sa["lin"])[cheek].mean()), 4)
    NUM["left_cheek_linear_plus1"] = round(float(luma(p1p)[cheek].mean()), 4)
    NUM["left_cheek_linear_minus1"] = round(float(luma(m1p)[cheek].mean()), 4)
    NUM["left_cheek_key_mean"] = round(float(key_p[cheek].mean()), 3)

    # the warm Point light near the lamp: the recipe of docs/36 1.3 (Height 5, Reach 15, the default Reach), Height from the surface under the handle (section 4.2)
    point = dict(type="point", pos=(0.78, 0.43), height=5.0, reach=15.0, softness=20.0)
    pt, lm_pt, _ = relit(sa, pa, point, +1.5, temp=40.0)
    save("head-point.jpg", pt)
    save_grey("head-point-light.jpg", lm_pt)
    ppx, ppy = int(0.78 * W), int(0.43 * H)
    rho_h = float(pa["rho"][ppy, ppx])
    for hgt, rch in ((5, 10), (5, 15), (5, 25), (5, 40), (5, 60), (10, 15), (10, 40), (25, 15), (25, 60)):
        _, lm_t, _ = relit(sa, pa, dict(point, height=float(hgt), reach=float(rch)), +1.5, temp=40.0)
        NUM[f"point_h{hgt}_r{rch}_share_of_frame_with_L_over_0.05"] = round(float((lm_t > 0.05).mean()), 2)
        NUM[f"point_h{hgt}_r{rch}_peak_L"] = round(float(lm_t.max()), 2)
    NUM["point_ring_radius_px"] = round(math.sqrt(max((15 / 100 * 2) ** 2 - (5 / 100) ** 2, 0)) / rho_h * U)
    NUM["point_ring_radius_px_r25"] = round(math.sqrt(max((25 / 100 * 2) ** 2 - (5 / 100) ** 2, 0)) / rho_h * U)
    NUM["point_ring_radius_px_r60"] = round(math.sqrt(max((60 / 100 * 2) ** 2 - (5 / 100) ** 2, 0)) / rho_h * U)
    save("head-point-recipe.jpg", relit(sa, pa, dict(point, height=10.0, reach=40.0), +1.5, temp=40.0)[0])

    # the light balls
    ball(315, 45, 20, 0); ball(315, 45, 20, 40); ball(90, 20, 20, 0); ball(200, 70, 60, 0); ball(0, 90, 20, 0); ball(270, 8, 0, 0)
    ball(0, 0, spread=0); ball(0, 0, spread=100); ball(270, 30, spread=0); ball(0, 0, spread=30)

    # ---- Fill on the head: from above (az 0, el 0), Spread 0, Radius 20, Exposure +1 EV through a People row; Occlusion 0 against 60
    fl0 = dict(type="fill", fill_az=0.0, fill_el=0.0, spread=0.0, occlusion=0.0, radius=20.0)
    fl60 = dict(fl0, occlusion=60.0)
    f0, L0, k0 = relit(sa, pa, fl0, +1.0, m=person)
    f60, L60, k60 = relit(sa, pa, fl60, +1.0, m=person)
    save("head-fill-o0.jpg", f0)
    save("head-fill-o60.jpg", f60)
    fl100 = dict(fl0, occlusion=100.0)
    f100, L100, k100 = relit(sa, pa, fl100, +1.0, m=person)
    save("head-fill-o100.jpg", f100)
    save_grey("head-fill-light-o0.jpg", k0)
    save_grey("head-fill-light-o60.jpg", k60)
    save_grey("head-fill-vis.jpg", pa["vis"])
    f60all, _, _ = relit(sa, pa, fl60, +1.0)   # the same Fill with no People row, for the first picture of a new Fill node
    save("head-fill-o60-nomask.jpg", f60all)
    NUM["fill_vis_min"] = round(float(pa["vis"].min()), 3)
    NUM["fill_vis_mean_on_person"] = round(float((pa["vis"] * person).sum() / person.sum()), 3)
    spots = {  # (x, y) in pixels of the 1500 x 1000 picture
        "forehead": (600, 300), "cheek": (667, 450), "left_eye_socket": (546, 393), "right_eye_socket": (654, 393), "under_nose": (600, 490),
        "under_chin": (600, 600), "shoulder_top": (550, 800), "arm_body_crease": (815, 930), "wall": (1200, 600),
    }
    for nm, (x_, y_) in spots.items():
        d_ = disc(x_, y_, 6) & (person > 0.5 if nm != "wall" else True)
        if not d_.any():
            d_ = disc(x_, y_, 6)
        NUM[f"fill_{nm}_v"] = round(float(pa["vis"][d_].mean()), 3)
        NUM[f"fill_{nm}_L_o0"] = round(float(L0[d_].mean()), 3)
        NUM[f"fill_{nm}_L_o60"] = round(float(L60[d_].mean()), 3)
        NUM[f"fill_{nm}_stops_o0"] = round(float(np.log2(luma(f0)[d_].mean() / luma(sa["lin"])[d_].mean())), 3)
        NUM[f"fill_{nm}_stops_o60"] = round(float(np.log2(luma(f60)[d_].mean() / luma(sa["lin"])[d_].mean())), 3)
    # Fill with Spread 100 and with Occlusion 100 for the notes
    for nm, (x_, y_) in spots.items():
        NUM[f"fill_{nm}_L_o100"] = round(float(L100[disc(x_, y_, 6)].mean()), 3)
    NUM["fill_under_nose_L_spread100_o0"] = round(float(R.light_map(pa["n"], dict(fl0, spread=100.0))[disc(600, 490, 6)].mean()), 3)
    d_stops = np.log2(np.maximum(luma(f60), 1e-6) / np.maximum(luma(f0), 1e-6))
    NUM["fill_o60_vs_o0_stops_min_on_person"] = round(float(d_stops[person > 0.5].min()), 3)
    NUM["fill_o60_vs_o0_stops_p1_on_person"] = round(float(np.percentile(d_stops[person > 0.5], 1)), 3)
    save_grey("head-fill-diff.jpg", np.clip(-d_stops / 0.25, 0, 1))   # what Occlusion 60 takes away, in stops: white is a quarter of a stop
    crop("head-fill-o0.jpg", 420, 300, 360, 240, 1.22, "fill-crop-face-o0.jpg")
    crop("head-fill-o60.jpg", 420, 300, 360, 240, 1.22, "fill-crop-face-o60.jpg")
    crop("head-fill-o0.jpg", 420, 470, 360, 240, 1.22, "fill-crop-chin-o0.jpg")
    crop("head-fill-o60.jpg", 420, 470, 360, 240, 1.22, "fill-crop-chin-o60.jpg")
    crop("head-fill-o0.jpg", 700, 760, 360, 240, 1.22, "fill-crop-arm-o0.jpg")
    crop("head-fill-o60.jpg", 700, 760, 360, 240, 1.22, "fill-crop-arm-o60.jpg")

    for nm, src in (("head-fill-o0-big.jpg", "head-fill-o0.jpg"), ("head-fill-o60-big.jpg", "head-fill-o60.jpg")):
        crop(src, 100, 200, 1000, 769, 0.676, nm)
    for nm, src in (("head-fill-light-o60-crop.jpg", "head-fill-light-o60.jpg"), ("head-fill-vis-crop.jpg", "head-fill-vis.jpg"), ("head-fill-diff-crop.jpg", "head-fill-diff.jpg")):
        crop(src, 270, 190, 660, 440, 2.0 / 3.0, nm)

    # ---- B. the street
    sb = build_street()
    save("street-base.jpg", sb["lin"])
    skyb = sb["sky"]
    pb = moge_planes(sb, radius=20.0)
    NUM["street_mean_angular_error_deg"] = round(ang_err(pb["n"], sb["n"], ~skyb & (sb["z"] > 0.0)), 2)
    save_normals("street-surface.jpg", pb["n"], sky=skyb)
    save_normals("street-surface-true.jpg", sb["n"], sky=skyb)
    spot = dict(type="spot", pos=(0.20, 0.12), target=(0.66, 0.80), height=25.0, reach=90.0, beam=45.0, beam_edge=40.0, softness=20.0)
    sp, lm_sp, _ = relit(sb, pb, spot, +2.0)
    save("street-spot.jpg", sp)
    save_grey("street-spot-light.jpg", lm_sp)
    cone_overlay(pb, spot, "street-spot-cone.png")
    NUM["spot_sky_key_max"] = float(lm_sp[skyb].max())
    NUM["spot_share_of_frame_with_L_over_0.05"] = round(float((lm_sp > 0.05).mean()), 2)
    _, lm_sp15, _ = relit(sb, pb, dict(spot, reach=15.0), +2.0)   # the new default Reach on the same beam
    NUM["spot_reach15_share_of_frame_with_L_over_0.05"] = round(float((lm_sp15 > 0.05).mean()), 2)
    NUM["spot_reach15_L_at_target"] = round(float(lm_sp15[int(0.80 * lm_sp15.shape[0]), int(0.66 * lm_sp15.shape[1])]), 3)
    # Fill on the street: the ground and the awning's top lit, the doorways dark; no People row (a street has none), the sky gets no light
    s0, SL0, _ = relit(sb, pb, fl0, +1.0)
    s60, SL60, _ = relit(sb, pb, fl60, +1.0)
    save("street-fill-o0.jpg", s0)
    save("street-fill-o60.jpg", s60)
    save_grey("street-fill-diff.jpg", np.clip(-np.log2(np.maximum(luma(s60), 1e-6) / np.maximum(luma(s0), 1e-6)) / 0.25, 0, 1))
    save_grey("street-fill-light-o60.jpg", SL60)
    save_grey("street-fill-vis.jpg", pb["vis"])
    ground = (~skyb) & (sb["z"] > 0.0) & (YS > 0.55 * H) & (XS > 0.45 * W) & (XS < 0.55 * W)
    NUM["street_ground_v"] = round(float(pb["vis"][ground].mean()), 3)
    NUM["street_ground_L_o0"] = round(float(SL0[ground].mean()), 3)
    NUM["street_ground_L_o60"] = round(float(SL60[ground].mean()), 3)
    sv = pb["vis"][~skyb]
    NUM["street_vis_min"] = round(float(sv.min()), 3)
    NUM["street_vis_p5"] = round(float(np.percentile(sv, 5)), 3)

    # ---- the failure sheet (page 10): the first plan's depth-derived surface, a depth map with the faults of a network's (coarse, soft, blind to thin things)
    sg = build_head(glasses=True, wisps=True)
    sg_nofine = build_head(glasses=True, wisps=True, fine=False)
    save("fail-head-base.jpg", sg["lin"])
    z_blind = gaussian_filter(sg_nofine["z"], 7.0)
    n_f, dn_f = R.surface(z_blind, luma(sg["lin"]), relief=50.0, grid=2)
    lmf = R.light_map(n_f, fill)
    pf = R.apply_node(sg["lin"], lmf, ev=1.0)
    save("fail-head-p1.jpg", pf)
    save_normals("fail-head-surface.jpg", n_f)
    ok_n, ok_dn = R.surface(sg["z"], luma(sg["lin"]), relief=50.0, grid=2)
    save("fail-head-p1-truth.jpg", R.apply_node(sg["lin"], R.light_map(ok_n, fill), ev=1.0))
    NUM["fail_head_mean_angular_error_deg"] = round(ang_err(n_f, sg["n"], sg["z"] > 0.02), 2)
    zb = gaussian_filter(np.where(skyb, 0.0, sb["z"]), 7.0)
    sky_est = zb <= 0.006
    n_s, dn_s = R.surface(zb, luma(sb["lin"]), relief=50.0, sky=sky_est, grid=2)
    lms = R.light_map(n_s, dict(type="directional", az=290.0, el=40.0, softness=20.0), sky=sky_est.astype(float))
    ps = R.apply_node(sb["lin"], lms, ev=1.0)
    save("fail-street-p1.jpg", ps)
    save_normals("fail-street-surface.jpg", n_s, sky=sky_est)
    save("fail-street-base.jpg", sb["lin"])
    d_sky = (np.abs(luma(ps) - luma(sb["lin"])) / np.maximum(luma(sb["lin"]), 1e-3))
    NUM["fail_sky_pixels_changed_over_5pct"] = int(((d_sky > 0.05) & skyb).sum())
    NUM["fail_sky_share_changed"] = round(float(((d_sky > 0.05) & skyb).sum() / skyb.sum()), 4)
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
