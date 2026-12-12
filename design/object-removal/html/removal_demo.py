#!/usr/bin/env python3
"""Draws the synthetic scenes of design/object-removal/ (task OR-03) and applies the maths of docs/37 to them with removal_ref.py. Writes html/assets/*.jpg, the outline
data (assets/numbers.json) and nothing else. NOT PRODUCT CODE; Python is design tooling only (AGENTS.md rule 6).

Scenes (no photograph, nobody's likeness): a SKY with soft dust spots of known size and a wire; a STREET with a wall, a pavement, a bin, a painted arrow and a lane line on
asphalt; a stylised FACE (the Relight mock-ups' head, cropped and given a mole, a hair and fine skin texture); a FENCE with a bin in front of it, for the failure case.
Run: python3 -I removal_demo.py     (numpy, scipy, PIL; about a minute)
"""
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, binary_dilation, distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import removal_ref as R  # noqa: E402

A = os.path.join(HERE, "assets")
os.makedirs(A, exist_ok=True)
W, H = 1500, 1000
L = 1500.0
YY, XX = np.mgrid[0:H, 0:W]
NUM = {}


# ---------------------------------------------------------------------------------------------------------------- display
def tone(x):
    x = np.maximum(x, 0)
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def srgb(y):
    return np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(np.maximum(y, 1e-9), 1 / 2.4) - 0.055)


def display(x, filmic=True):
    return np.clip(srgb(tone(x) if filmic else np.clip(x, 0, 1)), 0, 1)


def to_u8(x, filmic=True):
    return (display(x, filmic) * 255 + 0.5).astype(np.uint8)


def save(name, x, filmic=True, q=90, box=None, scale=1):
    im = Image.fromarray(to_u8(x, filmic))
    if box:
        im = im.crop(box)
        if scale != 1:
            im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
    im.save(os.path.join(A, name), quality=q)


def save_grey(name, g, q=90):
    Image.fromarray((np.clip(g, 0, 1) * 255 + 0.5).astype(np.uint8)).save(os.path.join(A, name), quality=q)


def rng(seed):
    return np.random.default_rng(seed)


def fbm(seed, scales, amps, shape=(H, W)):
    r = rng(seed)
    out = np.zeros(shape)
    for s, a in zip(scales, amps):
        n = gaussian_filter(r.normal(size=shape), s)
        out += a * n / (n.std() + 1e-12)
    return out


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def aa_poly(points, width=None, closed=False, ss=4, blur=0.5):
    """Anti-aliased coverage of a polygon (closed) or of a polyline of the given width."""
    im = Image.new("L", (W * ss, H * ss), 0)
    d = ImageDraw.Draw(im)
    pts = [(x * ss, y * ss) for x, y in points]
    if closed:
        d.polygon(pts, fill=255)
    else:
        d.line(pts, fill=255, width=max(1, int(round(width * ss))), joint="curve")
        r = width * ss / 2
        for x, y in (pts[0], pts[-1]):
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    a = np.asarray(im.resize((W, H), Image.LANCZOS), np.float64) / 255.0
    return gaussian_filter(a, blur) if blur else a


def aa_ellipse(cx, cy, rx, ry, ss=4, blur=0.5):
    im = Image.new("L", (W * ss, H * ss), 0)
    ImageDraw.Draw(im).ellipse([(cx - rx) * ss, (cy - ry) * ss, (cx + rx) * ss, (cy + ry) * ss], fill=255)
    a = np.asarray(im.resize((W, H), Image.LANCZOS), np.float64) / 255.0
    return gaussian_filter(a, blur) if blur else a


def sensor(x, seed, k=1.0):
    """Shot-like noise in linear light, a little correlated (a demosaic): the photo's own grain, which a copied source carries along."""
    r = rng(seed)
    n1 = gaussian_filter(r.normal(size=x.shape), (0.55, 0.55, 0))
    n2 = gaussian_filter(r.normal(size=x.shape), (0.55, 0.55, 0))
    return np.maximum(x * (1 + 0.012 * k * n1 / n1.std()) + 0.0016 * k * n2 / n2.std(), 0)


def comp(base, cov, col):
    return base * (1 - cov[..., None]) + cov[..., None] * np.asarray(col)


# ---------------------------------------------------------------------------------------------------------------- scene: sky
SPOTS = [  # (x, y, radius px, attenuation): dust of known size; radius 0.004 L is 6 px, the node's starting spot
    (262, 150, 5, 0.15), (520, 92, 3, 0.12), (790, 246, 5, 0.13), (1010, 138, 4, 0.17), (430, 372, 5, 0.12), (640, 505, 4, 0.14),
]
WIRE = [(1020, -6), (1160, 70), (1290, 175), (1410, 282), (1506, 378)]


def wire_curve(n=60):
    p = np.array(WIRE, float)
    t = np.linspace(0, 1, len(p))
    tt = np.linspace(0, 1, n)
    x = np.interp(tt, t, p[:, 0]) + 0
    y = np.interp(tt, t, p[:, 1]) + 22 * np.sin(np.pi * tt) * (1 - tt * 0.3)   # a gentle sag
    return list(zip(x, y))


def build_sky():
    t = np.clip(YY / 840.0, 0, 1)
    zen = np.array([0.09, 0.23, 0.66])
    hor = np.array([0.60, 0.72, 0.88])
    sky = zen * (1 - t[..., None] ** 1.6) + hor * (t[..., None] ** 1.6)
    n = fbm(11, [230, 120, 60], [1.0, 0.5, 0.18])
    cloud = sstep(0.55, 1.7, n) * (0.35 + 0.65 * t)
    sky = sky * (1 - 0.8 * cloud[..., None]) + 0.8 * cloud[..., None] * np.array([0.93, 0.93, 0.95])
    far = 800 + 26 * np.sin(XX / 140.0 + 1) + 14 * np.sin(XX / 53.0) + fbm(3, [25], [6])[0:1, :].repeat(H, 0) * 0
    near = 870 + 30 * np.sin(XX / 210.0 + 2) + 10 * np.sin(XX / 61.0 + 1)
    far_m = sstep(-1.5, 1.5, YY - far)
    near_m = sstep(-1.5, 1.5, YY - near)
    img = comp(sky, far_m, [0.06, 0.12, 0.10])
    tex = 1 + 0.12 * fbm(5, [2.0, 6.0], [1, 0.6])
    img = comp(img, near_m, [0.03, 0.08, 0.025]) * np.where(near_m[..., None] > 0.5, tex[..., None], 1.0)
    base = img.copy()
    # dust: a soft multiplicative shadow with a slightly brighter ring, as a defocused speck is
    dust = np.ones((H, W))
    for (x, y, r, a) in SPOTS:
        d = np.hypot(XX + 0.5 - x, YY + 0.5 - y)
        prof = 1 - sstep(0.45 * r, 1.25 * r, d)
        dust *= 1 - a * prof
    img = img * dust[..., None]
    wcov = aa_poly(wire_curve(), 3.2, blur=0.45)
    img = img * (1 - 0.72 * wcov[..., None])
    return sensor(img, 21), sensor(base, 21)


# ---------------------------------------------------------------------------------------------------------------- scene: street (wall, pavement, bin, arrow, lane line)
BIN = dict(x0=1010, x1=1190, top=398, base=628)
LANE = [(150, 842), (720, 802), (1365, 771)]


def draw_bin(img, x0, x1, top, base, seed=40, shadow=True):
    """A green wheelie bin: body, lid, handle bar, label, wheels. Returns the image and the silhouette (with its contact shadow)."""
    body_poly = [(x0 + 8, top + 34), (x1 - 8, top + 34), (x1 - 20, base), (x0 + 20, base)]
    cov_body = aa_poly(body_poly, closed=True)
    lid = aa_poly([(x0 - 6, top + 8), (x1 + 6, top + 8), (x1 + 2, top + 36), (x0 - 2, top + 36)], closed=True)
    lidtop = aa_poly([(x0 + 6, top), (x1 - 6, top), (x1 + 6, top + 10), (x0 - 6, top + 10)], closed=True)
    bar = aa_poly([(x0 - 2, top + 4), (x1 + 2, top + 4)], 9, blur=0.5)
    sil = np.maximum.reduce([cov_body, lid, lidtop, bar])
    u = np.clip((XX - x0) / (x1 - x0), 0, 1)
    shade = 0.55 + 0.75 * (1 - u) ** 0.8 * 0.9 + 0.12
    ribs = 1 + 0.07 * np.sin((YY - top) / 9.0)
    green = np.array([0.020, 0.115, 0.050])
    body_col = green * (shade * ribs)[..., None]
    if shadow:
        sh = aa_poly([(x0 + 10, base - 2), (x1 + 26, base - 2), (x1 + 50, base + 14), (x0 + 24, base + 16)], closed=True, blur=3.5)
        img = img * (1 - 0.55 * sh[..., None])
    else:
        sh = np.zeros((H, W))
    img = comp(img, cov_body, [0, 0, 0]) * 0 + img * (1 - cov_body[..., None]) + cov_body[..., None] * body_col
    lid_col = (np.array([0.016, 0.09, 0.04]) * (0.7 + 0.8 * (1 - u) ** 0.8)[..., None])
    img = img * (1 - lid[..., None]) + lid[..., None] * lid_col
    img = img * (1 - lidtop[..., None]) + lidtop[..., None] * lid_col * 1.5
    img = comp(img, bar, [0.015, 0.06, 0.03])
    label = aa_poly([(x0 + 52, top + 90), (x1 - 52, top + 90), (x1 - 56, top + 150), (x0 + 56, top + 150)], closed=True, blur=0.7)
    img = comp(img, label * 0.9, [0.45, 0.45, 0.40])
    for wx in (x0 + 34, x1 - 34):
        wh = aa_ellipse(wx, base + 4, 17, 17)
        img = comp(img, wh, [0.012, 0.012, 0.012])
    return img, np.maximum(sil, np.clip(sh * 1.8, 0, 1) * (sh > 0.25))


def build_street(with_bin=True, with_lane=True, with_arrow=True):
    img = np.zeros((H, W, 3))
    # wall: plaster with brick courses, a drainpipe and a window with a sill
    wall = np.array([0.52, 0.45, 0.36])
    n = fbm(7, [40, 14, 3.0], [1.0, 0.5, 0.35])
    course = 0.5 + 0.5 * np.sin(2 * np.pi * (YY / 26.0))
    joint = sstep(0.82, 0.96, course)
    row = (YY // 26)
    vj = sstep(0.95, 1.0, 0.5 + 0.5 * np.cos(2 * np.pi * ((XX + 40 * (row % 2)) / 82.0))) * (course > 0.2)
    w_img = wall * (1 + 0.16 * n[..., None]) * (1 - 0.20 * joint[..., None]) * (1 - 0.10 * vj[..., None])
    wallm = sstep(480, 474, YY)
    img = img + w_img * wallm[..., None]
    win = aa_poly([(600, 130), (800, 130), (800, 360), (600, 360)], closed=True)
    img = comp(img, win, [0.025, 0.04, 0.05])
    for (a, b, c, d) in ((600, 130, 800, 138), (600, 352, 800, 372), (600, 130, 608, 360), (792, 130, 800, 360), (696, 130, 704, 360)):
        img = comp(img, aa_poly([(a, b), (c, b), (c, d), (a, d)], closed=True), [0.50, 0.48, 0.44])
    pipe = aa_poly([(298, 0), (330, 0), (330, 520), (298, 520)], closed=True)
    pu = np.clip((XX - 298) / 32.0, 0, 1)
    img = img * (1 - pipe[..., None]) + pipe[..., None] * (np.array([0.20, 0.20, 0.19]) * (0.7 + 0.5 * (1 - pu))[..., None])
    # pavement and kerb
    pav = np.array([0.40, 0.38, 0.34]) * (1 + 0.12 * fbm(9, [30, 6, 2], [1, 0.5, 0.4]))[..., None]
    slab = sstep(0.97, 0.995, 0.5 + 0.5 * np.cos(2 * np.pi * ((XX - 90) / 300.0)))
    pav = pav * (1 - 0.35 * slab[..., None])
    pm = sstep(468, 474, YY) * sstep(634, 628, YY)
    img = img * (1 - pm[..., None]) + pm[..., None] * pav
    kerb = sstep(626, 632, YY) * sstep(664, 658, YY)
    img = img * (1 - kerb[..., None]) + kerb[..., None] * (np.array([0.50, 0.49, 0.46]) * (1 + 0.05 * fbm(13, [3], [1]))[..., None])
    edge = sstep(656, 662, YY) * sstep(670, 662, YY)
    img = img * (1 - 0.5 * edge[..., None])
    # asphalt: dark, with aggregate and patches
    asph = np.array([0.075, 0.075, 0.077]) * (1 + 0.20 * fbm(15, [1.6], [1.0]) + 0.10 * fbm(16, [18, 5], [1.0, 0.6]))[..., None]
    asph = asph * (1 + 0.0004 * (YY - 700))[..., None]
    am = sstep(658, 666, YY)
    img = img * (1 - am[..., None]) + am[..., None] * np.clip(asph, 0.01, 1)
    if with_arrow:
        ar = [(330, 690), (360, 735), (343, 735), (343, 790), (317, 790), (317, 735), (300, 735)]
        cov = aa_poly(ar, closed=True)
        chip = 0.70 + 0.30 * np.clip(0.5 + 0.5 * fbm(31, [1.5, 6], [1.0, 0.5]), 0, 1)
        img = comp(img, cov * np.clip(chip, 0, 1), [0.50, 0.50, 0.46]) if False else img * (1 - (cov * chip)[..., None]) + (cov * chip)[..., None] * np.array([0.50, 0.50, 0.46])
    if with_lane:
        cov = aa_poly(LANE, 8, blur=0.5)
        chip = np.clip(0.62 + 0.45 * fbm(33, [1.2, 5], [1.0, 0.6]), 0.15, 1)
        img = img * (1 - (cov * chip)[..., None]) + (cov * chip)[..., None] * np.array([0.46, 0.46, 0.43])
    sil = np.zeros((H, W))
    if with_bin:
        img, sil = draw_bin(img, BIN["x0"], BIN["x1"], BIN["top"], BIN["base"])
    # light falloff and noise
    img = img * (1.06 - 0.16 * (XX / 1500.0))[..., None]
    return sensor(img, 51), sil


# ---------------------------------------------------------------------------------------------------------------- scene: fence (the failure case)
FENCE_X = []


def build_fence(with_bin=True):
    img = np.zeros((H, W, 3))
    t = YY / 1000.0
    hedge = np.array([0.03, 0.075, 0.03]) * (1 + 0.6 * fbm(61, [12, 4, 1.5], [1.0, 0.7, 0.5]))[..., None]
    lawn = np.array([0.07, 0.16, 0.05]) * (1 + 0.5 * fbm(62, [2.5, 7], [1.0, 0.6]))[..., None]
    img = hedge
    lm = sstep(668, 676, YY)
    img = img * (1 - lm[..., None]) + lm[..., None] * np.clip(lawn, 0.01, 1)
    r_ = rng(77)
    x = -20.0
    k = 0
    FENCE_X.clear()
    while x < W + 40:      # a weathered fence: pickets of different widths and gaps, so that no shift of the picture lands on itself
        pw = float(r_.integers(26, 42))
        gap = float(r_.integers(12, 30))
        top = 238 + float(r_.integers(-5, 6))
        pk = aa_poly([(x, top + 24), (x + pw / 2, top), (x + pw, top + 24), (x + pw, 666), (x, 666)], closed=True, blur=0.4)
        grain = 1 + 0.05 * fbm(70 + k, [1.2], [1.0])
        u = np.clip((XX - x) / pw, 0, 1)
        tint_ = 0.86 + 0.12 * r_.random()
        col = np.array([0.74, 0.72, 0.66]) * tint_ * (0.86 + 0.14 * (1 - u))[..., None] * grain[..., None]
        img = img * (1 - pk[..., None]) + pk[..., None] * col
        FENCE_X.append((x, pw))
        x += pw + gap
        k += 1
    for (y0, y1) in ((330, 352), (560, 582)):
        rail = aa_poly([(0, y0), (W, y0), (W, y1), (0, y1)], closed=True, blur=0.5)
        img = img * (1 - 0.55 * rail[..., None]) + 0.55 * rail[..., None] * np.array([0.58, 0.56, 0.50]) * 0.95
    sh = sstep(662, 668, YY) * sstep(700, 668, YY)
    img = img * (1 - 0.35 * sh[..., None])
    sil = np.zeros((H, W))
    if with_bin:
        img, sil = draw_bin(img, 760, 940, 420, 760, shadow=True)
    return sensor(img, 71), sil


# ---------------------------------------------------------------------------------------------------------------- scene: face
MOLE = (470, 470, 9)       # x, y, radius in the cropped, enlarged picture; set below from the head's geometry
HAIR = None


FACE_MOLE = (545, 700, 9)                                   # x, y, radius px in the cropped, enlarged picture
FACE_HAIR = [(880, 560), (940, 620), (990, 690), (1030, 780)]


def build_face():
    """The Relight mock-ups' stylised head, cropped and enlarged (the picture is smooth, so the enlarging costs nothing), with skin texture, a mole and a hair painted on."""
    src = Image.open(os.path.join(HERE, "..", "..", "relight", "html", "assets", "head-base.jpg")).convert("RGB")
    crop = src.crop((300, 190, 900, 590)).resize((W, H), Image.BICUBIC)
    a = np.asarray(crop, np.float64) / 255.0
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    skin = ((r - b) / (r + 1e-6) > 0.27) & (r > 0.30) & ((r - g) / (r + 1e-6) < 0.28)
    oval = ((XX - 750) / 360.0) ** 2 + ((YY - 612) / 405.0) ** 2 < 1
    skin = skin & oval
    skin = binary_dilation(~binary_dilation(~skin, iterations=2), iterations=0) if False else skin
    from scipy.ndimage import label as _label, binary_opening
    skin = binary_opening(skin, iterations=2)
    lab, n = _label(skin)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    skin = lab == sizes.argmax()
    r_ = rng(81)
    pores = gaussian_filter(r_.normal(size=(H, W)), 1.4)
    pores = pores / pores.std()
    lin = lin * (1 + 0.04 * pores[..., None] * skin[..., None])
    clean = sensor(lin, 91)
    mx, my, mr = FACE_MOLE
    d_ = np.hypot(XX + 0.5 - mx, YY + 0.5 - my)
    mole = 1 - sstep(mr * 0.7, mr * 1.1, d_)
    hair = aa_poly(FACE_HAIR, 2.6, blur=0.5)
    marked = lin * (1 - 0.62 * mole[..., None] * np.array([0.9, 1.0, 1.0])) * (1 - 0.55 * hair[..., None])
    return sensor(marked, 91), clean, skin


# ---------------------------------------------------------------------------------------------------------------- analyses
def codes(x):
    return R.logc4_encode(x)


def undo(v):
    return R.logc4_decode(v)


def heal_one(v, piece, Hd_all, t_px, forbid_extra=None, variant=0, step=3, band_excl=None):
    """Pick the source of one piece (one removal, or one segment of a long one) by the search of docs/37 3.4. Returns (offset, the 8 best, radius)."""
    Rh = int(np.clip(8 * t_px / L, 0.02, 0.12) * L)
    rim_px = max(3.0, 0.003 * L)
    hd = Hd_all if forbid_extra is None else (Hd_all | forbid_extra)
    cands = R.heal_candidates(v, piece, hd, Rh, rim_px, step=step, band_excl=band_excl)
    if not cands:
        return None, [], Rh
    return cands[variant % len(cands)][:2], cands, Rh


def segments_of(H, seg_len_px):
    """The segments of a long piece: at most 0.10 L along the main axis (docs/37 3.4)."""
    ys, xs = np.nonzero(H)
    P = np.stack([xs, ys], 1).astype(float)
    c = P.mean(0)
    u, s, vt = np.linalg.svd(P - c, full_matrices=False)
    ax = vt[0]
    sproj = (P - c) @ ax
    n = max(1, int(math.ceil((sproj.max() - sproj.min()) / seg_len_px)))
    edges = np.linspace(sproj.min(), sproj.max() + 1e-6, n + 1)
    segs = []
    for i in range(n):
        m = np.zeros(H.shape, bool)
        sel = (sproj >= edges[i]) & (sproj < edges[i + 1])
        m[ys[sel], xs[sel]] = True
        segs.append(m)
    return segs, ax, c


def analyse(v, removals, forbid_extra=None, skin=None):
    """removals: list of dict(H=..., edge=30, kind='heal'|'fill', variant=0). Returns the offset field, the weight, H_d and a record per removal for the pictures."""
    Hall = np.zeros((H, W), bool)
    ts = []
    for r in removals:
        r["t"] = R.thickness(r["H"])
        b = R.edge_band_px(r["t"], L)
        r["Hd"] = binary_dilation(r["H"], iterations=int(math.ceil(b)))
        Hall |= r["Hd"]
    Hd_all = binary_dilation(Hall, iterations=6)    # the other holes with the rim band and the patch radius (docs/37 3.8)
    o = np.zeros((H, W, 2), np.int64)
    w = np.zeros((H, W))
    Hdu = np.zeros((H, W), bool)
    for r in removals:
        wr, Hdr = R.hole_weight(r["H"], r.get("edge", 30), r["t"], L)
        w = np.maximum(w, wr)
        Hdu |= Hdr
        r["w"], r["Hdw"] = wr, Hdr
        if r["kind"] == "heal":
            segs, ax, c = segments_of(r["H"], 0.10 * L)
            r["segs"] = []
            if len(segs) == 1:
                own = Hd_all & ~r["Hd"]
                off, cands, Rh = heal_one(v, r["Hd"], Hd_all, r["t"], forbid_extra, r.get("variant", 0), band_excl=Hall)
                r["segs"].append(dict(piece=r["Hd"], off=off, cands=cands, R=Rh))
                if off is None:
                    continue
                d = r["Hdw"]
                o[d & (o[..., 0] == 0)] = np.array(off)
            else:
                prev = None
                for i, sg in enumerate(segs):
                    piece = binary_dilation(sg, iterations=int(math.ceil(R.edge_band_px(r["t"], L)))) & r["Hdw"]
                    hd_other = Hd_all & ~piece
                    off, cands, Rh = heal_one(v, piece, Hd_all, r["t"], forbid_extra, r.get("variant", 0), band_excl=Hall)
                    r["segs"].append(dict(piece=piece, off=off, cands=cands, R=Rh))
                    if off is None:
                        continue
                    o[piece & (o[..., 0] == 0)] = np.array(off)
        else:
            off = R.fill_standin(v, r["H"], r["Hdw"], L)
            o = np.where(r["Hdw"][..., None], off, o)
            r["segs"] = []
    # the ramp outside H takes the offset of the nearest hole pixel
    Hu = np.zeros((H, W), bool)
    for r in removals:
        Hu |= r["H"]
    o = R.extend_offsets(o, Hu, Hdu)
    return o, w, Hdu, Hu


def render_all(v, removals, o, w, Hdu, Hu, seed=1, tone=True, grain=True):
    return R.render(v, Hu, Hdu, w, o, seed=seed, tone=tone, grain=grain, rim_px=5)


def outline_path(mask, step=3):
    """An SVG path of the outer boundary of a mask."""
    pts = R.trace_boundary(mask)
    pts = pts[::step]
    return "M" + " L".join(f"{x + 0.5:.0f} {y + 0.5:.0f}" for x, y in pts) + " Z"


def main():
    num = {}
    # ------------------------------------------------------------------------------------------------------------ SKY
    sky, sky_base = build_sky()
    save("sky-base-clean.jpg", sky_base)
    save("sky-before.jpg", sky)
    v = codes(sky)
    rem = []
    for (x, y, r, a) in SPOTS:
        sel = R.spot_mask((H, W), x, y, r * 1.45)    # the person's circle is a little larger than the speck: its soft edge
        rem.append(dict(H=R.hole_of(sel, 0, L), kind="heal", edge=30, name=f"spot ({x},{y})", cx=x, cy=y, r=r * 1.45))
    wsel = R.brush_mask((H, W), wire_curve(), 0.006 * L)
    rem.append(dict(H=R.hole_of(wsel, 0, L), kind="heal", edge=30, name="wire", brush=True))
    o, w, Hd, Hu = analyse(v, rem)
    out = render_all(v, rem, o, w, Hd, Hu)
    sky_after = undo(out)
    save("sky-after.jpg", sky_after)
    num["sky_hole_px"] = int(Hu.sum())
    num["sky_hole_share_pct"] = round(100 * Hu.sum() / (H * W), 3)
    num["sky_t_px"] = [round(r["t"], 1) for r in rem]
    num["sky_methods"] = [R.auto_method(r["t"], L) for r in rem]
    # residual error against the clean sky (what the scene would be with no dust and no wire)
    clean = codes(sky_base)
    err_before = np.abs(v - clean)[Hd].mean()
    err_after = np.abs(out - clean)[Hd].mean()
    num["sky_mean_abs_error_in_holes_codes_before"] = round(float(err_before), 5)
    num["sky_mean_abs_error_in_holes_codes_after"] = round(float(err_after), 5)
    print("sky: error in the holes (codes) before", err_before, "after", err_after)
    num["sky_unchanged_outside"] = bool(np.array_equal(out[~Hd], v[~Hd]))
    # show mask overlay, show spots
    mask_u = np.clip(w, 0, 1)
    ov = display(sky)
    tint = np.array([1.0, 0.25, 0.75])
    ov = ov * (1 - 0.6 * mask_u[..., None]) + 0.6 * mask_u[..., None] * tint
    Image.fromarray((np.clip(ov, 0, 1) * 255 + 0.5).astype(np.uint8)).save(os.path.join(A, "sky-showmask.jpg"), quality=90)
    for sl in (25, 50, 75):
        sp, T = R.show_spots(v, L, sl)
        save_grey(f"sky-spots-{sl}.jpg", sp)
        num[f"spots_T_{sl}_codes"] = round(float(T), 5)
        num[f"spots_T_{sl}_stops"] = round(float(T / R.STOP), 4)
    sp_after, _ = R.show_spots(out, L, 50)
    save_grey("sky-spots-after.jpg", sp_after)
    # how many of the six specks exceed 0.75 grey at 50 (the view's job), before and after the fix
    sp50, _ = R.show_spots(v, L, 50)
    num["spots_seen_at_50"] = int(sum(1 for (x, y, r, a) in SPOTS if abs(sp50[int(y), int(x)] - 0.5) > 0.25))
    num["spots_seen_at_50_after"] = int(sum(1 for (x, y, r, a) in SPOTS if abs(sp_after[int(y), int(x)] - 0.5) > 0.25))
    num["spot_attenuation_stops"] = [round(-math.log2(1 - a), 3) for (_, _, _, a) in SPOTS]
    # outlines and sources (scene units = pixels)
    sk = []
    for r in rem:
        if r.get("brush"):
            sk.append(dict(kind="brush", path=outline_path(r["H"], 4), segs=[dict(off=s["off"], c=[float(np.nonzero(s["piece"])[1].mean()), float(np.nonzero(s["piece"])[0].mean())]) for s in r["segs"]]))
        else:
            s = r["segs"][0]
            sk.append(dict(kind="spot", cx=r["cx"], cy=r["cy"], r=r["r"], off=s["off"], t=r["t"], cands=[c[:2] for c in s["cands"][:3]]))
    num["sky"] = sk
    # a crop of the cleaned sky next to the clean truth, for the sheet
    save("sky-crop-before.jpg", sky, box=(160, 60, 400, 240), scale=3)
    save("sky-crop-after.jpg", sky_after, box=(160, 60, 400, 240), scale=3)
    save("sky-crop-truth.jpg", sky_base, box=(160, 60, 400, 240), scale=3)

    # ------------------------------------------------------------------------------------------------------------ STREET
    street, sil = build_street()
    street_nobin, _ = build_street(with_bin=False)
    street_nomark, _ = build_street(with_lane=False, with_arrow=True)
    save("street-before.jpg", street)
    v = codes(street)
    # the lane line: a brush stroke along it, 8 px wide marking, a 12 px stroke (0.008 L)
    lane_sel = R.brush_mask((H, W), LANE, 0.008 * L)
    lane = dict(H=R.hole_of(lane_sel, 0, L), kind="heal", edge=30)
    o1, w1, Hd1, Hu1 = analyse(v, [lane])
    out1 = render_all(v, [lane], o1, w1, Hd1, Hu1)
    save("street-lane-after.jpg", undo(out1))
    num["lane_t_px"] = round(lane["t"], 1)
    num["lane_t_over_L"] = round(lane["t"] / L, 4)
    num["lane_method"] = R.auto_method(lane["t"], L)
    num["lane_segments"] = len(lane["segs"])
    num["lane_hole_px"] = int(Hu1.sum())
    truth_v = codes(street_nomark)
    num["lane_error_before"] = round(float(np.abs(v - codes(build_street(with_lane=False)[0]))[Hd1].mean()), 5)
    num["lane_error_after"] = round(float(np.abs(out1 - codes(build_street(with_lane=False)[0]))[Hd1].mean()), 5)
    print("lane error before/after", num["lane_error_before"], num["lane_error_after"])
    num["lane_unchanged_outside"] = bool(np.array_equal(out1[~Hd1], v[~Hd1]))
    num["lane"] = dict(path=outline_path(lane["H"], 6), segs=[dict(off=s["off"], c=[float(np.nonzero(s["piece"])[1].mean()), float(np.nonzero(s["piece"])[0].mean())],
                                                                    xs=[int(np.nonzero(s["piece"])[1].min()), int(np.nonzero(s["piece"])[1].max())]) for s in lane["segs"]])
    save("street-lane-crop-before.jpg", street, box=(600, 730, 900, 880), scale=3)
    save("street-lane-crop-after.jpg", undo(out1), box=(600, 730, 900, 880), scale=3)
    # the bin: an Object click, Grow 20, Edge 30, Fill
    bin_sel = sil > 0.5
    bin_hole = R.hole_of(bin_sel, 20, L)
    binr = dict(H=bin_hole, kind="fill", edge=30)
    o2, w2, Hd2, Hu2 = analyse(v, [binr])
    out2 = render_all(v, [binr], o2, w2, Hd2, Hu2)
    save("street-bin-after.jpg", undo(out2))
    clean_bin = codes(street_nobin)
    num["bin_t_px"] = round(binr["t"], 1)
    num["bin_method"] = R.auto_method(binr["t"], L)
    num["bin_hole_px"] = int(Hu2.sum())
    num["bin_hole_share_pct"] = round(100 * Hu2.sum() / (H * W), 2)
    num["bin_error_before"] = round(float(np.abs(v - clean_bin)[Hd2].mean()), 5)
    num["bin_error_after"] = round(float(np.abs(out2 - clean_bin)[Hd2].mean()), 5)
    print("bin error before/after", num["bin_error_before"], num["bin_error_after"])
    num["bin_unchanged_outside"] = bool(np.array_equal(out2[~Hd2], v[~Hd2]))
    num["bin_path"] = outline_path(bin_hole, 5)
    num["bin_sil_path"] = outline_path(bin_sel, 5)
    num["bin_bbox"] = [int(np.nonzero(bin_hole)[1].min()), int(np.nonzero(bin_hole)[0].min()), int(np.nonzero(bin_hole)[1].max()), int(np.nonzero(bin_hole)[0].max())]
    save("street-bin-crop-before.jpg", street, box=(820, 330, 1320, 710), scale=1.6)
    save("street-bin-crop-after.jpg", undo(out2), box=(820, 330, 1320, 710), scale=1.6)
    save("street-bin-crop-truth.jpg", street_nobin, box=(820, 330, 1320, 710), scale=1.6)
    # Grow 0 and Grow 20 on the Object edge (how far the fix reaches past the edge)
    for gname, gv in (("g0", 0), ("g20", 20)):
        hh = R.hole_of(bin_sel, gv, L)
        num[f"bin_hole_px_{gname}"] = int(hh.sum())
    # the arrow + lane + bin all together
    allr = [dict(H=R.hole_of(lane_sel, 0, L), kind="heal", edge=30), dict(H=bin_hole, kind="fill", edge=30)]
    o3, w3, Hd3, Hu3 = analyse(v, allr)
    out3 = render_all(v, allr, o3, w3, Hd3, Hu3)
    save("street-both-after.jpg", undo(out3))
    # the Show mask overlay for the street
    mk = np.clip(np.maximum(w1, w2), 0, 1)
    ov = display(street)
    ov = ov * (1 - 0.6 * mk[..., None]) + 0.6 * mk[..., None] * tint
    Image.fromarray((np.clip(ov, 0, 1) * 255 + 0.5).astype(np.uint8)).save(os.path.join(A, "street-showmask.jpg"), quality=90)

    # ------------------------------------------------------------------------------------------------------------ FENCE (failure)
    fence, fsil = build_fence()
    fence_nobin, _ = build_fence(with_bin=False)
    save("fence-before.jpg", fence)
    vf = codes(fence)
    fh = R.hole_of(fsil > 0.5, 20, L)
    fr = dict(H=fh, kind="fill", edge=30)
    o4, w4, Hd4, Hu4 = analyse(vf, [fr])
    out4 = render_all(vf, [fr], o4, w4, Hd4, Hu4)
    save("fence-after.jpg", undo(out4))
    cf = codes(fence_nobin)
    num["fence_error_before"] = round(float(np.abs(vf - cf)[Hd4].mean()), 5)
    num["fence_error_after"] = round(float(np.abs(out4 - cf)[Hd4].mean()), 5)
    num["fence_picket_widths_px"] = [26, 41]
    num["fence_gaps_px"] = [12, 29]
    # the stand-in's offset against the picket pitch: a multiple of the pitch would keep the structure
    offs = sorted({int(o4[y, x, 0]) for y, x in zip(*np.nonzero(Hu4))})
    num["fence_offsets_dx"] = offs[:12]
    print("fence offsets", offs[:12])
    save("fence-crop-before.jpg", fence, box=(560, 300, 1140, 700), scale=1.3)
    save("fence-crop-after.jpg", undo(out4), box=(560, 300, 1140, 700), scale=1.3)
    save("fence-crop-truth.jpg", fence_nobin, box=(560, 300, 1140, 700), scale=1.3)
    num["fence_bbox"] = [int(np.nonzero(fh)[1].min()), int(np.nonzero(fh)[0].min()), int(np.nonzero(fh)[1].max()), int(np.nonzero(fh)[0].max())]
    num["fence_path"] = outline_path(fh, 5)

    # ------------------------------------------------------------------------------------------------------------ FACE
    face, face_clean, skin = build_face()
    save("face-before.jpg", face, filmic=False)
    save("face-clean.jpg", face_clean, filmic=False)
    vfc = codes(face)
    skin_er = binary_dilation(~skin, iterations=3)      # the skin mask eroded by 3 analysis px: everything else is forbidden as a source
    mx, my, mr = FACE_MOLE
    mole = dict(H=R.hole_of(R.spot_mask((H, W), mx, my, mr * 1.5), 0, L), kind="heal", edge=30, variant=0)
    hairr = dict(H=R.hole_of(R.brush_mask((H, W), FACE_HAIR, 0.005 * L), 0, L), kind="heal", edge=30, variant=0)
    o5, w5, Hd5, Hu5 = analyse(vfc, [mole, hairr], forbid_extra=skin_er)
    out5 = render_all(vfc, [mole, hairr], o5, w5, Hd5, Hu5)
    save("face-after.jpg", undo(out5), filmic=False)
    vclean = codes(face_clean)
    num["face_error_before"] = round(float(np.abs(vfc - vclean)[Hd5].mean()), 5)
    num["face_error_after"] = round(float(np.abs(out5 - vclean)[Hd5].mean()), 5)
    print("face error before/after", num["face_error_before"], num["face_error_after"])
    num["face_skin_share_pct"] = round(100 * skin.mean(), 2)
    num["face_skin_bbox"] = [int(np.nonzero(skin)[1].min()), int(np.nonzero(skin)[0].min()), int(np.nonzero(skin)[1].max()), int(np.nonzero(skin)[0].max())]
    num["mole_t_px"] = round(mole["t"], 1)
    num["mole_method_on_skin"] = R.auto_method(mole["t"], L, True)
    num["hair_t_px"] = round(hairr["t"], 1)
    num["hair_method"] = R.auto_method(hairr["t"], L, True)
    ms = mole["segs"][0]
    num["mole_source_offset"] = list(ms["off"])
    num["mole_candidates"] = [[int(c[0]), int(c[1]), float(c[2])] for c in ms["cands"][:8]]
    # all sources of the mole lie on skin: check the footprint of every candidate
    ys_, xs_ = np.nonzero(mole["Hd"])
    num["mole_all_candidates_on_skin"] = bool(all(skin[np.clip(ys_ + c[1], 0, H - 1), np.clip(xs_ + c[0], 0, W - 1)].all() for c in ms["cands"]))
    # Refresh: the second best candidate
    mole2 = dict(H=mole["H"], kind="heal", edge=30, variant=1)
    o6, w6, Hd6, Hu6 = analyse(vfc, [mole2, hairr], forbid_extra=skin_er)
    out6 = render_all(vfc, [mole2, hairr], o6, w6, Hd6, Hu6, seed=2)
    save("face-after-refresh.jpg", undo(out6), filmic=False)
    num["mole_refresh_offset"] = list(mole2["segs"][0]["off"])
    num["hair_segments"] = len(hairr["segs"])
    num["face"] = dict(mole=dict(cx=mx, cy=my, r=mr * 1.5, off=list(ms["off"]), alt=list(mole2["segs"][0]["off"]), path=outline_path(mole["H"], 2)),
                       hair=dict(path=outline_path(hairr["H"], 3), segs=[dict(off=s["off"], c=[float(np.nonzero(s["piece"])[1].mean()), float(np.nonzero(s["piece"])[0].mean())]) for s in hairr["segs"]]),
                       skin_path=outline_path(skin, 10))
    save("face-crop-before.jpg", face, filmic=False, box=(380, 520, 1100, 880), scale=1.0)
    save("face-crop-after.jpg", undo(out5), filmic=False, box=(380, 520, 1100, 880), scale=1.0)
    save("face-crop-clean.jpg", face_clean, filmic=False, box=(380, 520, 1100, 880), scale=1.0)
    ov = display(face, False)
    mk = np.clip(w5, 0, 1)
    ov = ov * (1 - 0.6 * mk[..., None]) + 0.6 * mk[..., None] * tint
    Image.fromarray((np.clip(ov, 0, 1) * 255 + 0.5).astype(np.uint8)).save(os.path.join(A, "face-showmask.jpg"), quality=90)
    with open(os.path.join(A, "numbers.json"), "w") as f:
        json.dump(num, f, indent=1)


if __name__ == "__main__":
    main()
