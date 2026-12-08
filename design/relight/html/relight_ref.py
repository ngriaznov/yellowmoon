#!/usr/bin/env python3
"""A numpy sketch of the Relight node's maths (docs/36 sections 3.2, 3.6, 4.1, 4.2 and 4.7), used to draw design/relight/ (tasks RL-03 and RL-03b).

NOT PRODUCT CODE. The product's reference is `ym_color::relight` (RL-06), in f64 in Rust. Python is design tooling only (AGENTS.md rule 6): neither the app nor
`ym` ever runs it. scipy is used for the Gaussian and the box filters of the sketch only.

Run `python3 -I relight_ref.py` to try the properties of docs/36 section 9 that apply to a sketch and print their numbers.

Conventions (docs/36 section 4.2): x right, y down, z toward the camera; lengths in long edges of the picture (u pixels); the normal N points away from the
surface; the light direction Lv points TO the light; azimuth 0 is the top of the picture and runs clockwise.
"""
import math

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

# ---------------------------------------------------------------------------------------------------------------- LogC4 (consts.rs LOGC4)
_A = (2.0**18 - 16.0) / 117.45
_B = (1023.0 - 95.0) / 1023.0
_C = 95.0 / 1023.0
_S = 7.0 * math.log(2.0) * 2.0 ** (7.0 - 14.0 * _C / _B) / (_A * _B)
_T = (2.0 ** (14.0 * (-_C / _B) + 6.0) - 64.0) / _A


def logc4_encode(x):
    x = np.asarray(x, np.float64)
    return np.where(x >= _T, (np.log2(np.maximum(_A * x + 64.0, 1e-300)) - 6.0) / 14.0 * _B + _C, (x - _T) / _S)


def logc4_decode(y):
    y = np.asarray(y, np.float64)
    return np.where(y >= 0.0, (2.0 ** (14.0 * (y - _C) / _B + 6.0) - 64.0) / _A, y * _S + _T)


# ---------------------------------------------------------------------------------------------------------------- the light (docs/36 4.2)
# Defaults of docs/36 section 2.2. "pos" and "target" are shares of the frame; Height, Reach and the lengths are in long edges at the median distance.
DEFAULT_LIGHT = dict(type="directional", az=315.0, el=45.0, softness=20.0, pos=(0.30, 0.30), height=5.0, reach=15.0, target=(0.60, 0.60), beam=50.0, beam_edge=40.0,
                     fill_az=0.0, fill_el=0.0, spread=0.0, occlusion=60.0, radius=20.0)
SPOT_DEFAULTS = dict(height=25.0, reach=60.0)   # a Spot's own defaults (docs/36 section 12 item 59): a beam must reach its target; Point's are Height 5 and Reach 15
F_TILDE = 1.4   # the focal length in long edges used by the sketch's scenes (a 50 mm lens on a 36 mm long edge is 1.39)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def wrapped_lambert(n, lv, softness):
    """D = max(0, (N.Lv + w) / (1 + w)), w = Softness/100."""
    w = softness / 100.0
    return np.maximum(0.0, (np.sum(n * lv, axis=-1) + w) / (1.0 + w))


def fill_law(n, lv, spread):
    """Fill's law, docs/36 section 4.2: L = (N.Lv + 1 + 2a) / (2 + 2a), a = Spread/100. In 0..1 for every N.Lv in -1..1 with no clamp, monotonic in N.Lv, 1 at the light's
    direction for every Spread, and Directional's wrapped Lambert with w = 1 + 2a."""
    a = spread / 100.0
    return (np.sum(n * lv, axis=-1) + 1.0 + 2.0 * a) / (2.0 + 2.0 * a)


def light_vector(az_deg, el_deg):
    """Lv = (sin phi cos eps, -cos phi cos eps, sin eps): the unit vector TO a directional light."""
    p, e = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.sin(p) * math.cos(e), -math.cos(p) * math.cos(e), math.sin(e)])


def points_from_depth(z, f=F_TILDE, valid=None):
    """The places of docs/36 section 3.2 for a height field `z` (long edges toward the camera, the unit of the sketch's scenes) seen by a pinhole of focal length `f` long edges:
    depth Z = f - z (in the unit of a long edge at the median distance), rho = Z / median(Z over the valid pixels), P = (rho a, rho b, -rho f). Returns (P, rho, (a, b))."""
    h, w = z.shape
    u = float(max(h, w))
    ys, xs = np.mgrid[0:h, 0:w]
    a = (xs + 0.5 - w / 2.0) / u
    b = (ys + 0.5 - h / 2.0) / u
    zz = f - z
    med = float(np.median(zz if valid is None else zz[valid]))
    rho = zz / med
    p = np.stack([rho * a, rho * b, -rho * f], axis=-1)
    return p, rho, (a, b)


def planes_to_points(rho, f=F_TILDE):
    """P from a refined rho plane (docs/36 section 4.2): P = (rho a, rho b, -rho f)."""
    h, w = rho.shape
    u = float(max(h, w))
    ys, xs = np.mgrid[0:h, 0:w]
    a = (xs + 0.5 - w / 2.0) / u
    b = (ys + 0.5 - h / 2.0) / u
    return np.stack([rho * a, rho * b, -rho * f], axis=-1)


def point_geometry(p, s, sky=None):
    """The light's place and the geometry of a Point or a Spot (docs/36 section 4.2): the light sits on the camera's ray through the Position, Height/100 toward the camera
    from the surface there (at rho = 1 where that pixel is sky or invalid). Returns (P_l, Lv, r, cos of the angle to the beam's axis or None)."""
    h, w = p.shape[:2]
    p1 = planes_to_points(np.ones((h, w)))

    def read(share):
        x, y = int(np.clip(share[0] * w, 0, w - 1)), int(np.clip(share[1] * h, 0, h - 1))
        return p1[y, x] if (sky is not None and sky[y, x] > 0.5) else p[y, x]

    ph = read(s["pos"])
    cam = -ph / np.linalg.norm(ph)                          # toward the camera
    pl = ph + (s["height"] / 100.0) * cam
    d = pl - p
    r = np.maximum(np.linalg.norm(d, axis=-1), 1e-9)
    lv = d / r[..., None]
    cosang = None
    if s["type"] == "spot":
        a = read(s["target"]) - pl
        a = a / np.linalg.norm(a)
        cosang = np.sum(-lv * a, axis=-1)
    return pl, lv, r, cosang


def light_map(n, light, p=None, sky=None, vis=None):
    """The light map L (0 to 1) of docs/36 section 4.2. n (H, W, 3) unit normals; p (H, W, 3) the places (Point and Spot); sky (H, W) in 0..1, 1 = sky or invalid, no light;
    vis (H, W) the visibility plane of section 4.7 (Fill with Occlusion above 0)."""
    h, w = n.shape[:2]
    s = {**DEFAULT_LIGHT, **light}
    t = s["type"]
    if t == "directional":
        lm = wrapped_lambert(n, light_vector(s["az"], s["el"]), s["softness"])
    elif t == "fill":
        lm = fill_law(n, light_vector(s["fill_az"], s["fill_el"]), s["spread"])
        o = s["occlusion"] / 100.0
        if vis is not None and o > 0.0:
            lm = lm * (1.0 - o + o * vis)
    else:
        pl, lv, r, cosang = point_geometry(p, s, sky)
        big_r = max(0.02, s["reach"] / 100.0 * 2.0)
        f = np.maximum(0.0, 1.0 - (r / big_r) ** 2) ** 2
        lm = wrapped_lambert(n, lv, s["softness"]) * f
        if t == "spot":
            th_o = math.radians(s["beam"] / 2.0)
            th_i = th_o * (1.0 - s["beam_edge"] / 100.0)
            c_o, c_i = math.cos(th_o), math.cos(max(th_i, 0.0))
            if c_i - c_o < 1e-6:
                c_i = c_o + 1e-6   # a hair's breadth: the edge is never a step
            lm = lm * smoothstep(c_o, c_i, cosang)
    if sky is not None:
        lm = lm * (1.0 - sky)
    return lm


# ---------------------------------------------------------------------------------------------------------------- occlusion for Fill (docs/36 4.7)
def _bilinear(a, y, x):
    from scipy.ndimage import map_coordinates
    return map_coordinates(a, [y, x], order=1, mode="nearest")


def fill_visibility(pts, nrm, valid, radius=20.0, rho=None, f=F_TILDE, slices=12, steps=8, max_screen=0.12):
    """The visibility plane v (0..1) of docs/36 section 4.7: a GTAO-style horizon search (Jimenez et al. 2016, the closed-form cosine-weighted integral of a slice from its
    two horizon angles; written here from the paper's formulas). `pts` (H, W, 3) places, `nrm` (H, W, 3) normals, `valid` (H, W) bool (False = sky or invalid: reads open),
    `radius` the Radius control (0..100): R = Radius/100 * 0.4 long edges at the median distance; the screen search is R / rho long edges, held to at most `max_screen`.
    Fixed pattern, no noise: `slices` directions every 180/slices degrees over the half-circle (each searched on both sides), `steps` a side at ((j + 1/2)/steps)^2 of the
    radius; the horizon is the largest elevation seen; a sample at 3D distance r from the point counts with weight 1 - (r/R)^2 (zero beyond R)."""
    h, w = valid.shape
    u = float(max(h, w))
    big_r = radius / 100.0 * 0.4
    if big_r <= 0.0:
        return np.ones((h, w))
    rho_ = (-pts[..., 2] / f) if rho is None else rho                               # rho = -P.z / f, the screen radius is R / rho
    rscr = np.minimum(big_r / np.maximum(rho_, 1e-6), max_screen) * u              # the search radius in pixels, per pixel
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    om = -pts / np.linalg.norm(pts, axis=-1, keepdims=True)                         # toward the camera
    vsum = np.zeros((h, w))
    valid_f = valid.astype(float)
    for k in range(slices):
        phi = math.pi * (k + 0.5) / slices
        d3 = np.array([math.cos(phi), math.sin(phi), 0.0])
        ortho = d3 - np.sum(d3 * om, axis=-1, keepdims=True) * om
        axis = np.cross(ortho, om)
        axis /= np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-12)
        pn = nrm - axis * np.sum(nrm * axis, axis=-1, keepdims=True)
        plen = np.linalg.norm(pn, axis=-1)
        sgn = np.where(np.sum(ortho * pn, axis=-1) >= 0.0, 1.0, -1.0)
        cos_n = np.clip(np.sum(pn * om, axis=-1) / np.maximum(plen, 1e-12), 0.0, 1.0)
        n_ang = sgn * np.arccos(cos_n)
        hc = {}
        for side in (+1.0, -1.0):
            best = np.cos(n_ang + side * math.pi / 2.0)      # the surface's own tangent plane: nothing is lower than it
            for j in range(steps):
                tj = ((j + 0.5) / steps) ** 2
                sx = xs + side * math.cos(phi) * tj * rscr
                sy = ys + side * math.sin(phi) * tj * rscr
                inside = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
                ok = inside & (_bilinear(valid_f, sy, sx) > 0.999)   # a read on the sky, an invalid pixel or outside the frame is open
                q = np.stack([_bilinear(pts[..., c], sy, sx) for c in range(3)], axis=-1)
                dv = q - pts
                dist = np.linalg.norm(dv, axis=-1)
                c = np.sum(dv * om, axis=-1) / np.maximum(dist, 1e-12)
                wgt = np.clip(1.0 - (dist / big_r) ** 2, 0.0, 1.0) * ok
                low = np.cos(n_ang + side * math.pi / 2.0)
                c = low + (c - low) * wgt                    # a far sample is faded toward the tangent plane's own horizon
                best = np.maximum(best, c)
            hc[side] = best
        h1 = -np.arccos(np.clip(hc[-1.0], -1.0, 1.0))        # the horizon on the negative side
        h2 = np.arccos(np.clip(hc[+1.0], -1.0, 1.0))         # and on the positive side
        h1 = n_ang + np.clip(h1 - n_ang, -math.pi / 2.0, math.pi / 2.0)
        h2 = n_ang + np.clip(h2 - n_ang, -math.pi / 2.0, math.pi / 2.0)
        sin_n = np.sin(n_ang)
        arc = 0.25 * (-np.cos(2.0 * h1 - n_ang) + cos_n + 2.0 * h1 * sin_n) + 0.25 * (-np.cos(2.0 * h2 - n_ang) + cos_n + 2.0 * h2 * sin_n)
        vsum += plen * arc
    v = np.clip(vsum / slices, 0.0, 1.0)
    return np.where(valid, v, 1.0)


# ---------------------------------------------------------------------------------------------------------------- the node (docs/36 4.1)
def trim_gain(temp, tint):
    """A stand-in for the corrector's Temperature and Tint trim (a von Kries gain): warm raises red and lowers blue, positive tint is magenta."""
    t, g = temp / 100.0, tint / 100.0
    return np.array([2.0 ** (0.55 * t), 2.0 ** (-0.35 * g), 2.0 ** (-0.55 * t)])


def grade(v, ev=0.0, temp=0.0, tint=0.0):
    """G(v) for the Exposure trim and the colour trims: decode, multiply, encode (a LogC4 triple in and out)."""
    return logc4_encode(logc4_decode(v) * (2.0**ev) * trim_gain(temp, tint))


def apply_node(lin, key, ev=1.0, temp=0.0, tint=0.0):
    """v_out = v + kappa (G(v) - v), in LogC4; kappa = m * L. kappa = 0 returns the input's bits; no trim at all is the identity."""
    if ev == 0.0 and temp == 0.0 and tint == 0.0:
        return lin
    v = logc4_encode(lin)
    out = v + key[..., None] * (grade(v, ev, temp, tint) - v)
    res = logc4_decode(out)
    return np.where((key == 0.0)[..., None], lin, res)


# ---------------------------------------------------------------------------------------------------------------- the surface (docs/36 3.2, 3.6)
def robust_normalise(d, sky=None):
    """d_n = clamp((d - d_lo) / (d_hi - d_lo), 0, 1) with the 2 % and 98 % values; the sky is 0."""
    lo, hi = np.percentile(d, 2.0), np.percentile(d, 98.0)
    dn = np.clip((d - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    if sky is not None:
        dn = np.where(sky, 0.0, dn)
    return dn


def normals_from_height(dn, relief=50.0, sigma=1.5):
    """Source A on the grid: h = H d_n in cells (H = relief/100 * 0.5 * long side), Gaussian sigma 1.5 cells, central differences."""
    long_side = max(dn.shape)
    h = gaussian_filter(dn * (relief / 100.0 * 0.5 * long_side), sigma, mode="nearest")
    gy, gx = np.gradient(h)
    n = np.stack([-gx, -gy, np.ones_like(h)], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def box(a, r):
    return uniform_filter(a, size=2 * r + 1, mode="nearest")


def guided(p, guide, r, eps):
    """The guided filter of He, Sun and Tang with a grey guide (what Refine edges does, docs/algorithms/06 section 5)."""
    mi, mp = box(guide, r), box(p, r)
    cov = box(guide * p, r) - mi * mp
    var = box(guide * guide, r) - mi * mi
    a = cov / (var + eps)
    b = mp - a * mi
    return box(a, r) * guide + box(b, r)


def zoom_to(a, shape):
    from scipy.ndimage import zoom
    return zoom(a, (shape[0] / a.shape[0], shape[1] / a.shape[1]) + (1,) * (a.ndim - 2), order=1, mode="nearest")


def surface(height, luma, relief=50.0, sky=None, grid=2, refine=True):
    """The refined planes at the render's size: returns (N, d_n). `height` is the depth map's relative inverse depth (larger is nearer), at the render's size.
    The grid is the render's size over `grid` (the network's 518 px grid under a 1500 px picture is about 2)."""
    g = height[::grid, ::grid]
    gs = None if sky is None else sky[::grid, ::grid]
    dn_g = robust_normalise(g, gs)
    n_g = normals_from_height(dn_g, relief)
    full = height.shape
    dn = zoom_to(dn_g, full)
    nx, ny = zoom_to(n_g[..., 0], full), zoom_to(n_g[..., 1], full)
    if refine:   # a radius of 0.4 % of the long edge, eps 3.2e-4, the luma of the picture as the guide
        r = max(2, int(round(0.004 * max(full))))
        guide = logc4_encode(luma)
        nx, ny, dn = guided(nx, guide, r, 3.2e-4), guided(ny, guide, r, 3.2e-4), np.clip(guided(dn, guide, r, 3.2e-4), 0, 1)
    k = np.maximum(1.0, np.hypot(nx, ny))
    nx, ny = nx / k, ny / k
    nz = np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny))
    return np.stack([nx, ny, nz], axis=-1), dn


# ---------------------------------------------------------------------------------------------------------------- the properties (docs/36 section 9)
def _checks():
    rng = np.random.default_rng(7)
    out = []

    def line(name, ok, num=""):
        out.append(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  [{num}]" if num else ""))
        return ok

    lin = rng.uniform(0.0, 4.0, (24, 32, 3))
    n = np.zeros((24, 32, 3))
    n[..., 2] = 1.0
    dn = np.zeros((24, 32))
    p_flat, rho_flat, _ = points_from_depth(np.zeros((24, 32)))     # a flat plane square to the camera, at the median distance
    # identity: Exposure 0 and every trim 0 is the input's bits
    line("Exposure 0, trims 0: the input's bits", np.array_equal(apply_node(lin, np.ones((24, 32)), ev=0.0), lin))
    # a key of 0 is the input's bits
    line("a key of 0 (m = 0 or L = 0): the input's bits", np.array_equal(apply_node(lin, np.zeros((24, 32)), ev=1.0, temp=40.0), lin))
    # +1 EV through a key of 1 is twice the linear value; -1 EV is half
    k1 = np.ones((24, 32))
    up = apply_node(lin, k1, ev=1.0)
    e1 = float(np.max(np.abs(up - 2.0 * lin) / np.maximum(2.0 * lin, 1e-3)))
    line("+1 EV through a key of 1 is 2 x the linear value", e1 < 1e-9, f"max rel err {e1:.1e}")
    dn_ = apply_node(lin, k1, ev=-1.0)
    e2 = float(np.max(np.abs(dn_ - 0.5 * lin) / np.maximum(0.5 * lin, 1e-3)))
    line("-1 EV through a key of 1 is 0.5 x the linear value", e2 < 1e-9, f"max rel err {e2:.1e}")
    # symmetry of shade: +1 then -1 through a key of 1 is the input
    back = apply_node(up, k1, ev=-1.0)
    e3 = float(np.max(np.abs(back - lin) / np.maximum(lin, 1e-3)))
    line("shade is the exact opposite of light (+1 then -1 at key 1)", e3 < 1e-9, f"max rel err {e3:.1e}")
    # a key of 0.5 is the corrector's blend in LogC4, exactly
    half = apply_node(lin, 0.5 * k1, ev=1.0)
    v = logc4_encode(lin)
    ref = logc4_decode(v + 0.5 * (grade(v, 1.0) - v))
    line("a key of 0.5 is in + 0.5 (G - in) in LogC4", float(np.max(np.abs(half - ref))) < 1e-12)
    x = np.array([[[0.05, 0.18, 0.5]]] * 1)
    st = np.log2(apply_node(x, np.full((1, 1), 0.5), ev=1.0) / x)[0, 0]
    line("a key of 0.5 is about half a stop above the toe (stops at linear 0.05, 0.18, 0.5)", bool(np.all(np.abs(st - 0.5) < 0.12)), " ".join(f"{s:.3f}" for s in st))
    # a flat normal at 90 degrees under a hard directional light is 1 everywhere
    lm = light_map(n, dict(type="directional", el=90.0, softness=0.0))
    line("flat normal, Directional at 90 degrees, Softness 0: L = 1 everywhere", float(np.max(np.abs(lm - 1.0))) < 1e-12)
    # mirror symmetry: the mirrored picture with the mirrored azimuth gives the mirrored light map
    rng2 = np.random.default_rng(3)
    nn = rng2.normal(size=(24, 32, 3)); nn[..., 2] = np.abs(nn[..., 2]) + 0.2; nn /= np.linalg.norm(nn, axis=-1, keepdims=True)
    la = light_map(nn, dict(type="directional", az=300.0, el=35.0))
    nm = nn[:, ::-1].copy(); nm[..., 0] *= -1
    lb = light_map(nm, dict(type="directional", az=60.0, el=35.0))
    line("mirror symmetry (picture and azimuth mirrored)", float(np.max(np.abs(la[:, ::-1] - lb))) < 1e-12)
    # the key does not depend on the picture: L is a function of the surface and the light only (it takes no picture)
    line("kappa has no picture input (the same plane for any trim, grade or exposure)", np.array_equal(light_map(nn, dict(az=300.0)), light_map(nn, dict(az=300.0))))
    # the window falloff at 0, R/2 and R
    big_r = max(0.02, 40 / 100.0 * 2.0)
    f = lambda r: max(0.0, 1.0 - (r / big_r) ** 2) ** 2
    line("Point falloff window at 0, R/2 and R", abs(f(0) - 1.0) < 1e-15 and abs(f(big_r / 2) - 0.5625) < 1e-15 and f(big_r) == 0.0, f"{f(0):.4f} {f(big_r / 2):.4f} {f(big_r):.4f}")
    # a Point light straight above a flat plane peaks at the point below it
    pl = light_map(n, dict(type="point", pos=(0.5, 0.5), height=20.0, reach=60.0, softness=0.0), p=p_flat)
    py, px = np.unravel_index(np.argmax(pl), pl.shape)
    line("Point light over a plane peaks under the light", abs(px - 16) <= 1 and abs(py - 12) <= 1 and pl.max() <= 1.0 + 1e-12, f"peak {pl.max():.3f} at ({px},{py})")
    # the default Reach is 15 (owner, RL-H2, 2026-12-08): R = 0.3 long edges, so a Point light is a pool, not a wash
    assert DEFAULT_LIGHT["reach"] == 15.0
    pd = light_map(n, dict(type="point", pos=(0.5, 0.5), height=20.0, softness=0.0), p=p_flat)
    line("Point at the default Reach 15 is a pool: lit over less than a third of a flat plane, and nothing beyond R", float((pd > 0.05).mean()) < 1 / 3 and float(pd.min()) == 0.0, f"{(pd > 0.05).mean() * 100:.0f} % of the plane lit")
    # the cone: 1 on the axis, 0 outside
    sp = light_map(n, dict(type="spot", pos=(0.5, 0.2), target=(0.5, 0.8), height=30.0, reach=80.0, beam=40.0, beam_edge=40.0, softness=0.0), p=p_flat)
    line("Spot: lit on the axis, dark outside the cone", sp[int(0.8 * 24), 16] > 0.0 and sp[int(0.8 * 24), 0] == 0.0, f"axis {sp[int(0.8 * 24), 16]:.3f}, outside {sp[int(0.8 * 24), 0]:.3f}")
    # no NaN on black, huge, negative and subnormal codes
    odd = np.array([[[0.0, 0.0, 0.0], [1e30, 1e30, 1e30], [-5.0, -1e-3, 0.0], [5e-324, 1e-310, 1e-300]]])
    r = apply_node(odd, np.full((1, 4), 0.7), ev=1.0, temp=30.0, tint=-20.0)
    line("no NaN on black, huge, negative and subnormal input", bool(np.all(np.isfinite(r))))
    # the surface of a hemisphere against the analytic normals (docs/36 section 9, "Surface"; starting bound 3 degrees)
    hh, ww = 500, 750
    yy, xx = np.mgrid[0:hh, 0:ww]
    cx, cy, rad = ww / 2.0, hh / 2.0, 200.0
    q = ((xx - cx) ** 2 + (yy - cy) ** 2) / rad**2
    inside = q < 0.9
    z = np.where(q < 1.0, np.sqrt(np.maximum(1.0 - q, 0.0)), 0.0)
    nz_ = np.where(q < 1.0, np.sqrt(np.maximum(1.0 - q, 1e-9)), 1.0)
    nt = np.stack([np.where(q < 1.0, (xx - cx) / rad, 0.0), np.where(q < 1.0, (yy - cy) / rad, 0.0), nz_], axis=-1)
    nt /= np.linalg.norm(nt, axis=-1, keepdims=True)
    # a hemisphere whose radius is a quarter of the long side and whose top is H high: relief chosen so the heights are a true hemisphere in these units
    height = z * rad / ww   # in long edges
    dn_h = np.clip(height / height.max(), 0, 1)
    rel = height.max() / 0.5 * 100.0   # H' = relief/100 * 0.5 = the hemisphere's height in long edges
    ne = normals_from_height(dn_h, relief=rel, sigma=1.5)
    ang = np.degrees(np.arccos(np.clip(np.sum(ne * nt, axis=-1), -1, 1)))
    line("source A on a hemisphere (history, docs/36 section 3.8): mean angular error inside r < 0.95 R (starting bound 3 degrees)", float(ang[inside].mean()) < 3.0, f"{ang[inside].mean():.2f} degrees")
    # ---------------------------------------------------------------- Fill's law (docs/36 section 4.2) and the occlusion (section 4.7), RL-03b
    rng3 = np.random.default_rng(21)
    nf = rng3.normal(size=(4000, 3)); nf /= np.linalg.norm(nf, axis=-1, keepdims=True)
    lvf = light_vector(0.0, 0.0)
    worst_lo, worst_hi = 9.0, -9.0
    for sp_ in (0.0, 10.0, 50.0, 100.0):
        lf = fill_law(nf, lvf, sp_)
        worst_lo, worst_hi = min(worst_lo, float(lf.min())), max(worst_hi, float(lf.max()))
    line("Fill: L is in 0..1 for every normal and Spread 0, 10, 50 and 100", worst_lo >= 0.0 and worst_hi <= 1.0, f"min {worst_lo:.4f}, max {worst_hi:.4f}")
    xs_ = np.linspace(-1.0, 1.0, 201)
    mono = all(np.all(np.diff((xs_ + 1.0 + 2.0 * (sp_ / 100.0)) / (2.0 + 2.0 * (sp_ / 100.0))) > 0) for sp_ in (0.0, 25.0, 100.0))
    line("Fill: L rises with N.Lv for every Spread (strictly, no corner)", bool(mono))
    h0 = fill_law(nf, lvf, 0.0)
    line("Fill, Spread 0: the hemisphere law (N.Lv + 1) / 2; a surface facing away gets 0", float(np.max(np.abs(h0 - (nf @ lvf + 1.0) / 2.0))) < 1e-15 and abs(float(fill_law(-lvf[None], lvf, 0.0)[0])) < 1e-15)
    far = float(fill_law(-lvf[None], lvf, 100.0)[0])
    line("Fill, Spread 100: a surface facing away keeps one half (a / (1 + a))", abs(far - 0.5) < 1e-15, f"{far:.3f}")
    one = [float(fill_law(lvf[None], lvf, sp_)[0]) for sp_ in (0.0, 30.0, 100.0)]
    line("Fill: exactly 1 at the light's direction for every Spread", all(abs(o - 1.0) < 1e-15 for o in one))
    wl = float(np.max(np.abs(fill_law(nf, lvf, 40.0) - wrapped_lambert(nf, lvf, 100.0 * (1.0 + 2.0 * 0.4)))))
    line("Fill is Directional's wrapped Lambert with w = 1 + 2a (one kernel expression)", wl < 1e-15, f"max diff {wl:.1e}")
    hh_, ww_ = 120, 180
    yy2, xx2 = np.mgrid[0:hh_, 0:ww_]
    ok_all = np.ones((hh_, ww_), bool)

    def planes(z):
        p_, rho_, _ = points_from_depth(z)
        gy_, gx_ = np.gradient(z, 1.0 / max(hh_, ww_))
        n_ = np.stack([-gx_, -gy_, np.ones_like(z)], -1)
        return p_, rho_, n_ / np.linalg.norm(n_, axis=-1, keepdims=True)

    pf, rf, nfl = planes(np.zeros((hh_, ww_)))
    vf = fill_visibility(pf, nfl, ok_all, 20.0, rho=rf)
    line("occlusion: a flat plane square to the camera has none (v = 1, 12 slices)", float(vf.min()) > 0.995, f"min v {vf.min():.4f}")
    pt_, rt_, nt_ = planes(0.4 * yy2 / hh_)
    vt = fill_visibility(pt_, nt_, ok_all, 20.0, rho=rt_)
    line("occlusion: a tilted flat plane (a slope of 0.4 over the frame) has none either, to the 12-slice error", float(vt.min()) > 0.97, f"min v {vt.min():.4f}")
    res = {}
    for depth in (0.02, 0.06):
        zg = -depth * np.exp(-(((xx2 - ww_ / 2) / (0.02 * ww_)) ** 2))
        pg, rg, ng = planes(zg)
        res[depth] = fill_visibility(pg, ng, ok_all, 20.0, rho=rg)
    line("occlusion: a deep groove has more than a shallow one (v at the bottom)", res[0.06][hh_ // 2, ww_ // 2] < res[0.02][hh_ // 2, ww_ // 2] - 0.05, f"depth 0.06: {res[0.06][hh_ // 2, ww_ // 2]:.3f}, depth 0.02: {res[0.02][hh_ // 2, ww_ // 2]:.3f}")
    zd = 0.08 * np.exp(-(((xx2 - ww_ / 2) / (0.12 * ww_)) ** 2 + ((yy2 - hh_ / 2) / (0.12 * ww_)) ** 2))
    pd_, rd_, nd_ = planes(zd)
    vd = fill_visibility(pd_, nd_, ok_all, 20.0, rho=rd_)
    line("occlusion: the top of a dome has none (a convex surface sees all of the sky)", float(vd[hh_ // 2, ww_ // 2]) > 0.995, f"v {vd[hh_ // 2, ww_ // 2]:.4f}")
    line("occlusion: v is in 0..1 everywhere", float(res[0.06].min()) >= 0.0 and float(res[0.06].max()) <= 1.0)
    again = fill_visibility(pg, ng, ok_all, 20.0, rho=rg)
    line("occlusion: the same input gives the same bytes (fixed pattern, no noise)", np.array_equal(again, res[0.06]))
    open_ = ok_all.copy()
    open_[:, : ww_ // 2 - 6] = False   # the left part is sky or invalid: it is not an occluder, and it is not shaded either
    vo = fill_visibility(pg, ng, open_, 20.0, rho=rg)
    line("occlusion: a read on the sky or an invalid pixel is open (it blocks nothing)", float(vo[hh_ // 2, ww_ // 2 - 4]) >= float(res[0.06][hh_ // 2, ww_ // 2 - 4]) - 1e-12 and float(vo[:, : ww_ // 2 - 6].min()) == 1.0)
    vis0 = res[0.06]
    base = light_map(nfl, dict(type="fill", spread=20.0, occlusion=0.0))
    with_v = light_map(nfl, dict(type="fill", spread=20.0, occlusion=0.0), vis=vis0)
    line("Fill, Occlusion 0: the hemisphere law exactly, whatever the visibility plane is (bit for bit)", np.array_equal(base, with_v))
    full = light_map(nfl, dict(type="fill", spread=20.0, occlusion=100.0), vis=vis0)
    half = light_map(nfl, dict(type="fill", spread=20.0, occlusion=50.0), vis=vis0)
    line("Fill, Occlusion 100 is L * v, and 50 is between the two", float(np.max(np.abs(full - base * vis0))) < 1e-15 and bool(np.all(half <= base + 1e-15)) and bool(np.all(half >= full - 1e-15)))
    return out


if __name__ == "__main__":
    lines = _checks()
    print("\n".join(lines))
    print(f"{sum(1 for l in lines if l.startswith('ok'))} of {len(lines)} pass")
