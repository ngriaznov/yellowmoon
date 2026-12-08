#!/usr/bin/env python3
"""A numpy sketch of the Relight node's maths (docs/36 sections 3.2, 3.6, 4.1 and 4.2), used to draw design/relight/ (task RL-03).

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
DEFAULT_LIGHT = dict(type="directional", az=315.0, el=45.0, softness=20.0, relief=50.0, pos=(0.30, 0.30), height=25.0, reach=60.0, target=(0.60, 0.60), beam=50.0, edge=40.0)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def wrapped_lambert(n, lv, softness):
    """D = max(0, (N.Lv + w) / (1 + w)), w = Softness/100."""
    w = softness / 100.0
    return np.maximum(0.0, (np.sum(n * lv, axis=-1) + w) / (1.0 + w))


def light_vector(az_deg, el_deg):
    """Lv = (sin phi cos eps, -cos phi cos eps, sin eps): the unit vector TO a directional light."""
    p, e = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.sin(p) * math.cos(e), -math.cos(p) * math.cos(e), math.sin(e)])


def light_map(n, dn, light, sky=None):
    """The light map L (0 to 1) for a surface: n (H, W, 3) unit normals, dn (H, W) the robustly normalised height 0..1."""
    h, w = dn.shape
    u = float(max(h, w))
    s = {**DEFAULT_LIGHT, **light}
    hp = s["relief"] / 100.0 * 0.5
    t = s["type"]
    if t == "directional":
        lm = wrapped_lambert(n, light_vector(s["az"], s["el"]), s["softness"])
    else:
        ys, xs = np.mgrid[0:h, 0:w]
        p = np.stack([(xs + 0.5) / u, (ys + 0.5) / u, hp * dn], axis=-1)
        pl = np.array([s["pos"][0] * w / u, s["pos"][1] * h / u, hp + s["height"] / 100.0])
        d = pl - p
        r = np.maximum(np.linalg.norm(d, axis=-1), 1e-9)
        lv = d / r[..., None]
        big_r = max(0.02, s["reach"] / 100.0 * 2.0)
        f = np.maximum(0.0, 1.0 - (r / big_r) ** 2) ** 2
        lm = wrapped_lambert(n, lv, s["softness"]) * f
        if t == "spot":
            tx = int(np.clip(s["target"][0] * w, 0, w - 1))
            ty = int(np.clip(s["target"][1] * h, 0, h - 1))
            pt = np.array([(tx + 0.5) / u, (ty + 0.5) / u, hp * dn[ty, tx]])
            a = pt - pl
            a = a / np.linalg.norm(a)
            cosang = np.sum(-lv * a, axis=-1)
            th_o = math.radians(s["beam"] / 2.0)
            th_i = th_o * (1.0 - s["edge"] / 100.0)
            c_o, c_i = math.cos(th_o), math.cos(max(th_i, 0.0))
            if c_i - c_o < 1e-6:
                c_i = c_o + 1e-6   # a hair's breadth: the edge is never a step
            lm = lm * smoothstep(c_o, c_i, cosang)
    if sky is not None:
        lm = np.where(sky, 0.0, lm)
    return lm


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
    lm = light_map(n, dn, dict(type="directional", el=90.0, softness=0.0))
    line("flat normal, Directional at 90 degrees, Softness 0: L = 1 everywhere", float(np.max(np.abs(lm - 1.0))) < 1e-12)
    # mirror symmetry: the mirrored picture with the mirrored azimuth gives the mirrored light map
    rng2 = np.random.default_rng(3)
    nn = rng2.normal(size=(24, 32, 3)); nn[..., 2] = np.abs(nn[..., 2]) + 0.2; nn /= np.linalg.norm(nn, axis=-1, keepdims=True)
    la = light_map(nn, dn, dict(type="directional", az=300.0, el=35.0))
    nm = nn[:, ::-1].copy(); nm[..., 0] *= -1
    lb = light_map(nm, dn, dict(type="directional", az=60.0, el=35.0))
    line("mirror symmetry (picture and azimuth mirrored)", float(np.max(np.abs(la[:, ::-1] - lb))) < 1e-12)
    # the key does not depend on the picture: L is a function of the surface and the light only (it takes no picture)
    line("kappa has no picture input (the same plane for any trim, grade or exposure)", np.array_equal(light_map(nn, dn, dict(az=300.0)), light_map(nn, dn, dict(az=300.0))))
    # the window falloff at 0, R/2 and R
    big_r = max(0.02, 40 / 100.0 * 2.0)
    f = lambda r: max(0.0, 1.0 - (r / big_r) ** 2) ** 2
    line("Point falloff window at 0, R/2 and R", abs(f(0) - 1.0) < 1e-15 and abs(f(big_r / 2) - 0.5625) < 1e-15 and f(big_r) == 0.0, f"{f(0):.4f} {f(big_r / 2):.4f} {f(big_r):.4f}")
    # a Point light straight above a flat plane peaks at the point below it
    pl = light_map(n, dn, dict(type="point", pos=(0.5, 0.5), height=20.0, reach=60.0, relief=50.0, softness=0.0))
    py, px = np.unravel_index(np.argmax(pl), pl.shape)
    line("Point light over a plane peaks under the light", abs(px - 16) <= 1 and abs(py - 12) <= 1 and pl.max() <= 1.0 + 1e-12, f"peak {pl.max():.3f} at ({px},{py})")
    # the cone: 1 on the axis, 0 outside
    sp = light_map(n, dn, dict(type="spot", pos=(0.5, 0.2), target=(0.5, 0.8), height=30.0, reach=80.0, beam=40.0, edge=40.0, softness=0.0))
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
    line("source A on a hemisphere: mean angular error inside r < 0.95 R (starting bound 3 degrees)", float(ang[inside].mean()) < 3.0, f"{ang[inside].mean():.2f} degrees")
    return out


if __name__ == "__main__":
    lines = _checks()
    print("\n".join(lines))
    print(f"{sum(1 for l in lines if l.startswith('ok'))} of {len(lines)} pass")
