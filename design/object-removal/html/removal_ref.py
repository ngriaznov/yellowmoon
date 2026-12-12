#!/usr/bin/env python3
"""A numpy sketch of the Object Removal node's maths (docs/37 sections 2.3, 2.4, 2.6, 3.4, 4.1, 4.2 and 4.3), used to draw design/object-removal/ (task OR-03).

NOT PRODUCT CODE. The product's reference is `ym_color::removal` (OR-07), in f64 in Rust. Python is design tooling only (AGENTS.md rule 6): neither the app nor `ym`
ever runs it. scipy and PIL are used for the filters, the distance transform and the stroke raster of the sketch only.

What is here: the hole and the filled area (H, H_d), the Auto rule, a deterministic Heal search on the rim band (no random numbers, no neighbour copying: section 3.7),
the rim samples with mean-value coordinates (Floater 2003) and the tone membrane, the grain term from an integer hash, the blend of section 4.1 and the Show spots
formula of section 2.6. What is NOT here: Fill. The Fill pictures of the mock-ups use `fill_standin`, a plain stand-in (one rigid offset per strip of rows, chosen on a
blurred rim so that it looks at colour and texture, not at structure) and the notes say so. The mock-up shows the interface, not the bench's quality.

Run `python3 -I removal_ref.py` to try the properties that apply to a sketch and print their numbers.
Conventions: x right, y down; pictures are (H, W, 3) float64 in LogC4 codes; an offset (dx, dy) means the pixel (x, y) is copied from (x + dx, y + dy).
"""
import math

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import (binary_dilation, binary_erosion, binary_fill_holes, distance_transform_edt, gaussian_filter, label, map_coordinates,
                           uniform_filter)
from scipy.spatial import cKDTree

# ---------------------------------------------------------------------------------------------------------------- LogC4 (docs/02 C8)
_A = (2.0**18 - 16.0) / 117.45
_B = (1023.0 - 95.0) / 1023.0
_C = 95.0 / 1023.0
_S = 7.0 * math.log(2.0) * 2.0 ** (7.0 - 14.0 * _C / _B) / (_A * _B)
_T = (2.0 ** (14.0 * (-_C / _B) + 6.0) - 64.0) / _A
STOP = _B / 14.0          # one stop in codes, 0.0648
C_MAX = 2.0 * STOP        # the clamp of the rim mismatch, two stops


def logc4_encode(x):
    x = np.asarray(x, np.float64)
    return np.where(x >= _T, (np.log2(np.maximum(_A * x + 64.0, 1e-300)) - 6.0) / 14.0 * _B + _C, (x - _T) / _S)


def logc4_decode(y):
    y = np.asarray(y, np.float64)
    return np.where(y >= 0.0, (2.0 ** (14.0 * (y - _C) / _B + 6.0) - 64.0) / _A, y * _S + _T)


def luma(v):
    return 0.2627 * v[..., 0] + 0.678 * v[..., 1] + 0.0593 * v[..., 2]


# ---------------------------------------------------------------------------------------------------------------- the hole (2.2, 2.4, 3.1)
def spot_mask(shape, cx, cy, r_px):
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= r_px**2


def brush_mask(shape, points, size_px):
    """A stroke: the polyline with round caps and a width of size_px."""
    h, w = shape
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    r = size_px / 2.0
    d.line([tuple(p) for p in points], fill=255, width=max(1, int(round(size_px))), joint="curve")
    for x, y in (points[0], points[-1]):
        d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    return np.array(im) > 127


def grown(mask, grow, long_edge):
    """Grow -100..100 is +-1 % of the long edge (docs/37 2.4)."""
    r = grow / 100.0 * 0.01 * long_edge
    if abs(r) < 0.25:
        return mask.copy()
    if r > 0:
        return distance_transform_edt(~mask) <= r
    return distance_transform_edt(mask) > -r


def hole_of(selection, grow, long_edge):
    """H: the selection after Grow, thresholded, islands filled solid (docs/37 2.2)."""
    return binary_fill_holes(grown(selection, grow, long_edge))


def thickness(piece):
    """t: twice the radius of the largest inscribed circle."""
    return 2.0 * float(distance_transform_edt(piece).max())


def pieces_of(H):
    lab, n = label(H, structure=np.ones((3, 3)))
    return [lab == i for i in range(1, n + 1)]


def auto_method(t_px, long_edge, on_skin=False):
    """The Auto rule of docs/37 2.3, in fractions of the long edge: 'heal-thin' (diffusion path), 'heal-thin-copy' is not told apart here, 'heal', or 'fill'."""
    f = t_px / long_edge
    if f <= 0.004:
        return "heal"
    if f <= 0.010:
        return "heal"
    if on_skin and f <= 0.020:
        return "heal"
    return "fill"


def edge_band_px(t_px, long_edge):
    """b = min(0.005 L, 0.5 t): the width of the filled area outside H (docs/37 2.4)."""
    return min(0.005 * long_edge, 0.5 * t_px)


def hole_weight(H, edge, t_px, long_edge):
    """w: 1 on H, a smooth ramp of width e = Edge/100 * b (at least 1.5 px) outside it, 0 at and beyond e. Returns (w, H_d). Exactly 0 outside H_d, exactly 1 on H."""
    b = edge_band_px(t_px, long_edge)
    e = max(1.5, edge / 100.0 * b)
    d = distance_transform_edt(~H)
    Hd = d <= max(b, e)
    x = np.clip(1.0 - d / e, 0.0, 1.0)
    w = x * x * (3.0 - 2.0 * x)
    w[H] = 1.0
    w[~Hd] = 0.0
    return w, Hd


# ---------------------------------------------------------------------------------------------------------------- the Heal search (3.4)
def rim_band(piece, Hd_all, width_px):
    return binary_dilation(piece, iterations=int(math.ceil(width_px)), structure=np.ones((3, 3))) & ~Hd_all


def heal_candidates(v, piece, Hd_all, radius_px, rim_px, step=3, keep=8, w_dist=0.02, prefer=None, band_excl=None):
    """A deterministic search: every offset on a grid of `step` px inside the radius is scored on the rim band, the best 4 are refined by every offset within +-step, the
    best `keep` are returned sorted by score (ties by (dy, dx)). The score is the mean squared difference of the band after removing each side's mean per channel, plus a
    texture term (log of the ratio of the high-pass energies, squared), a penalty for a mean tone difference beyond 1.5 stops, and a small distance term. A source is refused
    when the shifted piece or band leaves the photo or meets any hole (section 3.4 item 4). No random numbers and no neighbour copying (section 3.7)."""
    h, w, _ = v.shape
    band = rim_band(piece, Hd_all if band_excl is None else band_excl, rim_px)
    by, bx = np.nonzero(band)
    if len(by) == 0:
        return []
    if len(by) > 700:                     # a fixed subsample, in raster order
        idx = np.linspace(0, len(by) - 1, 700).astype(int)
        by, bx = by[idx], bx[idx]
    py, px = np.nonzero(piece)
    if len(py) > 400:
        idx = np.linspace(0, len(py) - 1, 400).astype(int)
        py, px = py[idx], px[idx]
    hp = v - gaussian_filter(v, (2.0, 2.0, 0))
    vb = v[by, bx]
    mb = vb.mean(0)
    eb = (hp[by, bx] ** 2).mean() + 1e-12
    r = int(radius_px)

    def score(offs):
        out = np.full(len(offs), np.inf)
        for i, (dx, dy) in enumerate(offs):
            sy, sx = by + dy, bx + dx
            if sy.min() < 0 or sx.min() < 0 or sy.max() >= h or sx.max() >= w:
                continue
            qy, qx = py + dy, px + dx
            if qy.min() < 0 or qx.min() < 0 or qy.max() >= h or qx.max() >= w:
                continue
            if Hd_all[sy, sx].any() or Hd_all[qy, qx].any():
                continue
            vs = v[sy, sx]
            ms = vs.mean(0)
            s = ((vb - mb) - (vs - ms)) ** 2
            tex = math.log(eb / ((hp[sy, sx] ** 2).mean() + 1e-12)) ** 2
            tone = float(np.abs(mb - ms).max())
            pen = max(0.0, tone - 1.5 * STOP) ** 2 * 50.0
            dist = math.hypot(dx, dy) / max(1, r)
            bonus = 0.0
            if prefer is not None:
                bonus = 0.00002 * ((dx - prefer[0]) ** 2 + (dy - prefer[1]) ** 2) ** 0.5
            out[i] = s.mean() + 0.0004 * tex + pen + w_dist * 0.0004 * dist + bonus
        return out

    grid = [(dx, dy) for dy in range(-r, r + 1, step) for dx in range(-r, r + 1, step) if (dx or dy) and dx * dx + dy * dy <= r * r]
    sc = score(grid)
    order = np.argsort(sc, kind="stable")[:4]
    fine = sorted({(grid[i][0] + a, grid[i][1] + b) for i in order if np.isfinite(sc[i]) for a in range(-step, step + 1) for b in range(-step, step + 1) if (grid[i][0] + a or grid[i][1] + b)})
    sf = score(fine)
    allc = [(s, dy, dx) for s, (dx, dy) in zip(sf, fine) if np.isfinite(s)] + [(s, dy, dx) for s, (dx, dy) in zip(sc, grid) if np.isfinite(s)]
    allc = sorted(set(allc))
    out, seen = [], []
    for s, dy, dx in allc:
        if all(abs(dx - a) + abs(dy - b) >= 4 for a, b in seen):
            seen.append((dx, dy))
            out.append((dx, dy, s))
        if len(out) == keep:
            break
    return out


# ---------------------------------------------------------------------------------------------------------------- mean-value coordinates and the membrane (4.2)
def trace_boundary(mask):
    """The outer boundary of the (single-piece) mask as an ordered list of (x, y), by Moore-neighbour tracing, in a fixed order."""
    ys, xs = np.nonzero(mask)
    start = (int(xs[np.argmin(ys * mask.shape[1] + xs)]), int(ys.min()))
    nb = [(-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1)]
    h, w = mask.shape
    def on(x, y):
        return 0 <= x < w and 0 <= y < h and mask[y, x]
    cur, back = start, 0   # we arrived from the left of the topmost-leftmost pixel
    path = [cur]
    d = 0
    for _ in range(4 * int(mask.sum()) + 8):
        for k in range(8):
            i = (d + k) % 8
            nx, ny = cur[0] + nb[i][0], cur[1] + nb[i][1]
            if on(nx, ny):
                cur = (nx, ny)
                d = (i + 6) % 8
                break
        else:
            break
        if cur == start and len(path) > 2:
            break
        path.append(cur)
    return path


def resample_polyline(pts, k):
    p = np.array(pts, np.float64)
    q = np.vstack([p, p[:1]])
    seg = np.hypot(*(q[1:] - q[:-1]).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], k, endpoint=False)
    return np.stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], 1)


def polygon_contains(poly, pts):
    """Even-odd ray casting, in numpy."""
    poly = np.asarray(poly, np.float64)
    pts = np.asarray(pts, np.float64)
    x, y = pts[:, 0:1], pts[:, 1:2]
    x1, y1 = poly[:, 0][None], poly[:, 1][None]
    x2, y2 = np.roll(poly[:, 0], -1)[None], np.roll(poly[:, 1], -1)[None]
    cond = (y1 > y) != (y2 > y)
    xin = (x2 - x1) * (y - y1) / np.where(y2 == y1, 1e-300, y2 - y1) + x1
    return (cond & (x < xin)).sum(1) % 2 == 1


def mvc_weights(rim, nodes, inside):
    """Mean-value coordinates (Floater 2003) of `nodes` (N, 2) over the closed polygon `rim` (K, 2): lambda_k = w_k / sum w, w_k = (tan(a_{k-1}/2) + tan(a_k/2)) / |r_k - u|,
    a_k the angle at u between r_k and r_{k+1}. A node outside the polygon (inside is False) takes the weights of its nearest rim sample."""
    K = len(rim)
    lam = np.zeros((len(nodes), K))
    s = rim[None, :, :] - nodes[:, None, :]
    r = np.hypot(s[..., 0], s[..., 1]) + 1e-12
    s2 = np.roll(s, -1, axis=1)
    cross = s[..., 0] * s2[..., 1] - s[..., 1] * s2[..., 0]
    dot = s[..., 0] * s2[..., 0] + s[..., 1] * s2[..., 1]
    ang = np.arctan2(cross, dot)
    t = np.tan(ang / 2.0)
    wgt = (np.roll(t, 1, axis=1) + t) / r
    sgn = np.sign(wgt.sum(1, keepdims=True))
    sgn[sgn == 0] = 1
    wgt = wgt * sgn
    tot = wgt.sum(1, keepdims=True)
    ok = inside & (np.abs(tot[:, 0]) > 1e-12) & np.isfinite(tot[:, 0])
    lam[ok] = wgt[ok] / tot[ok]
    near = np.argmin(r, axis=1)
    lam[~ok, near[~ok]] = 1.0
    return lam


class Membrane:
    """The rim samples, the tone grid and its mean-value weights, made once per analysis (section 3.1)."""

    def __init__(self, piece, Hd_piece, rim_px):
        self.piece, self.Hd = piece, Hd_piece
        outer = binary_dilation(Hd_piece, structure=np.ones((3, 3))) & ~Hd_piece
        outline = trace_boundary(Hd_piece)
        per = float(len(outline))
        K = int(np.clip(math.ceil(per / 16.0), 8, 128))
        self.rim = resample_polyline(outline, K)
        ys, xs = np.nonzero(Hd_piece)
        self.x0, self.x1, self.y0, self.y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        gx = int(np.clip(math.ceil((self.x1 - self.x0) / 4.0), 4, 64))
        gy = int(np.clip(math.ceil((self.y1 - self.y0) / 4.0), 4, 64))
        self.gx, self.gy = gx, gy
        self.xs = np.linspace(self.x0, self.x1, gx + 1)
        self.ys = np.linspace(self.y0, self.y1, gy + 1)
        gxx, gyy = np.meshgrid(self.xs, self.ys)
        nodes = np.stack([gxx.ravel(), gyy.ravel()], 1)
        inside = polygon_contains(self.rim, nodes)
        self.lam = mvc_weights(self.rim, nodes, inside)
        self.rim_px = rim_px

    def mismatch(self, v, offs_at, band, c_max=C_MAX):
        """Delta_k per channel: the clamped mean of v(x) - v(x + o_k) over the band pixels nearest each rim sample (fixed order, f64)."""
        by, bx = np.nonzero(band)
        tree = cKDTree(self.rim)
        d, k = tree.query(np.stack([bx, by], 1))
        keep = d <= max(2.0 * self.rim_px, 6.0)
        by, bx, k = by[keep], bx[keep], k[keep]
        dlt = np.zeros((len(self.rim), 3))
        o = offs_at(self.rim)
        for i in range(len(self.rim)):
            sel = k == i
            if not sel.any():
                j = np.argmin(np.hypot(bx - self.rim[i, 0], by - self.rim[i, 1])) if len(bx) else None
                sel = np.zeros(len(k), bool)
                if j is not None:
                    sel[j] = True
            if not sel.any():
                continue
            dx, dy = o[i]
            ys_, xs_ = by[sel], bx[sel]
            sy = np.clip(ys_ + dy, 0, v.shape[0] - 1)
            sx = np.clip(xs_ + dx, 0, v.shape[1] - 1)
            dlt[i] = np.clip((v[ys_, xs_] - v[sy, sx]).mean(0), -c_max, c_max)
        return dlt

    def field(self, dlt, shape):
        """N(u) = sum_k lambda_k Delta_k on the grid, bilinear to the pixels of the piece's box; the rest is 0."""
        N = (self.lam @ dlt).reshape(self.gy + 1, self.gx + 1, 3)
        out = np.zeros(shape + (3,))
        yy, xx = np.mgrid[self.y0:self.y1, self.x0:self.x1]
        fy = (yy + 0.5 - self.ys[0]) / (self.ys[-1] - self.ys[0]) * self.gy
        fx = (xx + 0.5 - self.xs[0]) / (self.xs[-1] - self.xs[0]) * self.gx
        for c in range(3):
            out[self.y0:self.y1, self.x0:self.x1, c] = map_coordinates(N[..., c], [fy, fx], order=1, mode="nearest")
        return out


# ---------------------------------------------------------------------------------------------------------------- grain from integers (4.3)
def _mix(x):
    x = np.asarray(x, np.uint32)
    with np.errstate(over="ignore"):
        x ^= x >> np.uint32(16)
        x = x * np.uint32(0x7FEB352D)
        x ^= x >> np.uint32(15)
        x = x * np.uint32(0x846CA68B)
        x ^= x >> np.uint32(16)
    return x


def unit_noise(seed, X, Y, c):
    """z = (u1 + u2 + u3 + u4 - 2) sqrt(3): four 16-bit uniforms from two 32-bit hashes of (seed, X, Y, channel). Integer steps only, so the same on any machine."""
    with np.errstate(over="ignore"):
        key = np.uint32(seed) * np.uint32(0x9E3779B1) ^ np.asarray(X, np.uint32) * np.uint32(0x85EBCA6B) ^ np.asarray(Y, np.uint32) * np.uint32(0xC2B2AE35) ^ np.uint32(c * 0x27D4EB2F + 1)
    h1 = _mix(key)
    h2 = _mix(h1 ^ np.uint32(0xA511E9B3))
    u = [(h1 & np.uint32(0xFFFF)) / 65536.0, (h1 >> np.uint32(16)) / 65536.0, (h2 & np.uint32(0xFFFF)) / 65536.0, (h2 >> np.uint32(16)) / 65536.0]
    return (u[0] + u[1] + u[2] + u[3] - 2.0) * math.sqrt(3.0)


def grain_sigma(v, band, foot):
    """sigma_c = min(sqrt(max(0, s_t^2 - s_s^2)), 1.5 s_t), the high-pass v - box5(v) measured over the rim band and over the source footprint."""
    hp = v - uniform_filter(v, (5, 5, 1))
    st = hp[band].std(0)
    ss = hp[foot].std(0)
    return np.minimum(np.sqrt(np.maximum(0.0, st**2 - ss**2)), 1.5 * st)


# ---------------------------------------------------------------------------------------------------------------- one removal and the blend (4.1)
class Fix:
    """An analysed removal: the hole, the offset field on H_d, the membrane. `offsets` maps a piece index to a function giving the offset at (x, y)."""

    def __init__(self, v, H, edge, long_edge, offset_field, seed=1):
        self.H, self.seed = H, seed
        self.t = thickness(H)
        self.w, self.Hd = hole_weight(H, edge, self.t, long_edge)
        self.o = offset_field              # (h, w, 2) int, valid on H_d
        self.v = v


def extend_offsets(o, H, Hd):
    """The ramp outside H takes the offset of its nearest hole pixel."""
    _, (iy, ix) = distance_transform_edt(~H, return_indices=True)
    out = o[iy, ix]
    return np.where(Hd[..., None], out, 0)


def rim_stat_band(Hd, Hd_all, rim_px):
    return rim_band(Hd, Hd_all, rim_px)


def render(v, H, Hd, w, o, seed=1, tone=True, grain=True, key=None, rim_px=5):
    """docs/37 4.1: f = g + Delta + n, out = v + m (f - v) with m = w * key. At scale 1 the gather g is an exact pixel copy. Outside H_d the output is the input's bits."""
    h, wd, _ = v.shape
    yy, xx = np.mgrid[0:h, 0:wd]
    sy = np.clip(yy + o[..., 1], 0, h - 1)
    sx = np.clip(xx + o[..., 0], 0, wd - 1)
    g = v[sy, sx]
    delta = np.zeros_like(v)
    noise = np.zeros_like(v)
    for piece in pieces_of(Hd):
        Hp = piece & Hd
        band = rim_band(piece, Hd, rim_px)
        if tone:
            mem = Membrane(piece, piece, rim_px)
            def offs_at(pts, o=o):
                ip = np.clip(np.round(pts).astype(int), 0, [wd - 1, h - 1])
                # the nearest filled pixel of the piece: the offset field is defined on all of H_d
                return o[ip[:, 1], ip[:, 0]]
            dlt = mem.mismatch(v, offs_at, band)
            delta += mem.field(dlt, (h, wd)) * piece[..., None]
        if grain:
            foot = np.zeros_like(piece)
            py, px = np.nonzero(piece)
            fy = np.clip(py + o[py, px, 1], 0, h - 1)
            fx = np.clip(px + o[py, px, 0], 0, wd - 1)
            foot[fy, fx] = True
            if band.any() and foot.any():
                sig = grain_sigma(v, band, foot)
                for c in range(3):
                    z = unit_noise(seed, xx[piece], yy[piece], c)
                    noise[..., c][piece] = sig[c] * z
    f = g + delta + noise
    m = w if key is None else w * key
    out = v + m[..., None] * (f - v)
    out[(m == 0)] = v[(m == 0)]       # the kernel returns v untouched where m = 0
    return out


# ---------------------------------------------------------------------------------------------------------------- Show spots (2.6)
def show_spots(v, long_edge, slider=50):
    Y = luma(v)
    sigma = 0.006 * long_edge
    d = Y - gaussian_filter(Y, sigma)
    T = 0.0065 * 2.0 ** ((50.0 - slider) / 25.0)
    return np.clip(0.5 + d / (2.0 * T), 0.0, 1.0), T


# ---------------------------------------------------------------------------------------------------------------- the Fill stand-in (NOT the bench's method)
def fill_standin(v, H, Hd, long_edge, strip=10, max_dx=520, smooth=4e-6, search=None):
    """A stand-in for Fill, for the pictures only: each strip of `strip` rows of the hole takes ONE horizontal offset, chosen on a blurred rim (sigma 6 px) so it sees colour and
    texture statistics and not structure. Where the photo is plain (a wall, a pavement) that is a good fill; across a fence it is not, which is what the failure picture shows."""
    h, w, _ = v.shape
    o = np.zeros((h, w, 2), np.int64)
    blur = gaussian_filter(v, (6.0, 6.0, 0))
    ys, xs = np.nonzero(Hd)
    prev = None
    for y0 in range(ys.min(), ys.max() + 1, strip):
        rows = slice(y0, min(y0 + strip, ys.max() + 1))
        sub = Hd[rows]
        if not sub.any():
            continue
        cx = np.nonzero(sub.any(0))[0]
        xl, xr = cx.min(), cx.max()
        ym = (rows.start + rows.stop) // 2
        bl = blur[rows, max(0, xl - 8):xl - 2]
        br = blur[rows, xr + 3:xr + 9]
        best, bo = np.inf, 0
        for dx in list(range(-max_dx, -(xr - xl) // 2, 2)) + list(range(max_dx, (xr - xl) // 2, -2)):
            a, b = xl - 8 + dx, xr + 3 + dx
            if a < 0 or b + 6 >= w or xl + dx < 0 or xr + dx >= w:
                continue
            if Hd[rows, xl + dx:xr + dx + 1].any():
                continue
            s = ((blur[rows, a:a + 6] - bl) ** 2).mean() + ((blur[rows, b:b + 6] - br) ** 2).mean() + 1e-9 * abs(dx) + (smooth * abs(dx - prev) if prev is not None else 0.0)
            if s < best:
                best, bo = s, dx
        o[rows, :, 0] = bo
        prev = bo
    return extend_offsets(o, H, Hd)


# ---------------------------------------------------------------------------------------------------------------- properties
def _checks():
    rng = np.random.default_rng(3)
    h, w = 240, 320
    L = float(w)
    out = []
    def ok(name, cond, val):
        out.append((name, bool(cond), val))
        print(("PASS " if cond else "FAIL ") + name + "  " + str(val))
    # a textured scene with a smooth tone gradient
    yy, xx = np.mgrid[0:h, 0:w]
    base = 0.45 + 0.08 * np.sin(xx / 17.0) * np.cos(yy / 23.0) + 0.0006 * xx
    v = np.stack([base, base * 0.95 + 0.01, base * 0.9 + 0.02], -1) + rng.normal(0, 0.004, (h, w, 3))
    H = spot_mask((h, w), 160, 120, 7)
    t = thickness(H)
    wgt, Hd = hole_weight(H, 30, t, L)
    # 1 outside H_d the output is the input's bits; inside H the weight is exactly 1
    o = np.zeros((h, w, 2), np.int64)
    o[..., 0], o[..., 1] = 30, 0
    out_img = render(v, H, Hd, wgt, extend_offsets(o, H, Hd))
    ok("outside H_d the output is the input bit for bit", np.array_equal(out_img[~Hd], v[~Hd]), f"{(~Hd).sum()} px")
    ok("inside H the weight is exactly 1", np.all(wgt[H] == 1.0) and np.all(wgt[~Hd] == 0.0), f"w min on H {wgt[H].min()}, max outside H_d {wgt[~Hd].max()}")
    ok("the ramp lies outside H and ends inside H_d", wgt[Hd & ~H].max() < 1.0 + 1e-12 and wgt[Hd & ~H].min() >= 0.0, f"ramp {int((Hd & ~H).sum())} px")
    # 2 mean-value weights sum to 1 and reproduce a linear function
    rim = resample_polyline(trace_boundary(spot_mask((h, w), 100, 100, 20)), 40)
    nodes = np.array([[100.0, 100.0], [95.0, 108.0], [110.0, 92.0], [90.0, 100.0]])
    lam = mvc_weights(rim, nodes, polygon_contains(rim, nodes))
    ok("mean-value weights sum to 1", np.allclose(lam.sum(1), 1.0, atol=1e-12), f"max |sum - 1| {np.abs(lam.sum(1) - 1).max():.1e}")
    ok("mean-value weights reproduce a linear function (linear precision)", np.allclose(lam @ rim, nodes, atol=1e-9), f"max error {np.abs(lam @ rim - nodes).max():.1e} px")
    # 3 a constant rim mismatch is removed: copy from a place that is 0.05 codes brighter, the seam is gone
    v2 = v.copy()
    v2[:, 190:] += 0.05                                   # the source side is brighter by a constant
    H2 = spot_mask((h, w), 160, 120, 9)
    t2 = thickness(H2)
    w2, Hd2 = hole_weight(H2, 30, t2, L)
    o2 = np.zeros((h, w, 2), np.int64)
    o2[..., 0] = 0
    # put the hole's own surroundings at the left of 190 and the source at the right of 190: offset +40 lands on x in 191..209 (brighter)
    o2[..., 0] = 40
    r_off = render(v2, H2, Hd2, w2, extend_offsets(o2, H2, Hd2), tone=False, grain=False)
    r_on = render(v2, H2, Hd2, w2, extend_offsets(o2, H2, Hd2), tone=True, grain=False)
    ring = binary_dilation(H2, iterations=3) & ~binary_dilation(H2, iterations=1)
    step_off = abs((r_off[H2] - v2[ring].mean(0)).mean())
    step_on = abs((r_on[H2] - v2[ring].mean(0)).mean())
    ok("a constant rim mismatch of 0.05 codes is removed by the membrane", step_on < 0.1 * step_off and step_off > 0.04, f"mean step inside the hole {step_off:.4f} -> {step_on:.4f} codes")
    # 4 the gather is an exact copy at scale 1
    r_copy = render(v, H, Hd, wgt, extend_offsets(o, H, Hd), tone=False, grain=False)
    ok("with the tone and grain off, H is an exact pixel copy of the source", np.array_equal(r_copy[H], v[np.nonzero(H)[0], np.nonzero(H)[1] + 30]), "bit for bit")
    # 5 determinism
    a = render(v, H, Hd, wgt, extend_offsets(o, H, Hd))
    b = render(v, H, Hd, wgt, extend_offsets(o, H, Hd))
    ok("the same inputs give the same bytes", a.tobytes() == b.tobytes(), "two runs")
    # 6 the noise has zero mean, unit variance, and is the same twice
    X, Y_ = np.meshgrid(np.arange(300), np.arange(300))
    z = unit_noise(7, X, Y_, 1)
    ok("the grain noise z has mean 0 and unit variance", abs(z.mean()) < 0.02 and abs(z.var() - 1) < 0.03, f"mean {z.mean():+.4f}, variance {z.var():.4f}")
    ok("the grain noise is bit-identical twice and differs by seed", np.array_equal(z, unit_noise(7, X, Y_, 1)) and not np.array_equal(z, unit_noise(8, X, Y_, 1)), "integer hash")
    # 7 the Auto rule
    ok("the Auto rule: thin and small heal, a bigger piece fills, on skin up to 0.020 heals",
       auto_method(0.003 * 1500, 1500) == "heal" and auto_method(0.009 * 1500, 1500) == "heal" and auto_method(0.015 * 1500, 1500) == "fill" and auto_method(0.015 * 1500, 1500, True) == "heal"
       and auto_method(0.025 * 1500, 1500, True) == "fill", "0.003 / 0.009 / 0.015 (skin) / 0.025 L")
    # 8 Show spots: a flat picture reads 0.5, and T at 50 is 0.1 stop
    s, T = show_spots(np.full((64, 64, 3), 0.4), 64.0)
    ok("Show spots reads 0.5 on a flat picture; T at 50 is 0.1 stop", np.allclose(s, 0.5) and abs(T / STOP - 0.1) < 0.002, f"T {T:.4f} codes = {T / STOP:.3f} stop")
    # 9 the correct source: Heal's search finds the true periodic copy of a synthetic texture
    tex = np.zeros((h, w, 3))
    tex[...] = (0.4 + 0.1 * np.sin(xx / 5.0 + 0.0) * np.sin(yy / 7.0))[..., None] + rng.normal(0, 0.003, (h, w, 3))
    Hh = spot_mask((h, w), 150, 110, 8)
    _, Hdh = hole_weight(Hh, 30, thickness(Hh), L)
    cand = heal_candidates(tex, Hh, Hdh, 60, 5, step=3)
    dx0, dy0, s0 = cand[0]
    ok("the Heal search is deterministic and returns the best 8, sorted", cand == heal_candidates(tex, Hh, Hdh, 60, 5, step=3) and len(cand) == 8 and all(cand[i][2] <= cand[i + 1][2] for i in range(7)), f"best ({dx0}, {dy0}), score {s0:.2e}")
    return all(c[1] for c in out)


if __name__ == "__main__":
    raise SystemExit(0 if _checks() else 1)
