"""The fill methods of the Object Removal bench (OR-02, docs/37 sections 3.4, 3.6 and 4). Evaluation tooling; nothing ships.

Every method produces an **offset field**: for each pixel of the filled area `Hd`, the integer offset `(dy, dx)` of the
photo pixel it is copied from. The shared apply (`apply_field`, section 4: gather, mean-value-coordinates tone correction,
seeded grain, blend by the hole weight) makes the picture, so the methods differ only in how the field is found:

* `heal_field`    rigid offset per piece or segment, found by the deterministic coarse-to-fine rim search (section 3.4);
* `complete_field` option A, a coarse-to-fine patch completion with exhaustive search at the coarsest level and a fixed
  +-3 window at the finer ones (section 3.6.1), or, given a `guide` picture (a model's fill), the same search matching the
  guide instead of its own vote (options B and C);
* `apply_direct`  the reference rows only: a model's picture pasted in with the same tone correction (the product never
  writes a model's pixels).

No random numbers, no PatchMatch-style propagation of neighbours' offsets inside a level, no Poisson solve (section 3.7).
All pictures here are LogC4 code values, float, `(H, W, 3)`; masks are boolean `(H, W)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import find_contours, points_in_poly

from rm_common import (
    LOGC4_STOP,
    bbox,
    box_filter,
    dilate_disc,
    downsample2,
    downsample2_masked,
    hash_noise,
    piece_thickness,
)

#: Largest tone correction at a rim sample: two stops in codes (docs/37 section 4.2).
C_MAX = 2.0 * LOGC4_STOP
#: The `REMOVAL_RULES_VERSION` of the bench: the starting constants below are ours, not measured.
RULES = {
    "search_best_m": 32, "refine_px": 2, "window_px": 3, "patch": {"coarsest": 5, "middle": 7, "finest": 3},
    "band_frac_L": 0.003, "segment_frac_L": 0.10, "tone_refuse_stops": 2.0, "tone_penalty_from_stops": 1.5,
    "weights": {"texture": 0.2, "tone": 1.0, "distance": 0.05},
    # 0 = the spec as written (the best of the fixed window is kept). A positive value adds a deterministic pull towards the coarser
    # level's offset (a prior on the window, no neighbour copying); the bench's variant rows use it, the main run does not.
    "coherence": 0.0,
}


class NoSource(Exception):
    """No allowed source for a piece (docs/37 section 6.2: "Nothing to copy from")."""


@dataclass
class Field:
    """An offset field over a window. `oy`, `ox` are valid where `Hd` is true."""

    oy: np.ndarray
    ox: np.ndarray
    notes: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------------------------
# The hole: H, Hd, the weight
# ---------------------------------------------------------------------------------------------------------------


@dataclass
class Hole:
    """The person's mark `H`, the filled area `Hd` (H grown by the edge band) and the blend weight `w`, in a window."""

    H: np.ndarray
    Hd: np.ndarray
    w: np.ndarray
    t: float
    b: float
    L: int


def make_hole(H: np.ndarray, L: int) -> Hole:
    """`b = min(0.005, 0.5 t) L` (docs/37 section 3.1), `w = 1` on `H`, a smooth ramp to 0 at the edge of `Hd`."""
    t = piece_thickness(H)
    b = max(1.0, min(0.005 * L, 0.5 * t))
    d = ndi.distance_transform_edt(~H)
    Hd = d <= b
    x = np.clip(1.0 - d / b, 0.0, 1.0)
    w = np.where(H, 1.0, x * x * (3.0 - 2.0 * x))
    w = np.where(Hd, w, 0.0)
    return Hole(H=H, Hd=Hd, w=w, t=t, b=b, L=L)


# ---------------------------------------------------------------------------------------------------------------
# Heal: rim search (docs/37 section 3.4)
# ---------------------------------------------------------------------------------------------------------------


def _spaced_top(scores: np.ndarray, offs: np.ndarray, m: int, min_dist: int) -> np.ndarray:
    """Indices of the best `m` offsets at least `min_dist` apart (Chebyshev), ties by `(dy, dx)` raster order."""
    finite = np.isfinite(scores)
    idx = np.nonzero(finite)[0]
    if idx.size == 0:
        return idx
    order = idx[np.lexsort((offs[idx, 1], offs[idx, 0], scores[idx]))]
    keep: list[int] = []
    for i in order:
        if all(max(abs(offs[i, 0] - offs[j, 0]), abs(offs[i, 1] - offs[j, 1])) >= min_dist for j in keep):
            keep.append(int(i))
            if len(keep) == m:
                break
    return np.asarray(keep, dtype=np.int64)


class _Level:
    """One pyramid level of the rim search."""

    def __init__(self, img, hd, seg, scale, b_r, hp_src=None):
        self.img = img
        self.hd = hd
        self.seg = seg
        self.scale = scale
        h, w = hd.shape
        r = max(2, int(round(b_r / scale)))
        self.r = r
        d_hd = ndi.distance_transform_edt(~hd)
        d_seg = ndi.distance_transform_edt(~seg)
        band = (~hd) & (d_hd <= r) & (d_seg <= r + 1.5)
        self.band = np.argwhere(band)
        # the shifted piece must stay clear of every hole: forbidden = Hd grown by the band plus one
        self.bad = d_hd <= (r + 1.0)
        pts = np.argwhere(seg)
        if len(pts) > 1500:
            edge = np.argwhere(seg & ~ndi.binary_erosion(seg))
            step = max(1, len(pts) // 1000)
            pts = np.concatenate([edge, pts[::step]])
        self.pts = pts
        self.hp = box_filter(img, 3)
        self.hp = img - self.hp
        self.shape = (h, w)

    def score(self, offs: np.ndarray, R: float, weights: dict) -> np.ndarray:
        """Rim similarity of each offset (lower is better); `inf` where the offset is not allowed."""
        h, w = self.shape
        by, bx = self.band[:, 0], self.band[:, 1]
        if len(by) < 4:
            return np.full(len(offs), np.inf)
        a = self.img[by, bx]
        ma = a.mean(axis=0)
        ac = a - ma
        e_t = float((self.hp[by, bx] ** 2).mean())
        out = np.full(len(offs), np.inf)
        py, px = self.pts[:, 0], self.pts[:, 1]
        chunk = max(1, int(6e6 // max(1, len(by) * 3)))
        for s in range(0, len(offs), chunk):
            o = offs[s : s + chunk]
            yy = by[:, None] + o[None, :, 0]
            xx = bx[:, None] + o[None, :, 1]
            ok = ((yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)).all(axis=0)
            pyy = py[:, None] + o[None, :, 0]
            pxx = px[:, None] + o[None, :, 1]
            ok &= ((pyy >= 0) & (pyy < h) & (pxx >= 0) & (pxx < w)).all(axis=0)
            yc, xc = np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)
            ok &= ~self.bad[yc, xc].any(axis=0)
            ok &= ~self.bad[np.clip(pyy, 0, h - 1), np.clip(pxx, 0, w - 1)].any(axis=0)
            if not ok.any():
                continue
            g = self.img[yc, xc]  # (nB, K, 3)
            mb = g.mean(axis=0)  # (K, 3)
            tone = np.abs(ma[None, :] - mb).max(axis=1) / LOGC4_STOP
            d = ac[:, None, :] - (g - mb[None, :, :])
            mse = (d**2).mean(axis=(0, 2)) / (LOGC4_STOP**2)
            e_s = (self.hp[yc, xc] ** 2).mean(axis=(0, 2))
            eps = (0.1 * LOGC4_STOP) ** 2
            tex = np.log((e_t + eps) / (e_s + eps)) ** 2
            pen = np.maximum(0.0, tone - RULES["tone_penalty_from_stops"]) ** 2
            dist = (np.hypot(o[:, 0], o[:, 1]) * self.scale / max(R, 1.0)) ** 2
            sc = mse + weights["texture"] * tex + weights["tone"] * pen + weights["distance"] * dist
            sc = np.where(ok & (tone <= RULES["tone_refuse_stops"]), sc, np.inf)
            out[s : s + chunk] = sc
        return out


def rim_search(img: np.ndarray, seg: np.ndarray, hd: np.ndarray, R_h: float, b_r: float, n_down: int) -> list[tuple[int, int, float]]:
    """The deterministic coarse-to-fine search of docs/37 section 3.4 for one piece or segment `seg` (inside `hd`).
    Returns the best 8 `(dy, dx, score)` in full-resolution pixels, best first. Raises `NoSource`."""
    y0, y1, x0, x1 = bbox(seg)
    size = max(y1 - y0, x1 - x0)
    weights = RULES["weights"]
    levels: list[_Level] = []
    cur, known, hd_l, seg_l = img, ~hd, hd, seg
    for lv in range(n_down + 1):
        levels.append(_Level(cur, hd_l, seg_l, 2**lv, b_r))
        if lv < n_down:
            cur, unk = downsample2_masked(cur, known)
            hd_l = ndi.maximum_filter(hd_l[: cur.shape[0] * 2, : cur.shape[1] * 2].astype(np.uint8), size=2)[::2, ::2][: cur.shape[0], : cur.shape[1]].astype(bool)
            seg_l = ndi.maximum_filter(seg_l[: cur.shape[0] * 2, : cur.shape[1] * 2].astype(np.uint8), size=2)[::2, ::2][: cur.shape[0], : cur.shape[1]].astype(bool)
            known = ~(hd_l | unk)
    scale_up = 1.0
    for attempt in range(5):
        rad = (R_h + size) * scale_up
        # start at the coarsest level; when the window is too small for any allowed source there, start one level finer
        for start in range(n_down, -1, -1):
            top, best_scores = None, None
            for lv in range(start, -1, -1):
                L_ = levels[lv]
                if top is None:
                    rr = int(math.ceil(rad / L_.scale))
                    gy, gx = np.mgrid[-rr : rr + 1, -rr : rr + 1]
                    offs = np.stack([gy.ravel(), gx.ravel()], axis=1)
                else:
                    d = np.mgrid[-RULES["refine_px"] : RULES["refine_px"] + 1, -RULES["refine_px"] : RULES["refine_px"] + 1].reshape(2, -1).T
                    cand = (top[:, None, :] * 2 + d[None, :, :]).reshape(-1, 2)
                    offs = np.unique(cand, axis=0)
                sc = L_.score(offs, rad, weights)
                keep = _spaced_top(sc, offs, RULES["search_best_m"] if lv > 0 else 8, 4 if lv > 0 else 1)
                if keep.size == 0:
                    top = None
                    break
                top = offs[keep]
                best_scores = sc[keep]
            if top is not None:
                return [(int(o[0]), int(o[1]), float(s)) for o, s in zip(top, best_scores)]
        scale_up *= 1.8
    raise NoSource("no allowed source for the piece")


def heal_field(img: np.ndarray, hole: Hole) -> Field:
    """Heal baseline: one rigid offset per piece, or per segment of at most 0.10 L of a long piece (docs/37 section 3.4)."""
    Hd, L = hole.Hd, hole.L
    oy = np.zeros(Hd.shape, np.int32)
    ox = np.zeros(Hd.shape, np.int32)
    lab, n = ndi.label(Hd, structure=np.ones((3, 3)))
    b_r = max(3.0, RULES["band_frac_L"] * L)
    notes = {"segments": 0}
    for pid in range(1, n + 1):
        piece = lab == pid
        t = piece_thickness(piece & hole.H) or piece_thickness(piece)
        R_h = float(np.clip(8.0 * t, 0.02 * L, 0.12 * L))
        ys, xs = np.nonzero(piece)
        pts = np.stack([ys, xs], axis=1).astype(np.float64)
        c = pts.mean(axis=0)
        u, s, vt = np.linalg.svd(pts - c, full_matrices=False) if len(pts) > 2 else (None, np.ones(2), np.eye(2))
        axis = vt[0]
        proj = (pts - c) @ axis
        length = float(proj.max() - proj.min()) + 1.0
        nseg = max(1, int(math.ceil(length / (RULES["segment_frac_L"] * L))))
        seg_id = np.minimum(((proj - proj.min()) / length * nseg).astype(int), nseg - 1)
        for j in range(nseg):
            sel = seg_id == j
            seg = np.zeros(Hd.shape, bool)
            seg[ys[sel], xs[sel]] = True
            ts = piece_thickness(seg)
            n_down = int(np.clip(math.ceil(math.log2(max(ts, 1.0) / 12.0)), 2, 6))
            while n_down > 1 and min(Hd.shape) / 2**n_down < 16:
                n_down -= 1
            best = rim_search(img, seg, Hd, R_h, b_r, n_down)[0]
            oy[seg] = best[0]
            ox[seg] = best[1]
            notes["segments"] += 1
    return Field(oy, ox, notes)


# ---------------------------------------------------------------------------------------------------------------
# Option A and the guided variants: coarse-to-fine completion (docs/37 section 3.6.1)
# ---------------------------------------------------------------------------------------------------------------


def _diffuse_fill(img: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Deterministic initial guess: fill the unknown pixels by normalised Gaussian averaging of the known ones, growing the
    scale until every pixel has a value."""
    out = img.copy()
    have = known.copy()
    sigma = 1.0
    while not have.all():
        wgt = ndi.gaussian_filter(have.astype(np.float64), sigma)
        num = np.stack([ndi.gaussian_filter(out[..., c] * have, sigma) for c in range(3)], axis=-1)
        fill = (~have) & (wgt > 1e-3)
        out[fill] = num[fill] / wgt[fill][:, None]
        have = have | fill
        sigma *= 1.6
        if sigma > 4096:
            break
    return out


def _patch_offsets(k: int) -> np.ndarray:
    r = k // 2
    d = np.arange(-r, r + 1)
    return np.stack(np.meshgrid(d, d, indexing="ij"), axis=-1).reshape(-1, 2)


def _gather_patches(pic: np.ndarray, ys: np.ndarray, xs: np.ndarray, k: int) -> np.ndarray:
    """`(N, 3 k^2)` patch vectors of `pic` (edge-padded) centred at `(ys, xs)`."""
    r = k // 2
    pp = np.pad(pic, ((r, r), (r, r), (0, 0)), mode="edge")
    d = _patch_offsets(k)
    yy = (ys[:, None] + d[None, :, 0] + r).astype(np.int64)
    xx = (xs[:, None] + d[None, :, 1] + r).astype(np.int64)
    return pp[yy, xx].reshape(len(ys), -1)


@dataclass
class _Lv:
    img: np.ndarray
    unk: np.ndarray
    guide: np.ndarray | None
    k: int
    src_ok: np.ndarray = None  # type: ignore[assignment]
    centres: np.ndarray = None  # type: ignore[assignment]


def _exhaustive(q_pic: np.ndarray, s_pic: np.ndarray, centres: np.ndarray, src_ok: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Every allowed source position scored for every centre (matrix form of the sum of squared differences)."""
    sy, sx = np.nonzero(src_ok)
    if len(sy) == 0:
        raise NoSource("no allowed source patch at the coarsest level")
    S = _gather_patches(s_pic, sy, sx, k).astype(np.float32)
    s2 = (S**2).sum(axis=1)
    best_off = np.zeros((len(centres), 2), np.int32)
    best_d = np.zeros(len(centres), np.float32)
    for a in range(0, len(centres), 256):
        c = centres[a : a + 256]
        Q = _gather_patches(q_pic, c[:, 0], c[:, 1], k).astype(np.float32)
        D = (Q**2).sum(axis=1)[:, None] + s2[None, :] - 2.0 * Q @ S.T
        j = np.argmin(D, axis=1)  # first minimum: raster order
        best_off[a : a + 256, 0] = sy[j] - c[:, 0]
        best_off[a : a + 256, 1] = sx[j] - c[:, 1]
        best_d[a : a + 256] = np.maximum(D[np.arange(len(c)), j], 0.0)
    return best_off, best_d


def _window_search(q_pic, s_pic, centres, base, src_ok, k, win) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each centre the best of `(2 win + 1)^2` offsets round `base`: a fixed square, no random numbers, no copying of
    a neighbour's offset inside the level. Returns offsets, distances and a validity flag."""
    h, w = src_ok.shape
    Q = _gather_patches(q_pic, centres[:, 0], centres[:, 1], k).astype(np.float32)
    best_d = np.full(len(centres), np.inf, np.float32)
    best_off = base.copy()
    ds = np.mgrid[-win : win + 1, -win : win + 1].reshape(2, -1).T
    r = k // 2
    pp = np.pad(s_pic, ((r, r), (r, r), (0, 0)), mode="edge")
    pd = _patch_offsets(k)
    for dy, dx in ds:
        off = base + np.array([dy, dx])
        qy = centres[:, 0] + off[:, 0]
        qx = centres[:, 1] + off[:, 1]
        inside = (qy >= 0) & (qy < h) & (qx >= 0) & (qx < w)
        qyc, qxc = np.clip(qy, 0, h - 1), np.clip(qx, 0, w - 1)
        okc = inside & src_ok[qyc, qxc]
        if not okc.any():
            continue
        idx = np.nonzero(okc)[0]
        yy = (qy[idx, None] + pd[None, :, 0] + r).astype(np.int64)
        xx = (qx[idx, None] + pd[None, :, 1] + r).astype(np.int64)
        S = pp[yy, xx].reshape(len(idx), -1)
        dd = ((Q[idx] - S) ** 2).sum(axis=1)
        if RULES["coherence"] > 0:
            dd = dd + RULES["coherence"] * (dy * dy + dx * dx) * 3.0 * k * k * 2.5e-5
        better = dd < best_d[idx]
        sel = idx[better]
        best_d[sel] = dd[better]
        best_off[sel] = off[sel]
    return best_off, best_d, np.isfinite(best_d)


def _vote(pic_src: np.ndarray, centres: np.ndarray, off: np.ndarray, dist: np.ndarray, unk: np.ndarray, k: int) -> np.ndarray:
    """The M step: every unknown pixel takes the similarity-weighted mean of the colours its overlapping patches vote for."""
    h, w = unk.shape
    s2 = float(np.percentile(dist, 75)) + 1e-9
    wgt = np.exp(-dist / (2.0 * s2))
    acc = np.zeros((h * w, 3))
    den = np.zeros(h * w)
    r = k // 2
    for dy, dx in _patch_offsets(k):
        ty, tx = centres[:, 0] + dy, centres[:, 1] + dx
        ok = (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
        sy = np.clip(centres[:, 0] + off[:, 0] + dy, 0, h - 1)
        sx = np.clip(centres[:, 1] + off[:, 1] + dx, 0, w - 1)
        tflat = (np.clip(ty, 0, h - 1) * w + np.clip(tx, 0, w - 1))
        ok &= unk[np.clip(ty, 0, h - 1), np.clip(tx, 0, w - 1)]
        wv = np.where(ok, wgt, 0.0)
        for c in range(3):
            acc[:, c] += np.bincount(tflat, weights=wv * pic_src[sy, sx, c], minlength=h * w)
        den += np.bincount(tflat, weights=wv, minlength=h * w)
    return acc.reshape(h, w, 3), den.reshape(h, w)


def _patch_for_level(lv: int, n: int) -> int:
    p = RULES["patch"]
    return p["finest"] if lv == 0 else (p["coarsest"] if lv == n else p["middle"])


def complete_field(
    img: np.ndarray, Hd: np.ndarray, guide: np.ndarray | None = None, iters: tuple[int, int, int] = (5, 3, 2)
) -> Field:
    """Option A (`guide is None`): EM patch completion, coarse to fine. Options B and C (`guide` given: the model's
    filled picture, same size as `img`, LogC4 codes): the same pyramid and search, matching the guide's patches in the
    hole instead of the previous level's vote. The stored field points at pixels of `img` (a real photo pixel, never a
    guide pixel)."""
    h, w = Hd.shape
    t = piece_thickness(Hd)
    n = int(np.clip(math.ceil(math.log2(max(t, 1.0) / 12.0)), 2, 6))
    while n > 1 and min(h, w) / 2**n < 24:
        n -= 1
    lv: list[_Lv] = []
    cur, unk = img, Hd
    g = guide
    for l in range(n + 1):
        k = _patch_for_level(l, n)
        item = _Lv(cur, unk, g, k)
        r = k // 2
        wide = max(r, 3) if l == 0 else r
        sz = 2 * wide + 1
        item.src_ok = ~ndi.maximum_filter(unk.astype(np.uint8), size=sz).astype(bool)
        item.src_ok[:r, :] = False
        item.src_ok[-r:, :] = False
        item.src_ok[:, :r] = False
        item.src_ok[:, -r:] = False
        item.centres = np.argwhere(ndi.maximum_filter(unk.astype(np.uint8), size=2 * r + 1).astype(bool))
        lv.append(item)
        if l < n:
            cur, unk2 = downsample2_masked(cur, ~unk)
            unk = unk2
            if g is not None:
                g = downsample2(g)
    # the top level: initial guess
    off_prev = None
    pic = None
    notes = {"levels": n + 1}
    for l in range(n, -1, -1):
        item = lv[l]
        k = item.k
        unk = item.unk
        cen = item.centres
        if guide is None:
            if pic is None:
                pic = _diffuse_fill(item.img, ~unk)
            else:
                up = ndi.zoom(pic, (2.0, 2.0, 1), order=1, mode="nearest")
                up = up[: unk.shape[0], : unk.shape[1]]
                if up.shape[0] < unk.shape[0] or up.shape[1] < unk.shape[1]:
                    up = np.pad(up, ((0, unk.shape[0] - up.shape[0]), (0, unk.shape[1] - up.shape[1]), (0, 0)), mode="edge")
                pic = np.where(unk[..., None], up, item.img)
        else:
            pic = np.where(unk[..., None], item.guide, item.img)
        n_it = iters[0] if l == n else (iters[1] if l > 0 else iters[2])
        if guide is not None:
            n_it = 1
        for it in range(n_it):
            if l == n:
                off, dist = _exhaustive(pic, item.img, cen, item.src_ok, k)
            else:
                base = _upsample_base(off_prev, prev_cen, cen, unk.shape) if it == 0 else off_prev
                off, dist, valid = _window_search(pic, item.img, cen, base, item.src_ok, k, RULES["window_px"])
                if not valid.all():
                    bad = np.nonzero(~valid)[0]
                    o2, d2 = _exhaustive(pic, item.img, cen[bad], item.src_ok, k)
                    off[bad] = o2
                    dist[bad] = d2
                    notes["exhaustive_fallbacks"] = notes.get("exhaustive_fallbacks", 0) + int(len(bad))
            off_prev, prev_cen = off, cen
            if guide is None:
                acc, den = _vote(item.img, cen, off, dist, unk, k)
                upd = unk & (den > 0)
                v = acc[upd] / den[upd][:, None]
                pic = pic.copy()
                pic[upd] = v
        if l == 0:
            # the stored field is chosen by the low band: the low-pass of the photo's patch against the low-pass of the target
            sig = 1.0
            tgt = pic
            s_lp = ndi.gaussian_filter(item.img, (sig, sig, 0))
            t_lp = ndi.gaussian_filter(tgt, (sig, sig, 0))
            base = off_prev.copy()
            off, dist, valid = _window_search(t_lp, s_lp, cen, base, item.src_ok, k, RULES["window_px"])
            off = np.where(valid[:, None], off, base)
            off_prev = off
    full_oy = np.zeros((h, w), np.int32)
    full_ox = np.zeros((h, w), np.int32)
    full_oy[cen[:, 0], cen[:, 1]] = off_prev[:, 0]
    full_ox[cen[:, 0], cen[:, 1]] = off_prev[:, 1]
    return Field(full_oy, full_ox, notes)


def _upsample_base(off_prev: np.ndarray, prev_cen: np.ndarray, cen: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The offset of the parent pixel (doubled) for each centre of the finer level; a centre whose parent has no offset takes
    the nearest parent that has one (a fixed rule)."""
    ph = (shape[0] + 1) // 2 + 2
    pw = (shape[1] + 1) // 2 + 2
    fy = np.full((ph, pw), np.iinfo(np.int32).min, np.int64)
    fx = np.zeros((ph, pw), np.int64)
    fy[prev_cen[:, 0], prev_cen[:, 1]] = off_prev[:, 0]
    fx[prev_cen[:, 0], prev_cen[:, 1]] = off_prev[:, 1]
    has = fy != np.iinfo(np.int32).min
    if not has.all():
        _, (iy, ix) = ndi.distance_transform_edt(~has, return_indices=True)
        fy, fx = fy[iy, ix], fx[iy, ix]
    py = np.clip(cen[:, 0] // 2, 0, ph - 1)
    px = np.clip(cen[:, 1] // 2, 0, pw - 1)
    return np.stack([fy[py, px] * 2, fx[py, px] * 2], axis=1).astype(np.int64)


# ---------------------------------------------------------------------------------------------------------------
# Apply (docs/37 section 4): gather, tone correction by mean-value coordinates, grain, blend
# ---------------------------------------------------------------------------------------------------------------


def _rim_polygon(mask: np.ndarray, k_target: int) -> np.ndarray:
    """`K` points along the outer edge of a piece (`K = clamp(ceil(perimeter / 16), 8, 128)`), as `(y, x)`."""
    pad = np.pad(mask.astype(np.float64), 1)
    cs = find_contours(pad, 0.5)
    if not cs:
        return np.zeros((0, 2))
    c = max(cs, key=len) - 1.0
    seg = np.hypot(*np.diff(c, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    per = cum[-1]
    k = int(np.clip(math.ceil(per / 16.0), 8, 128)) if k_target <= 0 else k_target
    s = np.linspace(0.0, per, k, endpoint=False)
    return np.stack([np.interp(s, cum, c[:, 0]), np.interp(s, cum, c[:, 1])], axis=1)


def mvc_weights(poly: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Mean-value coordinates (Floater 2003) of each node (`(M, 2)` points inside the polygon) over the polygon's
    vertices `(K, 2)`: rows sum to one. A node on a vertex takes weight one there."""
    e = poly[None, :, :] - nodes[:, None, :]  # (M, K, 2)
    d = np.hypot(e[..., 0], e[..., 1])
    e2 = np.roll(e, -1, axis=1)
    d2 = np.roll(d, -1, axis=1)
    cross = e[..., 0] * e2[..., 1] - e[..., 1] * e2[..., 0]
    dot = (e * e2).sum(axis=-1)
    tan_half = cross / np.maximum(d * d2 + dot, 1e-12)  # tan(alpha_k / 2)
    om = (np.roll(tan_half, 1, axis=1) + tan_half) / np.maximum(d, 1e-12)
    s = om.sum(axis=1, keepdims=True)
    lam = om / np.where(np.abs(s) < 1e-12, 1.0, s)
    near = d.min(axis=1) < 1e-9
    if near.any():
        lam[near] = 0.0
        lam[near, np.argmin(d[near], axis=1)] = 1.0
    return lam


@dataclass
class ToneMembrane:
    """The tone grid of one piece: nodes, their weights over the rim samples and the box they cover."""

    y0: int
    x0: int
    step_y: float
    step_x: float
    gh: int
    gw: int
    weights: np.ndarray  # (gh*gw, K)
    rim: np.ndarray  # (K, 2)


def build_membrane(piece: np.ndarray) -> ToneMembrane:
    """Rim samples and the mean-value weights of a grid over the piece's box (docs/37 section 3.1)."""
    rim = _rim_polygon(piece, 0)
    y0, y1, x0, x1 = bbox(piece)
    gh = int(np.clip(math.ceil((y1 - y0) / 4.0), 4, 64)) + 1
    gw = int(np.clip(math.ceil((x1 - x0) / 4.0), 4, 64)) + 1
    sy = (y1 - y0) / (gh - 1)
    sx = (x1 - x0) / (gw - 1)
    ny, nx = np.meshgrid(y0 - 0.5 + np.arange(gh) * sy, x0 - 0.5 + np.arange(gw) * sx, indexing="ij")
    nodes = np.stack([ny.ravel(), nx.ravel()], axis=1)
    inside = points_in_poly(nodes, rim)
    lam = np.zeros((len(nodes), len(rim)))
    if inside.any():
        lam[inside] = mvc_weights(rim, nodes[inside])
    if (~inside).any():
        d = np.hypot(nodes[~inside, None, 0] - rim[None, :, 0], nodes[~inside, None, 1] - rim[None, :, 1])
        lam[np.nonzero(~inside)[0], np.argmin(d, axis=1)] = 1.0
    return ToneMembrane(y0, x0, sy, sx, gh, gw, lam, rim)


def eval_membrane(m: ToneMembrane, delta: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """`N(u) = sum_k lambda_k(u) delta_k` on the grid, then bilinear interpolation at pixels `(ys, xs)`; `(P, 3)`."""
    grid = (m.weights @ delta).reshape(m.gh, m.gw, 3)
    gy = np.clip((ys + 0.5 - m.y0) / m.step_y, 0, m.gh - 1 - 1e-9)
    gx = np.clip((xs + 0.5 - m.x0) / m.step_x, 0, m.gw - 1 - 1e-9)
    iy, ix = gy.astype(int), gx.astype(int)
    fy, fx = (gy - iy)[:, None], (gx - ix)[:, None]
    return (
        grid[iy, ix] * (1 - fy) * (1 - fx) + grid[iy + 1, ix] * fy * (1 - fx) + grid[iy, ix + 1] * (1 - fy) * fx + grid[iy + 1, ix + 1] * fy * fx
    )


def _rim_deltas(img: np.ndarray, hole: Hole, piece: np.ndarray, rim: np.ndarray, source_at) -> np.ndarray:
    """`Delta_k = clamp(mean over B_k of (v(x) - source(x)), +-c_max)` per channel. `source_at(ys, xs)` returns the
    source colour belonging to the rim pixels `(ys, xs)` (the gathered pixel or a guide's pixel) and a validity flag."""
    b_r = max(3.0, RULES["band_frac_L"] * hole.L)
    d = ndi.distance_transform_edt(~hole.Hd)
    band = (~hole.Hd) & (d <= b_r)
    # only the band of this piece: nearest rim sample must be on this piece's rim; pieces are far apart or share nothing
    by, bx = np.nonzero(band)
    delta = np.zeros((len(rim), 3))
    if len(by) == 0 or len(rim) == 0:
        return delta
    from scipy.spatial import cKDTree

    tree = cKDTree(rim)
    dist, nearest = tree.query(np.stack([by, bx], axis=1), k=1)
    keep = dist <= b_r + 2.0
    by, bx, nearest = by[keep], bx[keep], nearest[keep]
    src, ok = source_at(by, bx, rim, nearest)
    diff = img[by, bx] - src
    for k in range(len(rim)):
        sel = (nearest == k) & ok
        if sel.any():
            delta[k] = diff[sel].mean(axis=0)
    return np.clip(delta, -C_MAX, C_MAX)


def apply_field(img: np.ndarray, hole: Hole, fld: Field, seed: int, grain: bool = True) -> tuple[np.ndarray, dict]:
    """The shared apply of docs/37 section 4 on a window: `out = v + w (f - v)` with `f = gather + membrane + grain`. Pixels
    outside `Hd` are returned as the input bits. Returns the picture and a few diagnostics."""
    h, w = hole.Hd.shape
    out = img.copy()
    Hd = hole.Hd
    ys, xs = np.nonzero(Hd)
    sy = np.clip(ys + fld.oy[ys, xs], 0, h - 1)
    sx = np.clip(xs + fld.ox[ys, xs], 0, w - 1)
    g = img[sy, sx]
    lab, n = ndi.label(Hd, structure=np.ones((3, 3)))
    delta_pix = np.zeros_like(g)
    info = {"rim_delta_max_stops": 0.0}
    for pid in range(1, n + 1):
        piece = lab == pid
        memb = build_membrane(piece)
        if len(memb.rim) == 0:
            continue

        def source_at(by, bx, rim, nearest, piece=piece):
            # the offset of the hole pixel nearest to each rim sample, applied to the band pixel
            py, px = np.nonzero(piece)
            from scipy.spatial import cKDTree

            t2 = cKDTree(np.stack([py, px], axis=1))
            _, j = t2.query(rim, k=1)
            ok_ = fld.oy[py[j], px[j]], fld.ox[py[j], px[j]]
            oy_k, ox_k = ok_[0][nearest], ok_[1][nearest]
            qy, qx = by + oy_k, bx + ox_k
            inside = (qy >= 0) & (qy < h) & (qx >= 0) & (qx < w)
            qyc, qxc = np.clip(qy, 0, h - 1), np.clip(qx, 0, w - 1)
            good = inside & ~Hd[qyc, qxc]
            return img[qyc, qxc], good

        delta = _rim_deltas(img, hole, piece, memb.rim, source_at)
        info["rim_delta_max_stops"] = max(info["rim_delta_max_stops"], float(np.abs(delta).max() / LOGC4_STOP))
        sel = lab[ys, xs] == pid
        delta_pix[sel] = eval_membrane(memb, delta, ys[sel], xs[sel])
    f = g + delta_pix
    if grain:
        f = f + _grain(img, hole, Hd, sy, sx, ys, xs, seed)
    wv = hole.w[ys, xs][:, None]
    out[ys, xs] = img[ys, xs] + wv * (f - img[ys, xs])
    return out, info


def _grain(img, hole, Hd, sy, sx, ys, xs, seed) -> np.ndarray:
    """Docs/37 section 4.3: noise is added where the source is smoother than the rim band, never subtracted."""
    hp = img - box_filter(img, 5)
    b_r = max(3.0, RULES["band_frac_L"] * hole.L)
    d = ndi.distance_transform_edt(~Hd)
    band = (~Hd) & (d <= b_r)
    s_t = hp[band].std(axis=0) if band.any() else np.zeros(3)
    s_s = hp[sy, sx].std(axis=0) if len(sy) else np.zeros(3)
    sigma = np.minimum(np.sqrt(np.maximum(0.0, s_t**2 - s_s**2)), 1.5 * s_t)
    z = np.stack([hash_noise(seed, ys, xs, c) for c in range(3)], axis=1)
    return z * sigma[None, :]


def apply_direct(img: np.ndarray, hole: Hole, guide: np.ndarray) -> tuple[np.ndarray, dict]:
    """Reference rows B-direct and C-direct: the model's own picture pasted in with the same tone correction."""
    h, w = hole.Hd.shape
    out = img.copy()
    Hd = hole.Hd
    ys, xs = np.nonzero(Hd)
    g = guide[ys, xs]
    lab, n = ndi.label(Hd, structure=np.ones((3, 3)))
    delta_pix = np.zeros_like(g)
    for pid in range(1, n + 1):
        piece = lab == pid
        memb = build_membrane(piece)
        if len(memb.rim) == 0:
            continue

        def source_at(by, bx, rim, nearest):
            return guide[by, bx], np.ones(len(by), bool)

        delta = _rim_deltas(img, hole, piece, memb.rim, source_at)
        sel = lab[ys, xs] == pid
        delta_pix[sel] = eval_membrane(memb, delta, ys[sel], xs[sel])
    f = g + delta_pix
    wv = hole.w[ys, xs][:, None]
    out[ys, xs] = img[ys, xs] + wv * (f - img[ys, xs])
    return out, {}
