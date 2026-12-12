"""The texture band of a Fill at full resolution (OR-02b, docs/37 section 3.6 step 4) and the apply with grain (section 4).
Evaluation tooling; nothing ships.

**The search.** The hole is tiled by a lattice of nodes with pitch `s` (the block size); each node owns a tent (bilinear) weight of
half-width `s`, so the weights of the nodes round any pixel sum to one (a feathered overlap of one block). Each node gets **one
offset**: the source position whose low band best matches the content's low band over the node's footprint (weights times the
hole's mask), as a weighted sum of squared differences of the picture `G` (the photo outside the hole, `F` inside) averaged to
a coarse grid. Two levels, both **deterministic**: level 0 on the crop's own scale (cells of `d0 ~ sigma` photo pixels, close to the
network's 512 grid), **exhaustive** over every valid source position (by FFT correlation, ties to the first in raster order);
level 1 on cells of `d1 = d0 / 3` pixels in a fixed window of +-3 cells (49 offsets) round the coarse answer. A source is valid when
its whole footprint lies in the crop and farther than `2 d0` pixels from the hole. No random numbers, no propagation of
neighbours' offsets, no Poisson solve (docs/37 section 3.7).

**The band.** For a cut-off `c` (a Gaussian of standard deviation `c sigma / 2`, as three box passes) the texture of a node is the
source's high-pass `P_src - gauss(P_src)`; the base is `gauss(F) + h`, so the content's own detail finer than the cut-off is
replaced, not counted twice (for `c = 1` this is `F + h` to a close approximation). A pixel's `h` is the node tiles' sum weighted by
the tents, **grouped by offset** (nodes with the same offset are one source, so their weights add) and divided by the square root
of the sum of the squared group weights, which keeps the variance of independent sources at one (a plain weighted sum dips to
half variance on a block border).

**The grain** is docs/37 section 4.3: `sigma_c = min(sqrt(max(0, s_t^2 - s_s^2)), 1.5 s_t)` with `s_t` the rim band's standard
deviation of `v - box5(v)` and `s_s` the same over the base in the hole, noise from `rm_common.hash_noise`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from rm2b_common import area_down, box5_highpass, gauss
from rm_common import bbox, hash_noise
from rm_fill import _rim_deltas, build_membrane, eval_membrane, make_hole


def levels_for(sigma: float) -> tuple[int, int, int]:
    """`(d0, d1, m)`: the coarse cell, the fine cell and the half-width in fine cells of the refinement window."""
    if sigma < 2.0:
        return 2, 1, 2
    d1 = max(1, int(round(sigma / 3.0)))
    return 3 * d1, d1, 3


def cutoff_sigma(sigma: float, c: int) -> float:
    """Standard deviation of the Gaussian of cut-off `c`: `c sigma / 2`."""
    return c * sigma / 2.0


def area_down_rows(a: np.ndarray, k: int, rows: int = 256) -> np.ndarray:
    """`area_down` in strips so a 40 MP window does not need a second copy."""
    if k <= 1:
        return a.astype(np.float32, copy=False)
    h = a.shape[0] // k
    out = np.empty((h, a.shape[1] // k) + a.shape[2:], np.float32)
    step = max(1, rows // k)
    for r in range(0, h, step):
        r1 = min(h, r + step)
        out[r:r1] = area_down(a[r * k : r1 * k], k)
    return out


@dataclass
class Node:
    """One lattice node: its centre, its (aligned, clipped) footprint rectangle and its offset, or `None` when no valid source."""

    i: int
    j: int
    cy: int
    cx: int
    rect: tuple[int, int, int, int]  # window coordinates, aligned to d0
    offset: tuple[int, int] | None = None
    cost: float = float("nan")
    rms: float = float("nan")  # RMS error per channel of the low-band match over the node's footprint (in codes)
    active: bool = True


@dataclass
class Search:
    """What the search found for one block size."""

    s: int
    nodes: dict[tuple[int, int], Node]
    y_start: int
    x_start: int
    n_i: int
    n_j: int
    d0: int
    d1: int
    seconds: float = 0.0
    notes: dict = field(default_factory=dict)
    ref_rms: float = float("nan")  # the photo's texture level at the matching scale (RMS per channel of the fine-level cells' difference from their 5 x 5 mean, outside the hole)


def _fast_size(n: int) -> int:
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def search_offsets(G: np.ndarray, hd: np.ndarray, sigma: float, s: int, torch) -> Search:
    """The block offsets for pitch `s` (docs/37 section 3.6 step 4). `G` is the crop's picture with `F` in the hole, `hd` the filled
    area in the same window (bool)."""
    import time

    t0 = time.perf_counter()
    d0, d1, m = levels_for(sigma)
    H, W = hd.shape
    y0, y1, x0, x1 = bbox(hd)
    n_i, n_j = int(math.ceil((y1 - y0) / s)), int(math.ceil((x1 - x0) / s))
    # window cropped to multiples of d0 so both levels share cells
    Hc, Wc = H // d0 * d0, W // d0 * d0
    A0 = area_down_rows(G[:Hc, :Wc], d0)
    hd0 = area_down_rows(hd[:Hc, :Wc, None].astype(np.float32), d0)[..., 0] > 0
    rad0 = int(math.ceil(2.0))  # 2 coarse cells = 2 d0 photo pixels
    inv0 = ndi.binary_dilation(hd0, structure=np.ones((3, 3), bool), iterations=rad0)
    S0 = np.pad(inv0.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    # fine level
    A1 = area_down_rows(G[:Hc, :Wc], d1)
    hd1 = area_down_rows(hd[:Hc, :Wc, None].astype(np.float32), d1)[..., 0] > 0
    rad1 = int(math.ceil(2.0 * d0 / d1))
    inv1 = ndi.binary_dilation(hd1, structure=np.ones((3, 3), bool), iterations=rad1)
    S1 = np.pad(inv1.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def boxsum(S, a, b, c, d):  # rows [a, b), cols [c, d)
        return S[b, d] - S[a, d] - S[b, c] + S[a, c]

    valid1 = ~inv1
    ref_rms = float("nan")
    if valid1.sum() > 16:
        # the photo's texture level at the matching scale: the RMS of the fine cells' difference from their 5 x 5 local mean
        hp = A1 - ndi.uniform_filter(A1, size=(5, 5, 1), mode="nearest")
        ok = ndi.binary_erosion(valid1, iterations=3)
        cells = hp[ok if ok.sum() > 16 else valid1]
        ref_rms = float(np.sqrt((cells**2).mean()))
    mean = A0.reshape(-1, 3).mean(axis=0)
    Ac = A0 - mean
    n = _fast_size(max(Ac.shape[0], Ac.shape[1]))
    tA = torch.from_numpy(np.ascontiguousarray(Ac.transpose(2, 0, 1)))
    FA = torch.fft.rfft2(tA, s=(n, n))  # (3, n, n/2+1)
    FA2 = torch.fft.rfft2((tA**2).sum(0), s=(n, n))

    nodes: dict[tuple[int, int], Node] = {}
    for i in range(n_i + 1):
        for j in range(n_j + 1):
            cy, cx = y0 + i * s, x0 + j * s
            ya = max(0, (cy - s) // d0 * d0)
            ye = min(Hc, -(-(cy + s) // d0) * d0)
            xa = max(0, (cx - s) // d0 * d0)
            xe = min(Wc, -(-(cx + s) // d0) * d0)
            nd = Node(i, j, cy, cx, (ya, ye, xa, xe))
            if ye - ya < d0 or xe - xa < d0 or not hd[ya:ye, xa:xe].any():
                nd.active = False
            nodes[(i, j)] = nd

    def weights(nd: Node) -> np.ndarray:
        ya, ye, xa, xe = nd.rect
        wy = np.maximum(0.0, 1.0 - np.abs(np.arange(ya, ye) + 0.5 - nd.cy) / s).astype(np.float32)
        wx = np.maximum(0.0, 1.0 - np.abs(np.arange(xa, xe) + 0.5 - nd.cx) / s).astype(np.float32)
        return wy[:, None] * wx[None, :] * hd[ya:ye, xa:xe]

    active = [nd for nd in nodes.values() if nd.active]
    B = 16
    for b0 in range(0, len(active), B):
        batch = active[b0 : b0 + B]
        # kernels of different sizes: the footprint of an interior node is the same size; edge nodes are smaller. Group by shape.
        by_shape: dict[tuple[int, int], list[Node]] = {}
        for nd in batch:
            ya, ye, xa, xe = nd.rect
            by_shape.setdefault(((ye - ya) // d0, (xe - xa) // d0), []).append(nd)
        for (fh, fw), grp in by_shape.items():
            ws, tws = [], []
            for nd in grp:
                ya, ye, xa, xe = nd.rect
                w = area_down(weights(nd)[..., None], d0)[..., 0]
                T = A0[ya // d0 : ye // d0, xa // d0 : xe // d0] - mean
                ws.append(w)
                tws.append(np.concatenate([w[None], (w[..., None] * T).transpose(2, 0, 1)], axis=0))
            K = torch.from_numpy(np.stack(tws))  # (b, 4, fh, fw)
            FK = torch.fft.rfft2(K, s=(n, n))
            Z = FK[:, 0].conj() * FA2[None] - 2.0 * (FK[:, 1:].conj() * FA[None]).sum(dim=1)
            cost = torch.fft.irfft2(Z, s=(n, n))[:, : Ac.shape[0] - fh + 1, : Ac.shape[1] - fw + 1].numpy()
            for b, nd in enumerate(grp):
                # valid source starts: footprint inside the window and clear of the hole
                gh, gw = Ac.shape[0] - fh + 1, Ac.shape[1] - fw + 1
                valid = (S0[fh : fh + gh, fw : fw + gw] - S0[0:gh, fw : fw + gw] - S0[fh : fh + gh, 0:gw] + S0[0:gh, 0:gw]) == 0
                c = np.where(valid, cost[b], np.inf)
                k = int(np.argmin(c))
                if not np.isfinite(c.flat[k]):
                    nd.offset = None
                    continue
                qy, qx = divmod(k, c.shape[1])
                ya, ye, xa, xe = nd.rect
                # level 1: +-m fine cells round the coarse answer
                sy0, sx0 = qy * d0, qx * d0
                oy0, ox0 = sy0 - ya, sx0 - xa
                w1 = area_down(weights(nd)[..., None], d1)[..., 0]
                T1 = A1[ya // d1 : ye // d1, xa // d1 : xe // d1]
                best = (np.inf, None)
                f1h, f1w = T1.shape[:2]
                w1sum = max(float(w1.sum()), 1e-9)
                for dy in range(-m, m + 1):
                    for dx in range(-m, m + 1):
                        py, px = (sy0 + dy * d1) // d1, (sx0 + dx * d1) // d1
                        if py < 0 or px < 0 or py + f1h > A1.shape[0] or px + f1w > A1.shape[1]:
                            continue
                        if boxsum(S1, py, py + f1h, px, px + f1w) != 0:
                            continue
                        e = float((w1[..., None] * (A1[py : py + f1h, px : px + f1w] - T1) ** 2).sum())
                        if e < best[0]:
                            best = (e, (dy, dx))
                if best[1] is None:  # the refinement window held nothing valid: keep the coarse answer
                    nd.offset, nd.cost = (oy0, ox0), float(c.flat[k])
                    wc = ws[b]
                    tc = A0[ya // d0 : ye // d0, xa // d0 : xe // d0] - mean
                    nd.rms = math.sqrt(max(0.0, nd.cost + float((wc[..., None] * tc**2).sum())) / (3.0 * max(float(wc.sum()), 1e-9)))
                else:
                    nd.offset, nd.cost = (oy0 + best[1][0] * d1, ox0 + best[1][1] * d1), best[0]
                    nd.rms = math.sqrt(best[0] / (3.0 * w1sum))
    srch = Search(s, nodes, y0, x0, n_i, n_j, d0, d1)
    srch.ref_rms = ref_rms
    srch.seconds = time.perf_counter() - t0
    srch.notes = {
        "nodes": len(nodes),
        "active": len(active),
        "no_source": sum(1 for nd in active if nd.offset is None),
        "distinct_offsets": len({nd.offset for nd in active if nd.offset is not None}),
    }
    return srch


def node_confidence(srch: Search, r0: float = 0.6, r1: float = 1.2) -> dict[tuple[int, int], float]:
    """The confidence guard (OR-02b extension). `r = rms / ref_rms` is the node's low-band match error over the photo's own texture
    level at that scale (an independent texture of the same level gives `r` near 1.41, a perfect copy 0). The node's band is kept
    whole for `r <= r0`, faded linearly to nothing at `r1` (so the base falls back to the smoothed content plus the grain),
    a pure function of the search: deterministic. A node with no measurement keeps weight 1."""
    out: dict[tuple[int, int], float] = {}
    if not (srch.ref_rms > 0):
        return out
    for key, nd in srch.nodes.items():
        if nd.active and nd.offset is not None and nd.rms == nd.rms:
            r = nd.rms / srch.ref_rms
            out[key] = float(min(1.0, max(0.0, (r1 - r) / (r1 - r0))))
    return out


def node_confidence_relative(srch: Search, q0: float = 1.25, q1: float = 2.0) -> dict[tuple[int, int], float]:
    """The relative setting of the guard: `q = r / median(r)` over the hole's own nodes, so only the poorest matches of this hole fade
    (the whole band up to `q0`, none from `q1`). Deterministic; where every node matches as badly the band stays."""
    rs = {k: nd.rms / srch.ref_rms for k, nd in srch.nodes.items() if nd.active and nd.offset is not None and nd.rms == nd.rms} if srch.ref_rms > 0 else {}
    if not rs:
        return {}
    med = float(np.median(list(rs.values())))
    if not med > 0:
        return {k: 1.0 for k in rs}
    return {k: float(min(1.0, max(0.0, (q1 - r / med) / (q1 - q0)))) for k, r in rs.items()}


def texture_from_search(G: np.ndarray, hd: np.ndarray, sigma: float, srch: Search, cuts: tuple[int, ...] = (1, 2),
                        conf: dict[tuple[int, int], float] | None = None) -> dict[int, np.ndarray]:
    """`h` for each cut-off in `cuts` over the hole's bounding box (window coordinates `bbox(hd)`), float32 `(rh, rw, 3)`; zero where
    no node had a source. See the module text for the weighting."""
    s = srch.s
    H, W = hd.shape
    y0, y1, x0, x1 = bbox(hd)
    rh, rw = y1 - y0, x1 - x0
    sg = {c: cutoff_sigma(sigma, c) for c in cuts}
    pad = int(math.ceil(3.0 * max(sg.values()))) + 2 if max(sg.values()) >= 0.5 else 0
    tiles: dict[tuple[int, int], dict[int, np.ndarray]] = {}
    for key, nd in srch.nodes.items():
        if not nd.active or nd.offset is None:
            continue
        ya, ye, xa, xe = nd.rect
        sy, sx = ya + nd.offset[0], xa + nd.offset[1]
        ey0, ey1 = max(0, sy - pad), min(H, sy + (ye - ya) + pad)
        ex0, ex1 = max(0, sx - pad), min(W, sx + (xe - xa) + pad)
        tile = G[ey0:ey1, ex0:ex1]
        out = {}
        for c in cuts:
            if sg[c] < 0.5:
                out[c] = np.zeros((ye - ya, xe - xa, 3), np.float32)
            else:
                hp = tile - gauss(tile, sg[c])
                out[c] = hp[sy - ey0 : sy - ey0 + (ye - ya), sx - ex0 : sx - ex0 + (xe - xa)]
        tiles[key] = out
    res = {c: np.zeros((rh, rw, 3), np.float32) for c in cuts}
    for ci in range(srch.n_i):
        for cj in range(srch.n_j):
            ys, xs = y0 + ci * s, x0 + cj * s
            ye_, xe_ = min(ys + s, y1), min(xs + s, x1)
            if ye_ <= ys or xe_ <= xs or not hd[ys:ye_, xs:xe_].any():
                continue
            v = ((np.arange(ys, ye_) + 0.5 - ys) / s).astype(np.float32)
            u = ((np.arange(xs, xe_) + 0.5 - xs) / s).astype(np.float32)
            wy = {0: 1 - v, 1: v}
            wx = {0: 1 - u, 1: u}
            groups: dict[tuple, list] = {}
            for di in (0, 1):
                for dj in (0, 1):
                    nd = srch.nodes[(ci + di, cj + dj)]
                    if (ci + di, cj + dj) not in tiles:
                        continue
                    w = wy[di][:, None] * wx[dj][None, :]
                    g = groups.setdefault(nd.offset, [])
                    g.append((nd, w))
            if not groups:
                continue
            wsq = np.zeros((ye_ - ys, xe_ - xs), np.float32)
            wg, cg = {}, {}
            for off, lst in groups.items():
                wsum = sum(w for _, w in lst)
                wg[off] = wsum
                if conf is not None:  # the group's confidence: its nodes' confidences weighted by their tents
                    cg[off] = sum(w * conf.get((nd.i, nd.j), 1.0) for nd, w in lst) / np.maximum(wsum, 1e-6)
                wsq += wsum**2
            norm = 1.0 / np.sqrt(np.maximum(wsq, 1e-6))
            for c in cuts:
                acc = np.zeros((ye_ - ys, xe_ - xs, 3), np.float32)
                for off, lst in groups.items():
                    nd = lst[0][0]
                    t = tiles[(nd.i, nd.j)][c]
                    ra, _, ca, _ = nd.rect
                    sl = t[ys - ra : ye_ - ra, xs - ca : xe_ - ca]
                    acc += (wg[off] * cg[off] if conf is not None else wg[off])[..., None] * sl
                res[c][ys - y0 : ye_ - y0, xs - x0 : xe_ - x0] = acc * norm[..., None]
    return res


# ---------------------------------------------------------------------------------------------------------------
# Apply: tone correction, grain, blend (docs/37 section 4)
# ---------------------------------------------------------------------------------------------------------------


def grain_sigma(rim_hp_std: np.ndarray, base_hp_std: np.ndarray) -> np.ndarray:
    """docs/37 section 4.3: `min(sqrt(max(0, s_t^2 - s_s^2)), 1.5 s_t)` per channel."""
    return np.minimum(np.sqrt(np.maximum(0.0, rim_hp_std**2 - base_hp_std**2)), 1.5 * rim_hp_std)


@dataclass
class ApplyRegion:
    """The hole's working region: the photo's pixels `img` (codes, float32) in a window at `(y0, x0)`, the hole description of
    `rm_fill.make_hole` and the rim band mask for the grain statistics."""

    y0: int
    x0: int
    img: np.ndarray
    hole: object
    band: np.ndarray
    lab: np.ndarray
    n_pieces: int


def make_region(img_win: np.ndarray, H_win: np.ndarray, origin: tuple[int, int], long_edge: int) -> ApplyRegion:
    """The region of `img_win` (a window of the photo with `H_win` the person's mark in it) for the apply."""
    hole = make_hole(H_win, long_edge)
    d = ndi.distance_transform_edt(~hole.Hd)
    b_r = max(3.0, 0.003 * long_edge)
    band = (~hole.Hd) & (d <= b_r)
    lab, n = ndi.label(hole.Hd, structure=np.ones((3, 3)))
    return ApplyRegion(origin[0], origin[1], img_win, hole, band, lab, n)


def tone_delta(reg: ApplyRegion, F_win: np.ndarray) -> np.ndarray:
    """The smooth tone correction `Delta` (docs/37 section 4.2, mean-value-coordinates membrane of the rim's mismatch to `F`) at the
    hole's pixels of the window, `(H, W, 3)` float32 (zero outside `H_d`)."""
    hole, Hd = reg.hole, reg.hole.Hd
    ys, xs = np.nonzero(Hd)
    out = np.zeros(reg.img.shape, np.float32)
    for pid in range(1, reg.n_pieces + 1):
        piece = reg.lab == pid
        memb = build_membrane(piece)
        if len(memb.rim) == 0:
            continue

        def source_at(by, bx, rim, nearest):
            return F_win[by, bx], np.ones(len(by), bool)

        delta = _rim_deltas(reg.img, hole, piece, memb.rim, source_at)
        py, px = np.nonzero(piece)
        out[py, px] = eval_membrane(memb, delta, py, px)
    return out


def rim_hp_std(reg: ApplyRegion) -> np.ndarray:
    """`s_t`: standard deviation of `v - box5(v)` over the rim band, per channel."""
    hp = box5_highpass(reg.img)
    return hp[reg.band].std(axis=0) if reg.band.any() else np.zeros(3, np.float32)


def base_hp_std(reg: ApplyRegion, base: np.ndarray) -> np.ndarray:
    """`s_s`: the same over the base picture inside `H_d`."""
    hp = box5_highpass(base)
    return hp[reg.hole.Hd].std(axis=0)


def finish(reg: ApplyRegion, base: np.ndarray, delta: np.ndarray, seed: int, grain: bool) -> tuple[np.ndarray, dict]:
    """`out = v + w (b + Delta + n - v)` inside `H_d`, the input bits outside. `base` is a window-sized picture whose values inside
    `H_d` are used. Returns the picture and the grain amplitude used (codes, per channel)."""
    Hd = reg.hole.Hd
    ys, xs = np.nonzero(Hd)
    f = base[ys, xs] + delta[ys, xs]
    info: dict = {}
    if grain:
        s_t, s_s = rim_hp_std(reg), base_hp_std(reg, base)
        sig = grain_sigma(s_t, s_s)
        z = np.stack([hash_noise(seed, ys + reg.y0, xs + reg.x0, c) for c in range(3)], axis=1)
        f = f + (z * sig[None, :]).astype(np.float32)
        info = {"s_t": [float(v) for v in s_t], "s_s": [float(v) for v in s_s], "sigma": [float(v) for v in sig]}
    w = reg.hole.w[ys, xs][:, None].astype(np.float32)
    out = reg.img.copy()
    out[ys, xs] = reg.img[ys, xs] + w * (f - reg.img[ys, xs])
    return out, info
