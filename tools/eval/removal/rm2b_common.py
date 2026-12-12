"""Shared pieces of the full-resolution bench on raws (OR-02b, docs/37 section 3.6). Evaluation tooling; nothing here ships.

* the encoding `E` of `docs/37` section 3.6 step 2 and its exact inverse (LogC4 codes of the Input picture, to and from the
  picture the network is fed);
* the Input picture of a raw: `ym render --format dng` writes the scene-linear AWG4 pixels (16 bit, scaled by the white
  level in `BaselineExposure`), which are turned into LogC4 codes here and stored as `uint16` for memory mapping;
* the ordinary 8-bit Neutral picture of the same render and `T^-1`, a per-channel monotone map from its codes back to the
  Input's, so that the network fed the Neutral picture can be compared with the one fed `E` in the Input's domain;
* box-filter approximations of Gaussians and area resampling, so a 61 MP picture is filtered in seconds.

Pictures are `float32` `(H, W, 3)` unless said otherwise. Everything is deterministic: no random numbers.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from rm_common import logc4_decode, logc4_encode

# ---------------------------------------------------------------------------------------------------------------
# Encoding E (docs/37 section 3.6 step 2)
# ---------------------------------------------------------------------------------------------------------------


def _primaries_to_xyz(r, g, b, w) -> np.ndarray:
    def xyz(xy):
        return np.array([xy[0] / xy[1], 1.0, (1 - xy[0] - xy[1]) / xy[1]])

    m = np.stack([xyz(r), xyz(g), xyz(b)], axis=1)
    s = np.linalg.solve(m, xyz(w))
    return m * s[None, :]


_D65 = (0.3127, 0.3290)
#: ARRI Wide Gamut 4 (docs/02, the primaries of `ym_color::consts::AWG4`) to Rec.709 / sRGB, both D65, in linear light.
AWG4_TO_REC709 = np.linalg.inv(_primaries_to_xyz((0.64, 0.33), (0.30, 0.60), (0.15, 0.06), _D65)) @ _primaries_to_xyz(
    (0.7347, 0.2653), (0.1424, 0.8576), (0.0991, -0.0308), _D65
)
REC709_TO_AWG4 = np.linalg.inv(AWG4_TO_REC709)

#: The Reinhard exposure of `E`: `t = s x / (1 + s x)` with `s = 1 / (1 - 0.18)` puts scene 0.18 on display 0.18 (sRGB code 0.46)
#: and keeps `t < 1` for every finite `x`, so the curve is invertible everywhere. (`docs/37` writes "x / (1 + x) scaled so
#: 0.18 maps to about 0.46": this is that reading, decided in OR-02b.)
REINHARD_S = 1.0 / (1.0 - 0.18)


def srgb_oetf(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return np.where(t <= 0.0031308, 12.92 * t, 1.055 * np.power(t, 1 / 2.4) - 0.055)


def srgb_eotf(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))


def encode_E(codes: np.ndarray, ev: float = 0.0) -> np.ndarray:
    """LogC4 codes of the Input picture to the picture the network is fed: LogC4 to linear AWG4, AWG4 to Rec.709, negatives
    clipped to 0, Reinhard, sRGB transfer; `float32`, no 8-bit rounding. Returns values in 0..1. `ev` is a gain in stops applied to the
    linear light first (0 is `E` as `docs/37` writes it; the bench also tries the photo's automatic exposure)."""
    lin = logc4_decode(codes.astype(np.float64)) * (2.0**ev) @ AWG4_TO_REC709.T
    lin = np.maximum(lin, 0.0)
    t = REINHARD_S * lin / (1.0 + REINHARD_S * lin)
    return srgb_oetf(t).astype(np.float32)


def decode_E(v: np.ndarray, ev: float = 0.0) -> np.ndarray:
    """Exact inverse of `encode_E(., ev)` on its range (the negative clip aside): the content `F` in LogC4 codes."""
    t = srgb_eotf(np.asarray(v, dtype=np.float64))
    t = np.minimum(t, 1.0 - 1e-9)
    lin = (t / (1.0 - t)) / REINHARD_S
    lin = (lin @ REC709_TO_AWG4.T) * (2.0**-ev)
    return logc4_encode(lin).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------
# Filters and resampling
# ---------------------------------------------------------------------------------------------------------------


def _box_widths(sigma: float, n: int = 3) -> list[int]:
    """Widths of `n` box filters whose cascade has the standard deviation `sigma` (the classical Gaussian approximation)."""
    w_ideal = math.sqrt(12.0 * sigma * sigma / n + 1.0)
    wl = int(math.floor(w_ideal))
    if wl % 2 == 0:
        wl -= 1
    wu = wl + 2
    m = round((12.0 * sigma * sigma - n * wl * wl - 4.0 * n * wl - 3.0 * n) / (-4.0 * wl - 4.0))
    return [wl if i < m else wu for i in range(n)]


def gauss(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian low-pass of the first two axes, as three box passes per axis (`float32`, edge-replicated). Fixed order, so the
    same bits every run. `sigma < 0.5` returns the input."""
    if sigma < 0.5:
        return a.astype(np.float32, copy=False)
    out = a.astype(np.float32)
    if sigma < 4.0:  # the box cascade is too coarse here (odd integer widths): a true, short Gaussian kernel
        for ax in (0, 1):
            out = ndi.gaussian_filter1d(out, sigma, axis=ax, mode="nearest", truncate=4.0)
        return out
    for w in _box_widths(sigma):
        if w <= 1:
            continue
        for ax in (0, 1):
            out = ndi.uniform_filter1d(out, size=w, axis=ax, mode="nearest")
    return out


def box5_highpass(a: np.ndarray) -> np.ndarray:
    """`v - box5(v)` of docs/37 section 4.3."""
    out = ndi.uniform_filter(a.astype(np.float32), size=(5, 5) + (1,) * (a.ndim - 2), mode="nearest")
    return a - out


def area_down(a: np.ndarray, k: int) -> np.ndarray:
    """Mean over `k x k` blocks (the last partial row and column dropped): the crop-scale picture for an integer factor."""
    if k <= 1:
        return a.astype(np.float32, copy=False)
    h, w = a.shape[0] // k, a.shape[1] // k
    x = a[: h * k, : w * k].reshape(h, k, w, k, *a.shape[2:]).astype(np.float32)
    return x.mean(axis=(1, 3))


def resize_linear(a: np.ndarray, out_h: int, out_w: int, y0: float = 0.0, x0: float = 0.0, sy: float = 1.0, sx: float = 1.0) -> np.ndarray:
    """Separable bilinear sampling of `a` on a grid whose pixel `(i, j)` has its centre at source `((y0 + (i + .5) sy) - .5,
    (x0 + (j + .5) sx) - .5)` in source pixel indices: used to put the content `F` (512 x 512 grid) on the photo's pixels
    (`sy = 512 / crop side` is `1 / sigma`) and to resample crops. Edges are clamped."""

    def coords(n_out, n_in, o, s):
        u = (o + (np.arange(n_out) + 0.5) * s) - 0.5
        u = np.clip(u, 0, n_in - 1)
        i0 = np.minimum(np.floor(u).astype(np.int64), max(n_in - 2, 0))
        f = (u - i0).astype(np.float32)
        return i0, np.minimum(i0 + 1, n_in - 1), f

    iy0, iy1, fy = coords(out_h, a.shape[0], y0, sy)
    ix0, ix1, fx = coords(out_w, a.shape[1], x0, sx)
    top = a[iy0] * (1 - fy)[:, None, None] + a[iy1] * fy[:, None, None]
    return top[:, ix0] * (1 - fx)[None, :, None] + top[:, ix1] * fx[None, :, None]


# ---------------------------------------------------------------------------------------------------------------
# Reading ym's pictures
# ---------------------------------------------------------------------------------------------------------------

#: Storage of the Input picture: `uint16 = round((code + CODE_OFFSET) * CODE_SCALE)`; a step of 1.8e-5 codes (a stop is 0.0648).
CODE_OFFSET = 0.1
CODE_SCALE = 65535.0 / 1.2


def codes_to_u16(codes: np.ndarray) -> np.ndarray:
    return np.clip(np.rint((codes + CODE_OFFSET) * CODE_SCALE), 0, 65535).astype(np.uint16)


def u16_to_codes(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.float32) / CODE_SCALE - CODE_OFFSET).astype(np.float32)


def read_dng_linear(path: Path) -> tuple[np.ndarray, float, dict]:
    """The LinearRaw IFD of a Yellowmoon DNG: `(uint16 pixels (H, W, 3), x_white, info)`. `x_white` is `2^(BaselineExposure + 4)`:
    `BaselineExposure` is `log2(x_white)` plus the fitted offset, which is -4 (`docs/09`, "Pixel scaling")."""
    import tifffile

    with tifffile.TiffFile(path) as tf:
        page0 = tf.pages[0]
        be = page0.tags.get("BaselineExposure")
        be_v = None
        if be is not None:
            v = be.value
            be_v = float(v[0]) / float(v[1]) if isinstance(v, tuple) else float(v)
        raw = [pg for pg in page0.pages if pg.photometric == 34892 and pg.samplesperpixel == 3 and pg.bitspersample == 16]
        if not raw:
            raise ValueError(f"no 16-bit LinearRaw IFD in {path}")
        arr = raw[0].asarray()
    info = {"baseline_exposure": be_v, "shape": list(arr.shape)}
    x_white = 2.0 ** ((be_v if be_v is not None else 0.0) + 4.0)
    return arr, x_white, info


def dng_to_codes_u16(pix: np.ndarray, x_white: float) -> np.ndarray:
    """16-bit scene-linear AWG4 (`x / x_white * 65535`) to LogC4 codes stored as `uint16` (row by row, bounded memory)."""
    out = np.empty(pix.shape, np.uint16)
    step = 256
    for y in range(0, pix.shape[0], step):
        lin = pix[y : y + step].astype(np.float64) * (x_white / 65535.0)
        out[y : y + step] = codes_to_u16(logc4_encode(lin))
    return out


def fit_inverse_tone(neutral8: np.ndarray, codes: np.ndarray, stride: int = 7) -> tuple[np.ndarray, dict]:
    """`T^-1`: per channel, for each 8-bit Neutral value the median of the Input's codes where it occurs (subsampled every
    `stride` pixels, holes of the table filled by linear interpolation, monotone by a running maximum). Returns the `(256, 3)`
    table and the fit's error: the median and 95th percentile of `|T^-1(N) - codes|` in stops (a stop is 0.0648 codes)."""
    n = neutral8[::stride, ::stride].reshape(-1, 3)
    c = codes[::stride, ::stride].reshape(-1, 3)
    lut = np.zeros((256, 3), np.float32)
    for ch in range(3):
        v = n[:, ch].astype(np.int64)
        order = np.argsort(v, kind="stable")
        vs, cs = v[order], c[order, ch]
        edges = np.searchsorted(vs, np.arange(257))
        col = np.full(256, np.nan, np.float32)
        for k in range(256):
            a, b = edges[k], edges[k + 1]
            if b - a >= 5:
                col[k] = np.median(cs[a:b])
        ok = ~np.isnan(col)
        col = np.interp(np.arange(256), np.nonzero(ok)[0], col[ok]).astype(np.float32)
        lut[:, ch] = np.maximum.accumulate(col)
    pred = lut[n, np.arange(3)[None, :]]
    err = np.abs(pred - c) / 0.0648
    keep = ((n > 0) & (n < 255)).all(axis=1)  # a clipped 8-bit value says nothing about the code behind it
    e = err[keep] if keep.any() else err
    return lut, {"median_stops": float(np.median(e)), "p95_stops": float(np.percentile(e, 95)), "clipped_share": float(1 - keep.mean())}
