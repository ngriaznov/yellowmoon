"""Shared helpers of the Object Removal fill bench (OR-02, docs/37 section 9.1).

Evaluation tooling only; nothing here ships. Pictures are float64 arrays `(H, W, 3)`. Three domains are used and named in
the function names: `srgb8` (8-bit display codes, what an Open Images JPEG holds), `lin` (scene-linear light, sRGB
decoded, 0..1) and `logc4` (LogC4 code values of the linear picture, the domain the product searches and corrects in,
docs/02 C8). One stop is `LOGC4_STOP = b/14 = 0.0648` codes.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

# ---------------------------------------------------------------------------------------------------------------
# Colour
# ---------------------------------------------------------------------------------------------------------------

_A = (2.0**18 - 16.0) / 117.45
_B = (1023.0 - 95.0) / 1023.0
_C = 95.0 / 1023.0
_S = (7.0 * math.log(2.0) * 2.0 ** (7.0 - 14.0 * _C / _B)) / (_A * _B)
_T = (2.0 ** (14.0 * (0.0 - _C) / _B + 6.0) - 64.0) / _A  # the linear value of code 0

#: One stop in LogC4 codes (docs/02: `b/14`).
LOGC4_STOP = _B / 14.0
REC709_Y = np.array([0.2126, 0.7152, 0.0722])


def srgb8_to_lin(u8: np.ndarray) -> np.ndarray:
    """8-bit sRGB codes to linear light (float64, 0..1)."""
    v = np.asarray(u8, dtype=np.float64) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Linear light to sRGB codes in 0..1 (float64, clipped)."""
    v = np.clip(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(v, 1.0 / 2.4) - 0.055)


def lin_to_srgb8(lin: np.ndarray) -> np.ndarray:
    """Linear light to 8-bit sRGB (round to nearest)."""
    return np.rint(lin_to_srgb(lin) * 255.0).astype(np.uint8)


def logc4_encode(lin: np.ndarray) -> np.ndarray:
    """ARRI LogC4 encoding of scene-linear values (the published SMPTE RDD 54 formula)."""
    x = np.asarray(lin, dtype=np.float64)
    hi = (np.log2(np.maximum(_A * x + 64.0, 1e-12)) - 6.0) / 14.0 * _B + _C
    return np.where(x >= _T, hi, (x - _T) / _S)


def logc4_decode(code: np.ndarray) -> np.ndarray:
    """Inverse of `logc4_encode`."""
    y = np.asarray(code, dtype=np.float64)
    hi = (2.0 ** (14.0 * (y - _C) / _B + 6.0) - 64.0) / _A
    return np.where(y >= 0.0, hi, y * _S + _T)


def srgb8_to_logc4(u8: np.ndarray) -> np.ndarray:
    """The bench's analysis picture: 8-bit sRGB read as scene-linear light, in LogC4 codes."""
    return logc4_encode(srgb8_to_lin(u8))


def logc4_to_srgb8(code: np.ndarray) -> np.ndarray:
    """Back to 8-bit sRGB display codes."""
    return lin_to_srgb8(logc4_decode(code))


def luminance(lin: np.ndarray) -> np.ndarray:
    """Relative luminance (Rec. 709 row) of a linear picture."""
    return np.asarray(lin, dtype=np.float64) @ REC709_Y


# ---------------------------------------------------------------------------------------------------------------
# Masks and geometry
# ---------------------------------------------------------------------------------------------------------------


def dilate_disc(mask: np.ndarray, radius_px: float) -> np.ndarray:
    """Binary dilation by a disc (Euclidean distance transform), `radius_px >= 0`."""
    if radius_px <= 0:
        return mask.copy()
    return ndi.distance_transform_edt(~mask) <= radius_px


def erode_disc(mask: np.ndarray, radius_px: float) -> np.ndarray:
    """Binary erosion by a disc."""
    if radius_px <= 0:
        return mask.copy()
    return ndi.distance_transform_edt(mask) > radius_px


def piece_thickness(mask: np.ndarray) -> float:
    """`t` of docs/37 section 2.3: twice the radius of the largest inscribed circle, in px."""
    if not mask.any():
        return 0.0
    return 2.0 * float(ndi.distance_transform_edt(mask).max())


def bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """`(y0, y1, x0, x1)` half-open box of the true pixels."""
    ys, xs = np.nonzero(mask)
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def box_filter(a: np.ndarray, k: int) -> np.ndarray:
    """Mean filter of side `k` on the first two axes (edge-replicated)."""
    size = (k, k) + (1,) * (a.ndim - 2)
    return ndi.uniform_filter(a, size=size, mode="nearest")


def downsample2_masked(img: np.ndarray, known: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Halve a picture, averaging only the known children. Returns `(picture, unknown_any)`: a coarse pixel is
    unknown when any of its children is (conservative for a source search)."""
    h, w = img.shape[:2]
    h2, w2 = h // 2, w // 2
    im = img[: h2 * 2, : w2 * 2]
    kn = known[: h2 * 2, : w2 * 2].astype(np.float64)
    num = (im * kn[..., None]).reshape(h2, 2, w2, 2, -1).sum(axis=(1, 3))
    den = kn.reshape(h2, 2, w2, 2).sum(axis=(1, 3))
    out = np.where(den[..., None] > 0, num / np.maximum(den, 1.0)[..., None], 0.0)
    unk = den < 4.0
    return out, unk


def downsample2(img: np.ndarray) -> np.ndarray:
    """Halve a picture by 2x2 box averaging (odd last row or column dropped)."""
    h, w = img.shape[:2]
    h2, w2 = h // 2, w // 2
    return img[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2, *img.shape[2:]).mean(axis=(1, 3))


# ---------------------------------------------------------------------------------------------------------------
# Integer hash noise (docs/37 section 4.3: the same integer steps on every machine, so the grain repeats)
# ---------------------------------------------------------------------------------------------------------------


def _lowbias32(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint32)
    with np.errstate(over="ignore"):
        x ^= x >> np.uint32(16)
        x *= np.uint32(0x7FEB352D)
        x ^= x >> np.uint32(15)
        x *= np.uint32(0x846CA68B)
        x ^= x >> np.uint32(16)
    return x


def hash_noise(seed: int, ys: np.ndarray, xs: np.ndarray, channel: int) -> np.ndarray:
    """Unit-variance noise from integers only: two 32-bit hashes of (seed, place, channel) give four 16-bit uniforms,
    summed, centred and scaled by `sqrt(3)` (Irwin-Hall). Pure function of its arguments."""
    ys = np.asarray(ys, dtype=np.uint32)
    xs = np.asarray(xs, dtype=np.uint32)
    with np.errstate(over="ignore"):
        base = (
            np.uint32(seed & 0xFFFFFFFF)
            ^ (xs * np.uint32(0x9E3779B1))
            ^ (ys * np.uint32(0x85EBCA6B))
            ^ np.uint32((channel + 1) * 0xC2B2AE35 & 0xFFFFFFFF)
        )
    h1 = _lowbias32(base)
    h2 = _lowbias32(h1 ^ np.uint32(0x68E31DA4))
    u = [(h1 & np.uint32(0xFFFF)), (h1 >> np.uint32(16)), (h2 & np.uint32(0xFFFF)), (h2 >> np.uint32(16))]
    s = sum(v.astype(np.float64) + 0.5 for v in u) / 65536.0
    return (s - 2.0) * math.sqrt(3.0)
