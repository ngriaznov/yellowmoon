"""The content `F` of a Fill at full resolution (OR-02b, docs/37 section 3.6 steps 1 to 3). Evaluation tooling; nothing ships.

The crop: the box of `H_d` grown by its own size on each side (so three times the longer side), clipped to the photo's short side,
squared, area-resampled to 512 x 512 with the hole mask (any coverage counts as hole). The network (Big-LaMa, the authors' code,
`rm_models.Inpainters`) runs on a float picture (no 8-bit rounding) for the encoding `E`, or on the 8-bit Neutral picture. Its
output `C` is turned into the Input's LogC4 codes (`E^-1`, or the fitted `T^-1` for the Neutral picture) and sampled bilinearly
at the photo's pixels: `F`. `sigma = side / 512` is the crop factor: `F` has no detail finer than `sigma` photo pixels.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from rm2b_common import area_down, decode_E, encode_E, resize_linear


@dataclass
class Crop:
    """A square crop in photo coordinates and its factor `sigma = side / 512`."""

    y0: int
    x0: int
    side: int

    @property
    def sigma(self) -> float:
        return self.side / 512.0

    def sigma_n(self, n: int) -> float:
        """The crop factor when the network's crop is `n x n` (OR-02b extension: 768 and 1024)."""
        return self.side / float(n)


def crop_for(box: tuple[int, int, int, int], shape: tuple[int, int]) -> Crop:
    """The crop of docs/37 section 3.6 step 1 for a hole box `(y0, y1, x0, x1)` in a photo `shape = (H, W)`."""
    y0, y1, x0, x1 = box
    size = max(y1 - y0, x1 - x0)
    side = min(3 * size, shape[0], shape[1])
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    ty = int(np.clip(cy - side // 2, 0, shape[0] - side))
    tx = int(np.clip(cx - side // 2, 0, shape[1] - side))
    return Crop(ty, tx, side)


def _to_512(strip_fn, side: int, torch, n_out: int = 512) -> np.ndarray:
    """Area-resample a `side x side` picture, given as a function of a row range, to 512 x 512 in two stages: the integer box
    factor `k = floor(side / 512)` row strip by row strip, then the exact area resample (adaptive average pool) of what is
    left (at most 1.99 x 512 px)."""
    k = max(1, side // n_out)
    n = side // k
    rows = []
    step = 64
    for r in range(0, n, step):
        r1 = min(n, r + step)
        s = strip_fn(r * k, r1 * k)
        rows.append(area_down(s, k))
    small = np.concatenate(rows, axis=0)[:n, :n]
    t = torch.from_numpy(np.ascontiguousarray(small)).permute(2, 0, 1)[None]
    if n >= n_out:
        out = torch.nn.functional.adaptive_avg_pool2d(t, n_out)
    else:
        out = torch.nn.functional.interpolate(t, size=(n_out, n_out), mode="bicubic", align_corners=False).clamp(0, 1)
    return out[0].permute(1, 2, 0).numpy().astype(np.float32)


def mask_512(hd_window: np.ndarray, crop: Crop, hd_origin: tuple[int, int], torch, n_out: int = 512) -> np.ndarray:
    """The hole mask on the crop's 512 grid: coverage greater than 0 is hole. `hd_window` is `H_d` in a window starting at
    `hd_origin` (photo coordinates)."""
    full = np.zeros((crop.side, crop.side), np.float32)
    oy, ox = hd_origin[0] - crop.y0, hd_origin[1] - crop.x0
    full[oy : oy + hd_window.shape[0], ox : ox + hd_window.shape[1]] = hd_window
    t = torch.from_numpy(full)[None, None]
    m = torch.nn.functional.adaptive_avg_pool2d(t, n_out) if crop.side >= n_out else torch.nn.functional.interpolate(t, size=(n_out, n_out), mode="nearest")
    return (m[0, 0].numpy() > 0.0).astype(np.float32)


class Lama:
    """Big-LaMa on the CPU through the OR-02 loader, with a float input."""

    def __init__(self, models_dir, threads: int = 2):
        from rm_models import Inpainters

        self.inp = Inpainters(models_dir, threads=threads)
        self.torch = self.inp.torch
        self.inp._load_lama()
        self.seconds: list[float] = []

    def fill(self, pic512: np.ndarray, mask512: np.ndarray) -> np.ndarray:
        """`pic512` float 0..1 `(512, 512, 3)`, `mask512` 0/1; returns the network's picture (0..1, float32)."""
        t = self.torch
        t0 = time.perf_counter()
        with t.inference_mode():
            x = t.from_numpy(pic512).permute(2, 0, 1)[None]
            mk = t.from_numpy(mask512)[None, None]
            out = self.inp._lama(t.cat([x * (1 - mk), mk], dim=1))[0]
        self.seconds.append(time.perf_counter() - t0)
        return out.permute(1, 2, 0).numpy().astype(np.float32)


def crop_picture_E(photo_u16_to_codes, crop: Crop, torch, ev: float = 0.0, n_out: int = 512) -> np.ndarray:
    """`E` of the crop's Input picture, area-resampled to 512 (float 0..1). `photo_u16_to_codes(y0, y1, x0, x1)` returns the codes."""

    def strip(r0, r1):
        return encode_E(ev=ev, codes=photo_u16_to_codes(crop.y0 + r0, crop.y0 + r1, crop.x0, crop.x0 + crop.side))

    return _to_512(strip, crop.side, torch, n_out)


def crop_picture_neutral(neutral8, crop: Crop, torch) -> np.ndarray:
    """The Neutral 8-bit picture of the crop, area-resampled to 512 (float 0..1, in its own display codes)."""

    def strip(r0, r1):
        return neutral8[crop.y0 + r0 : crop.y0 + r1, crop.x0 : crop.x0 + crop.side].astype(np.float32) / 255.0

    return _to_512(strip, crop.side, torch)


def content_codes_E(c512: np.ndarray, ev: float = 0.0) -> np.ndarray:
    """`F` on the 512 grid in LogC4 codes for the network fed `E`: `E^-1(C)`."""
    return decode_E(c512, ev)


def content_codes_neutral(c512: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """`F` on the 512 grid for the network fed the Neutral picture: `C` (0..1 display codes) through `T^-1` (the `(256, 3)`
    table of `fit_inverse_tone`, interpolated between the 8-bit values)."""
    x = np.clip(c512, 0, 1) * 255.0
    out = np.empty_like(c512)
    for ch in range(3):
        out[..., ch] = np.interp(x[..., ch], np.arange(256), lut[:, ch])
    return out.astype(np.float32)


def sample_F(f512: np.ndarray, crop: Crop, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:  # works for any n x n grid
    """`F` at the photo's pixels `[y0, y1) x [x0, x1)`: bilinear interpolation of the crop's 512 grid (docs/37 section 3.6 step 3)."""
    s = f512.shape[0] / crop.side
    return resize_linear(f512, y1 - y0, x1 - x0, y0=(y0 - crop.y0) * s, x0=(x0 - crop.x0) * s, sy=s, sx=s)
