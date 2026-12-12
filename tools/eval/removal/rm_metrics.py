"""The metrics of docs/37 section 9.1 for one filled composite (evaluation tooling).

Regions: the **hole** `H` (the person's mark); the **rim band** (outside `H`, up to `max(8, 0.1 x diameter)` px, so it holds the
blend ramp); the **ring** for texture (outside `Hd`, same width, untouched pixels); everything outside `Hd`, which must be
**bit-identical** to the composite (asserted). PSNR is in LogC4 codes (peak 1) so highlights and shadows count in stops, as the
spec asks; SSIM is the windowed map (7 x 7) of the display luma, averaged over the region; LPIPS (AlexNet, v0.1) is the
spatial map on display crops averaged over the region; the rim's signed error is in log2 luminance (positive = we are brighter
than the ground truth) and in CIE DeltaE 2000; texture ratios are the high-pass power of the hole over that of the ring
(1 = the fill is as textured as its surround); the seam ratio is the mean gradient along the contours of `H` and `Hd` over the
same contours in the ground truth (1 = no visible seam).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity

from rm_common import (
    box_filter,
    dilate_disc,
    erode_disc,
    luminance,
    srgb8_to_lin,
    srgb8_to_logc4,
)

LOG2_FLOOR = 2.0**-10


class Lpips:
    """AlexNet LPIPS (the `lpips` package; its backbone and linear layers are fetched by the package) with a spatial output."""

    def __init__(self):
        import torch
        import lpips

        self.torch = torch
        self.net = lpips.LPIPS(net="alex", spatial=True, verbose=False).eval()

    def map(self, a8: np.ndarray, b8: np.ndarray) -> np.ndarray:
        t = self.torch
        with t.inference_mode():
            x = t.from_numpy(a8.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
            y = t.from_numpy(b8.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
            return self.net(x, y)[0, 0].numpy()


def _psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    mse = float(((a[mask] - b[mask]) ** 2).mean())
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def _hp_power(y: np.ndarray, mask: np.ndarray, k: int) -> float:
    hp = y - box_filter(y, k)
    return float((hp[mask] ** 2).mean()) if mask.any() else float("nan")


def regions(H: np.ndarray, Hd: np.ndarray) -> dict[str, np.ndarray]:
    diam = 2.0 * np.sqrt(H.sum() / np.pi)
    width = max(8.0, 0.1 * diam)
    return {
        "hole": H,
        "rim": dilate_disc(H, width) & ~H,
        "ring": dilate_disc(Hd, width) & ~Hd,
        "inner": erode_disc(H, 2.0) if erode_disc(H, 2.0).any() else H,
        "seam": (dilate_disc(H, 2) & ~erode_disc(H, 2)) | (dilate_disc(Hd, 2) & ~erode_disc(Hd, 2)),
        "outside": ~Hd,
        "width": width,
    }


def evaluate(res8: np.ndarray, comp8: np.ndarray, gt8: np.ndarray, H: np.ndarray, Hd: np.ndarray, lp: Lpips | None, gt_cache: dict | None = None) -> dict:
    """All the numbers of one method on one composite. Raises `AssertionError` if a pixel outside `Hd` changed."""
    assert np.array_equal(res8[~Hd], comp8[~Hd]), "a pixel outside the filled area changed"
    R = regions(H, Hd)
    out: dict = {}
    c_res, c_gt = srgb8_to_logc4(res8), (gt_cache or {}).get("c_gt")
    if c_gt is None:
        c_gt = srgb8_to_logc4(gt8)
    y_res = np.asarray(res8, dtype=np.float64) @ np.array([0.299, 0.587, 0.114])
    y_gt = (gt_cache or {}).get("y_gt")
    if y_gt is None:
        y_gt = np.asarray(gt8, dtype=np.float64) @ np.array([0.299, 0.587, 0.114])
    ssim_map = structural_similarity(y_res, y_gt, data_range=255.0, win_size=7, full=True)[1]
    for name in ("hole", "rim"):
        m = R[name]
        out[f"{name}_psnr"] = _psnr(c_res, c_gt, m)
        out[f"{name}_ssim"] = float(ssim_map[m].mean())
    if lp is not None:
        ys, xs = np.nonzero(dilate_disc(H, R["width"]))
        y0, y1, x0, x1 = max(0, ys.min() - 8), min(H.shape[0], ys.max() + 9), max(0, xs.min() - 8), min(H.shape[1], xs.max() + 9)
        lm = lp.map(res8[y0:y1, x0:x1], gt8[y0:y1, x0:x1])
        for name in ("hole", "rim"):
            m = R[name][y0:y1, x0:x1]
            out[f"{name}_lpips"] = float(lm[m].mean())
    lum_r = np.log2(np.maximum(luminance(srgb8_to_lin(res8)), LOG2_FLOOR))
    lum_g = np.log2(np.maximum(luminance(srgb8_to_lin(gt8)), LOG2_FLOOR))
    out["rim_log2_err"] = float((lum_r - lum_g)[R["rim"]].mean())
    ys, xs = np.nonzero(R["rim"])
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    lab_r = rgb2lab(res8[y0:y1, x0:x1].astype(np.float64) / 255.0)
    lab_g = rgb2lab(gt8[y0:y1, x0:x1].astype(np.float64) / 255.0)
    out["rim_de00"] = float(deltaE_ciede2000(lab_r, lab_g)[R["rim"][y0:y1, x0:x1]].mean())
    # texture: high-pass power of the hole over that of the ring, in the result's own picture (1 = as textured as its surround)
    yl = c_res.mean(axis=2)
    for tag, k in (("tex", 5), ("noise", 3)):
        out[f"{tag}_ratio"] = _hp_power(yl, R["inner"], k) / max(_hp_power(yl, R["ring"], k), 1e-12)
    ylg = c_gt.mean(axis=2)
    out["tex_ratio_gt"] = _hp_power(ylg, R["inner"], 5) / max(_hp_power(ylg, R["ring"], 5), 1e-12)
    out["noise_ratio_gt"] = _hp_power(ylg, R["inner"], 3) / max(_hp_power(ylg, R["ring"], 3), 1e-12)
    gy_r, gx_r = ndi.sobel(y_res, axis=0), ndi.sobel(y_res, axis=1)
    gy_g, gx_g = ndi.sobel(y_gt, axis=0), ndi.sobel(y_gt, axis=1)
    g_r = np.hypot(gy_r, gx_r)[R["seam"]].mean()
    g_g = np.hypot(gy_g, gx_g)[R["seam"]].mean()
    out["seam_ratio"] = float(g_r / max(g_g, 1e-9))
    out["outside_identical"] = True
    return out
