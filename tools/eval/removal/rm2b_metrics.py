"""The metrics of the full-resolution bench (OR-02b). Evaluation tooling; nothing ships.

Per variant against the original pixels of the photo (the reference), on the hole's working region (codes are LogC4 of the Input picture):

* `lpips_full`: hole LPIPS (AlexNet, v0.1) at full resolution on the display picture, over up to 9 tiles of 512 x 512 that cover the
  hole (a deterministic, evenly spaced subset when the hole needs more), averaged over the hole's pixels;
* `lpips_crop`: the same on both pictures reduced to the crop's scale (area mean by `k = round(sigma)`);
* `tex_<band>`: the energy of a band of the luminance codes inside the hole over the reference's, bands being differences of
  Gaussians (standard deviations 0.7, 1.4, 2.8, 5.6, 11.2, 22.4 px; `b0` is the finest, `fine` is everything finer than `sigma / 2`);
  1 means the fill is as textured as the photo was, below 1 it is smoother;
* `seam`: the mean gradient of the display luma along the contours of `H` and `H_d` over the same in the reference (1 is no seam);
* `speckle`: the share of the hole's pixels that differ from their 3 x 3 median by more than four times the rim's robust noise
  level, and the same for the reference (isolated wrong pixels; natural texture has a non-zero rate);
* `block_seam`: the gradient of the display luma on the block lattice lines over the gradient elsewhere in the hole, divided by
  the same ratio for the reference (1 means the lattice is invisible);
* `psnr_hole` in LogC4 codes and `rim_stops`, the signed mean error over the rim band in stops (0.0648 codes).

The display picture is the Neutral picture's own tone: `display_lut` inverts the fitted `T^-1` of the photo, so the sheets and
LPIPS see what the person sees.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from rm2b_common import area_down, gauss

BAND_SIGMAS = (0.7, 1.4, 2.8, 5.6, 11.2, 22.4)
STOP = 0.0648


def display_lut(lut_inv: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Forward table per channel from the monotone `T^-1` table `(256, 3)`: `(codes, display values 0..255)` pairs for `np.interp`."""
    out = []
    for ch in range(3):
        xs = lut_inv[:, ch].astype(np.float64)
        # strictly increasing abscissae for interpolation: nudge plateaus by an epsilon in index order
        xs = xs + np.arange(256) * 1e-7
        out.append((xs, np.arange(256, dtype=np.float64)))
    return out


def to_display8(codes: np.ndarray, fwd) -> np.ndarray:
    """LogC4 codes `(H, W, 3)` to the Neutral picture's 8 bit display codes."""
    out = np.empty(codes.shape, np.uint8)
    for ch in range(3):
        out[..., ch] = np.rint(np.interp(codes[..., ch], fwd[ch][0], fwd[ch][1])).astype(np.uint8)
    return out


def _tiles(mask: np.ndarray, tile: int = 512, max_tiles: int = 9) -> list[tuple[int, int, int, int]]:
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    cand = []
    for ty in range(y0, y1, tile):
        for tx in range(x0, x1, tile):
            ya, xa = min(ty, max(0, mask.shape[0] - tile)), min(tx, max(0, mask.shape[1] - tile))
            ye, xe = min(mask.shape[0], ya + tile), min(mask.shape[1], xa + tile)
            if mask[ya:ye, xa:xe].sum() >= 0.25 * tile * tile or mask[ya:ye, xa:xe].sum() >= 0.5 * mask.sum():
                cand.append((ya, ye, xa, xe))
            elif mask[ya:ye, xa:xe].any() and not cand:
                cand.append((ya, ye, xa, xe))
    if not cand:
        cand = [(max(0, y0 - 16), min(mask.shape[0], y1 + 16), max(0, x0 - 16), min(mask.shape[1], x1 + 16))]
    if len(cand) > max_tiles:
        idx = np.unique(np.linspace(0, len(cand) - 1, max_tiles).round().astype(int))
        cand = [cand[i] for i in idx]
    return cand


def lpips_over(lp, res8: np.ndarray, gt8: np.ndarray, mask: np.ndarray, max_tiles: int = 6) -> float:
    """Mean LPIPS over the mask's pixels, from the spatial maps of the tiles (images smaller than 64 px are padded by reflection)."""
    tot, cnt = 0.0, 0
    for ya, ye, xa, xe in _tiles(mask, 512, max_tiles):
        a, b, m = res8[ya:ye, xa:xe], gt8[ya:ye, xa:xe], mask[ya:ye, xa:xe]
        ph, pw = max(0, 64 - a.shape[0]), max(0, 64 - a.shape[1])
        if ph or pw:
            a = np.pad(a, ((0, ph), (0, pw), (0, 0)), mode="reflect")
            b = np.pad(b, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        mp = lp.map(a, b)[: m.shape[0], : m.shape[1]]
        tot += float(mp[m].sum())
        cnt += int(m.sum())
    return tot / max(cnt, 1)


def band_energies(lum: np.ndarray, mask: np.ndarray, sigma: float) -> dict[str, float]:
    """Energy (mean square) of each DoG band of `lum` inside `mask`, plus `fine` (finer than `sigma / 2`)."""
    g = [lum.astype(np.float32)] + [gauss(lum[..., None], s)[..., 0] for s in BAND_SIGMAS]
    out = {f"b{i}": float(((g[i] - g[i + 1])[mask] ** 2).mean()) for i in range(len(BAND_SIGMAS))}
    sg = max(sigma / 2.0, 0.5)
    out["fine"] = float(((lum - gauss(lum[..., None], sg)[..., 0])[mask] ** 2).mean())
    return out


def _grad(y8: np.ndarray) -> np.ndarray:
    y = y8.astype(np.float32)
    return np.hypot(ndi.sobel(y, axis=0), ndi.sobel(y, axis=1))


def luma8(rgb8: np.ndarray) -> np.ndarray:
    return rgb8.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def speckle_rate(lum: np.ndarray, hole_in: np.ndarray, rim: np.ndarray) -> float:
    """Share of `hole_in` pixels farther than four robust noise levels from their 3 x 3 median (the level is the MAD of the same
    difference over the rim band, times 1.4826)."""
    med = ndi.median_filter(lum, size=3, mode="nearest")
    d = lum - med
    mad = np.median(np.abs(d[rim] - np.median(d[rim]))) * 1.4826 if rim.any() else 0.0
    thr = 4.0 * max(mad, 1e-6)
    return float((np.abs(d[hole_in]) > thr).mean())


def evaluate(
    out: np.ndarray,
    ref: np.ndarray,
    regions: dict,
    fwd,
    lp,
    sigma: float,
    lattice: tuple[int, int, int] | None = None,
    ref_cache: dict | None = None,
) -> dict:
    """The numbers of one variant. `regions` has the boolean masks `H`, `Hd`, `inner` (H eroded), `rim`, `ring`, `seam`, and the origin
    `(y0, x0)` in the same window as `out` and `ref`. `lattice = (s, y_start, x_start)` in window coordinates for `block_seam`.
    `ref_cache` holds what depends on the reference only (filled on first use)."""
    H, inner, rim, seam = regions["H"], regions["inner"], regions["rim"], regions["seam"]
    rc = ref_cache if ref_cache is not None else {}
    if "ref8" not in rc:
        rc["ref8"] = to_display8(ref, fwd)
        rc["ref_y8"] = luma8(rc["ref8"])
        rc["ref_lum"] = ref.mean(axis=2)
        rc["ref_bands"] = band_energies(rc["ref_lum"], inner, sigma)
        rc["ref_seam"] = float(_grad(rc["ref_y8"])[seam].mean())
        rc["ref_speckle"] = speckle_rate(rc["ref_lum"], inner, rim)
        rc["ref_ratio"] = None
    res8 = to_display8(out, fwd)
    o = {}
    o["lpips_full"] = lpips_over(lp, res8, rc["ref8"], H)
    k = max(1, int(round(sigma)))
    if k > 1:
        a8 = to_display8(area_down(out, k), fwd)
        b8 = to_display8(area_down(ref, k), fwd)
        mk = area_down(H[..., None].astype(np.float32), k)[..., 0] > 0.5
        o["lpips_crop"] = lpips_over(lp, a8, b8, mk) if mk.any() else float("nan")
    else:
        o["lpips_crop"] = o["lpips_full"]
    lum = out.mean(axis=2)
    be = band_energies(lum, inner, sigma)
    for key, v in be.items():
        o[f"tex_{key}"] = v / max(rc["ref_bands"][key], 1e-12)
    gy = _grad(luma8(res8))
    o["seam"] = float(gy[seam].mean() / max(rc["ref_seam"], 1e-9))
    o["speckle"] = speckle_rate(lum, inner, rim)
    o["speckle_ref"] = rc["ref_speckle"]
    if lattice is not None:
        s, ys, xs = lattice
        yy, xx = np.mgrid[0 : H.shape[0], 0 : H.shape[1]]
        on = ((yy - ys) % s < 1) | ((xx - xs) % s < 1)
        gr = _grad(rc["ref_y8"])
        ratio_out = gy[inner & on].mean() / max(gy[inner & ~on].mean(), 1e-9) if (inner & on).any() else 1.0
        ratio_ref = gr[inner & on].mean() / max(gr[inner & ~on].mean(), 1e-9) if (inner & on).any() else 1.0
        o["block_seam"] = float(ratio_out / max(ratio_ref, 1e-9))
    d = (out - ref)[H]
    o["psnr_hole"] = float(10 * np.log10(1.0 / max(float((d**2).mean()), 1e-12)))
    o["rim_stops"] = float((out - ref)[rim].mean() / STOP)
    return o
