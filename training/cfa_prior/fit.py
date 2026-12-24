"""Offline fit of the prior of method G (the generic linear demosaic), docs/38-dng-input.md section 6.4 and 30.

The filters of method G are computed at file open in Rust (`ym_gpu::cpu::cfa_demosaic`, `FilterBank::synthesize`)
from the file's own colour matrices and a prior with five numbers (`Prior`). This script finds them: it repeats
the synthesis in numpy, mosaics full-colour training pictures to five patterns (Bayer, X-Trans, Quad Bayer at full
resolution, RGBE and CYGM), applies the filters and maximises the mean PSNR. The output is the line of constants
that goes into `Prior::FITTED`; nothing else is stored. Python is for this fit only: the app and the CLI never run it.

Training pictures: `cargo run -p ym-gpu --release --example cfa_prior_crops -- OUT_DIR file.ARW...` writes
192 x 192 full-colour crops (2 x 2 binned, white balanced, linear light) of public Sony raw files of
`tools/fetch/samples.sh`. Kodak and McMaster are NOT used here: they are the evaluation of gate G13.

    python3 -I training/cfa_prior/fit.py CROPS_DIR [--radius 5] [--encode linear|srgb] [--evaluate]

The filters run on a balanced mosaic companded by a square root (`compand`, task DN-16), and every plane has a
mean level of its own in the prior. This script fits the filter set of no direction; the three numbers of the four
directional sets (`edge_along`, `edge_across`, `edge_chroma_ratio`) were chosen from a short grid against real
photos with lateral chromatic aberration (`docs/38` section 6.4, as built), and the blend of the sets is not repeated
here.

The Rust code is the reference: after a change here, check the numbers with
`cargo run -p ym-gpu --release --example cfa_gate`.
"""

import argparse
import glob
import os
import struct
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

try:
    from scipy.optimize import minimize
except ImportError:  # the fit needs scipy's Nelder-Mead
    minimize = None

# Rec. 709 / D65, the colour space the pictures are taken to be in (as the Rust harness).
RGB_FROM_XYZ = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ]
)
WHITE = np.array([0.95047, 1.0, 1.08883])

R_, G_, B_ = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]


def patterns():
    xtrans = ["GBGGRG", "RGRBGB", "GBGGRG", "GRGGBG", "BGBRGR", "GRGGBG"]
    code = {"R": 0, "G": 1, "B": 2}
    xt = np.array([[code[c] for c in row] for row in xtrans])
    quad = np.array([[[0, 1], [1, 2]][y // 2][x // 2] for y in range(4) for x in range(4)]).reshape(4, 4)
    return {
        "bayer": (np.array([[0, 1], [1, 2]]), np.array([R_, G_, B_])),
        "xtrans": (xt, np.array([R_, G_, B_])),
        "quad": (quad, np.array([R_, G_, B_])),
        "rgbe": (np.array([[0, 1], [2, 3]]), np.array([R_, G_, B_, [0.05, 0.55, 0.40]])),
        "cygm": (np.array([[0, 1], [2, 3]]), np.array([[0, 0.5, 0.5], [0.5, 0.5, 0], G_, [0.5, 0, 0.5]])),
    }


def responses(mix):
    """Responses of the planes to the three decorrelated components (cpu::cfa_demosaic::opponent_responses)."""
    a = mix @ RGB_FROM_XYZ  # N x 3, the planes' response to XYZ
    return np.stack(
        [a[:, 0] * WHITE[0] + a[:, 1] + a[:, 2] * WHITE[2], a[:, 0] * WHITE[0], a[:, 2] * WHITE[2]], axis=1
    )


def projection(mix):
    """The pseudo-inverse of the mix: the output planes are the pictures' own R, G, B."""
    return np.linalg.solve(mix.T @ mix, mix.T)


CURVE_OFFSET = 0.004


def compand(v):
    """cpu::cfa_demosaic::compand."""
    root = np.sqrt(CURVE_OFFSET)
    return np.where(v >= 0, v / (np.sqrt(np.maximum(v, 0) + CURVE_OFFSET) + root), v / (2 * root))


def expand(y):
    root = np.sqrt(CURVE_OFFSET)
    return np.where(y >= 0, y * (y + 2 * root), y * 2 * root)


def synthesize(plane_of, mix, radius, prior):
    """The taps `[phase][out][tap]` for the prior (chroma_ratio, luma_len, chroma_len, noise, dc)."""
    chroma_ratio, luma_len, chroma_len, noise, dc = prior
    rows, cols = plane_of.shape
    s = 2 * radius + 1
    g = responses(mix)
    g = g / g[:, :1]  # the balanced planes: a grey reads alike in all of them
    var = np.array([1.0, chroma_ratio**2, chroma_ratio**2])
    lens = np.array([luma_len, chroma_len, chroma_len])
    mean_var = np.mean(np.sum(g * g * var, axis=1))
    ky, kx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    kx, ky = kx.ravel(), ky.ravel()
    dist = np.hypot(kx[:, None] - kx[None, :], ky[:, None] - ky[None, :])
    d0 = np.hypot(kx, ky)
    n_planes = len(mix)
    taps = np.zeros((rows * cols, n_planes, s * s))
    for py in range(rows):
        for px in range(cols):
            planes = plane_of[(py + ky) % rows, (px + kx) % cols]
            gp = g[planes]  # n x 3
            c_mat = dc * mean_var * (planes[:, None] == planes[None, :])
            b = dc * mean_var * np.eye(n_planes)[planes]
            for c in range(3):
                c_mat += np.outer(gp[:, c], gp[:, c]) * var[c] * np.exp(-dist / lens[c])
                s0 = var[c] * np.exp(-d0 / lens[c])
                b += (gp[:, c] * s0)[:, None] * g[:, c][None, :]
            c_mat += noise * mean_var * np.eye(s * s)
            w = np.linalg.solve(c_mat, b)  # n x 3
            taps[py * cols + px] = w.T
    return taps


def demosaic_interior(m, plane_of, taps, radius):
    """Method G on the interior of mosaic `m` (the border of `radius` photosites is left out)."""
    rows, cols = plane_of.shape
    s = 2 * radius + 1
    h, w = m.shape
    patches = sliding_window_view(m, (s, s))  # (h - 2R, w - 2R, s, s)
    out = np.zeros((h - 2 * radius, w - 2 * radius, taps.shape[1]))
    ys, xs = np.mgrid[radius : h - radius, radius : w - radius]
    phase = (ys % rows) * cols + (xs % cols)
    for p in range(rows * cols):
        sel = phase == p
        out[sel] = patches[sel].reshape(-1, s * s) @ taps[p].T
    return out


def mosaic(img, plane_of, mix):
    """img: 3 x H x W."""
    h, w = img.shape[1:]
    rows, cols = plane_of.shape
    plane = plane_of[np.arange(h)[:, None] % rows, np.arange(w)[None, :] % cols]
    chans = np.tensordot(mix, img, axes=(1, 0))  # N x H x W
    return np.take_along_axis(chans, plane[None], axis=0)[0]


def psnr(a, b):
    mse = np.mean((np.clip(a, 0, 1) - np.clip(b, 0, 1)) ** 2)
    return 99.0 if mse <= 0 else 10 * np.log10(1.0 / mse)


def load_crops(directory, encode):
    crops = []
    for path in sorted(glob.glob(os.path.join(directory, "*.crops"))):
        raw = open(path, "rb").read()
        n, w, h = struct.unpack("<III", raw[:12])
        data = np.frombuffer(raw[12:], dtype="<f4").reshape(n, 3, h, w).astype(np.float64)
        for c in data:
            c = np.clip(c, 0.0, 1.0)
            if encode == "srgb":
                c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)
            crops.append(c)
    return crops


def score(prior, crops, radius, border=10):
    total = []
    per = {}
    for name, (plane_of, mix) in patterns().items():
        taps = synthesize(plane_of, mix, radius, prior)
        vals = []
        for img in crops:
            # The crops are white balanced, so the gains of the balance are 1 for these mixes.
            m = mosaic(img, plane_of, mix)
            u = expand(demosaic_interior(compand(m), plane_of, taps, radius))
            out = u @ projection(mix).T
            cut = border - radius
            truth = img[:, radius:-radius, radius:-radius]
            vals.append(psnr(np.moveaxis(out, 2, 0)[:, cut:-cut, cut:-cut], truth[:, cut:-cut, cut:-cut]))
        per[name] = float(np.mean(vals))
        total.append(per[name])
    return float(np.mean(total)), per


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("crops", help="directory of .crops files from the cfa_prior_crops example")
    ap.add_argument("--radius", type=int, default=5)
    ap.add_argument("--encode", choices=["linear", "srgb"], default="linear")
    ap.add_argument("--noise", type=float, default=1e-4)
    ap.add_argument("--dc", type=float, default=1e3)
    ap.add_argument("--evaluate", action="store_true", help="only score the starting point")
    ap.add_argument("--start", default="0.3,6,10", help="chroma_ratio,luma_len,chroma_len")
    args = ap.parse_args()
    if minimize is None and not args.evaluate:
        sys.exit("scipy is needed for the fit")
    crops = load_crops(args.crops, args.encode)
    # Every other crop fits the prior, the rest are held out and only reported.
    # (The fit uses a quarter of them, cut to 128 x 128, to keep the search short.)
    fit_set, held = [c[:, 32:160, 32:160] for c in crops[0::4]], crops[1::2]
    print(f"{len(crops)} crops ({len(fit_set)} to fit, {len(held)} held out), radius {args.radius}, {args.encode}")
    start = np.array([float(v) for v in args.start.split(",")])

    def prior_of(x):
        # The search stays inside what the numbers can mean: a chrominance no more varied than the luminance,
        # correlation lengths up to 40 photosites. Beyond them the score is flat (the prior is then the
        # constant-colour-ratio limit, which `dc` already is) and Nelder-Mead drifts without end.
        c = np.minimum(np.exp(x), [1.0, 40.0, 40.0])
        return (float(c[0]), float(c[1]), float(c[2]), args.noise, args.dc)

    x0 = np.log(start)
    if not args.evaluate:

        def cost(x):
            s, _ = score(prior_of(x), fit_set, args.radius)
            print("  %.3f dB at %s" % (s, np.round(np.exp(x), 3)), flush=True)
            return -s

        res = minimize(cost, x0, method="Nelder-Mead", options={"xatol": 0.02, "fatol": 0.002, "maxiter": 80})
        x0 = res.x
    prior = prior_of(x0)
    s_fit, per_fit = score(prior, fit_set, args.radius)
    s_held, per_held = score(prior, held, args.radius)
    print("fit      ", round(s_fit, 3), {k: round(v, 2) for k, v in per_fit.items()})
    print("held out ", round(s_held, 3), {k: round(v, 2) for k, v in per_held.items()})
    print(
        "Prior { chroma_ratio: %.4f, luma_len: %.3f, chroma_len: %.3f, noise: %g, dc: %g }" % prior
    )


if __name__ == "__main__":
    main()
