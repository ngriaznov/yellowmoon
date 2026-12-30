"""Study of the as-shot prior's shape (RF-09): today's round Gaussian against one that is narrow across the light locus
and wide along it. Nothing here changes a model or the app.

Real photos: the file ``eval_cubepp_camera --dump`` writes on the Cube++ record (Canon cameras' automatic white
balances, CC BY 4.0; the file is not in the repository). The two sigmas are chosen on the TRAIN split and judged on the
TEST split. The direction of the elongated prior is the tangent of the profile's own light locus at the point nearest to
the camera's white, which is all the app knows.

    python3 -m training.illum.prior_study --dump fusion.npz --choose
    python3 -m training.illum.prior_study --dump fusion.npz --sigma 0.1,0.02
    python3 -m training.illum.prior_study --synthetic 3000 --sigma 0.1,0.02 \\
        --models training/illum/candidates/fujifilm-x-t3.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from training.illum import baselines as bl
from training.illum import dataset as dsm
from training.illum import evaluate as ev
from training.illum import model as md

SIGMAS_ALONG = (0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.50, 1.00)
SIGMAS_ACROSS = (0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050, 0.070, 0.100)
#: An image counts as better or worse than another estimate beyond this many degrees.
MARGIN_DEG = 0.5


def tangents(locus_uv: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Unit tangents of the locus at the points nearest to ``uv (n, 2)``."""
    i = np.argmin(((uv[:, None, :] - locus_uv[None]) ** 2).sum(-1), axis=1)
    t = locus_uv[np.clip(i - 1, 0, len(locus_uv) - 1)] - locus_uv[np.clip(i + 1, 0, len(locus_uv) - 1)]
    return t / np.linalg.norm(t, axis=1, keepdims=True)


def prior_precision(tangent: np.ndarray, sigma_along: float, sigma_across: float) -> np.ndarray:
    """``(n, 2, 2)`` inverse covariance of a Gaussian with these sigmas along and across ``tangent (n, 2)``."""
    tt = tangent[:, :, None] * tangent[:, None, :]
    return tt / sigma_along**2 + (np.eye(2) - tt) / sigma_across**2


def fuse(mu_obs: np.ndarray, cov_obs: np.ndarray, as_shot: np.ndarray, tangent: np.ndarray, sigma_along: float,
         sigma_across: float) -> np.ndarray:
    """The posterior mean of the histogram's Gaussian times the as-shot prior. Rows without an as-shot value (NaN) keep
    ``mu_obs``. With equal sigmas this is :meth:`model.IllumModel.fuse`."""
    has = ~np.isnan(as_shot[:, 0])
    a = np.where(has[:, None], as_shot, 0.0)
    lam = np.linalg.inv(cov_obs)
    wp = prior_precision(np.where(has[:, None], tangent, np.array([1.0, 0.0])), sigma_along, sigma_across)
    rhs = np.einsum("nij,nj->ni", lam, mu_obs) + np.einsum("nij,nj->ni", wp, a)
    post = np.linalg.solve(lam + wp, rhs[..., None])[..., 0]
    return np.where(has[:, None], post, mu_obs)


# ---- the real photos ----------------------------------------------------------------------------------------------
class Dump:
    """The arrays of one split of the dump, and each profile's locus and tangents at the camera's white."""

    def __init__(self, path: Path, split: str):
        z = np.load(path, allow_pickle=False)
        sel = z["split"] == split
        self.profiles = [str(p) for p in z["profiles"]]
        self.image = z["image"][sel]
        for k in ("mu_obs", "cov_obs", "camera", "truth"):
            setattr(self, k, z[k][sel])
        self.labels = {k[6:]: z[k][sel] for k in z.files if k.startswith("label_")}
        self.locus = [ev.light_locus(p) for p in self.profiles]
        self.tangent = [tangents(self.locus[i], self.camera[:, i]) for i in range(len(self.profiles))]

    def estimate(self, i: int, sigma: tuple[float, float]) -> np.ndarray:
        return fuse(self.mu_obs[:, i], self.cov_obs[:, i], self.camera[:, i], self.tangent[i], *sigma)

    def angle(self, i: int, uv: np.ndarray) -> np.ndarray:
        return bl.angular_error_uv_deg(uv, self.truth[:, i])


def grid(d: Dump, sel: np.ndarray) -> np.ndarray:
    """``(profiles, along, across)`` median angular errors over the images ``sel``."""
    out = np.empty((len(d.profiles), len(SIGMAS_ALONG), len(SIGMAS_ACROSS)))
    for i in range(len(d.profiles)):
        for a, sa in enumerate(SIGMAS_ALONG):
            for c, sc in enumerate(SIGMAS_ACROSS):
                out[i, a, c] = np.median(d.angle(i, d.estimate(i, (sa, sc)))[sel])
    return out


def choose(d: Dump) -> None:
    """The grid on the train split: pooled over the profiles, its optimum per group and per profile."""
    groups = {"all": np.ones(len(d.image), bool), "indoor": d.labels["place"] == "indoor",
              "outdoor": d.labels["place"] == "outdoor"}
    for name, sel in groups.items():
        g = grid(d, sel)
        pooled = g.mean(axis=0)
        a, c = np.unravel_index(pooled.argmin(), pooled.shape)
        print(f"\n== train {name} (n={int(sel.sum())}): median degrees, mean of the {len(d.profiles)} profiles' medians")
        print("along \\ across " + " ".join(f"{s:6.3f}" for s in SIGMAS_ACROSS))
        for k, sa in enumerate(SIGMAS_ALONG):
            print(f"{sa:14.2f} " + " ".join(f"{v:6.3f}" for v in pooled[k]))
        print(f"optimum: along {SIGMAS_ALONG[a]}, across {SIGMAS_ACROSS[c]}: {pooled[a, c]:.3f}")
        if name == "all":
            for i, p in enumerate(d.profiles):
                pa, pc = np.unravel_index(g[i].argmin(), g[i].shape)
                print(f"  {p}: along {SIGMAS_ALONG[pa]}, across {SIGMAS_ACROSS[pc]}: {g[i, pa, pc]:.3f}")


def spread(v: np.ndarray) -> float:
    """1.4826 median absolute deviation."""
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def row(d: Dump, i: int, uv: np.ndarray, sel: np.ndarray, others: dict[str, np.ndarray]) -> str:
    angle = d.angle(i, uv)[sel]
    along, across, _ = ev.along_across(d.locus[i], d.truth[sel, i], uv[sel])
    vs = ""
    for name, o in others.items():
        ref = d.angle(i, o)[sel]
        vs += f"  vs {name}: {int((angle < ref - MARGIN_DEG).sum())}/{int((angle > ref + MARGIN_DEG).sum())}"
    return (f"{np.median(angle):5.2f} {np.percentile(angle, 90):6.2f}  along {100 * np.median(along):+6.1f} "
            f"± {100 * spread(along):5.1f}  across {100 * np.median(across):+5.1f} ± {100 * spread(across):4.1f}{vs}")


def judge(d: Dump, sigma: tuple[float, float]) -> None:
    """The test split with the chosen sigmas, against today's prior, the camera alone and the histogram alone."""
    today = (md.PRIOR_SIGMA, md.PRIOR_SIGMA)
    worse_count = np.zeros(len(d.image), dtype=int)
    print("median and p90 in degrees; along and across: median ± robust sigma, x100; vs: better/worse by > 0.5 deg")
    for i, p in enumerate(d.profiles):
        v = {"camera": d.camera[:, i], "today": d.estimate(i, today), "elongated": d.estimate(i, sigma),
             "hist": d.mu_obs[:, i]}
        worse_count += d.angle(i, v["elongated"]) > d.angle(i, v["today"]) + 1.0
        for group in ("indoor", "outdoor", "all"):
            sel = np.ones(len(d.image), bool) if group == "all" else d.labels["place"] == group
            print(f"\n{p} {group} n={int(sel.sum())}")
            for name, uv in v.items():
                others = {}
                if name in ("today", "elongated", "hist"):
                    others["camera"] = v["camera"]
                if name == "elongated":
                    others["today"] = v["today"]
                print(f"  {name:10s} {row(d, i, uv, sel, others)}")
    worse = np.flatnonzero(worse_count > len(d.profiles) / 2)
    print(f"\nimages more than 1 degree worse than today's prior for most profiles: {len(worse)} of {len(d.image)}")
    k = d.profiles.index("fujifilm-x-t3")
    cam_al, cam_ac, _ = ev.along_across(d.locus[k], d.truth[:, k], d.camera[:, k])
    his_al, his_ac, _ = ev.along_across(d.locus[k], d.truth[:, k], d.mu_obs[:, k])
    off = ev.along_across(d.locus[k], d.truth[:, k], d.truth[:, k])[2]
    ang = {n: d.angle(k, x) for n, x in (("today", d.estimate(k, today)), ("new", d.estimate(k, sigma)))}
    print("(x-t3; errors x100) image place illumination | today -> new deg | camera along/across | hist along/across | light off locus")
    for j in worse[np.argsort(ang["today"][worse] - ang["new"][worse])]:
        print(f"  {d.image[j]} {d.labels['place'][j]} {d.labels['illumination'][j]} | {ang['today'][j]:.1f} -> "
              f"{ang['new'][j]:.1f} | {100 * cam_al[j]:+.0f}/{100 * cam_ac[j]:+.0f} | "
              f"{100 * his_al[j]:+.0f}/{100 * his_ac[j]:+.0f} | {100 * off[j]:+.0f}")
    for name, x in (("camera |across| error", np.abs(cam_ac)), ("light |off locus|", np.abs(off)),
                    ("camera |along| error", np.abs(cam_al))):
        if len(worse):
            print(f"  median {name}: these {100 * np.median(x[worse]):.1f}, all {100 * np.median(x):.1f}")
    # The camera's tail: images where its tint is far off.
    for lo in (0.05, 0.10):
        sel = np.abs(cam_ac) > lo
        if sel.any():
            print(f"camera across error > {lo}: n={int(sel.sum())}, x-t3 median degrees: camera "
                  f"{np.median(d.angle(k, d.camera[:, k])[sel]):.2f}, today {np.median(ang['today'][sel]):.2f}, new "
                  f"{np.median(ang['new'][sel]):.2f}, hist {np.median(d.angle(k, d.mu_obs[:, k])[sel]):.2f}")


# ---- the synthetic held-out scenes --------------------------------------------------------------------------------
def synthetic(model_path: Path, n: int, sigma: tuple[float, float], procs: int) -> None:
    """The 2 degree gate's test scenes with both priors, and the scenes whose as-shot value is an unrelated preset."""
    m = md.IllumModel.from_json(json.loads(model_path.read_text()))
    ds = dsm.build(m.profile_id, "test", n, m.spec, cache=False, procs=procs, verbose=False)
    out = m.estimate_from_hist(ds.hist.astype(np.float64), ds.valid_fraction, ds.as_shot_uv, ds.bv)
    locus = ev.light_locus(m.profile_id)
    a = ds.as_shot_uv
    tangent = tangents(locus, np.where(np.isnan(a), 0.0, a))
    est = {"today": out["uv"], "elongated": fuse(out["uv_obs"], out["cov_obs"], a, tangent, *sigma),
           "hist": out["uv_obs"], "as-shot": np.where(np.isnan(a), out["uv_obs"], a)}
    print(f"\n{m.profile_id}: synthetic test scenes, median / p90 degrees (gate: median <= {ev.GATE_MEDIAN_DEG})")
    for group, sel in (("all", np.ones(len(ds), bool)), ("preset as-shot", ds.as_shot_kind == "preset"),
                       ("auto good", ds.as_shot_kind == "auto_good"), ("auto bad", ds.as_shot_kind == "auto_bad")):
        cells = []
        for name, uv in est.items():
            e = bl.angular_error_uv_deg(uv[sel], ds.truth_uv[sel])
            cells.append(f"{name} {np.median(e):.2f}/{np.percentile(e, 90):.2f}")
        print(f"  {group} (n={int(sel.sum())}): " + ", ".join(cells))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", type=Path, help="fusion.npz of eval_cubepp_camera")
    ap.add_argument("--choose", action="store_true", help="the sigma grid on the train split")
    ap.add_argument("--sigma", help="along,across: judge them on the test split (and on synthetic scenes)")
    ap.add_argument("--synthetic", type=int, metavar="N", help="score N synthetic test scenes")
    ap.add_argument("--models", nargs="*", type=Path, default=[], help="model files for --synthetic")
    ap.add_argument("--procs", type=int, default=2)
    args = ap.parse_args(argv)
    sigma = tuple(float(x) for x in args.sigma.split(",")) if args.sigma else None
    if args.choose:
        if not args.dump:
            ap.error("--choose needs --dump")
        choose(Dump(args.dump, "train"))
    elif sigma and args.dump:
        judge(Dump(args.dump, "test"), sigma)
    if args.synthetic:
        if not sigma:
            ap.error("--synthetic needs --sigma")
        for p in args.models:
            synthetic(p, args.synthetic, sigma, args.procs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
