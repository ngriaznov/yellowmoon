"""Evaluation of the sensor map, as published in ``research/alexa-ssf/out/sony_profiles.csv``.

"Own" and "A7R IV" numbers of ``docs/03`` and ``docs/13`` ("Camera profiles"): the ΔE00 between
the ALEXA rendering of a scene and the rendering of the same scene from a Sony body through a
per-light 3x3, median / p95 over 138 colours (CIE 99 CES, ColorChecker (Ohta) 24, NIST CQS
VS 15) under 9 lights. The 3x3 is fitted at the test light itself on the 190 training
reflectances, with the body's own curves ("own") or the A7R IV curves (stand-in).

The fit here is the **research objective** (``fit.fit_map_weighted_rgb``, weights ``Y^(-2/3)``), not the
shipped Lab-optimal one (``fit.fit_map_lab``, decision 2026-10-12): this module exists to reproduce the
published ``sony_profiles.csv``, which was produced with the research objective.

Both images go through ARRI's matrix at the light's CCT (``ssf_core.interpolate_matrix``).

    python3 -m training.sensor_map.evaluate           # reproduces research/alexa-ssf/out/sony_profiles.csv

Also holds the pieces the gate reuses: :func:`render_error_with_matrix`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from training.alexa import ssf_core as s
from training.common import paths
from training.sensor_map import fit, fujifilm

REF_CAMERA = "Sony ILCE-7RM4"
RESEARCH_CSV = paths.REPO_ROOT / "research" / "alexa-ssf" / "out" / "sony_profiles.csv"


@dataclass(frozen=True)
class EvalContext:
    """Everything the evaluation needs besides the cameras."""

    alexa: np.ndarray          # S_A (81, 3)
    arri_ccts: np.ndarray      # (17,)
    arri_mats: np.ndarray      # (17, 3, 3) native -> AP0
    r_train: np.ndarray        # (81, 190)
    r_test: np.ndarray         # (81, 138): CES 99 + ColorChecker 24 + NIST CQS VS 15
    r_ces: np.ndarray          # (81, 99)
    illums: dict[str, np.ndarray]  # the 9 research test lights


@lru_cache(maxsize=1)
def context() -> EvalContext:
    paths.require_sources()
    sets = s.test_reflectances()
    ccts, mats = s.load_arri_matrices()
    return EvalContext(
        alexa=fit.alexa_curves(),
        arri_ccts=ccts,
        arri_mats=mats,
        r_train=fit.training_reflectances(),
        r_test=np.concatenate([v for v in sets.values()], axis=1),
        r_ces=sets["CIE 2017 CES (99)"],
        illums=s.test_illuminants(),
    )


def render_error_with_matrix(
    S_true: np.ndarray,
    M: np.ndarray,
    E: np.ndarray,
    cct_k: float,
    R: np.ndarray,
    ctx: EvalContext,
) -> np.ndarray:
    """ΔE00 per reflectance between the ALEXA rendering and the Sony rendering through ``M``.

    ALEXA: ``S_A`` white-balanced RGB of ``R`` under ``E``. Sony: ``S_true`` white-balanced RGB
    mapped by ``M``. Both are taken through ARRI's matrix at ``cct_k`` to AP0, then to Lab
    with the ACES white (``ssf_core.ap0_to_Lab``).
    """
    M_arri = s.interpolate_matrix(ctx.arri_ccts, ctx.arri_mats, cct_k)
    target = s.ap0_to_Lab(s.camera_rgb_wb(ctx.alexa, E, R) @ M_arri.T)
    mapped = s.camera_rgb_wb(S_true, E, R) @ M.T
    return s.delta_E00(s.ap0_to_Lab(mapped @ M_arri.T), target)


def map_error(S_true: np.ndarray, S_fit: np.ndarray, ctx: EvalContext) -> dict[str, np.ndarray]:
    """``sony_profiles.map_error``: per light, X's RGB through a map fitted on ``S_fit`` at that light.

    Uses the research objective (weighted RGB least squares), whatever the shipped objective is.
    """
    res = {}
    for name, E in ctx.illums.items():
        M = fit.fit_map_weighted_rgb(S_fit, ctx.alexa, E, ctx.r_train)  # research objective, see module doc
        res[name] = render_error_with_matrix(S_true, M, E, s.illuminant_cct(E), ctx.r_test, ctx)
    return res


def summary(res: dict[str, np.ndarray]) -> tuple[float, float, str, float]:
    """(median, p95) over all lights and colours, and the light with the worst median."""
    allv = np.concatenate(list(res.values()))
    worst = max(res, key=lambda k: np.median(res[k]))
    return float(np.median(allv)), float(np.percentile(allv, 95)), worst, float(np.median(res[worst]))


def sony_profiles_rows(ctx: EvalContext | None = None) -> list[dict]:
    """The rows of ``sony_profiles.csv`` (without the estimated-curve columns), 11 Sony bodies."""
    ctx = context() if ctx is None else ctx
    cams = s.load_cameras()
    sony = sorted(k for k in cams if k.startswith("Sony ") and k in fit.sony_curves())
    rows = []
    for name in sony:
        S = cams[name]
        own = summary(map_error(S, S, ctx))
        ref = summary(map_error(S, cams[REF_CAMERA], ctx))
        rows.append({
            "camera": name,
            "rfse_vs_7RM4_%": round(s.rfse(cams[REF_CAMERA], S, band=(400, 700)), 2),
            "own_median": round(own[0], 3), "own_p95": round(own[1], 3),
            "7RM4_median": round(ref[0], 3), "7RM4_p95": round(ref[1], 3),
            "7RM4_worst_light": ref[2], "7RM4_worst_median": round(ref[3], 3),
        })
    return rows


#: ``docs/39`` section 3, "What it costs": CIEDE2000 median / p95 / max. "borrowed" is the range over the
#: six pairs of the three measured bodies.
FUJIFILM_PUBLISHED = {
    "own": (0.57, 2.01, 3.97),
    "borrowed_low": (0.63, 1.89, 3.56),
    "borrowed_high": (0.88, 2.37, 4.32),
    "a7r_iv": (1.61, 3.86, 6.10),
}
FUJIFILM_TOL = 0.05


def pooled(results: list[dict[str, np.ndarray]]) -> tuple[float, float, float]:
    """(median, p95, max) over every colour of every light of every result."""
    v = np.concatenate([e for res in results for e in res.values()])
    return float(np.median(v)), float(np.percentile(v, 95)), float(v.max())


def fujifilm_rows(ctx: EvalContext | None = None) -> dict[str, tuple[float, float, float]]:
    """The table of ``docs/39`` section 3 from the shipped curve files (RF-G4)."""
    ctx = context() if ctx is None else ctx
    curves = fujifilm.curves()
    ref = s.load_cameras()[REF_CAMERA]
    names = list(curves)
    rows = {
        "own": pooled([map_error(curves[n], curves[n], ctx) for n in names]),
        "a7r_iv": pooled([map_error(curves[n], ref, ctx) for n in names]),
    }
    for lender in names:
        for body in names:
            if body != lender:
                rows[f"{body} with {lender}"] = pooled([map_error(curves[body], curves[lender], ctx)])
    pairs = [v for k, v in rows.items() if " with " in k]
    rows["borrowed_low"] = tuple(min(v[i] for v in pairs) for i in range(3))
    rows["borrowed_high"] = tuple(max(v[i] for v in pairs) for i in range(3))
    return rows


def check_fujifilm(rows: dict) -> float:
    """The largest difference to the published table."""
    return max(abs(rows[k][i] - v[i]) for k, v in FUJIFILM_PUBLISHED.items() for i in range(3))


NUMERIC = ("rfse_vs_7RM4_%", "own_median", "own_p95", "7RM4_median", "7RM4_p95", "7RM4_worst_median")


def compare_rows(rows: list[dict], research_csv: Path = RESEARCH_CSV) -> dict:
    """Differences against the published CSV: per column the largest absolute difference."""
    with open(research_csv, newline="") as fh:
        ref = {r["camera"]: r for r in csv.DictReader(fh)}
    out = {"max_abs_diff": {c: 0.0 for c in NUMERIC}, "worst_light_mismatches": [], "cameras": len(rows)}
    for row in rows:
        r = ref[row["camera"]]
        for c in NUMERIC:
            out["max_abs_diff"][c] = max(out["max_abs_diff"][c], abs(float(r[c]) - row[c]))
        if r["7RM4_worst_light"] != row["7RM4_worst_light"]:
            out["worst_light_mismatches"].append((row["camera"], r["7RM4_worst_light"], row["7RM4_worst_light"]))
    return out


def update_research(rows: list[dict], research_csv: Path = RESEARCH_CSV) -> None:
    """Write ``rows`` into the published CSV when the ALEXA target changes (owner decision 2026-10-25).

    The columns this module computes are replaced; the ``est_*`` columns (the estimator applied to each
    Sony body's own matrices, which does not involve the ALEXA target) are kept as they are.
    """
    with open(research_csv, newline="") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        old = {r["camera"]: r for r in reader}
    new = {r["camera"]: r for r in rows}
    if old.keys() != new.keys():
        raise SystemExit(f"{research_csv} and the evaluation list different cameras")
    with open(research_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for cam, row in old.items():
            w.writerow({**row, **{k: new[cam][k] for k in new[cam]}})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=paths.OUT / "sensor_map" / "sony_profiles.csv")
    ap.add_argument("--tol", type=float, default=0.02, help="allowed |difference| (docs/13: 0.02)")
    ap.add_argument("--update-research", action="store_true",
                    help="rewrite research/alexa-ssf/out/sony_profiles.csv with these numbers (after the ALEXA target "
                         "changed); its est_* columns are kept")
    args = ap.parse_args(argv)

    rows = sony_profiles_rows()
    if args.update_research:
        update_research(rows)
        print("updated", RESEARCH_CSV)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'camera':<18} {'own med/p95':>14} {'A7R IV med/p95':>16}")
    for r in rows:
        print(f"{r['camera']:<18} {r['own_median']:>6.3f}/{r['own_p95']:<7.3f} {r['7RM4_median']:>7.3f}/{r['7RM4_p95']:<7.3f}")
    cmp = compare_rows(rows)
    print("max |ours - research sony_profiles.csv| per column:")
    print(json.dumps(cmp["max_abs_diff"], indent=1))
    if cmp["worst_light_mismatches"]:
        print("worst-light mismatches:", cmp["worst_light_mismatches"])
    ok = max(cmp["max_abs_diff"].values()) <= args.tol and not cmp["worst_light_mismatches"]
    print("wrote", args.out)
    print("PASS" if ok else "FAIL", f"(tolerance {args.tol})")

    fuji = fujifilm_rows()
    print("\nFujifilm (docs/39 section 3), median / p95 / max")
    for name, v in fuji.items():
        print(f"  {name:<22} {v[0]:5.3f} / {v[1]:5.3f} / {v[2]:5.3f}")
    worst = check_fujifilm(fuji)
    ok_fuji = worst <= FUJIFILM_TOL
    print(f"max |difference| to docs/39: {worst:.3f}", "PASS" if ok_fuji else "FAIL", f"(tolerance {FUJIFILM_TOL})")
    return 0 if ok and ok_fuji else 1


if __name__ == "__main__":
    sys.exit(main())
