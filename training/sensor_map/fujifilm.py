"""Build and check the Fujifilm profiles (``docs/39`` section 3) with the scripts and rules of the Sony ones.

    python3 -m training.sensor_map.fujifilm            # write the three profiles and their mosaic matrices
    python3 -m training.sensor_map.fujifilm --check    # regenerate in memory, compare

``build_profiles``, ``fit``, ``lights`` and ``tables`` do the work unchanged; :func:`active` points their
three curve accessors at the Fujifilm files. They are not edited because their sources are hashed into
the provenance of the 11 Sony profiles.

Besides ``profile.json`` each profile gets ``xyz_to_camera.json``: for a set of lights, the matrix from
scene XYZ to camera values that the mosaic path needs (method G's prior and the mosaic white balance;
a DNG brings its own, ``docs/39`` section 3).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np

from training.alexa import ssf_core as s
from training.common import jsonfmt, paths
from training.sensor_map import build_profiles as bp
from training.sensor_map import fit
from training.sensor_map import lights as lt
from training.sensor_map.fujifilm_data import PROFILES

CURVES_DIR = paths.CAMERAS_DIR / "fujifilm"
EXTRA_FIT_SOURCES = ("training/sensor_map/fujifilm.py", "training/sensor_map/fujifilm_data.py")

#: The lights of the mosaic matrices: mired 40 (25000 K) to 500 (2000 K).
MIRED_START, MIRED_STEP, MIRED_STOP = 40, 20, 500
MATRIX_DECIMALS = 9
MATRIX_NOTE = (
    "XYZ (CIE 1931, Y of the light's white = 1) to camera values (white's green = 1), rows red, green, blue: "
    "least squares over the 190 training reflectances under the light with the white held exact; "
    "blackbody below 4000 K, CIE D series from 4000 K; linear in mired between the entries"
)


def curves_raw() -> dict[str, np.ndarray]:
    """``{"Fujifilm X-T3": (81, 3)}`` in the published raw scale (``fit.load_curves_raw``)."""
    return {p.curves_name: fit.load_curves_raw(CURVES_DIR / p.curves_file) for p in PROFILES}


def curves() -> dict[str, np.ndarray]:
    """The same peak-normalised per channel, as ``ssf_core.load_cameras`` does for the maps."""
    return {name: c / c.max(axis=0, keepdims=True) for name, c in curves_raw().items()}


@contextlib.contextmanager
def active():
    """Point ``build_profiles`` at the Fujifilm curves for the duration of the block."""
    saved = (fit.sony_curves, fit.sony_curves_raw, paths.SONY_CURVES_DIR, bp.FIT_SOURCES)
    normalised, raw = curves(), curves_raw()
    fit.sony_curves, fit.sony_curves_raw = (lambda: normalised), (lambda: raw)
    paths.SONY_CURVES_DIR = CURVES_DIR
    bp.FIT_SOURCES = (*saved[3], *EXTRA_FIT_SOURCES)
    try:
        yield
    finally:
        fit.sony_curves, fit.sony_curves_raw, paths.SONY_CURVES_DIR, bp.FIT_SOURCES = saved


def light_spd(mired: float) -> np.ndarray:
    """The locus light at ``mired``: blackbody below 4000 K, CIE D series from 4000 K."""
    cct_k = 1e6 / mired
    return lt.blackbody_spd(cct_k) if cct_k < 4000.0 else lt.daylight_spd(cct_k)


def xyz_to_camera(S: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Least squares ``M . xyz = camera`` over the training reflectances, ``M . xyz_white = camera_white``.

    The white is a constraint (Lagrange multipliers), so no weight has to be chosen.
    """
    R = fit.training_reflectances()
    norm = s.CMF[:, 1] @ E
    X = (E[:, None] * R).T @ s.CMF / norm                 # (190, 3)
    C = (E[:, None] * R).T @ S / (E @ S)[1]               # (190, 3)
    x_w, c_w = s.CMF.T @ E / norm, S.T @ E / (E @ S)[1]
    kkt = np.zeros((4, 4))
    kkt[:3, :3], kkt[:3, 3], kkt[3, :3] = X.T @ X, x_w, x_w
    M = np.empty((3, 3))
    for row in range(3):
        M[row] = np.linalg.solve(kkt, np.append(X.T @ C[:, row], c_w[row]))[:3]
    return M


def matrices(prof) -> dict:
    S = curves_raw()[prof.curves_name]
    mireds = range(MIRED_START, MIRED_STOP + 1, MIRED_STEP)
    return {
        "profile": prof.id,
        "version": bp.PROFILE_VERSION,
        "note": MATRIX_NOTE,
        "curves_sha256": bp.sha256_file(CURVES_DIR / prof.curves_file),
        "start_mired": MIRED_START,
        "step_mired": MIRED_STEP,
        "matrices": [
            [[round(float(v), MATRIX_DECIMALS) for v in row] for row in xyz_to_camera(S, light_spd(m))]
            for m in mireds
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--git-sha", default=None, help="commit to stamp (default: git rev-parse HEAD)")
    ap.add_argument("--check", action="store_true", help="regenerate in memory and compare with the files")
    args = ap.parse_args(argv)
    paths.require_sources()
    sha = args.git_sha or paths.git_head_sha()

    bad = 0
    with active():
        for prof in PROFILES:
            built = [(bp.profile_path(prof), bp.build_profile(prof, sha)),
                     (bp.profile_path(prof).with_name("xyz_to_camera.json"), matrices(prof))]
            for path, doc in built:
                name = path.relative_to(paths.REPO_ROOT)
                text = bp.render(doc)
                if args.check:
                    same = False
                    if path.exists():
                        on_disk, fresh = json.loads(path.read_text()), json.loads(text)
                        if "provenance" in fresh:
                            on_disk, fresh = bp._strip_sha(on_disk), bp._strip_sha(fresh)
                        same = bp._close(on_disk, fresh)
                    print(f"{name}: {'up to date' if same else 'DIFFERS'}")
                    bad += 0 if same else 1
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(text)
                    print(f"wrote {name} ({len(text) / 1024:.0f} kB)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
