"""Three colour routes for a camera that is not in the registry, scored against the cinema sensor.

Research for ``research/dng-colour-routes-2026-12-16.md`` and ``docs/38-dng-input.md``. Nothing here
feeds a shipped profile, and nothing here holds third-party numbers: the bodies' published DNG colour
matrices are read at run time from a JSON file given with ``--matrices``.

For every body of rawtoaces-data (the curves of ``tools/fetch/spectral.sh``) that has matrices, the
ALEXA rendering of 138 colours under 9 lights (the measure of ``docs/03`` "Why measured profiles
matter", ``training.sensor_map.evaluate``) is compared with the rendering of that body through:

``own``    the body's own curves, a per-light 3x3 fitted at the light (the best case).
``A``      the A7R IV's map, as the research of ``research/canon-nikon-curves-2026-10-19.md`` scores it:
           the white is taken as known, so only the spectral difference counts. Reproduces that research.
``A_ws``   the same with the white scale of ``docs/03`` (the stand-in's white put on the profile's
           D65 white): the light's Kelvin is read from the scaled white on the profile's locus, so a
           body whose white moves differently from the A7R IV's between lights reads the wrong Kelvin;
           the sensor map and ARRI's matrix follow that Kelvin.
``B``      the profile of the measured Sony body whose D65 matrix is nearest (rows normalised to sum 1,
           largest coefficient difference: the sibling check of ``docs/03``), white taken as known;
           ``B_ws`` with the white scale. A Sony body is left out of its own choice.
``C``      the matrix route of ``docs/38``: camera RGB to XYZ by ColorMatrix1/2 interpolated by the
           white's CCT (DNG specification chapter 6, no ForwardMatrix), the scene white adapted to the
           ACES white (CAT02, as ``ssf_core.target_XYZ``). The XYZ to AWG4 and AWG4 to AP0 matrices
           cancel in this comparison: both ends are the same linear gamut.
``C_fm``   (only for a body whose record carries ``fm1``/``fm2``) the ForwardMatrix path of the same chapter.
``C_opt``  route C with the matrices the curves themselves would give (least squares at A and D65): the
           most a matrix route can do on these curves, with no mismatch between curves and matrices.
``C_plus`` route C followed by one fixed white-preserving 3x3 per light, fitted on the 190 training
           colours between ideal XYZ and the ALEXA estimate. It uses no camera data. Not decided.
``X``      the exact colorimetry of the scene (no camera): how far the ALEXA estimate itself is from it.

    python3 -m training.other_makes.dng_routes --matrices /path/dng_matrices.json --out /path/out

``dng_matrices.json``: ``{"Canon EOS R5": {"cm1": [9 numbers, illuminant A], "cm2": [9 numbers, D65]}, ...}``
keyed by the rawtoaces-data ``"<manufacturer> <model>"``. ``YM_TESTDATA`` points at the fetched sources.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import colour
from scipy.optimize import least_squares

from training.alexa import ssf_core as s
from training.common import paths
from training.sensor_map import evaluate as ev
from training.sensor_map import fit

REF_PROFILE = ev.REF_CAMERA            # "Sony ILCE-7RM4"
T_A, T_D65 = 2856.0, 6504.0            # DNG calibration illuminants 17 (A) and 21 (D65), kelvin
LOCUS_LIGHTS = {"Tungsten (A)", "Studio tungsten (ISO 7589)", "D55", "D65"}  # blackbody / daylight class
SKIP_MAKES = ("ARRI", "Arashi Vision")  # not stills cameras of the question
ROUTES = ("own", "A", "A_ws", "B", "B_ws", "C", "C_plus", "X")
EXTRA = ("A_lit", "C_curve", "C_plus_curve", "C_opt", "C_fm")
HERE = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------
def load_curves() -> dict[str, np.ndarray]:
    """Every curve file but ARRI's, in the published scale (clipped at 0), keyed ``"Make Model"``."""
    out = {}
    for path in sorted(paths.CAMERA_CURVES_DIR.glob("*_380_780_5.json")):
        hdr = json.loads(path.read_text())["header"]
        if hdr["manufacturer"] in SKIP_MAKES:
            continue
        out[f"{hdr['manufacturer']} {hdr['model']}"] = fit.load_curves_raw(path)
    return out


def has_raw_scale(S_raw: np.ndarray) -> bool:
    """False for a file whose three channels all peak at 1: its raw channel balance is lost."""
    return not bool(np.allclose(S_raw.max(axis=0), 1.0))


def norm(S_raw: np.ndarray) -> np.ndarray:
    """Peak-normalised curves, as ``ssf_core.load_cameras`` (right wherever the white is divided out)."""
    return S_raw / S_raw.max(axis=0, keepdims=True)


def make_of(name: str) -> str:
    return name.split(" ", 1)[0]


# ----------------------------------------------------------------------------
# The camera locus and the Kelvin read from a white (docs/02 "Camera RGB <-> CCT and Duv")
# ----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def locus_lights() -> tuple[np.ndarray, np.ndarray]:
    """Kelvins and SPDs of the locus: blackbody 1500-3990 K, CIE daylight 4000-25000 K, every 10 K."""
    ts = np.concatenate([np.arange(1500.0, 4000.0, 10.0), np.arange(4000.0, 25001.0, 10.0)])
    return ts, np.stack([s.illuminant(float(t), "rta") for t in ts])


def locus(S_raw: np.ndarray) -> np.ndarray:
    """Log-chroma ``(ln R/G, ln B/G)`` of the camera white along the locus, ``(n, 2)``."""
    _, spd = locus_lights()
    w = spd @ S_raw
    return np.stack([np.log(w[:, 0] / w[:, 1]), np.log(w[:, 2] / w[:, 1])], axis=1)


def kelvin_of(loc: np.ndarray, white: np.ndarray) -> float:
    """CCT of a camera white (green 1) by the nearest point on the polyline of ``loc``."""
    ts, _ = locus_lights()
    p = np.log([white[0] / white[1], white[2] / white[1]])
    a, ab = loc[:-1], loc[1:] - loc[:-1]
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-30), 0.0, 1.0)
    d = ((a + t[:, None] * ab - p) ** 2).sum(1)
    i = int(np.argmin(d))
    return float(ts[i] + t[i] * (ts[i + 1] - ts[i]))


def white_of(S_raw: np.ndarray, E: np.ndarray) -> np.ndarray:
    w = E @ S_raw
    return w / w[1]


# ----------------------------------------------------------------------------
# The reference and the research routes
# ----------------------------------------------------------------------------
class Harness:
    def __init__(self) -> None:
        paths.require_sources()
        self.ctx = ev.context()
        self.lights = dict(self.ctx.illums)
        self.cct = {k: s.illuminant_cct(E) for k, E in self.lights.items()}
        self.R = self.ctx.r_test
        self.d65 = s.named_illuminant("D65")
        self.xyz_d65 = (s.CMF.T @ self.d65) / (s.CMF[:, 1] @ self.d65)
        self.cat = "CAT02"                # the adaptation of ``s.target_XYZ``; ``"Bradford"`` is a sensitivity
        self._maps: dict = {}
        self._plus: dict = {}

    def map_at(self, S_norm: np.ndarray, key: str, E: np.ndarray) -> np.ndarray:
        """Research map (``fit_map_weighted_rgb``, the objective of ``evaluate.map_error``)."""
        k = (key, hash(E.tobytes()))
        if k not in self._maps:
            self._maps[k] = fit.fit_map_weighted_rgb(S_norm, self.ctx.alexa, E, self.ctx.r_train)
        return self._maps[k]

    def arri(self, cct: float) -> np.ndarray:
        return s.interpolate_matrix(self.ctx.arri_ccts, self.ctx.arri_mats, cct)

    def target_lab(self, E: np.ndarray, cct: float) -> np.ndarray:
        return s.ap0_to_Lab(s.camera_rgb_wb(self.ctx.alexa, E, self.R) @ self.arri(cct).T)

    def de_map(self, S_norm, M, E, cct_light, cct_used) -> np.ndarray:
        """ΔE00 of the body through ``M`` and ARRI's matrix at ``cct_used`` against the ALEXA at ``cct_light``."""
        mapped = s.camera_rgb_wb(S_norm, E, self.R) @ M.T
        return s.delta_E00(s.ap0_to_Lab(mapped @ self.arri(cct_used).T), self.target_lab(E, cct_light))

    # -- the stand-in routes ---------------------------------------------------
    def standin(self, body: str, S_raw: dict, profile: str, with_white_scale: bool, d65_white=None) -> np.ndarray:
        """``(9, 138)`` ΔE00 of ``body`` rendered through ``profile``'s maps.

        Without the white scale the light is taken as known (the research's A). With it the Kelvin comes
        from the body's white times ``scale = w_profile(D65) / w_body(D65)`` read on the profile's locus
        (``d65_white`` replaces ``w_body(D65)`` when the scale comes from a matrix instead of the curves).
        """
        Sb, Sp = S_raw[body], S_raw[profile]
        nb, npf = norm(Sb), norm(Sp)
        loc = locus(Sp) if with_white_scale else None
        if with_white_scale:
            wb65 = white_of(Sb, self.d65) if d65_white is None else d65_white
            scale = white_of(Sp, self.d65) / wb65
        out = np.empty((len(self.lights), self.R.shape[1]))
        for i, (name, E) in enumerate(self.lights.items()):
            t_true = self.cct[name]
            M = self.map_at(npf, profile, E)
            t_used = t_true
            if with_white_scale:
                t_ref = kelvin_of(loc, white_of(Sp, E))
                t_est = kelvin_of(loc, white_of(Sb, E) * scale)
                t_used = float(np.clip(1e6 / (1e6 / t_true + 1e6 / t_est - 1e6 / t_ref), 1500.0, 25000.0))
                if name in LOCUS_LIGHTS:  # the map follows the Kelvin too: a differential on the exact map
                    sur = lambda t: self.map_at(npf, f"{profile}@{round(t, 3)}", s.illuminant(float(t), "rta"))
                    M = M + sur(t_used) - sur(t_true)
            out[i] = self.de_map(nb, M, E, t_true, t_used)
        return out

    def mired_shift(self, body: str, S_raw: dict, profile: str) -> dict[str, float]:
        """Mired by which the white scale moves the Kelvin read for ``body`` under each light (positive: cooler)."""
        loc = locus(S_raw[profile])
        scale = white_of(S_raw[profile], self.d65) / white_of(S_raw[body], self.d65)
        return {
            name: 1e6 / kelvin_of(loc, white_of(S_raw[body], E) * scale) - 1e6 / kelvin_of(loc, white_of(S_raw[profile], E))
            for name, E in self.lights.items()
        }

    def own(self, body: str, S_raw: dict) -> np.ndarray:
        return self.standin(body, S_raw, body, False)

    # -- the matrix route --------------------------------------------------------
    def route_c(self, Sb: np.ndarray, cm1: np.ndarray, cm2: np.ndarray, E: np.ndarray, gain=None) -> np.ndarray:
        """Camera RGB of the patches under ``E`` to AP0 by the DNG matrices (chapter 6, ColorMatrix path).

        ``gain`` (three numbers, green 1) multiplies the raw channels: it puts the curves' D65 white where
        the matrix says it is, as a real file's raw data agrees with its own matrix.
        """
        g = np.ones(3) if gain is None else np.asarray(gain, float)
        scale = (E @ Sb)[1]
        raw = (E[:, None] * self.R).T @ Sb / scale * g      # patches in the camera's raw scale, white green = 1
        neutral = (E @ Sb) / scale * g                      # AsShotNeutral of this light
        cm, _ = interpolate_color_matrix(cm1, cm2, neutral)
        xyz_w = np.linalg.solve(cm, neutral)
        k = 1.0 / xyz_w[1]
        xyz = np.linalg.solve(cm, raw.T).T * k
        cat = colour.adaptation.matrix_chromatic_adaptation_VonKries(xyz_w * k, s.ACES_WHITE_XYZ, self.cat)
        return (xyz @ cat.T) @ s.XYZ_TO_AP0.T

    def optimal_matrix(self, Sb: np.ndarray, E: np.ndarray) -> np.ndarray:
        """The curves' own best XYZ to camera 3x3 under ``E`` (least squares on the training colours, white kept)."""
        Rt = self.ctx.r_train
        raw = (E[:, None] * Rt).T @ Sb / (E @ Sb)[1]
        xyz = ((E[:, None] * Rt).T @ s.CMF) / (s.CMF[:, 1] @ E)
        xyz = np.vstack([xyz, 10 * (s.CMF.T @ E) / (s.CMF[:, 1] @ E)])
        raw = np.vstack([raw, 10 * (E @ Sb) / (E @ Sb)[1]])
        return np.linalg.lstsq(xyz, raw, rcond=None)[0].T

    def route_c_fm(self, Sb, cm1, cm2, fm1, fm2, cc1, cc2, E, gain=None) -> np.ndarray:
        """The ForwardMatrix path of DNG chapter 6: ``XYZ_D50 = FM(T) * diag(1/white) * inv(CC) * raw``."""
        g = np.ones(3) if gain is None else np.asarray(gain, float)
        scale = (E @ Sb)[1]
        raw = (E[:, None] * self.R).T @ Sb / scale * g
        neutral = (E @ Sb) / scale * g
        _, t = interpolate_color_matrix(cm1, cm2, neutral)
        w = float(np.clip((1 / t - 1 / T_D65) / (1 / T_A - 1 / T_D65), 0.0, 1.0))
        fm, cc = w * fm1 + (1 - w) * fm2, w * cc1 + (1 - w) * cc2
        cam = np.linalg.solve(cc, raw.T)
        white = np.linalg.solve(cc, neutral)
        xyz_d50 = ((fm @ (cam / white[:, None])).T)
        xyz_w = fm @ np.ones(3)
        cat = colour.adaptation.matrix_chromatic_adaptation_VonKries(xyz_w / xyz_w[1], s.ACES_WHITE_XYZ, "CAT02")
        return (xyz_d50 @ cat.T) @ s.XYZ_TO_AP0.T

    def plus_map(self, name: str, E: np.ndarray) -> np.ndarray:
        """The fixed per-light correction ideal XYZ (AP0) to the ALEXA estimate, white preserving, Lab-fitted."""
        if name in self._plus:
            return self._plus[name]
        Rt = self.ctx.r_train
        src = s.target_XYZ(E, Rt) @ s.XYZ_TO_AP0.T
        dst = s.camera_rgb_wb(self.ctx.alexa, E, Rt) @ self.arri(self.cct[name]).T
        lab_dst = s.ap0_to_Lab(dst)

        def build(p):
            m = np.empty((3, 3))
            m[:, :2] = p.reshape(3, 2)
            m[:, 2] = 1 - m[:, 0] - m[:, 1]
            return m

        p0 = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        sol = least_squares(lambda p: (s.ap0_to_Lab(src @ build(p).T) - lab_dst).ravel(), p0, method="lm")
        self._plus[name] = build(sol.x)
        return self._plus[name]

    def matrix_routes(self, Sb: np.ndarray, cm1: np.ndarray, cm2: np.ndarray) -> dict[str, np.ndarray]:
        """``C`` and ``C_plus`` with the curves' D65 white moved onto the matrix's; ``C_curve`` and ``C_plus_curve``
        with the curves' own white (the matrix and the curves then disagree about the white); ``X``."""
        wm = cm2 @ self.xyz_d65
        gain = (wm / wm[1]) / white_of(Sb, self.d65)
        shape = (len(self.lights), self.R.shape[1])
        out = {k: np.empty(shape) for k in ("C", "C_plus", "C_curve", "C_plus_curve", "C_opt", "X")}
        opt1, opt2 = self.optimal_matrix(Sb, self.lights["Tungsten (A)"]), self.optimal_matrix(Sb, self.d65)
        for i, (name, E) in enumerate(self.lights.items()):
            tgt = self.target_lab(E, self.cct[name])
            plus = self.plus_map(name, E).T
            for suffix, g in (("", gain), ("_curve", None)):
                ap0 = self.route_c(Sb, cm1, cm2, E, g)
                out["C" + suffix][i] = s.delta_E00(s.ap0_to_Lab(ap0), tgt)
                out["C_plus" + suffix][i] = s.delta_E00(s.ap0_to_Lab(ap0 @ plus), tgt)
            out["C_opt"][i] = s.delta_E00(s.ap0_to_Lab(self.route_c(Sb, opt1, opt2, E)), tgt)
            out["X"][i] = s.delta_E00(s.XYZ_to_Lab(s.target_XYZ(E, self.R)), tgt)
        return out

    def forward_route(self, Sb, rec: dict) -> np.ndarray:
        """``C_fm`` for a body whose record carries ``fm1``, ``fm2`` (and optionally ``cc1``, ``cc2``)."""
        m = lambda k, default: np.array(rec.get(k, default), float).reshape(3, 3)
        cm1, cm2 = m("cm1", None), m("cm2", None)
        fm1, fm2 = m("fm1", None), m("fm2", None)
        cc1, cc2 = m("cc1", np.eye(3)), m("cc2", np.eye(3))
        wm = cm2 @ self.xyz_d65
        gain = (wm / wm[1]) / white_of(Sb, self.d65)
        out = np.empty((len(self.lights), self.R.shape[1]))
        for i, (name, E) in enumerate(self.lights.items()):
            ap0 = self.route_c_fm(Sb, cm1, cm2, fm1, fm2, cc1, cc2, E, gain)
            out[i] = s.delta_E00(s.ap0_to_Lab(ap0), self.target_lab(E, self.cct[name]))
        return out


def interpolate_color_matrix(cm1: np.ndarray, cm2: np.ndarray, neutral: np.ndarray) -> tuple[np.ndarray, float]:
    """DNG chapter 6: ColorMatrix interpolated in inverse CCT, the CCT found from the camera neutral.

    Start at 5000 K; take ``ColorMatrix = g * CM1 + (1 - g) * CM2`` with ``g`` the weight of
    ``1/T`` between ``1/T_D65`` and ``1/T_A`` held in 0..1; ``XYZ = inv(CM) * neutral``; read the
    CCT of that XYZ (Ohno 2013); repeat until it moves less than 0.5 K (at most 30 times).
    """
    t = 5000.0
    for _ in range(30):
        g = float(np.clip((1 / t - 1 / T_D65) / (1 / T_A - 1 / T_D65), 0.0, 1.0))
        cm = g * cm1 + (1 - g) * cm2
        xyz = np.linalg.solve(cm, neutral)
        uv = colour.UCS_to_uv(colour.XYZ_to_UCS(xyz / xyz[1]))
        t_new = float(np.clip(colour.temperature.uv_to_CCT_Ohno2013(uv)[0], 1500.0, 25000.0))
        if abs(t_new - t) < 0.5:
            t = t_new
            break
        t = t_new
    g = float(np.clip((1 / t - 1 / T_D65) / (1 / T_A - 1 / T_D65), 0.0, 1.0))
    return g * cm1 + (1 - g) * cm2, t


# ----------------------------------------------------------------------------
# Matrix distance and the choice of B
# ----------------------------------------------------------------------------
def row_normalised(m: np.ndarray) -> np.ndarray:
    return m / m.sum(axis=1, keepdims=True)


def nearest_profile(body: str, mats: dict, profiles: list[str]) -> tuple[str, float]:
    """The measured profile whose D65 matrix is closest (the sibling check's distance), the body excluded."""
    m = row_normalised(np.array(mats[body]["cm2"], float).reshape(3, 3))
    best = min(
        (p for p in profiles if p != body and p in mats),
        key=lambda p: np.abs(m - row_normalised(np.array(mats[p]["cm2"], float).reshape(3, 3))).max(),
    )
    return best, float(np.abs(m - row_normalised(np.array(mats[best]["cm2"], float).reshape(3, 3))).max())


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def stats(de: np.ndarray) -> tuple[float, float, float]:
    return float(np.median(de)), float(np.percentile(de, 95)), float(np.max(de))


def run(mats: dict, out: Path | None) -> dict:
    h = Harness()
    S_raw = load_curves()
    sony_profiles = sorted(k for k in fit.sony_curves() if k in S_raw)
    S_prof = {k: S_raw[k] for k in sony_profiles}
    results: dict[str, dict[str, np.ndarray]] = {}
    notes: dict[str, dict] = {}
    for body in sorted(S_raw):
        if body not in mats:
            notes[body] = {"skipped": "no published DNG matrices"}
            continue
        cm1 = np.array(mats[body]["cm1"], float).reshape(3, 3)
        cm2 = np.array(mats[body]["cm2"], float).reshape(3, 3)
        raw_ok = has_raw_scale(S_raw[body])
        r = {"own": h.own(body, S_raw), "A": h.standin(body, S_raw, REF_PROFILE, False)}
        prof, dist = nearest_profile(body, mats, sony_profiles)
        r["B"] = h.standin(body, S_raw, prof, False)
        m = row_normalised(cm2)
        note = {"B_profile": prof, "B_distance": dist, "raw_scale": raw_ok,
                "A7R4_distance": float(np.abs(m - row_normalised(np.array(mats[REF_PROFILE]["cm2"], float).reshape(3, 3))).max())}
        if raw_ok:
            note["A_mired_shift"] = h.mired_shift(body, S_raw, REF_PROFILE)
            r["A_ws"] = h.standin(body, S_raw, REF_PROFILE, True)
            r["B_ws"] = h.standin(body, S_raw, prof, True)
            r.update(h.matrix_routes(S_raw[body], cm1, cm2))
            if "fm1" in mats[body]:
                r["C_fm"] = h.forward_route(S_raw[body], mats[body])
            # the white scale read literally from the matrix: its D65 white replaces the curves' (a sensitivity)
            wm = cm2 @ h.xyz_d65
            r["A_lit"] = h.standin(body, S_raw, REF_PROFILE, True, d65_white=wm / wm[1])
        else:
            r["X"] = h.matrix_routes(S_raw[body], cm1, cm2)["X"]
        results[body] = r
        notes[body] = note
        print(f"{body}: " + " ".join(f"{k}={np.median(v):.2f}" for k, v in r.items()), flush=True)
    return {"results": results, "notes": notes, "lights": list(h.lights), "sony_profiles": sony_profiles}


def group_of(body: str) -> str:
    return make_of(body)


XTRANS = {"Fujifilm X-T3", "Fujifilm X-T4"}  # 6x6 CFA: refused by the product, kept as colour data


def summary_rows(res: dict) -> list[dict]:
    """Per group and route: pooled median, p95 and max, for all lights, A (Tungsten) and D65, plus body medians."""
    lights = res["lights"]
    sel = {"all": list(range(len(lights))), "A": [lights.index("Tungsten (A)")], "D65": [lights.index("D65")]}
    groups: dict[str, list[str]] = {}
    for body in res["results"]:
        if "C" not in res["results"][body]:  # no raw scale: out of every route's comparison
            continue
        groups.setdefault(group_of(body), []).append(body)
        if group_of(body) != "Sony":
            groups.setdefault("non-Sony", []).append(body)
            if body not in XTRANS:
                groups.setdefault("non-Sony, no X-Trans", []).append(body)
        groups.setdefault("all", []).append(body)
    rows = []
    for g, bodies in groups.items():
        for light, idx in sel.items():
            for route in (*ROUTES, *EXTRA):
                de = [res["results"][b][route][idx] for b in bodies if route in res["results"][b]]
                if not de:
                    continue
                pooled = np.concatenate([d.ravel() for d in de])
                per_body = [stats(d) for d in de]
                med, p95, mx = stats(pooled)
                rows.append({
                    "group": g, "lights": light, "route": route, "bodies": len(de),
                    "median": med, "p95": p95, "max": mx,
                    "body_median_of_medians": float(np.median([p[0] for p in per_body])),
                    "body_median_of_p95": float(np.median([p[1] for p in per_body])),
                    "body_max_p95": float(max(p[1] for p in per_body)),
                })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print("wrote", path)


def body_rows(res: dict) -> list[dict]:
    lights = res["lights"]
    rows = []
    for body, routes in res["results"].items():
        for route, de in routes.items():
            med, p95, mx = stats(de)
            row = {"body": body, "route": route, "median": med, "p95": p95, "max": mx,
                   "median_A": float(np.median(de[lights.index("Tungsten (A)")])),
                   "median_D65": float(np.median(de[lights.index("D65")]))}
            row["A7R4_matrix_distance"] = res["notes"][body]["A7R4_distance"]
            if route in ("B", "B_ws"):
                row["B_profile"] = res["notes"][body]["B_profile"]
                row["B_distance"] = res["notes"][body]["B_distance"]
            if route == "A_ws" and "A_mired_shift" in res["notes"][body]:
                sh = res["notes"][body]["A_mired_shift"]
                row["mired_shift_A"] = sh["Tungsten (A)"]
                row["mired_shift_max_abs"] = max(abs(v) for v in sh.values())
            rows.append(row)
    return rows


def light_rows(res: dict) -> list[dict]:
    """Per group, route and light: the pooled median and p95 (the per-light table)."""
    rows = []
    for g in ("Canon", "Nikon", "non-Sony", "Sony"):
        bodies = [b for b in res["results"] if "C" in res["results"][b]
                  and (group_of(b) == g or (g == "non-Sony" and group_of(b) != "Sony"))]
        for route in ROUTES:
            for i, light in enumerate(res["lights"]):
                pooled = np.concatenate([res["results"][b][route][i] for b in bodies])
                rows.append({"group": g, "route": route, "light": light, "median": float(np.median(pooled)),
                             "p95": float(np.percentile(pooled, 95))})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrices", type=Path, required=True, help="JSON of the bodies' published DNG colour matrices")
    ap.add_argument("--out", type=Path, required=True, help="directory for the CSV files")
    args = ap.parse_args(argv)
    mats = json.loads(args.matrices.read_text())
    res = run(mats, args.out)
    write_csv(args.out / "by_body.csv", body_rows(res))
    write_csv(args.out / "summary.csv", summary_rows(res))
    write_csv(args.out / "by_light.csv", light_rows(res))
    np.savez_compressed(args.out / "de00.npz", **{f"{b}|{r}": v for b, rr in res["results"].items() for r, v in rr.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
