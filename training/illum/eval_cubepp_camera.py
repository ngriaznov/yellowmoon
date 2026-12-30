"""Does the illuminant estimator beat the camera's own white balance on real photos?

The full Cube++ record holds what each camera estimated itself (``auxiliary/extra/cam_estimation.csv``, from EXIF) and
all EXIF tags per image (``auxiliary/extra/exif/<image>.json``); SimpleCube++ has the same image ids. This script joins
them with the measured grey and scores, per profile:

* ``camera``: the camera's automatic white balance alone,
* ``model``: the shipped estimator with that white as its as-shot value,
* ``model_bv``: the same with the brightness value from the EXIF ``LightValue``,
* ``hist``: the estimator from the histograms alone,

in degrees and signed along and across the light locus (:func:`training.illum.evaluate.along_across`), for all images
and by the dataset's labels and by how far the measured light is off the locus. It also prints the distribution of the
camera's error next to the one the training scenes assume (:func:`training.illum.scenes.as_shot_uv`).

Images whose white balance was not automatic are left out. ``RedBalance`` is read as the gain WB_R / WB_G, so the
camera's white in raw RGB is ``(1 / RedBalance, 1, 1 / BlueBalance)``; this is checked against
``WB_RGGBLevelsAsShot`` of every image and the run stops if it does not hold. The white goes into the profile's camera
RGB with the same 3 x 3 as the measured grey.

Nothing here enters the Cube++ gate. These are Canon cameras' automatic white balances: Sony's and Fujifilm's may be
better or worse.

    python3 -m training.illum.eval_cubepp_camera --markup testdata/cubepp/markup \
        --split test=testdata/cubepp/SimpleCube++/test --split train=testdata/cubepp/SimpleCube++/train \
        --properties test=.../test_properties.csv --properties train=.../train_properties.csv \
        --models data/models/illum --models training/illum/candidates --out testdata/out/cubepp/camera/results.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from training.illum import baselines as bl
from training.illum import eval_cubepp as cpp
from training.illum import evaluate as ev
from training.illum import features as ft
from training.illum import model as md
from training.illum import scenes as sc
from training.illum import spectra as sp

VARIANTS = ("camera", "model", "model_bv", "hist")
#: A picture is counted as better or worse than the camera's white beyond this many degrees.
MARGIN_DEG = 0.5
#: Bins of the measured light's distance across the locus, in (ln G/R, ln G/B); positive is the green side.
OFF_LOCUS_BINS = ((-np.inf, -0.03, "magenta side"), (-0.03, 0.03, "on the locus"), (0.03, 0.08, "green"),
                  (0.08, np.inf, "very green"))
#: The run stops when more than this share of the images contradicts the reading of RedBalance and BlueBalance.
MAX_LEVEL_MISMATCH_SHARE = 0.01


def _tag(tags: dict, *names: str):
    """The first value of the tags whose name after the group prefix is one of ``names`` (in that order)."""
    short = {k.split(":")[-1].lower(): v for k, v in tags.items()}
    for n in names:
        if n.lower() in short and short[n.lower()] not in ("", None):
            return short[n.lower()]
    return None


def _number(v) -> float | None:
    """A tag as a float: ``"1/200"``, ``"2.8"``, ``2.8``; ``None`` when it is not a number."""
    try:
        text = str(v).strip()
        if "/" in text:
            a, b = text.split("/", 1)
            return float(a) / float(b)
        return float(text)
    except (ValueError, ZeroDivisionError):
        return None


def read_camera_csv(path: Path) -> dict[str, dict[str, str]]:
    """``{image: row}`` of ``cam_estimation.csv``, with column names cut at the group prefix and lower-cased."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for r in rows:
        row = {k.split(":")[-1].strip().lower(): (v or "").strip() for k, v in r.items() if k}
        out[Path(row["image"]).stem] = row
    return out


def read_exif(path: Path) -> dict:
    """The tags of one ``exif/<image>.json`` (ExifTool writes a list of one object, or the object)."""
    doc = json.loads(path.read_text(errors="replace"))
    return doc[0] if isinstance(doc, list) else doc


def is_auto(tags: dict) -> bool:
    """Was the white balance automatic? The maker note's mode if there is one, else the EXIF tag (0 is auto)."""
    v = _tag(tags, "WhiteBalance")
    maker = {k: x for k, x in tags.items() if k.lower() == "makernotes:whitebalance"}
    if maker:
        v = next(iter(maker.values()))
    return str(v).strip().lower().startswith("auto") or str(v).strip() == "0"


def camera_white(row: dict) -> np.ndarray | None:
    """The camera's white in raw RGB, green = 1, from the CSV row's balance gains."""
    r, b = _number(row.get("redbalance")), _number(row.get("bluebalance"))
    if not r or not b or r <= 0 or b <= 0:
        return None
    return np.array([1.0 / r, 1.0, 1.0 / b])


def levels_white(tags: dict) -> np.ndarray | None:
    """The same from ``WB_RGGBLevelsAsShot`` (gains R G G B), for the check of :func:`camera_white`."""
    v = _tag(tags, "WB_RGGBLevelsAsShot", "WB_RGGBLevels")
    if v is None:
        return None
    x = [_number(t) for t in (v if isinstance(v, list) else str(v).split())]
    if len(x) != 4 or any(n is None or n <= 0 for n in x):
        return None
    r, g1, g2, b = x
    g = 0.5 * (g1 + g2)
    return np.array([g / r, 1.0, g / b])


def exif_bv(tags: dict) -> float | None:
    """The app's brightness value from the raw EXIF numbers: ``log2(N^2 / t) - log2(ISO / 100)``."""
    n = _number(_tag(tags, "FNumber", "Aperture"))
    t = _number(_tag(tags, "ExposureTime", "ShutterSpeed"))
    iso = _number(_tag(tags, "ISO"))
    if not n or not t or not iso:
        return None
    return float(np.log2(n * n / t) - np.log2(iso / 100.0))


def join(markup: Path, names: list[str]) -> tuple[dict[str, dict], dict]:
    """``{image: {"white": raw camera white, "bv": value or None}}`` for the images of ``names`` with an automatic
    white balance, and the counts of what was left out and checked."""
    csv_path = next(iter(sorted(markup.rglob("cam_estimation.csv"))), None)
    if csv_path is None:
        raise SystemExit(f"no cam_estimation.csv under {markup}")
    rows = read_camera_csv(csv_path)
    exif = {p.stem: p for p in markup.rglob("*.json") if p.parent.name == "exif"}
    out: dict[str, dict] = {}
    count = {"images": len(names), "no_camera_row": 0, "no_exif": 0, "not_auto": 0, "no_white": 0,
             "levels_checked": 0, "levels_mismatch": 0, "used": 0}
    bv_diff = []
    for name in names:
        if name not in rows:
            count["no_camera_row"] += 1
            continue
        if name not in exif:
            count["no_exif"] += 1
            continue
        tags = read_exif(exif[name])
        if not is_auto(tags):
            count["not_auto"] += 1
            continue
        white = camera_white(rows[name])
        if white is None:
            count["no_white"] += 1
            continue
        levels = levels_white(tags)
        if levels is not None:
            count["levels_checked"] += 1
            count["levels_mismatch"] += int(np.abs(white / levels - 1.0).max() > 0.01)
        bv = _number(rows[name].get("lightvalue"))
        own = exif_bv(tags)
        if bv is not None and own is not None:
            bv_diff.append(abs(bv - own))
        out[name] = {"white": white, "bv": bv}
    count["used"] = len(out)
    if count["levels_checked"] == 0 and out:
        raise SystemExit("no image has WB_RGGBLevelsAsShot: the meaning of RedBalance cannot be checked")
    if count["levels_mismatch"] > MAX_LEVEL_MISMATCH_SHARE * count["levels_checked"]:
        raise SystemExit(f"RedBalance / BlueBalance do not agree with WB_RGGBLevelsAsShot: {count}")
    if bv_diff:
        count["light_value_minus_exif_bv"] = {"median_abs": round(float(np.median(bv_diff)), 3),
                                              "p95_abs": round(float(np.percentile(bv_diff, 95)), 3),
                                              "n": len(bv_diff)}
    return out, count


# ---- the estimator over the images ------------------------------------------------------------------------------
_MODELS: dict = {}


def _init(model_paths: list[str], source: str) -> None:
    curves = cpp.source_curves(source)
    for p in model_paths:
        m = md.IllumModel.from_json(json.loads(Path(p).read_text()))
        _MODELS[m.profile_id] = (m, cpp.camera_to_camera(curves, m.profile_id))


def _one(job):
    """Every model on one image: ``{profile: {"truth": uv, variant: uv}}``."""
    path, gt, cam, black, white = job
    raw = cpp.read_png16(Path(path)) * 65535.0
    bad = cpp.invalid_pixels(raw, black, white).astype(np.uint8)
    lin = cpp.linearize(raw, black, white)
    out = {}
    for pid, (m, mat) in _MODELS.items():
        img = (lin @ mat.T).astype(np.float32)
        truth = mat @ gt
        cam_w = mat @ cam["white"]
        a = bl.uv_from_w(cam_w / cam_w[1])
        x, st = ft.histograms(img, bad, m.spec)
        res = {"truth": bl.uv_from_w(truth / truth[1]), "camera": a}
        for key, as_shot, bv in (("model", a, None), ("model_bv", a, cam["bv"]), ("hist", None, None)):
            e = m.estimate_from_hist(x, st.valid_fraction, as_shot, bv) if st.mass.sum() > 0 else m.fallback(as_shot)
            res[key] = np.asarray(e["uv"], dtype=np.float64)
        out[pid] = res
    return out


# ---- the numbers ---------------------------------------------------------------------------------------------------
def error_stats(locus_uv: np.ndarray, truth: np.ndarray, est: np.ndarray) -> dict:
    """Angular and signed errors of ``est``: medians, robust sigma (1.4826 median absolute deviation) and tails."""
    along, across, _ = ev.along_across(locus_uv, truth, est)
    angle = bl.angular_error_uv_deg(est, truth)
    out = {"n": int(len(angle)), "angle_median": round(float(np.median(angle)), 3),
           "angle_p90": round(float(np.percentile(angle, 90)), 3)}
    for key, v in (("along", along), ("across", across)):
        med = float(np.median(v))
        out[key] = {"median": round(med, 4), "robust_sigma": round(float(1.4826 * np.median(np.abs(v - med))), 4),
                    "abs_p90": round(float(np.percentile(np.abs(v), 90)), 4),
                    "abs_p99": round(float(np.percentile(np.abs(v), 99)), 4),
                    "share_over_0.10": round(float((np.abs(v) > 0.10).mean()), 4),
                    "share_over_0.25": round(float((np.abs(v) > 0.25).mean()), 4)}
    return out


def assumed_camera_error(profile_id: str, truth: np.ndarray, seed: int = 1) -> np.ndarray:
    """What the training scenes would have recorded as the automatic white balance for these lights: the three
    ``auto_*`` kinds of :func:`scenes.as_shot_uv` (presets and missing values are not automatic white balance)."""
    cam = sp.camera(profile_id)
    rng = np.random.default_rng(seed)
    out = []
    for t in truth:
        while True:
            uv, kind = sc.as_shot_uv(rng, cam, t)
            if kind.startswith("auto"):
                out.append(uv)
                break
    return np.array(out)


def summarize_profile(profile_id: str, rows: list[dict], labels: dict[str, np.ndarray]) -> dict:
    """``{group_label: {group: {variant: stats, "vs_camera": counts}}}`` and the camera's real and assumed errors."""
    locus = ev.light_locus(profile_id)
    uv = {k: np.array([r[k] for r in rows]) for k in ("truth", *VARIANTS)}
    off = ev.along_across(locus, uv["truth"], uv["truth"])[2]
    off_group = np.full(len(off), "", dtype=object)
    for lo, hi, name in OFF_LOCUS_BINS:
        off_group[(off > lo) & (off <= hi)] = name
    labels = {"all": np.full(len(off), "all"), **labels, "measured light": off_group.astype(str)}
    angle = {k: bl.angular_error_uv_deg(uv[k], uv["truth"]) for k in VARIANTS}
    assumed = assumed_camera_error(profile_id, uv["truth"])
    groups_out: dict = {}
    for label, groups in labels.items():
        groups_out[label] = {}
        for g in np.unique(groups):
            sel = groups == g
            entry = {k: error_stats(locus, uv["truth"][sel], uv[k][sel]) for k in VARIANTS}
            entry["camera_assumed"] = error_stats(locus, uv["truth"][sel], assumed[sel])
            entry["vs_camera"] = {
                k: {"better": int((angle[k][sel] < angle["camera"][sel] - MARGIN_DEG).sum()),
                    "worse": int((angle[k][sel] > angle["camera"][sel] + MARGIN_DEG).sum())}
                for k in VARIANTS if k != "camera"}
            groups_out[label][str(g)] = entry
    return groups_out


def markdown(results: dict) -> str:
    """The tables of the run summary (angles in degrees, log-chroma differences times 100)."""
    lines = ["## The estimator against the camera's own white balance (Canon AWB; not part of the gate)", "",
             "along + warmer light, across + greener light (the picture turns magenta); x100 in (ln G/R, ln G/B).",
             f"better / worse: images more than {MARGIN_DEG} degrees from the camera's white alone.", ""]
    for split, res in results.items():
        lines += [f"### {split} split", "", f"Join: `{json.dumps(res['count'])}`", "",
                  "| profile | group | n | " + " | ".join(f"{k} deg (med/p90), along/across" for k in VARIANTS)
                  + " | better/worse: model, model_bv, hist |",
                  "|---|---|---|" + "---|" * (len(VARIANTS) + 1)]
        for pid, groups in res["profiles"].items():
            for label, by in groups.items():
                for g, v in by.items():
                    cells = [f"{v[k]['angle_median']:.2f}/{v[k]['angle_p90']:.2f}, "
                             f"{100 * v[k]['along']['median']:+.1f}/{100 * v[k]['across']['median']:+.1f}"
                             for k in VARIANTS]
                    vs = ", ".join(f"{v['vs_camera'][k]['better']}/{v['vs_camera'][k]['worse']}"
                                   for k in VARIANTS if k != "camera")
                    lines.append(f"| {pid} | {label}={g} | {v['camera']['n']} | " + " | ".join(cells) + f" | {vs} |")
        lines += ["", "### The camera's error, real and as the training scenes assume it", "",
                  "| profile | group | which | along: median, robust sigma, p90, p99, >0.10, >0.25 | across: the same |",
                  "|---|---|---|---|---|"]
        # The distribution hardly depends on the profile: the first one stands for all.
        pid, groups = next(iter(res["profiles"].items()))
        for label, by in groups.items():
            if label not in ("all", "place", "illumination"):
                continue
            for g, v in by.items():
                for which in ("camera", "camera_assumed"):
                    cells = []
                    for axis in ("along", "across"):
                        a = v[which][axis]
                        cells.append(f"{100 * a['median']:+.1f}, {100 * a['robust_sigma']:.1f}, {100 * a['abs_p90']:.1f}, "
                                     f"{100 * a['abs_p99']:.1f}, {100 * a['share_over_0.10']:.0f} %, "
                                     f"{100 * a['share_over_0.25']:.0f} %")
                    name = "real" if which == "camera" else "assumed"
                    lines.append(f"| {pid} | {label}={g} | {name} | {cells[0]} | {cells[1]} |")
        lines.append("")
    return "\n".join(lines)


def run_split(root: Path, markup: Path, properties: Path | None, model_paths: list[str], source: str, black: float,
              white: float, limit: int | None, procs: int) -> dict:
    gt = cpp.read_ground_truth(root / "gt.csv")
    pngs = {p.stem: p for p in sorted((root / "PNG").iterdir())}
    names = sorted(set(gt) & set(pngs))
    cams, count = join(markup, names)
    used = [n for n in names if n in cams][:limit]
    if not used:
        raise SystemExit(f"no image of {root} could be joined: {count}")
    jobs = [(str(pngs[n]), gt[n], cams[n], black, white) for n in used]
    if procs > 1:
        with Pool(procs, initializer=_init, initargs=(model_paths, source)) as pool:
            per_image = pool.map(_one, jobs, chunksize=4)
    else:
        _init(model_paths, source)
        per_image = [_one(j) for j in jobs]
    props = cpp.read_properties(properties) if properties and properties.exists() else {}
    keys = sorted({k for n in used for k in props.get(n, {}) if k != "ds_version"})
    labels = {}
    for k in keys:
        groups = np.array([props.get(n, {}).get(k, "") or "?" for n in used])
        if 1 < len(set(groups)) <= 8:
            labels[k] = groups
    return {"count": count,
            "profiles": {pid: summarize_profile(pid, [r[pid] for r in per_image], labels) for pid in per_image[0]}}


def _pairs(values: list[str]) -> dict[str, Path]:
    return {k: Path(v) for k, v in (x.split("=", 1) for x in values)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--markup", type=Path, required=True, help="where markup.zip was unpacked")
    ap.add_argument("--split", action="append", required=True, help="name=folder with gt.csv and PNG/")
    ap.add_argument("--properties", action="append", default=[], help="name=properties CSV of that split")
    ap.add_argument("--models", action="append", type=Path, required=True, help="folder of model files (repeatable)")
    ap.add_argument("--src-camera", default="Canon_EOS_600D")
    ap.add_argument("--black-level", type=float, default=2048.0)
    ap.add_argument("--white-level", type=float, default=cpp.WHITE_14BIT)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    model_paths = [str(p) for d in args.models for p in sorted(d.glob("*.json"))]
    props = _pairs(args.properties)
    results = {name: run_split(root, args.markup, props.get(name), model_paths, args.src_camera, args.black_level,
                               args.white_level, args.limit, args.procs)
               for name, root in _pairs(args.split).items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    print(markdown(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
