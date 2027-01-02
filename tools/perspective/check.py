#!/usr/bin/env python3
"""PC-G3 and PC-G2 from the outside (`docs/40-perspective.md` section 8). See README.md."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # `python3 -I` leaves the script's folder out

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import dng  # noqa: E402
import exif  # noqa: E402
import geometry as geo  # noqa: E402
import metrics  # noqa: E402

MEDIAN_LIMIT, P99_LIMIT, LINE_LIMIT_DEG = 0.3, 2.0, 0.02
WIDTH, HEIGHT = 1800, 1200


class Ym:
    """Runs ``ym`` and reads its 16-bit TIFF. Output sharpening off, the neutral look: nothing that
    works on the output grid."""

    def __init__(self, binary: Path, work: Path):
        self.binary, self.work = binary, work
        self.input: dict = {}  # further settings of the Input node, the same for both exports
        self.sharpening = "0"

    def render(self, photo: Path, turn: int, crop: dict | None) -> np.ndarray:
        node = {"id": "input", "orientation": turn, **self.input}
        if crop is not None:
            node["crop"] = crop
        settings = self.work / "settings.json"
        settings.write_text(json.dumps({"nodes": {"items": [node]}}))
        out = self.work / "out"
        shutil.rmtree(out, ignore_errors=True)
        command = [self.binary, "-q", "render", "--cpu", photo, "--settings", settings, "--look", "neutral"]
        command += ["--output-sharpening", self.sharpening, "--format", "tiff", "--bits", "16", "--compression", "none", "--out", out]
        subprocess.run([str(c) for c in command], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        (file,) = out.glob("*.tif")
        image = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
        shutil.rmtree(out)
        return image[..., ::-1].astype(np.float32) / 65535


def crop_of(s: geo.Settings, rect) -> dict:
    crop = {"rect": dict(zip(("x", "y", "width", "height"), rect)), "angle_deg": s.straighten, "aspect": "free"}
    if s.vertical or s.horizontal or s.aspect:
        crop["perspective"] = {"vertical_deg": s.vertical, "horizontal_deg": s.horizontal, "amount": s.amount, "aspect": s.aspect}
    return crop


def case(name, s=None, *, turn=0, exif_orientation=1, f35=28, frame=None, **kw):
    return dict(name=name, settings=s or geo.Settings(**kw), turn=turn, exif=exif_orientation, f35=f35, frame=frame or {})


def synthetic_cases() -> dict:
    s = geo.Settings
    groups = {}
    groups["floor (Straighten only)"] = [case("straighten 3", straighten=3), case("straighten -10", straighten=-10)]
    groups["angles"] = (
        [case(f"vertical {v}", vertical=v) for v in (-30, -15, -5, 5, 15, 30)]
        + [case(f"horizontal {h}", horizontal=h) for h in (-30, -12, 12, 30)]
        + [case(f"both {v} {h}", vertical=v, horizontal=h) for v, h in ((12, 9), (-18, 14), (20, -20))]
    )
    groups["amount"] = [case(f"amount {a}", vertical=18, horizontal=-10, amount=a) for a in (0, 50, 100, 120)]
    groups["aspect"] = [case(f"aspect {a} alone", aspect=a) for a in (-50, 50)] + [
        case(f"aspect {a} with angles", vertical=12, horizontal=8, aspect=a) for a in (-50, -20, 20, 50)
    ]
    groups["straighten with correction"] = [
        case(f"straighten {a}", vertical=14, horizontal=-9, straighten=a) for a in (-45, -7.5, 2, 15, 45)
    ]
    groups["orientations and quarter turns"] = [
        case(f"exif {o} turn {t}", s(vertical=13, horizontal=-8, aspect=10, straighten=3), exif_orientation=o, turn=t)
        for o in range(1, 9)
        for t in (0, 90, 180, 270)
    ]
    shape = s(vertical=16, horizontal=10, straighten=-4)
    groups["frames"] = [
        case("small, centred", shape, frame=dict(size=0.5)),
        case("up and left", shape, frame=dict(centre=(0.35, 0.35), size=0.9)),
        case("down and right", shape, frame=dict(centre=(0.65, 0.65), size=0.9)),
        case("wide", shape, frame=dict(shape=1.8, size=0.95)),
        case("tall", shape, frame=dict(shape=0.5, size=0.95)),
        case("largest, to the edge", shape, frame=dict(size=0.999)),
    ]
    groups["focal lengths"] = [case(f"{f} mm", vertical=15, horizontal=10, f35=f) for f in (24, 35, 50, 85, 135, 200)]
    groups["the limit"] = [
        case("24 mm 30/30 at 120 %", vertical=30, horizontal=30, amount=120, f35=24),
        case("24 mm -30/30 at 120 %", vertical=-30, horizontal=30, amount=120, f35=24),
        case("35 mm 30/30 at 120 %, aspect 50", vertical=30, horizontal=30, amount=120, aspect=50, f35=35),
        case("14 mm vertical 30", vertical=30, amount=120, f35=14),
    ]
    return groups


def to_canvas(stored: np.ndarray, exif_orientation: int, turn: int) -> np.ndarray:
    """The picture as the camera oriented it, then turned clockwise by the person."""
    o = {
        1: lambda a: a,
        2: lambda a: a[:, ::-1],
        3: lambda a: a[::-1, ::-1],
        4: lambda a: a[::-1],
        5: lambda a: a.swapaxes(0, 1),
        6: lambda a: np.rot90(a, -1),
        7: lambda a: a[::-1, ::-1].swapaxes(0, 1),
        8: lambda a: np.rot90(a, 1),
    }[exif_orientation](stored)
    return np.rot90(o, -turn // 90)


def compare(ym: Ym, photo: Path, c: dict, f35: float, base: np.ndarray, variants: bool) -> dict:
    height, width = base.shape[:2]
    plan = geo.plan(c["settings"], width, height, geo.focal_px(f35, width, height))
    rect = geo.inside_rect(plan, **c["frame"])
    ours = ym.render(photo, c["turn"], crop_of(c["settings"], rect))
    h, w = ours.shape[:2]
    want = plan.window(rect)[2:]
    size_error = max(abs(w - want[0]), abs(h - want[1]))
    matrix = plan.to_output(rect)
    theirs = metrics.warp(base, matrix, (w, h))
    mask = metrics.valid_mask(matrix, (width, height), (w, h))
    median, p99 = metrics.colour_difference(ours, theirs, mask)
    shift_median, shift_max, patches = metrics.patch_offsets(theirs, ours, mask)
    # the same warp with one sample a pixel: printed for every case, whatever the verdict
    plain = metrics.colour_difference(ours, metrics.warp(base, matrix, (w, h), samples=1), mask)
    result = dict(
        name=c["name"], median=median, p99=p99, plain_median=plain[0], plain_p99=plain[1],
        shift_median_px=shift_median, shift_max_px=shift_max, patches=patches, size=[w, h], size_error_px=size_error,
        limit_scale=plan.scale, factor=plan.factor, shrink=plan.shrink(),
        ok=median < MEDIAN_LIMIT and p99 < P99_LIMIT and size_error == 0,
    )
    if variants:
        kinds = (("encoded", dict(linear=False)), ("lanczos4", dict(interpolation="lanczos4")), ("bilinear", dict(interpolation="linear")))
        for label, kw in kinds:
            result[label] = metrics.colour_difference(ours, metrics.warp(base, matrix, (w, h), **kw), mask)
    return result


def check_arrangement(name: str, export: np.ndarray, drawn: np.ndarray) -> None:
    """The export is the drawn canvas and not a mirrored or turned one (the look changes its tones)."""
    a = export.mean(axis=2)[::4, ::4].ravel()
    grey = drawn.mean(axis=2)
    r = [np.corrcoef(a, g[::4, ::4].ravel())[0, 1] for g in (grey, grey[:, ::-1], grey[::-1], grey[::-1, ::-1])]
    if r[0] < 0.8 or r[0] < max(r[1:]) + 0.2:
        raise SystemExit(f"{name}: the uncorrected export is not the drawn canvas (r = {r[0]:.3f})")


def run_photo_cases(ym, cases, make_photo, variants) -> list:
    """``make_photo(case)`` gives ``(path, f35, canvas or None)``; uncorrected exports are kept per photo and turn."""
    bases, results = {}, []
    for c in cases:
        photo, f35, drawn = make_photo(c)
        key = (photo, c["turn"])
        if key not in bases:
            bases.clear()
            bases[key] = ym.render(photo, c["turn"], None)
            if drawn is not None:
                if bases[key].shape != drawn.shape:
                    raise SystemExit(f"{c['name']}: the uncorrected export is {bases[key].shape}, drawn {drawn.shape}")
                check_arrangement(c["name"], bases[key], drawn)
        results.append(compare(ym, photo, c, f35, bases[key], variants))
        report(results[-1])
    return results


def report(r: dict) -> None:
    shift = "no patches" if r["shift_max_px"] is None else f"shift {r['shift_median_px']:.3f}/{r['shift_max_px']:.3f} px ({r['patches']})"
    print(f"  {'ok ' if r['ok'] else 'MISS'} {r['name']:34s} dE {r['median']:.3f} / {r['p99']:.3f} (one sample {r['plain_median']:.3f} / {r['plain_p99']:.3f}, shrink {r['shrink']:.2f})  {shift}  size off {r['size_error_px']} px"
          + (f"  limit {r['limit_scale']:.3f}" if r["limit_scale"] < 1 else ""), flush=True)


def synthetic(ym: Ym, work: Path, names, variants: bool) -> dict:
    scene = dng.textured_scene(WIDTH, HEIGHT)
    made = {}

    def make_photo(c):
        key = (c["exif"], c["f35"])
        if key not in made:
            path = work / f"textured_{c['exif']}_{c['f35']}.DNG"
            dng.write_dng(path, scene, c["exif"], c["f35"])
            made[key] = path
        return made[key], c["f35"], to_canvas(scene, c["exif"], c["turn"])

    out = {}
    for name, cases in synthetic_cases().items():
        if names and not any(n in name for n in names):
            continue
        print(name)
        out[name] = run_photo_cases(ym, cases, make_photo, variants)
    return out


def real_cases(f35: float) -> list:
    return [
        case("floor: straighten 3", straighten=3, f35=f35),
        case("vertical 12", vertical=12, f35=f35),
        case("both -14 10, straighten 2", vertical=-14, horizontal=10, straighten=2, f35=f35),
        case("floor: straighten 3, turn 90", geo.Settings(straighten=3), turn=90, f35=f35),
        case("20/20, aspect -20, turn 90", geo.Settings(vertical=20, horizontal=20, aspect=-20), turn=90, f35=f35),
    ]


CALM = {
    "sharpen": {"kind": "manual", "amount": 0, "radius_px": 0.8},
    "noise_reduction": {"kind": "manual", "luminance": 100, "color": 100, "detail": 0},
}


def real(ym: Ym, files, variants: bool) -> dict:
    out = {}
    for path in files:
        f35 = exif.raf_f35(path)
        name = f"real {path.stem} (f35 {f35:.1f} mm)"
        print(name)
        out[name] = run_photo_cases(ym, real_cases(f35), lambda c: (path, f35, None), variants)
    return out


# ---- PC-G2 from the outside -------------------------------------------------------------------


def camera_lines(truth, f: float, width: int, height: int, kinds: str):
    """Upright and level lines of the corrected picture as the tilted camera ``truth`` (vertical,
    horizontal, roll in degrees) sees them, in canvas pixels. They do not cross each other."""
    v, h, r = (math.radians(a) for a in truth)
    k = np.diag([f, f, 1.0])
    rotation = geo.rot_z(r) @ geo.rot_x(v) @ geo.rot_y(h)
    back = geo.translate(width / 2, height / 2) @ k @ rotation.T @ np.linalg.inv(k)
    # about the spot of the corrected picture that the photo's middle shows, so that the lines are in the photo
    cx, cy = geo.apply(k @ rotation @ np.linalg.inv(k), [(0.0, 0.0)])[0]
    lines = []
    if "v" in kinds:
        lines += [("vertical", (x * width, -0.34 * height), (x * width, 0.34 * height)) for x in (-0.3, -0.2, 0.2, 0.3)]
    if "h" in kinds:
        lines += [("level", (-0.13 * width, y * height), (0.13 * width, y * height)) for y in (-0.25, -0.12, 0.12, 0.25)]
    return [(kind, *geo.apply(back, [(p[0] + cx, p[1] + cy), (q[0] + cx, q[1] + cy)])) for kind, p, q in lines]


def line_cases():
    yield "vertical 12, 28 mm", (12, 0, 0), "v", 28, 1, 0
    yield "level 14, roll 2, 35 mm", (0, 14, 2), "h", 35, 1, 0
    yield "both 10 -8 1.5, 24 mm", (10, -8, 1.5), "vh", 24, 1, 0
    yield "both -12 9 -3, 50 mm", (-12, 9, -3), "vh", 50, 1, 0
    yield "vertical 5, 200 mm", (5, 0, 0), "v", 200, 1, 0
    yield "vertical 8, 14 mm", (8, 0, 0), "v", 14, 1, 0
    for i, (o, t) in enumerate([(o, t) for o in (1, 2, 3, 4, 5, 6, 7, 8) for t in (0, 90)] + [(1, 180), (6, 270)]):
        yield f"both, exif {o} turn {t}", (9 - i % 3, -6 + i % 4, 1.0), "vh", 28, o, t


def lines_check(ym: Ym, work: Path) -> list:
    print("lines (PC-G2 from the outside)")
    results = []
    for name, truth, kinds, f35, orientation, turn in line_cases():
        stored_w, stored_h = WIDTH, HEIGHT
        swap = (orientation >= 5) != (turn % 180 == 90)
        width, height = (stored_h, stored_w) if swap else (stored_w, stored_h)
        f = geo.focal_px(f35, width, height)
        lines = camera_lines(truth, f, width, height, kinds)
        drawn = dng.line_scene(width, height, [(p, q) for _, p, q in lines])
        # the file holds the picture with the turns taken back
        stored = np.rot90(drawn, turn // 90)
        stored = {6: lambda a: np.rot90(a, 1), 8: lambda a: np.rot90(a, -1)}.get(orientation, lambda a: to_canvas(a, orientation, 0))(stored)
        path = work / "lines.DNG"
        dng.write_dng(path, np.ascontiguousarray(stored), orientation, f35)
        centred = [(k, p - (width / 2, height / 2), q - (width / 2, height / 2)) for k, p, q in lines]
        solved = geo.solve_lines(centred, f)
        s = geo.Settings(vertical=solved[0], horizontal=solved[1], straighten=solved[2])
        plan = geo.plan(s, width, height, f)
        rect = geo.inside_rect(plan, size=0.999)
        ours = ym.render(path, turn, crop_of(s, rect)).mean(axis=2)
        matrix = plan.to_output(rect)
        angles, offsets, before, measured = [], [], [], []
        for kind, p, q in lines:
            part = metrics.clip_segment(*geo.apply(matrix, [p, q]), ours.shape[1], ours.shape[0])
            if part is None or np.linalg.norm(part[1] - part[0]) < 200:
                continue  # the frame does not hold enough of this line
            a, off = metrics.line_angle(ours, *part)
            measured.append(kind)
            angles.append(abs(a))
            offsets.append(off)
            d = q - p
            before.append(abs((math.degrees(math.atan2(d[1], d[0])) + 45) % 90 - 45))
        for kind in {k for k, _, _ in lines}:
            if measured.count(kind) < 2:
                raise SystemExit(f"{name}: fewer than two {kind} lines are in the frame")
        r = dict(
            name=name, lines=len(angles), drawn=len(lines), worst_deg=max(angles), worst_offset_px=max(offsets), tilt_before_deg=max(before),
            solved_error_deg=max(abs(a - b) for a, b in zip(solved, truth)), ok=max(angles) <= LINE_LIMIT_DEG,
        )
        print(f"  {'ok ' if r['ok'] else 'MISS'} {name:34s} worst {r['worst_deg']:.4f} deg (before {r['tilt_before_deg']:.1f}), "
              f"off its place {r['worst_offset_px']:.3f} px, solve against truth {r['solved_error_deg']:.5f} deg", flush=True)
        results.append(r)
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ym", type=Path, required=True, help="the ym binary")
    parser.add_argument("--work", type=Path, help="a folder for the drawn photos and exports (default: a temporary one)")
    parser.add_argument("--groups", nargs="*", default=[], help="parts of the names of the synthetic groups to run, or 'lines'")
    parser.add_argument("--real", nargs="*", type=Path, default=[], help="RAF files to run as well (read only)")
    parser.add_argument("--calm", action="store_true", help="real files: no sharpening and full noise reduction, to see what noise is")
    parser.add_argument("--no-synthetic", action="store_true")
    parser.add_argument("--variants", action="store_true", help="also warp encoded, with Lanczos and bilinear")
    parser.add_argument("--json", type=Path, help="write the numbers here")
    args = parser.parse_args(argv)
    print(f"numpy {np.__version__}, OpenCV {cv2.__version__}")
    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        work = Path(tmp)
        ym = Ym(args.ym.resolve(), work)
        groups, lines = {}, []
        if not args.no_synthetic:
            groups = synthetic(ym, work, [g for g in args.groups if g != "lines"], args.variants) if args.groups != ["lines"] else {}
            if not args.groups or "lines" in args.groups:
                lines = lines_check(ym, work)
        ym.input = CALM if args.calm else {}
        groups.update(real(ym, [p.resolve() for p in args.real], args.variants))
    failed = 0
    print("\nsummary: worst median / worst p99 / largest patch shift / cases missed; with one sample a pixel")
    for name, results in groups.items():
        missed = sum(not r["ok"] for r in results)
        failed += missed
        shifts = [r["shift_max_px"] for r in results if r["shift_max_px"] is not None]
        print(f"  {name:40s} {max(r['median'] for r in results):.3f} / {max(r['p99'] for r in results):.3f} / "
              f"{max(shifts) if shifts else float('nan'):.3f} px / {missed} of {len(results)}; "
              f"{max(r['plain_median'] for r in results):.3f} / {max(r['plain_p99'] for r in results):.3f} / "
              f"{sum(not (r['plain_median'] < MEDIAN_LIMIT and r['plain_p99'] < P99_LIMIT) for r in results)} of {len(results)}")
    if lines:
        missed = sum(not r["ok"] for r in lines)
        failed += missed
        print(f"  {'lines':40s} worst {max(r['worst_deg'] for r in lines):.4f} deg over {sum(r['lines'] for r in lines)} lines / "
              f"{missed} of {len(lines)}")
    if args.json:
        args.json.write_text(json.dumps({"groups": groups, "lines": lines}, indent=1))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
