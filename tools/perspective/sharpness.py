#!/usr/bin/env python3
"""How much fine detail an export keeps as a Vertical slider passes the sampler's kernel switch.

The sampler (`docs/17`) takes Catmull-Rom while the map shrinks no part of the *whole* photo by more
than 1.25, and averages 2 x 2 bilinear sub-samples above that. This prints, angle by angle, the detail
of three patches of ``ym``'s export over the same patches of OpenCV's warp with one sample a pixel (b)
and with anti-aliasing (c). A report, not a gate.

    sharpness.py --ym target/release/ym --f35 24          # the drawn textured scene
    sharpness.py --ym target/release/ym --raf a.RAF       # a real photo, read only
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import check  # noqa: E402
import dng  # noqa: E402
import exif  # noqa: E402
import geometry as geo  # noqa: E402
import metrics  # noqa: E402

SWITCH, SIDE = 1.25, 192
PLACES = {"far": 0.25, "middle": 0.5, "near": 0.75}  # down the photo; a positive Vertical stretches the top


def switch_angle(f35: float, width: int, height: int, axis: str = "vertical", top: float = 30.0):
    """The least angle at which the whole photo's largest shrink passes 1.25, or None."""
    f = geo.focal_px(f35, width, height)
    shrink = lambda a: geo.plan(geo.Settings(**{axis: a}), width, height, f).shrink()  # noqa: E731
    low = 0.0
    for a in np.arange(0.5, top + 0.25, 0.5):
        if shrink(a) > SWITCH:
            high = float(a)
            for _ in range(30):
                mid = (low + high) / 2
                low, high = (low, mid) if shrink(mid) > SWITCH else (mid, high)
            return high
        low = float(a)
    return None


def detail(grey: np.ndarray) -> dict:
    """Fine detail of a square patch: what a blur of sigma 1 takes away, and the amplitude about
    a quarter and three eighths of a cycle per pixel."""
    fine = grey - cv2.GaussianBlur(grey, (0, 0), 1.0)
    window = np.outer(np.hanning(len(grey)), np.hanning(len(grey)))
    power = np.abs(np.fft.fft2((grey - grey.mean()) * window)) ** 2
    f = np.fft.fftfreq(len(grey))
    radius = np.hypot(*np.meshgrid(f, f))
    band = lambda at: float(np.sqrt(power[np.abs(radius - at) < 0.03].sum()))  # noqa: E731
    return {"fine": float(fine.std()), "f1/4": band(0.25), "f3/8": band(0.375)}


def places(base: np.ndarray) -> dict:
    """One spot of the photo per height: the one with the most fine detail of the uncorrected export,
    within 0.15 of the middle across."""
    height, width = base.shape[:2]
    found = {}
    for place, down in PLACES.items():
        y = int(down * height) - SIDE // 2
        cut = lambda x: base[y : y + SIDE, int(x * width) - SIDE // 2 :][:, :SIDE].mean(axis=2)  # noqa: E731
        found[place] = (max(np.linspace(0.35, 0.65, 13), key=lambda x: detail(cut(x))["fine"]), down)
    return found


def measure(ym, photo, base, f35, angle, spots):
    """``{place: (a/b, a/c)}`` per measure, and the export's patches."""
    height, width = base.shape[:2]
    s = geo.Settings(vertical=angle)
    plan = geo.plan(s, width, height, geo.focal_px(f35, width, height))
    rect = geo.inside_rect(plan, size=0.999)
    ours = ym.render(photo, 0, check.crop_of(s, rect))
    h, w = ours.shape[:2]
    matrix = plan.to_output(rect)
    warps = [metrics.warp(base, matrix, (w, h), samples=n) for n in (1, 2)]
    ratios, patches = {}, {}
    for place, (across, down) in spots.items():
        x, y = (int(v) - SIDE // 2 for v in geo.apply(matrix, [(across * width, down * height)])[0])
        if x < 0 or y < 0 or x + SIDE > w or y + SIDE > h:
            raise SystemExit(f"the {place} patch is outside the frame at {angle:.2f} degrees")
        cut = lambda a: a[y : y + SIDE, x : x + SIDE].mean(axis=2)  # noqa: E731
        a, b, c = (detail(cut(v)) for v in (ours, *warps))
        ratios[place] = {k: (a[k] / b[k], a[k] / c[k]) for k in a}
        patches[place] = ours[y : y + SIDE, x : x + SIDE]
    return plan.shrink(), ratios, patches


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ym", type=Path, required=True)
    parser.add_argument("--raf", type=Path)
    parser.add_argument("--f35", type=int, default=24, help="of the drawn scene")
    parser.add_argument("--offsets", type=float, nargs="*", default=[-4, -3, -2, -1, -0.1, 0.1, 1, 2, 3, 4])
    parser.add_argument("--output-sharpening", default="0")
    parser.add_argument("--picture", type=Path, help="the middle and far patches just under and just over, 300 %%")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        ym = check.Ym(args.ym.resolve(), Path(tmp))
        ym.sharpening = args.output_sharpening
        if args.raf:
            photo, f35 = args.raf.resolve(), exif.raf_f35(args.raf)
        else:
            photo, f35 = Path(tmp) / "scene.DNG", args.f35
            dng.write_dng(photo, dng.textured_scene(check.WIDTH, check.HEIGHT), 1, f35)
        base = ym.render(photo, 0, None)
        height, width = base.shape[:2]
        at = switch_angle(f35, width, height)
        if at is None:
            raise SystemExit("no switch for this focal length")
        print(f"{photo.name}: f35 {f35:.1f} mm, {width} x {height}, output sharpening {args.output_sharpening}, switch at vertical {at:.2f}")
        print("  angle  shrink  " + "".join(f"{p + ' ' + k:>18s}" for p in PLACES for k in ("fine", "f1/4", "f3/8")) + "   (a/b|a/c)")
        spots = places(base)
        print("  patches at " + ", ".join(f"{p} ({x:.2f}, {y:.2f}) of the photo" for p, (x, y) in spots.items()))
        seen = {}
        for offset in args.offsets:
            shrink, ratios, patches = measure(ym, photo, base, f35, at + offset, spots)
            seen[offset] = ratios, patches
            cells = "".join(f"{'%.2f|%.2f' % ratios[p][k]:>18s}" for p in PLACES for k in ("fine", "f1/4", "f3/8"))
            print(f"  {at + offset:5.2f}  {shrink:.3f}   {cells}", flush=True)
        if -0.1 in seen and 0.1 in seen:
            under, over = seen[-0.1], seen[0.1]
            print("  step at the switch, % of a/b: " + ", ".join(
                f"{p} {k} {100 * (over[0][p][k][0] / under[0][p][k][0] - 1):+.0f}" for p in PLACES for k in ("fine", "f1/4", "f3/8")))
            if args.picture:
                big = lambda a: cv2.resize(a, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)  # noqa: E731
                rows = []
                for place in ("middle", "far"):
                    pair = [big(side[1][place][48:144, 48:144]) for side in (under, over)]
                    rows.append(np.hstack([pair[0], np.ones((pair[0].shape[0], 8, 3), np.float32), pair[1]]))
                picture = np.vstack([rows[0], np.ones((8, rows[0].shape[1], 3), np.float32), rows[1]])
                cv2.imwrite(str(args.picture), (picture[..., ::-1] * 255).astype(np.uint8))
    return 0


if __name__ == "__main__":
    sys.exit(main())
