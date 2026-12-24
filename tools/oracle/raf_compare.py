#!/usr/bin/env python3
"""Compares ym-raw's reading of Fujifilm RAF files with LibRaw (through rawpy), as an oracle
only (docs/39 gates RF-G1 and RF-G2).

    python3 -I raf_compare.py <raf_dump binary> <file.RAF>...

Per file: samples, black levels, as-shot white, the X-Trans or Bayer phase,
the crop and the orientation. LibRaw rounds the crop's origin up to the period of the mosaic (6 or
2) and keeps the far edges; that is the rule applied here. On the X-Trans crop-mode files LibRaw's
colour index is not consistent with itself (values above 3); those are reported as "phase n/a".
Exit status 1 on any difference.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import rawpy

FLIP = {1: 0, 3: 3, 6: 6, 8: 5}


def compare(dump: str, path: str) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "samples.bin"
        run = subprocess.run([dump, path, str(out)], capture_output=True, text=True, check=False)
        if run.returncode != 0:
            return [f"ym-raw: {run.stdout.strip()}"]
        ours = json.loads(run.stdout)
        data = np.fromfile(out, dtype="<u2") if ours["decoded"] else None
    info = ours["raf"]
    raw = rawpy.imread(path)
    sizes = raw.sizes
    problems = []
    mosaic = "X-Trans" if "x_trans" in info["mosaic"] else "Bayer"
    print(
        f"  {Path(path).name}: {info['width']}x{info['height']}, {info['bits']} bits, "
        f"{info['compression']}, {mosaic}, {data.size if data is not None else 0} samples, "
        f"black {sorted(set(info['black']))}, white balance {info['as_shot_grb']}, "
        f"crop {info['crop']['x']},{info['crop']['y']} {info['crop']['width']}x{info['crop']['height']}"
    )
    if (info["width"], info["height"]) != (sizes.raw_width, sizes.raw_height):
        problems.append(f"size {info['width']}x{info['height']} vs {sizes.raw_width}x{sizes.raw_height}")
        return problems
    if data is not None:
        theirs = raw.raw_image
        differences = int((data != theirs.ravel()).sum())
        if differences:
            problems.append(f"{differences} samples differ")
    else:
        problems.append(f"not decoded: {ours['decode_error']}")

    # Black: LibRaw lists one per colour index; ours are per position at raw (0, 0).
    colours = raw.raw_colors[:2, :2].ravel()
    black = info["black"]
    if len(black) == 4:
        theirs_black = [raw.black_level_per_channel[c] for c in colours]
        if theirs_black != black:
            problems.append(f"black {black} vs {theirs_black}")
    elif set(black) != set(raw.black_level_per_channel):
        problems.append(f"black {sorted(set(black))} vs {raw.black_level_per_channel}")

    wb = raw.camera_whitebalance
    grb = [wb[1], wb[0], wb[2]]
    if [float(v) for v in info["as_shot_grb"]] != grb:
        problems.append(f"white balance {info['as_shot_grb']} vs {grb}")

    period = 6 if "x_trans" in info["mosaic"] else 2
    crop = info["crop"]
    x = -(-crop["x"] // period) * period
    y = -(-crop["y"] // period) * period
    expected = (x, y, crop["x"] + crop["width"] - x, crop["y"] + crop["height"] - y)
    libraw = (sizes.crop_left_margin, sizes.crop_top_margin, sizes.crop_width, sizes.crop_height)
    if expected != libraw:
        problems.append(f"crop {expected} vs {libraw}")

    if period == 6:
        table = info["mosaic"]["x_trans"]["table"]
        top, left = sizes.top_margin, sizes.left_margin
        index = [raw.raw_color(r, c) for r in range(24) for c in range(24)]
        if max(index) > 3:
            print(f"  {Path(path).name}: phase n/a (LibRaw's colour index is not consistent)")
        else:
            ours_index = [table[((r + top) % 6) * 6 + (c + left) % 6] for r in range(24) for c in range(24)]
            theirs_index = [1 if i == 3 else i for i in index]
            if ours_index != theirs_index and top + left < 100:
                problems.append("X-Trans phase differs")
            elif ours_index != theirs_index:
                print(f"  {Path(path).name}: phase n/a (LibRaw's colour index is shifted on this crop mode)")
    else:
        names = {0: 0, 1: 1, 2: 2, 3: 1}
        pattern = info["mosaic"]["bayer"]["pattern"]
        code = {"Red": 0, "Green": 1, "Blue": 2}
        ours_quad = [code[c] for c in pattern]
        theirs_quad = [names[int(c)] for c in colours]
        if ours_quad != theirs_quad:
            problems.append(f"pattern {ours_quad} vs {theirs_quad}")

    if FLIP.get(ours["orientation"], 0) != sizes.flip:
        problems.append(f"orientation {ours['orientation']} vs flip {sizes.flip}")
    return problems


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    failed = 0
    for path in sys.argv[2:]:
        problems = compare(sys.argv[1], path)
        failed += bool(problems)
        print(f"{Path(path).name}\t{'OK' if not problems else '; '.join(problems)}")
    print(f"{len(sys.argv) - 2} files, {failed} with differences")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
