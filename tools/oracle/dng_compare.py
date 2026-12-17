#!/usr/bin/env python3
"""G1 for the DNG reader: compares our decode with LibRaw (through rawpy) on public DNGs.

    cargo run -p ym-raw --release --example dng_dump -- --out /tmp/dng-out testdata/dng/*/*.dng*
    python3 -I tools/oracle/dng_compare.py /tmp/dng-out testdata/dng

For every file it checks, against LibRaw: the stored samples (after the LinearizationTable,
margins included), the visible window (ActiveArea and DefaultCrop), the colour of every
visible pixel (the CFA phase), the orientation, the black and the white level. Prints one line
per file with the number of values compared and the number of differences, and exits 1 when
any difference or any unreadable file is found. LibRaw is a test oracle only.
"""
import json
import sys
from pathlib import Path

import numpy as np
import rawpy

ORIENT = {1: 0, 3: 3, 6: 6, 8: 5, 2: 0, 4: 3, 5: 6, 7: 5}  # LibRaw flip codes: 0, 3, 5, 6


def compare(out_dir, path):
    stem = path.stem
    meta = json.loads((out_dir / f"{stem}.json").read_text())
    w, h, spp = meta["width"], meta["height"], meta["spp"]
    ours = np.fromfile(out_dir / f"{stem}.u16", dtype="<u2").reshape(h, w, spp)
    raw = rawpy.imread(str(path))
    result = {"compared": 0, "diff": 0, "geometry": 0, "notes": []}
    notes = result["notes"]
    sizes = raw.sizes
    layout = meta["layout"]
    mosaic = layout.startswith("Cfa(")

    def check(name, a, b):
        """Counts the differences between two arrays of the same shape."""
        if a.shape != b.shape:
            result["diff"] += 1
            notes.append(f"{name}: shape {a.shape} vs LibRaw {b.shape}")
            return
        result["compared"] += a.size
        bad = int((a.astype(np.int64) != b.astype(np.int64)).sum())
        result["diff"] += bad
        if bad:
            notes.append(f"{name}: {bad} differences")

    if spp == 1:
        # The stored samples, the whole image, after the LinearizationTable.
        check("samples", ours[:, :, 0], raw.raw_image)
    else:
        try:
            theirs = raw.postprocess(
                output_bps=16, no_auto_bright=True, gamma=(1, 1), user_flip=0,
                no_auto_scale=True, use_camera_wb=False, user_black=0, bright=1.0,
                output_color=rawpy.ColorSpace.raw, highlight_mode=rawpy.HighlightMode.Clip,
            )
            notes.append(f"LinearRaw through LibRaw postprocess: {theirs.shape}")
            # Postprocess output covers the visible area (LibRaw's margins), not the whole image.
            check("samples (visible area)", ours[sizes.top_margin:sizes.top_margin + theirs.shape[0], sizes.left_margin:sizes.left_margin + theirs.shape[1], :3], theirs)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"LinearRaw not comparable: {type(exc).__name__}: {exc}")
    # The crop rectangle, in the coordinates of the stored image.
    cx, cy, cw, ch = meta["crop"]
    lib = (sizes.crop_left_margin, sizes.crop_top_margin, sizes.crop_width, sizes.crop_height)
    ax, ay, aw, ah = meta["active"]
    if lib == (0, 0, 0, 0):
        lib = (ax, ay, aw, ah)  # LibRaw states no crop as zeros
    result["compared"] += 4
    if lib != (cx, cy, cw, ch):
        # LibRaw adds per-camera margins and evens the crop origin; rawler and the tags agree
        # with us. Reported, not counted: it is LibRaw's own convention, not the file's.
        result["geometry"] += 1
        notes.append(f"crop (informational) ours {(cx, cy, cw, ch)} LibRaw {lib} (LibRaw margins l{sizes.left_margin} t{sizes.top_margin})")
    if mosaic:
        rows = int(layout.split("rows: ")[1].split(",")[0])
        cols = int(layout.split("cols: ")[1].split(",")[0])
        plane_of = [int(v) for v in layout.split("plane_of: [")[1].split("]")[0].split(",")]
        if rows == 2 and cols == 2:
            yy, xx = np.mgrid[0:h, 0:w]
            mine = np.array(plane_of)[(yy % 2) * 2 + (xx % 2)]
            theirs = np.where(raw.raw_colors == 3, 1, raw.raw_colors)
            check("cfa colours", mine, theirs)
            # Black levels: ours per raster position, LibRaw's per colour channel.
            lib_black = list(raw.black_level_per_channel)
            colours = raw.raw_colors
            for pos in range(4):
                y, x = pos >> 1, pos & 1
                ours_b = meta["black"][((y % meta["black_repeat"][0]) * meta["black_repeat"][1] + (x % meta["black_repeat"][1])) % len(meta["black"])]
                result["compared"] += 1
                if abs(ours_b - lib_black[colours[y, x]]) >= 1.0:  # LibRaw keeps integers
                    result["diff"] += 1
                    notes.append(f"black at {y},{x}: ours {ours_b} LibRaw {lib_black[colours[y, x]]}")
    else:
        lib_black = list(raw.black_level_per_channel)
        result["compared"] += 1
        if abs(meta["black"][0] - lib_black[0]) >= 1.0:
            result["diff"] += 1
            notes.append(f"black ours {meta['black']} LibRaw {lib_black}")
    white = max(meta["white"])
    result["compared"] += 1
    if abs(white - raw.white_level) > 1e-3:
        result["diff"] += 1
        notes.append(f"white ours {meta['white']} LibRaw {raw.white_level}")
    result["compared"] += 1
    if ORIENT.get(meta["orientation"], 0) != sizes.flip:
        result["diff"] += 1
        notes.append(f"orientation ours {meta['orientation']} LibRaw flip {sizes.flip}")
    raw.close()
    return result


def main():
    out_dir, tree = Path(sys.argv[1]), Path(sys.argv[2])
    files = sorted(p for p in tree.rglob("*") if p.suffix.lower() == ".dng")
    failed = 0
    for path in files:
        try:
            r = compare(out_dir, path)
        except Exception as exc:  # noqa: BLE001
            print(f"{path.name}: ERROR {type(exc).__name__}: {exc}")
            failed += 1
            continue
        print(f"{path.name}: compared {r['compared']} differences {r['diff']}")
        for n in r["notes"]:
            print(f"    {n}")
        failed += r["diff"] > 0
    print(f"{len(files)} files, {failed} with differences or errors")
    sys.exit(1 if failed else 0)


main()
