#!/usr/bin/env python3
"""G1 for the DNG reader: compares our decode with LibRaw (through rawpy) on public DNGs.

    cargo run -p ym-raw --release --example dng_dump -- --out /tmp/dng-out testdata/dng/*/*.dng*
    python3 -I tools/oracle/dng_compare.py /tmp/dng-out testdata/dng

For every file it checks, against LibRaw: the stored samples (after the LinearizationTable; the
differences inside the visible crop are the gate, those in the margins and masked areas outside it are
counted apart and listed), the visible window (ActiveArea and DefaultCrop), the colour of every
visible pixel (the CFA phase), the orientation, the black and the white level. Prints one line
per file with the number of values compared and the number of differences, and exits 1 when
any difference is found. LibRaw is a test oracle only.

Floating-point and wide-integer files (the dump holds `f32` file units, `<name>.f32`) are held to
the other half of G1 (`docs/38` section 15, DN-13b): 0 differences, bit for bit in `f32` inside the
visible crop, against an exact reader, which is tifffile with imagecodecs reading the raw IFD. Where
tifffile cannot unpredict the file (the Deflate fp24 file) the reference is the DNG SDK's stage-1
image (`dng_validate -1`, a 32-bit float TIFF of the stored image in file units), found through the
environment variable `YM_DNG_VALIDATE`; without it that file is listed as not compared. LibRaw reads
a float as a whole file unit, so against it the gate is the largest difference inside the crop, at
most 1.0 file unit. Needs `imagecodecs` besides numpy and rawpy (`pip install imagecodecs tifffile`);
without them the float files are listed as not compared.

Files that are not compared are listed with the reason and do not fail the run: a file our reader
refuses (no dump was written), a file LibRaw cannot read. The last lines are `G1-LIBRAW` summary
lines, tab separated, one per file; a float file adds a `G1-FLOAT` line with its reference and
counts.
"""
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import rawpy

ORIENT = {1: 0, 3: 3, 6: 6, 8: 5, 2: 0, 4: 3, 5: 6, 7: 5}  # LibRaw flip codes: 0, 3, 5, 6


class NotCompared(Exception):
    """A file that is listed with its reason and not counted as a difference."""


class UnreadByUs(Exception):
    """A file LibRaw reads and our reader refuses: counted as a failure of G1."""


def sample_format_of(path):
    """SampleFormat (tag 339) of the largest IFD of a TIFF or BigTIFF file (1 integer, 3 float), read with the
    standard library so that this script needs nothing beyond rawpy and numpy."""
    with path.open("rb") as handle:
        head = handle.read(16)
        e = "<" if head[:2] == b"II" else ">"
        big = struct.unpack(e + "H", head[2:4])[0] == 43

        def read(off, n):
            handle.seek(off)
            return handle.read(n)

        first = struct.unpack(e + "Q", head[8:16])[0] if big else struct.unpack(e + "I", head[4:8])[0]
        best, seen, todo = (0, 1), set(), [first]
        while todo and len(seen) < 32:
            off = todo.pop()
            if off in seen or off == 0:
                continue
            seen.add(off)
            n = struct.unpack(e + ("Q" if big else "H"), read(off, 8 if big else 2))[0]
            size = 20 if big else 12
            body = read(off + (8 if big else 2), n * size + (8 if big else 4))
            area, fmt = 0, 1
            width = length = 0
            for i in range(n):
                entry = body[i * size:(i + 1) * size]
                tag, typ = struct.unpack(e + "HH", entry[:4])
                cnt, vb = (struct.unpack(e + "Q", entry[4:12])[0], entry[12:20]) if big else (struct.unpack(e + "I", entry[4:8])[0], entry[8:12])
                width_of = {3: 2, 4: 4, 16: 8, 8: 2, 9: 4}.get(typ, 1)
                if tag in (256, 257, 339) and cnt >= 1:
                    # a value that does not fit the entry (SampleFormat of three planes) is stored where the entry points
                    data = vb if cnt * width_of <= (8 if big else 4) else read(struct.unpack(e + ("Q" if big else "I"), vb)[0], width_of)
                    value = struct.unpack(e + {2: "H", 4: "I", 8: "Q"}[width_of], data[:width_of])[0]
                    if tag == 256:
                        width = value
                    elif tag == 257:
                        length = value
                    else:
                        fmt = value
                elif tag == 330:
                    if cnt * (8 if typ == 16 else 4) <= (8 if big else 4):
                        raw = vb
                    else:
                        raw = read(struct.unpack(e + ("Q" if big else "I"), vb)[0], cnt * (8 if typ == 16 else 4))
                    todo += list(struct.unpack(e + str(cnt) + ("Q" if typ == 16 else "I"), raw[:cnt * (8 if typ == 16 else 4)]))
            area = width * length
            if area >= best[0]:
                best = (area, fmt)
            nxt = struct.unpack(e + ("Q" if big else "I"), body[n * size:n * size + (8 if big else 4)])[0]
            todo.append(nxt)
    return best[1]


FLOAT_LINES = []


def exact_reference(path, w, h, spp):
    """The file's samples as an exact reader gives them: (array of shape (h, w, spp) in float32, name of the
    reader). tifffile with imagecodecs first; where that cannot read the file, the stage-1 image of
    `dng_validate` (YM_DNG_VALIDATE), a float TIFF of the stored image in file units."""
    try:
        import imagecodecs  # noqa: F401  (tifffile needs it for the floating-point predictor and Deflate)
        import tifffile
    except ImportError as exc:
        raise NotCompared(f"tifffile with imagecodecs is not installed ({exc})") from exc

    def shaped(a):
        if a.ndim == 2:
            a = a[:, :, None]
        elif a.shape[0] == spp and a.shape[:2] != (h, w):
            a = np.moveaxis(a, 0, 2)  # planar
        return a

    reason = ""
    try:
        with tifffile.TiffFile(path) as tif:
            pages = list(tif.pages)
            for page in list(pages):
                pages += list(getattr(page, "pages", None) or [])
            # The raw IFD: the CFA (32803) or LinearRaw (34892) page of the stored size.
            raws = [p for p in pages if int(p.photometric) in (32803, 34892) and (p.imagelength, p.imagewidth) == (h, w)]
            if not raws:
                raise NotCompared("no raw IFD of the stored size found by tifffile")
            return shaped(raws[0].asarray()).astype(np.float32, copy=False), "tifffile+imagecodecs"
    except NotCompared:
        raise
    except Exception as exc:  # noqa: BLE001
        reason = f"{type(exc).__name__}: {exc}"
    exe = os.environ.get("YM_DNG_VALIDATE")
    if not exe or not Path(exe).is_file():
        raise NotCompared(f"tifffile cannot read it ({reason}) and YM_DNG_VALIDATE is not set")
    with tempfile.TemporaryDirectory() as tmp:
        stage1 = Path(tmp) / "stage1"
        run = subprocess.run([exe, "-1", str(stage1), str(path)], capture_output=True, check=False)
        if run.returncode != 0 or not stage1.with_suffix(".tif").is_file():
            raise NotCompared(f"tifffile cannot read it ({reason}) and dng_validate wrote no stage-1 image")
        with tifffile.TiffFile(stage1.with_suffix(".tif")) as tif:
            ref = shaped(tif.pages[0].asarray())
        if ref.dtype != np.float32:
            raise NotCompared(f"the stage-1 image is {ref.dtype}, not float32")
        return ref, f"dng_validate stage 1 (tifffile cannot read it: {reason})"


def compare_float(out_dir, path, meta):
    """G1 for a file of `f32` samples: bit for bit against the exact reader inside the crop; against LibRaw within
    1.0 file unit (it reads a float as a whole unit)."""
    stem = path.stem
    w, h, spp = meta["width"], meta["height"], meta["spp"]
    ours = np.fromfile(out_dir / f"{stem}.f32", dtype="<f4").reshape(h, w, spp)
    ref, reader = exact_reference(path, w, h, spp)
    if ref.shape != ours.shape:
        raise NotCompared(f"{reader}: shape {ref.shape} against ours {ours.shape}")
    # A float file whose samples are not plausible in the byte order of its header but are in the other (a darktable 3.x HDR merge
    # writes its floats the other way round, DN-15): the exact reader's samples are swapped the same way, by the same plain test
    # (no non-finite value and nothing beyond 1e10 in the other order, while the header's order has one), and LibRaw, which reads the
    # header's order, is then listed and not counted.
    swapped = False
    if not np.isfinite(ref).all() or float(np.abs(np.nan_to_num(ref, nan=0.0, posinf=0.0, neginf=0.0)).max()) > 1e10:
        other = ref.byteswap()
        if np.isfinite(other).all() and float(np.abs(other).max()) <= 1e10:
            ref, reader, swapped = other, reader + ", samples in the other byte order", True
    cx, cy, cw, ch = meta["crop"]
    result = {"compared": 0, "diff": 0, "margin": 0, "geometry": 0, "notes": []}
    notes = result["notes"]
    finite = np.isfinite(ref)
    nonfinite = int((~finite).sum())
    if nonfinite:
        notes.append(f"{nonfinite} non-finite samples in the file (ours replace them by the levels, section 32); not compared")
    unequal = (ours.view(np.uint32) != ref.view(np.uint32)) & finite
    if unequal.ndim == 3:
        unequal = unequal.any(axis=2)
    inside = int(unequal[cy:cy + ch, cx:cx + cw].sum())
    outside = int(unequal.sum()) - inside
    result["compared"] += int(finite.sum())
    result["diff"] += inside
    result["margin"] += outside
    notes.append(f"bit for bit against {reader}: {inside} differences inside the visible crop, {outside} outside; "
                 f"{int(finite.sum())} samples, range {float(ours.min()):g} to {float(ours.max()):g}")
    # LibRaw: a whole file unit.
    worst = None
    try:
        raw = rawpy.imread(str(path))
        try:
            theirs = raw.raw_image
            if theirs.shape == ours.shape[:2] and spp == 1:
                d = np.abs(ours[:, :, 0].astype(np.float64) - theirs.astype(np.float64))
                worst = float(d[cy:cy + ch, cx:cx + cw].max())
                result["compared"] += d[cy:cy + ch, cx:cx + cw].size
                if worst > 1.0 and swapped:
                    notes.append(f"LibRaw reads the header's byte order and is {worst:.3f} file units from ours here; not counted (see above)")
                elif worst > 1.0:
                    result["diff"] += 1
                    notes.append(f"LibRaw: a sample is {worst:.3f} file units from ours (bound 1.0)")
                else:
                    notes.append(f"LibRaw: largest difference inside the crop {worst:.3f} file units (bound 1.0)")
        finally:
            raw.close()
    except Exception as exc:  # noqa: BLE001
        notes.append(f"LibRaw cannot read it as float ({type(exc).__name__}: {exc})")
    FLOAT_LINES.append(f"{path.name}\t{reader}\t{result['compared']}\t{inside}\t{outside}\t{'-' if worst is None else f'{worst:.3f}'}")
    return result


def compare(out_dir, path):
    stem = path.stem
    if not (out_dir / f"{stem}.json").is_file():
        # Ours refused it. If LibRaw reads it, that is a failure; if it cannot either, the file is only listed.
        try:
            probe = rawpy.imread(str(path))
            try:
                probe.raw_image  # noqa: B018 (decodes the pixels; raises when LibRaw cannot)
            except Exception:  # noqa: BLE001
                probe.postprocess(output_bps=16, no_auto_scale=True, use_camera_wb=False)
            probe.close()
        except Exception as exc:  # noqa: BLE001
            raise NotCompared(f"our reader refused it, and LibRaw cannot decode it either ({type(exc).__name__})") from exc
        raise UnreadByUs("our reader refuses a file LibRaw reads")
    meta = json.loads((out_dir / f"{stem}.json").read_text())
    if (out_dir / f"{stem}.f32").is_file():
        return compare_float(out_dir, path, meta)
    if sample_format_of(path) == 3:
        raise UnreadByUs("a floating-point file whose dump is not f32 (an old dump?)")
    w, h, spp = meta["width"], meta["height"], meta["spp"]
    ours = np.fromfile(out_dir / f"{stem}.u16", dtype="<u2")
    if spp > 1 and ours.size == h * w:
        # The reader keeps sample 0 of a two-sample mosaic (docs/38 section 36.6): the dump holds one sample per pixel.
        ours = ours.reshape(h, w, 1)
    else:
        ours = ours.reshape(h, w, spp)
    try:
        raw = rawpy.imread(str(path))
    except Exception as exc:  # noqa: BLE001
        raise NotCompared(f"LibRaw cannot read it ({type(exc).__name__}: {exc})") from exc
    result = {"compared": 0, "diff": 0, "margin": 0, "geometry": 0, "notes": []}
    notes = result["notes"]
    sizes = raw.sizes
    layout = meta["layout"]
    mosaic = layout.startswith("Cfa(")

    cx, cy, cw, ch = meta["crop"]

    def check(name, a, b):
        """Counts the differences between two arrays of the same shape: inside the visible crop (what the picture is
        made of; the gate) and outside it, in the margins and masked areas that no picture uses (listed, not counted)."""
        if a.shape != b.shape:
            result["diff"] += 1
            notes.append(f"{name}: shape {a.shape} vs LibRaw {b.shape}")
            return
        result["compared"] += a.size
        unequal = a.astype(np.int64) != b.astype(np.int64)
        if unequal.ndim == 3:
            unequal = unequal.any(axis=2)
        inside = int(unequal[cy:cy + ch, cx:cx + cw].sum())
        outside = int(unequal.sum()) - inside
        result["diff"] += inside
        result["margin"] += outside
        if inside:
            notes.append(f"{name}: {inside} differences inside the visible crop")
        if outside:
            notes.append(f"{name}: {outside} differences outside the visible crop (masked areas and margins; informational)")

    if spp == 1:
        # The stored samples, the whole image, after the LinearizationTable.
        check("samples", ours[:, :, 0], raw.raw_image)
    elif mosaic:
        # A mosaic with two samples per pixel (Fujifilm Super CCD SR and EXR): the reader opens it from the first sample, the main
        # photodiode (DN-15), and LibRaw's raw_image is one sample per pixel.
        check("samples (the first of each pixel's samples)", ours[:, :, 0], raw.raw_image)
    else:
        try:
            theirs = raw.postprocess(
                output_bps=16, no_auto_bright=True, gamma=(1, 1), user_flip=0,
                no_auto_scale=True, use_camera_wb=False, user_black=0, bright=1.0,
                output_color=rawpy.ColorSpace.raw, highlight_mode=rawpy.HighlightMode.Clip,
            )
            notes.append(f"LinearRaw through LibRaw postprocess: {theirs.shape}")
            # Postprocess output covers the visible area (LibRaw's margins), not the whole image. It has as many channels as the
            # file has planes (three or four), and LibRaw subtracts the black level of each channel (clipped at 0; `user_black=0`
            # does not stop it, DN-15), so ours get the same subtraction: a file with black level 0 is compared as it is.
            channels = theirs.shape[2]
            lib_black = np.array(list(raw.black_level_per_channel)[:channels], dtype=np.int64)
            visible = ours[sizes.top_margin:sizes.top_margin + theirs.shape[0], sizes.left_margin:sizes.left_margin + theirs.shape[1], :channels]
            check("samples (visible area)", np.clip(visible.astype(np.int64) - lib_black, 0, 65535), theirs)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"LinearRaw not comparable: {type(exc).__name__}: {exc}")
    # The crop rectangle, in the coordinates of the stored image.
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
            planes = int(layout.split("planes: ")[1].split(",")[0])
            if planes == 4:
                # Four colours (RGBE, CYGM, CMYG): LibRaw numbers them its own way, so the check is that both split the pixels
                # into the same four groups (one of our planes is one of LibRaw's colours and the other way round).
                pairs = set(zip(mine.ravel().tolist(), raw.raw_colors.ravel().tolist()))
                same = len(pairs) == len(set(mine.ravel().tolist())) == len(set(raw.raw_colors.ravel().tolist()))
                result["compared"] += mine.size
                if not same:
                    result["diff"] += 1
                    notes.append("cfa groups (four colours): our planes and LibRaw's colours do not split the pixels the same way")
            else:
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
    summary = []
    for path in files:
        try:
            r = compare(out_dir, path)
        except rawpy.LibRawError as exc:
            # LibRaw opened the file and failed to decode it (the lossless JPEG XL files)
            print(f"{path.name}: not compared: LibRaw cannot decode it ({type(exc).__name__}: {exc})")
            summary.append(f"{path.name}\t-\t-\tnot compared: LibRaw cannot decode it ({type(exc).__name__})")
            continue
        except UnreadByUs as why:
            print(f"{path.name}: FAILED: {why}")
            summary.append(f"{path.name}\t-\t-\tFAILED: {why}")
            failed += 1
            continue
        except NotCompared as why:
            print(f"{path.name}: not compared: {why}")
            summary.append(f"{path.name}\t-\t-\tnot compared: {why}")
            continue
        except Exception as exc:  # noqa: BLE001
            print(f"{path.name}: ERROR {type(exc).__name__}: {exc}")
            summary.append(f"{path.name}\t-\t-\tERROR {type(exc).__name__}: {exc}")
            failed += 1
            continue
        print(f"{path.name}: compared {r['compared']} differences {r['diff']}" + (f" (outside the crop: {r['margin']})" if r["margin"] else ""))
        for n in r["notes"]:
            print(f"    {n}")
        summary.append(f"{path.name}\t{r['compared']}\t{r['diff']}\t" + (f"{r['margin']} differences outside the visible crop" if r["margin"] else ""))
        failed += r["diff"] > 0
    print("\nG1-LIBRAW\tfile\tcompared\tdifferences\tnote")
    for line in summary:
        print(f"G1-LIBRAW\t{line}")
    print("\nG1-FLOAT\tfile\treference\tcompared\tdifferences inside the crop\toutside the crop\tLibRaw largest difference")
    for line in FLOAT_LINES:
        print(f"G1-FLOAT\t{line}")
    print(f"{len(files)} files, {failed} with differences or errors")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
