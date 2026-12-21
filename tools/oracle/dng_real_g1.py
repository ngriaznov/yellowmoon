#!/usr/bin/env python3
"""G1 for the real DNG files of DN-15 (docs/38 section 36): our decode against LibRaw (and, for floats, the exact reader), with the outcome
of every file stated in a table, so that a missing file or a changed outcome fails.

    python3 -I tools/oracle/dng_real_g1.py --dump-bin target/release/examples/dng_dump [--open DIR] [--converted DIR]

``--open`` (default ``$YM_DNG_OPEN_DIR``) is the folder of ``tools/fetch/dng-open.sh`` (``<maker>/<name>``); ``--converted`` (default
``$YM_DNG_CONVERTED_DIR``) is the folder of ``tools/dng-convert/ci-files.sh`` (``<set>/<id>.dng``). A folder that is not given is left out
with a notice (a developer without the files); a folder that is given must hold every file of the table below.

For each folder the script runs the dump example (``ym-raw``'s ``dng_dump --out``) and then ``dng_compare.py`` on it (one run per folder of
files: the converter's ``default`` and ``linear`` sets share their file names). A file must come out as the table says:

* ``compared``: compared, and 0 differences inside the visible crop (the gate of G1). For a mosaic that is the stored samples against
  LibRaw's ``raw_image``, the CFA colours (four-colour mosaics: the same four groups of pixels, LibRaw numbers its colours its own way),
  black, white and orientation; for LinearRaw the samples against LibRaw's unscaled linear output after the black level LibRaw subtracts; for
  a float file bit for bit against tifffile with imagecodecs (the samples in the other byte order when the header's order is not plausible,
  the darktable 3.x HDR merge), and LibRaw's reading listed and not counted there.
* ``not compared``: listed with its reason, never counted as a difference (a file LibRaw cannot read or reads differently by design).

Every file the table does not name is an error, and so is every file it names that is not there. Exit 0 when every file is as stated.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent

# What each folder must hold and how every file must come out. The value is "compared" or "not compared" (with the reason in the docs).
OPEN: Dict[str, str] = {
    "Fujifilm/danyelle-north-vancouver-20200815-9376-hdr.dng": "compared",  # float, X-Trans, the other byte order: tifffile swapped
    "Insta360/IMG_20230306_130259_00_105.dng": "compared",
    "Olympus/2017-12-29_10.33.16.dng": "compared",
    "Olympus/2018-11-23_B230142.dng": "compared",
    "Sony/ASG09672.dng": "compared",
    "Sony/DSC02357.dng": "compared",
}
CONVERTER_IDS = ["xpro1", "x20", "s2pro", "s3pro", "s5pro", "f550", "d1x", "d1xlossy", "f828", "e5700", "g1", "pro70"]
CONVERTED: Dict[str, str] = {f"{s}/{i}.dng": "compared" for s in ("default", "linear") for i in CONVERTER_IDS}


def run_dump(dump_bin: List[str], files: List[Path], out: Path) -> None:
    """Writes the decoded images and their descriptions of ``files`` into ``out`` (what dng_compare.py reads)."""
    out.mkdir(parents=True, exist_ok=True)
    # Our reader refusing a file is not an error here: dng_compare.py finds no dump for it and says so.
    subprocess.run([*dump_bin, "--out", str(out), *map(str, files)], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run_compare(out: Path, tree: Path) -> Dict[str, Tuple[str, str, str]]:
    """Runs dng_compare.py; returns ``{file name: (compared, differences, note)}`` from its G1-LIBRAW lines."""
    run = subprocess.run([sys.executable, "-I", str(HERE / "dng_compare.py"), str(out), str(tree)], capture_output=True, text=True, check=False)
    sys.stdout.write(run.stdout)
    sys.stderr.write(run.stderr)
    rows: Dict[str, Tuple[str, str, str]] = {}
    for line in run.stdout.splitlines():
        parts = line.split("\t")
        if parts[0] == "G1-LIBRAW" and len(parts) >= 5 and parts[1] != "file":
            rows[parts[1]] = (parts[2], parts[3], parts[4])
    return rows


def judge(label: str, expected: Dict[str, str], rows: Dict[str, Tuple[str, str, str]], names: Dict[str, str]) -> List[str]:
    """The problems of one folder: ``names`` maps the table's relative path to the file name dng_compare.py printed."""
    problems: List[str] = []
    for rel, want in sorted(expected.items()):
        row = rows.get(names[rel])
        if row is None:
            problems.append(f"{label}/{rel}: dng_compare.py printed nothing for it")
            continue
        compared, differences, note = row
        if want == "compared":
            if compared == "-" or not compared.isdigit() or int(compared) == 0:
                problems.append(f"{label}/{rel}: expected a comparison, got {note or 'nothing compared'}")
            elif differences != "0":
                problems.append(f"{label}/{rel}: {differences} differences inside the visible crop ({note})")
            else:
                print(f"G1-REAL\t{label}/{rel}\tcompared {compared}\t0 differences")
        elif not note.startswith("not compared"):
            problems.append(f"{label}/{rel}: expected 'not compared', got {compared} compared and {differences} differences")
        else:
            print(f"G1-REAL\t{label}/{rel}\t{note}")
    return problems


def check_folder(label: str, root: Path, expected: Dict[str, str], dump_bin: List[str], sets: List[str]) -> List[str]:
    """Runs one folder (or one set of the converter folder); ``sets`` are the subfolders (empty: the folder itself, by maker)."""
    problems: List[str] = []
    for rel in sorted(expected):
        if not (root / rel).is_file():
            problems.append(f"{label}/{rel}: the file is missing")
    if problems:
        return problems
    if not sets:  # the open folder: one tree of <maker>/<name>
        groups = [("", root, expected)]
    else:
        groups = [(s, root / s, {k: v for k, v in expected.items() if k.startswith(s + "/")}) for s in sets]
    for sub, tree, want in groups:
        files = sorted(tree.rglob("*.dng")) + sorted(tree.rglob("*.DNG"))
        listed = {str(p.relative_to(root)) for p in files}
        for extra in sorted(listed - set(want)):
            problems.append(f"{label}/{extra}: not in the table of dng_real_g1.py")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run_dump(dump_bin, files, out)
            rows = run_compare(out, tree)
        problems += judge(label, want, rows, {rel: Path(rel).name for rel in want})
    return problems


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--open", default=os.environ.get("YM_DNG_OPEN_DIR"))
    ap.add_argument("--converted", default=os.environ.get("YM_DNG_CONVERTED_DIR"))
    ap.add_argument("--dump-bin", default=None, help="the built dng_dump example; without it `cargo run -p ym-raw --release --example dng_dump --` runs")
    args = ap.parse_args(argv)
    dump = [args.dump_bin] if args.dump_bin else ["cargo", "run", "-q", "-p", "ym-raw", "--release", "--example", "dng_dump", "--"]
    if not args.open and not args.converted:
        print("SKIPPED: neither --open nor --converted (nor YM_DNG_OPEN_DIR / YM_DNG_CONVERTED_DIR) is given")
        return 0
    problems: List[str] = []
    if args.open:
        problems += check_folder("open", Path(args.open), OPEN, dump, [])
    else:
        print("SKIPPED: the open files (no --open, YM_DNG_OPEN_DIR is not set)")
    if args.converted:
        problems += check_folder("converted", Path(args.converted), CONVERTED, dump, ["default", "linear"])
    else:
        print("SKIPPED: the converter files (no --converted, YM_DNG_CONVERTED_DIR is not set)")
    for p in problems:
        print(f"FAILED: {p}")
    print(f"dng_real_g1: {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
