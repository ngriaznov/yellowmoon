#!/usr/bin/env python3
"""The public Fujifilm RAF files for the RAF tests, pinned by SHA-256 (Python standard library only).

Use the wrapper ``raf-samples.sh``; it checks for python3 and runs this file in isolated mode.

    tools/fetch/raf-samples.sh              download (or verify) the files of the set "ci" into testdata/raf/
    tools/fetch/raf-samples.sh --set S      ci (default), nightly or all
    tools/fetch/raf-samples.sh --list       verify what is on disk against the table; no network
    tools/fetch/raf-samples.sh --force      also replace a file whose content differs from the pinned one
    tools/fetch/raf-samples.sh --id ID      only the named file, whatever its set (repeatable)
    tools/fetch/raf-samples.sh --max-mb N   skip files larger than N megabytes
    tools/fetch/raf-samples.sh --help

The files are from raw.pixls.us, each CC0 as its listing states it; ``raf-samples.json`` records per file the address, the source,
the licence, the size, the SHA-256, the camera, the compression mode, the depth and the mosaic. The set "ci" is small (its budget
is in the table): X-Trans and Bayer (RGGB and BGGR), uncompressed 12 and 14 bits, lossless, lossy, 16 bits and an X-Trans table at
another phase. The set "nightly" adds one file per sensor generation and mode, with different scenes, among them the 16-bit
lossless ones.

The downloading and checking are those of ``dng_samples.py``: a file is written only when its size and SHA-256 are the pinned
ones, a file already there with that content needs no network, and a file that differs is never replaced without --force.

Environment: YM_TESTDATA=/path moves testdata/. YM_RAF_SAMPLES=/path/to/table.json replaces the table (the unit test uses a
folder read through file://). Exit codes: 0 ok, 1 a file does not match the pin (or, with --list, is missing), 2 usage error or
invalid table, 3 nothing found (--list), 4 a host cannot be reached.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # isolated mode (-I) does not add the script's folder
import dng_samples as base  # noqa: E402

LICENCE = "CC0 1.0"
SETS = ("ci", "nightly")
MODES = ("uncompressed", "lossless", "lossy")
MOSAICS = ("xtrans", "xtrans-other-phase", "rggb", "bggr")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
TableError = base.TableError


def load_table() -> Dict[str, Any]:
    """Reads and validates the table."""
    replaced = os.environ.get("YM_RAF_SAMPLES")
    path = Path(replaced or HERE / "raf-samples.json")
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise TableError(f"cannot read the table {path}: {error}") from error
    files = table.get("files")
    if not isinstance(files, list) or not files:
        raise TableError("the table has no files")
    if table.get("dest") != "raf" or table.get("flat") is not True:
        raise TableError("the files go flat into testdata/raf: dest must be raf and flat true")
    budget = table.get("ci_budget_mb")
    if not isinstance(budget, (int, float)) or budget <= 0:
        raise TableError("ci_budget_mb must be a positive number")
    ids, names = set(), set()
    for entry in files:
        label = entry.get("id", "?")
        for key in ("id", "maker", "model", "name", "url", "license", "source", "set", "mode", "mosaic"):
            if not isinstance(entry.get(key), str) or not entry[key]:
                raise TableError(f"file {label}: {key} is missing")
        if entry["id"] in ids or entry["name"].lower() in names:
            raise TableError(f"file {label}: the id or the name is used twice")
        ids.add(entry["id"])
        names.add(entry["name"].lower())
        if not NAME.fullmatch(entry["name"]) or ".." in entry["name"] or not entry["name"].endswith(".RAF"):
            raise TableError(f"file {label}: the file name {entry['name']!r} is not a plain .RAF name")
        if not (entry["url"].startswith("https://") or (replaced and entry["url"].startswith("file://"))):
            raise TableError(f"file {label}: the address must be https")
        if entry["license"] != LICENCE:
            raise TableError(f"file {label}: the licence {entry['license']!r} is not {LICENCE}")
        for key, allowed in (("set", SETS), ("mode", MODES), ("mosaic", MOSAICS), ("bits", (12, 14, 16))):
            if entry.get(key) not in allowed:
                raise TableError(f"file {label}: {key} must be one of {allowed}")
        if not re.fullmatch(r"[0-9a-f]{64}", str(entry.get("sha256", ""))):
            raise TableError(f"file {label}: sha256 must be 64 hex digits")
        if not isinstance(entry.get("size"), int) or entry["size"] <= 0:
            raise TableError(f"file {label}: size must be a positive integer")
    ci = sum(e["size"] for e in files if e["set"] == "ci")
    if ci > budget * 1_000_000:
        raise TableError(f"the set ci holds {ci / 1e6:.1f} MB, over its budget of {budget} MB")
    return table


def parser() -> argparse.ArgumentParser:
    """The command line."""
    p = argparse.ArgumentParser(prog="raf-samples.sh", add_help=False)
    p.add_argument("--set", choices=(*SETS, "all"), default="ci")
    p.add_argument("--id", action="append", default=[])
    p.add_argument("--max-mb", type=float)
    p.add_argument("--list", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("-h", "--help", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point; returns the exit code."""
    try:
        args = parser().parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit:
        return base.EXIT_USAGE
    if args.help:
        print(__doc__)
        return base.EXIT_OK
    try:
        table = load_table()
        entries = base.selected(table, args.id, args.max_mb)
    except TableError as error:
        print(f"error: {error}", file=sys.stderr)
        return base.EXIT_USAGE
    if not args.id and args.set != "all":
        entries = [e for e in entries if e["set"] == args.set]
    if args.list:
        return base.list_files(table, entries)
    return base.fetch_files(table, entries, force=args.force)


if __name__ == "__main__":
    sys.exit(main())
