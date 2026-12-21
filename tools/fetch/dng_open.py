#!/usr/bin/env python3
"""The openly licensed DNG files for the edge cases of the DNG input, pinned by SHA-256 (Python standard library only).

Use the wrapper ``dng-open.sh``; it checks for python3 and runs this file in isolated mode.

    tools/fetch/dng-open.sh              download (or verify) the files into testdata/dng-open/<maker>/
    tools/fetch/dng-open.sh --list       verify what is on disk against the table; no network
    tools/fetch/dng-open.sh --force      also replace a file whose content differs from the pinned one
    tools/fetch/dng-open.sh --id ID      only the named file (repeatable)
    tools/fetch/dng-open.sh --max-mb N   skip files larger than N megabytes
    tools/fetch/dng-open.sh --attribution  print the attribution table (Markdown) and exit
    tools/fetch/dng-open.sh --help

The second fetch table of the DNG tests (DN-15, docs/38 section 36). ``dng-samples.json`` holds the CC0 files of RawDB; this table
holds files that are openly licensed under CC0 1.0, CC BY (any version) or CC BY-SA (any version): Tier 2 of
docs/test-photo-sources.md, usable in CI with attribution and never shipped. Every entry has the download address, the size and
SHA-256, the licence as its source states it (``license_statement``) and as a token (``license``), the author, the page of the
source and what the file covers. A CC BY or CC BY-SA entry without an author and a page is refused when the table is loaded.

A file's size and SHA-256 are checked before it is written (to a ``.part`` file first, then renamed). A file that is already
there with the pinned SHA-256 needs no network. A file that differs is never replaced without --force. The files are never
committed (testdata/ is git-ignored). The total of the table stays within ``budget_mb``.

Environment: YM_TESTDATA=/path moves testdata/. YM_DNG_OPEN=/path/to/table.json replaces the table (the unit test uses a folder
read through file://; same schema). Exit codes: 0 ok, 1 a file does not match the pin (or, with --list, is missing), 2 usage error
or invalid table, 3 nothing found (--list), 4 a host cannot be reached.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # isolated mode (-I) does not add the script's folder
import dng_samples as base  # noqa: E402

EXIT_OK, EXIT_MISMATCH, EXIT_USAGE, EXIT_NOTHING, EXIT_NETWORK = base.EXIT_OK, base.EXIT_MISMATCH, base.EXIT_USAGE, base.EXIT_NOTHING, base.EXIT_NETWORK
TableError = base.TableError

# The licence tokens a file may carry, and what its statement must say (a check that the token is the statement's, not a guess).
LICENCES = {
    "CC0-1.0": re.compile(r"CC0|public domain", re.IGNORECASE),
    "CC-BY-4.0": re.compile(r"cc-by-4\.0|by-attribution|CC BY 4\.0", re.IGNORECASE),
    "CC-BY-3.0": re.compile(r"cc-by-3\.0|CC BY 3\.0", re.IGNORECASE),
    "CC-BY-2.0": re.compile(r"cc-by-2\.0|CC BY 2\.0", re.IGNORECASE),
    "CC-BY": re.compile(r"by-attribution|CC BY", re.IGNORECASE),
    "CC-BY-SA": re.compile(r"share-alike|CC BY-SA|cc-by-sa", re.IGNORECASE),
    "CC-BY-SA-4.0": re.compile(r"cc-by-sa-4\.0|CC BY-SA 4\.0|share-alike", re.IGNORECASE),
    "CC-BY-SA-3.0": re.compile(r"cc-by-sa-3\.0|CC BY-SA 3\.0|share-alike", re.IGNORECASE),
}
NEEDS_ATTRIBUTION = {token for token in LICENCES if token != "CC0-1.0"}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_. -]*")


def load_table() -> Dict[str, Any]:
    """Reads and validates the table."""
    path = Path(os.environ.get("YM_DNG_OPEN") or HERE / "dng-open.json")
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise TableError(f"cannot read the table {path}: {error}") from error
    files = table.get("files")
    if not isinstance(files, list) or not files:
        raise TableError("the table has no files")
    if not re.fullmatch(r"[a-z0-9_-]+", str(table.get("dest", ""))):
        raise TableError("dest must be a plain folder name")
    budget = table.get("budget_mb")
    if not isinstance(budget, (int, float)) or budget <= 0:
        raise TableError("budget_mb must be a positive number")
    ids = set()
    total = 0
    for entry in files:
        label = entry.get("id", "?")
        for key in ("id", "maker", "model", "name", "url", "license", "license_statement", "covers"):
            if not isinstance(entry.get(key), str) or not entry[key]:
                raise TableError(f"file {label}: {key} is missing")
        if entry["id"] in ids:
            raise TableError(f"file {label}: the id is used twice")
        ids.add(entry["id"])
        if not NAME.fullmatch(entry["name"]) or ".." in entry["name"]:
            raise TableError(f"file {label}: the file name {entry['name']!r} is not a plain name")
        if not NAME.fullmatch(entry["maker"]):
            raise TableError(f"file {label}: the maker is not a plain name")
        if not re.match(r"https://", entry["url"]) and not (os.environ.get("YM_DNG_OPEN") and entry["url"].startswith("file://")):
            raise TableError(f"file {label}: the address must be https")
        token = entry["license"]
        if token not in LICENCES:
            raise TableError(f"file {label}: the licence {token!r} is not one of {sorted(LICENCES)}")
        if not LICENCES[token].search(entry["license_statement"]):
            raise TableError(f"file {label}: the statement {entry['license_statement']!r} does not say {token}")
        if token in NEEDS_ATTRIBUTION:
            for key in ("author", "page"):
                if not isinstance(entry.get(key), str) or not entry[key].strip():
                    raise TableError(f"file {label}: a {token} file needs its {key} (attribution)")
            if not entry["page"].startswith("https://"):
                raise TableError(f"file {label}: the page must be an https address")
        if not re.fullmatch(r"[0-9a-f]{64}", str(entry.get("sha256", ""))):
            raise TableError(f"file {label}: sha256 must be 64 hex digits")
        if not isinstance(entry.get("size"), int) or entry["size"] <= 0:
            raise TableError(f"file {label}: size must be a positive integer")
        total += entry["size"]
    if total > budget * 1_000_000:
        raise TableError(f"the table holds {total / 1e6:.1f} MB, over its budget of {budget} MB")
    return table


def attribution(table: Dict[str, Any]) -> str:
    """The attribution table as Markdown."""
    lines = ["| File | Source | Author | Licence (as the source states it) |", "|---|---|---|---|"]
    for e in table["files"]:
        lines.append(f"| `{e['name']}` ({e['maker']} {e['model']}) | {e.get('page', '')} | {e.get('author', '')} | {e['license_statement']} |")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point; returns the exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    if any(a in ("-h", "--help") for a in args):
        print(__doc__)
        return EXIT_OK
    ids: List[str] = []
    max_mb: Optional[float] = None
    flags = set()
    index = 0
    while index < len(args):
        arg = args[index]
        if arg in ("--list", "--force", "--attribution"):
            flags.add(arg)
        elif arg in ("--id", "--max-mb") and index + 1 < len(args):
            index += 1
            if arg == "--id":
                ids.append(args[index])
            else:
                try:
                    max_mb = float(args[index])
                except ValueError:
                    print("error: --max-mb takes a number", file=sys.stderr)
                    return EXIT_USAGE
        else:
            print(f"error: unknown argument {arg} (see --help)", file=sys.stderr)
            return EXIT_USAGE
        index += 1
    try:
        table = load_table()
        entries = base.selected(table, ids, max_mb)
    except TableError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_USAGE
    if "--attribution" in flags:
        print(attribution(table))
        return EXIT_OK
    if "--list" in flags:
        return base.list_files(table, entries)
    return base.fetch_files(table, entries, force="--force" in flags)


if __name__ == "__main__":
    sys.exit(main())
