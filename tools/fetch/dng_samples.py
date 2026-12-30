#!/usr/bin/env python3
"""The public DNG files for the DNG input tests, pinned by SHA-256 (Python standard library only).

Use the wrapper ``dng-samples.sh``; it checks for python3 and runs this file in isolated mode.

    tools/fetch/dng-samples.sh              download (or verify) the files into testdata/dng/<maker>/
    tools/fetch/dng-samples.sh --list       verify what is on disk against the table; no network
    tools/fetch/dng-samples.sh --force      also replace a file whose content differs from the pinned one
    tools/fetch/dng-samples.sh --id ID      only the named file (repeatable)
    tools/fetch/dng-samples.sh --max-mb N   skip files larger than N megabytes
    tools/fetch/dng-samples.sh --help

These are the files of gate G1 of docs/38 (decoded samples against LibRaw and rawler): DNGs from makers other than Sony, as
RawDB (rawdb.dnglab.org) holds them, each under the licence RawDB states for the file (CC0 1.0, read from the ``license`` field of
the API answer when the table was made; ``dng-samples.json`` repeats it). Uncompressed and lossless JPEG, CFA and LinearRaw, strips
and tiles, with and without ``ActiveArea`` and ``DefaultCrop``. DN-13 extends the table.

Each file is downloaded from ``<download_base>/<maker>/<model>/<path>`` (RawDB redirects to its object store), and its size and
SHA-256 are checked against the table before it is written (to a ``.part`` file first, then renamed). A file that is already there
with the pinned SHA-256 needs no network. A file that differs is never replaced without --force. Other files in the folder are never
touched. The files are never committed (testdata/ is git-ignored) and never shipped.

Environment: YM_TESTDATA=/path moves testdata/. YM_DNG_SAMPLES=/path/to/table.json replaces the table (the unit test uses a folder
read through file://; same schema). Exit codes: 0 ok, 1 a file does not match the pin (or, with --list, is missing), 2 usage error or
invalid table, 3 nothing found (--list), 4 a host cannot be reached.

A file that cannot be fetched does not stop the run: the other files are fetched, and every file that is not there is named at the
end. A host that failed (no answer, or a 5xx one) for two files in a row is not asked for the rest.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

EXIT_OK, EXIT_MISMATCH, EXIT_USAGE, EXIT_NOTHING, EXIT_NETWORK = 0, 1, 2, 3, 4

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_BASE = "https://rawdb.dnglab.org/api/download"
ALLOWED_LICENCES = ("CC0 1.0",)
GIVE_UP_AFTER = 2  # files in a row a host may fail before its other files are skipped


class TableError(Exception):
    """The table is not valid."""


class FetchError(Exception):
    """A download failed (the host, the network or a proxy refused it)."""

    def __init__(self, message: str, answered: bool = False) -> None:
        super().__init__(message)
        self.answered = answered  # the host is there and refused this one file (a 4xx answer)


def load_table() -> Dict[str, Any]:
    """Reads and validates the table."""
    path = Path(os.environ.get("YM_DNG_SAMPLES") or HERE / "dng-samples.json")
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise TableError(f"cannot read the table {path}: {error}") from error
    files = table.get("files")
    if not isinstance(files, list) or not files:
        raise TableError("the table has no files")
    if not re.fullmatch(r"[a-z0-9_-]+", str(table.get("dest", ""))):
        raise TableError("dest must be a plain folder name")
    ids = set()
    for entry in files:
        label = entry.get("id", "?")
        for key in ("id", "maker", "model", "path", "name", "license"):
            if not isinstance(entry.get(key), str) or not entry[key]:
                raise TableError(f"file {label}: {key} is missing")
        if entry["id"] in ids:
            raise TableError(f"file {label}: the id is used twice")
        ids.add(entry["id"])
        name = entry["name"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_. -]*", name) or ".." in name:
            raise TableError(f"file {label}: the file name {name!r} is not a plain name")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_. -]*", entry["maker"]):
            raise TableError(f"file {label}: the maker is not a plain name")
        if "\\" in entry["path"] or ".." in entry["path"].split("/") or entry["path"].startswith("/"):
            raise TableError(f"file {label}: the path is not a relative path")
        if entry["license"] not in ALLOWED_LICENCES:
            raise TableError(f"file {label}: the licence {entry['license']!r} is not one of {ALLOWED_LICENCES}")
        if not re.fullmatch(r"[0-9a-f]{64}", str(entry.get("sha256", ""))):
            raise TableError(f"file {label}: sha256 must be 64 hex digits")
        if not isinstance(entry.get("size"), int) or entry["size"] <= 0:
            raise TableError(f"file {label}: size must be a positive integer")
    return table


def sha256_of_file(path: Path) -> str:
    """SHA-256 of a file as hex, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def testdata_root() -> Path:
    """``testdata/`` of the checkout, or YM_TESTDATA."""
    return Path(os.environ.get("YM_TESTDATA") or REPO / "testdata")


def target_of(table: Dict[str, Any], entry: Dict[str, Any]) -> Path:
    """Where a file goes: ``testdata/dng/<maker>/<name>``; ``testdata/<dest>/<name>`` for a table marked ``flat``."""
    folder = testdata_root() / table["dest"]
    return folder / entry["name"] if table.get("flat") else folder / entry["maker"] / entry["name"]


def status_of(path: Path, entry: Dict[str, Any]) -> str:
    """``missing``, ``ok`` (the pinned content) or ``differs``."""
    if not path.is_file():
        return "missing"
    if path.stat().st_size != entry["size"]:
        return "differs"
    return "ok" if sha256_of_file(path) == entry["sha256"] else "differs"


def file_url(table: Dict[str, Any], entry: Dict[str, Any]) -> str:
    """The download address of one file (an entry with its own ``url``, as in ``dng-open.json``, uses that)."""
    if entry.get("url"):
        return entry["url"]
    base = (table.get("download_base") or DEFAULT_BASE).rstrip("/")
    return base + "/" + "/".join(urllib.parse.quote(part) for part in [entry["maker"], entry["model"], *entry["path"].split("/")])


def download_to(url: str, part: Path, timeout: float = 120.0, retries: int = 3) -> None:
    """Streams ``url`` into ``part``. Network errors and 5xx answers are retried; a 4xx answer is not."""
    last: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response, part.open("wb") as out:  # noqa: S310 (https, or file://)
                for block in iter(lambda: response.read(1 << 20), b""):
                    out.write(block)
            return
        except urllib.error.HTTPError as error:
            last = error
            if error.code < 500:
                break
        except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError) as error:
            last = error
            if url.startswith("file:"):
                break
        time.sleep(0.5 * attempt)
    raise FetchError(f"{url}: {last}", answered=isinstance(last, urllib.error.HTTPError) and last.code < 500)


def selected(table: Dict[str, Any], ids: List[str], max_mb: Optional[float]) -> List[Dict[str, Any]]:
    """The entries the command line asks for."""
    entries = table["files"]
    if ids:
        known = {e["id"] for e in entries}
        unknown = [i for i in ids if i not in known]
        if unknown:
            raise TableError(f"no file with the id {unknown[0]}")
        entries = [e for e in entries if e["id"] in ids]
    if max_mb is not None:
        entries = [e for e in entries if e["size"] <= max_mb * 1_000_000]
    return entries


def list_files(table: Dict[str, Any], entries: List[Dict[str, Any]]) -> int:
    """``--list``: verify what is on disk against the table. No network."""
    ok = 0
    bad: List[str] = []
    for entry in entries:
        state = status_of(target_of(table, entry), entry)
        if state == "ok":
            ok += 1
        else:
            bad.append(f"{entry['id']} ({'missing' if state == 'missing' else 'differs from the pinned file'})")
    print(f"{ok} of {len(entries)} files verified in {testdata_root() / table['dest']}")
    if bad:
        print("not verified: " + ", ".join(bad))
    if ok == 0:
        print(f"Nothing found. Run {table.get('script', 'tools/fetch/dng-samples.sh')} to download the files.")
        return EXIT_NOTHING
    return EXIT_MISMATCH if bad else EXIT_OK


def fetch_files(table: Dict[str, Any], entries: List[Dict[str, Any]], force: bool) -> int:
    """The default action: download what is missing and verify everything."""
    mismatches = network = fresh = present = 0
    failed_in_a_row: Dict[str, int] = {}  # by host
    for entry in entries:
        target = target_of(table, entry)
        state = status_of(target, entry)
        if state == "ok":
            present += 1
            continue
        if state == "differs" and not force:
            mismatches += 1
            print(f"error: {target} is not the pinned file (size or SHA-256 differs); it is left alone. Use --force to replace it.", file=sys.stderr)
            continue
        url = file_url(table, entry)
        host = urllib.parse.urlsplit(url).netloc
        failures = failed_in_a_row.get(host, 0)
        if failures >= GIVE_UP_AFTER:
            network += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        try:
            try:
                download_to(url, part, retries=1 if failures else 3)
            except FetchError as error:
                network += 1
                print(f"error: cannot fetch {entry['id']}: {error}", file=sys.stderr)
                failed_in_a_row[host] = 0 if error.answered else failures + 1
                if failed_in_a_row[host] == GIVE_UP_AFTER:
                    print(f"error: giving up on the host {host or '(local files)'}: its other files are not tried", file=sys.stderr)
                continue
            failed_in_a_row[host] = 0
            if part.stat().st_size != entry["size"] or sha256_of_file(part) != entry["sha256"]:
                mismatches += 1
                print(f"error: {entry['id']} from {url} is not the pinned file (got {part.stat().st_size} bytes); nothing was written for it.", file=sys.stderr)
                continue
            os.replace(part, target)
            fresh += 1
        finally:
            if part.exists():
                part.unlink()
    missing = [e["id"] for e in entries if status_of(target_of(table, e), e) != "ok"]
    have = len(entries) - len(missing)
    print(f"{have} of {len(entries)} files verified in {testdata_root() / table['dest']} ({fresh} downloaded, {present} already there)")
    if missing:
        print("not verified: " + ", ".join(missing), file=sys.stderr)
    if mismatches:
        return EXIT_MISMATCH
    return EXIT_NETWORK if network else EXIT_OK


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
        if arg in ("--list", "--force"):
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
        entries = selected(table, ids, max_mb)
    except TableError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_USAGE
    if "--list" in flags:
        return list_files(table, entries)
    return fetch_files(table, entries, force="--force" in flags)


if __name__ == "__main__":
    sys.exit(main())
