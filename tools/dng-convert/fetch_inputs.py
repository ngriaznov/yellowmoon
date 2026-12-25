#!/usr/bin/env python3
"""Downloads the CC0 raw files that name Adobe DNG Converter's inputs, each checked against its SHA-256 (Python standard library
and curl). Shared by `.github/workflows/dng-convert.yml` and `ci-files.sh`, so there is one implementation.

    python3 -I tools/dng-convert/fetch_inputs.py OUT_DIR INPUTS.json [INPUTS.json ...]

Each entry of ``inputs`` has ``id``, ``model``, ``path``, ``size``, ``sha256`` and optionally ``maker`` (Sony when absent, as in
``inputs.json``) and ``url`` (the file's own address when it is not on rawdb.dnglab.org; ``maker``, ``model`` and ``path``
then only name it). The file is written to ``OUT_DIR/<id><extension of path>``, keeping the original extension (the converter needs it).
Exit codes: 0 ok, 1 a download failed or a hash differs, 2 usage error.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import urllib.parse
from pathlib import Path


def main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    for inputs_file in argv[1:]:
        for entry in json.loads(Path(inputs_file).read_text(encoding="utf-8"))["inputs"]:
            if entry["id"] in seen:
                print(f"error: the id {entry['id']} is used by two inputs files", file=sys.stderr)
                return 1
            seen.add(entry["id"])
            url = entry.get("url") or "https://rawdb.dnglab.org/api/download/%s/%s/%s" % (
                urllib.parse.quote(entry.get("maker", "Sony")),
                urllib.parse.quote(entry["model"]),
                urllib.parse.quote(entry["path"]),
            )
            dest = out / ("%s%s" % (entry["id"], os.path.splitext(entry["path"])[1] or ".ARW"))
            subprocess.run(["curl", "-sSL", "--retry", "4", "--retry-delay", "5", "-o", str(dest), url], check=True)
            digest = hashlib.sha256(dest.read_bytes()).hexdigest()
            ok = digest == entry["sha256"]
            print(entry["id"], entry["model"], entry["size"], "sha256", "ok" if ok else "MISMATCH " + digest)
            if not ok:
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
