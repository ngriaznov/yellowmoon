#!/usr/bin/env bash
# The public Fujifilm RAF files of the RAF tests (docs/39 section 7): CC0 per file, into testdata/raf/, each pinned by SHA-256
# (tools/fetch/raf-samples.json).
#
#   tools/fetch/raf-samples.sh              download (or verify) the set for every change (7 files, 264 MB)
#   tools/fetch/raf-samples.sh --set all    also the nightly set (--set nightly: only that one; 25 files, 1.4 GB)
#   tools/fetch/raf-samples.sh --list       verify what is already in testdata/raf against the table; no network
#   tools/fetch/raf-samples.sh --id ID      one file (repeatable); --max-mb N skips the big ones
#   tools/fetch/raf-samples.sh --force      also replace a file whose content differs from the pinned one
#   tools/fetch/raf-samples.sh --help       the long text: sources, licences, exit codes
#
# Never committed (testdata/ is git-ignored), never shipped. The tests that read them skip when they are absent.
#
# Exit codes: 0 ok, 1 a file does not match the pin (or is missing, with --list), 2 usage error or invalid table, 3 nothing found
# (--list), 4 a host cannot be reached. Needs python3 (standard library only, 3.8 or newer).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v python3 >/dev/null 2>&1; then
  echo "raf-samples.sh: python3 is required (standard library only, 3.8 or newer)" >&2
  exit 127
fi

exec python3 -I "$here/raf_samples.py" "$@"
