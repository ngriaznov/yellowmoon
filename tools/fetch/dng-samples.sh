#!/usr/bin/env bash
# The public DNG files of gate G1 (docs/38): other makers, CC0 per file, into testdata/dng/<maker>/, each pinned by SHA-256
# (tools/fetch/dng-samples.json).
#
#   tools/fetch/dng-samples.sh              download (or verify) the files and list them
#   tools/fetch/dng-samples.sh --list       verify what is already in testdata/dng against the table; no network
#   tools/fetch/dng-samples.sh --id ID      one file (repeatable); --max-mb N skips the big ones
#   tools/fetch/dng-samples.sh --force      also replace a file whose content differs from the pinned one
#   tools/fetch/dng-samples.sh --help       the long text: sources, licences, exit codes
#
# Never committed (testdata/ is git-ignored), never shipped. The tests that read them skip when they are absent.
#
# Exit codes: 0 ok, 1 a file does not match the pin (or is missing, with --list), 2 usage error or invalid table, 3 nothing found
# (--list), 4 a host cannot be reached. Needs python3 (standard library only, 3.8 or newer).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v python3 >/dev/null 2>&1; then
  echo "dng-samples.sh: python3 is required (standard library only, 3.8 or newer)" >&2
  exit 127
fi

exec python3 -I "$here/dng_samples.py" "$@"
