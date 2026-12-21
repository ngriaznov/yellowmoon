#!/usr/bin/env bash
# The openly licensed DNG files of the DNG edge-case tests (docs/38 section 36, DN-15): CC0, CC BY and CC BY-SA (Tier 2 of
# docs/test-photo-sources.md), into testdata/dng-open/<maker>/, each pinned by SHA-256 (tools/fetch/dng-open.json) with its licence
# statement, author and page.
#
#   tools/fetch/dng-open.sh              download (or verify) the files and list them
#   tools/fetch/dng-open.sh --list       verify what is already in testdata/dng-open against the table; no network
#   tools/fetch/dng-open.sh --id ID      one file (repeatable); --max-mb N skips the big ones
#   tools/fetch/dng-open.sh --force      also replace a file whose content differs from the pinned one
#   tools/fetch/dng-open.sh --attribution  print the attribution table
#   tools/fetch/dng-open.sh --help       the long text: sources, licences, exit codes
#
# Never committed (testdata/ is git-ignored), never shipped. The tests that read them skip when YM_DNG_OPEN_DIR is not set
# and fail when it is set and a file is missing.
#
# Exit codes: 0 ok, 1 a file does not match the pin (or is missing, with --list), 2 usage error or invalid table, 3 nothing found
# (--list), 4 a host cannot be reached. Needs python3 (standard library only, 3.8 or newer).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v python3 >/dev/null 2>&1; then
  echo "dng-open.sh: python3 is required (standard library only, 3.8 or newer)" >&2
  exit 127
fi

exec python3 -I "$here/dng_open.py" "$@"
