#!/usr/bin/env bash
# Makes the converter files the CI tests read, on a macOS runner (the `dng-converted` job of ci.yml), and checks their pixel hashes.
#   ci-files.sh OUT [VERSION]
# Fetches the CC0 raw files of inputs-layouts.json and inputs-four-colour.json (SHA-256 checked), installs Adobe DNG Converter
# VERSION (default 19_0), converts them with the option sets `default` (-c) and `linear` (-l), moves the DNGs to
# OUT/<set>/<id>.dng and compares the hash of every file's main raw IFD (pixel_hash.py) with pixel-hashes.json. The files are never
# committed or published: Adobe's output carries Adobe's camera matrices (AGENTS.md, docs/14); CI keeps them in an Actions cache.
# Exit status is not 0 when a conversion is missing or any hash differs.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="$1"
version="${2:-19_0}"
work="$(mktemp -d "${RUNNER_TEMP:-/tmp}/dngci.XXXXXX")"

python3 -I "$here/fetch_inputs.py" "$work/raw" "$here/inputs-layouts.json" "$here/inputs-four-colour.json"
"$here/install-converter.sh" "$version"
ONLY_SETS="default;linear" "$here/convert.sh" "$work/raw" "$work/out"
if grep -q ' missing ' "$work/out/convert.log"; then
  echo "ci-files.sh: a conversion produced no file" >&2
  cat "$work/out/convert.log" >&2
  exit 1
fi

rm -rf "$out"
for set in default linear; do
  mkdir -p "$out/$set"
  for f in "$work/out/$set"/*.dng; do
    cp "$f" "$out/$set/"
  done
done
rm -rf "$work"
python3 -I "$here/pixel_hash.py" verify "$here/pixel-hashes.json" "$out" "$version"
