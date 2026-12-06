#!/usr/bin/env bash
# Verify Mykyta Griaznov's own photos in testdata/readme-photos/src/ against tools/fetch/owner-photos.sha256.
#
#   tools/fetch/owner-photos.sh            say where the photos must be, then verify them
#   tools/fetch/owner-photos.sh --verify   check the files already on disk (no network)
#
# The owner removed the readme-photos branch (Git LFS) on 2026-12-06, so nothing is fetched any more and CI
# does not use these photos (it uses a public A1 file, see docs/STATUS.md). A person who has the files can copy
# them into testdata/readme-photos/src/; the local tests that read them skip when they are missing.
# The photos are © Mykyta Griaznov, all rights reserved, not Apache-2.0, and are never bundled with the app.
# Exit codes: 0 ok, 1 files missing or a checksum differs, 2 usage.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
dest="$root/testdata/readme-photos/src"
sums="$root/tools/fetch/owner-photos.sha256"

verify() {
  if [ ! -d "$dest" ]; then
    echo "owner photos: $dest does not exist" >&2
    return 1
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    (cd "$dest" && sha256sum --check --quiet "$sums")
  else
    (cd "$dest" && shasum -a 256 --check --quiet "$sums")   # macOS
  fi
}

case "${1:-}" in
  --verify) ;;
  "")
    echo "The owner's photos are no longer on GitHub: the readme-photos branch was removed on 2026-12-06." >&2
    echo "A person who has them can copy them into testdata/readme-photos/src/; they are checked now." >&2
    ;;
  *) sed -n '2,5p' "$0" >&2; exit 2 ;;
esac

verify || { echo "owner photos: missing or changed files in $dest" >&2; exit 1; }
echo "owner photos: $(wc -l < "$sums" | tr -d ' ') files verified"
