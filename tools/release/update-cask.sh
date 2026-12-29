#!/usr/bin/env bash
# Points the Homebrew cask at a new release (release.yml, "Update Homebrew cask"; docs/12).
#
#   update-cask.sh <cask> <version> <sha256 of the dmg> <Yellowmoon.app>
#
# The `manpage` lines are written from the pages that are in the app, and the old ones are removed
# first. A cask that names a file its download does not have fails to install, so the lines only ever
# come with the release that holds the files.
set -euo pipefail

if [ "$#" -ne 4 ]; then
  echo "usage: update-cask.sh <cask> <version> <sha256> <Yellowmoon.app>" >&2
  exit 2
fi
cask=$1 version=$2 sha=$3 app=$4

export LC_ALL=C
pages=""
for page in "$app"/Contents/Resources/man/man1/*.1; do
  [ -f "$page" ] || continue
  pages+="  manpage \"#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/${page##*/}\"\n"
done

new=$(mktemp)
trap 'rm -f "$new"' EXIT
awk -v version="$version" -v sha="$sha" -v pages="$pages" '
  /^  manpage / { next }
  /^  version "/ { $0 = "  version \"" version "\""; found_version = 1 }
  /^  sha256 "/ { $0 = "  sha256 \"" sha "\""; found_sha = 1 }
  { print }
  /^  binary / { printf "%s", pages; found_binary = 1 }
  END { exit !(found_version && found_sha && found_binary) }
' "$cask" >"$new" || {
  echo "update-cask.sh: $cask has no version, sha256 or binary line" >&2
  exit 1
}
# Written into the file that is there, so that its permissions stay.
cat "$new" >"$cask"
