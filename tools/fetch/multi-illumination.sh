#!/usr/bin/env bash
# The test split of the MIT Multi-Illumination dataset (Murmann, Gharbi, Aittala and Durand, ICCV 2019), the JPEG set at
# mip level 2, for the Relight bench (RL-02, docs/36 section 9.1): about 30 real interiors, each lit by a flash in 25
# directions, 215 MB. Fetched from the dataset's own host into testdata/multi-illumination/ and checked against a SHA-256 pin.
#
#   tools/fetch/multi-illumination.sh            download (or verify) the archive and unpack it
#   tools/fetch/multi-illumination.sh --verify   check the archive on disk against its pin; download nothing
#   tools/fetch/multi-illumination.sh --help     this text
#
# LICENCE: the dataset page (https://projects.csail.mit.edu/illumination/) says "All data licensed under CC-BY"; MIT's DSpace
# record of the paper lists CC BY-NC-SA. Both are recorded in docs/validation-data.md. The derived albedo and shading labels
# (MID Intrinsics) are non-commercial research data and are NOT fetched or used. Evaluation only: nothing is committed
# (testdata/ is git-ignored), cached in CI or shipped.
#
# The sandbox's proxy may refuse data.csail.mit.edu; the file answers range requests, so a cut transfer resumes (curl -C -).
# YM_TESTDATA=/path moves testdata/; YM_MI_URL replaces the archive's address (tests).
# Exit codes: 0 ok, 1 a download or a file failed its check, 2 usage, 127 a required tool is missing.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
testdata="${YM_TESTDATA:-$root/testdata}"
dest="$testdata/multi-illumination"
name="multi_illumination_test_mip2_jpg.zip"
url="${YM_MI_URL:-https://data.csail.mit.edu/multilum/$name}"
size=214841949
pin="7a142f0f4dcf8c6b038f91a32eee5962a12aa68e5c4ee43adf0d3059ea0f0ce0"
mode="fetch"
for arg in "$@"; do
  case "$arg" in
    --verify) mode="verify" ;;
    -h|--help) sed -n '2,16p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "multi-illumination.sh: unknown argument $arg" >&2; exit 2 ;;
  esac
done

need() { command -v "$1" >/dev/null 2>&1 || { echo "multi-illumination.sh: $1 is required" >&2; exit 127; }; }
sha256_of() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }

archive="$dest/$name"
if [ "$mode" = "fetch" ]; then
  need curl
  mkdir -p "$dest"
  if [ ! -f "$archive" ] || [ "$(sha256_of "$archive")" != "$pin" ]; then
    echo "multi-illumination.sh: downloading $name ($size bytes)"
    curl -fL --retry 4 --retry-delay 5 -C - -o "$archive.part" "$url" || { echo "multi-illumination.sh: could not download $url" >&2; exit 1; }
    got="$(sha256_of "$archive.part")"
    if [ "$got" != "$pin" ]; then
      rm -f "$archive.part"
      echo "multi-illumination.sh: $name has SHA-256 $got, the pin is $pin; nothing was kept" >&2
      exit 1
    fi
    mv "$archive.part" "$archive"
  fi
fi
[ -f "$archive" ] || { echo "multi-illumination.sh: $archive is missing" >&2; exit 1; }
[ "$(sha256_of "$archive")" = "$pin" ] || { echo "multi-illumination.sh: $archive does not match its pin" >&2; exit 1; }
echo "multi-illumination.sh: $name matches its pin"
if [ "$mode" = "fetch" ]; then
  need unzip
  marker="$dest/scenes/.unpacked-$pin"
  if [ ! -f "$marker" ]; then
    rm -rf "$dest/scenes"
    mkdir -p "$dest/scenes"
    # The probes (chrome and grey spheres) and the materials maps are not used by the bench.
    unzip -q -o "$archive" -d "$dest/scenes" -x '*/probes/*' '*/materials_mip2.png'
    : > "$marker"
  fi
  echo "multi-illumination.sh: $(find "$dest/scenes" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ') scenes in ${dest#"$root"/}/scenes"
fi
