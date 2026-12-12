#!/usr/bin/env bash
# The public Sony raws of the Object Removal full-resolution bench (OR-02b, docs/37 section 3.6): the files of
# tools/eval/removal/removal-fullres-raws.tsv from raw.pixls.us (CC0 1.0 per file, from the site's licence column), into
# testdata/removal-fullres/raw/, each checked against its SHA-256 pin. Evaluation only: nothing is committed or shipped.
#
#   tools/fetch/removal-fullres.sh            download what is missing
#   tools/fetch/removal-fullres.sh --verify   check what is on disk against the pins; download nothing
#
# YM_TESTDATA=/path moves testdata/. Exit codes: 0 ok, 1 a download or a file failed its check, 2 usage, 127 curl is missing.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
testdata="${YM_TESTDATA:-$root/testdata}"
dest="$testdata/removal-fullres/raw"
tsv="$root/tools/eval/removal/removal-fullres-raws.tsv"
verify=0
case "${1:-}" in
  "") ;;
  --verify) verify=1 ;;
  -h|--help) sed -n '2,10p' "${BASH_SOURCE[0]}"; exit 0 ;;
  *) echo "removal-fullres.sh: unknown argument $1" >&2; exit 2 ;;
esac
command -v curl >/dev/null 2>&1 || { echo "removal-fullres.sh: curl is required" >&2; exit 127; }
sha256_of() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
mkdir -p "$dest"
while IFS=$'\t' read -r id model _mp _uploaded pin url; do
  case "$id" in ''|\#*) continue ;; esac
  out="$dest/$id-$model.ARW"
  if [ -f "$out" ] && [ "$(sha256_of "$out")" = "$pin" ]; then continue; fi
  [ "$verify" = 1 ] && { echo "removal-fullres.sh: $out is missing or does not match its pin" >&2; exit 1; }
  curl -fsL --retry 4 --retry-delay 3 -A "yellowmoon-eval" -o "$out.part" "$url" || { rm -f "$out.part"; echo "removal-fullres.sh: could not download $url" >&2; exit 1; }
  got="$(sha256_of "$out.part")"
  if [ "$got" != "$pin" ]; then rm -f "$out.part"; echo "removal-fullres.sh: $url has SHA-256 $got, the pin is $pin; nothing was kept" >&2; exit 1; fi
  mv "$out.part" "$out"
  sleep 1
done < "$tsv"
