#!/usr/bin/env bash
# The fuzz targets and their limits are listed once, in fuzz-targets.json. The nightly `fuzz` job (ci.yml) and the long
# campaign (fuzz-campaign.yml, M4-05) both build their matrix from it. This script checks that the list is the set of targets
# that exist, so that a new target cannot be left out of either.
#
# Usage: tools/ci/fuzz-targets.sh check              the list against crates/*/fuzz (needs jq)
#        tools/ci/fuzz-targets.sh matrix [TARGET]    check, then print the list (or one target of it) as one line of JSON
#
# `malloc_mb` is -malloc_limit_mb: one allocation above it fails the run (a small RAF cannot fill a large image). `threads` is
# RAYON_NUM_THREADS; without it rayon takes one per core.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
list=tools/ci/fuzz-targets.json

check() {
  local bad=0 listed files bins dir crate
  for dir in crates/*/fuzz; do
    crate="$(basename "$(dirname "$dir")")"
    listed="$(jq -r --arg c "$crate" '.[] | select(.crate == $c) | .target' "$list" | sort)"
    files="$(for f in "$dir"/fuzz_targets/*.rs; do basename "$f" .rs; done | sort)"
    bins="$(awk '/^\[/ { bin = ($0 == "[[bin]]") } bin && $1 == "name" { gsub(/"/, "", $3); print $3 }' "$dir/Cargo.toml" | sort)"
    if [ "$files" != "$bins" ] || [ "$files" != "$listed" ]; then
      echo "fuzz targets of $crate differ (fuzz_targets/ | Cargo.toml | $list):" >&2
      paste -d'|' <(echo "$files") <(echo "$bins") <(echo "$listed") >&2
      bad=1
    fi
  done
  # Every entry belongs to a fuzz project, no name is listed twice (artifacts are named after it), every dictionary exists.
  local crate_name dict
  while read -r crate_name dict; do
    if [ ! -d "crates/$crate_name/fuzz" ]; then echo "$list: no crates/$crate_name/fuzz" >&2; bad=1; fi
    if [ -n "$dict" ] && [ ! -f "crates/$crate_name/$dict" ]; then echo "$list: no crates/$crate_name/$dict" >&2; bad=1; fi
  done < <(jq -r '.[] | "\(.crate) \(.dict // "")"' "$list")
  if [ -n "$(jq -r '.[].target' "$list" | sort | uniq -d)" ]; then echo "$list: a target is listed twice" >&2; bad=1; fi
  return "$bad"
}

case "${1:-}" in
  check)
    check
    echo "fuzz-targets.sh: $(jq length "$list") targets, the list matches crates/*/fuzz"
    ;;
  matrix)
    check
    if [ -z "${2:-}" ]; then
      jq -c . "$list"
    elif ! jq -ce --arg t "$2" '[.[] | select(.target == $t)] | select(length == 1)' "$list"; then
      echo "fuzz-targets.sh: no target '$2'; they are: $(jq -r '[.[].target] | join(" ")' "$list")" >&2
      exit 1
    fi
    ;;
  *)
    echo "usage: $0 check | matrix [TARGET]" >&2
    exit 2
    ;;
esac
