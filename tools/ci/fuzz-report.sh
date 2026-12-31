#!/usr/bin/env bash
# The one table of a fuzzing campaign (M4-05): every result.json under a folder, against the legs that should be there.
# A leg with no result (the job was cancelled, timed out or lost its runner) fails as a finding does.
#
# Usage: tools/ci/fuzz-report.sh FOLDER MATRIX_JSON     MATRIX_JSON as `fuzz-targets.sh matrix` prints it; two legs each
set -euo pipefail

folder="$1"
matrix="$2"
results="$(find "$folder" -name result.json -exec cat {} + | jq -sc .)"
table="$(jq -rn --argjson want "$matrix" --argjson got "$results" '
  ["| target | legs | seconds | executions | coverage at the end | findings | memory stops | slow units | result |", "|---|---|---|---|---|---|---|---|---|"]
  + [ $want[] as $w
      | ([$got[] | select(.crate == $w.crate and .target == $w.target)] | sort_by(.leg)) as $r
      | ([$r[].growth] | add // 0) as $stops
      | "| \($w.crate)/\($w.target) | \($r | length) of 2 | \([$r[].seconds] | add // 0) | \([$r[].execs] | add // 0) | \($r[-1].cov_end // "-") | \([$r[].findings] | add // 0) | \($stops) | \([$r[].slow] | add // 0) | \(if ($r | length) < 2 then "NOT COMPLETE" elif all($r[]; .ok) then "clean" else "FAILED" end)\(if $stops > 0 then ", \($stops) memory stop(s)" else "" end) |"
    ] | .[]')"
printf '## Fuzzing campaign\n\n%s\n' "$table" | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}"
if grep -Eq 'NOT COMPLETE|FAILED' <<<"$table"; then exit 1; fi
