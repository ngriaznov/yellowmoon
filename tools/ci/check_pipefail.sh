#!/usr/bin/env bash
# Guard: every `run` step of every workflow and composite action runs with pipefail.
#
# Why: a step without `shell:` runs as `bash -e`, without pipefail, so in `check ... | tee log` the exit code of the check
# is lost and the run is green. The G1 check of the DNG reader printed FAILED in green runs that way. `shell: bash` runs
# as `bash --noprofile --norc -eo pipefail`.
#
# The rule does not look for pipes (they hide in quotes, `$( )` and called text); it allows no step without pipefail:
#   1. every .github/workflows/*.yml states at the top level (two-space indents):
#          defaults:
#            run:
#              shell: bash
#   2. every `shell:` in a workflow or action is exactly `bash` (composite actions must state one for every step);
#   3. nothing switches pipefail off (`set +o pipefail`).
#
#   tools/ci/check_pipefail.sh [ROOT]    ROOT holds .github (default: this repository; the self-test passes its own)
#
# Exit code 0 when all of it holds, 1 when not (each place is printed), 2 when there is no workflow to read.
set -euo pipefail

root="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
shopt -s nullglob
workflows=("$root"/.github/workflows/*.yml "$root"/.github/workflows/*.yaml)
actions=("$root"/.github/actions/*/action.yml "$root"/.github/actions/*/action.yaml)
if [ "${#workflows[@]}" = 0 ]; then
  echo "check_pipefail.sh: no workflow under $root/.github/workflows" >&2
  exit 2
fi

has_default() {
  awk '
    /^defaults:[[:space:]]*(#.*)?$/ { d = 1; r = 0; next }
    /^[^[:space:]#]/ { d = 0 }
    d && /^  run:[[:space:]]*(#.*)?$/ { r = 1; next }
    d && /^  [^[:space:]#]/ { r = 0 }
    d && r && /^    shell:[[:space:]]+bash[[:space:]]*(#.*)?$/ { found = 1 }
    END { exit !found }
  ' "$1"
}

fails=0
for f in "${workflows[@]}"; do
  if ! has_default "$f"; then
    echo "${f#"$root"/}: no top-level 'defaults: run: shell: bash', so its steps run without pipefail" >&2
    fails=1
  fi
done

for f in "${workflows[@]}" "${actions[@]}"; do
  bad="$(awk '
    /^[[:space:]]*#/ { next }
    /set[[:space:]]+\+o[[:space:]]+pipefail/ { print FNR ": " $0; next }
    /[{,][[:space:]]*shell:/ { print FNR ": " $0; next }
    /^[[:space:]]*(-[[:space:]]+)?shell:/ {
      v = $0
      sub(/^[[:space:]]*(-[[:space:]]+)?shell:[[:space:]]*/, "", v)
      sub(/(^|[[:space:]]+)#.*$/, "", v)
      sub(/[[:space:]]+$/, "", v)
      if (v != "bash") print FNR ": " $0
    }
  ' "$f")"
  if [ -n "$bad" ]; then
    while IFS= read -r line; do
      echo "${f#"$root"/}:$line    <- only 'shell: bash' runs with pipefail" >&2
    done <<<"$bad"
    fails=1
  fi
done

if [ "$fails" != 0 ]; then
  exit 1
fi
echo "check_pipefail.sh: ${#workflows[@]} workflows and ${#actions[@]} actions, every step runs with pipefail"
