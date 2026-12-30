#!/usr/bin/env bash
# Proves that tools/ci/check_pipefail.sh does what it says, on throwaway workflows in a temporary folder.
#
# Usage: tools/ci/check_pipefail_selftest.sh        (the folder is deleted on exit)
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
guard="$repo/tools/ci/check_pipefail.sh"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

top='defaults:
  run:
    shell: bash   # pipefail'
job='jobs:
  a:
    runs-on: ubuntu-latest
    steps:
      - run: false | tee log'

# workflow <text...> : the one workflow of the throwaway repository; action <shell line> : its one composite action
workflow() {
  rm -rf "$work/.github"
  mkdir -p "$work/.github/workflows" "$work/.github/actions/x"
  printf '%s\n' "$@" >"$work/.github/workflows/w.yml"
}
action() {
  printf 'runs:\n  using: composite\n  steps:\n    - run: false | tee log\n      %s\n' "$1" >"$work/.github/actions/x/action.yml"
}

fails=0
# expect <exit code> <description>
expect() {
  local want="$1" what="$2" status=0
  "$guard" "$work" >"$work/out.txt" 2>&1 || status=$?
  if [ "$want" = "$status" ]; then
    echo "ok    $what (guard exit $status)"
  else
    echo "WRONG $what: wanted $want, the guard exited $status" >&2
    cat "$work/out.txt" >&2
    fails=1
  fi
}

workflow "$top" "$job"
expect 0 "a workflow with the default"
action "shell: bash"
expect 0 "and an action with shell: bash"
action "shell: sh"
expect 1 "an action with shell: sh"
workflow "$job"
expect 1 "a pipe in a workflow without the default"
workflow "$job" "        shell: bash"
expect 1 "a shell on one step is not the default of the workflow"
workflow "jobs:" "  a:" "    defaults:" "      run:" "        shell: bash"
expect 1 "a default of one job only"
workflow "defaults:" "  run:" "    working-directory: x" "$job"
expect 1 "defaults without a shell"
workflow "$top" "$job" "        shell: bash -e {0}"
expect 1 "a step that takes another shell"
workflow "$top" "$job" "      - shell: sh" "        run: true"
expect 1 "shell as the first key of a step"
workflow "$top" "$job" "    defaults: { run: { shell: sh } }"
expect 1 "a job default in braces"
workflow "$top" "$job" "      - run: |" "          set +o pipefail" "          false | true"
expect 1 "a step that switches pipefail off"
workflow "$top" "$job" "      # the shell: sh of old" "      - run: true"
expect 0 "a comment that names a shell"
rm -rf "$work/.github"
expect 2 "no workflow at all"

if [ "$fails" != 0 ]; then
  echo "check_pipefail_selftest.sh: the guard misbehaves" >&2
  exit 1
fi
echo "check_pipefail_selftest.sh: the guard passes pipefail everywhere and fails on every way around it"
