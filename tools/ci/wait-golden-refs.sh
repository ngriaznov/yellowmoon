#!/usr/bin/env bash
# Waits for the cache of golden reference pictures that the `golden` job of ci.yml saves at its end (intel.yml).
# Returns as soon as the cache is there, or when waiting cannot help: the golden job of every CI run for this commit
# ended without success, no CI run for it exists after the grace period, or the time limit is reached. It always exits 0:
# the golden check that follows reports a missing reference itself.
#
# Usage: wait-golden-refs.sh <cache key>
# Environment: GH_TOKEN (actions: read), GITHUB_REPOSITORY, GITHUB_SHA, GITHUB_REF, DEFAULT_BRANCH;
# WAIT_LIMIT, WAIT_GRACE and WAIT_POLL in seconds. Runs on macOS's bash 3.2.
set -uo pipefail

key=$1
repo=$GITHUB_REPOSITORY
ref=$GITHUB_REF
default=${DEFAULT_BRANCH:-main}
limit=${WAIT_LIMIT:-5400}
grace=${WAIT_GRACE:-900}
poll=${WAIT_POLL:-60}
start=$SECONDS
after_success=0

# A run can restore a cache saved on its own ref or on the default branch, and no other.
cached() {
  local n
  n=$(gh api "repos/$repo/actions/caches?key=$key&per_page=100" |
    jq --arg k "$key" --arg a "$ref" --arg b "refs/heads/$default" \
      '[.actions_caches[] | select(.key == $k and (.ref == $a or .ref == $b))] | length') || return 1
  [ "$n" -gt 0 ]
}

# Prints one of: none (no CI run), alive (a golden job can still succeed), success, failed, unknown (the API failed).
# Pull request runs are left out: their caches are saved on the merge ref, which this run cannot read.
golden_state() {
  local runs id status job state=failed
  runs=$(gh api "repos/$repo/actions/workflows/ci.yml/runs?head_sha=$GITHUB_SHA&per_page=100" |
    jq -r --arg a "${ref#refs/heads/}" --arg b "$default" \
      '.workflow_runs[] | select(.event != "pull_request" and (.head_branch == $a or .head_branch == $b)) | "\(.id):\(.status)"') ||
    { echo unknown; return; }
  [ -n "$runs" ] || { echo none; return; }
  for id in $runs; do
    status=${id#*:}
    id=${id%%:*}
    # The conclusion of the job `golden`; empty while it runs or before it is listed (it needs dng-converted).
    job=$(gh api "repos/$repo/actions/runs/$id/jobs?filter=latest&per_page=100" |
      jq -r '.jobs[] | select(.name == "golden") | .conclusion // empty') || { echo unknown; return; }
    if [ "$job" = success ]; then
      state=success
    elif [ -z "$job" ] && [ "$status" != completed ]; then
      echo alive
      return
    fi
  done
  echo "$state"
}

while :; do
  if cached; then
    echo "The cache $key is there (after $((SECONDS - start)) s)."
    exit 0
  fi
  waited=$((SECONDS - start))
  if [ "$waited" -ge "$limit" ]; then
    echo "Stopped waiting for $key: the limit of $limit s is reached."
    exit 0
  fi
  state=$(golden_state)
  case $state in
    none)
      if [ "$waited" -ge "$grace" ]; then
        echo "Stopped waiting for $key: no CI run for $GITHUB_SHA after $waited s."
        exit 0
      fi
      ;;
    failed)
      echo "Stopped waiting for $key: the golden job of CI for $GITHUB_SHA ended without success."
      exit 0
      ;;
    success)
      # The job saves the cache before it ends; allow the list two more polls to show it.
      after_success=$((after_success + 1))
      if [ "$after_success" -gt 2 ]; then
        echo "Stopped waiting for $key: the golden job succeeded and this ref sees no such cache."
        exit 0
      fi
      ;;
  esac
  echo "Waiting for $key (CI golden: $state, $waited of $limit s)."
  sleep "$poll"
done
