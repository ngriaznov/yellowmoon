#!/usr/bin/env bash
# One leg of the fuzzing campaign (M4-05, fuzz-campaign.yml): one target for FUZZ_SECONDS, from the corpus in
# crates/$CRATE/fuzz/corpus/$TARGET, which it leaves merged for the next leg. Build the target first (cargo fuzz build).
#
# libFuzzer runs as an ordinary single process, as in the nightly job, but in segments: after each one the corpus is merged
# (cargo fuzz cmin) and a new process starts, so that the memory that the in-process corpus and the sanitizer take does not add
# up over hours and fail -rss_limit_mb on its own. A crash ends a segment, not the leg: the input is set aside, run again alone
# to get its backtrace, taken out of the corpus, and fuzzing goes on for the time that is left.
# (Not `-fork` with `-ignore_crashes`: libFuzzer calls fork mode experimental and it has another log format.)
#
# Environment: CRATE, TARGET, FUZZ_SECONDS, OUT (a folder for result.json and findings/); optional DICT, THREADS, MALLOC_MB
# (tools/ci/fuzz-targets.json), LEG, SEGMENT_SECONDS (3600), GITHUB_STEP_SUMMARY.
# Exit: 0 clean; 1 a finding, or the fuzzer did not do its time.
set -uo pipefail

: "${CRATE:?}" "${TARGET:?}" "${FUZZ_SECONDS:?}" "${OUT:?}"
LEG="${LEG:-1}"
SEGMENT_SECONDS="${SEGMENT_SECONDS:-3600}"
MAX_CRASHES=50     # a shallow bug is found again and again; more inputs say nothing new
MAX_GROWTH=10      # this many memory stops that no input causes means the target cannot be fuzzed as it is
MAX_BROKEN=3       # exits with no input: the harness does not run

# The limits of the nightly job (ci.yml).
limits=(-rss_limit_mb=2048 -timeout=20)
if [ -n "${MALLOC_MB:-}" ]; then limits+=("-malloc_limit_mb=$MALLOC_MB"); fi
run_args=("${limits[@]}" -print_final_stats=1)
if [ -n "${DICT:-}" ]; then run_args+=("-dict=$DICT"); fi
export RAYON_NUM_THREADS="${THREADS:-}"

mkdir -p "$OUT/findings" "$OUT/slow"
OUT="$(cd "$OUT" && pwd)"
cd "$(dirname "${BASH_SOURCE[0]}")/../../crates/$CRATE" || exit 1
corpus="fuzz/corpus/$TARGET"
artifacts="fuzz/artifacts/$TARGET"
mkdir -p "$corpus" "$artifacts"

count_files() { find "$1" -type f | wc -l; }
bytes_of() { du -sb "$1" | cut -f1; }

start_files="$(count_files "$corpus")"
start_bytes="$(bytes_of "$corpus")"
fuzzed=0 execs=0 cov_start="" cov_end="" crashes=0 growth=0 broken=0 slow=0 segments=0
findings=()   # one line each: kind, file, whether it happens again
deadline=$(($(date +%s) + FUZZ_SECONDS + 1800))

# Takes what libFuzzer wrote since the last call. $1: the log of the run that wrote it. Sets `taken`.
collect() {
  local log="$1" file name kind again replay hash seed
  taken=0
  for file in "$artifacts"/*; do
    [ -f "$file" ] || continue
    name="$(basename "$file")"
    kind="${name%-*}"
    if [ "$kind" = slow-unit ]; then   # over 10 s but inside -timeout: reported, not a failure
      mv "$file" "$OUT/slow/"
      slow=$((slow + 1))
      continue
    fi
    taken=$((taken + 1))
    mv "$file" "$OUT/findings/$name"
    replay="$OUT/findings/$name.txt"
    if timeout 600 cargo +nightly fuzz run "$TARGET" "$OUT/findings/$name" -- "${limits[@]}" -runs=20 >"$replay" 2>&1; then
      again=no
      { echo; echo "---- it did not happen again alone; the end of the run that found it:"; tail -n 200 "$log"; } >>"$replay"
    else
      again=yes
    fi
    if [ "$kind" = oom ] && [ "$again" = no ] && grep -q 'out-of-memory (used:' "$log"; then
      # The whole process passed -rss_limit_mb, no single allocation did, and the input alone does not: memory that added up.
      growth=$((growth + 1))
      findings+=("memory-growth $name $again")
    else
      crashes=$((crashes + 1))
      findings+=("$kind $name $again")
    fi
    echo "::group::$TARGET: $name (happens again alone: $again)"
    tail -n 80 "$replay"
    echo "::endgroup::"
    # Out of the corpus, or the next process would stop on it while loading.
    hash="$(sha1sum "$OUT/findings/$name" | cut -d' ' -f1)"
    for seed in "$corpus"/*; do
      if [ -f "$seed" ] && [ "$(sha1sum "$seed" | cut -d' ' -f1)" = "$hash" ]; then rm -f "$seed"; fi
    done
  done
}

while [ "$fuzzed" -lt "$FUZZ_SECONDS" ] && [ "$(date +%s)" -lt "$deadline" ]; do
  segment=$((FUZZ_SECONDS - fuzzed))
  if [ "$segment" -gt "$SEGMENT_SECONDS" ]; then segment="$SEGMENT_SECONDS"; fi
  segments=$((segments + 1))
  log="$OUT/segment.log"
  began="$(date +%s)"
  # NEW and REDUCE lines are counted and dropped: hours of them are hundreds of megabytes of log.
  timeout -k 30 $((segment + 900)) cargo +nightly fuzz run "$TARGET" -- "${run_args[@]}" "-max_total_time=$segment" 2>&1 |
    awk -v stats="$OUT/segment.stats" '
      /^#[0-9]+/ {
        n = substr($1, 2) + 0; if (n > execs) execs = n
        for (i = 2; i < NF; i++) if ($i == "cov:") { cov = $(i + 1); if (first == "") first = cov }
      }
      /^stat::number_of_executed_units:/ { execs = $2 }
      !/^#[0-9]+[ \t]+(NEW|REDUCE|RELOAD)/ && !/NEW_FUNC/ { print; fflush() }
      END { print execs + 0, first + 0, cov + 0 > stats }' | tee "$log"
  status="${PIPESTATUS[0]}"
  took=$(($(date +%s) - began))
  if [ "$took" -lt 1 ]; then took=1; fi
  fuzzed=$((fuzzed + took))
  read -r n first last <"$OUT/segment.stats"
  execs=$((execs + n))
  if [ -z "$cov_start" ] && [ "$first" != 0 ]; then cov_start="$first"; fi
  if [ "$last" != 0 ]; then cov_end="$last"; fi

  collect "$log"
  if [ "$status" != 0 ] && [ "$taken" = 0 ]; then
    broken=$((broken + 1))
    echo "::warning title=$TARGET::libFuzzer ended with status $status and no input"
  fi

  # Merge: keeps the smallest set with the same coverage, for the next process and the next leg. A failed merge changes nothing.
  timeout -k 30 900 cargo +nightly fuzz cmin "$TARGET" -- "${limits[@]}" >"$OUT/merge.log" 2>&1 ||
    { echo "::warning title=$TARGET::the corpus merge failed; the corpus is as it was"; tail -n 30 "$OUT/merge.log"; }
  collect "$OUT/merge.log"

  if [ "$crashes" -ge "$MAX_CRASHES" ] || [ "$growth" -ge "$MAX_GROWTH" ] || [ "$broken" -ge "$MAX_BROKEN" ]; then
    echo "::warning title=$TARGET::leg stopped early: $crashes findings, $growth memory stops, $broken exits with no input"
    break
  fi
done

end_files="$(count_files "$corpus")"
end_bytes="$(bytes_of "$corpus")"
ok=true
why=()
if [ "$crashes" -gt 0 ]; then ok=false; why+=("$crashes finding(s)"); fi
if [ "$broken" -gt 0 ]; then ok=false; why+=("$broken run(s) ended with an error and no input"); fi
if [ "$growth" -ge "$MAX_GROWTH" ]; then ok=false; why+=("stopped for memory $growth times"); fi
# The last seconds of a segment may go missing to rounding; anything more is a leg that did not do its time.
if [ "$fuzzed" -lt $((FUZZ_SECONDS * 95 / 100)) ]; then ok=false; why+=("only $fuzzed of $FUZZ_SECONDS s fuzzed"); fi

jq -n --arg crate "$CRATE" --arg target "$TARGET" --argjson leg "$LEG" --argjson ok "$ok" \
  --argjson seconds "$fuzzed" --argjson asked "$FUZZ_SECONDS" --argjson execs "$execs" --argjson segments "$segments" \
  --argjson cov_start "${cov_start:-0}" --argjson cov_end "${cov_end:-0}" \
  --argjson start_files "$start_files" --argjson start_bytes "$start_bytes" \
  --argjson files "$end_files" --argjson bytes "$end_bytes" \
  --argjson findings "$crashes" --argjson growth "$growth" --argjson slow "$slow" --argjson broken "$broken" \
  '$ARGS.named' >"$OUT/result.json"

verdict=FAILED
if [ "$ok" = true ]; then verdict=clean; fi
if [ "$growth" -gt 0 ]; then verdict="$verdict, $growth memory stop(s)"; fi
{
  echo "### $CRATE/$TARGET, leg $LEG: $verdict"
  echo
  echo "| seconds fuzzed | executions | coverage start -> end | corpus start -> end (files, bytes) | processes | findings | memory stops | slow units |"
  echo "|---|---|---|---|---|---|---|---|"
  echo "| $fuzzed of $FUZZ_SECONDS | $execs | ${cov_start:-0} -> ${cov_end:-0} | $start_files, $start_bytes -> $end_files, $end_bytes | $segments | $crashes | $growth | $slow |"
  if [ "${#why[@]}" -gt 0 ]; then printf '\nFailed: %s\n' "$(IFS=';'; echo "${why[*]}")"; fi
  if [ "${#findings[@]}" -gt 0 ]; then
    printf '\n| finding | file | happens again alone |\n|---|---|---|\n'
    for line in "${findings[@]}"; do
      read -r kind name again <<<"$line"
      echo "| $kind | $name | $again |"
    done
  fi
  echo
} | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}"
rm -f "$OUT/segment.log" "$OUT/segment.stats" "$OUT/merge.log"

[ "$ok" = true ]
