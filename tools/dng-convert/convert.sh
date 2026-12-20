#!/usr/bin/env bash
# Run Adobe DNG Converter (macOS) over a folder of ARWs, once per option set. Test-time tool only (docs/38 s13, docs/14).
#   convert.sh <raw-dir> <out-root> [extra option sets, each "name|options"]
# Every file in <raw-dir> is converted, whatever its extension (the converter needs the original one).
# ONLY_SETS (semicolon-separated set names; empty or unset means all) limits the run to the named sets.
# Output: <out-root>/<set>/<stem>.dng and <out-root>/convert.log (one line per conversion).
set -uo pipefail
in="$1"; out="$2"; shift 2
app="/Applications/Adobe DNG Converter.app/Contents/MacOS/Adobe DNG Converter"
sets=(
  "default|-c"
  "uncompressed|-u"
  "linear|-l"
  "lossy|-c -lossy"
  "embed|-c -e"
  "oldcompat|-c -cr2.4 -dng1.1"
  "dng17|-c -dng1.7"
  "jxl|-c -dng1.7.1 -jxl"
  "cr16|-c -cr16.0"
)
for extra in "$@"; do sets+=("$extra"); done
mkdir -p "$out"
log="$out/convert.log"; : > "$log"
for spec in "${sets[@]}"; do
  name="${spec%%|*}"; opts="${spec#*|}"
  if [ -n "${ONLY_SETS:-}" ]; then
    case ";${ONLY_SETS};" in *";${name};"*) ;; *) continue ;; esac
  fi
  mkdir -p "$out/$name"
  for f in "$in"/*; do
    [ -f "$f" ] || continue
    base="$(basename "$f")"
    stem="${base%.*}"
    dng="$out/$name/$stem.dng"
    start=$(date +%s)
    # shellcheck disable=SC2086
    "$app" $opts -d "$out/$name" "$f" >"$out/$name/$stem.stdout" 2>&1
    rc=$?
    # The converter may hand the work to a background process: wait for the file to appear and stop growing.
    last=-1
    for _ in $(seq 1 120); do
      if [ -f "$dng" ]; then
        size=$(stat -f %z "$dng" 2>/dev/null || echo 0)
        if [ "$size" = "$last" ] && [ "$size" -gt 0 ]; then break; fi
        last=$size
      fi
      sleep 2
    done
    if [ -f "$dng" ]; then st=ok; else st=missing; fi
    echo "$name $stem rc=$rc $st size=$(stat -f %z "$dng" 2>/dev/null || echo 0) seconds=$(( $(date +%s) - start )) opts=[$opts]" | tee -a "$log"
  done
done
