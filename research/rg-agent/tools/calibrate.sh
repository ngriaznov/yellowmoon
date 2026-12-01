#!/bin/bash
# calibrate.sh <neutral-pair> <colour-pair> [run|report|validate|all]      for example: calibrate.sh p10 p9
# Renders probe graphs on the neutral pair (a neutral region and skin; example p10, sand and people) and the colour pair (colourful; example p9), measures what every
# colour control does, and writes effects.md and hue_map.json into the toolkit folder. The pairs are lines of $RG_WORK/raws.txt.
# About 140 renders at 512 px, 3 at a time: 30 to 40 minutes. Resumable (results are cached in $RG_WORK/calib/<neutral>+<colour>/results.json). Renders are deleted after measuring.
. "$(dirname "$0")/env.sh"
[ -n "$2" ] || { echo "usage: calibrate.sh <neutral-pair> <colour-pair> [run|report|validate|all]   (for example: calibrate.sh p10 p9)" >&2; exit 2; }
n=$1; c=$2
cd "$RG_WORK"
case "${3:-all}" in
  run)      python3 -I $K/tools/calibrate.py $n $c run ;;
  validate) python3 -I $K/tools/calibrate.py $n $c validate ;;
  report)   python3 -I $K/tools/calibrate.py $n $c report ;;
  all)      python3 -I $K/tools/calibrate.py $n $c run && python3 -I $K/tools/calibrate.py $n $c validate && python3 -I $K/tools/calibrate.py $n $c report ;;
  *)        echo "unknown step $3 (run, report, validate or all)" >&2; exit 2 ;;
esac
