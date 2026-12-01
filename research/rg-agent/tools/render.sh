#!/bin/bash
# render.sh <pair> <graph.json> <out-name> [run]
# Renders the pair's raw with the graph to $RG_WORK/$RUN/<pair>/<out-name>.jpg (768 px long edge unless LONG=<px> is set) and prints the time.
# RUN is the environment variable or the optional 4th argument (default "run"). Run at most 3 renders at once. Needs RG_WORK and YM (see env.sh).
. "$(dirname "$0")/env.sh"
[ -n "$4" ] && RUN=$4
pair=$1; g=$2; name=$3; raw=$(raw_of $pair)
[ -z "$raw" ] && { echo "unknown pair $pair (see $RG_WORK/raws.txt)"; exit 2; }
d=$RG_WORK/$RUN/$pair
mkdir -p $d; t0=$(date +%s)
$YM render "$raw" --settings "$g" --format jpeg --quality 92 --long-edge ${LONG:-768} --out $d --name "$name" --overwrite > $d/$name.log 2>&1
rc=$?; echo "$name rc=$rc $(( $(date +%s) - t0 ))s -> $d/$name.jpg"
[ $rc -ne 0 ] && grep -iE "error|can't|cannot|refused" $d/$name.log | head -5
exit $rc
