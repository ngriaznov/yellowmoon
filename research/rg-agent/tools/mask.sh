#!/bin/bash
# mask.sh <pair> <graph.json> <node-id> <out.png> [run]
# Shows what node <id>'s masks select (white = selected, black = not). Two probes of the same masks, a -4 EV one (shows bright areas) and a +4 EV one
# (shows dark areas), are each compared with the same probe without masks and with the node's input picture (tools/mask2img.py), so a clipped white sky or a
# black shadow shows correctly. Mid grey in the picture = unknown (the probe changes nothing there). The node's upstream nodes stay in the graph, so a Brightness
# or Colour range sees what it sees in your graph. Written under $RG_WORK/$RUN/<pair>/. Five renders, 3 at a time (about 1.5 minutes). Writes the mask and a side-by-side check picture <out>-check.jpg.
. "$(dirname "$0")/env.sh"
[ -n "$5" ] && RUN=$5
pair=$1; g=$2; id=$3; out=$4
d=$RG_WORK/$RUN/$pair; mkdir -p $d; pre=$d/mask-n$id
python3 -I $K/tools/probegraph.py "$g" "$id" $pre || exit 1
run() { $K/tools/render.sh $pair $pre-$1.json mask-n$id-$1 $RUN > $pre-$1.msg 2>&1; }
for v in base dark bright; do run $v & done; wait
for v in darkfull brightfull; do run $v & done; wait
for v in base dark bright darkfull brightfull; do [ -f $pre-$v.jpg ] || { echo "probe render $v failed:"; cat $pre-$v.msg; exit 1; }; done
python3 -I $K/tools/mask2img.py $pre-base.jpg $pre-dark.jpg $pre-bright.jpg $pre-darkfull.jpg $pre-brightfull.jpg "$out" && echo "mask written to $out (white = selected)"
python3 -I $K/tools/side.py "${out%.png}-check.jpg" "input of node $id=$pre-base.jpg" "mask=$out" > /dev/null && echo "check picture: ${out%.png}-check.jpg"
