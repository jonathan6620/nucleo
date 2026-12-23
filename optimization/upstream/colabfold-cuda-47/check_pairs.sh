#!/usr/bin/env bash
# Interleave process order within each pair and rotate job order every two pairs.
set -euo pipefail
if [ "$#" -lt 5 ] || [ "$#" -gt 6 ]; then
  echo "usage: bash check_pairs.sh REFERENCE BUILD NEW_PREFIX SAMPLE_COUNT PAIRS [short]" >&2
  exit 2
fi
: "${STUDY:?set STUDY to the Dell study directory}"
: "${VALIDATION:?set VALIDATION to the Dell validation directory}"
: "${CUDA_HOME:?set CUDA_HOME to the selected toolkit}"
ref=$1
variant=$2
prefix=$3
samples=$4
count=$5
case "${6:-full}" in
  full) a=9CFN; b=9NAM; c=9E75 ;;
  short) a=p032; b=p064; c=p096 ;;
  *) exit 2 ;;
esac
case "$samples" in 1|5) ;; *) exit 2 ;; esac
test "$ref" != "$variant"
[[ "$count" =~ ^[1-9][0-9]*$ ]] && ((count%2==0)) || exit 2
for ((i=0; i<count; ++i)); do
  case $(((i/2)%3)) in
    0) jobs=$a,$b,$c ;;
    1) jobs=$c,$a,$b ;;
    2) jobs=$b,$c,$a ;;
  esac
  if ((i % 2 == 0)); then order=("$ref" "$variant"); else order=("$variant" "$ref"); fi
  for build in "${order[@]}"; do
    /usr/bin/python3 -I tools/bench.py --lock "$STUDY/dell_xps/gpu_cycle.lock" \
      --pause "$STUDY/PAUSED" --pause "$VALIDATION/PAUSED" --pause "$VALIDATION/impl135/PAUSED" \
      "$prefix-$i-$build" "$build" "$jobs" --samples "$samples"
  done
  for input in results/"$prefix-$i-$ref"/[0-9][0-9]-*; do
    diff -qr "$input" "results/$prefix-$i-$variant/${input##*/}"
  done
done
set -C
/usr/bin/python3 -I tools/paired_report.py . "$prefix" "$count" "$ref" "$variant" > "results/$prefix.json"
