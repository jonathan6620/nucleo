#!/usr/bin/env bash
# Compare the whole output directories, including intermediate files when requested.
set -euo pipefail
if [ "$#" -ne 3 ]; then
  echo "usage: bash check_controls.sh REFERENCE BUILD NEW_PREFIX" >&2
  exit 2
fi
: "${STUDY:?set STUDY to the Dell study directory}"
: "${VALIDATION:?set VALIDATION to the Dell validation directory}"
: "${CUDA_HOME:?set CUDA_HOME to the selected toolkit}"
ref=$1
variant=$2
prefix=$3
test "$ref" != "$variant"
if cmp -s "$ref/cf-af3" "$variant/cf-af3"; then exit 2; fi
bench() {
  /usr/bin/python3 -I tools/bench.py --lock "$STUDY/dell_xps/gpu_cycle.lock" \
    --pause "$STUDY/PAUSED" --pause "$VALIDATION/PAUSED" --pause "$VALIDATION/impl135/PAUSED" "$@"
}
pair() {
  local mode=$1 id=$prefix-$1 jobs=$2 label extra build f other
  shift 2
  for build in "$ref" "$variant"; do
    label=$id-$build
    extra=()
    if [[ "$mode" == save-* ]]; then
      extra=(--flag=--save-embeddings --flag=--save-distogram --flag="--frames=$PWD/results/$label/frames")
    elif [[ "$mode" == stages* ]] && [ "$build" = "$variant" ]; then
      extra=(--flag=--stages)
    fi
    bench "$label" "$build" "$jobs" "$@" "${extra[@]}"
  done
  for f in results/"$id-$ref"/[0-9][0-9]-*; do
    other="results/$id-$variant/${f##*/}"
    diff -qr "$f" "$other"
  done
  if [[ "$mode" == save-* ]]; then
    diff -qr "results/$id-$ref/frames" "results/$id-$variant/frames"
  fi
}
for samples in 1 5; do
  for job in 9CFN 9NAM 9E75 9KGG; do
    pair "$job-x$samples" "$job" --samples "$samples"
  done
done
pair save-one 9NAM
pair save-five 9CFN --samples 5
pair fp32 9CFN --flag=--f32 --steps 12 --recycles 1
pair odd 9CFN --steps 25 --recycles 1
pair two 9CFN --steps 8 --recycles 1 --samples 2
pair seed 9CFN --seed 17 --samples 5 --steps 32 --recycles 2
pair aba 9CFN,9E75,9CFN
pair stages 9CFN
pair stages-five 9CFN --samples 5
pair stages-longer 9E75
echo "All control files match"
