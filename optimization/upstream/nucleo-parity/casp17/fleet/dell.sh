#!/usr/bin/env bash
# Local study paths on dell-xps. All runs write to a new directory.
set -euo pipefail
usage() {
  echo "usage: bash dell.sh [--target R2454|R2452|all] [--gate raw|smoke|relaxed|archive]"
  echo "                    [--binary PATH | --replay PREVIOUS_RUN] [--relax]"
}
target=all
gate=raw
mode=()
relax=no
while (( $# )); do
  case "$1" in
    --help) usage; exit 0 ;;
    --relax) relax=yes; shift; continue ;;
  esac
  if (( $# < 2 )); then usage >&2; exit 2; fi
  case "$1" in
    --target) target=$2 ;;
    --gate) gate=$2 ;;
    --binary|--replay)
      if (( ${#mode[@]} )); then usage >&2; exit 2; fi
      mode=("$1" "$2") ;;
    *) usage >&2; exit 2 ;;
  esac
  shift 2
done
case "$target" in
  all) targets=(R2454 R2452) ;;
  R2454|R2452) targets=("$target") ;;
  *) usage >&2; exit 2 ;;
esac
case "$gate" in
  relaxed|archive) relax=yes ;;
  smoke|raw) ;;
  *) usage >&2; exit 2 ;;
esac
here=$(dirname "$(readlink -f "$0")")
root="$HOME/code/colabfold-cuda-nucleo-20261223"
work="$root/parity/fleet2454"
study="$HOME/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216"
base="$HOME/code/nucleo-native-validation-20261220"
scorer="$root/parity/casp1/casp-scorer/.venv/bin/python"
export NUCLEO_USALIGN="$root/rebased/quality/bin/USalign"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_HOME=/usr/local/cuda-12.9 CUDA_VISIBLE_DEVICES=0
unset PYTHONPATH PYTHONHOME LD_PRELOAD
"$scorer" -IB -c 'import importlib.util
if importlib.util.find_spec("torch"):
    raise SystemExit("Expected the scoring-only environment")'
if (( ${#mode[@]} == 0 )); then mode=(--binary "$root/parity/pr47-small1/cf-af3"); fi
args=(--repo "$work/replay-repo" --gate "$gate")
if [[ $relax = yes ]]; then args+=(--relax-python "$work/relax01/.venv/bin/python"); fi
if [[ ${mode[0]} = --binary ]]; then
  args+=("${mode[@]}" --weights "$work/d2" --lock "$study/dell_xps/gpu_cycle.lock")
  for dir in "$study" "$base" "$base/impl135" "$root" "$root/parity" "$root/parity/casp1" "$work"; do
    args+=(--pause "$dir/PAUSED")
  done
fi
mkdir -p "$work/runs"
parent=$(mktemp -d "$work/runs/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
printf 'Local results in %s\n' "$parent"
rc=0
for name in "${targets[@]}"; do
  extra=(--target "$name" --out "$parent/$name")
  if [[ $gate != smoke ]]; then extra+=(--oracle "$work/fp32-${name,,}a"); fi
  if [[ ${mode[0]} = --replay ]]; then extra+=(--replay "${mode[1]}/$name/native"); fi
  if "$scorer" -IB "$here/check.py" "${args[@]}" "${extra[@]}"; then
    continue
  else
    result=$?
    # Complete the second comparison after a numerical mismatch. Abort on invalid inputs.
    if (( result != 1 )) || [[ ! -s $parent/$name/report.json ]]; then exit 2; fi
    rc=1
  fi
done
exit "$rc"
