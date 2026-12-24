#!/usr/bin/env bash
# Local paths for the prepared Dell. Never reuse a run directory.
set -euo pipefail
usage() {
  echo "usage: bash check.sh [--binary PATH] [--reverse]"
  echo "       bash check.sh --replay RUN/native [--featurise PATH]"
  echo "       bash check.sh --repeat"
}
bad() { usage >&2; exit 2; }
binary= replay= features= repeat=no reverse=no
while (( $# )); do
  case "$1" in
    --help) usage; exit 0 ;;
    --reverse) reverse=yes; shift; continue ;;
    --repeat) repeat=yes; shift; continue ;;
  esac
  (( $# >= 2 )) && [[ -n $2 && $2 != --* ]] || bad
  case "$1" in
    --binary) [[ -z $binary ]] || bad; binary=$2 ;;
    --replay) [[ -z $replay ]] || bad; replay=$2 ;;
    --featurise) [[ -z $features ]] || bad; features=$2 ;;
    *) bad ;;
  esac
  shift 2
done
here=$(dirname "$(readlink -f "$0")")
root="$HOME/code/colabfold-cuda-nucleo-20261223"
work="$root/parity/condition-976bfe4-20261224"
study="$HOME/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216"
base="$HOME/code/nucleo-native-validation-20261220"
fleet="$root/parity/fleet2454"
scorer="$root/parity/casp1/casp-scorer/.venv/bin/python"
export NUCLEO_USALIGN="$root/rebased/quality/bin/USalign"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_HOME=/usr/local/cuda-12.9 CUDA_VISIBLE_DEVICES=0
unset PYTHONPATH PYTHONHOME LD_PRELOAD
args=(--repo "$fleet/replay-repo" --records "$work/inputs/casp17" --reference "$work/primary")
if [[ $repeat = yes ]]; then
  [[ -z $binary$replay$features && $reverse = no ]] || bad
  args+=(--repeat "$work/repeat")
elif [[ -n $replay ]]; then
  [[ -z $binary && $reverse = no ]] || bad
  args+=(--replay "$replay" --featurise "${features:-$work/adapter/cpp/featurise/featurise}")
else
  [[ -z $features ]] || bad
  args+=(--binary "${binary:-$work/adapter/cf-af3}" --weights "$work/expanded")
  args+=(--lock "$study/dell_xps/gpu_cycle.lock")
  for dir in "$study" "$base" "$base/impl135" "$root" "$root/parity" "$root/parity/casp1" "$fleet" "$work"; do
    args+=(--pause "$dir/PAUSED")
  done
  if [[ $reverse = yes ]]; then args+=(--reverse); fi
fi
"$scorer" -IB -c 'import importlib.util
if importlib.util.find_spec("torch"):
    raise SystemExit("Expected the scoring-only environment")' || exit 2
mkdir -p "$work/runs"
parent=$(mktemp -d "$work/runs/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
printf 'Local results in %s\n' "$parent/result"
exec "$scorer" -IB "$here/check_conditioning.py" "${args[@]}" --out "$parent/result"
