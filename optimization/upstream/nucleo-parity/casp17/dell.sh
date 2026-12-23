#!/usr/bin/env bash
# One evaluation in the existing Dell study. Keep the original check.sh intact.
set -euo pipefail
root="$HOME/code/colabfold-cuda-nucleo-20261223"
work="$root/parity/casp1"
study="$HOME/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216"
base="$HOME/code/nucleo-native-validation-20261220"
python="$work/casp-scorer/.venv/bin/python"
here=$(cd "$(dirname "$0")" && pwd)
if [ -f "$here/evaluate.py" ]; then
  tool="$here"
else
  tool="$work/panel-v4/nucleo-parity/casp17"
fi
usage() {
  echo "usage: bash dell.sh [--panel quick|r2429|ribozymes|holo] [--binary PATH | --replay DIR | --predictions DIR | --submitted GROUP] [--require-submission GROUP] [--workers N]"
  echo "       bash dell.sh [--panel quick|r2429|ribozymes] --decimal-control RUN_DIRECTORY"
  echo "Groups are base, server and expert. The holo panel requires --predictions or --submitted."
}
panel=quick
mode=()
extra=()
while [ "$#" -gt 0 ]; do
  if [ "$1" = --help ]; then usage; exit 0; fi
  if [ "$#" -lt 2 ]; then usage >&2; exit 2; fi
  case "$1" in
    --panel) panel=$2 ;;
    --binary|--submitted|--predictions|--replay|--decimal-control)
      if [ "${#mode[@]}" -ne 0 ]; then usage >&2; exit 2; fi
      mode=("$1" "$2") ;;
    --require-submission|--workers) extra+=("$1" "$2") ;;
    *) usage >&2; exit 2 ;;
  esac
  shift 2
done
repo="$work/next-inputs"
build=mainA
case "$panel" in
  quick) repo=$work; oracle=oracleV104 ;;
  r2429) oracle=oracle2429a ;;
  ribozymes) oracle=reference-ribozymes; build=pr47-small1 ;;
  holo) oracle="" ;;
  *) usage >&2; exit 2 ;;
esac
if [ "${#mode[@]}" -eq 0 ]; then
  mode=(--binary "$root/parity/$build/cf-af3")
fi
if [ "${mode[0]}" = --decimal-control ] && [ "${#extra[@]}" -ne 0 ]; then
  usage >&2
  exit 2
fi
if [ "${mode[0]}" = --binary ] || [ "${mode[0]}" = --replay ] || [ "${mode[0]}" = --decimal-control ]; then
  if [ -z "$oracle" ]; then usage >&2; exit 2; fi
  if [ ! -f "$work/$oracle/101/result.json" ]; then
    echo "No verified $panel release cache at $work/$oracle/101" >&2
    exit 1
  fi
  extra+=(--oracle "$work/$oracle/101")
fi
if [ "${mode[0]}" = --binary ]; then
  extra+=(--weights "$root/parity/converter2/installed"
    --lock "$study/dell_xps/gpu_cycle.lock" --pause "$study/PAUSED"
    --pause "$base/PAUSED" --pause "$base/impl135/PAUSED" --pause "$root/PAUSED"
    --pause "$root/parity/PAUSED" --pause "$work/PAUSED")
fi
export CUDA_HOME=/usr/local/cuda-12.9
export NUCLEO_USALIGN="$root/rebased/quality/bin/USalign"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME LD_PRELOAD
"$python" -IB -c 'import importlib.util
if importlib.util.find_spec("torch"):
    raise SystemExit("Expected the scoring-only environment")'
mkdir -p "$work/runs"
parent=$(mktemp -d "$work/runs/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
if [ "${mode[0]}" = --decimal-control ]; then
  printf 'Separate formatting control in %s\n' "$parent/decimal.json"
  exec "$python" -IB "$tool/decimal_control.py" --repo "$repo" \
    --run "${mode[1]}" "${extra[@]}" --out "$parent/decimal.json"
fi
printf 'Local results in %s\n' "$parent/result"
exec "$python" -IB "$tool/evaluate.py" --repo "$repo" --panel "$panel" \
  --out "$parent/result" "${mode[@]}" "${extra[@]}"
