#!/usr/bin/env bash
# One guarded evaluation in the existing Dell study. No package installation.
set -euo pipefail
root="$HOME/code/colabfold-cuda-nucleo-20261223"
work="$root/parity/casp1"
study="$HOME/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216"
base="$HOME/code/nucleo-native-validation-20261220"
python="$work/casp-scorer/.venv/bin/python"
here=$(cd "$(dirname "$0")" && pwd)
if [ -f "$here/evaluate.py" ]; then
  panel="$here"
else
  panel="$work/panel-v1/nucleo-parity/casp17"
fi
export CUDA_HOME=/usr/local/cuda-12.9
export NUCLEO_USALIGN="$root/rebased/quality/bin/USalign"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME LD_PRELOAD
"$python" -IB -c 'import importlib.util
if importlib.util.find_spec("torch"):
    raise SystemExit("Expected the scoring-only environment")'
binary="$root/parity/mainA/cf-af3"
extra=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --binary) binary=$2; shift 2 ;;
    --require-submission|--workers) extra+=("$1" "$2"); shift 2 ;;
    *) echo "usage: bash dell.sh [--binary PATH] [--require-submission base|server|expert] [--workers N]" >&2; exit 2 ;;
  esac
done
mkdir -p "$work/runs"
parent=$(mktemp -d "$work/runs/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
printf 'Local results in %s\n' "$parent/result"
exec "$python" -IB "$panel/evaluate.py" \
  --repo "$work" --binary "$binary" --weights "$root/parity/converter2/installed" \
  --oracle "$work/oracleV104/101" --out "$parent/result" \
  --lock "$study/dell_xps/gpu_cycle.lock" --pause "$study/PAUSED" \
  --pause "$base/PAUSED" --pause "$base/impl135/PAUSED" --pause "$root/PAUSED" \
  --pause "$root/parity/PAUSED" --pause "$work/PAUSED" "${extra[@]}"
