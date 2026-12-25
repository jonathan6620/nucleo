#!/usr/bin/env bash
# Local study paths on dell-xps. All runs write to a new directory.
set -euo pipefail
usage() {
  echo "usage: bash dell.sh [--target R2454|R2452|R2454RegA|R2452Core|R2452Ext|R2454Base|R2452Base]"
  echo "               or [--target Distilled-2|PDB-2|PDB-1|server|base|all]"
  echo "               or [--target long|R2350|R2351|R2352|R2353|R2429|POOL]"
  echo "                    [--gate raw|smoke|relaxed|archive]"
  echo "                    [--binary PATH | --replay PREVIOUS_RUN] [--relax]"
}
target=Distilled-2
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
here=$(dirname "$(readlink -f "$0")")
long_panel=no
case "$target" in
  long|R235*|R2429*)
    long_panel=yes
    selection=$(python3 -EsSB "$here/../long_cases.py" "$target") || exit 2
    targets=()
    while read -r name member _; do
      targets+=("$name:pdb${member#PDB-}")
    done <<< "$selection" ;;
  all) targets=(R2454 R2452 R2454RegA R2452Core R2452Ext R2454Base R2452Base) ;;
  server) targets=(R2454 R2452 R2454RegA R2452Core R2452Ext) ;;
  base) targets=(R2454Base R2452Base) ;;
  Distilled-2) targets=(R2454 R2452) ;;
  PDB-2) targets=(R2454RegA R2452Core R2452Ext R2454Base) ;;
  PDB-1) targets=(R2452Base) ;;
  R2454|R2452|R2454RegA|R2452Core|R2452Ext|R2454Base|R2452Base) targets=("$target") ;;
  *) usage >&2; exit 2 ;;
esac
case "$gate" in
  relaxed|archive) relax=yes ;;
  smoke|raw) ;;
  *) usage >&2; exit 2 ;;
esac
root="$HOME/code/colabfold-cuda-nucleo-20261223"
original="$root/parity/fleet2454"
panel="$root/parity/fleet-panel-20261224"
cond="$root/parity/condition-976bfe4-20261224"
work="$panel"
default_binary="$cond/tippar/cf-af3"
case "$target" in
  Distilled-2|R2454|R2452) work="$original"; default_binary="$root/parity/pr47-small1/cf-af3" ;;
esac
if [[ $long_panel = yes ]]; then
  work="$root/parity/long-pools-20261224"
  default_binary="$work/deep02/cf-af3"
fi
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
if (( ${#mode[@]} == 0 )); then mode=(--binary "$default_binary"); fi
args=(--gate "$gate")
if [[ $relax = yes ]]; then args+=(--relax-python "$original/relax01/.venv/bin/python"); fi
if [[ ${mode[0]} = --binary ]]; then
  args+=("${mode[@]}" --lock "$study/dell_xps/gpu_cycle.lock")
  for dir in "$study" "$base" "$base/impl135" "$root" "$root/parity" "$root/parity/casp1" "$original" "$panel" "$cond"; do
    args+=(--pause "$dir/PAUSED")
  done
  if [[ $long_panel = yes ]]; then args+=(--pause "$work/PAUSED"); fi
fi
mkdir -p "$work/runs"
parent=$(mktemp -d "$work/runs/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
printf 'Local results in %s\n' "$parent"
rc=0
for spec in "${targets[@]}"; do
  name=${spec%:*}
  extra=(--target "$name" --out "$parent/$name")
  case "$spec" in
    *:pdb[12])
      extra+=(--repo "$work/capture")
      oracle="$work/primary-$name"; weights="$panel/${spec#*:}" ;;
    R2454|R2452)
      extra+=(--repo "$original/replay-repo")
      oracle="$original/fp32-${name,,}a"; weights="$original/d2" ;;
    *)
      extra+=(--repo "$panel/capture")
      oracle="$panel/primary-$name"; weights="$panel/pdb2"
      if [[ $name = R2452Base ]]; then weights="$panel/pdb1"; fi ;;
  esac
  if [[ $gate != smoke ]]; then extra+=(--oracle "$oracle"); fi
  if [[ ${mode[0]} = --replay ]]; then
    extra+=(--replay "${mode[1]}/$name/native")
  else
    extra+=(--weights "$weights")
  fi
  if "$scorer" -IB "$here/check.py" "${args[@]}" "${extra[@]}"; then
    continue
  else
    result=$?
    # Finish every case after a numerical mismatch. Abort on invalid inputs.
    if (( result != 1 )) || [[ ! -s $parent/$name/report.json ]]; then exit 2; fi
    rc=1
  fi
done
exit "$rc"
