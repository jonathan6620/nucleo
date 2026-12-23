# Dell comparison protocol

These checks are optional. Only the original implementation uses PyTorch.
The pinned Nucleo commit for the reference source is
`030a0045a32b4961a38cdaddc690b4726255287a`. The 118 files under
`nucleo/` and `runner/` match [sources.sha256](validation/sources.sha256).
The Dell used Torch 2.8.0+cu128 for the reference. NumPy, Gemmi, Biopython and
the Nucleo benchmark's US-align are needed for scoring. No lDDT is reported.

## Inputs and builds

Start from [the build runbook](RUNBOOK.md), including its fixture step. All
analyses below use the complete public sequences with no MSA or templates.
The primary inputs are 9CFN, 9NAM and 9E75. MOL9, MOL13, MOL14, 9E9Q, TC19Z,
9K9J and 9E74 are separate holdouts. The fixture manifest includes 9KGG for
additional development checks. Use the same model and the same GPU for each
pair. Reproduce the source tree with the earlier performance patches applied
by `assemble.sh`. The original C++ submodule pin is unchanged.

Set `base` to a separate validation directory with the release data,
configuration, CCD cache, public inputs and `optimization/` validation helpers
available as in the [Dell study](../../DELL_20261220.md). The runner source
and checkpoint are verified before inference. The release selects the config
embedded in the checkpoint. Set `lock` to the shared Dell GPU lock file,
`pause` to the active study's pause marker, and `NUCLEO_USALIGN` to the
executable used by the benchmark. Use the activated original Nucleo environment
for the reference commands. Do not run GPU tests concurrently.

```bash
mkdir "$base/pristine"
git -C "$repo" archive 030a0045a32b4961a38cdaddc690b4726255287a -- nucleo runner \
  | tar -xf - -C "$base/pristine"
cp "$kit/validation/sources.sha256" "$base/pristine/"
(cd "$base/pristine" && sha256sum --quiet -c sources.sha256)
cd "$work/study"
mkdir results weights ../diagnostics
ln -s "$work/weights" weights/converted
ln -s "$repo/optimization/upstream/colabfold-cuda-47" tools
jobs=9CFN,9NAM,9E75
hold=MOL9,MOL13,MOL14,9E9Q,TC19Z,9K9J,9E74
```

## Capture the original runner

The check wraps `predict` to record output coordinates before ranking, time
the call and verify the actual seed. Ordinary reference runs leave the
operations inside `predict` untouched. In FP32 the reference explicitly turns
off TF32 for cuDNN and matrix multiplication, and uses the torch triangle
implementations. In BF16 it uses the package's default settings.

The separate `--ordered` control applies the existing Dell validation
helper's deterministic scatter at atom-to-token reduction and hashes the
denoiser boundaries. Timing that instrumented reference includes tracing.
Keep these controls separate from the normal runner. Each call writes a
new directory. The Dell guard expects a single GPU, AC power and at least
1 GiB of free device memory throughout a run.

```bash
capture_release() (
  set -euo pipefail
  cd "$base"
  test ! -e "$pause"
  test "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1
  exec 9>>"$lock"
  flock -n 9
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
  test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 3072
  export CUDA_VISIBLE_DEVICES=0 LAYERNORM_TYPE=fast_layernorm
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export PYTHONPATH="${source_root:-$base/pristine}:$base"
  unset NUCLEO_DELL_CACHE NUCLEO_SAMPLER_CACHE NUCLEO_DENOISER_GRAPH
  unset NUCLEO_FAST_LOAD NUCLEO_PAIRFORMER_FAST NUCLEO_ORDERED_ATOM_MEAN NUCLEO_DENOISER_FUSION
  tag=$1
  shift
  timeout -k 10s "${release_timeout:-1800}s" python -BP "$kit/validation/reference.py" \
    "$work/diagnostics/$tag" "$@"
)
capture_release control5 404,405,406,407,408 "$jobs" 5 fp32 --ordered
capture_release control1 404 "$jobs" 1 fp32 --ordered
capture_release hold1 919 "$hold" 1 fp32 --ordered
mkdir -p "$work/logs"
capture_release prodBF 404,405,406,407,408 "$jobs" 5 bf16 > "$work/logs/prodBF.log" 2>&1
capture_release repeatBF 404 "$jobs" 5 bf16
```

## Native validation

Run from `$work/study`. This uses the standalone model produced by
`prepare_nucleo.py`. The older bench harness hashes the executable, jobs and
outputs, samples NVML, and rejects loaded Python or Torch libraries. The
checks below compare requested seeds with the sampler log and every row of
the ranking CSV. Changing just the recorded command is insufficient.

```bash
cd "$work/study"
native_batch() {
  /usr/bin/python3 -BI tools/bench.py --lock "$lock" --pause "$pause" "$@"
}
for s in 404 405 406 407 408; do
  native_batch "full$s" ../native "$jobs" --samples 5 --seed "$s" --flag=--f32
done
native_batch full1-404 ../native "$jobs" --samples 1 --seed 404 --flag=--f32
native_batch full1-919 ../native "$hold" --samples 1 --seed 919 --flag=--f32
```

The Dell runner used a cached, independently converted model and a separate
unwarmed copy for the adapter smoke test. The cache does not retain any
per-job state across processes.

## Matching and scoring

`score_pairs.py` inverts the original release's confidence sort by a lossless
match of its CIF coordinates against its own pre-ranking coordinates. This
step never reads native scores or structures. The native draw index then
identifies a fixed pair. All original and candidate files are checked against
their receipts. A one-to-one assignment, full coverage, sequence identity,
and a top file equal to the highest-scored draw are required.

Each pair is measured with `benchmark/scoring.score.score_pair(tm_only=True)`.
The C1′ RMSD is the same module's Kabsch calculation on its own aligned
correspondence. Both predictions are also scored independently against the
shipped structure. Within a target and seed, “best” uses the highest measured
TM among five draws. “Selected” uses the model's rank zero. Average over the
target and seed combinations, including every draw once in all-draw means.

```bash
cd "$work/study"
export NUCLEO_USALIGN
test -x "$NUCLEO_USALIGN"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
score_run() (
  export CUDA_VISIBLE_DEVICES=""
  python -BP "$kit/validation/score_pairs.py" --benchmark "$repo/benchmark" "$@"
)
for s in 404 405 406 407 408; do
  score_run "results/full$s" "../diagnostics/control5/$s" "ctrl5-$s.json"
  score_run "results/full$s" "../diagnostics/prodBF/$s" "cross-$s.json" --stock-reductions
done
score_run results/full1-404 ../diagnostics/control1/404 ctrl1-404.json
score_run results/full1-919 ../diagnostics/hold1/919 ctrl1-919.json
python3 -BIS "$kit/validation/summarize.py" --precision fp32 --check \
  --output controlled-fp32-x5.json ctrl5-*.json
python3 -BIS "$kit/validation/summarize.py" --precision fp32 --check \
  --output controlled-fp32-x1.json ctrl1-*.json
python3 -BIS "$kit/validation/summarize.py" --precision bf16 \
  --output cross-precision.json cross-*.json
python -BP "$kit/validation/repeat.py" ../diagnostics/prodBF/404 \
  ../diagnostics/repeatBF/404 repeat-bf16.json --benchmark "$repo/benchmark"
```

The numerical acceptance limits chosen for this implementation check are
TM at least 0.9999 and C1′ RMSD at most 0.05 Å on **each** pair, exact draw
rank and clash calls, and maximum absolute differences of 0.0001 in ranking
score, 0.001 in pTM, RNA pTM and ipTM, and 0.05 in mean pLDDT. They are
engineering tolerances for agreement with the release. Absolute structure
quality still comes from the experimental references. The script writes the
measurements before reporting any failed agreement check.

## Matched FP32 with ordinary reductions

Use the same `capture_release` function for the main comparison, without the
ordered helper. Keep its logs for the per-seed timing boundaries. The original
study used `prodBF` for BF16 and `prodF` for FP32, with each process log saved
under `$work/logs/<tag>.log`. Run with a new output path for each attempt.

```bash
cd "$work/study"
mkdir -p "$work/logs"
capture_release prodF 404,405,406,407,408 "$jobs" 5 fp32 > "$work/logs/prodF.log" 2>&1
for s in 404 405 406 407 408; do
  score_run "results/full$s" "../diagnostics/prodF/$s" "original-$s.json" --stock-reductions
done
python3 -BIS "$kit/validation/summarize.py" --precision fp32 --check \
  --output release-fp32-x5.json original-*.json
python3 -BIS "$kit/validation/timing.py" results ../diagnostics ../logs times-original.json
```

`timing.py` compares three durations separately. The native process runs
from launch to exit. The original's per-seed duration includes the runner's
work across three jobs after model loading. The third duration sums just
the synchronized `predict` calls. The earlier optimized PyTorch times come from
`validation/check_previous.py OLD_RESULTS ../diagnostics/prodBF previous-runtime.json`
with the existing Dell performance receipts. The older optimized PyTorch
runner used the ordered reduction. Its CIFs need not match a fresh run using
ordinary reductions.

## Precision diagnostic

The optional [diagnostic patch](validation/precision_probe.patch) only
belongs in a separate copy of the assembled tree. The normal build has no
`--probe-precision` flag. The four controls group the network into the trunk,
which produces representations, and the subsequent coordinate updates and
confidence head. In `mixed-trunk` the latter use TF32-capable matrix
multiplications. `mixed-trunk-f32` leaves them on FP32. `tf32` allows TF32
matrix multiplications on the float path. `mixed-diff` uses the fast
denoiser and atom kernels with an FP32 trunk and confidence head.

```bash
bash "$kit/assemble.sh" "$work/cuda" "$work/probe"
(cd "$work/probe" && patch -p1 -F 0 < "$kit/validation/precision_probe.patch" && bash build.sh af3)
cd "$work/study"
for mode in mixed-trunk mixed-trunk-f32 tf32 mixed-diff; do
  native_batch "probe-$mode" ../probe "$jobs" --samples 5 --seed 404 "--flag=--probe-precision=$mode"
  score_run "results/probe-$mode" ../diagnostics/control5/404 "probe-$mode-fp32.json"
  score_run "results/probe-$mode" ../diagnostics/prodBF/404 "probe-$mode-bf16.json" --stock-reductions
done
```

The [recorded diagnostic](measurements/precision-diagnostic.json) includes
one run per setting. The test build reused the same native host and FP8
objects from the pinned performance build, with CUDA 12.9, `-O1`, C++17,
`-arch=sm_89`, `--split-compile 2` and `--default-stream per-thread`.
Only `af3.cu` and the pre-existing FP8 object used `--use_fast_math`.
The diagnostic changes neither the weights nor the candidate executable.

## Seed correction, repeated runs and dimers

The pre-fix server loop forgot an explicit process-level `--seed` on each
batch line. The input JSON always contained 404. Early five-seed comparisons
therefore varied the featuriser seed while silently retaining 404 in the
sampler. Discard those old native statistics, including the schedule-only
experiment. The original 404 timing runs are unaffected. In the corrected
comparison the old executable receives a single-entry `--seeds` list as well
as the scalar seed. Every sample in the ranking CSV must report the requested
seed. The two 404 reruns on the old binary reproduced every output hash from
their original runs.

Build `$work/legacy/cf-af3` from the pinned fork at `a7f89bb` with
`bash build.sh af3` before applying the accuracy changes. The study used
the previously verified patched binary from the [PR 47 runbook](../colabfold-cuda-47/RUNBOOK.md).
Use the following commands from `$work/study` with CUDA visible for the
native processes. The harness restricts each native child's environment
independently.

```bash
cd "$work/study"
for s in 405 404 406 407 408; do
  native_batch "legacy$s" ../legacy "$jobs" --samples 5 --seed "$s" "--flag=--seeds=$s"
  native_batch "karras$s" ../legacy "$jobs" --samples 5 --seed "$s" "--flag=--seeds=$s" \
    --flag=--schedule=karras --flag=--update=euler
  native_batch "mixed$s" ../native "$jobs" --samples 5 --seed "$s"
done
for mode in legacy karras mixed; do
  extra=()
  if [ "$mode" != mixed ]; then extra=(--legacy); fi
  for s in 404 405 406 407 408; do
    score_run "results/$mode$s" "../diagnostics/prodBF/$s" "$mode-$s.json" \
      --stock-reductions "${extra[@]}"
  done
  python3 -BIS "$kit/validation/summarize.py" --precision bf16 \
    --output "$mode.json" "$mode"-4??.json
done
native_batch native-reverse ../native 9E75,9NAM,9CFN --samples 5 --seed 404 --flag=--f32
python3 -BIS "$kit/validation/repeat_native.py" results/full404 results/native-reverse native-repeat.json
```

The dimer fixtures are 9NA1 and MOL11BAMHIDIMER. Each input has two
separate identical sequences with one copy per entry. The scorer checks
A to A and B to B on the comparison with the original implementation.

```bash
cd "$work"
python3 -BIS "$kit/validation/fixtures.py" "$repo" --dimers
cmp dimers/fixtures.sha256 "$kit/validation/dimers.sha256"
cd dimers
sha256sum --quiet -c fixtures.sha256
mkdir results
ln -s ../study/weights weights
ln -s ../study/tools tools
dimers=9NA1,MOL11BAMHIDIMER
native_batch dual5 ../native "$dimers" --samples 5 --seed 919 --flag=--f32
capture_release dualRef5 919 "$dimers" 5 fp32 --inputs "$work/dimers/public"
score_run results/dual5 ../diagnostics/dualRef5/919 dual.json --stock-reductions
python3 -BIS "$kit/validation/summarize.py" --precision fp32 --check \
  --output dimers-fp32-x5.json dual.json
```

## End-to-end adapter check

The first job checks two seeds for a single public target. The next command
uses a mixed batch in the order dimer, monomer, dimer. On the Dell the first
invocation used an independent conversion in a new directory. It has the
same uncompressed digest as the converter used for the PDB tests. The check
verifies the native executable, maps each CIF back to its unranked file,
compares the two-chain predictions to the reference and compares the
repeated monomer's CIF and summary files byte for byte.

```bash
cd "$work/study"
python3 -BIS - "$repo" <<'PY'
import json
import sys
from pathlib import Path

public = Path(sys.argv[1]) / "agentic/benchmark/inputs_public"
cases = []
for name in ("9NA1", "9CFN", "MOL11BAMHIDIMER"):
    cases.extend(json.loads((public / name / "input.json").read_bytes()))
with Path("combo-public.json").open("x") as out:
    json.dump(cases, out)
PY
adapter() {
  /usr/bin/python3 -BIS "$kit/validation/guard_cli.py" "$lock" "$pause" -- \
    "$kit/predict.py" --binary ../native/cf-af3 --weights "$work/weights" "$@"
}
adapter --input_json_path "$repo/agentic/benchmark/inputs_public/9CFN/input.json" \
  --dump_dir adapter1 --seeds 404,919 --samples 5
adapter --input_json_path combo-public.json --dump_dir combo1 --seeds 919 --samples 5
python -BP "$kit/validation/check_adapter.py" combo1 ../diagnostics/dualRef5/919 \
  combo-check.json --other adapter1 --benchmark "$repo/benchmark"
```

## New targets at the default seed

Use the ordinary release without the ordered control and with the same
sample count in each runner.

```bash
cd "$work/study"
native_batch hold5 ../native "$hold" --samples 5 --seed 101 --flag=--f32
capture_release holdRef5 101 "$hold" 5 fp32
score_run results/hold5 ../diagnostics/holdRef5/101 hold5.json --stock-reductions
python3 -BIS "$kit/validation/summarize.py" --precision fp32 --check \
  --output holdouts-fp32-x5.json hold5.json
```

## Coverage beyond the primary comparison

From the same validation shell, after [building the integrated source](RUNBOOK.md#apply-the-tested-upstream-updates),
run the three primary targets and the seven holdouts. The additional
six-sample check starts a second diffusion chunk. Its process seed is
zero while the fixture JSON still names 404. These are tests of the updated
build against the original FP32 release using ordinary reductions.

```bash
cd "$work/study"
native_batch up404 ../mainA "$jobs" --samples 5 --seed 404 --flag=--f32
native_batch upHold5 ../mainA "$hold" --samples 5 --seed 101 --flag=--f32
native_batch chunk6 ../mainA 9CFN,MOL9 --samples 6 --seed 0 --flag=--f32
capture_release chunkRef6 0 9CFN,MOL9 6 fp32
score_run results/up404 ../diagnostics/prodF/404 up404.json --stock-reductions
score_run results/upHold5 ../diagnostics/holdRef5/101 upHold5.json --stock-reductions
score_run results/chunk6 ../diagnostics/chunkRef6/0 chunk6.json --stock-reductions
python3 -BIS "$kit/validation/summarize.py" --precision fp32 --check \
  --output upstream-fp32-x5.json up404.json upHold5.json
python3 -BIS "$kit/validation/summarize.py" --precision fp32 --check \
  --output upstream-fp32-x6.json chunk6.json
```

For the original fork with the accuracy changes, check all atoms on all
120 main, holdout and dimer pairs. Verify each coordinate file against the
corresponding digest in the complete score record. Label, residue, order,
chain, element, alternate location and occupancy must agree. This separate
diagnostic uses the scorer's Kabsch calculation over every atom in order.
It records differences in the B-factors carrying per-atom confidence.

```bash
cd "$work/study"
runs=()
for s in 404 405 406 407 408; do
  runs+=(--run "results/full$s" "../diagnostics/prodF/$s" "original-$s.json")
done
python -BP "$kit/validation/check_atoms.py" atoms-fp32-x5.json --benchmark "$repo/benchmark" \
  "${runs[@]}" --run ../dimers/results/dual5 ../diagnostics/dualRef5/919 ../dimers/dual.json \
  --run results/hold5 ../diagnostics/holdRef5/101 hold5.json
python3 -BIS "$kit/validation/test_measurements.py"
```

## Two-target CASP17 cache

These commands reproduce the original quick check. For the optional
longer inputs, archived controls and memory settings, see the
[additional run log](casp17/COMMANDS.md).

This check uses the current release at the time of testing, Nucleo v1.0.4.
The public CASP17 files, scoring modules
and `runner/predict_rna.py` are unchanged between these revisions.
Use the original Nucleo environment and the `capture_release` function above
for this **one-time** preparation. The command overrides the source path
for the duration of this call. Keep the
original checkpoint, configuration, CCD cache and guards. The CASP17
screen itself runs in a different, scoring-only environment.

```bash
cd "$work"
rev=c48a9cb3f3f8977841b53160efa7352deb462c3e
mkdir -p casp1/pristine casp1/public/{R2454,R2452}
git -C "$repo" archive "$rev" -- nucleo runner | tar -xf - -C casp1/pristine
git -C "$repo" archive "$rev" -- benchmark/scoring \
  casp17/R245{2,4}/{inputs/bare_input.json,SHA256SUMS,base/submission,server/submission} \
  casp17/R2454/expert/submission | tar -xf - -C casp1
(cd casp1/pristine && find nucleo runner -type f | LC_ALL=C sort | xargs sha256sum > sources.sha256)
for t in R2454 R2452; do
  cp "casp1/casp17/$t/inputs/bare_input.json" "casp1/public/$t/input.json"
done
source_root="$work/casp1/pristine" capture_release oracleV104 101 R2454,R2452 5 fp32 --inputs "$work/casp1/public" \
  --source-v104 "$work/casp1/pristine"
ln -s diagnostics/oracleV104 "$work/oracleV104"
```

For the repeatability check, capture a second independent reference in
the same way. Compare each original draw using the release's own
pre-ranking coordinates. The Dell cache names were `oracleV104/101`
and `repeatV104/101` under the separate CASP study directory.

```bash
source_root="$work/casp1/pristine" capture_release repeatV104 101 R2454,R2452 5 fp32 \
  --inputs "$work/casp1/public" --source-v104 "$work/casp1/pristine"
python -BP "$kit/validation/repeat.py" "$work/oracleV104/101" \
  "$work/diagnostics/repeatV104/101" "$work/casp17-repeat.json" --benchmark "$repo/benchmark"
```

The helper verifies the manifest of 119 sources, original model SHA-256,
configuration, TF32, seed, sample count and free GPU memory. The scoring CLI
reads no checkpoint, trace implementation or Torch package from this cache.
Only the receipt, trace coordinates and ranked outputs are needed. The
[portable evaluation commands](casp17/README.md#run-elsewhere-or-score-an-existing-directory)
use the same pinned records from a Nucleo checkout.

### Dell run locations

The working directory for the deployed check is
`~/code/colabfold-cuda-nucleo-20261223/parity/casp1`. The two directories
`oracleV104/101` and `casp-scorer/.venv` are the reference and isolated
scoring environment. Inputs, USalign, weights and build directories are
selected by [dell.sh](casp17/dell.sh). The original `check.sh` and
`panel-v1` remain available for the two short cases. The extended
`check-extended.sh` is a copy of the current launcher and uses
`panel-v4`. Both use the PR 47 GPU guard and create a new directory on
each invocation. The comparator uses four CPU workers by default.
See the [extended validation log](casp17/COMMANDS.md) for longer cases.

```bash
cd "$HOME/code/colabfold-cuda-nucleo-20261223/parity/casp1"
sha256sum -c --quiet panel-v1.sha256
export NUCLEO_USALIGN="$PWD/../../rebased/quality/bin/USalign"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
tool=panel-v1/nucleo-parity/casp17
py=casp-scorer/.venv/bin/python
"$py" -IB "$tool/selftest.py" --repo .
bash check.sh
bash check.sh --binary "$PWD/../v04/cf-af3"
```

The next two controls are expected to exit 1. The first uses the previous
CUDA binary and fails the original-release comparison. The second uses the
patched binary and fails only the historical server comparison.

```bash
bash check.sh --binary "$PWD/../../rebased/patched/cf-af3"
bash check.sh --require-submission server
```

The [run records](measurements/casp17-controls.json) list the four result
paths and their hashes. To reproduce the reference-only comparison or
worker-count measurements, use a new output path in this directory.

```bash
"$py" -IB "$tool/evaluate.py" --repo . --out original-repeat --predictions oracleV104/101/output
i=0
for w in 1 4 2 2 4 1; do
  i=$((i + 1))
  "$py" -IB "$tool/evaluate.py" --repo . --out "replay-$i" --workers "$w" \
    --replay cuda_main2/native --oracle oracleV104/101
done
```

The first native check produced an erroneous comparison failure because
the writer uses different data block and entry names for the chosen CIF
and the individual draw. These were the only two lines that differed on
both targets. The final checker normalizes only the filename-derived
identifiers, compares all remaining bytes and checks every CSV seed. The
saved outputs passed replay and a fresh run produced the same results.
