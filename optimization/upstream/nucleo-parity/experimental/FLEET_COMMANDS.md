# Replaying the five-member Nucleo fleet

28 December 2026. Start in `optimization/upstream/nucleo-parity/experimental`.
Use Bash on Linux and a fresh working directory. The commands below use
9CFN, the shortest public case. Set `targets` to all 15 IDs as shown
in the comment below to run the whole panel. Choose one launch mode per
working directory. The five-model comparison uses the same mode for both
runners.

The [evaluation card](../../../../evals/cards/nucleo_casp_fleet.yaml)
specifies three seeds per member with five draws each. All members read
the released RNA alignment. Distilled-1 and PDB-2 take only the RNA.
Distilled-2, Distilled-3 and PDB-1 retain any ions and ligands. PDB-1
skips templates. The other four read the first four ungated JohnTBM
templates, each with complete C1′ coverage in this panel. The files
listed in [fleet_inputs.sha256](fleet_inputs.sha256) are a subset of
the [release checksums](../../../../release_data/eval_inputs.SHA256SUMS).
This test covers the specific released inputs with one unmodified RNA
chain. It does not cover atom templates, contacts or multiple RNA chains.

## Check the recorded results on a CPU

Run the following commands from this directory to reproduce the paired
target means, intervals and individual differences. They read
[fleet_results.csv](fleet_results.csv) and the original published table.
The first command installs a locked environment without PyTorch.

~~~bash
uv sync --frozen --python 3.12
.venv/bin/python -IB fleet_summary.py
.venv/bin/python -IB fleet_summary.py --reference published
~~~

The 28 December 2026 replay used [ade4a46](https://github.com/jonathan6620/nucleo/commit/ade4a46cc94a93ac343362381da2dea086f07e90).
We alternated which runner started first, beginning with native on 9CFN.
[fleet_times.csv](fleet_times.csv) records the sum of model process
durations in `process_s` and the sum of each program's internal timers
in `log_s`. Only compare the process durations between runners. For
the accuracy table we independently replayed the original
[selection and aggregation functions](../../../../evals/scoring/pipeline.py)
on all 75 raw rows per runner per RNA. For every target, the ranks,
selected identities, six metric aggregates and fallback counts matched.

## Weights and features

Use a separate [Nucleo v1.0.4 checkout](https://github.com/RNA-Structure-AI-HHMI/nucleo/tree/c48a9cb3f3f8977841b53160efa7352deb462c3e)
for `N`. Install the [chemical component dictionary](../../../../docs/install.md)
and the [released checkpoints](https://huggingface.co/RNA-Structure-AI-HHMI/nucleo/tree/v1.0.1/casp_fleet)
in its standard release paths. `W` must be absolute, without spaces.
Use Python 3.11 or 3.12 and `zstd`. Input preparation and conversion
can run on a CPU without PyTorch. The converter hashes the complete
archive before reading any weights and checks the uncompressed result.
It reads bytes at verified positions and never loads pickle objects.

~~~bash
set -euo pipefail
: "${N:?absolute path to Nucleo v1.0.4}"
: "${W:?absolute path to a fresh working directory}"
mkdir -p "$W"
targets=(9CFN)
# targets=(9CFN 9E74 9E75 9E9Q 9G4J 9K9G 9K9J 9KGG 9LEC 9LEL 9NAM MOL13 MOL14 MOL9 TC19Z)
members=(Distilled-3 Distilled-2 Distilled-1 PDB-1 PDB-2)
DATA="$W/data"
CK="$N/release_data/checkpoints/casp_fleet"
CCD="$N/release_data/ccd_cache/components.v20240608.cif"
test -s "$CCD"
python3 -IBS test_fleet.py
python3 -IBS ../native/af3/test_prepare_nucleo.py
python3 -IBS fleet.py fetch --features "$DATA" "${targets[@]}"
converter=../native/af3/prepare_nucleo.py
python3 -IBS "$converter" --pdb1 "$CK/PDB-1.pt" "$W/PDB-1"
python3 -IBS "$converter" --pdb2-templates "$CK/PDB-2.pt" "$W/PDB-2"
for i in 1 2 3; do
  python3 -IBS "$converter" --distilled-templates "$i" \
    "$CK/Distilled-$i.pt" "$W/Distilled-$i"
done
~~~

PDB-1 exports 361 core records. Each other member adds 58 RNA template
records. The Distilled models each have four atom-template matrices with
different widths from the post-CASP model. No exported record uses those
matrices. For the original audit we independently matched each tensor
by name and shape. We filled every unmapped position with NaN and
required finite output. All five uncompressed hashes agreed with the
direct converter.

## Native inference

The tested [CUDA revision](https://github.com/jonathan6620/colabfold-cuda/commit/9bda0a52a0ffb2d9a699948c1bd53534d0f3f73b)
pins the [C++ reader](https://github.com/sokrypton/colabfold-cpp/commit/164f7b4ce19007a394399109663d69788c2092d6).
Use the appropriate CUDA toolkit for your GPU. Architecture codes
89 and 120 cover the two systems used for this port. The run below uses
one GPU.

~~~bash
CUDA="$W/cuda"
git init -q "$CUDA"
git -C "$CUDA" remote add origin https://github.com/jonathan6620/colabfold-cuda.git
rev=9bda0a52a0ffb2d9a699948c1bd53534d0f3f73b
git -C "$CUDA" fetch --depth 1 origin "$rev"
git -C "$CUDA" checkout --detach "$rev"
git -C "$CUDA" submodule update --init --depth 1
test "$(git -C "$CUDA/cpp" rev-parse HEAD)" = 164f7b4ce19007a394399109663d69788c2092d6
(cd "$CUDA" && bash build.sh --archs="89 120" af3)
~~~

For separate launches per target, prepare and run each member below.

~~~bash
python3 -IBS fleet.py prepare --features "$DATA" --out "$W/native" "${targets[@]}"
for n in "${targets[@]}"; do
  for m in "${members[@]}"; do
    (cd "$W/native/$n/$m" && "$CUDA/cf-af3" --model=nucleo1 \
      --weights="$W/$m" --defaults --steps=200 --recycles=9 --samples=5 \
      --ccd="$CCD" --batch=batch.txt)
  done
done
python3 -IBS fleet.py select --runner native --features "$DATA" \
  --out "$W/native" "${targets[@]}"
~~~

`fleet.py select` checks the inputs, seeds, samples and predictions. It
keeps each member’s highest mean predicted local distance difference test
score (pLDDT), then sorts these five values in decreasing order. Ties
use seed and sample number, then fleet order. Native summaries give
two decimals. The command writes `selected.json` before reading a
reference. The five files it names are relative to the target directory.
The default native pick in `fold.cif` uses a different ranker.

## Loading each model once for the whole panel

To measure throughput, use this block in place of the per-target preparation,
inference and selection block.
Set the same `targets`, `members`, `DATA`, `CCD` and `CUDA` as above.
Run in a fresh output directory. The batch files visit all targets at each
seed. Each input file is identical to its per-target counterpart.

~~~bash
python3 -IBS fleet.py prepare --features "$DATA" --out "$W/native" --batch "${targets[@]}"
for m in "${members[@]}"; do
  (cd "$W/native" && "$CUDA/cf-af3" --model=nucleo1 \
    --weights="$W/$m" --defaults --steps=200 --recycles=9 --samples=5 \
    --ccd="$CCD" --batch="batch-$m.txt")
done
python3 -IBS fleet.py select --runner native --features "$DATA" \
  --out "$W/native" --batch "${targets[@]}"
~~~

## Optional matched PyTorch control

Set `REFPY` to the absolute Python executable in the original release
environment. The protocol seeds differ from the defaults of
`fleet_predict.py`. Leave inference dropout off. Use the release model
configuration embedded in each checkpoint and the member flags from the
[original spec](../../../../fleet_specs/nucleo_casp_fleet.yaml).
The following calls use the original driver. The measured run used its
input builder and command generator with separate supervised processes
to record per-member duration, GPU load and library usage.

~~~bash
: "${REFPY:?path to the release Python interpreter}"
for n in "${targets[@]}"; do
  dirs=("$DATA"/eval_*/fleet_inputs/"${n,,}")
  test "${#dirs[@]}" -eq 1
  d="${dirs[0]}"
  test -s "$d/input.json"
  (cd "$N" && export PYTHONPATH="$N" INPUT_MSA_DIR="$d" INPUT_TEMPLATES_DIR="$d" \
    OUTPUT_DIR="$W/release/$n" NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
    "$REFPY" fleet_predict.py --input_json "$d/input.json" \
      --fleet_spec fleet_specs/nucleo_casp_fleet.yaml --seeds 101,102,103 \
      --n_sample 5 --top_n 5 --rank_by plddt --max_per_ckpt 1 --postprocess none \
      --postprocess_family v1 --openmm_iter 100 --timeout_per_ckpt_seconds 86400 \
      --inference_dropout false)
done
python3 -IBS fleet.py select --runner release --features "$DATA" \
  --out "$W/release" "${targets[@]}"
~~~

For the throughput control, replace the entire preceding shell block with
the following commands. `batch_release.py` calls the original fleet input
builder and command generator, then loads one model per process across
all requested RNAs. To check the inputs and commands without starting
inference, pass `--prepare-only` and omit the selection command. Use a
fresh destination for the subsequent run.

~~~bash
: "${REFPY:?path to the release Python interpreter}"
"$REFPY" -IB batch_release.py --nucleo "$N" --features "$DATA" \
  --out "$W/release" "${targets[@]}"
python3 -IBS fleet.py select --runner release --features "$DATA" \
  --out "$W/release" "${targets[@]}"
~~~

The [fleet evaluation protocol](../../../../evals/protocol.yaml)
sets `NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS=1`. For a separate comparison
with the [ordinary prediction setting](../../../../nucleo/model/utils.py),
pass `--keep-cache` to `batch_release.py` and use a fresh directory
for the outputs and scores. This sets the flag to zero while retaining
the same allocator, inputs and model commands. The runner writes
`cache_policy.txt` before starting inference. Keeping the cache may
require more GPU memory.

For timing, sum elapsed wall time for the five inference processes
per RNA or the five processes per panel. Start immediately before each
`cf-af3` or `predict_rna.py` launch and stop on exit. This includes model
loading, features and output writes. Keep the first native run with
weight cache creation separate. Exclude input downloads, conversion,
batch preparation, selection, relaxation and scoring. Internal log timers
cover different operations in the two implementations.

## Structural accuracy

Install US-align 20241108 and OpenStructure 2.11.1 using the
[scoring instructions](../../../../docs/install.md). Set `NUCLEO_USALIGN`
and `NUCLEO_OST` to their executables. The evaluator uses the locked
CPU environment with OpenMM 8.5.1. For a native-only run, set
`runners=(native)` below. The final collection step needs both runners
on all 15 targets.

~~~bash
uv sync --frozen --python 3.11 --extra relax
runners=(native release)
for arm in "${runners[@]}"; do
  args=(--nucleo "$N" --features "$DATA" --runner "$arm"
        --run "$W/$arm" --out "$W/metrics/$arm")
  .venv/bin/python -IB score_fleet.py "${args[@]}" --workers 4 "${targets[@]}"
  .venv/bin/python -IB fleet_pool.py "${args[@]}" "${targets[@]}"
done
if test "${#targets[@]}" -eq 15 && test "${#runners[@]}" -eq 2; then
  .venv/bin/python -IB fleet_summary.py --collect "$W/metrics" --results "$W/results.csv"
  .venv/bin/python -IB fleet_summary.py --results "$W/results.csv" --reference published
fi
~~~

The [released protocol](../../../../evals/protocol.yaml) selects on
raw confidence. To reproduce its structure metrics, `score_fleet.py`
applies the release's unrestrained OpenMM v1 recipe for 100 iterations
only to the five selected structures. A failed relaxation keeps the
release fallback and is counted. There is no retry or rank substitution.
Score calculations use [benchmark/scoring](../../../../benchmark/scoring)
on RNA. For each target, TM-score uses structural alignment of C1′ atoms
and normalization by reference length. Local distance difference test
(lDDT) scores include OpenStructure stereochemistry checks. Global distance
test total score (GDT-TS) uses OpenStructure. All-atom root mean square
deviation (RMSD) uses Kabsch superposition. Each best-of-five metric
takes its own maximum, or minimum for RMSD.

`fleet_pool.py` scores all 75 raw structures for diagnosis. Knowledge of
the reference is required to find the best of 75. That number does not
participate in ranking. The procedure does not estimate calibration over
75 relaxed structures. `fleet_summary.py` checks all 75 candidate keys
and the five confidence selections when collecting results. It resamples
whole paired targets 10,000 times with seed zero using the released
[bootstrap](../../../../evals/lib/stats.py).

## Timing GPU cleanup of the five fixed choices

This optional check measures how many of the confidence choices pass a
geometry screen, with no replacement. It is independent of the CPU
accuracy run above. Leave its predictions and scores in place. The
[screen](screen_fleet.py) loads the [OpenMM worker](../../../../runner/_postprocess_openmm_worker.py)
from this branch. Set `NUCLEO_OST` as above and make the allocated CUDA
device visible. Use one worker on a small card. On the RTX 5090 we
used four and processed the release batch first. The reference
comparison with `--keep-cache` used its own release output directory and
the same native batch.

~~~bash
uv sync --frozen --python 3.11 --extra cuda12
: "${NUCLEO_OST:?path to OpenStructure}"
workers=4
for arm in release native; do
  args=(--runner "$arm" --features "$DATA" --run "$W/$arm"
        --out "$W/$arm-screen")
  time .venv/bin/python -IB screen_fleet.py "${args[@]}" --workers "$workers" "${targets[@]}"
  .venv/bin/python -IBS screen_fleet.py "${args[@]}" --verify-only "${targets[@]}"
done
~~~

The measured cleanup process includes checking all raw confidence
values against the saved choices, the [panel screen](relax_panel.py)
and writing its results. The CPU replay verifies the saved attempts,
geometry decisions, file hashes and rank order. It runs outside the
timer. Sum the five inference process durations and the separate
cleanup duration. This excludes time between processes, input
preparation, conversion, reference scoring and CPU relaxation.

OpenMM uses mixed precision on CUDA with deterministic force accumulation.
An unsuccessful standard attempt triggers one retry with the ribose guard.
Both start from the same raw prediction, with hydrogen seed 101 and
reuse of initial hydrogen positions for that candidate. We restore
the original B-factors and omit the 5′ phosphate. The acceptance criteria
are no OpenStructure bond, angle or clash flags, no ribose inversions
and a root mean square C1′ displacement of 0.01 to 1.0 Å under the
[existing drift check](../../../../scripts/relax_qc/arbitrate_relax.py).
A failed first choice remains a first-choice failure even when another
rank passes. The screen omits Phenix and ligand-site review. It cannot
certify a submission.

## Checking the batched results

The [published-protocol batch](fleet_batch.csv) and the
[usual-cache control](fleet_default.csv) include the shared native
results. Run these from the experimental directory after the CPU
setup at the top of this page.

~~~bash
.venv/bin/python -IB fleet_summary.py --results fleet_batch.csv
.venv/bin/python -IB fleet_summary.py --results fleet_default.csv
~~~

Each entry in [fleet_repeat.csv](fleet_repeat.csv) compares a batch with
the same runner’s separate launches under the published protocol.
A matching draw has the same model hash and confidence record at the
same checkpoint, seed and sample. A matching selected label only
requires that the member retained the same seed and sample. We reused
CPU results only when all native records and rankings were identical.
The references were scored again.

The [timing table](fleet_stage_times.csv) and
[per-RNA screen counts](fleet_screen.csv) use `clear` for the fleet
protocol and `keep` for the usual PyTorch setting. Native has no
PyTorch cache flag. Peak device use is total card memory less minimum
sampled free memory, rounded up to MiB. This includes all resident
activity. Brief peaks can fall between samples. `passed_without_retry`
counts structures that passed on the standard attempt. In the per-RNA
table, `first_rank_passed` tells whether rank one passed on either
attempt. `passed` includes successes on either attempt.

## Checking large losses on new seeds

After the first pilot, we set review thresholds of 0.05 lower best
TM-score, 0.05 lower best lDDT or 0.10 lower first TM-score. An RNA
qualified when the same measure crossed its threshold in both the
separate launches and the batch with the published settings. The
usual-cache control played no part in this decision. These are
exploratory checks on three selected RNAs. Do not average them into
the 15-target comparison.

The two [new seed groups](fleet_fresh.csv) each contain three consecutive
seeds, five draws per seed and five checkpoints. Start in this directory
with the existing features, converted weights, CUDA build and reference
interpreter. Keep `N`, `W`, `REFPY`, `members`, `DATA`, `CCD`, `CUDA`,
`NUCLEO_USALIGN` and `NUCLEO_OST` from above. Use new directories under
`$W/repeat`. This makes two working copies with only the seed tuple in
`fleet.py` changed. Both runners and the score collectors read it.

~~~bash
set -euo pipefail
targets=(9CFN 9LEC 9NAM)
for first in 201 301; do
  base="$W/repeat/$first"
  mkdir -p "$base"
  mkdir "$base/tools"
  cp panel.py panel.json fleet_inputs.sha256 fleet_pool.py score_fleet.py \
    batch_release.py "$base/tools/"
  python3 -IBS - "$first" "$base/tools/fleet.py" <<'PY'
import sys
from pathlib import Path
first = int(sys.argv[1])
text = Path("fleet.py").read_text()
old = "SEEDS = (101, 102, 103)"
assert text.count(old) == 1 and first in (201, 301)
with Path(sys.argv[2]).open("x") as handle:
    handle.write(text.replace(old, f"SEEDS = {tuple(range(first, first + 3))}"))
PY
done
~~~

The first group starts with the original runner. The second starts with
native. These commands use the same CPU scoring as the primary run and
keep any raw fallback. Each pair of `scores.csv` and `pool.csv` files
records one runner’s five selected scores and all 75 raw TM-scores.

~~~bash
uv sync --frozen --python 3.11 --extra relax
for first in 201 301; do
  base="$W/repeat/$first"
  tools="$base/tools"
  order=(release native)
  if [ "$first" = 301 ]; then order=(native release); fi
  for arm in "${order[@]}"; do
    opts=()
    if [ "$arm" = native ]; then
      opts=(--batch)
      python3 -IBS "$tools/fleet.py" prepare --features "$DATA" \
        --out "$base/native" --batch "${targets[@]}"
      for m in "${members[@]}"; do
        (cd "$base/native" && "$CUDA/cf-af3" --model=nucleo1 \
          --weights="$W/$m" --defaults --steps=200 --recycles=9 --samples=5 \
          --ccd="$CCD" --batch="batch-$m.txt")
      done
    else
      "$REFPY" -IB "$tools/batch_release.py" --nucleo "$N" \
        --features "$DATA" --out "$base/release" "${targets[@]}"
    fi
    python3 -IBS "$tools/fleet.py" select --runner "$arm" --features "$DATA" \
      --out "$base/$arm" "${opts[@]}" "${targets[@]}"
  done
  for arm in native release; do
    args=(--nucleo "$N" --features "$DATA" --runner "$arm"
          --run "$base/$arm" --out "$base/metrics/$arm")
    .venv/bin/python -IB "$tools/fleet_pool.py" "${args[@]}" "${targets[@]}"
    .venv/bin/python -IB "$tools/score_fleet.py" "${args[@]}" --workers 4 "${targets[@]}"
  done
done
~~~
