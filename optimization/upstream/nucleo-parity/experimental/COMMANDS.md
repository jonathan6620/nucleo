# Replaying the public RNA panel

27 December 2026. Work from `optimization/upstream/nucleo-parity/experimental`.
The compact tables store public target IDs, lengths, slot counts, timings
and metrics. Run `python3 -IBS summary.py --metric best_tm` to check coverage
and print each paired mean. Python 3.11 or 3.12 suffices.

## Install the evaluator

Preparing native jobs and checking the compact tables use only Python's
standard library. To score structures, run the following in this directory.
The local [lock file](uv.lock) pins the Python packages separately from
the release's training environment.

~~~sh
uv sync --frozen --python 3.11
. .venv/bin/activate
python -IBS test_panel.py
python -IBS ../../../../tests/test_postprocess_worker.py
~~~

For CPU minimisation add `--extra relax` to `uv sync`. For the optional
NVIDIA path on Linux, use `--extra cuda12` instead. That extra includes
OpenMM. The 5090 test used a CUDA 12.9 toolkit and OpenMM 8.5.1. All
three installs work without PyTorch. Install US-align and OpenStructure
separately as described in [the installation guide](../../../../docs/install.md).
Set `NUCLEO_USALIGN` and `NUCLEO_OST` to their respective executable paths.

## Run the paired native build

Both [CUDA #777](https://github.com/sokrypton/colabfold-cuda/pull/777)
and [C++ #316](https://github.com/sokrypton/colabfold-cpp/pull/316)
merged into `faster`. The commands pin an upstream revision that includes
both and initialise its C++ submodule. Keep the checkout at the recorded
pin throughout the comparison.

Start with the two high-impact cases. Use absolute paths for `W` (a fresh
scratch directory), `CKPT` (the post-CASP checkpoint below) and `DATA`
(a feature cache). The build requires a compatible CUDA toolkit. For
scoring, set `NUCLEO_USALIGN` and `NUCLEO_OST` to the executables and use
a Python environment with the [benchmark dependencies](../../../../docs/install.md).
The native model, converter and input preparation have no PyTorch dependency.

~~~sh
set -eu
python3 -IBS test_panel.py
python3 -IBS panel.py fetch --features "$DATA" 9LEC 9LEL
rev=b5fdb3ad07f92081542a9ccb3049130b4a120c12
git init -q "$W/cuda"
git -C "$W/cuda" remote add origin https://github.com/sokrypton/colabfold-cuda.git
git -C "$W/cuda" fetch --depth 1 origin "$rev"
git -C "$W/cuda" checkout --detach "$rev"
git -C "$W/cuda" submodule update --init --depth 1
test "$(git -C "$W/cuda/cpp" rev-parse HEAD)" = 164f7b4ce19007a394399109663d69788c2092d6
(cd "$W/cuda" && bash build.sh af3)
python3 -IBS ../native/af3/prepare_nucleo.py --conditioning "$CKPT" "$W/expanded"
for mode in msa matched; do
  python3 -IBS panel.py prepare --features "$DATA" --mode "$mode" \
    --out "$W/$mode" 9LEC 9LEL
  (cd "$W/$mode" && "$W/cuda/cf-af3" --model=nucleo1 --weights="$W/expanded" \
    --defaults --steps=200 --recycles=9 --samples=5 --batch=batch.txt)
  python3 -IBS panel.py select "$W/$mode"
  python -IB score_panel.py "$W/$mode" --out "$W/$mode.csv"
done
~~~

Omit the two IDs in both commands to run all 15 in one process per mode.
For the timed comparison, run each triple in `summary.py` separately in
a fresh directory per mode and group. Count the eight identical controls
only once in `faster.csv`. The `matched` mode uses templates only where
the release accepted them. `panel.json` records the accepted slot indices,
coverage and SHA-256 checks for the released files. `panel.py sources` lists
their URLs. Selection writes `selected.json` without opening a reference.
Scoring checks the inputs, selection and reference again before evaluating
the selected and default models. Pass `--nucleo "$N"` to `score_panel.py`
to use a separate checkout of the release.

The upstream revision above reproduced the coordinates, confidence
files and ranking of all 1,125 reviewed draws on the 5090. It took
82.8 seconds with the base weights, 82.9 with the expanded weights and
no templates, and 85.8 with the available templates.

The [reviewed pair](https://github.com/jonathan6620/colabfold-cuda/commit/be22cc8be54b91fb91d417cfb4b878f76e7fd3ed)
includes the reader and CUDA validation fixes. It reproduced the coordinate
and confidence file hashes and rankings for 375 draws with each of three
settings on the 5090. The original bundle took 82.6 s, the expanded
bundle without templates 82.7 s and the matched inputs 85.8 s.

The [initial pair](https://github.com/jonathan6620/colabfold-cuda/commit/54c27701df1d66d908e7afab65cf7f506c475cfa)
combines [CUDA](https://github.com/jonathan6620/colabfold-cuda/commit/01c8a8bb846f2254f040418a093e727435cbd9c4)
with the [C++ reader](https://github.com/jonathan6620/colabfold-cpp/commit/7268f74e0124bab6463e5348c0336cb25d15e8e4).
The unmodified control used [CUDA a633a5ae](https://github.com/sokrypton/colabfold-cuda/commit/a633a5ae62579659ef22cc12029ff2268ea3f694)
and [C++ 9f15f3f](https://github.com/sokrypton/colabfold-cpp/commit/9f15f3f51e75c9a26bdc95c4920c0644e783e009)
with the base export. The paired build also ran without templates using
the base export (83.2 s). This comparison keeps the standard CUDA precision
and sampler throughout.

## One-seed check on a laptop

Use the checkout and expanded bundle above. Fetching a cached file
checks its hash. The following run only needs 9LEC. Set `NUCLEO_USALIGN`
and use the benchmark Python environment for the last command.

~~~sh
set -eu
python3 -IBS panel.py fetch --features "$DATA" 9LEC
for mode in msa matched; do
  run="$W/quick-$mode"
  python3 -IBS panel.py prepare --quick --features "$DATA" --mode "$mode" \
    --out "$run" 9LEC
  (cd "$run" && "$W/cuda/cf-af3" --model=nucleo1 --weights="$W/expanded" \
    --defaults --steps=200 --recycles=9 --samples=5 --batch=batch.txt)
  python3 -IBS panel.py select "$run"
  python -IB score_panel.py "$run" --tm-only --out "$run.csv"
done
~~~

`--quick` keeps seed 101, ten network passes and all five samples. These
five outputs all enter the best-of-five score. Their labels start with
`quick_` to keep them separate from the 25-draw evaluation. `--tm-only`
uses the benchmark's US-align path and omits the lDDT column. Omit that
option for the full scorer. Either scorer works at either sample count.

## Two RNAs on a 6 GB laptop

Use the [paired build commands](#run-the-paired-native-build) in a
fresh directory. In the clone step, use the following revision and
origin. The reader pin stays the same.

~~~sh
rev=9bda0a52a0ffb2d9a699948c1bd53534d0f3f73b
git init -q "$W/cuda"
git -C "$W/cuda" remote add origin https://github.com/jonathan6620/colabfold-cuda.git
~~~

Continue at `git -C "$W/cuda" fetch` above.
This separate fork branch limits temporary memory for
single-GPU Nucleo inference on cards of at most 8 GiB. It returns unused
pages between jobs and before diffusion under memory pressure, splits
streamed projections into chunks of at most 32,768 rows and halves the
chunk size for the FP32 transitions used to precompute the noise schedule.
The precompute decision includes these buffers and an extra 192 MiB for
the display and driver. The allocator can release idle pages to recover
that space. The sampler, precision and step count stay the same.
The upstream check for a submodule at C++ `main` will flag this pin.
Check the recorded C++ `faster` revision above to reproduce the reader.

The following commands use a prepared build, expanded weights and both
cached inputs. The test used a 6 GB RTX 4050 Laptop GPU and CUDA 12.9.
The 378-token 9LEC alignment contained 301 rows. The 476-token 9LEL
alignment had 2,432 rows. Each seed runs both jobs in one process with
the order shown. The full template run starts with the larger RNA.

~~~sh
set -eu
run_pair() {
  label=$1
  mode=$2
  shift 2
  run="$W/$label"
  python3 -IBS panel.py prepare --features "$DATA" --mode "$mode" --out "$run" "$@"
  (cd "$run" && "$W/cuda/cf-af3" --model=nucleo1 --weights="$W/expanded" \
    --defaults --steps=200 --recycles=9 --samples=5 --batch=batch.txt)
  python3 -IBS panel.py select "$run"
  python -IB score_panel.py "$run" --tm-only --out "$run.csv"
}
run_pair short-template matched --quick 9LEC 9LEL
run_pair short-msa msa --quick 9LEC 9LEL
run_pair full-template matched 9LEL 9LEC
run_pair full-msa msa 9LEC 9LEL
~~~

The reported durations cover a single warm-cache pass per command from
launch of `cf-af3` through its exit. Scoring runs separately. We monitored
GPU memory outside the executable and stopped trials below 1,024 MiB
free. The commands above do not enforce that workstation limit. Peak
observed temperature was 67 °C. To check the effect of batching, run
each target separately from the same build in fresh directories and
compare every seed and sample by its coordinate hash, confidence and rank. Compare
the rounded TM values with [the table](README.md#two-rnas-on-a-6-gb-laptop)
only on comparable hardware.

### Test the laptop changes with newer upstream code

We also tested [an upstream revision after the Ada template changes](https://github.com/sokrypton/colabfold-cuda/commit/e6fc146c1af2f6bcc80012679e4126c0d6400d8a)
with the same two laptop commits. To combine them locally, replace the
checkout steps in a fresh `W` with these commands.

~~~sh
set -eu
base=b5fdb3ad07f92081542a9ccb3049130b4a120c12
small=9bda0a52a0ffb2d9a699948c1bd53534d0f3f73b
up=e6fc146c1af2f6bcc80012679e4126c0d6400d8a
git init -q "$W/cuda"
git -C "$W/cuda" remote add origin https://github.com/sokrypton/colabfold-cuda.git
git -C "$W/cuda" remote add small https://github.com/jonathan6620/colabfold-cuda.git
git -C "$W/cuda" fetch --depth 1 origin "$up" "$base"
git -C "$W/cuda" fetch --depth 1 small "$small"
git -C "$W/cuda" checkout --detach "$up"
git -C "$W/cuda" submodule update --init --depth 1
test "$(git -C "$W/cuda/cpp" rev-parse HEAD)" = 164f7b4ce19007a394399109663d69788c2092d6
git -C "$W/cuda" diff --binary --abbrev=8 "$base" "$small" > "$W/laptop.patch"
git -C "$W/cuda" apply --index "$W/laptop.patch"
git -C "$W/cuda" diff --cached --check
test "$(git -C "$W/cuda" write-tree)" = 0dc42e6378801d59397b83ce8c5c8218573a3330
~~~

Continue at `bash build.sh af3` in [the build instructions](#run-the-paired-native-build).
Use the same four [laptop runs](#two-rnas-on-a-6-gb-laptop) to compare the
two builds. Compare the corresponding predictions by target, input
mode, seed and sample. On the 5090 we used the [five timing groups](#sampling-and-scoring)
for the base weights without templates and the expanded weights with
and without templates.

## Read an existing release run

The same ranking, screening and scoring scripts accept raw outputs of
`predict_rna.py`. To reproduce the original release invocation, see
[Sampling and scoring](#sampling-and-scoring). Reading its completed
files requires no checkpoint or PyTorch. Set `RESULTS` to the release's
dump directory and `W` to an absolute scratch path.

~~~sh
set -eu
python3 -IBS panel.py prepare-release --results "$RESULTS" --mode matched \
  --out "$W/release" 9LEC 9LEL
python3 -IBS panel.py select "$W/release"
python -IB score_panel.py "$W/release" --out "$W/release.csv"
~~~

Repeat `--results` for separate groups. Exactly one directory must contain
each requested target. Use `--quick` for seed 101 alone. Each
`<ID>/seed_<seed>/predictions` directory must contain five unrelaxed CIF
files with their five summary JSONs. The index links to these directories
and records a digest over both kinds of file. Keep the originals in place.
The mode is a declaration by the caller. The output files alone cannot
verify which alignments or templates supplied the input. In the timed
comparison we also checked those inputs, slot counts and seeds against
the records of the original jobs.

### Prepare release inputs

To run the comparison from scratch, generate the input list for
`predict_rna.py` from the same feature cache as native. The command
checks the alignments and templates before recording their absolute
paths. Use the resulting JSON as `--input_json_path` in the
[release command](#sampling-and-scoring). Keep the cache in place.

~~~sh
python3 -IBS panel.py release-input --features "$DATA" --mode matched \
  --out "$W/input.json" 9LEC 9LEL
~~~

Omit both IDs for all 15 or pass the same three IDs used in each timing
group. Use `--mode msa` for the alignment controls. With `matched`, only
the seven eligible RNAs include a template CSV. The release applies
its own evaluation gate with up to four slots. After relocating the
feature root, this command reproduced the exact input JSON hashes of
all five timed release groups.

## Screen relaxed structures

Use an already selected run and a fresh output directory. The optional
step needs Gemmi, NumPy, SciPy, OpenMM and the release's OpenStructure
executable. It uses one CPU thread per OpenMM worker. For a small example
set `run="$W/quick-matched"`. A complete run such as `"$W/matched"` also
has up to 20 candidates in reserve per target.

~~~sh
set -eu
run="$W/matched"
out="$W/relaxed"
python3 -IBS ../../../../tests/test_postprocess_worker.py
python -IB relax_panel.py "$run" --out "$out" --hydrogen-seed 101 --workers 2
python -IB score_panel.py "$run" --relaxed "$out" --out "$W/relaxed.csv"
~~~

`--workers` defaults to one. The default screen gives each worker a
separate RNA and starts a new OpenMM process for every minimisation.
The [seeded retry option](#reuse-hydrogen-placement) also lets multiple
workers share an RNA. The choice always follows confidence order.

`--hydrogen-seed` is independent of the prediction seeds. It starts
the two OpenMM variants from the same random hydrogen placement. The
worker on this branch provides the switch. Omit it for the unseeded
release behavior. The original comparison below used the unseeded
worker. To use the unmodified release in a separate checkout, pass
`--nucleo "$N"` to both scripts and omit `--hydrogen-seed`. For scoring,
`--tm-only` still needs US-align. The preceding geometry screen always
needs OpenStructure.

1. Recompute the confidence order and verify `selected.json`. Start at
   rank one even if a lower rank scored better against the reference.
2. Run the release's RNA extraction and OpenMM worker, with `--iter 100`
   and `--k 0.0`. Restore the original B-factors with
   `scripts/restore_pdb_atoms_and_bfactors.py --drop-5p`. This leaves the
   stripped 5′ phosphate out of the measured structure.
3. Require zero clashes, bad bonds and bad angles from `bundle_qc.run_ost`
   and zero inverted ribose centres from `bundle_qc.chirality`. Check
   every C1′. Require 0.01–1.00 Å RMS displacement from the raw prediction
   in the same frame, using `arbitrate_relax.drift`. This checks whether
   minimisation moved the model. The reference TM-score uses US-align
   superposition.
4. For a failed geometry screen or an OpenMM NaN, retry from the raw
   model with `--ribose-chirality-guard`. If both fail, continue down
   the confidence order. Stop at five survivors or exhaustion. Missing
   dependencies, corrupt files and other worker errors stop the run.
5. Only the separate scorer opens references. It checks the raw inputs,
   attempt records and relaxed file hashes before scoring. Its `kept`
   column counts survivors. A target without survivors retains an empty
   score. Compare best-of-five only where both runners returned five.

The output is an evaluation directory. The screen omits Phenix and the
5′-phosphate checks required for a CASP submission. Keep the raw files,
`result.json` records and relaxed structures together for local replay.

### Optional OpenMM CUDA run

The default screen uses CPU workers. To compare CUDA, repeat on the
same selected structures with a fresh output directory. Both the native
and release runs accept this option. Use one worker and point
`CUDA_VISIBLE_DEVICES` at the card allocated to this job.

~~~sh
set -eu
uv sync --frozen --python 3.11 --extra cuda12
. .venv/bin/activate
run="$W/matched"
out="$W/relaxed-cuda"
python -IB relax_panel.py "$run" --out "$out" --hydrogen-seed 101 --cuda
python -IB score_panel.py "$run" --relaxed "$out" --out "$out.csv"
~~~

For the original runner's predictions use `run="$W/release"` and choose
another fresh `out`. The worker requests CUDA explicitly for both
hydrogen placement and energy minimisation, with mixed precision and
deterministic force accumulation. A missing CUDA plugin or unavailable
device stops the run. A NaN coordinate, nonfinite initial energy or
nonfinite final CUDA energy fails that attempt. The panel retries the
candidate or advances to the next rank. It stops on other worker errors,
including timeouts. The same confidence order and geometry checks
apply. Equal seeds do not imply identical hydrogen positions after
minimisation or identical pass decisions across platforms.

CUDA choices and scores carry `use_cuda` and `_relaxed_cuda_` respectively.
The scorer rejects mixed CPU and GPU attempts. `release_full` and
`release_quick` identify predictions read from release outputs.

### Replay the paired CPU and CUDA screen

Use all 15 targets. Each input directory must contain the full
five-seed selection. The release comparison uses the repeated timed
predictions from [repeat.csv](repeat.csv), so its raw files differ
from those used in the earlier unseeded test. Both platforms read
the same raw files for a given runner. Each starts with the same
hydrogen seed for every attempt.

~~~sh
set -eu
for runner in native release; do
  run="$W/matched"
  if [ "$runner" = release ]; then run="$W/release"; fi
  for device in cpu cuda; do
    out="$W/screen-$runner-$device"
    set -- --workers 8
    if [ "$device" = cuda ]; then set -- --workers 1 --cuda; fi
    python -IB relax_panel.py "$run" --out "$out" --hydrogen-seed 101 "$@"
    python -IB score_panel.py "$run" --relaxed "$out" --out "$out.csv"
  done
done
python3 -IBS summary.py
~~~

[platforms.csv](platforms.csv) gives the five retained raw confidence
ranks in order. `failures` counts numerical failures of minimisation,
which are a subset of all unsuccessful attempts. `guarded_kept` counts
models that required the second attempt. For five survivors the number
of attempts is twice the last accepted rank minus five, plus the
number of guarded survivors. The replay checks that identity, the
rank order and the completeness of all four panels. A shared rank
refers to the same raw model in two screens of one runner. Comparing
rank numbers across the native and release runners would pair
different structures.

[cleanup_times.csv](cleanup_times.csv) records elapsed seconds for
the screen with verification, input conversion, retries, B-factor
restoration and geometry tests. Reference scoring follows the timer.
Each CPU worker used one OpenMM thread. A single GPU worker ran each
minimisation in a fresh process. Our workstation monitor checked the
card for 1.25 seconds before each CUDA attempt, monitored the job
throughout and verified the input and selection again. The GPU times
include these checks. The CPU and GPU jobs could overlap on different
CPU cores. The commands here run sequentially without the site monitor.
The sums in `summary.py` combine these times with separately recorded
inference times and exclude model conversion and reference scoring.

### Reuse hydrogen placement

For a faster screen add `--reuse-hydrogens --hydrogen-seed 101`.
If standard cleanup fails, the second minimisation can use the original
hydrogen positions for that same input. Both attempts start from the
raw structure. Each builds a separate force system and OpenMM context.
The guarded retry never starts from the failed minimisation. A failed
placement leaves nothing to reuse. The screen checks the input hash
before reuse and drops the saved positions after a retry or when the
next prediction starts.

With several workers, the screen sends out at most the five ranks
needed initially. Each candidate failing both attempts makes one
further rank necessary. It gives longer RNAs priority and reads
completed records in confidence order. Each process has its own random
state. A GPU worker needs its own CUDA context and memory. Start with
one on a small card. The four-worker check used a 32 GB RTX 5090.

For the fast GPU comparison on that workstation, run the two
`cuda_parallel` commands below. The other methods separate time spent
placing hydrogens from time saved by splitting ranks. Use the same
timed raw outputs as the [paired screen](#replay-the-paired-cpu-and-cuda-screen).
Keep the outputs separate from any previous evaluation.

~~~sh
set -eu
run_nucleo_screen() {
  runner=$1
  method=$2
  shift 2
  run="$W/matched"
  if [ "$runner" = release ]; then run="$W/release"; fi
  out="$W/$runner-$method"
  time python -IB relax_panel.py "$run" --out "$out" --hydrogen-seed 101 "$@"
  python -IB score_panel.py "$run" --relaxed "$out" --out "$out.csv"
}
run_nucleo_screen native cuda_parallel --cuda --workers 4 --reuse-hydrogens
run_nucleo_screen release cuda_parallel --cuda --workers 4 --reuse-hydrogens
run_nucleo_screen native cuda_fresh --cuda --control fresh
run_nucleo_screen native cuda_serial --cuda --reuse-hydrogens
run_nucleo_screen release cuda_serial --cuda --reuse-hydrogens
run_nucleo_screen release cuda_fresh --cuda --control fresh
run_nucleo_screen native cpu_serial --workers 8 --control by-target
run_nucleo_screen native cpu_parallel --workers 8 --reuse-hydrogens
run_nucleo_screen release cpu_parallel --workers 8 --reuse-hydrogens
run_nucleo_screen release cpu_serial --workers 8 --control by-target
python3 -IBS summary.py
~~~

The two controls supply a fresh placement on every attempt in a
single process (`fresh`) or reuse positions with one worker per active
RNA (`by-target`). The latter still processes up to eight RNAs at once.
Run the CPU rows in the environment with the `relax` extra or with
`cuda12` and the GPU rows with `cuda12`. The in-process options rely
on the job launcher for a wall time limit. Our workstation launcher
monitored each GPU run continuously under one exclusive lock. It checked
memory, temperature, competing activity and loaded libraries. The
commands here omit the site monitor.

[retries.csv](retries.csv) records selected ranks, attempt counts,
placements reused and scores. [retry_times.csv](retry_times.csv)
records worker counts and elapsed cleanup time. Scoring runs after
the timer. For each runner `summary.py` compares ranks on CPU with
`cpu_serial`, single-worker CUDA with `cuda_fresh` and four-worker CUDA
with `cuda_serial`. The last two columns count RNAs with the same first
choice and members shared between the two selected sets.
The controls reproduce the scheduling and placement policies of
the instrumented trials. The original trials used a separate launcher
before both controls were exposed as command-line options.

### Time one batch through cleanup

[The direct measurements](batch_times.csv) use one model load for all
15 targets. Use a fresh absolute scratch path `B` and a feature cache
`DATA`. Follow [the build instructions](#run-the-paired-native-build)
with [the 6 GB fork revision](#two-rnas-on-a-6-gb-laptop) for this run.
On a 5090 the memory adjustments for small GPUs are inactive. Set `W`
to that build's scratch directory with the expanded weights, `N` to
the [pinned Nucleo release](#inputs-and-model) and `CKPT` to its
post-CASP checkpoint.
Run the commands in the evaluator environment with the `cuda12` extra.
Keep the evaluator's own checkout as the working directory so that
`relax_panel.py` loads the worker with seeded retries from this branch.
For native alone leave `RELEASE_PYTHON` unset. For the paired comparison
set it to the absolute interpreter path in the release environment.
The 5090 comparison used the Blackwell environment for that control.

Use `panel.py release-input` to make the matching JSON for the release.
It reads the same checksummed sequences and alignments as native. It
points the release at its original template CSVs and requests the
evaluation gate for the seven eligible RNAs. The release applies the
gate itself. The absolute feature paths must stay valid on the host.

~~~sh
set -eu
mkdir "$B"
python3 -IBS panel.py fetch --features "$DATA"
python3 -IBS panel.py prepare --mode matched --features "$DATA" --out "$B/native"
if [ -n "${RELEASE_PYTHON:-}" ]; then
  python3 -IBS panel.py release-input --mode matched --features "$DATA" --out "$B/input.json"
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENMM_CPU_THREADS=1
screen_batch() {
  python3 -IBS panel.py select "$B/$1"
  python -IB relax_panel.py "$B/$1" --out "$B/$1-screen" \
    --cuda --workers 4 --hydrogen-seed 101 --reuse-hydrogens
}
time_native_batch() {
  (cd "$B/native" && "$W/cuda/cf-af3" --model=nucleo1 --weights="$W/expanded" \
    --defaults --steps=200 --recycles=9 --samples=5 --batch=batch.txt)
  screen_batch native
}
time_release_batch() {
  WANDB_MODE=disabled PYTHONPATH="$N" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$RELEASE_PYTHON" -BP "$N/runner/predict_rna.py" \
    --model_name nucleo_post_casp --load_checkpoint_dir "$(dirname "$CKPT")" \
    --input_json_path "$B/input.json" --dump_dir "$B/output" --use_wandb False \
    --load_strict True --num_workers 0 --seeds 101,102,103,104,105 \
    --sample_diffusion.N_sample 5 --ranking.top_n 0 --postprocess.recipe none
  python3 -IBS panel.py prepare-release --mode matched --results "$B/output" --out "$B/release"
  screen_batch release
}
score_batch() {
  python -IB score_panel.py "$B/$1" --nucleo "$N" \
    --relaxed "$B/$1-screen" --out "$B/$1.csv"
}
time time_native_batch
score_batch native
if [ -n "${RELEASE_PYTHON:-}" ]; then
  time time_release_batch
  score_batch release
fi
~~~

Both runners used a warm filesystem cache, one RTX 5090 and the same
four logical CPUs. The timer ran from the start of the inference safety
check through completion of the screen. It included both safety checks,
process startup, indexing and confidence ranking. The two stage times
measure subprocess execution alone. The wall time includes the work
between them. Scoring, builds, input JSON preparation and weight conversion
were separate. These commands omit site monitoring. Use Bash and set
`CUDA_VISIBLE_DEVICES` to the GPU assigned to your job before running the block.

The five-process comparison and the single batch used the same release
runner. For each process we recorded the interval from process start
to [the first target log line](https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/c48a9cb3f3f8977841b53160efa7352deb462c3e/runner/predict_rna.py#L773-L792)
containing `N_asym` and `N_token`. The input has been prepared at that
point and the first forward pass has yet to run. The five intervals
totalled 250.626 s, compared with 44.455 s in one batch. Each run
started with a different RNA.

[batch.csv](batch.csv) uses the same attempt and score definitions as
[the paired screen](#replay-the-paired-cpu-and-cuda-screen). Compare each
runner with its own four-worker screen in [retries.csv](retries.csv).
`same_raw` counts draws that reproduced both file hashes, confidence
values and default selection for the same seed and sample index.
`same_first` and `shared` count agreement in the first label and overlap
among all five seed and sample labels. The labels alone do not guarantee
identical coordinates when the raw predictions changed.
For each of the three scores, `summary.py` reports the mean absolute
gap across targets and the most negative and positive changes, taking
native minus release.

### Reading the screened comparison

[screen.csv](screen.csv) uses the original native and release runs with
matched features and five prediction seeds. It compares the same raw
confidence selections as `faster.csv` and `baseline.csv`. We ran **both**
variants on all 75 initial choices for each runner to measure their
overlap. For the reported selections, keep the standard output when
it passes. Count the guarded attempt only if standard fails. Process
later ranks only for the remaining empty places. The compact table
reports attempts this policy requires, excluding extra diagnostics.

| Fields | Meaning |
|---|---|
| `standard_*`, `guarded_*` | Initial five with a failed minimisation, at least one inversion after minimisation, or all checks passed |
| `retry_pass` | Number of the initial five passing at least one variant |
| `kept`, `last_rank`, `ranks` | Number returned, last rank tried, raw confidence ranks of the returned models |
| `relaxations`, `guarded_kept` | Attempts with retries and replacements, number of guarded structures kept |
| `first_tm`, `best_tm`, `best_lddt` | First and independent maxima over the five returned, using the benchmark below |
| `extra_100`, `extra_500` | Separate diagnostic on original choices failing both variants. Newly passing at each cap with hydrogen seed 101 |

For that diagnostic, take the raw RNA PDB in each failed rank's
`input.pdb`. Set `INPUT` and `OUT` to absolute paths to the input and a
fresh output directory. Use this branch's worker. Run the following for
`ITER=100` and, only after a completed but failing geometry screen,
`ITER=500`, always from the same input.

~~~sh
export CUDA_VISIBLE_DEVICES=-1 OPENMM_CPU_THREADS=1 OPENMM_DEFAULT_PLATFORM=CPU
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -IB ../../../../runner/_postprocess_openmm_worker.py \
  --input "$INPUT" --output "$OUT/guard-$ITER.pdb" --k 0.0 --iter "$ITER" \
  --ribose-chirality-guard --hydrogen-seed 101
~~~

Restore B-factors and apply the same movement and geometry checks as
in `relax_panel.py`. A longer cap does not guarantee more movement.
All 19 extra runs at 100 completed. Nine needed a 500-iteration check.
Use `python3 -IBS summary.py` to verify the compact table and print
both the raw and screened comparisons.

## Measure inference time

For [timings.csv](timings.csv) we used the initial pair, the matching
PyTorch release and the five groups in `summary.py`. Run both on a single
RTX 5090 after warming the weight cache. Alternate which runner goes first
by group, starting with native. For each group pass its three IDs to
`panel.py prepare --mode matched`, then use the native command above and
the release command below. The release uses the same alignment and its
own reader for each accepted template. Keep each process's working
directory and outputs separate. Sum launch-to-exit times over groups
for each implementation before taking their ratio. [repeat.csv](repeat.csv)
holds the second release run. The native run reproduced the earlier
375 draws. Recompute both comparisons with the following commands.

~~~sh
python3 -IBS summary.py --metric first_tm
python3 -IBS summary.py --metric best_tm
python3 -IBS summary.py --metric best_lddt
~~~

## Inputs and model

Use [Nucleo v1.0.4](https://github.com/RNA-Structure-AI-HHMI/nucleo/tree/c48a9cb3f3f8977841b53160efa7352deb462c3e)
for the checkpoint configuration, `runner/predict_rna.py`, the input
for each target in `agentic/benchmark/inputs_public` and the matching
resolved reference in `benchmark/data/gt`. The 15 targets in
[summary.py](summary.py) have one unmodified RNA chain and a matching
experimental reference. Use the full sequence. The benchmark matched
237 of 241 resolved residues on 9G4J. Only 68 of 129 positions on 9NAM
were resolved.

Use the [public feature release](https://huggingface.co/datasets/RNA-Structure-AI-HHMI/nucleo-eval/tree/v1.0.1/data)
with the tagged Nucleo checksums. Read the query-matched `rnacentral.a3m`
and the target's `templates_mmseqs` CSV. Apply `EVAL_TEMPLATE_GATE`
through `read_template_csv` in inference mode, keeping the first four
accepted slots or fewer. Map each accepted slot's C1′ coordinates onto
the query, preserving missing positions. Use the same input files for
both runners. No reference coordinates enter the input or selection rule.

The post-CASP checkpoint has SHA-256
`88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51`.
From this directory, set `CKPT` to its local path and `W` to an empty
directory. The [converter](../native/af3/prepare_nucleo.py) uses Python
and zstd without PyTorch.

~~~sh
python3 -IBS ../native/af3/prepare_nucleo.py "$CKPT" "$W/base"
python3 -IBS ../native/af3/prepare_nucleo.py --conditioning "$CKPT" "$W/expanded"
~~~

The expanded export adds 123 records, with the same shapes and values
for all 361 shared tensors. The original comparison used these revisions.

| Runner | CUDA | C++ |
|---|---|---|
| Standard | [e0875b2d](https://github.com/sokrypton/colabfold-cuda/commit/e0875b2d4b02326fa5d5f2e725b0ca725a7c4de4) | [a506307b](https://github.com/sokrypton/colabfold-cpp/commit/a506307bc306841f67fbbbcab72dfb823b917287) |
| Experimental | [d81f6d14](https://github.com/jonathan6620/colabfold-cuda/commit/d81f6d1473557337057820cf8870516f64181d63) | local `02c16a2b223ed50aee0e151293307d67c6f03ce4` |

The experimental runner used the [proposed C++ coordinate exporter](https://github.com/ramithuh/colabfold-cpp/pull/1)
rebased with conditioning on `92f649a9`. This local fixture differs from
the C++ pin of [CUDA PR 555](https://github.com/sokrypton/colabfold-cuda/pull/555).
It used `--nucleo-bf16 --nucleo-rng-blocks=1024`, base weights without
templates and expanded weights with them. The historical comparison is
provided for interpretation. It requires this extra C++ fixture to rerun.

## Sampling and scoring

The timing unit is one process per group in `summary.py`. Within a group,
iterate over seeds 101–105 and then over targets. The seven template cases
use the same groups filtered to eligible targets. Skip the empty group.
The common effort is ten network passes, 200 diffusion steps and five
samples per seed. The random streams differ. Time process launch to exit,
including feature construction and writing files, after building the
executables and decoding weights. Exclude conversion, scoring and cleanup.
Use one GPU. The measurement used the 5090 with CUDA 12.9 and Torch 2.11
for the original implementation.

For a standard run in a fresh group directory, put one line per job in
`batch.txt` with `<dir>/fold.cif --job=<dir>/input.json --seed=<seed>`.
Supply that seed and the same RNA sequence and unpaired alignment in
the job. The release consumes one JSON list per group. Set `N` to
the v1.0.4 checkout and `CUDA` to the built CUDA checkout.

~~~sh
"$CUDA/cf-af3" --model=nucleo1 --weights="$W/base" --defaults \
  --steps=200 --recycles=9 --samples=5 --batch=batch.txt
PYTHONPATH="$N" python -BP "$N/runner/predict_rna.py" \
  --model_name nucleo_post_casp --load_checkpoint_dir "$(dirname "$CKPT")" \
  --input_json_path input.json --dump_dir output --use_wandb False \
  --load_strict True --num_workers 0 --seeds 101,102,103,104,105 \
  --sample_diffusion.N_sample 5 --ranking.top_n 0 --postprocess.recipe none
~~~

With the v1.0.4 benchmark tools configured, score a choice against its
reference from `$N/benchmark`.

~~~sh
python -m scoring.score pair --model "$MODEL" --reference "$REFERENCE"
~~~

Use `tm` from US-align (20241108) on matched C1′ atoms after rigid
superposition, reference normalised, and `lddt_ost` from OpenStructure
2.11.1. Rank by descending mean predicted lDDT, then ascending seed and
output file index. Retain five of the 25 candidates.

| Column | Per-target calculation |
|---|---|
| `default_tm` | Average TM of each seed's default output, the release's first file or the native winner |
| `first_tm` | TM of the first pooled confidence choice |
| `best_tm` | Highest TM among the five choices |
| `best_lddt` | Highest stereochemistry-checked lDDT among those same five choices |
