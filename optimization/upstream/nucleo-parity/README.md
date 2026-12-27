# Native Nucleo inference with ColabFold CUDA

The [RTX 5090 comparison with experimental RNA structures](experimental/README.md)
tests whether five confidence selections reproduce the observed fold.
It separates multiple sequence alignments from structural templates and
reports the standard native path alongside the original Nucleo release.
The [two-case replay](experimental/COMMANDS.md#run-the-paired-native-build)
uses the upstream `faster` branches to test RNA templates on 9LEC and 9LEL.
The [single-RNA check](experimental/COMMANDS.md#one-seed-check-on-a-laptop)
uses one seed. The [6 GB laptop instructions](experimental/COMMANDS.md#two-rnas-on-a-6-gb-laptop)
also cover alternating both RNAs over five seeds. The optional
[geometry screen](experimental/COMMANDS.md#screen-relaxed-structures)
tests whether the original candidate pool can supply five relaxed models per RNA.
The [paired timing comparison](experimental/README.md#how-long-does-it-take-to-get-five-screened-structures-per-rna)
includes the cost of retries on both CPU and CUDA. The
[parallel screen](experimental/COMMANDS.md#reuse-hydrogen-placement)
shares the required ranks across workers and reuses the initial
hydrogen positions for a retry of the same candidate.

For a fast check, run the [two-target CASP17 evaluation](casp17/README.md).
It takes about 20 seconds on the Dell with the prepared weights and cached
Nucleo v1.0.4 outputs. It checks the original implementation separately
from the models submitted to CASP.

```bash
ssh dell-xps 'bash ~/code/colabfold-cuda-nucleo-20261223/parity/casp1/check.sh'
```

The patched build reproduced all ten original FP32 ranks. **The simplified
run still differs from the CASP17 submissions.** For the server group the
best one-to-one mean TM was 0.42716 on R2454 and 0.53193 on R2452. The
unmodified release on the same inputs gave the same numbers to five places.
The comparison uses submitted predictions as references. Experimental
structures are unavailable for these targets in this checkout.

The [extended check](casp17/README.md#additional-public-cases) adds a
345-nucleotide case and four cases of 389–394 nucleotides. Three more
targets with ligands test RNA scoring on existing structures.
[One native binary](casp17/README.md#one-build-across-seven-rna-targets)
matched all 35 original ranks across the seven RNA targets. The official
TM check passed 34 of 35 draws. The [separate formatting control](casp17/README.md#coordinate-format-check)
explains the remaining discrepancy.

For a production change, run the [seven recorded fleet cases](casp17/fleet/README.md).
On R2454 and R2452 the patched CUDA build matched all 88 FP32 draws and
ranks against each of two original captures across Distilled-2, PDB-1
and PDB-2. Only one selected structure met the strict relaxed comparison
against both originals. The [CPU follow-up](casp17/fleet/README.md#two-more-files-from-the-same-pools)
checks a second rank from one pool and identifies a duplicate. None
of the eight distinct selections reproduced its archived submission.
The two-case Distilled-2 command remains available as a shorter check.

Use the [long fleet panel](casp17/fleet/LONG.md) for deep RNA alignments,
full-precision templates and multi-chunk sampling. It covers 105 draws
from five additional public targets and 19 recorded file selections.
The [CPU input check](casp17/fleet/LONG.md#quick-cpu-check) reproduced
all 60 row selections and 26 template slots. Native CUDA matched 103
of 105 ranks and passed all raw checks on 101 draws against both
independent FP32 runs. The remaining differences include a
[rank swap on R2429](casp17/fleet/LONG.md#reproducing-the-two-r2429-failures)
that changes the selected prediction. After finalization, [11 of 19
selections](casp17/fleet/LONG.md#results-on-dell-xps) matched both
originals. The originals matched each other on 16 of 19. The native
build and the original FP32 and BF16 runs all missed the strict archive
threshold on every file.

The separate [conditioning branch check](casp17/conditioning/README.md)
tests archived templates and an MSA, secondary structure and signed
contacts. With the release sampler it matched all 65 FP32 ranks and
passed 64 of 65 strict draw checks. An exponent-form coordinate also
caused the original repeat to fail the same official TM comparison.
For each sampler, the [preview on CUDA main](casp17/conditioning/README.md#preview-on-cuda-main)
reproduced the corresponding branch's outputs byte for byte. These checks
are independent of the standard adapter below.

## For collaborating agents

Start with the [CUDA handoff](https://github.com/jonathan6620/colabfold-cuda/blob/nucleo1-dell-optimizations/dev/nucleo-handoff.md)
and [native implementation](https://github.com/jonathan6620/colabfold-cuda/commit/c036ae5904f48a0ba602f37ad349c9c541ec10ea).
The [patches for the rebased CUDA PR](contribution/README.md#apply-changes-to-the-rebased-nucleo-pr)
let reviewers test the native sampler and the performance changes independently.
Use the same two targets before and after a change. Report the binary digest,
run settings, elapsed time, failed comparisons and per-target scores separately.
Keep predictions on the test machine. Work on more public targets should
preserve the quick check. For work on historical agreement, compare one
recorded recipe change at a time with the same release and the same seed.

## Build choices

The assembly scripts start from [the CUDA fork at a7f89bb](https://github.com/jonathan6620/colabfold-cuda/commit/a7f89bba789f2253fe94c6c62d4ea469a11970a7)
and its existing [C++ submodule at 4f98b39](https://github.com/sokrypton/colabfold-cpp/commit/4f98b39fff119ecf6d929cee69d6d3b665650a39).
The pinned post-CASP checkpoint converts offline with the Python 3.11+
standard library and `zstd`. Inference runs entirely in the native CUDA
executable. The adapter has zero Python package dependencies.

[The upstream assembly](RUNBOOK.md#apply-the-tested-upstream-updates) also
includes the 21 newer CUDA commits through `f02dd10` and C++ main through
`8ac497b`. The [small seed fix and independent test](contribution/README.md)
apply directly to CUDA main without the Nucleo PR or the Dell optimizations.

Use [the runbook](RUNBOOK.md) to assemble a fresh checkout, build `cf-af3`
and convert the checkpoint. With those steps complete, run from the native
build directory.

```bash
python3 -BIS "$kit/predict.py" --binary ./cf-af3 --weights "$work/weights" \
  --input_json_path "$repo/agentic/benchmark/inputs_public/9CFN/input.json" \
  --dump_dir "$work/ranked" --seeds 404 --samples 5
```

`predict.py` takes Nucleo input JSON and writes a new local directory.
`9CFN/seed_404/predictions/9CFN_seed_404_sample_0.cif` is the top-ranked
prediction. The default seed is 101. For one or two explicit RNA chains,
the adapter sets ten trunk passes,
200 diffusion steps and FP32, verifies the seed used for each job, and
sorts by the unrounded confidence score. It rejects unsupported inputs
before running the GPU. Use the same sample count as the original, since
all samples in a diffusion chunk share one random stream.

The supported path uses the post-CASP checkpoint and unconditioned A, C, G
and U sequences. Each chain needs its own entry with count one. MSA files,
templates, chemical modifications, other molecule types and specialist
conditioning fall outside this path. The adapter stops on those inputs.
Training, fleet selection and OpenMM relaxation remain separate workflows.

A job already in AlphaFold 3 JSON can run without the adapter or Python.

```bash
./cf-af3 --model=nucleo1 --weights="$work/weights" --defaults --f32 \
  --job=job.json --seed=404 --out=fold.cif
```

Here `fold.cif` is the top prediction, `fold_sample0.cif` is draw zero, and
`fold_ranking_scores.csv` gives the mapping. The native binary's faster
default precision remains available by omitting `--f32`. Use **FP32** when
agreement with the original is required.

## How the native code matches the release

- `af3.patch` connects the Nucleo-specific paths, preserves explicit sampler
  choices, gives batch-line seeds priority over process seeds and then JSON
  defaults, and retains the precision of Nucleo's summary scores.
- `native/af3/src/` contains the original nucleotide reference geometry,
  the CPU streams used for rotations and MSA sampling, and CUDA code for
  the compact atom order, Gaussian draws, Karras levels and Euler updates.
  A separate CUDA compilation unit keeps fast math out of the random draws
  and the power operation. No PyTorch libraries are linked or loaded.
- `native/af3/prepare_nucleo.py` validates the release SHA-256 and reads
  tensor bytes by offset without loading the pickle. The 361 model records
  reproduced the trusted 1,472,587,326-byte uncompressed model exactly.
- `validation/` contains optional original-runner checks, scorer adapters,
  tests and table generators. `measurements/` contains the reduced local
  results. The reference and the training code remain separate from the
  inference dependencies.

## Agreement with the original implementation

On 23 December 2026, the same Dell XPS RTX 4050 Laptop ran both programs on
9CFN, 9NAM and 9E75. Five seeds (404–408), five draws per seed and three
targets gave 75 pairs. The original release used its ordinary reductions and
the same FP32 precision, with TF32 disabled in both matrix multiplication and
cuDNN and the torch triangle implementations. Each draw was paired using the
original pre-ranking order. The scorer required full coverage and sequence
identity. See [the validation protocol](VALIDATION.md) for the settings and
per-draw checks.

| Measure | [Original FP32 and native FP32](measurements/release-fp32-x5.json) |
|---|---:|
| Lowest direct TM, at printed precision | 1.00000 |
| Mean C1′ RMSD | 0.000644 Å |
| Largest C1′ RMSD | 0.009115 Å |
| Identical ranks | 75 / 75 |
| Same first choice | 15 / 15 |
| Largest absolute pLDDT difference | 0.002381 |
| Largest absolute ranking-score difference | 0.00000591 |

TM between implementations measures agreement. The next table uses
`benchmark/scoring` against experimental structures. “Selected” uses
confidence rank zero. “Best” gives each program access to the experimental
structure to choose the highest TM of its five draws.

| Runner | Mean TM, all draws | Selected TM | Best TM |
|---|---:|---:|---:|
| Original FP32 | 0.384504 | 0.372911 | 0.416932 |
| Native FP32 | 0.384503 | 0.372909 | 0.416933 |
| Original BF16 defaults | 0.385114 | 0.371411 | 0.417757 |

An independent [ordered-reduction control](measurements/controlled-fp32-x5.json)
also matched 75/75 ranks. The [one-sample control](measurements/controlled-fp32-x1.json)
covered ten targets, including seven holdouts at seed 919. Its worst C1′ RMSD
was 0.005346 Å. Results from different controls reuse some predictions and
should be interpreted separately.

### Holdouts, dimers and repeatability

The same FP32 comparison also passed on [seven held-out targets at seed
101](measurements/holdouts-fp32-x5.json) and [two two-chain homodimers
at seed 919](measurements/dimers-fp32-x5.json). Both chains were required
to keep their original names and order. Together with the primary targets
that makes 120 matching ranks and 24 matching first choices across 12
targets. The largest C1′ RMSD was 0.009115 Å. The [all-atom check](measurements/atoms-fp32-x5.json)
matched all 351,470 atom labels and occupancies, with a maximum all-atom
RMSD of 0.010235 Å. [Reversing the three jobs](measurements/native-repeat.json)
left all 57 output files byte-identical. A [mixed batch through the
adapter](measurements/combo-check.json) matched all ten ranked dimer
structures and repeated the monomer's ten CIF and summary files exactly.

The [integrated main build](measurements/upstream-fp32-x5.json) passed
50/50 comparisons on the ten monomers. A [six-sample check](measurements/upstream-fp32-x6.json)
on 9CFN and MOL9 passed 12/12 ranks, including the second diffusion chunk
and a process seed of zero. These checks reuse some earlier inputs.
The CASP17 check uses a separate pair of targets and the newer release.

### Precision matters

The original runner defaults to BF16. Comparing its default output to native
FP32 across the 75 draws gave [39 matching ranks and 9 of 15 matching first
choices](measurements/cross-precision.json), with a worst C1′ RMSD of 22.24 Å.
Even [two independent BF16 runs at seed 404](measurements/repeat-bf16.json)
changed 2 of 15 ranks, with a worst difference of 8.97 Å on this machine.
These results establish agreement at matched FP32 precision. They do not
establish byte equality or interchangeability with BF16.

### Corrected comparison with the earlier port

The old batch loop could silently keep the JSON seed of 404 in the sampler
despite a process seed of 405–408. This invalidates the earlier multi-seed
numbers. We repeated all three configurations with [verified sampler seeds](VALIDATION.md#seed-correction-repeated-runs-and-dimers).
The reference in every row below is the same original **BF16** run. Direct
TM compares corresponding samples, while selected and best TM compare
predictions to experimental structures.

| Native configuration | Mean direct TM | Same rank | Same first | Selected TM | Best TM |
|---|---:|---:|---:|---:|---:|
| [Previous CUDA fork](measurements/legacy.json) | 0.587982 | 15/75 | 4/15 | 0.380314 | 0.409456 |
| [Previous fork with Karras and Euler](measurements/karras.json) | 0.601062 | 12/75 | 3/15 | 0.366582 | 0.398641 |
| [Updated code, mixed precision](measurements/mixed.json) | 0.880555 | 37/75 | 12/15 | 0.365863 | 0.406955 |
| [Updated code, FP32](measurements/cross-precision.json) | 0.869298 | 39/75 | 9/15 | 0.372909 | 0.416933 |

Closer agreement does not guarantee higher selected TM on a small panel.
For example, the previous fork had the highest selected TM here. Use the
matched precision comparison above to assess implementation consistency.

### Timing on the Dell

For three jobs of 59, 129 and 165 tokens and five samples each, median
[native process time](measurements/times-original.json) was **85.28 s**.
It includes startup and writing files with a warm on-disk weight cache.
The original release reported **124.0 s** per seed in FP32 and **70.3 s**
with its BF16 defaults after loading the model. The [earlier optimized
PyTorch BF16 processes](measurements/previous-runtime.json) took **62.12 s**
including startup. These are descriptive times from validation runs. Some
native runs shared CPU time with a build or scoring. The runtime and numerical
tradeoff depends on the precision and device.
