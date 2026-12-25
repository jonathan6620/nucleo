# CASP17 regression checks for Nucleo

The default check takes about 20 seconds on the prepared Dell. To try
the changes on [CUDA PR 47 at `35b3a59`](https://github.com/sokrypton/colabfold-cuda/commit/35b3a5955aec056e04c5740c1f5dd07aaaf0997f),
start with the [reproducibility patch](../contribution/pr47/parity.patch).
The [kernel changes](../contribution/pr47/performance.patch) are optional.
The [patch instructions](../contribution/README.md) include the C++ pin.

Use the same panel before and after a change. The quick test asks two questions.

1. Does the native implementation reproduce the same ten samples and their
   ranks as Nucleo v1.0.4 at the same precision?
2. How similar are these five-model sets to the actual CASP17 submissions?

The first check passes on the patched Dell build. **The second still shows
a large difference.** The submissions used different checkpoints, templates,
alignment data, selection and relaxation. Matching a bare post-CASP checkpoint
does not reproduce the campaign.

The [fleet check](fleet/README.md) tests five server selections and two
base selections on the same two targets. It uses the recorded seeds,
sample counts, template maps, MSA settings and file ranks for three
released checkpoints. It includes a portable score check, paired raw
comparisons and independent CPU relaxation. The commands below still
use the post-CASP checkpoint.

The [long fleet panel](fleet/LONG.md) adds 15 PDB-1 and PDB-2 pools on
R2350–R2353 and R2429. It keeps the archived alignments and templates,
including the gaps in R2429. The [CPU input check](fleet/LONG.md#quick-cpu-check)
compares 60 MSA sampling passes and 26 template slots without weights
or PyTorch. The quick check retains its original scope.

For the [conditioning branch](conditioning/README.md), use its own build
and expanded post-CASP weights. The 13-case check compares archived
templates, alignment data, secondary structure and contact inputs.
It includes a reversed batch, a CPU replay and an original repeat control.

## Run it on dell-xps

No environment activation or download is needed. Run from a machine with
the usual SSH configuration. The default binary is the tested combination
of CUDA main, C++ main, the two Nucleo PRs, the performance patches and the
local accuracy changes. See [the assembly instructions](../RUNBOOK.md).

```bash
ssh dell-xps 'bash ~/code/colabfold-cuda-nucleo-20261223/parity/casp1/check.sh'
```

For an agent's own native build, give the absolute path on the Dell.
The binary must accept `--model=nucleo1`, `--batch` and `--f32`.

```bash
ssh dell-xps 'bash ~/code/colabfold-cuda-nucleo-20261223/parity/casp1/check.sh --binary "$HOME/code/colabfold-cuda-nucleo-20261223/parity/v04/cf-af3"'
```

The command takes the shared lock, checks power, existing compute processes,
free device memory and pause markers, runs the two targets in one process,
then scores on CPU. It prints the new result directory under
`parity/casp1/runs/<UTC>-<suffix>/result/`. Keep the raw outputs on the
Dell. The small `report.json` contains the binary and weight digests,
guard measurements, elapsed times, confidence deltas, ranks and comparison
matrices. No output is uploaded.

- The normal exit status checks agreement with the cached FP32 release.
  An exit of zero makes no claim about the historical submissions.
- Append `--require-submission server` to also require rank-for-rank
  geometry agreement with the submitted server models. This **currently
  exits 1** with both target names in `failed_checks`. The other groups are
  `base` and `expert`. R2452's server predictions were also held as expert.
- When comparing changes, use the same sample count, inputs and precision.
  Report `original_fp32_match`, each target's `submissions.server` results,
  run time and binary digest. Check the longer [holdouts](../VALIDATION.md)
  before making general accuracy or speed claims.

## Additional public cases

The original quick command stays available. The extended launcher uses
the same GPU lock, scoring environment, weights and seed. A fresh native
run still uses five samples per target. The historical checks compare the
RNA component of each submission, with full sequence and C1′ coverage.
For `ribozymes` the launcher selects the rebased PR with the parity
patch and the [small-memory patch](../contribution/README.md#fit-the-longer-fp32-cases-on-the-laptop).
Other native panels default to the integrated build. Use `--binary` to
override the choice.

| `--panel` | Targets | RNA lengths | Archived models | Modes |
|---|---|---|---:|---|
| `quick` (default) | R2454, R2452 | 22, 51 | 25 | Native, replay or existing structures |
| `r2429` | R2429 | 345 | 15 | Native, replay or existing structures |
| `ribozymes` | R2350, R2351, R2352, R2353 | 389, 389, 389, 394 | 60 | Native, replay or existing structures |
| `holo` | R2365, R2387, R2390 | 60, 43, 34 | 45 | Existing structures only |

The holo panel preserves the released GTP, NAD and NMN inputs. It scores
RNA geometry only. It does not measure ligand placement or contacts.
Requests to generate or replay native holo predictions fail before launch.

The `ribozymes` run currently **returns 1** on the Dell because the
official TM on R2351 falls below the threshold. Its full report is
available even with that status. See the [coordinate-format check](#coordinate-format-check)
before debugging the sampler.

```bash
ssh dell-xps 'bash ~/code/colabfold-cuda-nucleo-20261223/parity/casp1/check-extended.sh --panel r2429'
ssh dell-xps 'bash ~/code/colabfold-cuda-nucleo-20261223/parity/casp1/check-extended.sh --panel ribozymes'
ssh dell-xps 'bash ~/code/colabfold-cuda-nucleo-20261223/parity/casp1/check-extended.sh --panel holo --submitted server --require-submission server'
```

The last command needs no GPU. It reuses the archived server structures
as a positive control. A self-match should give TM 1 and RMSD 0. For
an agent's own structures, replace `--submitted server` with
`--predictions /absolute/path/to/outputs`. This expects the five ranked
Nucleo files for each target at
`<target>/seed_101/predictions/<target>_seed_101_sample_{0..4}.cif`.
For a previous native run, use `--replay /absolute/path/to/result/native`.
The replay checks the actual jobs and seeds against the requested panel.

The [run log](COMMANDS.md) gives the reference settings, validation commands
and recorded memory limits. Use [compact.py](compact.py) to check the
replay before sharing a numeric summary. It verifies every submission
matrix, draw, rank and release-file digest against the corresponding
run records. Keep the coordinate files on the test machine.

## What the numbers mean

[The official release](https://github.com/RNA-Structure-AI-HHMI/nucleo/tree/c48a9cb3f3f8977841b53160efa7352deb462c3e/casp17)
contains two small late RNA targets with bare inputs and public submissions.
[R2454](../../../../casp17/R2454/README.md) has 22 nucleotides.
[R2452](../../../../casp17/R2452/README.md) has 51.
[R2453](../../../../casp17/R2453/README.md) was cancelled. Every input and
submission digest is checked against its pinned manifest. There are 25 held
models across five groups of five, excluding the duplicate expert group.

For each target, the release and candidate use the post-CASP checkpoint,
the bare input, seed 101, five samples, ten trunk passes and 200 diffusion
steps. Both use FP32. The reference disables TF32 for cuDNN and matmul,
uses torch triangle operations and the ordinary release reductions.
The optional reference cache stores pre-ranking draw order so a better
permutation cannot hide a sampler bug. The [agreement checks](../VALIDATION.md#matching-and-scoring)
apply to every draw and include confidence values, ranking and clashes.

For historical comparisons the Nucleo scorer runs 25 comparisons per
group. Every chain, sequence and C1′ correspondence must cover the whole
target. TM uses the official reference-normalised `tm`. RMSD is in Å
after Kabsch superposition. Both quick cases and the 34- and 43-nucleotide holo cases receive `SHORT_TARGET`.
All these comparisons use **submitted predictions as references**.
Experimental CASP17 coordinates are absent. These numbers measure
reproduction and must not be reported as accuracy against experiment.

| Field | Interpretation |
|---|---|
| `top1` | Candidate rank zero compared with submitted model 1 |
| `rank_matched_tm` | Mean TM in the original five-model order |
| `one_to_one_tm` | Best mean TM over the 120 permutations, using each prediction exactly once |
| `one_to_one_mean_c1p` | Mean C1′ RMSD for that same permutation |
| `candidate_rank_for_submission` | Zero-based candidate rank assigned to each submitted model, in order |
| `rank_equivalent` | Every same-rank pair meets TM ≥ 0.9999 and C1′ RMSD ≤ 0.05 Å |

A tie in total printed TM uses the lower total RMSD, then the first
permutation. Reordering is descriptive only. It cannot rescue either
strict check. Thresholds are numerical engineering criteria.

## Recorded Dell results for the quick check

For a direct test of CUDA PR 47 at `35b3a59`, we held the C++ pin,
converted weights, inputs, seed, scorer and original FP32 cache fixed.
Each comparison uses the draw index before ranking. Replaying the
outputs reproduced the measurements for both builds.

| CUDA build | R2454 matched ranks | R2452 matched ranks | Minimum TM | Maximum C1′ RMSD, Å |
|---|---:|---:|---:|---:|
| [Unmodified PR](../measurements/casp17-pr47-stock.json) | 0/5 | 1/5 | 0.51058 | 4.502609 |
| [PR with parity patch only](../measurements/casp17-pr47-parity.json) | 5/5 | 5/5 | 1.00000 | 0.000525 |

To repeat this check, run the following commands on the prepared Dell.
The first exits 1 and lists both FP32 failures. The second exits 0.

```bash
cd "$HOME/code/colabfold-cuda-nucleo-20261223/parity/casp1"
bash check-extended.sh --binary "$PWD/../pr47-stock/cf-af3" || test "$?" -eq 1
bash check-extended.sh --binary "$PWD/../pr47-accuracy/cf-af3"
```

On 23 December 2026, a clean login with a four-package scoring environment
and no PyTorch reproduced ten of ten original ranks. Every direct TM was
1.00000 at printed precision. Maximum C1′ RMSD was 0.000525 Å.
The [integrated run](../measurements/casp17-main.json) took 21.23 s including
scoring, with 14.23 s in the native process. The
[unfixed CUDA control](../measurements/casp17-before.json) passed only
one of ten rank comparisons and failed the original-release check.
The [repeated runs](../measurements/casp17-controls.json) gave identical
ranked CIF bytes for both patched builds. Four scoring workers took
3.72 s on median across two replays, compared with 4.53 s for one worker.
The [independent second Nucleo run](../measurements/casp17-repeat.json)
reproduced all ten ranks with a maximum C1′ RMSD of 0.000019 Å. Its CIFs
varied at the byte level. The same native predictions passed against both
reference runs.

| Target | Group | Top TM | Same-rank mean TM | Best one-to-one mean TM | Mean C1′ RMSD, Å |
|---|---|---:|---:|---:|---:|
| R2454 | Base | 0.43041 | 0.39135 | 0.40890 | 2.779 |
| R2454 | Server | 0.56272 | 0.40724 | 0.42716 | 3.108 |
| R2454 | Expert | 0.45981 | 0.35441 | 0.38383 | 3.219 |
| R2452 | Base | 0.46213 | 0.50027 | 0.51995 | 4.974 |
| R2452 | Server | 0.45091 | 0.50365 | 0.53193 | 4.502 |

The [original v1.0.4 output](../measurements/casp17-original.json) also
gave server one-to-one means of 0.42716 and 0.53193. More kernel tuning
cannot explain that gap. To investigate it, keep this simple comparison
fixed and add one recorded campaign feature at a time, starting from the
[base](../../../../casp17/R2454/base/RECIPE.md) and
[server](../../../../casp17/R2452/server/RECIPE.md) recipes. Several working
checkpoints and intermediate pools were never released.

## One build across seven RNA targets

The [small-memory build](../contribution/README.md#fit-the-longer-fp32-cases-on-the-laptop)
reproduced all 35 ranks across the [quick cases](../measurements/casp17-pr47-small.json),
[R2429](../measurements/casp17-r2429-small.json) and the
[four longest cases](../measurements/casp17-ribozymes.json).
The official TM check passed 34 of 35 draws. The remaining draw is
described in the [coordinate format check](#coordinate-format-check).
The maximum C1′ RMSD was 0.000839 Å. This result covers the seven bare
RNA inputs, one seed and the post-CASP checkpoint.

For the same executable on each panel, run the following on the Dell.
The last command records the official failure on R2351.

```bash
cd "$HOME/code/colabfold-cuda-nucleo-20261223/parity/casp1"
binary="$PWD/../pr47-small1/cf-af3"
bash check-extended.sh --panel quick --binary "$binary"
bash check-extended.sh --panel r2429 --binary "$binary"
bash check-extended.sh --panel ribozymes --binary "$binary"
```

| Target | Matched ranks | Min TM to release | Max C1′ RMSD, Å | Native to server TM | Release to server TM |
|---|---:|---:|---:|---:|---:|
| R2454 | 5/5 | 1.00000 | 0.000522 | 0.427156 | 0.427160 |
| R2452 | 5/5 | 1.00000 | 0.000500 | 0.531932 | 0.531930 |
| R2429 | 5/5 | 1.00000 | 0.000839 | 0.517624 | 0.517622 |
| R2350 | 5/5 | 1.00000 | 0.000513 | 0.981644 | 0.981646 |
| R2351 | 5/5 | 0.99892 | 0.000508 | 0.969162 | 0.969114 |
| R2352 | 5/5 | 1.00000 | 0.000501 | 0.958336 | 0.958334 |
| R2353 | 5/5 | 1.00000 | 0.000604 | 0.946792 | 0.946792 |

The last two columns are best one-to-one means against submitted
predictions. None of these sets reproduced the server models rank for
rank. The same gaps are visible with the original runner.

## Longer cases and controls

On [R2429](../measurements/casp17-r2429.json), the integrated native build
matched five of five original ranks. Minimum TM was 1.00000 and maximum
C1′ RMSD was 0.000839 Å. The best one-to-one mean TM against the historical
server was 0.517624 for the native build and 0.517622 for the release.
Even the best reordering of these five draws cannot reproduce the campaign.

For the four longer targets, the original runner needed smaller chunks
to fit on the laptop. A [separate control on R2429](../measurements/casp17-r2429-chunks.json)
compared the default settings with 64 rows per chunk and a 4,432 MiB
allocator limit. All five ranks matched. The minimum TM was 1.00000 and
maximum C1′ RMSD was 0.000226 Å. The minimum free GPU memory increased
from 1,472 to 2,208 MiB. The control applies to R2429 only.

The [four-case batch](../measurements/casp17-ribozymes.json) matched
all 20 original ranks. The unmodified TM check passed 19 draws. The
[independent decimal control](../measurements/casp17-ribozymes-decimal.json)
passed all 20. With a 1 GiB stop threshold the minimum free memory was
1,310 MiB. The complete command took 728.71 s, including 661.56 s in
the native process. The CPU replay took 55.81 s. All comparison
matrices, ranks and output hashes matched the live run.

The [archived holo control](../measurements/casp17-holo.json) compared
the server submissions with all three groups. Scoring the same 15 server
structures as mmCIF reproduced all 225 pair comparisons. This verifies
file handling and the RNA scorer. The holo panel has no native result.

## Coordinate format check

On R2351 the unmodified Nucleo scorer reported TM 0.99892 for draw 1
(zero-based). The independently aligned C1′ RMSD was below 0.001 Å.
USalign 20241108 saw one reference coordinate in scientific notation.
Expanding that number as a decimal, with the exact same value, gave
TM 1.00000. Both TM modes had reported the lower score. R2353 also
contained one exponent-form coordinate. Its score stayed at 1.00000.

The [CPU-only example](COMMANDS.md#check-coordinate-formatting-on-cpu)
uses one archived file and no weights. The
[two spellings of the same structure](../measurements/casp17-decimal-example.json)
scored 0.99790 against each other and 1.00000 against themselves.
All atom coordinates were identical on reloading the files.

Use this command on the Dell for an independent check of a completed
native run. Set `result` to the directory printed by the launcher.
The separate JSON file preserves the original score and records the
decimal result. The primary report, its exit status and all thresholds
stay unchanged.

```bash
cd "$HOME/code/colabfold-cuda-nucleo-20261223/parity/casp1"
bash check-extended.sh --panel ribozymes --decimal-control "$result"
```

## Run elsewhere or score an existing directory

Start at the Nucleo repository root. Set `NUCLEO_USALIGN` to USalign
20241108, as required by [the official scorer](../../../../benchmark/scoring/README.md).
The scoring environment is independent of prediction. It uses Python 3.12,
Gemmi, Biopython, SciPy and NumPy, without Torch or OST.

```bash
repo=$PWD
check=$repo/optimization/upstream/nucleo-parity/casp17
uv sync --frozen --project "$check" --python 3.12
py="$check/.venv/bin/python"
python3 -BIS "$check/test_panel.py"
"$py" -IB "$check/selftest.py" --repo "$repo"
```

The default positive control compares all five quick sets to themselves.
Add `--panel r2429`, `--panel ribozymes` or `--panel holo` to select
another panel with either script. The 29 sets across the four panels
each scored 5/5 with TM 1 and RMSD 0 in the self-check. To score standard Nucleo outputs,
give the directory containing `R2454/seed_101/predictions/` and
`R2452/seed_101/predictions/`, each with five ranked CIFs. Only the CASP
comparison runs in this mode. Use a new output directory for each command.

```bash
"$py" -IB "$check/evaluate.py" --repo "$repo" \
  --predictions "$predictions" --out "$work/from-files"
"$py" -IB "$check/evaluate.py" --repo "$repo" \
  --binary "$work/native/cf-af3" --weights "$work/weights" --out "$work/from-cuda"
"$py" -IB "$check/evaluate.py" --repo "$repo" \
  --replay "$work/from-cuda/native" --out "$work/rescore" --workers 1
```

For a strict original comparison, add `--oracle "$work/oracleV104/101"`
to the binary or replay invocation. [The validation protocol](../VALIDATION.md#two-target-casp17-cache)
describes the optional one-time cache creation. A missing oracle yields
`original_fp32_match: null`. Existing predictions alone cannot recover
the original order of draws before ranking.
