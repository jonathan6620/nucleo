# Two-target CASP17 check

Use this before and after changing ColabFold CUDA. The test asks two questions.

1. Does the native implementation reproduce the same ten samples and their
   ranks as Nucleo v1.0.4 at the same precision?
2. How similar are these five-model sets to the actual CASP17 submissions?

The first check passes on the patched Dell build. **The second still shows
a large difference.** The submissions used different checkpoints, templates,
alignment data, selection and relaxation. Matching a bare post-CASP checkpoint
does not reproduce the campaign.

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
after Kabsch superposition. Both targets receive `SHORT_TARGET`.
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

## Recorded Dell results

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

The positive control compares all five archived sets to themselves.
Each scored 5/5 with TM 1 and RMSD 0. To score standard Nucleo outputs,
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
