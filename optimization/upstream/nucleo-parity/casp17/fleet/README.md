# Two CASP17 server predictions as regression tests

Run these checks in Nucleo when changing a native inference build. They use
the released Distilled-2 checkpoint, one public RNA with MSA disabled and
one with a real alignment. The native checks run without PyTorch. The
original runner is needed once to create a local paired reference.

**The tested builds reproduce the original FP32 draws. Neither case
reproduces the archived submission.** The results cover a single fleet
member with templates disabled. They do not establish equivalence for
template inputs, other checkpoints, the full selection process, or
accuracy against an experimental structure.

## Run on dell-xps

From a machine configured for the Dell, run the paired check on both
targets. The default uses the prepared CUDA build, local weights and
verified FP32 captures. The wrapper takes the existing GPU lock, checks
pause markers, power and GPU use, then writes a fresh directory under
`parity/fleet2454/runs/`. It prints the path before running.

```bash
ssh dell-xps 'bash ~/code/colabfold-cuda-nucleo-20261223/parity/fleet2454/check.sh'
```

Append `--target R2454` for the short case or `--binary /absolute/path/to/cf-af3`
for another build. Each target writes its own `report.json`. Use
`--replay /path/to/previous/run` with the printed parent directory to
score the same native outputs on CPU. No files are uploaded.

| Option | What exit 0 means |
|---|---|
| `--gate smoke` | Ranks, confidence and per-draw scores against a fixed submission agree with a small checked score file. Useful for triage on a new GPU without original outputs. |
| `--gate raw` (default) | Every draw passes direct FP32 comparisons with the cached original. |
| `--gate relaxed` | The paired raw check passes and the selected model matches the independently relaxed original. |
| `--gate archive` | The final model matches the recorded server submission. The Dell wrapper also requires raw parity. |

Exit 1 means a numerical comparison failed. Invalid or incomplete input
returns 2. Add `--relax` to the raw check to report final comparisons
without including them in its exit status. Both final checks currently
exit 1. Keep those failures visible when deciding whether to deploy.

See [the run log](COMMANDS.md) for a fresh installation, the original
reference capture, negative control and audit. For a different checkpoint
or a larger target, start with the [post-CASP panel](../README.md).

## What the measurements say

The [R2454 recipe](https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/c48a9cb3f3f8977841b53160efa7352deb462c3e/casp17/R2454/server/RECIPE.md)
and [R2452 recipe](https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/c48a9cb3f3f8977841b53160efa7352deb462c3e/casp17/R2452/server/RECIPE.md)
use four trunk passes and 200 diffusion steps. The table fixes each
zero-based file index from `server/models.tsv` before scoring. The draw
number comes from matching the original pre-ranking trace to its own
output files. No archived coordinates influence that mapping.

| Server file | nt | MSA | Seed | Draws | File rank | FP32 draw | OpenMM iterations | Final atoms |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| R2454TS859_2 | 22 | Off | 101 | 8 | 6 | 7 | 100 | 482 |
| R2452TS859_5 | 51 | Archived A.a3m | 202 | 10 | 2 | 0 | 500 | 1,080 |

[Paired results](../../measurements/casp17-fleet.json) on the RTX 4050
Laptop, 23 December 2026, use [CUDA PR 47 at 35b3a59](https://github.com/sokrypton/colabfold-cuda/commit/35b3a5955aec056e04c5740c1f5dd07aaaf0997f)
with the [parity and small-memory patches](../../contribution/README.md).
The paired command took 13.24 seconds on R2454 and 20.96 seconds on
R2452, including scoring, in one run without relaxation.
The parity patch alone also passed all 18 draws. These are patched builds.
Both targets carry the benchmark's `SHORT_TARGET` warning. TM is the
reference-normalised C1′ score from Nucleo's `benchmark/scoring`. All
distances are in Å.

| Direct FP32 comparisons before relaxation | Matching ranks | Minimum TM | Max C1′ RMSD | Max all-atom RMSD |
|---|---:|---:|---:|---:|
| R2454 | 8/8 | 1.00000 | 0.000505 | 0.000507 |
| R2452 | 10/10 | 1.00000 | 0.000512 | 0.000509 |

| After relaxation | Native vs original TM / C1′ RMSD | Original repeat vs original TM / C1′ RMSD | Native vs submission TM / C1′ RMSD |
|---|---:|---:|---:|
| R2454 | 0.99897 / 0.019296 | 0.99873 / 0.021409 | 0.89308 / 0.232310 |
| R2452 | 0.98602 / 0.211244 | 0.99407 / 0.136658 | 0.65525 / 2.006870 |

Two fresh original FP32 runs passed raw comparisons and failed the
strict final test for each target. With identical starting files, CPU
relaxation reproduced the same final bytes. The original runs differed
by up to 0.001 Å per coordinate at the PDB input to relaxation. The
minimizer amplified these small differences. This limits attribution of
final discrepancies to the port. The archive gap remains unexplained.
The historical runs used development revisions and other GPUs.

## Acceptance criteria

The paired check requires the same rank for every draw, full sequence
identity and coverage, TM ≥ 0.9999 and C1′ RMSD ≤ 0.05 Å. The additional
all-atom checks require identical labels, order and occupancies, all-atom
RMSD ≤ 0.05 Å and maximum per-atom pLDDT difference ≤ 0.05. The two
final checks apply the same TM and C1′ limits to the recorded file rank.
The finalizer checks the atom inventory, including the rebuilt 5′
phosphate, and the restored B factors.

The [existing confidence limits](../../validation/summarize.py) require
equal clash flags, absolute ranking score differences ≤ 0.0001, pLDDT
differences ≤ 0.05 and pTM, RNA pTM and ipTM differences ≤ 0.001.
The portable smoke check uses those confidence and rank limits plus
absolute differences ≤ 0.001 in TM and ≤ 0.005 Å in C1′ RMSD **to the same
third structure**. These are screening tolerances chosen for this kit.
A matching pair of scores cannot prove two structures coincide.

One observed failure justifies both score and rank checks. Without
`--max-msa=1` on the MSA-off recipe, all eight R2454 ranks matched, but
minimum TM fell to 0.99304 and maximum all-atom RMSD rose to 0.101559 Å.
Both checks caught the error. The cap applies only to the MSA-off recipe.
R2452 retains the full alignment. The older post-CASP panel retains
its default query-only MSA behavior.
