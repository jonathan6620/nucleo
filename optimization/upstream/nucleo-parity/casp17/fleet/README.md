# Seven CASP17 selections as regression tests

The [long RNA panel](LONG.md) adds five larger targets and a
[CPU check](LONG.md#quick-cpu-check) that runs without weights.
On the Dell, 101 of 105 long draws passed the raw FP32 checks
against both originals. After finalization, [11 of 19 file selections](LONG.md#results-on-dell-xps)
matched both originals. Use `--target long` for the long cases.
The seven short cases below remain the scope of `--target all`.

**The patched native build matched all 88 raw FP32 draws and ranks against
each of two independent Nucleo v1.0.4 captures.** After relaxation, one
of seven selections passed against both original runs. None reproduced
the archived submission. These comparisons measure reproducibility on
two short public RNAs. They say nothing about accuracy against experiment.

Use the [recorded cases](#recorded-cases) to test a new CUDA build. Each
case reconstructs the pool that produced a particular ranked filename
at one seed. The test fixes the file rank before scoring. Full fleet
ranking, expert selection, complexes and atom templates remain outside
this check. Native inference and CPU replay run without PyTorch.

## Run on dell-xps

The full check takes about 2½ minutes on the laptop GPU. The wrapper
uses local converted weights and verified FP32 captures. It checks
the GPU lock, pause markers, power and memory, and prints a fresh
directory under `parity/fleet-panel-20261224/runs/`.

```bash
ssh dell-xps 'bash ~/code/colabfold-cuda-nucleo-20261223/parity/fleet-panel-20261224/check.sh --target all'
```

Use `--target server` for five selections, `--target base` for two,
or pass any case key below. A checkpoint name runs only its cases.
For a new build, pass `--binary /absolute/path/to/cf-af3` and keep
`cpp/featurise/featurise` beside it in the same build tree. The original
two-case Distilled-2 command and its earlier binary remain available.

```bash
ssh dell-xps 'bash ~/code/colabfold-cuda-nucleo-20261223/parity/fleet2454/check.sh'
```

For a CPU check, use the printed directory from a complete run as
`live` on the Dell. Each case writes its own `report.json`. The smoke
replay took about eight seconds and the relaxed check returned 1.

```bash
cd "$HOME/code/colabfold-cuda-nucleo-20261223/parity/fleet-panel-20261224"
bash check.sh --target all --replay "$live" --gate smoke
bash check.sh --target all --replay "$live" --gate relaxed
```

| Option | What exit 0 means |
|---|---|
| `--gate smoke` | Ranks, confidence and per-draw scores against a fixed submission agree with a small checked score file. Useful for triage on a new GPU without original outputs. |
| `--gate raw` (default) | Every draw passes direct FP32 comparisons with the cached original. |
| `--gate relaxed` | The paired raw check passes and the selected model matches the independently relaxed original. |
| `--gate archive` | The final model matches the recorded base or server submission. The Dell wrapper also requires raw parity. |

Exit 1 means a numerical comparison failed. Invalid or incomplete input
returns 2. Add `--relax` to the raw check to report final comparisons
without including them in its exit status. Both final checks currently
exit 1. Keep those failures visible when deciding whether to deploy.

See [the run log](COMMANDS.md#seven-selections-on-24-december-2026)
for a fresh installation, original capture and audit. For larger RNAs
use the [post-CASP panel](../README.md).

## Recorded cases

Each row uses four trunk passes, 200 diffusion steps and chunks of
five samples. R2454 is 22 nt, R2452 is 51 nt. Each has the benchmark's
`SHORT_TARGET` warning. The MSA column counts supplied sequences, including
the query. With an alignment, the original runner adds another query.
With MSA disabled it uses one row. Template coverage is given per slot.

| Case key | Submission | Checkpoint | MSA | Template coverage | Seed | Draws | File rank | Original FP32 draw |
|---|---|---|---:|---|---:|---:|---:|---:|
| R2454 | R2454TS859_2 | Distilled-2 | Off | None | 101 | 8 | 6 | 7 |
| R2452 | R2452TS859_5 | Distilled-2 | 13 | None | 202 | 10 | 2 | 0 |
| R2454RegA | R2454TS859_5 | PDB-2 | Off | 3 × 13 | 101 | 15 | 0 | 12 |
| R2452Core | R2452TS859_3 | PDB-2 | 13 | 4 × 46 | 101 | 15 | 9 | 4 |
| R2452Ext | R2452TS859_1 | PDB-2 | 13 | 4 × 50 | 202 | 10 | 0 | 5 |
| R2454Base | R2454TS488_2 | PDB-2 | 1,018 | 3 × 13 | 101 | 15 | 0 | 9 |
| R2452Base | R2452TS488_5 | PDB-1 | 13 | None | 303 | 15 | 1 | 13 |

The [checkpoint aliases](../../../../../casp17/README.md#reading-the-records)
identify the released weights. The [case definitions](../campaigns.py)
validate the archived tables, sequence, alignment, template map and
settings. File rank and draw are zero-based. The original traces establish
the draw for the current release. The historical draw was never logged.

## Results on 24 December 2026

The [integrated build](../conditioning/COMMANDS.md#cuda-update-at-f9e9868)
combines CUDA `f9e9868`, its C++ pin, the Nucleo changes and the release
sampler. The [measurements](../../measurements/casp17-fleet-expanded.json)
use the same binary throughout. All direct raw TM scores printed as
1.00000. Against the first original capture the largest C1′ RMSD was
0.000734 Å and the largest all-atom RMSD was 0.000868 Å. The C++ export
matched all 14 template slots, including distances and bin indices.

The table shows **TM after relaxation** from Nucleo's benchmark scorer.
A and B are independent original FP32 captures. Each of the first
three columns compares the same selected file across runs. The last
column uses the corresponding CASP submission as reference.

| Case | Native vs A | Native vs B | B vs A | Native vs submission |
|---|---:|---:|---:|---:|
| R2454 | 0.99900 | 0.99981 | 0.99873 | 0.89214 |
| R2452 | 0.99882 | 0.99740 | 0.99407 | 0.65970 |
| R2454RegA | 0.99665 | 0.99884 | 0.99858 | 0.88242 |
| R2452Core | 0.99882 | 0.99911 | 0.99996 | 0.87175 |
| R2452Ext | 0.99988 | 0.99997 | 0.99992 | 0.99852 |
| R2454Base | 0.70787 | 0.99944 | 0.71464 | 0.78586 |
| R2452Base | 0.99999 | 0.99995 | 0.99992 | 0.99346 |

With the [strict limits](#acceptance-criteria), native passed 1/7 against
A and 2/7 against B. The original runs passed 3/7 against each other.
R2452Base was the only case that passed all three comparisons. The native
run, both FP32 originals and a separate original BF16 run each matched
0/7 submissions.

### Sensitivity to relaxation and ranking

On R2454Base, eight atoms out of 483 differed at the PDB input to
OpenMM. Each changed by 0.001 Å in one coordinate. Repeating each exact
input produced identical bytes at all three stages, including the final
PDB. The two originals differed by 0.575493 Å C1′ RMSD after relaxation.
Their raw draws had a maximum C1′ RMSD of 0.000033 Å. This case makes
the sensitivity of finalization visible independently of CUDA.

Of the seven primary cases, only R2452Core changed its selected draw
when the original runner switched from FP32 to BF16. Rank 9
selected draw 4 in both FP32 implementations and draw 3 in BF16. Against
the archived submission the final TM was 0.87175 for native FP32,
0.87132 for original FP32 A and 0.99691 for original BF16.

In a separate [fixed-draw diagnostic](../../measurements/casp17-fleet-fixed-draw.json),
we relaxed draw 3 at its FP32 rank of 10. The final TM to the submission
rose to 0.99651 for native and 0.99676 for original A. Both still missed
the archive thresholds. This [post hoc check](COMMANDS.md#isolate-the-file-rank-on-r2452core)
helps explain the difference on this case. All seven regression checks
keep their recorded file ranks.

### Two more files from the same pools

The [CPU follow-up](COMMANDS.md#isolate-the-file-rank-on-r2452core)
checks two base submissions using the same 88 draws. The
[measurements](../../measurements/casp17-fleet-shared.json) cover both.

* `R2454TS488_1` repeats `R2454TS859_5`. All 482 ATOM records match.
* `R2452TS488_1` took rank 0 of the same pool as `R2452TS859_3`.
  FP32 selected draw 12. After relaxation its native TM was 0.99988
  against A, 1.00000 against B and 0.79260 against the submission.
  Original BF16 selected draw 13 and reached 0.98816 against the
  submission. Holding draw 13 fixed raised the native score to 0.99350,
  but that draw occupied zero-based rank 2 in FP32.

Across the nine base and server files there are eight distinct selections.
Only R2452Base passed against both relaxed originals, and none met the
archive thresholds. Both observed changes of draw came from the same
R2452Core pool, so they give one example of sensitivity to precision.

## Earlier Distilled-2 controls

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
Both checks caught the error. The cap applies to R2454 and R2454RegA.
All other fleet cases retain their full alignments. The older post-CASP panel retains
its default query-only MSA behavior.
