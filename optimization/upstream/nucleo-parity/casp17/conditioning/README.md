# Does CUDA reproduce conditioned Nucleo predictions?

**On the Dell, the branch with the release sampler reproduced every rank
and passed 64 of 65 strict draw comparisons.** The single TM failure
also occurred when comparing two original runs. The unmodified branch
matched 8 of 65 ranks. These checks use the post-CASP checkpoint,
single-chain RNA and FP32. The historical server predictions still differ.

## Run on dell-xps

The first command takes about 85 seconds on the RTX 4050 Laptop GPU.
The second rechecks the saved run on CPU in about five seconds. The
third compares the two original captures on CPU.

```bash
ssh dell-xps 'bash ~/code/colabfold-cuda-nucleo-20261223/parity/condition-976bfe4-20261224/check.sh'
ssh dell-xps 'cd ~/code/colabfold-cuda-nucleo-20261223/parity/condition-976bfe4-20261224 && bash check.sh --replay release01/matched/native'
ssh dell-xps 'bash ~/code/colabfold-cuda-nucleo-20261223/parity/condition-976bfe4-20261224/check.sh --repeat'
```

**Expected exit status today is 1.** Zero requires all strict checks to
pass. One indicates failed comparisons in a complete `report.json`.
Two indicates an invalid or incomplete run. Keep the printed result
directory and compare the failed checks, ranks and errors. The diagnostic
score never changes the verdict.

Add `--binary /absolute/path/to/cf-af3` to the first command to evaluate
another build with its sibling `cpp/featurise/featurise`. Add `--reverse`
to reverse the live job order. Use `--replay /path/to/result/native` to
check saved outputs. For another build, supply its original `--featurise`
path on replay. The wrapper checks the Python environment, uses the
shared GPU lock and power guard for live runs and always writes new files.
Nothing is uploaded. See the [commands and pinned revisions](COMMANDS.md)
to start from scratch.

## What changed

The [conditioning branch](https://github.com/ramithuh/colabfold-cuda/commit/976bfe4fdee157dfdb4b51368722b9ba7e530db7)
predates the latest tested [CUDA PR 47 revision](https://github.com/sokrypton/colabfold-cuda/commit/35b3a5955aec056e04c5740c1f5dd07aaaf0997f).
Both builds here use its [C++ pin](https://github.com/ramithuh/colabfold-cpp/commit/fccdf8ba28702ed7ba9d815e5e57ae456aafe082).
The adapted build adds the [batch seed prerequisite](seed-prelude.patch)
and the [existing sampler patch](../../contribution/pr47/parity.patch).
It uses Nucleo's RNA reference conformers, random draws, noise schedule
and integration. The C++ featuriser binaries and CUDA conditioning source
were identical between the two builds. Performance patches were left out.

| Compared with the original production runner | Matched ranks | Draws passing every numerical check | Worst C1′ RMSD, Å | Minimum official TM |
|---|---:|---:|---:|---:|
| Unmodified conditioning branch | 8/65 | 0/65 | 4.502610 | 0.38456 |
| Same branch with release sampler | 65/65 | 64/65 | 0.000543 | 0.98230 |
| Independent original repeat | 65/65 | 64/65 | 0.000056 | 0.99366 |

[The measurements](../../measurements/casp17-conditioning.json) include
per-case results, confidence deltas, timings and digests. All 13 input
checks passed in both native builds. Reversing the batch preserved all
195 sample CIF and confidence files byte for byte. A second forward run
gave the same 195 files. The ranking comparison pairs draws before sorting
by confidence. A different sampler can change every draw even when it
implements a useful predictor. These comparisons measure reproducibility.

## Preview on CUDA main

**Update for [f9e9868](https://github.com/sokrypton/colabfold-cuda/commit/f9e9868a6c211ab871e7e7f7dc689b147d0b81bf).**
The [updated integration](COMMANDS.md#cuda-update-at-f9e9868) preserves
the C++ alignment reader's Windows line-ending support during the PR 24
merge. On the Dell, the new sampler build reproduced all 195 per-draw
files from the earlier integration below. All 65 ranks matched and the
official TM check still failed on R2452T draw 3. Use `main-parity f9e9868`
to reproduce this version. The original commands remain pinned to 0460617.

We also tested a local integration of
[CUDA main at 0460617](https://github.com/sokrypton/colabfold-cuda/commit/0460617579ea4c7fcfaf7436e9c177478e65cbea)
and its [C++ submodule at fee27fe](https://github.com/sokrypton/colabfold-cpp/commit/fee27fea282a88159f9dcc08751a2a0431b7764d),
[CUDA PR 47 at 35b3a59](https://github.com/sokrypton/colabfold-cuda/commit/35b3a5955aec056e04c5740c1f5dd07aaaf0997f),
[C++ PR 24 at 9b1a7b0](https://github.com/sokrypton/colabfold-cpp/commit/9b1a7b05baa8e2419dfb9888db8b627d9eb264e9)
and the two conditioning commits. This builds a local preview of the
combined changes. Upstream has separate branches.

The older conditioning code assumes two removed C++ interfaces. Its
contact code reads a set of names per token, while current C++ keeps
exact ligand names separately. Its mmCIF code expects separate residue
number and insertion fields. The [compatibility patch](main-templates.patch)
uses active polymer atom slots, preserves full ligand IDs and keeps
author numbering independent of insertion codes. The shared parser
keeps its current quoting behavior. CUDA main already preserves the
process seed, so the integration omits the two obsolete seed hunks.

The integrated build with the release sampler produced the same 195
per-draw files as its counterpart on the older conditioning branch.
The control without the sampler also reproduced its counterpart's 195
files. Main's process-seed fix alone left the rank count at 8/65.
The release sampler restored 65/65 on both source trees. The 86-second
combined run and its [measurements](../../measurements/casp17-conditioning-main.json)
use the same reference capture and numerical thresholds. The combined
build also passed the single-job, batch, seed precedence, multi-seed,
chunking and explicit sampler tests. The two raw Distilled-2 checks
matched 18/18 ranks with minimum TM 1.00000.
See [the integration commands](COMMANDS.md#integrate-the-two-open-prs-on-the-tested-cuda-main).
Recheck the combined build on the Dell using the first command for the
GPU or the second for a CPU replay.

```bash
ssh dell-xps 'cd ~/code/colabfold-cuda-nucleo-20261223/parity/condition-976bfe4-20261224 && bash check.sh --binary "$PWD/mainpar/cf-af3"'
ssh dell-xps 'cd ~/code/colabfold-cuda-nucleo-20261223/parity/condition-976bfe4-20261224 && bash check.sh --replay integrated01/matched/native --featurise mainpar/cpp/featurise/featurise'
```

## Inputs and thresholds

The [case definitions](cases.py) translate the same inputs into the
original and native job formats. There are five draws at seed 101 per
case, ten trunk passes and 200 diffusion steps. No relaxation is applied.

| Cases | What changes |
|---|---|
| R2454, R2454T | 22 nt, then three archived templates covering 13 residues each |
| R2452, R2452T, R2452M, R2452MT | 51 nt, with or without four 46-residue templates and the archived A.a3m alignment |
| Hairpin, HairpinSS | A public 32-nt fixture with 14 pairs added |
| Knot, KnotSS | A 28-nt pseudoknot fixture with nine pairs added |
| Short, Signed, Priority | An 8-nt fixture with five signed or neutral contacts, then an overlapping secondary-structure pair |

The three fixtures use the [C++ branch tests](https://github.com/ramithuh/colabfold-cpp/blob/fccdf8ba28702ed7ba9d815e5e57ae456aafe082/featurise/nucleo_cond_test.py).
Template indices and gaps survive CSV conversion. Pair masks, contact
values, slot coverage and distance bins must agree. The distance tolerance
is 0.00001 Å. This checks the input mapping using the C++ distance formula
on captured coordinates. It does not compare intermediate GPU activations.
Changes relative to the control case are recorded separately.

Every draw needs its original rank, TM ≥ 0.9999, C1′ and all-atom RMSD
≤ 0.05 Å, matching atom labels, order, occupancy and clash flag. Absolute
tolerances are 0.05 for mean and per-atom pLDDT, 0.0001 for ranking score
and 0.001 for pTM, RNA pTM and ipTM. A live native pass also requires
confirmation of the release sampler for every job. The scorer is the
[pinned Nucleo benchmark](https://github.com/RNA-Structure-AI-HHMI/nucleo/tree/c48a9cb3f3f8977841b53160efa7352deb462c3e/benchmark/scoring)
with USalign 20241108. Every case carries its short-target warning.

### Why one TM score fails

R2452T draw 3 (zero-based) contains an exponent in an original
coordinate after the scorer writes its temporary mmCIF. The
[notation control](../decimal_control.py) first reproduces the official
TM. It then expands only exponent-form coordinates on temporary copies
and verifies identical decimal values and atom positions. Both the
adapted CUDA comparison and the original repeat then give TM 1.00000.
The official results above remain failures. The largest all-atom RMSD
in the adapted run was 0.000520 Å.

## How close are the archived submissions?

Each row uses all five server predictions as references and the best
one-to-one assignment by mean TM. These are submitted models. No
experimental ground truth enters the calculation.

| Input | Original v1.0.4 | CUDA with release sampler |
|---|---:|---:|
| R2454 bare | 0.427158 | 0.427160 |
| R2454 templates | 0.426480 | 0.426464 |
| R2452 bare | 0.531930 | 0.531932 |
| R2452 templates | 0.612808 | 0.615462 |
| R2452 MSA | 0.530140 | 0.530140 |
| R2452 MSA and templates | 0.624410 | 0.624406 |

Among 300 server comparisons, decimal expansion changed five scores,
all involving the original R2452T draw 3. The best assignment for that
group changed and the diagnostic mean became 0.615360. The native mean
remained 0.615462.

These six input variants still use one post-CASP checkpoint. The recorded
[R2454](https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/c48a9cb3f3f8977841b53160efa7352deb462c3e/casp17/R2454/server/models.tsv)
and [R2452](https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/c48a9cb3f3f8977841b53160efa7352deb462c3e/casp17/R2452/server/models.tsv)
selections span different checkpoints, seeds, sample counts, selection
rules and relaxation. The [fleet checks](../fleet/README.md)
cover seven historical settings, including these two template maps and
the extended R2452 map with PDB-2. Full fleet selection, specialists,
complexes, larger conditioned inputs and final submission equivalence
remain unverified here. The standard [prediction adapter](../../predict.py)
still accepts only its documented unconditioned inputs.
