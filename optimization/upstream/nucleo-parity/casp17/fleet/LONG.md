# Long RNA regression panel

This panel checks 105 draws across 15 pools on five public RNAs. Each
pool runs one checkpoint, one seed and one set of inputs. The panel
also checks 19 archived base and server files. Two of them point at
the same rank in the same reconstructed pool, so only 18 distinct
ranked files need finalization per implementation.

Use [the short panel](README.md) for routine changes. Use a long case
when changing the MSA sampler, template parsing, memory use or diffusion
chunking. The [command log](COMMANDS.md#long-rna-panel) covers a clean
build, score-only checks, independent reference captures and the
[full CPU audit](COMMANDS.md#re-score-the-full-dell-study).

## Results on dell-xps

**Native FP32 passed 101 of 105 draws against both Nucleo runs.**
The two original runs agreed on every raw draw. Only 11 of 19
recorded file selections matched both originals after finalization.
The [compact results](../../measurements/casp17-fleet-long.json)
include the individual failures, timings and provenance for the
24 December 2026 run. The [scoring rules](#what-each-comparison-measures)
are the same across targets.

| Target | Native raw draws vs both | Native final selections vs both | Final selections between originals |
|---|---:|---:|---:|
| R2350 | 15/15 | 3/4 | 4/4 |
| R2351 | 15/15 | 4/4 | 4/4 |
| R2352 | 15/15 | 2/4 | 3/4 |
| R2353 | 15/15 | 0/3 | 2/3 |
| R2429 | 41/45 | 2/4 | 3/4 |
| **Total** | **101/105** | **11/19** | **16/19** |

* **Native kept 103 of 105 ranks.** The [R2429 swap](#reproducing-the-two-r2429-failures)
  was the only change among the 19 recorded choices. All 15 MSA
  checks and all 26 template slots agreed. The score-only test
  caught the same two failing pools as the direct check. Both
  originals passed all 15 score-only tests.
* **Before finalization, 18 of 19 native input PDBs matched both
  originals** at the recorded ranks. The final comparisons passed
  12 of 19 against the first original and 11 of 19 against the repeat.
  Counting the shared R2351 file once gives 17 of 18 matching inputs
  and 10 of 18 matching final files against both.
* **No run matched any of the 19 submissions** at TM ≥ 0.9999 and
  C1′ RMSD ≤ 0.05 Å. The additional original BF16 run used the same
  MSA rows as the FP32 repeat but changed the chosen draw at four
  recorded ranks. The differences occurred on R2353Server, the second
  R2429A1 file, R2429A4 and R2429Expand. These historical predictions
  serve as references for reproducibility. They cannot establish
  accuracy against experiment.

### Which differences appeared after minimization

For five submissions the two original final structures agreed while
native missed at least one of them. One was the R2429 rank swap.
For the other four, the same draw passed the raw comparison and its
PDB input passed both geometry checks. The discrepancy first crossed
the threshold after minimization.

| File | Native vs first original C1′ RMSD before (Å) | After (Å) | Between originals after (Å) |
|---|---:|---:|---:|
| R2350TS859_5 | 0.000968 | 0.238037 | 0.006997 |
| R2352TS859_1 | 0.000230 | 0.252748 | 0.000142 |
| R2353TS488_1 | 0.000199 | 0.061516 | 0.029144 |
| R2353TS859_1 | 0.000186 | 0.247002 | 0.036453 |

For example, on R2352TS859_1 the minimizer moved 8,323 RNA body
atoms at PDB precision in the native run, four in the first original
and one in the repeat. On R2352TS488_4 the [historical tie](../../../../../casp17/R2352/base/RECIPE.md)
left coordinates unchanged, while all four current runs moved 8,323 atoms.

The two originals also disagreed after minimization on R2352Off
and R2353A4. For R2429TS488_5 the repeated original produced a
[non-finite coordinate](COMMANDS.md#trace-the-failed-r2429a1-rank)
and no final PDB. This counts as a missing comparison and stays in
the denominator. Re-running finalization from identical inputs gave
53 byte-identical files out of 53 produced, including 47 successful
minimizations. The remaining input failed twice. Small changes in the initial
coordinates can affect the minimization, even when identical inputs
give repeatable results.

## Quick CPU check

This checks every pool without a GPU, model weights, USalign or
PyTorch. Start in the Nucleo repository root. Set `src` to an existing
checkout with the Nucleo sampler and featurizer, or run the
[first command block](COMMANDS.md#build-and-input-plan) to fetch and
assemble the pinned revisions. A C++17 compiler builds the featurizer
once.

```bash
check="$PWD/optimization/upstream/nucleo-parity/casp17"
uv sync --project "$check" --python 3.12 --frozen
if [[ ! -x "$src/cpp/featurise/featurise" ]]; then
  c++ -std=c++17 -O2 -ffp-contract=off -pthread "$src/cpp/featurise/featurise.cpp" \
    -ldl -o "$src/cpp/featurise/featurise"
fi
dest=$(mktemp -d)
"$check/.venv/bin/python" -IB "$check/fleet/long_msa.py" \
  --checkout "$src" --out "$dest/input-check.json"
```

The input check uses the pinned row hashes and archived template
CSVs. It exercises the C++ featurizer and the host sampler. A pass
establishes input agreement. Use the GPU checks below for predicted
coordinates and confidence. Rebuild the featurizer after changing
its sources. The check exits with status 1 on a comparison failure
and 2 on invalid input or a build error.

The [reference hashes](long-rows.json) come from observed selections
in the second FP32 run. On 24 December the Mac and Dell each matched
all 108,702 selected indices in order, across 60 passes. This took
3.38 seconds on the Mac and 7.03 seconds on the Dell with a GPU job
in progress. These times include compiling the sampler probe and
exclude the one-time featurizer build.

## Run on dell-xps

Run from the Dell shell. Each command creates a new results directory.
The first test needs only PDB-1. The second covers PDB-1, PDB-2, four
template slots and an MSA-off control. The third exercises three
diffusion chunks with a gapped template.

```bash
cd "$HOME/code/colabfold-cuda-nucleo-20261223/parity/long-pools-20261224"
bash check.sh --target R2350A1
bash check.sh --target R2350
bash check.sh --target R2429A4
```

Use `--target long` for all 15 pools. The existing `--target all`
continues to select the seven short cases. To test a different build,
use `--binary /absolute/path/to/cf-af3`. For CPU replay, set `live` to
the printed results directory of an earlier run with the same cases.
The full 15-pool study took about 38 minutes for the live checks,
3 minutes 18 seconds for direct CPU replay and 99 seconds for the
score-only replay. These totals sum the per-pool timers and exclude
separate finalization and the full audit.

```bash
bash check.sh --target long --replay "$live" --gate smoke
bash check.sh --target long --replay "$live" --gate raw
```

The exit status is 0 for a pass, 1 for a numerical mismatch and 2 for
an invalid evaluation. The wrapper continues after a numerical failure.
The score-only smoke test works without a local Nucleo prediction.
It checks rank, confidence and scores against a shared third structure.
For direct parity, use the raw gate with independent FP32 predictions.
The native path and CPU checks run without PyTorch.

The full audit also checks the second original FP32 run against the
same portable scores. Compare `repeat_smoke` and `smoke` to distinguish
variation in the original implementation from a native discrepancy.
The score-only check cannot establish coordinate agreement on its own.

## Recorded selections

The first file on each line is the one used by `check.py`, including
its optional `--gate relaxed` and `--gate archive`. Use
[`long_finalize.py`](long_finalize.py) for every file. B and S denote
the base (488) and server (859) groups. For instance, B1 at rank 2 on
R2350 means `R2350TS488_1` used `sample_2.cif`. File ranks start at
zero. The comparison recovers the generating draw independently in
each run. It never substitutes the draw closest to the archive.

| Pool | Member | Seed | Rows incl. query | Templates | Draws | File and rank |
|---|---|---:|---:|---|---:|---|
| R2350A1 | PDB-1 | 303 | 4612 | None | 5 | B1 at 2, S1 at 4 |
| R2350A4 | PDB-2 | 303 | 4612 | 4 × 389 | 5 | B4 at 1 |
| R2350Off | PDB-2 | 202 | 1 | 4 × 389 | 5 | S5 at 1 |
| R2351A1 | PDB-1 | 202 | 4532 | None | 5 | B1 at 0, S1 at 0 |
| R2351A4 | PDB-2 | 202 | 4532 | 4 × 389 | 5 | B4 at 0 |
| R2351Off | PDB-2 | 101 | 1 | 4 × 389 | 5 | S5 at 0 |
| R2352A1 | PDB-1 | 202 | 4509 | None | 5 | B1 at 2, S1 at 4 |
| R2352A4 | PDB-2 | 101 | 4509 | 4 × 389 | 5 | B4 at 0 |
| R2352Off | PDB-1 | 303 | 1 | None | 5 | S5 at 0 |
| R2353A1 | PDB-1 | 202 | 4810 | None | 5 | B1 at 1 |
| R2353A4 | PDB-2 | 202 | 4810 | 4 × 394 | 5 | B4 at 3 |
| R2353Server | PDB-1 | 303 | 4810 | None | 5 | S1 at 0 |
| R2429A1 | PDB-1 | 303 | 4963 | None | 15 | B4 at 0, B5 at 1 |
| R2429A4 | PDB-2 | 303 | 4963 | 1 × 260 | 15 | S2 at 2 |
| R2429Expand | PDB-2 | 505 | 4963 | 1 × 260 | 15 | S1 at 3 |

The [pool definitions](../long_cases.py) verify the published manifests,
selection tables and input hashes. R2350–R2353 also ship per-arm JSONs,
which must match the reconstructed inputs. Their tables name
`calibrated_20260424`. The released PDB-1 and PDB-2 checkpoints stand
in for A1 and A4. These records do not establish byte identity with
the early checkpoints. The [R2429 record](../../../../../casp17/R2429/base/RECIPE.md)
names `calibrated_20260424_re0512` and distinguishes the original and
expanded seeds. This panel tests the recorded file choices in isolation.
It does not repeat fleet-wide ranking, expert intervention or selection
among cells.

## What each comparison measures

* **Raw FP32** compares the same draw against each independent Nucleo
  v1.0.4 capture. Four trunk passes correspond to `--model.N_cycle 4`
  and three CUDA recycles. Use 200 diffusion steps, five draws per
  chunk and no inference dropout. The [same limits](../../validation/summarize.py)
  as the short panel apply. Each draw also needs all-atom RMSD and
  maximum atom pLDDT difference at most 0.05. A change of rank fails.
* **Inputs** use mmCIF for C1′ template coordinates that exceed PDB
  precision. The check compares masks, distances and distance bins.
  R2429 retains its 85 uncovered residues. The host row check compiles
  the actual C++ sampler header and compares the exported pool plus
  four index sequences with the original runner's observed selections.
  It checks every RNA token, mask and deletion field for these inputs.
  With MSA off both stored native queries must be identical. Either
  one corresponds to release row zero.
* **Final coordinates** use the recorded file rank from each run.
  The single-threaded CPU worker uses a fixed hydrogen-placement seed
  of 101. R2350A4 and R2351Off keep the raw structure. The other
  R2350–R2353 files run 100 iterations and restore the four missing
  atoms and B factors. R2352A4 historically kept a tied OpenMM output
  with unchanged coordinates. The audit reports both the raw and newly
  minimized scores. R2429 uses its archived 5′-phosphate rebuild, which
  omits OP3. Its original iteration limit is unspecified, so this test
  uses 100. A match requires TM ≥ 0.9999 and C1′ RMSD ≤ 0.05 Å.
  In `final_pairs`, compare `input_geometry` with the final TM and C1′
  RMSD to see what changed after writing the PDB. Both comparisons
  hold the recorded rank fixed. The raw test above follows the draw
  and checks rank separately.
* **Identical inputs** use fresh CPU jobs to finalize each native
  and original FP32 selection a second time from the same coordinate
  file. The optional `--refinished` audit compares the PDB bytes,
  receipts and reports. It counts unchanged raw selections separately
  from OpenMM minimizations. A non-finite OpenMM coordinate leaves a
  failure receipt and no final PDB. Pairs involving that file have
  null scores and cannot pass. The audit reports unavailable pairs
  and repeated failures separately.
* **Archive** measures agreement with submitted predictions using
  [Nucleo scoring](../../../../../benchmark/scoring). A separate original
  BF16 run tests precision sensitivity. The archive supplies no
  experimental ground truth. The two R2351A1 submissions come from
  separate historical runs and both receive a score even though their
  recorded ranks are identical.
  When a BF16 selection uses a different draw, `fixed_bf16_draw`
  also gives its FP32 rank and raw score. That diagnostic leaves the
  recorded rank and all gate results unchanged.
  Likewise `fixed_primary_draw` follows the first FP32 run's draw
  in the other FP32 outputs. For a rank change, `rank_changes`
  shows the two ranking scores for that draw.

## Reproducing the two R2429 failures

The recorded rank matters. In R2429A4, draw 7 exceeded the atom pLDDT
limit and draw 10 also crossed both RMSD limits. Draw 4 at the
submitted rank passed against both FP32 runs before and after OpenMM.

In R2429Expand, draw 12 diverged by 2.183346 Å in C1′ RMSD from the
first Nucleo prediction. Comparing Nucleo with itself on all 15 draws
gave at most 0.000521 Å. The score changes were within the absolute
tolerance for each draw but reversed their order.

| Draw | First Nucleo score | Rank | Native score | Rank |
|---|---:|---:|---:|---:|
| 1 | 0.14613828 | 4 | 0.14614773 | 3 |
| 12 | 0.14618713 | 3 | 0.14614329 | 4 |

That swap changes the draw used for `R2429TS859_1`. Holding its recorded
file rank at 3 gave 6.127461 Å in C1′ RMSD between native and original
PDBs before minimization and 6.148428 Å afterward. Both originals
chose draw 12. Repeating all three R2429 native pools reproduced all
135 sample files byte for byte.

For a quick reproduction on the Dell, use the [study directory](#run-on-dell-xps)
with the existing results. The raw check exits with status 1 on the
two affected pools. Inspect `raw_parity.rows` in the new report.

```bash
bash check.sh --target R2429Expand --replay "$PWD/live03" --gate raw
```

### Did the smaller MSA tiles cause the swap?

The [memory controls](COMMANDS.md#memory-controls-on-r2429) used the
same seeds, weights and row choices. One build kept the original
MSA arithmetic and released temporary buffers earlier. A second
changed only the tile budget in the reported build. Both repeated
the rank swap. The table gives the maximum C1′ RMSD in Å over the
15 draws of each pool against the first original.

| Build | MSA tile budget in elements | R2429Expand | R2429A4 | R2429A1 |
|---|---:|---:|---:|---:|
| Reported build | 8,388,608 | 2.183346 | 0.051187 | 0.000569 |
| Earlier buffer release | 67,108,864 | 2.184451 | 0.051142 | 0.000539 |
| Double tile budget | 16,777,216 | 2.184073 | 0.051352 | 0.000561 |

[All three builds](COMMANDS.md#compare-the-saved-memory-controls)
failed on the same four draws against both FP32 captures and kept
43 of 45 ranks. Changing the tile budget affected the exact numbers
and left the failures in place. The first operation where the two
implementations diverge remains unknown.
