# Nucleo predictions against experimental RNA structures

RNA templates are available on the upstream `faster` branches following
[CUDA #777](https://github.com/sokrypton/colabfold-cuda/pull/777) and
[C++ #316](https://github.com/sokrypton/colabfold-cpp/pull/316).
The [build instructions](COMMANDS.md#run-the-paired-native-build) fetch
both components from upstream. The 6 GB change is on a separate branch.

## How long does it take to get five screened structures per RNA?

On 15 public RNAs, native prediction plus CUDA cleanup took **19 min 20 s**
versus **30 min 16 s** for the PyTorch release with the same cleanup.
That is a **1.57×** speedup. With eight CPU workers, cleanup took longer
for the native predictions and erased the inference advantage. Each
entry adds two separately timed stages. Reference scoring is excluded.

| Prediction | OpenMM | Attempts | Total seconds | First TM | Best TM | Best lDDT |
|---|---|---:|---:|---:|---:|---:|
| Native | CUDA | 133 | 1,160.4 | 0.6203 | 0.6417 | 0.7317 |
| PyTorch | CUDA | 121 | 1,816.5 | 0.6079 | 0.6340 | 0.7335 |
| Native | CPU | 130 | 2,549.4 | 0.6134 | 0.6436 | 0.7318 |
| PyTorch | CPU | 127 | 2,409.3 | 0.6061 | 0.6326 | 0.7323 |

For each runner we started both screens from the same raw predictions.
We tried candidates in confidence order, repeated a failed minimisation
with a ribose chirality guard and stopped at five passing structures.
Each attempt used hydrogen seed 101. The elapsed times include one
workstation safety check before each CUDA attempt. They come from a
single pass per combination on an RTX 5090 workstation.
[Replay the comparison](COMMANDS.md#replay-the-paired-cpu-and-cuda-screen)
or inspect [ranks and scores](platforms.csv) and [cleanup times](cleanup_times.csv).

The slowest RNA can determine when the CPU workers finish. On 9LEL
the native predictions required 24 attempts, including two numerical
failures, versus 14 for the release. With CUDA cleanup, native had
lower best lDDT on 9LEL (0.705 versus 0.723) and higher first-choice
TM on 9LEC (0.823 versus 0.693). Switching cleanup platforms kept
the same first choice on 12 of 15 RNAs for each runner.

A second CUDA screen of the same release predictions agreed on all 84
pass decisions and all 50 retained ranks for the ten RNAs completed
in both runs. Only 19 of the 50 final files were byte-identical. The
first and best TM-scores agreed for all ten RNAs. The largest change in
best lDDT was 0.001. The interrupted run contributed no timings.

## How long does inference take?

For 15 public RNAs, native inference took **85.8 seconds** on an RTX 5090.
The released PyTorch runner took **833.4 seconds** on the same card, a
**9.71×** ratio. Both used the post-CASP checkpoint, the same alignments
and available RNA templates, ten passes, 200 diffusion steps and five
draws for each of five seeds. Each runner generated 375 structures.

| Matched inputs | First TM | Best TM | Best lDDT | Seconds |
|---|---:|---:|---:|---:|
| Native CUDA | 0.6157 | 0.6407 | 0.7241 | 85.8 |
| Nucleo v1.0.4, PyTorch | 0.6083 | 0.6305 | 0.7235 | 833.4 |

[Five timed groups](timings.csv) alternated which runner went first.
Timing covers process launch through writing predictions with warm
weight caches. Conversion, relaxation and scoring are separate. The native
executable and its input preparation ran without PyTorch. This ratio
compares implementations of the whole inference workflow. The cost of
adding templates to native inference is shown below.

The [repeat release run](repeat.csv) changed best TM by 0.0015 on
average in absolute terms from the original release pass. Between the
native and repeat release runs this difference was 0.0134. Mean scores
can hide substantial differences for individual RNAs. We have evaluated
one checkpoint and a small retrospective panel. The CASP fleet, complexes
and production model selection remain outside this comparison.

## Two RNAs on a 6 GB laptop

The [small GPU branch](https://github.com/jonathan6620/colabfold-cuda/commit/a9b0ec6631fc83ccd945807babd0c7b272a46d09)
ran 9LEC and 9LEL together on an RTX 4050 Laptop GPU. The larger RNA had
previously tripped the 1 GiB free-memory limit. Both used the same
sampler, precision and 200 steps as the 5090. The times below cover
inference for both RNAs together. TM is the best of five on each RNA.

| Seeds per RNA | Templates per RNA | Seconds | 9LEC TM | 9LEL TM |
|---:|---:|---:|---:|---:|
| 1 | 0 | 58.0 | 0.3365 | 0.4125 |
| 1 | 4 | 63.6 | 0.7749 | 0.6652 |
| 5 | 0 | 290.1 | 0.3332 | 0.3540 |
| 5 | 4 | 321.6 | 0.8232 | 0.6648 |

All 120 draws matched the earlier laptop build with the same memory
changes, including samples outside the top five. The smallest observed
free memory was 1,032 MiB, only 8 MiB above the stop threshold. Other
display loads could exceed that margin. On the 5090 all 1,125 draws
matched the merged upstream build.
[Laptop commands and checks](COMMANDS.md#two-rnas-on-a-6-gb-laptop)

For a shorter check, [use 9LEC alone](COMMANDS.md#one-seed-check-on-a-laptop).
On the merged upstream build, one seed of 9LEC took 22.1 seconds with
the alignment alone and 24.5 seconds with four templates. The five-seed
runs took 111.2 and 119.7 seconds respectively.
Changing the memory plan changed all 60 output records for 9LEC on
the laptop. Across the four comparisons the largest absolute change
in best TM was 0.00168. Earlier attempts on 9LEL without the patch
crossed the memory limit, so the direct comparison with the merged
upstream build covers 9LEC only.

## RNA templates on the standard CUDA path

The largest change came from giving the model structural information
on two RNAs. On 9LEC the best selected TM-score rose from 0.346 to 0.823
and on 9LEL from 0.315 to 0.668. The same templates cost 0.011 on 9G4J
and 0.022 on TC19Z. Across the other three eligible RNAs, changes ranged
from +0.002 to +0.020. Eight RNAs had no accepted template.

| Inputs and runner | RNAs | First TM | Best TM | Best lDDT |
|---|---:|---:|---:|---:|
| Alignment, native | 15 | 0.5594 | 0.5850 | 0.7118 |
| Alignment and available templates, native | 15 | 0.6157 | 0.6407 | 0.7241 |
| Alignment and available templates, release | 15 | 0.6104 | 0.6294 | 0.7238 |
| Alignment, native | 7 | 0.5407 | 0.5708 | 0.7326 |
| Alignment and templates, native | 7 | 0.6614 | 0.6900 | 0.7589 |
| Alignment and templates, release | 7 | 0.6591 | 0.6766 | 0.7504 |

Each row averages over targets. We selected five of 25 raw models by
mean predicted lDDT before scoring them against the experimental structure.
First TM uses the highest confidence choice. The other two columns take
independent maxima over the five. The release comparison combines the
seven template cases and eight alignment controls from [baseline.csv](baseline.csv).
The mean absolute difference in best TM between runners was 0.0137 on
the 15 matched inputs. This small retrospective panel cannot establish
which implementation will do better on a new RNA.

[Replay 9LEC and 9LEL](COMMANDS.md#run-the-paired-native-build) or
inspect the [22 new measurements](faster.csv). On the RTX 5090 the
unmodified CUDA runner took 82.9 s for the 15 alignment controls.
The [reviewed pair](https://github.com/jonathan6620/colabfold-cuda/tree/be22cc8be54b91fb91d417cfb4b878f76e7fd3ed)
took 82.7 s with templates disabled and 85.8 s with the 25 accepted
slots. All 375 alignment-only draws retained their coordinates, confidence
summaries and rankings. These are single timing passes with warm weight
caches. Across all 1,125 draws, the reviewed fixes preserved coordinates,
confidence summaries and rankings from the initial pair. The scores above
precede relaxation.

## Earlier CPU screen without a hydrogen seed

Both runners yielded five passing models for every RNA when allowed to
draw from the rest of the original 25 predictions. The native runner
needed **138 minimisations** across the panel. The release needed **110**.
These extra attempts cost CPU time. The inference ratio above does
not measure the time to five screened structures.

| Runner | Standard pass | Guarded pass | Either pass | First TM | Best TM | Best lDDT |
|---|---:|---:|---:|---:|---:|---:|
| Native | 41/75 | 57/75 | 63/75 | 0.6136 | 0.6436 | 0.7313 |
| Release | 52/75 | 65/75 | 68/75 | 0.6090 | 0.6326 | 0.7333 |

The three pass counts use the original five choices for every RNA.
Scores use the five survivors after replacing failures. On 9LEL the
native runner needed ranks 1, 2, 5, 10 and 11. Best TM was close to the
release (0.675 and 0.677), but the first passing choice scored 0.634
and 0.677 respectively. The release went as far as rank eight.
On 9LEC the first choices scored 0.755 and 0.691 in the same order.
[Per-target counts, chosen ranks and scores](screen.csv)

Standard minimisation introduced at least one inverted ribose centre
in 27 native and 13 release structures. None of the original 150
models had this defect. The four-centre guard avoided inversions in all
completed runs. Four native guarded runs and four release standard runs
failed. The screen measures movement, ribose chirality and OpenStructure
geometry. Phenix checks, 5′-phosphate restoration and CASP submission
validation remain separate.

[Screen the candidates](COMMANDS.md#screen-relaxed-structures) before
interpreting a raw best-of-five result. Starting with the highest-confidence
model, the screen tries standard OpenMM and retries a failing candidate
with the release's four-centre ribose guard. If both fail, it advances to
the next confidence rank. A run with a single seed can run out of models.
Each run records how many passed. Structure scores never enter the choice.

On 9CFN, an unseeded rerun changed which five candidates passed even
with byte-identical raw structures. OpenMM places hydrogens randomly.
The optional hydrogen seed reproduced all nine cleanup decisions and
the same five structures on that CPU in a repeat with seed 101. With seed
102, seven attempts sufficed for the same five ranks. The option leaves
ordinary predictions unchanged. Results can still differ across hardware
and software versions.

We also revisited the 19 original choices that failed both variants.
An extra guarded run with hydrogen seed 101 and the same 100 iterations
recovered ten (eight native, two release). Of the remaining nine,
increasing the cap to 500 with the same seed recovered three (one
native, two release). This diagnostic did not alter the selections
or scores above.

## Earlier comparison with the experimental precision path

For 15 public single-chain RNAs, the standard ColabFold CUDA runner and
Nucleo v1.0.4 returned similar average folds when given the same sequence
alignments. Two RNAs revealed a larger difference when the release could
also use structural templates. On 9LEC and 9LEL, adding templates raised
the release's best selected TM-score by 0.383 and 0.326. An experimental
native build showed the same changes. On 9E9Q and TC19Z, templates made
both runners worse.

### RTX 5090, 27 December 2026

| Inputs | Implementation | RNAs | Best TM | Best lDDT | Elapsed |
|---|---|---:|---:|---:|---:|
| Alignment | Nucleo release | 15 | 0.5853 | 0.7120 | 870.9 s |
| Alignment | Standard native | 15 | 0.5850 | 0.7118 | 85.4 s |
| Alignment | Nucleo release | 7 | 0.5822 | 0.7251 | — |
| Alignment and templates | Nucleo release | 7 | 0.6766 | 0.7504 | 532.5 s |
| Alignment | Standard native | 7 | 0.5708 | 0.7326 | — |
| Alignment | Experimental native | 7 | 0.5821 | 0.7264 | 186.3 s |
| Alignment and templates | Experimental native | 7 | 0.6762 | 0.7514 | 197.1 s |

Seven targets passed the release's template filter, with 25 template
slots in total. Dashes mark subsets of a timed batch. The experimental
build changes precision, sampling and template support. Compare its two
rows to estimate the effect of templates within that build. These data
provide no clear case for switching precision on all inputs.

Each comparison uses 25 raw predictions per RNA, selected before seeing
the experimental coordinates. We retained five by mean predicted lDDT,
then took the highest TM-score and highest stereochemistry-checked
OpenStructure lDDT independently among the five. Each RNA contributes
equally. Mean first-choice TM on the full alignment panel was 0.5572
for the release and 0.5594 for standard native. Native minus release
for best TM ranged from −0.036 to +0.038 across RNAs.

[Per-target scores](baseline.csv) include the sequence-only control.
[Run instructions](COMMANDS.md) describe sources, timings, selection and
the four score columns. Recalculate the comparisons without model weights
or a GPU from this directory.

~~~sh
python3 -IBS summary.py
python3 -IBS summary.py --metric first_tm
python3 -IBS summary.py --metric best_lddt
~~~

These are retrospective comparisons of one checkpoint on related targets,
before relaxation. They do not establish equivalence on new targets or
reproduce the [CASP17 fleet](../casp17/fleet/README.md). The timings
compare complete implementations with warm weight caches. The standard
revision predates the [projection change](https://github.com/sokrypton/colabfold-cuda/pull/715).
