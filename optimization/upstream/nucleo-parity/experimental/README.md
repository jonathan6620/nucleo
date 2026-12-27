# Nucleo predictions against experimental RNA structures

## How long does a prediction take?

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

[Check one RNA on a laptop](COMMANDS.md#one-seed-check-on-a-laptop).
On a 6 GB RTX 4050 Laptop GPU, one seed of 9LEC took 22.0 seconds
with the alignment alone and 24.1 seconds with four templates.
Best TM among the five draws rose from 0.336 to 0.773. The full
five-seed runs on the initial pair took 109.9 and 116.9 seconds,
with best TM of 0.334 and 0.823. The larger 9LEL run on the reviewed
pair stopped at the laptop's 1 GiB free-memory limit.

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
