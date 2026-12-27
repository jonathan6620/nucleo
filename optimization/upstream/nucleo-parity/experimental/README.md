# Nucleo predictions against experimental RNA structures

For 15 public single-chain RNAs, the standard ColabFold CUDA runner and
Nucleo v1.0.4 returned similar average folds when given the same sequence
alignments. Two RNAs revealed a larger difference when the release could
also use structural templates. On 9LEC and 9LEL, adding templates raised
the release's best selected TM-score by 0.383 and 0.326. An experimental
native build showed the same changes. On 9E9Q and TC19Z, templates made
both runners worse.

## RTX 5090, 27 December 2026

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
