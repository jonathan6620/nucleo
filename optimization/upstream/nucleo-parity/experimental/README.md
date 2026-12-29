# Nucleo predictions against experimental RNA structures

RNA templates are available on the upstream `faster` branches following
[CUDA #777](https://github.com/sokrypton/colabfold-cuda/pull/777) and
[C++ #316](https://github.com/sokrypton/colabfold-cpp/pull/316).
The [build instructions](COMMANDS.md#run-the-paired-native-build) fetch
both components from upstream. The 6 GB change is on a separate branch.

## What happens across all 32 public Nucleo targets?

Native Nucleo’s first choice had a lower TM-score on **24 of 32**
RNAs than the original PyTorch runner on the same RTX 5090.
The mean difference was −0.0175. Taking the best of five narrowed
the gap to −0.0083. Local structure showed a more consistent loss.
Best-of-five lDDT fell on 22 targets, rose on nine and tied on one.

| Metric | Native | PyTorch | Published fleet | Published post-CASP | Native minus PyTorch, 95% interval |
|---|---:|---:|---:|---:|---:|
| Best TM-score | 0.5406 | 0.5490 | 0.5472 | 0.6011 | −0.0083 [−0.0211, +0.0043] |
| First TM-score | 0.4709 | 0.4883 | 0.4855 | 0.5829 | −0.0175 [−0.0359, +0.0026] |
| Best lDDT | 0.7135 | 0.7251 | 0.7200 | 0.7482 | −0.0116 [−0.0207, −0.0037] |
| Best GDT-TS | 0.5399 | 0.5517 | 0.5499 | 0.6007 | −0.0117 [−0.0238, −0.0003] |
| Lowest all-atom RMSD (Å) | 9.0222 | 8.9114 | 8.8840 | 8.1857 | +0.1108 [−0.8422, +0.9395] |

The [paired replay](PAPER_COMMANDS.md) includes all 27 external and
five internal references released for the [60-target evaluation](../../../../docs/evaluation.md).
It keeps the first matched batch pair for each RNA, including the
[original 15](fleet_default.csv), the R2305 dimer and [16 further
cases](paper_extra.csv). The five CASP17 targets below overlap this
set. The [published columns](../../../../evals/paper_results/per_target.tsv)
use the same 32 targets. Only the first two columns compare the same
checkpoints on the same device. Each interval resamples paired RNAs
10,000 times. The TM-score intervals include zero. The lDDT interval
favours the original. These data cannot establish equivalence.

Both runners ranked the same checkpoint first on 29 RNAs. The first
choice had the best TM-score of the five on only eight RNAs for
each runner. On 9NBH native lost 0.146 on the first choice and gained
0.031 on the best of five. On 9LEL the first choice gained 0.185.
Keeping all five gives a reviewer alternatives. Identifying the best
one by TM-score requires an experimental structure.

The [reader controls](paper_controls.csv) changed one input choice at
a time. On 9NBH, treating the four copies as one RNA entity moved
first-choice TM-score from 0.2436 to 0.2396, still below PyTorch’s
0.3893. On 9NLN, reproducing the original protein alignment order left
best TM-score at 0.5846. These tests provide no consistent improvement
from switching readers. The main runs use the standard upstream reader.

The [16 additional targets](paper_times.csv) took 572 seconds of
native inference and 6,544 seconds in PyTorch, an 11.4× speedup.
The ratio varied from 7.5× to 31.0× by batch. These times include
model loading and exclude conversion, relaxation and scoring.

## How accurate is the released fleet on CASP17 RNAs?

Across five CASP17 RNAs with public experimental structures, native
inference took **173 seconds** and original Nucleo took **4,228 seconds**
on one RTX 5090. The 24.5× speedup covers the model processes for
three runs, excluding conversion, relaxation and scoring. Each run
generated 75 structures per RNA and selected five using confidence alone.
The best of five had a higher mean TM-score with native on four RNAs.
The first choice scored higher on two.

| CASP17 | PDB | Native best | Original best | Native first | Original first |
|---|---|---:|---:|---:|---:|
| R2304 | 11EH | 0.3418 | 0.3157 | 0.2580 | 0.2701 |
| R2305 | 11AG | 0.3415 | 0.2920 | 0.3284 | 0.2716 |
| R2306 | 10ZU | 0.3251 | 0.3179 | 0.2855 | 0.2616 |
| R2307 | 10ZT | 0.3528 | 0.3687 | 0.3249 | 0.3429 |
| R2456 | 37SO | 0.4877 | 0.4812 | 0.4471 | 0.4722 |
| **Mean** | | **0.3698** | **0.3551** | **0.3288** | **0.3237** |

Each entry averages the [three runs](casp17_results.csv) within one
target. TM-score uses aligned C1′ atoms and the experimental reference
length. The mean best-of-five gain was 0.0147, with a 95% interval
from −0.0029 to +0.0355 after resampling the five paired targets
10,000 times. Best-of-five OpenStructure lDDT with stereochemistry
checks averaged 0.5918 for native and 0.5822 for the original. Five
RNAs give limited evidence about performance on other targets.

R2305 accounted for most of the mean difference. In a separate
[native reader control](CASP17_COMMANDS.md#isolate-the-r2305-input-difference),
assigning both RNA copies to one entity lowered its best-of-five
TM-score to 0.2709. We kept the upstream reader for the main results.
For R2306, scoring all 96 resolved bases in the deposit instead of
the benchmark’s 94 gave 0.3358 for native and 0.3174 for the original.

The [replay](CASP17_COMMANDS.md) tests the released CASP fleet using
Nucleo’s evaluation inputs. Historical competition submissions used
different procedures. We found no verified public experimental match
for R2350–R2353, R2429, R2452 or R2454 as of 28 December 2026. These
seven have frozen predictions and no accuracy scores here.

## How does the post-CASP production model compare?

On the same five CASP17 RNAs the native first choice scored higher
on three. PyTorch had a higher best-of-five TM-score on all five,
with the largest difference on R2305 (0.2411 versus 0.2677).
The [single-checkpoint replay](CHECKPOINT_COMMANDS.md) used 15 seeds
and five draws per seed in one batch per runner.

| Metric | Native | PyTorch | Published post-CASP |
|---|---:|---:|---:|
| Best TM-score | 0.3711 | 0.3793 | 0.3785 |
| First TM-score | 0.3518 | 0.3450 | 0.3578 |
| Best lDDT | 0.6000 | 0.6022 | 0.5930 |

The [per-target scores](checkpoint_results.csv) summarise the five
models that each runner selected by confidence. One PyTorch structure,
third on R2306, retained raw coordinates after CPU relaxation failed.
All 25 native choices relaxed successfully. [Inference](paper_times.csv)
took 52.7 seconds with native and 1,063.9 seconds with PyTorch, a
20.2× speedup excluding conversion, selection, relaxation and scoring.

Both implementations improved their mean first choice over the fleet
runs above. The newer model changes the weights, template search and
selection together. Only R2456 retained templates. The post-CASP
comparison has one run per target. The [published scores](../../../../evals/paper_results/per_target.tsv)
use the evaluation runner, which differs from the production runner in
precision and kernels.

## How well does the native CASP fleet match the original?

On 15 public RNAs, the best of five native predictions scored **0.5757**
on average by TM-score. Original Nucleo on the same RTX 5090 scored
**0.5856**. The [published fleet table](../../../../evals/paper_results/per_target.tsv)
averages **0.5806** on these same targets. The median absolute gap
between the two runs was 0.0070 for the best of five and 0.0399 for
the first choice. Native scored lower on 12 of 15 first choices.

| Metric | Native | Original | Published | Native minus original, 95% interval |
|---|---:|---:|---:|---:|
| Best TM-score | 0.5757 | 0.5856 | 0.5806 | −0.0099 [−0.0268, +0.0070] |
| Best lDDT | 0.6983 | 0.7100 | 0.7024 | −0.0117 [−0.0275, +0.0003] |
| First TM-score | 0.5098 | 0.5268 | 0.5240 | −0.0170 [−0.0483, +0.0195] |
| Best GDT-TS | 0.4932 | 0.5093 | 0.5062 | −0.0161 [−0.0279, −0.0049] |
| Lowest all-atom RMSD (Å) | 11.07 | 11.28 | 10.87 | −0.21 [−0.87, +0.32] |

Table 1. Each RNA has equal weight. The [fleet replay](FLEET_COMMANDS.md)
keeps each checkpoint’s highest confidence draw from 15, then ranks
the five by confidence. We scored the five after the original OpenMM
protocol. One failure per runner retained the raw RNA, on 9G4J for
native and TC19Z for the original. Each metric takes its own best score.
TM-score uses aligned C1′ atoms and the experimental reference length.
The local distance difference test (lDDT) includes OpenStructure
stereochemistry checks. The global distance test total score (GDT-TS)
also comes from OpenStructure. Root mean square deviation (RMSD) uses
Kabsch alignment. Intervals resample paired targets 10,000 times.
The sample cannot establish equivalence.

The [per-target scores](fleet_results.csv) show larger changes on
individual RNAs. Native lost 0.083 in best TM-score on 9NAM and 0.070
on 9LEC. It gained 0.075 on 9LEL. On 9CFN the first choice lost 0.133
and best lDDT fell by 0.098. This replay covers the released evaluation
recipe on 15 public single-chain RNAs. It excludes the remaining
45 evaluation targets and expert selection for historical submissions.

For [separate launches per RNA](fleet_times.csv), the five model
processes summed to 331.7 seconds across the panel for native and
10,384.0 seconds for the original. Native built the weight cache on
the first RNA. These times include 75 model loads per runner and
exclude conversion, relaxation and reference scoring. The single-model
screen below uses a different checkpoint and selection rule.

## How fast is the full fleet in a batch?

On the RTX 5090, native inference and cleanup took **8 min 58 s** for
the same 15 RNAs. Original Nucleo took **68 min 41 s** with its usual
cache policy. That gives a **7.7× speedup** for the two stages together
and **15.0×** for inference. Cleanup accounted for 53% of native time.

| Runner | Inference (s) | Cleanup (s) | Sum (s) | Passes | First choices passing | RNAs with five passing |
|---|---:|---:|---:|---:|---:|---:|
| Native | 254.4 | 283.2 | 537.6 | 53/75 | 9/15 | 3/15 |
| Original, usual cache | 3,817.5 | 303.3 | 4,120.8 | 53/75 | 13/15 | 4/15 |
| Original, published protocol | 4,908.7 | 265.7 | 5,174.4 | 46/75 | 12/15 | 1/15 |

The [timings](fleet_stage_times.csv) sum five model processes and one
[GPU cleanup process](FLEET_COMMANDS.md#timing-gpu-cleanup-of-the-five-fixed-choices).
Each checkpoint loaded once for the entire panel. Inputs and caches
were warm. We measured each setting once, excluding conversion, setup
between stages, CPU relaxation and reference scoring. Keeping cached
allocations between blocks reduced PyTorch inference time by 22%.

The [geometry screen](fleet_screen.csv) checked the five chosen
structures per RNA with one guarded retry per failure. No candidate
replaced a failed choice. All five native choices passed on 9E75,
9E9Q and 9NAM. Passing did not guarantee the right fold on 9NAM.
This check omits Phenix and ligand-site review.

### Did the accuracy losses repeat?

We scored the fixed choices separately with the original CPU protocol.
The same 12 RNAs had lower first-choice TM-scores with native across
all three comparisons. All 1,125 native raw predictions and 75 selections
[matched the separate launches](fleet_repeat.csv), so we reused their
scores. The original kept 41 of 75 selected sample labels in the
published-protocol batch. We rescored all its selections in each batch.

| Execution | Best TM-score | Best lDDT | First TM-score | Raw fallbacks |
|---|---:|---:|---:|---:|
| Native, either launch mode | 0.5757 | 0.6983 | 0.5098 | 1/75 |
| [Original, separate launches](fleet_results.csv) | 0.5856 | 0.7100 | 0.5268 | 1/75 |
| [Original, batched, published protocol](fleet_batch.csv) | 0.5927 | 0.7101 | 0.5323 | 2/75 |
| [Original, batched, usual cache](fleet_default.csv) | 0.5864 | 0.7165 | 0.5260 | 5/75 |

The two PyTorch batches used identical inputs, weights, commands and
seeds. They are repeat observations of the same panel. Their score
differences cannot be attributed to the cache switch alone.

### Do the same RNAs lose accuracy with fresh seeds?

For three RNAs the original runner led in two comparisons with
seeds 101–103. We repeated the test with [two fresh groups](fleet_fresh.csv),
each with 75 candidate structures per runner and RNA. The table gives
native minus original. Positive values favour native.

| RNA | Measure | Primary | Repeat | 201–203 | 301–303 |
|:--|:--|--:|--:|--:|--:|
| 9CFN | First TM-score | −0.1331 | −0.1061 | +0.0738 | −0.1303 |
| 9LEC | Best TM-score | −0.0698 | −0.0729 | +0.0987 | −0.0562 |
| 9NAM | Best TM-score | −0.0826 | −0.0828 | −0.0022 | +0.0102 |

None of the three losses stayed above the review threshold in both
new groups. The difference on 9NAM fell below 0.011 in magnitude.
On 9CFN and 9LEC the sign changed once. We chose these cases after
an initial pilot for losses of at least 0.05 on a best-of-five score
or 0.10 on first-choice TM-score. They cannot estimate the effect of
changing seeds across all 15 RNAs.

On 9LEC, confidence selection reversed the advantage in each new
group. With seeds 201–203, the original’s best raw draw scored 0.518
and native’s scored 0.439. Their selected fives reached 0.297 and
0.394 before relaxation. With seeds 301–303, native produced the
better draw (0.495 versus 0.455), yet its selected five reached
0.281 versus 0.337. The best of all 75 uses the experimental
answer and serves only as a diagnostic.

## How long does it take to get five screened structures per RNA?

On one RTX 5090, native Nucleo returned 75 screened structures in
**4 min 5 s** without PyTorch. The released PyTorch runner and the
same screen took **11 min 56 s**. Native was **2.92× faster** in this
paired run. Both loaded the model once and generated 375 predictions.

| Runner | Inference (s) | Cleanup (s) | Elapsed (s) | Attempts |
|---|---:|---:|---:|---:|
| Native | 82.3 | 159.9 | 245.1 | 133 |
| PyTorch | 598.0 | 114.8 | 715.7 | 118 |

Each runner processed the same 15 public single-chain RNAs with the
post-CASP checkpoint. We ranked 25 candidates per RNA by confidence
and kept the first five that passed geometry checks. Four OpenMM
workers shared one card. The elapsed time includes startup, ranking
and safety checks. Scoring against experimental structures came
after each selection. Native ran first. Both used warm file caches.

Inference alone was **7.26× faster** with native. Cleanup took 65% of
the native run and required 15 more attempts than the control.
The [five-group comparison](#how-long-does-inference-take) below
used five model launches per runner. With one launch, inference
time fell by 235.3 s for the release and 3.5 s for native. For PyTorch,
88% of the saving came from the interval between process launch and
the first prepared RNA. This includes startup and feature preparation.

[Elapsed times](batch_times.csv) · [Per-RNA scores and selected ranks](batch.csv) ·
[Replay the comparison](COMMANDS.md#time-one-batch-through-cleanup)

### How well did the predictions match the experimental structures?

| Runner | First TM | Best TM | Best lDDT |
|---|---:|---:|---:|
| Native | 0.6203 | 0.6417 | 0.7317 |
| PyTorch | 0.6066 | 0.6323 | 0.7327 |

The mean absolute gap in best TM was 0.0122 across the 15 RNAs.
The largest gain for native was on 9LEC, where best TM rose from
0.761 to 0.823. On MOL14 it fell from 0.415 to 0.404. Local geometry
also varied. Best lDDT on 9LEL was 0.705 for native and 0.724 for the
release.

Changing from five groups to one batch preserved all 375 native raw
predictions and all 75 selected candidates. For the release, none
of the 375 raw structure files had the same hash at the same seed
and sample index. Its first selected label agreed on eight RNAs, and
53 of 75 seed and sample labels were shared. Mean best TM for the
release fell by 0.0017. The largest absolute change was 0.0220 on 9LEL.
The cleanup comparisons below keep the raw predictions fixed.

First TM uses the first passing choice. Best TM and best lDDT are
independent maxima over the five. TM uses C1′ atoms after rigid
alignment. OpenStructure checks stereochemistry for lDDT. This small
retrospective comparison covers one checkpoint. Phenix checks,
5′-phosphate restoration, submission arbitration and the full CASP
fleet remain untested here.

### What made cleanup faster?

A guarded retry now has the option to reuse the initial hydrogen
positions for the same prediction. The minimisation still starts again
from the input. Several workers can try the next required confidence
ranks of a long RNA concurrently. Initially, each RNA needs its top five candidates.
Only a candidate that fails both the standard and guarded attempts
requires another candidate. The selector reads completed results in
rank order.

To test the two changes we kept the raw files fixed for each runner.
Every method used hydrogen seed 101. Times below cover cleanup of all
15 RNAs in seconds, including retries and geometry checks.

| OpenMM setup | Native predictions | PyTorch predictions |
|---|---:|---:|
| CUDA, one worker, fresh hydrogen placement | 799.1 | 749.1 |
| CUDA, one worker, reuse on retry | 624.8 | 533.2 |
| CUDA, four workers, reuse on retry | 179.5 | 153.5 |
| CPU, eight workers, one worker per active RNA | 1,648.4 | 1,161.1 |
| CPU, eight workers, ranks shared across workers | 759.8 | 765.3 |

One CUDA worker avoided 37 placements for native predictions and 34
for release predictions. This saved 22% and 29% of cleanup time.
Sharing the required ranks among four workers then cut cleanup by a
further 71% in each case. All 254 CUDA pass decisions matched across
these three methods, including the same first candidates and the same
five retained inputs on every RNA. CUDA files varied across repeats.
Across adjacent methods the largest absolute changes per RNA were
0.00008 in best TM and 0.001 in best lDDT.

Both CPU schedules reused positions on retry. The eight workers that
could share an RNA produced the same 150 final files as the original
CPU screen. On 9LEL the delay was particularly long. Native needed 24
attempts on this RNA, compared with 14 for the release. Splitting
those ranks kept the other cores busy.

[Commands and methods](COMMANDS.md#reuse-hydrogen-placement) ·
[Selected ranks and scores](retries.csv) · [Cleanup times](retry_times.csv)

### Why the full workflow speedup differs from inference

In the [five-group inference comparison](#how-long-does-inference-take),
model loading happens five times. Adding those inference measurements
to each separately timed screen gives the following estimates. Within
each row both runners use the same cleanup method. Scoring against
the experimental structures happens afterwards.

| Cleanup method | Native total (s) | PyTorch total (s) | PyTorch / native |
|---|---:|---:|---:|
| Four CUDA workers sharing ranks | 265.4 | 986.9 | 3.72× |
| One CUDA worker, reuse on retry | 710.7 | 1,366.5 | 1.92× |
| Eight CPU workers sharing ranks | 845.6 | 1,598.6 | 1.89× |
| Separate CUDA process per attempt | 1,160.4 | 1,816.5 | 1.57× |
| Separate CPU process per attempt | 2,549.4 | 2,409.3 | 0.95× |

The original screen started a fresh OpenMM process for every attempt,
including an extra 1.25 s workstation safety check for each CUDA launch.
The newer GPU runs used one continuous monitor for each screen.
The CPU comparison with separate processes used eight workers.
[Replay the original screens](COMMANDS.md#replay-the-paired-cpu-and-cuda-screen)
or inspect [ranks and scores](platforms.csv) and [cleanup times](cleanup_times.csv).

On the fixed five-group outputs, switching the cleanup platform changed
the first choice on three of 15 RNAs for each runner. With four CUDA
workers the first choice on 9LEC scored 0.823 for native versus 0.693
for the release. Best lDDT on 9LEL was 0.705 versus 0.723. The mean
absolute gap in best TM across RNAs was 0.0110.

A repeat of the original CUDA screen of the same release predictions
agreed on all 84 pass decisions and all 50 retained ranks for the ten
RNAs completed in both runs. Only 19 of the 50 final files were
byte-identical. The first and best TM-scores agreed for all ten RNAs.
The largest change in best lDDT was 0.001. The interrupted run
contributed no timings.

## How long does inference take?

With five launches for 15 public RNAs, native inference took **85.8 seconds**
on an RTX 5090. The released PyTorch runner took **833.4 seconds**, a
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

The [small GPU branch](https://github.com/jonathan6620/colabfold-cuda/commit/9bda0a52a0ffb2d9a699948c1bd53534d0f3f73b)
ran 9LEC and 9LEL together on an RTX 4050 Laptop GPU. The larger RNA had
previously tripped the 1 GiB free-memory limit. Both used the same
sampler, precision and 200 steps as the 5090. The times below cover
inference for both RNAs together. TM is the best of five on each RNA.

| Seeds per RNA | Templates per RNA | Seconds | 9LEC TM | 9LEL TM |
|---:|---:|---:|---:|---:|
| 1 | 0 | 57.1 | 0.3365 | 0.4125 |
| 1 | 4 | 61.4 | 0.7749 | 0.6652 |
| 5 | 0 | 292.4 | 0.3332 | 0.3540 |
| 5 | 4 | 318.3 | 0.8232 | 0.6648 |

The lowest recorded free memory rose from 1,032 MiB on the
[first laptop patch](https://github.com/jonathan6620/colabfold-cuda/commit/a9b0ec6631fc83ccd945807babd0c7b272a46d09)
to 1,224 MiB. That left 200 MiB above the stop threshold on this display
load. All 120 draws retained their coordinates, confidence and ranking
from the first patch, including samples outside the top five. On the
5090 all 1,125 draws matched the merged upstream build.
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

### What changed with newer upstream code?

The later [upstream build](https://github.com/sokrypton/colabfold-cuda/commit/e6fc146c1af2f6bcc80012679e4126c0d6400d8a)
with the same two laptop commits reproduced all 120 laptop draws and
all 1,125 RTX 5090 controls. The 6 GB card again kept at least 1,224 MiB
free. Total time for the four laptop runs was 728.6 s versus 729.2 s
on the previous build. A difference of 0.6 s across 12 minutes gives
little evidence of a further speedup.

[Upstream #792](https://github.com/sokrypton/colabfold-cuda/pull/792)
changed shared recycling and template code on Ada. Nucleo uses a
[separate RNA template calculation](https://github.com/sokrypton/colabfold-cuda/blob/e6fc146c1af2f6bcc80012679e4126c0d6400d8a/af3/src/trunk.cuh#L1277-L1278).
[Rebuild the combination](COMMANDS.md#test-the-laptop-changes-with-newer-upstream-code).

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
