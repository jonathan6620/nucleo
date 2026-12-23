# Nucleo optimizations for ColabFold CUDA PR 47

The [native branch](https://github.com/jonathan6620/colabfold-cuda/tree/nucleo1-dell-optimizations)
builds on [ramithuh's native Nucleo port](https://github.com/sokrypton/colabfold-cuda/pull/47).
The four patches change the upstream C++/CUDA code and add three standalone
CUDA tests. [Review notes](REVIEW.md) describe how to split the changes.
Use the [staging commands](RUNBOOK.md#review-the-staged-patch-series-in-a-complete-checkout)
for a complete checkout or the [full runbook](RUNBOOK.md) for a pinned build,
conversion and benchmarks.
The [rebased build](RUNBOOK.md#reproduce-the-native-branch) uses the PR's
own C++ pin `4f98b39` without extra C++ patches. The separate
[C++ integration](../colabfold-cpp-24/README.md) reproduces the earlier
timings below. The CUDA sources match the rebased build in both arms.

I rebuilt both sides of the rebased PR on the Dell. All 3,658 standalone
kernel comparisons passed. The 18 end-to-end controls matched across
255 files per build, including the earlier integration. The smallest
observed free GPU memory in these controls was 1,266 MiB. These checks
cover the four public fixtures and the settings in the
[control script](check_controls.sh).

## Dell XPS results on 23 December 2026

These primary timings compare the integrated PR and main branches with
and without the four CUDA patches. The reference and candidate both use
`cf-af3 --model=nucleo1` and the same C++ code and weight file. Each process
ran a three-job `--batch`, including
startup and writing files, with decompressed weights cached on disk.
Every timed batch used seed 404, ten trunk passes and 200 denoising steps.
The GPU was a 20-SM RTX 4050 Laptop with 6,141 MiB, CUDA 12.9.86 and
cuBLAS 120902.

| Inputs in each batch | Samples per input | Reference | Patched | Median paired time saved | Faster pairs | Files matched |
|---|---:|---:|---:|---:|---:|---:|
| [59, 129, 165 tokens](measurements/native-checked-x1.json) | 1 | 9.69 s | 9.47 s | 2.527% | 12/12 | 108 |
| [59, 129, 165 tokens](measurements/native-checked-x5.json) | 5 | 19.92 s | 19.71 s | 1.115% | 12/12 | 684 |
| [32, 64, 96 tokens](measurements/short-check-x1.json) | 1 | 5.24 s | 4.98 s | 4.485% | 6/6 | 54 |
| [32, 64, 96 tokens](measurements/short-check-x5.json) | 5 | 10.66 s | 10.42 s | 2.186% | 6/6 | 342 |

The first two rows use the complete public 9CFN, 9NAM and 9E75 fixtures.
The last two use shortened 9KGG inputs for timing. The build that runs
first alternates between pairs. Job order rotates every two pairs. The time
columns show each build's median. Percentages take the median of
`100 × (1 − patched / reference)` computed within each pair.

For individual folds, including their trunk, diffusion and confidence
stages, median paired reductions were 4.99% / 2.94% at 59 tokens,
3.62% / 1.86% at 129 and 1.24% / 0.34% at 165 for one / five samples.
The five-sample 165-token change was small enough that the unpaired medians
moved in the opposite direction. The smallest 32-token prefix took 9.35%
less fold time at one sample. The three-job timings above include the
overhead outside those folds.

### Keep weights resident across jobs

For a queue of small jobs, [use the existing `--batch` option](RUNBOOK.md#existing-native-interface-for-three-jobs).
It saved more time than the new kernels. This comparison used the patched
executable in both modes. The reference time is the sum of three separate
native process lifetimes. Both modes used the same decompressed weights.

| Samples per input | Three launches | One batch | Median paired time saved | Faster pairs | Files matched |
|---|---:|---:|---:|---:|---:|
| [1](measurements/resident-check-x1.json) | 10.67 s | 9.45 s | 11.772% | 6/6 | 54 |
| [5](measurements/resident-check-x5.json) | 21.78 s | 19.70 s | 9.492% | 6/6 | 342 |

The kernel trials already use batching. The two sets of percentages
measure different changes and cannot be added.

### Direct comparison against the author's PR

I also applied the same four patches directly to `e854b25`, leaving
the PR's original C++ commit `228bd85` untouched on both sides.
The 59-, 129- and 165-token jobs used the same protocol and produced the
same output hashes as the integrated comparison.

| Samples per input | Unchanged PR | Patched PR | Median paired time saved | Faster pairs | Files matched |
|---|---:|---:|---:|---:|---:|
| [1](measurements/pr-checked-x1.json) | 9.71 s | 9.42 s | 2.987% | 6/6 | 54 |
| [5](measurements/pr-checked-x5.json) | 19.85 s | 19.64 s | 1.066% | 6/6 | 342 |

### Why the complete run improved less than the attention kernel

In the integrated comparison, diffusion saved a median **243 ms**
per one-sample batch and **246 ms** per five-sample batch. The reference
spent 5.17 s and 15.28 s in diffusion respectively. Nearly the same time
saving is a smaller fraction of the five-sample run. Summing the three
diffusion times per process before comparing each pair gives reductions
of 4.69% and 1.61%. Diffusion improved in all 24 pairs. Trunk times moved
by less than 0.2% in either direction at the paired median.

At 165 tokens and one sample, a CUDA event test of the split kernel fell
from 37.34 to 19.92 microseconds. In two diagnostic profiles the 4,800
calls accounted for 215.23 and 119.22 ms respectively. They took only
5.3% of the reference GPU time. In the patched 129-token five-sample
profile the two largest FP16 matrix multiplication kernels alone consumed
52.2% of GPU time. The GPU was busy for 99% of the measured span. These
are diagnostic profiles. Only the paired trials above establish wall time.

The [earlier Dell runner](../../README.md) spent much more time on checkpoint
loading, framework overhead and repeated work. ColabFold already has native
weight loading, a resident process, CUDA graph replay and step-independent
conditioning caches. Those savings were already in this reference.

## Lessons carried over from the Dell runner

| Earlier evidence | Application to this port |
|---|---|
| Checkpoint startup | Check the real release once, reuse decompressed weights, and time separate launches against one resident process. |
| Denoiser graph and shared conditioning | Keep the existing CUDA graph machinery. Project only values known before the next denoising steps. Keep fixed graph addresses and release them with the fold. |
| Attention layout | Reduce K/V storage in the native kernels while preserving the order of the matrix products and the softmax reduction. |
| Projection sharing by length | Test accumulation order at each token count before grouping projections. The native FP16 and earlier TF32 paths have different safe ranges. |
| Repeatability | Check the reference against itself before attributing output differences to a change. Keep the ordinary run as the reference for profiling. |

## What changed

1. [Preserve conditioning under profiling](01-profile-conditioning.patch).
   `--stages` short-circuited the denoiser's call counter. The deferred
   precomputation never ran and the profiled 59-token fold changed all three
   files. Counting the first call before checking `STAGES` keeps profiling
   eager and gives the normal result. Patch 01 can be reviewed alone.
2. [Single-row split attention](02-ada-split-attention.patch). For 48-wide
   heads up to 192 tokens, one K/V stage per warp and a warp barrier cut
   dynamic shared memory from 68,608 to 30,208 bytes. Active blocks per SM
   increased from one to three. The reduction order stays the same.
3. [Grouped conditioning](03-group-nucleo-conditioning.patch). Project four
   precomputed conditioning steps into bounded scratch and replay a graph
   per offset. Reuse ends with the fold. Projecting all 200 steps would
   need 2.61 GB for these two outputs alone at 59 tokens. The new path
   consumed an extra 134 MiB in the sampled 59-token one-sample control.
   Patches 01 and 02 provide the first-call fix and device guard.
4. [Compact grid attention](04-compact-batched-attention.patch). The
   unmasked 16-head, 48-wide kernel drops unused mask storage and K/V
   padding. Active blocks rose from two to three. This applies to five
   rows at 32–384 tokens and one row above the split range through 384.
   Patches 02 and 04 also apply as a separate attention-only series.

The attention dispatches check for compute capability 8.9 and exactly 20
SMs. They are shared by matching attention shapes across model families.
The grouped projections additionally require Nucleo, one GPU, half precision,
the tested dimensions, one or five rows, 32–160 tokens, cuBLAS 120902,
at least eight precomputed levels in a multiple of four and available
memory. Through 64 tokens, zero-padding the 392-channel input and weights
to 416 kept the tested accumulation order. Other settings use the existing
projection path. These restrictions come from measured equivalence.
An exploratory 320-shape screen found nine failures at lengths 17–24.
The first grid experiment also failed at 32 tokens because a load still
used the original stride. The final layout changes the reads and writes
together.

## Conversion and accuracy boundaries

[prepare_weights.py](prepare_weights.py) converts the one released
`nucleo_post_casp.pt` with NumPy and zstd. It pins both the checkpoint
and the [shared mapping code](https://github.com/ramithuh/colabfold-js/blob/3592e6a3b31991e9430c6649957161e797c5312d/tools/convert_nucleo_blob.py).
Of 4,712 checkpoint tensors, 4,083 mapped, 629 had explicit skip rules
and zero were unaccounted for. The 361 records matched all **1,472,587,326
bytes** of a separate CPU reference conversion using PyTorch. The native
weight cache matched the same bytes. The converter enforces that raw
digest. The executable has no Python or PyTorch runtime dependency.

The [validation record](measurements/validation.json) includes the binary
hashes, the intentionally failing profiling control, isolated early trials,
kernel profiles and output inventories. The early trials used intermediate
builds. Their percentages should never be added to the final measurements.

Run `python3 -B verify_measurements.py` here to recompute the paired
statistics, regenerate the input hashes and verify the four patch hashes
without a GPU. The matching files themselves remain on the Dell.

- The complete runs at 59, 129, 165 and 267 tokens matched at one and five
  samples. The 267-token cases were correctness checks only.
- At 129 × 1 and 59 × 5, the single and pair embeddings, distograms,
  25 intermediate structures and ten recycle contact maps per case matched.
  Switching 59 → 165 → 59 in one process,
  FP32, two samples and an odd step count also passed.
- For every length from 16 through 193 at both sample counts, one trunk
  pass and eight steps gave 3,916 matching files over 356 comparisons.
  The [PR-only sweep](measurements/pr-span01.json) and integrated sweep
  have the same inventory digest at each sample count.
- The two attention tests compared 1,536 split and 1,090 grid cases exactly.
  The projection test matched 1,032 cases covering 129 token counts,
  two projection widths and four sets of synthetic values.
  The six focused Compute Sanitizer checks reported zero memory errors,
  synchronization errors or shared-memory hazards on the selected launches.
  The integrated variant also compiled and linked for `sm_75` and `sm_80`.
  Those targets received compilation checks only.

The integrated rebuild's host code and CUDA machine code were identical
to the versions used for timing. Each rebuilt executable differed in
eight bytes inside the ELF string table. The differing bytes name temporary
files generated by `nvcc`. The raw hashes are retained separately.

In the [clean rebuilds](measurements/rebuild.json), all 18 comparisons
matched across the PR with its original C++ pin, the integrated source,
and both patched versions. That is 255 files per build, including the
three profiling checks, alternate seed and intermediate outputs. The
separate negative control reproduced all three original `--stages`
differences on the exact PR.

This tests output preservation relative to the native port with public,
unaligned monomer fixtures. It does not measure structural accuracy or
establish equivalence to the PyTorch prediction runner. The port covers
unconditioned post-CASP inference. Fleet and specialist checkpoints,
templates and contact conditioning are outside this comparison. The full
upstream cross-model GPU gate remains unrun.

## Exact source revisions

| Component | Pinned revision |
|---|---|
| [CUDA main](https://github.com/sokrypton/colabfold-cuda/commit/d872f8d3ad313fdace53d6fec3b1132754aaed62) | `d872f8d3ad313fdace53d6fec3b1132754aaed62` |
| [CUDA PR 47](https://github.com/sokrypton/colabfold-cuda/pull/47) | `e854b25c9a31cac23ea9fe21a65f0e9698b2b96e` |
| [C++ main](https://github.com/sokrypton/colabfold-cpp/commit/372897ae936cc2afc84e55b816b739db752e8dc5) | `372897ae936cc2afc84e55b816b739db752e8dc5` |
| [C++ PR 24](https://github.com/sokrypton/colabfold-cpp/pull/24) | `228bd85fe01a8f751d4ce1b9e4410210f4f0d898` |
| Integrated C++ tree | `cb1d5850eaf5ad1e13398606572c81b8dfc9827f` |
| Integrated CUDA reference tree | `8bb753696be764efa24a80517dee5e643629e6b7` |
| Integrated CUDA tree with patches | `a656fa9f966a90a016f3c7e732ef9906505f584e` |
| Original PR tree with patches | `63173d22a466e6a1381ca59d9c65c12521a5f76f` |
| [Rebased CUDA PR](https://github.com/sokrypton/colabfold-cuda/commit/c1ee8959655e0fb8b62eeb3c187b1f1b6ef8f85e) | `c1ee8959655e0fb8b62eeb3c187b1f1b6ef8f85e` |
| [Rebased C++ pin](https://github.com/sokrypton/colabfold-cpp/commit/4f98b39fff119ecf6d929cee69d6d3b665650a39) | `4f98b39fff119ecf6d929cee69d6d3b665650a39` |
| [Native branch tip](https://github.com/jonathan6620/colabfold-cuda/commit/a7f89bba789f2253fe94c6c62d4ea469a11970a7) | `a7f89bba789f2253fe94c6c62d4ea469a11970a7` |
| Rebased PR tree with patches | `ef8eac52ee027a750d59d9db4ad1fa84d96c2283` |

The integration resolves the single `cpp` gitlink conflict by exporting the
same reviewed C++ tree to both builds. No submodule pointer is changed
by the CUDA patches. The ColabFold [license notice](../../LICENSE-COLABFOLD)
applies to its source. The package contains no model weights or structures.
