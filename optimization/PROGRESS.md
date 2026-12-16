# Progress and completion plan

Status: **paused, experimental, incomplete**. Updated 16 December 2026.
The production Nucleo runner has not been switched to these implementations.
No validated end-to-end prediction speedup or completion percentage is claimed.

## Objective and approach

Accelerate Nucleo's Protenix-derived execution path by progressively replacing
expensive operations with fused CUDA implementations, then composing validated
pieces. Preserve checkpoint/configuration identity and Nucleo's RNA-specific
MSA, template, contact and chemical-conditioning behavior. Establish numerical
equivalence first and measure resident execution separately from GPU paging,
compilation, preparation and graph setup. Reuse existing Protenix optimization
work where it fits; do not assume that a Protenix-2 implementation directly
implements the Nucleo checkpoint or inference path.

The reference Nucleo commit is `030a0045a32b4961a38cdaddc690b4726255287a`.
The adapted colabfold-cuda source is pinned to
`65305ff4581d8ce48e159741ff84da24a31ff04d`, with its C++ dependency at
`91cd02173fc13bca227ce3a5d749396fd86a508b`. Protenix source reviewed during the
work was `85767b811c40ed46e73a9b39519cf6bfca8701ba`.

## Verified results and their limits

| Work | Measured outcome | Limit / decision |
|---|---|---|
| C03 trained FP32 trunk, 48 distinct checkpoint blocks | N128: 774.79 → 539.57 ms, 1.440×; N256: 4508.17 → 2795.49 ms, 1.618×. All six FP32 cases passed. | Cropped FP32 reference comparison, not production BF16 or a full fold. |
| C08 parameter cache | No general speed improvement selected. | Keep production caching as the comparison control. |
| C09 original-arithmetic CUDA graphs | Bitwise outputs; 1.1368× at N128, 0.9959× at N256. | Setup needed roughly 50 reuses to amortize in the examined case, versus 10 recycles. |
| C13 selected BF16 weight storage | Exact outputs; 162 MiB less stored weight memory, with the corresponding AMP mirror avoided. | No general speed gain. |
| C14 full trunk, 1,434 tokens × 48 blocks | Three panels bitwise. Peak allocated memory 4,742,451,200 → 3,689,531,392 bytes: 0.981 GiB lower. Paired speed 0.996568× (68.578 vs 68.781 s). | Memory improvement, neutral speed. Both arms already use C13 storage. Allocated peak is not memory returned to the driver. Full trunk, not full prediction. |
| C15 original pair branch + native single branch | All 48 blocks pass at N128/N256; pair outputs bitwise. N128 1.0676×. | N256 speed is inconclusive; restoring only original triangles and transitions still leaves native attention drift (~1.76–1.86% pair RMS). |
| C16 BF16 triangle candidate | Operand/source replay proofs passed; strict triangle equivalence failed. | No timing accepted. |
| C17 observations | 72 observed/unobserved endpoint controls bitwise; first input LayerNorm differs in all 36 diagnostic panels. | Localized arithmetic differences. |
| C18 norm-only repair | First input LayerNorm bitwise in 36/36 panels; final strict passes improve 16/36 → 32/36. Maximum final relative RMS 5.71399e-5. | Four changed-input cumulative endpoints still exceed scaled-max 1e-3 (maximum 0.00164474). First remaining mismatch: gated A. No timing/full-depth validation. |
| C21 sigmoid-only repair | Compiled and independently reviewed; retains C18 normalization. | **Not GPU-tested.** Audit/run registration and strict N128 comparison remain pending. |

Technical timing repetitions are not independent biological replicates. None of
these results establishes a complete-fold performance improvement. Original
assessments live beside their cycle code; [RESULTS.json](RESULTS.json) pins the
original local evidence paths and hashes.

## Denoiser and complete-run work

The native port maps the actual checkpoint and losslessly exports all 769 FP32
diffusion tensors into 737 canonical records (813,031,748 bytes). Hash and inverse
layout checks pass. A standalone uncached FP32 CUDA denoiser compiles; CPU ABI,
adapter and layout checks pass. It uses ordinary CUDA buffers rather than VMM.
The first implementation includes preparation on each call. Original shared
diffusion caching must remain in the production comparison baseline.

C19 captured the real first FP32 denoiser entry after all ten original recycles
on an N128 crop (2,745 atoms; 86 windows). The 127,618,578-byte entry payload and
all ten recovered files passed size/SHA-256 verification. The minimum free GPU
memory was 1,168,441,344 bytes, only about 90 MiB above the 1 GiB floor; N256 has
not been admitted. The full-size FP32 retained-bias lower bound exceeds this
GPU's capacity, so larger native runs need bounded lifetimes/shared caching or
a separately authorized larger device.

C19 comparison attempt 1 failed while constructing the original module on the
meta device (`Tensor.item() cannot be called on meta tensors`). Version 2 uses
CPU construction while preserving strict assignment and all 769 weight checks.
It reached native construction/binding/warmup, then stopped at
**`Original boundary observation changed output`**. All 12 recovered files pass
size/SHA-256 verification. There are zero accepted comparison panels or timings.
The failure is in the original observation control; native numerical equivalence
has not yet been determined. The original capture helper remains frozen.

C20 retains an unused bond mask on CPU while preserving the original prediction
function and moving all other required features normally. CPU contract tests
passed. The first N128 full prediction pair completed ten recycles and 200
diffusion steps per arm, but 20/33 tensor output hashes differed. All 38 output
structural metadata records, 75 other input-mutation records and final RNG states
agree. The memory guard passed, and all 16 recovered files were verified.
Changed-input/reset panels did not run. **The candidate is not accepted.**
Baseline determinism was disabled; original-only replay is needed before
attributing the difference to this change. Distogram contact probabilities also
differ, so the discrepancy is not confined to the coordinate/confidence stage.
No original-only replay was launched before the pause.

## Environment and acceptance rules

Development used Dell XPS / RTX 4050 Laptop, sm_89, nominal 6 GB VRAM
(5.64 GiB exposed to Torch), CUDA 12.9, an isolated GCC 14.3 wrapper,
Torch 2.8.0+cu128, Triton 3.4 and CuEq 0.9.1. Frozen dependency files are preserved.
GPU cycles were serialized under one lock. At pause, the GPU had no compute
processes and the cycle lock was free; PAUSED markers exist on Mac and Dell.

Use each experiment's original gates: strict relative RMS 1e-4 and scaled maximum
1e-3 for the local triangle/denoiser comparisons; older production mixed tests
use their explicitly specified 1%/5% gates. Exact controls must remain exact.
Do not relax gates to accept a candidate. Preserve changed-input, mask, reset,
tail-shape, memory-admission and observed/unobserved controls. Use matched
precision, weights, caching, seeds, diffusion settings and output scope for speed
comparisons. Trace transfer/allocation behavior and inspect allocator counters;
do not report paging effects as kernel speedups.

## Ordered completion plan

1. Review [related work](RELATED_WORK.md), especially BioNeMo's Protenix adapter,
   fused kernels and graph execution, before adding more custom kernels. Compare
   architecture/configuration and Nucleo-specific conditioning requirements.
2. Establish original repeatability. For C20, run O1/O2/O3 on one fresh original
   runner with the same initial RNG, fresh CPU inputs and identical release/cache
   sequence; compare O1/O2 and O2/O3 exactly. For C19, isolate unobserved-repeat
   and observed/unobserved controls. Check state, RNG and kernel behavior before
   assigning a cause. Preserve current failed attempts.
3. Register/review and run the already-built C21 sigmoid repair at N128 with the
   unchanged strict gates. Only after a pass and memory admission, test N256 and
   the N257 tail. Retain the accepted C18 normalization change.
4. Resolve native pair-attention drift, then compose all 48 blocks at production
   precision. Require full-depth equivalence before timing; crop or FP32 passes
   do not establish production equivalence.
5. Validate denoiser three-arm comparisons: cached original, uncached original,
   native. Include changed coordinates, changed sigma and reset; verify canonical
   weights and independent atom layouts before interpreting activation errors.
6. Add native shared caching/bounded bias lifetimes and sampler integration.
   Preserve Nucleo conditioning and dense/flat atom conversions. Reassess memory
   admission before larger inputs or multiple samples.
7. Validate complete predictions across recycling, diffusion, confidence and
   output construction, with multiple inputs/seeds/shapes and matched settings.
   Run the appropriate scientific scoring/structure checks as well as tensor
   equivalence. Do not compare evaluation-runner and production-runner defaults.
8. Benchmark equivalent, resident production runs on the same GPU. Report cold
   setup separately, warm steady-state distributions and setup amortization;
   retain trace and memory evidence. Larger-device runs require fresh admission.
9. Make paths/dependencies portable, provide public reproducible fixtures,
   integrate an opt-in backend with a tested original fallback, and complete
   static checks and documentation before considering default selection.

Completion means a reproducible, equivalent, integrated Nucleo backend with a
measured full-prediction benefit and documented limits. Kernel coverage alone is
not a reliable completion percentage. Resume only on an explicit user request.
