# Progress and completion plan

**Dell XPS, 20 December 2026.** The opt-in N128 inference path passed
full-prediction validation. Broader native integration remains experimental.
See the [run log](DELL_20261220.md) and [evidence index](DELL_20261220.json).
The production runner keeps its original defaults.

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
| C21 sigmoid-only repair | Compiled and independently reviewed; retains C18 normalization. | All 336 N128 boundaries and 36 endpoints matched bitwise. |
| C22 and C25 untapped triangle tests | Each passed 108/108 exact endpoints at N128, N256 and N257. Tiled stores reduced native pair time in all six cases. | CuEq remained faster at every shape. Retain the original. |
| C29 input fusion | All 336 observed boundaries and 108 endpoints exact. Paired speed relative to CuEq reached 1.23–1.25× at N128. | CuEq still faster at N256 and N257. |
| C30 input and output fusion | All 336 observed boundaries and 108 endpoints exact. Paired speed relative to CuEq reached 1.75–1.78× at N128. | N256 near parity, N257 slower. No full-stack timing. |
| C31 packed normalization | 336 observed boundaries and 108 endpoints exact. N256 1.08–1.09×, N257 1.06–1.08× versus CuEq. | C30 remained faster at N128. |
| C32 launch and C33 full-depth BF16 | C32 stopped before worker launch on a stale path. C33 matched both tracks at all 48 blocks on original, changed and reset at N128 and N256. N128 1.037× with copies, 1.059× with views. | N256 inconclusive. Original CuEq attention and original single arithmetic retained. |
| C35 direct transition residual | All block checks exact. Eight chunks gave 1.039× and 1.026× at N128 and N256 respectively. | One chunk lost every paired round at both sizes. Keep eight. |
| C36 direct CuEq attention output | C33 views plus direct attention, with original transitions. All 288 block checks exact for both tracks. 1.070× at N128 and 1.030× at N256. | 6/6 and 5/6 faster rounds respectively. N256 time medians nearly tied. Test more inputs before selection. |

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
The original observation control failed before native comparison. C34 and
C37–C40 below investigate that failure. The capture helper remains frozen.

C20 retains an unused bond mask on CPU while preserving the original prediction
function and moving all other required features normally. CPU contract tests
passed. The first N128 full prediction pair completed ten recycles and 200
diffusion steps per arm, but 20/33 tensor output hashes differed. All 38 output
structural metadata records, 75 other input-mutation records and final RNG states
agree. The memory guard passed, and all 16 recovered files were verified.
C20 stopped before changed-input and reset panels. With determinism disabled,
even distogram contact probabilities differed. The C20 result cannot establish
that the transfer change caused these differences.
C23 subsequently reproduced differences at the same 20 paths on both original-only repeats.

C24 found that plain uncached denoiser calls exceed both strict limits before
hooks are attached. C26 applied deterministic reduction only during atom-to-token
aggregation. All six calls including C19 hooks and their removal then matched.
C27 used that same policy for three complete N128 predictions. Both adjacent
comparisons passed all output, mutation and RNG checks. This is a separate
arithmetic policy. The original failures remain recorded.

C28 repeated the C20 comparison with deterministic atom aggregation in both
arms. All three N128 panels matched exactly, including changed input and reset.
Keeping the bond mask on CPU reduced peak allocated GPU memory by 56.97–58.00
MiB. No larger input, default-policy equivalence or speed claim is supported.

C34 repeated the C19 three-arm comparison with the C26 reduction policy in
both original arms. Observing 36 boundaries preserved the original output.
Cached and uncached originals matched bitwise on the four panels. All 737
canonical operands matched before and after warmup. Native exceeded both
strict limits every time, with relative RMS 0.001760–0.002147 and scaled
maximum 0.002276–0.003241. Timing was skipped. Keep the cached original.

[C37–C39](DELL_20261220.md#denoiser-precision) traced the mismatch to precision.
With TF32 enabled, the original and native outputs diverged through the
transformer. Disabling matrix TF32 cut original-panel relative RMS about
21-fold. The reference still permitted TF32 in the cuDNN convolutions for
attention bias. Disabling that too reduced the error to 1.37e-6 and brought
all four comparisons inside the original limits. The reference caches were
rebuilt under the tested policy. C38's trace caught a 24-byte host transfer
in the reference reduction. C39 removed that transfer and matched all 20
deterministic reduction controls bitwise. Both paths uncached, the native
denoiser won all six paired rounds at 1.542× median speed. This result applies
only to the N128 entry under the changed policy. The default TF32 comparison
still fails.

[C40](DELL_20261220.md#warm-native-denoiser) reused native preparation
once per binding and reproduced the C39 controls. At matched full precision
the warm native step was 2.214× as fast as the cached reference.

[C42](DELL_20261220.md#complete-prediction-cache) used the original PyTorch
precision settings and CuEq trunk. Reusing invariant conditioning and
attention biases saved 1.94 seconds per warm prediction by the two medians.
All eight paired comparisons passed complete output and random-state
checks with deterministic atom means. Use the [runbook](RUNBOOK.md#dell-sampler-cache)
for the opt-in switch and limits. C44 verified the installed package
against all three C42 reference outputs with caching on and off. C41 and
C43 stopped in the test harness and contribute no timings.

## Environment and acceptance rules

Development used Dell XPS / RTX 4050 Laptop, sm_89, nominal 6 GB VRAM
(5.64 GiB exposed to Torch), CUDA 12.9, an isolated GCC 14.3 wrapper,
Torch 2.8.0+cu128, Triton 3.4 and CuEq 0.9.1. Frozen dependency files are preserved.
GPU cycles were serialized under one lock. On 20 December the Mac and Dell
study markers were archived as `PAUSED.20261216` after the explicit resume.

Use each experiment's original gates: strict relative RMS 1e-4 and scaled maximum
1e-3 for the local triangle/denoiser comparisons; older production mixed tests
use their explicitly specified 1%/5% gates. Exact controls must remain exact.
Do not relax gates to accept a candidate. Preserve changed-input, mask, reset,
tail-shape, memory-admission and observed/unobserved controls. Use matched
precision, weights, caching, seeds, diffusion settings and output scope for speed
comparisons. Trace transfer/allocation behavior and inspect allocator counters;
do not report paging effects as kernel speedups.

## Remaining work for broader support

1. Compare the [BioNeMo adapter](RELATED_WORK.md) with Nucleo's checkpoint,
   sampler and RNA-specific conditioning before choosing a broader integration.
2. Reuse C26 and C27 as deterministic controls. Quantify how a change in
   reduction policy affects outputs and cost separately from any native change.
   Preserve the failed default-policy comparisons.
3. Keep CuEq as the production triangle path. Extend the C30/C31 results to
   additional shapes and masks. Test full depth on odd shapes with independent
   replays before proposing a dispatch threshold.
4. Retain original CuEq attention while investigating native attention drift.
   Repeat the 48-block comparisons with independent input captures and test
   the most promising exact routes in the original recycling loop.
5. Keep C39 as the N128 full-precision control. Test independent captures
   across noise levels and seeds, with the original cached arm rebuilt for
   each precision setting. Establish production-policy equivalence separately
   before selecting a native path. Preserve all strict limits.
6. Test the C40 native cache through the complete sampler once production
   arithmetic passes. Keep the PyTorch cache available independently.
   Preserve Nucleo conditioning and dense/flat atom conversions. Reassess memory
   admission before larger inputs or multiple samples.
7. Extend the N128 full-prediction test to independent inputs and additional
   shapes with matched settings after memory admission.
   Run the appropriate scientific scoring/structure checks as well as tensor
   equivalence. Do not compare evaluation-runner and production-runner defaults.
8. Benchmark equivalent, resident production runs on the same GPU. Report cold
   setup separately, warm steady-state distributions and setup amortization;
   retain trace and memory evidence. Larger-device runs require fresh admission.
9. Make paths and dependencies portable and provide public reproducible
   fixtures. Expand validation of the opt-in cache and fallback before
   considering default selection.

Completion means a reproducible, equivalent, integrated Nucleo backend with a
measured full-prediction benefit and documented limits. Kernel coverage alone is
not a reliable completion percentage. The December 20 authorization covers Dell XPS only.
