# Native BF16 follow-up after C12

Local source/evidence review, 2026-12-16. **Do not implement the transition-only
port proposed before C12 completed.** Replacing every pair transition with the
unchanged original BF16 transition did not satisfy the existing mixed-arithmetic
limits. The next useful step is a causal substitution of the earliest differing
pair stages, with a complete-original-pair control. This note does not authorize
another run or change frozen C12 files.

## What C12 establishes

Both [N128](export_attempt01/n128_d48/result.json) and
[N256](export_attempt01/n256_d48/result.json) ended `numerical_failure`; neither
has timing samples. The isolated original transition reproduced the saved C05
post-transition output bitwise. Current original and native full-stack outputs
reproduced their saved baselines bitwise. Splitting every native block into
stages `(0,4), (4,1), (5,1)` also matched the unchanged full ABI, including its
raw FP32 single output. These controls exclude an observed routing or replay
failure as the explanation for the numerical result.

Original-input panel, pair output after block 47 (zero-based):

| Tokens | Arm | Absolute RMS error | Relative RMS error | Scaled maximum |
| --- | --- | ---: | ---: | ---: |
| 128 | Unchanged native | 0.723653 | 0.0170744 | 0.0364583 |
| 128 | Original transition in every block | 0.752519 | 0.0177555 | 0.0572917 |
| 256 | Unchanged native | 0.748263 | 0.0181242 | 0.0315789 |
| 256 | Original transition in every block | 0.776355 | 0.0188046 | 0.0315789 |

The limits remain relative RMS `0.01` and scaled maximum `0.05`. Changed-input
final pair RMS was also outside tolerance: `0.0176866` / `0.0188483`; the reset
panel reproduced the original-input result. Hybrid final single RMS remained
`0.00392008` / `0.00414501`. All panels first failed the mixed gate at block 47.

The hybrid already has pair RMS error `0.00175979` / `0.00176137` after block 0.
Its absolute pair error at block 46 is only about 2% below native
(`0.793448` vs `0.810257`, and `0.798750` vs `0.814663`). Final reference pair RMS
contracts from `109.137` to `42.3823` at N128 and `111.500` to `41.2854` at N256;
this amplifies relative error even when absolute error decreases. The final
hybrid is slightly worse than native, so removing a local error source does not
guarantee a smaller propagated error.

On the *identical original* block-47 post-attention input, native transition
alone differs by absolute RMS `0.337958` / `0.343073`, relative RMS
`0.00797404` / `0.00830978`. Thus transition arithmetic is a real mismatch, but
C12 shows that correcting it everywhere is insufficient. C05 clean-prefix
diagnostics already differ after outgoing multiplication (absolute RMS
`0.085326` / `0.089166`) and increase through incoming and both attentions to
`0.138308` / `0.148378` before transition. Those C05 stops are **cumulative
stage prefixes**, not independent per-stage error contributions.

## Smallest next causal comparison

Reuse the immutable C05 staged ABI and C12 original modules; change host routing
only, in a new cycle. No new CUDA implementation is needed for this diagnosis.

1. Retain C12's original transition in every block. Replace native stages 0–1
   with the original outgoing and incoming CuEq calls in every block, beginning
   at block 0. Retain native stages 2–3 and 5. This is the earliest documented
   divergence and one coherent operation family. It is a test of whether early
   triangle drift drives the failure, **not a prediction that it will pass**.
2. Include a decomposition control with original stages 0–4 and native stage 5
   in every block. The original pair branch never reads `s`; native
   `singleTrack(float* single, const float* pair, ...)` only reads the pair.
   Therefore this control should give bitwise original pair outputs at every
   block, independent of single-track error. A failure of that invariant would
   identify routing, state or layout trouble before further arithmetic changes.
3. If needed, a separately declared original-attention-only substitution relative
   to C12 can distinguish triangle from attention drift. Do not infer each
   family's contribution by subtracting cumulative errors or combine several
   untested epilogue changes.

Copy the exact original eval/inplace operations from the already checked C05
reference stage helper. CuEq triangle returns a fresh tensor after adding the
residual into that output: update the active `z` tensor/pointer after each call,
do not assume it mutated the previous allocation. Preserve ending-attention
transposes and contiguous copies, `chunk_size=256`, masks, outer warm BF16 AMP,
legacy stream handle `1`, and original transition's BF16 residual add. Native
single stays FP32 with final BF16 conversion inside any eventual timed operation.

This is roughly 60–100 lines of new routing and control logic on the existing
harness, plus pins/documentation; it is not another generic benchmark framework.
Retain saved native/original replay, native split control, isolated identical-input
stages, all 48 distinct weights, and original/changed/original cumulative panels.
Record absolute error and reference RMS as well as existing normalized metrics.
Require the unchanged numerical, backend, native-counter, allocator, VMM,
short-pair and 1 GiB headroom checks before timings. No N1434 fit is implied.

## Boundaries that still prevent source equivalence

Paths below are relative to the pinned Nucleo source and the archived native
`af3/src` directory linked in the provenance section.

| Stage | Original source | Native source and remaining difference |
| --- | --- | --- |
| Outgoing/incoming | `modules/pairformer.py:154–177`; `triangular/triangular.py:507–523` calls CuEq 0.9.1, then BF16 residual add | `pairtrack.cuh:1102–1327`: BF16 `a/b/product` is already used in C128 fused paths, but projection/output use FP16 `Wh` weights, fused normalization/gates and different reductions. BF16 buffer storage alone does not reproduce CuEq. |
| Both triangle attentions | `pairformer.py:178–205`; `triangular/layers.py:468–491` uses original projections, CuEq attention, gating/output, BF16 residuals | `pairtrack.cuh:1836–1907`: fused LN/projection, FP16 bias and q/k/v/gate, native flash attention and fused output/residual. Transpose/bias orientation must stay exact. |
| Pair transition | `primitives.py:207–241`, then `pairformer.py:206` residual | `pairtrack.cuh:1339–1485`; `fusedtransition.cuh:627–695`: FP16 fused paths and missing original intermediate BF16 rounding. C12 already replaces the entire operation correctly. |
| Single track | `pairformer.py:248–262`: BF16 attention residual, then BF16 single-transition residual | `trunk.cuh:2327–2477`: FP32 single residual, FP16 projected activations/gates/probabilities, native normalization/attention; output projection uses `linear<T,float>(..., beta=1)`. Pair is read-only. |

`cycles/c01/stack_stage.cu:184` explicitly sets `noFp8=true`; FP8 is **not** the
remaining explanation in these runs. The same file's `runBlock` at lines
127–135 establishes all six calls; C05's stage API copies those boundaries.

Complete equivalence should be built from a verified original pipeline, replacing
one operation family at a time and retaining every required BF16 materialization,
residual, reduction and backend decision. An isolated original-input stage check
is needed before full-depth changed/reset checks. Merely passing the mixed
limits does not establish bitwise or strict original-math equivalence. Source
faithfulness also requires correcting the single track; changing pair kernels
cannot remove its FP32 residual and FP16 internal arithmetic.

For triangle/attention, the smallest exact backend reuse is the existing original
CuEq dispatch. A standalone native rewrite would additionally have to reproduce
CuEq's normalization, gate, contraction/attention reduction and rounding choices;
the current native helpers are useful infrastructure, not drop-in exact kernels.
Port the family indicated by the causal comparison only after establishing the
complete-original-pair baseline. Keep exact original operations for other families
while verifying a new port.

## Deferred BF16 transition implementation map

If a later complete staged plan needs a native transition, a dedicated C128/I512
routine is smaller and clearer than altering global fast-mode templates. For
N128/N256 preserve the original eight chunks and this sequence:

`BF16 LN → GEMM a → BF16 SiLU store → GEMM b → BF16 multiply store → GEMM out → BF16 output → BF16 residual add`.

Three separate BF16 GEMMs, with FP32 accumulation, preserve original shapes and
rounding boundaries. Do not combine `a/b` into one widening GEMM, fuse SiLU with
multiply, or use GEMM `beta=1` for the residual while claiming the same math.
Native `swigluK` rounds the combined expression once; its half path also uses
the approximate-tanh `sigmH` (`common.cuh:2673–2684`). A BF16 template
instantiation does not fix these boundaries. `linearIntoPairRows` at
`pairtrack.cuh:690–694` only handles a BF16 pair specially for FP16 input;
otherwise it requires FP32 pair storage. New BF16 output/add helpers are needed.

Reusable pieces are `Wbf` (FP32→BF16 copies, `common.cuh:2541–2580`),
`cudaType`/`toF`/`fromF` (2655–2666), BF16 `linear`/cuBLAS infrastructure
(2692–2707), and the existing stream, scratch, error and residency machinery.
Warm all derived weights before timing and verify their pointers/counters remain
stable. Existing exports contain exact original FP32 weights: `export_block.py`
lines 65–80 stores `[a | b]` transposed as `[C,2I]` and output as `[I,C]`.
Use separate BF16 views/copies with correct strides for two GEMMs; the current
`linear` wrapper assumes a complete contiguous weight. No new checkpoint or
weight export is required. Three BF16 weight matrices plus affine arrays for all
48 pair transitions are 18,898,944 bytes if newly materialized; scratch and
workspaces must be measured separately.

Original fused LN casts affine parameters to BF16 first
(`layer_norm/layer_norm.py:135–162`) and uses Welford arithmetic/reduction
(`layer_norm_cuda_kernel.cu:28–73,144–229`). At C128 it dispatches eight BF16
elements per thread with block `(16,8)` and eight rows per block
(231–268,347). Native LN's FP32 affine inputs and alternative reduction are not
equivalent. Preserve epsilon, reduction, affine rounding and launch geometry.
The frozen original extension uses `-O3 --use_fast_math -maxrregcount=32`;
the native DSO uses `-O1`. An isolated translation unit would preserve original
LN flags without changing the whole native stack. A mechanical raw-pointer port
still needs verification; changing scalar types/compiler paths can change output.

Estimated dedicated transition prototype: about 250–400 lines including reused
forward-LN helpers and small BF16 elementwise kernels, plus tests/adapter. Matching
PyTorch SiLU and GEMM dispatch remains a dependency: the present `__expf` helper
and a cuBLAS BF16 call do not prove equality with pinned Torch. An ATen bridge
could reuse exact operations but adds the Torch ABI; it is a separate design,
not an existing standalone C05 capability. **This port remains deferred because
C12 disproved its sufficiency as the next fix.**

## Provenance and verification

Native sources: [C05 archived `af3/src`](../c05/build_receipts/20261216T154808Z/native_source/af3/src/),
[build receipt](../c05/build.json), [stage API](../c05/precision_api.cuh).
Original source: Nucleo commit `030a0045a32b4961a38cdaddc690b4726255287a`,
read locally under `/private/tmp/nucleo-cuda-review-20261216/nucleo`.
Native archive commits remain colabfold `65305ff4581d8ce48e159741ff84da24a31ff04d`
and cpp `91cd02173fc13bca227ce3a5d749396fd86a508b`.

| Artifact | SHA256 |
| --- | --- |
| C12 N128 result | `093afef21411605ae08377ba0bbe4597ec43edcd625783edabc0e6f489e50132` |
| C12 N256 result | `a4d2b7d9808148e410f1d8624a42755cb317afdc914936e38ae6fc6af65456e1` |
| C05 native binary | `2501fee346a67b6860a6d4bc60397491174155370005a37b56886f88cd97d8b8` |
| Native `pairtrack.cuh` | `3786ea9c6c3339ff19e73e9e67c789035cf734025a2ce639f546ec12adff85c3` |
| Native `trunk.cuh` | `cd5f3ecf428e36def1288db34153c273f413facd78f52f4ce407bc4a46d33437` |
| Native `common.cuh` | `a0fb31ba1b8b68f63ba139ca4bc135a92f66895c8b0bcf535144a95fb6134b65` |
| Native `fusedtransition.cuh` | `86fcc4cf396aad3939407a74f120e9b492047445cfa7616f62423a145e065520` |
| Original `pairformer.py` | `e29d78e40d624488a266cecdb896aa7d01a8f414cafbaac6e27ba4455abdf544` |
| Original `primitives.py` | `1445d760753f4eb58d68344980d6fefd467c081bbbaa665e3a1293c1f75452ef` |
| Original LN CUDA source | `ad75251f6fabbf59bbc83637a9600204c62a20c6ac563a742694bbfc8c0c180a` |

This review read local JSON and pinned source and computed SHA256 with Python's
standard library; no Torch import, Dell command, build, kernel execution or
benchmark was performed. Root owns any new audit/dispatch and the scientific
state update. Frozen C12 results remain the negative evidence for transition-only
restoration.
