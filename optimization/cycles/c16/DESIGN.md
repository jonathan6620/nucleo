# C16: separate BF16 triangle prototype

Source review and implementation plan, 2026-12-16. Implement one dedicated C128
outgoing/incoming routine in a new DSO containing byte-preserved C01 + C05 source.
Keep every existing ABI and baseline dispatch unchanged; select the new routine
through new exports. This is a progressive operation-family port, not a global
replacement of `half` with BF16. Build and GPU execution remain root-controlled.

C12 already showed that restoring the original pair transition everywhere is
insufficient ([evidence and causal plan](../c12/NEXT_NATIVE.md)). C15 will test
original triangles + transition and the complete-original-pair control. C16 can
be prepared independently, but its eventual composition must follow that evidence.
No equality, fit at N1434, or speed improvement is established here.

## Arithmetic to preserve

Let `B` be round-to-nearest BF16 storage and `G(X,W)` a BF16-operand GEMM with
FP32 output/accumulation. `Wbf` derives weights from the original exported FP32
values. The two LayerNorm affine arrays remain FP32. For original A/B ordering:

1. `X = B(LN32(z, scale_in, bias_in, eps=1e-5))`.
2. `A = B(sigmoid(G(X,Wga)) * G(X,Wpa) * mask)` and likewise B-side.
   Keep the complete projection and gate accumulators FP32 until this combined
   store. CuEq does **not** round the two individual projections first.
3. Outgoing `T = B(A @ B_side.T)`; incoming `T = B(A.T @ B_side)`, independently
   per channel, FP32 accumulation and no division by sequence length.
4. `Y = B(LN32(T, scale_out, bias_out, eps=1e-5))`, converting channel-major T
   to pair-major Y.
5. `update = B(sigmoid(G(X,Wgout)) * G(Y,Wpout))`;
   `z = B(float(z) + float(update))`. The BF16 update boundary must precede
   residual addition even if both operations share one CUDA kernel.

This follows CuEq `_tri_mul_update` lines 379–420, gated GEMM lines 73–75 and
182–205, and Nucleo `triangular.py:507–523`. Actual triangle linears are biasless.
CuEq's optimized path applies for N128/256; its default N<=100 fallback is outside
this prototype's supported domain. No inference dropout or training is supported.

CuEq LN uses two passes: mean, then squared centered deviations, with 64-channel
partial sums and FP32 affine arithmetic (`fused_layer_norm_triton.py:156–247`;
wrapper fixes TILE_D=64 at lines 141–145). Native generic LN instead uses
`E[x²]-E[x]²` (`pairtrack.cuh:19–55`) and is unsuitable. Native `sigmH` uses
approximate tanh (`common.cuh:2673–2684`) and is also unsuitable. The prototype
uses the exp-based sigmoid formula. Triton versus CUDA reduction, FMA, exp and
reciprocal lowering, and cuBLAS versus Triton GEMM ordering remain numerical
verification dependencies; matching storage boundaries alone does not prove
bitwise equality.

## Concrete implementation and API

Append `bf16_triangle.cuh` and `triangle_api.cuh` after the unchanged C05 source;
reuse its private block names, mutex, errors, model initialization and counters.
Expose the following additional C functions (all return the existing status codes):

```c
int native_stack_triangle_bf16_prepare(int max_n, int chunk_rows, void* stream);
int native_stack_triangle_bf16_run(void* z, const void* mask,
    int n, int block_index, int incoming, void* stream);
int native_stack_triangle_bf16_stats(uint64_t* values, size_t count);
```

Prepare every loaded block's two directions once, outside capture/timing. `z` is
contiguous BF16 `[N,N,128]`, mask contiguous FP32 `[N,N]`; incoming is 0 or 1.
Restrict the first prototype to 101<=N<=257, chunk_rows<=4096, one initialized
CUDA device and explicit legacy stream handle 1. The single tensor is untouched.
The caller can compose two C16 calls with unchanged C05 stages `(2,2)`, original
BF16 pair transition and C05 `(5,1)`, matching C15's triangle substitution scope.
Keep `native_stack_set_candidate(0)` unchanged and reject other selectors.

The mapper `c01/export_block.py:28–48` stores input projections/gates as
`[a0,b0,a1,b1,...]`, swapping a/b for incoming because native incoming computes
BᵀA. Read this existing BF16 mirror directly, then deinterleave and undo the
incoming swap in the gated-store kernel. Contract the resulting *original* A/B
as above. Output matrices are already `[input,output]`. This requires no new
checkpoint or reinterpretation of existing FP16 pointers.

Use a separate cuBLAS handle, initialized once on stream 1, host alpha/beta,
FP32 compute, BF16 operands, no fast TF32 compute mode, atomics disabled and a
caller-owned 4 MiB workspace. Projection outputs are FP32. Use direct strided
batched GEMM for contraction; avoid the native N200–352 cuBLASLt heuristic switch
in `tricontract.cuh:123–169`. Pin the handle's reduction policy and record the
original Torch BF16 reduction flag; different algorithm/reduction choices must
pass the same checks, not be called arithmetic-identical by inspection.

Use true N rather than padding contraction dimensions. Chunk independent
projection/output rows; retain full BF16 input-normalization, A, B and T planes.
With Q=2*N*N*128 bytes, scratch is `4Q + 18*chunk_rows*128 + 4 MiB`: 77 MiB at
N256/chunk4096, excluding allocator granularity and library internals. All 48
blocks' four BF16 matrices per direction occupy 18 MiB logically. These are
source-derived counts, not measured peaks. Native scratch uses private
`c16_triangle.*` names through `scratchNamed`, never shared family aliases.

Warm all Wbf mirrors and exact shapes before measurements. The run entry point
uses retained pointers only, never Wbf lookup, allocation, handle mutation or
cleanup. Preparation/mirror-allocation deltas and run counts must be visible;
existing scratch bytes, memory generation, releases and VMM counters remain
available. Reject lost resources, stream/device changes and capacity growth.
Reprepare only outside measured work; invalidate future graphs before any
checkpoint, dtype, capacity or scratch-pool change. No graph support is claimed.

## Build and test gates

A new `build.py` must verify C01/C05 and both native source-tree digests, stage
byte-preserved sources in a fresh receipt directory, append only C16 code, and
retain original exports via `native_stack_*`. Reuse C05's CUDA 12.9/GCC wrapper,
C++17, `-O1`, sm89, per-thread-default compilation and cuBLAS/cuBLASLt linkage;
pass legacy handle 1 explicitly. No `--use_fast_math`, FP16/FP8 conversion,
TF32 approximation, Torch C++ ABI, new dependency installation or baseline
header patch is needed. Pin inputs, command, generated source and binary in the
receipt. Compilation and runtime validation have not occurred at design freeze.

Root's later controlled tests must first reproduce unchanged C05 original/native
baselines bitwise. Verify each Wbf operand equals the original CUDA BF16 cast;
FP32 LN affines must match exactly. Test outgoing and incoming independently on
identical original inputs, then their cumulative prefix. Include N128/256 and
N257 tail/chunk boundaries, asymmetric values/weights, nontrivial masks and
original/changed/original resets. Compare source-boundary intermediates when
localizing a failure; do not infer independent-stage errors by subtracting
cumulative metrics.

Apply strict relative-RMS 1e-4/scaled-maximum 1e-3 gates to original-input triangle
stage outputs and report bitwise equality separately. Do not relax them after
observing results. Full 48-block compositions retain the existing mixed 1%/5%
gates while other stages remain native mixed; passing those does not establish
strict original-math equivalence. Record every block and final outputs on all
three panels. Require stable allocation/release counters, VMM inactive, no
short-pair route, zero allocator retries/OOM deltas and >=1 GiB free headroom.
Only passed numerical/residency controls permit six paired timings with both
arms' resets outside timing and a separate bounded trace audit. C15 determines
which composition is meaningful; no full-size or production promotion is implied.

## Source pins

Native revision `65305ff4581d8ce48e159741ff84da24a31ff04d`, cpp revision
`91cd02173fc13bca227ce3a5d749396fd86a508b`, Nucleo revision
`030a0045a32b4961a38cdaddc690b4726255287a`. Native files are preserved in
[C05's archive](../c05/build_receipts/20261216T154808Z/native_source/af3/src/).
CuEq 0.9.1 sources were read locally under
`/private/tmp/nucleo-cueq091-capture-review`; original Nucleo source is under
`/private/tmp/nucleo-cuda-review-20261216/nucleo`. Wheel provenance remains
[C03's receipt](../c03/environment_receipt.json).

| Input | SHA256 |
| --- | --- |
| C01 stack_stage.cu | `4c317571e9b8d2fd702c70b38ddc10096f69e8a7f07225eaac3b1d665c6e33a0` |
| C01 export_block.py | `106d83521db5d1d4f2f4c44f9e9b1c52ed89d85f6cd56f1e85cc063004a177e0` |
| C05 precision_api.cuh | `74f5675a21935868fd7abdb200182c790f4cbac357dfc542b3a762964aa5809d` |
| C05 binary | `2501fee346a67b6860a6d4bc60397491174155370005a37b56886f88cd97d8b8` |
| Native source tree (30 files) | `b0fceca1389ed0f576b0a072e3b2ba43a39a92c44df87a1d27b99d8d2a7a8015` |
| cpp header tree (87 files) | `615837b378dc282f05203347ca65eff61260a5e89cdfd63b7a48a77fe0a21858` |
| common.cuh | `a0fb31ba1b8b68f63ba139ca4bc135a92f66895c8b0bcf535144a95fb6134b65` |
| tricontract.cuh | `e684f7e883cf9ce034700c39c123dbd60b490898138e59f001cb726bfeeeb5df` |
| Nucleo triangular.py | `2744d0beec418c3fc65891773e461250b9c698211d870acd20e936fb2e3c5486` |
| CuEq triangle_multiplicative_update.py | `3ab67c528533852a3026f8b3110c1d8960642e5760aaf363e500d2be94e04def` |
| CuEq gated_gemm_torch.py | `cb7180436602ac2278b3a8fc03bf1e3136cd17ef34885e097ce375717d93e87e` |
| CuEq gated_gemm_triton.py | `da45be27cbae839c3b9ea85198ddbfa077af7b007d6b5aee56f6c399615c63f3` |
| CuEq fused_layer_norm_torch.py | `503555253e3d5a2237f16d8041b3f1ffb52e8fe5213c492320d712274a0d96cc` |
| CuEq fused_layer_norm_triton.py | `0177348734ebf2aafef3b1242ed798c51d04a9479ffa42c155b518f6ebb6a61f` |

Review used local source reads and standard-library hashes only. Frozen C01–C15
sources, results and policies remain unchanged.
