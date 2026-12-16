# C03 FP32 triangle front-end candidate

Prepared 2026-12-16. `triangle_candidate.cuh` adds a strict-FP32 tiled projection,
gate, mask and channel-major layout kernel for the unblocked 128-channel triangle
path. It retains the normalized input, the original contraction calls and the
original output sequence. No upstream, C01 or C02 source is modified.

This is an independent candidate. Its speed and CUDA numerical equivalence are
unknown until the root runner compiles and tests it under the existing controls.

## Integration API

Include this header after the adapter's `trunk.cuh`. It includes the pinned
`pairtrack.cuh`, protected by the upstream `#pragma once`.

```cpp
#include "triangle_candidate.cuh"

// Existing baseline can remain verbatim:
triangle<float>(pair, mask, n, 128, prefix, outgoing, false);

// Candidate; prefix is the complete Outgoing or Incoming triangle prefix:
c03triangle::run(pair, mask, n, prefix, outgoing, false, true);
```

The full signature is:

```cpp
void c03triangle::run(float* pair, const float* mask, int n,
                     const std::string& prefix, bool outgoing,
                     bool divide_by_length, bool fused);
```

`fused=false` delegates to unchanged `triangle<float>()`; the adapter may instead
retain its original baseline call. `divide_by_length` is normally false in this
study; true retains the baseline contraction scale `1.f/n`. No precision flags,
mask policy or other global setting are modified.

The candidate requires `PAIR16=false`, `F32_TF32=false`, `C=H=128`,
`TIGHT_STACK=false`, an unsharded pair and `shortPair(n*n,128)==false`. It rejects
unsupported paths with `std::invalid_argument` before allocating candidate
scratch. It checks all eight source parameter lengths. `1 <= n <= 46340`
protects the native indexing arithmetic, without promising memory capacity.
The original C ABI exception handler can report these errors.

For isolated front-end comparison:

```cpp
c03triangle::launch_projection_gate(
    normalized, projection, gate, mask, a, b, n);
```

All arrays are contiguous CUDA FP32 allocations on the initialized device:

| Argument | Shape and meaning |
| --- | --- |
| `normalized` | `[n*n,128]`, output from the original input LayerNorm |
| `projection` | `[128,256]`, native interleaved A/B projection weights |
| `gate` | `[128,256]`, native interleaved A/B gate weights |
| `mask` | Optional `[n*n]` multiplicative mask; null means all ones |
| `a`, `b` | Separate `[128,np*np]` channel-major outputs, `np=ceil(n/8)*8` |

These buffers must not alias; projection/gate weights must be at least 8-byte
aligned for `float2` loads. Native model tensors meet that alignment. The direct
hook honors its supplied mask, independent of `MASK_ALL_ONES`. The full wrapper
first applies the baseline `MASK_ALL_ONES` rule and then calls the hook. The hook
uses `STREAM`, allocates nothing and performs no host synchronization. As with
the previous candidate, the adapter owns launch-error checks and eventual GPU
synchronization.

## Preserved mapping and operations

The pinned mapper exports both projection and gate as interleaved columns:
`[a0,b0,a1,b1,...,a127,b127]`. It already exchanges the incoming source A and B
weights, because native incoming contraction is `B^T A` while Nucleo's is
`A^T B`. This candidate reads the exported columns as they stand, using exactly
the same front end for both directions. It introduces no additional incoming
swap or transpose.

For real pair position `(i,j)` and hidden channel `c`, it computes:

```text
pa = sum(k=0..127) normalized[i*n+j,k] * projection[k,2*c]
pb = sum(k=0..127) normalized[i*n+j,k] * projection[k,2*c+1]
ga = sum(k=0..127) normalized[i*n+j,k] * gate[k,2*c]
gb = sum(k=0..127) normalized[i*n+j,k] * gate[k,2*c+1]
a[c,i*np+j] = pa * mask[i*n+j] * sigm(ga)
b[c,i*np+j] = pb * mask[i*n+j] * sigm(gb)
```

With a null mask, the factor is one. The multiplication order and `sigm()` helper
are those of `triGateK<float>`; fractional masks remain multiplicative values.
Padded positions in every A/B plane are written as exact zeros by this kernel.
No padding memset or global projection/gate activation is required.

All four projections accumulate with scalar FP32 `__fmaf_rn` in increasing
input-channel order. The candidate uses no TF32, FP16/BF16/FP8, tensor-core
instruction, parameter conversion or weight repacking. cuBLAS may use another
FP32 reduction order, so numerical equivalence needs measurement rather than an
assumption of bitwise identity.

The upstream `triangle<float>()` hides its contraction in a local lambda, so
there is no public front-end injection point. This isolated wrapper reproduces
the lambda's two `cublasGemmStridedBatchedEx` alternatives exactly, including
operand/transposition order, padded dimensions, batch strides, scale,
`CUBLAS_COMPUTE_32F` and `CUBLAS_GEMM_DEFAULT`. Outgoing remains `A B^T`, incoming
remains `B^T A`. This small copied call site is the only contraction integration
needed; blocked/sharded paths are not reimplemented.

The output still runs the existing `launchCenterNorm<float>` (or its existing
shared-memory fallback), output projection, gating linear and
`gatedAddK<float,float>`. The gating linear reads the retained original
`tri.norm` buffer, which the candidate never modifies after LayerNorm. Residuals
still accumulate into `into(pair)`.

## Geometry and memory scope

One 256-thread CTA covers 32 padded pair positions and 32 channels. Each thread
owns four rows at one channel and retains 16 FP32 accumulators: projection A/B
and gate A/B for those rows. Eight 16-channel reduction tiles read shared input
and weight tiles. Two padded 32-by-33 shared arrays transpose the gated results,
so global A/B stores remain coalesced along pair positions. Static shared memory
is 18,816 bytes. All threads reach every barrier, including padded positions.

The wrapper reuses baseline scratch names: `tri.a`, `tri.b`, `tri.prod`,
`tri.norm`, `tri.centred`, `tri.t1` and `tri.t2`. It creates no `tri.pg` buffer
or concatenated projection/gate weight copy. A process that also warms the
baseline may retain those baseline allocations; reduced process peak memory is
therefore not assumed. Input LayerNorm chunks are capped at 131,072 real pair
rows; the output sequence uses the baseline 524,288-row cap. At the study's
128- and 256-token shapes, these are the same single chunks as the baseline.
Larger shapes can differ from the baseline's optional whole-projection memory
policy and need a separate comparison.

At `N=256`, each triangle avoids writing and rereading the 128 MiB
`[65536,512]` projection/gate tensor. Four triangles across two blocks remove
1 GiB of logical intermediate traffic. This is address volume, not measured DRAM
traffic or an expected speedup. C01 attributed 15.184 ms, 10.95% of its profiled
eager pass, to these projection and gate kernels together. A custom FP32 GEMM may
lose arithmetic throughput, so the fusion can still be slower than cuBLAS.

With aligned `N=128/256`, each triangle's three input launches become two
(LayerNorm plus fusion). Enabling only this candidate should therefore change
the two-block native trace from 98 to 94 kernels. Padding controls may additionally
remove the baseline's A/B memset events.

## Validation boundary

Pinned colabfold-cuda revision:
`65305ff4581d8ce48e159741ff84da24a31ff04d`; cpp submodule:
`91cd02173fc13bca227ce3a5d749396fd86a508b`. The unchanged original mapper has
SHA256 `106d83521db5d1d4f2f4c44f9e9b1c52ed89d85f6cd56f1e85cc063004a177e0`.
Use the existing controlled compiler and architecture flags, without fast-math
or TF32. No dependency or environment changes are required.

Root owns compilation and serialized GPU tests. Compare isolated A/B outputs,
each outgoing/incoming update and the complete block/stack against the original
FP32 baseline. Controls should include changed activations, explicit nontrivial
masks and a non-multiple-of-eight token count to expose padding errors. Check
that the normalized input is unchanged, then check warmed interleaved timing and
resident-memory controls. Unsupported modes, numerical failures and slowdowns
remain visible candidate outcomes. Repeated trained-block execution does not
validate a distinct 48-layer checkpoint stack.
